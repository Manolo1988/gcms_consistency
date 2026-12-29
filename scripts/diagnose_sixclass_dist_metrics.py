#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Setting B distance-metric diagnosis on existing six-class checkpoints (no training).

What it does:
1) For each saved checkpoint, runs forward-only inference (no augmentation) on the
   exact frozen-protocol pools (train_idx, val_idx, test_batch_idx, test_unknown_idx)
   and caches unit-norm embeddings z into <output_dir>/embeddings/seed_<s>.npz.
2) From cached z alone (--reuse_embeddings skips torch/model completely), computes
   Setting B AUROC / FPR95 / HMD & XCJ separate metrics for alternative open-set
   scores: prototype kNN distance, pooled-covariance Mahalanobis distance, energy,
   plus the official -d1/r and margin baselines.
3) Reports BOTH:
   - diagnostic FPR@95TPR (threshold reverse-engineered on test labels, like official)
   - val-threshold operating point (threshold = 5th percentile of val known scores,
     zero test-label usage)
4) Built-in sanity check: official -d1/r recomputed from z must match the saved
   evaluation_summary.json AUROC/FPR95 (recorded in official_sanity_check.csv).

Run from project root (server example):
    .venv/bin/python scripts/diagnose_sixclass_dist_metrics.py \
        --output_dir new_result/experiments/settingb_dist_metrics/output
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _log(msg):
    print(msg, flush=True)


def _load_metadata_rows(metadata_csv):
    with open(metadata_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    kept = []
    for r in rows:
        if r["product_fine"] == "BLANK":
            continue
        if str(r.get("is_special", "False")).strip().lower() in ("true", "1"):
            continue
        kept.append(r)
    return kept


def _resolve_tensor_path(prepared_dir, raw_path):
    p = Path(raw_path)
    if p.exists():
        return p
    prepared_dir = Path(prepared_dir)
    parts = Path(str(raw_path).replace("\\", "/")).parts
    if "tensors" in parts:
        rel = Path(*parts[parts.index("tensors"):])
        for base in (prepared_dir, prepared_dir.parent / "dual_channel_no_pca"):
            cand = base / rel
            if cand.exists():
                return cand
    raise FileNotFoundError(f"tensor file not found for {raw_path} under {prepared_dir}")


def _forward_z(model, prepared_dir, rows, indices, device, batch_size):
    import torch

    out = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            arr = []
            for i in chunk:
                p = _resolve_tensor_path(prepared_dir, rows[i]["tensor_path"])
                with np.load(p) as d:
                    arr.append(d["tensor"].astype(np.float32))
            x = torch.from_numpy(np.stack(arr, axis=0)).to(device)
            z = model.encode(x)
            out.append(z.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 256), dtype=np.float32)


def extract_seed_embeddings(run_dir, device, batch_size, limit_per_split=0, ckpt_path=None):
    """Run forward-only inference for one checkpoint and return embedding dict.

    ckpt_path defaults to run_dir/final_model/model.pt; may point to a saved
    model_selection_checkpoints/epoch_XXXX.pt state dict of the same model.
    """
    import torch
    from types import SimpleNamespace
    from models import GCMSConsistencyNet

    run_dir = Path(run_dir)
    model_dir = run_dir / "final_model"
    tm = json.loads((model_dir / "train_meta.json").read_text(encoding="utf-8"))
    cfg_dict = dict(tm["config"])
    cfg_dict["feature_dim"] = int(tm.get("feature_dim", cfg_dict.get("feature_dim", 256)))
    cfg_dict["proj_dim"] = int(tm.get("proj_dim", cfg_dict.get("proj_dim", 128)))
    if "input_tensor_shape" in tm and tm["input_tensor_shape"] is not None:
        ic, rtb, mzb = tm["input_tensor_shape"]
        cfg_dict.update(in_channels=int(ic), rt_bins=int(rtb), mz_bins=int(mzb))
    cfg = SimpleNamespace(**cfg_dict)

    rc = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    prepared_dir = Path(rc["args"]["prepared_dir"])
    if not prepared_dir.is_absolute():
        # keep relative to current working directory (project root), like main.py
        if not prepared_dir.exists():
            raise FileNotFoundError(f"prepared_dir not found: {prepared_dir}")

    split_path = model_dir / "split.json"
    if not split_path.exists():
        split_path = prepared_dir / "split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))

    metadata_csv = prepared_dir / "metadata.csv"
    all_rows = _load_metadata_rows(metadata_csv)
    # GCMSDataset applies indices AFTER filtering BLANK/special and reset_index
    pools = {
        "train": list(split["train_idx"]),
        "val": list(split["val_idx"]),
        "known": list(split["test_batch_idx"]),
        "unknown": list(split["test_unknown_idx"]),
    }
    if limit_per_split and limit_per_split > 0:
        pools = {k: v[:limit_per_split] for k, v in pools.items()}
        _log(f"  [SMOKE ONLY] limit_per_split={limit_per_split}, indices truncated")

    model = GCMSConsistencyNet(tm["num_batches"], cfg,
                               num_products=tm.get("num_products")).to(device)
    ckpt_file = Path(ckpt_path) if ckpt_path is not None else (model_dir / "model.pt")
    sd = torch.load(ckpt_file, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    proto_meta = json.loads((model_dir / "prototypes" / "proto_meta.json").read_text(encoding="utf-8"))
    class_names = [str(c) for c in proto_meta["class_names"]]
    proto_pt = torch.load(model_dir / "prototypes" / "prototypes.pt",
                          map_location="cpu", weights_only=False)
    prototypes = np.stack([np.asarray(proto_pt[c].detach().cpu().numpy()
                                      if hasattr(proto_pt[c], "detach") else proto_pt[c],
                                      dtype=np.float32) for c in class_names], axis=0)
    radii = np.array([float(proto_meta["radii"][c]) for c in class_names], dtype=np.float64)

    res = {
        "class_names": np.array(class_names),
        "prototypes": prototypes,
        "radii": radii,
    }
    t0 = time.time()
    for key, idx_list in pools.items():
        z = _forward_z(model, prepared_dir, all_rows, idx_list, device, batch_size)
        sub_rows = [all_rows[i] for i in idx_list]
        res[f"z_{key}"] = z
        res[f"{key}_class"] = np.array([str(r["product_coarse"]) for r in sub_rows])
        res[f"{key}_batch"] = np.array([str(r["batch_name"]) for r in sub_rows])
        res[f"{key}_sample_id"] = np.array([str(r["sample_id"]) for r in sub_rows])
        _log(f"    pool {key}: {len(z)} samples embedded")
    _log(f"  forward done in {time.time() - t0:.1f}s on {device}")
    return res


# ─────────────────────────────────────────────────────────────
#  Metric computation (numpy + sklearn only; no torch import)
# ─────────────────────────────────────────────────────────────

def _pairwise_dist(a, b):
    """Euclidean distance matrix between rows of a and rows of b."""
    a2 = np.sum(a.astype(np.float64) ** 2, axis=1, keepdims=True)
    b2 = np.sum(b.astype(np.float64) ** 2, axis=1, keepdims=True).T
    d2 = np.maximum(a2 + b2 - 2.0 * (a.astype(np.float64) @ b.astype(np.float64).T), 0.0)
    return np.sqrt(d2)


def _logsumexp(x, axis=1):
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def compute_score_dict(emb, z, group_key):
    """Compute all candidate open-set scores for a set of embeddings z.

    Returns dict name -> 1D np.array of scores (larger = more likely known).
    Prototype assignment uses nearest Euclidean prototype (same as official).
    """
    classes = list(emb["class_names"])
    C = len(classes)
    P = np.asarray(emb["prototypes"], dtype=np.float64)
    radii = np.asarray(emb["radii"], dtype=np.float64)

    z64 = z.astype(np.float64)
    D = _pairwise_dist(z64, P)  # N x C
    order = np.argsort(D, axis=1, kind="mergesort")
    pred_idx = order[:, 0]
    d1 = D[np.arange(len(z)), pred_idx]
    d2 = D[np.arange(len(z)), order[:, 1]]
    r_pred = radii[pred_idx]
    radius_norm = d1 / np.maximum(r_pred, 1e-8)
    margin = (d2 - d1) / np.maximum(d2, 1e-12)

    scores = {
        "official_-d1/r": -radius_norm,
        "raw_-d1": -d1,
        "margin_(d2-d1)/d2": margin,
        "abs_gap_d2-d1": d2 - d1,
    }
    for T in (0.05, 0.1, 0.3):
        scores[f"energy_T{T}"] = _logsumexp(-D / T, axis=1)  # proportional to log sum exp

    # kNN against training embeddings (train never contains query samples)
    ztr = np.asarray(emb["z_train"], dtype=np.float64)
    tr_cls = np.asarray(emb["train_class"])
    Dtr = _pairwise_dist(z64, ztr)  # N x N_train
    Dtr_sorted = np.sort(Dtr, axis=1, kind="mergesort")
    for k in (1, 5, 20):
        k_eff = min(k, Dtr.shape[1])
        scores[f"knn_all_k{k}"] = -Dtr_sorted[:, :k_eff].mean(axis=1)

    # predicted-class specific kNN (computed per class then mapped back)
    knn_pc = {k: np.zeros(len(z), dtype=np.float64) for k in (1, 5, 20)}
    for ci, cname in enumerate(classes):
        mask_tr = tr_cls == cname
        rows_q = np.flatnonzero(pred_idx == ci)
        if len(rows_q) == 0:
            continue
        Dsub = np.sort(Dtr[rows_q][:, mask_tr], axis=1, kind="mergesort")
        for k in (1, 5, 20):
            if Dsub.shape[1] == 0:
                # smoke-test slices may have no train sample of this class
                knn_pc[k][rows_q] = Dtr_sorted[rows_q, 0]
            else:
                k_eff = min(k, Dsub.shape[1])
                knn_pc[k][rows_q] = Dsub[:, :k_eff].mean(axis=1)
    for k in (1, 5, 20):
        scores[f"knn_pred_k{k}"] = -knn_pc[k]
    scores["knn_pred_k5_over_r"] = -knn_pc[5] / np.maximum(r_pred, 1e-8)

    # pooled-covariance Mahalanobis distance (train-only covariance)
    ztr_c = ztr - ztr.mean(axis=0, keepdims=True)
    cov = (ztr_c.T @ ztr_c) / max(len(ztr) - 1, 1)
    mean_var = float(np.mean(np.diag(cov)))
    for reg in (0.01, 0.1):
        cov_reg = cov + (reg * mean_var + 1e-12) * np.eye(cov.shape[0])
        cov_inv = np.linalg.inv(cov_reg)
        # squared maha to each prototype center
        diff = z64[:, None, :] - P[None, :, :]  # N x C x D
        m2 = np.einsum("ncd,de,nce->nc", diff, cov_inv, diff)
        m2 = np.maximum(m2, 0.0)
        maha_pred = np.sqrt(m2[np.arange(len(z)), pred_idx])
        scores[f"maha_reg{reg}"] = -maha_pred
        # train 95% maha radius per class for normalization
        diff_tr = ztr[:, None, :] - P[None, :, :]  # N_train x C x D
        m2_tr = np.einsum("tcd,de,tce->tc", diff_tr, cov_inv, diff_tr)
        maha_r95 = np.zeros(C, dtype=np.float64)
        for ci, cname in enumerate(classes):
            tr_own = m2_tr[tr_cls == cname, ci]
            maha_r95[ci] = float(np.percentile(np.sqrt(np.maximum(tr_own, 0.0)), 95)) if len(tr_own) else 1.0
        scores[f"maha_reg{reg}_norm_r"] = -maha_pred / np.maximum(maha_r95[pred_idx], 1e-8)

    return scores


def _metrics_block(k_sc, u_sc, v_sc, k_cls, u_cls):
    from sklearn.metrics import roc_auc_score, roc_curve

    def safe_auc(k_part, u_part):
        if len(k_part) == 0 or len(u_part) == 0:
            return float("nan")
        return float(roc_auc_score(np.r_[np.ones(len(k_part)), np.zeros(len(u_part))],
                                   np.r_[k_part, u_part]))

    def safe_mean(x):
        return float(np.mean(x)) if len(x) else float("nan")

    def fpr95_pair(ks, us):
        if len(ks) == 0 or len(us) == 0:
            return float("nan"), float("nan")
        y = np.r_[np.ones(len(ks)), np.zeros(len(us))]
        s = np.r_[ks, us]
        fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
        i = int(np.flatnonzero(tpr >= 0.95)[0])
        return float(fpr[i]), float(thr[i])

    f95, thr95 = fpr95_pair(k_sc, u_sc)
    thr_val = float(np.percentile(v_sc, 5)) if len(v_sc) else float("nan")
    hmd_sc = u_sc[u_cls == "HMD"]
    xcj_sc = u_sc[u_cls == "XCJ"]
    out = {
        "AUROC": safe_auc(k_sc, u_sc),
        "FPR95": f95,
        "HMD_FPR@thr95": safe_mean(hmd_sc >= thr95) if len(hmd_sc) else float("nan"),
        "XCJ_FPR@thr95": safe_mean(xcj_sc >= thr95) if len(xcj_sc) else float("nan"),
        "HMD_AUROC": safe_auc(k_sc, hmd_sc),
        "XCJ_AUROC": safe_auc(k_sc, xcj_sc),
        "valThr_K_acc": safe_mean(k_sc >= thr_val),
        "valThr_UNK_FA": safe_mean(u_sc >= thr_val),
        "valThr_HMD_FA": safe_mean(hmd_sc >= thr_val) if len(hmd_sc) else float("nan"),
        "valThr_XCJ_FA": safe_mean(xcj_sc >= thr_val) if len(xcj_sc) else float("nan"),
        "HMD_vs_YJD_AUROC": safe_auc(k_sc[k_cls == "YJD"], hmd_sc),
        "XCJ_vs_H88_AUROC": safe_auc(k_sc[k_cls == "H88"], xcj_sc),
    }
    return out, float(thr95), thr_val


def evaluate_embeddings(emb, official_summary, check_sanity=True):
    names = [str(x) for x in emb["class_names"]]
    s_known = compute_score_dict(emb, emb["z_known"], "known")
    s_unk = compute_score_dict(emb, emb["z_unknown"], "unknown")
    s_val = compute_score_dict(emb, emb["z_val"], "val")
    k_cls, u_cls = np.asarray(emb["known_class"]), np.asarray(emb["unknown_class"])

    rows = []
    sanity = {}
    for name in sorted(s_known.keys()):
        m, thr95, thr_val = _metrics_block(
            s_known[name], s_unk[name], s_val[name], k_cls, u_cls)
        m["score"] = name
        m["fpr95_thr"] = thr95
        m["val_thr"] = thr_val
        rows.append(m)
        if name == "official_-d1/r":
            sb = official_summary["setting_b"]
            sanity = {
                "computed_AUROC": m["AUROC"], "official_AUROC": float(sb["auroc"]),
                "abs_diff_AUROC": abs(m["AUROC"] - float(sb["auroc"])),
                "computed_FPR95": m["FPR95"], "official_FPR95": float(sb["fpr95"]),
                "abs_diff_FPR95": abs(m["FPR95"] - float(sb["fpr95"])),
                "computed_val_thr": thr_val,
                "official_val_thr": float(sb["validation_accept_threshold"]),
                "abs_diff_val_thr": abs(thr_val - float(sb["validation_accept_threshold"])),
            }
            sanity["pass"] = bool(sanity["abs_diff_AUROC"] < 1e-4
                                  and sanity["abs_diff_FPR95"] < 2e-3)
    return rows, sanity


def make_plots(per_seed_df, summary_df, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fig1: mean AUROC and mean FPR95 with min-max range across seeds, sorted by FPR95
    s = summary_df.sort_values("FPR95_mean", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True)
    y = np.arange(len(s))
    for ax, prefix, title, color in [
        (axes[0], "AUROC", "Setting B AUROC (mean, range across seeds)", "#4C78A8"),
        (axes[1], "FPR95", "Setting B FPR@95TPR (lower is better)", "#F58518"),
    ]:
        ax.barh(y, s[f"{prefix}_mean"], color=color, alpha=0.75, height=0.65)
        low = np.maximum(s[f"{prefix}_mean"] - s[f"{prefix}_min"], 0.0)
        high = np.maximum(s[f"{prefix}_max"] - s[f"{prefix}_mean"], 0.0)
        ax.errorbar(s[f"{prefix}_mean"], y, xerr=np.vstack([low, high]),
                    fmt="none", ecolor="black", capsize=3, lw=1)
        for yi, (_, r) in zip(y, s.iterrows()):
            ax.text(r[f"{prefix}_max"] + 0.012, yi, f"{r[f'{prefix}_mean']:.3f}",
                    va="center", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(s["score"], fontsize=8)
    axes[0].set_xlim(0, 1.12)
    axes[1].set_xlim(0, 1.12)
    fig.suptitle("Six-class Setting B without retraining: distance/score comparison (5 seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_score_comparison.png", dpi=150)
    plt.close(fig)

    # fig2: per-seed FPR95 for top 6 scores by mean FPR95 + official
    top = list(summary_df.sort_values("FPR95_mean")["score"].head(6))
    if "official_-d1/r" not in top:
        top.append("official_-d1/r")
    seeds = sorted(per_seed_df["seed"].unique())
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for name in top:
        sub = per_seed_df[per_seed_df.score == name].set_index("seed").loc[seeds]
        ax.plot([str(s) for s in seeds], sub.FPR95.values, marker="o", label=name)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("seed")
    ax.set_ylabel("FPR@95TPR")
    ax.set_title("Per-seed FPR@95TPR for top scores vs official (all seeds shown)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_top_scores_per_seed_fpr95.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base_dir", default="new_result/experiments/sixclass_fast_5seeds_20261224_150806",
                   help="parent directory containing seed_<seed>/output")
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43, 44, 45])
    p.add_argument("--output_dir", required=True, help="output directory (put inside task output/)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default=None, help="cuda or cpu; default cuda if available")
    p.add_argument("--limit_per_split", type=int, default=0,
                   help="smoke-test only: truncate each split to N samples (0 = full, default)")
    p.add_argument("--reuse_embeddings", action="store_true",
                   help="skip model forward and read existing embeddings/seed_*.npz")
    p.add_argument("--extract_only", action="store_true",
                   help="only run forward and save npz embeddings (needs torch/numpy only)")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if not device and not args.reuse_embeddings:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    seed_npz_paths = {}
    for s in args.seeds:
        npz_path = emb_dir / f"seed_{s}.npz"
        seed_npz_paths[s] = npz_path
        if args.reuse_embeddings and npz_path.exists():
            _log(f"[seed {s}] reuse cached embeddings: {npz_path}")
            continue
        run_dir = Path(args.base_dir) / f"seed_{s}" / "output"
        _log(f"[seed {s}] forward extracting embeddings from {run_dir} ...")
        emb = extract_seed_embeddings(run_dir, device, args.batch_size, args.limit_per_split)
        np.savez_compressed(npz_path, **emb)
        _log(f"[seed {s}] saved {npz_path}")

    if args.extract_only:
        _log(f"extract_only finished. Embeddings in {emb_dir}")
        return

    import pandas as pd

    all_rows, sanity_rows = [], []
    for s in args.seeds:
        npz_path = seed_npz_paths[s]
        with np.load(npz_path, allow_pickle=False) as zf:
            emb = {k: zf[k] for k in zf.files}
        run_dir = Path(args.base_dir) / f"seed_{s}" / "output"
        official_summary = json.loads((run_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
        rows, sanity = evaluate_embeddings(emb, official_summary)
        for r in rows:
            r["seed"] = s
        all_rows.extend(rows)
        sanity.update({"seed": s})
        sanity_rows.append(sanity)
        _log(f"[seed {s}] metrics computed; official sanity pass={sanity['pass']} "
             f"(dAUC={sanity['abs_diff_AUROC']:.2e}, dFPR95={sanity['abs_diff_FPR95']:.2e})")

    per_seed_df = pd.DataFrame(all_rows)
    per_seed_df.to_csv(out_dir / "per_seed_metrics.csv", index=False)
    sanity_df = pd.DataFrame(sanity_rows)
    sanity_df.to_csv(out_dir / "official_sanity_check.csv", index=False)

    metric_cols = ["AUROC", "FPR95", "HMD_FPR@thr95", "XCJ_FPR@thr95", "HMD_AUROC", "XCJ_AUROC",
                   "valThr_K_acc", "valThr_UNK_FA", "valThr_HMD_FA", "valThr_XCJ_FA",
                   "HMD_vs_YJD_AUROC", "XCJ_vs_H88_AUROC"]
    agg = per_seed_df.groupby("score")[metric_cols].agg(["mean", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(out_dir / "summary_by_score.csv", index=False)

    if not (args.limit_per_split and args.limit_per_split > 0):
        try:
            make_plots(per_seed_df, agg, out_dir)
        except Exception as exc:
            _log(f"[warn] plot skipped: {exc}")

    show_cols = ["score", "AUROC_mean", "AUROC_min", "FPR95_mean", "FPR95_min", "FPR95_max",
                 "HMD_AUROC_mean", "XCJ_AUROC_mean", "valThr_K_acc_mean", "valThr_UNK_FA_mean"]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 60)
    _log("\n=== Summary across seeds (sorted by FPR95_mean) ===")
    _log(agg.sort_values("FPR95_mean")[show_cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
