#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline Setting A/B metrics on saved per-epoch checkpoints (no retraining).

Works on training runs launched with --model_select_save_checkpoints, which save
model_selection_checkpoints/epoch_XXXX.pt. Also works on runs without saved epoch
checkpoints (then only final_saved is evaluated).

Key questions answered without new training:
1) Does official Setting B swing wildly across epochs of the SAME training run?
2) Does cross-seed spread shrink if we fix the epoch (e.g. epoch 50 or 100)?
3) On the EXACT SAME training trajectory, what happens if we select checkpoints by
   open-set validation proxy instead of macro-F1? (offline rule simulation only;
   does not touch or depend on train-time model_select_metric behavior)
4) For groups containing repeated runs of the same seed, how large are same-seed
   differences on Setting A and Setting B?

Example (from project root):
    .venv/bin/python scripts/analyze_sixclass_epoch_checkpoints.py \
        --group det_six=path/to/det_six --group det_repeat42=path/to/det_repeat42 \
        --output_dir new_result/experiments/settingb_epoch_sweep/output
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from diagnose_sixclass_dist_metrics import (  # noqa: E402
    _load_metadata_rows, _pairwise_dist, extract_seed_embeddings,
)

SCORE_NAMES = ["official_-d1/r", "raw_-d1", "margin_(d2-d1)/d2", "knn_pred_k5"]


def _log(msg):
    print(msg, flush=True)


def compute_fast_scores(emb):
    """Compute the 4 fast candidate scores from embeddings (higher = more known)."""
    classes = [str(c) for c in emb["class_names"]]
    C = len(classes)
    P = np.asarray(emb["prototypes"], dtype=np.float64)
    radii = np.asarray(emb["radii"], dtype=np.float64)
    ztr = np.asarray(emb["z_train"], dtype=np.float64)
    tr_cls = np.asarray(emb["train_class"])

    def scores_for(z):
        D = _pairwise_dist(z, P)
        order = np.argsort(D, axis=1, kind="mergesort")
        pred = order[:, 0]
        d1 = D[np.arange(len(z)), pred]
        d2 = D[np.arange(len(z)), order[:, 1]]
        r_pred = radii[pred]
        s = {
            "official_-d1/r": -d1 / np.maximum(r_pred, 1e-8),
            "raw_-d1": -d1,
            "margin_(d2-d1)/d2": (d2 - d1) / np.maximum(d2, 1e-12),
            "knn_pred_k5": np.zeros(len(z), dtype=np.float64),
            "_pred_idx": pred,
        }
        Dtr = _pairwise_dist(z, ztr)
        for ci in range(C):
            rows_q = np.flatnonzero(pred == ci)
            if not len(rows_q):
                continue
            Dsub = np.sort(Dtr[rows_q][:, tr_cls == classes[ci]], axis=1, kind="mergesort")
            if Dsub.shape[1] == 0:
                # only reachable on degenerate subsets without any train row of this class
                s["knn_pred_k5"][rows_q] = -np.sort(Dtr[rows_q], axis=1)[:, 0]
            else:
                k_eff = min(5, Dsub.shape[1])
                s["knn_pred_k5"][rows_q] = -Dsub[:, :k_eff].mean(axis=1)
        return s
    return scores_for


def compute_train_prototypes_and_radii(z_train, train_cls, class_names, percentile=95.0):
    """Exact formula from register.PrototypeStore.register (mean proto, p95 radius)."""
    z64 = np.asarray(z_train, dtype=np.float64)
    protos, rads = [], []
    for c in class_names:
        zc = z64[np.asarray(train_cls) == str(c)]
        proto = zc.mean(axis=0)
        dists = np.linalg.norm(zc - proto, axis=1)
        rad = max(float(np.percentile(dists, percentile)), 1e-6) if len(dists) else 1e-6
        protos.append(proto)
        rads.append(rad)
    return np.stack(protos, axis=0).astype(np.float32), np.array(rads, dtype=np.float64)


def metrics_on_scores(k_sc, u_sc, v_sc, k_cls, u_cls):
    from sklearn.metrics import roc_auc_score, roc_curve

    def safe_auc(kp, up):
        if len(kp) == 0 or len(up) == 0:
            return float("nan")
        return float(roc_auc_score(np.r_[np.ones(len(kp)), np.zeros(len(up))],
                                   np.r_[kp, up]))

    def safe_mean(arr):
        return float(np.mean(arr)) if len(arr) else float("nan")

    if len(k_sc) and len(u_sc):
        fpr, tpr, thr = roc_curve(np.r_[np.ones(len(k_sc)), np.zeros(len(u_sc))],
                                  np.r_[k_sc, u_sc], drop_intermediate=False)
        idx = int(np.flatnonzero(tpr >= 0.95)[0])
        f95, thr95 = float(fpr[idx]), float(thr[idx])
    else:
        f95, thr95 = float("nan"), float("nan")
    vt = float(np.percentile(v_sc, 5)) if len(v_sc) else float("nan")
    hmd = u_sc[u_cls == "HMD"]
    xcj = u_sc[u_cls == "XCJ"]
    return {
        "AUROC": safe_auc(k_sc, u_sc),
        "FPR95": f95,
        "HMD_AUROC": safe_auc(k_sc, hmd),
        "XCJ_AUROC": safe_auc(k_sc, xcj),
        "HMD_FPR@thr95": safe_mean(hmd >= thr95),
        "XCJ_FPR@thr95": safe_mean(xcj >= thr95),
        "valThr_K_acc": safe_mean(k_sc >= vt),
        "valThr_UNK_FA": safe_mean(u_sc >= vt),
        "valThr_HMD_FA": safe_mean(hmd >= vt),
        "valThr_XCJ_FA": safe_mean(xcj >= vt),
    }


def read_epoch_val_metrics(run_dir):
    """Read model_selection_checkpoints/validation_metrics.jsonl (tolerates legacy \\n literal)."""
    p = Path(run_dir) / "model_selection_checkpoints" / "validation_metrics.jsonl"
    if not p.exists():
        return {}
    raw = p.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if len(lines) == 1 and "\\n" in raw:
        lines = raw.split("\\n")
    out = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ep = int(rec.get("epoch", -1))
        out[ep] = {
            "val_macro_f1": rec.get("macro_f1", float("nan")),
            "val_balanced_accuracy": rec.get("balanced_accuracy", float("nan")),
            "proxy_open_set": rec.get("open_set", float("nan")),
            "pseudo_unknown_auroc": rec.get("pseudo_unknown_auroc", float("nan")),
            "pseudo_unknown_fpr95": rec.get("pseudo_unknown_fpr95", float("nan")),
        }
    return out


def discover_runs(group_base):
    if "," in str(group_base):
        uniq, seen = [], set()
        for item in [x.strip() for x in str(group_base).split(",") if x.strip()]:
            p = Path(item)
            out_dir = p if (p / "final_model" / "model.pt").exists() else (p / "output")
            tag = out_dir.parent.name
            key = str(out_dir.resolve()) if out_dir.exists() else str(out_dir)
            if tag in seen:
                tag = f"{tag}_{len(seen) + 1}"
            seen.add(tag)
            uniq.append((tag, out_dir))
        return uniq
    base = Path(group_base)
    cands = []
    if (base / "output" / "final_model" / "model.pt").exists():
        cands.append((base.name, base / "output"))
    for out_dir in sorted(base.glob("*/output")):
        if (out_dir / "final_model" / "model.pt").exists():
            tag = str(out_dir.parent.relative_to(base))
            cands.append((tag, out_dir))
    seen, uniq = set(), []
    for tag, p in cands:
        if tag not in seen:
            seen.add(tag)
            uniq.append((tag, p))
    return uniq


def extract_checkpoint_emb(run_dir, ckpt_path, device, batch_size):
    """Reuse tested forward extractor and overwrite prototypes/radii for this checkpoint."""
    emb = extract_seed_embeddings(run_dir, device, batch_size, 0, ckpt_path=ckpt_path)
    class_names = [str(c) for c in emb["class_names"]]
    P, radii = compute_train_prototypes_and_radii(
        emb["z_train"], emb["train_class"], class_names)
    saved_P = np.asarray(emb["prototypes"], dtype=np.float32)
    emb["prototypes"] = P
    emb["radii"] = radii
    emb["train_proto_vs_saved_max_diff"] = float(np.max(np.abs(P - saved_P)))
    return emb


def evaluate_ckpt_emb(emb, k_classes_true_idx, A_classes):
    from sklearn.metrics import f1_score

    scores_fn = compute_fast_scores(emb)
    res = {}
    for label, z in [("known", emb["z_known"]), ("unknown", emb["z_unknown"]), ("val", emb["z_val"])]:
        res[label] = scores_fn(z)

    pred_true_idx = res["known"]["_pred_idx"]
    A_acc = float(np.mean(pred_true_idx == np.asarray(k_classes_true_idx)))
    A_macro_f1 = float(f1_score(np.asarray(k_classes_true_idx), pred_true_idx,
                                labels=list(range(len(A_classes))), average="macro",
                                zero_division=0))
    k_cls = np.asarray(emb["known_class"])
    u_cls = np.asarray(emb["unknown_class"])
    out = {}
    for sc in SCORE_NAMES:
        m = metrics_on_scores(res["known"][sc], res["unknown"][sc], res["val"][sc], k_cls, u_cls)
        m.update({"score": sc, "A_acc": A_acc, "A_macro_f1": A_macro_f1})
        out[sc] = m
    return out


# ─────────────────────────────────────────────────────────────
#  Pure offline selection & variance analysis (DataFrame based)
# ─────────────────────────────────────────────────────────────

def build_selection_rows(long_df):
    import pandas as pd

    rows = []
    for (group, run_id, score), sub in long_df.groupby(["group", "run_id", "score"], sort=False):
        ep_rows = sub[sub.is_final_saved == 0]
        final_rows = sub[sub.is_final_saved == 1]

        def emit(rule_name, row):
            r = row.to_dict()
            r["rule"] = rule_name
            rows.append(r)

        for _, r in final_rows.iterrows():
            emit("official_final_saved", r)

        if len(ep_rows):
            ep_valid = ep_rows.dropna(subset=["val_macro_f1"]).sort_values(
                ["val_macro_f1", "epoch"], ascending=[False, True], kind="mergesort")
            if len(ep_valid):
                emit("val_macro_f1_best", ep_valid.iloc[0])

            px = ep_rows.dropna(subset=["proxy_open_set"]).sort_values(
                ["proxy_open_set", "epoch"], ascending=[False, True], kind="mergesort")
            if len(px):
                emit("proxy_open_set_best", px.iloc[0])

            for target in (50, 100):
                fx = ep_rows[ep_rows.epoch == target]
                if len(fx):
                    emit(f"fixed_epoch_{target}", fx.iloc[0])

            auc_valid = ep_rows.dropna(subset=["AUROC"]).sort_values(
                "AUROC", ascending=False, kind="mergesort")
            if len(auc_valid):
                emit("oracle_max_AUROC_diag", auc_valid.iloc[0])
    return pd.DataFrame(rows)


def build_rule_summary(sel_df):
    import pandas as pd

    rows = []
    for (group, rule, score), sub in sel_df.groupby(["group", "rule", "score"], sort=False):
        rows.append({
            "group": group, "rule": rule, "score": score,
            "n_runs": len(sub),
            "A_acc_mean": sub.A_acc.mean(), "A_macro_f1_mean": sub.A_macro_f1.mean(),
            "AUROC_mean": sub.AUROC.mean(), "AUROC_std": sub.AUROC.std(ddof=1) if len(sub) > 1 else np.nan,
            "AUROC_min": sub.AUROC.min(), "AUROC_max": sub.AUROC.max(),
            "FPR95_mean": sub.FPR95.mean(), "FPR95_std": sub.FPR95.std(ddof=1) if len(sub) > 1 else np.nan,
            "FPR95_min": sub.FPR95.min(), "FPR95_max": sub.FPR95.max(),
            "valThr_K_acc_mean": sub.valThr_K_acc.mean(),
            "valThr_HMD_FA_mean": sub.valThr_HMD_FA.mean(),
            "valThr_XCJ_FA_mean": sub.valThr_XCJ_FA.mean(),
        })
    return pd.DataFrame(rows)


def build_variance_decomposition(long_df):
    import pandas as pd

    rows = []
    for (group, score), sub in long_df.groupby(["group", "score"], sort=False):
        ep = sub[(sub.is_final_saved == 0) & (sub.epoch >= 30) & (sub.epoch <= 100)]
        within_std, within_rng = [], []
        for _, r in ep.groupby("run_id"):
            if len(r) >= 2:
                within_std.append(r.AUROC.std(ddof=1))
                within_rng.append(r.AUROC.max() - r.AUROC.min())
        fin = sub[sub.is_final_saved == 1]
        ep50 = sub[(sub.is_final_saved == 0) & (sub.epoch == 50)]
        ep100 = sub[(sub.is_final_saved == 0) & (sub.epoch == 100)]
        r = {
            "group": group, "score": score,
            "n_runs": fin.run_id.nunique(),
            "within_run_AUROC_std_ep30_100_mean": float(np.mean(within_std)) if within_std else np.nan,
            "within_run_AUROC_range_ep30_100_mean": float(np.mean(within_rng)) if within_rng else np.nan,
            "within_run_FPR95_std_ep30_100_mean": float(np.mean(
                [g.FPR95.std(ddof=1) for _, g in ep.groupby("run_id") if len(g) >= 2])) if ep.run_id.nunique() else np.nan,
            "cross_run_AUROC_std_official_final": fin.AUROC.std(ddof=1) if len(fin) > 1 else np.nan,
            "cross_run_AUROC_std_fixed_ep50": ep50.AUROC.std(ddof=1) if len(ep50) > 1 else np.nan,
            "cross_run_AUROC_std_fixed_ep100": ep100.AUROC.std(ddof=1) if len(ep100) > 1 else np.nan,
            "cross_run_FPR95_std_official_final": fin.FPR95.std(ddof=1) if len(fin) > 1 else np.nan,
            "cross_run_FPR95_std_fixed_ep100": ep100.FPR95.std(ddof=1) if len(ep100) > 1 else np.nan,
        }
        rows.append(r)
    return pd.DataFrame(rows)


def build_same_seed_repeat_diff(long_df):
    import pandas as pd

    rows = []
    fin = long_df[long_df.is_final_saved == 1]
    for (group, score, seed), sub in fin.groupby(["group", "score", "seed"], sort=False):
        if sub.run_id.nunique() < 2:
            continue
        rows.append({
            "group": group, "score": score, "seed": int(seed), "n_repeats": int(sub.run_id.nunique()),
            "runs": ",".join(sorted(sub.run_id.astype(str).unique())),
            "AUROC_values": ",".join(f"{v:.4f}" for v in sub.AUROC.values),
            "AUROC_max_abs_diff": float(sub.AUROC.max() - sub.AUROC.min()),
            "FPR95_values": ",".join(f"{v:.4f}" for v in sub.FPR95.values),
            "FPR95_max_abs_diff": float(sub.FPR95.max() - sub.FPR95.min()),
            "A_acc_max_abs_diff": float(sub.A_acc.max() - sub.A_acc.min()),
        })
    return pd.DataFrame(rows)


def make_group_plots(long_df, group, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = long_df[long_df.group == group]
    ep = sub[(sub.is_final_saved == 0) & (sub.score == "official_-d1/r")]
    fin = sub[(sub.is_final_saved == 1) & (sub.score == "official_-d1/r")]
    if not len(ep):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    runs = sorted(ep.run_id.unique())
    cmap = plt.get_cmap("tab10")
    for i, run_id in enumerate(runs):
        r = ep[ep.run_id == run_id].sort_values("epoch")
        axes[0].plot(r.epoch, r.AUROC, marker="o", ms=3, color=cmap(i % 10), label=str(run_id))
        axes[1].plot(r.epoch, r.FPR95, marker="o", ms=3, color=cmap(i % 10), label=str(run_id))
        for ax in axes:
            ax.grid(alpha=0.3)
    # mark best_epoch of each run with star at its epoch curve value
    best_eps = sub[sub.is_final_saved == 1].groupby("run_id")["best_epoch"].first()
    for i, run_id in enumerate(runs):
        be = best_eps.get(run_id)
        r = ep[ep.run_id == run_id]
        hit = r[r.epoch == be]
        if len(hit):
            axes[0].scatter([be], [hit.AUROC.values[0]], marker="*", s=110, color=cmap(i % 10), zorder=5)
            axes[1].scatter([be], [hit.FPR95.values[0]], marker="*", s=110, color=cmap(i % 10), zorder=5)
    axes[0].set_title(f"{group}: official -d1/r AUROC vs epoch (star = official best_epoch)", fontsize=10)
    axes[1].set_title(f"{group}: FPR@95TPR vs epoch (lower is better)", fontsize=10)
    axes[0].set_xlabel("epoch")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(-0.02, 1.05)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_{group}_epoch_curves.png", dpi=150)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", action="append", required=True,
                   help="NAME=BASE_DIR where BASE_DIR contains */output runs (repeatable)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--reuse_embeddings", action="store_true",
                   help="skip forward and reuse cached embeddings/*.npz (no torch needed)")
    p.add_argument("--limit_runs", type=int, default=0, help="debug only: limit runs per group")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device is None and not args.reuse_embeddings:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    all_long = []
    sanity_rows = []

    for spec in args.group:
        if "=" not in spec:
            raise ValueError(f"--group expects NAME=BASE_DIR, got: {spec}")
        gname, gbase = spec.split("=", 1)
        gname = re.sub(r"[^A-Za-z0-9_.-]", "_", gname.strip())
        runs = discover_runs(gbase)
        if args.limit_runs and args.limit_runs > 0:
            runs = runs[:args.limit_runs]
        _log(f"Group {gname}: discovered {len(runs)} runs under {gbase}")

        for tag, run_dir in runs:
            safe_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", tag)
            run_id = f"{gname}__{safe_tag}"
            tm = json.loads((run_dir / "final_model" / "train_meta.json").read_text(encoding="utf-8"))
            rc = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
            seed = int(rc["args"].get("seed", 0) or 0)
            best_epoch = int(tm.get("best_epoch", 0) or 0)
            summary_path = run_dir / "evaluation_summary.json"
            official_summary = (json.loads(summary_path.read_text(encoding="utf-8"))
                                if summary_path.exists() else None)
            sb_off = official_summary["setting_b"] if official_summary else None

            ckpts = [("final_saved", int(best_epoch), 1, run_dir / "final_model" / "model.pt")]
            ck_dir = run_dir / "model_selection_checkpoints"
            for ep_pt in sorted(ck_dir.glob("epoch_*.pt")):
                try:
                    ep_num = int(ep_pt.stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                ckpts.append((f"epoch_{ep_num:04d}", ep_num, 0, ep_pt))

            val_map = read_epoch_val_metrics(run_dir)
            for ck_id, ep_num, is_fin, ck_pt in ckpts:
                cache_path = emb_dir / f"{run_id}__{ck_id}.npz"
                if args.reuse_embeddings and cache_path.exists():
                    with np.load(cache_path, allow_pickle=False) as zf:
                        emb = {k: zf[k] for k in zf.files}
                else:
                    _log(f"  [{run_id}] forward {ck_id} ...")
                    t0 = time.time()
                    emb = extract_checkpoint_emb(run_dir, ck_pt, device, args.batch_size)
                    np.savez_compressed(cache_path, **emb)
                    _log(f"    saved {cache_path.name} ({time.time() - t0:.1f}s)")

                A_classes_ck = [str(c) for c in emb["class_names"]]
                true_idx = np.array([A_classes_ck.index(str(c)) for c in emb["known_class"]])
                metric_by_score = evaluate_ckpt_emb(emb, true_idx, A_classes_ck)
                vinfo = val_map.get(int(ep_num), {})
                for sc, m in metric_by_score.items():
                    row = {
                        "group": gname, "run_id": run_id, "tag": tag, "seed": seed,
                        "ckpt_id": ck_id, "epoch": int(ep_num), "is_final_saved": is_fin,
                        "best_epoch": best_epoch,
                        "train_proto_vs_saved_max_diff": float(emb.get("train_proto_vs_saved_max_diff", 0.0)),
                        "val_macro_f1": float(vinfo.get("val_macro_f1", np.nan)),
                        "proxy_open_set": float(vinfo.get("proxy_open_set", np.nan)),
                        "pseudo_unknown_auroc": float(vinfo.get("pseudo_unknown_auroc", np.nan)),
                        "pseudo_unknown_fpr95": float(vinfo.get("pseudo_unknown_fpr95", np.nan)),
                        **m,
                    }
                    all_long.append(row)
                    if is_fin and sc == "official_-d1/r" and sb_off is not None:
                        sanity_rows.append({
                            "group": gname, "run_id": run_id,
                            "computed_AUROC": m["AUROC"], "official_AUROC": float(sb_off["auroc"]),
                            "abs_diff_AUROC": abs(m["AUROC"] - float(sb_off["auroc"])),
                            "computed_FPR95": m["FPR95"], "official_FPR95": float(sb_off["fpr95"]),
                            "abs_diff_FPR95": abs(m["FPR95"] - float(sb_off["fpr95"])),
                            "computed_A_acc": m["A_acc"],
                            "official_A_acc": float(official_summary["setting_a"]["accuracy"]),
                        })

    import pandas as pd
    long_df = pd.DataFrame(all_long)
    long_df.to_csv(out_dir / "checkpoint_metrics_long.csv", index=False)

    sel_df = build_selection_rows(long_df)
    sel_df.to_csv(out_dir / "selection_rule_picks_long.csv", index=False)
    rule_summary = build_rule_summary(sel_df)
    rule_summary.to_csv(out_dir / "selection_rule_summary.csv", index=False)
    vdec = build_variance_decomposition(long_df)
    vdec.to_csv(out_dir / "variance_decomposition.csv", index=False)
    rep = build_same_seed_repeat_diff(long_df)
    rep.to_csv(out_dir / "same_seed_repeat_diff.csv", index=False)
    s_df = pd.DataFrame(sanity_rows)
    s_df.to_csv(out_dir / "official_sanity_check.csv", index=False)

    for gname in sorted(long_df.group.unique()):
        make_group_plots(long_df, gname, out_dir)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 120)

    _log("\n=== Official sanity check (final_saved vs evaluation_summary) ===")
    _log(s_df.round(6).to_string(index=False))

    _log("\n=== Selection rules on official score -d1/r (cross-run summary) ===")
    off = rule_summary[rule_summary.score == "official_-d1/r"]
    cols = ["group", "rule", "n_runs", "A_acc_mean", "AUROC_mean", "AUROC_std", "AUROC_min", "AUROC_max",
            "FPR95_mean", "FPR95_std"]
    _log(off.sort_values(["group", "rule"])[cols].round(3).to_string(index=False))

    _log("\n=== Variance decomposition (official score -d1/r) ===")
    _log(vdec[vdec.score == "official_-d1/r"].round(3).to_string(index=False))

    if len(rep):
        _log("\n=== Same-seed repeated-run differences (final_saved) ===")
        _log(rep.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
