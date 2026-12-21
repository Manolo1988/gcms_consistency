"""统一评估 (五维度指标体系):
  1. 产品识别 (Setting A): Macro-F1, Accuracy, 跨批次 Δ
  2. 开放集 + 新品 (Setting B & C): AUROC, FPR@95TPR, N-shot Accuracy
  3. 一致性评分 (Setting A): AUROC(correct/wrong), Cohen's d
  4. 批次鲁棒性 (Setting A): 同产品内跨批次 MMD (主), Silhouette, 批次可预测性
  5. 可解释性: Grad-CAM (定性)
"""
import os
import copy
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    silhouette_score, roc_curve,
)
from sklearn.linear_model import LogisticRegression
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from register import PrototypeStore, register_from_loader


def _progress_enabled():
    """控制是否显示 tqdm 进度条。默认关闭，避免污染日志。"""
    return os.environ.get("GCMS_SHOW_PROGRESS", "0") == "1"


def _resolve_product_label_name_map(loader):
    """从 DataLoader/Subset 链路解析 product_label -> class_name 映射。"""
    ds = getattr(loader, "dataset", None)
    while ds is not None:
        enc = getattr(ds, "product_enc", None)
        if enc is not None and hasattr(enc, "classes_"):
            classes = list(enc.classes_)
            return {int(i): str(name) for i, name in enumerate(classes)}
        ds = getattr(ds, "dataset", None)
    return {}


def _resolve_batch_label_name_map(loader):
    """从 DataLoader/Subset 链路解析 batch_label -> batch_idx 映射。"""
    ds = getattr(loader, "dataset", None)
    while ds is not None:
        enc = getattr(ds, "batch_enc", None)
        if enc is not None and hasattr(enc, "classes_"):
            classes = list(enc.classes_)
            return {int(i): str(name) for i, name in enumerate(classes)}
        ds = getattr(ds, "dataset", None)
    return {}


def _resolve_sample_batch_name_map(loader):
    """从 DataLoader/Subset 链路解析 sample_id -> human-readable batch name。"""
    ds = getattr(loader, "dataset", None)
    while ds is not None:
        frame = getattr(ds, "df", None)
        if frame is not None and {"sample_id", "batch_name"}.issubset(frame.columns):
            return dict(zip(frame["sample_id"].astype(str),
                            frame["batch_name"].astype(str)))
        ds = getattr(ds, "dataset", None)
    return {}


# ═══════════════════════════════════════════════════════════
#  核心收集函数
# ═══════════════════════════════════════════════════════════

@torch.no_grad()
def collect_embeddings(model, loader, device):
    """收集所有样本的嵌入和元数据。"""
    model.eval()
    records = []

    for batch in tqdm(
        loader,
        desc="收集嵌入",
        leave=False,
        ncols=80,
        disable=not _progress_enabled(),
    ):
        x = batch["input"].to(device)
        z = model.encode(x)

        for i in range(x.size(0)):
            records.append({
                "sample_id": batch["sample_id"][i] if isinstance(batch["sample_id"], list) else batch["sample_id"],
                "true_product": batch["product"][i].item(),
                "batch_label": batch["batch"][i].item(),
                "z": z[i].cpu().numpy(),
            })
    return records


def _dump_records(records, path, tag=""):
    """把嵌入和 (产品, 批次名) 落盘, 供离线分析 (时间漂移探针 / 时间校正)。"""
    if not records:
        return
    try:
        np.savez(
            path,
            z=np.stack([np.asarray(r["z"], dtype=np.float32) for r in records]),
            product=np.array([
                str(r.get("true_class", r.get("true_product"))) for r in records
            ]),
            batch=np.array([
                str(r.get("batch_name", r.get("batch_label"))) for r in records
            ]),
            sample_id=np.array([str(r["sample_id"]) for r in records]),
        )
        print(f"  [Dump] {tag or 'records'} -> {Path(path).name} ({len(records)} 条)")
    except Exception as exc:  # 落盘失败不影响评估
        print(f"  [Dump] 写出失败 ({tag}): {exc}")


@torch.no_grad()
def collect_predictions(model, loader, proto_store, device, reject_factor=2.0):
    """收集所有样本的预测结果 (基于原型匹配)。"""
    model.eval()
    records = []
    label_name_map = _resolve_product_label_name_map(loader)
    batch_name_map = _resolve_batch_label_name_map(loader)
    sample_batch_name_map = _resolve_sample_batch_name_map(loader)

    for batch in tqdm(
        loader,
        desc="收集预测",
        leave=False,
        ncols=80,
        disable=not _progress_enabled(),
    ):
        x = batch["input"].to(device)
        z = model.encode(x)
        result = proto_store.predict(z, use_spherical=False)

        for i in range(x.size(0)):
            sample_id = (batch["sample_id"][i]
                         if isinstance(batch["sample_id"], list)
                         else batch["sample_id"])
            pred_idx = result["pred_idx"][i].item()
            score = result["scores"][i].item()
            base_score = result["base_scores"][i].item()
            margin_score = result["margin_scores"][i].item()
            min_dist = result["min_dists"][i].item()
            second_dist = result["second_dists"][i].item()
            pred_class_name = str(result["pred_class"][i])
            radius = float(proto_store.radii.get(pred_class_name, 1.0))
            true_label = batch["product"][i].item()
            true_class_name = label_name_map.get(int(true_label), str(int(true_label)))

            # 拒识判定
            is_known = proto_store.is_known(
                result["min_dists"][i:i+1],
                factor=reject_factor,
                pred_idx=result["pred_idx"][i:i+1],
                use_spherical=bool(result.get("use_spherical", True)),
            )[0]

            records.append({
                "sample_id": sample_id,
                "true_product": true_label,
                "true_class": true_class_name,
                "pred_product": pred_idx,
                "pred_class": pred_class_name,
                "consistency_score": score,
                "open_set_score": result["scores"][i].item(),
                "base_score": base_score,
                "margin_score": margin_score,
                "second_dist": second_dist,
                "radius_norm": float(min_dist / max(radius, 1e-8)),
                "min_dist": min_dist,
                "is_known": bool(is_known),
                "correct": pred_class_name == true_class_name,
                "z": z[i].cpu().numpy(),
                "batch_label": batch["batch"][i].item(),
                "batch_idx": batch_name_map.get(
                    int(batch["batch"][i].item()), str(batch["batch"][i].item())
                ),
                "batch_name": sample_batch_name_map.get(
                    str(sample_id), batch_name_map.get(
                        int(batch["batch"][i].item()), str(batch["batch"][i].item())
                    )
                ),
            })
    return records


def _apply_eval_exclusions(records, cfg, label="records"):
    """按 cfg.evaluate_exclude_products 剔除真值属于指定产品的预测记录。

    默认空元组时原样返回，不改变任何既有行为。剔除后 Setting A 的指标、
    逐批次统计、可视化以及 Setting B 的验证集阈值都会自动基于剩余产品重算。
    """
    exclude = tuple(str(p) for p in getattr(cfg, "evaluate_exclude_products", ()) or ())
    if not exclude:
        return records
    exclude_set = set(exclude)
    kept = [r for r in records if str(r.get("true_class", "")) not in exclude_set]
    if len(kept) != len(records):
        print(f"  [Eval-Exclude] {label}: {len(records)} -> {len(kept)} "
              f"(剔除真值为 {'/'.join(exclude)} 的样本)")
    return kept


def _maybe_drop_excluded_prototypes(proto_store, cfg):
    """按开关从原型库副本中移除被评估口径排除的产品。

    默认关闭，不改变既有行为；开启后只在本次评估内存中生效，不写回磁盘原型库，
    模型权重和训练过程完全不变。
    """
    if not bool(getattr(cfg, "evaluate_drop_excluded_prototypes", False)):
        return proto_store
    exclude = [str(p) for p in (getattr(cfg, "evaluate_exclude_products", ()) or ())]
    if not exclude:
        print("  [Eval-Exclude] evaluate_drop_excluded_prototypes=True 但 "
              "evaluate_exclude_products 为空，原型库保持不变")
        return proto_store
    present = [p for p in exclude if p in proto_store.class_names]
    if not present:
        print(f"  [Eval-Exclude] 原型库中没有被排除产品: {'/'.join(exclude)}，原型库保持不变")
        return proto_store
    reduced = proto_store.without_classes(present)
    print(f"  [Eval-Exclude] 已从原型库副本移除: {'/'.join(present)}; "
          f"剩余原型: {', '.join(reduced.class_names)}")
    return reduced


# ═══════════════════════════════════════════════════════════
#  指标组 1: 产品识别 (Setting A)
# ═══════════════════════════════════════════════════════════

def embedding_geometry_metrics(records, train_records, proto_store):
    """只读取现有嵌入/原始均值原型；不重归一化、不改变预测和拒识。"""
    names = [str(name) for name in proto_store.class_names]
    if len(names) < 2:
        return {"status": "unavailable", "reason": "至少需要两个注册原型"}
    vectors = []
    for name in names:
        value = proto_store.prototypes[name]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        vectors.append(np.asarray(value, dtype=np.float64))
    centers = np.stack(vectors)
    if centers.ndim != 2 or not np.isfinite(centers).all():
        raise ValueError("嵌入诊断要求有限的二维原型矩阵")
    name_to_index = {name: i for i, name in enumerate(names)}
    gaps = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    pair_rows = [{"product_a": a, "product_b": names[j], "distance": float(gaps[i, j])}
                 for i, a in enumerate(names) for j in range(i + 1, len(names))]
    tolerance = 1e-8

    def annotate(rows):
        for row in rows:
            name = str(row["true_class"])
            if name not in name_to_index:
                raise ValueError(f"嵌入诊断找不到真实产品原型: {name}")
            own = name_to_index[name]
            z = np.asarray(row["z"], dtype=np.float64)
            if z.shape != centers[own].shape or not np.isfinite(z).all():
                raise ValueError("样本嵌入与原型形状不一致或包含非有限值")
            distances = np.linalg.norm(centers - z, axis=1)
            rivals = distances.copy()
            rivals[own] = np.inf
            rival = int(rivals.argmin())
            gap = float(gaps[own, rival])
            direction = centers[rival] - centers[own]
            # 对当前最近异类原型：投影比>1等价于该异类比自身更近。
            projection = (float(2 * np.dot(z - centers[own], direction) / gap**2)
                          if gap > tolerance else None)
            nearest_gap = float(np.min(np.delete(gaps[own], own)))
            row.update({
                "d_own": float(distances[own]),
                "nearest_rival_class": names[rival],
                "d_rival": float(distances[rival]),
                "distance_margin": float(distances[rival] - distances[own]),
                "rival_prototype_gap": gap,
                "nearest_prototype_gap": nearest_gap,
                "d_own_over_half_nearest_gap": (
                    float(2 * distances[own] / nearest_gap) if nearest_gap > tolerance else None),
                "boundary_projection_ratio": projection,
                "boundary_crossed": bool(distances[rival] < distances[own] - tolerance),
                "boundary_tie": bool(abs(distances[rival] - distances[own]) <= tolerance),
            })

    annotate(train_records)
    annotate(records)
    # 训练集参照：整批留出，剩余同产品训练批次建中心，不使用测试嵌入。
    train_by_product = {}
    for row in train_records:
        train_by_product.setdefault(str(row["true_class"]), []).append(row)
    for rows in train_by_product.values():
        zs = np.stack([np.asarray(r["z"], dtype=np.float64) for r in rows])
        batches = np.array([str(r["batch_name"]) for r in rows])
        for batch in sorted(set(batches)):
            other = batches != batch
            center = zs[other].mean(axis=0) if other.any() else None
            for i in np.flatnonzero(~other):
                rows[i]["d_own_train_leave_batch_out"] = (
                    float(np.linalg.norm(zs[i] - center)) if center is not None else None)

    def stats(rows, field):
        values = [float(r[field]) for r in rows if r.get(field) is not None]
        return ({"mean": float(np.mean(values)), "median": float(np.median(values)),
                 "p90": float(np.percentile(values, 90))} if values else None)

    def summarize(rows):
        return {
            "n": len(rows), "correct": sum(bool(r["correct"]) for r in rows),
            "accuracy": float(np.mean([r["correct"] for r in rows])) if rows else None,
            "boundary_crossed_n": sum(bool(r["boundary_crossed"]) for r in rows),
            "boundary_crossed_rate": float(np.mean([r["boundary_crossed"] for r in rows])) if rows else None,
            "boundary_tie_n": sum(bool(r["boundary_tie"]) for r in rows),
            "prediction_geometry_disagreement_n": sum(
                not r["boundary_tie"] and bool(r["correct"]) == bool(r["boundary_crossed"])
                for r in rows),
            **{field: stats(rows, field) for field in (
                "d_own", "distance_margin", "boundary_projection_ratio",
                "d_own_over_half_nearest_gap")},
        }

    def group_row(rows, product, batch=None):
        ref = train_by_product.get(product, [])
        train_d = stats(ref, "d_own")
        train_loo = stats(ref, "d_own_train_leave_batch_out")
        d = stats(rows, "d_own")
        center = centers[name_to_index[product]]
        centroid = np.mean([r["z"] for r in rows], axis=0, dtype=np.float64)
        own = name_to_index[product]
        nearest_gap = float(np.min(np.delete(gaps[own], own)))
        return {
            "product": product, **({"batch_name": batch} if batch is not None else {}),
            **summarize(rows),
            "centroid_d_own": float(np.linalg.norm(centroid - center)),
            "nearest_prototype_gap": nearest_gap,
            "train_reference_n": len(ref),
            "train_d_own": train_d, "train_leave_batch_out_d_own": train_loo,
            "d_own_over_train_mean": (d["mean"] / train_d["mean"]
                                      if train_d and train_d["mean"] > tolerance else None),
            "d_own_over_train_leave_batch_out_mean": (
                d["mean"] / train_loo["mean"] if train_loo and train_loo["mean"] > tolerance else None),
        }

    products, batches = [], []
    for product in sorted({str(r["true_class"]) for r in records}):
        rows = [r for r in records if str(r["true_class"]) == product]
        products.append(group_row(rows, product))
        for batch in sorted({str(r["batch_name"]) for r in rows}):
            batches.append(group_row([r for r in rows if str(r["batch_name"]) == batch], product, batch))
    return {
        "status": "ok", "distance": "euclidean_raw_mean_prototypes",
        "boundary_tolerance": tolerance, "prototype_classes": names,
        "train_reference": "无增强训练样本；留一批参照排除整个同产品批次；单批产品不可计算",
        "boundary_definition": "d_rival < d_own - tolerance；distance_margin>0安全；projection_ratio>1越界；径向半间距比不代表越界",
        "overall": summarize(records), "train_overall": summarize(train_records),
        "per_product": products, "per_product_batch": batches,
        "prototype_distances": pair_rows,
    }


def product_identification_metrics(records, train_records=None):
    """
    Macro-F1, Accuracy, 跨批次准确率差 Δ。
    train_records: 训练集预测 (用于计算同批次准确率)。
    """
    use_class_names = all(
        ("true_class" in r and "pred_class" in r)
        for r in records
    )
    if use_class_names:
        y_true = [str(r["true_class"]) for r in records]
        y_pred = [str(r["pred_class"]) for r in records]
    else:
        y_true = [r["true_product"] for r in records]
        y_pred = [r["pred_product"] for r in records]

    # 评估标签空间以"真值中出现过的类"为准。被 evaluate_exclude_products 剔除的产品
    # 不应再以空类身份占据 macro 平均的分母，也不应出现在混淆矩阵里。
    eval_labels = sorted(set(y_true))
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=eval_labels,
                             average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "confusion": confusion_matrix(y_true, y_pred, labels=eval_labels).tolist(),
        "report": classification_report(y_true, y_pred, labels=eval_labels,
                                        zero_division=0),
    }

    if train_records is not None:
        train_use_class_names = all(
            ("true_class" in r and "pred_class" in r)
            for r in train_records
        )
        if train_use_class_names:
            y_true_train = [str(r["true_class"]) for r in train_records]
            y_pred_train = [str(r["pred_class"]) for r in train_records]
        else:
            y_true_train = [r["true_product"] for r in train_records]
            y_pred_train = [r["pred_product"] for r in train_records]
        acc_same = accuracy_score(y_true_train, y_pred_train)
        metrics["cross_batch_gap"] = acc_same - metrics["accuracy"]

    return metrics


# ═══════════════════════════════════════════════════════════
#  指标组 3: 一致性评分 (Setting A)
# ═══════════════════════════════════════════════════════════

def consistency_scoring_metrics(records):
    """AUROC (correct vs incorrect), Cohen's d。"""
    correct = np.array([r["correct"] for r in records])
    scores = np.array([r["consistency_score"] for r in records])
    is_known = np.array([r["is_known"] for r in records])

    result = {
        "accept_rate": float(is_known.sum() / max(len(records), 1)),
    }

    if len(np.unique(correct)) > 1:
        result["AUROC_correct"] = float(roc_auc_score(correct.astype(int), scores))

        # Cohen's d: 正确预测 vs 错误预测的分数分离度
        s_correct = scores[correct]
        s_wrong = scores[~correct]
        pooled_std = np.sqrt(
            (s_correct.var() * max(len(s_correct)-1, 0) +
             s_wrong.var() * max(len(s_wrong)-1, 0))
            / max(len(s_correct) + len(s_wrong) - 2, 1)
        )
        result["cohens_d"] = float(
            (s_correct.mean() - s_wrong.mean()) / max(pooled_std, 1e-8)
        )
    else:
        result["AUROC_correct"] = np.nan
        result["cohens_d"] = np.nan

    return result


# ═══════════════════════════════════════════════════════════
#  指标组 4: 批次鲁棒性 (Setting A)
# ═══════════════════════════════════════════════════════════

def _rbf_mmd2(X, Y, gamma):
    """无偏 MMD² 估计 (RBF 核, 排除对角项)。

    MMD² = E[k(x,x')] + E[k(y,y')] - 2·E[k(x,y)]
    两组同分布时接近 0; 分布不同时为正, 越大差异越大。
    """
    def _k(A, B):
        aa = (A * A).sum(axis=1)[:, None]
        bb = (B * B).sum(axis=1)[None, :]
        d2 = np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)
        return np.exp(-gamma * d2)

    n, m = X.shape[0], Y.shape[0]
    if n < 2 or m < 2:
        return np.nan
    Kxx = _k(X, X)
    np.fill_diagonal(Kxx, 0.0)
    Kyy = _k(Y, Y)
    np.fill_diagonal(Kyy, 0.0)
    Kxy = _k(X, Y)
    return float(
        Kxx.sum() / (n * (n - 1))
        + Kyy.sum() / (m * (m - 1))
        - 2.0 * Kxy.mean()
    )


def mmd_batch_metrics(records, n_perm=200, seed=42, min_group=4):
    """批次效应量化: 只在同一产品内部比较不同批次。

    为什么必须按产品分层:
      各批次测到的「产品构成」并不相同 (本项目 20260313 只有 HRY, 20240308 有
      6 个产品)。如果直接跨批次比整个集合, MMD 里混进的是「产品组成不同」而不是
      「同一样品在不同批次漂了」。所以每次只拿同一个产品、两个不同批次来比。

    主指标 (展示值 = sqrt(MMD²), 0 表示两组分布一致):
      mmd_batch_mean    : 各产品跨批次 MMD 的平均 (每产品先对自己的批次对平均,
                          再对产品等权平均)。越低越好。
      mmd_batch_max     : 最差产品的值; mmd_batch_argmax 给出它是谁。
      mmd_per_product   : 每个产品各自的 MMD (只看 ≥2 个批次的产品)。
      mmd_null_q95      : 「无批次效应」时 MMD 的 95% 上限 (判别刻度);
                          观测值明显大于它才算真的有批次效应。
      mmd_z_strat       : 分层置换检验 z 分数。零分布 = 在每个产品内部随机打乱
                          「样本属于哪个批次」, 保持每个 (产品,批次) 样本数不变。
                          注意: 256 维嵌入 + 20 个批次对, 统计功效极高, 只要存在
                          肉眼可见的漂移 z 就会很大; 判断「有多大」请看
                          mmd_batch_mean / mmd_per_product, 而不是看 z。
      mmd_p_strat       : 上述检验 p 值 (整体有没有批次效应)。
      mmd_p_max         : 针对「最差产品」统计量的 p 值 (有没有某个产品特别漂)。

    核带宽: 每个产品用「自己各批次内部」两两距离的中位数 —— 即该产品自身的
    噪声尺度。这样 MMD 的单位是「该产品自己的噪声标准差」, 本身更分散的产品
    不会被算得更严重, 产品之间也可直接横向比较。
    """
    result = {
        "mmd_batch_mean": np.nan,
        "mmd_batch_max": np.nan,
        "mmd_batch_argmax": "",
        "mmd_batch_min": np.nan,
        "mmd_batch_argmin": "",
        "mmd_n_products": 0,
        "mmd_n_pairs": 0,
        "mmd_z_strat": np.nan,
        "mmd_p_strat": np.nan,
        "mmd_p_max": np.nan,
        "mmd_null_mean": np.nan,
        "mmd_null_std": np.nan,
        "mmd_null_q95": np.nan,
        "mmd_n_perm": 0,
        "mmd_per_product": {},
        "mmd_pairs_per_product": {},
        "mmd_unevaluable_products": [],
        "dist_ratio_mean": np.nan,
        "dist_ratio_per_product": {},
    }
    if not records:
        return result

    try:
        zs = np.stack([np.asarray(r["z"], dtype=np.float64) for r in records])
    except (KeyError, ValueError):
        return result
    if zs.ndim != 2 or zs.shape[0] < 4:
        return result

    groups = np.array([
        str(r.get("batch_name", r.get("batch_label", -1))) for r in records
    ])
    prods = np.array([
        str(r.get("true_class", r.get("true_product", -1))) for r in records
    ])
    if len(set(groups)) < 2:
        return result

    rng = np.random.default_rng(seed)

    # ── 核带宽: 每个产品用「自己批内」两两距离的中位数 (该产品自身的噪声尺度) ──
    #    这样 MMD 的单位是「该产品自己的噪声标准差」, 本身很散的产品不会被算得更严重。
    def _cell_d2(sel):
        idx = np.where(sel)[0]
        if idx.size < 3:
            return None
        if idx.size > 64:
            idx = rng.choice(idx, 64, replace=False)
        X = zs[idx]
        aa = (X * X).sum(axis=1)[:, None]
        dd = np.maximum(aa + aa.T - 2.0 * (X @ X.T), 0.0)
        return dd[np.triu_indices(idx.size, 1)]

    gamma_by_product, all_cell_d2 = {}, []
    for p in sorted(set(prods)):
        parts = []
        for g in sorted(set(groups)):
            v = _cell_d2((prods == p) & (groups == g))
            if v is not None:
                parts.append(v)
        if parts:
            pool = np.concatenate(parts)
            pool = pool[pool > 1e-12]
            if pool.size:
                gamma_by_product[p] = 1.0 / (2.0 * float(np.median(pool)) + 1e-12)
                all_cell_d2.append(pool)
    if all_cell_d2:
        pool_all = np.concatenate(all_cell_d2)
        default_gamma = 1.0 / (2.0 * float(np.median(pool_all)) + 1e-12)
    else:
        # 兜底: 用全体两两距离中位数
        sub = zs if zs.shape[0] <= 600 else zs[rng.choice(zs.shape[0], 600, replace=False)]
        aa = (sub * sub).sum(axis=1)[:, None]
        d2 = np.maximum(aa + aa.T - 2.0 * (sub @ sub.T), 0.0)
        pos = d2[d2 > 1e-12]
        default_gamma = 1.0 / (2.0 * float(np.median(pos)) + 1e-12) if pos.size else 1.0
    result["mmd_kernel_sigma"] = {
        str(p): float(np.sqrt(0.5 / g)) for p, g in gamma_by_product.items()
    }

    # ── 无核宽版本: 跨批平均距离 / 批内平均距离 (同一产品内部) ──
    #    MMD 的核宽 sigma 是用模型自己的嵌入估的, 表征整体缩放时 sigma 跟着变,
    #    跨模型不可比。这个比值把批内距离当尺子放在分母, 只用同一空间里的距离
    #    相除, 因而跨模型可比: 1.0 = 两批分不开, 2.0 = 跨批距离是批内的两倍。
    def _mean_dist(X, Y, exclude_self=False):
        aa = (X * X).sum(axis=1)[:, None]
        bb = (Y * Y).sum(axis=1)[None, :]
        d = np.sqrt(np.maximum(aa + bb - 2.0 * (X @ Y.T), 0.0))
        if exclude_self:
            n = d.shape[0]
            if n < 2:
                return np.nan
            return float(d[~np.eye(n, dtype=bool)].mean())
        return float(d.mean())

    _cap = 48
    ratio_per_product = {}
    for p in sorted(set(prods)):
        pm = prods == p
        bl = [g for g in sorted(set(groups[pm]))
              if int((pm & (groups == g)).sum()) >= min_group]
        if len(bl) < 2:
            continue
        sets = {}
        for g in bl:
            idx = np.where(pm & (groups == g))[0]
            if idx.size > _cap:
                idx = rng.choice(idx, _cap, replace=False)
            sets[g] = zs[idx]
        within = [_mean_dist(sets[g], sets[g], exclude_self=True) for g in bl]
        across = [_mean_dist(sets[bl[i]], sets[bl[j]])
                  for i in range(len(bl)) for j in range(i + 1, len(bl))]
        within = [v for v in within if v == v]
        across = [v for v in across if v == v]
        if within and across and float(np.mean(within)) > 1e-12:
            ratio_per_product[str(p)] = float(
                np.mean(across) / np.mean(within)
            )
    result["dist_ratio_per_product"] = ratio_per_product
    result["dist_ratio_mean"] = (
        float(np.mean(list(ratio_per_product.values())))
        if ratio_per_product else np.nan
    )

    def _product_pairs(p, g_arr):
        """该产品在 g_arr 标注下的所有跨批次 MMD² (跳过样本数不足的批次)。

        保留原始值 (无偏估计可以是负数, 不在此处截断), 这样置换检验的统计量
        仍然无偏; 只在展示时开方。
        """
        pm = (prods == p)
        vals = []
        if pm.sum() < 2 * min_group:
            return vals
        gamma = gamma_by_product.get(p, default_gamma)
        batches = sorted(set(g_arr[pm]))
        for i in range(len(batches)):
            if (pm & (g_arr == batches[i])).sum() < min_group:
                continue
            for j in range(i + 1, len(batches)):
                if (pm & (g_arr == batches[j])).sum() < min_group:
                    continue
                X = zs[pm & (g_arr == batches[i])]
                Y = zs[pm & (g_arr == batches[j])]
                v = _rbf_mmd2(X, Y, gamma)
                if not np.isnan(v):
                    vals.append(float(v))
        return vals

    def _mean_m2(vals):
        """多个 MMD² 的均值 —— 检验统计量本身 (无偏, 可为负, 不截断)。"""
        return float(np.mean(vals)) if vals else np.nan

    def _mmd(v):
        """把 MMD² 开方成可直接比较的距离; 负值截到 0。"""
        return float(np.sqrt(v)) if (v is not None and v > 0) else 0.0

    # ── 实测: 每个产品一个 MMD² (检验与展示都用它, 展示时开方) ──
    m2_per_product, pairs_per_product, unevaluable = {}, {}, []
    for p in sorted(set(prods)):
        vals = _product_pairs(p, groups)
        pairs_per_product[str(p)] = int(len(vals))
        if not vals:
            unevaluable.append(str(p))
            continue
        m2_per_product[str(p)] = _mean_m2(vals)

    result["mmd_pairs_per_product"] = pairs_per_product
    result["mmd_unevaluable_products"] = [str(p) for p in unevaluable]
    if not m2_per_product:
        return result

    obs_m2 = np.array(list(m2_per_product.values()), dtype=np.float64)
    stat_mean = float(obs_m2.mean())      # 检验统计量 1: 各产品 MMD² 平均
    stat_max = float(obs_m2.max())        # 检验统计量 2: 最差产品的 MMD²
    argmax = max(m2_per_product, key=lambda k: m2_per_product[k])
    argmin = min(m2_per_product, key=lambda k: m2_per_product[k])

    result["mmd_per_product"] = {k: _mmd(v) for k, v in m2_per_product.items()}
    result["mmd_batch_mean"] = _mmd(stat_mean)
    result["mmd_batch_max"] = _mmd(stat_max)
    result["mmd_batch_argmax"] = str(argmax)
    result["mmd_batch_min"] = _mmd(float(obs_m2.min()))
    result["mmd_batch_argmin"] = str(argmin)
    result["mmd_n_products"] = int(len(m2_per_product))
    result["mmd_n_pairs"] = int(sum(pairs_per_product.values()))

    # ── 分层置换检验: 产品内部随机打乱批次归属, 保持 (产品,批次) 样本数不变 ──
    if n_perm > 0:
        prod_idx = {p: np.where(prods == p)[0] for p in sorted(set(prods))}
        null_mean, null_max = [], []
        for _ in range(int(n_perm)):
            g_perm = groups.copy()
            for p, idx in prod_idx.items():
                if idx.size < 2:
                    continue
                g_perm[idx] = groups[idx][rng.permutation(idx.size)]
            vals = {}
            for p in prod_idx:
                vv = _product_pairs(p, g_perm)
                if vv:
                    vals[str(p)] = _mean_m2(vv)
            if vals:
                null_mean.append(float(np.mean(list(vals.values()))))
                null_max.append(float(np.max(list(vals.values()))))
        if null_mean:
            nm, ns = float(np.mean(null_mean)), float(np.std(null_mean))
            result["mmd_null_mean"] = nm
            result["mmd_null_std"] = ns
            result["mmd_null_q95"] = _mmd(float(np.percentile(null_mean, 95)))
            result["mmd_n_perm"] = int(len(null_mean))
            if ns > 1e-12:
                result["mmd_z_strat"] = float((stat_mean - nm) / ns)
            result["mmd_p_strat"] = float(
                (sum(1 for v in null_mean if v >= stat_mean) + 1)
                / (len(null_mean) + 1)
            )
            result["mmd_p_max"] = float(
                (sum(1 for v in null_max if v >= stat_max) + 1)
                / (len(null_max) + 1)
            )

    return result


def batch_robustness_metrics(records, dump_path=None):
    """批次鲁棒性指标。

    dump_path: 可选, 给出 .npz 路径时把嵌入和 (产品, 批次) 标签落盘,
               供离线分析 (比如时间漂移探针) 复用, 不影响指标计算。
    """
    zs = np.stack([r["z"] for r in records])
    product_labels = np.array([r["true_product"] for r in records])
    batch_labels = np.array([r["batch_label"] for r in records])

    result = {}

    # Silhouette Score (按产品 — 应该高)
    if len(np.unique(product_labels)) > 1 and len(zs) > len(np.unique(product_labels)):
        result["silhouette_product"] = float(
            silhouette_score(zs, product_labels, sample_size=min(len(zs), 2000))
        )
    else:
        result["silhouette_product"] = np.nan

    # Silhouette Score (按批次 — 应该低, 代表批次信息被消除)
    if len(np.unique(batch_labels)) > 1 and len(zs) > len(np.unique(batch_labels)):
        result["silhouette_batch"] = float(
            silhouette_score(zs, batch_labels, sample_size=min(len(zs), 2000))
        )
    else:
        result["silhouette_batch"] = np.nan

    # 批次可预测性 (用嵌入预测批次标签的准确率 — 越低越好)
    if len(np.unique(batch_labels)) > 1 and len(zs) > 10:
        clf = LogisticRegression(max_iter=500, solver="lbfgs",
                                 random_state=42)
        clf.fit(zs, batch_labels)
        batch_pred_acc = clf.score(zs, batch_labels)
        result["batch_predictability"] = float(batch_pred_acc)
    else:
        result["batch_predictability"] = np.nan

    # 批次效应量化 (Niu et al. 2022): 跨批次 MMD / 批次内 MMD 下界
    result.update(mmd_batch_metrics(records))

    if dump_path is not None:
        _dump_records(records, dump_path, tag="Setting A")

    return result


# ═══════════════════════════════════════════════════════════
#  指标组 2: 开放集 + 新品 (Setting B & C)
# ═══════════════════════════════════════════════════════════

def open_set_metrics(known_records, unknown_records):
    """
    开集评估: 已知类 vs 未知类的分离度。
    返回 AUROC 和 FPR@95TPR。
    """
    known_scores = np.array([
        r.get("open_set_score", r.get("consistency_score", 0.0))
        for r in known_records
    ])
    unknown_scores = np.array([
        r.get("open_set_score", r.get("consistency_score", 0.0))
        for r in unknown_records
    ])

    # 标签: 1=已知, 0=未知
    labels = np.concatenate([np.ones(len(known_scores)),
                             np.zeros(len(unknown_scores))])
    scores = np.concatenate([known_scores, unknown_scores])

    result = {}
    if len(np.unique(labels)) > 1:
        result["open_set_AUROC"] = float(roc_auc_score(labels, scores))

        # FPR@95TPR
        fpr, tpr, thresholds = roc_curve(labels, scores)
        idx_95 = np.searchsorted(tpr, 0.95)
        result["FPR_at_95TPR"] = float(fpr[min(idx_95, len(fpr) - 1)])
    else:
        result["open_set_AUROC"] = float(np.nan)
        result["FPR_at_95TPR"] = float(np.nan)

    result["known_score_mean"] = float(known_scores.mean()) if len(known_scores) else float(np.nan)
    result["unknown_score_mean"] = float(unknown_scores.mean()) if len(unknown_scores) else float(np.nan)
    return result


def _open_set_roc_point(known_scores, unknown_scores):
    """已知 vs 未知的 AUROC、FPR@95TPR 以及 95% TPR 诊断阈值。"""
    known = np.asarray(known_scores, dtype=np.float64)
    unknown = np.asarray(unknown_scores, dtype=np.float64)
    empty = {
        "AUROC": float("nan"), "FPR95": float("nan"),
        "threshold": float("nan"), "TPR": float("nan"), "FPR": float("nan"),
    }
    if len(known) == 0 or len(unknown) == 0:
        return empty
    labels = np.concatenate([np.ones(len(known)), np.zeros(len(unknown))])
    scores = np.concatenate([known, unknown])
    if len(np.unique(labels)) <= 1 or not np.isfinite(scores).all():
        return empty
    auroc = float(roc_auc_score(labels, scores))
    fpr, tpr, thresholds = roc_curve(labels, scores)
    idx_95 = min(int(np.searchsorted(tpr, 0.95)), len(fpr) - 1)
    return {
        "AUROC": auroc,
        "FPR95": float(fpr[idx_95]),
        "threshold": float(thresholds[idx_95]),
        "TPR": float(tpr[idx_95]),
        "FPR": float(fpr[idx_95]),
    }


def _score_summary(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _mean_finite(values):
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def open_set_breakdown(known_records, unknown_records,
                       score_key="open_set_score", threshold=None,
                       threshold_source=None, seed=42,
                       n_balanced_repeats=200):
    """Setting B 细分诊断: 逐产品/逐批次 TPR 与未知误收率、宏平均 FPR95。

    - threshold 为 None 时，用合并已知集 ROC 上 TPR 首次 >=95% 的诊断阈值；
      冻结协议会传入验证集已知样本第 5 百分位阈值。
    - 逐产品/逐批次的 accept_rate 统一用该阈值判断 score >= threshold。
    - 宏平均: 每个已知产品分别与全部未知比一次 ROC，再对产品等权平均；
      另有类别均衡抽样(每个已知类抽相同数量)的合并 FPR95 作为对照。
    """
    known_scores = np.asarray([r.get(score_key, 0.0) for r in known_records],
                              dtype=np.float64)
    unknown_scores = np.asarray([r.get(score_key, 0.0) for r in unknown_records],
                                dtype=np.float64)
    pooled = _open_set_roc_point(known_scores, unknown_scores)
    if threshold is None:
        threshold = pooled["threshold"]
        threshold_source = threshold_source or "pooled_known_95pct_roc"
    threshold = float(threshold)
    threshold_source = threshold_source or "provided"

    def group_key(record, fields):
        return tuple(str(record.get(f, "")) for f in fields)

    def record_group_rows(records, scores, fields, is_unknown):
        buckets = {}
        for i, record in enumerate(records):
            buckets.setdefault(group_key(record, fields), []).append(i)
        rows = []
        for key in sorted(buckets):
            idx = buckets[key]
            s = scores[idx]
            group_records = [records[i] for i in idx]
            row = {f: key[j] for j, f in enumerate(fields)}
            row["n"] = int(len(idx))
            if is_unknown:
                row["false_accept_rate"] = float(np.mean(s >= threshold))
                row["accepted_n"] = int(np.sum(s >= threshold))
                pred_counts = {}
                for r in group_records:
                    pred = str(r.get("pred_class", ""))
                    pred_counts[pred] = pred_counts.get(pred, 0) + 1
                row["pred_class_counts"] = dict(
                    sorted(pred_counts.items(), key=lambda kv: (-kv[1], kv[0])))
                if pred_counts:
                    top_pred = max(pred_counts, key=lambda k: (pred_counts[k], k))
                    row["top_pred_class"] = top_pred
                    row["top_pred_share"] = float(pred_counts[top_pred] / len(idx))
            else:
                row["accept_rate"] = float(np.mean(s >= threshold))
                row["rejected_n"] = int(np.sum(s < threshold))
                if all("correct" in r for r in group_records):
                    row["accuracy"] = float(np.mean([bool(r["correct"]) for r in group_records]))
            row["score"] = _score_summary(s)
            for extra in ("base_score", "margin_score"):
                if group_records and all(extra in r for r in group_records):
                    row[f"{extra}_mean"] = float(np.mean(
                        [float(r[extra]) for r in group_records]))
            rows.append(row)
        return rows

    known_per_product = record_group_rows(
        known_records, known_scores, ("true_class",), is_unknown=False)
    unknown_per_product = record_group_rows(
        unknown_records, unknown_scores, ("true_class",), is_unknown=True)
    known_per_batch = record_group_rows(
        known_records, known_scores, ("true_class", "batch_name"), is_unknown=False)
    unknown_per_batch = record_group_rows(
        unknown_records, unknown_scores, ("true_class", "batch_name"), is_unknown=True)

    # 每个已知产品单独 vs 全部未知
    per_known_roc = []
    for row in known_per_product:
        product = row["true_class"]
        mask = np.array([str(r.get("true_class", "")) == product for r in known_records])
        point = _open_set_roc_point(known_scores[mask], unknown_scores)
        per_known_roc.append({
            "product": product, "n_known": int(mask.sum()),
            "n_unknown": int(len(unknown_scores)),
            "AUROC": point["AUROC"], "FPR95": point["FPR95"],
        })

    # 全部已知 vs 每个未知产品单独
    per_unknown_roc = []
    for row in unknown_per_product:
        product = row["true_class"]
        mask = np.array([str(r.get("true_class", "")) == product for r in unknown_records])
        point = _open_set_roc_point(known_scores, unknown_scores[mask])
        per_unknown_roc.append({
            "unknown_product": product, "n_unknown": int(mask.sum()),
            "n_known": int(len(known_scores)),
            "AUROC": point["AUROC"], "FPR95": point["FPR95"],
        })

    macro = {
        "known_product_mean_AUROC": _mean_finite([r["AUROC"] for r in per_known_roc]),
        "known_product_mean_FPR95": _mean_finite([r["FPR95"] for r in per_known_roc]),
        "unknown_product_mean_AUROC": _mean_finite([r["AUROC"] for r in per_unknown_roc]),
        "unknown_product_mean_FPR95": _mean_finite([r["FPR95"] for r in per_unknown_roc]),
        "known_product_macro_accept_rate": _mean_finite(
            [r["accept_rate"] for r in known_per_product]),
        "unknown_product_macro_false_accept_rate": _mean_finite(
            [r["false_accept_rate"] for r in unknown_per_product]),
    }

    # 类别均衡对照: 每个已知类抽相同数量，重复 n_balanced_repeats 次
    class_balanced = {}
    product_indices = {}
    for product in sorted({str(r.get("true_class", "")) for r in known_records}):
        product_indices[product] = np.array(
            [i for i, r in enumerate(known_records)
             if str(r.get("true_class", "")) == product], dtype=np.int64)
    if product_indices and len(unknown_scores) > 0 and n_balanced_repeats > 0:
        min_per_class = min(len(idx) for idx in product_indices.values())
        if min_per_class > 0:
            rng = np.random.default_rng(int(seed))
            aurocs, fpr95s = [], []
            for _ in range(int(n_balanced_repeats)):
                chosen = np.concatenate([
                    rng.choice(idx, size=min_per_class, replace=False)
                    for idx in product_indices.values()
                ])
                point = _open_set_roc_point(known_scores[chosen], unknown_scores)
                aurocs.append(point["AUROC"])
                fpr95s.append(point["FPR95"])
            aurocs = np.asarray(aurocs, dtype=np.float64)
            fpr95s = np.asarray(fpr95s, dtype=np.float64)
            class_balanced = {
                "n_per_class": int(min_per_class),
                "n_known_per_repeat": int(min_per_class * len(product_indices)),
                "n_unknown": int(len(unknown_scores)),
                "repeats": int(n_balanced_repeats),
                "seed": int(seed),
                "AUROC_mean": float(np.nanmean(aurocs)),
                "AUROC_std": float(np.nanstd(aurocs)),
                "FPR95_mean": float(np.nanmean(fpr95s)),
                "FPR95_std": float(np.nanstd(fpr95s)),
                "FPR95_p05": float(np.nanpercentile(fpr95s, 5)),
                "FPR95_p95": float(np.nanpercentile(fpr95s, 95)),
            }

    return {
        "score_key": score_key,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "known_n": int(len(known_records)),
        "unknown_n": int(len(unknown_records)),
        "pooled": pooled,
        "known_per_product": known_per_product,
        "unknown_per_product": unknown_per_product,
        "known_per_batch": known_per_batch,
        "unknown_per_batch": unknown_per_batch,
        "per_known_product_vs_all_unknown": per_known_roc,
        "per_unknown_product_vs_all_known": per_unknown_roc,
        "macro": macro,
        "class_balanced_pooled": class_balanced,
    }


def _print_setting_b_breakdown(breakdown):
    """打印 Setting B 细分诊断的紧凑摘要(完整明细保存在 evaluation_summary.json)。"""
    if not breakdown:
        return
    print(f"  [Breakdown] threshold={breakdown['threshold']:.5f} "
          f"({breakdown['threshold_source']})")
    print("  Known by product (accept@thr / acc / score_mean / margin_mean):")
    for row in breakdown["known_per_product"]:
        acc_text = f"{row['accuracy']:.3f}" if "accuracy" in row else "n/a"
        margin_text = (f"{row['margin_score_mean']:.3f}"
                       if "margin_score_mean" in row else "n/a")
        print(f"    {row['true_class']}: n={row['n']}, TPR={row['accept_rate']:.3f}, "
              f"acc={acc_text}, score={row['score']['mean']:.3f}, margin={margin_text}")
    print("  Unknown by product (FAR@thr / score_mean / top pred):")
    for row in breakdown["unknown_per_product"]:
        top_text = (f"{row.get('top_pred_class', '')}({row.get('top_pred_share', 0):.2f})")
        print(f"    {row['true_class']}: n={row['n']}, FAR={row['false_accept_rate']:.3f}, "
              f"score={row['score']['mean']:.3f}, top={top_text}")
    bad_known = [row for row in breakdown["known_per_batch"]
                 if row["accept_rate"] < 0.95]
    if bad_known:
        bad_known = sorted(bad_known, key=lambda r: (r["accept_rate"], r["true_class"],
                                                     r["batch_name"]))[:15]
        print("  Known batches with TPR<0.95 (worst first):")
        for row in bad_known:
            acc_text = f"{row['accuracy']:.3f}" if "accuracy" in row else "n/a"
            print(f"    {row['true_class']}/{row['batch_name']}: n={row['n']}, "
                  f"TPR={row['accept_rate']:.3f}, acc={acc_text}, "
                  f"score={row['score']['mean']:.3f}")
    bad_unknown = [row for row in breakdown["unknown_per_batch"]
                   if row["false_accept_rate"] >= 0.5]
    if bad_unknown:
        bad_unknown = sorted(bad_unknown,
                             key=lambda r: (-r["false_accept_rate"], r["true_class"],
                                            r["batch_name"]))[:10]
        print("  Unknown batches with FAR>=0.5 (worst first):")
        for row in bad_unknown:
            print(f"    {row['true_class']}/{row['batch_name']}: n={row['n']}, "
                  f"FAR={row['false_accept_rate']:.3f}, "
                  f"top={row.get('top_pred_class', '')}")
    macro = breakdown["macro"]
    print(f"  Macro: known-product AUROC={macro['known_product_mean_AUROC']:.4f}, "
          f"FPR95={macro['known_product_mean_FPR95']:.4f}; "
          f"unknown-product AUROC={macro['unknown_product_mean_AUROC']:.4f}, "
          f"FPR95={macro['unknown_product_mean_FPR95']:.4f}")
    balanced = breakdown.get("class_balanced_pooled") or {}
    if balanced:
        print(f"  Class-balanced ({balanced['n_per_class']}/class x{balanced['repeats']}): "
              f"AUROC={balanced['AUROC_mean']:.4f}±{balanced['AUROC_std']:.4f}, "
              f"FPR95={balanced['FPR95_mean']:.4f}±{balanced['FPR95_std']:.4f}")


def apply_open_score_blend(records, base_weight=0.75, margin_weight=0.25):
    """Apply configured base/margin blend to records in-place for open-set metrics."""
    weight_sum = max(float(base_weight) + float(margin_weight), 1e-8)
    bw = float(base_weight) / weight_sum
    mw = float(margin_weight) / weight_sum
    for r in records:
        base = float(r.get("base_score", r.get("open_set_score", 0.0)))
        margin = float(r.get("margin_score", 0.0))
        r["open_set_score"] = bw * base + mw * margin
    return bw, mw


def _copy_records(records):
    """Shallow-copy prediction records before mutating score fields."""
    return [dict(r) for r in records]


def _choose_open_score_blend(candidates, objective="fpr95"):
    """Choose a score blend according to the requested metric objective."""
    finite = [
        c for c in candidates
        if np.isfinite(c["open_set_AUROC"]) and np.isfinite(c["FPR_at_95TPR"])
    ]
    if not finite:
        return {}

    objective = str(objective or "fpr95").lower()
    if objective in {"auroc", "auc"}:
        key_fn = lambda c: (-c["open_set_AUROC"], c["FPR_at_95TPR"])
    elif objective in {"balanced", "score"}:
        key_fn = lambda c: (-(c["open_set_AUROC"] - c["FPR_at_95TPR"]),)
    else:
        key_fn = lambda c: (c["FPR_at_95TPR"], -c["open_set_AUROC"])
    best = sorted(finite, key=key_fn)[0]
    best = dict(best)
    best["objective"] = objective
    return best


def open_set_score_blend_diagnostics(known_records, unknown_records, objective="fpr95"):
    """Grid-search base/margin score blends for open-set diagnostics."""
    if not known_records or not unknown_records:
        return {}

    labels = np.concatenate([
        np.ones(len(known_records), dtype=np.int64),
        np.zeros(len(unknown_records), dtype=np.int64),
    ])
    known_base = np.array([r.get("base_score", r.get("open_set_score", 0.0)) for r in known_records])
    unknown_base = np.array([r.get("base_score", r.get("open_set_score", 0.0)) for r in unknown_records])
    known_margin = np.array([r.get("margin_score", 0.0) for r in known_records])
    unknown_margin = np.array([r.get("margin_score", 0.0) for r in unknown_records])

    base_all = np.concatenate([known_base, unknown_base])
    margin_all = np.concatenate([known_margin, unknown_margin])

    candidates = []
    for base_weight in np.linspace(0.0, 1.0, 11):
        margin_weight = 1.0 - float(base_weight)
        scores = float(base_weight) * base_all + margin_weight * margin_all
        if len(np.unique(labels)) <= 1:
            auroc = float(np.nan)
            fpr95 = float(np.nan)
        else:
            auroc = float(roc_auc_score(labels, scores))
            fpr, tpr, _thresholds = roc_curve(labels, scores)
            idx_95 = np.searchsorted(tpr, 0.95)
            fpr95 = float(fpr[min(idx_95, len(fpr) - 1)])
        candidates.append({
            "base_weight": float(base_weight),
            "margin_weight": float(margin_weight),
            "open_set_AUROC": auroc,
            "FPR_at_95TPR": fpr95,
            "known_score_mean": float(scores[labels == 1].mean()),
            "unknown_score_mean": float(scores[labels == 0].mean()),
        })

    return {
        "objective": str(objective or "fpr95").lower(),
        "best": _choose_open_score_blend(candidates, objective=objective),
        "candidates": candidates,
    }


def _records_from_arrays(preds, scores, embeddings, true_labels, batch_labels,
                         is_known=True):
    """将数组结果组装成统一 records 结构。"""
    records = []
    n = len(true_labels)
    for i in range(n):
        pred_i = int(preds[i]) if len(preds) > i else -1
        true_i = int(true_labels[i])
        score_i = float(scores[i]) if len(scores) > i else 0.0
        z_i = embeddings[i] if len(embeddings) > i else np.zeros(1, dtype=np.float32)
        batch_i = int(batch_labels[i]) if len(batch_labels) > i else -1

        records.append({
            "sample_id": f"baseline_{i}",
            "true_product": true_i,
            "pred_product": pred_i,
            "pred_class": str(pred_i),
            "consistency_score": score_i,
            "open_set_score": score_i,
            "margin_score": score_i,
            "min_dist": float(1.0 - score_i),
            "is_known": bool(is_known),
            "correct": pred_i == true_i,
            "z": np.asarray(z_i),
            "batch_label": batch_i,
        })
    return records


README_BASELINE_ORDER = [
    "pca_mahalanobis",
    "pls_da",
    "svm_rbf",
    "tic_pca_mlp",
]

README_BASELINE_SPECS = [
    {
        "key": "pca_mahalanobis",
        "name": "PCA+Mahalanobis",
        "feature_mode": "raw",
    },
    {
        "key": "pls_da",
        "name": "PLS-DA",
        "feature_mode": "raw",
    },
    {
        "key": "svm_rbf",
        "name": "SVM-RBF",
        "feature_mode": "raw",
    },
    {
        "key": "tic_pca_mlp",
        "name": "TIC+PCA+MLP",
        "feature_mode": "tic",
    },
]


def _resolve_feature_mode_label(feature_mode, cfg):
    if feature_mode == "raw":
        return "raw"
    if feature_mode in ("pretrained", "pretrained_raw"):
        arch = str(getattr(cfg, "pretrained_feature_arch", "auto") or "auto")
        layers = str(getattr(cfg, "pretrained_feature_layers", "layer4") or "layer4")
        fuse = str(getattr(cfg, "pretrained_feature_fuse", "concat") or "concat")
        return f"pretrained:{arch}:{layers}:{fuse}"
    return feature_mode


def _extract_with_mode(loader, feature_mode, cfg):
    from baselines import (
        extract_features,
        extract_tic_features,
        extract_pretrained_resnet_features,
    )

    if feature_mode == "tic":
        return extract_tic_features(loader)

    if feature_mode == "raw":
        return extract_features(loader)

    if feature_mode not in ("pretrained", "pretrained_raw"):
        raise ValueError(f"未知特征模式: {feature_mode}")

    model_path = str(getattr(cfg, "pretrained_feature_model", "") or "").strip()
    if not model_path:
        raise ValueError(
            f"feature_mode={feature_mode} 需要配置 pretrained_feature_model"
        )
    arch = str(getattr(cfg, "pretrained_feature_arch", "auto") or "auto")
    layers = str(getattr(cfg, "pretrained_feature_layers", "layer4") or "layer4")
    fuse = str(getattr(cfg, "pretrained_feature_fuse", "concat") or "concat")
    return extract_pretrained_resnet_features(
        loader,
        weight_path=model_path,
        arch=arch,
        layers=layers,
        fuse=fuse,
    )


def _build_baseline_feature_cache(split, cfg, make_loader,
                                  metadata_csv, product_col, feature_modes):
    from torch.utils.data import DataLoader, Subset
    from dataset import GCMSDataset, few_shot_from_unknown

    cache = {
        "train": {},
        "setting_a": {},
        "setting_b": {},
        "setting_c": {},
    }

    _, loader_train = make_loader(split["train_idx"])
    for mode in feature_modes:
        cache["train"][mode] = _extract_with_mode(loader_train, mode, cfg)

    if split.get("test_batch_idx"):
        _, loader_test = make_loader(split["test_batch_idx"])
        for mode in feature_modes:
            cache["setting_a"][mode] = {
                "train": cache["train"][mode],
                "test": _extract_with_mode(loader_test, mode, cfg),
            }

    if split.get("test_unknown_idx") and bool(getattr(cfg, "evaluate_open_set", True)):
        known_idx = sorted(set(split.get("val_idx", []))
                           | set(split.get("test_batch_idx", [])))
        _, loader_known = make_loader(known_idx)
        _, loader_unknown = make_loader(split["test_unknown_idx"])
        for mode in feature_modes:
            cache["setting_b"][mode] = {
                "known": _extract_with_mode(loader_known, mode, cfg),
                "unknown": _extract_with_mode(loader_unknown, mode, cfg),
            }

    if split.get("test_unknown_idx"):
        unknown_idx = split["test_unknown_idx"]
        ds_unknown = GCMSDataset(
            metadata_csv,
            product_col=product_col,
            augmentation=None,
            indices=unknown_idx,
        )
        fs_splits = few_shot_from_unknown(
            unknown_idx,
            metadata_csv,
            product_col=product_col,
            n_shot_values=cfg.n_shot_values,
            seed=cfg.seed,
        )
        for n_shot, fs in fs_splits.items():
            ref_idx = fs.get("ref_idx", [])
            test_idx = fs.get("test_idx", [])
            cache["setting_c"][str(n_shot)] = {
                "n_ref": int(len(ref_idx)),
                "n_test": int(len(test_idx)),
                "modes": {},
            }
            if not ref_idx or not test_idx:
                continue

            ref_loader = DataLoader(
                Subset(ds_unknown, ref_idx),
                batch_size=cfg.batch_size,
                shuffle=False,
            )
            test_loader = DataLoader(
                Subset(ds_unknown, test_idx),
                batch_size=cfg.batch_size,
                shuffle=False,
            )
            for mode in feature_modes:
                cache["setting_c"][str(n_shot)]["modes"][mode] = {
                    "ref": _extract_with_mode(ref_loader, mode, cfg),
                    "test": _extract_with_mode(test_loader, mode, cfg),
                }

    return cache


def _build_main_vs_baseline(result_a, result_b, result_c, baseline_result):
    """构建主模型相对 baseline 的差值(main - baseline)。"""

    def _delta(main_v, base_v):
        if main_v is None or base_v is None:
            return None
        try:
            return float(main_v) - float(base_v)
        except Exception:
            return None

    out = {}

    if result_a and baseline_result and baseline_result.get("setting_a"):
        pid = result_a.get("product_identification", {})
        ba = baseline_result.get("setting_a", {})
        out["setting_a"] = {
            "accuracy": _delta(pid.get("accuracy"), ba.get("accuracy")),
            "macro_f1": _delta(pid.get("macro_f1"), ba.get("macro_f1")),
        }

    if result_b and baseline_result and baseline_result.get("setting_b"):
        sb = result_b.get("open_set", {})
        bb = baseline_result.get("setting_b", {})
        out["setting_b"] = {
            "open_set_AUROC": _delta(sb.get("open_set_AUROC"),
                                       bb.get("open_set_AUROC")),
            "FPR_at_95TPR": _delta(sb.get("FPR_at_95TPR"),
                                    bb.get("FPR_at_95TPR")),
        }

    if result_c and baseline_result and baseline_result.get("setting_c"):
        out_c = {}
        main_c = result_c.get("few_shot", {})
        base_c = baseline_result.get("setting_c", {})
        n_values = sorted(
            set([str(k) for k in main_c.keys()]) | set([str(k) for k in base_c.keys()]),
            key=lambda x: int(x),
        )
        for n_str in n_values:
            main_m = main_c.get(int(n_str), {}) if n_str.isdigit() else {}
            base_m = base_c.get(n_str, {})
            out_c[n_str] = {
                "accuracy": _delta(main_m.get("accuracy"), base_m.get("accuracy")),
                "macro_f1": _delta(main_m.get("macro_f1"), base_m.get("macro_f1")),
            }
        out["setting_c"] = out_c

    return out


def _build_main_vs_readme_baselines(result_a, result_b, result_c,
                                    baselines_readme):
    out = {}
    for key in README_BASELINE_ORDER:
        baseline_result = baselines_readme.get(key)
        if not baseline_result:
            continue
        out[key] = _build_main_vs_baseline(
            result_a,
            result_b,
            result_c,
            baseline_result,
        )
    return out


def _evaluate_baseline_with_cache(model_cls, feature_mode, cache):
    result = {
        "setting_a": None,
        "setting_b": None,
        "setting_c": {},
    }

    train_pack = cache.get("train", {}).get(feature_mode)
    if train_pack is None:
        return result

    x_train, y_train, b_train = train_pack
    model_ab = None

    if cache.get("setting_a", {}).get(feature_mode):
        x_test, y_test, b_test = cache["setting_a"][feature_mode]["test"]

        model_ab = model_cls()
        model_ab.fit(x_train, y_train)

        pred_train, score_train = model_ab.predict(x_train)
        z_train = model_ab.get_embeddings(x_train)
        train_records = _records_from_arrays(
            pred_train, score_train, z_train, y_train, b_train,
            is_known=True,
        )

        pred_test, score_test = model_ab.predict(x_test)
        z_test = model_ab.get_embeddings(x_test)
        test_records = _records_from_arrays(
            pred_test, score_test, z_test, y_test, b_test,
            is_known=True,
        )

        pid = product_identification_metrics(test_records, train_records)
        con = consistency_scoring_metrics(test_records)
        rob = batch_robustness_metrics(test_records)

        result["setting_a"] = {
            "accuracy": float(pid.get("accuracy", np.nan)),
            "macro_f1": float(pid.get("macro_f1", np.nan)),
            "balanced_acc": float(pid.get("balanced_acc", np.nan)),
            "cross_batch_gap": float(pid.get("cross_batch_gap", np.nan)),
            "AUROC_correct": float(con.get("AUROC_correct", np.nan)),
            "cohens_d": float(con.get("cohens_d", np.nan)),
            "silhouette_product": float(rob.get("silhouette_product", np.nan)),
            "silhouette_batch": float(rob.get("silhouette_batch", np.nan)),
            "batch_predictability": float(rob.get("batch_predictability", np.nan)),
            "mmd_batch_mean": float(rob.get("mmd_batch_mean", np.nan)),
            "mmd_batch_max": float(rob.get("mmd_batch_max", np.nan)),
            "mmd_batch_argmax": str(rob.get("mmd_batch_argmax", "")),
            "mmd_batch_min": float(rob.get("mmd_batch_min", np.nan)),
            "mmd_batch_argmin": str(rob.get("mmd_batch_argmin", "")),
            "mmd_z_strat": float(rob.get("mmd_z_strat", np.nan)),
            "mmd_p_strat": float(rob.get("mmd_p_strat", np.nan)),
            "mmd_p_max": float(rob.get("mmd_p_max", np.nan)),
            "mmd_null_mean": float(rob.get("mmd_null_mean", np.nan)),
            "mmd_null_std": float(rob.get("mmd_null_std", np.nan)),
            "mmd_null_q95": float(rob.get("mmd_null_q95", np.nan)),
            "mmd_n_perm": int(rob.get("mmd_n_perm", 0) or 0),
            "mmd_n_products": int(rob.get("mmd_n_products", 0) or 0),
            "mmd_n_pairs": int(rob.get("mmd_n_pairs", 0) or 0),
            "mmd_per_product": {
                str(k): float(v)
                for k, v in (rob.get("mmd_per_product") or {}).items()
            },
            "mmd_pairs_per_product": {
                str(k): int(v)
                for k, v in (rob.get("mmd_pairs_per_product") or {}).items()
            },
            "mmd_unevaluable_products": [
                str(x) for x in (rob.get("mmd_unevaluable_products") or [])
            ],
            "mmd_kernel_sigma": {
                str(k): float(v)
                for k, v in (rob.get("mmd_kernel_sigma") or {}).items()
            },
        }

    if cache.get("setting_b", {}).get(feature_mode):
        if model_ab is None:
            model_ab = model_cls()
            model_ab.fit(x_train, y_train)

        x_known, y_known, b_known = cache["setting_b"][feature_mode]["known"]
        x_unknown, y_unknown, b_unknown = cache["setting_b"][feature_mode]["unknown"]

        pred_k, score_k = model_ab.predict(x_known)
        z_k = model_ab.get_embeddings(x_known)
        known_records = _records_from_arrays(
            pred_k, score_k, z_k, y_known, b_known, is_known=True
        )

        pred_u, score_u = model_ab.predict(x_unknown)
        z_u = model_ab.get_embeddings(x_unknown)
        unknown_records = _records_from_arrays(
            pred_u, score_u, z_u, y_unknown, b_unknown, is_known=False
        )

        result["setting_b"] = open_set_metrics(known_records, unknown_records)

    for n_str, block in cache.get("setting_c", {}).items():
        n_ref = int(block.get("n_ref", 0))
        n_test = int(block.get("n_test", 0))
        mode_block = block.get("modes", {}).get(feature_mode)
        if not mode_block:
            result["setting_c"][n_str] = {
                "accuracy": float(np.nan),
                "macro_f1": float(np.nan),
                "n_ref": n_ref,
                "n_test": n_test,
            }
            continue

        x_ref, y_ref, _ = mode_block["ref"]
        x_test, y_test, _ = mode_block["test"]
        fs_model = model_cls()
        fs_model.fit(x_ref, y_ref)
        pred_t, _ = fs_model.predict(x_test)
        result["setting_c"][n_str] = {
            "accuracy": float(accuracy_score(y_test, pred_t)),
            "macro_f1": float(f1_score(y_test, pred_t,
                                        average="macro", zero_division=0)),
            "n_ref": n_ref,
            "n_test": int(len(y_test)),
        }

    return result


def evaluate_readme_baselines(split, cfg, make_loader,
                              metadata_csv, product_col):
    from baselines import (
        PCAMahalanobis,
        PLSDABaseline,
        SVMBaseline,
        TICPcaMLPBaseline,
    )

    cls_map = {
        "pca_mahalanobis": PCAMahalanobis,
        "pls_da": PLSDABaseline,
        "svm_rbf": SVMBaseline,
        "tic_pca_mlp": TICPcaMLPBaseline,
    }
    modes = sorted({spec["feature_mode"] for spec in README_BASELINE_SPECS})
    cache = _build_baseline_feature_cache(
        split,
        cfg,
        make_loader,
        metadata_csv,
        product_col,
        modes,
    )

    out = {}
    for spec in README_BASELINE_SPECS:
        key = spec["key"]
        feature_mode = spec["feature_mode"]
        baseline_result = _evaluate_baseline_with_cache(
            cls_map[key],
            feature_mode,
            cache,
        )
        baseline_result["name"] = spec["name"]
        baseline_result["feature_mode"] = _resolve_feature_mode_label(
            feature_mode,
            cfg,
        )
        out[key] = baseline_result

    return out


def evaluate_tic_pca_mlp_baseline(split, cfg, make_loader,
                                  metadata_csv, product_col):
    """兼容旧接口: 返回 TIC+PCA+MLP 在 A/B/C 的结果。"""
    all_results = evaluate_readme_baselines(
        split,
        cfg,
        make_loader,
        metadata_csv,
        product_col,
    )
    return all_results.get(
        "tic_pca_mlp",
        {
            "setting_a": None,
            "setting_b": None,
            "setting_c": {},
            "name": "TIC+PCA+MLP",
            "feature_mode": "tic",
        },
    )


# ═══════════════════════════════════════════════════════════
#  少样本评估 (Setting C)
# ═══════════════════════════════════════════════════════════

def few_shot_evaluate(model, dataset, ref_idx, test_idx, label_names,
                      device, cfg):
    """
    N-shot 评估: 用 ref_idx 注册原型，在 test_idx 上评估。
    """
    from torch.utils.data import DataLoader, Subset

    ref_loader = DataLoader(Subset(dataset, ref_idx),
                            batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(Subset(dataset, test_idx),
                             batch_size=cfg.batch_size, shuffle=False)

    # 用参考样本注册
    proto_store, _, _ = register_from_loader(
        model, ref_loader, label_names, device,
        percentile=cfg.accept_percentile,
        cfg=cfg,
    )

    # 在测试集上评估
    records = collect_predictions(
        model, test_loader, proto_store, device,
        reject_factor=cfg.reject_threshold_factor
    )

    if not records:
        return {"accuracy": np.nan, "macro_f1": np.nan}

    cls_m = product_identification_metrics(records)
    return {
        "accuracy": cls_m["accuracy"],
        "macro_f1": cls_m["macro_f1"],
        "n_ref": len(ref_idx),
        "n_test": len(records),
    }


# ═══════════════════════════════════════════════════════════
#  6. 可视化
# ═══════════════════════════════════════════════════════════

def plot_embedding_tsne(records, save_path, color_by="product"):
    """t-SNE 嵌入可视化。"""
    from sklearn.manifold import TSNE

    zs = np.stack([r["z"] for r in records])
    labels = np.array([r["true_product"] if color_by == "product"
                       else r["batch_label"] for r in records])

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, max(5, len(zs)//4)))
    z2d = tsne.fit_transform(zs)

    fig, ax = plt.subplots(figsize=(10, 8))
    unique_labels = np.unique(labels)
    for lbl in unique_labels:
        mask = labels == lbl
        ax.scatter(z2d[mask, 0], z2d[mask, 1], label=str(lbl),
                   alpha=0.6, s=20)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax.set_title(f"t-SNE (colored by {color_by})")
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_score_distribution(records, save_path):
    """一致性分数分布图 (正确 vs 错误)。"""
    correct_scores = [r["consistency_score"] for r in records if r["correct"]]
    wrong_scores = [r["consistency_score"] for r in records if not r["correct"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    if correct_scores:
        ax.hist(correct_scores, bins=30, alpha=0.6, label="Correct", color="green")
    if wrong_scores:
        ax.hist(wrong_scores, bins=30, alpha=0.6, label="Wrong", color="red")
    ax.legend()
    ax.set_xlabel("Consistency Score")
    ax.set_ylabel("Count")
    ax.set_title("Consistency Score Distribution")
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
#  Setting A/B/C 统一评估入口
# ═══════════════════════════════════════════════════════════

_SETTING_A_DUMP_SEQ = {"n": 0}


def evaluate_setting_a(model, loader_train_noaug, loader_val, proto_store,
                       device, cfg, fold_name=""):
    """Setting A: 闭集跨批次 — 在已知类上评估。"""
    train_records = collect_predictions(
        model, loader_train_noaug, proto_store, device,
        reject_factor=cfg.reject_threshold_factor)
    val_records = collect_predictions(
        model, loader_val, proto_store, device,
        reject_factor=cfg.reject_threshold_factor)
    train_records = _apply_eval_exclusions(train_records, cfg, "Setting A 同批次(训练集)")
    val_records = _apply_eval_exclusions(val_records, cfg, f"Setting A 跨批次[{fold_name}]")

    pid = product_identification_metrics(val_records, train_records)
    con = consistency_scoring_metrics(val_records)
    geometry = embedding_geometry_metrics(val_records, train_records, proto_store)
    dump_path = None
    if bool(getattr(cfg, "eval_dump_embeddings", False)):
        # 同一次评估里 Setting A 会被调用多次 (主留出批次 + stress 批次),
        # 序号区分, 否则后一次会把前一次的文件覆盖掉。
        # 训练集嵌入另存一份, 用于"训练批次拟合、测试批次应用"的时间校正验证。
        _dump_records(train_records, Path(cfg.output_dir) / "embeddings_train.npz",
                      tag="train")
        _SETTING_A_DUMP_SEQ["n"] += 1
        seq = _SETTING_A_DUMP_SEQ["n"]
        dump_path = Path(cfg.output_dir) / f"setting_a_embeddings_{seq:02d}.npz"
        print(f"  [Dump] Setting A [{fold_name}] -> {dump_path.name}")
    rob = batch_robustness_metrics(val_records, dump_path=dump_path)

    print(f"\n── Setting A [{fold_name}] ──")
    print(f"  Accuracy:       {pid['accuracy']:.4f}")
    print(f"  Macro-F1:       {pid['macro_f1']:.4f}")
    if "cross_batch_gap" in pid:
        print(f"  Cross-batch Δ:  {pid['cross_batch_gap']:.4f}")
    print(f"  Score AUROC:    {con['AUROC_correct']:.4f}")
    print(f"  Cohen's d:      {con['cohens_d']:.4f}")
    print(f"  Sil(product):   {rob['silhouette_product']:.4f}")
    print(f"  Sil(batch):     {rob['silhouette_batch']:.4f}")
    print(f"  Batch pred:     {rob['batch_predictability']:.4f}")
    print(f"  Dist ratio:     {rob.get('dist_ratio_mean', float('nan')):.4f}"
          "  (跨批距离/批内距离, 1.0=分不开)")
    if geometry["status"] == "ok":
        overall = geometry["overall"]
        print(f"  Geometry:       crossed={overall['boundary_crossed_n']}/{overall['n']}, "
              f"ties={overall['boundary_tie_n']}, "
              f"prediction_disagreements={overall['prediction_geometry_disagreement_n']}")
        for row in geometry["per_product"]:
            ref = row["train_leave_batch_out_d_own"]
            ref_text = f"{ref['mean']:.4f}" if ref else "N/A(无其他训练批次)"
            print(f"    {row['product']}: acc={row['correct']}/{row['n']}, "
                  f"d_own={row['d_own']['mean']:.4f}, train_LOBO={ref_text}, "
                  f"crossed={row['boundary_crossed_n']}/{row['n']}, "
                  f"nearest_gap={row['nearest_prototype_gap']:.4f}")

    return {
        "product_identification": pid,
        "consistency_scoring": con,
        "batch_robustness": rob,
        "embedding_geometry": geometry,
        "geometry_train_records": train_records,
        "records": val_records,
    }


def evaluate_stress_batches(model, loader_train_noaug, make_loader, split,
                            metadata_csv, product_col, proto_store,
                            device, cfg):
    """Evaluate known products on configured stress batches outside model selection."""
    import pandas as pd

    stress_batches = tuple(str(b) for b in getattr(cfg, "stress_test_batches", ()) or ())
    if not stress_batches:
        return {}

    df = pd.read_csv(metadata_csv)
    if "product_fine" in df.columns:
        df = df[df["product_fine"] != "BLANK"]
    if "is_special" in df.columns:
        df = df[~df["is_special"]]
    df = df.reset_index(drop=True)
    if "batch_name" not in df.columns:
        return {}
    df = df.copy()
    df["batch_name"] = df["batch_name"].astype(str)

    known_products = set(str(p) for p in split.get("known_products", []))
    results = {}
    for batch_name in stress_batches:
        idx = df.index[
            df[product_col].astype(str).isin(known_products)
            & (df["batch_name"] == batch_name)
        ].tolist()
        idx = [int(i) for i in idx]
        if not idx:
            print(f"\n── Stress [{batch_name}]: 无已知产品样本 ──")
            continue
        _ds_stress, loader_stress = make_loader(idx)
        result = evaluate_setting_a(
            model, loader_train_noaug, loader_stress, proto_store,
            device, cfg, f"stress batch {batch_name}")
        result["batch_name"] = batch_name
        result["n_samples"] = len(idx)
        results[batch_name] = result
    return results


def _apply_calibrator_to_records(records, calibrator):
    calibrated = _copy_records(records)
    for record in calibrated:
        record["open_set_score"] = float(calibrator.apply({
            "base_score": record["base_score"],
            "margin_score": record["margin_score"],
            "min_dist": record["min_dist"],
            "radius_norm": record["radius_norm"],
            "second_dist": record["second_dist"],
            "second_margin": max(record["second_dist"] - record["min_dist"], 0.0),
        }))
    return calibrated


def fit_pseudo_unknown_calibrator(model, proto_store, make_loader, dev_indices,
                                  device, cfg):
    """Fit calibration on leave-one-known-product-out development data only."""
    from open_score_calibration import OpenScoreCalibrator, evaluate_calibration

    requested = [x.strip() for x in str(
        getattr(cfg, "open_score_calibration_products", "")
    ).split(",") if x.strip()]
    products = [p for p in requested if p in proto_store.class_names]
    if not products:
        raise ValueError("No configured pseudo-unknown products exist in the prototype store")
    features = [x.strip() for x in str(getattr(
        cfg, "open_score_features", "base_score,margin_score"
    )).split(",") if x.strip()]
    calibrator = OpenScoreCalibrator(
        mode=getattr(cfg, "open_score_calibration_mode", "logistic"),
        features=features,
        seed=int(getattr(cfg, "open_score_calibration_seed", 42)),
    )
    _ds, dev_loader = make_loader(dev_indices)
    all_known, all_unknown, used = [], [], []
    for product in products:
        pseudo_store = copy.deepcopy(proto_store)
        pseudo_store.class_names.remove(product)
        for mapping in (pseudo_store.prototypes, pseudo_store.radii,
                        pseudo_store.spherical_prototypes, pseudo_store.spherical_radii):
            mapping.pop(product, None)
        records = collect_predictions(model, dev_loader, pseudo_store, device,
                                      reject_factor=cfg.reject_threshold_factor)
        unknown = [r for r in records if r["true_class"] == product]
        known = [r for r in records if r["true_class"] != product]
        if len(known) < 5 or len(unknown) < 5:
            continue
        all_known.extend(known)
        all_unknown.extend(unknown)
        used.append({"product": product, "n_known": len(known),
                     "n_pseudo_unknown": len(unknown)})
    if not used:
        raise ValueError("Pseudo-unknown calibration has insufficient development samples")

    def feature_dict(records):
        return {name: np.asarray([
            max(r["second_dist"] - r["min_dist"], 0.0) if name == "second_margin"
            else r.get(name, 0.0) for r in records
        ], dtype=np.float64) for name in features}

    calibrator.fit([feature_dict(all_known)], [feature_dict(all_unknown)])
    raw_metrics = evaluate_calibration(
        [r["open_set_score"] for r in all_known], [r["open_set_score"] for r in all_unknown])
    calibrated_metrics = evaluate_calibration(
        [r["open_set_score"] for r in _apply_calibrator_to_records(all_known, calibrator)],
        [r["open_set_score"] for r in _apply_calibrator_to_records(all_unknown, calibrator)])
    print("  [Calibration] pseudo-unknown products:", ", ".join(x["product"] for x in used))
    print(f"  [Calibration] development raw AUROC={raw_metrics['AUROC']:.4f}, FPR95={raw_metrics['FPR_at_95TPR']:.4f}")
    print(f"  [Calibration] development calibrated AUROC={calibrated_metrics['AUROC']:.4f}, FPR95={calibrated_metrics['FPR_at_95TPR']:.4f}")
    return calibrator, {"protocol": "leave-one-known-product-out", "products": used,
                        "development_raw": raw_metrics, "development_calibrated": calibrated_metrics}


def evaluate_setting_b(model, proto_store, loader_known, loader_unknown,
                       device, cfg, fold_name="", calibrator=None):
    """Setting B: 开放集 — 已知类 vs 未知类判别。"""
    known_records = collect_predictions(
        model, loader_known, proto_store, device,
        reject_factor=cfg.reject_threshold_factor)
    unknown_records = collect_predictions(
        model, loader_unknown, proto_store, device,
        reject_factor=cfg.reject_threshold_factor)

    # 评估口径排除: 已知集同步剔除，未知池不受影响（standard 路径）
    known_records = _apply_eval_exclusions(known_records, cfg, "Setting B 已知集")

    blend_objective = getattr(cfg, "open_score_blend_objective", "fpr95")
    blend_diag = open_set_score_blend_diagnostics(
        known_records, unknown_records, objective=blend_objective
    )
    configured_base = float(getattr(cfg, "open_score_base_weight", 0.75))
    configured_margin = float(getattr(cfg, "open_score_margin_weight", 0.25))
    if calibrator is None and bool(getattr(cfg, "open_score_auto_blend", False)) and blend_diag.get("best"):
        best = blend_diag["best"]
        configured_base = float(best["base_weight"])
        configured_margin = float(best["margin_weight"])

    known_eval_records = _copy_records(known_records)
    unknown_eval_records = _copy_records(unknown_records)
    base_weight, margin_weight = apply_open_score_blend(
        known_eval_records,
        base_weight=configured_base,
        margin_weight=configured_margin,
    )
    apply_open_score_blend(
        unknown_eval_records,
        base_weight=base_weight,
        margin_weight=margin_weight,
    )
    if calibrator is not None and bool(getattr(cfg, "open_score_calibration_apply", True)):
        known_eval_records = _apply_calibrator_to_records(known_eval_records, calibrator)
        unknown_eval_records = _apply_calibrator_to_records(unknown_eval_records, calibrator)

    osm = open_set_metrics(known_eval_records, unknown_eval_records)

    print(f"\n── Setting B [{fold_name}] ──")
    print(f"  Score blend:     base={base_weight:.2f}, margin={margin_weight:.2f}")
    print(f"  Blend objective: {blend_diag.get('objective', blend_objective)}")
    print(f"  Open-set AUROC:  {osm['open_set_AUROC']:.4f}")
    print(f"  FPR@95TPR:       {osm['FPR_at_95TPR']:.4f}")
    print(f"  Known mean:      {osm['known_score_mean']:.4f}")
    print(f"  Unknown mean:    {osm['unknown_score_mean']:.4f}")
    if blend_diag.get("best"):
        best = blend_diag["best"]
        print(
            "  Best blend diag: "
            f"base={best['base_weight']:.2f}, margin={best['margin_weight']:.2f}, "
            f"AUROC={best['open_set_AUROC']:.4f}, "
            f"FPR95={best['FPR_at_95TPR']:.4f}"
        )

    breakdown = None
    if bool(getattr(cfg, "evaluate_setting_b_breakdown", True)):
        breakdown = open_set_breakdown(
            known_eval_records, unknown_eval_records,
            seed=int(getattr(cfg, "seed", 42)))
        _print_setting_b_breakdown(breakdown)

    return {
        "open_set": osm,
        "breakdown": breakdown,
        "prediction_records": [
            {"evaluation_group": "known", **record}
            for record in known_eval_records
        ] + [
            {"evaluation_group": "unknown", **record}
            for record in unknown_eval_records
        ],
        "score_blend_used": {
            "base_weight": float(base_weight),
            "margin_weight": float(margin_weight),
            "auto": bool(calibrator is None and getattr(cfg, "open_score_auto_blend", False)),
            "calibrated": bool(calibrator is not None and getattr(cfg, "open_score_calibration_apply", True)),
        },
        "score_blend_diagnostics": blend_diag,
    }


def evaluate_setting_c(model, unknown_dataset, unknown_idx_splits,
                       label_names, device, cfg, fold_name=""):
    """Setting C: 少样本 — N-shot 注册未知类。"""
    results = {}
    print(f"\n── Setting C [{fold_name}] ──")
    for n_shot, split in unknown_idx_splits.items():
        if not split["test_idx"]:
            results[n_shot] = {"accuracy": np.nan, "macro_f1": np.nan}
            continue
        m = few_shot_evaluate(
            model, unknown_dataset, split["ref_idx"], split["test_idx"],
            label_names, device, cfg)
        results[n_shot] = m
        print(f"  {n_shot}-shot: acc={m['accuracy']:.4f}, "
              f"f1={m['macro_f1']:.4f}")
    return {"few_shot": results}


# ═══════════════════════════════════════════════════════════
#  单模型评估 (使用 prepared_data/split.json 划分)
# ═══════════════════════════════════════════════════════════

def evaluate_setting_c_frozen(model, loader_unknown, metadata_csv, split, device, cfg):
    """Reuse frozen cross-batch episodes through the common eval entry point."""
    from light_cnn_protocol import write_json
    from paper_protocol import (build_cross_batch_episodes, validate_episode_manifest,
                                evaluate_embedding_episodes, write_rows_csv)

    episodes = build_cross_batch_episodes(
        metadata_csv, split["test_unknown_idx"], shots=cfg.n_shot_values,
        episode_count=cfg.fewshot_repeats, seed_start=cfg.fewshot_seed_start)
    audit = validate_episode_manifest(episodes)
    if audit["status"] != "pass":
        raise ValueError(audit)
    out_dir = Path(cfg.output_dir)
    write_json(episodes, out_dir / "fewshot_episodes.json")
    records = collect_embeddings(model, loader_unknown, device)
    rows = evaluate_embedding_episodes(
        np.stack([r["z"] for r in records]), episodes, cfg.experiment_preset,
        cfg.seed, distance="euclidean_raw_mean")
    write_rows_csv(rows, out_dir / "setting_c_episodes.csv")
    summary = {}
    for shot in cfg.n_shot_values:
        pooled = [r for r in rows if r["shot"] == shot and r["scope"] == "pooled"]
        summary[shot] = {
            "accuracy": float(np.mean([r["accuracy"] for r in pooled])),
            "macro_f1": float(np.mean([r["macro_f1"] for r in pooled])),
            "episode_std": float(np.std([r["accuracy"] for r in pooled])),
            "repeats": len(pooled),
            "n_ref": int(shot * len(episodes["episodes"][0]["products"])),
            "n_test": float(np.mean([r["n_query"] for r in pooled])),
        }
    print(f"\nSetting C: {len(episodes['episodes'])} fixed cross-batch episodes; raw mean, Euclidean, no finetuning")
    return {"few_shot": summary}


def evaluate_single_model(cfg):
    """
    评估单一模型在三个 Setting 上的表现。

    Setting A: 已知产品 × 留出批次 → 批次一致性
    Setting B: 已知类 vs 留出产品类 → 开集检测
    Setting C: 留出产品类 N-shot 注册 → 少样本识别
    """
    from config import apply_prepared_input_config, restore_saved_config

    if not getattr(cfg, "_restored_config_path", None):
        restored = restore_saved_config(cfg)
        if restored:
            print(f"  [Config] 已恢复训练配置: {restored}")
    prepared_info = apply_prepared_input_config(cfg)
    if str(getattr(cfg, "primary_model", "")).strip().lower() == "raw_pca_mlp":
        from raw_pca_pipeline import evaluate_single_model_raw_pca

        return evaluate_single_model_raw_pca(
            cfg,
            baseline_eval_fn=evaluate_readme_baselines,
            print_summary_fn=_print_single_summary,
            save_summary_fn=_save_single_summary,
        )

    from config import get_device
    from dataset import GCMSDataset, load_data_split, few_shot_from_unknown
    from models import GCMSConsistencyNet
    from register import PrototypeStore

    device = get_device()
    out_dir = Path(cfg.output_dir)
    model_dir = out_dir / "final_model"
    split_snapshot = model_dir / "split.json"
    if split_snapshot.exists():
        with open(split_snapshot) as f:
            split = json.load(f)
        print(f"  [Split] 使用模型快照: {split_snapshot}")
    else:
        split = load_data_split(cfg)
        print(f"  [Split] 使用全局 split: {Path(cfg.prepared_dir) / 'split.json'}")
    metadata_csv = str(Path(cfg.prepared_dir) / "metadata.csv")
    _exclude_products = tuple(
        str(p) for p in (getattr(cfg, "evaluate_exclude_products", ()) or ())
    )
    if _exclude_products:
        _known = set(str(p) for p in split.get("known_products", []))
        _missing = [p for p in _exclude_products if p not in _known]
        if _missing:
            raise ValueError(
                f"evaluate_exclude_products 中的产品不在已知产品里: {_missing}; "
                f"已知产品: {sorted(_known)}"
            )
        print(f"  [Eval-Exclude] 评估口径排除: {'/'.join(_exclude_products)} "
              f"(仅影响 Setting A/B 统计与阈值标定, 不改动模型与训练)")
    product_col = ("product_fine" if cfg.product_granularity == "fine"
                   else "product_coarse")
    viz_enabled = bool(getattr(cfg, "evaluate_save_visualizations", False))
    viz_dir = out_dir / "visualizations"

    # ── 加载模型 ──
    if not (model_dir / "model.pt").exists():
        print("未找到 final_model/model.pt, 请先运行 python main.py train")
        return

    # ── 输入变换: raw -> PCA(沿 m/z 轴) ──
    input_transform = None
    input_pca_path = model_dir / "input_rt_pca.pkl"
    if prepared_info is not None and input_pca_path.exists():
        raise ValueError("冻结预处理输入不能再应用模型目录中的运行时 PCA，请核对数据和模型目录")
    if input_pca_path.exists():
        from input_pca import load_rt_axis_pca, RtAxisPcaTransform

        input_pca_model = load_rt_axis_pca(input_pca_path)
        input_transform = RtAxisPcaTransform(input_pca_model)
        cfg.mz_bins = int(getattr(input_pca_model, "n_components_", cfg.mz_bins))
        print(f"  [Input PCA] 已加载: {input_pca_path.name}, n_components={cfg.mz_bins}")

    # ── 全局编码器: 覆盖所有产品和批次 ──
    from sklearn.preprocessing import LabelEncoder
    import pandas as pd
    full_df = pd.read_csv(metadata_csv)
    full_df = full_df[(full_df["product_fine"] != "BLANK")
                      & (~full_df["is_special"])].reset_index(drop=True)
    global_product_enc = LabelEncoder().fit(
        sorted(full_df[product_col].unique()))
    global_batch_enc = LabelEncoder().fit(
        sorted(full_df["batch_idx"].unique()))

    # 构建模型: domain_head 大小须与训练时一致
    meta_path = model_dir / "train_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            train_meta = json.load(f)
        saved_representation = train_meta.get("input_representation")
        if saved_representation and (
            prepared_info is None
            or saved_representation != prepared_info["input_representation"]
            or train_meta.get("source_manifest_fingerprint") != prepared_info["source_manifest_fingerprint"]
        ):
            raise ValueError("当前输入类型或样本清单与训练模型不一致，请使用训练时的 prepared_dir")
        num_batches_model = train_meta["num_batches"]
        num_products_model = train_meta.get("num_products", None)
        cfg.feature_dim = int(train_meta.get("feature_dim", getattr(cfg, "feature_dim", 256)))
        cfg.proj_dim = int(train_meta.get("proj_dim", getattr(cfg, "proj_dim", 128)))
        if bool(train_meta.get("input_raw_pca_enabled", False)):
            cfg.mz_bins = int(train_meta.get("input_raw_pca_components", cfg.mz_bins))
        cfg.rt_bins = int(train_meta.get("input_raw_pca_rt_bins", cfg.rt_bins))
        saved_shape = train_meta.get("input_tensor_shape")
        if saved_shape is not None:
            if prepared_info is not None and list(saved_shape) != [cfg.in_channels, cfg.rt_bins, cfg.mz_bins]:
                raise ValueError("当前输入尺寸与模型保存的输入尺寸不一致")
            cfg.in_channels, cfg.rt_bins, cfg.mz_bins = map(int, saved_shape)
    else:
        # 回退: 从 state_dict 推断
        sd = torch.load(model_dir / "model.pt", map_location="cpu",
                        weights_only=True)
        num_batches_model = sd["domain_head.fc.2.weight"].shape[0]
        num_products_model = None

    model = GCMSConsistencyNet(num_batches_model, cfg, num_products=num_products_model).to(device)
    model.load_state_dict(torch.load(
        model_dir / "model.pt", map_location=device, weights_only=True))
    frozen_protocol = getattr(cfg, "evaluation_protocol", "standard") == "light_cnn_v1"
    if frozen_protocol:
        from train import _enable_cuda_fast_paths, _maybe_optimize_model, set_seed
        set_seed(cfg.seed, deterministic=cfg.deterministic)
        _enable_cuda_fast_paths(cfg, device)
        model = _maybe_optimize_model(model, cfg, device)

    proto_store = PrototypeStore()
    proto_dir = model_dir / "prototypes"
    if proto_dir.exists():
        proto_store.load(proto_dir)
    proto_store.open_score_base_weight = float(
        getattr(cfg, "open_score_base_weight", proto_store.open_score_base_weight)
    )
    proto_store.open_score_margin_weight = float(
        getattr(cfg, "open_score_margin_weight", proto_store.open_score_margin_weight)
    )
    print(
        "  [OpenScore] "
        f"base={proto_store.open_score_base_weight:.2f}, "
        f"margin={proto_store.open_score_margin_weight:.2f}"
    )

    def _make_loader_main(indices):
        ds = GCMSDataset(metadata_csv, product_col=product_col,
                         augmentation=None, indices=indices,
                         input_transform=input_transform)
        ds.product_enc = global_product_enc
        ds.batch_enc = global_batch_enc
        ds.df["product_label"] = global_product_enc.transform(
            ds.df[product_col])
        ds.df["batch_label"] = global_batch_enc.transform(
            ds.df["batch_idx"])
        ds.num_products = len(global_product_enc.classes_)
        ds.num_batches = len(global_batch_enc.classes_)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=False)
        return ds, loader

    def _make_loader_baseline(indices):
        ds = GCMSDataset(metadata_csv, product_col=product_col,
                         augmentation=None, indices=indices)
        ds.product_enc = global_product_enc
        ds.batch_enc = global_batch_enc
        ds.df["product_label"] = global_product_enc.transform(
            ds.df[product_col])
        ds.df["batch_label"] = global_batch_enc.transform(
            ds.df["batch_idx"])
        ds.num_products = len(global_product_enc.classes_)
        ds.num_batches = len(global_batch_enc.classes_)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=False)
        return ds, loader

    # 训练集 loader (Setting A 计算 cross-batch gap)
    _, loader_train = _make_loader_main(split["train_idx"])

    # 某些独立训练脚本只保存模型权重，没有预先保存原型库。
    # 评估时用训练集重新注册原型，保证这些 checkpoint 仍可进入统一 A/B/C 评估。
    if not proto_store.class_names:
        label_names = _resolve_product_label_name_map(loader_train)
        proto_store, _, _ = register_from_loader(
            model,
            loader_train,
            label_names,
            device,
            percentile=cfg.accept_percentile,
            cfg=cfg,
            use_spherical=getattr(cfg, "use_spherical_prototypes", True),
        )
        proto_store.save(proto_dir)
        print(f"  [Prototype] 未找到已保存原型库，已由训练集重新注册: {proto_dir}")

    # 评估口径: 可选地把被排除产品的原型也从本次评估的原型库副本中移除。
    proto_store = _maybe_drop_excluded_prototypes(proto_store, cfg)

    print(f"\n{'='*60}")
    print("单模型评估")
    print(f"{'='*60}")

    # ═══ Setting A: 批次一致性 ═══
    if split["test_batch_idx"]:
        ds_test_batch, loader_test_batch = _make_loader_main(
            split["test_batch_idx"])
        result_a = evaluate_setting_a(
            model, loader_train, loader_test_batch, proto_store,
            device, cfg, f"留出批次 {split['holdout_batches']}")

        if viz_enabled and result_a.get("records"):
            plot_embedding_tsne(
                result_a["records"],
                viz_dir / "tsne_product_settingA.png", color_by="product")
            plot_embedding_tsne(
                result_a["records"],
                viz_dir / "tsne_batch_settingA.png", color_by="batch")
            plot_score_distribution(
                result_a["records"],
                viz_dir / "score_dist_settingA.png")
    else:
        result_a = None
        print("\n── Setting A: 无留出批次测试数据 ──")

    # ═══ Stress Test: 指定困难批次，不参与选模，只做诊断 ═══
    stress_results = evaluate_stress_batches(
        model, loader_train, _make_loader_main, split,
        metadata_csv, product_col, proto_store, device, cfg)

    # ═══ Setting B: 开集检测 ═══
    if split["test_unknown_idx"] and bool(getattr(cfg, "evaluate_open_set", True)):
        # 冻结协议仅使用已知测试集；标准流程使用 val + 留出批次并集。
        known_idx = (split["test_batch_idx"] if frozen_protocol else sorted(
            set(split["val_idx"]) | set(split["test_batch_idx"])))
        _, loader_known = _make_loader_main(known_idx)
        ds_unknown, loader_unknown = _make_loader_main(split["test_unknown_idx"])

        # 校准仅使用已知产品的伪未知开发集；最终留出产品不可参与拟合。
        calibrator = None
        cal_metrics = None
        if not frozen_protocol and bool(getattr(cfg, "open_score_calibration_enabled", False)):
            try:
                print("\n── Setting B Calibration ──")
                dev_idx = sorted(set(split["val_idx"]) | set(split["test_batch_idx"]))
                calibrator, cal_metrics = fit_pseudo_unknown_calibrator(
                    model, proto_store, _make_loader_main, dev_idx, device, cfg)
                # Save calibrator
                cal_dir = out_dir / "final_model" / "calibration"
                cal_dir.mkdir(parents=True, exist_ok=True)
                try:
                    calibrator.save(cal_dir)
                except Exception as e:
                    print(f"  [Calibration] Save failed (non-fatal): {e}")
            except Exception as e:
                print(f"  [Calibration] Failed: {e}")

        if frozen_protocol:
            from light_cnn_protocol import frozen_setting_b
            _, loader_validation = _make_loader_main(split["val_idx"])
            known_records = collect_predictions(model, loader_known, proto_store, device)
            unknown_records = collect_predictions(model, loader_unknown, proto_store, device)
            validation_records = collect_predictions(model, loader_validation, proto_store, device)
            # 评估口径排除: 已知集与阈值标定集同步剔除，未知池不受影响
            known_records = _apply_eval_exclusions(known_records, cfg, "Setting B 已知集")
            validation_records = _apply_eval_exclusions(validation_records, cfg, "Setting B 阈值标定集")
            result_b = frozen_setting_b(known_records, unknown_records, validation_records)
            osm = result_b["open_set"]
            print(f"\nSetting B: known={len(known_records)}, unknown={len(unknown_records)}")
            print(f"  AUROC={osm['open_set_AUROC']:.4f}, FPR95={osm['FPR_at_95TPR']:.4f}")
            print(f"  Validation threshold={osm['validation_accept_threshold']:.5f}, "
                  f"unknown false acceptance={osm['unknown_false_acceptance']:.4f}")
            if bool(getattr(cfg, "evaluate_setting_b_breakdown", True)):
                _b_records = result_b.get("prediction_records", [])
                result_b["breakdown"] = open_set_breakdown(
                    [r for r in _b_records if r.get("evaluation_group") == "known"],
                    [r for r in _b_records if r.get("evaluation_group") == "unknown"],
                    threshold=float(osm["validation_accept_threshold"]),
                    threshold_source="validation_known_5pct",
                    seed=int(getattr(cfg, "seed", 42)),
                )
                _print_setting_b_breakdown(result_b["breakdown"])
        else:
            result_b = evaluate_setting_b(
                model, proto_store, loader_known, loader_unknown,
                device, cfg, f"留出产品 {split['holdout_products']}", calibrator=calibrator)
        if cal_metrics is not None:
            result_b["calibration"] = cal_metrics
    elif not split["test_unknown_idx"]:
        result_b = None
        print("\n── Setting B: 无留出产品测试数据 ──")
    else:
        result_b = None
        print("\n── Setting B: 已按配置跳过 ──")

    # ═══ Setting C: 少样本 ═══
    if split["test_unknown_idx"] and frozen_protocol:
        _, loader_c = _make_loader_main(split["test_unknown_idx"])
        result_c = evaluate_setting_c_frozen(
            model, loader_c, metadata_csv, split, device, cfg)
    elif split["test_unknown_idx"]:
        unknown_idx = split["test_unknown_idx"]
        ds_unknown_full = GCMSDataset(
            metadata_csv, product_col=product_col,
            augmentation=None, indices=unknown_idx,
            input_transform=input_transform)
        unknown_label_names = ds_unknown_full.get_label_name_map()

        fs_splits = few_shot_from_unknown(
            unknown_idx, metadata_csv, product_col=product_col,
            n_shot_values=cfg.n_shot_values, seed=cfg.seed)
        result_c = evaluate_setting_c(
            model, ds_unknown_full, fs_splits, unknown_label_names,
            device, cfg, f"留出产品 {split['holdout_products']}")

        # ── Few-shot 重复抽样 (fewshot_repeats>1): 降低少样本评估噪声 ──
        n_repeats = int(getattr(cfg, "fewshot_repeats", 1) or 1)
        if n_repeats > 1:
            acc_sums = {n: 0.0 for n in cfg.n_shot_values}
            f1_sums = {n: 0.0 for n in cfg.n_shot_values}
            valid_cnt = {n: 0 for n in cfg.n_shot_values}
            for rep in range(n_repeats):
                rep_seed = int(cfg.seed) + 1000 * (rep + 1)
                rep_splits = few_shot_from_unknown(
                    unknown_idx, metadata_csv, product_col=product_col,
                    n_shot_values=cfg.n_shot_values, seed=rep_seed)
                rep_c = evaluate_setting_c(
                    model, ds_unknown_full, rep_splits, unknown_label_names,
                    device, cfg, f"留出产品 {split['holdout_products']} (rep {rep+1}/{n_repeats})")
                for n_shot in cfg.n_shot_values:
                    m = rep_c["few_shot"].get(n_shot, {})
                    a = m.get("accuracy", float("nan"))
                    f = m.get("macro_f1", float("nan"))
                    if np.isfinite(a):
                        acc_sums[n_shot] += a
                        f1_sums[n_shot] += f
                        valid_cnt[n_shot] += 1
            # 用均值覆盖单次结果 (保留单次抽样的 n_ref/n_test 作为参考)
            for n_shot in cfg.n_shot_values:
                if valid_cnt[n_shot] > 0:
                    base_m = result_c["few_shot"].get(n_shot, {})
                    result_c["few_shot"][n_shot] = {
                        "accuracy": acc_sums[n_shot] / valid_cnt[n_shot],
                        "macro_f1": f1_sums[n_shot] / valid_cnt[n_shot],
                        "n_ref": base_m.get("n_ref", 0),
                        "n_test": base_m.get("n_test", 0),
                        "repeats": valid_cnt[n_shot],
                    }
            print(
                f"  [Few-shot] 已用 {n_repeats} 次重复抽样取平均 "
                f"(不同参考样本 seed), 降低少样本评估噪声"
            )
    else:
        result_c = None
        print("\n── Setting C: 无留出产品测试数据 ──")

    # ═══ Baselines: README 对比方法 ═══
    if bool(getattr(cfg, "evaluate_readme_baselines", True)):
        try:
            baselines_readme = evaluate_readme_baselines(
                split, cfg, _make_loader_baseline, metadata_csv, product_col)
        except Exception as e:
            baselines_readme = {}
            print(f"\n[README Baselines] 评估失败: {e}")
    else:
        baselines_readme = {}
        print("\n[README Baselines] 已跳过 (--skip_readme_baselines)")

    # ═══ 汇总打印 ═══
    _print_single_summary(result_a, result_b, result_c, cfg,
                          baselines_readme=baselines_readme,
                          stress_results=stress_results)
    _save_single_summary(result_a, result_b, result_c, split, out_dir,
                         baselines_readme=baselines_readme,
                         cfg=cfg, stress_results=stress_results)

    return result_a, result_b, result_c


def _print_single_summary(result_a, result_b, result_c, cfg,
                          baselines_readme=None, stress_results=None):
    """打印单模型评估汇总。"""
    print(f"\n{'='*60}")
    print("单模型评估汇总")
    print(f"{'='*60}")

    if result_a:
        pid = result_a["product_identification"]
        con = result_a["consistency_scoring"]
        rob = result_a["batch_robustness"]
        print("\nSetting A (批次一致性 — 已知产品 × 留出批次):")
        print(f"  Accuracy:          {pid['accuracy']:.4f}")
        print(f"  Macro-F1:          {pid['macro_f1']:.4f}")
        if "cross_batch_gap" in pid:
            print(f"  Cross-batch Δ:     {pid['cross_batch_gap']:.4f}")
        print(f"  Score AUROC:       {con['AUROC_correct']:.4f}")
        print(f"  Cohen's d:         {con['cohens_d']:.4f}")
        print(f"  Sil(product):      {rob['silhouette_product']:.4f}")
        print(f"  Sil(batch):        {rob['silhouette_batch']:.4f}")
        print(f"  Batch pred:        {rob['batch_predictability']:.4f}")
        _mmd_mean = rob.get("mmd_batch_mean", np.nan)
        if not np.isnan(_mmd_mean):
            _z = rob.get("mmd_z_strat", np.nan)
            _p = rob.get("mmd_p_strat", np.nan)
            _pm = rob.get("mmd_p_max", np.nan)
            print("  --- 批次效应 MMD (同产品内跨批次) ---")
            _verdict = "存在" if (not np.isnan(_p) and _p < 0.05) else "未检出"
            print(f"  平均批次效应:      {_mmd_mean:.4f}  "
                  f"(无效应时应 <{rob.get('mmd_null_q95', np.nan):.4f}; "
                  f"z={_z:.2f}, p={_p:.4f} → {_verdict})")
            print(f"  最差产品:          {rob.get('mmd_batch_argmax', '')} "
                  f"{rob.get('mmd_batch_max', np.nan):.4f}  (p={_pm:.4f})")
            print(f"  最好产品:          {rob.get('mmd_batch_argmin', '')} "
                  f"{rob.get('mmd_batch_min', np.nan):.4f}  "
                  f"(产品数={rob.get('mmd_n_products', 0)}, "
                  f"批次对数={rob.get('mmd_n_pairs', 0)})")
            _uneval = rob.get("mmd_unevaluable_products") or []
            if _uneval:
                print(f"  无法评估(仅 1 个批次): {', '.join(_uneval)}")
            _pp = rob.get("mmd_per_product") or {}
            _npairs = rob.get("mmd_pairs_per_product") or {}
            if _pp:
                _order = sorted(_pp, key=lambda k: -_pp[k])
                print("  逐产品: " + "  ".join(
                    f"{k}={_pp[k]:.3f}({_npairs.get(k, 0)}对)" for k in _order))

    if result_b:
        osm = result_b["open_set"]
        print("\nSetting B (开集检测 — 已知类 vs 留出产品类):")
        print(f"  Open-set AUROC:    {osm['open_set_AUROC']:.4f}")
        print(f"  FPR@95TPR:         {osm['FPR_at_95TPR']:.4f}")
        print(f"  Known score mean:  {osm['known_score_mean']:.4f}")
        print(f"  Unknown score mean:{osm['unknown_score_mean']:.4f}")
        _bd = result_b.get("breakdown") or {}
        if _bd:
            _macro = _bd.get("macro") or {}
            _balanced = _bd.get("class_balanced_pooled") or {}
            print(f"  Breakdown:         known-product mean FPR95="
                  f"{_macro.get('known_product_mean_FPR95', float('nan')):.4f}, "
                  f"unknown-product mean FPR95="
                  f"{_macro.get('unknown_product_mean_FPR95', float('nan')):.4f}")
            if _balanced:
                print(f"  Class-balanced:    FPR95="
                      f"{_balanced.get('FPR95_mean', float('nan')):.4f}"
                      f"±{_balanced.get('FPR95_std', float('nan')):.4f} "
                      f"({_balanced.get('n_per_class', 0)}/class)")

    if result_c:
        print("\nSetting C (少样本 — 留出产品类 N-shot 注册):")
        for n_shot in cfg.n_shot_values:
            m = result_c["few_shot"].get(n_shot, {})
            acc = m.get("accuracy", float("nan"))
            f1 = m.get("macro_f1", float("nan"))
            print(f"  {n_shot:2d}-shot: acc={acc:.4f}, f1={f1:.4f}")

    if stress_results:
        print("\nStress batches (困难批次诊断，不参与选模):")
        for batch_name, result in stress_results.items():
            pid = result["product_identification"]
            rob = result["batch_robustness"]
            print(
                f"  {batch_name}: n={result.get('n_samples', 0)}, "
                f"acc={pid['accuracy']:.4f}, macroF1={pid['macro_f1']:.4f}, "
                f"batch_pred={rob['batch_predictability']:.4f}"
            )

    if baselines_readme:
        print("\nREADME Baselines 对比:")
        cmp_all = _build_main_vs_readme_baselines(
            result_a,
            result_b,
            result_c,
            baselines_readme,
        )
        for key in README_BASELINE_ORDER:
            baseline_result = baselines_readme.get(key)
            if not baseline_result:
                continue

            name = baseline_result.get("name", key)
            mode = baseline_result.get("feature_mode", "raw")
            bb = baseline_result.get("setting_b") or {}
            bc3 = (baseline_result.get("setting_c") or {}).get("3", {})
            cmp_sb = (cmp_all.get(key) or {}).get("setting_b", {})
            cmp_sc3 = ((cmp_all.get(key) or {}).get("setting_c", {}) or {}).get("3", {})

            print(f"  [{name}] feature={mode}")
            print(
                "    Setting B: "
                f"AUROC={bb.get('open_set_AUROC', float('nan')):.4f}, "
                f"FPR95={bb.get('FPR_at_95TPR', float('nan')):.4f}"
            )
            print(
                "    Setting C 3-shot: "
                f"acc={bc3.get('accuracy', float('nan')):.4f}, "
                f"f1={bc3.get('macro_f1', float('nan')):.4f}"
            )
            print(
                "    Main-Baseline: "
                f"d_AUROC={cmp_sb.get('open_set_AUROC', float('nan')):.4f}, "
                f"d_FPR95={cmp_sb.get('FPR_at_95TPR', float('nan')):.4f}, "
                f"d_3shot={cmp_sc3.get('accuracy', float('nan')):.4f}"
            )


def _save_single_summary(result_a, result_b, result_c, split, out_dir,
                         baselines_readme=None, cfg=None,
                         stress_results=None):
    """保存单模型评估结果到 JSON。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _s(obj):
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    def _s_recursive(obj):
        if isinstance(obj, dict):
            return {str(k): _s_recursive(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_s_recursive(v) for v in obj]
        return _s(obj)

    def _export_geometry(result, prefix):
        geometry = result.get("embedding_geometry")
        if not geometry or geometry.get("status") != "ok":
            return {}
        files = {}
        for key, suffix in (("per_product", "products"), ("per_product_batch", "batches"),
                            ("prototype_distances", "prototype_distances")):
            path = out_dir / f"{prefix}_geometry_{suffix}.csv"
            pd.json_normalize(geometry[key], sep="_").to_csv(path, index=False)
            files[suffix] = path.name
        # 训练参照单独保存，便于复核训练水平，避免与留出/压力批次混合。
        train_path = out_dir / f"{prefix}_geometry_train_samples.csv"
        train_rows = [{k: v for k, v in row.items() if k != "z" and not isinstance(v, np.ndarray)}
                      for row in result.get("geometry_train_records", [])]
        pd.DataFrame(train_rows).to_csv(train_path, index=False)
        files["train_samples"] = train_path.name
        return files

    def _export_setting_a_records(records):
        """Write per-sample Setting A predictions for downstream error audits."""
        if not records:
            return {}

        rows = []
        for record in records:
            row = {}
            for key, value in record.items():
                if key == "z" or isinstance(value, np.ndarray):
                    continue
                row[key] = _s(value)
            rows.append(row)

        pred_df = pd.DataFrame(rows)
        if pred_df.empty:
            return {}

        pred_path = out_dir / "setting_a_predictions.csv"
        pred_df.to_csv(pred_path, index=False)

        if "correct" in pred_df.columns:
            err_df = pred_df[pred_df["correct"] == False].copy()
        elif {"true_class", "pred_class"}.issubset(pred_df.columns):
            err_df = pred_df[
                pred_df["true_class"].astype(str) != pred_df["pred_class"].astype(str)
            ].copy()
        else:
            err_df = pd.DataFrame()

        err_path = out_dir / "setting_a_errors.csv"
        err_df.to_csv(err_path, index=False)

        files = {
            "predictions": pred_path.name,
            "errors": err_path.name,
        }
        summary_export = {
            "n_samples": int(len(pred_df)),
            "n_errors": int(len(err_df)),
            "error_rate": float(len(err_df) / max(len(pred_df), 1)),
            "files": files,
        }

        if {"true_class", "pred_class"}.issubset(pred_df.columns):
            labels = sorted(
                set(pred_df["true_class"].astype(str))
                | set(pred_df["pred_class"].astype(str))
            )
            conf = confusion_matrix(
                pred_df["true_class"].astype(str),
                pred_df["pred_class"].astype(str),
                labels=labels,
            )
            conf_path = out_dir / "setting_a_confusion_matrix.csv"
            pd.DataFrame(conf, index=labels, columns=labels).to_csv(conf_path)
            files["confusion_matrix"] = conf_path.name

            per_class = []
            for cls_name, group in pred_df.groupby("true_class", sort=True):
                n = int(len(group))
                if "correct" in group.columns:
                    n_correct = int(group["correct"].sum())
                else:
                    n_correct = int(
                        (
                            group["true_class"].astype(str)
                            == group["pred_class"].astype(str)
                        ).sum()
                    )
                per_class.append({
                    "class": str(cls_name),
                    "n": n,
                    "correct": n_correct,
                    "wrong": n - n_correct,
                    "accuracy": float(n_correct / max(n, 1)),
                })
            summary_export["per_class"] = sorted(
                per_class,
                key=lambda x: (x["accuracy"], -x["n"], x["class"]),
            )

        return summary_export

    def _export_setting_b_records(records):
        """Write per-sample known/unknown scores used for Setting B metrics."""
        if not records:
            return {}

        columns = [
            "evaluation_group", "sample_id", "batch_name", "true_class",
            "pred_class", "correct", "prototype_accept", "open_set_score",
            "base_score", "margin_score", "consistency_score", "min_dist",
            "second_dist", "radius_norm",
            "validation_accept_threshold",
            "validation_accept",
        ]
        rows = []
        for record in records:
            row = {key: _s(record.get(key)) for key in columns}
            row["prototype_accept"] = _s(record.get("prototype_accept", record.get("is_known")))
            if "validation_accept_threshold" in record:
                row["validation_accept"] = bool(record["is_known"])
            rows.append(row)
        pred_df = pd.DataFrame(rows, columns=columns)
        pred_path = out_dir / "setting_b_predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        group_counts = pred_df["evaluation_group"].value_counts().to_dict()
        return {
            "n_samples": int(len(pred_df)),
            "n_known": int(group_counts.get("known", 0)),
            "n_unknown": int(group_counts.get("unknown", 0)),
            "file": pred_path.name,
        }

    summary = {
        "evaluation_protocol": getattr(cfg, "evaluation_protocol", "standard"),
        "evaluate_exclude_products": [
            str(p) for p in (getattr(cfg, "evaluate_exclude_products", ()) or ())
        ],
        "evaluate_drop_excluded_prototypes": bool(
            getattr(cfg, "evaluate_drop_excluded_prototypes", False)),
        "evaluate_setting_b_breakdown": bool(
            getattr(cfg, "evaluate_setting_b_breakdown", True)),
        "split": {
            "known_products": split["known_products"],
            "holdout_products": split["holdout_products"],
            "holdout_batches": split["holdout_batches"],
            "stats": split["stats"],
        },
    }

    if result_a:
        pid = result_a["product_identification"]
        summary["setting_a"] = {
            k: _s(v) for k, v in pid.items()
            if k not in ("confusion", "report")
        }
        summary["setting_a_consistency"] = {
            k: _s(v) for k, v in result_a["consistency_scoring"].items()
        }
        summary["setting_a_robustness"] = {
            k: _s(v) for k, v in result_a["batch_robustness"].items()
        }
        summary["setting_a_prediction_exports"] = _s_recursive(
            _export_setting_a_records(result_a.get("records", []))
        )
        if result_a.get("embedding_geometry"):
            summary["setting_a_embedding_geometry"] = _s_recursive(result_a["embedding_geometry"])
            summary["setting_a_embedding_geometry"]["files"] = _export_geometry(result_a, "setting_a")

    if result_b:
        summary["setting_b"] = {
            k: _s(v) for k, v in result_b["open_set"].items()
        }
        summary["setting_b_prediction_exports"] = _s_recursive(
            _export_setting_b_records(result_b.get("prediction_records", []))
        )
        if result_b.get("score_blend_used"):
            summary["setting_b_score_blend_used"] = _s_recursive(
                result_b["score_blend_used"]
            )
        if result_b.get("score_blend_diagnostics"):
            summary["setting_b_score_blend_diagnostics"] = _s_recursive(
                result_b["score_blend_diagnostics"]
            )
        if result_b.get("calibration"):
            summary["setting_b_calibration"] = _s_recursive(
                result_b["calibration"]
            )
        if result_b.get("breakdown"):
            summary["setting_b_breakdown"] = _s_recursive(
                result_b["breakdown"]
            )

    if result_c:
        summary["setting_c"] = {
            str(k): {kk: _s(vv) for kk, vv in v.items()}
            for k, v in result_c["few_shot"].items()
        }

    if stress_results:
        summary["stress_batches"] = {}
        for stress_index, (batch_name, result) in enumerate(stress_results.items(), start=1):
            summary["stress_batches"][str(batch_name)] = {
                "n_samples": int(result.get("n_samples", 0)),
                "product_identification": {
                    k: _s(v) for k, v in result["product_identification"].items()
                    if k not in ("confusion", "report")
                },
                "consistency_scoring": {
                    k: _s(v) for k, v in result["consistency_scoring"].items()
                },
                "batch_robustness": {
                    k: _s(v) for k, v in result["batch_robustness"].items()
                },
            }
            if result.get("embedding_geometry"):
                item = summary["stress_batches"][str(batch_name)]
                item["embedding_geometry"] = _s_recursive(result["embedding_geometry"])
                prefix = f"stress_{stress_index:02d}"
                item["embedding_geometry"]["files"] = _export_geometry(result, prefix)
                # 压力批次样本另存，不能覆盖主留出测试的逐样本结果。
                path = out_dir / f"{prefix}_geometry_samples.csv"
                rows = [{k: v for k, v in r.items() if k != "z" and not isinstance(v, np.ndarray)}
                        for r in result.get("records", [])]
                pd.DataFrame(rows).to_csv(path, index=False)
                item["embedding_geometry"]["files"]["samples"] = path.name

    if baselines_readme:
        summary["baselines_readme"] = {}
        for key in README_BASELINE_ORDER:
            baseline_result = baselines_readme.get(key)
            if not baseline_result:
                continue
            summary["baselines_readme"][key] = {
                "name": baseline_result.get("name", key),
                "feature_mode": baseline_result.get("feature_mode", "raw"),
                "setting_a": _s_recursive(baseline_result.get("setting_a") or {}),
                "setting_b": _s_recursive(baseline_result.get("setting_b") or {}),
                "setting_c": _s_recursive(baseline_result.get("setting_c") or {}),
            }

        # 兼容旧字段: baseline_tic_pca_mlp + main_vs_baseline
        tic = summary["baselines_readme"].get("tic_pca_mlp")
        if tic:
            summary["baseline_tic_pca_mlp"] = {
                "setting_a": tic.get("setting_a", {}),
                "setting_b": tic.get("setting_b", {}),
                "setting_c": tic.get("setting_c", {}),
            }
            summary["main_vs_baseline"] = _s_recursive(
                _build_main_vs_baseline(
                    result_a,
                    result_b,
                    result_c,
                    tic,
                )
            )

        summary["main_vs_readme_baselines"] = _s_recursive(
            _build_main_vs_readme_baselines(
                result_a,
                result_b,
                result_c,
                summary["baselines_readme"],
            )
        )

    model_path = str(getattr(cfg, "pretrained_feature_model", "") or "").strip() if cfg else ""
    summary["pretrained_feature_extractor"] = {
        "model_path": model_path,
        "arch": (str(getattr(cfg, "pretrained_feature_arch", "auto") or "auto") if cfg else "auto"),
        "layers": (str(getattr(cfg, "pretrained_feature_layers", "layer4") or "layer4") if cfg else "layer4"),
        "fuse": (str(getattr(cfg, "pretrained_feature_fuse", "concat") or "concat") if cfg else "concat"),
        "enabled": bool(model_path),
    }

    summary["main_model_backbone"] = {
        "backbone": (str(getattr(cfg, "main_backbone", "gcms") or "gcms") if cfg else "gcms"),
        "model_path": (str(getattr(cfg, "main_backbone_model", "") or "") if cfg else ""),
        "layers": (str(getattr(cfg, "main_feature_layers", "layer4") or "layer4") if cfg else "layer4"),
        "fuse": (str(getattr(cfg, "main_feature_fuse", "concat") or "concat") if cfg else "concat"),
        "transformer_patch_size": (int(getattr(cfg, "transformer_patch_size", 16)) if cfg else 16),
        "transformer_embed_dim": (int(getattr(cfg, "transformer_embed_dim", 256)) if cfg else 256),
        "transformer_depth": (int(getattr(cfg, "transformer_depth", 6)) if cfg else 6),
        "transformer_num_heads": (int(getattr(cfg, "transformer_num_heads", 8)) if cfg else 8),
        "transformer_mlp_ratio": (float(getattr(cfg, "transformer_mlp_ratio", 4.0)) if cfg else 4.0),
    }

    with open(out_dir / "evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=_s)
    print(f"\n评估结果已保存到 {out_dir / 'evaluation_summary.json'}")


# ═══════════════════════════════════════════════════════════
#  旧版: LOBO 多 fold 评估 (保留用于交叉验证)
# ═══════════════════════════════════════════════════════════

def evaluate_all_settings(fold_results, split_info, cfg):
    """汇总所有 fold 的 Setting A/B/C 评估 (LOBO 模式)。"""
    from config import get_device
    device = get_device()
    out_dir = Path(cfg.output_dir)
    viz_enabled = bool(getattr(cfg, "evaluate_save_visualizations", False))
    viz_dir = out_dir / "visualizations"

    metadata_csv = str(Path(cfg.prepared_dir) / "metadata.csv")
    product_col = ("product_fine" if cfg.product_granularity == "fine"
                   else "product_coarse")

    from dataset import GCMSDataset, few_shot_from_unknown

    unknown_idx = split_info["unknown_idx"]
    if unknown_idx:
        unknown_ds = GCMSDataset(metadata_csv, product_col=product_col,
                                 augmentation=None, indices=unknown_idx)
        unknown_loader = torch.utils.data.DataLoader(
            unknown_ds, batch_size=cfg.batch_size, shuffle=False)
        fs_splits = few_shot_from_unknown(
            unknown_idx, metadata_csv, product_col=product_col,
            n_shot_values=cfg.n_shot_values, seed=cfg.seed)
        unknown_label_names = unknown_ds.get_label_name_map()
    else:
        unknown_loader = None
        fs_splits = {}
        unknown_label_names = {}

    all_a, all_b, all_c = [], [], []

    for fi, fr in enumerate(
        tqdm(
            fold_results,
            desc="评估 folds",
            ncols=80,
            disable=not _progress_enabled(),
        )
    ):
        model = fr["model"].to(device)
        proto_store = fr["proto_store"]
        fold_name = fr["test_batch"]
        ds_train = fr["ds_train"]
        train_idx = fr.get("train_idx")

        # 无增强训练 loader (Setting A cross-batch gap)
        if train_idx is not None:
            train_noaug = GCMSDataset(
                metadata_csv, product_col=product_col,
                augmentation=None, indices=train_idx)
        else:
            train_noaug = GCMSDataset(
                metadata_csv, product_col=product_col,
                augmentation=None, indices=ds_train.df.index.tolist())
        train_noaug.product_enc = ds_train.product_enc
        train_noaug.batch_enc = ds_train.batch_enc
        train_noaug.df["product_label"] = ds_train.product_enc.transform(
            train_noaug.df[product_col])
        train_noaug.df["batch_label"] = ds_train.batch_enc.transform(
            train_noaug.df["batch_idx"])
        loader_train_noaug = torch.utils.data.DataLoader(
            train_noaug, batch_size=cfg.batch_size, shuffle=False)

        # Setting A
        a = evaluate_setting_a(
            model, loader_train_noaug, fr["loader_val"], proto_store,
            device, cfg, fold_name)
        all_a.append(a)

        # Setting B
        if unknown_loader is not None:
            b = evaluate_setting_b(
                model, proto_store, fr["loader_val"], unknown_loader,
                device, cfg, fold_name)
        else:
            b = {"open_set": {"open_set_AUROC": np.nan,
                              "FPR_at_95TPR": np.nan,
                              "known_score_mean": np.nan,
                              "unknown_score_mean": np.nan}}
        all_b.append(b)

        # Setting C
        if unknown_idx and fs_splits:
            c = evaluate_setting_c(
                model, unknown_ds, fs_splits, unknown_label_names,
                device, cfg, fold_name)
        else:
            c = {"few_shot": {}}
        all_c.append(c)

        # 可视化
        if viz_enabled and a.get("records"):
            plot_embedding_tsne(
                a["records"],
                viz_dir / f"tsne_product_{fold_name}.png",
                color_by="product")
            plot_embedding_tsne(
                a["records"],
                viz_dir / f"tsne_batch_{fold_name}.png",
                color_by="batch")
            plot_score_distribution(
                a["records"],
                viz_dir / f"score_dist_{fold_name}.png")

    _print_summary(all_a, all_b, all_c, cfg)
    _save_summary(all_a, all_b, all_c, fold_results, out_dir)

    return all_a, all_b, all_c


def _print_summary(all_a, all_b, all_c, cfg):
    """打印跨 fold 汇总。"""
    print(f"\n{'='*60}")
    print("跨批次汇总 (Leave-One-Batch-Out)")
    print(f"{'='*60}")

    accs = [a["product_identification"]["accuracy"] for a in all_a]
    f1s = [a["product_identification"]["macro_f1"] for a in all_a]
    gaps = [a["product_identification"].get("cross_batch_gap", np.nan)
            for a in all_a]
    aurocs_c = [a["consistency_scoring"]["AUROC_correct"] for a in all_a]
    cohens = [a["consistency_scoring"]["cohens_d"] for a in all_a]
    sil_p = [a["batch_robustness"]["silhouette_product"] for a in all_a]
    sil_b = [a["batch_robustness"]["silhouette_batch"] for a in all_a]
    bp = [a["batch_robustness"]["batch_predictability"] for a in all_a]

    print("\nSetting A (闭集跨批次):")
    _p("Accuracy", accs)
    _p("Macro-F1", f1s)
    _p("Cross-batch Δ", gaps)
    _p("Score AUROC", aurocs_c)
    _p("Cohen's d", cohens)
    _p("Sil(product)", sil_p)
    _p("Sil(batch)", sil_b)
    _p("Batch pred", bp)

    aurocs_os = [b["open_set"]["open_set_AUROC"] for b in all_b]
    fprs = [b["open_set"]["FPR_at_95TPR"] for b in all_b]
    print("\nSetting B (开放集):")
    _p("Open-set AUROC", aurocs_os)
    _p("FPR@95TPR", fprs)

    print("\nSetting C (少样本):")
    for n_shot in cfg.n_shot_values:
        n_accs = [c["few_shot"].get(n_shot, {}).get("accuracy", np.nan)
                  for c in all_c]
        _p(f"{n_shot}-shot Acc", n_accs)


def _p(name, values):
    clean = [v for v in values if v is not None and not np.isnan(v)]
    if clean:
        print(f"  {name:20s} {np.mean(clean):.4f} ± {np.std(clean):.4f}")


def _save_summary(all_a, all_b, all_c, fold_results, out_dir):
    """保存评估结果到 JSON。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _s(obj):
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    summary = {"folds": []}
    for i, (a, b, c) in enumerate(zip(all_a, all_b, all_c)):
        fold_data = {
            "fold": _s(fold_results[i]["fold"]),
            "test_batch": str(fold_results[i]["test_batch"]),
            "setting_a": {
                k: _s(v) for k, v in a["product_identification"].items()
                if k not in ("confusion", "report")
            },
            "setting_a_consistency": {
                k: _s(v) for k, v in a["consistency_scoring"].items()
            },
            "setting_a_robustness": {
                k: _s(v) for k, v in a["batch_robustness"].items()
            },
            "setting_b": {k: _s(v) for k, v in b["open_set"].items()},
            "setting_c": {
                str(k): {kk: _s(vv) for kk, vv in v.items()}
                for k, v in c["few_shot"].items()
            },
        }
        summary["folds"].append(fold_data)

    with open(out_dir / "evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=_s)
