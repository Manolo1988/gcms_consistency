"""
单阶段统一训练引擎:
  L = L_supcon + λ₁·L_adv + λ₂·L_proto + λ_recon·L_recon
  验证使用原型匹配准确率；训练结束后注册最终原型。

训练单一模型 (非 LOBO), 数据划分由 prepared_data/split.json 决定。
"""
from contextlib import contextmanager
import copy
import json, math, time
import os
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset, WeightedRandomSampler
from tqdm import tqdm
from sklearn.metrics import f1_score, roc_auc_score

from sklearn.preprocessing import LabelEncoder

from config import Config, apply_prepared_input_config
from dataset import (
    GCMSDataset,
    GCMSAugmentation,
    attach_shared_tensor_cache,
    compute_spec_pair_basis,
    create_data_split,
    load_data_split,
)
from models import GCMSConsistencyNet
from losses import UnifiedLoss
from register import register_from_loader


def _progress_enabled():
    """控制是否显示 tqdm 进度条。默认关闭，避免污染日志。"""
    return os.environ.get("GCMS_SHOW_PROGRESS", "0") == "1"


def _macro_f1_score(y_true, y_pred, num_classes):
    """Macro-F1 across every declared class, including classes never predicted."""
    return float(f1_score(
        y_true,
        y_pred,
        labels=np.arange(int(num_classes)),
        average="macro",
        zero_division=0,
    ))


def set_seed(seed, deterministic=False):
    """Seed every random source used by training and, optionally, CUDA kernels."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)


def _seed_worker(worker_id):
    """Seed NumPy/random inside each DataLoader worker for augmented samples."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _seed_dataloaders_enabled(cfg):
    return bool(
        getattr(cfg, "deterministic", False)
        or getattr(cfg, "seed_dataloaders", False)
    )


def _make_generator(cfg, salt):
    if not _seed_dataloaders_enabled(cfg):
        return None
    generator = torch.Generator()
    generator.manual_seed(int(getattr(cfg, "seed", 42)) + int(salt))
    return generator


def _resolve_early_stop_controls(cfg, total_epochs, initial_lr):
    """解析早停保护参数，避免在未进入收敛区时提前停止。"""
    patience = int(getattr(cfg, "early_stop_patience", 0) or 0)
    if patience <= 0:
        return {
            "enabled": False,
            "patience": 0,
            "min_epochs": 0,
            "min_lr": 0.0,
            "min_delta": 0.0,
        }

    ratio = float(getattr(cfg, "min_epoch_ratio_before_early_stop", 0.6) or 0.6)
    ratio = float(min(max(ratio, 0.0), 1.0))
    min_epochs_cfg = int(getattr(cfg, "min_epochs_before_early_stop", 0) or 0)
    min_epochs_ratio = int(np.ceil(total_epochs * ratio))
    min_epochs = max(min_epochs_cfg, min_epochs_ratio)
    min_epochs = min(max(min_epochs, 1), int(total_epochs))

    lr_ratio = float(getattr(cfg, "early_stop_min_lr_ratio", 0.2) or 0.2)
    lr_ratio = float(min(max(lr_ratio, 0.0), 1.0))
    min_lr = float(initial_lr) * lr_ratio

    min_delta = float(getattr(cfg, "early_stop_min_delta", 0.0) or 0.0)
    min_delta = max(min_delta, 0.0)

    return {
        "enabled": True,
        "patience": patience,
        "min_epochs": min_epochs,
        "min_lr": min_lr,
        "min_delta": min_delta,
    }


def _resolve_eval_interval(cfg, epoch_num, total_epochs):
    """分阶段验证频率: 搜索阶段稀疏, 收敛阶段加密。"""
    fallback = max(int(getattr(cfg, "eval_interval", 10) or 10), 1)
    search_interval = max(
        int(getattr(cfg, "eval_interval_search", fallback) or fallback), 1
    )
    final_interval = max(
        int(getattr(cfg, "eval_interval_final", fallback) or fallback), 1
    )
    final_ratio = float(getattr(cfg, "eval_final_start_ratio", 0.7) or 0.7)
    final_ratio = float(min(max(final_ratio, 0.0), 1.0))
    final_start_epoch = max(1, int(np.ceil(total_epochs * final_ratio)))
    in_final_stage = epoch_num >= final_start_epoch
    interval = final_interval if in_final_stage else search_interval
    return interval, in_final_stage


_OPEN_SELECT_MODES = {
    "open", "open_set", "open_fpr95",
    "pseudo_auroc", "pseudo_unknown_auroc",
    "pseudo_fpr95", "pseudo_1_minus_fpr95",
}


def _select_checkpoint_score(val_m, cfg):
    """Return the validation score used for best-checkpoint selection."""
    mode = str(getattr(cfg, "model_select_metric", "metric") or "metric").lower()
    aliases = {
        "val_metric": "metric",
        "val_acc": "acc",
        "accuracy": "acc",
        "acc": "acc",
        "val_auroc": "auroc_correct",
        "auroc": "auroc_correct",
        "auroc_correct": "auroc_correct",
        "open": "open_set",
        "open_set": "open_set",
        "open_fpr95": "open_set",
        "pseudo_auroc": "pseudo_unknown_auroc",
        "pseudo_unknown_auroc": "pseudo_unknown_auroc",
        "pseudo_fpr95": "pseudo_1_minus_fpr95",
        "pseudo_1_minus_fpr95": "pseudo_1_minus_fpr95",
    }
    key = aliases.get(mode, mode)
    if key not in val_m:
        print(f"    -> unknown model_select_metric={mode!r}, fallback to metric")
        key = "metric"
    value = float(val_m.get(key, float("nan")))
    if not np.isfinite(value):
        if mode in _OPEN_SELECT_MODES and np.isfinite(val_m.get("macro_f1", np.nan)):
            print("    -> pseudo-open metric unavailable, fallback to macro_f1")
            return float(val_m["macro_f1"]), "macro_f1"
        value = -1e9
    return value, key


def _checkpoint_improved(val_m, cfg, score, best_score, best_tiebreak, min_delta):
    mode = str(getattr(cfg, "model_select_metric", "metric") or "metric").lower()
    if getattr(cfg, "evaluation_protocol", "standard") == "light_cnn_v1":
        if mode in {"metric", "val_metric", "macro_f1"}:
            from light_cnn_protocol import selection_key
            return selection_key(val_m) > (best_score, best_tiebreak)
        # Explicit non-macro-F1 selection (e.g. open_set / pseudo_auroc):
        # compare select_score (passed in as score/best_score) with balanced_accuracy tiebreak.
        return (float(score), float(val_m.get("balanced_accuracy", 0.0))) > (
            float(best_score), float(best_tiebreak)
        )
    return score > best_score + min_delta


def _save_model_selection_artifacts(model, cfg, epoch_num, val_m,
                                    select_score, select_key):
    """Persist validation trajectory artifacts for proxy-ranking diagnostics."""
    if not bool(getattr(cfg, "model_select_save_checkpoints", False)):
        return
    root = Path(cfg.output_dir) / "model_selection_checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    state = _model_state_dict_for_save(model)
    torch.save(state, root / f"epoch_{int(epoch_num):04d}.pt")
    metrics = {"epoch": int(epoch_num), "select_key": str(select_key),
               "select_score": float(select_score)}
    for key, value in val_m.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            metrics[key] = float(value)
        elif key in {"pseudo_unknown_products"}:
            metrics[key] = list(value)
    with open(root / "validation_metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics, ensure_ascii=False, allow_nan=True) + "\n")


@torch.no_grad()
def _validate_open_set_proxy(model, val_dataset, val_loader, proto_store,
                             label_names, device, cfg):
    """Compute development-only pseudo-unknown metrics."""
    from evaluate import collect_predictions, few_shot_evaluate, open_set_metrics

    product_col = ("product_fine" if cfg.product_granularity == "fine"
                   else "product_coarse")
    products = val_dataset.df[product_col].astype(str).to_numpy()
    counts = {p: int((products == p).sum()) for p in np.unique(products)}
    min_samples = max(int(getattr(
        cfg, "model_select_pseudo_unknown_min_samples", 5) or 5), 3)
    requested = [x.strip() for x in str(getattr(
        cfg, "model_select_pseudo_unknown_products", ""
    )).split(",") if x.strip()]
    candidates = [p for p in requested if counts.get(p, 0) >= min_samples]
    if not candidates:
        candidates = [p for p, n in sorted(counts.items()) if n >= min_samples]
    candidates = candidates[:max(int(getattr(
        cfg, "model_select_pseudo_unknown_max_products", 2) or 2), 1)]

    aurocs, fprs, used = [], [], []
    for product in candidates:
        if product not in proto_store.class_names:
            continue
        pseudo_store = copy.deepcopy(proto_store)
        pseudo_store.class_names.remove(product)
        for mapping in (pseudo_store.prototypes, pseudo_store.radii,
                        pseudo_store.spherical_prototypes,
                        pseudo_store.spherical_radii):
            mapping.pop(product, None)
        records = collect_predictions(
            model, val_loader, pseudo_store, device,
            reject_factor=cfg.reject_threshold_factor)
        unknown = [r for r in records if r["true_class"] == product]
        known = [r for r in records if r["true_class"] != product]
        if len(unknown) < min_samples or len(known) < min_samples:
            continue
        metrics = open_set_metrics(known, unknown)
        auroc = float(metrics.get("open_set_AUROC", np.nan))
        fpr95 = float(metrics.get("FPR_at_95TPR", np.nan))
        if np.isfinite(auroc) and np.isfinite(fpr95):
            aurocs.append(auroc)
            fprs.append(fpr95)
            used.append(product)

    pseudo_auroc = float(np.mean(aurocs)) if aurocs else float("nan")
    pseudo_fpr95 = float(np.mean(fprs)) if fprs else float("nan")
    shot3 = float("nan")
    eligible = [p for p, n in sorted(counts.items()) if n >= 4]
    if len(eligible) >= 2:
        rng = np.random.RandomState(int(getattr(cfg, "seed", 42) or 42) + 3107)
        ref_idx, test_idx = [], []
        for product in eligible:
            local_idx = np.flatnonzero(products == product).tolist()
            rng.shuffle(local_idx)
            ref_idx.extend(local_idx[:3])
            test_idx.extend(local_idx[3:])
        if ref_idx and test_idx:
            fewshot_m = few_shot_evaluate(
                model, val_dataset, ref_idx, test_idx,
                label_names, device, cfg)
            shot3 = float(fewshot_m.get("accuracy", np.nan))

    select_score = float("nan")
    if np.isfinite(pseudo_auroc) and np.isfinite(pseudo_fpr95):
        select_score = 0.45 * pseudo_auroc + 0.35 * (1.0 - pseudo_fpr95)
        if np.isfinite(shot3):
            select_score += 0.20 * shot3
        else:
            select_score /= 0.80
    return {"open_set": select_score,
            "pseudo_unknown_auroc": pseudo_auroc,
            "pseudo_unknown_fpr95": pseudo_fpr95,
            "pseudo_1_minus_fpr95": (1.0 - pseudo_fpr95 if np.isfinite(pseudo_fpr95)
                                     else float("nan")),
            "fewshot_3shot_acc": shot3,
            "pseudo_unknown_products": used}


def _warmup_guard_stop(val_acc, epoch_num, guard_epoch, cfg):
    """Return whether warmup guard should stop this run."""
    guard_enabled = bool(getattr(cfg, "warmup_guard_enabled", False))
    if not guard_enabled or epoch_num != guard_epoch:
        return False

    guard_ref = float(getattr(cfg, "warmup_guard_best_at_epoch", 0.0) or 0.0)
    if guard_ref <= 0:
        print("    -> warmup guard skipped: missing warmup reference")
        return False

    guard_compare_best = bool(getattr(cfg, "warmup_guard_compare_best", True))
    guard_ratio = float(getattr(cfg, "warmup_guard_min_ratio", 1.0) or 1.0)
    guard_ratio = float(min(max(guard_ratio, 0.0), 1.0))
    min_allowed = guard_ref if guard_compare_best else (guard_ref * guard_ratio)
    if val_acc >= min_allowed:
        return False

    rule_info = (
        f"absolute_ref@{guard_epoch}"
        if guard_compare_best
        else f"ref@{guard_epoch}*ratio={guard_ratio:.2f}"
    )
    print(
        f"    -> warmup guard stop: val_acc={val_acc:.3f} < "
        f"{min_allowed:.3f} (ref={guard_ref:.3f}, {rule_info})"
    )
    return True


def _loader_runtime_kwargs(cfg, device, generator=None):
    workers = max(int(getattr(cfg, "dataloader_workers", 0) or 0), 0)
    pin_memory_cfg = bool(getattr(cfg, "dataloader_pin_memory", True))
    pin_memory = bool(pin_memory_cfg and getattr(device, "type", "cpu") == "cuda")

    kwargs = {
        "num_workers": workers,
        "pin_memory": pin_memory,
    }
    if _seed_dataloaders_enabled(cfg):
        kwargs["worker_init_fn"] = _seed_worker
        if generator is not None:
            kwargs["generator"] = generator
    if workers > 0:
        kwargs["persistent_workers"] = bool(
            getattr(cfg, "dataloader_persistent_workers", True)
        )
        kwargs["prefetch_factor"] = max(
            int(getattr(cfg, "dataloader_prefetch_factor", 2) or 2), 1
        )
    return kwargs


def _cuda_amp_enabled(cfg, device):
    return bool(
        not getattr(cfg, "deterministic", False)
        and getattr(cfg, "amp_enabled", True)
        and getattr(device, "type", "cpu") == "cuda"
        and torch.cuda.is_available()
    )


def _amp_dtype(cfg):
    dtype_name = str(getattr(cfg, "amp_dtype", "float16") or "float16").lower()
    if dtype_name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    return torch.float16


def _channels_last_enabled(cfg, device):
    return bool(
        getattr(cfg, "channels_last", True)
        and getattr(device, "type", "cpu") == "cuda"
    )


def _move_batch_to_device(batch, device, channels_last=False):
    batch_dev = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            v = v.to(device, non_blocking=True)
            if k in {"input", "input_rt_pair", "input_spec_pair"} and channels_last and v.ndim == 4:
                v = v.contiguous(memory_format=torch.channels_last)
        batch_dev[k] = v
    return batch_dev


def _build_lr_scheduler(optimizer, total_epochs, warmup_epochs=0):
    """Build cosine scheduler with optional linear warmup (warmup=0 keeps exact legacy behavior)."""
    w = int(warmup_epochs or 0)
    total = max(int(total_epochs), 1)
    if w <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)
    if w >= total:
        raise ValueError(f"lr_warmup_epochs ({w}) must be < epochs ({total})")

    def lr_lambda(epoch_idx):
        if epoch_idx < w:
            return float(epoch_idx + 1) / float(w)
        progress = min(max(float(epoch_idx - w) / float(max(total - w, 1)), 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _enable_cuda_fast_paths(cfg, device):
    if getattr(device, "type", "cpu") != "cuda":
        return
    deterministic = bool(getattr(cfg, "deterministic", False))
    cudnn_det = bool(deterministic or getattr(cfg, "cudnn_deterministic", False))
    use_benchmark = bool(
        not cudnn_det and getattr(cfg, "cuda_benchmark", True)
    )
    torch.backends.cudnn.benchmark = use_benchmark
    torch.backends.cudnn.deterministic = cudnn_det
    if deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.set_float32_matmul_precision("highest")
        except Exception:
            pass
        return
    allow_tf32 = bool(getattr(cfg, "allow_tf32", True))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    try:
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    except Exception:
        pass


def _maybe_optimize_model(model, cfg, device):
    if _channels_last_enabled(cfg, device):
        model = model.to(memory_format=torch.channels_last)

    if bool(getattr(cfg, "torch_compile", False)) and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
            print("  torch.compile: enabled")
        except Exception as exc:
            print(f"  torch.compile: disabled ({exc})")
    return model


def _model_state_dict_for_save(model):
    return getattr(model, "_orig_mod", model).state_dict()


def _load_model_state(model, state_dict, strict=True):
    getattr(model, "_orig_mod", model).load_state_dict(state_dict, strict=strict)


def _build_proto_subset_loader(dataset, cfg, device):
    """训练中期验证: 仅用训练子集构原型, 降低验证成本。"""
    n_total = len(dataset)
    if n_total <= 0:
        return None

    ratio = float(getattr(cfg, "proto_val_subset_ratio", 0.35) or 0.35)
    ratio = float(min(max(ratio, 0.0), 1.0))
    min_samples = max(int(getattr(cfg, "proto_val_subset_min_samples", 256) or 256), 1)
    max_samples = max(int(getattr(cfg, "proto_val_subset_max_samples", 1024) or 1024), min_samples)

    target = int(round(n_total * ratio))
    target = max(target, min_samples)
    target = min(target, max_samples, n_total)
    if target >= n_total:
        return None

    labels = dataset.df["product_label"].to_numpy(dtype=np.int64)
    rng = np.random.RandomState(int(getattr(cfg, "seed", 42) or 42) + 2026)

    chosen = []
    all_idx = np.arange(n_total)
    for cls in np.unique(labels):
        cls_idx = all_idx[labels == cls]
        if len(cls_idx) == 0:
            continue
        chosen.append(int(rng.choice(cls_idx)))

    chosen = list(dict.fromkeys(chosen))
    if len(chosen) < target:
        pool = np.setdiff1d(all_idx, np.array(chosen, dtype=np.int64), assume_unique=False)
        need = target - len(chosen)
        if need > 0 and len(pool) > 0:
            extra = rng.choice(pool, size=min(need, len(pool)), replace=False)
            chosen.extend(extra.tolist())

    chosen = sorted(set(int(i) for i in chosen))
    if len(chosen) >= n_total:
        return None

    subset = Subset(dataset, chosen)
    return DataLoader(
        subset,
        batch_size=cfg.batch_size,
        shuffle=False,
        **_loader_runtime_kwargs(cfg, device),
    )


def build_loaders(metadata_csv, train_idx, val_idx, cfg, product_col,
                  input_transform=None, device=None, augmentation_enabled=True):
    if getattr(cfg, "rt_pair_enabled", False) and not augmentation_enabled:
        raise ValueError("RT 成对训练要求启用训练集增强")
    if getattr(cfg, "spec_pair_enabled", False) and not augmentation_enabled:
        raise ValueError("非RT谱形配对训练要求启用训练集增强")
    aug = GCMSAugmentation(cfg) if augmentation_enabled else None
    if aug is not None and aug.rt_pair_enabled:
        print(
            "  [RT pair] 两路原有损失取平均；"
            f"lambda_rt_consistency={float(cfg.lambda_rt_consistency):g}, "
            f"configured_max={float(cfg.rt_pair_shift_seconds):g}s, "
            f"actual_max={aug.rt_pair_max_points * aug.rt_pair_step_seconds:.4f}s, "
            f"step={aug.rt_pair_step_seconds:.4f}s；"
            "验证/原型注册使用无增强输入"
        )
    ds_train = GCMSDataset(metadata_csv, product_col=product_col,
                                                     augmentation=aug, indices=train_idx,
                                                     input_transform=input_transform)
    if aug is not None and getattr(aug, "spec_pair_enabled", False):
        spec_basis_info = compute_spec_pair_basis(
            ds_train, product_col,
            num_pcs=int(getattr(cfg, "spec_pair_num_pcs", 20)),
            input_transform=input_transform,
        )
        aug.set_spec_pair_basis(
            spec_basis_info["basis"], spec_basis_info["resid_norm_median"]
        )
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "spec_pair_basis.npz",
            basis=spec_basis_info["basis"],
            pc_explained_var_ratio=np.asarray(
                spec_basis_info["pc_explained_var_ratio"], dtype=np.float32
            ),
        )
        basis_meta = {
            k: v for k, v in spec_basis_info.items() if k != "basis"
        }
        basis_meta["lambda_spec_consistency"] = float(
            getattr(cfg, "lambda_spec_consistency", 0.0)
        )
        (out_dir / "spec_pair_basis_meta.json").write_text(
            json.dumps(basis_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"  [Spec pair] 仅用训练集 train_idx ({spec_basis_info['num_train_samples']} 样本, "
            f"{spec_basis_info['num_groups']} 个批次×产品组) 拟合非RT漂移基: "
            f"K={spec_basis_info['basis'].shape[0]}, 累计方差占比={spec_basis_info['basis_total_var_share']:.4f}, "
            f"残差范数中位数={spec_basis_info['resid_norm_median']:.2f}, "
            f"范数系数范围=[{aug.spec_pair_norm_min:g}, {aug.spec_pair_norm_max:g}], "
            f"lambda_spec_consistency={float(getattr(cfg, 'lambda_spec_consistency', 0.0)):g}；"
            "验证/原型注册使用无增强输入"
        )
    ds_val = GCMSDataset(metadata_csv, product_col=product_col,
                                                 augmentation=None, indices=val_idx,
                                                 input_transform=input_transform)

    # 统一编码器: 合并 train/val 所有可能的标签值，避免 LOBO 中
    # 验证批次不在训练编码器中的问题
    all_batch_vals = sorted(
        set(ds_train.df["batch_idx"].unique())
        | set(ds_val.df["batch_idx"].unique())
    )
    all_product_vals = sorted(
        set(ds_train.df[product_col].unique())
        | set(ds_val.df[product_col].unique())
    )

    shared_batch_enc = LabelEncoder().fit(all_batch_vals)
    shared_product_enc = LabelEncoder().fit(all_product_vals)

    for ds in (ds_train, ds_val):
        ds.product_enc = shared_product_enc
        ds.batch_enc = shared_batch_enc
        ds.df["product_label"] = shared_product_enc.transform(
            ds.df[product_col]
        )
        ds.df["batch_label"] = shared_batch_enc.transform(
            ds.df["batch_idx"]
        )
        ds.num_products = len(shared_product_enc.classes_)
        ds.num_batches = len(shared_batch_enc.classes_)

    device = torch.device("cpu") if device is None else device
    train_loader_generator = _make_generator(cfg, 101)
    val_loader_generator = _make_generator(cfg, 102)
    sampler_generator = _make_generator(cfg, 103)
    loader_kwargs = _loader_runtime_kwargs(
        cfg, device, generator=train_loader_generator
    )
    loader_train = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        sampler=_build_balanced_sampler(ds_train, generator=sampler_generator),
        drop_last=True,
        **_loader_runtime_kwargs(cfg, device, generator=val_loader_generator),
    )
    loader_val = DataLoader(
        ds_val,
        batch_size=cfg.batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return ds_train, ds_val, loader_train, loader_val


def _build_input_transform_for_training(cfg, metadata_csv, train_idx):
    """可选输入变换: raw tensor 先做 RT 轴 PCA 再送入 README 主模型。"""
    prepared_info = apply_prepared_input_config(cfg)
    if prepared_info is not None:
        split = load_data_split(cfg)
        if sorted(map(int, train_idx)) != sorted(map(int, split["train_idx"])):
            raise ValueError("预处理对照张量只适用于冻结的训练划分，不能另建交叉验证划分")
        print(
            f"  [Input] {prepared_info['input_representation']}: "
            f"直接使用落盘张量 {cfg.in_channels}x{cfg.rt_bins}x{cfg.mz_bins}，不再拟合 PCA"
        )
        return None, None
    enabled = bool(getattr(cfg, "input_raw_pca_enabled", False))
    if not enabled:
        return None, None

    n_comp = int(getattr(cfg, "input_raw_pca_components", 128) or 128)

    grid_info_path = Path(cfg.prepared_dir) / "grid_info.json"
    if grid_info_path.exists():
        try:
            grid_info = json.loads(grid_info_path.read_text(encoding="utf-8"))
            if bool(grid_info.get("input_pca_precomputed", False)):
                precomputed_comp = int(grid_info.get("input_pca_components", n_comp))
                precomputed_rt = int(grid_info.get("input_pca_rt_bins", cfg.rt_bins))
                cfg.rt_bins = precomputed_rt
                cfg.mz_bins = precomputed_comp
                setattr(cfg, "_input_pca_precomputed_active", True)
                print(
                    "  [Input PCA] 检测到 prepared_data 已预先分解, "
                    f"直接使用落盘 tensor (rt_bins={precomputed_rt}, n_components={precomputed_comp})"
                )
                return None, None
        except Exception as e:
            print(f"  [Input PCA] 读取 grid_info 失败, 回退运行时 PCA: {e}")

    from input_pca import RtAxisPcaTransform, load_or_fit_rt_axis_pca

    cache_root = Path(cfg.prepared_dir) / "cache" / "input_pca"
    print(f"  [Input PCA] 检查缓存: n_components={n_comp}, cache_dir={cache_root}")
    pca_model, pca_meta, cache_hit, cache_model_path = load_or_fit_rt_axis_pca(
        metadata_csv=metadata_csv,
        indices=train_idx,
        n_components=n_comp,
        cache_root=cache_root,
    )
    source = "cache_hit" if cache_hit else "cache_miss_fit"
    print(
        f"  [Input PCA] 准备完成({source}): "
        f"samples={pca_meta.get('n_tensors', 'na')}, rows={pca_meta.get('n_rows', 'na')}, "
        f"width={pca_meta.get('input_width', 'na')}->{pca_meta.get('n_components', n_comp)}, "
        f"model={cache_model_path}"
    )

    # 解码器重建尺寸需要和变换后的输入宽度保持一致。
    cfg.mz_bins = int(n_comp)
    return RtAxisPcaTransform(pca_model), pca_model


def _attach_focal_class_weights(cfg, ds_train):
    """根据训练集类别分布，用有效样本数加权生成 FocalLoss 的 alpha，
    并写回 cfg.focal_alpha。少数类权重更大。
    """
    if ds_train is None or not hasattr(ds_train, "df"):
        return
    labels = ds_train.df["product_label"].to_numpy()
    if labels.size == 0:
        return
    counts = np.bincount(labels, minlength=int(ds_train.num_products))
    # 有效样本数加权 (Cui et al. 2019), beta 越小越强调少数类
    beta = float(getattr(cfg, "focal_beta", 0.999))
    eps = 1e-6
    en = (1.0 - beta ** counts) / (1.0 - beta)
    en = np.maximum(en, eps)
    alpha = en.min() / en            # 少数类权重更大
    alpha = alpha / alpha.mean()     # 归一化到均值 1，保持损失尺度
    cfg.focal_alpha = alpha.astype(np.float32)
    print("  [Focal] class weights (alpha):",
          np.round(alpha, 3).tolist())


def _build_balanced_sampler(dataset, generator=None):
    """
    SAIM 风格类别均衡采样器。

    参考 gyfseer/SAIM base_dataset.py 的 prob_based_sample:
    每个类采样等量样本, 类内按 softmax(score) 概率分布采样。
    此处初始 score 均为 1.0 (等概率), 保证少数类不被淹没。

    原理: 先计算每个样本的采样权重 = 1 / (该类的样本数),
    使得总体采样时各类期望出现次数相等。
    """
    labels = dataset.df["product_label"].values
    class_counts = np.bincount(labels)
    # 权重 = 1 / class_count (每个样本)
    weights = 1.0 / class_counts[labels]
    sampler = WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )
    return sampler


@contextmanager
def _frozen_batchnorm_for_aux(model):
    """临时将所有 BatchNorm 切为 eval 模式，保留梯度但冻结 running 统计量。

    用于训练期伪未知前向：既防止少量 RJD 样本污染已知类的 running_mean/var，
    也让 RJD 按已知类统计量(而非 RJD 自己的小批统计量)做归一化。
    """
    bn_states = []
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            bn_states.append((module, module.training))
            module.eval()
    try:
        yield
    finally:
        for module, was_training in bn_states:
            module.train(was_training)


class _AuxPrototypeBuffer:
    """滑动窗口原型缓冲：公式与 PrototypeStore.register 一致(均值中心 + 95% 半径)。

    接收 Dropout 前的归一化嵌入 z_consistency(与推理 encode 尺度对齐)，
    只用于训练期伪未知推离损失的参考目标，不参与正式原型注册，也不进分类头。
    """

    def __init__(self, num_classes, target_radius_norm=1.2, capacity=64):
        self.num_classes = int(num_classes)
        self.target = float(target_radius_norm)
        self.capacity = max(int(capacity), 4)
        self._z = {c: [] for c in range(self.num_classes)}

    def update(self, z_main, labels_main):
        z = z_main.detach()
        y = labels_main.detach()
        for c in range(self.num_classes):
            sel = z[y == c]
            for row in sel:
                self._z[c].append(row)
            if len(self._z[c]) > self.capacity:
                self._z[c] = self._z[c][-self.capacity:]

    def loss(self, z_aux):
        import torch.nn.functional as F
        valid = [c for c in range(self.num_classes) if len(self._z[c]) >= 2]
        if not valid or z_aux.shape[0] == 0:
            zero = (z_aux.sum() * 0.0)
            return zero, zero.detach()
        protos, radii = [], []
        for c in valid:
            buf = torch.stack(self._z[c], dim=0).float()
            proto = buf.mean(dim=0)
            d = torch.linalg.vector_norm(buf - proto.unsqueeze(0), dim=1)
            r = torch.quantile(d, 0.95).clamp(min=1e-6)
            protos.append(proto)
            radii.append(r)
        P = torch.stack(protos, dim=0).to(z_aux.device)
        R = torch.stack(radii, dim=0).to(z_aux.device)
        dist = torch.cdist(z_aux.float(), P.float())
        d1, idx = dist.min(dim=1)
        nd1 = d1 / R[idx]
        loss = F.relu(self.target - nd1).mean()
        return loss, nd1.mean().detach()


def _build_aux_unknown_loader(metadata_csv, cfg, product_col, ds_train,
                              input_transform, steps_per_epoch, device):
    """构建训练期伪未知 DataLoader；lambda_aux_unknown<=0 时完全惰性返回(不碰 RNG)。"""
    lam = float(getattr(cfg, "lambda_aux_unknown", 0.0) or 0.0)
    if lam <= 0:
        return None, None
    if getattr(cfg, "rt_pair_enabled", False) or getattr(cfg, "spec_pair_enabled", False):
        raise ValueError("lambda_aux_unknown 暂不与 rt_pair/spec_pair 同时开启")
    split_path = Path(cfg.prepared_dir) / "split.json"
    with open(split_path, encoding="utf-8") as f:
        split = json.load(f)
    aux_idx = list(split.get("aux_unknown_train_idx", []) or [])
    if not aux_idx:
        raise ValueError(
            "开启 --lambda_aux_unknown 后需要 split.json 含非空 aux_unknown_train_idx；"
            "请使用 --prepared_dir 指向 dual_channel_no_pca_sixclass_auxunknown"
        )
    aux_bs = int(getattr(cfg, "aux_unknown_batch_size", 16) or 16)
    ds_aux = GCMSDataset(
        metadata_csv, product_col=product_col, augmentation=ds_train.aug,
        indices=aux_idx, input_transform=input_transform,
    )
    sampler = RandomSampler(
        ds_aux, replacement=True, num_samples=int(steps_per_epoch) * aux_bs,
        generator=_make_generator(cfg, 105),
    )
    loader_aux = DataLoader(
        ds_aux, batch_size=aux_bs, sampler=sampler, drop_last=True,
        **_loader_runtime_kwargs(cfg, device, generator=_make_generator(cfg, 106)),
    )
    return loader_aux, ds_aux


def train_one_epoch(model, loader, criterion, optimizer, device, epoch,
                    total_epochs, cfg=None, scaler=None, loader_aux=None,
                    aux_buffer=None):
    model.train()
    running = {}
    amp_enabled = _cuda_amp_enabled(cfg, device) if cfg is not None else False
    amp_dtype = _amp_dtype(cfg) if cfg is not None else torch.float16
    channels_last = _channels_last_enabled(cfg, device) if cfg is not None else False
    rt_pair_enabled = bool(getattr(cfg, "rt_pair_enabled", False))
    spec_pair_enabled = bool(getattr(cfg, "spec_pair_enabled", False))

    # DANN alpha 渐进增大
    p = epoch / total_epochs
    alpha = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
    if cfg is None or float(getattr(cfg, "lambda_adv", 0)) > 0:
        model.domain_head.set_alpha(alpha)

    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch+1}/{total_epochs}",
        leave=False,
        ncols=100,
        disable=not _progress_enabled(),
    )
    aux_iter = iter(loader_aux) if loader_aux is not None else None
    lam_aux = float(getattr(cfg, "lambda_aux_unknown", 0.0) or 0.0) if cfg is not None else 0.0
    for batch in pbar:
        batch_dev = _move_batch_to_device(
            batch, device, channels_last=channels_last
        )
        if loader_aux is not None:
            try:
                aux_batch = next(aux_iter)
            except StopIteration:
                aux_iter = iter(loader_aux)
                aux_batch = next(aux_iter)
            aux_x = _move_batch_to_device(
                aux_batch, device, channels_last=channels_last
            )["input"]
        x = batch_dev["input"]
        if rt_pair_enabled and "input_rt_pair" not in batch_dev:
            raise ValueError("已启用 RT 成对训练，但当前 batch 缺少 input_rt_pair")
        if rt_pair_enabled and batch_dev["input_rt_pair"].shape != x.shape:
            raise ValueError("RT 成对训练两路输入的形状必须相同")

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
        ):
            out = model(
                x,
                batch_id=(batch_dev["batch"]
                          if (cfg is not None
                              and getattr(cfg, "recon_batch_conditioning", False))
                          else None),
            )
            if spec_pair_enabled:
                if "input_spec_pair" not in batch_dev:
                    raise ValueError("已启用非RT谱形配对训练，但当前 batch 缺少 input_spec_pair")
                paired_out = model(
                    batch_dev["input_spec_pair"],
                    batch_id=(batch_dev["batch"]
                              if getattr(cfg, "recon_batch_conditioning", False)
                              else None),
                )
                losses = criterion.forward_paired_spec(out, paired_out, batch_dev)
                losses["spec_pair_norm_ratio"] = (
                    batch_dev["spec_pair_norm_ratio"].float().mean()
                )
            elif rt_pair_enabled:
                # 两组均做两次相同结构的前向；不能按一致性权重跳过第二路。
                paired_out = model(
                    batch_dev["input_rt_pair"],
                    batch_id=(batch_dev["batch"]
                              if getattr(cfg, "recon_batch_conditioning", False)
                              else None),
                )
                losses = criterion.forward_paired(out, paired_out, batch_dev)
                losses["rt_shift_abs_seconds"] = (
                    batch_dev["rt_pair_shift_seconds"].float().abs().mean()
                )
            else:
                losses = criterion(out, batch_dev)
            if loader_aux is not None and aux_buffer is not None and lam_aux > 0:
                if not (out.get("z_consistency_pre_dropout", False)
                        and out.get("z_consistency") is not None):
                    raise ValueError(
                        "lambda_aux_unknown 要求模型提供 Dropout 前的归一化嵌入 z_consistency；"
                        "当前骨干暂不支持"
                    )
                with _frozen_batchnorm_for_aux(model):
                    aux_out = model(aux_x, batch_id=None)
                if not (aux_out.get("z_consistency_pre_dropout", False)
                        and aux_out.get("z_consistency") is not None):
                    raise ValueError(
                        "lambda_aux_unknown 要求模型在伪未知前向中也提供 Dropout 前的 z_consistency"
                    )
                aux_buffer.update(out["z_consistency"], batch_dev["product"])
                l_aux, aux_nd1 = aux_buffer.loss(aux_out["z_consistency"])
                losses["aux_unknown"] = l_aux
                losses["aux_radius_norm_d1"] = aux_nd1
                loss = losses["total"] + lam_aux * l_aux
            else:
                loss = losses["total"]

        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        for k, v in losses.items():
            running[k] = running.get(k, 0.0) + v.item()

        pbar.set_postfix(loss=f"{loss.item():.3f}")

    n = max(len(loader), 1)
    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def validate_with_prototypes(model, train_loader_noaug, val_loader,
                              label_names, device, cfg):
    """构建训练集原型，在验证集和训练集上做原型匹配评估。"""
    model.eval()
    proto_store, train_z, train_labels = register_from_loader(
        model, train_loader_noaug, label_names, device,
        percentile=cfg.accept_percentile,
        cfg=cfg,
        use_spherical=getattr(cfg, "use_spherical_prototypes", True))

    # ── 训练集自检: train_proto_acc ──
    train_preds = proto_store.predict(train_z, use_spherical=False)["pred_idx"].cpu().numpy()
    train_labels_np = train_labels.cpu().numpy()
    train_correct = (train_preds == train_labels_np).sum()
    train_total = len(train_labels_np)
    train_proto_acc = float(train_correct) / max(train_total, 1)

    # ── 验证集评估 ──
    all_val_preds = []
    all_val_labels = []
    correct, total = 0, 0
    correct_flags = []
    score_vals = []
    for batch in tqdm(
        val_loader,
        desc="验证",
        leave=False,
        ncols=80,
        disable=not _progress_enabled(),
    ):
        x = batch["input"].to(device, non_blocking=True)
        if _channels_last_enabled(cfg, device) and x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        z = model.encode(x)
        result = proto_store.predict(z, use_spherical=False)
        preds = result["pred_idx"].cpu()
        labels = batch["product"]
        corr = (preds == labels)
        correct += corr.sum().item()
        total += len(labels)
        correct_flags.extend(corr.numpy().astype(int).tolist())
        score_vals.extend(result["scores"].detach().cpu().numpy().tolist())
        all_val_preds.extend(preds.numpy().tolist())
        all_val_labels.extend(labels.numpy().tolist())

    val_acc = correct / max(total, 1)
    auroc_correct = float("nan")
    if len(set(correct_flags)) > 1:
        auroc_correct = float(roc_auc_score(correct_flags, score_vals))

    val_metric = val_acc
    if not np.isnan(auroc_correct):
        val_metric = val_acc + 0.05 * auroc_correct

    # ── Per-class accuracy + confusion matrix ──
    per_class_acc = {}
    all_labels_arr = np.array(all_val_labels)
    all_preds_arr = np.array(all_val_preds)
    # Use integer label ids for the matrix; proto_store.class_names are strings.
    n_classes = len(proto_store.class_names)
    all_class_names = [
        str(label_names.get(i, proto_store.class_names[i]))
        for i in range(n_classes)
    ]
    conf_mat = np.zeros((n_classes, n_classes), dtype=int)
    for lbl in np.unique(all_labels_arr):
        mask = all_labels_arr == lbl
        per_class_acc[label_names.get(lbl, str(lbl))] = float(
            (all_preds_arr[mask] == lbl).mean()
        )
    for t, p in zip(all_labels_arr, all_preds_arr):
        ti = int(t)
        pi = int(p)
        if 0 <= ti < n_classes and 0 <= pi < n_classes:
            conf_mat[ti, pi] += 1
    # Build readable confusion string
    class_names_short = [str(c)[:5] for c in all_class_names]
    conf_lines = ["confusion (row=true, col=pred):"]
    header = f"{'':>6s} " + " ".join(f"{n:>5s}" for n in class_names_short)
    conf_lines.append(header)
    for i, name in enumerate(all_class_names):
        row_str = " ".join(f"{conf_mat[i,j]:5d}" for j in range(n_classes))
        conf_lines.append(f"{str(name)[:6]:>6s} [{row_str}]")
    conf_str = "\n       ".join(conf_lines)

    # ── Prototype radii (use store.radii for raw, store.spherical_radii for spherical) ──
    radii = {}
    raw_radii = getattr(proto_store, "radii", {})
    sph_radii = getattr(proto_store, "spherical_radii", {})
    for name in proto_store.prototypes:
        radii[name] = {
            "raw": float(raw_radii.get(name, float("nan"))),
            "sph": float(sph_radii.get(name, float("nan"))),
        }

    return {
        "acc": float(val_acc),
        "macro_f1": _macro_f1_score(all_labels_arr, all_preds_arr, n_classes),
        "balanced_accuracy": float(np.mean(
            np.divide(conf_mat.diagonal(), conf_mat.sum(axis=1),
                      out=np.zeros(n_classes), where=conf_mat.sum(axis=1) > 0))),
        "auroc_correct": float(auroc_correct),
        "metric": float(val_metric),
        "train_proto_acc": float(train_proto_acc),
        "per_class_acc": per_class_acc,
        "radii": radii,
        "confusion": conf_str,
    }, proto_store


def run_fold(fold_idx, train_idx, val_idx, batch_name, metadata_csv, cfg):
    """运行一个 fold 的单阶段统一训练。(保留用于 LOBO 交叉验证)"""
    from config import get_device
    device = get_device()
    print(f"\n{'='*60}")
    print(f"Fold {fold_idx}: 测试批次 = {batch_name}, device = {device}")
    print(f"{'='*60}")

    product_col = ("product_fine" if cfg.product_granularity == "fine"
                   else "product_coarse")

    input_transform, _ = _build_input_transform_for_training(
        cfg, metadata_csv, train_idx
    )

    ds_train, ds_val, loader_train, loader_val = build_loaders(
        metadata_csv, train_idx, val_idx, cfg, product_col,
        input_transform=input_transform,
        device=device,
    )

    num_batches = ds_train.num_batches
    print(f"  训练: {len(ds_train)} 样本, 验证: {len(ds_val)} 样本")
    print(f"  产品数: {ds_train.num_products}, 批次数(训练): {num_batches}")
    print(
        "  DataLoader: "
        f"workers={max(int(getattr(cfg, 'dataloader_workers', 0) or 0), 0)}, "
        f"pin_memory={bool(getattr(cfg, 'dataloader_pin_memory', True))}, "
        f"prefetch_factor={int(getattr(cfg, 'dataloader_prefetch_factor', 2) or 2)}"
    )

    _enable_cuda_fast_paths(cfg, device)

    model = GCMSConsistencyNet(num_batches, cfg, num_products=ds_train.num_products).to(device)
    model = _maybe_optimize_model(model, cfg, device)
    _attach_focal_class_weights(cfg, ds_train)
    criterion = UnifiedLoss(cfg).to(device)
    criterion.set_label_names(ds_train.get_label_name_map())

    # 无增强训练集 (原型计算用)
    ds_train_noaug = GCMSDataset(metadata_csv, product_col=product_col,
                                 augmentation=None, indices=train_idx,
                                 input_transform=input_transform)
    ds_train_noaug.product_enc = ds_train.product_enc
    ds_train_noaug.batch_enc = ds_train.batch_enc
    ds_train_noaug.df["product_label"] = ds_train.product_enc.transform(
        ds_train_noaug.df[product_col]
    )
    ds_train_noaug.df["batch_label"] = ds_train.batch_enc.transform(
        ds_train_noaug.df["batch_idx"]
    )
    loader_train_noaug = DataLoader(
        ds_train_noaug,
        batch_size=cfg.batch_size,
        shuffle=False,
        **_loader_runtime_kwargs(cfg, device),
    )
    loader_train_noaug_subset = _build_proto_subset_loader(ds_train_noaug, cfg, device)
    label_names = ds_train.get_label_name_map()

    # ── 单阶段训练 ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs
    )
    scaler = torch.cuda.amp.GradScaler(enabled=_cuda_amp_enabled(cfg, device))
    early_stop_ctrl = _resolve_early_stop_controls(cfg, cfg.epochs, cfg.lr)

    best_acc = 0
    best_metric = -1e9
    best_state = None
    no_improve_checks = 0
    eval_checks = 0

    # ── SWA: 多 checkpoint 权重平均状态 ──
    swa_enabled = bool(getattr(cfg, "swa_enabled", False))
    swa_start = int(getattr(cfg, "swa_start_epoch", 100) or 100)
    swa_state = None
    swa_count = 0

    loader_aux, ds_aux = _build_aux_unknown_loader(
        metadata_csv, cfg, product_col, ds_train, input_transform,
        steps_per_epoch=len(loader_train), device=device)
    aux_buffer = None
    if loader_aux is not None:
        aux_buffer = _AuxPrototypeBuffer(
            num_classes=ds_train.num_products,
            target_radius_norm=float(getattr(cfg, "aux_unknown_target_radius_norm", 1.2)),
            capacity=int(getattr(cfg, "aux_unknown_buffer_per_class", 64)),
        )

    for epoch in range(cfg.epochs):
        m_train = train_one_epoch(model, loader_train, criterion, optimizer,
                                  device, epoch, cfg.epochs, cfg=cfg, scaler=scaler,
                                  loader_aux=loader_aux, aux_buffer=aux_buffer)
        scheduler.step()

        # 关闭 tqdm 时仍保留每轮可观测日志，避免看起来像“卡住”
        aux_log = (f"aux_unk={m_train.get('aux_unknown',0):.4f} ") if loader_aux is not None else ""
        print(f"  Epoch {epoch+1}/{cfg.epochs}  "
              f"supcon={m_train.get('supcon',0):.3f} "
              f"cls={m_train.get('cls',0):.3f} "
              f"adv={m_train.get('adv',0):.3f} "
              f"proto={m_train.get('proto',0):.3f} "
              f"hardpair={m_train.get('hardpair',0):.3f} "
              f"recon={m_train.get('recon',0):.3f} "
              f"{aux_log}total={m_train.get('total',0):.3f}")
        if getattr(cfg, "rt_pair_enabled", False):
            print(f"    RT pair: base={m_train['view_base_total']:.4f} "
                  f"shifted={m_train['view_pair_total']:.4f} "
                  f"consistency={m_train['rt_consistency']:.4f} "
                  f"weighted={m_train['rt_consistency_weighted']:.4f} "
                  f"mean_abs_shift={m_train['rt_shift_abs_seconds']:.2f}s")
        if getattr(cfg, "spec_pair_enabled", False):
            print(f"    Spec pair: base={m_train['view_base_total']:.4f} "
                  f"spec={m_train['view_pair_total']:.4f} "
                  f"consistency={m_train['spec_consistency']:.4f} "
                  f"weighted={m_train['spec_consistency_weighted']:.4f} "
                  f"norm_ratio={m_train['spec_pair_norm_ratio']:.3f}")

        epoch_num = epoch + 1
        eval_interval, in_final_stage = _resolve_eval_interval(cfg, epoch_num, cfg.epochs)
        guard_epoch = max(int(getattr(cfg, "warmup_guard_epoch", 10)), 1)
        should_eval = (
            (epoch_num % eval_interval == 0)
            or (epoch == cfg.epochs - 1)
            or (epoch_num == guard_epoch)
        )
        if should_eval:
            eval_checks += 1
            full_every = max(int(getattr(cfg, "proto_val_full_every", 3) or 3), 1)
            use_full_proto = (
                loader_train_noaug_subset is None
                or in_final_stage
                or (epoch == cfg.epochs - 1)
                or (eval_checks % full_every == 0)
            )
            proto_loader = loader_train_noaug if use_full_proto else loader_train_noaug_subset
            proto_scope = "full" if use_full_proto else "subset"
            print(f"    -> validating: build {proto_scope} prototypes ...", flush=True)

            val_m, val_proto = validate_with_prototypes(
                model, proto_loader, loader_val,
                label_names, device, cfg)
            val_acc = float(val_m["acc"])
            val_metric = float(val_m["metric"])
            val_auroc = float(val_m["auroc_correct"])
            if str(getattr(cfg, "model_select_metric", "metric")).lower() in _OPEN_SELECT_MODES:
                val_m.update(_validate_open_set_proxy(
                    model, ds_val, loader_val, val_proto,
                    label_names, device, cfg))
            select_score, select_key = _select_checkpoint_score(val_m, cfg)
            val_m_for_log = val_m
            if bool(getattr(cfg, "model_select_save_checkpoints", False)) and "open_set" not in val_m:
                # Record dev pseudo-unknown scores for offline checkpoint-rule comparison only.
                # `val_m` used for selection / early stop is intentionally left untouched.
                try:
                    val_m_for_log = {**val_m, **_validate_open_set_proxy(
                        model, ds_val, loader_val, val_proto,
                        label_names, device, cfg)}
                except Exception as exc:
                    print(f"    [warn] pseudo-open metric logging skipped: {exc}")
            _save_model_selection_artifacts(
                model, cfg, epoch_num, val_m_for_log, select_score, select_key)
            # ── SWA: 累加 epoch>=swa_start 的 checkpoint 权重 ──
            if swa_enabled and epoch_num >= swa_start:
                cur_sd = _model_state_dict_for_save(model)
                # 只累加可训练参数, 排除 BN running stats (避免平均后 BN 失效)
                cur_sd_filt = {k: v for k, v in cur_sd.items()
                               if not (k.endswith("running_mean")
                                       or k.endswith("running_var")
                                       or k.endswith("num_batches_tracked"))}
                if swa_state is None:
                    swa_state = {k: v.detach().cpu().float().clone()
                                 for k, v in cur_sd_filt.items()}
                    swa_count = 1
                else:
                    for k in swa_state:
                        swa_state[k].add_(cur_sd_filt[k].detach().cpu().float())
                    swa_count += 1
            # 方案C: 选模最小 epoch 门槛。只在该 epoch 之后才允许更新 best，
            # 避免早期验证集噪声 checkpoint (e.g. epoch 20) 被选中。
            sel_min_epoch = int(getattr(cfg, "model_select_min_epoch", 0) or 0)
            sel_allowed = (epoch_num >= sel_min_epoch)
            if sel_allowed and select_score > (best_metric + early_stop_ctrl["min_delta"]):
                best_metric = select_score
                best_acc = val_acc
                best_state = {k: v.cpu().clone()
                              for k, v in _model_state_dict_for_save(model).items()}
                no_improve_checks = 0
            else:
                no_improve_checks += 1
            train_pa = float(val_m.get("train_proto_acc", float("nan")))
            pa = val_m.get("per_class_acc", {})
            radii = val_m.get("radii", {})
            confusion = val_m.get("confusion", "")
            pa_str = " ".join(f"{k}={v:.2f}" for k, v in sorted(pa.items()))
            radii_str = " ".join(
                f"{k}=raw{r.get('raw',float('nan')):.3f}/sph{r.get('sph',float('nan')):.3f}"
                for k, r in sorted(radii.items())
            )
            print(
                f"    -> val_acc={val_acc:.3f}, train_pa={train_pa:.3f}, "
                f"val_auroc={val_auroc:.3f}, "
                f"val_metric={val_metric:.3f}, select={select_key}:{select_score:.3f} "
                f"(best={best_metric:.3f}, "
                f"proto={'full' if use_full_proto else 'subset'})"
                f"\n       per_class: {pa_str}"
                f"\n       radii:     {radii_str}"
                f"\n       {confusion}"
            )

            if "pseudo_unknown_auroc" in val_m:
                print(
                    f"       pseudo-open: AUROC={val_m['pseudo_unknown_auroc']:.3f}, "
                    f"FPR95={val_m['pseudo_unknown_fpr95']:.3f}, "
                    f"3shot={val_m['fewshot_3shot_acc']:.3f}, "
                    f"products={val_m['pseudo_unknown_products']}"
                )

            # 规则: 前N轮若显著落后于当前最佳方案, 直接淘汰该策略
            if _warmup_guard_stop(val_acc, epoch_num, guard_epoch, cfg):
                break

            if early_stop_ctrl["enabled"] and no_improve_checks >= early_stop_ctrl["patience"]:
                current_lr = float(optimizer.param_groups[0].get("lr", cfg.lr))
                epoch_ready = epoch_num >= early_stop_ctrl["min_epochs"]
                lr_ready = current_lr <= early_stop_ctrl["min_lr"]
                if epoch_ready and lr_ready:
                    print(
                        "    -> early stop triggered "
                        f"(patience={early_stop_ctrl['patience']}, "
                        f"epoch={epoch_num}>={early_stop_ctrl['min_epochs']}, "
                        f"lr={current_lr:.6g}<={early_stop_ctrl['min_lr']:.6g})"
                    )
                    break
                print(
                    "    -> hold early stop "
                    f"(no_improve={no_improve_checks}/{early_stop_ctrl['patience']}, "
                    f"epoch_ready={epoch_ready}, lr_ready={lr_ready})"
                )

        if stop_after_epoch > 0 and epoch_num >= stop_after_epoch:
            print(f"    -> [Probe] stop_after_epoch={stop_after_epoch} reached "
                  f"(T_max={cfg.epochs} kept intact)")
            break

    if best_state is not None:
        _load_model_state(model, best_state)

    # ── SWA: 用平均权重替代单点 best ──
    if swa_enabled and swa_state is not None and swa_count > 0:
        for v in swa_state.values():
            v.div_(swa_count)
        # 平均权重不含 BN running stats, 用当前 model (最后 checkpoint) 的 BN 值
        _load_model_state(model, swa_state, strict=False)
        print(f"  [SWA] 已用 {swa_count} 个 checkpoint (epoch>={swa_start}) "
              f"做权重平均, 替代单点 best (best_metric={best_metric:.4f})")

    # 注册最终原型
    proto_store, all_z, all_labels = register_from_loader(
        model, loader_train_noaug, label_names, device,
        percentile=cfg.accept_percentile,
        cfg=cfg,
    )
    proto_store.summary()

    # 保存
    fold_dir = Path(cfg.output_dir) / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save(_model_state_dict_for_save(model), fold_dir / "model.pt")
    proto_store.save(fold_dir / "prototypes")
    with open(fold_dir / "product_classes.json", "w") as f:
        json.dump(list(ds_train.product_enc.classes_), f)

    return model, proto_store, ds_train, ds_val, loader_val


# ═════════════════════════════════════════════════════════
#  单模型训练 (使用 prepared_data/split.json 划分)
# ═════════════════════════════════════════════════════════
def train_single_model(cfg: Config):
    """
    训练一个最终模型 (非交叉验证)。

        从 split.json 读取固定划分:
            train_idx → 训练
            val_idx   → 伪 holdout 批次验证 (模型选择)
    训练结束后注册原型并保存。
    """
    apply_prepared_input_config(cfg)
    if str(getattr(cfg, "primary_model", "")).strip().lower() == "raw_pca_mlp":
        from raw_pca_pipeline import train_single_model_raw_pca

        return train_single_model_raw_pca(cfg)

    from config import get_device
    set_seed(cfg.seed, deterministic=bool(getattr(cfg, "deterministic", False)))

    device = get_device()
    metadata_csv = str(Path(cfg.prepared_dir) / "metadata.csv")
    product_col = ("product_fine" if cfg.product_granularity == "fine"
                   else "product_coarse")
    if bool(getattr(cfg, "auto_create_split_on_train", True)):
        print("  [Split] 按当前配置刷新 split.json")
        split = create_data_split(metadata_csv, cfg, product_col=product_col)
    else:
        split = load_data_split(cfg)

    print(f"\n{'='*60}")
    print(f"训练单一模型, device = {device}")
    print(f"{'='*60}")
    if bool(getattr(cfg, "deterministic", False)):
        print("  Deterministic mode: enabled (AMP/TF32/cuDNN benchmark disabled)")
    else:
        print(f"  [Speed] deterministic=False, seed_loaders={_seed_dataloaders_enabled(cfg)}, "
              f"amp={bool(getattr(cfg, 'amp_enabled', True))}, "
              f"tf32={bool(getattr(cfg, 'allow_tf32', True))}, "
              f"benchmark={bool(getattr(cfg, 'cuda_benchmark', True))}, "
              f"cudnn_det={bool(getattr(cfg, 'cudnn_deterministic', False))}, "
              f"lr_warmup={int(getattr(cfg, 'lr_warmup_epochs', 0) or 0)}, "
              f"stop_after={int(getattr(cfg, 'stop_after_epoch', 0) or 0)}, "
              f"tensor_cache={bool(getattr(cfg, 'dataset_cache_in_memory', False))}, "
              f"fast_noise={bool(getattr(cfg, 'aug_fast_noise', False))}, "
              f"fast_mask={bool(getattr(cfg, 'aug_fast_mask', False))}, "
              f"cpu_count={os.cpu_count()}")
    print(f"  已知产品: {split['known_products']}")
    print(f"  留出产品: {split['holdout_products']}  (Setting B/C)")
    print(f"  留出批次: {split['holdout_batches']}  (Setting A)")
    if split.get("model_select_holdout_batches"):
        print(
            f"  伪验证批次: {split.get('model_select_holdout_batches')} "
            "(训练早停选模)"
        )

    input_transform, input_pca_model = _build_input_transform_for_training(
        cfg, metadata_csv, split["train_idx"]
    )

    # ── 构建数据集 ──
    ds_train, ds_val, loader_train, loader_val = build_loaders(
        metadata_csv, split["train_idx"], split["val_idx"], cfg, product_col,
        input_transform=input_transform,
        device=device,
    )

    num_batches = ds_train.num_batches
    print(f"  训练: {len(ds_train)} 样本, 验证: {len(ds_val)} 样本")
    print(f"  产品数: {ds_train.num_products}, 批次数: {num_batches}")
    print(
        "  DataLoader: "
        f"workers={max(int(getattr(cfg, 'dataloader_workers', 0) or 0), 0)}, "
        f"pin_memory={bool(getattr(cfg, 'dataloader_pin_memory', True))}, "
        f"prefetch_factor={int(getattr(cfg, 'dataloader_prefetch_factor', 2) or 2)}"
    )

    _enable_cuda_fast_paths(cfg, device)

    model = GCMSConsistencyNet(num_batches, cfg, num_products=ds_train.num_products).to(device)
    model = _maybe_optimize_model(model, cfg, device)
    frozen_protocol = getattr(cfg, "evaluation_protocol", "standard") == "light_cnn_v1"
    if frozen_protocol:
        # 只冻结"对应损失没开"的头: 权重为 0 的头不参与训练, 保证两损失配置
        # 与历史结果逐位一致; 一旦打开该损失, 对应的头必须可训练, 否则
        # 批次对抗等于对着一个固定随机网络, 重构等于拟合一个固定随机解码器。
        if float(getattr(cfg, "lambda_adv", 0) or 0) <= 0:
            model.domain_head.requires_grad_(False)
            print("  [Frozen] domain_head (lambda_adv=0)")
        if float(getattr(cfg, "lambda_recon", 0) or 0) <= 0:
            model.decoder.requires_grad_(False)
            print("  [Frozen] decoder (lambda_recon=0)")
        print(f"  模型: {cfg.main_backbone}, 每阶段 {cfg.blocks_per_stage} 个残差块, "
              f"双轴注意力={'保留' if cfg.main_backbone == 'gcms' else '移除'}")
        print(f"  损失: {cfg.lambda_supcon} × SupCon + {cfg.lambda_cls} × 分类损失")
    _attach_focal_class_weights(cfg, ds_train)
    criterion = UnifiedLoss(cfg).to(device)
    criterion.set_label_names(ds_train.get_label_name_map())

    # 无增强训练集 (原型计算用)
    ds_train_noaug = GCMSDataset(metadata_csv, product_col=product_col,
                                 augmentation=None,
                                 indices=split["train_idx"],
                                 input_transform=input_transform)
    ds_train_noaug.product_enc = ds_train.product_enc
    ds_train_noaug.batch_enc = ds_train.batch_enc
    ds_train_noaug.df["product_label"] = ds_train.product_enc.transform(
        ds_train_noaug.df[product_col])
    ds_train_noaug.df["batch_label"] = ds_train.batch_enc.transform(
        ds_train_noaug.df["batch_idx"])

    loader_aux, ds_aux = _build_aux_unknown_loader(
        metadata_csv, cfg, product_col, ds_train, input_transform,
        steps_per_epoch=len(loader_train), device=device)
    aux_buffer = None
    if loader_aux is not None:
        aux_buffer = _AuxPrototypeBuffer(
            num_classes=ds_train.num_products,
            target_radius_norm=float(getattr(cfg, "aux_unknown_target_radius_norm", 1.2)),
            capacity=int(getattr(cfg, "aux_unknown_buffer_per_class", 64)),
        )
        print(f"  [Aux Unknown] 训练期伪未知推离开启: {len(ds_aux)} 样本, "
              f"batch={cfg.aux_unknown_batch_size}, λ={cfg.lambda_aux_unknown}, "
              f"目标 d1/r={aux_buffer.target} (BN统计量冻结, 使用Dropout前z_consistency)")

    cache_list = [ds_train, ds_val, ds_train_noaug] + ([ds_aux] if ds_aux is not None else [])
    if bool(getattr(cfg, "dataset_cache_in_memory", False)):
        attach_shared_tensor_cache(
            cache_list,
            max_items=int(getattr(cfg, "dataset_cache_max_items", 4096)),
        )

    loader_train_noaug = DataLoader(
        ds_train_noaug,
        batch_size=cfg.batch_size,
        shuffle=False,
        **_loader_runtime_kwargs(cfg, device, generator=(
            _make_generator(cfg, 104) if frozen_protocol else None)),
    )
    loader_train_noaug_subset = _build_proto_subset_loader(ds_train_noaug, cfg, device)
    label_names = ds_train.get_label_name_map()

    # ── 训练 ──
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    warmup_epochs = int(getattr(cfg, "lr_warmup_epochs", 0) or 0)
    stop_after_epoch = int(getattr(cfg, "stop_after_epoch", 0) or 0)
    scheduler = _build_lr_scheduler(optimizer, cfg.epochs, warmup_epochs=warmup_epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=_cuda_amp_enabled(cfg, device))
    early_stop_ctrl = _resolve_early_stop_controls(cfg, cfg.epochs, cfg.lr)

    best_acc = 0
    best_metric = -1e9
    best_tiebreak = -1e9
    best_epoch = None
    training_history, validation_history = [], []
    best_state = None
    no_improve_checks = 0
    eval_checks = 0

    # ── SWA: 多 checkpoint 权重平均状态 ──
    swa_enabled = bool(getattr(cfg, "swa_enabled", False))
    swa_start = int(getattr(cfg, "swa_start_epoch", 100) or 100)
    swa_state = None
    swa_count = 0

    for epoch in range(cfg.epochs):
        epoch_lr = float(optimizer.param_groups[0].get("lr", cfg.lr))
        m_train = train_one_epoch(model, loader_train, criterion, optimizer,
                                  device, epoch, cfg.epochs, cfg=cfg, scaler=scaler,
                                  loader_aux=loader_aux, aux_buffer=aux_buffer)
        scheduler.step()
        if frozen_protocol:
            from light_cnn_protocol import write_json
            hist_row = {"epoch": epoch + 1, **m_train}
            if warmup_epochs > 0 or stop_after_epoch > 0:
                hist_row["lr"] = epoch_lr
            training_history.append(hist_row)
            write_json(training_history, Path(cfg.output_dir) / "training_history.json")

        # 关闭 tqdm 时仍保留每轮可观测日志，避免看起来像“卡住”
        lr_log = f"lr={epoch_lr:.2e} " if warmup_epochs > 0 else ""
        aux_log = (f"aux_unk={m_train.get('aux_unknown',0):.4f} "
                   f"aux_nd1={m_train.get('aux_radius_norm_d1',0):.3f} ") if loader_aux is not None else ""
        print(f"  Epoch {epoch+1}/{cfg.epochs}  "
              f"{lr_log}"
              f"supcon={m_train.get('supcon',0):.3f} "
              f"cls={m_train.get('cls',0):.3f} "
              f"adv={m_train.get('adv',0):.3f} "
              f"proto={m_train.get('proto',0):.3f} "
              f"hardpair={m_train.get('hardpair',0):.3f} "
              f"recon={m_train.get('recon',0):.3f} "
              f"{aux_log}total={m_train.get('total',0):.3f}")

        if getattr(cfg, "rt_pair_enabled", False):
            print(f"    RT pair: base={m_train['view_base_total']:.4f} "
                  f"shifted={m_train['view_pair_total']:.4f} "
                  f"consistency={m_train['rt_consistency']:.4f} "
                  f"weighted={m_train['rt_consistency_weighted']:.4f} "
                  f"mean_abs_shift={m_train['rt_shift_abs_seconds']:.2f}s")
        if getattr(cfg, "spec_pair_enabled", False):
            print(f"    Spec pair: base={m_train['view_base_total']:.4f} "
                  f"spec={m_train['view_pair_total']:.4f} "
                  f"consistency={m_train['spec_consistency']:.4f} "
                  f"weighted={m_train['spec_consistency_weighted']:.4f} "
                  f"norm_ratio={m_train['spec_pair_norm_ratio']:.3f}")

        epoch_num = epoch + 1
        eval_interval, in_final_stage = _resolve_eval_interval(cfg, epoch_num, cfg.epochs)
        guard_epoch = max(int(getattr(cfg, "warmup_guard_epoch", 10)), 1)
        should_eval = (
            (epoch_num % eval_interval == 0)
            or (epoch == cfg.epochs - 1)
            or (epoch_num == guard_epoch)
        )
        if should_eval:
            eval_checks += 1
            full_every = max(int(getattr(cfg, "proto_val_full_every", 3) or 3), 1)
            use_full_proto = (
                loader_train_noaug_subset is None
                or in_final_stage
                or (epoch == cfg.epochs - 1)
                or (eval_checks % full_every == 0)
            )
            proto_loader = loader_train_noaug if use_full_proto else loader_train_noaug_subset
            proto_scope = "full" if use_full_proto else "subset"
            print(f"    -> validating: build {proto_scope} prototypes ...", flush=True)

            val_m, val_proto = validate_with_prototypes(
                model, proto_loader, loader_val,
                label_names, device, cfg)
            val_acc = float(val_m["acc"])
            val_metric = float(val_m["metric"])
            val_auroc = float(val_m["auroc_correct"])
            if str(getattr(cfg, "model_select_metric", "metric")).lower() in _OPEN_SELECT_MODES:
                val_m.update(_validate_open_set_proxy(
                    model, ds_val, loader_val, val_proto,
                    label_names, device, cfg))
            select_score, select_key = _select_checkpoint_score(val_m, cfg)
            val_m_for_log = val_m
            if bool(getattr(cfg, "model_select_save_checkpoints", False)) and "open_set" not in val_m:
                # Record dev pseudo-unknown scores for offline checkpoint-rule comparison only.
                # `val_m` used for selection / early stop is intentionally left untouched.
                try:
                    val_m_for_log = {**val_m, **_validate_open_set_proxy(
                        model, ds_val, loader_val, val_proto,
                        label_names, device, cfg)}
                except Exception as exc:
                    print(f"    [warn] pseudo-open metric logging skipped: {exc}")
            _save_model_selection_artifacts(
                model, cfg, epoch_num, val_m_for_log, select_score, select_key)
            # ── SWA: 累加 epoch>=swa_start 的 checkpoint 权重 ──
            if swa_enabled and epoch_num >= swa_start:
                cur_sd = _model_state_dict_for_save(model)
                # 只累加可训练参数, 排除 BN running stats (避免平均后 BN 失效)
                cur_sd_filt = {k: v for k, v in cur_sd.items()
                               if not (k.endswith("running_mean")
                                       or k.endswith("running_var")
                                       or k.endswith("num_batches_tracked"))}
                if swa_state is None:
                    swa_state = {k: v.detach().cpu().float().clone()
                                 for k, v in cur_sd_filt.items()}
                    swa_count = 1
                else:
                    for k in swa_state:
                        swa_state[k].add_(cur_sd_filt[k].detach().cpu().float())
                    swa_count += 1
            # 方案C: 选模最小 epoch 门槛。只在该 epoch 之后才允许更新 best，
            # 避免早期验证集噪声 checkpoint (e.g. epoch 20) 被选中。
            sel_min_epoch = int(getattr(cfg, "model_select_min_epoch", 0) or 0)
            sel_allowed = (epoch_num >= sel_min_epoch)
            improved = sel_allowed and _checkpoint_improved(
                val_m, cfg, select_score, best_metric, best_tiebreak, early_stop_ctrl["min_delta"])
            if improved:
                best_metric = select_score
                best_tiebreak = float(val_m.get("balanced_accuracy", 0.0))
                best_epoch = epoch_num
                best_acc = val_acc
                best_state = {k: v.cpu().clone()
                              for k, v in _model_state_dict_for_save(model).items()}
                no_improve_checks = 0
            else:
                no_improve_checks += 1
            if frozen_protocol:
                validation_history.append({"epoch": epoch_num, "selected": improved,
                    "best_epoch": best_epoch, "accuracy": val_acc,
                    "macro_f1": val_m["macro_f1"], "balanced_accuracy": val_m["balanced_accuracy"]})
                write_json(validation_history, Path(cfg.output_dir) / "validation_history.json")
                print(f"    -> Macro-F1={val_m['macro_f1']:.4f}, "
                      f"Balanced Accuracy={val_m['balanced_accuracy']:.4f}, best_epoch={best_epoch}")
            train_pa = float(val_m.get("train_proto_acc", float("nan")))
            pa = val_m.get("per_class_acc", {})
            radii = val_m.get("radii", {})
            confusion = val_m.get("confusion", "")
            pa_str = " ".join(f"{k}={v:.2f}" for k, v in sorted(pa.items()))
            radii_str = " ".join(
                f"{k}=raw{r.get('raw',float('nan')):.3f}/sph{r.get('sph',float('nan')):.3f}"
                for k, r in sorted(radii.items())
            )
            print(
                f"    -> val_acc={val_acc:.3f}, train_pa={train_pa:.3f}, "
                f"val_auroc={val_auroc:.3f}, "
                f"val_metric={val_metric:.3f}, select={select_key}:{select_score:.3f} "
                f"(best={best_metric:.3f}, "
                f"proto={'full' if use_full_proto else 'subset'})"
                f"\n       per_class: {pa_str}"
                f"\n       radii:     {radii_str}"
                f"\n       {confusion}"
            )

            if "pseudo_unknown_auroc" in val_m:
                print(
                    f"       pseudo-open: AUROC={val_m['pseudo_unknown_auroc']:.3f}, "
                    f"FPR95={val_m['pseudo_unknown_fpr95']:.3f}, "
                    f"3shot={val_m['fewshot_3shot_acc']:.3f}, "
                    f"products={val_m['pseudo_unknown_products']}"
                )

            # 规则: 前N轮若显著落后于当前最佳方案, 直接淘汰该策略
            if _warmup_guard_stop(val_acc, epoch_num, guard_epoch, cfg):
                break

            if early_stop_ctrl["enabled"] and no_improve_checks >= early_stop_ctrl["patience"]:
                current_lr = float(optimizer.param_groups[0].get("lr", cfg.lr))
                epoch_ready = epoch_num >= early_stop_ctrl["min_epochs"]
                lr_ready = current_lr <= early_stop_ctrl["min_lr"]
                if epoch_ready and lr_ready:
                    print(
                        "    -> early stop triggered "
                        f"(patience={early_stop_ctrl['patience']}, "
                        f"epoch={epoch_num}>={early_stop_ctrl['min_epochs']}, "
                        f"lr={current_lr:.6g}<={early_stop_ctrl['min_lr']:.6g})"
                    )
                    break
                print(
                    "    -> hold early stop "
                    f"(no_improve={no_improve_checks}/{early_stop_ctrl['patience']}, "
                    f"epoch_ready={epoch_ready}, lr_ready={lr_ready})"
                )

        if stop_after_epoch > 0 and epoch_num >= stop_after_epoch:
            print(f"    -> [Probe] stop_after_epoch={stop_after_epoch} reached "
                  f"(T_max={cfg.epochs} kept intact)")
            break

    if best_state is not None:
        _load_model_state(model, best_state)

    # ── SWA: 用平均权重替代单点 best ──
    if swa_enabled and swa_state is not None and swa_count > 0:
        for v in swa_state.values():
            v.div_(swa_count)
        # 平均权重不含 BN running stats, 用当前 model (最后 checkpoint) 的 BN 值
        _load_model_state(model, swa_state, strict=False)
        print(f"  [SWA] 已用 {swa_count} 个 checkpoint (epoch>={swa_start}) "
              f"做权重平均, 替代单点 best (best_metric={best_metric:.4f})")

    # ── 注册最终原型 ──
    proto_store, all_z, all_labels = register_from_loader(
        model, loader_train_noaug, label_names, device,
        percentile=cfg.accept_percentile,
        cfg=cfg,
        use_spherical=getattr(cfg, "use_spherical_prototypes", True))
    proto_store.summary()

    # ── 保存 ──
    model_dir = Path(cfg.output_dir) / "final_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(_model_state_dict_for_save(model), model_dir / "model.pt")
    proto_store.save(model_dir / "prototypes")
    with open(model_dir / "split.json", "w") as f:
        json.dump(split, f, indent=2, ensure_ascii=False)
    if input_pca_model is not None:
        from input_pca import save_rt_axis_pca

        save_rt_axis_pca(input_pca_model, model_dir / "input_rt_pca.pkl")
    with open(model_dir / "product_classes.json", "w") as f:
        json.dump(list(ds_train.product_enc.classes_), f)
    with open(model_dir / "train_meta.json", "w") as f:
        pca_precomputed = bool(getattr(cfg, "_input_pca_precomputed_active", False))
        pca_enabled = bool(input_pca_model is not None) or pca_precomputed
        json.dump({
            "num_batches": int(num_batches),
            "num_products": int(ds_train.num_products),
            "best_epoch": best_epoch,
            "config": {k: v.tolist() if isinstance(v, np.ndarray) else v
                       for k, v in vars(cfg).items() if not k.startswith("_")},
            "model_select_metric": str(getattr(cfg, "model_select_metric", "metric")),
            "best_select_score": float(best_metric),
            "best_val_acc": float(best_acc),
            "feature_dim": int(getattr(cfg, "feature_dim", 256)),
            "proj_dim": int(getattr(cfg, "proj_dim", 128)),
            "input_raw_pca_enabled": pca_enabled,
            "input_raw_pca_precomputed": pca_precomputed,
            "input_raw_pca_components": int(cfg.mz_bins),
            "input_raw_pca_rt_bins": int(getattr(cfg, "rt_bins", 0)),
            "input_tensor_shape": [int(cfg.in_channels), int(cfg.rt_bins), int(cfg.mz_bins)],
            "input_representation": getattr(cfg, "_input_representation", None),
            "source_manifest_fingerprint": getattr(cfg, "_source_manifest_fingerprint", None),
        }, f, indent=2)

    print(f"\n模型已保存到 {model_dir}")
    print(
        f"  选模指标: {getattr(cfg, 'model_select_metric', 'metric')} "
        f"(best_score={best_metric:.4f}, best_val_acc={best_acc:.4f})"
    )

    return model, proto_store, ds_train, ds_val


def train_all_folds(cfg: Config):
    """Leave-one-batch-out 全部 fold 训练 (保留用于交叉验证)。"""
    from dataset import unified_splits
    set_seed(cfg.seed, deterministic=bool(getattr(cfg, "deterministic", False)))
    metadata_csv = str(Path(cfg.prepared_dir) / "metadata.csv")

    product_col = ("product_fine" if cfg.product_granularity == "fine"
                   else "product_coarse")
    split_info = unified_splits(
        metadata_csv, product_col=product_col,
        num_open_classes=cfg.num_open_test_classes,
        seed=cfg.seed)

    print(f"已知类 ({len(split_info['known_classes'])}): "
          f"{split_info['known_classes']}")
    print(f"未知类 ({len(split_info['unknown_classes'])}): "
          f"{split_info['unknown_classes']}")

    # 保存切分信息
    split_file = Path(cfg.output_dir) / "split_info.json"
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    with open(split_file, "w") as f:
        json.dump({
            "known_classes": split_info["known_classes"],
            "unknown_classes": split_info["unknown_classes"],
            "unknown_idx": split_info["unknown_idx"],
            "num_folds": len(split_info["folds"]),
        }, f, indent=2)

    fold_results = []
    num_folds = len(split_info["folds"])
    for fi, fold in enumerate(split_info["folds"]):
        print(f"\n━━ Fold {fi+1}/{num_folds} ━━")
        model, proto_store, ds_train, ds_val, loader_val = run_fold(
            fold["fold_idx"], fold["train_idx"], fold["val_idx"],
            fold["test_batch"], metadata_csv, cfg
        )
        fold_results.append({
            "fold": fold["fold_idx"],
            "test_batch": fold["test_batch"],
            "train_idx": fold["train_idx"],
            "model": model,
            "proto_store": proto_store,
            "ds_train": ds_train,
            "ds_val": ds_val,
            "loader_val": loader_val,
        })

    return fold_results, split_info
