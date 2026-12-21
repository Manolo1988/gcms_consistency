"""Create gradient-sensitivity maps for correctly classified Setting-A spectra.

Use the nearest-other prototype margin or the true class's log-softmax over
all negative prototype distances. The signed input gradient describes local
score sensitivity. Regions mode discovers and validates fixed positive regions
without exporting per-sample maps. Independent-seed mode repeats discovery
and validation on a shared cohort and compares the resulting grid masks.
"""

import argparse
import hashlib
import io
import json
import re
import zipfile
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage

from config import Config, apply_prepared_input_config, get_device, restore_saved_config
from models import GCMSConsistencyNet
from register import PrototypeStore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREPARED = ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca"
DEFAULT_MODELS = ROOT / "new_result/experiments/A_original_2loss_noRJD_seeds_20261027_130244/output"
CHANNEL_NAMES = ("absolute_intensity", "relative_composition")
SCORE_MODES = {
    "auxiliary": (
        "target_log_softmax_distance_score",
        "log_softmax(-all_class_distances)[true_class]; uses all classes and is not a calibrated probability.",
    ),
    "main": (
        "target_margin_to_nearest_other",
        "min(distance to each non-target prototype) - distance to true-class prototype; "
        "larger means more support for the true class. For a tie, use the first non-target "
        "prototype in class order for the gradient.",
    ),
}
REGION_SCORES = ("main", "auxiliary")
REGION_VIEWS = (*CHANNEL_NAMES, "combined")
REGION_PROTOCOL = "correct_sample_regions_v1"
POSITIVE_QUANTILE = 0.98
MIN_REGION_CELLS = 4
MIN_BATCH_VALIDATION = 2
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 20261130
REPLICATION_SEEDS = (41, 42, 43)
OVERLAP_TOLERANCES = ((0, 0), (2, 0), (4, 1))  # (RT bins, m/z bins)
CONTINUOUS_TOP_FRACTIONS = (0.005, 0.01, 0.02, 0.05)


def load_tensor(metadata_dir, tensor_path):
    path = Path(tensor_path)
    if not path.is_absolute():
        path = metadata_dir / path
    if not path.exists():
        parts = Path(tensor_path).parts
        if "tensors" in parts:
            path = metadata_dir / "tensors" / Path(*parts[parts.index("tensors") + 1 :])
    if not path.exists():
        raise FileNotFoundError(f"Missing prepared tensor: {path}")
    with np.load(path) as data:
        tensor = data["tensor"].astype(np.float32)
    if tensor.ndim != 3:
        raise ValueError(f"Expected (channels, RT, m/z) tensor, got {tensor.shape}: {path}")
    if not np.isfinite(tensor).all():
        raise ValueError(f"Non-finite values in prepared tensor: {path}")
    return tensor


def load_seed_model(seed, model_root, prepared_dir):
    run_dir = model_root / f"seed{seed}"
    cfg = Config()
    cfg.output_dir = str(run_dir)
    if not restore_saved_config(cfg):
        raise FileNotFoundError(f"Missing saved model config: {run_dir}")
    cfg.prepared_dir = str(prepared_dir)
    prepared_info = apply_prepared_input_config(cfg)
    if prepared_info is None:
        raise FileNotFoundError(f"Missing prepared grid metadata: {prepared_dir / 'grid_info.json'}")

    device = get_device()
    final_dir = run_dir / "final_model"
    train_meta = json.loads((final_dir / "train_meta.json").read_text(encoding="utf-8"))
    saved_shape = train_meta.get("input_tensor_shape")
    current_shape = [cfg.in_channels, cfg.rt_bins, cfg.mz_bins]
    if saved_shape is not None and list(map(int, saved_shape)) != current_shape:
        raise ValueError(
            f"Prepared tensor shape {current_shape} does not match model input {saved_shape}"
        )

    model = GCMSConsistencyNet(
        int(train_meta["num_batches"]), cfg,
        num_products=int(train_meta["num_products"]),
    ).to(device)
    model.load_state_dict(torch.load(
        final_dir / "model.pt", map_location=device, weights_only=True
    ))
    model.eval()

    prototypes = PrototypeStore()
    prototypes.load(final_dir / "prototypes")
    return cfg, device, model, prototypes


def correct_setting_a_rows(predictions, metadata, classes):
    required_prediction_columns = {
        "sample_id", "true_class", "pred_class", "correct",
    }
    missing = required_prediction_columns - set(predictions.columns)
    if missing:
        raise ValueError(f"Setting-A predictions are missing columns: {sorted(missing)}")

    metadata_columns = [
        "sample_id", "product_fine", "batch_name", "tensor_path", "tensor_ready",
    ]
    joined = predictions.drop(columns=["batch_name"], errors="ignore").merge(
        metadata[metadata_columns], on="sample_id", how="inner", validate="one_to_one"
    )
    correct_flag = pd.to_numeric(joined["correct"], errors="coerce").fillna(0).astype(int)
    true_class = joined["true_class"].astype(str)
    pred_class = joined["pred_class"].astype(str)
    product = joined["product_fine"].astype(str)
    ready = joined["tensor_ready"].astype(str).str.lower().isin({"true", "1"})
    selected = joined[
        (correct_flag == 1)
        & (true_class == pred_class)
        & (true_class == product)
        & ready
        & true_class.isin(classes)
    ].copy()
    if selected.empty:
        raise ValueError("No correctly classified, tensor-ready Setting-A samples were found")
    selected["sample_id"] = selected["sample_id"].astype(str)
    selected["true_class"] = selected["true_class"].astype(str)
    selected["pred_class"] = selected["pred_class"].astype(str)
    selected["batch_name"] = selected["batch_name"].astype(str)
    return selected.sort_values(["true_class", "batch_name", "sample_id"])


def require_matching_cohort(samples, reference_scores, seed):
    columns = ["sample_id", "product", "batch"]
    reference = pd.read_csv(
        reference_scores, usecols=["seed", *columns], dtype={column: str for column in columns}
    )
    current = samples[["sample_id", "true_class", "batch_name"]]
    if (
        len(reference) != len(current)
        or not reference["seed"].eq(seed).all()
        or set(reference[columns].itertuples(index=False, name=None))
        != set(current.itertuples(index=False, name=None))
    ):
        raise ValueError(
            f"Selected cohort does not match {reference_scores}: "
            f"compare seed {seed}, sample IDs, products, and batches "
            f"({len(current)} selected spectra, {len(reference)} in reference)."
        )


def normalize_signed_gradient(gradient):
    """Normalize each channel independently while retaining gradient direction."""
    denominators = np.abs(gradient).sum(axis=(-2, -1), keepdims=True)
    normalized = gradient / np.maximum(denominators, 1e-12)
    return normalized.astype(np.float32), denominators.reshape(-1)


def attribution_for_sample(sample, target_idx, classes, cfg, model, prototypes, device, score_mode):
    maps, channel_norms, distances, scores, prediction, nearest_other = sample_attributions(
        sample, target_idx, classes, cfg, model, prototypes, device, (score_mode,)
    )
    return maps[score_mode], channel_norms[score_mode], distances, scores[score_mode], prediction, nearest_other


def sample_attributions(sample, target_idx, classes, cfg, model, prototypes, device, score_modes):
    expected_shape = (cfg.in_channels, cfg.rt_bins, cfg.mz_bins)
    if sample.shape != expected_shape:
        raise ValueError(f"Tensor shape {sample.shape} does not match model input {expected_shape}")

    inputs = torch.from_numpy(sample).unsqueeze(0).to(device).requires_grad_(True)
    embeddings = model.encode(inputs)
    sample_distances = prototypes.predict(embeddings, use_spherical=False)["all_dists"][0]
    predicted_idx = int(sample_distances.detach().argmin().item())
    nearest_other_idx = None
    score_tensors = {}
    if "main" in score_modes:
        target_mask = torch.arange(sample_distances.numel(), device=device) == target_idx
        nearest_other_distance, nearest_other = sample_distances.masked_fill(
            target_mask, float("inf")
        ).min(dim=0)
        score_tensors["main"] = nearest_other_distance - sample_distances[target_idx]
        nearest_other_idx = int(nearest_other.item())
    # Compute both score values from identical distances, including when the auxiliary map is cached.
    score_tensors["auxiliary"] = F.log_softmax(-sample_distances, dim=0)[target_idx]
    scores = {key: float(value.detach().cpu()) for key, value in score_tensors.items()}
    maps, channel_norms = {}, {}
    for index, mode in enumerate(score_modes):
        gradient, = torch.autograd.grad(
            score_tensors[mode], inputs, retain_graph=index < len(score_modes) - 1
        )
        raw_gradient = gradient[0].detach().float().cpu().numpy()
        if not np.isfinite(raw_gradient).all():
            raise ValueError(f"Non-finite {mode} gradient for target {classes[target_idx]}")
        maps[mode], channel_norms[mode] = normalize_signed_gradient(raw_gradient)
    distances = sample_distances.detach().float().cpu().numpy()
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite prototype distances")
    return maps, channel_norms, distances, scores, classes[predicted_idx], nearest_other_idx


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "group"


def plot_product_maps(product, signed_mean, absolute_mean, cfg, out_path, vmax):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    mz0, mz1 = map(float, cfg.mz_range)
    rt0, rt1 = map(float, cfg.rt_range)

    for channel, channel_name in enumerate(CHANNEL_NAMES):
        signed = axes[0, channel].imshow(
            signed_mean[channel], origin="upper",
            extent=(mz0, mz1, rt1, rt0), aspect="auto",
            cmap="coolwarm", vmin=-vmax, vmax=vmax,
        )
        axes[0, channel].set_title(f"{channel_name}: signed sensitivity")
        axes[0, channel].set_xlabel("m/z")
        axes[0, channel].set_ylabel("RT (min)")
        fig.colorbar(signed, ax=axes[0, channel], fraction=0.046, pad=0.04)

        magnitude = axes[1, channel].imshow(
            absolute_mean[channel], origin="upper",
            extent=(mz0, mz1, rt1, rt0), aspect="auto",
            cmap="magma", vmin=0, vmax=vmax,
        )
        axes[1, channel].set_title(f"{channel_name}: absolute sensitivity")
        axes[1, channel].set_xlabel("m/z")
        axes[1, channel].set_ylabel("RT (min)")
        fig.colorbar(magnitude, ax=axes[1, channel], fraction=0.046, pad=0.04)

    fig.suptitle(f"{product}: correctly classified Setting-A samples")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def open_auxiliary_maps(directory, samples, seed, cfg, resources):
    """Read the pilot archive without extracting it or putting it in the output directory."""
    info = json.loads((directory / "analysis_metadata.json").read_text(encoding="utf-8"))
    expected_shape = [cfg.in_channels, cfg.rt_bins, cfg.mz_bins]
    if (
        info.get("seed") != seed
        or info.get("score_mode", "auxiliary") != "auxiliary"
        or info.get("score") != SCORE_MODES["auxiliary"][1]
        or info.get("channels") != list(CHANNEL_NAMES)
        or info.get("input_shape_channels_rt_mz") != expected_shape
        or info.get("rt_range_min") != list(cfg.rt_range)
        or info.get("mz_range") != list(cfg.mz_range)
    ):
        raise ValueError(f"Auxiliary maps use a different seed, grid, channels, or score: {directory}")

    scores_path = directory / "sample_scores.csv"
    require_matching_cohort(samples, scores_path, seed)
    scores = pd.read_csv(scores_path, dtype={"sample_id": str}).set_index("sample_id", verify_integrity=True)
    index = pd.read_csv(directory / "map_index.csv", dtype=str, keep_default_na=False)
    index = index[index["map_key"].ne("")].set_index("sample_id", verify_integrity=True)
    archive = resources.enter_context(zipfile.ZipFile(directory / "sample_attributions.zip"))
    archive_keys = set(archive.namelist())
    if set(index.index) != set(scores.index) or not index["map_key"].is_unique:
        raise ValueError(f"Auxiliary map index does not match the selected cohort: {directory}")
    for row in samples.itertuples(index=False):
        entry = index.loc[row.sample_id]
        if (
            entry["product"] != row.true_class
            or entry["batch"] != row.batch_name
            or entry["map_key"] not in archive_keys
        ):
            raise ValueError(f"Invalid auxiliary map index for {row.sample_id}: {directory}")
    return directory, scores, index["map_key"].to_dict(), archive


def split_region_cohort(samples):
    """Assign sample roles before examining maps, stratified by product and batch."""
    def priority(sample_id):
        return hashlib.sha256(f"{REGION_PROTOCOL}|{sample_id}".encode()).hexdigest()

    validation_ids = set()
    for _, group in samples.groupby(["true_class", "batch_name"], sort=True):
        ordered = sorted(group["sample_id"], key=priority)
        validation_ids.update(ordered[:max(1, len(ordered) // 2)])
    split = samples.copy()
    split["region_role"] = np.where(split["sample_id"].isin(validation_ids), "validation", "discovery")
    return split


def region_sample_maps(row, target_idx, prepared_dir, classes, cfg, model, prototypes, device, auxiliary):
    sample = load_tensor(prepared_dir, row.tensor_path)
    modes = REGION_SCORES if auxiliary is None else ("main",)
    maps, channel_norms, distances, scores, prediction, nearest_other = sample_attributions(
        sample, target_idx, classes, cfg, model, prototypes, device, modes,
    )
    if prediction != row.pred_class:
        raise RuntimeError(
            f"Model/checkpoint prediction mismatch for {row.sample_id}: "
            f"saved={row.pred_class}, recomputed={prediction}"
        )

    if auxiliary is not None:
        _, cached_scores, cached_keys, archive = auxiliary
        cached = cached_scores.loc[row.sample_id]
        cached_distances = json.loads(cached["all_class_distances_json"])
        if (
            set(cached_distances) != set(classes)
            or not np.allclose(distances, [cached_distances[name] for name in classes], rtol=5e-4, atol=5e-4)
            or not np.isclose(scores["auxiliary"], cached[SCORE_MODES["auxiliary"][0]], rtol=5e-4, atol=5e-4)
            or cached["recomputed_prediction"] != prediction
        ):
            raise RuntimeError(f"Auxiliary distances or score mismatch for {row.sample_id}")
        cached_map = np.load(io.BytesIO(archive.read(cached_keys[row.sample_id])), allow_pickle=False)
        if cached_map.shape != sample.shape or cached_map.dtype != np.float16 or not np.isfinite(cached_map).all():
            raise ValueError(f"Unexpected auxiliary map shape, dtype, or value for {row.sample_id}")
        maps["auxiliary"] = cached_map
        channel_norms["auxiliary"] = [cached[f"gradient_l1_{name}"] for name in CHANNEL_NAMES]

    # Use the pilot archive's precision for both scores, even when both gradients are computed together.
    views = np.empty((len(REGION_SCORES), len(REGION_VIEWS), *sample.shape[1:]), dtype=np.float32)
    for score_idx, mode in enumerate(REGION_SCORES):
        views[score_idx, :2] = maps[mode].astype(np.float16, copy=False)
        views[score_idx, 2] = views[score_idx, :2].mean(axis=0)
    metrics = {SCORE_MODES[mode][0]: scores[mode] for mode in REGION_SCORES}
    metrics.update({
        "target_prototype_distance": float(distances[target_idx]),
        "nearest_other_class": classes[nearest_other],
        "nearest_other_distance": float(distances[nearest_other]),
        "recomputed_prediction": prediction,
        "all_class_distances_json": json.dumps(dict(zip(classes, map(float, distances)))),
    })
    for mode in REGION_SCORES:
        for channel, norm in zip(CHANNEL_NAMES, channel_norms[mode]):
            metrics[f"{mode}_gradient_l1_{channel}"] = float(norm)
    return views, metrics


def discovery_regions(discovery_maps, product, cfg):
    """Apply one rule to every main-score view on the original model-input grid."""
    rt_axis = np.linspace(*cfg.rt_range, cfg.rt_bins)
    mz_axis = np.linspace(*cfg.mz_range, cfg.mz_bins)
    records = []
    masks = np.zeros((len(REGION_VIEWS), cfg.rt_bins, cfg.mz_bins), dtype=np.int32)
    for view_idx, name in enumerate(REGION_VIEWS):
        main_map = discovery_maps[0, view_idx]
        positive = main_map[main_map > 0]
        if not positive.size:
            continue
        threshold = float(np.quantile(positive, POSITIVE_QUANTILE))
        raw_labels, n_labels = ndimage.label(main_map >= threshold)
        counts = np.bincount(raw_labels.ravel(), minlength=n_labels + 1)
        kept = np.flatnonzero(counts[1:] >= MIN_REGION_CELLS) + 1
        if not kept.size:
            continue
        # Label in grid order, with distinct IDs across all three views for this product.
        lookup = np.zeros(n_labels + 1, dtype=np.int32)
        lookup[kept] = np.arange(len(records) + 1, len(records) + len(kept) + 1)
        labels = lookup[raw_labels]
        masks[view_idx] = labels
        for raw_id, (rt_slice, mz_slice) in enumerate(ndimage.find_objects(raw_labels), start=1):
            region_id = lookup[raw_id]
            if not region_id:
                continue
            local_mask = labels[rt_slice, mz_slice] == region_id
            local_maps = discovery_maps[:, view_idx, rt_slice, mz_slice]
            records.append({
                "product": product, "region_id": int(region_id), "view": name,
                "n_cells": int(counts[raw_id]), "main_discovery_threshold": threshold,
                "rt_first_bin": rt_slice.start, "rt_last_bin": rt_slice.stop - 1,
                "mz_first_bin": mz_slice.start, "mz_last_bin": mz_slice.stop - 1,
                "rt_min": rt_axis[rt_slice.start], "rt_max": rt_axis[rt_slice.stop - 1],
                "mz_min": mz_axis[mz_slice.start], "mz_max": mz_axis[mz_slice.stop - 1],
                "main_discovery_sum": local_maps[0][local_mask].sum(dtype=np.float64),
                "auxiliary_discovery_sum": local_maps[1][local_mask].sum(dtype=np.float64),
            })
    return masks, records


def region_grid_indices(masks):
    indices = []
    for labels in masks:
        flat_labels = labels.ravel()
        cells = np.flatnonzero(flat_labels)
        indices.append((cells, flat_labels[cells]))
    return indices


def region_sums(views, grid_indices, n_regions):
    scores = np.zeros((len(REGION_SCORES), n_regions), dtype=np.float64)
    for view_idx, (cells, ids) in enumerate(grid_indices):
        for score_idx in range(len(REGION_SCORES)):
            values = views[score_idx, view_idx].ravel()[cells]
            scores[score_idx] += np.bincount(ids, weights=values, minlength=n_regions + 1)[1:]
    return scores


def validate_regions(records, by_batch, batch_records):
    if not records:
        return
    pooled = np.concatenate(list(by_batch.values()))
    batch_medians = np.stack([np.median(values, axis=0) for values in by_batch.values()])
    eligible_batch = np.array([len(values) >= MIN_BATCH_VALIDATION for values in by_batch.values()])
    positive_batch = (batch_medians > 0).all(axis=1)
    repeat_batches = (positive_batch & eligible_batch[:, None]).sum(axis=0)
    joint_fraction = (pooled > 0).all(axis=1).mean(axis=0)
    nonzero_same_direction = ((pooled[:, 0] * pooled[:, 1]) > 0).mean(axis=0)
    positive_fraction = (pooled > 0).mean(axis=0)
    pooled_median = np.median(batch_medians, axis=0)

    # Resample only validation spectra within each batch and score the same fixed regions.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.empty((BOOTSTRAP_DRAWS, *pooled_median.shape), dtype=np.float64)
    for draw in range(BOOTSTRAP_DRAWS):
        medians = [np.median(values[rng.integers(len(values), size=len(values))], axis=0)
                   for values in by_batch.values()]
        boot[draw] = np.median(medians, axis=0)
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
    bootstrap_both_positive = (boot > 0).all(axis=1).mean(axis=0)

    for col, record in enumerate(records):
        eligible_count = int(eligible_batch.sum())
        repeated_in_samples = bool(
            len(pooled) >= MIN_BATCH_VALIDATION
            and joint_fraction[col] > 0.5
            and (lower[:, col] > 0).all()
        )
        repeated_across_batches = repeated_in_samples and bool(
            repeat_batches[col] >= 2 and repeat_batches[col] > eligible_count / 2
        )
        record.update({
            "n_validation_samples": len(pooled),
            "n_validation_batches": len(by_batch),
            "n_batches_with_enough_validation_samples": eligible_count,
            "n_eligible_batches_both_positive": int(repeat_batches[col]),
            "both_positive_sample_fraction": joint_fraction[col],
            "same_nonzero_direction_fraction": nonzero_same_direction[col],
            "bootstrap_both_positive_fraction": bootstrap_both_positive[col],
            "repeated_in_validation_samples": repeated_in_samples,
            "repeated_across_validation_batches": repeated_across_batches,
        })
        for score_idx, mode in enumerate(REGION_SCORES):
            record[f"{mode}_positive_sample_fraction"] = positive_fraction[score_idx, col]
            record[f"{mode}_equal_batch_median"] = pooled_median[score_idx, col]
            record[f"{mode}_bootstrap_lower"] = lower[score_idx, col]
            record[f"{mode}_bootstrap_upper"] = upper[score_idx, col]
        for batch_idx, (batch, values) in enumerate(by_batch.items()):
            region_values = values[:, :, col]
            batch_records.append({
                "product": record["product"], "region_id": record["region_id"],
                "view": record["view"], "batch": batch, "n_validation_samples": len(values),
                "enough_validation_samples": bool(eligible_batch[batch_idx]),
                "main_median": batch_medians[batch_idx, 0, col],
                "auxiliary_median": batch_medians[batch_idx, 1, col],
                "both_positive_sample_fraction": (region_values > 0).all(axis=1).mean(),
            })


def plot_region_discovery(product, maps, masks, records, cfg, destination):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    rt0, rt1 = cfg.rt_range
    mz0, mz1 = cfg.mz_range
    rt_half_step = (rt1 - rt0) / (2 * max(cfg.rt_bins - 1, 1))
    mz_half_step = (mz1 - mz0) / (2 * max(cfg.mz_bins - 1, 1))
    extent = (mz0 - mz_half_step, mz1 + mz_half_step, rt1 + rt_half_step, rt0 - rt_half_step)
    repeated_ids = [row["region_id"] for row in records if row["repeated_across_validation_batches"]]
    for view_idx, name in enumerate(REGION_VIEWS):
        shown = np.isin(masks[view_idx], repeated_ids)
        # Highlight accepted region cells on top of the same discovery maps for both scores.
        overlay = np.zeros((*shown.shape, 4), dtype=np.float32)
        overlay[shown] = (0.08, 0.52, 0.20, 1.0)
        for score_idx, mode in enumerate(REGION_SCORES):
            data = maps[score_idx, view_idx]
            nonzero = np.abs(data[data != 0])
            vmax = max(float(np.quantile(nonzero, 0.98)), 1e-12) if nonzero.size else 1e-12
            ax = axes[score_idx, view_idx]
            heatmap = ax.imshow(data, extent=extent, origin="upper", aspect="auto",
                                cmap="coolwarm", vmin=-vmax, vmax=vmax, interpolation="nearest")
            ax.imshow(overlay, extent=extent, origin="upper", aspect="auto", interpolation="nearest")
            ax.set_title(f"{mode} | {name.replace('_', ' ')}")
            ax.set_xlabel("m/z")
            ax.set_ylabel("RT (min)")
            fig.colorbar(heatmap, ax=ax, shrink=0.8)
    fig.suptitle(f"{product}: discovery maps, green = repeated across validation batches")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def run_region_analysis(samples, seed, prepared_dir, model_dir, prediction_path, output_dir,
                        classes, cfg, model, prototypes, device, auxiliary, *, preassigned_roles=False):
    if cfg.in_channels != len(CHANNEL_NAMES):
        raise ValueError("Region analysis requires absolute intensity and relative composition channels")
    if not preassigned_roles:
        samples = split_region_cohort(samples)
    sample_records, region_records, batch_records, product_records = [], [], [], []
    region_masks = {}

    for product, product_rows in samples.groupby("true_class", sort=True):
        discovered = product_rows[product_rows["region_role"].eq("discovery")]
        validation = product_rows[product_rows["region_role"].eq("validation")]
        target_idx = classes.index(product)
        print(f"[Regions] {product}: {len(discovered)} discovery, {len(validation)} validation", flush=True)

        def compute(row):
            views, metrics = region_sample_maps(
                row, target_idx, prepared_dir, classes, cfg, model, prototypes, device, auxiliary,
            )
            sample_records.append({
                "seed": seed, "sample_id": row.sample_id, "product": product,
                "batch": row.batch_name, "role": row.region_role, **metrics,
            })
            return views

        if not discovered.empty:
            batch_maps = []
            for _, batch_rows in discovered.groupby("batch_name", sort=True):
                batch_stack = np.empty(
                    (len(batch_rows), len(REGION_SCORES), len(REGION_VIEWS), cfg.rt_bins, cfg.mz_bins),
                    dtype=np.float32,
                )
                for index, row in enumerate(batch_rows.itertuples(index=False)):
                    batch_stack[index] = compute(row)
                batch_maps.append(np.median(batch_stack, axis=0, overwrite_input=True))
                del batch_stack
            discovery_maps = np.median(np.stack(batch_maps), axis=0, overwrite_input=True)
            del batch_maps
            masks, records = discovery_regions(discovery_maps, product, cfg)
            region_masks[product] = masks
            grid_indices = region_grid_indices(masks)
        else:
            records = []

        by_batch = {}
        for batch, batch_rows in validation.groupby("batch_name", sort=True):
            scores = np.empty((len(batch_rows), len(REGION_SCORES), len(records)), dtype=np.float64)
            for index, row in enumerate(batch_rows.itertuples(index=False)):
                views = compute(row)
                if records:
                    scores[index] = region_sums(views, grid_indices, len(records))
            by_batch[batch] = scores
        validate_regions(records, by_batch, batch_records)
        if not discovered.empty:
            plot_region_discovery(
                product, discovery_maps, masks, records, cfg, output_dir / f"product_{safe_name(product)}_regions.png"
            )
        region_records.extend(records)
        for batch, batch_rows in product_rows.groupby("batch_name", sort=True):
            n_validation = int(batch_rows["region_role"].eq("validation").sum())
            product_records.append({
                "product": product, "batch": batch, "n_correct_samples": len(batch_rows),
                "n_discovery_samples": len(batch_rows) - n_validation, "n_validation_samples": n_validation,
                "enough_validation_samples": n_validation >= MIN_BATCH_VALIDATION,
            })
        print(f"[Regions] {product}: {len(records)} candidates, "
              f"{sum(row['repeated_across_validation_batches'] for row in records)} repeated across batches", flush=True)

    pd.DataFrame(sample_records).sort_values(["product", "batch", "sample_id"]).to_csv(
        output_dir / "sample_scores.csv", index=False
    )
    pd.DataFrame(product_records).to_csv(output_dir / "cohort_by_batch.csv", index=False)
    region_columns = list(region_records[0]) if region_records else ["product", "region_id", "view"]
    batch_columns = list(batch_records[0]) if batch_records else ["product", "region_id", "view", "batch"]
    pd.DataFrame(region_records, columns=region_columns).to_csv(output_dir / "candidate_regions.csv", index=False)
    pd.DataFrame(batch_records, columns=batch_columns).to_csv(output_dir / "regions_by_batch.csv", index=False)
    np.savez_compressed(output_dir / "region_masks.npz", **region_masks)
    (output_dir / "analysis_metadata.json").write_text(json.dumps({
        "protocol": REGION_PROTOCOL,
        "seed": seed,
        "prepared_dir": str(prepared_dir),
        "model_output_dir": str(model_dir),
        "evaluation_predictions": str(prediction_path),
        "auxiliary_attribution_dir": str(auxiliary[0]) if auxiliary is not None else None,
        "n_correct_samples": len(samples),
        "n_products": int(samples["true_class"].nunique()),
        "n_discovery_samples": int(samples["region_role"].eq("discovery").sum()),
        "n_validation_samples": int(samples["region_role"].eq("validation").sum()),
        "input_shape_channels_rt_mz": [cfg.in_channels, cfg.rt_bins, cfg.mz_bins],
        "rt_range_min": list(cfg.rt_range), "mz_range": list(cfg.mz_range),
        "scores": {mode: SCORE_MODES[mode][1] for mode in REGION_SCORES},
        "views": list(REGION_VIEWS),
        "split": (
            "Preserve the reference discovery/validation assignments after intersecting correct samples."
            if preassigned_roles else
            "Sort IDs by protocol-salted SHA256 within each product and batch. First floor(n/2) to "
            "validation, with singletons assigned to validation. Remaining samples go to discovery."
        ),
        "attribution": "Signed input gradients, L1-normalized per sample and channel, rounded to float16 "
                       "to match the pilot archive and then cast to float32. Combined view is the "
                       "equal-weight mean of those two normalized maps. Positive means the score locally "
                       "increases in the direction of increasing the corresponding normalized input.",
        "discovery": "Per-product per-batch median across discovery spectra, followed by a median across "
                     "discovery batches. Threshold positive main-score cells in each view at the recorded "
                     "quantile, connect by 4-neighbour adjacency and retain components meeting the size cut.",
        "positive_quantile": POSITIVE_QUANTILE, "min_region_cells": MIN_REGION_CELLS,
        "region_ids": "Unique within a product. The value identifies cells in its view in region_masks.npz; "
                      "zero is outside any candidate in that view. Coordinates report first and last bin centers.",
        "validation": "Sum signed gradients inside each fixed region per validation spectrum. Calculate "
                      "positive direction frequencies per score and jointly. Resample validation spectra "
                      "within each batch and summarize the median of batch medians with percentile intervals.",
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "min_validation_spectra_for_batch_repeat": MIN_BATCH_VALIDATION,
        "repeated_in_validation_samples": "At least two validation spectra, more than half positive on both scores, "
                                          "and both lower 2.5th percentiles of the bootstrap are positive.",
        "repeated_across_validation_batches": "Meets the sample-level rule and both batch medians are "
                                              "positive in at least two and a strict majority of eligible batches.",
        "scope": "Held-out spectra from observed batches; descriptive local sensitivity of this model on "
                 "correct Setting-A predictions. Bootstrap evaluates support within fixed regions.",
        "outputs": ["sample_scores.csv", "cohort_by_batch.csv", "candidate_regions.csv", "regions_by_batch.csv",
                    "region_masks.npz", "product_*_regions.png"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved region analysis to {output_dir}", flush=True)


def load_replication_cohort(reference_dir, prepared_dir, evaluation_root, cfg, *, include_discovery=False):
    reference = json.loads((reference_dir / "analysis_metadata.json").read_text(encoding="utf-8"))
    expected = {
        "protocol": REGION_PROTOCOL, "seed": REPLICATION_SEEDS[0], "views": list(REGION_VIEWS),
        "input_shape_channels_rt_mz": [cfg.in_channels, cfg.rt_bins, cfg.mz_bins],
        "rt_range_min": list(cfg.rt_range), "mz_range": list(cfg.mz_range),
        "scores": {mode: SCORE_MODES[mode][1] for mode in REGION_SCORES},
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "min_validation_spectra_for_batch_repeat": MIN_BATCH_VALIDATION,
    }
    for field, value in expected.items():
        if reference.get(field) != value:
            raise ValueError(f"Reference region run has incompatible {field}: {reference_dir}")

    reference_path = reference_dir / "sample_scores.csv"
    reference_rows = pd.read_csv(reference_path, dtype={"sample_id": str, "batch": str})
    roles = ("discovery", "validation") if include_discovery else ("validation",)
    columns = ["sample_id", "product", "batch"]
    if include_discovery:
        columns.append("role")
    matched = reference_rows.loc[reference_rows["role"].isin(roles), columns].copy()
    if (not matched["sample_id"].is_unique
            or any(reference_rows["role"].eq(role).sum() != reference[f"n_{role}_samples"] for role in roles)):
        raise ValueError(f"Invalid reference cohort: {reference_path}")
    metadata = pd.read_csv(prepared_dir / "metadata.csv", dtype={"sample_id": str, "batch_name": str})
    for seed in REPLICATION_SEEDS:
        prediction_path = evaluation_root / f"seed{seed}" / "setting_a_predictions.csv"
        predictions = pd.read_csv(prediction_path, dtype={"sample_id": str})
        correct = correct_setting_a_rows(predictions, metadata, reference_rows["product"].unique())
        if seed == REPLICATION_SEEDS[0]:
            require_matching_cohort(correct, reference_path, seed)
            matched = matched.merge(correct[["sample_id", "tensor_path", "pred_class"]], on="sample_id",
                                    how="left", validate="one_to_one")
        keys = correct[["sample_id", "true_class", "batch_name"]].rename(
            columns={"true_class": "product", "batch_name": "batch"}
        )
        keys[f"seed{seed}_correct"] = True
        matched = matched.merge(keys, on=["sample_id", "product", "batch"], how="left", validate="one_to_one")
        matched[f"seed{seed}_correct"] = matched[f"seed{seed}_correct"].eq(True)

    correctness = [f"seed{seed}_correct" for seed in REPLICATION_SEEDS]
    if not matched[correctness[0]].all():
        raise ValueError("Reference labels or batches disagree with the reference predictions")
    matched["included"] = matched[correctness].all(axis=1)
    samples = matched[matched["included"]].sort_values(["product", "batch", "sample_id"])
    if samples.empty:
        raise ValueError("No reference spectra were classified correctly by all three seeds")
    return matched, samples, reference


def load_replication_regions(reference_dir, cfg):
    candidates = pd.read_csv(reference_dir / "candidate_regions.csv")
    if candidates.empty or candidates.duplicated(["product", "region_id"]).any():
        raise ValueError(f"Reference candidates are empty or have duplicate region IDs: {reference_dir}")
    candidates = candidates.sort_values(["product", "region_id"]).rename(columns={
        "repeated_in_validation_samples": "reference_repeated_in_samples",
        "repeated_across_validation_batches": "reference_repeated_across_batches",
    })
    geometry = ["product", "region_id", "view", "n_cells", "rt_min", "rt_max", "mz_min", "mz_max",
                "reference_repeated_in_samples", "reference_repeated_across_batches"]
    candidates = candidates[geometry]
    indices = {}
    with np.load(reference_dir / "region_masks.npz", allow_pickle=False) as archive:
        for product, rows in candidates.groupby("product", sort=True):
            masks = archive[product]
            counts = rows["n_cells"].to_numpy()
            if (masks.shape != (len(REGION_VIEWS), cfg.rt_bins, cfg.mz_bins)
                    or not np.issubdtype(masks.dtype, np.integer)
                    or masks.min() < 0 or masks.max() > len(rows)
                    or not np.array_equal(rows["region_id"], np.arange(1, len(rows) + 1))):
                raise ValueError(f"Invalid reference region mask for {product}")
            for view, mask in zip(REGION_VIEWS, masks):
                expected_counts = np.where(rows["view"].eq(view), counts, 0)
                actual_counts = np.bincount(mask.ravel(), minlength=len(rows) + 1)[1:]
                if not np.array_equal(expected_counts, actual_counts):
                    raise ValueError(f"Mask and candidate table disagree for {product}/{view}")
            indices[product] = region_grid_indices(masks)
    return candidates, indices


def score_fixed_regions(samples, candidates, indices, model_root, prepared_dir, seed, reference):
    cfg, device, model, prototypes = load_seed_model(seed, model_root, prepared_dir)
    if ([cfg.in_channels, cfg.rt_bins, cfg.mz_bins] != reference["input_shape_channels_rt_mz"]
            or list(cfg.rt_range) != reference["rt_range_min"]
            or list(cfg.mz_range) != reference["mz_range"]):
        raise ValueError(f"Model input grid for seed{seed} differs from the reference region grid")
    classes = list(prototypes.class_names)
    if len(classes) < 2:
        raise ValueError(f"At least two class prototypes are required for seed{seed}")
    records, batch_records, sample_records = [], [], []
    positive_spectra, positive_batches = {}, {}
    for product, rows in samples.groupby("product", sort=True):
        target = classes.index(product)
        regions = candidates.loc[candidates["product"].eq(product), ["product", "region_id", "view"]]
        current = regions.to_dict("records")
        print(f"[Cross-seed] seed{seed} {product}: {len(rows)} spectra, {len(current)} fixed regions", flush=True)
        by_batch = {}
        for batch, batch_rows in rows.groupby("batch", sort=True):
            values = np.empty((len(batch_rows), len(REGION_SCORES), len(current)), dtype=np.float64)
            for index, row in enumerate(batch_rows.itertuples(index=False)):
                views, metrics = region_sample_maps(
                    row, target, prepared_dir, classes, cfg, model, prototypes, device, auxiliary=None,
                )
                if current:
                    values[index] = region_sums(views, indices[product], len(current))
                sample_records.append({"seed": seed, "sample_id": row.sample_id, "product": product,
                                       "batch": batch, **metrics})
            by_batch[batch] = values
        if current:
            validate_regions(current, by_batch, batch_records)
            records.extend(current)
            positive_spectra[product] = (np.concatenate(list(by_batch.values())) > 0).all(axis=1)
            eligible = [values for values in by_batch.values() if len(values) >= MIN_BATCH_VALIDATION]
            positive_batches[product] = np.array(
                [(np.median(values, axis=0) > 0).all(axis=0) for values in eligible], dtype=bool,
            ).reshape(len(eligible), len(current))
    return records, batch_records, sample_records, positive_spectra, positive_batches


def replication_summary(regions, cohort_by_batch):
    summary = []
    for (product, view), rows in regions.groupby(["product", "view"], sort=True):
        cohort = cohort_by_batch[cohort_by_batch["product"].eq(product)]
        n_samples = int(cohort["n_common_validation"].sum())
        n_batches = int(cohort["eligible_batch"].sum())
        stable_samples = rows[rows["reference_repeated_in_samples"]]
        stable_batches = rows[rows["reference_repeated_across_batches"]]
        row = {"product": product, "view": view, "n_fixed_regions": len(rows), "n_common_samples": n_samples,
               "n_eligible_common_batches": n_batches,
               "n_reference_sample_repeated": len(stable_samples),
               "n_reference_batch_repeated": len(stable_batches)}
        for seed in REPLICATION_SEEDS:
            value = stable_samples[f"seed{seed}_repeated_in_validation_samples"]
            row[f"n_seed{seed}_sample_repeated"] = int(value.sum()) if n_samples >= 2 else None
        row["n_reproduced_across_seeds"] = int(stable_samples["reproduced_across_seeds"].sum()) if n_samples >= 2 else None
        row["n_reproduced_across_seeds_and_batches"] = (
            int(stable_batches["reproduced_across_seeds_and_batches"].sum()) if n_batches >= 2 else None
        )
        summary.append(row)
    return pd.DataFrame(summary)


def plot_replication_summary(summary, destination):
    combined = summary[summary["view"].eq("combined")]
    if combined.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    labels = combined["product"].to_list()
    x = np.arange(len(labels))
    width = 0.19
    for index, (key, label) in enumerate([
        *[(f"n_seed{seed}_sample_repeated", f"seed{seed}") for seed in REPLICATION_SEEDS],
        ("n_reproduced_across_seeds", "All three seeds"),
    ]):
        count = combined[key].to_numpy(dtype=float)
        denominator = combined["n_reference_sample_repeated"].replace(0, np.nan).to_numpy(dtype=float)
        axes[0].bar(x + (index - 1.5) * width, 100 * count / denominator, width, label=label)
    axes[0].set_title("Sample repeatability on the common validation spectra")
    axes[0].legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    count = combined["n_reproduced_across_seeds_and_batches"].to_numpy(dtype=float)
    denominator = combined["n_reference_batch_repeated"].replace(0, np.nan).to_numpy(dtype=float)
    axes[1].bar(x, 100 * count / denominator, color="#34745e", width=0.55)
    for pos, (n_passed, n_total) in enumerate(zip(count, denominator)):
        if np.isfinite(n_passed) and np.isfinite(n_total):
            axes[1].annotate(f"{int(n_passed)}/{int(n_total)}", (pos, 100 * n_passed / n_total),
                             xytext=(0, 4), textcoords="offset points", ha="center")
        else:
            axes[1].text(pos, 3, "N/A", ha="center", color="#666666")
    axes[1].set_title("Repeatability across all three seeds in the same eligible batches")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 112)
        ax.set_ylabel("% of seed41 validated regions")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("Fixed seed41 regions | combined view")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def run_cross_seed_replication(reference_dir, prepared_dir, evaluation_root, model_root, output_dir):
    cfg = Config()
    cfg.prepared_dir = str(prepared_dir)
    if apply_prepared_input_config(cfg) is None:
        raise FileNotFoundError(prepared_dir / "grid_info.json")
    cohort, samples, reference = load_replication_cohort(reference_dir, prepared_dir, evaluation_root, cfg)
    candidates, indices = load_replication_regions(reference_dir, cfg)
    cohort_by_batch = (cohort.groupby(["product", "batch"], sort=True)["included"]
                       .agg(n_reference_validation="size", n_common_validation="sum").reset_index())
    cohort_by_batch["eligible_batch"] = cohort_by_batch["n_common_validation"].ge(MIN_BATCH_VALIDATION)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Cross-seed] {len(samples)}/{len(cohort)} reference validation spectra are correct for all seeds", flush=True)

    results = candidates.copy()
    all_batch_records, all_sample_records = [], []
    common_positive_spectra, common_positive_batches = {}, {}
    keys = ["product", "region_id", "view"]
    stats = ["both_positive_sample_fraction", "main_equal_batch_median", "auxiliary_equal_batch_median",
             "main_bootstrap_lower", "main_bootstrap_upper", "auxiliary_bootstrap_lower", "auxiliary_bootstrap_upper",
             "n_eligible_batches_both_positive", "repeated_in_validation_samples", "repeated_across_validation_batches"]
    for seed in REPLICATION_SEEDS:
        records, batch_rows, sample_rows, positive_spectra, positive_batches = score_fixed_regions(
            samples, candidates, indices, model_root, prepared_dir, seed, reference,
        )
        per_seed = pd.DataFrame(records, columns=keys + stats)
        per_seed = per_seed.rename(columns={name: f"seed{seed}_{name}" for name in stats})
        results = results.merge(per_seed, on=keys, how="left", validate="one_to_one")
        all_batch_records.extend({"seed": seed, **row} for row in batch_rows)
        all_sample_records.extend(sample_rows)
        for product, signs in positive_spectra.items():
            if product not in common_positive_spectra:
                common_positive_spectra[product] = signs
                common_positive_batches[product] = positive_batches[product]
            else:
                common_positive_spectra[product] &= signs
                common_positive_batches[product] &= positive_batches[product]

    results["all_seeds_both_positive_sample_fraction"] = np.nan
    results["n_eligible_batches_all_seeds_both_positive"] = pd.Series(pd.NA, index=results.index, dtype="Int64")
    results["n_eligible_common_batches"] = results["product"].map(
        cohort_by_batch.groupby("product")["eligible_batch"].sum()
    ).fillna(0).astype(int)
    for product, signs in common_positive_spectra.items():
        rows = results["product"].eq(product)
        results.loc[rows, "all_seeds_both_positive_sample_fraction"] = signs.mean(axis=0)
        results.loc[rows, "n_eligible_batches_all_seeds_both_positive"] = common_positive_batches[product].sum(axis=0)
    passing = [f"seed{seed}_repeated_in_validation_samples" for seed in REPLICATION_SEEDS]
    results["reproduced_across_seeds"] = (
        results["reference_repeated_in_samples"] & results[passing].eq(True).all(axis=1)
    )
    joint_batch_count = results["n_eligible_batches_all_seeds_both_positive"].fillna(0)
    results["reproduced_across_seeds_and_batches"] = (
        results["reference_repeated_across_batches"] & results["reproduced_across_seeds"]
        & joint_batch_count.ge(2) & joint_batch_count.gt(results["n_eligible_common_batches"] / 2)
    )
    summary = replication_summary(results, cohort_by_batch)
    outputs = {
        "replication_summary.csv": summary, "region_replication.csv": results,
        "cohort_by_batch.csv": cohort_by_batch, "validation_cohort.csv": cohort.drop(columns="tensor_path"),
        "regions_by_batch.csv": pd.DataFrame(all_batch_records), "sample_scores.csv": pd.DataFrame(all_sample_records),
    }
    for name, table in outputs.items():
        table.to_csv(output_dir / name, index=False)
    plot_replication_summary(summary, output_dir / "replication_summary.png")
    (output_dir / "analysis_metadata.json").write_text(json.dumps({
        "protocol": "fixed_region_cross_seed_v1", "reference_protocol": REGION_PROTOCOL,
        "reference_dir": str(reference_dir), "seeds": list(REPLICATION_SEEDS),
        "prepared_dir": str(prepared_dir), "model_output_root": str(model_root),
        "evaluation_root": str(evaluation_root), "n_reference_validation": len(cohort),
        "n_common_validation": len(samples), "views": list(REGION_VIEWS),
        "attribution": reference["attribution"], "scores": reference["scores"],
        "paired_cohort": "Reference seed41 validation sample IDs correctly classified by all three seeds, "
                         "with the same product and batch for every seed.",
        "regions": "All reference candidate masks are scored unchanged. The two replication flags require "
                   "the corresponding pass in the original seed41 validation.",
        "sample_repeat_rule_per_seed": reference["repeated_in_validation_samples"],
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "min_validation_spectra_for_batch_repeat": MIN_BATCH_VALIDATION,
        "cross_seed_rule": "The original sample repeat criterion passes independently for all seeds "
                           "on the paired cohort. The joint spectrum fraction uses the same spectra across seeds.",
        "cross_seed_and_batch_rule": "The cross-seed rule passes and both score medians are positive "
                                     "for all seeds in the same two or more eligible batches, representing "
                                     "a strict majority of eligible batches.",
        "scope": "Seed-to-seed replication of local input sensitivity in common correct spectra from observed batches.",
        "outputs": [*outputs, "replication_summary.png"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved cross-seed replication to {output_dir}", flush=True)


def compare_independent_masks(seed_dirs, products):
    """Compare grid cells in each direction because discovered regions can split or merge."""
    rows, region_counts = [], []
    with ExitStack() as resources:
        archives = {seed: resources.enter_context(np.load(directory / "region_masks.npz", allow_pickle=False))
                    for seed, directory in seed_dirs.items()}
        tables = {seed: pd.read_csv(directory / "candidate_regions.csv") for seed, directory in seed_dirs.items()}
        for product in products:
            labels = {seed: archive[product] for seed, archive in archives.items()}
            product_tables = {seed: table.loc[table["product"].eq(product)] for seed, table in tables.items()}
            for view_index, view in enumerate(REGION_VIEWS):
                candidates, validated = {}, {}
                for seed in seed_dirs:
                    grid = labels[seed][view_index]
                    regions = product_tables[seed].loc[product_tables[seed]["view"].eq(view)]
                    stable = regions[regions["repeated_in_validation_samples"]] if len(regions) else regions
                    candidates[seed] = grid > 0
                    validated[seed] = np.isin(grid, stable["region_id"].to_numpy(dtype=np.int32), kind="table")
                    region_counts.append({
                        "product": product, "view": view, "seed": seed,
                        "n_candidate_regions": len(regions), "n_validated_regions": len(stable),
                        "n_candidate_cells": int(candidates[seed].sum()),
                        "n_validated_cells": int(validated[seed].sum()),
                    })
                stages = {"candidate": candidates, "sample_validated": validated}
                for rt_bins, mz_bins in OVERLAP_TOLERANCES:
                    size = (2 * rt_bins + 1, 2 * mz_bins + 1)
                    nearby = {stage: {seed: ndimage.maximum_filter(mask, size=size, mode="constant", cval=0)
                                      for seed, mask in masks.items()} for stage, masks in stages.items()}
                    for anchor in seed_dirs:
                        others = tuple(seed for seed in seed_dirs if seed != anchor)
                        for compared in (*combinations(others, 1), others):
                            seed_group = (anchor, *compared)
                            for stage, masks in stages.items():
                                base = masks[anchor]
                                exact = np.logical_and.reduce([masks[seed] for seed in seed_group])
                                union = np.logical_or.reduce([masks[seed] for seed in seed_group])
                                near = base & np.logical_and.reduce([nearby[stage][seed] for seed in compared])
                                candidate_near = base & np.logical_and.reduce(
                                    [nearby["candidate"][seed] for seed in compared]
                                )
                                n_base, n_exact, n_near, n_union, n_candidate_near = map(
                                    int, (base.sum(), exact.sum(), near.sum(), union.sum(), candidate_near.sum())
                                )
                                rows.append({
                                    "product": product, "view": view, "stage": stage, "anchor_seed": anchor,
                                    "compared_seeds": "+".join(map(str, compared)), "n_models": len(seed_group),
                                    "rt_tolerance_bins": rt_bins, "mz_tolerance_bins": mz_bins,
                                    "n_anchor_cells": n_base, "n_exact_shared_cells": n_exact,
                                    "n_exact_union_cells": n_union,
                                    "exact_jaccard": n_exact / n_union if n_union else np.nan,
                                    "n_near_shared_cells": n_near,
                                    "near_coverage": n_near / n_base if n_base else np.nan,
                                    "n_near_candidate_only_cells": n_candidate_near - n_near,
                                    "n_outside_near_candidates_cells": n_base - n_candidate_near,
                                })
    return pd.DataFrame(rows), pd.DataFrame(region_counts)


def plot_independent_overlap(overlap, destination):
    rt_bins, mz_bins = OVERLAP_TOLERANCES[-1]
    summary = overlap.loc[
        overlap["view"].eq("combined") & overlap["stage"].eq("sample_validated") & overlap["n_models"].eq(3)
        & overlap["rt_tolerance_bins"].eq(rt_bins) & overlap["mz_tolerance_bins"].eq(mz_bins)
    ].groupby("product", sort=True).sum(numeric_only=True)
    denominator = summary["n_anchor_cells"].replace(0, np.nan)
    shares = [summary["n_exact_shared_cells"], summary["n_near_shared_cells"] - summary["n_exact_shared_cells"],
              summary["n_near_candidate_only_cells"], summary["n_outside_near_candidates_cells"]]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    bottom = np.zeros(len(summary))
    for count, label in zip(shares, ["Exact in all seeds", "Nearby validated in both other seeds",
                                     "Near candidates in both, without validation in both",
                                     "No nearby candidate in at least one seed"]):
        pct = (100 * count / denominator).fillna(0).to_numpy()
        ax.bar(summary.index, pct, bottom=bottom, label=label)
        bottom += pct
    for product in summary.index[denominator.isna()]:
        ax.text(product, 2, "N/A", ha="center")
    ax.set(ylim=(0, 105), ylabel="Share of validated grid cells (%)",
           title=f"Independent discovery | Combined channels | Within {rt_bins} RT bins and {mz_bins} m/z bin")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _continuous_top_mask(values, fraction, *, positive_only):
    values = np.asarray(values)
    flat = values.ravel()
    count = max(1, int(np.ceil(fraction * flat.size)))
    ranked = flat[flat > 0] if positive_only else np.abs(flat)
    if not ranked.size:
        return np.zeros(values.shape, dtype=bool)
    count = min(count, ranked.size)
    threshold = np.partition(ranked, ranked.size - count)[ranked.size - count]
    if positive_only:
        return (values > 0) & (values >= threshold)
    return np.abs(values) >= threshold


def _positive_quantile_mask(values, quantile):
    values = np.asarray(values)
    positive = values[values > 0]
    if not positive.size:
        return np.zeros(values.shape, dtype=bool)
    return values >= np.quantile(positive, quantile)


def _safe_pearson(first, second):
    first = np.asarray(first, dtype=np.float64).ravel()
    second = np.asarray(second, dtype=np.float64).ravel()
    first = first - first.mean()
    second = second - second.mean()
    denominator = np.sqrt(np.dot(first, first) * np.dot(second, second))
    return float(np.dot(first, second) / denominator) if denominator else np.nan


def _safe_cosine(first, second):
    first = np.asarray(first, dtype=np.float64).ravel()
    second = np.asarray(second, dtype=np.float64).ravel()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return float(np.dot(first, second) / denominator) if denominator else np.nan


def _mask_jaccard(first, second):
    union = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / union) if union else np.nan


def _near_coverage(source, target, rt_tolerance, mz_tolerance):
    source_count = int(np.count_nonzero(source))
    if not source_count:
        return np.nan
    neighborhood = ndimage.maximum_filter(
        target.astype(np.uint8),
        size=(2 * rt_tolerance + 1, 2 * mz_tolerance + 1),
        mode="constant", cval=0,
    )
    return float(np.count_nonzero(source & neighborhood.astype(bool)) / source_count)


def _symmetric_near_coverage(first, second, rt_tolerance, mz_tolerance):
    directed = (
        _near_coverage(first, second, rt_tolerance, mz_tolerance),
        _near_coverage(second, first, rt_tolerance, mz_tolerance),
    )
    finite = [value for value in directed if np.isfinite(value)]
    return float(np.mean(finite)) if finite else np.nan


def _same_sign_near_coverage(first_mask, first_map, second_mask, second_map,
                             rt_tolerance, mz_tolerance):
    def directed(source_mask, source_map, target_mask, target_map):
        total = int(np.count_nonzero(source_mask))
        if not total:
            return np.nan
        covered = np.zeros(source_mask.shape, dtype=bool)
        for sign in (-1, 1):
            source = source_mask & (source_map * sign > 0)
            target = target_mask & (target_map * sign > 0)
            if np.any(target):
                neighborhood = ndimage.maximum_filter(
                    target.astype(np.uint8),
                    size=(2 * rt_tolerance + 1, 2 * mz_tolerance + 1),
                    mode="constant", cval=0,
                )
                covered |= source & neighborhood.astype(bool)
        return float(np.count_nonzero(covered) / total)

    values = (
        directed(first_mask, first_map, second_mask, second_map),
        directed(second_mask, second_map, first_mask, first_map),
    )
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else np.nan


def _continuous_map_similarity(first, second):
    positive_first, positive_second = np.maximum(first, 0), np.maximum(second, 0)
    negative_first, negative_second = np.maximum(-first, 0), np.maximum(-second, 0)
    top_first = _continuous_top_mask(first, 0.05, positive_only=False)
    top_second = _continuous_top_mask(second, 0.05, positive_only=False)
    high_response_union = top_first | top_second
    return {
        "signed_pearson_all_grid": _safe_pearson(first, second),
        "signed_cosine_all_grid": _safe_cosine(first, second),
        "absolute_magnitude_pearson_all_grid": _safe_pearson(np.abs(first), np.abs(second)),
        "absolute_magnitude_cosine_all_grid": _safe_cosine(np.abs(first), np.abs(second)),
        "positive_response_cosine_all_grid": _safe_cosine(positive_first, positive_second),
        "negative_response_cosine_all_grid": _safe_cosine(negative_first, negative_second),
        "signed_pearson_union_top5pct_magnitude": _safe_pearson(
            first[high_response_union], second[high_response_union]
        ),
        "absolute_magnitude_cosine_union_top5pct": _safe_cosine(
            np.abs(first[high_response_union]), np.abs(second[high_response_union])
        ),
        "positive_response_cosine_union_top5pct": _safe_cosine(
            positive_first[high_response_union], positive_second[high_response_union]
        ),
    }


def compare_continuous_discovery_maps(maps_by_seed, products, cfg, output_dir):
    """Compare unthresholded, equal-batch discovery maps across seeds."""
    similarity_rows, hotspot_rows, q98_rows = [], [], []
    for seed_a, seed_b in combinations(REPLICATION_SEEDS, 2):
        for product in products:
            if product not in maps_by_seed[seed_a] or product not in maps_by_seed[seed_b]:
                continue
            for score_idx, score_name in enumerate(REGION_SCORES):
                for view_idx, view_name in enumerate(REGION_VIEWS):
                    first = maps_by_seed[seed_a][product][score_idx, view_idx]
                    second = maps_by_seed[seed_b][product][score_idx, view_idx]
                    if first.shape != second.shape:
                        raise ValueError(f"Continuous map shape mismatch for {product}, {score_name}, {view_name}")
                    shared = {
                        "product": product, "seed_a": seed_a, "seed_b": seed_b,
                        "score": score_name, "view": view_name,
                    }
                    similarity_rows.append({**shared, **_continuous_map_similarity(first, second)})
                    q98_a = _positive_quantile_mask(first, POSITIVE_QUANTILE)
                    q98_b = _positive_quantile_mask(second, POSITIVE_QUANTILE)
                    for rt_tolerance, mz_tolerance in OVERLAP_TOLERANCES:
                        q98_rows.append({
                            **shared,
                            "positive_quantile": POSITIVE_QUANTILE,
                            "matches_existing_region_threshold_rule": score_name == "main",
                            "rt_tolerance_bins": rt_tolerance,
                            "mz_tolerance_bins": mz_tolerance,
                            "q98_positive_cells_seed_a": int(q98_a.sum()),
                            "q98_positive_cells_seed_b": int(q98_b.sum()),
                            "q98_positive_exact_jaccard": _mask_jaccard(q98_a, q98_b),
                            "q98_positive_near_coverage": _symmetric_near_coverage(
                                q98_a, q98_b, rt_tolerance, mz_tolerance
                            ),
                        })
                    for fraction in CONTINUOUS_TOP_FRACTIONS:
                        absolute_a = _continuous_top_mask(first, fraction, positive_only=False)
                        absolute_b = _continuous_top_mask(second, fraction, positive_only=False)
                        positive_a = _continuous_top_mask(first, fraction, positive_only=True)
                        positive_b = _continuous_top_mask(second, fraction, positive_only=True)
                        exact_sign_intersection = (
                            absolute_a & absolute_b & (first != 0) & (second != 0)
                        )
                        if np.any(exact_sign_intersection):
                            same_sign_exact = float(np.mean(
                                np.sign(first[exact_sign_intersection])
                                == np.sign(second[exact_sign_intersection])
                            ))
                        else:
                            same_sign_exact = np.nan
                        for rt_tolerance, mz_tolerance in OVERLAP_TOLERANCES:
                            hotspot_rows.append({
                                **shared,
                                "top_fraction_of_grid": fraction,
                                "rt_tolerance_bins": rt_tolerance,
                                "mz_tolerance_bins": mz_tolerance,
                                "top_abs_cells_seed_a": int(absolute_a.sum()),
                                "top_abs_cells_seed_b": int(absolute_b.sum()),
                                "top_abs_exact_jaccard": _mask_jaccard(absolute_a, absolute_b),
                                "top_abs_near_coverage": _symmetric_near_coverage(
                                    absolute_a, absolute_b, rt_tolerance, mz_tolerance
                                ),
                                "top_abs_same_sign_exact_fraction": same_sign_exact,
                                "top_abs_same_sign_near_coverage": _same_sign_near_coverage(
                                    absolute_a, first, absolute_b, second,
                                    rt_tolerance, mz_tolerance,
                                ),
                                "top_positive_cells_seed_a": int(positive_a.sum()),
                                "top_positive_cells_seed_b": int(positive_b.sum()),
                                "top_positive_exact_jaccard": _mask_jaccard(positive_a, positive_b),
                                "top_positive_near_coverage": _symmetric_near_coverage(
                                    positive_a, positive_b, rt_tolerance, mz_tolerance
                                ),
                            })

    similarity = pd.DataFrame(similarity_rows)
    hotspots = pd.DataFrame(hotspot_rows)
    q98 = pd.DataFrame(q98_rows)
    similarity.to_csv(output_dir / "continuous_map_pair_similarity.csv", index=False)
    hotspots.to_csv(output_dir / "continuous_hotspot_overlap.csv", index=False)
    q98.to_csv(output_dir / "continuous_q98_overlap.csv", index=False)
    metric_columns = [
        "top_abs_exact_jaccard", "top_abs_near_coverage", "top_abs_same_sign_exact_fraction",
        "top_abs_same_sign_near_coverage", "top_positive_exact_jaccard", "top_positive_near_coverage",
    ]
    group_columns = [
        "product", "score", "view", "top_fraction_of_grid", "rt_tolerance_bins", "mz_tolerance_bins",
    ]
    summary = (hotspots.groupby(group_columns, dropna=False)[metric_columns]
               .agg(["median", "min", "max"]).reset_index())
    summary.columns = [
        "_".join(str(part) for part in column if part != "").rstrip("_")
        if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    summary.to_csv(output_dir / "continuous_consistency_summary.csv", index=False)
    q98_summary = (q98.groupby(["product", "score", "view", "rt_tolerance_bins", "mz_tolerance_bins"])
                   [["q98_positive_exact_jaccard", "q98_positive_near_coverage"]]
                   .agg(["median", "min", "max"]).reset_index())
    q98_summary.columns = [
        "_".join(str(part) for part in column if part != "").rstrip("_")
        if isinstance(column, tuple) else column
        for column in q98_summary.columns
    ]
    q98_summary.to_csv(output_dir / "continuous_q98_consistency_summary.csv", index=False)

    rt0, rt1 = cfg.rt_range
    mz0, mz1 = cfg.mz_range
    for product in products:
        if not all(product in maps_by_seed[seed] for seed in REPLICATION_SEEDS):
            continue
        for score_idx, score_name in enumerate(REGION_SCORES):
            fig, axes = plt.subplots(
                len(REPLICATION_SEEDS), len(REGION_VIEWS), figsize=(14, 9),
                sharex=True, sharey=True, constrained_layout=True,
            )
            axes = np.asarray(axes)
            for view_idx, view_name in enumerate(REGION_VIEWS):
                pooled_abs = np.concatenate([
                    np.abs(maps_by_seed[seed][product][score_idx, view_idx]).ravel()
                    for seed in REPLICATION_SEEDS
                ])
                vmax = max(float(np.quantile(pooled_abs, 0.98)), 1e-12)
                last_image = None
                for row_idx, seed in enumerate(REPLICATION_SEEDS):
                    data = maps_by_seed[seed][product][score_idx, view_idx]
                    last_image = axes[row_idx, view_idx].imshow(
                        data, origin="upper", extent=(mz0, mz1, rt1, rt0),
                        aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax,
                        interpolation="nearest",
                    )
                    axes[row_idx, view_idx].set_title(view_name if row_idx == 0 else "")
                    axes[row_idx, view_idx].set_ylabel(f"seed{seed}\nRT (min)")
                    if row_idx == len(REPLICATION_SEEDS) - 1:
                        axes[row_idx, view_idx].set_xlabel("m/z")
                fig.colorbar(last_image, ax=axes[:, view_idx].tolist(), shrink=0.78,
                             label="Signed normalized gradient")
            fig.suptitle(
                f"{product}: {score_name} continuous maps, common color scale across seeds",
                fontsize=14,
            )
            fig.savefig(output_dir / f"continuous_{score_name}_{safe_name(product)}.png", dpi=120)
            plt.close(fig)
    return similarity, hotspots, summary, q98, q98_summary


def run_continuous_seed_comparison(reference_dir, prepared_dir, evaluation_root, model_root, output_dir):
    """Recompute only shared discovery maps, then compare their continuous responses."""
    cfg = Config()
    cfg.prepared_dir = str(prepared_dir)
    if apply_prepared_input_config(cfg) is None:
        raise FileNotFoundError(prepared_dir / "grid_info.json")
    cohort, samples, reference = load_replication_cohort(
        reference_dir, prepared_dir, evaluation_root, cfg, include_discovery=True,
    )
    samples = samples.rename(columns={"product": "true_class", "batch": "batch_name", "role": "region_role"})
    products = sorted(cohort["product"].unique())
    counts = (samples.groupby(["true_class", "region_role"]).size().unstack(fill_value=0)
              .reindex(index=products, columns=["discovery", "validation"], fill_value=0))
    if not counts.ge(MIN_BATCH_VALIDATION).to_numpy().all():
        raise ValueError(f"Each product needs at least two common spectra in each role:\n{counts.to_string()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    cohort.drop(columns="tensor_path").to_csv(output_dir / "paired_cohort.csv", index=False)
    print(f"[Continuous-seed] {counts['discovery'].sum()} common discovery spectra; "
          "validation spectra are not recomputed", flush=True)

    maps_by_seed = {}
    for seed in REPLICATION_SEEDS:
        seed_cfg, device, model, prototypes = load_seed_model(seed, model_root, prepared_dir)
        if ([seed_cfg.in_channels, seed_cfg.rt_bins, seed_cfg.mz_bins] != reference["input_shape_channels_rt_mz"]
                or list(seed_cfg.rt_range) != reference["rt_range_min"]
                or list(seed_cfg.mz_range) != reference["mz_range"]):
            raise ValueError(f"Model input grid for seed{seed} differs from the reference region grid")
        classes = list(prototypes.class_names)
        if len(classes) < 2 or not set(products).issubset(classes):
            raise ValueError(f"Missing class prototypes for seed{seed}")

        maps_by_product = {}
        for product, product_rows in samples.groupby("true_class", sort=True):
            discovered = product_rows[product_rows["region_role"].eq("discovery")]
            target_idx = classes.index(product)
            batch_maps = []
            for batch, batch_rows in discovered.groupby("batch_name", sort=True):
                batch_stack = np.empty(
                    (len(batch_rows), len(REGION_SCORES), len(REGION_VIEWS),
                     seed_cfg.rt_bins, seed_cfg.mz_bins),
                    dtype=np.float32,
                )
                for index, row in enumerate(batch_rows.itertuples(index=False)):
                    views, _ = region_sample_maps(
                        row, target_idx, prepared_dir, classes, seed_cfg,
                        model, prototypes, device, auxiliary=None,
                    )
                    batch_stack[index] = views
                batch_maps.append(np.median(batch_stack, axis=0, overwrite_input=True))
                del batch_stack
            maps_by_product[product] = np.median(np.stack(batch_maps), axis=0, overwrite_input=True)
            del batch_maps
            print(f"[Continuous-seed] seed{seed} {product}: {len(discovered)} discovery spectra "
                  f"across {discovered['batch_name'].nunique()} batches", flush=True)
        maps_by_seed[seed] = maps_by_product
        del model, prototypes

    compare_continuous_discovery_maps(maps_by_seed, products, seed_cfg, output_dir)
    (output_dir / "analysis_metadata.json").write_text(json.dumps({
        "protocol": "continuous_correct_sample_seed_comparison_v1",
        "reference_protocol": REGION_PROTOCOL,
        "reference_dir": str(reference_dir), "seeds": list(REPLICATION_SEEDS),
        "prepared_dir": str(prepared_dir), "model_output_root": str(model_root),
        "evaluation_root": str(evaluation_root),
        "n_common_discovery": int(counts["discovery"].sum()),
        "n_common_validation": int(counts["validation"].sum()),
        "cohort": "Identical sample IDs across seeds, correct for all three models; original discovery roles retained.",
        "prediction_check": "Every recomputed sample prediction is checked against the saved Setting-A prediction.",
        "aggregation": "Per product-batch median across discovery spectra, followed by median across batches; "
                        "matches the existing region-discovery aggregation.",
        "attribution": "Signed input gradients, L1-normalized per sample and channel, rounded to float16 "
                       "before batch aggregation. Combined view is the equal-weight mean of the two channels.",
        "global_metrics": "Pearson and cosine similarities on signed maps, absolute magnitudes, and "
                          "positive/negative response maps.",
        "hotspots": "Top grid fractions by absolute response magnitude and by positive signed response; "
                    "exact overlap and symmetric neighborhood coverage are reported separately. For the main "
                    "score, also compares the original positive 98th-percentile threshold before connected "
                    "components; the auxiliary score uses the same threshold as a descriptive analogue.",
        "top_fractions_of_grid": list(CONTINUOUS_TOP_FRACTIONS),
        "neighborhood_tolerances_bins_rt_mz": list(OVERLAP_TOLERANCES),
        "rt_bin_width_min": float((seed_cfg.rt_range[1] - seed_cfg.rt_range[0]) / (seed_cfg.rt_bins - 1)),
        "mz_bin_width": float((seed_cfg.mz_range[1] - seed_cfg.mz_range[0]) / (seed_cfg.mz_bins - 1)),
        "plot_scale": "Each product/score/view uses one shared symmetric 98th-percentile absolute-value "
                      "limit pooled across all three seeds.",
        "interpretation": "Descriptive agreement of normalized signed input-gradient sensitivity maps; "
                          "not a causal test of chemical feature necessity.",
        "scope": "Correct Setting-A samples in the shared discovery cohort only; no difficult-batch analysis, "
                 "model training, region validation, or per-sample map archive.",
        "outputs": ["paired_cohort.csv", "continuous_map_pair_similarity.csv",
                    "continuous_hotspot_overlap.csv", "continuous_consistency_summary.csv",
                    "continuous_q98_overlap.csv", "continuous_q98_consistency_summary.csv",
                    "continuous_main_*.png", "continuous_auxiliary_*.png"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved continuous map comparison to {output_dir}", flush=True)


def run_independent_seed_discovery(reference_dir, prepared_dir, evaluation_root, model_root, output_dir):
    cfg = Config()
    cfg.prepared_dir = str(prepared_dir)
    if apply_prepared_input_config(cfg) is None:
        raise FileNotFoundError(prepared_dir / "grid_info.json")
    cohort, samples, reference = load_replication_cohort(
        reference_dir, prepared_dir, evaluation_root, cfg, include_discovery=True,
    )
    samples = samples.rename(columns={"product": "true_class", "batch": "batch_name", "role": "region_role"})
    products = sorted(cohort["product"].unique())
    counts = (samples.groupby(["true_class", "region_role"]).size().unstack(fill_value=0)
              .reindex(index=products, columns=["discovery", "validation"], fill_value=0))
    if not counts.ge(MIN_BATCH_VALIDATION).to_numpy().all():
        raise ValueError(f"Each product needs at least two common spectra in each role:\n{counts.to_string()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    cohort.drop(columns="tensor_path").to_csv(output_dir / "paired_cohort.csv", index=False)
    print(f"[Independent-seed] {counts['discovery'].sum()} common discovery spectra, "
          f"{counts['validation'].sum()} common validation spectra", flush=True)
    seed_dirs = {}
    for seed in REPLICATION_SEEDS:
        cfg, device, model, prototypes = load_seed_model(seed, model_root, prepared_dir)
        if ([cfg.in_channels, cfg.rt_bins, cfg.mz_bins] != reference["input_shape_channels_rt_mz"]
                or list(cfg.rt_range) != reference["rt_range_min"] or list(cfg.mz_range) != reference["mz_range"]):
            raise ValueError(f"Model input grid for seed{seed} differs from the reference region grid")
        classes = list(prototypes.class_names)
        if len(classes) < 2 or not set(products).issubset(classes):
            raise ValueError(f"Missing class prototypes for seed{seed}")
        seed_dir = output_dir / f"seed{seed}"
        seed_dir.mkdir()
        print(f"[Independent-seed] Discovering and validating regions for seed{seed}", flush=True)
        run_region_analysis(
            samples, seed, prepared_dir, model_root / f"seed{seed}",
            evaluation_root / f"seed{seed}" / "setting_a_predictions.csv", seed_dir,
            classes, cfg, model, prototypes, device, auxiliary=None, preassigned_roles=True,
        )
        seed_dirs[seed] = seed_dir
        del model, prototypes

    overlap, region_counts = compare_independent_masks(seed_dirs, products)
    overlap.to_csv(output_dir / "overlap_by_product.csv", index=False)
    region_counts.to_csv(output_dir / "region_counts.csv", index=False)
    plot_independent_overlap(overlap, output_dir / "overlap_summary.png")
    (output_dir / "analysis_metadata.json").write_text(json.dumps({
        "protocol": "independent_seed_regions_v1", "reference_protocol": REGION_PROTOCOL,
        "reference_dir": str(reference_dir), "seeds": list(REPLICATION_SEEDS),
        "prepared_dir": str(prepared_dir), "model_output_root": str(model_root),
        "evaluation_root": str(evaluation_root), "n_common_discovery": int(counts["discovery"].sum()),
        "n_common_validation": int(counts["validation"].sum()),
        "cohort": "Identical sample IDs across seeds, correct for all models, retaining their original roles.",
        "overlap_tolerances_bins_rt_mz": OVERLAP_TOLERANCES,
        "exact_jaccard": "Common exact grid cells divided by the union across the compared seeds.",
        "near_coverage": "Fraction of anchor cells within the stated rectangular tolerance of at least one cell "
                         "in each of the other compared masks. Neighbor cells need not coincide across masks.",
        "near_candidate_only": "Anchor cells near candidates in every compared mask with validated proximity "
                               "missing from at least one compared mask. Counts are zero at the candidate stage.",
        "plot": "Counts pooled across the three choices of anchor seed, using sample-validated combined maps.",
        "scope": "Spatial agreement of independently found regions. Proximity is a grid diagnostic.",
        "outputs": ["paired_cohort.csv", "overlap_by_product.csv", "region_counts.csv", "overlap_summary.png",
                    "seed*/analysis_metadata.json", "seed*/candidate_regions.csv", "seed*/region_masks.npz",
                    "seed*/product_*_regions.png"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved independent seed region comparison to {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--model-output-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--evaluation-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--score-mode", choices=(*SCORE_MODES, "regions", "cross-seed", "independent-seed", "continuous-seed"), default="auxiliary")
    parser.add_argument("--reference-scores", type=Path, help="Check the cohort against an earlier sample_scores.csv.")
    parser.add_argument("--auxiliary-attribution-dir", type=Path, help="In regions mode, reuse existing auxiliary maps.")
    parser.add_argument("--replication-reference-dir", type=Path, help="Seed41 region analysis output for a multi-seed mode.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.auxiliary_attribution_dir is not None and args.score_mode != "regions":
        parser.error("--auxiliary-attribution-dir requires --score-mode regions")
    multi_seed = args.score_mode in {"cross-seed", "independent-seed", "continuous-seed"}
    if multi_seed != (args.replication_reference_dir is not None):
        parser.error("Provide --replication-reference-dir with either multi-seed mode")
    if multi_seed and (args.seed != REPLICATION_SEEDS[0] or args.reference_scores is not None):
        parser.error("Multi-seed modes use seeds 41, 42, 43 and the reference directory's sample_scores.csv")
    matplotlib.use("Agg")

    prepared_dir = args.prepared_dir.resolve()
    model_root = args.model_output_root.resolve()
    evaluation_root = (args.evaluation_root or args.model_output_root).resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    if multi_seed:
        runners = {
            "cross-seed": run_cross_seed_replication,
            "independent-seed": run_independent_seed_discovery,
            "continuous-seed": run_continuous_seed_comparison,
        }
        runner = runners[args.score_mode]
        runner(args.replication_reference_dir.resolve(), prepared_dir, evaluation_root, model_root, output_dir)
        return

    cfg, device, model, prototypes = load_seed_model(
        args.seed, model_root, prepared_dir
    )
    classes = list(prototypes.class_names)
    if len(classes) < 2:
        raise ValueError("At least two class prototypes are required")

    metadata = pd.read_csv(prepared_dir / "metadata.csv", dtype={"sample_id": str})
    metadata["product_fine"] = metadata["product_fine"].astype(str)
    metadata["batch_name"] = metadata["batch_name"].astype(str)
    prediction_path = evaluation_root / f"seed{args.seed}" / "setting_a_predictions.csv"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing Setting-A predictions: {prediction_path}")
    predictions = pd.read_csv(prediction_path, dtype={"sample_id": str})
    samples = correct_setting_a_rows(predictions, metadata, classes)
    reference_scores = args.reference_scores.resolve() if args.reference_scores else None
    if reference_scores is not None:
        require_matching_cohort(samples, reference_scores, args.seed)

    if args.score_mode == "regions":
        with ExitStack() as resources:
            auxiliary = None
            if args.auxiliary_attribution_dir is not None:
                auxiliary = open_auxiliary_maps(
                    args.auxiliary_attribution_dir.resolve(), samples, args.seed, cfg, resources
                )
            output_dir.mkdir(parents=True, exist_ok=True)
            run_region_analysis(
                samples, args.seed, prepared_dir, model_root / f"seed{args.seed}",
                prediction_path, output_dir, classes, cfg, model, prototypes, device, auxiliary,
            )
        return

    score_column, score_description = SCORE_MODES[args.score_mode]
    output_dir.mkdir(parents=True, exist_ok=True)
    score_records = []
    product_signed_sums = {}
    product_absolute_sums = {}
    product_counts = {}
    map_index_records = []
    map_archive_path = output_dir / "sample_attributions.zip"

    with zipfile.ZipFile(map_archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, row in enumerate(samples.itertuples(index=False)):
            product = str(row.true_class)
            target_idx = classes.index(product)
            sample = load_tensor(prepared_dir, row.tensor_path)
            normalized_map, gradient_l1, distances, score, recomputed_prediction, nearest_other_idx = (
                attribution_for_sample(
                    sample, target_idx, classes, cfg, model, prototypes, device, args.score_mode
                )
            )
            if recomputed_prediction != str(row.pred_class):
                raise RuntimeError(
                    f"Model/checkpoint prediction mismatch for {row.sample_id}: "
                    f"saved={row.pred_class}, recomputed={recomputed_prediction}"
                )

            map_key = f"{index:06d}_{safe_name(row.sample_id)}.npy"
            buffer = io.BytesIO()
            np.save(buffer, normalized_map.astype(np.float16), allow_pickle=False)
            archive.writestr(map_key, buffer.getvalue())
            map_index_records.append({
                "map_key": map_key,
                "sample_id": str(row.sample_id),
                "product": product,
                "batch": str(row.batch_name),
            })

            if product not in product_signed_sums:
                product_signed_sums[product] = np.zeros_like(normalized_map, dtype=np.float64)
                product_absolute_sums[product] = np.zeros_like(normalized_map, dtype=np.float64)
                product_counts[product] = 0
            product_signed_sums[product] += normalized_map
            product_absolute_sums[product] += np.abs(normalized_map)
            product_counts[product] += 1

            score_record = {
                "seed": args.seed,
                "sample_id": str(row.sample_id),
                "product": product,
                "batch": str(row.batch_name),
                score_column: score,
                "target_prototype_distance": float(distances[target_idx]),
                "recomputed_prediction": recomputed_prediction,
                "gradient_l1_absolute_intensity": float(gradient_l1[0]),
                "gradient_l1_relative_composition": float(gradient_l1[1]),
                "all_class_distances_json": json.dumps(
                    {name: float(distances[i]) for i, name in enumerate(classes)},
                    ensure_ascii=False,
                ),
            }
            if nearest_other_idx is not None:
                score_record["nearest_other_class"] = classes[nearest_other_idx]
                score_record["nearest_other_distance"] = float(distances[nearest_other_idx])
            score_records.append(score_record)

    product_maps = {}
    product_mean_signed_maps = {}
    product_mean_absolute_maps = {}
    for index, product in enumerate(sorted(product_counts)):
        count = product_counts[product]
        signed_mean = (product_signed_sums[product] / count).astype(np.float32)
        absolute_mean = (product_absolute_sums[product] / count).astype(np.float32)
        key = f"product_{index:02d}"
        product_maps[f"{key}_signed_mean"] = signed_mean
        product_maps[f"{key}_absolute_mean"] = absolute_mean
        product_mean_signed_maps[product] = signed_mean
        product_mean_absolute_maps[product] = absolute_mean
        map_index_records.append({
            "map_key": "",
            "signed_map_key": f"{key}_signed_mean",
            "absolute_map_key": f"{key}_absolute_mean",
            "sample_id": "",
            "product": product,
            "batch": "ALL",
            "n_samples": count,
        })

    np.savez_compressed(output_dir / "product_attribution_maps.npz", **product_maps)
    pd.DataFrame(score_records).to_csv(output_dir / "sample_scores.csv", index=False)
    pd.DataFrame(map_index_records).to_csv(output_dir / "map_index.csv", index=False)

    all_map_scales = [
        float(np.quantile(np.abs(maps), 0.995))
        for maps in list(product_mean_signed_maps.values())
        + list(product_mean_absolute_maps.values())
    ]
    vmax = max(max(all_map_scales, default=0.0), 1e-12)
    for product in sorted(product_mean_signed_maps):
        plot_product_maps(
            product, product_mean_signed_maps[product],
            product_mean_absolute_maps[product], cfg,
            output_dir / f"product_{safe_name(product)}_attribution.png", vmax,
        )

    (output_dir / "analysis_metadata.json").write_text(json.dumps({
        "purpose": "Gradient sensitivity maps for correctly classified Setting-A spectra.",
        "seed": args.seed,
        "prepared_dir": str(prepared_dir),
        "model_output_dir": str(model_root / f"seed{args.seed}"),
        "evaluation_predictions": str(prediction_path),
        "n_correct_samples": int(len(samples)),
        "n_products": int(samples["true_class"].nunique()),
        "products": sorted(samples["true_class"].unique().tolist()),
        "input_shape_channels_rt_mz": [cfg.in_channels, cfg.rt_bins, cfg.mz_bins],
        "rt_range_min": list(map(float, cfg.rt_range)),
        "mz_range": list(map(float, cfg.mz_range)),
        "channels": list(CHANNEL_NAMES),
        "prediction_distance": "Euclidean distance to all original class prototypes; argmin matches Setting A.",
        "score_mode": args.score_mode,
        "score_column": score_column,
        "score": score_description,
        "reference_scores": str(reference_scores) if reference_scores is not None else None,
        "attribution": "Signed input gradient of the score, normalized independently to unit L1 per sample and channel.",
        "interpretation_limit": "Local model sensitivity only; no input masking, causal claim, or chemical identification.",
        "outputs": [
            "sample_scores.csv", "sample_attributions.zip", "map_index.csv",
            "product_attribution_maps.npz", "product_*_attribution.png",
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved attribution maps and scores to {output_dir}")


if __name__ == "__main__":
    main()
