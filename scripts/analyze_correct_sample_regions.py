"""Explain correctly classified spectra with target-vs-rest RT×m/z occlusion.

Regions are discovered from training-split spectra without selecting a single
competitor. Interventions are evaluated on correctly classified Setting-A test
spectra using all class prototype distances and predicted-label transitions.
This is a model-sensitivity analysis, not chemical identification or proof of
causality.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import Config, apply_prepared_input_config, get_device, restore_saved_config
from models import GCMSConsistencyNet
from register import PrototypeStore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREPARED = ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca"
DEFAULT_MODELS = ROOT / "new_result/experiments/A_original_2loss_noRJD_seeds_20261027_130244/output"
DEFAULT_OUTPUT = ROOT / "new_result/experiments/correct_sample_regions_one_vs_rest_20261128/output"
REGION_HEIGHT = 16
REGION_WIDTH = 5
N_CANDIDATES = 8
MIN_DISCOVERY_PER_BATCH = 3


def load_tensor(metadata_dir, tensor_path):
    path = Path(tensor_path)
    if not path.is_absolute():
        path = metadata_dir / path
    if not path.exists():
        parts = Path(tensor_path).parts
        if "tensors" in parts:
            path = metadata_dir / "tensors" / Path(*parts[parts.index("tensors") + 1 :])
    with np.load(path) as data:
        return data["tensor"].astype(np.float32)


def region_coordinates(rt_start_bin, mz_start_bin, cfg):
    rt0, rt1 = map(float, cfg.rt_range)
    mz0, mz1 = map(float, cfg.mz_range)
    rt_step = (rt1 - rt0) / (cfg.rt_bins - 1)
    mz_step = (mz1 - mz0) / (cfg.mz_bins - 1)
    return {
        "rt_start_bin": int(rt_start_bin),
        "mz_start_bin": int(mz_start_bin),
        "height_bins": REGION_HEIGHT,
        "width_bins": REGION_WIDTH,
        "rt_start_min": rt0 + rt_start_bin * rt_step,
        "rt_end_min": rt0 + (rt_start_bin + REGION_HEIGHT - 1) * rt_step,
        "mz_start": mz0 + mz_start_bin * mz_step,
        "mz_end": mz0 + (mz_start_bin + REGION_WIDTH - 1) * mz_step,
    }


def target_vs_rest_difference_map(metadata_dir, discovery, target, cfg):
    """Compare each target batch median to the equal-product-weighted rest median."""
    products = sorted(discovery["product_fine"].unique())
    rest_products = [product for product in products if product != target]
    per_batch, per_batch_signal, batch_counts = [], [], {}
    for batch in sorted(discovery["batch_name"].unique()):
        target_rows = discovery[(discovery.product_fine == target) & (discovery.batch_name == batch)]
        if len(target_rows) < MIN_DISCOVERY_PER_BATCH:
            continue
        other_medians, counts = [], {}
        for product in rest_products:
            rows = discovery[(discovery.product_fine == product) & (discovery.batch_name == batch)]
            if len(rows) < MIN_DISCOVERY_PER_BATCH:
                continue
            other_medians.append(np.median(
                np.stack([load_tensor(metadata_dir, path)[0] for path in rows.tensor_path]), axis=0))
            counts[product] = int(len(rows))
        if not other_medians:
            continue
        target_median = np.median(
            np.stack([load_tensor(metadata_dir, path)[0] for path in target_rows.tensor_path]), axis=0)
        # Median across product medians gives each available non-target product equal weight.
        rest_median = np.median(np.stack(other_medians), axis=0)
        per_batch.append(np.abs(target_median - rest_median))
        per_batch_signal.append((np.maximum(target_median, 0) + np.maximum(rest_median, 0)) / 2)
        batch_counts[str(batch)] = {
            target: int(len(target_rows)), "rest_products_included": counts,
            "n_rest_products": len(counts),
        }
    if not per_batch:
        raise ValueError(f"No batch has enough {target} and non-target discovery spectra")
    return (np.median(np.stack(per_batch), axis=0),
            np.median(np.stack(per_batch_signal), axis=0), batch_counts)


def select_regions(diff_map, signal_map, cfg):
    h, w = REGION_HEIGHT, REGION_WIDTH
    scores = []
    for r0 in range(0, diff_map.shape[-2] - h + 1, 8):
        for m0 in range(0, diff_map.shape[-1] - w + 1, 2):
            scores.append((float(diff_map[r0:r0 + h, m0:m0 + w].sum()),
                           float(signal_map[r0:r0 + h, m0:m0 + w].sum()), r0, m0))
    scores.sort(reverse=True)
    candidates, chosen = [], []
    for score, signal, r0, m0 in scores:
        if all(r0 + h <= rr or rr + h <= r0 or m0 + w <= mm or mm + w <= m0
               for rr, mm in chosen):
            candidates.append({"difference_score": score, "signal_score": signal,
                               **region_coordinates(r0, m0, cfg), "region_id": len(candidates) + 1})
            chosen.append((r0, m0))
            if len(candidates) >= N_CANDIDATES:
                break

    # Keep controls nonzero, lower-difference, signal-matched, and disjoint.
    controls, control_chosen, unmatched = [], list(chosen), []
    low_difference = scores[len(scores) // 2:]
    for candidate in candidates:
        candidate_signal = candidate["signal_score"]
        available = [entry for entry in low_difference
                     if entry[1] > 1e-6 and candidate_signal > 0
                     and 0.5 <= entry[1] / candidate_signal <= 2.0
                     and all(entry[2] + h <= rr or rr + h <= entry[2]
                             or entry[3] + w <= mm or mm + w <= entry[3]
                             for rr, mm in control_chosen)]
        if not available:
            unmatched.append(candidate["region_id"])
            continue
        score, signal, r0, m0 = min(
            available, key=lambda entry: (abs(np.log(entry[1] / candidate_signal)),
                                          abs(entry[2] - candidate["rt_start_bin"])))
        controls.append({"difference_score": score, "signal_score": signal,
                         "signal_ratio_to_candidate": signal / candidate_signal,
                         **region_coordinates(r0, m0, cfg), "control_id": candidate["region_id"]})
        control_chosen.append((r0, m0))
    return candidates, controls, unmatched


def replace_with_local_background(sample, region):
    r0, m0 = region["rt_start_bin"], region["mz_start_bin"]
    r1, m1 = r0 + REGION_HEIGHT, m0 + REGION_WIDTH
    left = sample[:, max(0, r0 - REGION_HEIGHT):r0, m0:m1]
    right = sample[:, r1:min(sample.shape[1], r1 + REGION_HEIGHT), m0:m1]
    neighbors = np.concatenate([left, right], axis=1)
    if neighbors.shape[1] == 0:
        raise ValueError(f"No RT background scans next to region {region}")
    updated = sample.copy()
    updated[:, r0:r1, m0:m1] = np.median(neighbors, axis=1, keepdims=True)
    return updated


def load_seed_model(seed, model_root):
    run_dir = model_root / f"seed{seed}"
    cfg = Config()
    cfg.output_dir = str(run_dir)
    if not restore_saved_config(cfg):
        raise FileNotFoundError(f"Missing saved model config: {run_dir}")
    apply_prepared_input_config(cfg)
    device = get_device()
    final_dir = run_dir / "final_model"
    train_meta = json.loads((final_dir / "train_meta.json").read_text(encoding="utf-8"))
    model = GCMSConsistencyNet(int(train_meta["num_batches"]), cfg,
                               num_products=int(train_meta["num_products"])).to(device)
    model.load_state_dict(torch.load(final_dir / "model.pt", map_location=device, weights_only=True))
    model.eval()
    prototypes = PrototypeStore()
    prototypes.load(final_dir / "prototypes")
    return cfg, device, model, prototypes


def evaluate_target(seed, target, candidates, controls, predictions, metadata,
                    metadata_dir, model, prototypes, device):
    classes = list(prototypes.class_names)
    if target not in classes:
        raise ValueError(f"Model seed{seed} has no prototype for {target}")
    target_idx = classes.index(target)
    pred = predictions.merge(metadata[["sample_id", "tensor_path", "product_fine"]],
                             on="sample_id", validate="one_to_one")
    pred["true_class"] = pred["true_class"].astype(str)
    pred["pred_class"] = pred["pred_class"].astype(str)
    rows = pred[(pred.true_class == target) & (pred.pred_class == target)
                & (pred.product_fine == target) & (pred["correct"] == 1)].copy()
    records = []
    for row in rows.itertuples(index=False):
        sample = load_tensor(metadata_dir, row.tensor_path)
        variants = [("baseline", None)]
        variants.extend(("candidate", region) for region in candidates)
        variants.extend(("matched_control", region) for region in controls)
        for start in range(0, len(variants), 4):
            chunk = variants[start:start + 4]
            stack = [sample if region is None else replace_with_local_background(sample, region)
                     for _, region in chunk]
            with torch.no_grad():
                z = model.encode(torch.from_numpy(np.stack(stack)).to(device))
                distances = prototypes.predict(z, use_spherical=False)["all_dists"].cpu().numpy()
            for (kind, region), dists in zip(chunk, distances):
                predicted = classes[int(np.argmin(dists))]
                other_indices = [idx for idx in range(len(classes)) if idx != target_idx]
                nearest_idx = min(other_indices, key=lambda idx: dists[idx])
                records.append({
                    "seed": seed, "target": target, "sample_id": str(row.sample_id),
                    "batch": str(row.batch_name), "intervention": kind,
                    "region_id": 0 if region is None else region.get("region_id", region.get("control_id")),
                    "d_target": float(dists[target_idx]),
                    "nearest_other_class": classes[nearest_idx],
                    "d_nearest_other": float(dists[nearest_idx]),
                    "margin_target_minus_nearest_other": float(dists[target_idx] - dists[nearest_idx]),
                    "predicted_product": predicted,
                    "all_class_distances_json": json.dumps(
                        {name: float(distance) for name, distance in zip(classes, dists)},
                        ensure_ascii=False),
                })
    return records, int(len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--model-output-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--evaluation-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--targets", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    args = parser.parse_args()

    metadata_dir = args.prepared_dir
    metadata = pd.read_csv(metadata_dir / "metadata.csv")
    metadata["sample_id"] = metadata["sample_id"].astype(str)
    metadata["product_fine"] = metadata["product_fine"].astype(str)
    metadata["batch_name"] = metadata["batch_name"].astype(str)
    metadata = metadata[metadata["tensor_ready"].astype(str).str.lower().isin(["true", "1"])]
    discovery = metadata[metadata["split_role"].eq("train")].copy()
    cfg = Config()
    apply_prepared_input_config(cfg)

    seed_models = {seed: load_seed_model(seed, args.model_output_root) for seed in args.seeds}
    first_classes = list(next(iter(seed_models.values()))[3].class_names)
    targets = args.targets or sorted(set(discovery["product_fine"]) & set(first_classes))
    region_records, control_records, response_records = [], [], []
    target_metadata = {}
    predictions_by_seed = {
        seed: pd.read_csv(args.evaluation_root / f"seed{seed}" / "setting_a_predictions.csv",
                          dtype={"sample_id": str})
        for seed in args.seeds
    }

    for target in targets:
        diff_map, signal_map, batch_counts = target_vs_rest_difference_map(
            metadata_dir, discovery, target, cfg)
        candidates, controls, unmatched = select_regions(diff_map, signal_map, cfg)
        target_metadata[target] = {
            "discovery_batches": batch_counts,
            "candidate_regions": candidates,
            "matched_control_regions": controls,
            "candidate_ids_without_valid_control": unmatched,
        }
        region_records.extend({"target": target, **region} for region in candidates)
        control_records.extend({"target": target, **region} for region in controls)
        for seed, (_, device, model, prototypes) in seed_models.items():
            records, n_correct = evaluate_target(
                seed, target, candidates, controls, predictions_by_seed[seed], metadata,
                metadata_dir, model, prototypes, device)
            response_records.extend(records)
            target_metadata[target].setdefault("correct_test_counts_by_seed", {})[str(seed)] = n_correct

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(region_records).to_csv(output / "candidate_regions.csv", index=False)
    pd.DataFrame(control_records).to_csv(output / "matched_control_regions.csv", index=False)
    responses = pd.DataFrame(response_records)
    responses.to_csv(output / "correct_sample_responses.csv", index=False)
    if not responses.empty:
        baseline = responses[responses.intervention == "baseline"][
            ["seed", "target", "sample_id", "margin_target_minus_nearest_other",
             "nearest_other_class", "predicted_product"]].rename(columns={
                "margin_target_minus_nearest_other": "baseline_margin",
                "nearest_other_class": "baseline_nearest_other_class",
                "predicted_product": "baseline_prediction",
            })
        paired = responses.merge(baseline, on=["seed", "target", "sample_id"],
                                 validate="many_to_one")
        paired["delta_margin"] = (paired.margin_target_minus_nearest_other
                                  - paired.baseline_margin)
        paired["prediction_changed"] = paired.predicted_product != paired.baseline_prediction
        summary = paired.groupby(
            ["seed", "target", "batch", "intervention", "region_id"], as_index=False
        ).agg(n_samples=("sample_id", "nunique"),
              mean_baseline_margin=("baseline_margin", "mean"),
              mean_delta_margin=("delta_margin", "mean"),
              median_delta_margin=("delta_margin", "median"),
              n_prediction_changed=("prediction_changed", "sum"),
              n_no_longer_target=("predicted_product", lambda values: int((values != paired.loc[values.index, "target"]).sum())))
        summary.to_csv(output / "response_summary.csv", index=False)
        transitions = paired[paired.intervention != "baseline"].groupby(
            ["seed", "target", "batch", "intervention", "region_id",
             "baseline_prediction", "predicted_product"], as_index=False
        ).agg(n_samples=("sample_id", "nunique"))
        transitions.to_csv(output / "prediction_transitions.csv", index=False)

    (output / "analysis_metadata.json").write_text(json.dumps({
        "purpose": "Correctly classified Setting-A test spectra; target-vs-rest region discovery from training spectra.",
        "interpretation_limit": "Full-class transitions show model sensitivity, not chemical identity or causality.",
        "targets": targets,
        "seeds": args.seeds,
        "region_shape_bins": [REGION_HEIGHT, REGION_WIDTH],
        "minimum_discovery_samples_per_product_batch": MIN_DISCOVERY_PER_BATCH,
        "candidate_selection": "Per batch, target median versus median of available non-target product medians; non-target products are equally weighted.",
        "control_selection": "Same area and lower-difference half; nonzero signal within 0.5x-2x candidate signal; unmatched candidates are listed.",
        "intervention": "Replace both standardized channels with the median of neighboring RT scans at the same m/z.",
        "scoring": "Record all class prototype distances, target-to-current-nearest-other margin, predicted class, and label transitions.",
        "targets_detail": target_metadata,
    }, indent=2), encoding="utf-8")
    print(f"Saved analysis outputs to {output}")


if __name__ == "__main__":
    main()
