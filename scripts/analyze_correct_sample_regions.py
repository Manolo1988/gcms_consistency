"""Explain correctly classified spectra with pairwise RT×m/z background replacement.

Candidate regions are discovered from training-split spectra, within shared
batches. Interventions are evaluated only on Setting-A test predictions that
are correct for the target product. This is a model-sensitivity analysis, not
chemical identification or proof of causality.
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
DEFAULT_OUTPUT = ROOT / "new_result/experiments/correct_sample_regions_mult_product_20261127/output"
DEFAULT_PAIRS = ("HRY:H99", "HRY:H88", "H99:H88", "H88:H99", "YJD:HYZ", "HYZ:YJD")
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


def parse_pairs(values):
    pairs = []
    for value in values:
        parts = value.split(":")
        if len(parts) != 2 or not all(parts):
            raise argparse.ArgumentTypeError(f"Invalid product pair {value!r}; use TARGET:COMPETITOR")
        pairs.append(tuple(parts))
    return pairs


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


def patch_difference_map(metadata_dir, discovery, target, competitor, cfg):
    """Compare channel 0 on the model's physical RT×m/z grid within shared batches."""
    shared_batches = sorted(set(discovery.loc[discovery.product_fine == target, "batch_name"]) &
                            set(discovery.loc[discovery.product_fine == competitor, "batch_name"]))
    per_batch = []
    per_batch_signal = []
    batch_counts = {}
    for batch in shared_batches:
        a_rows = discovery[(discovery.product_fine == target) & (discovery.batch_name == batch)]
        b_rows = discovery[(discovery.product_fine == competitor) & (discovery.batch_name == batch)]
        if min(len(a_rows), len(b_rows)) < MIN_DISCOVERY_PER_BATCH:
            continue
        a = np.median(np.stack([load_tensor(metadata_dir, p)[0] for p in a_rows.tensor_path]), axis=0)
        b = np.median(np.stack([load_tensor(metadata_dir, p)[0] for p in b_rows.tensor_path]), axis=0)
        per_batch.append(np.abs(a - b))
        per_batch_signal.append((np.maximum(a, 0) + np.maximum(b, 0)) / 2)
        batch_counts[str(batch)] = {target: int(len(a_rows)), competitor: int(len(b_rows))}
    if not per_batch:
        raise ValueError(f"No shared batch has at least {MIN_DISCOVERY_PER_BATCH} discovery spectra for {target}/{competitor}")
    # The per-pixel median across batches prevents one unusually large batch from dominating.
    return (np.median(np.stack(per_batch), axis=0),
            np.median(np.stack(per_batch_signal), axis=0), batch_counts)


def select_regions(diff_map, signal_map, cfg):
    # Integrate each small RT×m/z window; stride reduces redundant candidate scans.
    h, w = REGION_HEIGHT, REGION_WIDTH
    scores = []
    for r0 in range(0, diff_map.shape[-2] - h + 1, 8):
        for m0 in range(0, diff_map.shape[-1] - w + 1, 2):
            score = float(diff_map[r0 : r0 + h, m0 : m0 + w].sum())
            signal = float(signal_map[r0 : r0 + h, m0 : m0 + w].sum())
            scores.append((score, signal, r0, m0))
    scores.sort(reverse=True)
    candidates, chosen = [], []
    for score, signal, r0, m0 in scores:
        if all(r0 + h <= rr or rr + h <= r0 or m0 + w <= mm or mm + w <= m0 for rr, mm in chosen):
            item = {"difference_score": score, "signal_score": signal,
                    **region_coordinates(r0, m0, cfg)}
            item["region_id"] = len(candidates) + 1
            candidates.append(item)
            chosen.append((r0, m0))
            if len(candidates) >= N_CANDIDATES:
                break
    # Each control has the same area and a similar positive signal strength.
    # Restrict it to the lower-difference half; record scores so match quality is visible.
    controls, control_chosen = [], list(chosen)
    low_difference = scores[len(scores) // 2 :]
    for candidate in candidates:
        available = [entry for entry in low_difference
                     if all(entry[2] + h <= rr or rr + h <= entry[2] or
                            entry[3] + w <= mm or mm + w <= entry[3]
                            for rr, mm in control_chosen)]
        if not available:
            raise ValueError("No disjoint matched-control window is available")
        score, signal, r0, m0 = min(
            available, key=lambda entry: (abs(entry[1] - candidate["signal_score"]),
                                          abs(entry[2] - candidate["rt_start_bin"])))
        item = {"difference_score": score, "signal_score": signal,
                **region_coordinates(r0, m0, cfg), "control_id": candidate["region_id"]}
        controls.append(item)
        control_chosen.append((r0, m0))
    return candidates, controls


def replace_with_local_background(sample, region):
    """Replace a patch using nearby RT scans at the same m/z for both channels."""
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


def evaluate_pair(seed, pair, candidates, controls, predictions, metadata, metadata_dir,
                  model, prototypes, cfg, device):
    target, competitor = pair
    classes = list(prototypes.class_names)
    if target not in classes or competitor not in classes:
        raise ValueError(f"Model seed{seed} has no prototypes for {target}/{competitor}")
    target_idx, competitor_idx = classes.index(target), classes.index(competitor)
    pred = predictions.merge(metadata[["sample_id", "tensor_path", "product_fine"]],
                             on="sample_id", validate="one_to_one")
    pred["true_class"] = pred["true_class"].astype(str)
    pred["pred_class"] = pred["pred_class"].astype(str)
    rows = pred[(pred.true_class == target) & (pred.pred_class == target) &
                (pred.product_fine == target) & (pred["correct"] == 1)].copy()
    rows["pair_target"] = target
    rows["competitor"] = competitor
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
                prediction = classes[int(np.argmin(dists))]
                records.append({
                    "seed": seed, "target": target, "competitor": competitor,
                    "sample_id": str(row.sample_id), "batch": str(row.batch_name),
                    "intervention": kind,
                    "region_id": 0 if region is None else region.get("region_id", region.get("control_id")),
                    "d_target": float(dists[target_idx]), "d_competitor": float(dists[competitor_idx]),
                    "margin_target_minus_competitor": float(dists[target_idx] - dists[competitor_idx]),
                    "predicted_product": prediction,
                })
    return records, int(len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--model-output-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--evaluation-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pairs", nargs="+", default=list(DEFAULT_PAIRS), metavar="TARGET:COMPETITOR")
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    args = parser.parse_args()
    pairs = parse_pairs(args.pairs)
    metadata_dir = args.prepared_dir
    metadata = pd.read_csv(metadata_dir / "metadata.csv")
    metadata["sample_id"] = metadata["sample_id"].astype(str)
    metadata["product_fine"] = metadata["product_fine"].astype(str)
    metadata["batch_name"] = metadata["batch_name"].astype(str)
    metadata = metadata[metadata["tensor_ready"].astype(str).str.lower().isin(["true", "1"])]
    discovery = metadata[metadata["split_role"].eq("train")].copy()

    # Candidate screening is based only on training-split spectra; model responses use Setting-A test predictions.
    cfg = Config()
    apply_prepared_input_config(cfg)
    region_records, control_records, response_records = [], [], []
    pair_metadata = {}
    seed_models = {seed: load_seed_model(seed, args.model_output_root) for seed in args.seeds}
    for target, competitor in pairs:
        pair_key = f"{target}_vs_{competitor}"
        diff_map, signal_map, batch_counts = patch_difference_map(metadata_dir, discovery, target, competitor, cfg)
        candidates, controls = select_regions(diff_map, signal_map, cfg)
        pair_metadata[pair_key] = {"shared_discovery_batches": batch_counts,
                                   "candidate_regions": candidates, "matched_control_regions": controls}
        for row in candidates:
            region_records.append({"pair": pair_key, **row})
        for row in controls:
            control_records.append({"pair": pair_key, **row})
        for seed, (seed_cfg, device, model, prototypes) in seed_models.items():
            prediction_path = args.evaluation_root / f"seed{seed}" / "setting_a_predictions.csv"
            predictions = pd.read_csv(prediction_path, dtype={"sample_id": str})
            records, n_correct = evaluate_pair(seed, (target, competitor), candidates, controls,
                                               predictions, metadata, metadata_dir, model,
                                               prototypes, seed_cfg, device)
            response_records.extend(records)
            pair_metadata[pair_key].setdefault("correct_test_counts_by_seed", {})[str(seed)] = n_correct

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(region_records).to_csv(output / "candidate_regions.csv", index=False)
    pd.DataFrame(control_records).to_csv(output / "matched_control_regions.csv", index=False)
    responses = pd.DataFrame(response_records)
    responses.to_csv(output / "correct_sample_responses.csv", index=False)
    if not responses.empty:
        baseline = responses[responses.intervention == "baseline"][["seed", "target", "competitor", "sample_id", "margin_target_minus_competitor", "predicted_product"]]
        baseline = baseline.rename(columns={"margin_target_minus_competitor": "baseline_margin", "predicted_product": "baseline_prediction"})
        paired = responses.merge(baseline, on=["seed", "target", "competitor", "sample_id"], validate="many_to_one")
        paired["delta_margin"] = paired.margin_target_minus_competitor - paired.baseline_margin
        paired["prediction_changed"] = paired.predicted_product != paired.baseline_prediction
        summary = paired.groupby(["seed", "target", "competitor", "batch", "intervention", "region_id"],
                                 as_index=False).agg(n_samples=("sample_id", "nunique"),
                                                     mean_baseline_margin=("baseline_margin", "mean"),
                                                     mean_delta_margin=("delta_margin", "mean"),
                                                     median_delta_margin=("delta_margin", "median"),
                                                     n_prediction_changed=("prediction_changed", "sum"))
        summary.to_csv(output / "response_summary.csv", index=False)
    (output / "analysis_metadata.json").write_text(json.dumps({
        "purpose": "Correctly classified Setting-A test spectra; region discovery from training-split spectra.",
        "interpretation_limit": "Patch occlusion measures model sensitivity, not compound identity or causality.",
        "products_and_pairs": [list(pair) for pair in pairs], "seeds": args.seeds,
        "region_shape_bins": [REGION_HEIGHT, REGION_WIDTH],
        "minimum_discovery_samples_per_product_batch": MIN_DISCOVERY_PER_BATCH,
        "candidate_selection": "Top non-overlapping channel-0 differences in the preprocessed physical RT/mz grid within shared batches.",
        "control_selection": "Same area, lower-difference half, closest positive signal score; scores retained for auditing.",
        "intervention": "Replace both standardized channels with the median of neighboring RT scans at the same m/z.",
        "pairs": pair_metadata,
    }, indent=2), encoding="utf-8")
    print(f"Saved analysis outputs to {output}")


if __name__ == "__main__":
    main()


