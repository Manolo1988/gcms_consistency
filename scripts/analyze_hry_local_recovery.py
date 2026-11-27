"""Run local counterfactual patch-replacement tests for HRY spectra."""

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
REPORT_DIR = ROOT / "new_result/reports/chemical_interpretability_main_seeds_20261124"
DEFAULT_PREPARED = ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca"
DEFAULT_MODELS = ROOT / "new_result/experiments/A_original_2loss_noRJD_seeds_20261027_130244/output"
DEFAULT_OUTPUT = ROOT / "new_result/experiments/hry_local_recovery_20261125/output"


def load_tensor(metadata_path, row):
    tensor_path = Path(row.tensor_path)
    if not tensor_path.is_absolute():
        tensor_path = metadata_path.parent / tensor_path
    if not tensor_path.exists():
        parts = Path(row.tensor_path).parts
        if "tensors" in parts:
            tensor_path = metadata_path.parent / "tensors" / Path(*parts[parts.index("tensors") + 1:])
    with np.load(tensor_path) as data:
        return data["tensor"].astype(np.float32)


def region_slices(region, cfg, height_bins=None, width_bins=None):
    rt0, rt1 = map(float, cfg.rt_range)
    mz0, mz1 = map(float, cfg.mz_range)
    rt_bins, mz_bins = int(cfg.rt_bins), int(cfg.mz_bins)
    height_bins = int(height_bins if height_bins is not None else region.get("height_bins", 16))
    width_bins = int(width_bins if width_bins is not None else region.get("width_bins", 5))
    r0 = round((float(region.rt_start_min) - rt0) / (rt1 - rt0) * rt_bins)
    m0 = round((float(region.mz_start) - mz0) / (mz1 - mz0) * mz_bins)
    r0 = min(max(r0, 0), rt_bins - height_bins)
    m0 = min(max(m0, 0), mz_bins - width_bins)
    return slice(r0, r0 + height_bins), slice(m0, m0 + width_bins)
def build_interventions(sample, stable_reference, difficult_reference, candidate_regions, controls, cfg, direction):
    variants = {"baseline": sample.copy()}
    for label, regions in (
        ("candidate_2", [candidate_regions[2]]),
        ("candidate_7", [candidate_regions[7]]),
        ("candidate_2_7", [candidate_regions[2], candidate_regions[7]]),
        ("control_2", [controls[2]]),
        ("control_7", [controls[7]]),
        ("control_2_7", [controls[2], controls[7]]),
    ):
        updated = sample.copy()
        reference = stable_reference if direction == "restore_difficult" else difficult_reference
        for region in regions:
            rt_slice, mz_slice = region_slices(region, cfg, candidate_regions[2].height_bins, candidate_regions[2].width_bins)
            updated[:, rt_slice, mz_slice] = reference[:, rt_slice, mz_slice]
        variants[label] = updated
    return variants


def make_reference(rows, tensors):
    return np.median(np.stack([tensors[str(row.sample_id)] for row in rows]), axis=0).astype(np.float32)


def run_seed(seed, samples, stable_reference, difficult_reference, candidates, controls, prepared_dir, model_run_dir, output_dir):
    cfg = Config()
    cfg.output_dir = str(model_run_dir)
    if not restore_saved_config(cfg):
        raise FileNotFoundError(f"Missing saved model config: {model_run_dir}")
    apply_prepared_input_config(cfg)
    device = get_device()
    train_meta_path = model_run_dir / "final_model" / "train_meta.json"
    train_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))
    model = GCMSConsistencyNet(int(train_meta["num_batches"]), cfg, num_products=int(train_meta["num_products"])).to(device)
    model.load_state_dict(torch.load(model_run_dir / "final_model" / "model.pt", map_location=device, weights_only=True))
    model.eval()
    prototypes = PrototypeStore()
    prototypes.load(model_run_dir / "final_model" / "prototypes")
    classes = list(prototypes.class_names)
    if "HRY" not in classes or "H99" not in classes:
        raise ValueError(f"HRY/H99 prototypes missing for seed {seed}: {classes}")
    hry_idx, h99_idx = classes.index("HRY"), classes.index("H99")

    records = []
    for row in samples.itertuples(index=False):
        sample = load_tensor(prepared_dir / "metadata.csv", row)
        if row.batch == "20260313":
            variants = build_interventions(sample, stable_reference, difficult_reference, candidates, controls, cfg, "restore_difficult")
            role = "difficult"
        else:
            variants = build_interventions(sample, stable_reference, difficult_reference, candidates, controls, cfg, "reverse_stable")
            role = "stable"
        names = list(variants)
        batch = torch.from_numpy(np.stack([variants[name] for name in names])).to(device)
        with torch.no_grad():
            z = model.encode(batch)
            distances = prototypes.predict(z, use_spherical=False)["all_dists"].cpu().numpy()
        for name, distance in zip(names, distances):
            d_hry, d_h99 = float(distance[hry_idx]), float(distance[h99_idx])
            predicted = classes[int(np.argmin(distance))]
            records.append({
                "seed": seed,
                "sample_id": str(row.sample_id),
                "batch": str(row.batch),
                "role": str(row.role),
                "direction": role,
                "intervention": name,
                "d_HRY": d_hry,
                "d_H99": d_h99,
                "margin_dHRY_minus_dH99": d_hry - d_h99,
                "predicted_product": predicted,
                "correct_HRY": int(predicted == "HRY"),
            })
    frame = pd.DataFrame(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / f"seed{seed}_predictions.csv", index=False)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--model-output-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    metadata = pd.read_csv(args.prepared_dir / "metadata.csv")
    split = pd.read_csv(REPORT_DIR / "expanded_scan_sample_split.csv")
    split["batch"] = split["batch"].astype(str)
    split["product"] = split["product"].astype(str)
    split["role"] = split["role"].astype(str)
    samples = split[(split["product"] == "HRY") & split["batch"].isin(["20260313", "20240308"])].merge(
        metadata[["sample_id", "tensor_path", "product_fine", "batch_name"]], on="sample_id", validate="one_to_one"
    )
    samples = samples[(samples["product_fine"] == "HRY") & samples["role"].eq("validation")].copy()
    tensors = {str(row.sample_id): load_tensor(args.prepared_dir / "metadata.csv", row) for row in samples.itertuples(index=False)}

    # References use discovery spectra only; validation spectra are never used to form replacement patches.
    reference_rows = split[(split["product"] == "HRY") & split["role"].eq("discovery")]
    reference_rows = reference_rows.merge(metadata[["sample_id", "tensor_path", "product_fine"]], on="sample_id", validate="one_to_one")
    reference_rows = reference_rows[reference_rows["product_fine"] == "HRY"]
    reference_tensors = {str(row.sample_id): load_tensor(args.prepared_dir / "metadata.csv", row) for row in reference_rows.itertuples(index=False)}
    stable_reference = make_reference(reference_rows[reference_rows["batch"] == "20240308"].itertuples(index=False), reference_tensors)
    difficult_reference = make_reference(reference_rows[reference_rows["batch"] == "20260313"].itertuples(index=False), reference_tensors)

    candidate_df = pd.read_csv(REPORT_DIR / "expanded_candidate_regions.csv").set_index("region_id")
    control_df = pd.read_csv(REPORT_DIR / "expanded_matched_control_regions.csv").set_index("candidate_rank")
    candidates = {key: candidate_df.loc[key] for key in (2, 7)}
    controls = {key: control_df.loc[key] for key in (2, 7)}

    results = []
    for seed in (41, 42, 43):
        result = run_seed(seed, samples, stable_reference, difficult_reference, candidates, controls, args.prepared_dir,
                          args.model_output_root / f"seed{seed}", args.output_dir)
        results.append(result)
    all_results = pd.concat(results, ignore_index=True)
    summary = all_results.groupby(["seed", "direction", "intervention"], as_index=False).agg(
        n_samples=("sample_id", "nunique"),
        mean_margin=("margin_dHRY_minus_dH99", "mean"),
        median_margin=("margin_dHRY_minus_dH99", "median"),
        n_predicted_HRY=("correct_HRY", "sum"),
    )
    summary.to_csv(args.output_dir / "intervention_summary.csv", index=False)
    all_results.to_csv(args.output_dir / "all_predictions.csv", index=False)
    (args.output_dir / "analysis_metadata.json").write_text(json.dumps({
        "purpose": "counterfactual local patch replacement; not chemical identification or proof of causality",
        "discovery_reference_batches": ["20240308", "20260313"],
        "validation_batches": ["20240308", "20260313"],
        "candidate_region_ids": [2, 7],
        "matched_control_candidate_ranks": [2, 7],
        "seeds": [41, 42, 43],
        "n_validation_samples": int(samples.shape[0]),
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
