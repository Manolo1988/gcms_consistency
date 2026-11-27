"""Compare HRY holdout spectra with every saved Setting A prototype."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from config import Config, apply_prepared_input_config, get_device, restore_saved_config
from dataset import GCMSDataset
from models import GCMSConsistencyNet
from register import PrototypeStore


SEEDS = (41, 42, 43)
BATCH_COUNTS = {"20260313": 17, "20240308": 29}


def load_inputs(run_dir, prepared_dir):
    cfg = Config()
    cfg.output_dir = str(run_dir)
    if not restore_saved_config(cfg):
        raise FileNotFoundError(f"Missing saved model config: {run_dir}")
    cfg.prepared_dir = str(prepared_dir)
    prepared = apply_prepared_input_config(cfg)
    model_dir = run_dir / "final_model"
    meta = json.loads((model_dir / "train_meta.json").read_text(encoding="utf-8"))
    split = json.loads((model_dir / "split.json").read_text(encoding="utf-8"))
    if not prepared or prepared["input_representation"] != "dual_channel_no_pca":
        raise ValueError("Use the frozen dual_channel_no_pca inputs for the main model")
    fingerprint = prepared["source_manifest_fingerprint"]
    if (
        meta.get("input_representation") != prepared["input_representation"]
        or meta.get("source_manifest_fingerprint") != fingerprint
        or split.get("manifest_fingerprint") != fingerprint
        or tuple(meta.get("input_tensor_shape", ())) != (cfg.in_channels, cfg.rt_bins, cfg.mz_bins)
        or (model_dir / "input_rt_pca.pkl").exists()
    ):
        raise ValueError(f"Prepared inputs do not match the saved model: {run_dir}")

    product_col = "product_fine" if cfg.product_granularity == "fine" else "product_coarse"
    dataset = GCMSDataset(prepared_dir / "metadata.csv", product_col=product_col,
                          indices=split["test_batch_idx"], augmentation=None)
    batch_names = dataset.df["batch_name"].astype(str)
    selected = dataset.df.loc[
        dataset.df[product_col].eq("HRY") & batch_names.isin(BATCH_COUNTS), "sample_id"
    ]
    batch_by_sample = dict(zip(selected, batch_names.loc[selected.index]))
    counts = batch_names.loc[selected.index].value_counts().to_dict()
    if counts != BATCH_COUNTS or len(batch_by_sample) != len(selected):
        raise ValueError(f"Expected unique Setting A HRY samples {BATCH_COUNTS}; got {counts}")
    return cfg, model_dir, meta, Subset(dataset, selected.index.tolist()), batch_by_sample


@torch.inference_mode()
def evaluate_seed(seed, run_dir, prepared_dir, device):
    cfg, model_dir, meta, samples, batch_by_sample = load_inputs(run_dir, prepared_dir)
    cfg.feature_dim = int(meta.get("feature_dim", cfg.feature_dim))
    cfg.proj_dim = int(meta.get("proj_dim", cfg.proj_dim))
    model = GCMSConsistencyNet(meta["num_batches"], cfg, num_products=meta.get("num_products")).to(device)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    store = PrototypeStore()
    store.load(model_dir / "prototypes")
    classes = list(store.class_names)
    if len(set(classes)) != len(classes) or not {"HRY", "H99"}.issubset(classes):
        raise ValueError(f"Invalid saved prototype classes for seed {seed}: {classes}")
    radii = [store.radii.get(name, float("nan")) for name in classes]
    if not all(math.isfinite(radius) and radius > 0 for radius in radii):
        raise ValueError(f"Missing or invalid saved radii for seed {seed}")

    distance_rows, sample_rows = [], []
    loader = DataLoader(samples, batch_size=cfg.batch_size, shuffle=False)
    for batch in loader:
        result = store.predict(model.encode(batch["input"].to(device)), use_spherical=False)
        distances = result["all_dists"].cpu()
        if not torch.isfinite(distances).all():
            raise ValueError(f"Non-finite prototype distances for seed {seed}")
        for sample_id, predicted, values in zip(batch["sample_id"], result["pred_class"], distances.tolist()):
            sample_key = {"seed": seed, "batch": batch_by_sample[sample_id],
                          "sample_id": sample_id, "pred_class": predicted}
            ratios = {name: distance / radius for name, distance, radius in zip(classes, values, radii)}
            min_ratio = min(ratios.values())
            for name, distance, radius in zip(classes, values, radii):
                distance_rows.append({
                    **sample_key,
                    "prototype_class": name,
                    "distance": distance,
                    "training_radius": radius,
                    "distance_over_radius": ratios[name],
                    "inside_training_radius": ratios[name] <= 1.0,
                })
            sample_rows.append({
                **sample_key,
                "correct_hry": predicted == "HRY",
                "hry_distance_over_radius": ratios["HRY"],
                "h99_distance_over_radius": ratios["H99"],
                "pred_distance_over_radius": ratios[predicted],
                "min_distance_over_radius": min_ratio,
                "outside_all_training_radii": min_ratio > 1.0,
            })
    return distance_rows, sample_rows, batch_by_sample, set(classes)


def summarize(samples):
    rows = []
    for (seed, batch), group in samples.groupby(["seed", "batch"], sort=False):
        correct_hry = group["correct_hry"]
        predicted_h99 = group["pred_class"].eq("H99")
        inside_hry = group["hry_distance_over_radius"].le(1.0)
        inside_h99 = group["h99_distance_over_radius"].le(1.0)
        outside_all = group["outside_all_training_radii"]
        rows.append({
            "seed": seed,
            "batch": batch,
            "n_samples": len(group),
            "n_correct_hry": int(correct_hry.sum()),
            "n_inside_hry_radius": int(inside_hry.sum()),
            "n_correct_hry_outside_hry_radius": int((correct_hry & ~inside_hry).sum()),
            "n_outside_all_training_radii": int(outside_all.sum()),
            "n_inside_h99_radius": int(inside_h99.sum()),
            "n_predicted_h99": int(predicted_h99.sum()),
            "n_predicted_h99_inside_h99_radius": int((predicted_h99 & inside_h99).sum()),
            "n_predicted_h99_outside_all_training_radii": int((predicted_h99 & outside_all).sum()),
            "median_min_distance_over_radius": group["min_distance_over_radius"].median(),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--model-output-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Choose a new output directory: {args.output_dir}")

    device = get_device()
    distance_rows, sample_rows = [], []
    reference = None
    for seed in SEEDS:
        print(f"Evaluating seed {seed} on {device}", flush=True)
        distances, samples, batch_by_sample, classes = evaluate_seed(
            seed, args.model_output_root / f"seed{seed}", args.prepared_dir, device
        )
        if reference is None:
            reference = (batch_by_sample, classes)
        elif reference != (batch_by_sample, classes):
            raise ValueError(f"Seed {seed} has different holdout sample IDs or prototype classes")
        distance_rows.extend(distances)
        sample_rows.extend(samples)

    samples = pd.DataFrame(sample_rows)
    summary = summarize(samples)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(distance_rows).to_csv(args.output_dir / "prototype_distances.csv", index=False)
    samples.to_csv(args.output_dir / "sample_coverage.csv", index=False)
    summary.to_csv(args.output_dir / "batch_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
