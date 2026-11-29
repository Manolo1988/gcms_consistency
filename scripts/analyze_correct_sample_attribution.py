"""Create gradient-sensitivity maps for correctly classified Setting-A spectra.

The scalar score is the true class's log-softmax over all negative prototype
distances. The signed input gradient describes local score sensitivity; it is
not a causal effect or a chemical identification.
"""

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import Config, apply_prepared_input_config, get_device, restore_saved_config
from models import GCMSConsistencyNet
from register import PrototypeStore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREPARED = ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca"
DEFAULT_MODELS = ROOT / "new_result/experiments/A_original_2loss_noRJD_seeds_20261027_130244/output"
CHANNEL_NAMES = ("absolute_intensity", "relative_composition")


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


def normalize_signed_gradient(gradient):
    """Normalize each channel independently while retaining gradient direction."""
    denominators = np.abs(gradient).sum(axis=(-2, -1), keepdims=True)
    normalized = gradient / np.maximum(denominators, 1e-12)
    return normalized.astype(np.float32), denominators.reshape(-1)


def attribution_for_sample(sample, target_idx, classes, cfg, model, prototypes, device):
    expected_shape = (cfg.in_channels, cfg.rt_bins, cfg.mz_bins)
    if sample.shape != expected_shape:
        raise ValueError(f"Tensor shape {sample.shape} does not match model input {expected_shape}")

    inputs = torch.from_numpy(sample).unsqueeze(0).to(device).requires_grad_(True)
    embeddings = model.encode(inputs)
    all_distances = prototypes.predict(embeddings, use_spherical=False)["all_dists"]
    predicted_idx = int(all_distances.detach().argmin(dim=1).item())
    class_score = F.log_softmax(-all_distances, dim=1)[0, target_idx]
    gradient, = torch.autograd.grad(class_score, inputs)

    raw_gradient = gradient[0].detach().float().cpu().numpy()
    normalized, channel_l1 = normalize_signed_gradient(raw_gradient)
    distances = all_distances[0].detach().float().cpu().numpy()
    score = float(class_score.detach().cpu())
    return normalized, channel_l1, distances, score, classes[predicted_idx]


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--model-output-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--evaluation-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    prepared_dir = args.prepared_dir.resolve()
    model_root = args.model_output_root.resolve()
    evaluation_root = (args.evaluation_root or args.model_output_root).resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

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
            normalized_map, gradient_l1, distances, score, recomputed_prediction = (
                attribution_for_sample(sample, target_idx, classes, cfg, model,
                                       prototypes, device)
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

            score_records.append({
                "seed": args.seed,
                "sample_id": str(row.sample_id),
                "product": product,
                "batch": str(row.batch_name),
                "target_log_softmax_distance_score": score,
                "target_prototype_distance": float(distances[target_idx]),
                "recomputed_prediction": recomputed_prediction,
                "gradient_l1_absolute_intensity": float(gradient_l1[0]),
                "gradient_l1_relative_composition": float(gradient_l1[1]),
                "all_class_distances_json": json.dumps(
                    {name: float(distances[i]) for i, name in enumerate(classes)},
                    ensure_ascii=False,
                ),
            })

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
        "score": "log_softmax(-all_class_distances)[true_class]; uses all classes and is not a calibrated probability.",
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
