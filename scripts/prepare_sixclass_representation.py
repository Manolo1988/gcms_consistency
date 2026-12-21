#!/usr/bin/env python3
"""Build a six-class representation directory from the frozen 7-class prepared data.

Rules (six-class protocol):
  * Drop every row whose product is in --remove (default RJD) from metadata.csv.
  * Keep the existing batch split (train / val / test_batch / test_unknown) unchanged
    for all remaining rows; only remap row positions.
  * Recompute manifest/split fingerprints and point grid_info at the new manifest.
  * Tensors are not copied: a relative symlink `tensors -> <source>/tensors` is created.

Run from the project root:
    python scripts/prepare_sixclass_representation.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca"
DEFAULT_OUTPUT = PROJECT_ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca_sixclass"
PROTOCOL = "sixclass_directory_labels_batch_split_preproc_v1"
PARTITION_KEYS = ("train_idx", "val_idx", "test_batch_idx", "test_unknown_idx")
MANIFEST_COLUMNS = [
    "record_id", "source_relpath", "product_fine", "batch_name", "group_id",
    "label_source", "split_role", "raw_relpath", "raw_size_bytes",
]


def _hash_json(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_fingerprint(metadata: pd.DataFrame) -> str:
    canonical = metadata[MANIFEST_COLUMNS].fillna("").copy()
    canonical["raw_size_bytes"] = canonical["raw_size_bytes"].map(int)
    return _hash_json(canonical.astype(str).to_dict("records"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--remove", default="RJD", help="comma-separated products to remove")
    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    remove = tuple(p.strip() for p in args.remove.split(",") if p.strip())
    if output == source:
        parser.error("output must differ from source")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Refusing to overwrite existing output: {output}")

    metadata = pd.read_csv(source / "metadata.csv", encoding="utf-8-sig")
    split = json.loads((source / "split.json").read_text(encoding="utf-8"))
    grid = json.loads((source / "grid_info.json").read_text(encoding="utf-8"))

    # Validate that the source split partitions every row exactly once.
    seen = []
    for key in PARTITION_KEYS:
        seen.extend(split[key])
    if sorted(seen) != list(range(len(metadata))):
        raise ValueError("Source split indices do not cover metadata rows 0..N-1 exactly once")

    drop_mask = metadata["product_fine"].isin(remove).to_numpy()
    missing = sorted(set(remove) - set(metadata["product_fine"].unique()))
    if missing:
        raise ValueError(f"Products not present in metadata: {missing}")
    if not drop_mask.any():
        raise ValueError("No rows matched --remove")
    keep_positions = [i for i, drop in enumerate(drop_mask) if not drop]
    old_to_new = {old: new for new, old in enumerate(keep_positions)}

    new_metadata = metadata.iloc[keep_positions].reset_index(drop=True)
    new_metadata["metadata_index"] = range(len(new_metadata))

    new_split = dict(split)
    new_split["protocol"] = PROTOCOL
    new_split["known_products"] = [p for p in split["known_products"] if p not in remove]
    new_split["removed_products"] = list(remove)
    new_split["product_batch_coverage"] = {
        k: v for k, v in split.get("product_batch_coverage", {}).items() if k not in remove
    }
    for key in PARTITION_KEYS:
        filtered = [old_to_new[i] for i in split[key] if i in old_to_new]
        expected_ids = [rid for rid, drop in zip(
            metadata.iloc[split[key]]["record_id"].astype(str), drop_mask[split[key]]) if not drop]
        actual_ids = new_metadata.iloc[filtered]["record_id"].astype(str).tolist()
        if actual_ids != expected_ids:
            raise ValueError(f"Record order changed while remapping {key}")
        new_split[key] = filtered
        new_split["partition_record_ids"][key] = actual_ids

    new_split["stats"] = {
        "n_train": len(new_split["train_idx"]),
        "n_val": len(new_split["val_idx"]),
        "n_test_batch": len(new_split["test_batch_idx"]),
        "n_test_unknown": len(new_split["test_unknown_idx"]),
        "n_excluded": int(split["stats"].get("n_excluded", 0)) + int(drop_mask.sum()),
    }
    new_manifest = manifest_fingerprint(new_metadata)
    new_split["manifest_fingerprint"] = new_manifest
    new_split["split_fingerprint"] = _hash_json({
        "protocol": PROTOCOL,
        "manifest_fingerprint": new_manifest,
        "partitions": new_split["partition_record_ids"],
    })
    new_split["derived_from"] = {
        "source_prepared_dir": str(source.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "source_protocol": split["protocol"],
        "source_manifest_fingerprint": split["manifest_fingerprint"],
        "source_split_fingerprint": split["split_fingerprint"],
        "removed_products": list(remove),
        "removed_rows": int(drop_mask.sum()),
    }

    new_grid = dict(grid)
    new_grid["source_manifest_fingerprint"] = new_manifest
    new_grid["split_file"] = "split.json"

    output.mkdir(parents=True, exist_ok=True)
    new_metadata.to_csv(output / "metadata.csv", index=False, encoding="utf-8-sig")
    (output / "split.json").write_text(
        json.dumps(new_split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "grid_info.json").write_text(
        json.dumps(new_grid, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tensors_link = output / "tensors"
    if not tensors_link.exists():
        target = os.path.relpath(source / "tensors", output)
        try:
            os.symlink(target, tensors_link, target_is_directory=True)
        except OSError as exc:
            print(f"[warn] could not create tensors symlink ({exc}); run: "
                  f"ln -s {target} {tensors_link}")

    # ── Verification ──
    roles = {}
    for key in PARTITION_KEYS:
        rows = new_metadata.iloc[new_split[key]]
        roles[key] = {
            "n": len(rows),
            "products": sorted(rows["product_fine"].unique().tolist()),
            "batches": sorted(rows["batch_name"].astype(str).unique().tolist()),
        }
    all_idx = sorted(i for key in PARTITION_KEYS for i in new_split[key])
    assert all_idx == list(range(len(new_metadata))), "partitions must cover all rows"
    for key in PARTITION_KEYS:
        assert set(roles[key]["products"]).isdisjoint(set(remove)), key
    assert len(roles["train_idx"]["products"]) == 6
    assert len(roles["test_unknown_idx"]["products"]) == 2
    assert roles["val_idx"]["batches"] == ["20240312", "20250815"]
    assert roles["test_batch_idx"]["batches"] == ["20240308", "20250905", "20250912", "20250920", "20260313"]
    assert len(roles["train_idx"]["batches"]) == 24

    print(f"output: {output}")
    print(f"rows: {len(metadata)} -> {len(new_metadata)} (removed {int(drop_mask.sum())} {remove})")
    print(f"known_products: {new_split['known_products']}")
    print(f"manifest_fingerprint: {new_manifest}")
    print(f"split_fingerprint: {new_split['split_fingerprint']}")
    for key in PARTITION_KEYS:
        print(f"  {key}: n={roles[key]['n']} batches={len(roles[key]['batches'])} "
              f"products={roles[key]['products']}")
    per_batch = new_metadata.iloc[new_split["test_batch_idx"]].groupby("batch_name").size().to_dict()
    print(f"  test_batch per batch: {per_batch}")
    print(f"  tensors symlink: {tensors_link.exists()}")


if __name__ == "__main__":
    main()
