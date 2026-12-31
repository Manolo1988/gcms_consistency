#!/usr/bin/env python3
"""Build a six-class prepared directory with auxiliary unknown rows for open-set training.

Base: dual_channel_no_pca_sixclass (2656 rows, RJD removed, split indices 0..2655).
Added: RJD rows from training batches of the full prepared data, appended at the end
       of metadata.csv and referenced by split.json -> aux_unknown_train_idx.
       They are used ONLY by the open-set margin loss (outlier exposure), never as a
       known class, and never appear in train/val/test indices.

Run from the project root:
    python scripts/prepare_sixclass_aux_unknown.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIX = PROJECT_ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca_sixclass"
DEFAULT_FULL = PROJECT_ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca"
DEFAULT_OUTPUT = PROJECT_ROOT / "new_prepared_data_preproc_v1/representations/dual_channel_no_pca_sixclass_auxunknown"
PROTOCOL = "sixclass_aux_unknown_batch_split_preproc_v1"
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
    parser.add_argument("--sixclass", default=str(DEFAULT_SIX))
    parser.add_argument("--full", default=str(DEFAULT_FULL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--aux-products", default="RJD", help="comma-separated auxiliary unknown products")
    args = parser.parse_args()

    six_dir = Path(args.sixclass).resolve()
    full_dir = Path(args.full).resolve()
    output = Path(args.output).resolve()
    aux_products = tuple(p.strip() for p in args.aux_products.split(",") if p.strip())
    if output in (six_dir, full_dir):
        parser.error("output must differ from input directories")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Refusing to overwrite existing output: {output}")

    six_meta = pd.read_csv(six_dir / "metadata.csv", encoding="utf-8-sig")
    six_split = json.loads((six_dir / "split.json").read_text(encoding="utf-8"))
    six_grid = json.loads((six_dir / "grid_info.json").read_text(encoding="utf-8"))
    full_meta = pd.read_csv(full_dir / "metadata.csv", encoding="utf-8-sig")
    if list(six_meta.columns) != list(full_meta.columns):
        raise ValueError("sixclass and full metadata columns differ")

    seen = [i for key in PARTITION_KEYS for i in six_split[key]]
    if sorted(seen) != list(range(len(six_meta))):
        raise ValueError("sixclass split indices do not cover metadata rows 0..N-1 exactly once")

    mask = (full_meta["product_coarse"].astype(str).isin(aux_products)
            & (full_meta["split_role"].astype(str) == "train"))
    aux_rows = full_meta.loc[mask].reset_index(drop=True)
    if aux_rows.empty:
        raise ValueError(f"No training rows found for auxiliary products {aux_products}")
    missing = sorted(set(aux_products) - set(aux_rows["product_coarse"].astype(str).unique()))
    if missing:
        raise ValueError(f"Auxiliary products without training rows: {missing}")

    offset = len(six_meta)
    aux_rows = aux_rows.copy()
    aux_rows["metadata_index"] = range(offset, offset + len(aux_rows))
    new_metadata = pd.concat([six_meta, aux_rows], ignore_index=True)

    new_split = dict(six_split)
    new_split["protocol"] = PROTOCOL
    new_split["aux_unknown_train_idx"] = list(range(offset, offset + len(aux_rows)))
    new_split["aux_unknown_train_record_ids"] = aux_rows["record_id"].astype(str).tolist()
    new_split["aux_unknown_products"] = list(aux_products)
    new_split["stats"] = dict(six_split.get("stats", {}))
    new_split["stats"]["n_aux_unknown_train"] = int(len(aux_rows))
    new_manifest = manifest_fingerprint(new_metadata)
    new_split["manifest_fingerprint"] = new_manifest
    new_split["split_fingerprint"] = _hash_json({
        "protocol": PROTOCOL,
        "manifest_fingerprint": new_manifest,
        "partitions": new_split["partition_record_ids"],
        "aux_unknown_train_record_ids": new_split["aux_unknown_train_record_ids"],
    })
    new_split["derived_from"] = dict(six_split.get("derived_from", {}))
    new_split["derived_from"].update({
        "source_sixclass_dir": str(six_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "source_sixclass_split_fingerprint": six_split["split_fingerprint"],
        "aux_unknown_products": list(aux_products),
        "aux_unknown_rows": int(len(aux_rows)),
    })

    new_grid = dict(six_grid)
    new_grid["source_manifest_fingerprint"] = new_manifest
    new_grid["split_file"] = "split.json"

    aux_id_set = set(new_split["aux_unknown_train_record_ids"])
    reserved_summary = six_split.get("reserved_samples") or {}
    reserved_csv_name = reserved_summary.get("csv")
    filtered_reserved = None
    if reserved_csv_name:
        reserved_src = six_dir / reserved_csv_name
        if not reserved_src.is_file():
            raise FileNotFoundError(
                f"sixclass split.json declares reserved_samples.csv but file is missing: {reserved_src}"
            )
        reserved_df = pd.read_csv(reserved_src, encoding="utf-8-sig")
        filtered_reserved = reserved_df[
            ~reserved_df["record_id"].astype(str).isin(aux_id_set)
        ].reset_index(drop=True)
        if filtered_reserved.empty:
            new_split.pop("reserved_samples", None)
        else:
            role_col = ("original_split_role"
                        if "original_split_role" in filtered_reserved.columns
                        else "split_role")
            by_role = {
                str(k): int(v)
                for k, v in filtered_reserved[role_col].value_counts().sort_index().items()
            }
            new_split["reserved_samples"] = {
                **reserved_summary,
                "csv": reserved_csv_name,
                "total": int(len(filtered_reserved)),
                "by_original_split_role": by_role,
                "note": "仅保留未进入 aux_unknown_train_idx 的留出样本（如 val/test_batch 的 RJD）",
            }

    output.mkdir(parents=True, exist_ok=True)
    new_metadata.to_csv(output / "metadata.csv", index=False, encoding="utf-8-sig")
    if filtered_reserved is not None and not filtered_reserved.empty:
        filtered_reserved.to_csv(output / reserved_csv_name, index=False, encoding="utf-8-sig")
    (output / "split.json").write_text(
        json.dumps(new_split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "grid_info.json").write_text(
        json.dumps(new_grid, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tensors_link = output / "tensors"
    if not tensors_link.exists():
        target = os.path.relpath(full_dir / "tensors", output)
        try:
            os.symlink(target, tensors_link, target_is_directory=True)
        except OSError as exc:
            print(f"[warn] could not create tensors symlink ({exc}); run: "
                  f"ln -s {target} {tensors_link}")

    # ── Verification ──
    assert len(new_metadata) == offset + len(aux_rows)
    covered = sorted(seen + new_split["aux_unknown_train_idx"])
    assert covered == list(range(len(new_metadata))), "rows must be partitioned or aux"
    aux_check = new_metadata.iloc[new_split["aux_unknown_train_idx"]]
    assert set(aux_check["product_coarse"].astype(str)) <= set(aux_products)
    assert (aux_check["split_role"].astype(str) == "train").all()
    assert len(new_split["train_idx"]) == 1973 and len(new_split["val_idx"]) == 137
    assert len(new_split["test_batch_idx"]) == 413 and len(new_split["test_unknown_idx"]) == 133
    assert len(new_metadata.iloc[new_split["train_idx"]]["product_coarse"].unique()) == 6

    print(f"output: {output}")
    print(f"rows: {len(six_meta)} + {len(aux_rows)} aux ({aux_products}) = {len(new_metadata)}")
    print(f"aux batches: {sorted(aux_check['batch_name'].astype(str).unique().tolist())}")
    print(f"manifest_fingerprint: {new_manifest}")
    print(f"split_fingerprint: {new_split['split_fingerprint']}")
    print(f"tensors symlink: {tensors_link.exists()}")


if __name__ == "__main__":
    main()
