#!/usr/bin/env python3
"""Build a six-class representation directory from the frozen 7-class prepared data.

Rules (six-class protocol):
  * Drop every row whose product is in --remove (default RJD) from metadata.csv,
    so active training/evaluation labels are strictly six known classes (+ HMD/XCJ).
  * Keep the removed RJD rows in reserved_samples.csv (with original split_role and
    tensor_path) and keep all RJD tensors untouched in the shared tensor pool.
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
    reserved = metadata.loc[drop_mask].copy().reset_index(drop=True)
    reserved["original_split_role"] = reserved["split_role"].astype(str)
    reserved["reserved_role"] = reserved["original_split_role"].map({
        "train": "aux_train_unknown", "val": "heldout_val", "test_batch": "heldout_test",
    }).fillna("reserved_other")
    by_role = {k: int(v) for k, v in reserved["original_split_role"].value_counts().sort_index().items()}
    try:
        source_rel = source.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        source_rel = source.as_posix()
    new_split["reserved_products"] = list(remove)
    new_split["reserved_samples"] = {
        "csv": "reserved_samples.csv",
        "total": int(len(reserved)),
        "by_original_split_role": by_role,
        "note": "RJD 不进入六类 train/val/test；张量保留在共享 tensors 池，tensor_path 在本目录下同样可读",
    }
    new_split["derived_from"] = {
        "source_prepared_dir": source_rel,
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
    reserved.to_csv(output / "reserved_samples.csv", index=False, encoding="utf-8-sig")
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
    assert len(roles["train_idx"]["products"]) == len(new_split["known_products"])
    assert len(roles["test_unknown_idx"]["products"]) == 2
    assert roles["val_idx"]["batches"] == sorted(split.get("model_select_holdout_batches", ["20240312", "20250815"]))
    assert roles["test_batch_idx"]["batches"] == sorted(split.get("holdout_batches", ["20240308", "20250905", "20250912", "20250920", "20260313"]))
    expected_train_batches = split.get("model_train_batches")
    if expected_train_batches is not None:
        assert roles["train_idx"]["batches"] == sorted(expected_train_batches)
    # Reserved rows and their tensors must stay intact (active rows untouched).
    assert len(reserved) == int(drop_mask.sum())
    assert set(reserved["record_id"]).isdisjoint(set(new_metadata["record_id"]))
    for rel_tensor in reserved["tensor_path"]:
        if not (source / str(rel_tensor)).is_file():
            raise FileNotFoundError(f"Reserved tensor missing in source pool: {source / str(rel_tensor)}")

    readme = f"""# 六类固定划分（排除 {', '.join(remove)}，样本与 Tensors 保留）

- 标签来源与批次划分规则与主方案 7 类清单完全一致：验证批次 {roles['val_idx']['batches']}，测试批次 {roles['test_batch_idx']['batches']}。
- 已知类（6 类）：{', '.join(new_split['known_products'])}；未知留出仍为 HMD + XCJ（{roles['test_unknown_idx']['n']} 条）。
- 各集合行数：训练 {roles['train_idx']['n']}、验证 {roles['val_idx']['n']}、已知测试 {roles['test_batch_idx']['n']}、未知留出 {roles['test_unknown_idx']['n']}（合计 {len(new_metadata)} 行）。
- {', '.join(remove)} 从本目录 metadata.csv 移除，避免六类训练、原型库与评估标签空间混入第 7 类。
- {', '.join(remove)} 全部 {len(reserved)} 条记录保存在 `reserved_samples.csv`（含原始集合归属 original_split_role、reserved_role 和 tensor_path），张量仍完整保留在共享 tensors 池中（符号链接指向源目录）。
- 其中来自训练批次的 {by_role.get('train', 0)} 条 {', '.join(remove)} 对应 `reserved_role = aux_train_unknown`，后续若要作为“训练期未知产品”可直接按此表加载。

训练（沿用主方案 light_cnn_v1_2loss 参数与 light_cnn_v1 评估协议）：
```
.venv/bin/python main.py train --experiment_preset light_cnn_v1_2loss \\
  --prepared_dir {output.relative_to(PROJECT_ROOT).as_posix() if output.is_relative_to(PROJECT_ROOT) else output.as_posix()} \\
  --seed 42 --output_dir <实验目录>/output
```
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    print(f"output: {output}")
    print(f"rows: {len(metadata)} -> {len(new_metadata)} (removed {int(drop_mask.sum())} {remove})")
    print(f"reserved {remove}: {by_role} -> {output / 'reserved_samples.csv'}")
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
