"""Unit checks for derived (e.g. six-class) frozen split validation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from light_cnn_protocol import hash_json, validate_derived_inputs


def _write_derived_fixture(root: Path, n_per_role=2):
    root.mkdir(parents=True, exist_ok=True)
    (root / "tensors").mkdir()
    products = ["H88", "H99", "HMD"]
    roles = [("train", "train_idx"), ("val", "val_idx"),
             ("test_batch", "test_batch_idx"), ("test_unknown", "test_unknown_idx")]
    rows, partition_ids = [], {k: [] for _, k in roles}
    idx = 0
    for role, key in roles:
        batch = "20260101" if role != "test_batch" else "20260202"
        if role == "val":
            batch = "20260102"
        pool = ["HMD"] if role == "test_unknown" else ["H88", "H99"]
        for j in range(n_per_role):
            product = pool[j % len(pool)]
            rel = f"tensors/{batch}/{product}/s{idx}.npz"
            (root / "tensors" / batch / product).mkdir(parents=True, exist_ok=True)
            np.savez(root / rel, tensor=np.zeros((2, 4, 6), dtype=np.float32))
            rows.append({
                "metadata_index": idx, "record_id": f"r{idx}", "source_relpath": f"src/{idx}.D",
                "product_fine": product, "batch_name": batch, "group_id": f"g{role}{j}",
                "label_source": "directory_name", "split_role": role,
                "raw_relpath": f"raw/{idx}", "raw_size_bytes": 10,
                "sample_id": f"s{idx}", "tensor_path": rel, "tensor_ready": True,
                "is_special": False, "batch_idx": batch,
            })
            partition_ids[key].append(idx)
            idx += 1
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "metadata.csv", index=False)
    cols = ["record_id", "source_relpath", "product_fine", "batch_name", "group_id",
            "label_source", "split_role", "raw_relpath", "raw_size_bytes"]
    canonical = pd.read_csv(root / "metadata.csv")[cols].fillna("").copy()
    canonical["raw_size_bytes"] = canonical["raw_size_bytes"].map(int)
    manifest_hash = hash_json(canonical.astype(str).to_dict("records"))
    split = {
        "protocol": "test_derived", "stage": "prepared", "fixed_split": True,
        "known_products": ["H88", "H99"], "holdout_products": ["HMD"],
        "model_select_holdout_batches": ["20260102"], "holdout_batches": ["20260202"],
        "manifest_fingerprint": manifest_hash,
        "partition_record_ids": {k: [f"r{i}" for i in ids] for k, ids in partition_ids.items()},
        "derived_from": {"source_protocol": "test_source"},
        **partition_ids,
    }
    split["split_fingerprint"] = hash_json({
        "protocol": split["protocol"], "manifest_fingerprint": manifest_hash,
        "partitions": split["partition_record_ids"],
    })
    (root / "split.json").write_text(json.dumps(split), encoding="utf-8")
    (root / "grid_info.json").write_text(json.dumps({
        "input_representation": "dual_channel_no_pca", "rt_bins": 4, "mz_bins": 6,
        "in_channels": 2, "rt_range": [0.0, 40.0], "mz_range": [30.0, 532.0],
        "source_manifest_fingerprint": manifest_hash,
        "preprocessing_frozen": True, "runtime_input_pca_allowed": False,
    }), encoding="utf-8")


class DerivedSplitValidationTest(unittest.TestCase):
    def test_valid_derived_split_passes_and_tampering_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_derived_fixture(root)
            _, _, audit = validate_derived_inputs(root)
            self.assertEqual(audit["status"], "pass")
            self.assertEqual(audit["known_products"], ["H88", "H99"])

            meta = pd.read_csv(root / "metadata.csv")
            meta.loc[0, "product_fine"] = "H99"
            meta.to_csv(root / "metadata.csv", index=False)
            with self.assertRaises(ValueError):
                validate_derived_inputs(root)


if __name__ == "__main__":
    unittest.main()
