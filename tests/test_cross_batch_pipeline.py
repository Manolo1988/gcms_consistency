import numpy as np
import pandas as pd

from dataset import audit_batch_split
from interpret import find_top_regions


def _write_metadata(tmp_path):
    rows = []
    for batch in ("A", "B", "C"):
        for product in ("P", "Q"):
            rows.append({
                "batch_name": batch,
                "product_fine": product,
                "product_coarse": product,
                "is_special": False,
            })
    path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_batch_audit_accepts_disjoint_partitions(tmp_path):
    metadata = _write_metadata(tmp_path)
    split = {
        "train_idx": [0, 1],
        "val_idx": [2, 3],
        "test_batch_idx": [4, 5],
        "model_train_batches": ["A"],
        "model_select_holdout_batches": ["B"],
        "holdout_batches": ["C"],
    }
    audit = audit_batch_split(metadata, split, min_samples_per_class=1)
    assert audit["is_valid"]
    assert audit["overlaps"] == {
        "train_validation": [],
        "train_test": [],
        "validation_test": [],
    }


def test_batch_audit_rejects_train_test_overlap(tmp_path):
    metadata = _write_metadata(tmp_path)
    split = {
        "train_idx": [0, 1],
        "val_idx": [2, 3],
        "test_batch_idx": [1, 4, 5],
        "model_train_batches": ["A"],
        "model_select_holdout_batches": ["B"],
        "holdout_batches": ["C"],
    }
    audit = audit_batch_split(metadata, split, min_samples_per_class=1)
    assert not audit["is_valid"]
    assert audit["overlaps"]["train_test"] == ["A"]


def test_pca_cam_axis_is_not_reported_as_mz():
    cam = np.zeros((4, 5), dtype=np.float32)
    cam[2, 3] = 1.0
    regions = find_top_regions(
        cam,
        rt_range=(0.0, 4.0),
        spectral_range=(1.0, 5.0),
        top_k=1,
        spectral_axis_kind="pc",
    )
    assert regions
    assert "component" in regions[0]
    assert "mz" not in regions[0]
    assert regions[0]["spectral_axis_kind"] == "pc"
