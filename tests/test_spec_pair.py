"""非RT谱形配对增强与一致性损失（spec_pair）的轻量单元测试（不训练真实模型）。

可直接运行: python tests/test_spec_pair.py （不依赖 pytest 第三方包）
"""
from contextlib import contextmanager
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import Config
from dataset import (
    GCMSAugmentation,
    GCMSDataset,
    _best_uniform_lag,
    _uniform_shift_rt,
    compute_spec_pair_basis,
)
from losses import UnifiedLoss
from train import train_one_epoch


def _make_cfg(**overrides):
    cfg = Config()
    cfg.in_channels = 2
    cfg.rt_bins = 64
    cfg.mz_bins = 32
    cfg.batch_size = 4
    cfg.rt_pair_enabled = False
    cfg.spec_pair_enabled = True
    cfg.lambda_spec_consistency = 0.2
    cfg.spec_pair_num_pcs = 4
    cfg.lambda_supcon = 1.0
    cfg.lambda_cls = 0.4
    cfg.lambda_adv = 0.0
    cfg.lambda_proto = 0.0
    cfg.lambda_recon = 0.0
    cfg.lambda_hard_pair = 0.0
    cfg.lambda_open_set = 0.0
    cfg.embed_normalize = True
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _make_tiny_dataset(tmp_path, cfg):
    rng = np.random.default_rng(0)
    rows = []
    tensors_root = tmp_path / "tensors"
    for b_i, b in enumerate([20240101, 20240102, 20240103, 20240104]):
        for p in ["HRY", "H99", "H88"]:
            base = rng.normal(size=(2, cfg.rt_bins, cfg.mz_bins)).astype(np.float32)
            # smooth along RT so uniform shift cross-correlation is meaningful
            for _ in range(3):
                base = 0.5 * base + 0.25 * (np.roll(base, 1, axis=1) + np.roll(base, -1, axis=1))
            # give each batch a distinct non-uniform RT pattern and shift
            base += 0.3 * np.sin(np.linspace(0, 6.28, cfg.rt_bins))[None, :, None] * (b_i + 1)
            for j in range(3):
                t = np.roll(base + rng.normal(0, 0.05, base.shape).astype(np.float32),
                            int(b_i - 1), axis=1)
                tp = tensors_root / str(b) / p / f"{j}.npz"
                tp.parent.mkdir(parents=True, exist_ok=True)
                np.savez(tp, tensor=t)
                rows.append({
                    "tensor_path": str(tp),
                    "product_fine": p,
                    "batch_idx": b,
                    "is_special": False,
                    "sample_id": f"{p}_{b}_{j}",
                })
    meta_path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    return meta_path


def test_uniform_shift_and_lag_direction():
    arr = np.zeros((1, 64, 1), dtype=np.float32)
    arr[0, 20, 0] = 1.0
    ref = np.zeros_like(arr)
    ref[0, 27, 0] = 1.0
    lag = _best_uniform_lag(arr, ref, max_shift_bins=15)
    assert abs(lag - 7.0) < 1e-3  # src peak 20 -> ref peak 27 needs +7 right shift
    shifted = _uniform_shift_rt(arr, lag)
    assert int(shifted[0, :, 0].argmax()) == 27


def test_basis_uses_only_train_indices_and_is_orthonormal(tmp_path):
    cfg = _make_cfg()
    meta_path = _make_tiny_dataset(tmp_path, cfg)
    df_all = pd.read_csv(meta_path)
    train_idx = list(df_all.index[df_all["batch_idx"] != 20240104])
    aug = GCMSAugmentation(cfg)
    ds_train = GCMSDataset(meta_path, product_col="product_fine",
                           augmentation=aug, indices=train_idx)
    info = compute_spec_pair_basis(ds_train, "product_fine", num_pcs=4, max_workers=2)
    basis = info["basis"]
    assert basis.ndim == 4 and basis.shape[0] == 4
    b2 = basis.reshape(basis.shape[0], -1).astype(np.float64)
    gram = b2 @ b2.T
    assert np.allclose(gram, np.eye(basis.shape[0]), atol=1e-4)
    assert info["num_groups"] == 9  # 3 products x 3 train batches (batch 20240104 excluded)
    assert info["num_train_samples"] == len(train_idx)

    # Corrupt non-train tensors massively: train-only basis must not change at all.
    for tp in df_all.loc[df_all["batch_idx"] == 20240104, "tensor_path"]:
        t = np.load(tp)["tensor"]
        np.savez(tp, tensor=t * 500.0 + 1000.0)
    info2 = compute_spec_pair_basis(ds_train, "product_fine", num_pcs=4, max_workers=2)
    assert np.allclose(info["basis"], info2["basis"], atol=1e-5)

    aug.set_spec_pair_basis(basis, info["resid_norm_median"])
    assert not aug.spec_pair_basis.flags.writeable
    np.random.seed(123)
    x = np.load(df_all.loc[train_idx[0], "tensor_path"])["tensor"]
    base, pert, ratio = aug.paired_spec(x)
    assert base.shape == x.shape and pert.shape == x.shape
    assert base.dtype == np.float32 and pert.dtype == np.float32
    assert np.isfinite(pert).all() and cfg.spec_pair_norm_min <= ratio <= cfg.spec_pair_norm_max
    assert float(np.linalg.norm(pert - base)) > 0


def test_paired_spec_shared_transform_invariance():
    # All spatial/intensity/mask/noise/baseline/warp augmentations enabled.
    cfg = _make_cfg()
    cfg.aug_intensity_scale = [0.8, 1.2]
    cfg.aug_noise_std = 0.05
    cfg.aug_fast_noise = True
    cfg.aug_mask_ratio = 0.25
    cfg.aug_rt_shift_max = 6
    cfg.aug_mz_shift_max = 3
    cfg.aug_baseline_wander_amp = 0.05
    cfg.aug_baseline_wander_freq = 3
    cfg.aug_peak_broaden_sigma = 1.5
    cfg.aug_peak_broaden_prob = 0.5
    cfg.aug_rt_warp_strength = 0.02
    cfg.aug_rt_warp_prob = 1.0
    cfg.aug_mz_channel_drop = 0.1
    cfg.aug_tic_jitter = 0.1

    aug = GCMSAugmentation(cfg)
    rng = np.random.default_rng(7)
    basis = rng.normal(size=(3, 2, cfg.rt_bins, cfg.mz_bins)).astype(np.float32)
    for k in range(basis.shape[0]):
        basis[k] /= np.linalg.norm(basis[k])
    aug.set_spec_pair_basis(basis, resid_norm_median=2.0)

    x1 = rng.normal(size=(2, cfg.rt_bins, cfg.mz_bins)).astype(np.float32)
    x2 = (3.0 * x1 + 7.0).astype(np.float32)  # completely different input baseline/amplitude

    np.random.seed(2026)
    torch.manual_seed(2026)
    np_state_before = np.random.get_state()
    b1, p1, r1 = aug.paired_spec(x1)
    np_state_after_1 = np.random.get_state()

    # Expected RNG state: draw z (K floats) + ratio (1 uniform), then one single self(x) pass.
    np.random.set_state(np_state_before)
    _ = np.random.randn(basis.shape[0]).astype(np.float32)
    _ = np.random.uniform(cfg.spec_pair_norm_min, cfg.spec_pair_norm_max)
    _ = aug(x1)
    expected_np_state = np.random.get_state()
    assert np_state_after_1[1].tolist() == expected_np_state[1].tolist()
    assert np_state_after_1[2:] == expected_np_state[2:]

    np.random.seed(2026)
    torch.manual_seed(2026)
    b2, p2, r2 = aug.paired_spec(x2)
    assert r1 == r2
    # Affine transforms with shared random parameters: (L(x+P)+c) - (L(x)+c) = L(P),
    # independent of x, mask/drop positions identical, noise/baseline cancel exactly.
    assert np.allclose(p1 - b1, p2 - b2, atol=1e-4, rtol=1e-4)
    # Masked/dropped positions stay exactly zero in both views (positive x2 keeps unmasked > 0).
    pos_x = np.full_like(x1, 10.0)
    np.random.seed(99)
    b_pos, p_pos, _ = aug.paired_spec(pos_x)
    zero_mask = b_pos == 0.0
    assert int(zero_mask.sum()) > 0
    assert np.all(p_pos[zero_mask] == 0.0)


@contextmanager
def _expect_value_error():
    try:
        yield
    except ValueError:
        return
    raise AssertionError("Expected ValueError was not raised")


def test_spec_pair_validation_guards():
    # lambda > 0 without enable
    with _expect_value_error():
        UnifiedLoss(_make_cfg(spec_pair_enabled=False, lambda_spec_consistency=0.1))
    # mutual exclusion with rt_pair
    with _expect_value_error():
        GCMSAugmentation(_make_cfg(rt_pair_enabled=True, spec_pair_enabled=True))
    with _expect_value_error():
        UnifiedLoss(_make_cfg(rt_pair_enabled=True, spec_pair_enabled=True))
    # requires embed_normalize=True
    with _expect_value_error():
        UnifiedLoss(_make_cfg(embed_normalize=False))


def _fake_model_out(batch_size, dim=16, device="cpu"):
    z_raw = torch.randn(batch_size, dim, device=device, requires_grad=True)
    z = torch.nn.functional.normalize(z_raw, dim=1)
    z.retain_grad()
    proj_raw = torch.randn(batch_size, 8, device=device, requires_grad=True)
    return {
        "z": z,
        "z_consistency": z,
        "z_consistency_pre_dropout": True,
        "proj": torch.nn.functional.normalize(proj_raw, dim=1),
        "cls_logits": torch.randn(batch_size, 3, device=device, requires_grad=True),
        "recon": None,
        "domain_logits": None,
    }


def test_forward_paired_spec_loss_and_backward():
    cfg = _make_cfg(spec_pair_enabled=True, lambda_spec_consistency=0.0)
    crit = UnifiedLoss(cfg)
    torch.manual_seed(10)
    out0 = _fake_model_out(4)
    torch.manual_seed(20)
    out1 = _fake_model_out(4)
    batch = {
        "product": torch.tensor([0, 1, 2, 0]),
        "input": torch.zeros(4, 2, 8, 8),
        "input_spec_pair": torch.zeros(4, 2, 8, 8) + 1.0,
    }
    losses = crit.forward_paired_spec(out0, out1, batch)
    assert float(losses["spec_consistency_weighted"]) == 0.0
    expected = 0.5 * (crit(out0, batch)["total"] + crit(out1, dict(batch, input=batch["input_spec_pair"]))["total"])
    assert torch.allclose(losses["total"], expected, atol=1e-5)
    assert float(losses["spec_consistency"]) > 0.0  # still monitored when lambda=0

    crit_lam = UnifiedLoss(_make_cfg(spec_pair_enabled=True, lambda_spec_consistency=2.0))
    losses2 = crit_lam.forward_paired_spec(out0, out1, batch)
    assert torch.allclose(losses2["total"], losses["total"] + 2.0 * losses["spec_consistency"], atol=1e-4)
    losses2["total"].backward()
    assert out0["z_consistency"].grad is not None or out0["z"].grad is not None


class _TinySpecModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = torch.nn.Sequential(torch.nn.Linear(2 * cfg.rt_bins * cfg.mz_bins, 32),
                                       torch.nn.ReLU(), torch.nn.Linear(32, 16))
        self.proj_head = torch.nn.Linear(16, 8)
        self.cls_head = torch.nn.Linear(16, 3)

    def forward(self, x, batch_id=None):
        z_raw = self.net(x.flatten(1))
        z = torch.nn.functional.normalize(z_raw, dim=1)
        return {
            "z": z,
            "z_consistency": z,
            "z_consistency_pre_dropout": True,
            "proj": torch.nn.functional.normalize(self.proj_head(z_raw), dim=1),
            "cls_logits": self.cls_head(z_raw),
            "recon": None,
            "domain_logits": None,
        }


def test_train_one_epoch_spec_and_rt_branches():
    cfg = _make_cfg(spec_pair_enabled=True, lambda_spec_consistency=0.2,
                    dataloader_workers=0)
    crit = UnifiedLoss(cfg)
    model = _TinySpecModel(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    items = []
    for i in range(8):
        x = rng.normal(size=(2, cfg.rt_bins, cfg.mz_bins)).astype(np.float32)
        items.append({
            "input": torch.from_numpy(x),
            "input_spec_pair": torch.from_numpy(np.clip(x + 0.2, -5, 5).astype(np.float32)),
            "input_rt_pair": torch.from_numpy(np.roll(x, 1, axis=1).astype(np.float32)),
            "rt_pair_shift_seconds": torch.tensor(1.0),
            "spec_pair_norm_ratio": torch.tensor(1.0),
            "product": torch.tensor(i % 3, dtype=torch.long),
            "batch": torch.tensor(0, dtype=torch.long),
            "sample_id": f"s{i}",
        })
    loader = DataLoader(items, batch_size=4, shuffle=False)
    before = [p.detach().clone() for p in model.parameters()]
    out = train_one_epoch(model, loader, crit, opt, torch.device("cpu"),
                          epoch=0, total_epochs=2, cfg=cfg)
    assert "spec_consistency" in out and np.isfinite(out["spec_consistency"])
    assert "spec_pair_norm_ratio" in out
    assert any(not torch.equal(b, p.detach()) for b, p in zip(before, model.parameters()))

    # Historical RT-pair branch still works identically
    cfg_rt = _make_cfg(spec_pair_enabled=False, rt_pair_enabled=True,
                       lambda_spec_consistency=0.0, lambda_rt_consistency=0.1,
                       rt_pair_shift_seconds=18.0, dataloader_workers=0)
    crit_rt = UnifiedLoss(cfg_rt)
    out_rt = train_one_epoch(model, loader, crit_rt, opt, torch.device("cpu"),
                             epoch=0, total_epochs=2, cfg=cfg_rt)
    assert "rt_consistency" in out_rt and "rt_shift_abs_seconds" in out_rt


if __name__ == "__main__":
    test_uniform_shift_and_lag_direction()
    print("[PASS] test_uniform_shift_and_lag_direction")
    with tempfile.TemporaryDirectory() as td:
        test_basis_uses_only_train_indices_and_is_orthonormal(Path(td))
    print("[PASS] test_basis_uses_only_train_indices_and_is_orthonormal")
    test_paired_spec_shared_transform_invariance()
    print("[PASS] test_paired_spec_shared_transform_invariance")
    test_spec_pair_validation_guards()
    print("[PASS] test_spec_pair_validation_guards")
    test_forward_paired_spec_loss_and_backward()
    print("[PASS] test_forward_paired_spec_loss_and_backward")
    test_train_one_epoch_spec_and_rt_branches()
    print("[PASS] test_train_one_epoch_spec_and_rt_branches")
    print("All spec_pair unit tests passed.")
