"""Tests for open-set checkpoint selection and RJD auxiliary pseudo-unknown loss."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import (
    _AuxPrototypeBuffer,
    _build_aux_unknown_loader,
    _build_lr_scheduler,
    _checkpoint_improved,
    _frozen_batchnorm_for_aux,
    _loader_runtime_kwargs,
    _make_generator,
    _select_checkpoint_score,
)


class OpenSelectTest(unittest.TestCase):
    def test_macro_f1_selection_unchanged_by_default(self):
        cfg = SimpleNamespace(evaluation_protocol="light_cnn_v1",
                              model_select_metric="macro_f1")
        # Macro-F1 improves 0.80 -> 0.81 while open score drops: still improves under default.
        vm = {"macro_f1": 0.81, "balanced_accuracy": 0.9, "open_set": 0.1}
        self.assertTrue(_checkpoint_improved(vm, cfg, 0.81, 0.80, 0.6, 0.0))
        vm_bad = {"macro_f1": 0.79, "balanced_accuracy": 0.99, "open_set": 5.0}
        self.assertFalse(_checkpoint_improved(vm_bad, cfg, 0.79, 0.80, 0.6, 0.0))

    def test_open_set_selection_uses_open_score_not_macro_f1(self):
        cfg = SimpleNamespace(evaluation_protocol="light_cnn_v1",
                              model_select_metric="open_set")
        # macro-F1 drops, open score rises -> must select new checkpoint.
        vm = {"macro_f1": 0.70, "balanced_accuracy": 0.8, "open_set": 0.65}
        self.assertTrue(_checkpoint_improved(vm, cfg, 0.65, 0.60, 0.99, 0.0))
        # open score ties, balanced_accuracy higher -> tiebreak by balanced_accuracy.
        vm_tie = {"macro_f1": 0.70, "balanced_accuracy": 0.85, "open_set": 0.60}
        self.assertTrue(_checkpoint_improved(vm_tie, cfg, 0.60, 0.60, 0.80, 0.0))
        self.assertFalse(_checkpoint_improved(vm_tie, cfg, 0.60, 0.60, 0.90, 0.0))

    def test_select_checkpoint_score_open_variants(self):
        vm = {
            "macro_f1": 0.98, "open_set": 0.77,
            "pseudo_unknown_auroc": 0.81, "pseudo_1_minus_fpr95": 0.55,
        }
        cfg = SimpleNamespace(model_select_metric="open_set")
        self.assertEqual(_select_checkpoint_score(vm, cfg), (0.77, "open_set"))
        cfg.model_select_metric = "pseudo_auroc"
        self.assertEqual(_select_checkpoint_score(vm, cfg), (0.81, "pseudo_unknown_auroc"))
        cfg.model_select_metric = "pseudo_fpr95"
        self.assertEqual(_select_checkpoint_score(vm, cfg), (0.55, "pseudo_1_minus_fpr95"))
        # NaN proxy falls back to macro_f1 consistently with best_metric storage.
        cfg.model_select_metric = "open_set"
        vm_nan = dict(vm, open_set=float("nan"))
        self.assertEqual(_select_checkpoint_score(vm_nan, cfg), (0.98, "macro_f1"))


class AuxUnknownLossTest(unittest.TestCase):
    def _unit(self, v):
        v = np.asarray(v, dtype=np.float32)
        return v / np.linalg.norm(v)

    def test_push_near_aux_and_stop_on_far_aux(self):
        torch.manual_seed(0)
        buf = _AuxPrototypeBuffer(num_classes=2, target_radius_norm=1.2, capacity=64)
        rng = np.random.default_rng(0)
        # Two tight unit-vector clusters around e0 and e1.
        z0 = np.stack([self._unit([1.0, rng.normal(0, 0.01), rng.normal(0, 0.01), 0.0]) for _ in range(40)])
        z1 = np.stack([self._unit([rng.normal(0, 0.01), 1.0, rng.normal(0, 0.01), 0.0]) for _ in range(40)])
        z_main = torch.from_numpy(np.concatenate([z0, z1], axis=0))
        labels = torch.cat([torch.zeros(40, dtype=torch.long), torch.ones(40, dtype=torch.long)])
        buf.update(z_main, labels)

        # Far aux along e3: distance >> 1.2 * radius -> hinge loss is exactly 0.
        z_far = torch.from_numpy(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        l_far, nd_far = buf.loss(z_far)
        self.assertAlmostEqual(float(l_far.item()), 0.0, places=6)
        self.assertGreater(float(nd_far.item()), 1.2)

        # Near aux slightly offset from e0: inside 1.2*radius -> positive loss and pushes away.
        p_near = torch.tensor(self._unit([1.0, 0.008, 0.004, 0.0]), dtype=torch.float32)
        raw = p_near.clone().detach().requires_grad_(True)
        opt = torch.optim.SGD([raw], lr=0.05)
        l_near, _ = buf.loss(torch.nn.functional.normalize(raw, dim=0).view(1, 4))
        self.assertGreater(float(l_near.item()), 0.0)
        before_d = float(torch.linalg.vector_norm(raw.detach() - torch.from_numpy(z0.mean(0))).item())
        l_near.backward()
        opt.step()
        with torch.no_grad():
            z_after = torch.nn.functional.normalize(raw, dim=0)
        after_d = float(torch.linalg.vector_norm(z_after - torch.from_numpy(z0.mean(0))).item())
        self.assertGreater(after_d, before_d)


class AuxLoaderLazyTest(unittest.TestCase):
    def test_disabled_aux_loader_consumes_no_rng(self):
        cfg = SimpleNamespace(lambda_aux_unknown=0.0)
        torch.manual_seed(123)
        np.random.seed(123)
        s0 = torch.get_rng_state().clone()
        r0 = np.random.get_state()[1].copy()
        loader, ds_aux = _build_aux_unknown_loader(
            "unused.csv", cfg, "product_fine", None, None, 10, torch.device("cpu"))
        self.assertIsNone(loader)
        self.assertIsNone(ds_aux)
        self.assertTrue(torch.equal(s0, torch.get_rng_state()))
        np.testing.assert_array_equal(r0, np.random.get_state()[1])


class _DummyDomainHead(torch.nn.Module):
    def set_alpha(self, alpha):
        self.alpha = alpha


class _DummyModel(torch.nn.Module):
    def __init__(self, return_pre_dropout=True, poison_z=False):
        super().__init__()
        self.fc = torch.nn.Linear(6, 8, bias=False)
        self.bn = torch.nn.BatchNorm1d(8)
        self.drop = torch.nn.Dropout(0.3)
        self.domain_head = _DummyDomainHead()
        self.return_pre_dropout = return_pre_dropout
        self.poison_z = poison_z

    def forward(self, x, batch_id=None):
        pre = torch.nn.functional.normalize(self.bn(self.fc(x)), dim=1)
        if self.poison_z:
            # Make post-dropout z completely orthogonal/shifted to prove aux uses pre-dropout z_consistency.
            z = torch.roll(pre, shifts=1, dims=1)
        else:
            z = torch.nn.functional.normalize(self.drop(pre), dim=1)
        return {
            "z": z,
            "z_consistency": pre if self.return_pre_dropout else None,
            "z_consistency_pre_dropout": self.return_pre_dropout,
        }


class _DummyCriterion(torch.nn.Module):
    def forward(self, out, batch):
        return {"total": out["z"].pow(2).mean()}


class AuxSafetyAndFastSeedTest(unittest.TestCase):
    def test_frozen_bn_preserves_stats_restores_mode_and_flows_grad(self):
        torch.manual_seed(0)
        model = _DummyModel()
        model.train()
        # Warm up BN stats with known data.
        _ = model(torch.randn(8, 6))
        mean0 = model.bn.running_mean.clone()
        var0 = model.bn.running_var.clone()
        cnt0 = model.bn.num_batches_tracked.clone()

        with _frozen_batchnorm_for_aux(model):
            self.assertTrue(model.training)
            self.assertFalse(model.bn.training)
            aux_out = model(torch.randn(8, 6) * 5.0 + 10.0)
            loss = aux_out["z_consistency"].sum()
            loss.backward()

        self.assertTrue(model.bn.training)
        self.assertTrue(torch.equal(mean0, model.bn.running_mean))
        self.assertTrue(torch.equal(var0, model.bn.running_var))
        self.assertTrue(torch.equal(cnt0, model.bn.num_batches_tracked))
        self.assertIsNotNone(model.fc.weight.grad)
        self.assertGreater(float(model.fc.weight.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(model.bn.weight.grad)
        self.assertGreater(float(model.bn.weight.grad.abs().sum().item()), 0.0)

        # Exception inside context still restores training flag.
        with self.assertRaises(RuntimeError):
            with _frozen_batchnorm_for_aux(model):
                self.assertFalse(model.bn.training)
                raise RuntimeError("boom")
        self.assertTrue(model.bn.training)

    def test_train_one_epoch_aux_does_not_contaminate_bn_and_uses_pre_dropout(self):
        from train import train_one_epoch

        torch.manual_seed(7)
        main_batches = [
            {"input": torch.randn(8, 6), "product": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
             "batch": torch.zeros(8, dtype=torch.long)}
            for _ in range(3)
        ]
        # Extreme shifted RJD batch: would wreck BN running stats if BN were not frozen.
        aux_batches = [{"input": torch.randn(4, 6) * 20.0 + 50.0} for _ in range(3)]
        cfg_no = SimpleNamespace(lambda_adv=0.0, lambda_aux_unknown=0.0,
                                 amp_enabled=False, channels_last=False)
        cfg_aux = SimpleNamespace(lambda_adv=0.0, lambda_aux_unknown=0.5,
                                  amp_enabled=False, channels_last=False)

        # Use lr=0 so weight updates match and BN running stats must match bit-for-bit.
        m_ref = _DummyModel(return_pre_dropout=True)
        init_sd = {k: v.clone() for k, v in m_ref.state_dict().items()}
        train_one_epoch(m_ref, main_batches, _DummyCriterion(),
                        torch.optim.SGD(m_ref.parameters(), lr=0.0),
                        torch.device("cpu"), 0, 10, cfg=cfg_no)

        m_aux = _DummyModel(return_pre_dropout=True)
        m_aux.load_state_dict(init_sd)
        buf = _AuxPrototypeBuffer(num_classes=4, target_radius_norm=1.2, capacity=32)
        m_stats = train_one_epoch(m_aux, main_batches, _DummyCriterion(),
                                  torch.optim.SGD(m_aux.parameters(), lr=0.0),
                                  torch.device("cpu"), 0, 10, cfg=cfg_aux,
                                  loader_aux=aux_batches, aux_buffer=buf)
        self.assertTrue(torch.equal(m_ref.bn.running_mean, m_aux.bn.running_mean))
        self.assertTrue(torch.equal(m_ref.bn.running_var, m_aux.bn.running_var))
        self.assertTrue(torch.equal(m_ref.bn.num_batches_tracked, m_aux.bn.num_batches_tracked))
        self.assertIn("aux_radius_norm_d1", m_stats)

        # Verify missing pre-dropout embedding fails loudly.
        m_bad = _DummyModel(return_pre_dropout=False)
        with self.assertRaises(ValueError):
            train_one_epoch(m_bad, main_batches, _DummyCriterion(),
                            torch.optim.SGD(m_bad.parameters(), lr=0.0),
                            torch.device("cpu"), 0, 10, cfg=cfg_aux,
                            loader_aux=aux_batches,
                            aux_buffer=_AuxPrototypeBuffer(num_classes=4))

        # Verify buffer stores pre-dropout z_consistency, not post-dropout z.
        m_check = _DummyModel(return_pre_dropout=True, poison_z=True)
        m_check.load_state_dict(init_sd)
        buf2 = _AuxPrototypeBuffer(num_classes=4, target_radius_norm=1.2, capacity=32)
        train_one_epoch(m_check, main_batches[:1], _DummyCriterion(),
                        torch.optim.SGD(m_check.parameters(), lr=0.0),
                        torch.device("cpu"), 0, 10, cfg=cfg_aux,
                        loader_aux=aux_batches[:1], aux_buffer=buf2)
        stored_c0 = torch.stack(buf2._z[0], dim=0)
        m_eval = _DummyModel(return_pre_dropout=True, poison_z=True)
        m_eval.load_state_dict(init_sd)
        m_eval.train()
        with torch.no_grad():
            ref_pre_c0 = m_eval(main_batches[0]["input"])["z_consistency"][:2]
        self.assertTrue(torch.allclose(stored_c0, ref_pre_c0, atol=1e-6))
        self.assertFalse(torch.allclose(stored_c0, torch.roll(ref_pre_c0, shifts=1, dims=1)))

    def test_seed_dataloaders_in_fast_mode(self):
        from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

        cfg_legacy = SimpleNamespace(seed=42, deterministic=False, seed_dataloaders=False,
                                     dataloader_workers=0, dataloader_pin_memory=False)
        self.assertIsNone(_make_generator(cfg_legacy, 103))
        self.assertNotIn("worker_init_fn", _loader_runtime_kwargs(cfg_legacy, torch.device("cpu")))

        cfg_fast = SimpleNamespace(seed=42, deterministic=False, seed_dataloaders=True,
                                   dataloader_workers=0, dataloader_pin_memory=False)
        g1 = _make_generator(cfg_fast, 103)
        g2 = _make_generator(cfg_fast, 103)
        self.assertIsNotNone(g1)
        kw = _loader_runtime_kwargs(cfg_fast, torch.device("cpu"), generator=_make_generator(cfg_fast, 102))
        self.assertIn("worker_init_fn", kw)
        self.assertIn("generator", kw)

        ds = TensorDataset(torch.arange(20))
        weights = [1.0] * 10 + [0.2] * 10
        s1 = list(DataLoader(ds, batch_size=4,
                             sampler=WeightedRandomSampler(weights, 20, replacement=True, generator=g1),
                             **kw))
        kw2 = _loader_runtime_kwargs(cfg_fast, torch.device("cpu"), generator=_make_generator(cfg_fast, 102))
        s2 = list(DataLoader(ds, batch_size=4,
                             sampler=WeightedRandomSampler(weights, 20, replacement=True, generator=g2),
                             **kw2))
        for b1, b2 in zip(s1, s2):
            self.assertTrue(torch.equal(b1[0], b2[0]))

    def test_lr_warmup_scheduler_and_legacy_equivalence(self):
        p1 = torch.nn.Parameter(torch.zeros(1))
        opt1 = torch.optim.AdamW([p1], lr=3e-4)
        s_legacy = _build_lr_scheduler(opt1, total_epochs=100, warmup_epochs=0)
        self.assertIsInstance(s_legacy, torch.optim.lr_scheduler.CosineAnnealingLR)

        p2 = torch.nn.Parameter(torch.zeros(1))
        opt2 = torch.optim.AdamW([p2], lr=3e-4)
        s_warm = _build_lr_scheduler(opt2, total_epochs=100, warmup_epochs=5)
        lrs = []
        for _ in range(7):
            lrs.append(opt2.param_groups[0]["lr"])
            s_warm.step()
        expected_first5 = [3e-4 * (i + 1) / 5.0 for i in range(5)]
        for got, exp in zip(lrs[:5], expected_first5):
            self.assertAlmostEqual(got, exp, places=10)
        self.assertAlmostEqual(lrs[5], 3e-4, places=10)
        self.assertLess(lrs[6], lrs[5])
        with self.assertRaises(ValueError):
            _build_lr_scheduler(opt2, total_epochs=5, warmup_epochs=5)


class TrainEpochIntegrationTest(unittest.TestCase):
    def test_train_one_epoch_with_and_without_aux(self):
        from torch.utils.data import DataLoader, TensorDataset
        from train import train_one_epoch

        torch.manual_seed(0)
        # Build simple list-of-dicts loader inputs compatible with default collate.
        main_batches = [
            {"input": torch.randn(8, 6), "product": torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
             "batch": torch.zeros(8, dtype=torch.long)}
            for _ in range(3)
        ]
        aux_batches = [{"input": torch.randn(4, 6)} for _ in range(3)]
        aux_loader = aux_batches

        cfg = SimpleNamespace(lambda_adv=0.0, lambda_aux_unknown=0.5,
                              amp_enabled=False, channels_last=False)
        model = _DummyModel()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        m_with = train_one_epoch(
            model, main_batches, _DummyCriterion(), opt, torch.device("cpu"), 0, 10,
            cfg=cfg, scaler=None, loader_aux=aux_loader,
            aux_buffer=_AuxPrototypeBuffer(num_classes=4, target_radius_norm=1.2, capacity=32))
        self.assertIn("aux_unknown", m_with)
        self.assertTrue(np.isfinite(m_with["total"]))

        model2 = _DummyModel()
        opt2 = torch.optim.SGD(model2.parameters(), lr=0.01)
        m_without = train_one_epoch(
            model2, main_batches, _DummyCriterion(), opt2, torch.device("cpu"), 0, 10,
            cfg=cfg, scaler=None)
        self.assertNotIn("aux_unknown", m_without)


if __name__ == "__main__":
    unittest.main()
