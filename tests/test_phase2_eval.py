"""P2.3 tests: metrics, JSON + .npz schema, probes 1-3, model registry, Optuna wrapper."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.diagnostics import probes  # noqa: E402
from src.evaluation import io_schema, metrics  # noqa: E402
from src.models import registry  # noqa: E402
from src.utils.env import load_all_configs  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_perfect_and_uniform(self):
        y = np.array([0, 1, 2, 1])
        perfect = np.eye(3)[y]
        self.assertEqual(metrics.accuracy(perfect, y), 1.0)
        self.assertAlmostEqual(metrics.brier(perfect, y), 0.0)
        self.assertAlmostEqual(metrics.ece(perfect, y), 0.0)
        uni = np.full((4, 3), 1 / 3)
        self.assertAlmostEqual(metrics.nll(uni, y), np.log(3))
        self.assertAlmostEqual(metrics.brier(uni, y), 2 / 3)

    def test_ece_known_value(self):
        # 10 samples at confidence 0.9, 6 correct -> |0.6 - 0.9| = 0.3
        probs = np.tile([0.9, 0.1], (10, 1))
        y = np.array([0] * 6 + [1] * 4)
        self.assertAlmostEqual(metrics.ece(probs, y), 0.3)

    def test_selective_risk_and_aurc(self):
        y = np.zeros(10, dtype=int)
        probs = np.tile([0.9, 0.1], (10, 1))
        probs[8:] = [0.1, 0.9]                 # last two wrong
        good = np.arange(10, dtype=float)      # wrong samples most uncertain
        bad = -good                            # wrong samples least uncertain
        self.assertEqual(metrics.selective_risk(probs, y, good, 0.8), 0.0)
        self.assertEqual(metrics.selective_risk(probs, y, bad, 0.8), 2 / 8)
        self.assertLess(metrics.aurc(probs, y, good), metrics.aurc(probs, y, bad))
        self.assertEqual(metrics.detection_auroc(good, probs.argmax(1) != y), 1.0)
        self.assertIsNone(metrics.detection_auroc(good, np.zeros(10, bool)))


class TestSchema(unittest.TestCase):
    def _per_set(self, n=6, K=3):
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(K), n)
        return {"clean": {"probs": p, "score": rng.random(n), "mask": np.zeros(n, bool)},
                "P1_r0.3": {"probs": p, "score": rng.random(n), "mask": rng.random(n) < 0.3}}

    def test_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            per_set = self._per_set()
            y = np.array([0, 1, 2, 0, 1, 2])
            j, n = io_schema.save_run(Path(d), dataset="DS1", method="TMC", arm="optuna50", split_seed=42,
                                      train_seed=0, hparams={"lr": 1e-3}, training={"best_epoch": 3},
                                      y_test=y, test_idx=np.arange(6), per_set=per_set,
                                      metrics={t: {"acc": 0.5} for t in per_set})
            s = io_schema.validate_run(j, n)
            self.assertEqual(s["test_sets"], ["P1_r0.3", "clean"])
            self.assertTrue(j.name.startswith("DS1__TMC__optuna50__split42__train0"))
            # corrupt the npz -> validation must fail
            z = dict(np.load(n))
            del z["P1_r0.3__score"]
            np.savez(n, **z)
            with self.assertRaises(ValueError):
                io_schema.validate_run(j, n)

    def test_bad_arm(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            io_schema.save_run(Path(d), dataset="DS1", method="TMC", arm="whatever", split_seed=42, train_seed=0,
                               hparams={}, training={}, y_test=np.zeros(1), test_idx=np.zeros(1), per_set={},
                               metrics={})


class TestProbes(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.V, self.n, self.K = 4, 50, 3
        self.ev = rng.gamma(2.0, 3.0, size=(self.V, self.n, self.K))
        self.y = rng.integers(0, self.K, self.n)

    def test_probe1(self):
        vs = np.full(self.n, -1)
        vs[:10] = 1
        ev_c = self.ev.copy()
        ev_c[1, :10] *= 2
        fused = self.ev.sum(0)
        out = probes.probe1_evidence_scale(self.ev, ev_c, fused, fused, vs)
        self.assertEqual(set(out["per_view"]), {1})
        self.assertGreater(out["per_view"][1], 1.5)
        self.assertIn("EXPLORATORY", out["label"])

    def test_probe2(self):
        out = probes.probe2_conflict_spread(self.ev)
        self.assertEqual(out["n_pairs"], 6)
        self.assertTrue(0 <= out["C_median"] <= out["C_p95"] <= out["C_max"] < 1)
        self.assertEqual(out["per_sample_C_max"].shape, (self.n,))

    def test_fusion_rules(self):
        for rule in probes.EVIDENTIAL_RULES:
            fe = probes.fuse_evidential(self.ev, rule)
            self.assertEqual(fe.shape, (self.n, self.K))
            self.assertTrue(np.all(fe >= -1e-9))
        np.testing.assert_allclose(probes.fuse_evidential(self.ev, "Cumulative"), self.ev.sum(0))
        p = self.ev / self.ev.sum(-1, keepdims=True)
        for rule in probes.SOFTMAX_RULES:
            np.testing.assert_allclose(probes.fuse_softmax(p, rule).sum(1), 1.0)

    def test_probe3_mask_respects_view_subset(self):
        vs = np.full(self.n, -1)
        vs[:10] = 3            # corrupted view is the 4th view
        p = self.ev / self.ev.sum(-1, keepdims=True)
        rows = probes.probe3_fusion_isolation({"P1": self.ev}, {"P1": p}, self.y, {"P1": vs}, [2, 4])
        n_by_v = {r["n_views"]: r["n_corrupted"] for r in rows}
        self.assertEqual(n_by_v, {2: 0, 4: 10})
        self.assertEqual(len(rows), 2 * (len(probes.EVIDENTIAL_RULES) + len(probes.SOFTMAX_RULES)))


class TestRegistryAndOptuna(unittest.TestCase):
    def test_build_all(self):
        for m in registry.TRAINED_METHODS:
            model = registry.build(m, [5, 3], 4, {"hidden_layers": 1, "width": 8, "dropout": 0.0})
            vo, fo = model([torch.randn(2, 5), torch.randn(2, 3)])
            self.assertEqual(fo.shape, (2, 4))
        for m in registry.EVIDENTIAL:
            hp = registry.authors_defaults(m)
            self.assertIn("lr", hp)
            registry.build(m, [5, 3], 4, hp)

    def test_optuna_two_trials(self):
        from src.tuning.optuna_search import tune
        cfg = load_all_configs(EXP_ROOT)["search_space"]
        rng = np.random.default_rng(0)
        y = rng.integers(0, 3, 120)
        views = [(rng.normal(size=(120, d)) + y[:, None]).astype(np.float32) for d in (4, 3)]
        part = {"train": ([v[:80] for v in views], y[:80]), "val_tune": ([v[80:] for v in views], y[80:])}
        with tempfile.TemporaryDirectory() as d:
            res = tune("RCML", part, [4, 3], 3, cfg, device=torch.device("cpu"), n_trials=2, max_epochs=5,
                       out_path=Path(d) / "s.json")
            self.assertEqual(len(res["trials"]), 2)
            self.assertIn("gamma", res["best_hparams"])
            self.assertNotIn("evidential_lambda", res["best_hparams"])
            self.assertTrue(json.loads((Path(d) / "s.json").read_text())["best_value"] > 0)


if __name__ == "__main__":
    unittest.main()
