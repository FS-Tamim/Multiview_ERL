"""P2.1 tests: train-only scalers, P1-P4 conflict protocols (no leakage), Liu 2D."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.data.scalers import TrainOnlyScaler  # noqa: E402
from src.data.splits import make_stratified_split  # noqa: E402
from src.diagnostics.liu_2d import liu_2d, opinions  # noqa: E402
from src.protocols.conflict import apply_protocol, p4_select  # noqa: E402


def _toy(n=500, k=5, dims=(8, 3, 6), seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(k), n // k)
    views = [rng.normal(loc=y[:, None], scale=1.0, size=(n, d)).astype(np.float32) for d in dims]
    return views, y


class TestScalers(unittest.TestCase):
    def setUp(self):
        self.views, self.y = _toy()
        self.sp = make_stratified_split(self.y, seed=42)

    def test_fit_uses_train_only(self):
        for kind in ("standard", "minmax"):
            s1 = TrainOnlyScaler(kind).fit(self.views, self.sp.train)
            poisoned = [v.copy() for v in self.views]
            held_out = np.concatenate([self.sp.val_tune, self.sp.val_cal, self.sp.test])
            for v in poisoned:
                v[held_out] = 1e6
            s2 = TrainOnlyScaler(kind).fit(poisoned, self.sp.train)
            for a, b in zip(s1.offsets_ + s1.scales_, s2.offsets_ + s2.scales_):
                np.testing.assert_allclose(a, b)
            self.assertEqual(s1.n_fit_, len(self.sp.train))

    def test_train_statistics(self):
        z = TrainOnlyScaler("standard").fit_transform(self.views, self.sp.train)
        for v in z:
            np.testing.assert_allclose(v[self.sp.train].mean(0), 0, atol=1e-5)
            np.testing.assert_allclose(v[self.sp.train].std(0), 1, atol=1e-4)
        m = TrainOnlyScaler("minmax").fit_transform(self.views, self.sp.train)
        for v in m:
            self.assertAlmostEqual(float(v[self.sp.train].min()), 0.0, places=5)
            self.assertAlmostEqual(float(v[self.sp.train].max()), 1.0, places=5)

    def test_constant_feature(self):
        views = [np.ones((10, 2), dtype=np.float32)]
        out = TrainOnlyScaler("standard").fit_transform(views, np.arange(10))
        self.assertTrue(np.all(np.isfinite(out[0])))


class TestProtocols(unittest.TestCase):
    def setUp(self):
        views, y = _toy()
        sp = make_stratified_split(y, seed=123)
        self.y_test = y[sp.test]
        self.Xt = [v[sp.test] for v in views]
        self.K = 5

    def _check_common(self, r, rate):
        n = len(self.y_test)
        self.assertEqual(int(r.mask.sum()), int(round(rate * n)))
        changed = np.zeros(n, dtype=bool)
        for v in range(len(self.Xt)):
            diff = np.any(r.views[v] != self.Xt[v], axis=1)
            self.assertTrue(np.all(diff <= (r.view_star == v)), "only view v* may change")
            changed |= diff
        self.assertTrue(np.all(changed <= r.mask))
        self.assertTrue(np.all(r.view_star[~r.mask] == -1))

    def test_inputs_not_modified(self):
        before = [v.copy() for v in self.Xt]
        for p in ("P1", "P2", "P3"):
            apply_protocol(self.Xt, self.y_test, p, 0.5, seed=1, sigma=1.0, n_classes=self.K)
        for a, b in zip(before, self.Xt):
            np.testing.assert_array_equal(a, b)

    def test_p1_first_test_sample_of_next_class(self):
        r = apply_protocol(self.Xt, self.y_test, "P1", 0.3, seed=7, n_classes=self.K)
        self._check_common(r, 0.3)
        for p in np.flatnonzero(r.mask):
            target = (self.y_test[p] + 1) % self.K
            d = r.donor_pos[p]
            self.assertEqual(d, np.flatnonzero(self.y_test == target)[0])
            v = r.view_star[p]
            np.testing.assert_array_equal(r.views[v][p], self.Xt[v][d])

    def test_p2_random_other_class(self):
        r = apply_protocol(self.Xt, self.y_test, "P2", 0.5, seed=3, n_classes=self.K)
        self._check_common(r, 0.5)
        sel = np.flatnonzero(r.mask)
        self.assertTrue(np.all(self.y_test[r.donor_pos[sel]] != self.y_test[sel]))
        self.assertGreater(len(np.unique(r.donor_pos[sel])), 1)  # not a fixed prototype

    def test_p3_noise_scale(self):
        r = apply_protocol(self.Xt, self.y_test, "P3", 0.5, seed=5, sigma=2.0, n_classes=self.K)
        self._check_common(r, 0.5)
        deltas = np.concatenate([(r.views[r.view_star[p]][p] - self.Xt[r.view_star[p]][p])
                                 for p in np.flatnonzero(r.mask)])
        self.assertAlmostEqual(float(deltas.std()), 2.0, delta=0.15)
        with self.assertRaises(ValueError):
            apply_protocol(self.Xt, self.y_test, "P3", 0.1, seed=5)

    def test_deterministic(self):
        a = apply_protocol(self.Xt, self.y_test, "P2", 0.3, seed=11)
        b = apply_protocol(self.Xt, self.y_test, "P2", 0.3, seed=11)
        np.testing.assert_array_equal(a.mask, b.mask)
        for x, z in zip(a.views, b.views):
            np.testing.assert_array_equal(x, z)

    def test_p4_selector(self):
        preds = np.array([[1, 1, 1], [1, 2, 1], [0, 0, 3], [4, 4, 4]])
        out = p4_select(preds)
        np.testing.assert_array_equal(out["mask"], [False, True, True, False])
        self.assertTrue(out["qualifies"])
        with self.assertRaises(ValueError):
            p4_select(preds, aux_seed=0)  # B1 train seed


class TestLiu2D(unittest.TestCase):
    def test_agreeing_vs_conflicting(self):
        e_a = np.array([[100.0, 0, 0]])
        e_b = np.array([[0, 100.0, 0]])
        same = liu_2d([e_a, e_a])
        diff = liu_2d([e_a, e_b])
        self.assertLess(same["m_empty_mean"][0], 0.1)
        self.assertGreater(diff["m_empty_mean"][0], 0.9)
        self.assertAlmostEqual(same["difbetp_mean"][0], 0.0)
        self.assertGreater(diff["difbetp_mean"][0], 0.9)

    def test_vacuous_opinion_no_conflict(self):
        b, u = opinions(np.zeros((1, 4)))
        self.assertAlmostEqual(float(u[0]), 1.0)
        out = liu_2d([np.zeros((1, 4)), np.array([[50.0, 0, 0, 0]])])
        self.assertAlmostEqual(float(out["m_empty_max"][0]), 0.0)


if __name__ == "__main__":
    unittest.main()
