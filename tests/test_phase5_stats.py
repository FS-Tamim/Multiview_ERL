"""Phase 5 tests: bootstrap, Friedman, Holm-Wilcoxon, rank agreement, aggregation (synthetic data only)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.evaluation import aggregate, io_schema, stats  # noqa: E402
from src.evaluation.metrics import accuracy, detection_auroc  # noqa: E402


class TestStats(unittest.TestCase):
    def test_holm_known_values(self):
        np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(stats.holm([0.5]), [0.5])

    def test_min_p_matches_plan(self):
        self.assertAlmostEqual(stats.min_wilcoxon_p(8), 0.0078125)
        self.assertAlmostEqual(stats.min_wilcoxon_p(6), 0.03125)

    def test_holm_wilcoxon_and_cap(self):
        vals = {"A": np.arange(8) + 1.0, "B": np.arange(8) + 0.5, "C": np.arange(8) + 1.0}
        rows = stats.holm_wilcoxon(vals, [("A", "B"), ("A", "C")])
        self.assertAlmostEqual(rows[0]["p"], 0.0078125)     # A beats B on all 8 datasets
        self.assertEqual(rows[1]["p"], 1.0)
        self.assertEqual(rows[0]["wins_A"], 8)
        with self.assertRaises(ValueError):
            stats.holm_wilcoxon(vals, [("A", "B")] * 7)
        with self.assertRaises(ValueError):
            stats.holm_wilcoxon(vals, [])

    def test_friedman(self):
        rng = np.random.default_rng(0)
        t = rng.random((8, 4))
        t[:, 0] += 2
        out = stats.friedman(t)
        self.assertLess(out["p"], 0.05)
        self.assertEqual(int(np.argmax(out["mean_ranks"])), 0)

    def test_rank_agreement(self):
        r = stats.rank_agreement([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertAlmostEqual(r["kendall_tau"], 1.0)
        self.assertAlmostEqual(stats.rank_agreement([1, 2, 3, 4], [4, 3, 2, 1])["spearman_rho"], -1.0)

    def test_paired_bootstrap(self):
        rng = np.random.default_rng(1)
        runs_a, runs_b = [], []
        for _ in range(3):
            y = rng.integers(0, 3, 300)
            good = np.eye(3)[y] * 0.9 + 0.1 / 3
            bad = np.full((300, 3), 1 / 3)
            runs_a.append({"y": y, "probs": good})
            runs_b.append({"y": y, "probs": bad})
        acc = lambda r, i: accuracy(r["probs"][i], r["y"][i])  # noqa: E731
        out = stats.paired_bootstrap(acc, runs_a, runs_b, n_boot=200)
        self.assertGreater(out["ci_low"], 0.4)
        self.assertLessEqual(out["ci_low"], out["estimate"])
        self.assertLessEqual(out["estimate"], out["ci_high"])
        with self.assertRaises(ValueError):
            stats.paired_bootstrap(acc, runs_a, runs_b[:2])


class TestAggregate(unittest.TestCase):
    def test_collect_missing_and_pairing(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 3, 40)
        with tempfile.TemporaryDirectory() as d:
            for m in ("TMC", "B1"):
                for s in (42, 123):
                    per = {}
                    for t in ("clean", "P1_r0.3"):
                        p = rng.dirichlet(np.ones(3), 40)
                        per[t] = {"probs": p, "score": rng.random(40), "mask": rng.random(40) < 0.3}
                    io_schema.save_run(Path(d), dataset="DS1", method=m, arm="optuna50", split_seed=s,
                                       train_seed=0, hparams={}, training={}, y_test=y, test_idx=np.arange(40),
                                       per_set=per, metrics={t: {"acc": 0.5, "auroc_corrupted": None} for t in per})
            df = aggregate.collect([Path(d)])
            self.assertEqual(len(df), 2 * 2 * 2)
            miss = aggregate.missing_cells(df, ["DS1"], {"optuna50": ["TMC", "B1", "RCML"]}, [42, 123], [0],
                                           ["clean", "P1_r0.3"])
            self.assertEqual(len(miss), 4)                        # RCML x 2 splits x 2 test sets
            self.assertTrue(all(c[1] == "RCML" for c in miss))
            runs = aggregate.load_paired_runs(df, "DS1", "TMC", "optuna50", "P1_r0.3")
            self.assertEqual([r["split_seed"] for r in runs], [42, 123])
            auroc = lambda r, i: detection_auroc(r["score"][i], r["mask"][i])  # noqa: E731
            self.assertIsNotNone(auroc(runs[0], np.arange(40)))


if __name__ == "__main__":
    unittest.main()
