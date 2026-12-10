"""Phase 5 synthesis tests on SYNTHETIC runs (no real results): refusal rules, RQ pipeline, exploratory tables."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.evaluation import aggregate, io_schema, synthesis  # noqa: E402
from src.evaluation.metrics import all_metrics  # noqa: E402
from src.utils.env import load_all_configs  # noqa: E402

DATASETS = [f"DS{i}" for i in range(1, 7)]
SETS = ["clean", "P1_r0.3", "P2_r0.3"]
QUALITY = {"A": 0.9, "B": 0.6, "C": 0.75}      # A best, B worst


def _write_runs(root: Path, commit: str = "abc1234") -> None:
    rng = np.random.default_rng(0)
    K, n = 3, 120
    for ds in DATASETS:
        d = root / ds
        y = rng.integers(0, K, n)
        for s in (42, 123, 999):
            for t in (0, 1, 2):
                masks = {T: (rng.random(n) < 0.3) if T != "clean" else np.zeros(n, bool) for T in SETS}
                for m, q in QUALITY.items():
                    per, mets = {}, {}
                    for T in SETS:
                        hit = rng.random(n) < q
                        pred = np.where(hit, y, (y + 1) % K)
                        p = np.full((n, K), 0.1)
                        p[np.arange(n), pred] = 0.8
                        score = rng.random(n) + q * masks[T]          # better methods flag corruption more
                        per[T] = {"probs": p, "score": score, "mask": masks[T]}
                        mets[T] = all_metrics(p, y, score, None if T == "clean" else masks[T])
                    explo = {"label": synthesis.EXPLORATORY,
                             "liu_2d": {T: {"m_empty_mean": 0.1, "difbetp_mean": 0.2} for T in SETS},
                             "probe1": {"P1_r0.3": {"label": "x", "per_view": {0: 1.1}, "fused": 0.9}},
                             "probe2": {"clean": {"label": "x", "C_median": 0.3}}}
                    io_schema.save_run(d, dataset=ds, method=m, arm="optuna50", split_seed=s, train_seed=t,
                                       hparams={}, training={}, y_test=y, test_idx=np.arange(n), per_set=per,
                                       metrics=mets, git_commit=commit,
                                       extra_json={"freeze_status": "FROZEN", "exploratory": explo})


def _prereg() -> dict:
    p = copy.deepcopy(load_all_configs(EXP_ROOT)["preregistration"])
    p["status"] = "FROZEN"
    p["preregistered_holm_pairs"]["RQ2_conflict"] = [["A", "B"], ["A", "C"]]
    p["confirmatory_endpoints"]["RQ2_conflict"]["test_sets"] = ["P1_r0.3", "P2_r0.3"]
    p["confirmatory_endpoints"]["RQ3_p1_vs_p2"].update(p1_set="P1_r0.3", p2_set="P2_r0.3", methods=["A", "B", "C"])
    p["frozen_hypotheses_margins"]["H3_kendall_tau_threshold"] = 0.5
    return p


class TestSynthesis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        _write_runs(cls.root)
        cls.df = aggregate.collect([cls.root / d for d in DATASETS])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_expected_grid(self):
        sets = synthesis.expected_test_sets(load_all_configs(EXP_ROOT)["protocols"])
        self.assertEqual(len(sets), 1 + 6 + 15 + 1)
        self.assertEqual(len(synthesis.methods_by_arm()["optuna50"]), 12)

    def test_integrity(self):
        rep = synthesis.integrity_report(self.df)
        self.assertTrue(rep["all_frozen"] and rep["single_known_commit"])

    def test_refuses_unfrozen_endpoints_and_pairs(self):
        cfg = load_all_configs(EXP_ROOT)["preregistration"]          # the real, unfrozen template
        for rq in ("RQ1_clean", "RQ2_conflict", "RQ4_risk_80", "RQ3_p1_vs_p2"):
            with self.assertRaises(ValueError):
                synthesis.frozen_endpoint(cfg, rq)
        with self.assertRaises(ValueError):
            synthesis.frozen_pairs(cfg, "RQ2_conflict")

    def test_rq2_pipeline(self):
        res = synthesis.confirmatory_rq(self.df, _prereg(), "RQ2_conflict", DATASETS, n_boot=50,
                                        margin=("non_inferiority", 0.02))
        a_vs_b = res["holm_wilcoxon"][0]
        self.assertEqual(a_vs_b["wins_A"], 6)                          # A > B on every dataset by construction
        self.assertAlmostEqual(a_vs_b["p"], 0.03125)                   # exact min p for 6 datasets
        self.assertIn("friedman", res)
        b = a_vs_b["bootstrap"]["DS1"]
        self.assertLessEqual(b["ci_low"], b["estimate"])
        self.assertTrue(b["within_margin"])
        # table value equals the mean of the stored per-run metrics
        sub = self.df[(self.df.dataset == "DS1") & (self.df.method == "A") & self.df.test_set.isin(["P1_r0.3", "P2_r0.3"])]
        self.assertAlmostEqual(res["per_dataset"]["DS1"]["A"], sub.auroc_corrupted.mean())

    def test_bootstrap_point_matches_table(self):
        p = _prereg()
        res = synthesis.confirmatory_rq(self.df, p, "RQ2_conflict", DATASETS[:1], n_boot=10)
        est = res["holm_wilcoxon"][0]["bootstrap"]["DS1"]["estimate"]
        tab = res["per_dataset"]["DS1"]
        self.assertAlmostEqual(est, tab["A"] - tab["B"], places=5)

    def test_missing_cell_raises(self):
        with self.assertRaises(ValueError):
            synthesis.per_dataset_values(self.df, ["A", "Z"], "acc", ["clean"], "optuna50", DATASETS)

    def test_rq3(self):
        r = synthesis.rq3_rank_agreement(self.df, _prereg(), DATASETS)
        self.assertEqual(set(r["per_dataset"]), set(DATASETS))
        self.assertIn("kendall_tau", r["per_dataset"]["DS1"])

    def test_margin_check(self):
        self.assertTrue(synthesis.margin_check(-0.01, 0.01, 0.02, "equivalence", 1))
        self.assertFalse(synthesis.margin_check(-0.03, 0.01, 0.02, "equivalence", 1))
        self.assertTrue(synthesis.margin_check(-0.01, 0.05, 0.02, "non_inferiority", 1))
        self.assertTrue(synthesis.margin_check(-0.05, 0.01, 0.02, "non_inferiority", -1))

    def test_split_member(self):
        self.assertEqual(synthesis.split_member("TMC@defaults", "optuna50"), ("TMC", "defaults"))
        self.assertEqual(synthesis.split_member("B1", "optuna50"), ("B1", "optuna50"))

    def test_exploratory_tables(self):
        t = synthesis.exploratory_tables([self.root / "DS1"])
        self.assertEqual(len(t["liu_2d"]), 3 * 9 * len(SETS))
        self.assertTrue((t["liu_2d"].label == synthesis.EXPLORATORY).all())
        self.assertIn("view0", t["probe1"])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "probe3").mkdir()
            row = {"label": "x", "rule": "Dempster", "heads": "TMC heads", "n_views": 2, "test_set": "clean", "acc": 0.9}
            (Path(d) / "probe3" / "DS1__probe3__split123__train2.json").write_text(
                json.dumps({"label": "x", "dataset": "DS1", "rows": [row]}))
            p3 = synthesis.exploratory_tables([Path(d)])["probe3"]
            self.assertEqual((int(p3.split_seed[0]), int(p3.train_seed[0]), p3.rule[0]), (123, 2, "Dempster"))

    def test_aggregate_script_fails_on_missing(self):
        spec = importlib.util.spec_from_file_location(
            "agg", EXP_ROOT / "phases" / "phase_5_statistical_synthesis" / "aggregate_logs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as out:
            rc = mod.main(["--datasets", "DS1", "--runs-dir", str(self.root), "--out-dir", out])
            self.assertEqual(rc, 1)                                     # only 3 of 12 methods, 3 of 24 sets
            rep = json.loads((Path(out) / "integrity_report.json").read_text())
            self.assertGreater(rep["n_missing_cells"], 0)
            self.assertTrue(rep["all_frozen"])


if __name__ == "__main__":
    unittest.main()
