"""End-to-end test of phases/phase_2_pilot_ds1/run_pilot.py on SYNTHETIC data (no real test split touched)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.data.loaders import MultiViewDataset  # noqa: E402
from src.data.splits import make_stratified_split  # noqa: E402
from src.evaluation.io_schema import validate_run  # noqa: E402
from src.models.registry import TRAINED_METHODS  # noqa: E402

RUNNER = EXP_ROOT / "phases" / "phase_2_pilot_ds1" / "run_pilot.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_pilot", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic():
    rng = np.random.default_rng(0)
    n, K, dims = 300, 4, [6, 3, 5]
    y = np.repeat(np.arange(K), n // K)
    views = [(rng.normal(size=(n, d)) + y[:, None] * 0.7).astype(np.float32) for d in dims]
    fields = MultiViewDataset.__dataclass_fields__
    kwargs = {"ds_id": "DS1", "views": views, "y": y}
    for f in fields:
        if f not in kwargs:
            kwargs[f] = None
    return MultiViewDataset(**{k: v for k, v in kwargs.items() if k in fields})


class TestPilotRunner(unittest.TestCase):
    def test_guard_blocks_unfrozen(self):
        run = _load_runner()
        with self.assertRaises(SystemExit):
            run.check_freeze({"preregistration": {"status": "PENDING_MENTOR_FREEZE"}}, allow_unfrozen=False)
        self.assertEqual(run.check_freeze({"preregistration": {"status": "FROZEN"}}, False), "FROZEN")

    def test_probe4_subsample_nested_and_stratified(self):
        run = _load_runner()
        y = np.repeat(np.arange(4), 50)
        train = np.arange(0, 200, 2)              # 25 per class
        a = run.subsample_train(train, y, 0.25, 42)
        b = run.subsample_train(train, y, 0.5, 42)
        self.assertTrue(set(a) <= set(b) <= set(train))
        self.assertEqual(np.bincount(y[a]).tolist(), [6, 6, 6, 6])
        self.assertEqual(np.bincount(y[b]).tolist(), [12, 12, 12, 12])
        np.testing.assert_array_equal(run.subsample_train(train, y, 1.0, 42), train)

    def test_end_to_end_synthetic(self):
        run = _load_runner()
        ds = _synthetic()
        hp = {"lr": 5e-3, "weight_decay": 1e-5, "dropout": 0.0, "hidden_layers": 1, "width": 16}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tdir = d / "tuning"
            tdir.mkdir()
            for m in TRAINED_METHODS:
                h = dict(hp, **({"dropout": 0.2} if m == "B2-MCD" else {}))
                (tdir / f"DS1__{m}__optuna.json").write_text(json.dumps({"best_hparams": h}))
            fake_defaults = run.registry.authors_defaults

            def short_defaults(m, dataset="DS1"):
                h = fake_defaults(m, dataset)
                h["epochs"] = 3                     # keep the test fast
                return h

            argv = ["run_pilot.py", "--dataset", "DS1", "--split-seeds", "42", "--train-seeds", "0",
                    "--tuning-dir", str(tdir), "--out-dir", str(d / "runs"), "--allow-unfrozen"]
            with mock.patch.object(run, "load_multiview_dataset", lambda *a, **k: ds), \
                 mock.patch.object(run, "load_dataset_splits",
                                   lambda *a, **k: make_stratified_split(ds.y, seed=42)), \
                 mock.patch.object(run.registry, "authors_defaults", short_defaults), \
                 mock.patch.dict(run.__dict__, {"B3_MEMBERS": 2}), \
                 mock.patch.object(sys, "argv", argv):
                self.assertEqual(run.main(), 0)
            out = d / "runs" / "DS1_UNFROZEN"
            jsons = sorted(out.glob("*.json"))
            methods = {(p.name.split("__")[1], p.name.split("__")[2]) for p in jsons}
            expected = {(m, "optuna50") for m in list(TRAINED_METHODS) + ["B1-PV", "B3", "B4", "B5"]}
            expected |= {(m, "defaults") for m in ("TMC", "ETMC", "RCML", "DBF", "TMUR")}
            self.assertEqual(methods, expected)                   # 12 + 5 = 17 runs
            for j in jsons:
                s = validate_run(j, j.with_suffix(".npz"))
                self.assertEqual(s["freeze_status"], "UNFROZEN")
                self.assertEqual(len(s["test_sets"]), 1 + 6 + 15 + 1)   # clean, P1/P2 x3, P3 3x5, P4
            self.assertTrue(any((out / "probe3").glob("*.json")))

            # Probe 4: 50% train fraction, tuned arm only, B-family subset for speed
            argv4 = argv + ["--arms", "optuna50", "--train-fraction", "0.5", "--methods", "TMC", "B1"]
            with mock.patch.object(run, "load_multiview_dataset", lambda *a, **k: ds), \
                 mock.patch.object(run, "load_dataset_splits",
                                   lambda *a, **k: make_stratified_split(ds.y, seed=42)), \
                 mock.patch.object(sys, "argv", argv4):
                self.assertEqual(run.main(), 0)
            p4 = sorted((out / "probe4_frac0.5").glob("*.json"))
            self.assertEqual({p.name.split("__")[1] for p in p4}, {"TMC", "B1"})
            s = validate_run(p4[0], p4[0].with_suffix(".npz"))
            self.assertEqual(s["train_fraction"], 0.5)
            per_class = np.bincount(ds.y[make_stratified_split(ds.y, seed=42).train])
            self.assertEqual(s["n_train"], int(sum(round(0.5 * c) for c in per_class)))   # stratified half


if __name__ == "__main__":
    unittest.main()
