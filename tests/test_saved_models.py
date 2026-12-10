"""Saved-model round trip: weights + hparams saved as run_pilot.py does reload to identical predictions."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.data.scalers import TrainOnlyScaler  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.baselines.view_mlp import PerViewCE  # noqa: E402
from src.models.saved import load_model, load_scaler  # noqa: E402
from src.models.train import predict  # noqa: E402

DIMS, K = [6, 3, 5], 4


class TestSaved(unittest.TestCase):
    def _save(self, d, method, model, hp):
        p = Path(d) / f"{method}.pt"
        torch.save({"state_dict": model.state_dict(), "method": method, "hparams": hp, "view_dims": DIMS,
                    "n_classes": K}, p)
        return p

    def test_round_trip(self):
        rng = np.random.default_rng(0)
        X = [rng.normal(size=(20, d)).astype(np.float32) for d in DIMS]
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as d:
            for m in ("TMC", "RCML", "B1", "B2-Concat"):
                hp = {"hidden_layers": 1, "width": 64, "dropout": 0.0}
                torch.manual_seed(1)
                model = registry.build(m, DIMS, K, hp).eval()
                p = self._save(d, m, model, hp)
                re, info = load_model(p)
                np.testing.assert_allclose(predict(model, X, dev)["probs"], predict(re, X, dev)["probs"])
                self.assertEqual(info["method"], m)
            aux = PerViewCE(DIMS, K, 1, 128).eval()
            p = self._save(d, "P4-aux (PerViewCE 1x128, seed 100)", aux, {})
            re, _ = load_model(p)
            np.testing.assert_allclose(predict(aux, X, dev)["per_view_raw"], predict(re, X, dev)["per_view_raw"])
            sc = TrainOnlyScaler("standard").fit(X, np.arange(10))
            np.savez(Path(d) / "s.npz", kind="standard", train_idx=np.arange(10),
                     **{f"offset_{i}": o for i, o in enumerate(sc.offsets_)},
                     **{f"scale_{i}": c for i, c in enumerate(sc.scales_)})
            for a, b in zip(sc.transform(X), load_scaler(Path(d) / "s.npz").transform(X)):
                np.testing.assert_allclose(a, b)


if __name__ == "__main__":
    unittest.main()
