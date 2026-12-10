"""Reload models saved by run_pilot.py (no retraining needed).

Files in <runs dir>/<DS>[_UNFROZEN]/models/:
  <DS>__<method>__<arm>__split<s>__train<t>.pt      trained model (B3 members: method = B3-member<m>)
  <DS>__<arm>__split<s>__scaler.npz                 train-only scaler for that split / arm
  <DS>__<arm>__split<s>__p4_aux.pt                  P4 auxiliary per-view selector (seed 100)
Post-hoc methods reuse B1: B1-PV / B4 / B5 settings (T, T_per_view, qhat) are in the run JSON "training" field.

Example:
    model, info = load_model(".../DS1__TMC__optuna50__split42__train0.pt")
    scaler = load_scaler(".../DS1__optuna50__split42__scaler.npz")
    out = predict(model, scaler.transform(raw_views), torch.device("cpu"))
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.data.scalers import TrainOnlyScaler
from src.models import registry
from src.models.baselines.view_mlp import PerViewCE


def load_model(path: str | Path, device: str = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    method = ck["method"]
    if method.startswith("P4-aux"):
        sd = ck["state_dict"]
        model = PerViewCE(ck["view_dims"], ck["n_classes"], hidden_layers=1, width=128)
    else:
        model = registry.build(method, ck["view_dims"], ck["n_classes"], ck["hparams"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, {k: v for k, v in ck.items() if k != "state_dict"}


def load_scaler(path: str | Path) -> TrainOnlyScaler:
    z = np.load(path)
    n = len([k for k in z.files if k.startswith("offset_")])
    s = TrainOnlyScaler(str(z["kind"]))
    s.offsets_ = [z[f"offset_{i}"] for i in range(n)]
    s.scales_ = [z[f"scale_{i}"] for i in range(n)]
    s.n_fit_ = int(z["train_idx"].size)
    return s
