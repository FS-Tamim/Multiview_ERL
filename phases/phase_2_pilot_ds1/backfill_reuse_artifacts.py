"""Recreate the per-split reuse artifacts (train-only scaler + P4 aux selector) exactly as run_pilot.py does.

For runs made before run_pilot.py saved them (DS4 Kaggle job v4). Same data, splits, scaler kind and seed 100.
Writes <out>/<DS>__<arm>__split<s>__{scaler.npz,p4_aux.pt}. No test labels are used.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT))

from src.data import load_dataset_splits, load_multiview_dataset  # noqa: E402
from src.data.scalers import TrainOnlyScaler  # noqa: E402
from src.models.baselines.view_mlp import train_p4_aux  # noqa: E402
from src.utils.env import load_all_configs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--arms", nargs="+", default=["optuna50", "defaults"])
args = ap.parse_args()
cfgs = load_all_configs(EXP_ROOT)
ds = load_multiview_dataset(args.dataset, EXP_ROOT / "data_raw", cfgs["datasets"])
args.out.mkdir(parents=True, exist_ok=True)
for s in cfgs["datasets"]["splits"]["split_seeds"]:
    sp = load_dataset_splits(EXP_ROOT / "splits", args.dataset, s, expected_y=ds.y)
    for arm in args.arms:
        kind = "standard" if arm == "optuna50" else "minmax"
        sc = TrainOnlyScaler(kind).fit(ds.views, sp.train)
        Z = sc.transform(ds.views)
        tag = f"{args.dataset}__{arm}__split{s}"
        np.savez(args.out / f"{tag}__scaler.npz", kind=kind, train_idx=sp.train,
                 **{f"offset_{i}": o for i, o in enumerate(sc.offsets_)},
                 **{f"scale_{i}": c for i, c in enumerate(sc.scales_)})
        aux, res = train_p4_aux([z[sp.train] for z in Z], ds.y[sp.train], [z[sp.val_tune] for z in Z],
                                ds.y[sp.val_tune], device=torch.device("cpu"))
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in aux.state_dict().items()},
                    "method": "P4-aux (PerViewCE 1x128, seed 100)", "view_dims": ds.view_dims,
                    "n_classes": ds.n_classes, "best_epoch": res.best_epoch, "backfilled": True},
                   args.out / f"{tag}__p4_aux.pt")
        print(tag, "saved", flush=True)
