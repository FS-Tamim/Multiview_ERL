"""P2.4 step 1: equal-budget Optuna TPE tuning on DS1 (val_tune only; test and val_cal are never loaded).

For each trained method: 50 TPE trials on split seed 42 (optuna_split 0), train seed 0, early stopping
on val_tune NLL, objective = best val_tune NLL. One JSON per method in --out-dir.
B1-PV / B4 / B5 are post-hoc on B1 and B3 reuses B1's config, so they are not tuned separately.

Usage (from experimentation/):
  python phases/phase_2_pilot_ds1/tune_ds1.py --device cpu [--methods TMC RCML] [--trials 50]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT))

from src.data import load_dataset_splits, load_multiview_dataset  # noqa: E402
from src.data.scalers import TrainOnlyScaler  # noqa: E402
from src.models.registry import TRAINED_METHODS  # noqa: E402
from src.tuning.optuna_search import tune  # noqa: E402
from src.utils.env import load_all_configs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="DS1")
    ap.add_argument("--methods", nargs="+", default=list(TRAINED_METHODS))
    ap.add_argument("--trials", type=int, default=None, help="default: configs/search_space.yaml (50)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", type=Path, default=EXP_ROOT / "data_raw")
    ap.add_argument("--out-dir", type=Path, default=EXP_ROOT / "results" / "raw_logs" / "phase2_tuning")
    args = ap.parse_args()

    cfgs = load_all_configs(EXP_ROOT)
    ss = cfgs["search_space"]
    split_seed = cfgs["datasets"]["splits"]["split_seeds"][ss["training_defaults"]["optuna_split"]]
    ds = load_multiview_dataset(args.dataset, args.data_dir, cfgs["datasets"])
    sp = load_dataset_splits(EXP_ROOT / "splits", args.dataset, split_seed, expected_y=ds.y)
    Z = TrainOnlyScaler("standard").fit_transform(ds.views, sp.train)
    part = {"train": ([z[sp.train] for z in Z], ds.y[sp.train]),
            "val_tune": ([z[sp.val_tune] for z in Z], ds.y[sp.val_tune])}   # test / val_cal deliberately absent
    print(f"{args.dataset}: split seed {split_seed}, train {len(sp.train)}, val_tune {len(sp.val_tune)}", flush=True)

    for m in args.methods:
        t0 = time.perf_counter()
        res = tune(m, part, ds.view_dims, ds.n_classes, ss, device=torch.device(args.device), n_trials=args.trials,
                   out_path=args.out_dir / f"{args.dataset}__{m}__optuna.json")
        print(f"{m:10s} best val_tune NLL={res['best_value']:.4f} (trial {res['best_trial']}, epoch "
              f"{res['best_epoch']}) {res['best_hparams']} [{time.perf_counter() - t0:.0f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
