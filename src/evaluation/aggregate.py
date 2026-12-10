"""Collect run outputs (JSON + .npz, src/evaluation/io_schema.py) into one table and check completeness.

`collect(run_dirs)` -> pandas DataFrame, one row per (dataset, method, arm, split, train seed, test set)
with all scalar metrics. `missing_cells(df, ...)` lists expected cells that have no row.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.evaluation.io_schema import validate_run

ID_COLS = ["dataset", "method", "arm", "split_seed", "train_seed", "test_set"]


def collect(run_dirs: Iterable[Path], validate: bool = True) -> pd.DataFrame:
    rows = []
    for d in run_dirs:
        for j in sorted(Path(d).glob("*.json")):
            s = validate_run(j, j.with_suffix(".npz")) if validate else json.loads(j.read_text())
            base = {k: s[k] for k in ID_COLS if k != "test_set"}
            base.update(freeze_status=s.get("freeze_status"), train_fraction=s.get("train_fraction", 1.0),
                        git_commit=s.get("environment", {}).get("git_commit"), path=str(j))
            for t, m in s["metrics"].items():
                rows.append({**base, "test_set": t,
                             **{k: v for k, v in m.items() if v is None or np.isscalar(v)}})
    return pd.DataFrame(rows)


def missing_cells(df: pd.DataFrame, datasets, methods_by_arm: dict[str, list[str]], split_seeds, train_seeds,
                  test_sets) -> list[tuple]:
    have = set(map(tuple, df[ID_COLS].itertuples(index=False))) if len(df) else set()
    missing = []
    for ds, (arm, methods), s, t, ts in product(datasets, methods_by_arm.items(), split_seeds, train_seeds, test_sets):
        for m in methods:
            if (ds, m, arm, s, t, ts) not in have:
                missing.append((ds, m, arm, s, t, ts))
    return missing


def load_paired_runs(df: pd.DataFrame, dataset: str, method: str, arm: str, test_set: str) -> list[dict]:
    """Per-sample arrays for every (split, train seed) run of one method, sorted for pairing."""
    sub = df[(df.dataset == dataset) & (df.method == method) & (df.arm == arm) & (df.test_set == test_set)]
    out = []
    for _, r in sub.sort_values(["split_seed", "train_seed"]).iterrows():
        with np.load(Path(r.path).with_suffix(".npz")) as z:
            out.append({"split_seed": r.split_seed, "train_seed": r.train_seed, "y": z["y_test"],
                        "probs": z[f"{test_set}__probs"], "score": z[f"{test_set}__score"],
                        "mask": z[f"{test_set}__mask"]})
    return out
