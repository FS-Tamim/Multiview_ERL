"""Run output schema: one summary JSON + one per-sample .npz per run (dataset x method x arm x split x seed).

A run is evaluated on several test sets ("clean", "P1_r0.3", "P3_r0.3_s1.0", ...). The .npz
stores, for every test set T:
  T__probs (n, K) float32 | T__score (n,) float32 | T__mask (n,) bool (corrupted / selected; all False for clean)
plus shared arrays y_test (n,) and test_idx (n,), and optional extras (e.g. T__score_jsd).
The JSON stores identifiers, hyperparameters, training info, environment and per-test-set metrics.
Step 5 bootstrap code reads only the .npz arrays, so the two files must agree (validate_run checks this).
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"
REQUIRED_JSON_KEYS = ("schema_version", "dataset", "method", "arm", "split_seed", "train_seed", "hparams",
                      "training", "test_sets", "metrics", "environment", "generated_at_utc")
REQUIRED_PER_SET = ("probs", "score", "mask")
ARMS = ("defaults", "optuna50", "provisional")


def run_stem(dataset: str, method: str, arm: str, split_seed: int, train_seed: int) -> str:
    return f"{dataset}__{method}__{arm}__split{split_seed}__train{train_seed}"


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, Path):
        return str(x)
    return x


def save_run(out_dir: Path, *, dataset: str, method: str, arm: str, split_seed: int, train_seed: int,
             hparams: dict, training: dict, y_test: np.ndarray, test_idx: np.ndarray,
             per_set: dict[str, dict[str, np.ndarray]], metrics: dict[str, dict],
             extra_arrays: dict[str, np.ndarray] | None = None, extra_json: dict | None = None,
             git_commit: str = "unknown") -> tuple[Path, Path]:
    """per_set[T] = {"probs", "score", "mask"}; metrics[T] = metric dict for test set T."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = run_stem(dataset, method, arm, split_seed, train_seed)
    arrays: dict[str, np.ndarray] = {"y_test": np.asarray(y_test, np.int64), "test_idx": np.asarray(test_idx, np.int64)}
    for t, d in per_set.items():
        if "__" in t:
            raise ValueError(f"test-set name {t!r} must not contain '__'")
        arrays[f"{t}__probs"] = np.asarray(d["probs"], np.float32)
        arrays[f"{t}__score"] = np.asarray(d["score"], np.float32)
        arrays[f"{t}__mask"] = np.asarray(d["mask"], bool)
    for k, v in (extra_arrays or {}).items():
        arrays[k] = np.asarray(v)
    import torch  # local: keeps the module importable without torch for analysis-only use
    summary = {"schema_version": SCHEMA_VERSION, "dataset": dataset, "method": method, "arm": arm,
               "split_seed": split_seed, "train_seed": train_seed, "hparams": hparams, "training": training,
               "test_sets": sorted(per_set), "metrics": metrics,
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform(), "git_commit": git_commit},
               "generated_at_utc": datetime.now(timezone.utc).isoformat(), **(extra_json or {})}
    jpath, npath = out_dir / f"{stem}.json", out_dir / f"{stem}.npz"
    np.savez_compressed(npath, **arrays)
    jpath.write_text(json.dumps(_jsonable(summary), indent=2))
    validate_run(jpath, npath)
    return jpath, npath


def validate_run(json_path: Path, npz_path: Path) -> dict:
    """Raise ValueError if the JSON/.npz pair is incomplete or inconsistent; else return the summary."""
    s = json.loads(Path(json_path).read_text())
    missing = [k for k in REQUIRED_JSON_KEYS if k not in s]
    if missing:
        raise ValueError(f"{json_path.name}: missing JSON keys {missing}")
    with np.load(npz_path) as z:
        keys = set(z.files)
        for k in ("y_test", "test_idx"):
            if k not in keys:
                raise ValueError(f"{npz_path.name}: missing array {k}")
        n = z["y_test"].shape[0]
        if z["test_idx"].shape != (n,):
            raise ValueError(f"{npz_path.name}: test_idx shape mismatch")
        for t in s["test_sets"]:
            if t not in s["metrics"]:
                raise ValueError(f"{json_path.name}: no metrics for test set {t}")
            for part in REQUIRED_PER_SET:
                key = f"{t}__{part}"
                if key not in keys:
                    raise ValueError(f"{npz_path.name}: missing array {key}")
                if z[key].shape[0] != n:
                    raise ValueError(f"{npz_path.name}: {key} has {z[key].shape[0]} rows, expected {n}")
            p = z[f"{t}__probs"]
            if p.ndim != 2 or not np.allclose(p.sum(1), 1.0, atol=1e-3):
                raise ValueError(f"{npz_path.name}: {t}__probs rows do not sum to 1")
            if not np.all(np.isfinite(z[f"{t}__score"])):
                raise ValueError(f"{npz_path.name}: {t}__score has non-finite values")
    return s
