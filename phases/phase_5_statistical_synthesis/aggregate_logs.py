"""P5.1 (also P3.3 / P4.4): merge run outputs, validate every JSON + .npz pair, list missing cells.

Reads results/raw_logs/runs/<DS>/ (main runs; *_UNFROZEN dirs are skipped unless --include-unfrozen) and
writes results/tables/all_runs.csv + results/tables/integrity_report.json. Exit code 1 if any expected
(dataset, method, arm, split, train seed, test set) cell is missing, runs are not all FROZEN, or they do
not come from one known git commit.

Usage (from experimentation/):
  python phases/phase_5_statistical_synthesis/aggregate_logs.py --datasets DS1 DS2 ... DS9
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT))

from src.evaluation import aggregate, synthesis  # noqa: E402
from src.utils.env import load_all_configs  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--runs-dir", type=Path, default=EXP_ROOT / "results" / "raw_logs" / "runs")
    ap.add_argument("--out-dir", type=Path, default=EXP_ROOT / "results" / "tables")
    ap.add_argument("--include-unfrozen", action="store_true", help="engineering checks only")
    args = ap.parse_args(argv)

    cfgs = load_all_configs(EXP_ROOT)
    dirs = []
    for ds in args.datasets:
        for name in [ds] + ([f"{ds}_UNFROZEN"] if args.include_unfrozen else []):
            if (args.runs_dir / name).is_dir():
                dirs.append(args.runs_dir / name)
    df = aggregate.collect(dirs)
    splits = cfgs["datasets"]["splits"]
    missing = aggregate.missing_cells(df, args.datasets, synthesis.methods_by_arm(), splits["split_seeds"],
                                      splits["train_seeds"], synthesis.expected_test_sets(cfgs["protocols"]))
    report = {**synthesis.integrity_report(df), "run_dirs": [str(d) for d in dirs],
              "n_missing_cells": len(missing), "missing_cells": [list(map(str, m)) for m in missing[:500]]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if len(df):
        df.to_csv(args.out_dir / "all_runs.csv", index=False)
    (args.out_dir / "integrity_report.json").write_text(json.dumps(report, indent=2))
    ok = not missing and report["all_frozen"] and report["single_known_commit"]
    print(f"rows={len(df)} missing={len(missing)} frozen={report['all_frozen']} "
          f"commits={report['git_commits']} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
