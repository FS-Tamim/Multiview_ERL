"""P5.3: exploratory tables and figures (Liu 2D, Probes 1-4). Every output is labelled EXPLORATORY.

Reads results/raw_logs/runs/<DS>/ (+ probe3/ and probe4_frac*/ subdirectories). Writes
results/tables/exploratory_{liu_2d,probe1,probe2,probe3,probe4}.csv and
results/figures/exploratory_liu_2d.pdf (mean m_empty vs mean difBetP on corrupted samples, per test set).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP_ROOT))

from src.evaluation import aggregate, synthesis  # noqa: E402


def plot_liu(liu, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = liu.assign(protocol=liu.test_set.str.split("_").str[0]) \
           .groupby(["dataset", "method", "protocol"])[["m_empty_mean", "difbetp_mean"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    for proto, sub in g.groupby("protocol"):
        ax.scatter(sub.m_empty_mean, sub.difbetp_mean, label=proto, s=18)
    ax.set_xlabel("mean m(empty) over view pairs")
    ax.set_ylabel("mean difBetP over view pairs")
    ax.set_title("Liu 2D (EXPLORATORY)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--runs-dir", type=Path, default=EXP_ROOT / "results" / "raw_logs" / "runs")
    ap.add_argument("--tables-dir", type=Path, default=EXP_ROOT / "results" / "tables")
    ap.add_argument("--figures-dir", type=Path, default=EXP_ROOT / "results" / "figures")
    ap.add_argument("--include-unfrozen", action="store_true", help="engineering checks only")
    args = ap.parse_args(argv)

    main_dirs, p4_dirs = [], []
    for ds in args.datasets:
        for name in [ds] + ([f"{ds}_UNFROZEN"] if args.include_unfrozen else []):
            d = args.runs_dir / name
            if d.is_dir():
                main_dirs.append(d)
                p4_dirs += sorted(x for x in d.glob("probe4_frac*") if x.is_dir())
    tables = synthesis.exploratory_tables(main_dirs + p4_dirs)
    if p4_dirs:
        df = aggregate.collect(main_dirs + p4_dirs)
        df = df[df.dataset.isin([p.parent.name.split("_")[0] for p in p4_dirs]) & (df.arm == "optuna50")]
        tables["probe4"] = synthesis.probe4_table(df)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        if len(t):
            t.to_csv(args.tables_dir / f"exploratory_{name}.csv", index=False)
        print(f"exploratory_{name}: {len(t)} rows")
    if len(tables["liu_2d"]):
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        plot_liu(tables["liu_2d"], args.figures_dir / "exploratory_liu_2d.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
