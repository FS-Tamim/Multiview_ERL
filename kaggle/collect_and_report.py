"""Download Kaggle job outputs and build Tamim's DS1 / DS4 / DS8 results report.

1. `kaggle kernels output` for every finished t2-* job -> results/kaggle_outputs/<job>/ (run JSON + .npz,
   model weights models/*.pt, tuning JSONs, logs). Already-downloaded jobs are skipped.
2. Tuning JSONs are copied to results/raw_logs/phase2_tuning/.
3. All runs are validated and summarised: mean +- std over the 9 (split x train seed) runs per
   dataset x method x arm -> results/tables/tamim_summary.csv and results/tables/tamim_summary.md.

Runs are tagged UNFROZEN (pre-registration not signed off); the report says so.
Usage (from experimentation/): python kaggle/collect_and_report.py [--no-download]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_jobs import JOBS, USER, kaggle_env  # noqa: E402
from src.evaluation import aggregate  # noqa: E402
from src.evaluation.metrics import fpr_at_95_tpr  # noqa: E402

KAGGLE = str(EXP.parent / ".venv" / "bin" / "kaggle")
OUT = EXP / "results" / "kaggle_outputs"
DATASETS = ("DS1", "DS4", "DS8")
METHOD_ORDER = ["TMC", "ETMC", "RCML", "DBF", "TMUR", "B1", "B1-PV", "B2-Concat", "B2-MCD", "B3", "B4", "B5"]


def owner(job: str) -> str:
    return JOBS[job].get("user", USER)


def status(job: str) -> str:
    r = subprocess.run([KAGGLE, "kernels", "status", f"{owner(job)}/{job}"], capture_output=True, text=True,
                       env=kaggle_env(owner(job)))
    return (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "unknown"


def download() -> None:
    for job in JOBS:
        st = status(job)
        print(f"{job}: {st}")
        dst = OUT / job
        if "COMPLETE" not in st.upper() or (dst / ".done").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        subprocess.run([KAGGLE, "kernels", "output", f"{owner(job)}/{job}", "-p", str(dst), "-o"], check=True,
                       capture_output=True, env=kaggle_env(owner(job)))
        (dst / ".done").write_text(st)
    # runs made before run_pilot.py saved scalers / P4 aux models: add the locally backfilled copies
    for bdir in (EXP / "results" / "raw_logs" / "backfill_models").glob("*"):
        for mdir in OUT.glob(f"*/**/runs/{bdir.name}*/models"):
            for f in bdir.iterdir():
                if not (mdir / f.name).exists():
                    shutil.copy(f, mdir)
    tdir = EXP / "results" / "raw_logs" / "phase2_tuning"
    for f in OUT.glob("*/**/phase2_tuning/*__optuna.json"):
        if f.name.split("__")[0] in ("DS4", "DS8") and not (tdir / f.name).exists():
            shutil.copy(f, tdir)


def summarise() -> pd.DataFrame:
    run_dirs = sorted({p.parent for p in OUT.glob("*/**/runs/*/*.json")})
    if not run_dirs:
        return pd.DataFrame()
    df = aggregate.collect(run_dirs)
    df = df[df.dataset.isin(DATASETS)].drop_duplicates(["dataset", "method", "arm", "split_seed", "train_seed",
                                                         "test_set"])
    # Post-hoc from the saved per-sample arrays (identical data, no retraining): FPR95, P4 >= 5% rule, timing.
    fpr, p4ok, secs = {}, {}, {}
    for path in df.path.unique():
        js = json.loads(Path(path).read_text())
        p4ok[path] = bool(js.get("p4_qualifies", True))
        secs[path] = (js.get("training") or {}).get("seconds")
        with np.load(Path(path).with_suffix(".npz")) as z:
            for t in js["metrics"]:
                if t != "clean":
                    fpr[(path, t)] = fpr_at_95_tpr(z[f"{t}__score"], z[f"{t}__mask"])
    df["fpr95_corrupted"] = [fpr.get((pa, t)) for pa, t in zip(df.path, df.test_set)]
    df.loc[(df.test_set == "P4") & ~df.path.map(p4ok), ["auroc_corrupted", "fpr95_corrupted"]] = np.nan
    df["seconds"] = df.path.map(secs)
    fam = df.test_set.str.extract(r"^(P\d)")[0].fillna("clean")
    df = df.assign(family=np.where(df.test_set == "P4", "P4", fam))
    keys = ["dataset", "method", "arm"]
    clean = df[df.family == "clean"].groupby(keys + ["split_seed", "train_seed"])[
        ["acc", "nll", "brier", "ece", "aurc", "risk_80"]].mean()
    grp = df[df.family != "clean"].groupby(keys + ["split_seed", "train_seed", "family"])
    conf = grp["auroc_corrupted"].mean().unstack("family").add_prefix("auroc_")
    f95 = grp["fpr95_corrupted"].mean().unstack("family").add_prefix("fpr95_")
    tsec = df[df.family == "clean"].groupby(keys + ["split_seed", "train_seed"])["seconds"].first().astype(float)
    per_run = clean.join(conf).join(f95).join(tsec).reset_index()
    n = per_run.groupby(keys).size().rename("n_runs")
    g = per_run.drop(columns=["split_seed", "train_seed"]).groupby(keys)
    out = g.mean().join(g.std().add_suffix("_std")).join(n).reset_index()
    out["method"] = pd.Categorical(out["method"], METHOD_ORDER, ordered=True)
    return out.sort_values(["dataset", "arm", "method"])


CLEAN_COLS = [("acc", "Acc", 100), ("nll", "NLL", 1), ("brier", "Brier", 1), ("ece", "ECE", 100),
              ("aurc", "AURC", 100), ("risk_80", "Err@80% cov", 100), ("seconds", "train s/run", 0)]
CONF_COLS = [(f"{m}_{p}", f"{lab} {p}", 1) for m, lab in (("auroc", "AUROC"), ("fpr95", "FPR95"))
             for p in ("P1", "P2", "P3", "P4")]


def _cell(r, c, k):
    v, sd = r.get(c), r.get(f"{c}_std")
    if pd.isna(v):
        return "–"
    if k == 0:
        return f"{v:.0f}"
    return f"{v * k:.2f} ± {sd * k:.2f}" if k == 100 else f"{v:.3f} ± {sd:.3f}"


def to_markdown(s: pd.DataFrame) -> str:
    lines = ["# Tamim: DS1 / DS4 / DS8 results (UNFROZEN: pre-registration not yet signed off)", "",
             "Mean ± std over the runs (3 split seeds × 3 train seeds). Acc, ECE, AURC, Err@80% cov in %. "
             "Err@80% cov = error rate on the 80 % most certain test samples (R80). "
             "AUROC / FPR95 = detection of corrupted samples by the method's uncertainty score, averaged over the "
             "protocol's rates (P1, P2: 10/30/50 %; P3: also σ ∈ {0.1, 0.25, 0.5, 1, 2}); FPR95 = share of clean "
             "samples flagged at 95 % recall of corrupted ones (lower is better). P4 = natural disagreement subset, "
             "shown only where >= 5 % of test samples qualify. Kendall τ, Friedman and bootstrap CIs: "
             "tamim_stats.md.", ""]
    for (ds, arm), sub in s.groupby(["dataset", "arm"], observed=True):
        if sub.empty:
            continue
        for title, cols in (("clean test set: accuracy, calibration, selective risk", CLEAN_COLS),
                            ("conflict detection", CONF_COLS)):
            lines += [f"## {ds} — arm `{arm}` — {title}", "",
                      "| Method | runs | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
            for _, r in sub.iterrows():
                lines.append(f"| {r.method} | {int(r.n_runs)} | " + " | ".join(_cell(r, c, k) for c, _, k in cols)
                             + " |")
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    if not args.no_download:
        download()
    s = summarise()
    if s.empty:
        print("no runs downloaded yet")
        return 1
    t = EXP / "results" / "tables"
    t.mkdir(parents=True, exist_ok=True)
    s.to_csv(t / "tamim_summary.csv", index=False)
    (t / "tamim_summary.md").write_text(to_markdown(s))
    print(s.groupby(["dataset", "arm"], observed=True).size().to_string())
    print("written:", t / "tamim_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
