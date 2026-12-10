"""Statistics for Tamim's DS1 / DS4 / DS8 runs (setup file, section 5: Kendall tau, Friedman, Holm-Wilcoxon,
1,000-sample bootstrap CIs). EXPLORATORY: the pre-registered pairs / thresholds are not frozen yet.

1. Kendall tau / Spearman rho: do the methods rank the same on P1 as on P2? Methods are ranked by mean
   detection AUROC (9 runs) at each conflict rate (10/30/50 %) and averaged over the rates. Per dataset x arm.
2. Friedman: per dataset (optuna50 arm, 12 methods, blocks = the 9 split x train-seed runs), and across
   Tamim's datasets (blocks = datasets) once all of them are present.
3. Paired bootstrap, 1,000 resamples of test samples within each run (stats.paired_bootstrap): each
   evidential method vs B1 (5 provisional pairs, <= 6), optuna50 arm, clean NLL / ECE / accuracy and
   AUROC on P2 at 30 %.
4. Holm-corrected Wilcoxon is NOT run here: it runs over datasets DS1-DS8 for the mentor-frozen pairs
   (phase_5 run_demsar_and_bootstrap.py); with 3 datasets the smallest possible exact p is 0.25.

Usage (from experimentation/): python kaggle/tamim_stats.py   (after collect_and_report.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from src.evaluation import metrics as M  # noqa: E402
from src.evaluation import stats  # noqa: E402

OUT = EXP / "results" / "kaggle_outputs"
TAB = EXP / "results" / "tables"
DATASETS = ("DS1", "DS4", "DS8")
EVID = ["TMC", "ETMC", "RCML", "DBF", "TMUR"]
RATES = ("0.1", "0.3", "0.5")
FRIEDMAN_METRICS = [("nll", "clean NLL"), ("ece", "clean ECE"), ("aurc", "clean AURC"), ("acc", "clean accuracy"),
                    ("auroc_P2", "AUROC P2")]


def run_files(ds: str) -> dict[tuple, Path]:
    """(method, arm, split, train) -> run json path (deduplicated)."""
    out = {}
    for f in sorted(OUT.glob(f"*/**/runs/{ds}_UNFROZEN/{ds}__*.json")):
        p = f.stem.split("__")
        if len(p) == 5 and p[1] != "probe3":
            out.setdefault((p[1], p[2], p[3], p[4]), f)
    return out


def per_run_table(files: dict) -> pd.DataFrame:
    rows = []
    for (m, arm, sp, tr), f in files.items():
        js = json.loads(f.read_text())["metrics"]
        r = {"method": m, "arm": arm, "run": f"{sp}_{tr}", **{k: js["clean"][k] for k in ("acc", "nll", "ece", "aurc")}}
        for proto in ("P1", "P2"):
            for rate in RATES:
                r[f"auroc_{proto}_r{rate}"] = js[f"{proto}_r{rate}"]["auroc_corrupted"]
        r["auroc_P2"] = np.mean([r[f"auroc_P2_r{x}"] for x in RATES])
        rows.append(r)
    return pd.DataFrame(rows)


def kendall(df: pd.DataFrame, ds: str) -> list[dict]:
    res = []
    for arm, sub in df.groupby("arm"):
        means = sub.groupby("method").mean(numeric_only=True)
        for rate in RATES + ("mean",):
            if rate == "mean":
                a = means[[f"auroc_P1_r{x}" for x in RATES]].mean(axis=1)
                b = means[[f"auroc_P2_r{x}" for x in RATES]].mean(axis=1)
            else:
                a, b = means[f"auroc_P1_r{rate}"], means[f"auroc_P2_r{rate}"]
            ra = stats.rank_agreement(a.values, b.values)
            res.append({"dataset": ds, "arm": arm, "rate": rate, "n_methods": len(a), **ra})
    return res


def friedman_within(df: pd.DataFrame, ds: str) -> list[dict]:
    sub = df[df.arm == "optuna50"]
    res = []
    for col, label in FRIEDMAN_METRICS:
        t = sub.pivot(index="run", columns="method", values=col).dropna()
        if len(t) < 2 or t.shape[1] < 3:
            continue
        fr = stats.friedman(t.values)
        sign = -1 if col in ("acc", "auroc_P2") else 1          # rank 1 = best
        ranks = pd.Series(stats.friedman(sign * t.values)["mean_ranks"], index=t.columns).sort_values()
        res.append({"dataset": ds, "metric": label, "blocks": f"{len(t)} runs", "chi2": fr["statistic"],
                    "p": fr["p"], "mean_rank (1 = best)": ", ".join(f"{m} {v:.1f}" for m, v in ranks.items())})
    return res


def friedman_across(all_df: pd.DataFrame) -> list[dict]:
    sub = all_df[all_df.arm == "optuna50"]
    res = []
    for col, label in FRIEDMAN_METRICS:
        t = sub.groupby(["dataset", "method"])[col].mean().unstack().dropna(axis=1)
        if len(t) < 3:
            continue
        fr = stats.friedman(t.values)
        sign = -1 if col in ("acc", "auroc_P2") else 1
        ranks = pd.Series(stats.friedman(sign * t.values)["mean_ranks"], index=t.columns).sort_values()
        res.append({"dataset": "+".join(t.index), "metric": label, "blocks": f"{len(t)} datasets",
                    "chi2": fr["statistic"], "p": fr["p"],
                    "mean_rank (1 = best)": ", ".join(f"{m} {v:.1f}" for m, v in ranks.items())})
    return res


def load_run(f: Path, test_set: str) -> dict:
    with np.load(f.with_suffix(".npz")) as z:
        return {"y": z["y_test"], "probs": z[f"{test_set}__probs"], "score": z[f"{test_set}__score"],
                "mask": z[f"{test_set}__mask"]}


BOOT = [("clean", "NLL", lambda r, i: M.nll(r["probs"][i], r["y"][i])),
        ("clean", "ECE", lambda r, i: M.ece(r["probs"][i], r["y"][i])),
        ("clean", "accuracy", lambda r, i: M.accuracy(r["probs"][i], r["y"][i])),
        ("P2_r0.3", "AUROC P2 30%", lambda r, i: M.detection_auroc(r["score"][i], r["mask"][i].astype(bool))
         if r["mask"][i].any() and not r["mask"][i].all() else np.nan)]


def bootstrap(files: dict, ds: str) -> list[dict]:
    res = []
    keys = sorted({(sp, tr) for (m, arm, sp, tr) in files if m == "B1" and arm == "optuna50"})
    for m in EVID:
        if not all((m, "optuna50", sp, tr) in files for sp, tr in keys) or not keys:
            continue
        for ts, label, fn in BOOT:
            ra = [load_run(files[(m, "optuna50", sp, tr)], ts) for sp, tr in keys]
            rb = [load_run(files[("B1", "optuna50", sp, tr)], ts) for sp, tr in keys]
            b = stats.paired_bootstrap(fn, ra, rb, n_boot=1000, seed=0)
            res.append({"dataset": ds, "pair": f"{m} − B1", "metric": label, **b})
    return res


def md_table(rows: list[dict], cols: list[str], fmt: dict) -> list[str]:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt.get(c, str)(r[c]) for c in cols) + " |")
    return out + [""]


def main() -> int:
    tau, fw, bs, frames = [], [], [], []
    for ds in DATASETS:
        files = run_files(ds)
        if not files:
            continue
        df = per_run_table(files)
        frames.append(df.assign(dataset=ds))
        tau += kendall(df, ds)
        fw += friedman_within(df, ds)
        print(ds, "bootstrap ...", flush=True)
        bs += bootstrap(files, ds)
    all_df = pd.concat(frames)
    runs = all_df.groupby(["dataset", "arm", "method"]).size()
    fa = friedman_across(all_df) if set(all_df.dataset) == set(DATASETS) and runs.min() == 9 else []
    TAB.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tau).to_csv(TAB / "tamim_kendall_tau.csv", index=False)
    pd.DataFrame(fw + fa).to_csv(TAB / "tamim_friedman.csv", index=False)
    pd.DataFrame(bs).to_csv(TAB / "tamim_bootstrap.csv", index=False)

    f3, p = (lambda v: f"{v:.3f}"), (lambda v: f"{v:.2g}")
    incomplete = sorted({ds for (ds, a, m), n in runs.items() if n < 9})
    L = ["# Tamim: statistics for DS1 / DS4 / DS8 (EXPLORATORY, UNFROZEN)", "",
         "Pre-registered pairs and the H3 τ threshold are not frozen by the mentor yet, so everything here is "
         "exploratory. " + (f"**Incomplete: {', '.join(incomplete)} has fewer than 9 runs per method so far.**"
                            if incomplete else "All datasets have 9 runs per method."), "",
         "## Kendall τ: method ranking on P1 vs P2 (detection AUROC)", "",
         "τ = 1: same order; τ near 0: the ranking changes with the conflict protocol.", ""]
    L += md_table(tau, ["dataset", "arm", "rate", "n_methods", "kendall_tau", "kendall_p", "spearman_rho"],
                  {"kendall_tau": f3, "kendall_p": p, "spearman_rho": f3, "n_methods": str})
    L += ["## Friedman test (optuna50 arm, 12 methods)", "",
          "Per dataset the blocks are the 9 split × train-seed runs (runs share test sets, so this is descriptive, "
          "not independent replication). The cross-dataset row uses the datasets as blocks.", ""]
    L += md_table(fw + fa, ["dataset", "metric", "blocks", "chi2", "p", "mean_rank (1 = best)"],
                  {"chi2": lambda v: f"{v:.1f}", "p": p})
    L += ["## Paired bootstrap, 1,000 resamples (optuna50 arm): evidential method − B1", "",
          "Difference of the mean over the 9 runs; 95 % percentile CI from resampling test samples within each run. "
          "Lower is better for NLL / ECE, higher for accuracy / AUROC. CI excluding 0 = a clear difference.", ""]
    L += md_table(bs, ["dataset", "pair", "metric", "estimate", "ci_low", "ci_high"],
                  {"estimate": lambda v: f"{v:+.4f}", "ci_low": lambda v: f"{v:+.4f}", "ci_high": lambda v: f"{v:+.4f}"})
    L += ["## Holm-corrected Wilcoxon", "",
          "Not run on Tamim's datasets alone: the test is over datasets (DS1–DS8 pooled across the team) for at most "
          "6 mentor-frozen pairs. With only 3 datasets the smallest attainable two-sided exact p is "
          f"{stats.min_wilcoxon_p(3):.2f}, so no pair could reach significance. It runs in "
          "phases/phase_5_statistical_synthesis/run_demsar_and_bootstrap.py once pairs are frozen and all "
          "datasets are in.", ""]
    (TAB / "tamim_stats.md").write_text("\n".join(L))
    print("written:", TAB / "tamim_stats.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
