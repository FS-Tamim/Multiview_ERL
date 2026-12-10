"""Phase 5 synthesis logic (P5.1-P5.3), used by phases/phase_5_statistical_synthesis/*.py.

Confirmatory (configs/preregistration.yaml):
- every endpoint field and every Holm pair list must be frozen; nothing here picks a metric, test set or pair.
- per-dataset value of a method = mean over its 9 (split x train seed) runs of the metric, where each run's
  metric is the mean over the endpoint's test sets. Primary datasets DS1-DS8; DS9 reported separately.
- per-dataset paired bootstrap of (A - B): resamples test samples within each run, the same indices for every
  test set of the endpoint and for both methods (stats.paired_bootstrap).
- margin checks (H1 equivalence, H2 non-inferiority) are mechanical CI-vs-margin comparisons; their exact
  reading is part of the mentor freeze.
Exploratory: Liu 2D, Probes 1-4 flattened to long tables, each row labelled EXPLORATORY.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import stats

FROZEN_TOKEN = "TO_FREEZE_BY_MENTOR"
PRIMARY_DATASETS = tuple(f"DS{i}" for i in range(1, 9))
EXTERNAL_DATASET = "DS9"
EXPLORATORY = "EXPLORATORY (not part of confirmatory Holm tests)"
POST_HOC_ON_B1 = ("B1-PV", "B3", "B4", "B5")
EVIDENTIAL = ("TMC", "ETMC", "RCML", "DBF", "TMUR")
ALL_METHODS = ("TMC", "ETMC", "RCML", "DBF", "TMUR", "B1", "B2-Concat", "B2-MCD", "B1-PV", "B3", "B4", "B5")

# +1: higher is better, -1: lower is better
DIRECTION = {"acc": 1, "nll": -1, "brier": -1, "ece": -1, "aurc": -1, "risk_80": -1,
             "auroc_corrupted": 1, "auroc_misclassification": 1}


def _nan(x):
    return np.nan if x is None else float(x)


SAMPLE_METRIC: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]] = {
    "acc": lambda p, y, s, m: M.accuracy(p, y),
    "nll": lambda p, y, s, m: M.nll(p, y),
    "brier": lambda p, y, s, m: M.brier(p, y),
    "ece": lambda p, y, s, m: M.ece(p, y, 15),
    "aurc": lambda p, y, s, m: M.aurc(p, y, s),
    "risk_80": lambda p, y, s, m: M.selective_risk(p, y, s, 0.80),
    "auroc_corrupted": lambda p, y, s, m: _nan(M.detection_auroc(s, m)),
    "auroc_misclassification": lambda p, y, s, m: _nan(M.detection_auroc(s, p.argmax(1) != y)),
}


# ------------------------------------------------------------------ expected grid (P3.3 / P4.4 / P5.1)
def expected_test_sets(protocols_cfg: dict) -> list[str]:
    rates = protocols_cfg["corruption_rates"]
    sets = ["clean"] + [f"{p}_r{r}" for p in ("P1", "P2") for r in rates]
    sets += [f"P3_r{r}_s{s}" for r in rates for s in protocols_cfg["protocols"]["P3_gaussian_noise"]["sigma_grid"]]
    return sets + ["P4"]


def methods_by_arm() -> dict[str, list[str]]:
    return {"optuna50": list(ALL_METHODS), "defaults": list(EVIDENTIAL)}


def integrity_report(df: pd.DataFrame) -> dict:
    """Checks that must hold before any confirmatory test (P4.4)."""
    commits = sorted(df["git_commit"].dropna().astype(str).unique()) if "git_commit" in df else []
    status = sorted(df["freeze_status"].dropna().astype(str).unique()) if "freeze_status" in df else []
    return {"n_rows": int(len(df)), "git_commits": commits,
            "single_known_commit": len(commits) == 1 and commits[0] != "unknown",
            "freeze_status": status, "all_frozen": status == ["FROZEN"]}


# ------------------------------------------------------------------ pre-registration
def _is_frozen(v) -> bool:
    if isinstance(v, (list, tuple)):
        return len(v) > 0 and all(_is_frozen(x) for x in v)
    return v is not None and v != FROZEN_TOKEN and v != ""


def frozen_endpoint(prereg: dict, rq: str) -> dict:
    ep = (prereg.get("confirmatory_endpoints") or {}).get(rq)
    if ep is None:
        raise ValueError(f"No confirmatory endpoint for {rq} in preregistration.yaml")
    unfrozen = [k for k, v in ep.items() if not _is_frozen(v)]
    if unfrozen:
        raise ValueError(f"{rq}: fields {unfrozen} are not frozen (P0.4)")
    if ep["metric"] not in SAMPLE_METRIC:
        raise ValueError(f"{rq}: unknown metric {ep['metric']!r}")
    if "test_sets" in ep and isinstance(ep["test_sets"], str):
        ep = {**ep, "test_sets": [ep["test_sets"]]}
    return ep


def frozen_pairs(prereg: dict, rq: str) -> list[tuple[str, str]]:
    pairs = (prereg.get("preregistered_holm_pairs") or {}).get(rq) or []
    if not pairs:
        raise ValueError(f"{rq}: no pre-registered Holm pairs (P0.4)")
    return [tuple(p) for p in pairs]


def split_member(member: str, default_arm: str) -> tuple[str, str]:
    """'TMC@defaults' -> ('TMC', 'defaults'); 'TMC' -> ('TMC', default_arm)."""
    m, _, arm = member.partition("@")
    return m, (arm or default_arm)


# ------------------------------------------------------------------ per-dataset table
def per_dataset_values(df: pd.DataFrame, members: list[str], metric: str, test_sets: list[str], default_arm: str,
                       datasets: list[str], n_runs: int = 9) -> pd.DataFrame:
    """(dataset x member) table of the endpoint value. Raises on any missing or NaN cell."""
    out = pd.DataFrame(index=list(datasets), columns=list(members), dtype=float)
    for member in members:
        method, arm = split_member(member, default_arm)
        for ds in datasets:
            sub = df[(df.dataset == ds) & (df.method == method) & (df.arm == arm) & df.test_set.isin(test_sets)]
            if len(sub) != n_runs * len(test_sets):
                raise ValueError(f"{ds} {member}: {len(sub)} rows, expected {n_runs * len(test_sets)}")
            if sub[metric].isna().any():
                raise ValueError(f"{ds} {member}: {metric} is undefined in some runs / test sets")
            per_run = sub.groupby(["split_seed", "train_seed"])[metric].mean()
            out.loc[ds, member] = float(per_run.mean())
    return out


# ------------------------------------------------------------------ paired per-sample runs
def load_runs(df: pd.DataFrame, dataset: str, member: str, default_arm: str, test_sets: list[str]) -> list[dict]:
    method, arm = split_member(member, default_arm)
    sub = df[(df.dataset == dataset) & (df.method == method) & (df.arm == arm) & (df.test_set == test_sets[0])]
    runs = []
    for _, r in sub.sort_values(["split_seed", "train_seed"]).iterrows():
        with np.load(Path(r.path).with_suffix(".npz")) as z:
            runs.append({"split_seed": int(r.split_seed), "train_seed": int(r.train_seed), "y": z["y_test"],
                         "sets": {t: (z[f"{t}__probs"].astype(np.float64), z[f"{t}__score"].astype(np.float64),
                                      z[f"{t}__mask"]) for t in test_sets}})
    return runs


def endpoint_metric(metric: str) -> Callable[[dict, np.ndarray], float]:
    f = SAMPLE_METRIC[metric]

    def g(run: dict, idx: np.ndarray) -> float:
        y = run["y"][idx]
        return float(np.mean([f(p[idx], y, s[idx], m[idx]) for p, s, m in run["sets"].values()]))
    return g


def margin_check(ci_low: float, ci_high: float, margin: float, kind: str, direction: int) -> bool:
    """kind 'equivalence': CI inside [-margin, margin]. 'non_inferiority' of A vs B: CI excludes a loss > margin."""
    if kind == "equivalence":
        return -margin < ci_low and ci_high < margin
    if kind == "non_inferiority":
        return ci_low > -margin if direction > 0 else ci_high < margin
    raise ValueError(kind)


def confirmatory_rq(df: pd.DataFrame, prereg: dict, rq: str, datasets=PRIMARY_DATASETS, n_boot: int | None = None,
                    margin: tuple[str, float] | None = None, n_runs: int = 9) -> dict:
    ep, pairs = frozen_endpoint(prereg, rq), frozen_pairs(prereg, rq)
    n_boot = n_boot or prereg["statistical_plan"]["bootstrap_resamples"]
    alpha = prereg["statistical_plan"]["alpha"]
    members = list(dict.fromkeys(m for p in pairs for m in p))
    table = per_dataset_values(df, members, ep["metric"], ep["test_sets"], ep["arm"], list(datasets), n_runs)
    direction = DIRECTION[ep["metric"]]
    result = {"rq": rq, "endpoint": ep, "pairs": pairs, "datasets": list(datasets),
              "per_dataset": table.to_dict(orient="index"), "direction": direction}
    if len(members) >= 3:
        result["friedman"] = stats.friedman((table.values * direction))   # rank 1 = worst after sign flip
        result["friedman"]["methods"] = members
    rows = stats.holm_wilcoxon({m: table[m].values for m in members}, pairs, alpha=alpha)
    metric_fn = endpoint_metric(ep["metric"])
    for row in rows:
        row["bootstrap"] = {}
        for ds in datasets:
            ra = load_runs(df, ds, row["A"], ep["arm"], ep["test_sets"])
            rb = load_runs(df, ds, row["B"], ep["arm"], ep["test_sets"])
            b = stats.paired_bootstrap(metric_fn, ra, rb, n_boot=n_boot, seed=0)
            if margin is not None:
                b["within_margin"] = margin_check(b["ci_low"], b["ci_high"], margin[1], margin[0], direction)
                b["margin"] = {"kind": margin[0], "value": margin[1]}
            row["bootstrap"][ds] = b
    result["holm_wilcoxon"] = rows
    return result


def rq3_rank_agreement(df: pd.DataFrame, prereg: dict, datasets=PRIMARY_DATASETS, n_runs: int = 9) -> dict:
    ep = frozen_endpoint(prereg, "RQ3_p1_vs_p2")
    thr = prereg["frozen_hypotheses_margins"]["H3_kendall_tau_threshold"]
    if not _is_frozen(thr):
        raise ValueError("H3_kendall_tau_threshold is not frozen (P0.4)")
    methods = list(ep["methods"])
    out = {"endpoint": ep, "H3_threshold": float(thr), "per_dataset": {}}
    for ds in datasets:
        v1 = per_dataset_values(df, methods, ep["metric"], [ep["p1_set"]], ep["arm"], [ds], n_runs).loc[ds]
        v2 = per_dataset_values(df, methods, ep["metric"], [ep["p2_set"]], ep["arm"], [ds], n_runs).loc[ds]
        ra = stats.rank_agreement(v1.values, v2.values)
        ra["below_threshold"] = bool(ra["kendall_tau"] < float(thr))
        out["per_dataset"][ds] = {**ra, "P1": v1.to_dict(), "P2": v2.to_dict()}
    return out


def external_summary(df: pd.DataFrame, dataset: str = EXTERNAL_DATASET,
                     metrics=("acc", "nll", "ece", "aurc", "risk_80", "auroc_corrupted")) -> pd.DataFrame:
    """DS9: mean / std over runs per (method, arm, test set). Never pooled into the DS1-DS8 tests."""
    sub = df[df.dataset == dataset]
    if sub.empty:
        return pd.DataFrame()
    cols = [m for m in metrics if m in sub]
    g = sub.groupby(["method", "arm", "test_set"])[cols]
    return g.mean().join(g.std(), lsuffix="_mean", rsuffix="_std").reset_index()


# ------------------------------------------------------------------ exploratory (P5.3)
def exploratory_tables(run_dirs) -> dict[str, pd.DataFrame]:
    """Flatten Liu 2D / Probe 1 / Probe 2 from run JSONs and Probe 3 files into long tables."""
    liu, p1, p2, p3 = [], [], [], []
    for d in run_dirs:
        d = Path(d)
        for j in sorted(d.glob("*.json")):
            s = json.loads(j.read_text())
            ex = s.get("exploratory")
            if not ex:
                continue
            ids = {k: s[k] for k in ("dataset", "method", "arm", "split_seed", "train_seed")}
            ids["train_fraction"] = s.get("train_fraction", 1.0)
            for t, v in ex.get("liu_2d", {}).items():
                liu.append({**ids, "test_set": t, **v})
            for t, v in ex.get("probe1", {}).items():
                row = {**ids, "test_set": t, "fused": v.get("fused")}
                row.update({f"view{k}": x for k, x in v.get("per_view", {}).items()})
                p1.append(row)
            for t, v in ex.get("probe2", {}).items():
                p2.append({**ids, "test_set": t, **{k: x for k, x in v.items() if k != "label"}})
        for j in sorted((d / "probe3").glob("*.json")) if (d / "probe3").is_dir() else []:
            s = json.loads(j.read_text())
            split, train = j.stem.split("__")[2:4]
            for r in s["rows"]:
                p3.append({"dataset": s.get("dataset"), "split_seed": int(split[5:]), "train_seed": int(train[5:]),
                           **{k: v for k, v in r.items() if k != "label"}})
    tables = {"liu_2d": pd.DataFrame(liu), "probe1": pd.DataFrame(p1), "probe2": pd.DataFrame(p2),
              "probe3": pd.DataFrame(p3)}
    for t in tables.values():
        if len(t):
            t.insert(0, "label", EXPLORATORY)
    return tables


def probe4_table(df: pd.DataFrame, metrics=("acc", "nll", "ece", "auroc_corrupted")) -> pd.DataFrame:
    """df must contain runs from the main (fraction 1.0) and probe4_frac<f> directories."""
    if df.empty or "train_fraction" not in df:
        return pd.DataFrame()
    cols = [m for m in metrics if m in df]
    out = df.groupby(["dataset", "method", "arm", "test_set", "train_fraction"])[cols].mean().reset_index()
    out.insert(0, "label", EXPLORATORY)
    return out
