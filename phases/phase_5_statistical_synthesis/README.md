# Phase 5: Centralized Aggregation & Statistical Synthesis

* **Tracker:** [`../../task.md`](../../task.md) (`P5.1`–`P5.3`)
* **Launcher Notebook:** [`../../notebooks/06_step5_6_aggregate_stats_and_plots.ipynb`](../../notebooks/06_step5_6_aggregate_stats_and_plots.ipynb)
* **Owner:** Shuvo + All

## Scripts in This Folder (implemented 2026-12-09; logic in `src/evaluation/synthesis.py`, tests in `tests/test_phase5_synthesis.py`)
1. `aggregate_logs.py`: Merge all 3 teammates' `JSON + .npz` outputs and validate zero missing `(dataset, method, protocol, split, train_seed)` tuples.
2. `run_demsar_and_bootstrap.py`: Pre-registered Friedman + Holm-Wilcoxon ($\le 6$ named pairs/RQ across `DS1–DS8`), 1,000-fold paired bootstrap CIs, Kendall $\tau$/Spearman $\rho_s$, `R_80`/`AURC`, plus a separate `DS9` summary (in-distribution test sets only; the 3,859-sample OOD set is not yet evaluated by `run_pilot.py`).
3. `generate_exploratory_probes.py`: Generate `Liu 2D` and `Probes 1–4` tables/plots (tagged **exploratory**).

Order: `aggregate_logs.py --datasets DS1 ... DS9` → `run_demsar_and_bootstrap.py` → `generate_exploratory_probes.py --datasets ...`. The confirmatory script refuses to run until `configs/preregistration.yaml` is FROZEN with all endpoints, pairs and margins filled.

## Exit Gate
* All confirmatory and exploratory statistical outputs validated without missing cells.
