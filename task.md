# Team 2 Experimentation & Audit Task Tracker (`task.md`)

> **Project:** Does Evidential Fusion Know When Views Disagree? An Equal-Budget Audit of Trusted Multi-View Classifiers Under Controlled View Conflict  
> **Target Journal:** *Information Fusion* (Elsevier; 10–35 pages, strict $\le 50$ references)  
> **Team 2 Members:** Shuvodwip Saha (`Shuvodwip`), Monowar Hossain Shuvo (`Shuvo`), `Tamim` | **Mentor:** Md. Hamid Hosen | **Lab Lead:** Kishor Morol  
> **Pipeline & Setup Authority:**  
> - Playbook: [`team2_execution_setup.md`](../team_work/team2_execution_setup.md)  
> - Architecture & Roadmap: [`recommended_final_pipeline_the_diagnostic_audit_architecture.md`](../candidate_pipelines/recommended_final_pipeline_the_diagnostic_audit_architecture.md)  
> - Datasets: [`Selected_Datasets_Shortlist.md`](../dataset_selection/Selected_Datasets_Shortlist.md) | Models: [`Model_and_Training_Architecture_Plan.md`](../model_selection/Model_and_Training_Architecture_Plan.md)

---

## Status Legend & Progress Overview

* `[ ]` Pending | `[/]` In Progress | `[x]` Done (verified) | `[!]` Blocked / Needs Mentor Review
* **Current Milestone:** **Phase 0 (`P0.1`–`P0.4` — Scripts Implemented & Tested; Awaiting Raw Datasets, LUMA GPU Run & Mentor Freeze)**

| Phase | Folder | Primary Notebook(s) | Owner(s) | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Phase 0: Data & Freeze** | [`phases/phase_0_data_and_freeze/`](./phases/phase_0_data_and_freeze/README.md) | [`00_step0_data_verify_and_luma.ipynb`](./notebooks/00_step0_data_verify_and_luma.ipynb) | All + Mentor | `[/]` |
| **Phase 1: Author Reproduction** | [`phases/phase_1_reproduce_tmc_rcml/`](./phases/phase_1_reproduce_tmc_rcml/README.md) | [`01_step1_reproduce_tmc_rcml_ds1.ipynb`](./notebooks/01_step1_reproduce_tmc_rcml_ds1.ipynb) | Tamim + All | `[x]` |
| **Phase 2: Code & `DS1` Pilot** | [`phases/phase_2_pilot_ds1/`](./phases/phase_2_pilot_ds1/README.md) | [`02_step2_pilot_ds1_12methods.ipynb`](./notebooks/02_step2_pilot_ds1_12methods.ipynb) | Tamim + All | `[ ]` |
| **Phase 3: Batch 1 (`DS1–DS4`)** | [`phases/phase_3_batch1_core_ds1_ds4/`](./phases/phase_3_batch1_core_ds1_ds4/README.md) | [`03_step3_4_run_tamim_ds1_ds4_ds8.ipynb`](./notebooks/03_step3_4_run_tamim_ds1_ds4_ds8.ipynb), [`04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb`](./notebooks/04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb) | Tamim, Shuvodwip | `[ ]` |
| **Phase 4: Batch 2 (`DS5–DS9` + `Probe 4`)** | [`phases/phase_4_batch2_full_ds5_ds9/`](./phases/phase_4_batch2_full_ds5_ds9/README.md) | Notebooks `03`, `04`, [`05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb`](./notebooks/05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb) | Tamim, Shuvodwip, Shuvo | `[ ]` |
| **Phase 5: Statistical Synthesis** | [`phases/phase_5_statistical_synthesis/`](./phases/phase_5_statistical_synthesis/README.md) | [`06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb) | Shuvo + All | `[ ]` |
| **Phase 6: Paper & Submission** | [`phases/phase_6_paper_artifacts/`](./phases/phase_6_paper_artifacts/README.md) | [`06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb) | Authors + Mentor | `[ ]` |

---

## Phase 0 — Data Ingestion, Verification, Frozen LUMA & Pre-Registration Lock
**Folder:** [`phases/phase_0_data_and_freeze/`](./phases/phase_0_data_and_freeze/README.md) | **Notebook:** [`00_step0_data_verify_and_luma.ipynb`](./notebooks/00_step0_data_verify_and_luma.ipynb)

- [/] **P0.1 — Gather & Verify Tabular Multi-View `.mat` Files (`DS1–DS8`)** *(Owner: All)*
  - **Tamim's datasets done 2026-12-10:** `DS1` PASS. **`DS4`** `LandUse_21.mat` PASS (`2100/21`, dims `20/59/40`, `sha256=6441fc42e84a...`; identical to the public Awesome-Multi-View copy). The config's earlier `40/512/53` had no source file, so `configs/datasets.yaml` now uses `20/59/40`. **`DS8`** built from the official NUS-WIDE-OBJECT low-level features by [`build_ds8_nuswide_object.py`](./phases/phase_0_data_and_freeze/build_ds8_nuswide_object.py) → `data_raw/NUSWIDE.npz` PASS (`30000/31`, dims `64/144/73/128/225` after dropping an all-zero padding column; 6,047 multi-label images → first positive class alphabetically, flag stored; `sha256=80c1dace0985...`).
  - Fetch feature files in priority order: `RCML` (`jiajunsi/RCML`) $\rightarrow$ `TMC` (`Han-Zongbo/TMC`) $\rightarrow$ `YilinZhang107/Multi-view-Datasets` (and UCI #72 for `DS1`).
  - `phases/phase_0_data_and_freeze/verify_datasets.py` + `src/data/loaders.py` implemented & unit-tested (`tests/test_phase0.py`, `7/7` pass): verifies $(N, K, V, d_v)$ dimensions for `DS1–DS8`, rejects **`Scene15` `605d` `LandUse-21` swap** (requires `119d` `20/59/40`), and logs SHA-256 checksums. Verified on disk: **`DS6`** (`CUB.mat`, `600/10/2`, `sha256=2fa9f3f4d750...`) & **`DS7`** (`Animal.npz`, `AwA2` stratified `10,158/50/2` frozen `AlexNet+VGG19`, `sha256=4023893204e4...`).
  - **Pass Gate (Pending Data):** Gather/verify `DS1–DS5, DS8`; commit full SHA-256 manifest, upload shared Private Kaggle Dataset (`team2-mv-datasets`), and set `repository.url` in [`configs/environment.yaml`](./configs/environment.yaml).
- [/] **P0.2 — Extract Frozen `DS9 (LUMA)` Embeddings Once** *(Owner: Shuvo)*
  - `phases/phase_0_data_and_freeze/extract_luma_frozen.py` implemented, Kaggle T4 GPU extraction completed, and local verification passed (`verify_datasets.py --include-luma --strict`):
    - `luma_id_frozen.npz`: `25,200` ID samples, `42` classes, `dims=[512, 768, 768]`, `sha256=57fa76629e21...`
    - `luma_ood_frozen.npz`: `3,859` OOD samples, `8` classes, `dims=[512, 768, 768]`, `sha256=dd9e6e4cdc5d...`
  - **Pass Gate (Pending Kaggle Dataset Upload):** Upload `luma_id_frozen.npz`, `luma_ood_frozen.npz`, `luma_manifest.json` to Private Kaggle Dataset `team2-luma-frozen` (shared with team).
- [/] **P0.3 — Generate & Commit Deterministic `60 / 10 / 10 / 20` Split Indices** *(Owner: All)*
  - **2026-12-10:** `DS4_splits.npz` (`1260/210/210/420`, `sha256=684a18154462...`) and `DS8_splits.npz` (`18000/3000/3000/6000`, `sha256=5ddfe9bce3d7...`); `DS1` regenerated identically (`d094beea7496...`). Note: `generate_splits.py` overwrites `splits_manifest.json`; other datasets' entries were merged back.
  - `phases/phase_0_data_and_freeze/generate_splits.py` + `src/data/splits.py` implemented & unit-tested across all `DS1–DS9` sizes for split seeds **`42, 123, 999`** (`60% train / 10% val_tune / 10% val_cal / 20% test`). Generated & verified on disk: **`DS6_splits.npz`** (`360/60/60/120`, `sha256=51c865bd0f79...`), **`DS7_splits.npz`** (`6094/1016/1016/2032`, `sha256=3548abc9859e...`), and **`DS9_splits.npz`** (`15120/2520/2520/5040`, `sha256=a0c253aea63c...`).
  - **Pass Gate (Pending Data):** Generate & commit remaining `{DS1..DS5, DS8}_splits.npz` + `splits_manifest.json` in [`splits/`](./splits).
- [ ] **P0.4 — Pre-Registration Design Freeze (Mentor Sign-Off)** *(Owner: Mentor + All)*
  - **Decision brief ready 2026-12-10 (Tamim):** [`P0_4_mentor_decision_brief.md`](./phases/phase_0_data_and_freeze/P0_4_mentor_decision_brief.md) gathers every open decision. **Key finding:** with exact Wilcoxon and Holm, 6 pairs per RQ on 8 datasets is significant only if a method wins on all 8; with the 6-dataset fallback, nothing can reach significance unless an RQ has exactly 1 pair.
  - Populate all `TO_FREEZE_BY_MENTOR` fields in [`configs/preregistration.yaml`](./configs/preregistration.yaml): $\le 6$ named Holm-Wilcoxon comparison pairs per RQ (`RQ1–RQ4`), $\delta$ (`H1`), NI margin (`H2`), Kendall $\tau$ threshold (`H3`), coverage (`80%` for $R_{80}$), exact `B5` score (`pairwise disagreement + JSD`), `P1` rates (`10/30/50%`), `P3` $\sigma$ grid, `15`-bin ECE, and `P4` aux selector `seed = 100`.
  - **Pass Gate:** Frozen parameters dated and signed off in [`HANDOFF.md`](../information-fusion/HANDOFF.md) and [`main.tex`](../information-fusion/team2/paper/main.tex) **before any test run**.

---

## Phase 1 — Unchanged Author Code Reproduction & `TMC` Conflict Audit (`DS1`)
**Folder:** [`phases/phase_1_reproduce_tmc_rcml/`](./phases/phase_1_reproduce_tmc_rcml/README.md) | **Notebook:** [`01_step1_reproduce_tmc_rcml_ds1.ipynb`](./notebooks/01_step1_reproduce_tmc_rcml_ds1.ipynb)

- [x] **P1.1 — Inspect Official Conflict/Noise Implementations (`TMC` & `RCML`)** *(Owner: Tamim + All)*
  - **Done 2026-12-09:** line-level notes in [`P1_1_inspection_notes.md`](./phases/phase_1_reproduce_tmc_rcml/P1_1_inspection_notes.md) (TMC @ `a3272b87`, RCML @ `c9c5ab41`). Key: TMC ICLR code has **no** conflict/noise code; RCML `addConflict` uses the first *dataset* (usually train) sample of `(y+1) mod K`; RCML MinMax is fitted before the split; both fusions depend on view order.
  - Clone [`Han-Zongbo/TMC`](https://github.com/Han-Zongbo/TMC) and [`jiajunsi/RCML`](https://github.com/jiajunsi/RCML); inspect how `TMC` injects noise/conflict (`Gaussian noise` / corruption) vs. `RCML`'s `data.py` `addConflict()` (first sample of `y+1`).
  - **Pass Gate:** Exact line-level notes documented before making any general claims about TMVC conflict protocols.
- [x] **P1.2 — Reproduce `TMC` and `RCML` Unchanged on `DS1 (Handwritten)`** *(Owner: Tamim)*
  - **Local CPU run done 2026-12-09 (5 seeds):** [`P1_2_reproduction_results.md`](./phases/phase_1_reproduce_tmc_rcml/P1_2_reproduction_results.md). Normal: TMC `97.00±0.57` (pub. `98.51`), RCML `97.35±0.78` (pub. `99.40`). Conflict: TMC `92.25±0.57` (pub. `92.76`), RCML `92.90±0.54` (pub. `94.40`). RCML mean `u` is **lower** on corrupted than on clean test samples (`0.704` vs `0.730`).
  - **Kaggle T4 cross-check done:** identical per-seed accuracies and u values to the CPU run (T4 ~6× slower for these tiny models). **Only remaining step:** copy the summary into `information-fusion/HANDOFF.md` (not in this workspace).
  - Run `phases/phase_1_reproduce_tmc_rcml/run_tmc_rcml_unchanged_ds1.py` using each repo's **authors' code, defaults, splits, and repo normalization** (shared data loader only). If paper and code differ, follow the code and log the difference.
  - **Pass Gate:** Reproduced clean & conflict accuracy/uncertainty metrics vs. reported paper numbers logged in [`HANDOFF.md`](../information-fusion/HANDOFF.md).

---

## Phase 2 — Shared Core `src/` Implementation & `DS1` Full 12-Method Pilot
**Folder:** [`phases/phase_2_pilot_ds1/`](./phases/phase_2_pilot_ds1/README.md) | **Notebook:** [`02_step2_pilot_ds1_12methods.ipynb`](./notebooks/02_step2_pilot_ds1_12methods.ipynb)

- [x] **P2.1 — Implement Data Loaders, Train-Only Scalers & Unbiased `P4` Selector (`src/data/`, `src/protocols/`)** *(Owner: All)*
  - **Progress 2026-12-09 (Tamim):** [`src/data/scalers.py`](./src/data/scalers.py) (train-only `standard` / `minmax`), [`src/protocols/conflict.py`](./src/protocols/conflict.py) (`P1–P3` on test arrays only + `p4_select`), [`src/diagnostics/liu_2d.py`](./src/diagnostics/liu_2d.py); [`tests/test_phase2_protocols.py`](./tests/test_phase2_protocols.py) `11/11` pass (with Phase 0: `18/18`). DS1 smoke test OK (P1 = 10 fixed prototypes, P2 = 38–152 distinct donors).
  - **Implementation choices to confirm (not in spec):** samples drawn uniformly (not stratified), one `v*` per sample uniformly; `P3` noise added in train-scaled space; `difBetP` = max over subsets = total-variation distance of BetP; `P4` qualifies if any two views' aux predictions differ.
  - `P4` aux trainer done: [`src/models/baselines/view_mlp.py`](./src/models/baselines/view_mlp.py) `train_p4_aux` (seed `100`, rejects `0/1/2`). Aux hyperparameters (`1×128`, lr `1e-3`) are **provisional**.
  - Implement train-only `StandardScaler` (equal-budget arm) and repo normalization (defaults arm) strictly on the `60%` train split (`src/data/scalers.py`).
  - Implement `P1` (first test sample of `(y+1) mod K`), `P2` (random other-class test sample), `P3` (`N(0, sigma^2 I)`, $\sigma \in \{0.1, 0.25, 0.5, 1.0, 2.0\}$), `P4` (**separate auxiliary per-view CE MLPs trained with `seed = 100`**, never `B1`'s heads; $\ge 5\%$ qualification check), and `Liu 2D` ($\langle m(\emptyset), \text{difBetP} \rangle$).
  - **Pass Gate:** Unit tests confirm zero test/val leakage and `P4` selector independence from `B1`.
- [/] **P2.2 — Implement `5` Evidential Models & `7` Baseline Configs (`src/models/`)** *(Owner: Tamim, Shuvodwip, Shuvo)*
  - **Progress 2026-12-09 (Tamim):** shared [`src/models/common.py`](./src/models/common.py) (`ViewMLP`, EDL loss), [`train.py`](./src/models/train.py) (Adam, val_tune-NLL early stopping, best-epoch restore; `patience=None` = authors' last-epoch arm), **`TMC` (A1)** and **`RCML` (A4)** in [`src/models/evidential/`](./src/models/evidential), `PerViewCE` (B1 backbone). [`tests/test_phase2_models.py`](./tests/test_phase2_models.py): TMC and RCML forward + loss **match the authors' code numerically** (weights copied); all tests `23/23` pass.
  - **Smoke test** [`phases/phase_2_pilot_ds1/smoke_test_ds1.py`](./phases/phase_2_pilot_ds1/smoke_test_ds1.py) (DS1, split 42, train seed 0, provisional untuned hparams, ~20 s CPU) runs cleanly and writes `JSON + .npz` to `results/raw_logs/phase2_smoke/`. Not a result; notes: both models hit the 200-epoch cap at lr `1e-3`; P4 fraction on DS1 = `0.40`.
  - **All 12 methods implemented (2026-12-09):** `ETMC` (A2, tabular adaptation: pseudo-view on concatenated scaled views; authors' code is RGB-D only), `DBF` (A8, port of `DBF_uncertainty` @ `79b7d56b`, forward/loss/gradients match the authors' code), `TMUR` (A14, wrapper that loads the authors' `model.py` @ `8d58cbea` at runtime because the repo has **no licence**; schedules match the authors' code exactly); [`softmax_baselines.py`](./src/models/baselines/softmax_baselines.py): `B1` shared T, `B1-PV`, `B2-Concat`, `B2-MCD` (S=30), `B3` (M=5), `B4` split conformal on `val_cal`, `B5` disagreement + JSD. Tests `31/31` pass (all test files).
  - **12-method DS1 smoke test passes** (~72 s CPU, provisional hparams, not a result).
  - **Paper-vs-code findings:** **TMUR** `main.py:308` and **ETMC** `train_ETMC_*.py` (val loader = `test` folder; drives early stopping, LR schedule and checkpoint) both select the model on the **test** set (leakage; our pipeline uses val_tune). DBF trains a fixed 1000 epochs, its `val_loader` is unused.
  - **Open spec questions (mentor):** (1) B4 uncertainty score: on DS1 the conformal sets are size 0 or 1, so set size ranks *empty* sets (the uncertain ones) as most certain (AUROC < 0.5); proposal: count an empty set as maximal uncertainty, or use 1 − max p. (2) B3 member seeds (provisional `1000 + 10·train_seed + m`). (3) B2-MCD dropout for the smoke test fixed at 0.2 (spec grid {0.1, 0.2, 0.5}). (4) ETMC tabular adaptation.
  - **Evidential (`5`):** `tmc.py` (`A1`), `etmc.py` (`A2`), `rcml.py` (`A4`), `dbf.py` (`A8`), `tmur.py` (`A14` — verify public code runs cleanly on `DS1`).
  - **Baselines (`4` trained + `3` post-hoc on `B1`):**
    - `b1_late_fusion.py`: each view's MLP trained **with its own per-view CE loss**, averaged probabilities, shared $T > 0$ (`B1`) & per-view $T^v > 0$ (`B1-PV`) fitted on `val_tune`.
    - `b2_concat.py` (`RQ1, RQ2 entropy, RQ3, RQ4` only), `b2_mcd.py` (`dropout in {0.1, 0.2, 0.5}`, $S=30$ passes), `b3_ensemble.py` (`M=5` copies of `B1` tuned config).
    - `b4_conformal.py` (split-conformal calibrated strictly on untouched **`10% val_cal`**, $\alpha=0.10$), `b5_disagree.py` (pairwise disagreement + JSD on `B1`).
  - **Pass Gate:** Equal search space (`1–2` layers, `{64,128,256}`, Adam, `50` Optuna TPE trials on Split 1 `val_tune`, max `200` epochs, batch `128`, `patience 20` on `val_tune` NLL) verified across all `9` trained models.
- [x] **P2.3 — Implement Probes 1–4, Metrics & `JSON + .npz` Output Schema (`src/diagnostics/`, `src/evaluation/`)** *(Owner: Shuvo + All)*
  - **Progress 2026-12-09 (Tamim):** [`src/evaluation/metrics.py`](./src/evaluation/metrics.py) (acc, NLL, Brier, 15-bin ECE, AURC, `R_80`, detection AUROC), [`io_schema.py`](./src/evaluation/io_schema.py) (one JSON + one `.npz` per run, `validate_run`), [`src/diagnostics/probes.py`](./src/diagnostics/probes.py) (Probes 1–3, tagged EXPLORATORY), [`src/models/registry.py`](./src/models/registry.py), [`src/tuning/optuna_search.py`](./src/tuning/optuna_search.py). Tests pass across 5 files.
  - **Interpretations to confirm:** Probe 1 ratio computed on the same samples before/after corruption; Probe 2 "K" read as `1/(1−C)`, `r_sing` = share of (sample, pair) with `1−C < 1e-4`; Probe 3 evidential rules Dempster / RCML running average / evidence sum / DBF discount on TMC heads.
  - Probe 4 wired: `run_pilot.py --train-fraction 0.25|0.5` (stratified, nested subsets; scaler fitted on the subset; outputs in `probe4_frac<f>/`, tagged exploratory). Tests now `45/45`.
  - `Probe 1` ($\rho_{\text{scale}}^v$), `Probe 2` (full spread: median, IQR, 95th pct, max of pairwise $C, K$ + $r_{\text{sing}}$), `Probe 3` (fixed **`TMC` heads** for evidential rules; fixed **`B1` heads** for Softmax Mean/Product across $V=2..6$), `Probe 4` (`25%/50%/100%` retraining).
  - Save **one summary `JSON` + one per-sample `.npz` score array** after every run (`src/evaluation/io_schema.py`).
  - **Pass Gate:** Schema validator confirms `JSON + .npz` keys match Step 5 bootstrap requirements.
- [/] **P2.4 — Execute Full `DS1 (Handwritten)` Pilot & Timing Gate** *(Owner: Tamim)*
  - **Tuning done (val_tune only, allowed before freeze):** 50 TPE trials × 8 methods on split 42, ~42 min CPU, all 400 trials complete. Summary + mentor questions: [`P2_4_tuning_summary_DS1.md`](./phases/phase_2_pilot_ds1/P2_4_tuning_summary_DS1.md). B2-MCD objective fixed to use its MC-dropout predictive (first run duplicated B1). Open: lr at the 1e-2 edge for 4 methods; RCML/DBF hit the 200-epoch cap.
  - **Runner ready:** [`run_pilot.py`](./phases/phase_2_pilot_ds1/run_pilot.py) (12 methods × 2 arms × 9 runs × 23 test sets + P4, Liu 2D, Probes 1–3); synthetic end-to-end test [`tests/test_pilot_runner.py`](./tests/test_pilot_runner.py) passes. **Blocked by design** until `configs/preregistration.yaml` status = `FROZEN` (P0.4); `--allow-unfrozen` writes to `runs/<DS>_UNFROZEN/` for engineering checks only.
  - **Disclosure for mentor:** the P2.2 smoke tests (`results/raw_logs/phase2_smoke/`) computed DS1 test metrics with provisional hparams before the freeze. They are engineering checks, not results, and were not used for any design choice.
  - **Mapping questions:** `evidential_lambda` → RCML/DBF `gamma`, TMUR `beta` (none for TMC/ETMC); TMUR architecture kept fixed (only lr, wd, dropout, beta tuned).
  - Run `02_step2_pilot_ds1_12methods.ipynb`: all `12` methods (`5` evidential [default + 50 Optuna] + `7` baselines) $\times$ `9` runs (`3 split × 3 train seeds`) $\times$ `Clean + P1–P4` + `Liu 2D` + `Probes 1–3`.
  - **Pass Gate:** Pilot finishes cleanly; wall-clock T4 GPU timing confirms total budget (`~45–60` GPU-hrs across 3 members); **pin exact package versions in `requirements.txt`** and freeze repo commit hash.

---

## Phase 3 — Batch 1 Core Multi-View Execution (`DS1–DS4` + `Probe 3`)
**Folder:** [`phases/phase_3_batch1_core_ds1_ds4/`](./phases/phase_3_batch1_core_ds1_ds4/README.md) | **Notebooks:** [`03_step3_4_run_tamim_ds1_ds4_ds8.ipynb`](./notebooks/03_step3_4_run_tamim_ds1_ds4_ds8.ipynb), [`04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb`](./notebooks/04_step3_4_run_shuvodwip_ds2_ds3_ds5.ipynb)

- [/] **P3.1 — Run `DS1` (Handwritten) & `DS4` (LandUse-21) + `Probe 3 (DS1)` on T4 GPU** *(Owner: Tamim)*
  - **Running on Kaggle 2026-12-10 (UNFROZEN, at the user's request; outputs tagged and kept separate):** private bundle `fahimshakiltamim/team2-tamim-bundle`; jobs from [`kaggle/make_jobs.py`](./kaggle/make_jobs.py): `t2-ds1-pilot`, `t2-ds4-tune-pilot` (CPU). The runner saves everything needed to reuse results without retraining, in `models/`: every trained network (`*.pt`: weights + hparams + training info, B3 members separately), the train-only scaler and the P4 aux selector per split/arm; reload with [`src/models/saved.py`](./src/models/saved.py) (`load_model`, `load_scaler`; test `test_saved_models.py`). DS4 job v4 started before scaler/aux saving: recreated locally by `backfill_reuse_artifacts.py` (`results/raw_logs/backfill_models/DS4/`). Kaggle limit: 5 concurrent CPU sessions per account. TMUR defaults use the authors' per-dataset β/γ (LandUse21, NUS); DBF has no DS4/DS8 preset → its HandWritten preset. Report: [`kaggle/collect_and_report.py`](./kaggle/collect_and_report.py) → `results/tables/tamim_summary.md`.
- [ ] **P3.2 — Run `DS2` (Scene15) & `DS3` (Caltech-20) + `Probe 3 (DS3)` on T4 GPU** *(Owner: Shuvodwip)*
- [ ] **P3.3 — Batch 1 Integrity Check** *(Owner: All)*
  - **Pass Gate:** All `DS1–DS4` `JSON + .npz` outputs saved and verified (`0` missing `method × protocol × split × seed` cells).

---

## Phase 4 — Batch 2 Full Suite Execution (`DS5–DS9` + `Probe 4`)
**Folder:** [`phases/phase_4_batch2_full_ds5_ds9/`](./phases/phase_4_batch2_full_ds5_ds9/README.md) | **Notebooks:** Notebooks `03`, `04`, [`05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb`](./notebooks/05_step3_4_run_shuvo_ds6_ds7_ds9.ipynb)

- [ ] **P4.1 — Run `DS5` (HMDB51) + `Probe 4` (`25%/50%/100%` on `DS1, DS5`) on T4 GPU** *(Owner: Shuvodwip)*
- [ ] **P4.2 — Run `DS6` (CUB-10), `DS7` (Animal), & `DS9` (`LUMA` ID + `3,859` OOD) on T4 GPU** *(Owner: Shuvo)*
  - *(Note: Once `DS5` & `DS6` finish, the `>= 6`-dataset statistical fallback $p_{\min}=0.03125 < 0.05$ is secured; note `DS6` `val_cal = 60` sample variance.)*
- [/] **P4.3 — Run `DS8` (NUS-WIDE-OBJECT) on T4 GPU** *(Owner: Tamim)*
  - **Parallel over 4 team Kaggle accounts (owners agreed; tokens stored locally only, never in the repo):** `fahimshakiltamim` (DS1, DS4, DS8 tune-a/b), `tamim2500`, `shegufatasnim`, `zaimataheri1704054` (8 single-method DS8 tuning jobs + 9 DS8 pilot shards, one per split × train seed). Each account has its own private `team2-tamim-bundle`. [`kaggle/orchestrate_ds8.py`](./kaggle/orchestrate_ds8.py) adds the DS8 tuning JSONs to the bundles and launches the shards automatically.
  - **Running on Kaggle 2026-12-10 (UNFROZEN):** tuning split over `t2-ds8-tune-a` (TMC/ETMC/RCML/DBF) and `t2-ds8-tune-b` (TMUR/B1/B2-Concat/B2-MCD), then `t2-ds8-pilot-s{42,123,999}` (one kernel per split seed, ~12 h Kaggle limit).
- [ ] **P4.4 — Full `9`-Dataset Run-Log Completeness Check** *(Owner: All)*
  - **Pass Gate:** All `DS1–DS9` `JSON + .npz` files and `Probes 1–4` logs collected from the exact same committed repository hash.

---

## Phase 5 — Centralized Statistical & Diagnostic Synthesis
**Folder:** [`phases/phase_5_statistical_synthesis/`](./phases/phase_5_statistical_synthesis/README.md) | **Notebook:** [`06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb)

- [ ] **P5.1 — Merge All 3 Members' Logs & Verify Zero Missing Cells** *(Owner: Shuvo + All)*
  - **Code ready 2026-12-09 (Tamim):** [`aggregate_logs.py`](./phases/phase_5_statistical_synthesis/aggregate_logs.py) validates every JSON + `.npz`, writes `results/tables/all_runs.csv` + `integrity_report.json`, and exits 1 on any missing cell (12 methods `optuna50` + 5 evidential `defaults` × 9 runs × 24 test sets), any non-`FROZEN` run, or more than one / unknown git commit. `run_pilot.py` now records the git commit in every run (before, it always wrote `unknown`). **Note:** `team2/` is not a git repository yet, so runs record `unknown` and this check fails until the code is committed (P2.4 gate).
- [ ] **P5.2 — Run Pre-Registered Confirmatory Inference (`RQ1–RQ4`)** *(Owner: Shuvo + All)*
  - **Synthesis script ready 2026-12-09 (Tamim):** [`run_demsar_and_bootstrap.py`](./phases/phase_5_statistical_synthesis/run_demsar_and_bootstrap.py) + [`src/evaluation/synthesis.py`](./src/evaluation/synthesis.py): reads every endpoint, pair list and margin from `preregistration.yaml` and **refuses** any RQ that is not frozen (never defaults). New template block `confirmatory_endpoints` (metric, test sets, arm per RQ; RQ3 P1/P2 sets + methods) added for the mentor to fill. H1 = CI inside ±δ, H2 = CI lower bound > −margin (direction-aware): reading to be confirmed at the freeze. DS9 summarised separately. **Gap:** `run_pilot.py` does not yet evaluate the DS9 LUMA OOD set (3,859 samples); needed before P4.2. Tests [`test_phase5_synthesis.py`](./tests/test_phase5_synthesis.py) `11/11` (all files `63/63`).
  - **Code ready 2026-12-09 (Tamim):** [`src/evaluation/stats.py`](./src/evaluation/stats.py) (paired bootstrap CI over runs, Friedman, Holm-corrected exact Wilcoxon with a hard cap of 6 pre-registered pairs and an error if none are frozen, Kendall τ / Spearman ρ) and [`src/evaluation/aggregate.py`](./src/evaluation/aggregate.py) (collect runs → table, `missing_cells` for P3.3/P4.4/P5.1, paired per-sample loader). Tests [`tests/test_phase5_stats.py`](./tests/test_phase5_stats.py) `7/7` pass on synthetic data.
  - Compute per-dataset paired differences + 1,000-fold paired bootstrap 95% CIs (`Delta AUROC`, `Delta NLL`, `Delta R_80`).
  - Run omnibus Friedman + two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction across `DS1–DS8` over the **$\le 6$ pre-registered pairs per RQ** (`Kendall tau` & `Spearman rho_s` on `P1 vs P2`; `D7` validation curves; separate `DS9 LUMA` OOD/external validity report).
  - **Pass Gate:** Pre-registered result tables generated cleanly; null findings preserved as observed.
- [ ] **P5.3 — Generate Exploratory Diagnostic Figures & Tables (`Liu 2D`, `Probes 1–4`)** *(Owner: Shuvodwip + All)*
  - **Code ready 2026-12-09 (Tamim):** [`generate_exploratory_probes.py`](./phases/phase_5_statistical_synthesis/generate_exploratory_probes.py) → `results/tables/exploratory_{liu_2d,probe1,probe2,probe3,probe4}.csv` (every row labelled EXPLORATORY) + `results/figures/exploratory_liu_2d.pdf`. Checked on synthetic runs only.
  - **Pass Gate:** Every `Liu 2D` and `Probe 1–4` output explicitly tagged **exploratory** (never pooled into confirmatory Holm tests).

---

## Phase 6 — Paper Artifacts, Reproducibility Audit & *Information Fusion* Submission
**Folder:** [`phases/phase_6_paper_artifacts/`](./phases/phase_6_paper_artifacts/README.md) | **Notebook:** [`06_step5_6_aggregate_stats_and_plots.ipynb`](./notebooks/06_step5_6_aggregate_stats_and_plots.ipynb)

- [ ] **P6.1 — Export LaTeX Tables & Vector PDF/SVG Figures** *(Owner: Shuvo + All)*
  - Export scripts populate [`results/tables/`](./results/tables) and [`results/figures/`](./results/figures) and copy into [`information-fusion/team2/paper/`](../information-fusion/team2/paper).
- [ ] **P6.2 — Fresh-Clone Reproducibility & Public Release Check** *(Owner: All)*
  - Verify a fresh clone reproduces at least one summary table from committed outputs; package conflict suite & per-run logs with dataset licenses.
- [ ] **P6.3 — Author-Written Manuscript & Compliance Audit** *(Owner: Shuvo, Shuvodwip, Tamim + Mentor)*
  - Authors write all prose in [`main.tex`](../information-fusion/team2/paper/main.tex) (no `\todo{}` left; every number cites a committed script/output).
  - Verify `10–35` pages, strict **$\le 50$ references** with DOIs, internal non-Team-2 review logged in [`HANDOFF.md`](../information-fusion/HANDOFF.md), and **Generative AI declaration** placed before References.
