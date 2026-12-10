# Team 2 Experimentation Session Handoff (`experimentation/HANDOFF.md`)

> **Purpose:** Token-optimized coding & Kaggle/Colab execution handoff for Team 2 (`experimentation/`).  
> **Parent Master Handoff:** [`../HANDOFF.md`](../HANDOFF.md) (overall Team 2 research context, journal rules, & literature links).  
> **Formal Lab Ledger:** [`../information-fusion/HANDOFF.md`](../information-fusion/HANDOFF.md) (mentor sign-offs & Step 1 reproduction logs — do not overwrite). Keep `experimentation/HANDOFF.md` under ~120 lines and update it at the end of every coding session.

---

## 1. Grounded Project Context (Pointer Index — Do Not Duplicate)
* **Project & Journal:** *Information Fusion* (Elsevier; `10–35` pages, strict `<= 50` references, author-written prose, Generative AI declaration before References).
* **Team 2 Scope & Rules:** [`../GEMINI.md`](../GEMINI.md) (Team 2 only; **never read/modify/reference `team3/` or root `paper/main.tex`**).
* **Authoritative Specs (All Synchronized):**
  * Operational Rules: [`../team_work/team2_execution_setup.md`](../team_work/team2_execution_setup.md)
  * Architecture & Step 0–6 Roadmap: [`../candidate_pipelines/recommended_final_pipeline_the_diagnostic_audit_architecture.md`](../candidate_pipelines/recommended_final_pipeline_the_diagnostic_audit_architecture.md)
  * Datasets (`DS1–DS8` + `DS9 LUMA` + `DS10–DS11` backups): [`../dataset_selection/Selected_Datasets_Shortlist.md`](../dataset_selection/Selected_Datasets_Shortlist.md)
  * Models (`5` evidential + `4` trained + `3` post-hoc = `12` methods): [`../model_selection/Model_and_Training_Architecture_Plan.md`](../model_selection/Model_and_Training_Architecture_Plan.md)
  * Live Checklist (`P0.1 -> P6.3`): [`./task.md`](./task.md) | High-Level Tracker: [`../TASKS.md`](../TASKS.md)

---

## 2. Locked Experimental Protocol (Synchronized Ground Truth)
* **Active Owners (`3` Members):** **Tamim** (`DS1, DS4, DS8 + Probe 3 DS1` + Step 1/2 pilot), **Shuvodwip** (`DS2, DS3, DS5 + Probe 3 DS3 + Probe 4 DS1/DS5`), **Shuvo** (`DS6, DS7, DS9 LUMA` + Step 0 frozen LUMA extraction + Step 5/6 synthesis).
* **Splits & Seeds (`9` runs):** `60% train / 10% val_tune / 10% val_cal (untouched B4 conformal) / 20% test`; `split seeds [42, 123, 999]` $\times$ `train seeds [0, 1, 2]`.
* **Leakage & Scaling:** Equal-budget audit uses train-only `StandardScaler`; Step 1 & Authors' Defaults arm keep each repo's published normalization (also train-only). `B1` trains per-view CE losses standalone; `P4` uses separate auxiliary per-view CE MLPs (`seed = 100`, non-`B1`).
* **Stats & Diagnostics:** Friedman + Holm-Wilcoxon capped at **`<= 6` named pairs per RQ** (`DS1–DS8`, min fallback = **`6` datasets**, never `4`), 1,000-fold paired bootstrap CIs, Kendall $\tau$/Spearman $\rho_s$, `R_80`. `Liu 2D` and `Stage 4 Probes 1–4` (`Probe 2` spread quantiles of $C, K$; `Probe 3` `TMC` evidential / `B1` softmax heads) remain tagged **exploratory**.
* **Outputs:** Every Kaggle T4 GPU run writes both summary `JSON` and per-sample `.npz` score arrays immediately to `OUT_DIR`.

---

## 3. Verified Workspace State (Last Updated: `2026-12-09`, Phase 1 session)

### Done & Verified on Disk
* All 5 configs created and YAML-validated in [`./configs/`](./configs): `datasets.yaml`, `search_space.yaml`, `protocols.yaml`, `preregistration.yaml`, `environment.yaml`.
* Unified Kaggle/Colab/Local runtime helper created and tested (`local` mode): [`./src/utils/env.py`](./src/utils/env.py).
* Phase 0 core data & split modules implemented: [`./src/data/loaders.py`](./src/data/loaders.py) (`.mat`/pre-split `.mat`/HDF5/UCI/`npz` loaders + SHA-256 + `Scene15` `119d` vs `605d` guard) and [`./src/data/splits.py`](./src/data/splits.py) (`60/10/10/20` stratified split generator & disjointness/balance checks).
* Phase 0 scripts implemented in [`./phases/phase_0_data_and_freeze/`](./phases/phase_0_data_and_freeze): `verify_datasets.py`, `extract_luma_frozen.py`, `generate_splits.py`; [`./notebooks/00_step0_data_verify_and_luma.ipynb`](./notebooks/00_step0_data_verify_and_luma.ipynb) wired to execute them; unit & CLI tests passing in [`./tests/test_phase0.py`](./tests/test_phase0.py) (`python -m unittest experimentation/tests/test_phase0.py -v`: `7/7` passed).
* **Verified Real Datasets & Committed Splits (`DS6`, `DS7`, `DS9` — All 3 Shuvo Datasets Complete Locally):**
  * `DS6` (`CUB.mat`): `PASS` (`N=600, K=10, V=2, dims=[1024, 300], sha256=2fa9f3f4d750...`); `splits/DS6_splits.npz` (`360/60/60/120`, `sha256=51c865bd0f79...`).
  * `DS7` (`Animal.npz` from `AwA2`, team-agreed replacement for Baidu-blocked `AwA1`): `PASS` (`N=10,158, K=50, V=2, dims=[4096, 4096]`, frozen `AlexNet fc7 + VGG19 fc7`, `sha256=4023893204e4...`); `splits/DS7_splits.npz` (`6094/1016/1016/2032`, `sha256=3548abc9859e...`).
  * `DS9` (`LUMA` frozen via `resnet18`, `wav2vec2-base`, `bert-base-uncased`): `PASS` (`25,200` ID / `42` cls `sha256=57fa76629e21...` + `3,859` OOD / `8` cls `sha256=dd9e6e4cdc5d...`, `dims=[512, 768, 768]`); `splits/DS9_splits.npz` (`15120/2520/2520/5040`, `sha256=a0c253aea63c...`).
* Shared package `__init__.py` skeletons created under [`./src/`](./src) and chronological phase guides/launchers created in [`./phases/`](./phases) and [`./notebooks/`](./notebooks) (`00` $\rightarrow$ `06`).

* **DS1 verified & split (Tamim, 2026-12-09):** `Handwritten.mat` `PASS` (`2000/10/6`, `sha256=8a9ad81f11c0...`); `splits/DS1_splits.npz` (`1200/200/200/400`, `sha256=d094beea7496...`). Uploaded to **private** Kaggle dataset `fahimshakiltamim/team2-mv-datasets` (v1 = DS1 only).
* **DS4/DS8 local files FAIL verification:** `LandUse_21.mat` is `2100/21` but dims `20/59/40` (config `40/512/53`); `_data_dl/NUS.mat` = `2400/12/6 views`, `_data_dl/NUS_WIDE.mat` = `2000/31`, dims `65/226/145/74/129`. Need correct files or a config decision.
* **Phase 1:** `P1.1` notes done ([`P1_1_inspection_notes.md`](./phases/phase_1_reproduce_tmc_rcml/P1_1_inspection_notes.md)); `P1.2` local CPU reproduction done ([`P1_2_reproduction_results.md`](./phases/phase_1_reproduce_tmc_rcml/P1_2_reproduction_results.md)): all reproduced accuracies 0.5–2.1 pp below published; RCML mean `u` lower on corrupted than clean samples. Kaggle T4 cross-check kernel `team2-phase1-tmc-rcml-ds1` pushed (private).

### Still Pending / Un-Frozen Placeholders (Zero Hallucination Check)
* **Remaining raw data & split artifacts:** `DS1–DS5`, `DS8` `.mat` files not yet staged/verified; `team2-luma-frozen` & `team2-mv-datasets` Private Kaggle Datasets pending upload/sharing.
* **No model training/eval scripts implemented yet** inside `src/models/`, `src/protocols/`, `src/diagnostics/`, `src/evaluation/`, or `phases/phase_1..6/`. No experiment results exist yet (`main.tex` remains planning skeleton with `\todo{}`).
* `configs/preregistration.yaml`: `status: PENDING_MENTOR_FREEZE`; margins (`H1–H3`) and `preregistered_holm_pairs` remain `TO_FREEZE_BY_MENTOR`.
* `configs/environment.yaml` & `notebooks/*.ipynb`: `repository.url` / `REPO_URL` remain `TO_SET_BY_TEAM`.
* `requirements.txt`: versions unpinned until Step 2 (`DS1`) pilot passes.

---

## 4. Exact Current Milestone & Next Actions
* **Current Milestone:** **Phase 1 done; Phase 2 (`P2.1` done, `P2.2` code done)**; Phase 0 still waiting on teammates' data, DS4/DS8 file fix and mentor freeze (`P0.4`).
* **Immediate Next Tasks:**
  1. Phase 1 done (CPU + T4 identical). Copy the P1 summary into `../information-fusion/HANDOFF.md` (not in this workspace).
  2. **P2.1–P2.3 done** (metrics, io_schema, Probes 1–4, Optuna; 45 tests). DS1 Optuna tuning **done** (see `phases/phase_2_pilot_ds1/P2_4_tuning_summary_DS1.md`; lr-range edge + epoch cap questions for mentor). `run_pilot.py` ready but **blocked until mentor freeze (P0.4)**. **Phase 5 scripts ready** (`phases/phase_5_statistical_synthesis/`: aggregate, confirmatory stats, exploratory tables; 63 tests); confirmatory endpoints added to `preregistration.yaml` as `TO_FREEZE_BY_MENTOR`. Gaps: no git repo yet (runs record commit `unknown`); DS9 OOD evaluation not in `run_pilot.py`. Mentor questions listed in `task.md` P2.2–P2.4.
  3. **Mentor brief for the P0.4 freeze:** `phases/phase_0_data_and_freeze/P0_4_mentor_decision_brief.md` (includes the power limit: 6 Holm pairs need an 8/8 sweep; the 6-dataset fallback works only with 1 pair).
  4. **Tamim DS1/DS4/DS8 full runs on Kaggle (2026-12-10, UNFROZEN at user's request):** DS4/DS8 data resolved (see `task.md` P0.1); jobs `t2-ds1-pilot`, `t2-ds4-tune-pilot`, `t2-ds8-tune-a/b` → then push `t2-ds8-pilot-s*` (`kaggle/make_jobs.py`); collect with `python kaggle/collect_and_report.py`.
  5. Teammates: add DS2/DS3/DS5/DS6/DS7/DS9 as new versions of `team2-mv-datasets`; resolve DS4/DS8 files; mentor `P0.4` freeze.

---

## 5. Copy-Paste Prompt to Start a New Chat Session
```text
Read GEMINI.md, experimentation/HANDOFF.md, and experimentation/task.md first.
Stay strictly inside Team 2 scope (never read, reference, or edit team3/ or root paper/main.tex) and maintain zero hallucination (never invent numbers, file outputs, or frozen thresholds).
Continue from the exact current milestone in experimentation/HANDOFF.md (Section 4) and update experimentation/task.md + experimentation/HANDOFF.md as tasks complete.
```

---

## 6. Session Close Update Checklist (For Human / Agent)
Before closing a long chat, update only:
1. **Section 3:** Newly created/modified scripts, verified test/run outputs, and resolved placeholders.
2. **Section 4:** Checked `[x]` tasks in `task.md` and the exact next pending sub-task (`P#.#`).
