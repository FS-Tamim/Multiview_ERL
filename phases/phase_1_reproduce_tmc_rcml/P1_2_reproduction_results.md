# P1.2: TMC and RCML reproduced unchanged on DS1 (HandWritten)

Owner: Tamim. Run date: 2026-12-09.
- Script: `run_tmc_rcml_unchanged_ds1.py` (this folder)
- Raw output: `results/raw_logs/phase1/phase1_tmc_rcml_ds1.json`, log `results/raw_logs/phase1_run.log`
- Repos: TMC @ `a3272b87`, RCML @ `c9c5ab41` (see `P1_1_inspection_notes.md`)
- Environment (local run): Python 3.13.7, torch 2.15.0, macOS arm64, CPU. Seeds 0–4. About 16 s per run.
- Published numbers: RCML/ECML paper (AAAI 2024), Table 2 (normal) and Table 3 (conflictive), HandWritten row. The paper reports **10 runs**; we used **5 seeds**.

## Accuracy (%), mean ± std over 5 seeds (population std)

| Setting | Reproduced | Published | Gap (pp) | Per seed |
|---|---|---|---|---|
| TMC, its own setup (fixed 1600/400 split in `handwritten_6views.mat`) | 97.90 ± 0.20 | 98.51 ± 0.13 | −0.61 | 98.00, 98.00, 98.00, 98.00, 97.50 |
| TMC, RCML data pipeline (random 80/20), normal | 97.00 ± 0.57 | 98.51 ± 0.13 | −1.51 | 97.25, 96.00, 97.00, 97.75, 97.00 |
| RCML, normal | 97.35 ± 0.78 | 99.40 ± 0.00 | −2.05 | 98.25, 96.00, 97.25, 98.00, 97.25 |
| TMC, RCML pipeline, conflictive | 92.25 ± 0.57 | 92.76 ± 0.15 | −0.51 | 92.75, 92.50, 92.75, 92.00, 91.25 |
| RCML, conflictive | 92.90 ± 0.54 | 94.40 ± 0.05 | −1.50 | 93.75, 92.25, 92.50, 93.25, 92.75 |

Every reproduced mean is below the published one. The gaps are larger for RCML (−2.05 normal, −1.50 conflict) than for TMC. The published RCML std of 0.00 on a random 80/20 split is not reproducible: our split-to-split spread is 0.5–0.8 pp. RCML beats TMC by only 0.35 pp (normal) and 0.65 pp (conflict) here, against 0.89 and 1.64 pp in the paper; the seed spreads overlap.

## Fused uncertainty u = K / S (read-only logging, not in the papers' tables)

Conflictive test set: 175–182 of 400 test samples changed per seed (noise and conflict draws overlap, and `addNoise` can pick 0 views).

| Model | mean u, normal test set | mean u, clean part of conflict test set | mean u, corrupted part |
|---|---|---|---|
| TMC | 0.340 | 0.339 | 0.349 |
| RCML | 0.730 | 0.730 | **0.704** |

- **RCML assigns lower mean uncertainty to corrupted samples than to clean ones.** This contradicts the paper's claim that uncertainty rises for conflictive instances. It is a mean over the whole corrupted set from one recipe, so it needs per-sample AUROC (Phase 2) before we claim anything.
- TMC's uncertainty rises by only about 0.01 on corrupted samples.
- RCML's absolute u (~0.73) is about twice TMC's. This fits the running-average fusion (P1.1 notes), which averages rather than accumulates evidence.

## Paper vs. code differences (code followed, as required)

1. **Conflict parameters are code-only.** The paper says "Gaussian noise with varying levels of σ to a partial percentage" and "a portion of the instances". The only exact values are in `RCML/main.py:71`: noise σ = 0.5 on 10%, conflict on 40% of test samples. `main.py` applies them to PIE; we applied the same recipe to HandWritten.
2. **Runs:** the paper reports 10 runs; we used 5 fixed seeds (the authors' scripts are unseeded).
3. **TMC in the RCML tables** uses RCML's protocol (MinMax on all data, random 80/20). TMC's own repo uses a fixed split and scales train and test separately. Both are reported above.
4. All other deviations (seeding, the `.cuda()` redirect, sklearn tuple fix) are listed in the JSON under `deviations_from_author_code`. None changes the model, loss, data or hyperparameters.

## Kaggle T4 cross-check

Private kernel `fahimshakiltamim/team2-phase1-tmc-rcml-ds1` ran the same script with `--device cuda`, the same seeds and the same commits (Tesla T4, Python 3.13.16, torch 2.11.0+cu130, Linux). Output: `results/raw_logs/phase1_kaggle_t4/phase1/phase1_tmc_rcml_ds1.json` (+ kernel log).

- **Every per-seed accuracy is identical to the CPU run** in all 5 settings (e.g. RCML conflictive 93.75, 92.25, 92.50, 93.25, 92.75 on both), and the conflict-set mean u values match (TMC 0.339 / 0.349, RCML 0.730 / 0.704). The reproduction does not depend on hardware or torch version.
- Speed: about 100–107 s per run on the T4 vs about 16 s on the Mac CPU. These models are tiny and the authors' per-sample DataLoaders dominate, so a GPU gives no speed-up for this kind of work.
