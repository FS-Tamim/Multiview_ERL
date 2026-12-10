# P2.4 step 1: Optuna tuning on DS1 (val_tune only)

Run 2026-12-09, Mac CPU. Script `tune_ds1.py`; one JSON per method in `results/raw_logs/phase2_tuning/`, log in `results/raw_logs/phase2_tuning_DS1.log`.
Setup: split seed 42, 1200 train / 200 val_tune, train seed 0, 50 TPE trials (sampler seed 0), batch 128, max 200 epochs, early stopping on val_tune NLL (patience 20). Test and val_cal were never loaded. All 400 trials completed.

| Method | Best val_tune NLL | Best epoch | Layers × width | Dropout | lr | wd | Extra | Trials at 200-epoch cap | Near a range edge |
|---|---|---|---|---|---|---|---|---|---|
| TMC | 0.0032 | 45 | 2 × 128 | 0.0 | 9.2e-3 | 1.7e-4 | n/a | 5 | lr (max 1e-2) |
| ETMC | 0.0013 | 38 | 2 × 128 | 0.2 | 5.3e-3 | 3.0e-6 | n/a | 3 | n/a |
| RCML | 0.0463 | 182 | 2 × 256 | 0.5 | 8.3e-3 | 2.4e-6 | γ = 0.14 | **24** | lr |
| DBF | 0.1941 | 191 | 2 × 128 | 0.5 | 6.2e-3 | 2.0e-6 | γ = 0.75 | **16** | γ (max 1.0) |
| TMUR | 0.0124 | 60 | authors' fixed | 0.5 | 9.0e-3 | 4.3e-6 | β = 0.0013 | 3 | lr; β (min 1e-3) |
| B1 | 0.1246 | 112 | 2 × 128 | 0.5 | 2.5e-3 | 1.3e-6 | n/a | 7 | wd (min 1e-6) |
| B2-Concat | 1.8e-9 | 35 | 1 × 128 | 0.2 | 9.0e-3 | 4.1e-6 | n/a | 1 | lr |
| B2-MCD | 0.1378 (MC, 30 passes) | 57 | 1 × 256 | 0.2 | 5.3e-3 | 1.8e-6 | n/a | n/a | n/a |

(TMC/ETMC/TMUR NLLs use the Dirichlet mean; B1 uses the mean of per-view softmax without temperature. NLLs are not comparable across model families before calibration.)

## Issues found and fixed
- **B2-MCD first run duplicated B1** (44 of 50 trials identical): the objective scored the eval-mode network, so MC dropout never entered tuning. Fixed: the B2-MCD objective is now the NLL of its 30-pass MC-dropout predictive on val_tune. Re-tuned; the table shows the new result.

## For the mentor before the freeze
1. **Search-range edges.** The best lr is close to the 1e-2 maximum for TMC, RCML, TMUR and B2-Concat. Widening to 3e-2 would test whether the optimum lies outside the range.
2. **Epoch budget binds for RCML and DBF.** Their best epochs are 182 and 191 of 200, and 24/50 and 16/50 trials hit the cap. Consider raising `max_epochs` (e.g. to 400) for all methods, keeping the budget equal.
3. **B2-Concat is fully confident and correct on all 200 val_tune samples** (NLL ≈ 2e-9). Temperature fitted on val_tune then has no errors to learn from, so its calibration under conflict comes from an essentially unconstrained T. This is worth stating in the paper.
4. Mapping questions (`evidential_lambda` → RCML/DBF γ, TMUR β; TMUR architecture fixed) are listed in `task.md` P2.4.
