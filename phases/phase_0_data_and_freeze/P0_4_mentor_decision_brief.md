# P0.4 decision brief for the mentor (Team 2)

Prepared 2026-12-10 by Tamim. The confirmatory runs are blocked until these decisions are made. Every decision is entered in [`configs/preregistration.yaml`](../../configs/preregistration.yaml) (status → `FROZEN`, with the date) and recorded in the lab ledger before anyone touches the test split. The code refuses to run while any field is unfrozen.

Where we propose a default, it is marked **Proposal**. Margins and pairs have no proposal: those are your call.

---

## 1. Statistical power: read this first

The exact two-sided Wilcoxon test has very few attainable p-values with 6–8 datasets. Computed with `scipy` (exact method, no ties):

W⁻ is the sum of the ranks (by |difference|) of the datasets where A loses; W⁻ = 0 means A wins on every dataset.

| Datasets | Smallest attainable p | Holm, 1 pair (α 0.05) | 2 pairs (0.025) | 3 pairs (0.0167) | 6 pairs (0.0083) |
|---|---|---|---|---|---|
| 8 (DS1–DS8) | 0.0078, 0.0156, 0.0234, 0.0391 | W⁻ ≤ 3 | W⁻ ≤ 2 | W⁻ ≤ 1 | **W⁻ = 0 (8/8 sweep)** |
| 7 | 0.0156, 0.0313, 0.0469 | W⁻ ≤ 2 | W⁻ = 0 | W⁻ = 0 | **impossible** |
| 6 (the pre-registered fallback) | 0.0313, 0.0625 | W⁻ = 0 | **impossible** | **impossible** | **impossible** |

(These are the first Holm step; later steps use 0.05/(m−1), 0.05/(m−2), …)

Consequences:
- With 6 pairs per RQ and all 8 datasets, the first Holm step needs one method to beat the other on every dataset.
- If DS4/DS8 cannot be fixed (section 4) and we fall back to 6 datasets, **no confirmatory pair can ever be significant unless that RQ has exactly one pair.** The `minimum_statistical_fallback: 6` in the template only holds for a single pair.
- **Decide:** the number of pairs per RQ (fewer pairs means more power), and what happens if fewer than 8 datasets are available.

## 2. Fields to freeze in `preregistration.yaml`

| Field | Status in the template | Decision needed |
|---|---|---|
| `H1_equivalence_delta` | empty | δ for clean calibration equivalence, in the units of the RQ1 metric |
| `H2_non_inferiority_margin` | empty | AUROC margin (B5 vs evidential) |
| `H3_kendall_tau_threshold` | empty | τ below which the P1 vs P2 ranking counts as collapsed |
| `preregistered_holm_pairs` RQ1 / RQ2 / RQ4 | empty | ≤ 6 named `(A, B)` pairs each (see section 1). The defaults arm is written as `TMC@defaults`. |
| `confirmatory_endpoints` RQ1 | empty | **One** primary metric (ece, nll, brier or aurc); each extra metric multiplies the tests. Test set: **Proposal** `clean`. |
| `confirmatory_endpoints` RQ2 | metric `auroc_corrupted` | Which test sets are averaged: P1/P2/P3 at which rates and σ, with or without P4. Note that B2-Concat is allowed in RQ2 only with entropy (`search_space.yaml`). |
| `confirmatory_endpoints` RQ4 | metric `risk_80` | Test sets |
| `confirmatory_endpoints` RQ3 | metric `auroc_corrupted` | Which P1 and P2 sets (e.g. both at rate 0.3) and which methods are ranked |
| Already in the template | `coverage 0.80`, B5 = pairwise disagreement, rates 10/30/50 %, σ grid {0.1, 0.25, 0.5, 1, 2}, 15-bin ECE, P4 seed 100 | Confirm |

How the code reads the margins, to confirm:
- **H1 (equivalence):** the paired-bootstrap 95 % CI of (A − B) lies inside ±δ, on each dataset.
- **H2 (non-inferiority):** the CI lower bound is above −margin, flipped for metrics where lower is better.

## 3. Equal-budget tuning (DS1 results: [`P2_4_tuning_summary_DS1.md`](../phase_2_pilot_ds1/P2_4_tuning_summary_DS1.md))

1. **Learning-rate range.** The best lr is near the 1e-2 maximum for TMC, RCML, TMUR and B2-Concat. **Proposal:** widen to [1e-4, 3e-2] for all methods and re-tune (about 45 min CPU for DS1).
2. **Epoch cap.** RCML and DBF reach their best at epochs 182 and 191 of 200, and 24/50 and 16/50 of their trials hit the cap. **Proposal:** `max_epochs` 400 for every method, so the budget stays equal.
3. **`evidential_lambda` mapping.** It becomes γ for RCML and DBF, β for TMUR, and is unused for TMC and ETMC. TMUR's architecture is kept as the authors wrote it; only lr, wd, dropout and β are tuned. Confirm.
4. **B2-Concat** makes no errors on val_tune (NLL ≈ 2e-9), so its fitted temperature is barely constrained. To be stated in the paper. Confirm no change.

## 4. Datasets

- **DS4 (LandUse-21):** the local file has 2100 samples and 21 classes, but views of 20/59/40 dimensions; the config expects 40/512/53. We need the correct file, or approval to use the 20/59/40 version.
- **DS8 (NUS-WIDE-OBJECT):** the local files are a 12-class, 6-view NUS set and a 31-class, 5-view NUS-WIDE set. Neither matches the config. We need the source of the correct file, or a replacement (DS10/DS11 backups).
- **DS9 OOD (3,859 samples):** not yet evaluated. **Proposal:** for each method, AUROC of its own uncertainty score at separating DS9 ID test samples from OOD samples. The OOD samples are scaled with the train-only scaler and use the same 9 runs. Reported separately, never pooled into the DS1–DS8 tests.

## 5. Method details to confirm

1. **B4 (conformal) uncertainty score.** On DS1 every conformal set has size 0 or 1. Set size therefore ranks empty sets, which are the uncertain ones, as the most certain (detection AUROC below 0.5 in the smoke test). **Proposal:** treat an empty set as maximal uncertainty (score = K), or score B4 with 1 − max p.
2. **B3 member seeds:** `1000 + 10·train_seed + m` (m = 0..4). These are disjoint from the B1 seeds (0, 1, 2) and the P4 seed (100).
3. **ETMC on tabular data:** the authors' code is RGB-D only. We add a pseudo-view head on the concatenated scaled views, combined last with Dempster's rule.
4. **Authors' selection on the test set:** TMUR (`main.py:308`) and ETMC (their val loader reads the `test` folder) select their model on the test set. Our "defaults" arm uses val_tune instead. To be reported as a finding.
5. **Protocol choices not specified in the plan:**
   - Corrupted samples are drawn uniformly, not stratified.
   - Each corrupted sample has one uniformly chosen view.
   - P3 noise is added in the train-scaled space.
   - A sample counts for P4 if any two auxiliary views disagree.
   - The P4 auxiliary MLP is 1×128 with lr 1e-3.
6. **Probe interpretations:**
   - Probe 1 compares the same samples before and after corruption.
   - Probe 2 reports K as 1/(1−C), and r_sing as the share of (sample, view pair) with 1−C < 1e-4.
   - Probe 3 uses TMC heads with Dempster's rule, the RCML running average, an evidence sum and DBF discounting.
   - difBetP is the total-variation distance between the two views' BetP.

## 6. Disclosure

The P2.2 smoke tests (`results/raw_logs/phase2_smoke/`) computed DS1 test-split metrics with provisional, untuned settings before the freeze. They were engineering checks only: no design choice was based on them, and they will not be reported. We propose noting this in the ledger.

## 7. After sign-off (our side)

1. Mark `preregistration.yaml` FROZEN with the date, and pin exact package versions in `requirements.txt`.
2. Put the code under version control so every run records one commit hash (P4.4 requires this; runs record `unknown` at the moment).
3. Re-tune if section 3 changes, then run the DS1 pilot on a T4 and confirm the time budget (P2.4). Then run batches 1 and 2.
