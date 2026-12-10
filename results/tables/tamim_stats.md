# Tamim: statistics for DS1 / DS4 / DS8 (EXPLORATORY, UNFROZEN)

Pre-registered pairs and the H3 τ threshold are not frozen by the mentor yet, so everything here is exploratory. All datasets have 9 runs per method.

## Kendall τ: method ranking on P1 vs P2 (detection AUROC)

τ = 1: same order; τ near 0: the ranking changes with the conflict protocol.

| dataset | arm | rate | n_methods | kendall_tau | kendall_p | spearman_rho |
|---|---|---|---|---|---|---|
| DS1 | defaults | 0.1 | 5 | 0.800 | 0.083 | 0.900 |
| DS1 | defaults | 0.3 | 5 | 1.000 | 0.017 | 1.000 |
| DS1 | defaults | 0.5 | 5 | 1.000 | 0.017 | 1.000 |
| DS1 | defaults | mean | 5 | 1.000 | 0.017 | 1.000 |
| DS1 | optuna50 | 0.1 | 12 | 0.818 | 4.4e-05 | 0.944 |
| DS1 | optuna50 | 0.3 | 12 | 0.848 | 1.6e-05 | 0.937 |
| DS1 | optuna50 | 0.5 | 12 | 1.000 | 4.2e-09 | 1.000 |
| DS1 | optuna50 | mean | 12 | 0.909 | 1.5e-06 | 0.972 |
| DS4 | defaults | 0.1 | 5 | 0.600 | 0.23 | 0.700 |
| DS4 | defaults | 0.3 | 5 | -0.200 | 0.82 | 0.000 |
| DS4 | defaults | 0.5 | 5 | 0.800 | 0.083 | 0.900 |
| DS4 | defaults | mean | 5 | 0.200 | 0.82 | 0.300 |
| DS4 | optuna50 | 0.1 | 12 | 0.636 | 0.0032 | 0.748 |
| DS4 | optuna50 | 0.3 | 12 | 0.667 | 0.0018 | 0.797 |
| DS4 | optuna50 | 0.5 | 12 | 0.788 | 0.00011 | 0.895 |
| DS4 | optuna50 | mean | 12 | 0.727 | 0.0005 | 0.825 |
| DS8 | defaults | 0.1 | 5 | 0.800 | 0.083 | 0.900 |
| DS8 | defaults | 0.3 | 5 | 0.800 | 0.083 | 0.900 |
| DS8 | defaults | 0.5 | 5 | 1.000 | 0.017 | 1.000 |
| DS8 | defaults | mean | 5 | 0.800 | 0.083 | 0.900 |
| DS8 | optuna50 | 0.1 | 12 | 0.424 | 0.063 | 0.524 |
| DS8 | optuna50 | 0.3 | 12 | 0.333 | 0.15 | 0.378 |
| DS8 | optuna50 | 0.5 | 12 | 0.303 | 0.2 | 0.343 |
| DS8 | optuna50 | mean | 12 | 0.333 | 0.15 | 0.350 |

## Friedman test (optuna50 arm, 12 methods)

Per dataset the blocks are the 9 split × train-seed runs (runs share test sets, so this is descriptive, not independent replication). The cross-dataset row uses the datasets as blocks.

| dataset | metric | blocks | chi2 | p | mean_rank (1 = best) |
|---|---|---|---|---|---|
| DS1 | clean NLL | 9 runs | 80.5 | 1.2e-12 | ETMC 1.4, TMC 2.0, TMUR 2.6, RCML 4.1, B1-PV 6.4, B3 6.8, B1 8.2, B4 8.2, B5 8.2, B2-MCD 9.3, B2-Concat 9.6, DBF 11.1 |
| DS1 | clean ECE | 9 runs | 95.5 | 1.4e-15 | ETMC 1.6, TMC 2.1, TMUR 2.7, B2-Concat 3.7, RCML 5.0, B1 7.2, B4 7.2, B5 7.2, B1-PV 8.4, B3 9.9, B2-MCD 11.0, DBF 12.0 |
| DS1 | clean AURC | 9 runs | 48.0 | 1.4e-06 | B2-MCD 3.4, B3 4.6, ETMC 4.7, B1-PV 4.8, DBF 5.4, RCML 5.9, TMC 6.0, B1 6.1, B5 7.1, TMUR 7.4, B2-Concat 10.6, B4 12.0 |
| DS1 | clean accuracy | 9 runs | 39.8 | 3.8e-05 | ETMC 2.8, TMUR 3.7, B3 4.4, B2-MCD 4.5, B1-PV 6.4, TMC 6.6, RCML 7.1, DBF 7.6, B1 8.7, B4 8.7, B5 8.7, B2-Concat 8.8 |
| DS1 | AUROC P2 | 9 runs | 91.6 | 8.1e-15 | DBF 1.1, B1-PV 3.2, B2-MCD 3.4, B1 3.7, B3 4.1, B5 5.9, TMUR 6.6, TMC 8.8, ETMC 8.9, B2-Concat 9.3, RCML 11.2, B4 11.8 |
| DS4 | clean NLL | 9 runs | 91.4 | 8.7e-15 | B3 1.9, B2-Concat 2.3, B1 4.1, B4 4.1, B5 4.1, B1-PV 4.4, B2-MCD 7.1, TMUR 8.1, ETMC 9.0, TMC 9.8, RCML 11.1, DBF 11.9 |
| DS4 | clean ECE | 9 runs | 87.1 | 6.2e-14 | B2-Concat 1.1, TMUR 2.4, ETMC 2.6, B1-PV 4.7, TMC 4.9, B1 7.7, B4 7.7, B5 7.7, B2-MCD 7.9, RCML 9.7, B3 9.8, DBF 12.0 |
| DS4 | clean AURC | 9 runs | 85.1 | 1.5e-13 | B3 1.8, B4 2.3, B1 2.9, B5 4.0, B1-PV 4.6, B2-MCD 6.4, B2-Concat 7.7, ETMC 8.0, DBF 9.1, TMUR 9.3, TMC 9.9, RCML 12.0 |
| DS4 | clean accuracy | 9 runs | 86.4 | 8.3e-14 | B3 1.7, B1 3.1, B4 3.1, B5 3.1, B1-PV 5.4, TMUR 6.2, B2-MCD 6.5, B2-Concat 8.0, ETMC 9.4, TMC 9.6, DBF 10.1, RCML 11.9 |
| DS4 | AUROC P2 | 9 runs | 83.7 | 2.8e-13 | B5 1.0, B1-PV 3.9, B3 3.9, B2-MCD 4.7, B4 5.0, B1 5.3, DBF 5.3, TMUR 7.0, B2-Concat 8.9, ETMC 10.0, TMC 11.0, RCML 12.0 |
| DS8 | clean NLL | 9 runs | 98.5 | 3.5e-16 | B2-Concat 1.0, B3 2.3, TMUR 2.8, B1-PV 3.9, B1 6.0, B4 6.0, B5 6.0, B2-MCD 8.0, TMC 9.0, ETMC 10.0, RCML 11.0, DBF 12.0 |
| DS8 | clean ECE | 9 runs | 94.0 | 2.8e-15 | B2-Concat 1.0, TMUR 2.0, B1 4.4, B4 4.4, B5 4.4, TMC 5.6, B1-PV 6.6, B3 7.6, B2-MCD 9.2, ETMC 9.8, RCML 11.0, DBF 12.0 |
| DS8 | clean AURC | 9 runs | 97.6 | 5.3e-16 | B2-Concat 1.0, B3 2.0, B1-PV 3.4, B1 4.2, B2-MCD 4.3, B5 6.0, B4 7.0, ETMC 8.4, TMUR 8.6, TMC 10.0, DBF 11.0, RCML 12.0 |
| DS8 | clean accuracy | 9 runs | 92.1 | 6.3e-15 | B2-Concat 1.4, B3 2.2, TMUR 3.1, B1-PV 4.0, B2-MCD 5.6, B1 6.6, B4 6.6, B5 6.6, ETMC 9.0, TMC 10.1, DBF 11.0, RCML 11.9 |
| DS8 | AUROC P2 | 9 runs | 92.9 | 4.5e-15 | TMUR 1.3, B5 2.3, DBF 3.3, B2-Concat 4.3, B3 4.6, B1 6.0, B1-PV 6.1, B2-MCD 8.0, B4 9.0, ETMC 10.0, TMC 11.0, RCML 12.0 |
| DS1+DS4+DS8 | clean NLL | 3 datasets | 12.4 | 0.34 | B3 3.0, B2-Concat 4.7, TMUR 4.7, B1-PV 5.3, B1 6.3, B4 6.3, B5 6.3, ETMC 6.7, TMC 7.0, B2-MCD 7.3, RCML 8.7, DBF 11.7 |
| DS1+DS4+DS8 | clean ECE | 3 datasets | 22.2 | 0.023 | B2-Concat 2.0, TMUR 2.3, TMC 4.3, ETMC 4.7, B1 6.3, B4 6.3, B5 6.3, B1-PV 6.7, B2-MCD 8.7, RCML 9.0, B3 9.3, DBF 12.0 |
| DS1+DS4+DS8 | clean AURC | 3 datasets | 14.4 | 0.21 | B3 2.3, B2-MCD 4.0, B1-PV 4.3, B1 5.3, ETMC 5.7, B5 6.0, B2-Concat 6.7, B4 7.0, DBF 7.7, TMC 9.3, TMUR 9.7, RCML 10.0 |
| DS1+DS4+DS8 | clean accuracy | 3 datasets | 14.0 | 0.23 | B3 2.3, TMUR 3.5, B2-MCD 5.0, B1-PV 5.2, ETMC 6.5, B1 6.7, B4 6.7, B5 6.7, B2-Concat 7.0, TMC 8.3, DBF 10.0, RCML 10.2 |
| DS1+DS4+DS8 | AUROC P2 | 3 datasets | 22.5 | 0.021 | B5 3.0, B3 3.3, DBF 3.7, B1-PV 4.0, B1 5.0, TMUR 5.3, B2-MCD 5.7, B2-Concat 7.7, B4 9.0, ETMC 9.7, TMC 10.0, RCML 11.7 |

## Paired bootstrap, 1,000 resamples (optuna50 arm): evidential method − B1

Difference of the mean over the 9 runs; 95 % percentile CI from resampling test samples within each run. Lower is better for NLL / ECE, higher for accuracy / AUROC. CI excluding 0 = a clear difference.

| dataset | pair | metric | estimate | ci_low | ci_high |
|---|---|---|---|---|---|
| DS1 | TMC − B1 | NLL | -0.1042 | -0.1315 | -0.0796 |
| DS1 | TMC − B1 | ECE | -0.0735 | -0.0785 | -0.0665 |
| DS1 | TMC − B1 | accuracy | +0.0056 | +0.0014 | +0.0100 |
| DS1 | TMC − B1 | AUROC P2 30% | -0.1455 | -0.1595 | -0.1311 |
| DS1 | ETMC − B1 | NLL | -0.1048 | -0.1328 | -0.0802 |
| DS1 | ETMC − B1 | ECE | -0.0741 | -0.0795 | -0.0675 |
| DS1 | ETMC − B1 | accuracy | +0.0094 | +0.0058 | +0.0133 |
| DS1 | ETMC − B1 | AUROC P2 30% | -0.1483 | -0.1635 | -0.1332 |
| DS1 | RCML − B1 | NLL | -0.0625 | -0.0932 | -0.0381 |
| DS1 | RCML − B1 | ECE | -0.0357 | -0.0399 | -0.0293 |
| DS1 | RCML − B1 | accuracy | +0.0053 | +0.0014 | +0.0097 |
| DS1 | RCML − B1 | AUROC P2 30% | -0.3167 | -0.3335 | -0.2972 |
| DS1 | DBF − B1 | NLL | +0.1020 | +0.0677 | +0.1292 |
| DS1 | DBF − B1 | ECE | +0.0779 | +0.0699 | +0.0830 |
| DS1 | DBF − B1 | accuracy | +0.0047 | +0.0008 | +0.0086 |
| DS1 | DBF − B1 | AUROC P2 30% | +0.0645 | +0.0449 | +0.0847 |
| DS1 | TMUR − B1 | NLL | -0.0965 | -0.1269 | -0.0706 |
| DS1 | TMUR − B1 | ECE | -0.0715 | -0.0775 | -0.0657 |
| DS1 | TMUR − B1 | accuracy | +0.0094 | +0.0050 | +0.0144 |
| DS1 | TMUR − B1 | AUROC P2 30% | -0.0418 | -0.0583 | -0.0245 |
| DS4 | TMC − B1 | NLL | +0.2480 | +0.2194 | +0.2774 |
| DS4 | TMC − B1 | ECE | -0.0295 | -0.0396 | -0.0164 |
| DS4 | TMC − B1 | accuracy | -0.0590 | -0.0706 | -0.0463 |
| DS4 | TMC − B1 | AUROC P2 30% | -0.1264 | -0.1398 | -0.1131 |
| DS4 | ETMC − B1 | NLL | +0.2077 | +0.1733 | +0.2380 |
| DS4 | ETMC − B1 | ECE | -0.0796 | -0.0829 | -0.0589 |
| DS4 | ETMC − B1 | accuracy | -0.0553 | -0.0677 | -0.0426 |
| DS4 | ETMC − B1 | AUROC P2 30% | -0.0971 | -0.1124 | -0.0814 |
| DS4 | RCML − B1 | NLL | +0.4114 | +0.3804 | +0.4370 |
| DS4 | RCML − B1 | ECE | +0.0260 | +0.0128 | +0.0373 |
| DS4 | RCML − B1 | accuracy | -0.0873 | -0.0997 | -0.0746 |
| DS4 | RCML − B1 | AUROC P2 30% | -0.1717 | -0.1867 | -0.1559 |
| DS4 | DBF − B1 | NLL | +0.5400 | +0.5116 | +0.5662 |
| DS4 | DBF − B1 | ECE | +0.1551 | +0.1405 | +0.1641 |
| DS4 | DBF − B1 | accuracy | -0.0624 | -0.0738 | -0.0505 |
| DS4 | DBF − B1 | AUROC P2 30% | -0.0035 | -0.0234 | +0.0164 |
| DS4 | TMUR − B1 | NLL | +0.1288 | +0.0930 | +0.1625 |
| DS4 | TMUR − B1 | ECE | -0.0798 | -0.0812 | -0.0558 |
| DS4 | TMUR − B1 | accuracy | -0.0262 | -0.0386 | -0.0145 |
| DS4 | TMUR − B1 | AUROC P2 30% | -0.0163 | -0.0365 | +0.0043 |
| DS8 | TMC − B1 | NLL | +0.2854 | +0.2789 | +0.2912 |
| DS8 | TMC − B1 | ECE | +0.0105 | +0.0067 | +0.0137 |
| DS8 | TMC − B1 | accuracy | -0.0611 | -0.0648 | -0.0576 |
| DS8 | TMC − B1 | AUROC P2 30% | -0.0593 | -0.0639 | -0.0547 |
| DS8 | ETMC − B1 | NLL | +0.3747 | +0.3680 | +0.3809 |
| DS8 | ETMC − B1 | ECE | +0.0716 | +0.0676 | +0.0745 |
| DS8 | ETMC − B1 | accuracy | -0.0358 | -0.0392 | -0.0319 |
| DS8 | ETMC − B1 | AUROC P2 30% | -0.0434 | -0.0481 | -0.0386 |
| DS8 | RCML − B1 | NLL | +0.5534 | +0.5465 | +0.5605 |
| DS8 | RCML − B1 | ECE | +0.0915 | +0.0873 | +0.0944 |
| DS8 | RCML − B1 | accuracy | -0.0893 | -0.0930 | -0.0857 |
| DS8 | RCML − B1 | AUROC P2 30% | -0.0784 | -0.0843 | -0.0724 |
| DS8 | DBF − B1 | NLL | +0.6947 | +0.6880 | +0.7015 |
| DS8 | DBF − B1 | ECE | +0.1542 | +0.1500 | +0.1572 |
| DS8 | DBF − B1 | accuracy | -0.0677 | -0.0712 | -0.0641 |
| DS8 | DBF − B1 | AUROC P2 30% | +0.0103 | +0.0048 | +0.0158 |
| DS8 | TMUR − B1 | NLL | -0.0285 | -0.0366 | -0.0205 |
| DS8 | TMUR − B1 | ECE | -0.0702 | -0.0718 | -0.0627 |
| DS8 | TMUR − B1 | accuracy | +0.0107 | +0.0068 | +0.0147 |
| DS8 | TMUR − B1 | AUROC P2 30% | +0.0196 | +0.0143 | +0.0248 |

## Holm-corrected Wilcoxon

Not run on Tamim's datasets alone: the test is over datasets (DS1–DS8 pooled across the team) for at most 6 mentor-frozen pairs. With only 3 datasets the smallest attainable two-sided exact p is 0.25, so no pair could reach significance. It runs in phases/phase_5_statistical_synthesis/run_demsar_and_bootstrap.py once pairs are frozen and all datasets are in.
