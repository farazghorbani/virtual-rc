# Uncertainty Quantification Comparison: Fixed Conformal vs. Heteroscedastic CQR

Evaluated at nominal $1 - \alpha = 95\%$ coverage using **strict 3-way disjoint Train / Calibration / Held-out Test splits** across 5 outer folds (55 disjoint UQ groups; zero `UQ_Group_ID` overlap between base/quantile training, conformal calibration, and test evaluation in every fold). Lower/upper CQR bounds use specimen-wise isotonic projection (`anchor_at_zero=False` on $G/G_{\max}$). Damping $D$ metrics are evaluated strictly on `D_is_measured == True`.

## Target: G/Gmax

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violation Rate [%] |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| Overall (All Strains) | 2863 | Fixed Conformal | 93.15% | 0.1555 | 0.2947 | 0.00% |
| Small Strain (gamma < 1e-3%) | 794 | Fixed Conformal | 100.00% | 0.1089 | 0.1089 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | Fixed Conformal | 97.79% | 0.1342 | 0.1568 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1120 | Fixed Conformal | 84.38% | 0.2066 | 0.5432 | 0.00% |
| Overall (All Strains) | 2863 | CQR (Additive) | 93.33% | 0.1347 | 0.2652 | 0.00% |
| Small Strain (gamma < 1e-3%) | 794 | CQR (Additive) | 99.50% | 0.0535 | 0.0536 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | CQR (Additive) | 94.94% | 0.1011 | 0.1328 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1120 | CQR (Additive) | 87.59% | 0.2207 | 0.5274 | 0.00% |
| Overall (All Strains) | 2863 | CQR (Scaled) | 92.46% | 0.1272 | 0.2389 | 0.00% |
| Small Strain (gamma < 1e-3%) | 794 | CQR (Scaled) | 94.84% | 0.0192 | 0.0254 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | CQR (Scaled) | 94.20% | 0.0805 | 0.1153 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1120 | CQR (Scaled) | 89.29% | 0.2433 | 0.4949 | 0.00% |

## Target: Damping D [%]

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violation Rate [%] |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| Overall (All Strains) | 2673 | Fixed Conformal | 93.34% | 5.5187 | 9.0636 | 0.00% |
| Small Strain (gamma < 1e-3%) | 608 | Fixed Conformal | 98.03% | 5.2096 | 5.5294 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | Fixed Conformal | 97.68% | 5.3959 | 5.7942 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1117 | Fixed Conformal | 87.11% | 5.7913 | 13.7621 | 0.00% |
| Overall (All Strains) | 2673 | CQR (Additive) | 93.42% | 5.2252 | 8.0050 | 0.00% |
| Small Strain (gamma < 1e-3%) | 608 | CQR (Additive) | 96.05% | 4.2543 | 5.3737 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | CQR (Additive) | 96.52% | 4.5988 | 5.4714 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1117 | CQR (Additive) | 89.35% | 6.2854 | 11.5875 | 0.00% |
| Overall (All Strains) | 2673 | CQR (Scaled) | 91.02% | 5.0058 | 8.0645 | 0.00% |
| Small Strain (gamma < 1e-3%) | 608 | CQR (Scaled) | 89.31% | 3.3245 | 5.7467 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | CQR (Scaled) | 93.78% | 3.8586 | 5.5927 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1117 | CQR (Scaled) | 89.62% | 6.8946 | 11.4239 | 0.00% |

## Per-Fold Disjoint Calibration Quantiles

| Fold | $N_{\mathrm{Train}}$ | $N_{\mathrm{Cal}}$ | $N_{\mathrm{Test}}$ | Fixed $\Delta(G/G_{\max})$ | Fixed $\Delta D$ [%] | CQR Scaled $q_{G/G_{\max}}$ | CQR Scaled $q_D$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 871 | 219 | 574 | 0.1081 | 3.80 | 0.2934 | 0.4612 |
| 2 | 819 | 206 | 566 | 0.0581 | 2.42 | 0.3662 | 0.3065 |
| 3 | 823 | 206 | 575 | 0.0608 | 2.54 | 0.1046 | 0.5604 |
| 4 | 747 | 186 | 575 | 0.1292 | 2.25 | 0.6709 | 0.3073 |
| 5 | 713 | 177 | 573 | 0.1751 | 3.51 | 0.3381 | 0.5031 |

## Diagnostic Only: Pooled-OOF Calibration Check (Non-Disjoint)

> **Diagnostic Notice:** The table below reproduces the legacy single-set pooled-OOF calibration check (calibrating conformal quantiles on the pooled OOF vector and scoring the same OOF predictions). Because calibration and test sets are not disjoint, these numbers are **non-disjoint in-sample diagnostics only** and must not be cited as held-out coverage estimates.

### Diagnostic Pooled-OOF: G/Gmax

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score |
| --- | :---: | --- | :---: | :---: | :---: |
| Overall (All Strains) | 2863 | Fixed Conformal | 95.04% | 0.1351 | 0.2251 |
| Small Strain (gamma < 1e-3%) | 794 | Fixed Conformal | 100.00% | 0.0922 | 0.0922 |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | Fixed Conformal | 98.84% | 0.1179 | 0.1296 |
| Large Strain (gamma >= 1e-2%) | 1120 | Fixed Conformal | 88.30% | 0.1800 | 0.4001 |
| Overall (All Strains) | 2863 | CQR (Additive) | 95.04% | 0.1074 | 0.1921 |
| Small Strain (gamma < 1e-3%) | 794 | CQR (Additive) | 99.24% | 0.0237 | 0.0295 |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | CQR (Additive) | 96.84% | 0.0664 | 0.1007 |
| Large Strain (gamma >= 1e-2%) | 1120 | CQR (Additive) | 90.54% | 0.2014 | 0.3849 |
| Overall (All Strains) | 2863 | CQR (Scaled) | 94.90% | 0.1213 | 0.1837 |
| Small Strain (gamma < 1e-3%) | 794 | CQR (Scaled) | 94.71% | 0.0115 | 0.0242 |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | CQR (Scaled) | 95.47% | 0.0632 | 0.1011 |
| Large Strain (gamma >= 1e-2%) | 1120 | CQR (Scaled) | 94.55% | 0.2485 | 0.3666 |

### Diagnostic Pooled-OOF: Damping D [%]

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score |
| --- | :---: | --- | :---: | :---: | :---: |
| Overall (All Strains) | 2673 | Fixed Conformal | 95.06% | 5.4270 | 8.1439 |
| Small Strain (gamma < 1e-3%) | 608 | Fixed Conformal | 99.34% | 5.1177 | 5.2208 |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | Fixed Conformal | 99.05% | 5.3570 | 5.4757 |
| Large Strain (gamma >= 1e-2%) | 1117 | Fixed Conformal | 89.35% | 5.6548 | 11.9995 |
| Overall (All Strains) | 2673 | CQR (Additive) | 95.06% | 5.0446 | 7.0835 |
| Small Strain (gamma < 1e-3%) | 608 | CQR (Additive) | 97.04% | 3.8947 | 5.0225 |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | CQR (Additive) | 96.73% | 4.0311 | 4.9421 |
| Large Strain (gamma >= 1e-2%) | 1117 | CQR (Additive) | 92.57% | 6.5307 | 10.0229 |
| Overall (All Strains) | 2673 | CQR (Scaled) | 95.06% | 5.1728 | 6.8994 |
| Small Strain (gamma < 1e-3%) | 608 | CQR (Scaled) | 95.07% | 3.2808 | 5.1212 |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | CQR (Scaled) | 95.78% | 3.5247 | 4.7685 |
| Large Strain (gamma >= 1e-2%) | 1117 | CQR (Scaled) | 94.45% | 7.6013 | 9.6759 |

