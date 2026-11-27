# Uncertainty Quantification Comparison: Fixed Conformal vs. Heteroscedastic CQR

Evaluated at nominal $1 - \alpha = 95\%$ coverage across the exact 5-Fold `GroupKFold` (`Specimen_ID`-grouped) splits. Lower/upper CQR bounds use specimen-wise isotonic projection (`anchor_at_zero=False` on $G/G_{\max}$). Damping $D$ metrics are evaluated strictly on `D_is_measured == True`.

## Target: G/Gmax

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violation Rate [%] |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| Overall (All Strains) | 2863 | Fixed Conformal | 95.04% | 0.1351 | 0.2251 | 0.00% |
| Small Strain (gamma < 1e-3%) | 794 | Fixed Conformal | 100.00% | 0.0922 | 0.0922 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | Fixed Conformal | 98.84% | 0.1179 | 0.1296 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1120 | Fixed Conformal | 88.30% | 0.1800 | 0.4001 | 0.00% |
| Overall (All Strains) | 2863 | CQR (Additive) | 95.04% | 0.1074 | 0.1921 | 0.00% |
| Small Strain (gamma < 1e-3%) | 794 | CQR (Additive) | 99.24% | 0.0237 | 0.0295 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | CQR (Additive) | 96.84% | 0.0664 | 0.1007 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1120 | CQR (Additive) | 90.54% | 0.2014 | 0.3849 | 0.00% |
| Overall (All Strains) | 2863 | CQR (Scaled) | 94.90% | 0.1213 | 0.1837 | 0.00% |
| Small Strain (gamma < 1e-3%) | 794 | CQR (Scaled) | 94.71% | 0.0115 | 0.0242 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 949 | CQR (Scaled) | 95.47% | 0.0632 | 0.1011 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1120 | CQR (Scaled) | 94.55% | 0.2485 | 0.3666 | 0.00% |

## Target: Damping D [%]

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violation Rate [%] |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| Overall (All Strains) | 2673 | Fixed Conformal | 95.06% | 5.4270 | 8.1439 | 0.00% |
| Small Strain (gamma < 1e-3%) | 608 | Fixed Conformal | 99.34% | 5.1177 | 5.2208 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | Fixed Conformal | 99.05% | 5.3570 | 5.4757 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1117 | Fixed Conformal | 89.35% | 5.6548 | 11.9995 | 0.00% |
| Overall (All Strains) | 2673 | CQR (Additive) | 95.06% | 5.0446 | 7.0835 | 0.00% |
| Small Strain (gamma < 1e-3%) | 608 | CQR (Additive) | 97.04% | 3.8947 | 5.0225 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | CQR (Additive) | 96.73% | 4.0311 | 4.9421 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1117 | CQR (Additive) | 92.57% | 6.5307 | 10.0229 | 0.00% |
| Overall (All Strains) | 2673 | CQR (Scaled) | 95.06% | 5.1728 | 6.8994 | 0.00% |
| Small Strain (gamma < 1e-3%) | 608 | CQR (Scaled) | 95.07% | 3.2808 | 5.1212 | 0.00% |
| Medium Strain (1e-3% <= gamma < 1e-2%) | 948 | CQR (Scaled) | 95.78% | 3.5247 | 4.7685 | 0.00% |
| Large Strain (gamma >= 1e-2%) | 1117 | CQR (Scaled) | 94.45% | 7.6013 | 9.6759 | 0.00% |

