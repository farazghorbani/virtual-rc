# Step 4: Strictly Site-Disjoint Uncertainty Quantification (Coverage, MPIW & Winkler Score)

Evaluated at nominal $1 - \alpha = 95\%$ under **strictly site-disjoint Train / Calibration / Test splits** (zero site overlap across calibration and test sets). Damping $D$ is evaluated strictly on `D_is_measured == True` ($N=2,673$).

## Protocol: Site-Disjoint 5-Fold (3 Train / 1 Cal / 1 Test)

### Target: G/Gmax

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violations [%] |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| Overall (All Strains) | 2863 | Fixed Conformal | 95.14% | 0.1479 | 0.2418 | 0.00% |
| Low (< 1e-3%) | 794 | Fixed Conformal | 100.00% | 0.1015 | 0.1015 | 0.00% |
| Medium (1e-3% to 1e-2%) | 949 | Fixed Conformal | 99.16% | 0.1277 | 0.1334 | 0.00% |
| High (>= 1e-2%) | 1120 | Fixed Conformal | 88.30% | 0.1978 | 0.4332 | 0.00% |
| Overall (All Strains) | 2863 | CQR (Additive) | 94.31% | 0.1246 | 0.2218 | 0.00% |
| Low (< 1e-3%) | 794 | CQR (Additive) | 99.24% | 0.0394 | 0.0440 | 0.00% |
| Medium (1e-3% to 1e-2%) | 949 | CQR (Additive) | 96.63% | 0.0825 | 0.1101 | 0.00% |
| High (>= 1e-2%) | 1120 | CQR (Additive) | 88.84% | 0.2206 | 0.4426 | 0.00% |
| Overall (All Strains) | 2863 | CQR (Scaled) | 94.80% | 0.1362 | 0.2024 | 0.00% |
| Low (< 1e-3%) | 794 | CQR (Scaled) | 94.58% | 0.0133 | 0.0268 | 0.00% |
| Medium (1e-3% to 1e-2%) | 949 | CQR (Scaled) | 95.68% | 0.0711 | 0.1024 | 0.00% |
| High (>= 1e-2%) | 1120 | CQR (Scaled) | 94.20% | 0.2786 | 0.4117 | 0.00% |

### Target: Damping D [%]

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violations [%] |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| Overall (All Strains) | 2673 | Fixed Conformal | 93.94% | 5.8359 | 9.2611 | 0.00% |
| Low (< 1e-3%) | 608 | Fixed Conformal | 99.01% | 5.4326 | 5.6913 | 0.00% |
| Medium (1e-3% to 1e-2%) | 948 | Fixed Conformal | 98.95% | 5.7187 | 5.8784 | 0.00% |
| High (>= 1e-2%) | 1117 | Fixed Conformal | 86.93% | 6.1548 | 14.0752 | 0.00% |
| Overall (All Strains) | 2673 | CQR (Additive) | 94.65% | 5.1836 | 7.4829 | 0.00% |
| Low (< 1e-3%) | 608 | CQR (Additive) | 96.38% | 4.0379 | 5.2484 | 0.00% |
| Medium (1e-3% to 1e-2%) | 948 | CQR (Additive) | 96.73% | 4.2932 | 5.4800 | 0.00% |
| High (>= 1e-2%) | 1117 | CQR (Additive) | 91.94% | 6.5628 | 10.3990 | 0.00% |
| Overall (All Strains) | 2673 | CQR (Scaled) | 94.24% | 5.3558 | 7.3102 | 0.00% |
| Low (< 1e-3%) | 608 | CQR (Scaled) | 93.26% | 3.4565 | 5.5662 | 0.00% |
| Medium (1e-3% to 1e-2%) | 948 | CQR (Scaled) | 94.20% | 3.7705 | 5.3111 | 0.00% |
| High (>= 1e-2%) | 1117 | CQR (Scaled) | 94.81% | 7.7350 | 9.9562 | 0.00% |

## Protocol: Site-Disjoint 55-Site LOSO (4/5 Train / 1/5 Cal / 1 Test Site)

### Target: G/Gmax

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violations [%] |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| Overall (All Strains) | 2863 | Fixed Conformal | 94.66% | 0.1501 | 0.2342 | 0.00% |
| Low (< 1e-3%) | 794 | Fixed Conformal | 100.00% | 0.1040 | 0.1040 | 0.00% |
| Medium (1e-3% to 1e-2%) | 949 | Fixed Conformal | 99.37% | 0.1290 | 0.1341 | 0.00% |
| High (>= 1e-2%) | 1120 | Fixed Conformal | 86.88% | 0.2007 | 0.4113 | 0.00% |
| Overall (All Strains) | 2863 | CQR (Additive) | 96.61% | 0.1548 | 0.2148 | 0.00% |
| Low (< 1e-3%) | 794 | CQR (Additive) | 99.75% | 0.0602 | 0.0610 | 0.00% |
| Medium (1e-3% to 1e-2%) | 949 | CQR (Additive) | 98.52% | 0.1044 | 0.1173 | 0.00% |
| High (>= 1e-2%) | 1120 | CQR (Additive) | 92.77% | 0.2646 | 0.4063 | 0.00% |
| Overall (All Strains) | 2863 | CQR (Scaled) | 96.37% | 0.1494 | 0.2010 | 0.00% |
| Low (< 1e-3%) | 794 | CQR (Scaled) | 96.98% | 0.0132 | 0.0237 | 0.00% |
| Medium (1e-3% to 1e-2%) | 949 | CQR (Scaled) | 97.05% | 0.0732 | 0.1045 | 0.00% |
| High (>= 1e-2%) | 1120 | CQR (Scaled) | 95.36% | 0.3105 | 0.4083 | 0.00% |

### Target: Damping D [%]

| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violations [%] |
| --- | :---: | --- | :---: | :---: | :---: | :---: |
| Overall (All Strains) | 2673 | Fixed Conformal | 93.64% | 5.5090 | 9.0395 | 0.00% |
| Low (< 1e-3%) | 608 | Fixed Conformal | 98.36% | 5.2149 | 5.5434 | 0.00% |
| Medium (1e-3% to 1e-2%) | 948 | Fixed Conformal | 98.73% | 5.4278 | 5.6982 | 0.00% |
| High (>= 1e-2%) | 1117 | Fixed Conformal | 86.75% | 5.7381 | 13.7784 | 0.00% |
| Overall (All Strains) | 2673 | CQR (Additive) | 95.47% | 5.2450 | 7.1701 | 0.00% |
| Low (< 1e-3%) | 608 | CQR (Additive) | 97.04% | 4.0606 | 5.0428 | 0.00% |
| Medium (1e-3% to 1e-2%) | 948 | CQR (Additive) | 97.26% | 4.2227 | 5.0652 | 0.00% |
| High (>= 1e-2%) | 1117 | CQR (Additive) | 93.11% | 6.7574 | 10.1145 | 0.00% |
| Overall (All Strains) | 2673 | CQR (Scaled) | 95.51% | 6.0019 | 7.2551 | 0.00% |
| Low (< 1e-3%) | 608 | CQR (Scaled) | 93.26% | 3.7521 | 5.2780 | 0.00% |
| Medium (1e-3% to 1e-2%) | 948 | CQR (Scaled) | 94.62% | 4.0917 | 5.1153 | 0.00% |
| High (>= 1e-2%) | 1117 | CQR (Scaled) | 97.49% | 8.8477 | 10.1473 | 0.00% |

