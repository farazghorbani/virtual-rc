# Step 3.2: Measured-Only vs. Backfill-Included Damping Training Ablation

Compares training on strictly genuinely measured damping points (`D_is_measured == True`, $N=2673$) vs. including the `190` small-strain backfilled plateau points ($N=2863$). **Both** variants are evaluated strictly on the exact same `2673` genuinely measured points.

## GroupKFold (5 Folds, Specimen_ID)

| Strain Regime | Model | Training Set | $N_{\mathrm{eval}}$ | $D$ $R^2$ | $D$ MAE [%] | Bias [%] | $D$ $a_{20}$ |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |
| Overall (Measured D) | CatBoost (Monotonic) | Measured-Only Training (N_D=2,673) | 2673 | 0.8759 | 0.8728 | -0.0221 | 0.6102 |
| Low (< 1e-3%) | CatBoost (Monotonic) | Measured-Only Training (N_D=2,673) | 608 | 0.2803 | 0.5904 | -0.0830 | 0.4885 |
| Medium (1e-3% to 1e-2%) | CatBoost (Monotonic) | Measured-Only Training (N_D=2,673) | 948 | 0.3725 | 0.5919 | -0.0536 | 0.5759 |
| High (>= 1e-2%) | CatBoost (Monotonic) | Measured-Only Training (N_D=2,673) | 1117 | 0.8094 | 1.2649 | +0.0379 | 0.7055 |
| Overall (Measured D) | Physics-Constrained Ensemble | Measured-Only Training (N_D=2,673) | 2673 | 0.8799 | 0.8564 | -0.0183 | 0.6162 |
| Low (< 1e-3%) | Physics-Constrained Ensemble | Measured-Only Training (N_D=2,673) | 608 | 0.2865 | 0.5795 | -0.0703 | 0.5164 |
| Medium (1e-3% to 1e-2%) | Physics-Constrained Ensemble | Measured-Only Training (N_D=2,673) | 948 | 0.3838 | 0.5804 | -0.0390 | 0.5696 |
| High (>= 1e-2%) | Physics-Constrained Ensemble | Measured-Only Training (N_D=2,673) | 1117 | 0.8164 | 1.2414 | +0.0275 | 0.7099 |
| Overall (Measured D) | CatBoost (Monotonic) | Backfill-Included Training (N_D=2,863) | 2673 | 0.8796 | 0.8627 | -0.0261 | 0.6128 |
| Low (< 1e-3%) | CatBoost (Monotonic) | Backfill-Included Training (N_D=2,863) | 608 | 0.2824 | 0.5946 | -0.0655 | 0.4868 |
| Medium (1e-3% to 1e-2%) | CatBoost (Monotonic) | Backfill-Included Training (N_D=2,863) | 948 | 0.3877 | 0.5851 | -0.0557 | 0.5749 |
| High (>= 1e-2%) | CatBoost (Monotonic) | Backfill-Included Training (N_D=2,863) | 1117 | 0.8158 | 1.2443 | +0.0205 | 0.7135 |
| Overall (Measured D) | Physics-Constrained Ensemble | Backfill-Included Training (N_D=2,863) | 2673 | 0.8805 | 0.8543 | -0.0230 | 0.6143 |
| Low (< 1e-3%) | Physics-Constrained Ensemble | Backfill-Included Training (N_D=2,863) | 608 | 0.2813 | 0.5852 | -0.0671 | 0.5033 |
| Medium (1e-3% to 1e-2%) | Physics-Constrained Ensemble | Backfill-Included Training (N_D=2,863) | 948 | 0.3843 | 0.5808 | -0.0461 | 0.5707 |
| High (>= 1e-2%) | Physics-Constrained Ensemble | Backfill-Included Training (N_D=2,863) | 1117 | 0.8177 | 1.2329 | +0.0206 | 0.7117 |

## LOSO (55 Sites)

| Strain Regime | Model | Training Set | $N_{\mathrm{eval}}$ | $D$ $R^2$ | $D$ MAE [%] | Bias [%] | $D$ $a_{20}$ |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |
| Overall (Measured D) | CatBoost (Monotonic) | Measured-Only Training (N_D=2,673) | 2673 | 0.8551 | 0.9455 | +0.0506 | 0.5743 |
| Low (< 1e-3%) | CatBoost (Monotonic) | Measured-Only Training (N_D=2,673) | 608 | 0.1495 | 0.6443 | -0.0079 | 0.4688 |
| Medium (1e-3% to 1e-2%) | CatBoost (Monotonic) | Measured-Only Training (N_D=2,673) | 948 | 0.2377 | 0.6578 | +0.0132 | 0.5253 |
| High (>= 1e-2%) | CatBoost (Monotonic) | Measured-Only Training (N_D=2,673) | 1117 | 0.7791 | 1.3536 | +0.1143 | 0.6732 |
| Overall (Measured D) | Physics-Constrained Ensemble | Measured-Only Training (N_D=2,673) | 2673 | 0.8538 | 0.9438 | +0.0602 | 0.5765 |
| Low (< 1e-3%) | Physics-Constrained Ensemble | Measured-Only Training (N_D=2,673) | 608 | 0.1454 | 0.6497 | +0.0017 | 0.4688 |
| Medium (1e-3% to 1e-2%) | Physics-Constrained Ensemble | Measured-Only Training (N_D=2,673) | 948 | 0.2371 | 0.6573 | +0.0279 | 0.5200 |
| High (>= 1e-2%) | Physics-Constrained Ensemble | Measured-Only Training (N_D=2,673) | 1117 | 0.7768 | 1.3470 | +0.1194 | 0.6831 |
| Overall (Measured D) | CatBoost (Monotonic) | Backfill-Included Training (N_D=2,863) | 2673 | 0.8569 | 0.9400 | +0.0380 | 0.5821 |
| Low (< 1e-3%) | CatBoost (Monotonic) | Backfill-Included Training (N_D=2,863) | 608 | 0.1716 | 0.6411 | -0.0233 | 0.4803 |
| Medium (1e-3% to 1e-2%) | CatBoost (Monotonic) | Backfill-Included Training (N_D=2,863) | 948 | 0.2460 | 0.6552 | -0.0010 | 0.5179 |
| High (>= 1e-2%) | CatBoost (Monotonic) | Backfill-Included Training (N_D=2,863) | 1117 | 0.7818 | 1.3446 | +0.1045 | 0.6920 |
| Overall (Measured D) | Physics-Constrained Ensemble | Backfill-Included Training (N_D=2,863) | 2673 | 0.8540 | 0.9454 | +0.0580 | 0.5713 |
| Low (< 1e-3%) | Physics-Constrained Ensemble | Backfill-Included Training (N_D=2,863) | 608 | 0.1496 | 0.6521 | +0.0011 | 0.4572 |
| Medium (1e-3% to 1e-2%) | Physics-Constrained Ensemble | Backfill-Included Training (N_D=2,863) | 948 | 0.2367 | 0.6614 | +0.0278 | 0.5021 |
| High (>= 1e-2%) | Physics-Constrained Ensemble | Backfill-Included Training (N_D=2,863) | 1117 | 0.7771 | 1.3460 | +0.1145 | 0.6920 |

