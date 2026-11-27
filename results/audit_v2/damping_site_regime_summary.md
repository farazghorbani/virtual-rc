# Step 3.1: 55-Site LOSO Damping Error Diagnostics Across Strain Regimes

Evaluated strictly on genuinely measured experimental damping readings (`D_is_measured == True`, $N=2,673$ across all 55 sites). Signed bias is defined as $\hat{D} - D_{\mathrm{meas}}$ [percentage points].

## 1. Pooled & Per-Site Regime Breakdown

| Strain Regime | Model | $N_{\mathrm{meas}}$ | Mean $D_{\mathrm{true}}$ | Mean $\hat{D}$ | Bias ($\hat{D}-D$) | Pooled MAE [%] | Site Median MAE (IQR) | $R^2$ | $a_{20}$ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall | Exact Darendeli (2001) | 2673 | 4.802% | 3.977% | -0.8256% | 1.3990% | 1.2865% (0.7598%) | 0.7688 | 0.3105 |
| Overall | CatBoost (Monotonic) | 2673 | 4.802% | 4.840% | +0.0380% | 0.9400% | 0.7527% (0.4948%) | 0.8569 | 0.5821 |
| Overall | Physics-Constrained Ensemble | 2673 | 4.802% | 4.860% | +0.0580% | 0.9454% | 0.7928% (0.4357%) | 0.8540 | 0.5713 |
| Low (< 1e-3%) | Exact Darendeli (2001) | 608 | 2.409% | 0.984% | -1.4250% | 1.4292% | 1.2695% (0.9405%) | -2.2491 | 0.0493 |
| Low (< 1e-3%) | CatBoost (Monotonic) | 608 | 2.409% | 2.386% | -0.0233% | 0.6411% | 0.5423% (0.3495%) | 0.1716 | 0.4803 |
| Low (< 1e-3%) | Physics-Constrained Ensemble | 608 | 2.409% | 2.410% | +0.0011% | 0.6521% | 0.5551% (0.3397%) | 0.1496 | 0.4572 |
| Medium (1e-3% to 1e-2%) | Exact Darendeli (2001) | 948 | 2.774% | 1.637% | -1.1368% | 1.1853% | 1.1019% (0.9917%) | -1.2453 | 0.2004 |
| Medium (1e-3% to 1e-2%) | CatBoost (Monotonic) | 948 | 2.774% | 2.773% | -0.0010% | 0.6552% | 0.4925% (0.3624%) | 0.2460 | 0.5179 |
| Medium (1e-3% to 1e-2%) | Physics-Constrained Ensemble | 948 | 2.774% | 2.801% | +0.0278% | 0.6614% | 0.5196% (0.4617%) | 0.2367 | 0.5021 |
| High (>= 1e-2%) | Exact Darendeli (2001) | 1117 | 7.827% | 7.592% | -0.2351% | 1.5639% | 1.4201% (0.9792%) | 0.7466 | 0.5461 |
| High (>= 1e-2%) | CatBoost (Monotonic) | 1117 | 7.827% | 7.931% | +0.1045% | 1.3446% | 1.1285% (0.7393%) | 0.7818 | 0.6920 |
| High (>= 1e-2%) | Physics-Constrained Ensemble | 1117 | 7.827% | 7.942% | +0.1145% | 1.3460% | 1.0683% (0.7342%) | 0.7771 | 0.6920 |

## 2. Small-Strain Baseline Offset vs. High-Strain Growth ($\Delta D = D_{\gamma_{\max}} - D_{\gamma_{\min}}$)

| Model | Min-Strain Bias [%] | Min-Strain MAE [%] | Hysteretic Growth $\Delta D$ Bias [%] | Hysteretic Growth $\Delta D$ MAE [%] |
| --- | :---: | :---: | :---: | :---: |
| Exact Darendeli (2001) | -1.4683% | 1.4717% | +1.5346% | 2.5045% |
| CatBoost (Monotonic) | -0.0396% | 0.6798% | -0.0450% | 2.1346% |
| Physics-Constrained Ensemble | -0.0153% | 0.6915% | -0.0949% | 2.1248% |
