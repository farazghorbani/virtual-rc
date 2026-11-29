# Strain-Regime Performance Breakdown & Coupled $G \to D$ Ablation

Evaluated across Small ($\gamma < 10^{-3}\%$), Medium ($10^{-3}\% \le \gamma < 10^{-2}\%$), and Large ($\gamma \ge 10^{-2}\%$) cyclic shear strain regimes under 5-Fold `GroupKFold` (`Specimen_ID`-grouped). Material damping ($D$) metrics strictly use measured experimental points (`D_is_measured == True`).

> **Note on Small-Strain $G/G_{\max}$ $R^2$:** In the elastic plateau ($\gamma < 10^{-3}\%$), true $G/G_{\max}$ values cluster tightly near $1.0$ ($\mathrm{std} = 0.0043$), causing variance-normalized $R^2$ to appear low/negative despite near-zero MAE ($\sim 0.002$) and $100\%$ $a_{20}$-index accuracy; lab-$G_{\max}$-conditioned anchored modulus $G_{\mathrm{anchored}} = (G/G_{\max})_{\mathrm{pred}} \times G_{\max,\mathrm{lab}}$ preserves modulus variance across specimens under known $G_{\max,\mathrm{lab}}$.

## Small (< 1e-3%) ($N_{G/G_{\max}} = 794$, $N_{D,\mathrm{meas}} = 608$)

| Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] | $G_{\mathrm{anc}}$ $a_{20}$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Simplified Baseline | -3.6639 | 0.0072 | 1.0000 | -2.5672 | 1.5198 | 0.0345 | 0.9997 | 0.7152 | 1.0000 |
| Ishibashi & Zhang (1993) | -0.0482 | 0.0010 | 1.0000 | -2.5682 | 1.4757 | 0.0674 | 1.0000 | 0.1212 | 1.0000 |
| Zhang et al. (2005) - Quaternary | -2.2542 | 0.0059 | 1.0000 | -2.1572 | 1.3980 | 0.0526 | 0.9998 | 0.6073 | 1.0000 |
| Zhang et al. (2005) - Tertiary | -2.7984 | 0.0062 | 1.0000 | -2.1560 | 1.3984 | 0.0526 | 0.9998 | 0.6272 | 1.0000 |
| Exact Darendeli (2001) | -3.6639 | 0.0072 | 1.0000 | -2.2491 | 1.4292 | 0.0493 | 0.9997 | 0.7152 | 1.0000 |
| CatBoost (Monotonic) | -0.0556 | 0.0014 | 1.0000 | 0.2824 | 0.5946 | 0.4868 | 1.0000 | 0.1563 | 1.0000 |
| LightGBM (Monotonic) | -1.6120 | 0.0024 | 1.0000 | 0.2461 | 0.5994 | 0.4671 | 0.9998 | 0.2845 | 1.0000 |
| ExtraTrees (Isotonic) | -0.0471 | 0.0015 | 1.0000 | 0.2356 | 0.5930 | 0.5082 | 1.0000 | 0.1677 | 1.0000 |
| Gaussian Process Regressor (GPR) | -0.9883 | 0.0028 | 1.0000 | 0.0830 | 0.6771 | 0.4572 | 0.9999 | 0.3367 | 1.0000 |
| MONO-PINN (PyTorch) | -1.5048 | 0.0033 | 1.0000 | -0.2284 | 0.7699 | 0.3273 | 0.9997 | 0.4059 | 1.0000 |
| Physics-Constrained Ensemble | -0.1493 | 0.0016 | 1.0000 | 0.2813 | 0.5852 | 0.5033 | 0.9999 | 0.1880 | 1.0000 |

## Medium (1e-3% to 1e-2%) ($N_{G/G_{\max}} = 949$, $N_{D,\mathrm{meas}} = 948$)

| Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] | $G_{\mathrm{anc}}$ $a_{20}$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Simplified Baseline | -0.1720 | 0.0376 | 1.0000 | -1.2138 | 1.1662 | 0.2300 | 0.9940 | 3.3148 | 1.0000 |
| Ishibashi & Zhang (1993) | -0.2912 | 0.0267 | 0.9968 | -3.2920 | 1.8334 | 0.0222 | 0.9847 | 3.0907 | 0.9968 |
| Zhang et al. (2005) - Quaternary | 0.3464 | 0.0272 | 1.0000 | -1.5259 | 1.3001 | 0.1065 | 0.9955 | 2.5211 | 1.0000 |
| Zhang et al. (2005) - Tertiary | -0.7020 | 0.0450 | 1.0000 | -1.0206 | 1.0952 | 0.2532 | 0.9919 | 3.9377 | 1.0000 |
| Exact Darendeli (2001) | -0.1720 | 0.0376 | 1.0000 | -1.2453 | 1.1853 | 0.2004 | 0.9940 | 3.3148 | 1.0000 |
| CatBoost (Monotonic) | 0.6987 | 0.0125 | 1.0000 | 0.3877 | 0.5851 | 0.5749 | 0.9971 | 1.3230 | 1.0000 |
| LightGBM (Monotonic) | 0.6379 | 0.0141 | 1.0000 | 0.3183 | 0.6177 | 0.5506 | 0.9964 | 1.5289 | 1.0000 |
| ExtraTrees (Isotonic) | 0.7003 | 0.0125 | 1.0000 | 0.3555 | 0.5857 | 0.5717 | 0.9972 | 1.3265 | 1.0000 |
| Gaussian Process Regressor (GPR) | 0.5795 | 0.0161 | 1.0000 | 0.2709 | 0.6459 | 0.5158 | 0.9962 | 1.6754 | 1.0000 |
| MONO-PINN (PyTorch) | 0.3842 | 0.0206 | 0.9989 | 0.0148 | 0.7494 | 0.4378 | 0.9940 | 2.2322 | 0.9989 |
| Physics-Constrained Ensemble | 0.6968 | 0.0126 | 1.0000 | 0.3843 | 0.5808 | 0.5707 | 0.9970 | 1.3408 | 1.0000 |

## Large (>= 1e-2%) ($N_{G/G_{\max}} = 1120$, $N_{D,\mathrm{meas}} = 1117$)

| Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] | $G_{\mathrm{anc}}$ $a_{20}$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Simplified Baseline | 0.8657 | 0.0703 | 0.7777 | 0.7661 | 1.5091 | 0.5783 | 0.9073 | 6.9739 | 0.7777 |
| Ishibashi & Zhang (1993) | 0.2993 | 0.1862 | 0.3929 | 0.0726 | 3.6446 | 0.1030 | 0.3404 | 21.0172 | 0.3929 |
| Zhang et al. (2005) - Quaternary | 0.7868 | 0.0930 | 0.6411 | 0.6292 | 2.0385 | 0.3169 | 0.7971 | 10.3889 | 0.6411 |
| Zhang et al. (2005) - Tertiary | 0.7200 | 0.1068 | 0.5018 | 0.4814 | 2.2649 | 0.4978 | 0.9333 | 8.0772 | 0.5018 |
| Exact Darendeli (2001) | 0.8657 | 0.0703 | 0.7777 | 0.7466 | 1.5639 | 0.5461 | 0.9073 | 6.9739 | 0.7777 |
| CatBoost (Monotonic) | 0.9391 | 0.0434 | 0.8679 | 0.8158 | 1.2443 | 0.7135 | 0.9698 | 3.9486 | 0.8679 |
| LightGBM (Monotonic) | 0.9359 | 0.0453 | 0.8625 | 0.8042 | 1.2889 | 0.6902 | 0.9661 | 4.2125 | 0.8625 |
| ExtraTrees (Isotonic) | 0.9384 | 0.0435 | 0.8759 | 0.8115 | 1.2627 | 0.7073 | 0.9699 | 3.9160 | 0.8759 |
| Gaussian Process Regressor (GPR) | 0.9168 | 0.0507 | 0.8473 | 0.7401 | 1.5466 | 0.5980 | 0.9639 | 4.5292 | 0.8473 |
| MONO-PINN (PyTorch) | 0.8586 | 0.0717 | 0.7562 | 0.7205 | 1.5270 | 0.6115 | 0.8883 | 7.4401 | 0.7562 |
| Physics-Constrained Ensemble | 0.9401 | 0.0430 | 0.8750 | 0.8177 | 1.2329 | 0.7117 | 0.9700 | 3.9088 | 0.8750 |

## Out-of-Fold Coupled $G \to D$ Chain Experiment

Tests whether feeding zero-leakage out-of-fold predicted $\widehat{G/G_{\max}}$ (generated via inner 4-fold `GroupKFold` inside each training fold) as an extra feature into the damping residual model improves $D$ accuracy on `D_is_measured == True`.

| Architecture | Coupling | $D$ $R^2$ (Overall) | $D$ MAE [%] (Overall) | $D$ $a_{20}$ (Overall) | Small $D$ MAE | Medium $D$ MAE | Large $D$ MAE |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| CatBoost (Monotonic) | Uncoupled (Baseline) | 0.8796 | 0.8627 | 0.6128 | 0.5946 | 0.5851 | 1.2443 |
| CatBoost (Monotonic) | Coupled G -> D (OOF) | 0.8779 | 0.8696 | 0.6008 | 0.6043 | 0.5916 | 1.2499 |
| Physics-Constrained Ensemble | Uncoupled (Baseline) | 0.8805 | 0.8543 | 0.6143 | 0.5852 | 0.5808 | 1.2329 |
| Physics-Constrained Ensemble | Coupled G -> D (OOF) | 0.8786 | 0.8624 | 0.6120 | 0.5854 | 0.5887 | 1.2454 |

