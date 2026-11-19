# Virtual-RC Solution 1: Normalized Dynamic Modeling Summary

- **Evaluated Dataset**: `data/external/italian_clays_cleaned.csv`
- **Total Measurement Points**: 2863
- **Specimens Count**: 164
- **GroupKFold Splits**: 5 (Grouped strictly by `Specimen_ID`)
- **Conformal 95% Quantiles**: $\Delta(G/G_{\max}) = 0.0887$, $\Delta D = 2.84\%$

### Cross-Validation Performance

| Model | G_Gmax_R2 | G_Gmax_MAE | D_R2 | D_MAE_pct | G_Anchored_R2 | G_Anchored_MAE_MPa |
| --- | --- | --- | --- | --- | --- | --- |
| Physics Baseline (Darendeli) | 0.9365 | 0.0419 | 0.7657 | 1.4067 | 0.9805 | 4.0253 |
| CatBoost (Monotonic) | 0.9738 | 0.0214 | 0.8792 | 0.8481 | 0.993 | 2.047 |
| LightGBM (Monotonic) | 0.9721 | 0.0229 | 0.8686 | 0.8878 | 0.9924 | 2.2316 |
| ExtraTrees (Isotonic) | 0.9731 | 0.0216 | 0.8751 | 0.8631 | 0.9933 | 2.0229 |
| Gaussian Process Regressor (GPR) | 0.9633 | 0.0259 | 0.8364 | 1.0109 | 0.9919 | 2.4195 |
| MONO-PINN (PyTorch) | 0.9385 | 0.0359 | 0.8122 | 1.0675 | 0.9768 | 3.7759 |
| Physics-Constrained Ensemble | 0.974 | 0.0213 | 0.8791 | 0.8477 | 0.9932 | 2.0297 |

