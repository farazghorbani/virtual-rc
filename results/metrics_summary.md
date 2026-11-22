# Virtual-RC Solution 1: Normalized Dynamic Modeling Summary

- **Evaluated Dataset**: `data/external/italian_clays_cleaned.csv`
- **Total Measurement Points**: 2863
- **Specimens Count**: 164
- **GroupKFold Splits**: 5 (Grouped strictly by `Specimen_ID`)
- **Conformal 95% Quantiles**: $\Delta(G/G_{\max}) = 0.0911$, $\Delta D = 2.78\%$

### Cross-Validation Performance

| Model | G_Gmax_R2 | G_Gmax_MAE | D_R2 | D_MAE_pct | G_Anchored_R2 | G_Anchored_MAE_MPa |
| --- | --- | --- | --- | --- | --- | --- |
| Simplified Baseline | 0.9365 | 0.0419 | 0.7657 | 1.4067 | 0.9805 | 4.0253 |
| Exact Darendeli (2001) | 0.9365 | 0.0419 | 0.7609 | 1.408 | 0.9805 | 4.0253 |
| CatBoost (Monotonic) | 0.9733 | 0.0215 | 0.8796 | 0.8495 | 0.9934 | 2.0266 |
| LightGBM (Monotonic) | 0.9713 | 0.023 | 0.8712 | 0.8821 | 0.9924 | 2.2336 |
| ExtraTrees (Isotonic) | 0.973 | 0.0216 | 0.8758 | 0.8578 | 0.9934 | 2.0181 |
| Gaussian Process Regressor (GPR) | 0.9633 | 0.0259 | 0.834 | 1.016 | 0.9919 | 2.4206 |
| MONO-PINN (PyTorch) | 0.9386 | 0.0358 | 0.8133 | 1.0647 | 0.9769 | 3.763 |
| Physics-Constrained Ensemble | 0.9736 | 0.0214 | 0.8804 | 0.8422 | 0.9934 | 2.0257 |

