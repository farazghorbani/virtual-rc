# Virtual-RC Evaluation Summary

- **Evaluated Dataset**: `data/external/italian_clays_cleaned.csv`
- **Total Measurement Points**: 2863
- **Specimens Count**: 164
- **GroupKFold Splits**: 5 (Grouped strictly by `Specimen_ID`)
- **Conformal 95% Quantiles**: $\Delta\log_{10}G = 0.2456$, $\Delta D = 2.85\%$

### Cross-Validation Performance

| Model | G_R2 | G_MAE_MPa | D_R2 | D_MAE_pct |
| --- | --- | --- | --- | --- |
| Physics Baseline (Darendeli) | 0.7481 | 18.4342 | 0.7657 | 1.4067 |
| CatBoost (Monotonic Log-Res) | 0.7938 | 14.8716 | 0.8752 | 0.8716 |
| LightGBM (Monotonic Log-Res) | 0.7404 | 16.217 | 0.8668 | 0.8929 |
| ExtraTrees (Isotonic Log-Res) | 0.7943 | 14.7472 | 0.8721 | 0.8723 |
| Gaussian Process Regressor (GPR) | 0.6268 | 19.8804 | 0.834 | 1.0109 |
| Physics-Constrained Ensemble | 0.7914 | 14.7591 | 0.8758 | 0.86 |

