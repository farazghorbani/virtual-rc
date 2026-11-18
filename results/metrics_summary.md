# Virtual-RC Evaluation Summary

- **Evaluated Dataset**: `data/external/italian_clays_cleaned.csv`
- **Total Measurement Points**: 2863
- **Specimens Count**: 164
- **GroupKFold Splits**: 5 (Grouped strictly by `Specimen_ID`)

### Cross-Validation Performance

| Model | G_R2 | G_MAE_MPa | D_R2 | D_MAE_pct |
| --- | --- | --- | --- | --- |
| Physics Baseline (Darendeli) | 0.7486 | 18.3091 | 0.7635 | 1.4025 |
| CATBOOST | 0.8249 | 14.5883 | 0.8626 | 0.9124 |
| EXTRATREES | 0.8332 | 13.9743 | 0.8668 | 0.903 |
| GPR | 0.7544 | 18.4332 | 0.8114 | 1.1285 |

