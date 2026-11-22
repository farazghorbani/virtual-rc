# Darendeli (2001) Exact Formulation Upgrade & Benchmark Comparison

Comparison of analytical baselines and the Physics-Constrained Ensemble across 5-Fold GroupKFold (`Specimen_ID`-grouped):

| Model | G/Gmax R2 | G/Gmax MAE | D R2 | D MAE [%] | G/Gmax MAE Reduction [%] | D MAE Reduction [%] |
| --- | --- | --- | --- | --- | --- | --- |
| Simplified Baseline | 0.9365 | 0.0419 | 0.7657 | 1.4067 | 0.00% | 0.00% |
| Exact Darendeli (2001) | 0.9365 | 0.0419 | 0.7609 | 1.4080 | 0.00% | 0.00% |
| Physics-Constrained Ensemble (Previous Simplified Prior) | 0.9740 | 0.0213 | 0.8791 | 0.8477 | 49.16% | 39.79% |
| Physics-Constrained Ensemble (Exact Darendeli 2001 Prior) | 0.9736 | 0.0214 | 0.8804 | 0.8422 | 48.93% | 40.18% |

**Key Findings:**
- Updated Ensemble achieves **48.93% reduction** in $G/G_{\max}$ MAE and **40.18% reduction** in $D$ MAE relative to Exact Darendeli (2001).
- Damping ratio MAE of the Ensemble improved from **0.8477%** (simplified prior) to **0.8422%** (exact prior) with $R^2$ improving to **0.8804**.
