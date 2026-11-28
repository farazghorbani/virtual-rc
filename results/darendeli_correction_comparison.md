# Darendeli (2001) Exact Formulation Upgrade & Benchmark Comparison

Comparison of analytical baselines and the Physics-Constrained Ensemble across 5-Fold GroupKFold (`Specimen_ID`-grouped):

| Model | G/Gmax R2 | G/Gmax MAE | D R2 | D MAE [%] | G/Gmax MAE Reduction [%] | D MAE Reduction [%] |
| --- | --- | --- | --- | --- | --- | --- |
| Simplified Baseline | 0.9365 | 0.0419 | 0.7754 | 1.3899 | 0.00% | 0.00% |
| Exact Darendeli (2001) | 0.9365 | 0.0419 | 0.7688 | 1.3990 | 0.00% | 0.00% |
| Physics-Constrained Ensemble (Previous Simplified Prior) | 0.9740 | 0.0213 | 0.8791 | 0.8477 | 49.16% | 39.41% |
| Physics-Constrained Ensemble (Exact Darendeli 2001 Prior) | 0.9736 | 0.0214 | 0.8805 | 0.8543 | 48.93% | 38.93% |

**Key Findings:**
- Updated Ensemble achieves **48.93% reduction** in $G/G_{\max}$ MAE and **38.93% reduction** in $D$ MAE relative to Exact Darendeli (2001).
- Damping ratio MAE of the Ensemble shifted marginally from **0.8477%** (simplified prior) to **0.8543%** (exact prior), while $R^2$ improved from **0.8791** to **0.8805**.
