# Step 2: Four-Way Factorial Ablation on Exact 55-Site LOSO Splits

Evaluates the isolated contributions of (1) adding physical/engineered features (`base_8` $\to$ `phys_17`) vs. (2) learning Darendeli (2001) residuals (`direct` $\to$ `residual`) across all 55 held-out geological sites (`D` metrics evaluated strictly on `D_is_measured == True`, $N=2,673$).

## 1. Pooled & Site-Aggregated 55-Site LOSO Metrics

| Arm | Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | Site Mean $G/G_{\max}$ MAE | Site Mean $D$ MAE [%] |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact Darendeli (2001) | Exact Darendeli (2001) | 0.9365 | 0.0419 | 0.9130 | 0.7688 | 1.3990 | 0.3105 | 0.0414 | 1.4282 |
| (A) Direct + Base Features (8) | CatBoost (Monotonic) | 0.9730 | 0.0260 | 0.9501 | 0.8529 | 0.9618 | 0.5705 | 0.0281 | 0.9680 |
| (A) Direct + Base Features (8) | Physics-Constrained Ensemble | 0.9739 | 0.0232 | 0.9501 | 0.8574 | 0.9459 | 0.5776 | 0.0259 | 0.9540 |
| (B) Direct + Physical Features (17) | CatBoost (Monotonic) | 0.9707 | 0.0269 | 0.9462 | 0.8517 | 0.9562 | 0.5750 | 0.0286 | 0.9526 |
| (B) Direct + Physical Features (17) | Physics-Constrained Ensemble | 0.9718 | 0.0239 | 0.9462 | 0.8548 | 0.9442 | 0.5709 | 0.0261 | 0.9410 |
| (C) Darendeli Residual + Base Features (8) | CatBoost (Monotonic) | 0.9680 | 0.0248 | 0.9455 | 0.8116 | 1.1141 | 0.4848 | 0.0263 | 1.1484 |
| (C) Darendeli Residual + Base Features (8) | Physics-Constrained Ensemble | 0.9690 | 0.0241 | 0.9473 | 0.8343 | 1.0235 | 0.5365 | 0.0256 | 1.0311 |
| (D) Darendeli Residual + Physical Features (17) | CatBoost (Monotonic) | 0.9722 | 0.0224 | 0.9469 | 0.8569 | 0.9400 | 0.5821 | 0.0244 | 0.9416 |
| (D) Darendeli Residual + Physical Features (17) | Physics-Constrained Ensemble | 0.9714 | 0.0227 | 0.9480 | 0.8540 | 0.9454 | 0.5713 | 0.0249 | 0.9483 |

## 2. Pairwise Site Win-Rates Across All 55 Sites

| Model | Comparison | $G/G_{\max}$ Wins (Win %) | $D$ Wins (Win %) |
| --- | --- | :---: | :---: |
| CatBoost (Monotonic) | Full Virtual-RC (D) vs Direct Base (A) | 44/55 (80.0%) | 30/55 (54.5%) |
| CatBoost (Monotonic) | Residual Learning w/ Phys (D vs B) | 48/55 (87.3%) | 25/55 (45.5%) |
| CatBoost (Monotonic) | Adding Phys Features w/ Residual (D vs C) | 34/55 (61.8%) | 45/55 (81.8%) |
| CatBoost (Monotonic) | Adding Phys Features w/ Direct (B vs A) | 23/55 (41.8%) | 33/55 (60.0%) |
| CatBoost (Monotonic) | Residual Learning w/ Base (C vs A) | 35/55 (63.6%) | 17/55 (30.9%) |
| CatBoost (Monotonic) | Residual Base (C) vs Direct Phys (B) | 39/55 (70.9%) | 14/55 (25.4%) |
| CatBoost (Monotonic) | Full Virtual-RC (D) vs Exact Darendeli | 48/55 (87.3%) | 50/55 (90.9%) |
| CatBoost (Monotonic) | Direct Phys (B) vs Exact Darendeli | 48/55 (87.3%) | 50/55 (90.9%) |
| CatBoost (Monotonic) | Residual Base (C) vs Exact Darendeli | 49/55 (89.1%) | 43/55 (78.2%) |
| CatBoost (Monotonic) | Direct Base (A) vs Exact Darendeli | 46/55 (83.6%) | 48/55 (87.3%) |
| Physics-Constrained Ensemble | Full Virtual-RC (D) vs Direct Base (A) | 32/55 (58.2%) | 30/55 (54.5%) |
| Physics-Constrained Ensemble | Residual Learning w/ Phys (D vs B) | 38/55 (69.1%) | 26/55 (47.3%) |
| Physics-Constrained Ensemble | Adding Phys Features w/ Residual (D vs C) | 34/55 (61.8%) | 38/55 (69.1%) |
| Physics-Constrained Ensemble | Adding Phys Features w/ Direct (B vs A) | 26/55 (47.3%) | 28/55 (50.9%) |
| Physics-Constrained Ensemble | Residual Learning w/ Base (C vs A) | 29/55 (52.7%) | 21/55 (38.2%) |
| Physics-Constrained Ensemble | Residual Base (C) vs Direct Phys (B) | 29/55 (52.7%) | 19/55 (34.5%) |
| Physics-Constrained Ensemble | Full Virtual-RC (D) vs Exact Darendeli | 48/55 (87.3%) | 50/55 (90.9%) |
| Physics-Constrained Ensemble | Direct Phys (B) vs Exact Darendeli | 48/55 (87.3%) | 50/55 (90.9%) |
| Physics-Constrained Ensemble | Residual Base (C) vs Exact Darendeli | 49/55 (89.1%) | 48/55 (87.3%) |
| Physics-Constrained Ensemble | Direct Base (A) vs Exact Darendeli | 49/55 (89.1%) | 48/55 (87.3%) |

## 3. 4-Way Best-Arm Tally Across 55 Held-Out Sites

| Model | Arm | Lowest $G/G_{\max}$ MAE Sites | Lowest $D$ MAE Sites |
| --- | --- | :---: | :---: |
| CatBoost (Monotonic) | `direct_base` | 9/55 (16.4%) | 14/55 (25.4%) |
| CatBoost (Monotonic) | `direct_phys` | 3/55 (5.5%) | 17/55 (30.9%) |
| CatBoost (Monotonic) | `res_base` | 15/55 (27.3%) | 8/55 (14.6%) |
| CatBoost (Monotonic) | `res_phys` | 28/55 (50.9%) | 16/55 (29.1%) |
| Physics-Constrained Ensemble | `direct_base` | 21/55 (38.2%) | 15/55 (27.3%) |
| Physics-Constrained Ensemble | `direct_phys` | 5/55 (9.1%) | 10/55 (18.2%) |
| Physics-Constrained Ensemble | `res_base` | 13/55 (23.6%) | 14/55 (25.4%) |
| Physics-Constrained Ensemble | `res_phys` | 16/55 (29.1%) | 16/55 (29.1%) |
