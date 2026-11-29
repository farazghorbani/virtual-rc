# Out-of-Distribution (OOD) Extrapolation & Parametric Physics Audit

## 1. OOD Extrapolation Benchmark (Virtual-RC vs. Pure Black-Box CatBoost)

Evaluates whether Exact Darendeli (2001) residual learning generalizes beyond the training convex hull compared to direct black-box target prediction (without Darendeli/Hardin priors). Damping metrics are evaluated strictly on `D_is_measured == True`.

### Stress Extrapolation (Train s0 <= 250 kPa, Test s0 > 250 kPa)
- Train: 1933 points (111 specimens) | Test: 930 points (53 specimens) | Specimen overlap: 0

| Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anchored}}$ $R^2$ | $G_{\mathrm{anchored}}$ MAE [MPa] | Violations [%] |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact Darendeli (2001) | 0.9372 | 0.0389 | 0.9054 | 0.7455 | 1.4585 | 0.2089 | 0.9669 | 6.1155 | 0.00% |
| Black-Box CatBoost (Direct) | 0.9763 | 0.0253 | 0.9688 | 0.8675 | 0.9265 | 0.5006 | 0.9913 | 3.7888 | 0.00% |
| Virtual-RC (CatBoost Residual) | 0.9735 | 0.0209 | 0.9634 | 0.8782 | 0.8913 | 0.5210 | 0.9898 | 3.1747 | 0.00% |
| Virtual-RC (Physics Ensemble) | 0.9740 | 0.0208 | 0.9602 | 0.8718 | 0.9253 | 0.5369 | 0.9898 | 3.1854 | 0.00% |

**OOD Takeaway:** Relative to Black-Box CatBoost, `Virtual-RC (CatBoost Residual)` reduces $G/G_{\max}$ MAE by **17.4%** (Ensemble: **17.8%**) and $D$ MAE by **3.8%**.

### Plasticity Extrapolation (Train PI <= 30%, Test PI > 30%)
- Train: 2138 points (121 specimens) | Test: 725 points (43 specimens) | Specimen overlap: 0

| Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anchored}}$ $R^2$ | $G_{\mathrm{anchored}}$ MAE [MPa] | Violations [%] |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact Darendeli (2001) | 0.9228 | 0.0466 | 0.9159 | 0.7481 | 1.3579 | 0.3093 | 0.9789 | 2.9240 | 0.00% |
| Black-Box CatBoost (Direct) | 0.9547 | 0.0360 | 0.9407 | 0.8533 | 0.8876 | 0.5916 | 0.9879 | 2.3306 | 0.00% |
| Virtual-RC (CatBoost Residual) | 0.9637 | 0.0240 | 0.9338 | 0.8698 | 0.8387 | 0.6261 | 0.9885 | 1.5951 | 0.00% |
| Virtual-RC (Physics Ensemble) | 0.9604 | 0.0252 | 0.9352 | 0.8623 | 0.8959 | 0.5721 | 0.9874 | 1.6806 | 0.00% |

**OOD Takeaway:** Relative to Black-Box CatBoost, `Virtual-RC (CatBoost Residual)` reduces $G/G_{\max}$ MAE by **33.3%** (Ensemble: **30.0%**) and $D$ MAE by **5.5%**.

## 2. Synthetic Parametric Sweeps & Vucetic-Dobry Physical Ordering Audit

Median canonical clay profile: $\rho = 2.018\text{ Mg/m}^3$, $e_0 = 0.620$, $PI = 24.0\%$, $LL = 45.0\%$, $w_n = 25.49\%$, $OCR = 1.0$, $\sigma'_0 = 200\text{ kPa}$.

Visualized in `results/parametric_physics_sweep.png` (300 DPI).

| Sweep | Model | Strain Monotonicity | $G/G_{\max}$ Ordered ($0.01\% / 0.05\% / 0.10\%$) | $D$ Ordered ($0.05\% / 0.10\%$) | $G/G_{\max}$ at $\gamma=0.05\%$ | $D$ at $\gamma=0.05\%$ [%] |
| --- | --- | :---: | :---: | :---: | --- | --- |
| PI Sweep | Exact Darendeli (2001) | Pass | True / True / True | True / True | [0.4904, 0.5413, 0.6001, 0.6574] | [8.75, 7.83, 6.87, 6.05] |
| PI Sweep | Virtual-RC (Ensemble) | Pass | True / True / True | True / True | [0.4464, 0.5268, 0.617, 0.6925] | [9.21, 8.24, 7.39, 6.27] |
| PI Sweep | Black-Box CatBoost | Pass | True / True / True | True / True | [0.4328, 0.5222, 0.6327, 0.6919] | [8.93, 7.81, 7.18, 5.94] |
| Confining Stress Sweep | Exact Darendeli (2001) | Pass | True / True / True | True / True | [0.4684, 0.556, 0.6316, 0.6816] | [9.86, 7.72, 6.07, 5.06] |
| Confining Stress Sweep | Virtual-RC (Ensemble) | Pass | True / True / True | False / False | [0.5539, 0.5657, 0.6197, 0.673] | [8.13, 8.22, 7.23, 6.27] |
| Confining Stress Sweep | Black-Box CatBoost | Pass | True / True / True | True / True | [0.5588, 0.5825, 0.6011, 0.6122] | [8.44, 7.8, 7.53, 7.38] |

### Physical Audit Notes & Stress-Applicability Domain
- **Plasticity Sweep ($PI \in [5, 15, 30, 50]\%$):** `Virtual-RC` preserves exact Vucetic & Dobry (1991) ordering across all strains ($G/G_{\max}$ shifts right/up and large-strain $D$ shifts down as $PI$ increases).
- **Confining Stress Sweep ($\sigma'_0 \in [50, 150, 400, 800]\text{ kPa}$ & Dense Audit $\sigma'_0 \in [40, \dots, 800]\text{ kPa}$):** `Virtual-RC` preserves strict $G/G_{\max}$ stress-hardening across all tested pressures up to $800\text{ kPa}$ (beyond the archive maximum of $600\text{ kPa}$) via the Exact Darendeli prior, whereas `Black-Box CatBoost` exhibits tree-leaf plateauing above $\sim 400\text{ kPa}$.
- **Dense Damping Ordering Audit & Stress-Applicability Scope:** Evaluating the dense confining-stress grid exposes damping inversions beginning at $\gamma \ge 0.005\%$, with the **primary peak** at **$+1.36\%$** between $\sigma'_0 = 50\text{ kPa}$ and $75\text{ kPa}$ at $\gamma = 0.2\%$, plus a smaller secondary tree-bin inversion peaking at **$+0.47\%$** (200->300 kPa @ gamma=0.5%) above $100\text{ kPa}$. Under 5-fold site-disjoint CV, baseline inversions occur in **5/5** folds (worst fold $+1.68\%$, driven predominantly by sparse OC specimens with $\sigma'_0 \le 60\text{ kPa}$). Adding tree monotonicity (`log_confining = -1`) reduces CV $D$ accuracy from MAE $= 0.9680\%$ ($R^2 = 0.8454$) to MAE $= 0.9811\%$ ($R^2 = 0.8402$) and still leaves inversions in **4/5** folds (worst fold $+1.56\%$) because confining stress enters indirectly through Darendeli/normalized-strain prior features. Therefore, `Virtual-RC` retains unconstrained stress residuals for point accuracy, documents that strict global $\partial D / \partial \sigma'_0 \le 0$ monotonicity is not guaranteed, and flags $\sigma'_0 < 100\text{ kPa}$ via `assess_damping_stress_applicability`.

### Low-Stress Constraint Tradeoff & Site-Disjoint Fold Summary

| Model Config | CV Folds | $D$ $R^2$ | $D$ MAE [%] | Folds w/ Inversions | Mean Max Inv. [%] | Worst Fold Inv. [%] |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 5 | 0.8454 | 0.9680 | 5 | +1.105% | +1.678% |
| `stress_monotone` | 5 | 0.8402 | 0.9811 | 4 | +0.864% | +1.558% |

