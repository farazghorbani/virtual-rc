# Step 5: Practical Low-Input Engineering Progression (55-Site LOSO)

Evaluates predictive accuracy across the exact 55 held-out geological sites when only minimal site parameters are measured. In **Stage 1**, Darendeli is computed strictly with `OCR = 1.0` (no leakage of measured `OCR`), and subsequent stages add `OCR`, `Void_Ratio (e0)`, `Density (rho)`, and Atterberg/moisture properties (`LL, w_n, I_L`).

| Stage | Raw Inputs | Model | $N_{\mathrm{feat}}$ | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $\Delta G/G_{\max}$ MAE | $D$ $R^2$ | $D$ MAE [%] | $\Delta D$ MAE [%] |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Baseline: Darendeli (assumed OCR=1.0) | gamma, PI, sigma'0 (OCR=1.0) | Analytical Baseline: Darendeli (assumed OCR=1.0) | 3 | 0.9361 | 0.0425 | - | 0.7660 | 1.3923 | - |
| Analytical Baseline: Exact Darendeli (measured OCR) | gamma, PI, sigma'0, OCR | Analytical Baseline: Exact Darendeli (measured OCR) | 4 | 0.9365 | 0.0419 | - | 0.7688 | 1.3990 | - |
| 0. Direct Minimal (gamma, PI, sigma'0; no Darendeli) | gamma, PI, sigma'0 | CatBoost (Monotonic) | 3 | 0.9501 | 0.0324 | - | 0.8450 | 1.0356 | - |
| 0. Direct Minimal (gamma, PI, sigma'0; no Darendeli) | gamma, PI, sigma'0 | Physics-Constrained Ensemble | 3 | 0.9544 | 0.0290 | - | 0.8473 | 1.0261 | - |
| 1. Virtual-RC Minimal (gamma, PI, sigma'0; Darendeli OCR=1.0) | gamma, PI, sigma'0 (+ Darendeli OCR=1.0) | CatBoost (Monotonic) | 7 | 0.9484 | 0.0298 | - | 0.8369 | 1.0550 | - |
| 1. Virtual-RC Minimal (gamma, PI, sigma'0; Darendeli OCR=1.0) | gamma, PI, sigma'0 (+ Darendeli OCR=1.0) | Physics-Constrained Ensemble | 7 | 0.9500 | 0.0296 | - | 0.8352 | 1.0594 | - |
| 2. + OCR (gamma, PI, sigma'0, OCR; Exact Darendeli) | gamma, PI, sigma'0, OCR | CatBoost (Monotonic) | 8 | 0.9571 | 0.0268 | -0.0030 | 0.8248 | 1.0958 | +0.0408 |
| 2. + OCR (gamma, PI, sigma'0, OCR; Exact Darendeli) | gamma, PI, sigma'0, OCR | Physics-Constrained Ensemble | 8 | 0.9582 | 0.0264 | -0.0032 | 0.8332 | 1.0688 | +0.0094 |
| 3a. + Void Ratio e0 (raw e0) | gamma, PI, sigma'0, OCR, e0 | CatBoost (Monotonic) | 9 | 0.9656 | 0.0252 | -0.0016 | 0.8357 | 1.0201 | -0.0757 |
| 3a. + Void Ratio e0 (raw e0) | gamma, PI, sigma'0, OCR, e0 | Physics-Constrained Ensemble | 9 | 0.9674 | 0.0245 | -0.0019 | 0.8416 | 1.0010 | -0.0678 |
| 3b. + Void Ratio e0 + F(e) & Hardin Priors | gamma, PI, sigma'0, OCR, e0 (with F(e), HD) | CatBoost (Monotonic) | 13 | 0.9654 | 0.0253 | +0.0001 | 0.8352 | 1.0204 | +0.0003 |
| 3b. + Void Ratio e0 + F(e) & Hardin Priors | gamma, PI, sigma'0, OCR, e0 (with F(e), HD) | Physics-Constrained Ensemble | 13 | 0.9669 | 0.0247 | +0.0002 | 0.8403 | 0.9967 | -0.0043 |
| 4. + Bulk Density (rho) | gamma, PI, sigma'0, OCR, e0, rho | CatBoost (Monotonic) | 14 | 0.9725 | 0.0223 | -0.0030 | 0.8486 | 0.9723 | -0.0481 |
| 4. + Bulk Density (rho) | gamma, PI, sigma'0, OCR, e0, rho | Physics-Constrained Ensemble | 14 | 0.9713 | 0.0227 | -0.0020 | 0.8476 | 0.9702 | -0.0265 |
| 5. + Remaining Index Properties (LL, w_n, I_L -> Full 17) | gamma, PI, sigma'0, OCR, e0, rho, LL, w_n | CatBoost (Monotonic) | 17 | 0.9722 | 0.0224 | +0.0001 | 0.8569 | 0.9400 | -0.0323 |
| 5. + Remaining Index Properties (LL, w_n, I_L -> Full 17) | gamma, PI, sigma'0, OCR, e0, rho, LL, w_n | Physics-Constrained Ensemble | 17 | 0.9714 | 0.0227 | +0.0000 | 0.8540 | 0.9454 | -0.0248 |
