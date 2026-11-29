# CatBoost Monotonicity & Isotonic Projection Ablation

Ablation study evaluating residual monotonic tree constraints vs. specimen-wise Isotonic Regression post-projection across the exact same 5-Fold `GroupKFold` splits (164 specimens, 2,863 points).

Damping evaluation metrics ($R^2$ and $MAE$) are computed strictly on actual measured experimental readings (`D_is_measured == True`, 2,673 points), while normalized stiffness ($G/G_{\max}$) is evaluated across all 2,863 points.

| Model | G/Gmax R2 | G/Gmax MAE | D R2 | D MAE [%] | Curve Physical Violation Rate [%] | G Violation [%] | D Violation [%] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Corrected Darendeli 2001 Reference | 0.9365 | 0.0419 | 0.7688 | 1.3990 | 0.00% | 0.00% | 0.00% |
| 2. CatBoost w/ Residual Constraint [Raw] | 0.9733 | 0.0215 | 0.8796 | 0.8627 | 88.41% | 59.15% | 76.22% |
| 3. CatBoost w/ Residual Constraint [+ Isotonic] | 0.9733 | 0.0215 | 0.8796 | 0.8627 | 0.00% | 0.00% | 0.00% |
| 4. CatBoost w/o Residual Constraint [Raw] | 0.9743 | 0.0213 | 0.8793 | 0.8624 | 92.68% | 68.29% | 78.66% |
| 5. CatBoost w/o Residual Constraint [+ Isotonic] | 0.9743 | 0.0212 | 0.8794 | 0.8623 | 0.00% | 0.00% | 0.00% |

### Key Scientific Insights

1. **Residual Monotonicity Alone is Insufficient:**
   - Enforcing $\partial \Delta(G/G_{\max})/\partial \log_{10}\gamma \le 0$ and $\partial \Delta D/\partial \log_{10}\gamma \ge 0$ only on `log_gamma` within CatBoost still produces an **88.41% curve physical violation rate** (59.15% for stiffness, 76.22% for damping).
   - This occurs because tree splits simultaneously act on other strain-varying features (`norm_strain`, analytical priors $G_{\mathrm{dar}}$, $D_{\mathrm{dar}}$, $G_{\mathrm{hd}}$, $D_{\mathrm{hd}}$), where non-monotonic split interactions induce local fluctuations.

2. **Isotonic Projection Guarantees Absolute Physical Monotonicity:**
   - Applying specimen-wise Isotonic Regression post-projection on the reconstructed curves reduces physical violations from **88.41% / 92.68% down to exactly 0.00%** across all specimens.
   - Crucially, this projection preserves the high predictive power of the model ($R^2 = 0.9733$, $MAE = 0.0215$ for $G/G_{\max}$ and $R^2 = 0.8796$, $MAE = 0.8627\%$ for $D$ on Model A; $R^2 = 0.9743$, $MAE = 0.0212$ for $G/G_{\max}$ and $R^2 = 0.8794$, $MAE = 0.8623\%$ for $D$ on Model B).

3. **Measured Damping Integrity:**
   - Excluding the 190 backfilled plateau points (91 at $\gamma < 10^{-4}\%$ and 99 at $\gamma \ge 10^{-4}\%$) isolates true measurement physics, providing an uncorrupted assessment of material damping performance across the experimental test regime.
