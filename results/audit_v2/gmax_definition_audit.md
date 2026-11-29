# Step 1.1: $G_{\max}$ Definition Audit

## Code vs. Draft Reconciliation & Coverage

1. **Historical Draft Threshold (`gamma <= 1e-4%`) vs. Actual Dataset Coverage:**
   - **74 / 164 specimens (45.12%)** have their smallest valid strain reading strictly above $10^{-4}\%$ (median minimum strain $= 9.43e-05\%$, max minimum strain $= 6.60e-04\%$).
   - All 164 specimens have readings at $\gamma \le 10^{-3}\%$ (`n_lacks_gamma_le_1e3 = 0`) and $\gamma \le 0.002\%$ (`n_lacks_gamma_le_002 = 0`).
2. **Reconciled `first3_max` Extraction Convention (`src/data_loader.py`):**
   - Earlier draft comments described a `gamma <= 0.002%` rule; `src/data_loader.py` (`apply_gmax_normalization`) consistently computes the maximum shear modulus among the **first 3 strain-ordered readings** (`first3_max`).
   - Under `first3_max`, the maximum occurs at index 0 for **48** specimens, index 1 for **50**, and index 2 for **66** (so for **116 / 164** specimens, `first3_max != first_valid_reading`).
   - In `127` specimens the `first3_max` peak occurs at $\gamma > 10^{-4}\%$ (and `2` at $\gamma > 10^{-3}\%$, `0` at $\gamma > 0.002\%$; archive consolidation modulus `G0,c` is present for `109/164` specimens).
3. **Quantitative Perturbation Between `first3_max` and `first_valid_reading`:**
   - Across all 164 specimens, the ratio $G_{\max,\mathrm{first3}} / G_{\max,\mathrm{first\_valid}}$ has median **1.000144** and maximum **1.008742** (< 0.88% difference).
   - Under `first_valid_reading`, `602` / 2863 points exhibit minor small-strain plateau scatter $G / G_{\max,\mathrm{first\_valid}} > 1.0$ (max unclipped $= 1.012947$) prior to `np.clip(..., 0.01, 1.0)`. After standard $[0.01, 1.0]$ clipping, mean $|(G/G_{\max})_{\mathrm{first3}} - (G/G_{\max})_{\mathrm{first\_valid}}| = 0.000290$.
