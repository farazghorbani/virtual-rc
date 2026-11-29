# Virtual-RC Audit v2 Consolidated Report

All evaluations strictly use real experimental data from the Italian Clays Archive (`2,863` measurement points across `164` unique specimens and `55` geological sites; `2,673` genuinely measured damping readings `D_is_measured == True` and `190` small-strain backfilled points). No synthetic site response simulations are added.

---

## Step 1 — $G_{\max}$ Definition Sensitivity & Reproducibility Artifacts

- **Historical Draft vs. Code Reconciliations (Resolved):**
  1. Earlier drafts (`README.md` and pre-refactor `src/data_loader.py` comments) referenced $\gamma \le 10^{-4}\%$ or $\gamma \le 0.002\%$ thresholds, whereas the extractor computes the maximum shear modulus among the **first 3 strain-ordered points** (`first3_max`). This has now been reconciled in `README.md` and unified inside [`apply_gmax_normalization`](../src/data_loader.py) across Excel extraction, CSV loading, and `recompute_gmax_definition`.
  2. **74 / 164 specimens (45.12%)** lack any measurement reading at $\gamma \le 10^{-4}\%$ (all 164 have readings at $\gamma \le 10^{-3}\%$ and $\gamma \le 0.002\%$). Under `first3_max`, the peak occurs at index 0 for 48 specimens, index 1 for 50, and index 2 for 66 (`116 / 164` differ from `first_valid_reading`), with max ratio $G_{\max,\mathrm{first3}} / G_{\max,\mathrm{first\_valid}} = 1.008742$ (< 0.88%).
  3. Earlier pre-Exact-Darendeli / all-2,863-point metrics (`0.9740 / 0.0213 / 0.8791 / 0.8477% / 0.9932`) were replaced across `README.md` and `src/evaluate.py` by the current `Exact Darendeli + D_is_measured == True` 5-fold GroupKFold metrics (`0.9736 / 0.0214 / 0.8805 / 0.8543% / 0.9934` for Ensemble and `0.9733 / 0.0215 / 0.8796 / 0.8627% / 0.9934` for CatBoost).
  4. Earlier descriptions in `src/evaluate.py` and `results/catboost_monotonicity_ablation.md` stated all 190 backfilled points lay at $\gamma < 10^{-4}\%$; audit verification established that 91 lie at $\gamma < 10^{-4}\%$ and 99 lie at $\gamma \ge 10^{-4}\%$ (4 at $\gamma \ge 10^{-3}\%$, up to $0.1511\%$), and those descriptions have been updated accordingly.
  5. Pre-audit `README.md` previously listed 18 unit tests; the test suite was expanded to 65 tests (55 core + 10 `audit_v2`) during Audit v2 and extended further across Phases 1–3 (`tests/test_virtual_rc.py` and `tests/test_audit_v2.py`).
- **Sensitivity Result (`first3_max` vs. `first_valid_reading`):** Virtual-RC's superiority over all 5 analytical baselines and direct ML models holds identically under both definitions:
  - **5-Fold GroupKFold ($G/G_{\max}$ MAE / $R^2$):**
    - `first3_max`: Exact Darendeli `0.0419 / 0.9365`, Direct Black-Box CB `0.0259 / 0.9726`, Direct+Phys Ensemble `0.0227 / 0.9745`, **Virtual-RC Ensemble `0.0214 / 0.9736`** (CatBoost `0.0215 / 0.9733`).
    - `first_valid_reading`: Exact Darendeli `0.0421 / 0.9364`, Direct Black-Box CB `0.0259 / 0.9722`, Direct+Phys Ensemble `0.0226 / 0.9744`, **Virtual-RC Ensemble `0.0211 / 0.9743`** (CatBoost `0.0209 / 0.9746`).
  - **55-Site LOSO ($G/G_{\max}$ MAE / $R^2$):**
    - `first3_max`: Exact Darendeli `0.0419 / 0.9365`, Direct Black-Box CB `0.0269 / 0.9703`, Direct+Phys Ensemble `0.0239 / 0.9718`, **Virtual-RC Ensemble `0.0226 / 0.9715`** (CatBoost `0.0224 / 0.9722`).
    - `first_valid_reading`: Exact Darendeli `0.0421 / 0.9364`, Direct Black-Box CB `0.0267 / 0.9707`, Direct+Phys Ensemble `0.0239 / 0.9719`, **Virtual-RC Ensemble `0.0225 / 0.9716`** (CatBoost `0.0221 / 0.9721`).

---

## Step 2 — Four-Way Ablation on Exact 55 LOSO Site Splits

| Arm | Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact Darendeli (2001) | Analytical | 0.9365 | 0.0419 | 0.9130 | 0.7688 | 1.3990 | 0.3105 |
| (A) `direct_base` (8 feat) | CatBoost / Ensemble | 0.9730 / 0.9739 | 0.0260 / 0.0232 | 0.9501 / 0.9501 | 0.8529 / 0.8574 | 0.9618 / 0.9459 | 0.5705 / 0.5776 |
| (B) `direct_phys` (17 feat) | CatBoost / Ensemble | 0.9707 / 0.9718 | 0.0269 / 0.0239 | 0.9462 / 0.9462 | 0.8517 / 0.8548 | 0.9562 / 0.9442 | 0.5750 / 0.5709 |
| (C) `res_base` (8 feat) | CatBoost / Ensemble | 0.9680 / 0.9690 | 0.0248 / 0.0241 | 0.9455 / 0.9473 | 0.8116 / 0.8343 | 1.1141 / 1.0235 | 0.4848 / 0.5365 |
| (D) `res_phys` (17 feat) | CatBoost / Ensemble | 0.9722 / 0.9714 | **0.0224 / 0.0227** | 0.9469 / 0.9480 | 0.8569 / 0.8540 | **0.9400 / 0.9454** | **0.5821** / 0.5713 |

- **55-Site Pairwise Win-Rates (`(D) res_phys`):**
  - CatBoost `(D)` wins on **44/55 (80.0%)** sites vs `(A)`, **48/55 (87.3%)** vs `(B)`, **34/55 (61.8%)** vs `(C)`, and **48/55 (87.3%)** vs Exact Darendeli on $G/G_{\max}$ MAE; and **50/55 (90.9%)** vs Exact Darendeli and **45/55 (81.8%)** vs `(C)` on $D$ MAE.
  - Ensemble `(D)` wins on **32/55 (58.2%)** sites vs `(A)`, **38/55 (69.1%)** vs `(B)`, **34/55 (61.8%)** vs `(C)`, and **48/55 (87.3%)** vs Exact Darendeli on $G/G_{\max}$ MAE; and **50/55 (90.9%)** vs Exact Darendeli on $D$ MAE.
  - Synergy insight: Neither `(B)` physical features in direct mode nor `(C)` residual targets without physical priors matches `(D)`. In particular, `(C)` degrades damping because $\Delta D$ calibration requires the baseline $D_{\mathrm{Dar}}$ and $\gamma / \gamma_r$ in the input space.

---

## Step 3 — Damping Diagnostics, Backfilled Points & Frequency Sensitivity

1. **55-Site Strain-Regime Damping Diagnostics (Measured Points Only, $N=2,673$):**
   - **Exact Darendeli (`f = 1.0 Hz`):** Strong negative small-strain baseline bias (**-1.4250%** at Low strain, `MAE = 1.4292%`, $R^2 = -2.2491$) paired with positive hysteretic growth over-prediction ($\Delta D_{\max-\min}$ bias **+1.5346%**, MAE `2.5045%`), causing error cancellation in High strain (`bias = -0.2351%`, `MAE = 1.5639%`).
   - **Virtual-RC (55-Site LOSO Ensemble / CatBoost):** Eliminates small-strain bias (**+0.0011% / -0.0233%**, cutting Low-strain MAE by **54–55%** to `0.6521% / 0.6411%`) and hysteretic growth bias (**-0.0949% / -0.0450%**), reducing High-strain MAE to `1.3460% / 1.3446%`.
2. **Measured-Only ($N_D = 2,673$) vs. Backfill-Included ($N_D = 2,863$) Training (Evaluated Strictly on Same 2,673 Measured Points):**
   - GroupKFold Ensemble: `0.8564%` MAE (Measured-Only) vs. `0.8543%` (Backfill-Included); Low-strain MAE `0.5795%` vs. `0.5852%`.
   - LOSO-55 Ensemble: `0.9438%` MAE (Measured-Only) vs. `0.9454%` (Backfill-Included); CatBoost `0.9455%` vs. `0.9400%`. Virtual-RC's damping gains hold without relying on backfilled points.
3. **Frequency Sensitivity Sweep ($0.1\text{–}100\text{ Hz}$):**
   - Increasing Darendeli frequency from `1.0 Hz` to `50 Hz` cuts Darendeli's Low-strain MAE from `1.4292%` to `0.7318%` (bias `-0.3937%`), but pushes High-strain bias from `-0.2351%` to `+0.8567%` (High-strain MAE worsens to `1.7571%`). Even at optimal Darendeli frequency (`20 Hz`: `1.1620%` MAE; Test-Aware `CTSRC=1 Hz, RC=50 Hz`: `1.1504%` MAE), Darendeli trails Virtual-RC LOSO (`0.9329%–0.9455%` across $f \in [1, 80]\text{ Hz}$).

---

## Step 4 — Strictly Site-Disjoint Uncertainty Quantification (Nominal 95%)

- Zero site overlap enforced between Train, Calibration, and Test sets under both `Site-Disjoint 5-Fold (3-1-1)` and `Site-Disjoint 55-Site LOSO (4/5 Train / 1/5 Cal / 1 Test Site)`:
  - **High-Strain Coverage Drop of Homoscedastic/Additive Intervals:**
    - Under 55-Site LOSO: `Fixed Conformal` drops to **86.88%** ($G/G_{\max}$) and **86.75%** ($D$) at High strain ($\gamma \ge 10^{-2}\%$), while over-covering Low strain at **100.00%** (MPIW `0.1040`). `CQR (Additive)` drops to **92.77%** ($G/G_{\max}$) and **93.11%** ($D$) at High strain.
    - Under 5-Fold 3-1-1: `Fixed Conformal` drops to **88.30%** ($G/G_{\max}$) and **86.93%** ($D$) at High strain; `CQR (Additive)` drops to **88.84%** ($G/G_{\max}$) and **91.94%** ($D$).
  - **`CQR (Scaled)` Restores Conditional Reliability + Sharpness:**
    - 55-Site LOSO $G/G_{\max}$: Overall **96.37%** (MPIW `0.1494`, Winkler `0.2010`), Low **96.98%** (MPIW **0.0132**, 7.9x sharper than Fixed), Med **97.05%** (`0.0732`), High **95.36%** (`0.3105`).
    - 55-Site LOSO $D$: Overall **95.51%** (`6.0019`, Winkler `7.2551`), Low **93.26%** (`3.7521`), Med **94.62%** (`4.0917`), High **97.49%** (`8.8477`).
    - 5-Fold 3-1-1: $G/G_{\max}$ Low/Med/High coverage = **94.58% / 95.68% / 94.20%** (MPIW `0.0133 / 0.0711 / 0.2786`); $D$ = **93.26% / 94.20% / 94.81%** (MPIW `3.4565 / 3.7705 / 7.7350`). `0.00%` bounds violations everywhere.

---

## Step 5 — Practical Low-Input Progression (Exact 55 LOSO Site Splits)

- **Stage 1 (`gamma, PI, sigma'_0` with Darendeli `OCR=1.0`, zero OCR leakage):** Cuts $G/G_{\max}$ MAE from `0.0425` (Darendeli `OCR=1.0`) / `0.0419` (Exact Darendeli with measured `OCR`) to **0.0296 (Ensemble)** / **0.0298 (CatBoost)**, and cuts $D$ MAE from `1.3923% / 1.3990%` to **1.0594% / 1.0550%**.
- **Marginal Step Gains:**
  - **`+ OCR` (Stage 2):** Largest single gain on **$G/G_{\max}$** (`-0.0032` Ensemble -> `0.0264`; `-0.0030` CatBoost -> `0.0268`), slight $+0.0094\%\text{ / }+0.0408\%$ shift on $D$.
  - **`+ Void Ratio e0` (Stage 3a/3b):** Largest single gain on **Damping $D$** (`-0.0678%` Ensemble -> `1.0010%`; `-0.0757%` CatBoost -> `1.0201%`), plus `-0.0019` / `-0.0016` on $G/G_{\max}$ (`F(e)`/HD transforms add negligible difference over raw `e0`).
  - **`+ Bulk Density rho` (Stage 4):** Captures virtually 100% of full-model $G/G_{\max}$ accuracy (`0.0223` CatBoost / `0.0227` Ensemble, $R^2 = 0.9725 / 0.9713$) and further cuts $D$ MAE by `-0.0481%` (CatBoost) / `-0.0265%` (Ensemble).
  - **`+ Remaining (LL, w_n, I_L)` (Stage 5, Full 17):** Leaves $G/G_{\max}$ unchanged (`0.0224` / `0.0227`) while delivering the final `-0.0323%` (CatBoost) / `-0.0248%` (Ensemble) reduction in $D$ MAE (`0.9400%` / `0.9454%`).
