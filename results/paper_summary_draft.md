# Virtual-RC: Publication-Ready Empirical Summary & Scientific Scope

**Dataset & Reproducibility Provenance:** Evaluated on the cleaned Italian Clays Archive (`data/external/italian_clays_cleaned.csv`, `2,863` measurement points across `164` RC/CTSRC specimens and `55` unique geological sites; reference SHA-256 `f717fef72b2c9b64472563627673449e3bc212634427ce56c81bcded2622f05c`, random seed `42`, `Gmax` via `first3_max`). Of the `2,863` points, **`2,673`** carry genuinely measured damping (`D_is_measured == True`) and `190` are small-strain plateau-backfilled; all damping accuracy and uncertainty metrics are computed strictly on the `2,673` measured points. Source reports: `results/metrics_summary.md`, `results/loso_vs_groupkfold_comparison.md`, `results/uq_comparison.md`, `results/audit_v2/uq_site_disjoint_metrics.md`, `results/site_response_error_summary.md`, `results/gmax_anchoring_sensitivity.md`, and `results/ood_extrapolation_comparison.md`.

---

## 1. Model Performance & Conformal Uncertainty Quantification (UQ)

### Table 1a. Out-of-Fold Deterministic Accuracy: 5-Fold Specimen-Grouped CV vs. 55-Site LOSO

*Analytical baselines are deterministic across splits; ML residual surrogates learn residuals relative to Exact Darendeli (2001) and enforce `0.00%` curve monotonicity violations via specimen-wise isotonic projection.*

| Model | Validation Protocol | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ishibashi & Zhang (1993) | Analytical (All 55 Sites) | 0.7116 | 0.0820 | 0.7614 | 0.3642 | 2.5089 | 0.0662 | 0.8701 | 9.2800 |
| Zhang et al. (2005) — Tertiary | Analytical (All 55 Sites) | 0.8744 | 0.0584 | 0.8051 | 0.6383 | 1.6530 | 0.3098 | 0.9848 | 4.6390 |
| Zhang et al. (2005) — Quaternary | Analytical (All 55 Sites) | 0.9098 | 0.0470 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.9600 | 5.0682 |
| Simplified Baseline | Analytical (All 55 Sites) | 0.9365 | 0.0419 | 0.9130 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0253 |
| Exact Darendeli (2001) | Analytical (All 55 Sites) | 0.9365 | 0.0419 | 0.9130 | 0.7688 | 1.3990 | 0.3105 | 0.9805 | 4.0253 |
| MONO-PINN (PyTorch) | 5-Fold GroupKFold (Specimen) | 0.9386 | 0.0358 | 0.9043 | 0.8140 | 1.0790 | 0.4852 | 0.9769 | 3.7630 |
| Gaussian Process Regressor | 5-Fold GroupKFold (Specimen) | 0.9633 | 0.0259 | 0.9403 | 0.8348 | 1.0294 | 0.5368 | 0.9919 | 2.4206 |
| LightGBM (Monotonic) | 5-Fold GroupKFold (Specimen) | 0.9713 | 0.0230 | 0.9462 | 0.8714 | 0.8940 | 0.5900 | 0.9924 | 2.2336 |
| LightGBM (Monotonic) | LOSO (55 Geological Sites) | 0.9686 | 0.0240 | 0.9403 | 0.8344 | 1.0233 | 0.5514 | 0.9914 | 2.3418 |
| ExtraTrees (Isotonic) | 5-Fold GroupKFold (Specimen) | 0.9730 | 0.0216 | **0.9514** | 0.8759 | 0.8703 | 0.6139 | **0.9934** | **2.0181** |
| ExtraTrees (Isotonic) | LOSO (55 Geological Sites) | 0.9697 | 0.0234 | 0.9462 | 0.8517 | 0.9458 | 0.5806 | 0.9922 | 2.2241 |
| CatBoost (Monotonic) | 5-Fold GroupKFold (Specimen) | 0.9733 | 0.0215 | 0.9483 | 0.8796 | 0.8627 | 0.6128 | **0.9934** | 2.0266 |
| CatBoost (Monotonic) | LOSO (55 Geological Sites) | **0.9722** | **0.0224** | 0.9469 | **0.8569** | **0.9400** | **0.5821** | **0.9922** | **2.1781** |
| **Physics-Constrained Ensemble** | **5-Fold GroupKFold (Specimen)** | **0.9736** | **0.0214** | 0.9511 | **0.8805** | **0.8543** | **0.6143** | **0.9934** | 2.0257 |
| **Physics-Constrained Ensemble** | **LOSO (55 Geological Sites)** | 0.9714 | 0.0227 | **0.9480** | 0.8540 | 0.9454 | 0.5713 | **0.9922** | 2.1909 |

*Notes:* Relative to Exact Darendeli (2001), the Physics-Constrained Ensemble (`0.40 CatBoost + 0.35 ExtraTrees + 0.25 LightGBM`) reduces 5-fold MAE by **48.93%** on $G/G_{\max}$ and **38.93%** on $D$, and beats Exact Darendeli on **48/55 (87.3%)** sites for $G/G_{\max}$ and **50/55 (90.9%)** sites for $D$ under 55-site LOSO. In out-of-distribution (OOD) extrapolation relative to direct black-box CatBoost (`results/ood_extrapolation_comparison.md`), residual learning lowers $G/G_{\max}$ MAE by **17.4%–17.8%** at high stress ($\sigma'_0 > 250\text{ kPa}$) and **30.0%–33.3%** at high plasticity ($PI > 30\%$).

---

### Table 1b. Nominal 95% Conformal UQ Coverage, Sharpness & Monotonicity (Disjoint 3-Way vs. LOSO)

*All reported UQ intervals enforce **strict zero `Site` overlap** between base/quantile training, conformal calibration, and held-out test folds, alongside specimen-wise isotonic projection yielding **0.00% bound-monotonicity violations** across every target, method, and protocol. Legacy non-disjoint pooled-OOF numbers (`94.90%` $G/G_{\max}$, `95.06%` $D$ for CQR Scaled) are quarantined in `results/uq_pooled_oof_diagnostic.csv` as diagnostic-only.*

| UQ Protocol | Target ($N$) | Method | Overall Cov. [%] | Small Cov. [%] ($\gamma < 10^{-3}\%$) | Med. Cov. [%] ($10^{-3}\text{–}10^{-2}\%$) | Large Cov. [%] ($\gamma \ge 10^{-2}\%$) | Overall MPIW | Small-Strain MPIW | Winkler Score | Bound Viol. [%] |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Outer Specimen CV**<br>*(3-Way Site-Disjoint, `uq_comparison.md`)* | $G/G_{\max}$ (2,863) | Fixed Conformal | 93.15% | 100.00% | 97.79% | 84.38% | 0.1555 | 0.1089 | 0.2947 | **0.00%** |
| | $G/G_{\max}$ (2,863) | CQR (Additive) | **93.33%** | 99.50% | 94.94% | 87.59% | 0.1347 | 0.0535 | 0.2652 | **0.00%** |
| | $G/G_{\max}$ (2,863) | **CQR (Scaled)** | 92.46% | **94.84%** | **94.20%** | **89.29%** | **0.1272** | **0.0192** | **0.2389** | **0.00%** |
| | $D$ [%] (2,673) | Fixed Conformal | 93.34% | 98.03% | 97.68% | 87.11% | 5.5187 | 5.2096 | 9.0636 | **0.00%** |
| | $D$ [%] (2,673) | CQR (Additive) | **93.42%** | **96.05%** | **96.52%** | 89.35% | 5.2252 | 4.2543 | **8.0050** | **0.00%** |
| | $D$ [%] (2,673) | **CQR (Scaled)** | 91.02% | 89.31% | 93.78% | **89.62%** | **5.0058** | **3.3245** | 8.0645 | **0.00%** |
| **5-Fold Site-Disjoint (3-1-1)**<br>*(3 Train / 1 Cal / 1 Test Site, `audit_v2`)* | $G/G_{\max}$ (2,863) | Fixed Conformal | **95.14%** | 100.00% | 99.16% | 88.30% | 0.1479 | 0.1015 | 0.2418 | **0.00%** |
| | $G/G_{\max}$ (2,863) | CQR (Additive) | 94.31% | 99.24% | 96.63% | 88.84% | **0.1246** | 0.0394 | 0.2218 | **0.00%** |
| | $G/G_{\max}$ (2,863) | **CQR (Scaled)** | 94.80% | **94.58%** | **95.68%** | **94.20%** | 0.1362 | **0.0133** | **0.2024** | **0.00%** |
| | $D$ [%] (2,673) | Fixed Conformal | 93.94% | 99.01% | 98.95% | 86.93% | 5.8359 | 5.4326 | 9.2611 | **0.00%** |
| | $D$ [%] (2,673) | CQR (Additive) | **94.65%** | **96.38%** | **96.73%** | 91.94% | **5.1836** | 4.0379 | 7.4829 | **0.00%** |
| | $D$ [%] (2,673) | **CQR (Scaled)** | 94.24% | 93.26% | 94.20% | **94.81%** | 5.3558 | **3.4565** | **7.3102** | **0.00%** |
| **55-Site LOSO Context**<br>*(4/5 Train / 1/5 Cal / 1 Test Site, `audit_v2`)* | $G/G_{\max}$ (2,863) | Fixed Conformal | 94.66% | 100.00% | 99.37% | 86.88% | 0.1501 | 0.1040 | 0.2342 | **0.00%** |
| | $G/G_{\max}$ (2,863) | CQR (Additive) | **96.61%** | 99.75% | 98.52% | 92.77% | 0.1548 | 0.0602 | 0.2148 | **0.00%** |
| | $G/G_{\max}$ (2,863) | **CQR (Scaled)** | 96.37% | **96.98%** | **97.05%** | **95.36%** | **0.1494** | **0.0132** | **0.2010** | **0.00%** |
| | $D$ [%] (2,673) | Fixed Conformal | 93.64% | 98.36% | 98.73% | 86.75% | 5.5090 | 5.2149 | 9.0395 | **0.00%** |
| | $D$ [%] (2,673) | CQR (Additive) | 95.47% | **97.04%** | **97.26%** | 93.11% | **5.2450** | 4.0606 | **7.1701** | **0.00%** |
| | $D$ [%] (2,673) | **CQR (Scaled)** | **95.51%** | 93.26% | 94.62% | **97.49%** | 6.0019 | **3.7521** | 7.2551 | **0.00%** |

*Notes:*
- In the primary 5-fold Specimen CV (`uq_comparison.md`), purging all test-fold geological sites from the remaining pool yields $N_{\mathrm{Train}} = 713\text{–}871$ and $N_{\mathrm{Cal}} = 177\text{–}219$ points per fold (median disjoint calibration factors: Fixed $\Delta(G/G_{\max}) = 0.1081$, $\Delta D = 2.54\%$; CQR Scaled $q_{G/G_{\max}} = 0.3381$, $q_D = 0.4612$), explaining the slight finite-sample coverage dip below 95% (`92.46%` $G/G_{\max}$, `91.02%` $D$) compared to the site-grouped 3-1-1 (`94.80%` / `94.24%`) and 55-Site LOSO (`96.37%` / `95.51%`) protocols where larger disjoint training/calibration sets are retained.
- Across all protocols, homoscedastic `Fixed Conformal` systematically over-covers the linear small-strain plateau (`98.0%–100.0%`) while collapsing to **84.38%–88.30%** ($G/G_{\max}$) and **86.75%–87.11%** ($D$) at large strain ($\gamma \ge 10^{-2}\%$), whereas `CQR (Scaled)` restores large-strain coverage (**89.29%–95.36%** $G/G_{\max}$; **89.62%–97.49%** $D$) while cutting small-strain $G/G_{\max}$ interval width by **5.7×–7.9×** (`0.0132` vs. `0.1040` under 55-Site LOSO).

---

## 2. Stratified 1D Equivalent-Linear Site Response Validation (SRA)

Evaluated across **54 cases** (`6` out-of-fold test specimens $\times$ `3` deterministic broadband rock accelerograms $\times$ `3` rock PGA levels $\{0.10g, 0.25g, 0.40g\}$) on uniform $H = 30\text{ m}$ clay columns parameterized with specimen lab $G_{\max}$-derived $V_s$ (`167.9–283.2 m/s`) over elastic bedrock ($V_{s,\mathrm{rock}} = 760\text{ m/s}$, $\rho_{\mathrm{rock}} = 2400\text{ kg/m}^3$, $D_{\mathrm{rock}} = 0.5\%$), compared against Measured Laboratory RC Curves as Ground Truth (`results/site_response_error_summary.md` and `results/site_response_case_diagnostics.csv`).

### Table 2. Stratified Surface PGA and 5%-Damped $S_a(T)$ ($T \in [0.05\text{ s}, 3.0\text{ s}]$) Error Summary

| Intensity Level / Cohort | $N$ Cases | Non-Conv. Cases | Darendeli PGA MAE [g] | Virtual-RC PGA MAE [g] | PGA MAE Red. [%] | Darendeli $S_a$ MAE [g] | Virtual-RC $S_a$ MAE [g] | $S_a$ MAE Red. [%] | 4-Corner $S_a$ Inclusion [%] | Mean Band Width [g] | Exceeds Lab $\gamma_{\max}$ (GT / Any) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathrm{PGA}_{\mathrm{rock}} = 0.10g$ | 18 | 2 | 0.0107 | 0.0067 | +37.59% | 0.0157 | 0.0104 | +33.39% | 94.33% | 0.0845 | 0 / 2 |
| $\mathrm{PGA}_{\mathrm{rock}} = 0.25g$ | 18 | 7 | 0.0325 | 0.0321 | +1.29% | 0.0707 | 0.0481 | +31.87% | 94.33% | 0.2908 | 1 / 5 |
| $\mathrm{PGA}_{\mathrm{rock}} = 0.40g$ | 18 | 6 | 0.0530 | 0.0341 | +35.71% | 0.1181 | 0.0755 | +36.10% | 93.44% | 0.4264 | 9 / 15 |
| **Overall (All 54 Cases)** | **54** | **15** | **0.0321** | **0.0243** | **+24.30%** | **0.0681** | **0.0447** | **+34.43%** | **94.04%** | **0.2672** | **10 / 22** |
| **Converged Only (All Models & Corners)** | **39** | **0** | **0.0331** | **0.0226** | **+31.81%** | **0.0640** | **0.0347** | **+45.74%** | **94.00%** | **0.2516** | **5 / 10** |
| **Converged & In-Domain ($\le$ Lab $\gamma_{\max}$)** | **29** | **0** | **0.0263** | **0.0199** | **+24.61%** | **0.0466** | **0.0274** | **+41.32%** | **93.93%** | **0.1574** | **0 / 0** |

*Solver Non-Convergence & Strain-Exceedance Breakdown (`site_response_case_diagnostics.csv`):*
- **Non-convergence (`15/54` cases):** At least one simulation failed the `1.5%` effective-strain tolerance within `35` iterations in `15` cases (`2` at `0.10g`, `7` at `0.25g`, `6` at `0.40g`). Component-wise convergence counts are **52/54** for Ground Truth (`2` failures), **54/54** for Exact Darendeli (`0` failures), **51/54** for Virtual-RC Point (`3` failures), and **41/54** with all 4 CQR corners converging (`13` cases had at least one corner fail to converge, mostly on soft/nonlinear `SPEC_157` and `SPEC_018` corner bounds).
- **Lab-strain exceedance:** Peak effective shear strain $\gamma_{\mathrm{eff}}$ exceeded the specimen's maximum measured laboratory strain (`0.440%–0.578%`) in **10/54** Ground Truth simulations (`5/54` Darendeli, `11/54` Virtual-RC Point, and **22/54** across any model or corner, concentrated at `0.40g` where `15/18` cases exceed lab $\gamma_{\max}$ in at least one model/corner).
- **Profile consistency:** Virtual-RC improves both PGA and $S_a(T)$ accuracy on **5/6** out-of-fold profiles (`+17.6%` to `+56.6%` PGA MAE reduction; `+20.5%` to `+76.2%` $S_a$ MAE reduction), whereas `SPEC_043` ($PI = 59\%$, softest profile with $G_{\max} = 51.2\text{ MPa}, V_s = 167.9\text{ m/s}$) exhibits higher error (`-25.6%` PGA / `-29.2%` $S_a$).

---

## 3. Key Scientific Scope & Limitations

1. **4-Corner Deterministic Sensitivity Envelope vs. Interior-Point Nonlinearity (`results/site_response_error_summary.md`, `results/site_response_interior_validation.csv`):**
   - Propagating the four corners of the disjoint 95% CQR input box $(G/G_{\max,\mathrm{lo/hi}}, D_{\mathrm{lo/hi}})$ produces a **deterministic sensitivity bracket** (mean period-wise Ground Truth $S_a(T)$ inclusion `94.04%`, mean width `0.2672g`), **not** a calibrated 95% joint output prediction interval.
   - Because equivalent-linear site amplification shifts the soil column's effective fundamental period nonlinearly (`Resonance_Period_Spread_s` ranges `0.0415 s` to `2.9029 s`, mean `0.4895 s`), intermediate curves inside the CQR box can resonate near motion spectral peaks and exceed the 4-corner envelope. Evaluating `11` interior $(w_g, w_d)$ combinations per case ($5 \times 3$ grid excluding the 4 corners) shows a mean interior $S_a(T)$ inclusion rate of **`91.18%`** inside the 4-corner bracket (`92.08%` for converged cases, `93.20%` for converged & in-domain), with maximum interior overshoot above the upper 4-corner bound reaching **`1.1407g`** (`SPEC_143`, `GM1`, `0.40g`) and maximum undershoot reaching **`0.1312g`** (`SPEC_043`, `GM3`, `0.40g`). Augmenting the bracket with those 11 interior samples raises mean Ground Truth $S_a(T)$ inclusion from `94.04%` to `97.48%`.

2. **Specimen Lab-$G_{\max}$ Conditioning vs. Independent Field $V_s$ Validation (`results/gmax_anchoring_sensitivity.md`, `results/metrics_summary.md`):**
   - All reported `G_Anchored` metrics (`R^2 = 0.9934`, `MAE = 2.0257 MPa` for the Ensemble vs. `R^2 = 0.9805`, `MAE = 4.0253 MPa` for Exact Darendeli) and all 1D SRA soil profiles ($V_s = \sqrt{G_{\max,\mathrm{lab}} / \rho}$) are **conditioned on exact specimen-level laboratory $G_{\max}$** (`first3_max`), because the Italian Clays Archive does not contain independent in-situ borehole $V_s$ or field density measurements.
   - Since $G_{\max} = \rho V_s^2$, field shear-wave velocity error propagates approximately as $\Delta G_{\max} / G_{\max} \approx 2\,\Delta V_s / V_s$. Sensitivity analysis demonstrates rapid degradation under realistic anchoring noise: at $\sigma(G_{\max}) = 5\%$ ($\sim 2.5\%$ $V_s$), Ensemble $G_{\mathrm{anc}}$ MAE doubles from `2.03 MPa` to `4.36 MPa` ($R^2 = 0.9853$); at $\sigma(G_{\max}) = 10\%$ ($\sim 5.0\%$ $V_s$), MAE rises to **`7.39 MPa`** ($R^2 = 0.9588$, $a_{20} = 0.8862$); and at $\sigma(G_{\max}) = 20\text{–}30\%$ ($\sim 10\text{–}15\%$ $V_s$), MAE reaches **`13.58–20.49 MPa`** ($R^2 = 0.8612\text{–}0.6819$). Consequently, real-world absolute modulus error is governed primarily by in-situ $V_s$ characterization accuracy rather than normalized curve prediction residuals.

3. **Low Confining-Stress Damping Crossovers & Applicability Domain (`results/ood_extrapolation_comparison.md`):**
   - Although `Virtual-RC` preserves strict strain monotonicity (`0.00%` curve violations), Vucetic-Dobry plasticity ordering ($PI \in [5, 50]\%$), and $G/G_{\max}$ stress-hardening up to $\sigma'_0 = 800\text{ kPa}$ (beyond the archive maximum of $600\text{ kPa}$), **strict global damping monotonicity with confining stress ($\partial D / \partial \sigma'_0 \le 0$) is not enforced or guaranteed**.
   - Dense stress-grid audits ($\sigma'_0 \in [40, \dots, 800]\text{ kPa}$) identify localized damping crossovers starting at $\gamma \ge 0.005\%$, peaking at **`+1.36%`** between $\sigma'_0 = 50\text{ kPa}$ and $75\text{ kPa}$ at $\gamma = 0.2\%$ (plus a minor secondary tree-bin inversion of `+0.47%` across `200 -> 300 kPa` at $\gamma = 0.5\%$). Under 5-fold site-disjoint CV, inversions occur in **5/5 folds** (`mean max = +1.105%`, `worst fold = +1.678%`), driven predominantly by sparse overconsolidated specimens at $\sigma'_0 \le 60\text{ kPa}$.
   - Adding direct `log_confining = -1` monotonic tree constraints lowers CV damping accuracy (`MAE: 0.9680% -> 0.9811%`, $R^2$: `0.8454 -> 0.8402`) and fails to eliminate crossovers (**4/5 folds** remain inverted, up to `+1.558%`) because $\sigma'_0$ enters indirectly through Darendeli and normalized-strain prior features. `Virtual-RC` therefore retains unconstrained stress residuals for point accuracy and flags low-stress queries ($\sigma'_0 < 100\text{ kPa}$) via `assess_damping_stress_applicability`.

4. **Measured Damping Integrity & Strain-Domain Boundaries (`results/audit_v2_summary.md`, `results/site_response_error_summary.md`):**
   - Damping evaluation excludes all `190` plateau-backfilled points (`91` at $\gamma < 10^{-4}\%$, `99` at $\gamma \ge 10^{-4}\%$), and ablation confirms `Virtual-RC` maintains virtually identical accuracy when trained exclusively on the `2,673` genuinely measured points (`0.9438%` vs. `0.9454%` 55-site LOSO MAE).
   - Laboratory data span $\gamma \in [1.9\times 10^{-5}\%, 0.6055\%]$, so high-intensity site response (`0.40g`) pushes effective strains beyond specimen $\gamma_{\max}$ in `15/18` cases across models/corners; the `N = 29` Converged & In-Domain cohort provides the cleanest controlled validation of the laboratory constitutive domain (`+24.61%` PGA and `+41.32%` $S_a$ MAE reduction).
