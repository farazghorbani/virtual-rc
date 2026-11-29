# Virtual-RC: Physics-Guided Surrogate Modeling for Soil Dynamic Properties

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/farazghorbani/virtual-rc/actions/workflows/ci.yml/badge.svg)](https://github.com/farazghorbani/virtual-rc/actions/workflows/ci.yml)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **Solution 1: Normalized Modulus Reduction ($`G/G_{\max}`$) and Material Damping ($D$) Surrogate Modeling for Seismic Site Response Analysis (DEEPSOIL / PLAXIS / SHAKE).**

---

## 📌 Overview

In seismic geotechnical engineering and numerical site response codes (such as **DEEPSOIL**, **PLAXIS**, and **SHAKE**), non-linear soil response is driven by the **Normalized Modulus Reduction curve** $`G(\gamma)/G_{\max}`$ and the **Material Damping curve** $D(\gamma)$. Predicting the normalized curve eliminates site-to-site absolute modulus dispersion, cleanly decouples dynamic stiffness degradation from low-strain elastic stiffness, and enables seamless anchoring to in-situ field shear wave velocity measurements:

$$
G_{\max} = \rho V_s^2
$$

`Virtual-RC` provides an end-to-end physics-guided surrogate architecture:
1. **Specimen-Level $`G_{\max}`$ & Normalized Target**: Automatically extracts small-strain plateau modulus $`G_{\max}`$ using the **`first3_max`** rule (maximum measured shear modulus among the first three strain-sorted readings per specimen) and normalizes $`G/G_{\max} \in [0.01, 1.0]`$. Across the 164 Italian Clays specimens, 74 lack readings at $`\gamma \le 10^{-4}\%`$ (all 164 have readings at $`\gamma \le 10^{-3}\%`$); sensitivity testing against `first_valid_reading` shows $`< 0.88\%`$ $`G_{\max}`$ shift (`max ratio = 1.008742`) and identical model superiority.
2. **17-Feature Physics-Guided Representation & Normalized Residual Learning**:
   Combines **8 base soil & test state features** ($\rho$, $`e_0`$, $\mathrm{PI}$, $\mathrm{LL}$, $`w_n`$, $\mathrm{OCR}$, $`\log_{10}(\sigma'_0/p_a)`$, $`\log_{10}\gamma`$) with **9 engineered & physics-prior features** ($`\gamma/\gamma_{r,\mathrm{Dar}}`$, $`F(e)_{\mathrm{Jamiolkowski}} = e_0^{-1.3}`$, $`F(e)_{\mathrm{Hardin}}`$, $`I_L`$, $`(G/G_{\max})_{\mathrm{Dar}}`$, $`D_{\mathrm{Dar}}`$, $`\gamma_{r,\mathrm{Dar}}`$, $`(G/G_{\max})_{\mathrm{HD}}`$, $`D_{\mathrm{HD}}`$) to predict Darendeli residuals:

   $$
   \Delta (G/G_{\max}) = (G/G_{\max})_{\text{meas}} - (G/G_{\max})_{\text{Darendeli}}
   $$

   $$
   \Delta D = D_{\text{meas}} - D_{\text{Darendeli}}
   $$

   anchored to $`G/G_{\max} \to 1.0`$ at small strains.
3. **Monotonic Physics Constraints**:
   Strictly enforces degradation and dissipation physics across all cyclic strain amplitudes via monotone tree constraints and per-specimen isotonic projection:

   $$
   \frac{\partial(G/G_{\max})}{\partial\gamma} \le 0 \quad (\text{Degradation of stiffness with cyclic strain})
   $$

   $$
   \frac{\partial D}{\partial\gamma} \ge 0 \quad (\text{Increase in hysteretic energy dissipation})
   $$

4. **Monotonic Physics-Informed Neural Network (MONO-PINN)**:
   A deep parametric PyTorch architecture that predicts constitutive soil parameters ($`\gamma_r, a, D_{\min}, b`$) via `Softplus` activations and routes them through analytical constitutive layers to guarantee $C^\infty$-smooth, strictly monotonic dynamic curves by construction.
5. **Physics-Constrained Monotonic Ensemble + Disjoint Conformal Uncertainty**:
   Blends **CatBoost (`0.40`)**, **ExtraTrees (`0.35`)**, and **LightGBM (`0.25`)** under strict strain-monotonic curve projections, paired with heteroscedastic **Scaled Conformalized Quantile Regression (CQR)** bands calibrated under strictly disjoint Train/Calibration/Test geological-site splits (`results/uq_comparison.md`, `results/audit_v2/uq_site_disjoint_metrics.md`).
6. **Lab-$`G_{\max}`$-Conditioned Modulus Anchoring (Prospective Field $`V_s`$ Workflow)**:
   Reconstructs absolute dynamic shear modulus curves:

   $$
   G_{\text{anchored}}(\gamma) = \widehat{(G/G_{\max})}(\gamma) \times G_{\max,\text{lab}}
   $$

   achieving $`R^2 = 0.9934`$ ($\text{MAE} = 2.03\text{ MPa}$) when conditioned on each specimen's laboratory-measured $`G_{\max}`$ (independent field borehole $`V_s`$ / in-situ density measurements are not included in this archive; see `results/gmax_anchoring_sensitivity.md` for error propagation under anchoring uncertainty).

---

## 🔬 Physics Formulations

### 1. Darendeli (2001) Normalized Hyperbolic Model
Reference shear strain $`\gamma_r`$ (Eq. 2.13):

$$
\gamma_r = (\phi_1 + \phi_2 \cdot \mathrm{PI} \cdot \mathrm{OCR}^{\phi_3}) \cdot \left(\frac{\sigma'_0}{p_a}\right)^{\phi_4}
$$

Normalized modulus reduction curve (Eq. 2.12):

$$
\left(\frac{G}{G_{\max}}\right)_{\text{Dar}}(\gamma) = \frac{1}{1 + \left(\frac{\gamma}{\gamma_r}\right)^a} \quad (a = 0.9190)
$$

Small-strain damping $`D_{\min}`$ with excitation frequency $f$ [Hz] (Eq. 2.14):

$$
D_{\min} = (\phi_6 + \phi_7 \cdot \mathrm{PI} \cdot \mathrm{OCR}^{\phi_8}) \cdot \left(\frac{\sigma'_0}{p_a}\right)^{\phi_9} \cdot (1 + \phi_{10} \ln(f))
$$

Closed-form Masing damping with curvature polynomial correction (Eq. 2.15–2.19):

$$
b = \phi_{11} + \phi_{12} \ln(N)
$$

$$
D_{\text{Dar}}(\gamma) = b \cdot \left(\frac{G}{G_{\max}}(\gamma)\right)^{0.1} D_{\text{Masing}}(\gamma) + D_{\min}
$$

where $`f = 1.0\text{ Hz}`$ and $`N = 10`$ cycles default for standard resonant column testing.

### 2. Parametric MONO-PINN Architecture (PyTorch)
The `MONO-PINN` maps specimen state features ($`\rho, e_0, \mathrm{PI}, \mathrm{LL}, w_n, \mathrm{OCR}, \sigma'_0, F(e), \mathrm{LI}`$) through a deep multilayer perceptron to strictly positive constitutive curve parameters via `Softplus` transformations:

$$
\gamma_r = \text{Softplus}(z_{\gamma r}) \cdot 0.08 + 10^{-4} > 0
$$

$$
a = \text{Softplus}(z_a) \cdot 0.8 + 0.3 > 0
$$

$$
D_{\min} = \text{Softplus}(z_{D\min}) \cdot 2.0 + 0.1 > 0
$$

$$
b = \text{Softplus}(z_b) \cdot 15.0 + 1.0 > 0
$$

These parameters pass into analytical, differentiable constitutive equations for any strain $\gamma$:

$$
\frac{G}{G_{\max}}(\gamma) = \frac{1}{1 + \left(\frac{\gamma}{\gamma_r}\right)^a}, \qquad D(\gamma) = D_{\min} + b \left(1 - \frac{G}{G_{\max}}(\gamma)\right)
$$

**Architectural Monotonicity Guarantees:**

$$
\frac{\partial(G/G_{\max})}{\partial\gamma} = -\frac{a \left(\frac{\gamma}{\gamma_r}\right)^{a-1} \frac{1}{\gamma_r}}{\left(1 + \left(\frac{\gamma}{\gamma_r}\right)^a\right)^2} < 0 \quad \forall \gamma > 0
$$

$$
\frac{\partial D}{\partial\gamma} = -b \frac{\partial(G/G_{\max})}{\partial\gamma} > 0 \quad \forall \gamma > 0
$$

Trained end-to-end via a composite **Physics-Informed Loss**:

$$
\mathcal{L} = \mathcal{L}_{\text{Huber}}(G/G_{\max}) + \lambda_D \mathcal{L}_{\text{Huber}}(D) + \lambda_{\text{phys}} \mathcal{L}_{\text{prior}}
$$

with AdamW, Cosine Annealing learning rate schedule, and early stopping.

### 3. Normalized Residual Reconstruction

$$
\widehat{\left(\frac{G}{G_{\max}}\right)} = \text{clip}\left(\left(\frac{G}{G_{\max}}\right)_{\text{Dar}} + \Delta\widehat{\left(\frac{G}{G_{\max}}\right)}, 0.01, 1.0\right)
$$

$$
\hat{D} = \max\left(D_{\text{Dar}} + \Delta\hat{D}, 0.0\right)
$$

$$
\hat{G}_{\text{anchored}}(\gamma) = \widehat{\left(\frac{G}{G_{\max}}\right)}(\gamma) \times G_{\max}
$$

---

## 🗂️ Standardized Tabular Schema

The cleaned dataset and custom lab templates adhere to the following schema:

| Column | Type | Unit | Description |
|:---|:---:|:---:|:---|
| `Specimen_ID` | String | - | Unique identifier for each soil specimen/test stage |
| `Soil_Type` | String | - | USCS soil classification (e.g. `CH`, `CL`) |
| `Density_Mg_m3` | Float | $\text{Mg/m}^3$ | Bulk soil density |
| `Void_Ratio` | Float | - | Initial void ratio $`e_0`$ |
| `PI_pct` | Float | % | Plasticity Index |
| `LL_pct` | Float | % | Liquid Limit |
| `Water_Content_pct` | Float | % | Natural water content |
| `OCR` | Float | - | Overconsolidation Ratio |
| `Confining_Pressure_kPa` | Float | kPa | Effective confining stress $`\sigma'_0`$ |
| `Gmax_MPa` | Float | MPa | Small-strain plateau shear modulus $`G_{\max}`$ |
| `Shear_Strain_pct` | Float | % | Cyclic shear strain amplitude $\gamma$ |
| `Shear_Modulus_MPa` | Float | MPa | Dynamic shear modulus $G$ |
| `G_Gmax` | Float | - | Normalized modulus reduction ratio in $`[0.01, 1.0]`$ |
| `Damping_Ratio_pct` | Float | % | Material damping ratio $D$ |
| `D_is_measured` | Bool | - | `True` for genuinely measured damping (`2,673` pts), `False` for backfilled plateau pts (`190` pts) |

> **Damping Provenance (`D_is_measured`):** Of the `2,863` cleaned points across `164` specimens (`55` geological sites), **`2,673` points are genuinely measured** (`D_is_measured == True`) and **`190` points across `138` specimens are backfilled** via small-strain plateau backward fill (`91` at $`\gamma < 10^{-4}\%`$, `99` at $`\gamma \ge 10^{-4}\%`$; distributed across strain regimes as `186` Low $`< 10^{-3}\%`$, `1` Medium $`[10^{-3}\%, 10^{-2}\%)`$, and `3` High $`\ge 10^{-2}\%`$). All damping metrics ($R^2$, MAE, $`a_{20}`$, UQ coverage) are evaluated strictly on the `2,673` genuinely measured points.

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install dependencies (`scikit-learn>=1.4.0` and `joblib>=1.3.0` required; optional exact constraint file included):
```bash
git clone https://github.com/farazghorbani/virtual-rc.git
cd virtual-rc
pip install -r requirements.txt
# Or using the reference environment constraints:
# pip install -r requirements.txt -c constraints.txt
```

### 2. Reference Dataset Provenance & Extraction (`Italian Clays Archive`)
- **Archive Source & Exclusion Policy:** The full laboratory dataset is stored in `data/external/Italian_Clays_Archive.xlsx` (~48 MB Resonant Column & Cyclic Torsional Shear workbook compiled across 55 Italian clay deposits, containing `Legend`, `Dataset`, borehole stratigraphy sheets, and CTS cycle step sheets). Both `data/external/*.xlsx` and `data/external/*.csv` are excluded from git via `.gitignore` due to size and third-party laboratory redistribution restrictions; contact the repository maintainer or original Italian geotechnical archive custodians for raw workbook access.
- **Expected Reference Checksum & Extraction Counts:**
  - `Italian_Clays_Archive.xlsx` SHA-256: `df9402610d3fba7f03ec8f50b19e625e1df468076f76a90fc4755a4bf94024d4`
  - Running `python -m src.data_loader` extracts **`2,863` cleaned points across `164` specimens** (`55` geological sites; `6` raw specimens lacking `PI` or measurable `D` are filtered), with **`2,673` genuinely measured damping readings** (`D_is_measured == True`) and **`190` small-strain backfilled points** across `138` specimens (`cleaned CSV` SHA-256: `f717fef72b2c9b64472563627673449e3bc212634427ce56c81bcded2622f05c`).
- **Tracked Fresh-Clone Test Fixtures:** For fresh clones without the 48 MB archive, the repository includes both [`data/sharif_lab_template.csv`](data/sharif_lab_template.csv) (8 clay specimens, 104 rows) and the minimal synthetic archive fixture [`data/fixtures/sample_italian_clays.xlsx`](data/fixtures/sample_italian_clays.xlsx) covering Excel sheet extraction and site metadata parsing.

### 3. Run Unit & Regression Tests (CI & Local)
Execute the full automated suite (**78 tests** across `tests/test_virtual_rc.py` and `tests/test_audit_v2.py`; on fresh clones without `data/external/`, raw-archive tests are explicitly skipped and reported via `-rs` in GitHub Actions CI `.github/workflows/ci.yml`):
```bash
pytest -v -rs
```

### 4. Run Full Benchmark Reproduction (Requires `Italian_Clays_Archive.xlsx`)
Run strict 5-Fold GroupKFold and 55-Site LOSO evaluation on Italian Clays (also exports `results/run_metadata.json`):
```bash
python -m src.evaluate
```
Run the full reproducible `audit_v2` suite (Steps 1–5: $`G_{\max}`$ sensitivity & SHA-256/seed/environment metadata, 4-way 55-site LOSO ablation, damping regime/backfill/frequency diagnostics, site-disjoint UQ, and low-input progression):
```bash
python -m src.audit_v2 --steps 1 2 3 4 5
```
Or train strictly on custom laboratory CSV data without fallback extraction (e.g., Sharif University lab template):
```bash
python -m src.evaluate --custom-data data/sharif_lab_template.csv --n-splits 4
```

---

## 📊 Benchmark Results (Solution 1: Normalized Dynamic Modeling)

Evaluated on **164 unique specimens** (**55 geological sites**, **2,863 total points**; damping evaluated strictly on **`2,673` genuinely measured points**) under strict **5-Fold GroupKFold** (unseen specimens):

| Model | $`G/G_{\max}`$ $R^2$ | $`G/G_{\max}`$ MAE | $`G/G_{\max}`$ $`a_{20}`$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $`a_{20}`$ | $`G_{\text{anchored}}`$ $R^2$ | $`G_{\text{anchored}}`$ MAE [MPa] | Monotonicity Preserved |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Exact Darendeli (2001)** | 0.9365 | 0.0419 | 0.9130 | 0.7688 | 1.3990 | 0.3105 | 0.9805 | 4.0253 | Yes |
| **CatBoost (Monotonic)** | 0.9733 | 0.0215 | 0.9483 | 0.8796 | 0.8627 | 0.6128 | **0.9934** | 2.0266 | **Strictly Yes** |
| **LightGBM (Monotonic)** | 0.9713 | 0.0230 | 0.9462 | 0.8714 | 0.8940 | 0.5900 | 0.9924 | 2.2336 | **Strictly Yes** |
| **ExtraTrees (Isotonic)** | 0.9730 | 0.0216 | **0.9514** | 0.8759 | 0.8703 | 0.6139 | **0.9934** | **2.0181** | **Strictly Yes** |
| **Gaussian Process Regressor (GPR)** | 0.9633 | 0.0259 | 0.9403 | 0.8348 | 1.0294 | 0.5368 | 0.9919 | 2.4206 | High |
| **MONO-PINN (PyTorch)** | 0.9386 | 0.0358 | 0.9043 | 0.8140 | 1.0790 | 0.4852 | 0.9769 | 3.7630 | **$C^\infty$ Smooth & Strict** |
| **Physics-Constrained Ensemble** | **0.9736** | **0.0214** | 0.9511 | **0.8805** | **0.8543** | **0.6143** | **0.9934** | 2.0257 | **Strictly Yes** |

### Key Verified Findings (`results/` and `results/audit_v2/`):
- **Normalized Modulus Reduction ($`G/G_{\max}`$)**: 5-fold GroupKFold error drops from $`\text{MAE} = 0.0419`$ (`Exact Darendeli`) to **$`\text{MAE} = 0.0214`$** ($`R^2 = \mathbf{0.9736}`$). Under 55-Site Leave-One-Site-Out (**LOSO**), `CatBoost (res_phys)` achieves **$`\text{MAE} = 0.0224`$** ($`R^2 = 0.9722`$, beating Exact Darendeli on **48/55 = 87.3%** of sites) and `Physics-Constrained Ensemble` achieves **$`\text{MAE} = 0.0226\text{–}0.0227`$** ($`R^2 = 0.9714\text{–}0.9715`$, winning **48/55 = 87.3%** of sites). Superiority holds identically under `first_valid_reading` $`G_{\max}`$ normalization (55-site LOSO MAE: `0.0221` CatBoost / `0.0225` Ensemble vs. `0.0421` Exact Darendeli).
- **Material Damping ($D$, strictly measured points $`N = 2,673`$)**: 5-fold GroupKFold error drops from $`\text{MAE} = 1.3990\%`$ to **$`0.8543\%`$** ($`R^2 = \mathbf{0.8805}`$; **`0.8564%`** when trained strictly on the `2,673` measured points without backfilled rows). Under 55-Site LOSO, error drops to **$`0.9400\%`$** (`CatBoost`, $`R^2 = 0.8569`$, **50/55 = 90.9%** site win-rate) and **$`0.9454\%`$** (`Ensemble`, $`0.9438\%`$ when trained strictly on measured points), eliminating Exact Darendeli's $`-1.4250\%`$ low-strain ($`f = 1\text{ Hz}`$) baseline bias and $`+1.5346\%`$ hysteretic growth bias across $`f \in [0.1, 100]\text{ Hz}`$.
- **Lab-$`G_{\max}`$-Conditioned Anchored Modulus ($`G_{\text{anchored}}`$, `results/gmax_anchoring_sensitivity.md`)**: When conditioned on exact laboratory $`G_{\max}`$, reconstructed modulus MAE drops from $`4.03\text{ MPa}`$ to **$`2.03\text{ MPa}`$** ($`R^2 = \mathbf{0.9934}`$); introducing realistic field $`G_{\max}`$ estimation uncertainty of $\sigma(G_{\max}) = 10\%$ ($\sim 5\%$ $`V_s`$ error) increases Ensemble MAE to `7.39 MPa` ($`R^2 = 0.9588`$), confirming that real-world absolute modulus error becomes dominated by $`G_{\max}/V_s`$ characterization accuracy rather than normalized curve error.
- **Disjoint 5-Fold UQ vs. 55-Site LOSO UQ (`results/uq_comparison.md`, `results/audit_v2/uq_site_disjoint_metrics.md`)**: Under strictly site-isolated Train/Calibration/Test 5-Fold GroupKFold (`results/uq_split_roles.csv`), `CQR (Scaled)` achieves held-out coverage of **92.46%** ($`G/G_{\max}`$) and **91.02%** ($D$) at 0.00% bounds violations (legacy pooled-OOF calibration is isolated in `results/uq_pooled_oof_diagnostic.csv` as diagnostic-only). Under strictly site-disjoint 55-Site LOSO splits, homoscedastic `Fixed Conformal` drops to **86.88%** ($`G/G_{\max}`$) and **86.75%** ($D$) at large strain ($`\gamma \ge 10^{-2}\%`$), whereas `CQR (Scaled)` achieves **96.37%** overall ($`G/G_{\max}`$, 7.9x sharper low-strain MPIW `0.0132`) and **95.51%** overall ($D$).
- **Downstream 1D Site Response Validation (`results/site_response_error_summary.md`)**: Across 54 out-of-fold cases (6 profiles $\times$ 3 motions $\times$ 3 rock PGAs, parameterized with lab $`G_{\max}`$-derived $`V_s`$), `Virtual-RC` reduces overall PGA MAE by **24.30%** and $`S_a(T)`$ MAE by **34.43%** (`39/54` cases achieve full solver convergence across all models/corners, yielding **31.81%** PGA and **45.74%** $`S_a(T)`$ MAE reduction; `29/54` converged & strictly within lab $`\gamma_{\max}`$ yield **24.61%** PGA and **41.32%** $`S_a(T)`$ reduction). The 4-corner propagation of disjoint CQR bounds serves as a **deterministic sensitivity envelope** (not a calibrated 95% joint output CI), showing **91.18%** interior-curve $`S_a(T)`$ inclusion with resonance-shift overshoot up to `1.1407g` inside the box.
- **Low-Stress Damping Applicability Scope (`results/ood_extrapolation_comparison.md`)**: Dense confining-stress sweeps ($\sigma'_0 \in [40, \dots, 800]\text{ kPa}$) reveal localized damping ordering inversions peaking at **$+1.36\%$** (`50->75 kPa` at $\gamma = 0.2\%$, driven by sparse OC specimens $\sigma'_0 \le 60\text{ kPa}$) and a smaller **$+0.47\%$** secondary tree-bin step (`200->300 kPa`), so `Virtual-RC` does not enforce global $\partial D / \partial \sigma'_0 \le 0$ and warns explicitly via `assess_damping_stress_applicability` when $\sigma'_0 < 100\text{ kPa}$.
- **Practical Low-Input Progression (`results/audit_v2/low_input_progression_loso55.md`)**: With only $`(\gamma, \mathrm{PI}, \sigma'_0)`$ and assumed $`\mathrm{OCR}=1.0`$, Virtual-RC cuts 55-site LOSO $`G/G_{\max}`$ MAE to `0.0296` (Ensemble) and $D$ MAE to `1.0594%`; adding `OCR` provides the largest marginal $`G/G_{\max}`$ gain (`-0.0032` $`\to 0.0264`$), adding `e0` provides the largest marginal $D$ gain (`-0.0678%` $`\to 1.0010\%`$), and adding bulk density $\rho$ reaches full-model $`G/G_{\max}`$ accuracy (`0.0223` CatBoost / `0.0227` Ensemble) before $\mathrm{LL}$ and $`w_n`$ refine $D$ to `0.9400%` / `0.9454%`.

---

## 📁 Repository Structure

```
virtual-rc/
├── .github/workflows/
│   └── ci.yml                         # GitHub Actions CI running fixture/unit tests (pytest -v -rs)
├── data/
│   ├── external/                      # Ignored by git
│   │   ├── Italian_Clays_Archive.xlsx # 48 MB raw archive
│   │   └── italian_clays_cleaned.csv  # 2,863 cleaned points (15 columns, incl. D_is_measured)
│   ├── fixtures/
│   │   └── sample_italian_clays.xlsx  # Tracked synthetic Excel fixture for Excel extractor CI tests
│   └── sharif_lab_template.csv        # Sharif University lab template
├── results/                           # Generated evaluation & audit_v2 artifacts
│   ├── audit_v2/                      # Reproducibility metadata (hashes/seeds/versions), split logs, ablations, diagnostics, UQ
│   ├── audit_v2_summary.md            # Consolidated Audit v2 technical summary
│   ├── run_metadata.json              # Pipeline run manifest (git commit, dataset hashes, seeds, versions)
│   ├── metrics_summary.csv
│   ├── metrics_summary.md
│   ├── loso_vs_groupkfold_comparison.csv
│   ├── uq_comparison.csv
│   ├── uq_split_roles.csv
│   ├── gmax_anchoring_sensitivity.csv
│   ├── ood_extrapolation_comparison.csv
│   ├── low_stress_crossover_audit.csv
│   ├── site_response_error_summary.csv
│   ├── site_response_case_diagnostics.csv
│   ├── site_response_interior_validation.csv
│   ├── parity_plot_G_Gmax.png         # 5-panel parity for G/Gmax
│   ├── parity_plot_D.png              # 5-panel parity for Damping
│   ├── parity_plot_G_anchored.png     # 5-panel parity for Lab-Gmax Anchored G
│   ├── sample_curves_comparison.png   # Degradation curves + MONO-PINN & Disjoint CQR CI
│   └── site_response_spectra_comparison.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Archive parsing, row-order-invariant normalization & metadata/hash utilities
│   ├── physics_baseline.py            # Hardin-Drnevich, Exact Darendeli (2001), Ishibashi-Zhang, Zhang (2005)
│   ├── pinn_rc.py                     # Monotonic Physics-Informed Neural Network (PyTorch, val_data early stopping)
│   ├── surrogate_rc.py                # 17-feature engineer, monotonic ML ensemble, CQR & stress applicability check
│   ├── evaluate.py                    # GroupKFold/LOSO evaluation, disjoint UQ, Lab-Gmax sensitivity, SHAP & plots
│   ├── physical_audit.py              # OOD extrapolation, parametric physics sweeps & dense stress crossover audit
│   ├── site_response.py               # 1D equivalent-linear SRA convergence/interior-envelope validation
│   └── audit_v2.py                    # Reproducible 5-step Audit v2 suite
├── tests/
│   ├── __init__.py
│   ├── test_virtual_rc.py             # 68 core unit, artifact, and Phase 1-3 regression tests
│   └── test_audit_v2.py               # 10 Audit v2 unit & artifact integrity tests
├── .gitignore
├── LICENSE                            # MIT License
├── constraints.txt                    # Pinned reference environment constraints
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 📜 Citation & References
1. Darendeli, M. B. (2001). *Development of a new family of normalized modulus reduction and material damping curves*. Ph.D. Dissertation, University of Texas at Austin.
2. Hardin, B. O., & Drnevich, V. P. (1972). *Shear modulus and damping in soils: Measurement and parameter effects*. Journal of Soil Mechanics & Foundations Division, ASCE.
3. Hashash, Y. M. A., et al. (2016). *DEEPSOIL 6.1: User Manual*. University of Illinois at Urbana-Champaign.
4. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
