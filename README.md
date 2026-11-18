# Virtual-RC: Physics-Guided Surrogate Modeling for Soil Dynamic Properties

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **Solution 1: Normalized Modulus Reduction ($G/G_{\max}$) and Material Damping ($D$) Surrogate Modeling for Seismic Site Response Analysis (DEEPSOIL / PLAXIS / SHAKE).**

---

## 📌 Overview

In seismic geotechnical engineering and numerical site response codes (such as **DEEPSOIL**, **PLAXIS**, and **SHAKE**), non-linear soil response is driven by the **Normalized Modulus Reduction curve** $G(\gamma)/G_{\max}$ and the **Material Damping curve** $D(\gamma)$. Predicting the normalized curve eliminates site-to-site absolute modulus dispersion, cleanly decouples dynamic stiffness degradation from low-strain elastic stiffness, and enables seamless anchoring to in-situ field shear wave velocity measurements:
$$G_{\max} = \rho V_s^2$$

`Virtual-RC` provides an end-to-end physics-guided surrogate architecture:
1. **Specimen-Level $G_{\max}$ & Normalized Target**: Automatically extracts small-strain plateau modulus $G_{\max}$ ($\gamma \le 10^{-4}\%$) and bounds $G/G_{\max} \in (0, 1.0]$.
2. **Physics-Guided Normalized Residual Learning**:
   $$\Delta (G/G_{\max}) = (G/G_{\max})_{\text{meas}} - (G/G_{\max})_{\text{Darendeli}}$$
   $$\Delta D = D_{\text{meas}} - D_{\text{Darendeli}}$$
   anchored to $G/G_{\max} \to 1.0$ at small strains.
3. **Monotonic Physics Constraints**:
   Strictly enforces degradation and dissipation physics across all cyclic strain amplitudes:
   $$\frac{\partial(G/G_{\max})}{\partial\gamma} \le 0 \quad (\text{Degradation of stiffness with cyclic strain})$$
   $$\frac{\partial D}{\partial\gamma} \ge 0 \quad (\text{Increase in hysteretic energy dissipation})$$
4. **Physics-Constrained Monotonic Ensemble + Split/CV Conformal 95% Uncertainty**:
   Blends **CatBoost**, **LightGBM**, and **ExtraTrees** under strict monotonic curve projections with mathematically guaranteed 95% coverage conformal prediction bands.
5. **Field $V_s$ / Bender-Element Anchoring**:
   Reconstructs dynamic shear modulus curves:
   $$G_{\text{anchored}}(\gamma) = \widehat{(G/G_{\max})}(\gamma) \times G_{\max}$$
   achieving $R^2 = 0.9932$ across unseen specimens!

---

## 🔬 Physics Formulations

### 1. Darendeli (2001) Normalized Hyperbolic Model
Reference shear strain $\gamma_r$:
$$\gamma_r = (\phi_1 + \phi_2 \cdot \mathrm{PI} \cdot \mathrm{OCR}^{\phi_3}) \cdot \left(\frac{\sigma'_0}{p_a}\right)^{\phi_4}$$
Normalized modulus reduction curve:
$$\left(\frac{G}{G_{\max}}\right)_{\text{Dar}}(\gamma) = \frac{1}{1 + \left(\frac{\gamma}{\gamma_r}\right)^a} \quad (a = 0.9190)$$
Small-strain damping $D_{\min}$:
$$D_{\min} = (\phi_6 + \phi_7 \cdot \mathrm{PI} \cdot \mathrm{OCR}^{\phi_8}) \cdot \left(\frac{\sigma'_0}{p_a}\right)^{\phi_9} \cdot (1 + \phi_{10} \ln(N))$$
Damping curve:
$$D_{\text{Dar}}(\gamma) = D_{\min} + b \cdot D_{\text{Masing}}(\gamma) \cdot \left(\frac{G}{G_{\max}}\right)^{0.1}$$

### 2. Normalized Residual Reconstruction
$$\widehat{\left(\frac{G}{G_{\max}}\right)} = \text{clip}\left(\left(\frac{G}{G_{\max}}\right)_{\text{Dar}} + \Delta\widehat{\left(\frac{G}{G_{\max}}\right)}, \; 0.01, \; 1.0\right)$$
$$\hat{D} = \max\left(D_{\text{Dar}} + \Delta\hat{D}, \; 0.0\right)$$
$$\hat{G}_{\text{anchored}}(\gamma) = \widehat{\left(\frac{G}{G_{\max}}\right)}(\gamma) \times G_{\max}$$

---

## 🗂️ Standardized Tabular Schema

The cleaned dataset and custom lab templates adhere to the following schema:

| Column | Type | Unit | Description |
|:---|:---:|:---:|:---|
| `Specimen_ID` | String | - | Unique identifier for each soil specimen/test stage |
| `Soil_Type` | String | - | USCS soil classification (e.g. `CH`, `CL`) |
| `Density_Mg_m3` | Float | $\text{Mg/m}^3$ | Bulk soil density |
| `Void_Ratio` | Float | - | Initial void ratio $e_0$ |
| `PI_pct` | Float | % | Plasticity Index |
| `LL_pct` | Float | % | Liquid Limit |
| `Water_Content_pct` | Float | % | Natural water content |
| `OCR` | Float | - | Overconsolidation Ratio |
| `Confining_Pressure_kPa` | Float | kPa | Effective confining stress $\sigma'_0$ |
| `Gmax_MPa` | Float | MPa | Small-strain plateau shear modulus $G_{\max}$ |
| `Shear_Strain_pct` | Float | % | Cyclic shear strain amplitude $\gamma$ |
| `Shear_Modulus_MPa` | Float | MPa | Dynamic shear modulus $G$ |
| `G_Gmax` | Float | - | Normalized modulus reduction ratio in $(0, 1.0]$ |
| `Damping_Ratio_pct` | Float | % | Material damping ratio $D$ |

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/your-username/virtual-rc.git
cd virtual-rc
pip install -r requirements.txt
```

### 2. Extract & Clean Dataset
Extract and standardize curves from the 48 MB Italian Clays archive:
```bash
python -m src.data_loader
```
*(The raw `.xlsx` and generated `.csv` in `data/external/` are automatically excluded from git tracking via `.gitignore`).*

### 3. Run Unit Tests
Execute the automated test suite:
```bash
pytest -v
```

### 4. Run Training & Cross-Validation
Run strict 5-Fold GroupKFold evaluation on Italian Clays:
```bash
python -m src.evaluate
```
Or train on custom laboratory data (e.g. Sharif University lab template):
```bash
python -m src.evaluate --custom-data data/sharif_lab_template.csv --n-splits 4
```

---

## 📊 Benchmark Results (Solution 1: Normalized Dynamic Modeling)

Evaluated on **164 unique specimens** across **2,863 measurement points** under strict **5-Fold GroupKFold** (unseen specimens):

| Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $D$ $R^2$ | $D$ MAE [%] | $G_{\text{anchored}}$ $R^2$ | $G_{\text{anchored}}$ MAE [MPa] | Monotonicity Preserved | 95% Coverage |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Physics Baseline (Darendeli)** | 0.9365 | 0.0419 | 0.7657 | 1.4067 | 0.9805 | 4.0253 | Yes | - |
| **CatBoost (Monotonic)** | 0.9738 | 0.0214 | 0.8792 | 0.8481 | 0.9930 | 2.0470 | **Strictly Yes** | - |
| **LightGBM (Monotonic)** | 0.9721 | 0.0229 | 0.8686 | 0.8878 | 0.9924 | 2.2316 | **Strictly Yes** | - |
| **ExtraTrees (Isotonic)** | 0.9731 | 0.0216 | 0.8751 | 0.8631 | 0.9933 | 2.0229 | **Strictly Yes** | - |
| **Gaussian Process Regressor (GPR)** | 0.9633 | 0.0259 | 0.8364 | 1.0109 | 0.9919 | 2.4195 | High | 95% CI |
| **Physics-Constrained Ensemble** | **0.9740** | **0.0213** | **0.8791** | **0.8477** | **0.9932** | **2.0297** | **Strictly Yes** | **95.04%** |

### Key Improvements:
- **Normalized Modulus Reduction ($G/G_{\max}$)**: Error cut in half from $\text{MAE} = 0.0419$ to **$\text{MAE} = 0.0213$** ($R^2$ increases to **0.9740**).
- **Material Damping ($D$)**: Error reduced by **40%** from $\text{MAE} = 1.41\%$ to **$0.85\%$** ($R^2$ increases from 0.7657 to **0.8791**).
- **Anchored Modulus ($G_{\text{anchored}}$)**: Reconstructed modulus error dropped from $4.03\text{ MPa}$ to **$2.03\text{ MPa}$** ($R^2 = \mathbf{0.9932}$).

---

## 📁 Repository Structure

```
virtual-rc/
├── data/
│   ├── external/                      # Ignored by git
│   │   ├── Italian_Clays_Archive.xlsx # 48 MB raw archive
│   │   └── italian_clays_cleaned.csv  # 2,863 cleaned points (14 columns)
│   └── sharif_lab_template.csv        # Sharif University lab template
├── results/                           # Generated evaluation artifacts
│   ├── metrics_summary.csv
│   ├── metrics_summary.md
│   ├── parity_plot_G_Gmax.png         # 4-panel parity for G/Gmax
│   ├── parity_plot_D.png              # 4-panel parity for Damping
│   ├── parity_plot_G_anchored.png     # 4-panel parity for Anchored G
│   └── sample_curves_comparison.png   # Curves with Conformal 95% CI bands
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Archive parsing, Gmax & G/Gmax extraction
│   ├── physics_baseline.py            # Hardin-Drnevich & Darendeli models
│   ├── surrogate_rc.py                # Normalized Monotonic ML & Conformal Predictor
│   └── evaluate.py                    # Solution 1 evaluation & publication plotting
├── tests/
│   ├── __init__.py
│   └── test_virtual_rc.py             # 16 unit tests
├── .gitignore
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
