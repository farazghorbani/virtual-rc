# Virtual-RC: Physics-Guided Surrogate Modeling for Soil Dynamic Properties

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **Physics-Guided Surrogate Modeling for Soil Dynamic Properties ($G_{\max}$, $G/G_{\max}$, and Damping Ratio $D$) without Resonant Column Testing.**

---

## 📌 Overview

Resonant Column (RC) and Torsional Shear (TS) testing represent the gold standard in geotechnical earthquake engineering for measuring shear modulus degradation curves $G(\gamma)$ and damping ratio response curves $D(\gamma)$ across strain levels from small-strain elasticity ($\gamma \approx 10^{-4}\%$) to large non-linear plasticity ($\gamma > 0.1\%$). However, laboratory RC testing is labor-intensive, time-consuming, and cost-prohibitive.

**`Virtual-RC`** integrates geotechnical baseline physics (Hardin-Drnevich and Darendeli) with physics-constrained machine learning:
1. **Richer Physical Index Properties**: Natural Water Content ($w$), Liquid Limit ($w_L$), and Overconsolidation Ratio ($\mathrm{OCR}$).
2. **Dimensionless Physics Interaction Features**: Normalized strain $\gamma / \gamma_r$, $\log_{10}(\gamma)$, $\log_{10}(\sigma'_3 / p_a)$, void ratio function $F(e) = e^{-1.3}$, Hardin void ratio function $F(e) = \frac{(2.973-e)^2}{1+e}$, Liquidity Index ($\mathrm{LI}$), and dual analytical baselines (Hardin-Drnevich & Darendeli).
3. **Log-Ratio Physics-Guided Target Transformation**:
   - Modulus log-residual: $\Delta \log_{10} G = \log_{10}(G_{\text{meas}}) - \log_{10}(G_{\text{Darendeli}})$ (stabilizes variance across small and large strains; guarantees $\hat{G} > 0$).
   - Damping residual: $\Delta D = D_{\text{meas}} - D_{\text{Darendeli}}$.
4. **Monotonic Physics Constraints**:
   - Strict degradation constraint: $\frac{\partial G}{\partial \gamma} \le 0$
   - Strict damping growth constraint: $\frac{\partial D}{\partial \gamma} \ge 0$
   - Enforced via tree split monotonic constraints in **CatBoost** and **LightGBM**, and monotonic curve projection in **ExtraTrees**.
5. **Physics-Constrained Ensemble + Conformal 95% Uncertainty**:
   - Blends CatBoost, LightGBM, and ExtraTrees under monotonic curve constraints.
   - Out-of-fold Split/CV Conformal Prediction providing **mathematically guaranteed 95% coverage** intervals tightly tracking dynamic curves.
6. **Strict GroupKFold Validation**: Grouped strictly by `Specimen_ID` to guarantee zero data leakage across train and test folds.

---

## 🔬 Physics Foundations & Equations

### 1. Small-Strain Shear Modulus ($G_{\max}$)
Hardin (1978) formulation for cohesive soils:
$$G_{\max} = A \cdot F(e) \cdot \mathrm{OCR}^k \cdot p_a \cdot \left(\frac{\sigma'_0}{p_a}\right)^n$$
where:
$$F(e) = \frac{(2.973 - e)^2}{1 + e}$$
with atmospheric pressure $p_a = 100\text{ kPa}$, and $n \approx 0.5$.

### 2. Modulus Degradation & Damping (Darendeli, 2001)
Reference shear strain $\gamma_r$:
$$\gamma_r = (\phi_1 + \phi_2 \cdot \mathrm{PI} \cdot \mathrm{OCR}^{\phi_3}) \cdot \left(\frac{\sigma'_0}{p_a}\right)^{\phi_4}$$
Normalized modulus reduction curve:
$$\frac{G}{G_{\max}}(\gamma) = \frac{1}{1 + \left(\frac{\gamma}{\gamma_r}\right)^a}$$
Small-strain damping $D_{\min}$:
$$D_{\min} = (\phi_6 + \phi_7 \cdot \mathrm{PI} \cdot \mathrm{OCR}^{\phi_8}) \cdot \left(\frac{\sigma'_0}{p_a}\right)^{\phi_9} \cdot (1 + \phi_{10} \ln(N))$$
Damping curve:
$$D(\gamma) = D_{\min} + b \cdot D_{\text{Masing}}(\gamma) \cdot \left(\frac{G}{G_{\max}}\right)^{0.1}$$

### 3. Log-Ratio Target Reconstruction
$$\log_{10}(\hat{G}) = \log_{10}(G_{\text{Darendeli}}) + \Delta \log_{10}\hat{G} \implies \hat{G} = 10^{\log_{10}(\hat{G})}$$
$$\hat{D} = \max(D_{\text{Darendeli}} + \Delta \hat{D}, 0.0)$$

---

## 🗂️ Standardized Tabular Schema

Both the cleaned Italian Clays dataset and user lab templates adhere to the following 12-column schema:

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
| `Shear_Strain_pct` | Float | % | Cyclic shear strain amplitude $\gamma$ |
| `Shear_Modulus_MPa` | Float | MPa | Dynamic shear modulus $G$ |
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
Or train from scratch on custom laboratory data (e.g. Sharif University lab template):
```bash
python -m src.evaluate --custom-data data/sharif_lab_template.csv --n-splits 4
```

---

## 📊 Benchmark Results

Evaluated on **164 unique specimens** across **2,863 measurement points** under strict **5-Fold GroupKFold** (unseen specimens):

| Model | $G$ $R^2$ | $G$ MAE [MPa] | $D$ $R^2$ | $D$ MAE [%] | Monotonicity Preserved | 95% Coverage |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Physics Baseline (Darendeli)** | 0.7481 | 18.4342 | 0.7657 | 1.4067 | Yes | - |
| **CatBoost (Monotonic Log-Res)** | 0.7938 | 14.8716 | 0.8752 | 0.8716 | **Strictly Yes** | - |
| **LightGBM (Monotonic Log-Res)** | 0.7404 | 16.2170 | 0.8668 | 0.8929 | **Strictly Yes** | - |
| **ExtraTrees (Isotonic Log-Res)** | **0.7943** | **14.7472** | 0.8721 | 0.8723 | **Strictly Yes** | - |
| **Gaussian Process Regressor (GPR)** | 0.6268 | 19.8804 | 0.8340 | 1.0109 | High | 95% CI |
| **Physics-Constrained Ensemble** | **0.7914** | **14.7591** | **0.8758** | **0.8600** | **Strictly Yes** | **95.04%** |

All generated parity and degradation comparison plots with Conformal Prediction 95% uncertainty bands are saved in `results/`.

---

## 📁 Repository Structure

```
virtual-rc/
├── data/
│   ├── external/                      # Ignored by git
│   │   ├── Italian_Clays_Archive.xlsx # 48 MB raw archive
│   │   └── italian_clays_cleaned.csv  # 2,863 cleaned points (12 columns)
│   └── sharif_lab_template.csv        # Sharif University lab template
├── results/                           # Generated evaluation artifacts
│   ├── metrics_summary.csv
│   ├── metrics_summary.md
│   ├── parity_plot_G.png              # 4-panel parity comparison
│   ├── parity_plot_D.png              # 4-panel parity comparison
│   └── sample_curves_comparison.png   # Curves with Conformal 95% CI bands
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Archive parsing and feature extraction
│   ├── physics_baseline.py            # Hardin-Drnevich & Darendeli models
│   ├── surrogate_rc.py                # Monotonic ML, Ensemble & Conformal Predictor
│   └── evaluate.py                    # GroupKFold evaluation & plotting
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
3. Fioravante, V., et al. *Italian Clays Archive: Dynamic characterization of natural clays by resonant column testing*.
4. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
