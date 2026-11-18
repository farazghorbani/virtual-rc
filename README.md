# Virtual-RC: Physics-Guided Surrogate Modeling for Soil Dynamic Properties

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **Physics-Guided Surrogate Modeling for Soil Dynamic Properties ($G_{\max}$, $G/G_{\max}$, and Damping Ratio $D$) without Resonant Column Testing.**

---

## 📌 Overview

Resonant Column (RC) and Torsional Shear (TS) testing represent the gold standard in geotechnical earthquake engineering for measuring shear modulus degradation curves $G(\gamma)$ and damping ratio response curves $D(\gamma)$ across strain levels from small-strain elasticity ($\gamma \approx 10^{-4}\%$) to large non-linear plasticity ($\gamma > 0.1\%$). However, laboratory RC testing is:
1. **Labor- and Time-Intensive**: Requiring weeks for specimen preparation, saturation, consolidation, and staged dynamic excitation.
2. **Cost-Prohibitive**: Specialized equipment and expert operation limit accessibility for routine site response analyses.
3. **Prone to Disturbance**: High-quality undisturbed field samples are difficult and expensive to retrieve.

**`Virtual-RC`** solves this challenge by combining fundamental soil mechanics equations (Hardin-Drnevich and Darendeli) with physics-constrained machine learning (CatBoost with monotonic tree-splits, ExtraTrees with isotonic curve projection, and Gaussian Process Regression for 95% confidence intervals). 

Under strict **`GroupKFold` cross-validation grouped by `Specimen_ID`**, `Virtual-RC` evaluates generalization to completely unseen specimens without data leakage.

---

## 🔬 Physics Foundations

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

### 3. Physical Monotonicity Constraints
Soil dynamic behavior requires:
$$\frac{\partial G}{\partial \gamma} \le 0 \quad (\text{Degradation of stiffness with cyclic strain})$$
$$\frac{\partial D}{\partial \gamma} \ge 0 \quad (\text{Increase in hysteretic energy dissipation})$$

- In **CatBoost**: Enforced via tree split monotonic constraints on strain ($\partial G/\partial \log\gamma < 0$, $\partial D/\partial \log\gamma > 0$).
- In **ExtraTrees**: Enforced via monotonic curve projection (cumulative minimum for $G$, cumulative maximum for $D$).
- In **Gaussian Process Regression**: Delivers posterior predictive distributions with 95% confidence intervals ($\pm 1.96 \sigma$).

---

## 🗂️ Standardized Tabular Schema

Both the cleaned Italian Clays dataset and user lab templates adhere to the following 9-column schema:

| Column | Type | Unit | Description |
|:---|:---:|:---:|:---|
| `Specimen_ID` | String | - | Unique identifier for each soil specimen/test stage |
| `Soil_Type` | String | - | USCS soil classification (e.g. `CH`, `CL`) |
| `Density_Mg_m3` | Float | $\text{Mg/m}^3$ | Bulk soil density |
| `Void_Ratio` | Float | - | Initial void ratio $e_0$ |
| `PI_pct` | Float | % | Plasticity Index |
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

| Model | $G$ $R^2$ | $G$ MAE [MPa] | $D$ $R^2$ | $D$ MAE [%] | Monotonicity Preserved |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Physics Baseline (Darendeli)** | 0.7486 | 18.3091 | 0.7635 | 1.4025 | Yes |
| **CatBoost (Monotonic Physics-Guided)** | 0.8249 | 14.5883 | 0.8626 | 0.9124 | **Strictly Yes** |
| **ExtraTrees (Isotonic Physics-Guided)** | **0.8332** | **13.9743** | **0.8668** | **0.9030** | **Strictly Yes** |
| **Gaussian Process Regressor (95% CI)** | 0.7544 | 18.4332 | 0.8114 | 1.1285 | High Confidence |

All generated parity and degradation comparison plots are saved in `results/`.

---

## 📁 Repository Structure

```
virtual-rc/
├── data/
│   ├── external/                      # Ignored by git
│   │   ├── Italian_Clays_Archive.xlsx # 48 MB raw archive
│   │   └── italian_clays_cleaned.csv  # 2,863 cleaned points
│   └── sharif_lab_template.csv        # Sharif University lab template
├── results/                           # Generated evaluation artifacts
│   ├── metrics_summary.csv
│   ├── metrics_summary.md
│   ├── parity_plot_G.png
│   ├── parity_plot_D.png
│   └── sample_curves_comparison.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Archive parsing and cleaning
│   ├── physics_baseline.py            # Hardin-Drnevich & Darendeli models
│   ├── surrogate_rc.py                # Physics-Guided ML models & monotonicity
│   └── evaluate.py                    # GroupKFold evaluation & plotting
├── tests/
│   ├── __init__.py
│   └── test_virtual_rc.py             # 14 unit tests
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
