# Downstream 1D Equivalent-Linear Seismic Site Response Validation

Evaluates whether `Virtual-RC` out-of-fold $(G/G_{\max}, D)$ predictions improve downstream geotechnical seismic site response predictions relative to **Exact Darendeli (2001)** when benchmarked against **Measured Laboratory RC Curves** (Ground Truth).

## Solver & Modeling Configuration

- **Wave Propagation Solver:** Self-contained 1D frequency-domain viscoelastic transfer function solver (Kramer 1996 / Strata) with complex modulus $G^* = G(1 + 2iD)$ and iterative effective strain $\gamma_{\mathrm{eff}} = 0.65 \gamma_{\max}$ (15 sublayers, 1.5% convergence tolerance).
- **Soil Column & Bedrock (Lab-$G_{\max}$-Conditioned):** Uniform $H = 30\text{ m}$ clay profile parameterized with each specimen's laboratory-measured $G_{\max}$ and $\rho$ (equivalent $V_s = \sqrt{G_{\max,\mathrm{lab}} / \rho}$; not field borehole $V_s$ measurements) overlying elastic bedrock ($V_{s,\mathrm{rock}} = 760\text{ m/s}$, $\rho_{\mathrm{rock}} = 2400\text{ kg/m}^3$, $D_{\mathrm{rock}} = 0.5\%$, outcrop motion).
- **Input Ground Motions:** 3 deterministic synthetic broadband rock accelerograms (Clough-Penzien / Kanai-Tajimi filtered Gaussian noise with Saragoni-Hart envelopes) scaled to $PGA_{\mathrm{rock}} \in \{0.10g, 0.25g, 0.40g\}$.
- **Response Spectra & Sensitivity Envelope:** 5%-damped Elastic $S_a(T)$ ($T \in [0.05\text{ s}, 3.0\text{ s}]$) via exact Nigam & Jennings (1969) integration; input curve uncertainty is propagated as a **4-Corner Deterministic Sensitivity Envelope (CQR Input Bounds; not a calibrated 95% joint output CI)** across disjoint Train/Cal/Test CQR curve bounds $(G/G_{\max,\mathrm{lo/hi}}, D_{\mathrm{lo/hi}})$.
- **Convergence & Strain-Domain Audit:** Across all 54 cases, **39/54** achieved full convergence across Ground Truth, Darendeli, VRC point, and all 4 corners (`All_Converged`); effective strain exceeded max measured laboratory strain in **10** GT cases (**22** cases across any model/corner; see `results/site_response_case_diagnostics.csv`).

## Surface PGA & Spectral Acceleration $S_a(T)$ Error Summary

| Intensity Level / Cohort | Cases | Non-Conv. | Darendeli PGA MAE [g] | Virtual-RC PGA MAE [g] | PGA MAE Red. [%] | Darendeli $S_a$ MAE [g] | Virtual-RC $S_a$ MAE [g] | $S_a$ MAE Red. [%] | 4-Corner $S_a$ Inclusion [%] | Mean Band Width [g] | Exceeds Lab $\gamma_{\max}$ (GT / Any) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PGA_rock = 0.10g | 18 | 2 | 0.0107 | 0.0067 | +37.59% | 0.0157 | 0.0104 | +33.39% | 94.33% | 0.0845 | 0 / 2 |
| PGA_rock = 0.25g | 18 | 7 | 0.0325 | 0.0321 | +1.29% | 0.0707 | 0.0481 | +31.87% | 94.33% | 0.2908 | 1 / 5 |
| PGA_rock = 0.40g | 18 | 6 | 0.0530 | 0.0341 | +35.71% | 0.1181 | 0.0755 | +36.10% | 93.44% | 0.4264 | 9 / 15 |
| Overall (All Intensities) | 54 | 15 | 0.0321 | 0.0243 | +24.30% | 0.0681 | 0.0447 | +34.43% | 94.04% | 0.2672 | 10 / 22 |
| Converged Only (All Models) | 39 | 0 | 0.0331 | 0.0226 | +31.81% | 0.0640 | 0.0347 | +45.74% | 94.00% | 0.2516 | 5 / 10 |
| Converged & In-Domain (<= Lab Max Strain) | 29 | 0 | 0.0263 | 0.0199 | +24.61% | 0.0466 | 0.0274 | +41.32% | 93.93% | 0.1574 | 0 / 0 |

## Per-Profile Breakdown (Out-of-Fold Test Specimens)

| Specimen | Fold | USCS | $PI$ [%] | Lab $G_{\max}$ [MPa] | Derived $V_s$ [m/s] | Lab $\gamma_{\max}$ [%] | Peak $\gamma_{\mathrm{eff}}$ [%] | Dar PGA MAE [g] | VRC PGA MAE [g] | PGA Red. [%] | Dar $S_a$ MAE [g] | VRC $S_a$ MAE [g] | $S_a$ Red. [%] | 4-Corner Incl. [%] |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SPEC_157 | 1 | CL | 19 | 91.5 | 214.8 | 0.549% | 1.041% | 0.0236 | 0.0194 | +17.6% | 0.0498 | 0.0395 | +20.5% | 94.7% |
| SPEC_046 | 5 | CL | 21 | 169.8 | 283.2 | 0.497% | 0.525% | 0.0498 | 0.0310 | +37.6% | 0.0907 | 0.0457 | +49.6% | 96.9% |
| SPEC_018 | 4 | CH | 33 | 98.3 | 219.8 | 0.522% | 0.558% | 0.0187 | 0.0137 | +26.7% | 0.0297 | 0.0184 | +38.0% | 95.1% |
| SPEC_145 | 2 | CH | 41 | 99.8 | 224.5 | 0.440% | 0.499% | 0.0384 | 0.0167 | +56.6% | 0.0879 | 0.0209 | +76.2% | 84.0% |
| SPEC_143 | 1 | CH | 46 | 113.6 | 238.6 | 0.578% | 0.481% | 0.0204 | 0.0125 | +38.6% | 0.0627 | 0.0296 | +52.7% | 96.2% |
| SPEC_043 | 3 | CH | 59 | 51.2 | 167.9 | 0.522% | 0.548% | 0.0417 | 0.0524 | -25.6% | 0.0882 | 0.1139 | -29.2% | 97.3% |

## Key Findings & Methodological Qualifications

- **Surface PGA Accuracy (Primary 54 Cases):** `Virtual-RC` reduces Surface PGA MAE from **0.0321g** (Exact Darendeli 2001) to **0.0243g** (**24.30% reduction**).
- **Elastic Response Spectrum $S_a(T)$ Accuracy:** Across $T \in [0.05\text{ s}, 3.0\text{ s}]$, `Virtual-RC` reduces Spectral Acceleration MAE from **0.0681g** to **0.0447g** (**34.43% reduction**).
- **Strictly Converged & In-Domain Cohort ($\gamma_{\mathrm{eff}} \le \gamma_{\mathrm{lab,max}}$, $N=29$):** PGA MAE reduction is **24.61%** and $S_a(T)$ MAE reduction is **41.32%**.
- **All-Converged Cohort ($N=39$):** PGA MAE reduction is **31.81%** and $S_a(T)$ MAE reduction is **45.74%**.
- **4-Corner Deterministic Sensitivity Envelope vs. Interior Nonlinearity:** The 4-corner envelope encloses Ground Truth $S_a(T)$ curves at **94.04%** mean period-wise rate (band width **0.2672g**). Note that this 4-corner propagation is a **deterministic sensitivity bracket** of disjoint CQR input bounds, not a formal 95% joint output prediction interval. Sampling intermediate interior $(G/G_{\max}, D)$ curves confirms non-monotonic resonance-period shifting inside the box (`mean interior Sa inclusion = 91.18%`, max interior overshoot above the 4-corner upper envelope = **1.1407g**; see `results/site_response_interior_validation.csv`).
