# Downstream 1D Equivalent-Linear Seismic Site Response Validation

Evaluates whether `Virtual-RC` out-of-fold $(G/G_{\max}, D)$ predictions improve downstream geotechnical seismic site response predictions relative to **Exact Darendeli (2001)** when benchmarked against **Measured Laboratory RC Curves** (Ground Truth).

## Solver & Modeling Configuration

- **Wave Propagation Solver:** Self-contained 1D frequency-domain viscoelastic transfer function solver (Kramer 1996 / Strata) with complex modulus $G^* = G(1 + 2iD)$ and iterative effective strain $\gamma_{\mathrm{eff}} = 0.65 \gamma_{\max}$ (15 sublayers, 1.5% convergence tolerance).
- **Soil Column & Bedrock:** Uniform $H = 30\text{ m}$ clay profile using each specimen's measured $G_{\max}$ and $\rho$ overlying elastic bedrock ($V_{s,\mathrm{rock}} = 760\text{ m/s}$, $\rho_{\mathrm{rock}} = 2400\text{ kg/m}^3$, $D_{\mathrm{rock}} = 0.5\%$, outcrop motion).
- **Input Ground Motions:** 3 deterministic synthetic broadband rock accelerograms (Clough-Penzien / Kanai-Tajimi filtered Gaussian noise with Saragoni-Hart envelopes) scaled to $PGA_{\mathrm{rock}} \in \{0.10g, 0.25g, 0.40g\}$.
- **Response Spectra & CQR Uncertainty:** 5%-damped Elastic $S_a(T)$ ($T \in [0.05\text{ s}, 3.0\text{ s}]$) via exact Nigam & Jennings (1969) integration; 95% CQR uncertainty propagated via the **4-Corner Deterministic Envelope** $(G/G_{\max,\mathrm{lo/hi}}, D_{\mathrm{lo/hi}})$.

## Surface PGA & Spectral Acceleration $S_a(T)$ Error Summary

| Intensity Level | Cases | Darendeli PGA MAE [g] | Virtual-RC PGA MAE [g] | PGA MAE Reduction [%] | Darendeli $S_a$ MAE [g] | Virtual-RC $S_a$ MAE [g] | $S_a$ MAE Reduction [%] | CQR 95% $S_a$ Coverage [%] | Mean CQR Band Width [g] | Exceeds Lab $\gamma_{\max}$ Cases |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PGA_rock = 0.10g | 18 | 0.0107 | 0.0067 | +37.59% | 0.0157 | 0.0104 | +33.39% | 94.33% | 0.0840 | 0 |
| PGA_rock = 0.25g | 18 | 0.0325 | 0.0321 | +1.29% | 0.0707 | 0.0481 | +31.87% | 95.11% | 0.3421 | 1 |
| PGA_rock = 0.40g | 18 | 0.0530 | 0.0341 | +35.71% | 0.1181 | 0.0755 | +36.10% | 95.67% | 0.5306 | 9 |
| Overall (All Intensities) | 54 | 0.0321 | 0.0243 | +24.30% | 0.0681 | 0.0447 | +34.43% | 95.04% | 0.3189 | 10 |

## Per-Profile Breakdown (5-Fold GroupKFold Out-of-Fold Test Specimens)

| Specimen | Fold | USCS | $PI$ [%] | $G_{\max}$ [MPa] | $V_s$ [m/s] | Lab $\gamma_{\max}$ [%] | Peak $\gamma_{\mathrm{eff}}$ [%] | Dar PGA MAE [g] | VRC PGA MAE [g] | PGA Red. [%] | Dar $S_a$ MAE [g] | VRC $S_a$ MAE [g] | $S_a$ Red. [%] | CQR Cov. [%] |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SPEC_157 | 1 | CL | 19 | 91.5 | 214.8 | 0.549% | 1.041% | 0.0236 | 0.0194 | +17.6% | 0.0498 | 0.0395 | +20.5% | 96.0% |
| SPEC_046 | 5 | CL | 21 | 169.8 | 283.2 | 0.497% | 0.525% | 0.0498 | 0.0310 | +37.6% | 0.0907 | 0.0457 | +49.6% | 96.9% |
| SPEC_018 | 4 | CH | 33 | 98.3 | 219.8 | 0.522% | 0.558% | 0.0187 | 0.0137 | +26.7% | 0.0297 | 0.0184 | +38.0% | 97.1% |
| SPEC_145 | 2 | CH | 41 | 99.8 | 224.5 | 0.440% | 0.499% | 0.0384 | 0.0167 | +56.6% | 0.0879 | 0.0209 | +76.2% | 94.0% |
| SPEC_143 | 1 | CH | 46 | 113.6 | 238.6 | 0.578% | 0.481% | 0.0204 | 0.0125 | +38.6% | 0.0627 | 0.0296 | +52.7% | 95.1% |
| SPEC_043 | 3 | CH | 59 | 51.2 | 167.9 | 0.522% | 0.548% | 0.0417 | 0.0524 | -25.6% | 0.0882 | 0.1139 | -29.2% | 91.1% |

## Key Findings

- **Surface PGA Accuracy:** Across all 54 site response simulations, `Virtual-RC` reduces Surface PGA MAE from **0.0321g** (Exact Darendeli 2001) to **0.0243g** (**24.30% reduction**).
- **Elastic Response Spectrum $S_a(T)$ Accuracy:** Across $T \in [0.05\text{ s}, 3.0\text{ s}]$, `Virtual-RC` reduces Spectral Acceleration MAE from **0.0681g** to **0.0447g** (**34.43% reduction**).
- **Downstream 95% CQR Uncertainty Propagation:** Propagating the heteroscedastic 95% CQR bounds via the 4-corner envelope achieves **95.04% empirical spectral coverage** of the Ground Truth $S_a(T)$ curves with mean uncertainty band width **0.3189g**.
