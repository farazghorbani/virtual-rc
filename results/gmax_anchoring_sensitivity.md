# Lab-$G_{\max}$ Anchoring Conditioning & Sensitivity to Field $V_s$ Estimation Error

> **Methodological Clarification:** All zero-perturbation `G_Anchored` metrics are conditioned on the exact **laboratory-measured $G_{\max}$** of each RC test specimen (not independent field $V_s$ / borehole in-situ density measurements). Because $G_{\max} = \rho V_s^2$, a field $V_s$ error $\Delta V_s / V_s$ propagates approximately as $\Delta G_{\max} / G_{\max} \approx 2\,\Delta V_s / V_s$.

| Model | Anchoring Condition | $\sigma(G_{\max})$ [%] | Equiv. $\sigma(V_s)$ [%] | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] | $G_{\mathrm{anc}}$ RMSE [MPa] | $G_{\mathrm{anc}}$ $a_{20}$ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exact Darendeli (2001) | Exact Lab Gmax (Conditioned Baseline) | 0.0% | 0.0% | 0.9805 | 4.03 | 7.46 | 0.9130 |
| Exact Darendeli (2001) | Lab Gmax + 5% Uncertainty (~2.5% Vs) | 5.0% | 2.5% | 0.9725 | 5.65 | 8.85 | 0.9016 |
| Exact Darendeli (2001) | Lab Gmax + 10% Uncertainty (~5.0% Vs) | 10.0% | 5.0% | 0.9464 | 8.33 | 12.35 | 0.8334 |
| Exact Darendeli (2001) | Lab Gmax + 20% Uncertainty (~10.0% Vs) | 20.0% | 10.0% | 0.8499 | 14.23 | 20.63 | 0.6312 |
| Exact Darendeli (2001) | Lab Gmax + 30% Uncertainty (~15.0% Vs) | 30.0% | 15.0% | 0.6711 | 20.90 | 30.46 | 0.4693 |
| Physics-Constrained Ensemble | Exact Lab Gmax (Conditioned Baseline) | 0.0% | 0.0% | 0.9934 | 2.03 | 4.34 | 0.9511 |
| Physics-Constrained Ensemble | Lab Gmax + 5% Uncertainty (~2.5% Vs) | 5.0% | 2.5% | 0.9853 | 4.36 | 6.46 | 0.9453 |
| Physics-Constrained Ensemble | Lab Gmax + 10% Uncertainty (~5.0% Vs) | 10.0% | 5.0% | 0.9588 | 7.39 | 10.82 | 0.8862 |
| Physics-Constrained Ensemble | Lab Gmax + 20% Uncertainty (~10.0% Vs) | 20.0% | 10.0% | 0.8612 | 13.58 | 19.82 | 0.6615 |
| Physics-Constrained Ensemble | Lab Gmax + 30% Uncertainty (~15.0% Vs) | 30.0% | 15.0% | 0.6819 | 20.49 | 29.96 | 0.4791 |

