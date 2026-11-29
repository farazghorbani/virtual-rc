# Virtual-RC Solution 1: Normalized Dynamic Modeling Summary

- **Evaluated Dataset**: `data/external/italian_clays_cleaned.csv`
- **Total Measurement Points**: 2863
- **Specimens Count**: 164
- **GroupKFold Splits**: 5 (Point evaluation grouped by `Specimen_ID`; UQ Train/Cal/Test strictly isolated by geological `Site`)
- **Median Disjoint Fixed Conformal 95% Quantiles**: $\Delta(G/G_{\max}) = 0.1081$, $\Delta D = 2.54\%$
- **Median Disjoint CQR (Scaled) 95% Calibration Factors**: $q_{G/G_{\max}} = 0.3381$, $q_D = 0.4612$
- **Lab-$G_{\max}$ Anchoring Note**: `G_Anchored` metrics condition on laboratory-measured $G_{\max}$ (no independent field $V_s$ / density measurements were evaluated); see `results/gmax_anchoring_sensitivity.md` for propagation of hypothetical $V_s$ / $G_{\max}$ anchoring error.

### Specimen-Grouped 5-Fold Cross-Validation Performance

| Model | G_Gmax_R2 | G_Gmax_MAE | G_Gmax_a20 | D_R2 | D_MAE_pct | D_a20 | G_Anchored_R2 | G_Anchored_MAE_MPa | G_Anchored_a20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Simplified Baseline | 0.9365 | 0.0419 | 0.913 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0253 | 0.913 |
| Ishibashi & Zhang (1993) | 0.7116 | 0.082 | 0.7614 | 0.3642 | 2.5089 | 0.0662 | 0.8701 | 9.28 | 0.7614 |
| Zhang et al. (2005) - Quaternary | 0.9098 | 0.047 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.96 | 5.0682 | 0.8596 |
| Zhang et al. (2005) - Tertiary | 0.8744 | 0.0584 | 0.8051 | 0.6383 | 1.653 | 0.3098 | 0.9848 | 4.639 | 0.8051 |
| Exact Darendeli (2001) | 0.9365 | 0.0419 | 0.913 | 0.7688 | 1.399 | 0.3105 | 0.9805 | 4.0253 | 0.913 |
| CatBoost (Monotonic) | 0.9733 | 0.0215 | 0.9483 | 0.8796 | 0.8627 | 0.6128 | 0.9934 | 2.0266 | 0.9483 |
| LightGBM (Monotonic) | 0.9713 | 0.023 | 0.9462 | 0.8714 | 0.894 | 0.59 | 0.9924 | 2.2336 | 0.9462 |
| ExtraTrees (Isotonic) | 0.973 | 0.0216 | 0.9514 | 0.8759 | 0.8703 | 0.6139 | 0.9934 | 2.0181 | 0.9514 |
| Gaussian Process Regressor (GPR) | 0.9633 | 0.0259 | 0.9403 | 0.8348 | 1.0294 | 0.5368 | 0.9919 | 2.4206 | 0.9403 |
| MONO-PINN (PyTorch) | 0.9386 | 0.0358 | 0.9043 | 0.814 | 1.079 | 0.4852 | 0.9769 | 3.763 | 0.9043 |
| Physics-Constrained Ensemble | 0.9736 | 0.0214 | 0.9511 | 0.8805 | 0.8543 | 0.6143 | 0.9934 | 2.0257 | 0.9511 |

### Uncertainty Quantification (Strict Disjoint Train/Cal/Test Splits)

See `results/uq_comparison.md` and `results/uq_split_roles.csv`. Legacy pooled-OOF calibration results are quarantined separately in `results/uq_pooled_oof_diagnostic.csv` as **Diagnostic Only (Non-Disjoint)**.

### Leave-One-Site-Out (LOSO) Geological Site Generalization

See `results/loso_vs_groupkfold_comparison.md` for full side-by-side results.

| Model | CV_Protocol | G_Gmax_R2 | G_Gmax_MAE | G_Gmax_a20 | D_R2 | D_MAE_pct | D_a20 | G_Anchored_R2 | G_Anchored_MAE_MPa | G_Anchored_a20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Simplified Baseline | LOSO (55 Sites) | 0.9365 | 0.0419 | 0.913 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0253 | 0.913 |
| Ishibashi & Zhang (1993) | LOSO (55 Sites) | 0.7116 | 0.082 | 0.7614 | 0.3642 | 2.5089 | 0.0662 | 0.8701 | 9.28 | 0.7614 |
| Zhang et al. (2005) - Quaternary | LOSO (55 Sites) | 0.9098 | 0.047 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.96 | 5.0682 | 0.8596 |
| Zhang et al. (2005) - Tertiary | LOSO (55 Sites) | 0.8744 | 0.0584 | 0.8051 | 0.6383 | 1.653 | 0.3098 | 0.9848 | 4.639 | 0.8051 |
| Exact Darendeli (2001) | LOSO (55 Sites) | 0.9365 | 0.0419 | 0.913 | 0.7688 | 1.399 | 0.3105 | 0.9805 | 4.0253 | 0.913 |
| CatBoost (Monotonic) | LOSO (55 Sites) | 0.9722 | 0.0224 | 0.9469 | 0.8569 | 0.94 | 0.5821 | 0.9922 | 2.1781 | 0.9469 |
| LightGBM (Monotonic) | LOSO (55 Sites) | 0.9686 | 0.024 | 0.9403 | 0.8344 | 1.0233 | 0.5514 | 0.9914 | 2.3418 | 0.9403 |
| ExtraTrees (Isotonic) | LOSO (55 Sites) | 0.9697 | 0.0234 | 0.9462 | 0.8517 | 0.9458 | 0.5806 | 0.9922 | 2.2241 | 0.9462 |
| Physics-Constrained Ensemble | LOSO (55 Sites) | 0.9714 | 0.0227 | 0.948 | 0.854 | 0.9454 | 0.5713 | 0.9922 | 2.1909 | 0.948 |

### Lab-$G_{\max}$ Anchoring Conditioning Sensitivity Summary

| Anchoring Condition | $\sigma(G_{\max})$ [%] | Equiv. $\sigma(V_s)$ [%] | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] |
| --- | :---: | :---: | :---: | :---: |
| Exact Lab Gmax (Conditioned Baseline) | 0.0% | 0.0% | 0.9934 | 2.03 |
| Lab Gmax + 5% Uncertainty (~2.5% Vs) | 5.0% | 2.5% | 0.9853 | 4.36 |
| Lab Gmax + 10% Uncertainty (~5.0% Vs) | 10.0% | 5.0% | 0.9588 | 7.39 |
| Lab Gmax + 20% Uncertainty (~10.0% Vs) | 20.0% | 10.0% | 0.8612 | 13.58 |
| Lab Gmax + 30% Uncertainty (~15.0% Vs) | 30.0% | 15.0% | 0.6819 | 20.49 |

