# Out-of-Fold Coupled $G \to D$ Chain Experiment

Evaluates whether passing out-of-fold predicted $\widehat{G/G_{\max}}$ into the damping residual model improves $D$ MAE on `D_is_measured == True`.

| Architecture | Coupling | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | Small $D$ MAE | Medium $D$ MAE | Large $D$ MAE |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| CatBoost (Monotonic) | Uncoupled (Baseline) | 0.8796 | 0.8627 | 0.6128 | 0.5946 | 0.5851 | 1.2443 |
| CatBoost (Monotonic) | Coupled G -> D (OOF) | 0.8779 | 0.8696 | 0.6008 | 0.6043 | 0.5916 | 1.2499 |
| Physics-Constrained Ensemble | Uncoupled (Baseline) | 0.8805 | 0.8543 | 0.6143 | 0.5852 | 0.5808 | 1.2329 |
| Physics-Constrained Ensemble | Coupled G -> D (OOF) | 0.8786 | 0.8624 | 0.6120 | 0.5854 | 0.5887 | 1.2454 |

**Conclusion:** Passing OOF-predicted $\widehat{G/G_{\max}}$ slightly degrades $D$ MAE (+0.007–0.008%) because the analytical Masing-coupled priors (`G_Gmax_darendeli`, `D_darendeli`) are already included noise-free in `FeatureEngineer`, whereas estimated $\widehat{G/G_{\max}}$ introduces upstream prediction variance.
