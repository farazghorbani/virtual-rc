# Leave-One-Site-Out (LOSO) vs. Specimen-Grouped Cross-Validation

Metadata extracted from `data/external/Italian_Clays_Archive.xlsx` (`Site` column) identifies **55 unique geological sites** across the 164 specimens (zero missing site labels). Holding out entire geological deposits tests spatial/geological generalization beyond same-site borehole specimens.

| Model | CV Protocol | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Simplified Baseline | GroupKFold (5 Folds, Specimen_ID) | 0.9365 | 0.0419 | 0.9130 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0253 |
| Ishibashi & Zhang (1993) | GroupKFold (5 Folds, Specimen_ID) | 0.7116 | 0.0820 | 0.7614 | 0.3642 | 2.5089 | 0.0662 | 0.8701 | 9.2800 |
| Zhang et al. (2005) - Quaternary | GroupKFold (5 Folds, Specimen_ID) | 0.9098 | 0.0470 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.9600 | 5.0682 |
| Zhang et al. (2005) - Tertiary | GroupKFold (5 Folds, Specimen_ID) | 0.8744 | 0.0584 | 0.8051 | 0.6383 | 1.6530 | 0.3098 | 0.9848 | 4.6390 |
| Exact Darendeli (2001) | GroupKFold (5 Folds, Specimen_ID) | 0.9365 | 0.0419 | 0.9130 | 0.7688 | 1.3990 | 0.3105 | 0.9805 | 4.0253 |
| CatBoost (Monotonic) | GroupKFold (5 Folds, Specimen_ID) | 0.9733 | 0.0215 | 0.9483 | 0.8796 | 0.8627 | 0.6128 | 0.9934 | 2.0266 |
| LightGBM (Monotonic) | GroupKFold (5 Folds, Specimen_ID) | 0.9713 | 0.0230 | 0.9462 | 0.8714 | 0.8940 | 0.5900 | 0.9924 | 2.2336 |
| ExtraTrees (Isotonic) | GroupKFold (5 Folds, Specimen_ID) | 0.9730 | 0.0216 | 0.9514 | 0.8759 | 0.8703 | 0.6139 | 0.9934 | 2.0181 |
| Physics-Constrained Ensemble | GroupKFold (5 Folds, Specimen_ID) | 0.9736 | 0.0214 | 0.9511 | 0.8805 | 0.8543 | 0.6143 | 0.9934 | 2.0257 |
| Simplified Baseline | LOSO (55 Sites) | 0.9365 | 0.0419 | 0.9130 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0253 |
| Ishibashi & Zhang (1993) | LOSO (55 Sites) | 0.7116 | 0.0820 | 0.7614 | 0.3642 | 2.5089 | 0.0662 | 0.8701 | 9.2800 |
| Zhang et al. (2005) - Quaternary | LOSO (55 Sites) | 0.9098 | 0.0470 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.9600 | 5.0682 |
| Zhang et al. (2005) - Tertiary | LOSO (55 Sites) | 0.8744 | 0.0584 | 0.8051 | 0.6383 | 1.6530 | 0.3098 | 0.9848 | 4.6390 |
| Exact Darendeli (2001) | LOSO (55 Sites) | 0.9365 | 0.0419 | 0.9130 | 0.7688 | 1.3990 | 0.3105 | 0.9805 | 4.0253 |
| CatBoost (Monotonic) | LOSO (55 Sites) | 0.9722 | 0.0224 | 0.9469 | 0.8569 | 0.9400 | 0.5821 | 0.9922 | 2.1781 |
| LightGBM (Monotonic) | LOSO (55 Sites) | 0.9686 | 0.0240 | 0.9403 | 0.8344 | 1.0233 | 0.5514 | 0.9914 | 2.3418 |
| ExtraTrees (Isotonic) | LOSO (55 Sites) | 0.9697 | 0.0234 | 0.9462 | 0.8517 | 0.9458 | 0.5806 | 0.9922 | 2.2241 |
| Physics-Constrained Ensemble | LOSO (55 Sites) | 0.9714 | 0.0227 | 0.9480 | 0.8540 | 0.9454 | 0.5713 | 0.9922 | 2.1909 |

