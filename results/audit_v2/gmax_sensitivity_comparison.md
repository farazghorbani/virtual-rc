# Step 1.2: $G_{\max}$ Definition Sensitivity (`first3_max` vs. `first_valid_reading`)

## GroupKFold (5 Folds, Specimen_ID)

| $G_{\max}$ Definition | Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `first3_max` | Simplified Baseline | 0.9365 | 0.0419 | 0.9130 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0253 |
| `first3_max` | Ishibashi & Zhang (1993) | 0.7116 | 0.0820 | 0.7614 | 0.3642 | 2.5089 | 0.0662 | 0.8701 | 9.2800 |
| `first3_max` | Zhang et al. (2005) - Quaternary | 0.9098 | 0.0470 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.9600 | 5.0682 |
| `first3_max` | Zhang et al. (2005) - Tertiary | 0.8744 | 0.0584 | 0.8051 | 0.6383 | 1.6530 | 0.3098 | 0.9848 | 4.6390 |
| `first3_max` | Exact Darendeli (2001) | 0.9365 | 0.0419 | 0.9130 | 0.7688 | 1.3990 | 0.3105 | 0.9805 | 4.0253 |
| `first3_max` | Direct Black-Box CatBoost (11 Raw) | 0.9726 | 0.0259 | 0.9525 | 0.8700 | 0.9028 | 0.5784 | 0.9935 | 2.4236 |
| `first3_max` | Direct + Phys CatBoost (17 Feat) | 0.9723 | 0.0263 | 0.9514 | 0.8729 | 0.8764 | 0.6087 | 0.9931 | 2.4694 |
| `first3_max` | Direct + Phys Ensemble (17 Feat) | 0.9745 | 0.0227 | 0.9567 | 0.8769 | 0.8634 | 0.6113 | 0.9933 | 2.1576 |
| `first3_max` | Virtual-RC CatBoost (Residual + Phys) | 0.9733 | 0.0215 | 0.9483 | 0.8796 | 0.8627 | 0.6128 | 0.9934 | 2.0266 |
| `first3_max` | Virtual-RC LightGBM (Residual + Phys) | 0.9713 | 0.0230 | 0.9462 | 0.8714 | 0.8940 | 0.5900 | 0.9924 | 2.2336 |
| `first3_max` | Virtual-RC ExtraTrees (Residual + Phys) | 0.9730 | 0.0216 | 0.9525 | 0.8759 | 0.8703 | 0.6139 | 0.9934 | 2.0109 |
| `first3_max` | Virtual-RC Physics Ensemble (Residual + Phys) | 0.9736 | 0.0214 | 0.9504 | 0.8805 | 0.8543 | 0.6143 | 0.9934 | 2.0230 |
| `first_valid_reading` | Simplified Baseline | 0.9364 | 0.0421 | 0.9134 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0436 |
| `first_valid_reading` | Ishibashi & Zhang (1993) | 0.7125 | 0.0817 | 0.7611 | 0.3642 | 2.5089 | 0.0662 | 0.8705 | 9.2526 |
| `first_valid_reading` | Zhang et al. (2005) - Quaternary | 0.9100 | 0.0471 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.9602 | 5.0785 |
| `first_valid_reading` | Zhang et al. (2005) - Tertiary | 0.8740 | 0.0586 | 0.8051 | 0.6383 | 1.6530 | 0.3098 | 0.9847 | 4.6639 |
| `first_valid_reading` | Exact Darendeli (2001) | 0.9364 | 0.0421 | 0.9134 | 0.7688 | 1.3990 | 0.3105 | 0.9805 | 4.0436 |
| `first_valid_reading` | Direct Black-Box CatBoost (11 Raw) | 0.9722 | 0.0259 | 0.9518 | 0.8700 | 0.9028 | 0.5784 | 0.9935 | 2.4249 |
| `first_valid_reading` | Direct + Phys CatBoost (17 Feat) | 0.9721 | 0.0262 | 0.9542 | 0.8729 | 0.8764 | 0.6087 | 0.9930 | 2.4708 |
| `first_valid_reading` | Direct + Phys Ensemble (17 Feat) | 0.9744 | 0.0226 | 0.9574 | 0.8769 | 0.8634 | 0.6113 | 0.9933 | 2.1608 |
| `first_valid_reading` | Virtual-RC CatBoost (Residual + Phys) | 0.9746 | 0.0209 | 0.9508 | 0.8796 | 0.8627 | 0.6128 | 0.9931 | 2.0130 |
| `first_valid_reading` | Virtual-RC LightGBM (Residual + Phys) | 0.9720 | 0.0226 | 0.9448 | 0.8714 | 0.8940 | 0.5900 | 0.9923 | 2.2043 |
| `first_valid_reading` | Virtual-RC ExtraTrees (Residual + Phys) | 0.9728 | 0.0215 | 0.9490 | 0.8759 | 0.8703 | 0.6139 | 0.9933 | 2.0187 |
| `first_valid_reading` | Virtual-RC Physics Ensemble (Residual + Phys) | 0.9743 | 0.0211 | 0.9514 | 0.8805 | 0.8543 | 0.6143 | 0.9932 | 2.0136 |

## LOSO (55 Sites)

| $G_{\max}$ Definition | Model | $G/G_{\max}$ $R^2$ | $G/G_{\max}$ MAE | $G/G_{\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\mathrm{anc}}$ $R^2$ | $G_{\mathrm{anc}}$ MAE [MPa] |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `first3_max` | Simplified Baseline | 0.9365 | 0.0419 | 0.9130 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0253 |
| `first3_max` | Ishibashi & Zhang (1993) | 0.7116 | 0.0820 | 0.7614 | 0.3642 | 2.5089 | 0.0662 | 0.8701 | 9.2800 |
| `first3_max` | Zhang et al. (2005) - Quaternary | 0.9098 | 0.0470 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.9600 | 5.0682 |
| `first3_max` | Zhang et al. (2005) - Tertiary | 0.8744 | 0.0584 | 0.8051 | 0.6383 | 1.6530 | 0.3098 | 0.9848 | 4.6390 |
| `first3_max` | Exact Darendeli (2001) | 0.9365 | 0.0419 | 0.9130 | 0.7688 | 1.3990 | 0.3105 | 0.9805 | 4.0253 |
| `first3_max` | Direct Black-Box CatBoost (11 Raw) | 0.9703 | 0.0269 | 0.9448 | 0.8530 | 0.9673 | 0.5615 | 0.9925 | 2.5789 |
| `first3_max` | Direct + Phys CatBoost (17 Feat) | 0.9707 | 0.0269 | 0.9462 | 0.8517 | 0.9562 | 0.5750 | 0.9924 | 2.5708 |
| `first3_max` | Direct + Phys Ensemble (17 Feat) | 0.9718 | 0.0239 | 0.9455 | 0.8548 | 0.9442 | 0.5709 | 0.9924 | 2.3080 |
| `first3_max` | Virtual-RC CatBoost (Residual + Phys) | 0.9722 | 0.0224 | 0.9469 | 0.8569 | 0.9400 | 0.5821 | 0.9922 | 2.1781 |
| `first3_max` | Virtual-RC LightGBM (Residual + Phys) | 0.9686 | 0.0240 | 0.9403 | 0.8344 | 1.0233 | 0.5514 | 0.9914 | 2.3418 |
| `first3_max` | Virtual-RC ExtraTrees (Residual + Phys) | 0.9701 | 0.0232 | 0.9448 | 0.8517 | 0.9458 | 0.5806 | 0.9922 | 2.2018 |
| `first3_max` | Virtual-RC Physics Ensemble (Residual + Phys) | 0.9715 | 0.0226 | 0.9473 | 0.8540 | 0.9454 | 0.5713 | 0.9922 | 2.1818 |
| `first_valid_reading` | Simplified Baseline | 0.9364 | 0.0421 | 0.9134 | 0.7754 | 1.3899 | 0.3311 | 0.9805 | 4.0436 |
| `first_valid_reading` | Ishibashi & Zhang (1993) | 0.7125 | 0.0817 | 0.7611 | 0.3642 | 2.5089 | 0.0662 | 0.8705 | 9.2526 |
| `first_valid_reading` | Zhang et al. (2005) - Quaternary | 0.9100 | 0.0471 | 0.8596 | 0.7023 | 1.6309 | 0.1822 | 0.9602 | 5.0785 |
| `first_valid_reading` | Zhang et al. (2005) - Tertiary | 0.8740 | 0.0586 | 0.8051 | 0.6383 | 1.6530 | 0.3098 | 0.9847 | 4.6639 |
| `first_valid_reading` | Exact Darendeli (2001) | 0.9364 | 0.0421 | 0.9134 | 0.7688 | 1.3990 | 0.3105 | 0.9805 | 4.0436 |
| `first_valid_reading` | Direct Black-Box CatBoost (11 Raw) | 0.9707 | 0.0267 | 0.9424 | 0.8530 | 0.9673 | 0.5615 | 0.9926 | 2.5569 |
| `first_valid_reading` | Direct + Phys CatBoost (17 Feat) | 0.9712 | 0.0266 | 0.9441 | 0.8517 | 0.9562 | 0.5750 | 0.9925 | 2.5569 |
| `first_valid_reading` | Direct + Phys Ensemble (17 Feat) | 0.9719 | 0.0239 | 0.9445 | 0.8548 | 0.9442 | 0.5709 | 0.9924 | 2.3088 |
| `first_valid_reading` | Virtual-RC CatBoost (Residual + Phys) | 0.9721 | 0.0221 | 0.9462 | 0.8569 | 0.9400 | 0.5821 | 0.9923 | 2.1440 |
| `first_valid_reading` | Virtual-RC LightGBM (Residual + Phys) | 0.9696 | 0.0237 | 0.9431 | 0.8344 | 1.0233 | 0.5514 | 0.9917 | 2.3151 |
| `first_valid_reading` | Virtual-RC ExtraTrees (Residual + Phys) | 0.9697 | 0.0233 | 0.9441 | 0.8517 | 0.9458 | 0.5806 | 0.9921 | 2.2308 |
| `first_valid_reading` | Virtual-RC Physics Ensemble (Residual + Phys) | 0.9716 | 0.0225 | 0.9469 | 0.8540 | 0.9454 | 0.5713 | 0.9923 | 2.1712 |

