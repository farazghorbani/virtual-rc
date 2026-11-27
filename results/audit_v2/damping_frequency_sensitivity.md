# Step 3.3: Darendeli Excitation Frequency Sensitivity & Virtual-RC Robustness

Because Resonant Column (RC) tests oscillate at specimen-apparatus resonant frequencies ($\sim 20\text{–}100\text{ Hz}$) rather than $f = 1.0\text{ Hz}$ (and Cyclic Torsional Shear CTSRC tests use lower frequencies), Darendeli's frequency factor $(1 + 0.2919 \ln f)$ substantially impacts small-strain damping $D_{\min}$.

## 1. Exact Darendeli (2001) Frequency Sweep (Measured Points Only)

| $f$ [Hz] | Overall MAE [%] | Overall Bias [%] | Low-Strain MAE [%] | Low-Strain Bias [%] | High-Strain MAE [%] | High-Strain Bias [%] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.1 | 1.8166 | -1.4575 | 2.0320 | -2.0320 | 1.7352 | -0.8777 |
| 0.5 | 1.5113 | -1.0158 | 1.6083 | -1.6078 | 1.5944 | -0.4286 |
| 1.0 | 1.3990 | -0.8256 | 1.4292 | -1.4250 | 1.5639 | -0.2351 |
| 2.0 | 1.3039 | -0.6353 | 1.2593 | -1.2423 | 1.5540 | -0.0417 |
| 5.0 | 1.2127 | -0.3839 | 1.0553 | -1.0007 | 1.5699 | +0.2141 |
| 10.0 | 1.1731 | -0.1937 | 0.9251 | -0.8180 | 1.6040 | +0.4075 |
| 20.0 | 1.1620 | -0.0034 | 0.8248 | -0.6353 | 1.6595 | +0.6009 |
| 30.0 | 1.1668 | +0.1078 | 0.7777 | -0.5284 | 1.7001 | +0.7141 |
| 50.0 | 1.1828 | +0.2480 | 0.7318 | -0.3937 | 1.7571 | +0.8567 |
| 70.0 | 1.1994 | +0.3403 | 0.7094 | -0.3050 | 1.7986 | +0.9506 |
| 100.0 | 1.2233 | +0.4382 | 0.6946 | -0.2110 | 1.8462 | +1.0501 |

## 2. 55-Site LOSO Virtual-RC Sensitivity to Baseline Frequency (Measured-Only D Training)

| Frequency Config | Model | Overall $D$ $R^2$ | Overall MAE [%] | Overall Bias [%] | Low MAE [%] | High MAE [%] |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| f = 1.0 Hz (Default Strata/Darendeli) | Exact Darendeli Baseline | 0.7688 | 1.3990 | -0.8256 | 1.4292 | 1.5639 |
| f = 1.0 Hz (Default Strata/Darendeli) | Virtual-RC CatBoost (Measured-Only D) | 0.8551 | 0.9455 | +0.0506 | 0.6443 | 1.3536 |
| f = 1.0 Hz (Default Strata/Darendeli) | Virtual-RC Ensemble (Measured-Only D) | 0.8538 | 0.9438 | +0.0602 | 0.6497 | 1.3470 |
| f = 20.0 Hz (Global Optimal Darendeli MAE) | Exact Darendeli Baseline | 0.8048 | 1.1620 | -0.0034 | 0.8248 | 1.6595 |
| f = 20.0 Hz (Global Optimal Darendeli MAE) | Virtual-RC CatBoost (Measured-Only D) | 0.8575 | 0.9355 | +0.0431 | 0.6337 | 1.3445 |
| f = 20.0 Hz (Global Optimal Darendeli MAE) | Virtual-RC Ensemble (Measured-Only D) | 0.8540 | 0.9386 | +0.0454 | 0.6358 | 1.3547 |
| f = 50.0 Hz (Typical RC Resonant Freq) | Exact Darendeli Baseline | 0.7969 | 1.1828 | +0.2480 | 0.7318 | 1.7571 |
| f = 50.0 Hz (Typical RC Resonant Freq) | Virtual-RC CatBoost (Measured-Only D) | 0.8586 | 0.9329 | +0.0366 | 0.6313 | 1.3445 |
| f = 50.0 Hz (Typical RC Resonant Freq) | Virtual-RC Ensemble (Measured-Only D) | 0.8544 | 0.9410 | +0.0443 | 0.6406 | 1.3523 |
| f = 80.0 Hz (High Stiffness RC Freq) | Exact Darendeli Baseline | 0.7894 | 1.2075 | +0.3770 | 0.7026 | 1.8161 |
| f = 80.0 Hz (High Stiffness RC Freq) | Virtual-RC CatBoost (Measured-Only D) | 0.8591 | 0.9372 | +0.0293 | 0.6532 | 1.3329 |
| f = 80.0 Hz (High Stiffness RC Freq) | Virtual-RC Ensemble (Measured-Only D) | 0.8551 | 0.9392 | +0.0400 | 0.6463 | 1.3463 |
| Test-Aware (CTSRC=1 Hz, RC=50 Hz) | Exact Darendeli Baseline | 0.8059 | 1.1504 | +0.0005 | 0.8095 | 1.6456 |
| Test-Aware (CTSRC=1 Hz, RC=50 Hz) | Virtual-RC CatBoost (Measured-Only D) | 0.8534 | 0.9731 | +0.0492 | 0.6440 | 1.4016 |
| Test-Aware (CTSRC=1 Hz, RC=50 Hz) | Virtual-RC Ensemble (Measured-Only D) | 0.8533 | 0.9571 | +0.0591 | 0.6372 | 1.3877 |
