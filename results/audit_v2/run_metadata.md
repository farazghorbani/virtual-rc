# Reproducibility Metadata & Software Environment

- **Timestamp (UTC):** `2026-11-29T11:17:09.321129+00:00`
- **Git Commit:** `57763c8de0a6c2f175f85a097c9ca650f0d04c33` (working_tree_dirty: `True`, code_dirty: `False`)
- **Python:** `3.13.5` on `Windows-11-10.0.26200-SP0`
- **Dataset:** 2863 points, 164 specimens, 55 sites (`D_is_measured`: 2673, backfilled: 190)
- **Dataset SHA-256 Hashes:** raw_archive=`df9402610d3fba7f03ec8f50b19e625e1df468076f76a90fc4755a4bf94024d4`, cleaned_csv=`f717fef72b2c9b64472563627673449e3bc212634427ce56c81bcded2622f05c`, dataframe=`bd684b342314938a4d681f485ded40a654ef3427a1358f039bffc72d3935c8b3`
- **Seeds & Config:** `{'default_random_seed': 42, 'catboost_seed': 42, 'lightgbm_seed': 42, 'extratrees_seed': 42, 'quantile_cqr_seed': 42, 'pinn_base_seed': 42}` | `{'gmax_definition': 'first3_max', 'darendeli_pa_kPa': 100.0, 'darendeli_frequency_hz': 1.0, 'darendeli_cycles_N': 10.0, 'uq_alpha': 0.05}`
- **Feature Counts:** Full Virtual-RC = **17**, Base Soil+Strain = **8**, Black-Box Raw = **11**
- **Ensemble Weights:** CatBoost `0.4`, ExtraTrees `0.35`, LightGBM `0.25`

## Library Versions

| Package | Version |
| --- | --- |
| `numpy` | `2.3.0` |
| `pandas` | `2.3.1` |
| `scipy` | `1.15.3` |
| `scikit-learn` | `1.9.1` |
| `joblib` | `1.5.1` |
| `catboost` | `1.2.10` |
| `lightgbm` | `4.7.0` |
| `torch` | `2.15.0+cpu` |
| `shap` | `0.54.1` |
| `matplotlib` | `3.10.3` |
| `openpyxl` | `3.1.5` |
| `pytest` | `9.2.0` |
