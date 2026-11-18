"""
Unit tests for Virtual-RC modular soil dynamics pipeline.
"""

import os
import pytest
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data_loader import STANDARDIZED_SCHEMA, load_clean_data, clean_soil_type
from src.physics_baseline import HardinDrnevichModel, DarendeliModel
from src.surrogate_rc import (
    FeatureEngineer,
    CatBoostSurrogate,
    LightGBMSurrogate,
    ExtraTreesSurrogate,
    GPSurrogate,
    PhysicsEnsembleSurrogate,
    ConformalPredictor,
    enforce_monotonicity
)


@pytest.fixture(scope="session")
def cleaned_dataset():
    """Load cleaned dataset for testing."""
    csv_path = "data/external/italian_clays_cleaned.csv"
    if not os.path.exists(csv_path):
        pytest.skip(f"Cleaned dataset not found at {csv_path}")
    return pd.read_csv(csv_path)


@pytest.fixture(scope="session")
def sharif_dataset():
    """Load Sharif laboratory template dataset."""
    csv_path = "data/sharif_lab_template.csv"
    assert os.path.exists(csv_path), f"Sharif lab template not found at {csv_path}"
    return pd.read_csv(csv_path)


class TestDataLoader:
    """Tests for data loading, schema compliance, and physical integrity."""

    def test_schema_compliance(self, cleaned_dataset):
        assert list(cleaned_dataset.columns) == STANDARDIZED_SCHEMA
        assert len(cleaned_dataset) > 500
        assert cleaned_dataset["Specimen_ID"].nunique() >= 50

    def test_no_null_values(self, cleaned_dataset):
        assert cleaned_dataset.isna().sum().sum() == 0, "Cleaned dataset contains NaN values"

    def test_physical_plausibility(self, cleaned_dataset):
        assert (cleaned_dataset["Shear_Strain_pct"] > 0).all()
        assert (cleaned_dataset["Shear_Modulus_MPa"] > 0).all()
        assert (cleaned_dataset["Damping_Ratio_pct"] >= 0).all()
        assert (cleaned_dataset["Density_Mg_m3"] > 0).all()
        assert (cleaned_dataset["Void_Ratio"] > 0).all()
        assert (cleaned_dataset["PI_pct"] >= 0).all()
        assert (cleaned_dataset["LL_pct"] > 0).all()
        assert (cleaned_dataset["Water_Content_pct"] > 0).all()
        assert (cleaned_dataset["OCR"] >= 1.0).all()
        assert (cleaned_dataset["Confining_Pressure_kPa"] > 0).all()

    def test_clean_soil_type_helper(self):
        assert clean_soil_type("CH", 60) == "CH"
        assert clean_soil_type("CL", 25) == "CL"
        assert clean_soil_type("-", 60) == "CH"
        assert clean_soil_type(None, 20) == "CL"


class TestPhysicsBaselines:
    """Tests for analytical Hardin-Drnevich and Darendeli dynamic equations."""

    def test_hardin_drnevich_modulus(self):
        model = HardinDrnevichModel()
        e = np.array([0.5, 0.8, 1.2])
        s0 = np.array([100.0, 200.0, 400.0])

        gmax = model.predict_gmax(e, s0)
        assert np.all(gmax > 0)
        gmax_s0_100 = model.predict_gmax(0.6, 100.0)
        gmax_s0_400 = model.predict_gmax(0.6, 400.0)
        assert gmax_s0_400 > gmax_s0_100

        gmax_e_low = model.predict_gmax(0.4, 200.0)
        gmax_e_high = model.predict_gmax(1.0, 200.0)
        assert gmax_e_low > gmax_e_high

    def test_hardin_drnevich_monotonic_degradation(self):
        model = HardinDrnevichModel()
        strains = np.logspace(-4, 0, 20)
        mod_reduction = model.predict_modulus_reduction(strains)
        damping = model.predict_damping(strains)

        diff_mod = np.diff(mod_reduction)
        assert np.all(diff_mod < 0), "G/Gmax is not strictly monotonic decreasing"

        diff_d = np.diff(damping)
        assert np.all(diff_d > 0), "Damping is not strictly monotonic increasing"

    def test_darendeli_monotonic_response(self):
        model = DarendeliModel()
        strains = np.logspace(-4, 0, 25)
        pi = 25.0
        s0 = 200.0

        gamma_r = model.predict_gamma_r(pi, s0)
        assert gamma_r > 0

        g_red = model.predict_modulus_reduction(strains, pi, s0)
        assert np.all(np.diff(g_red) < 0), "Darendeli G/Gmax is not monotonic decreasing"

        damping = model.predict_damping(strains, pi, s0)
        assert np.all(np.diff(damping) > 0), "Darendeli Damping is not monotonic increasing"


class TestSurrogateModels:
    """Tests for Physics-Guided ML models, target transformation, and conformal uncertainty."""

    def test_feature_engineering(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        assert X.shape[0] == len(sharif_dataset)
        assert X.shape[1] == len(fe.feature_names)
        assert "G_darendeli" in priors
        assert "D_darendeli" in priors
        assert "log_G_darendeli" in priors

    def test_monotonic_enforcement_helper(self):
        strains = np.array([0.001, 0.01, 0.1, 1.0])
        non_monotonic_g = np.array([100.0, 80.0, 85.0, 50.0])
        projected_g = enforce_monotonicity(strains, non_monotonic_g, direction="decreasing")
        assert np.all(np.diff(projected_g) <= 1e-6), "Monotonic decreasing projection failed"

        non_monotonic_d = np.array([1.5, 3.5, 3.0, 8.0])
        projected_d = enforce_monotonicity(strains, non_monotonic_d, direction="increasing")
        assert np.all(np.diff(projected_d) >= -1e-6), "Monotonic increasing projection failed"

    def test_catboost_surrogate_training(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_g = sharif_dataset["Shear_Modulus_MPa"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_log_g_res = np.log10(y_g) - priors["log_G_darendeli"]
        y_d_res = y_d - priors["D_darendeli"]

        cb = CatBoostSurrogate(iterations=30, learning_rate=0.1, depth=4, gamma_feature_idx=fe.gamma_feature_idx)
        cb.fit(X, y_log_g_res, y_d_res)
        pred_g, pred_d = cb.predict(X, priors["log_G_darendeli"], priors["D_darendeli"])

        assert len(pred_g) == len(sharif_dataset)
        assert len(pred_d) == len(sharif_dataset)
        assert np.all(pred_g > 0)
        assert np.all(pred_d >= 0)

    def test_lightgbm_surrogate_training(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_g = sharif_dataset["Shear_Modulus_MPa"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_log_g_res = np.log10(y_g) - priors["log_G_darendeli"]
        y_d_res = y_d - priors["D_darendeli"]

        lgbm = LightGBMSurrogate(n_estimators=30, learning_rate=0.1, max_depth=4, gamma_feature_idx=fe.gamma_feature_idx, n_features=len(fe.feature_names))
        lgbm.fit(X, y_log_g_res, y_d_res)
        pred_g, pred_d = lgbm.predict(X, priors["log_G_darendeli"], priors["D_darendeli"])

        assert len(pred_g) == len(sharif_dataset)
        assert len(pred_d) == len(sharif_dataset)
        assert np.all(pred_g > 0)
        assert np.all(pred_d >= 0)

    def test_extratrees_surrogate_training(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_g = sharif_dataset["Shear_Modulus_MPa"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_log_g_res = np.log10(y_g) - priors["log_G_darendeli"]
        y_d_res = y_d - priors["D_darendeli"]

        et = ExtraTreesSurrogate(n_estimators=30, max_depth=6)
        et.fit(X, y_log_g_res, y_d_res)
        pred_g, pred_d = et.predict(
            X,
            priors["log_G_darendeli"],
            priors["D_darendeli"],
            strains=sharif_dataset["Shear_Strain_pct"].values,
            specimen_ids=sharif_dataset["Specimen_ID"].values
        )

        assert len(pred_g) == len(sharif_dataset)
        assert len(pred_d) == len(sharif_dataset)
        assert np.all(pred_g > 0)
        assert np.all(pred_d >= 0)

    def test_gp_surrogate_confidence_intervals(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_g = sharif_dataset["Shear_Modulus_MPa"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_log_g_res = np.log10(y_g) - priors["log_G_darendeli"]
        y_d_res = y_d - priors["D_darendeli"]

        gp = GPSurrogate(max_train_samples=80)
        gp.fit(X, y_log_g_res, y_d_res)
        pred_g, pred_d, ci = gp.predict(X, priors["log_G_darendeli"], priors["D_darendeli"], return_ci=True)

        assert "g_ci_lower" in ci and "g_ci_upper" in ci
        assert "d_ci_lower" in ci and "d_ci_upper" in ci
        assert np.all(ci["g_ci_lower"] <= pred_g + 1e-3)
        assert np.all(ci["g_ci_upper"] >= pred_g - 1e-3)

    def test_conformal_predictor(self):
        cp = ConformalPredictor(alpha=0.05)
        y_g_true = np.array([100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0])
        y_g_pred = y_g_true * np.array([1.02, 0.98, 1.05, 0.95, 1.01, 0.99, 1.03, 0.97, 1.02, 0.98])
        y_d_true = np.array([1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0])
        y_d_pred = y_d_true + np.array([0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.3, -0.2, 0.1, -0.1])

        cp.calibrate(y_g_true, y_g_pred, y_d_true, y_d_pred)
        ci = cp.predict_intervals(y_g_pred, y_d_pred)

        assert "g_ci_lower" in ci and "g_ci_upper" in ci
        assert "d_ci_lower" in ci and "d_ci_upper" in ci
        assert np.all(ci["g_ci_lower"] <= y_g_pred)
        assert np.all(ci["g_ci_upper"] >= y_g_pred)
        cov_g = np.mean((y_g_true >= ci["g_ci_lower"]) & (y_g_true <= ci["g_ci_upper"]))
        assert cov_g >= 0.90


class TestGroupKFoldIntegrity:
    """Tests ensuring zero specimen leakage across folds."""

    def test_strict_specimen_isolation(self, sharif_dataset):
        groups = sharif_dataset["Specimen_ID"].values
        gkf = GroupKFold(n_splits=3)

        for train_idx, val_idx in gkf.split(sharif_dataset, groups=groups):
            train_specs = set(sharif_dataset.iloc[train_idx]["Specimen_ID"].unique())
            val_specs = set(sharif_dataset.iloc[val_idx]["Specimen_ID"].unique())
            overlap = train_specs.intersection(val_specs)
            assert len(overlap) == 0, f"Data leakage detected! Overlapping specimens: {overlap}"


class TestSharifLabTemplate:
    """Tests verifying the Sharif lab template dataset."""

    def test_sharif_template_properties(self, sharif_dataset):
        assert list(sharif_dataset.columns) == STANDARDIZED_SCHEMA
        assert sharif_dataset["Specimen_ID"].nunique() >= 4
        assert (sharif_dataset["Shear_Strain_pct"] > 0).all()
        assert (sharif_dataset["Shear_Modulus_MPa"] > 0).all()
        assert (sharif_dataset["Damping_Ratio_pct"] > 0).all()
        assert (sharif_dataset["LL_pct"] > 0).all()
        assert (sharif_dataset["Water_Content_pct"] > 0).all()
        assert (sharif_dataset["OCR"] >= 1.0).all()
