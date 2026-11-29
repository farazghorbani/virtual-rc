"""
Unit tests for Virtual-RC modular soil dynamics pipeline (Solution 1: Normalized G/Gmax).
"""

import os
import pytest
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data_loader import (
    STANDARDIZED_SCHEMA,
    load_clean_data,
    clean_soil_type,
    load_specimen_site_metadata
)
from src.physics_baseline import (
    HardinDrnevichModel,
    DarendeliModel,
    SimplifiedBaselineModel,
    SimplifiedBaseline,
    IshibashiZhang1993Model,
    Zhang2005Model,
    compute_masing_damping_numerical,
    compute_exact_darendeli_damping_numerical
)
from src.surrogate_rc import (
    FeatureEngineer,
    CatBoostSurrogate,
    LightGBMSurrogate,
    ExtraTreesSurrogate,
    GPSurrogate,
    PhysicsEnsembleSurrogate,
    ConformalPredictor,
    CatBoostQuantileSurrogate,
    CQRPredictor,
    BlackBoxCatBoostSurrogate,
    compute_uq_metrics,
    enforce_monotonicity
)
from src.pinn_rc import MonoPINN, MonoPINNSurrogate
from src.evaluate import compute_curve_physical_violation_rate, compute_a20_index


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
        assert (cleaned_dataset["Gmax_MPa"] > 0).all()
        # Normalized modulus reduction ratio must be in (0, 1]
        assert (cleaned_dataset["G_Gmax"] > 0).all()
        assert (cleaned_dataset["G_Gmax"] <= 1.0001).all()

    def test_clean_soil_type_helper(self):
        assert clean_soil_type("CH", 60) == "CH"
        assert clean_soil_type("CL", 25) == "CL"
        assert clean_soil_type("-", 60) == "CH"
        assert clean_soil_type(None, 20) == "CL"

    def test_damping_measured_vs_backfill_tracking(self, cleaned_dataset):
        """Verify D_is_measured tracking: 2,673 measured points and 190 backfilled points across 164 specimens."""
        assert "D_is_measured" in cleaned_dataset.columns
        assert cleaned_dataset["D_is_measured"].dtype == bool
        n_meas = int(cleaned_dataset["D_is_measured"].sum())
        n_bfill = int((~cleaned_dataset["D_is_measured"]).sum())
        assert n_meas == 2673, f"Expected 2673 measured points, got {n_meas}"
        assert n_bfill == 190, f"Expected 190 back-filled points, got {n_bfill}"
        assert len(cleaned_dataset) == 2863
        assert cleaned_dataset["Specimen_ID"].nunique() == 164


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

    def test_exact_darendeli_dmin_canonical_value(self):
        """
        Requirement: Verify that for PI = 0, OCR = 1, sigma0 / pa = 1.0, and f = 1 Hz,
        predict_dmin equals 0.8005% within 1e-4 tolerance.
        """
        model = DarendeliModel()
        # Direct normalized stress ratio sigma0 / pa = 1.0
        dmin_norm = model.predict_dmin(PI_pct=0.0, OCR=1.0, sigma0_over_pa=1.0, frequency_hz=1.0)
        assert abs(dmin_norm - 0.8005) < 1e-4, f"Expected 0.8005%, got {dmin_norm:.6f}%"

        # Confining pressure in kPa = 100.0 (where pa = 100.0 kPa => sigma0 / pa = 1.0)
        dmin_kpa = model.predict_dmin(PI_pct=0.0, confining_pressure_kPa=100.0, OCR=1.0, frequency_hz=1.0)
        assert abs(dmin_kpa - 0.8005) < 1e-4, f"Expected 0.8005%, got {dmin_kpa:.6f}%"

    def test_exact_darendeli_modulus_reduction_at_gamma_r(self):
        """
        Requirement: Verify that at gamma = gamma_r, G / Gmax = 0.5.
        """
        model = DarendeliModel()
        for pi in [0.0, 15.0, 35.0, 50.0]:
            for s0 in [50.0, 100.0, 300.0]:
                for ocr in [1.0, 2.0, 4.0]:
                    gamma_r = model.predict_gamma_r(PI_pct=pi, confining_pressure_kPa=s0, OCR=ocr)
                    g_red_at_gr = model.predict_modulus_reduction(
                        shear_strain_pct=gamma_r,
                        PI_pct=pi,
                        confining_pressure_kPa=s0,
                        OCR=ocr
                    )
                    assert abs(g_red_at_gr - 0.5) < 1e-6, f"G/Gmax at gamma_r should be 0.5, got {g_red_at_gr}"

    def test_exact_darendeli_damping_zero_strain_limit(self):
        """
        Requirement: Verify that as gamma -> 0, D(gamma) -> D_min smoothly without NaN/Inf.
        """
        model = DarendeliModel()
        pi = 30.0
        s0 = 150.0
        ocr = 1.5
        dmin = model.predict_dmin(PI_pct=pi, confining_pressure_kPa=s0, OCR=ocr, frequency_hz=1.0)

        # Sequence of vanishingly small shear strains down to 1e-10%
        tiny_strains = np.array([1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10])
        d_vals = model.predict_damping(
            shear_strain_pct=tiny_strains,
            PI_pct=pi,
            confining_pressure_kPa=s0,
            OCR=ocr,
            frequency_hz=1.0
        )

        assert not np.any(np.isnan(d_vals)), "NaN detected in damping calculation near zero strain"
        assert not np.any(np.isinf(d_vals)), "Inf detected in damping calculation near zero strain"
        assert np.all(d_vals >= dmin), "Damping must not drop below D_min"
        # Check smooth monotonic approach to D_min
        assert abs(d_vals[-1] - dmin) < 1e-5, f"Expected D -> Dmin ({dmin:.4f}%), got {d_vals[-1]:.6f}%"

    def test_exact_darendeli_masing_numerical_integration_crosscheck(self):
        """
        Requirement: Cross-check D(gamma) at non-zero strain against an independent
        numerical integration of Masing's rule and report both values.
        """
        model = DarendeliModel(frequency_hz=1.0, cycles_N=10.0)
        pi = 25.0
        s0 = 100.0
        ocr = 1.0
        non_zero_strain = 0.05  # 0.05% shear strain

        d_closed, d_numerical = compute_exact_darendeli_damping_numerical(
            shear_strain_pct=non_zero_strain,
            PI_pct=pi,
            confining_pressure_kPa=s0,
            OCR=ocr,
            frequency_hz=1.0,
            cycles_N=10.0,
            model=model
        )

        diff = abs(d_closed - d_numerical)
        print(f"\n[Masing Cross-Check] gamma = {non_zero_strain}%:")
        print(f"  Closed-form / Polynomial D: {d_closed:.4f}%")
        print(f"  Numerical Integration D:    {d_numerical:.4f}%")
        print(f"  Absolute Difference:        {diff:.4f}%")

        # Must agree within 0.15% damping ratio
        assert diff < 0.15, f"Closed-form and numerical Masing damping differ by {diff:.4f}%"

    def test_simplified_baseline_model(self):
        """Verify Simplified Baseline reproduces power-law damping and preserves monotonicity."""
        model = SimplifiedBaselineModel()
        strains = np.logspace(-4, 0, 20)
        pi = 20.0
        s0 = 100.0

        g_red = model.predict_modulus_reduction(strains, pi, s0)
        damping = model.predict_damping(strains, pi, s0)

        assert np.all(np.diff(g_red) < 0), "Simplified Baseline G/Gmax must be strictly decreasing"
        assert np.all(np.diff(damping) > 0), "Simplified Baseline Damping must be strictly increasing"
        # Verify approximate formula: D = Dmin + 18.0 * (1 - G/Gmax)^1.1
        dmin = model.predict_dmin(pi, s0)
        expected_d = dmin + 18.0 * ((1.0 - g_red) ** 1.1)
        np.testing.assert_allclose(damping, expected_d, rtol=1e-5)


class TestSurrogateModels:
    """Tests for Physics-Guided Normalized ML models, constraints, and conformal uncertainty."""

    def test_feature_engineering(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        assert X.shape[0] == len(sharif_dataset)
        assert X.shape[1] == len(fe.feature_names)
        assert "G_Gmax_darendeli" in priors
        assert "D_darendeli" in priors

    def test_monotonic_enforcement_helper(self):
        strains = np.array([0.001, 0.01, 0.1, 1.0])
        non_monotonic_gg = np.array([0.98, 0.85, 0.88, 0.35])
        projected_gg = enforce_monotonicity(strains, non_monotonic_gg, direction="decreasing")
        assert np.all(np.diff(projected_gg) <= 1e-6), "Monotonic decreasing projection failed"
        assert np.all(projected_gg <= 1.0) and np.all(projected_gg >= 0.01)

        non_monotonic_d = np.array([1.5, 3.5, 3.0, 8.0])
        projected_d = enforce_monotonicity(strains, non_monotonic_d, direction="increasing")
        assert np.all(np.diff(projected_d) >= -1e-6), "Monotonic increasing projection failed"

    def test_catboost_surrogate_training(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_gg = sharif_dataset["G_Gmax"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_res_gg = y_gg - priors["G_Gmax_darendeli"]
        y_res_d = y_d - priors["D_darendeli"]

        cb = CatBoostSurrogate(iterations=30, learning_rate=0.1, depth=4, gamma_feature_idx=fe.gamma_feature_idx)
        cb.fit(X, y_res_gg, y_res_d)
        pred_gg, pred_d = cb.predict(X, priors["G_Gmax_darendeli"], priors["D_darendeli"])

        assert len(pred_gg) == len(sharif_dataset)
        assert len(pred_d) == len(sharif_dataset)
        assert np.all(pred_gg > 0) and np.all(pred_gg <= 1.0)
        assert np.all(pred_d >= 0)

    def test_lightgbm_surrogate_training(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_gg = sharif_dataset["G_Gmax"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_res_gg = y_gg - priors["G_Gmax_darendeli"]
        y_res_d = y_d - priors["D_darendeli"]

        lgbm = LightGBMSurrogate(n_estimators=30, learning_rate=0.1, max_depth=4, gamma_feature_idx=fe.gamma_feature_idx, n_features=len(fe.feature_names))
        lgbm.fit(X, y_res_gg, y_res_d)
        pred_gg, pred_d = lgbm.predict(X, priors["G_Gmax_darendeli"], priors["D_darendeli"])

        assert len(pred_gg) == len(sharif_dataset)
        assert len(pred_d) == len(sharif_dataset)
        assert np.all(pred_gg > 0) and np.all(pred_gg <= 1.0)
        assert np.all(pred_d >= 0)

    def test_extratrees_surrogate_training(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_gg = sharif_dataset["G_Gmax"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_res_gg = y_gg - priors["G_Gmax_darendeli"]
        y_res_d = y_d - priors["D_darendeli"]

        et = ExtraTreesSurrogate(n_estimators=30, max_depth=6)
        et.fit(X, y_res_gg, y_res_d)
        pred_gg, pred_d = et.predict(
            X,
            priors["G_Gmax_darendeli"],
            priors["D_darendeli"],
            strains=sharif_dataset["Shear_Strain_pct"].values,
            specimen_ids=sharif_dataset["Specimen_ID"].values
        )

        assert len(pred_gg) == len(sharif_dataset)
        assert len(pred_d) == len(sharif_dataset)
        assert np.all(pred_gg > 0) and np.all(pred_gg <= 1.0)
        assert np.all(pred_d >= 0)

    def test_gp_surrogate_confidence_intervals(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_gg = sharif_dataset["G_Gmax"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_res_gg = y_gg - priors["G_Gmax_darendeli"]
        y_res_d = y_d - priors["D_darendeli"]

        gp = GPSurrogate(max_train_samples=80)
        gp.fit(X, y_res_gg, y_res_d)
        pred_gg, pred_d, ci = gp.predict(X, priors["G_Gmax_darendeli"], priors["D_darendeli"], return_ci=True)

        assert "gg_ci_lower" in ci and "gg_ci_upper" in ci
        assert "d_ci_lower" in ci and "d_ci_upper" in ci
        assert np.all(ci["gg_ci_lower"] <= pred_gg + 1e-3)
        assert np.all(ci["gg_ci_upper"] >= pred_gg - 1e-3)

    def test_conformal_predictor(self):
        cp = ConformalPredictor(alpha=0.05)
        y_gg_true = np.array([1.0, 0.95, 0.88, 0.75, 0.60, 0.45, 0.30, 0.20, 0.15, 0.10])
        y_gg_pred = y_gg_true + np.array([0.0, 0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.01, -0.01, 0.0])
        y_d_true = np.array([1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0])
        y_d_pred = y_d_true + np.array([0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.3, -0.2, 0.1, -0.1])

        cp.calibrate(y_gg_true, y_gg_pred, y_d_true, y_d_pred)
        ci = cp.predict_intervals(y_gg_pred, y_d_pred)

        assert "gg_ci_lower" in ci and "gg_ci_upper" in ci
        assert "d_ci_lower" in ci and "d_ci_upper" in ci
        assert np.all(ci["gg_ci_lower"] <= y_gg_pred + 1e-6)
        assert np.all(ci["gg_ci_upper"] >= y_gg_pred - 1e-6)
        cov_gg = np.mean((y_gg_true >= ci["gg_ci_lower"]) & (y_gg_true <= ci["gg_ci_upper"]))
        assert cov_gg >= 0.90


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
        assert (sharif_dataset["Gmax_MPa"] > 0).all()
        assert (sharif_dataset["G_Gmax"] > 0).all()
        assert (sharif_dataset["G_Gmax"] <= 1.0001).all()


class TestMonoPINN:
    """Tests verifying the Monotonic Physics-Informed Neural Network (MONO-PINN)."""

    def test_mono_pinn_architecture(self):
        import torch
        model = MonoPINN(in_features=11, hidden_dim=32, num_layers=2)
        state_features = torch.randn(5, 11)
        strains = torch.tensor([1e-4, 1e-3, 1e-2, 1e-1, 1.0])

        # Test single specimen across 5 strains
        single_state = state_features[0:1].expand(5, -1)
        gg, d, params = model(single_state, strains)

        # Check parameter positivity
        assert (params["gamma_r"] > 0).all()
        assert (params["a"] > 0).all()
        assert (params["D_min"] > 0).all()
        assert (params["b"] > 0).all()

        # Check bounds: 0 < G/Gmax <= 1.0, D > 0
        assert (gg > 0).all()
        assert (gg <= 1.0001).all()
        assert (d > 0).all()

        # Check strict monotonicity along strain sequence
        np_gg = gg.detach().cpu().numpy()
        np_d = d.detach().cpu().numpy()
        assert np.all(np.diff(np_gg) < 0), "G/Gmax must be strictly decreasing with strain"
        assert np.all(np.diff(np_d) > 0), "Damping ratio must be strictly increasing with strain"

    def test_mono_pinn_surrogate_fit_predict(self):
        surrogate = MonoPINNSurrogate(hidden_dim=32, num_layers=2, epochs=20, batch_size=32)
        n = 60
        X = np.ones((n, 17)) * 0.5
        X[:, 1] = 0.8   # Void ratio
        X[:, 2] = 30.0  # PI
        X[:, 5] = 1.0   # OCR
        X[:, 6] = 0.0   # log confining = 0 (100 kPa)
        strains = np.geomspace(1e-4, 1.0, n)
        y_gg = 1.0 / (1.0 + (strains / 0.04) ** 0.9)
        y_d = 1.5 + 16.0 * (1.0 - y_gg)

        surrogate.fit(X, y_gg, y_d, strains)
        pred_gg, pred_d = surrogate.predict(X, strains)

        assert len(pred_gg) == n
        assert len(pred_d) == n
        assert (pred_gg > 0).all() and (pred_gg <= 1.0).all()
        assert (pred_d > 0).all()
        assert np.all(np.diff(pred_gg) <= 0), "Predicted G/Gmax must be monotonic"
        assert np.all(np.diff(pred_d) >= 0), "Predicted Damping must be monotonic"


class TestCatBoostMonotonicityAblation:
    """Tests verifying the 4-way CatBoost monotonicity & isotonic projection ablation."""

    def test_catboost_monotonic_and_unconstrained_predict(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_gg = sharif_dataset["G_Gmax"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values

        y_res_gg = y_gg - priors["G_Gmax_darendeli"]
        y_res_d = y_d - priors["D_darendeli"]
        strains = sharif_dataset["Shear_Strain_pct"].values
        specs = sharif_dataset["Specimen_ID"].values

        # Model A: With monotonic constraints
        cb_a = CatBoostSurrogate(iterations=20, learning_rate=0.1, depth=4, gamma_feature_idx=fe.gamma_feature_idx, enforce_monotone_constraints=True)
        cb_a.fit(X, y_res_gg, y_res_d)
        pred_a_raw_gg, pred_a_raw_d = cb_a.predict(X, priors["G_Gmax_darendeli"], priors["D_darendeli"], apply_isotonic=False)
        pred_a_iso_gg, pred_a_iso_d = cb_a.predict(X, priors["G_Gmax_darendeli"], priors["D_darendeli"], strains=strains, specimen_ids=specs, apply_isotonic=True)

        assert len(pred_a_raw_gg) == len(sharif_dataset)
        assert len(pred_a_iso_gg) == len(sharif_dataset)

        # Model B: Without monotonic constraints
        cb_b = CatBoostSurrogate(iterations=20, learning_rate=0.1, depth=4, gamma_feature_idx=fe.gamma_feature_idx, enforce_monotone_constraints=False)
        cb_b.fit(X, y_res_gg, y_res_d)
        pred_b_raw_gg, pred_b_raw_d = cb_b.predict(X, priors["G_Gmax_darendeli"], priors["D_darendeli"], apply_isotonic=False)
        pred_b_iso_gg, pred_b_iso_d = cb_b.predict(X, priors["G_Gmax_darendeli"], priors["D_darendeli"], strains=strains, specimen_ids=specs, apply_isotonic=True)

        assert len(pred_b_raw_gg) == len(sharif_dataset)
        assert len(pred_b_iso_gg) == len(sharif_dataset)

    def test_compute_curve_physical_violation_rate_logic(self):
        # Create a mock dataframe with 2 specimens
        df_mock = pd.DataFrame({
            "Specimen_ID": ["SPEC_001"] * 4 + ["SPEC_002"] * 4,
            "Shear_Strain_pct": [1e-4, 1e-3, 1e-2, 1e-1, 1e-4, 1e-3, 1e-2, 1e-1]
        })
        # Perfect monotonic curves
        gg_good = np.array([1.0, 0.9, 0.6, 0.2, 1.0, 0.85, 0.5, 0.15])
        d_good = np.array([1.0, 2.0, 5.0, 12.0, 1.2, 2.5, 6.0, 14.0])
        tot_viol, gg_viol, d_viol = compute_curve_physical_violation_rate(df_mock, gg_good, d_good)
        assert tot_viol == 0.0
        assert gg_viol == 0.0
        assert d_viol == 0.0

        # SPEC_001 has G/Gmax increase (violation)
        gg_bad = np.array([1.0, 0.8, 0.85, 0.2, 1.0, 0.85, 0.5, 0.15])
        tot_viol_g, gg_viol_g, d_viol_g = compute_curve_physical_violation_rate(df_mock, gg_bad, d_good)
        assert tot_viol_g == 50.0
        assert gg_viol_g == 50.0
        assert d_viol_g == 0.0

        # SPEC_002 has D decrease (violation)
        d_bad = np.array([1.0, 2.0, 5.0, 12.0, 1.2, 2.5, 2.1, 14.0])
        tot_viol_d, gg_viol_d, d_viol_d = compute_curve_physical_violation_rate(df_mock, gg_good, d_bad)
        assert tot_viol_d == 50.0
        assert gg_viol_d == 0.0
        assert d_viol_d == 50.0

    def test_ablation_results_file_integrity(self):
        csv_path = "results/catboost_monotonicity_ablation.csv"
        md_path = "results/catboost_monotonicity_ablation.md"
        assert os.path.exists(csv_path), f"Missing {csv_path}"
        assert os.path.exists(md_path), f"Missing {md_path}"

        df_abl = pd.read_csv(csv_path)
        assert len(df_abl) == 5
        expected_models = [
            "1. Corrected Darendeli 2001 Reference",
            "2. CatBoost w/ Residual Constraint [Raw]",
            "3. CatBoost w/ Residual Constraint [+ Isotonic]",
            "4. CatBoost w/o Residual Constraint [Raw]",
            "5. CatBoost w/o Residual Constraint [+ Isotonic]"
        ]
        assert list(df_abl["Model"].values) == expected_models

        # Darendeli, Model A [+ Isotonic], and Model B [+ Isotonic] must have 0.0% physical violation rate
        assert df_abl.loc[df_abl["Model"] == "1. Corrected Darendeli 2001 Reference", "Curve_Physical_Violation_Rate_pct"].iloc[0] == 0.0
        assert df_abl.loc[df_abl["Model"] == "3. CatBoost w/ Residual Constraint [+ Isotonic]", "Curve_Physical_Violation_Rate_pct"].iloc[0] == 0.0
        assert df_abl.loc[df_abl["Model"] == "5. CatBoost w/o Residual Constraint [+ Isotonic]", "Curve_Physical_Violation_Rate_pct"].iloc[0] == 0.0

        # Raw models must have non-zero physical violations
        assert df_abl.loc[df_abl["Model"] == "2. CatBoost w/ Residual Constraint [Raw]", "Curve_Physical_Violation_Rate_pct"].iloc[0] > 50.0
        assert df_abl.loc[df_abl["Model"] == "4. CatBoost w/o Residual Constraint [Raw]", "Curve_Physical_Violation_Rate_pct"].iloc[0] > 50.0


class TestA20IndexMetric:
    """Unit tests verifying compute_a20_index geotechnical metric."""

    def test_a20_exact_matches(self):
        """Exact matching predictions produce ratio = 1.0, a20 = 1.0."""
        y_true = np.array([0.1, 0.45, 0.82, 1.0, 50.0])
        y_pred = np.array([0.1, 0.45, 0.82, 1.0, 50.0])
        score = compute_a20_index(y_true, y_pred)
        assert score == 1.0

    def test_a20_exact_zero_handling(self):
        """Both y_true and y_pred are 0.0: should be safely handled as exact match."""
        y_true = np.array([0.0, 0.0])
        y_pred = np.array([0.0, 0.0])
        score = compute_a20_index(y_true, y_pred)
        assert score == 1.0

    def test_a20_boundary_conditions(self):
        """Ratios exactly on boundaries: y_true / y_pred == 0.80 and 1.20."""
        y_pred = np.array([1.0, 1.0])
        y_true = np.array([0.80, 1.20])
        score = compute_a20_index(y_true, y_pred)
        assert score == 1.0

        # Reversed check: y_true = 1.0, y_pred = 1.25 => y_true / y_pred = 0.80
        y_true2 = np.array([1.0, 1.0])
        y_pred2 = np.array([1.25, 1.0 / 1.20])
        score2 = compute_a20_index(y_true2, y_pred2)
        assert score2 == 1.0

    def test_a20_out_of_bounds_values(self):
        """Values strictly outside [0.80, 1.20] boundary window."""
        y_pred = np.array([1.0, 1.0, 1.0, 1.0])
        y_true = np.array([0.79, 1.21, 0.50, 2.00])
        score = compute_a20_index(y_true, y_pred)
        assert score == 0.0

    def test_a20_zero_and_near_zero_prediction_safety(self):
        """Safely handle near-zero or zero predictions without division-by-zero errors."""
        y_true = np.array([1.0, 0.5, 0.0])
        y_pred = np.array([0.0, 1e-12, 0.0])
        # First sample: y_pred=0, y_true=1 => ratio=inf (out of bounds)
        # Second sample: y_pred=1e-12, y_true=0.5 => ratio=inf (out of bounds)
        # Third sample: both zero => ratio=1.0 (in bounds)
        score = compute_a20_index(y_true, y_pred)
        assert np.isclose(score, 1.0 / 3.0)

    def test_a20_negative_predictions(self):
        """Negative predictions for positive physical quantities fall outside [0.80, 1.20]."""
        y_true = np.array([1.0, 0.5])
        y_pred = np.array([-1.0, -0.5])
        score = compute_a20_index(y_true, y_pred)
        assert score == 0.0

    def test_a20_synthetic_fraction(self):
        """Verify known fraction on a mixed synthetic array (6 in-bounds, 4 out-of-bounds)."""
        y_true = np.array([1.0, 1.05, 0.95, 0.80, 1.20, 1.0,  0.79, 1.21, 0.30, 3.50])
        y_pred = np.array([1.0, 1.00, 1.00, 1.00, 1.00, 1.0,  1.00, 1.00, 1.00, 1.00])
        score = compute_a20_index(y_true, y_pred)
        assert np.isclose(score, 0.60)

    def test_a20_empty_arrays(self):
        """Empty input arrays return 0.0 gracefully."""
        score = compute_a20_index(np.array([]), np.array([]))
        assert score == 0.0


class TestShapExplainability:
    """Unit tests verifying TreeExplainer SHAP integration."""

    def test_shap_catboost_explainer(self, sharif_dataset):
        import shap
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_res_gg = sharif_dataset["G_Gmax"].values - priors["G_Gmax_darendeli"]
        y_res_d = sharif_dataset["Damping_Ratio_pct"].values - priors["D_darendeli"]

        cb = CatBoostSurrogate(iterations=10, depth=3, gamma_feature_idx=fe.gamma_feature_idx)
        cb.fit(X, y_res_gg, y_res_d)

        explainer_gg = shap.TreeExplainer(cb.model_gg)
        shap_vals_gg = explainer_gg.shap_values(X)
        assert shap_vals_gg.shape == X.shape
        assert not np.any(np.isnan(shap_vals_gg))

        explainer_d = shap.TreeExplainer(cb.model_d)
        shap_vals_d = explainer_d.shap_values(X)
        assert shap_vals_d.shape == X.shape
        assert not np.any(np.isnan(shap_vals_d))


class TestClassicalClayBaselines:
    """Unit tests verifying Ishibashi-Zhang (1993) and Zhang et al. (2005) formulations."""

    def test_ishibashi_zhang_1993_equations_and_monotonicity(self):
        model = IshibashiZhang1993Model()
        # Piecewise n(PI) check
        assert float(model.plasticity_factor_n(0.0)) == 0.0
        assert np.isclose(float(model.plasticity_factor_n(10.0)), 3.37e-6 * (10.0 ** 1.404))
        assert np.isclose(float(model.plasticity_factor_n(30.0)), 7.0e-7 * (30.0 ** 1.976))
        assert np.isclose(float(model.plasticity_factor_n(80.0)), 2.7e-5 * (80.0 ** 1.115))

        strains = np.logspace(-4, 0, 25)
        for pi in [0.0, 15.0, 30.0, 60.0]:
            for s0 in [50.0, 150.0, 400.0]:
                gg = model.predict_modulus_reduction(strains, pi, s0)
                d = model.predict_damping(strains, pi, s0)
                assert np.all((gg >= 0.0) & (gg <= 1.0))
                assert np.all(np.diff(gg) <= 1e-12), f"IZ93 G/Gmax not monotonic decreasing for PI={pi}, s0={s0}"
                assert np.all(np.diff(d) >= -1e-12), f"IZ93 D not monotonic increasing for PI={pi}, s0={s0}"
                # Small-strain plateau near 1.0
                assert gg[0] > 0.99

        # Closed-form damping limit check at vanishing strain (G/Gmax -> 1.0)
        d_zero = float(model.predict_damping(1e-6, 0.0, 100.0))
        expected_sand_dmin = 33.3 * (0.586 - 1.547 + 1.0)
        assert abs(d_zero - expected_sand_dmin) < 1e-3

    def test_zhang_2005_quaternary_and_tertiary_models(self):
        with pytest.raises(ValueError):
            Zhang2005Model(age="holocene")

        strains = np.logspace(-4, 0, 25)
        for age in ["quaternary", "tertiary"]:
            model = Zhang2005Model(age=age)
            for pi in [0.0, 15.0, 30.0, 50.0]:
                for s0 in [50.0, 100.0, 300.0]:
                    gamma_r = float(model.predict_gamma_r(pi, s0))
                    assert gamma_r > 0
                    # At gamma = gamma_r, G/Gmax must equal exactly 0.5
                    gg_at_gr = float(model.predict_modulus_reduction(gamma_r, pi, s0))
                    assert abs(gg_at_gr - 0.5) < 1e-6, f"Zhang2005 ({age}) G/Gmax(gamma_r)={gg_at_gr}"

                    # Vanishing strain damping converges smoothly to Dmin
                    dmin = float(model.predict_dmin(pi, s0))
                    d_tiny = float(model.predict_damping(1e-8, pi, s0))
                    assert abs(d_tiny - dmin) < 1e-4

                    # Strict monotonicity along strain
                    gg = model.predict_modulus_reduction(strains, pi, s0)
                    d = model.predict_damping(strains, pi, s0)
                    assert np.all(np.diff(gg) < 0)
                    assert np.all(np.diff(d) > 0)

        # Verify Quaternary has larger reference strain than Tertiary at identical PI & stress
        zq = Zhang2005Model(age="quaternary")
        zt = Zhang2005Model(age="tertiary")
        assert float(zq.predict_gamma_r(30.0, 100.0)) > float(zt.predict_gamma_r(30.0, 100.0))


class TestCQRAndUncertainty:
    """Unit tests verifying CatBoostQuantileSurrogate, CQRPredictor, and Winkler score."""

    def test_compute_uq_metrics_exact_winkler(self):
        y = np.array([1.0, 2.0, 0.5, 3.0])
        lo = np.array([0.8, 1.5, 0.7, 2.0])
        hi = np.array([1.2, 2.5, 1.1, 2.8])
        # Covered: index 0 (w=0.4), index 1 (w=1.0).
        # Index 2: y=0.5 < lo=0.7 => w=0.4 + 40*(0.2)=8.4.
        # Index 3: y=3.0 > hi=2.8 => w=0.8 + 40*(0.2)=8.8.
        res = compute_uq_metrics(y, lo, hi, alpha=0.05)
        assert abs(res["coverage_pct"] - 50.0) < 1e-6
        assert abs(res["mpiw"] - np.mean([0.4, 1.0, 0.4, 0.8])) < 1e-6
        assert abs(res["winkler_score"] - np.mean([0.4, 1.0, 8.4, 8.8])) < 1e-6

    def test_cqr_predictor_trumpet_and_isotonic_bounds(self):
        strains = np.array([1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 5e-1] * 10)
        specs = np.repeat([f"S_{i}" for i in range(10)], 6)
        rng = np.random.RandomState(7)

        # Heteroscedastic synthetic data: tiny noise at small strain, wider noise at large strain
        gg_true = 1.0 / (1.0 + (strains / 0.04) ** 0.9)
        noise_scale_gg = 0.002 + 0.06 * (1.0 - gg_true)
        y_gg = np.clip(gg_true + rng.normal(0, noise_scale_gg), 0.01, 1.0)
        q_gg_lo = np.clip(gg_true - 1.5 * noise_scale_gg, 0.01, 1.0)
        q_gg_hi = np.clip(gg_true + 1.5 * noise_scale_gg, 0.01, 1.0)

        d_true = 1.5 + 15.0 * (1.0 - gg_true)
        noise_scale_d = 0.2 + 1.5 * (1.0 - gg_true)
        y_d = np.maximum(d_true + rng.normal(0, noise_scale_d), 0.0)
        q_d_lo = np.maximum(d_true - 1.5 * noise_scale_d, 0.0)
        q_d_hi = np.maximum(d_true + 1.5 * noise_scale_d, 0.0)

        for mode in ["scaled", "additive"]:
            cqr = CQRPredictor(alpha=0.05, mode=mode)
            cqr.calibrate(y_gg, q_gg_lo, q_gg_hi, y_d, q_d_lo, q_d_hi)
            ci = cqr.predict_intervals(q_gg_lo, q_gg_hi, q_d_lo, q_d_hi, strains=strains, specimen_ids=specs)

            assert np.all(ci["gg_ci_lower"] <= ci["gg_ci_upper"] + 1e-9)
            assert np.all(ci["d_ci_lower"] <= ci["d_ci_upper"] + 1e-9)
            cov_gg = np.mean((y_gg >= ci["gg_ci_lower"]) & (y_gg <= ci["gg_ci_upper"]))
            cov_d = np.mean((y_d >= ci["d_ci_lower"]) & (y_d <= ci["d_ci_upper"]))
            assert cov_gg >= 0.93
            assert cov_d >= 0.93

            # Verify trumpet shape: small-strain width < large-strain width
            sm_w = np.mean(ci["gg_ci_upper"][strains < 1e-3] - ci["gg_ci_lower"][strains < 1e-3])
            lg_w = np.mean(ci["gg_ci_upper"][strains >= 1e-1] - ci["gg_ci_lower"][strains >= 1e-1])
            assert sm_w < lg_w, f"Expected trumpet interval ({mode}): sm_w={sm_w}, lg_w={lg_w}"

            # Verify 0% curve monotonicity violation on both bounds
            df_tmp = pd.DataFrame({"Specimen_ID": specs, "Shear_Strain_pct": strains})
            tot_lo, _, _ = compute_curve_physical_violation_rate(df_tmp, ci["gg_ci_lower"], ci["d_ci_lower"])
            tot_hi, _, _ = compute_curve_physical_violation_rate(df_tmp, ci["gg_ci_upper"], ci["d_ci_upper"])
            assert tot_lo == 0.0 and tot_hi == 0.0

    def test_catboost_quantile_surrogate_training(self, sharif_dataset):
        fe = FeatureEngineer()
        X, priors = fe.transform(sharif_dataset)
        y_res_gg = sharif_dataset["G_Gmax"].values - priors["G_Gmax_darendeli"]
        y_res_d = sharif_dataset["Damping_Ratio_pct"].values - priors["D_darendeli"]
        strains = sharif_dataset["Shear_Strain_pct"].values
        specs = sharif_dataset["Specimen_ID"].values

        cbq = CatBoostQuantileSurrogate(iterations=25, depth=3)
        cbq.fit(X, y_res_gg, y_res_d)
        gg_lo, gg_hi, d_lo, d_hi = cbq.predict(
            X, priors["G_Gmax_darendeli"], priors["D_darendeli"],
            strains=strains, specimen_ids=specs, apply_isotonic=True
        )
        assert np.all(gg_lo <= gg_hi + 1e-9)
        assert np.all(d_lo <= d_hi + 1e-9)
        assert np.all((gg_lo >= 0.01) & (gg_hi <= 1.0))
        assert np.all(d_lo >= 0.0)


class TestPhysicalAuditAndMetadata:
    """Unit tests for Black-Box CatBoost, site metadata extraction, and Q1 output files."""

    def test_black_box_catboost_has_no_physics_priors(self, sharif_dataset):
        bb = BlackBoxCatBoostSurrogate(iterations=20, depth=4)
        for col in bb.RAW_FEATURE_NAMES:
            assert "darendeli" not in col and "_hd" not in col and "norm_strain" not in col
        X_raw = bb.extract_raw_features(sharif_dataset)
        assert X_raw.shape == (len(sharif_dataset), len(bb.RAW_FEATURE_NAMES))
        bb.fit(X_raw, sharif_dataset["G_Gmax"].values, sharif_dataset["Damping_Ratio_pct"].values)
        pgg, pd_ = bb.predict(
            X_raw, strains=sharif_dataset["Shear_Strain_pct"].values,
            specimen_ids=sharif_dataset["Specimen_ID"].values
        )
        assert np.all((pgg >= 0.01) & (pgg <= 1.0))
        assert np.all(pd_ >= 0.0)

    def test_site_metadata_extraction(self, cleaned_dataset):
        xlsx_path = "data/external/Italian_Clays_Archive.xlsx"
        if not os.path.exists(xlsx_path):
            pytest.skip(f"Raw archive not found at {xlsx_path}")
        meta = load_specimen_site_metadata(xlsx_path)
        merged = cleaned_dataset[["Specimen_ID"]].drop_duplicates().merge(meta, on="Specimen_ID", how="left")
        assert merged["Site"].isna().sum() == 0
        assert merged["Site"].nunique() == 55

    def test_q1_results_artifacts_integrity(self):
        required_files = [
            "results/uq_comparison.csv",
            "results/uq_comparison.md",
            "results/ood_extrapolation_comparison.csv",
            "results/ood_extrapolation_comparison.md",
            "results/parametric_physics_sweep.png",
            "results/strain_regime_metrics.csv",
            "results/strain_regime_metrics.md",
            "results/coupled_gd_comparison.csv",
            "results/coupled_gd_comparison.md",
            "results/loso_vs_groupkfold_comparison.csv",
            "results/loso_vs_groupkfold_comparison.md",
        ]
        for path in required_files:
            assert os.path.exists(path), f"Missing required output artifact: {path}"

        uq_df = pd.read_csv("results/uq_comparison.csv")
        assert set(uq_df["Method"].unique()) == {"Fixed Conformal", "CQR (Additive)", "CQR (Scaled)"}
        assert (uq_df[uq_df["Method"] == "CQR (Scaled)"]["Bounds_Violation_Rate_pct"] == 0.0).all()

        ood_df = pd.read_csv("results/ood_extrapolation_comparison.csv")
        assert ood_df["OOD_Split"].nunique() == 2

        loso_df = pd.read_csv("results/loso_vs_groupkfold_comparison.csv")
        assert loso_df["CV_Protocol"].nunique() == 2


class TestSiteResponseSolver:
    """Unit tests for 1D viscoelastic wave propagation and equivalent-linear SRA solver."""

    def test_analytical_uniform_damped_layer_transfer_function_rigid_base(self):
        """
        Verify multi-layer transfer function solver against exact analytical
        viscoelastic damped uniform soil layer solution |H(f)| = 1 / |cos(k* H)|
        with G* = G(1 + 2iD).
        """
        from src.site_response import (
            analytical_uniform_transfer_function,
            compute_layer_transfer_functions,
        )

        freqs = np.linspace(0.0, 25.0, 501)
        H = 30.0
        vs = 180.0
        rho = 1950.0
        for damping in [0.02, 0.05, 0.12]:
            # Hand-derived analytical |H(f)| = 1 / |cos(k* H)|
            omega = 2.0 * np.pi * freqs
            vs_star = vs * np.sqrt(1.0 + 2j * damping)
            k_star = omega / vs_star
            expected_mag = 1.0 / np.abs(np.cos(k_star * H))

            # Helper analytical function matches hand calculation
            h_ana = analytical_uniform_transfer_function(
                freqs, thickness_m=H, vs_mps=vs, damping_decimal=damping, vs_rock_mps=None
            )
            np.testing.assert_allclose(np.abs(h_ana), expected_mag, rtol=1e-12, atol=1e-12)

            # 15-sublayer discretized Kramer (1996) solver matches exact uniform solution
            n_sub = 15
            h_surf, h_strain = compute_layer_transfer_functions(
                freqs_hz=freqs,
                thicknesses_m=np.full(n_sub, H / n_sub),
                vs_mps=np.full(n_sub, vs),
                densities_kg_m3=np.full(n_sub, rho),
                damping_decimal=np.full(n_sub, damping),
                vs_rock_mps=None,
            )
            np.testing.assert_allclose(np.abs(h_surf), expected_mag, rtol=1e-10, atol=1e-10)
            assert h_strain.shape == (n_sub, len(freqs))
            assert not np.any(np.isnan(h_strain)) and not np.any(np.isinf(h_strain))

            # Peak near fundamental frequency f1 = Vs / (4H) = 1.5 Hz
            f1_idx = int(np.argmin(np.abs(freqs - vs / (4.0 * H))))
            assert np.abs(h_surf[f1_idx]) > 1.0 / (2.0 * damping) * 0.5

    def test_analytical_uniform_layer_elastic_bedrock_transfer_function(self):
        """Verify elastic half-space outcrop transfer function against 1 / |cos(k* H) + i alpha* sin(k* H)|."""
        from src.site_response import compute_layer_transfer_functions

        freqs = np.linspace(0.0, 20.0, 401)
        H = 30.0
        vs_soil = 200.0
        rho_soil = 1900.0
        d_soil = 0.04
        vs_rock = 760.0
        rho_rock = 2400.0
        d_rock = 0.005

        omega = 2.0 * np.pi * freqs
        vs_s_star = vs_soil * np.sqrt(1.0 + 2j * d_soil)
        vs_r_star = vs_rock * np.sqrt(1.0 + 2j * d_rock)
        k_star = omega / vs_s_star
        alpha_star = (rho_soil * vs_s_star) / (rho_rock * vs_r_star)
        expected = 1.0 / (np.cos(k_star * H) + 1j * alpha_star * np.sin(k_star * H))

        n_sub = 30
        h_surf, _ = compute_layer_transfer_functions(
            freqs_hz=freqs,
            thicknesses_m=np.full(n_sub, H / n_sub),
            vs_mps=np.full(n_sub, vs_soil),
            densities_kg_m3=np.full(n_sub, rho_soil),
            damping_decimal=np.full(n_sub, d_soil),
            vs_rock_mps=vs_rock,
            rho_rock_kg_m3=rho_rock,
            damping_rock_decimal=d_rock,
        )
        np.testing.assert_allclose(h_surf, expected, rtol=1e-10, atol=1e-10)

    def test_causal_wave_propagation_travel_time(self):
        """Verify causal arrival time t0 + H/Vs in time-domain FFT propagation."""
        from src.site_response import propagate_linear_1d

        dt = 0.005
        n = 1000
        t = np.arange(n) * dt
        t0 = 1.0
        # Ricker-like wavelet centered at t0 = 1.0 s
        f_p = 8.0
        tau = t - t0
        pulse = (1.0 - 2.0 * (np.pi * f_p * tau) ** 2) * np.exp(-(np.pi * f_p * tau) ** 2)

        H = 30.0
        vs = 150.0  # One-way travel time H/Vs = 0.20 s
        n_sub = 10
        acc_surf, strain_pct = propagate_linear_1d(
            acc_rock_g=pulse,
            dt=dt,
            thicknesses_m=np.full(n_sub, H / n_sub),
            vs_mps=np.full(n_sub, vs),
            densities_kg_m3=np.full(n_sub, 1900.0),
            damping_decimal=np.full(n_sub, 0.02),
            vs_rock_mps=None,
        )
        assert acc_surf.shape == (n,)
        assert strain_pct.shape == (n_sub, n)
        # First arrival peak at surface must be near t0 + H/Vs = 1.20 s (never t0 - 0.20 = 0.80 s)
        t_peak = t[int(np.argmax(np.abs(acc_surf)))]
        assert abs(t_peak - (t0 + H / vs)) < 0.03, f"Expected causal peak near 1.20 s, got {t_peak:.3f} s"
        # Strain increases with depth toward base
        max_strain_per_layer = np.max(np.abs(strain_pct), axis=1)
        assert max_strain_per_layer[-1] > max_strain_per_layer[0]

    def test_nigam_jennings_response_spectrum_physics(self):
        """Verify 5%-damped elastic response spectrum S_a(T) against exact SDOF limits."""
        from src.site_response import compute_response_spectrum

        dt = 0.005
        t = np.arange(0.0, 20.0, dt)
        # Steady-state harmonic excitation at f_target = 2.0 Hz (T = 0.5 s), amp = 0.10 g
        f_exc = 2.0
        amp_g = 0.10
        # Ramp up smoothly to avoid transient overshoot distorting steady-state peak
        ramp = np.minimum(t / 3.0, 1.0)
        acc_harm = amp_g * ramp * np.sin(2.0 * np.pi * f_exc * t)

        periods = np.array([0.005, 0.25, 0.50, 1.0, 2.5])
        sa_periods, sa_g = compute_response_spectrum(acc_harm, dt=dt, periods_s=periods, damping_decimal=0.05)

        np.testing.assert_allclose(sa_periods, periods)
        # Rigid limit (T -> 0): Sa(0.005 s) == PGA = 0.10 g within 2%
        assert abs(sa_g[0] - amp_g) / amp_g < 0.02
        # Resonant steady-state peak at T = 0.5 s, zeta = 0.05: PSA -> A0 / (2*zeta) = 1.0 g
        assert abs(sa_g[2] - amp_g / (2.0 * 0.05)) < 0.08, f"Expected ~1.0g at resonance, got {sa_g[2]:.4f}g"
        # Long-period attenuation: Sa(2.5 s) < amp_g
        assert sa_g[-1] < amp_g

    def test_broadband_rock_motions_deterministic_and_scaled(self):
        """Verify synthetic broadband rock motions are deterministic, zero-mean, and scaled exactly."""
        from src.site_response import generate_broadband_rock_motions

        motions_a = generate_broadband_rock_motions(pga_levels_g=(0.10, 0.25, 0.40))
        motions_b = generate_broadband_rock_motions(pga_levels_g=(0.10, 0.25, 0.40))
        assert len(motions_a) == 3

        for name, m_dict in motions_a.items():
            assert abs(np.mean(m_dict["base_acc_g"])) < 1e-6
            for pga in (0.10, 0.25, 0.40):
                acc = m_dict["scaled"][pga]
                np.testing.assert_allclose(acc, motions_b[name]["scaled"][pga])
                assert abs(np.max(np.abs(acc)) - pga) < 1e-10
                assert abs(acc[0]) < 1e-6 and abs(acc[-1]) < 1e-6

    def test_equivalent_linear_sra_linear_limit_and_nonlinear_softening(self):
        """Verify equivalent-linear solver reduces to linear limit and flags strain exceedance."""
        from src.site_response import (
            generate_broadband_rock_motions,
            propagate_linear_1d,
            run_equivalent_linear_sra,
        )

        motions = generate_broadband_rock_motions(pga_levels_g=(0.10, 0.40))
        first_motion = next(iter(motions.values()))
        dt = first_motion["dt"]
        acc_010 = first_motion["scaled"][0.10]
        acc_040 = first_motion["scaled"][0.40]

        strains_grid = np.array([1e-4, 1e-3, 1e-2, 1e-1, 0.4])
        # Constant linear curve: G/Gmax = 1.0, D = 3.0% everywhere
        res_lin = run_equivalent_linear_sra(
            acc_rock_g=acc_010,
            dt=dt,
            gmax_MPa=90.0,
            density_Mg_m3=2.0,
            curve_strains_pct=strains_grid,
            curve_gg=np.ones_like(strains_grid),
            curve_d_pct=np.full_like(strains_grid, 3.0),
            profile_height_m=30.0,
            n_sublayers=15,
            vs_rock_mps=760.0,
        )
        assert res_lin["converged"] is True
        assert res_lin["n_iter"] <= 2

        vs_lin = np.sqrt(90.0e6 / 2000.0)
        acc_exact_lin, _ = propagate_linear_1d(
            acc_rock_g=acc_010,
            dt=dt,
            thicknesses_m=np.full(15, 2.0),
            vs_mps=np.full(15, vs_lin),
            densities_kg_m3=np.full(15, 2000.0),
            damping_decimal=np.full(15, 0.03),
            vs_rock_mps=760.0,
        )
        np.testing.assert_allclose(res_lin["acc_surface_g"], acc_exact_lin, rtol=1e-10, atol=1e-10)

        # Nonlinear hyperbolic curve: softer clay under 0.40g induces larger strain and lower G/Gmax
        gg_nl = 1.0 / (1.0 + (strains_grid / 0.04) ** 0.9)
        d_nl = 1.5 + 18.0 * (1.0 - gg_nl)
        res_nl_low = run_equivalent_linear_sra(
            acc_rock_g=acc_010, dt=dt, gmax_MPa=60.0, density_Mg_m3=1.9,
            curve_strains_pct=strains_grid, curve_gg=gg_nl, curve_d_pct=d_nl,
        )
        res_nl_high = run_equivalent_linear_sra(
            acc_rock_g=acc_040, dt=dt, gmax_MPa=60.0, density_Mg_m3=1.9,
            curve_strains_pct=strains_grid, curve_gg=gg_nl, curve_d_pct=d_nl,
        )
        assert res_nl_low["converged"] and res_nl_high["converged"]
        assert res_nl_high["max_eff_strain_pct"] > res_nl_low["max_eff_strain_pct"]
        assert np.min(res_nl_high["final_gg_profile"]) < np.min(res_nl_low["final_gg_profile"])

        # Strain cap / exceedance flag triggers when curve terminates below induced strain
        short_strains = np.array([1e-4, 1e-3, 1e-2])
        res_capped = run_equivalent_linear_sra(
            acc_rock_g=acc_040, dt=dt, gmax_MPa=60.0, density_Mg_m3=1.9,
            curve_strains_pct=short_strains, curve_gg=np.array([1.0, 0.97, 0.75]), curve_d_pct=np.array([1.5, 2.0, 5.0]),
        )
        assert res_capped["exceeds_measured_strain"] is True

    def test_select_representative_profiles_diversity(self, cleaned_dataset):
        """Verify 6 diverse OOF profiles are selected from the >=0.35% strain cohort across PI and stiffness."""
        from src.site_response import select_representative_profiles

        selected = select_representative_profiles(cleaned_dataset, n_profiles=6)
        assert len(selected) == 6
        assert len(set(selected)) == 6

        gkf = GroupKFold(n_splits=5)
        fold_map = {}
        for fold, (_, va) in enumerate(gkf.split(cleaned_dataset, groups=cleaned_dataset["Specimen_ID"].values), start=1):
            for sp in cleaned_dataset.iloc[va]["Specimen_ID"].unique():
                fold_map[sp] = fold

        sub = cleaned_dataset[cleaned_dataset["Specimen_ID"].isin(selected)]
        stats = sub.groupby("Specimen_ID").agg(
            PI=("PI_pct", "first"),
            Gmax=("Gmax_MPa", "first"),
            g_min=("Shear_Strain_pct", "min"),
            g_max=("Shear_Strain_pct", "max"),
        )
        assert (stats["g_min"] <= 0.0002).all()
        assert (stats["g_max"] >= 0.35).all()
        assert stats["PI"].max() - stats["PI"].min() >= 25.0
        assert stats["Gmax"].max() / stats["Gmax"].min() >= 2.0
        assert len({fold_map[sp] for sp in selected}) >= 4

    def test_propagate_cqr_envelope_bounds_invariant(self):
        """Verify 4-corner CQR propagation encloses point Sa(T) and collapses when bounds are tight."""
        from src.site_response import generate_broadband_rock_motions, propagate_cqr_envelope

        motions = generate_broadband_rock_motions(pga_levels_g=(0.25,))
        m = next(iter(motions.values()))
        acc = m["scaled"][0.25]
        dt = m["dt"]
        periods = np.geomspace(0.05, 3.0, 25)
        strains = np.array([1e-4, 1e-3, 1e-2, 1e-1, 0.5])

        gg_pt = 1.0 / (1.0 + (strains / 0.04) ** 0.9)
        d_pt = 1.5 + 16.0 * (1.0 - gg_pt)
        gg_lo = np.clip(gg_pt - np.array([0.005, 0.02, 0.06, 0.08, 0.06]), 0.01, 1.0)
        gg_hi = np.clip(gg_pt + np.array([0.005, 0.02, 0.06, 0.08, 0.06]), 0.01, 1.0)
        d_lo = np.maximum(d_pt - np.array([0.5, 0.8, 1.5, 2.5, 3.0]), 0.1)
        d_hi = d_pt + np.array([0.5, 0.8, 1.5, 2.5, 3.0])

        env = propagate_cqr_envelope(
            acc_rock_g=acc, dt=dt, gmax_MPa=100.0, density_Mg_m3=2.0,
            curve_strains_pct=strains,
            gg_point=gg_pt, d_point_pct=d_pt,
            gg_ci_lower=gg_lo, gg_ci_upper=gg_hi,
            d_ci_lower=d_lo, d_ci_upper=d_hi,
            periods_s=periods,
        )
        assert np.all(env["sa_cqr_lower_g"] > 0.0)
        assert np.all(env["sa_cqr_lower_g"] <= env["sa_point_g"] + 1e-12)
        assert np.all(env["sa_point_g"] <= env["sa_cqr_upper_g"] + 1e-12)
        assert env["pga_cqr_lower_g"] <= env["pga_point_g"] <= env["pga_cqr_upper_g"]
        assert np.mean(env["sa_cqr_upper_g"] - env["sa_cqr_lower_g"]) > 0.01

        # Zero-width CQR intervals collapse identically to the point spectrum
        env_tight = propagate_cqr_envelope(
            acc_rock_g=acc, dt=dt, gmax_MPa=100.0, density_Mg_m3=2.0,
            curve_strains_pct=strains,
            gg_point=gg_pt, d_point_pct=d_pt,
            gg_ci_lower=gg_pt, gg_ci_upper=gg_pt,
            d_ci_lower=d_pt, d_ci_upper=d_pt,
            periods_s=periods,
        )
        np.testing.assert_allclose(env_tight["sa_cqr_lower_g"], env_tight["sa_point_g"], rtol=1e-12)
        np.testing.assert_allclose(env_tight["sa_cqr_upper_g"], env_tight["sa_point_g"], rtol=1e-12)

    def test_run_site_response_benchmark_on_sharif_oof(self, sharif_dataset):
        """Verify end-to-end OOF benchmark pipeline produces consistent case and summary tables."""
        from src.site_response import run_site_response_benchmark

        specs = list(sharif_dataset["Specimen_ID"].unique()[:2])
        case_df, summary_df, payload = run_site_response_benchmark(
            df=sharif_dataset,
            specimen_ids=specs,
            pga_levels_g=(0.10, 0.25),
            n_splits=2,
            max_motions=1,
        )
        assert len(case_df) == 2 * 1 * 2
        assert "Overall (All Intensities)" in set(summary_df["Intensity_Level"].values)
        overall = summary_df[summary_df["Intensity_Level"] == "Overall (All Intensities)"].iloc[0]
        expected_pga_red = (overall["Darendeli_PGA_MAE_g"] - overall["VirtualRC_PGA_MAE_g"]) / overall["Darendeli_PGA_MAE_g"] * 100.0
        assert abs(overall["PGA_MAE_Reduction_pct"] - expected_pga_red) < 0.05
        assert 0.0 <= overall["CQR_Sa_Coverage_pct"] <= 100.0
        assert "periods_s" in payload

    def test_site_response_export_and_plot_helpers(self, tmp_path, sharif_dataset):
        """Verify CSV, Markdown, and 300-DPI figure exports run cleanly to a target directory."""
        from src.site_response import (
            export_site_response_results,
            plot_site_response_spectra,
            run_site_response_benchmark,
        )

        specs = list(sharif_dataset["Specimen_ID"].unique()[:2])
        case_df, summary_df, payload = run_site_response_benchmark(
            df=sharif_dataset,
            specimen_ids=specs,
            pga_levels_g=(0.10, 0.25),
            n_splits=2,
            max_motions=1,
        )
        out_dir = str(tmp_path)
        csv_path, md_path = export_site_response_results(case_df, summary_df, payload, output_dir=out_dir)
        fig_path = plot_site_response_spectra(case_df, summary_df, payload, output_dir=out_dir)

        assert os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
        assert os.path.exists(md_path) and os.path.getsize(md_path) > 0
        assert os.path.exists(fig_path) and os.path.getsize(fig_path) > 10000

        loaded_summary = pd.read_csv(csv_path)
        assert "Overall (All Intensities)" in set(loaded_summary["Intensity_Level"].values)

    def test_site_response_results_artifacts_integrity(self):
        """Verify final downstream SRA benchmark outputs exist and reflect Virtual-RC improvement."""
        required = [
            "results/site_response_error_summary.csv",
            "results/site_response_error_summary.md",
            "results/site_response_spectra_comparison.png",
        ]
        for path in required:
            assert os.path.exists(path), f"Missing required site response artifact: {path}"

        df_sum = pd.read_csv("results/site_response_error_summary.csv")
        expected_levels = {
            "PGA_rock = 0.10g",
            "PGA_rock = 0.25g",
            "PGA_rock = 0.40g",
            "Overall (All Intensities)",
        }
        assert expected_levels.issubset(set(df_sum["Intensity_Level"].values))
        overall = df_sum[df_sum["Intensity_Level"] == "Overall (All Intensities)"].iloc[0]
        assert int(overall["N_Cases"]) == 54
        assert overall["PGA_MAE_Reduction_pct"] > 0.0
        assert overall["Sa_MAE_Reduction_pct"] > 0.0
        assert overall["CQR_Sa_Coverage_pct"] >= 80.0


class TestPhase1ScientificFixes:
    """TDD regression tests for Phase 1 fixes (FAR-5, FAR-12, FAR-13, FAR-14, FAR-15)."""

    def test_far5_disjoint_uq_calibration_and_split_roles(self, sharif_dataset):
        """FAR-5: Default run_cross_validation isolates Train/Cal/Test UQ groups and logs diagnostic separately."""
        from src.evaluate import run_cross_validation

        # 1. Standard Specimen_ID grouping (4 folds -> 4 disjoint groups)
        _, preds, _ = run_cross_validation(
            sharif_dataset,
            n_splits=4,
            models_to_run=["catboost", "lightgbm", "extratrees", "ensemble"],
            compute_cqr=True,
            compute_shap=False,
        )
        assert "uq_split_roles" in preds
        roles_df = preds["uq_split_roles"]
        assert set(roles_df["Split_Role"].unique()) == {"train", "calibration", "test"}
        for fold, sub in roles_df.groupby("Fold"):
            tr_g = set(sub.loc[sub["Split_Role"] == "train", "Group_ID"])
            cal_g = set(sub.loc[sub["Split_Role"] == "calibration", "Group_ID"])
            te_g = set(sub.loc[sub["Split_Role"] == "test", "Group_ID"])
            assert len(tr_g & cal_g) == 0, f"Fold {fold}: train/cal overlap"
            assert len(cal_g & te_g) == 0, f"Fold {fold}: cal/test overlap"
            assert len(tr_g & te_g) == 0, f"Fold {fold}: train/test overlap"

        assert "uq_diagnostic_pooled_oof" in preds
        assert preds["uq_diagnostic_pooled_oof"]["is_diagnostic_only"] is True

        # 2. Stronger uq_groups (e.g., synthetic multi-specimen Site labels) enforces zero site overlap
        specs = sorted(sharif_dataset["Specimen_ID"].unique())
        site_map = {sp: f"Site_{i // 2}" for i, sp in enumerate(specs)}
        uq_sites = sharif_dataset["Specimen_ID"].map(site_map).values
        _, preds_site, _ = run_cross_validation(
            sharif_dataset,
            n_splits=4,
            models_to_run=["catboost", "lightgbm", "extratrees", "ensemble"],
            uq_groups=uq_sites,
            compute_cqr=True,
            compute_shap=False,
        )
        site_roles = preds_site["uq_split_roles"]
        for fold, sub in site_roles.groupby("Fold"):
            tr_s = set(sub.loc[sub["Split_Role"] == "train", "UQ_Group_ID"])
            cal_s = set(sub.loc[sub["Split_Role"] == "calibration", "UQ_Group_ID"])
            te_s = set(sub.loc[sub["Split_Role"] == "test", "UQ_Group_ID"])
            assert len(tr_s & cal_s) == 0
            assert len(cal_s & te_s) == 0
            assert len(tr_s & te_s) == 0

    def test_far12_sra_convergence_exceedance_policies_and_diagnostics(self, tmp_path, sharif_dataset):
        """FAR-12: SRA persists per-case diagnostics, enforces policies, and stratifies converged/in-domain rows."""
        from src.site_response import export_site_response_results, run_site_response_benchmark

        specs = list(sharif_dataset["Specimen_ID"].unique()[:2])
        with pytest.raises(ValueError):
            run_site_response_benchmark(
                df=sharif_dataset, specimen_ids=specs, n_splits=2, max_motions=1,
                non_convergence_policy="ignore_bad",
            )
        with pytest.raises(ValueError):
            run_site_response_benchmark(
                df=sharif_dataset, specimen_ids=specs, n_splits=2, max_motions=1,
                exceedance_policy="ignore_bad",
            )

        # Force non-convergence with max_iter=1, tol=1e-12 on nonlinear shaking
        with pytest.raises(RuntimeError):
            run_site_response_benchmark(
                df=sharif_dataset,
                specimen_ids=specs,
                pga_levels_g=(0.40,),
                n_splits=2,
                max_motions=1,
                non_convergence_policy="raise",
                sra_solver_kwargs={"max_iter": 1, "tol": 1e-12},
            )

        # Truncate lab curves to max strain 0.01% so 0.40g triggers strain exceedance
        short_df = sharif_dataset[sharif_dataset["Shear_Strain_pct"] <= 0.015].copy().reset_index(drop=True)
        short_specs = list(short_df["Specimen_ID"].unique()[:2])
        with pytest.raises(RuntimeError):
            run_site_response_benchmark(
                df=short_df,
                specimen_ids=short_specs,
                pga_levels_g=(0.40,),
                n_splits=2,
                max_motions=1,
                exceedance_policy="raise",
            )

        case_df, summary_df, payload = run_site_response_benchmark(
            df=short_df,
            specimen_ids=short_specs,
            pga_levels_g=(0.05, 0.40),
            n_splits=2,
            max_motions=1,
            exceedance_policy="exclude",
        )
        for col in [
            "GT_Converged", "GT_N_Iter", "GT_Max_Rel_Err",
            "Dar_Converged", "Dar_N_Iter", "Dar_Max_Rel_Err",
            "VRC_Point_Converged", "VRC_Point_N_Iter", "VRC_Point_Max_Rel_Err",
            "VRC_Max_Corner_N_Iter", "VRC_Max_Corner_Rel_Err",
            "Exceeds_Lab_Strain_Dar", "Any_Exceeds_Lab_Strain", "Included_In_Primary_Summary",
        ]:
            assert col in case_df.columns, f"Missing diagnostic column: {col}"

        assert case_df["Any_Exceeds_Lab_Strain"].any()
        assert (~case_df["Included_In_Primary_Summary"]).any()
        assert "Converged & In-Domain (<= Lab Max Strain)" in set(summary_df["Intensity_Level"].values)
        assert "Converged Only (All Models)" in set(summary_df["Intensity_Level"].values)

        export_site_response_results(case_df, summary_df, payload, output_dir=str(tmp_path))
        diag_csv = os.path.join(str(tmp_path), "site_response_case_diagnostics.csv")
        assert os.path.exists(diag_csv) and os.path.getsize(diag_csv) > 0
        diag_loaded = pd.read_csv(diag_csv)
        assert len(diag_loaded) == len(case_df)

    def test_far13_sra_interior_envelope_resonance_and_framing(self):
        """FAR-13: Quantifies interior-curve overshoot above 4-corner box and frames deterministic sensitivity."""
        from src.site_response import (
            generate_broadband_rock_motions,
            propagate_cqr_envelope,
            validate_sra_envelope_interior_and_resonance,
        )

        motions = generate_broadband_rock_motions(pga_levels_g=(0.25,))
        m = motions["GM1_HighFreq_Crustal"]
        acc, dt = m["scaled"][0.25], m["dt"]
        periods = np.geomspace(0.05, 3.0, 50)
        strains = np.array([1e-4, 1e-3, 1e-2, 1e-1, 0.5])

        gg_pt = 1.0 / (1.0 + (strains / 0.04) ** 0.9)
        d_pt = 1.5 + 16.0 * (1.0 - gg_pt)
        gg_lo = np.clip(gg_pt - np.array([0.005, 0.03, 0.10, 0.12, 0.08]), 0.01, 1.0)
        gg_hi = np.clip(gg_pt + np.array([0.005, 0.03, 0.10, 0.12, 0.08]), 0.01, 1.0)
        d_lo = np.maximum(d_pt - np.array([0.5, 1.0, 2.0, 3.5, 4.0]), 0.1)
        d_hi = d_pt + np.array([0.5, 1.0, 2.0, 3.5, 4.0])

        env = propagate_cqr_envelope(
            acc_rock_g=acc, dt=dt, gmax_MPa=100.0, density_Mg_m3=2.0,
            curve_strains_pct=strains,
            gg_point=gg_pt, d_point_pct=d_pt,
            gg_ci_lower=gg_lo, gg_ci_upper=gg_hi,
            d_ci_lower=d_lo, d_ci_upper=d_hi,
            periods_s=periods,
        )
        assert "Deterministic Sensitivity" in env["envelope_type"]

        val = validate_sra_envelope_interior_and_resonance(
            acc_rock_g=acc, dt=dt, gmax_MPa=100.0, density_Mg_m3=2.0,
            curve_strains_pct=strains,
            gg_ci_lower=gg_lo, gg_ci_upper=gg_hi,
            d_ci_lower=d_lo, d_ci_upper=d_hi,
            env_4corner=env,
            n_gg_levels=7,
            n_d_levels=3,
        )
        assert val["max_interior_overshoot_g"] > 0.05
        assert val["interior_sa_inclusion_rate_pct"] < 100.0
        assert val["resonance_period_spread_s"] >= 0.0
        assert np.all(val["sa_interior_aug_upper_g"] >= env["sa_cqr_upper_g"] - 1e-12)
        assert np.all(val["sa_interior_aug_lower_g"] <= env["sa_cqr_lower_g"] + 1e-12)

    def test_far14_lab_gmax_anchoring_sensitivity(self, tmp_path, sharif_dataset):
        """FAR-14: Anchored modulus sensitivity quantifies degradation under Gmax/Vs anchoring uncertainty."""
        from src.evaluate import run_gmax_anchoring_sensitivity
        from src.physics_baseline import DarendeliModel

        dar = DarendeliModel()
        dar_gg = dar.predict_modulus_reduction(
            sharif_dataset["Shear_Strain_pct"].values,
            sharif_dataset["PI_pct"].values,
            sharif_dataset["Confining_Pressure_kPa"].values,
            OCR=sharif_dataset["OCR"].values,
        )
        # Use near-exact curve with mild noise as mock surrogate
        rng = np.random.RandomState(42)
        vrc_gg = np.clip(sharif_dataset["G_Gmax"].values + rng.normal(0.0, 0.01, len(sharif_dataset)), 0.01, 1.0)

        sens_df = run_gmax_anchoring_sensitivity(
            sharif_dataset,
            pred_gg_vrc=vrc_gg,
            pred_gg_dar=dar_gg,
            output_dir=str(tmp_path),
            n_mc=20,
        )
        csv_p = os.path.join(str(tmp_path), "gmax_anchoring_sensitivity.csv")
        md_p = os.path.join(str(tmp_path), "gmax_anchoring_sensitivity.md")
        assert os.path.exists(csv_p) and os.path.exists(md_p)

        vrc_rows = sens_df[sens_df["Model"] == "Physics-Constrained Ensemble"].sort_values("Gmax_Perturbation_Std_pct")
        assert (vrc_rows["Anchoring_Condition"].str.contains("Lab Gmax")).any()
        assert vrc_rows.iloc[-1]["G_Anchored_MAE_MPa"] > vrc_rows.iloc[0]["G_Anchored_MAE_MPa"]
        assert vrc_rows.iloc[-1]["G_Anchored_R2"] < vrc_rows.iloc[0]["G_Anchored_R2"]

    def test_far15_dense_stress_crossover_audit_and_applicability_warning(self, sharif_dataset):
        """FAR-15: Applicability check warns for sigma'_0 < 100 kPa and dense audit computes crossovers dynamically."""
        from src.surrogate_rc import assess_damping_stress_applicability
        from src.physical_audit import run_dense_stress_crossover_audit

        ok_info = assess_damping_stress_applicability(np.array([100.0, 200.0, 400.0]))
        assert ok_info["in_strict_monotonic_domain"] is True
        assert ok_info["n_low_stress_points"] == 0

        low_info = assess_damping_stress_applicability(np.array([45.0, 75.0, 150.0]))
        assert low_info["in_strict_monotonic_domain"] is False
        assert low_info["n_low_stress_points"] == 2
        assert "100" in low_info["warning_message"]

        audit_res = run_dense_stress_crossover_audit(
            sharif_dataset,
            s0_grid=[50.0, 75.0, 100.0, 200.0, 400.0],
            audit_strains=[0.02, 0.05, 0.10],
            n_site_folds=2,
            groups=sharif_dataset["Specimen_ID"].values,
        )
        assert "dense_sweep_df" in audit_res
        assert "cv_crossover_df" in audit_res
        assert "constraint_ablation_df" in audit_res
        assert set(["baseline", "stress_monotone"]).issubset(set(audit_res["constraint_ablation_df"]["Config"]))


class TestPhase2PipelineAndDataLoaderFixes:
    """Regression tests for Phase 2 fixes (FAR-6, FAR-7, FAR-10)."""

    def test_far6_ensemble_dependency_expansion_and_validation(self, sharif_dataset):
        """FAR-6: ensemble-only/partial models_to_run expand dependencies cleanly and reject invalid inputs."""
        from src.evaluate import run_cross_validation

        with pytest.raises(ValueError):
            run_cross_validation(sharif_dataset, n_splits=2, models_to_run=[], compute_cqr=False, compute_shap=False)
        with pytest.raises(ValueError):
            run_cross_validation(
                sharif_dataset, n_splits=2, models_to_run=["invalid_model"], compute_cqr=False, compute_shap=False
            )

        m_ens, p_ens, _ = run_cross_validation(
            sharif_dataset,
            n_splits=2,
            models_to_run=["ensemble"],
            compute_cqr=True,
            compute_shap=False,
        )
        m_full, p_full, _ = run_cross_validation(
            sharif_dataset,
            n_splits=2,
            models_to_run=["catboost", "lightgbm", "extratrees", "ensemble"],
            compute_cqr=True,
            compute_shap=False,
        )

        assert m_ens["Model"].tolist() == ["Physics-Constrained Ensemble"]
        assert np.all(p_ens["ensemble"]["gg"] > 0.0)
        np.testing.assert_allclose(p_ens["ensemble"]["gg"], p_full["ensemble"]["gg"], atol=1e-12)
        np.testing.assert_allclose(p_ens["ensemble"]["d"], p_full["ensemble"]["d"], atol=1e-12)
        np.testing.assert_allclose(p_ens["ensemble"]["g_anchored"], p_full["ensemble"]["g_anchored"], atol=1e-12)
        np.testing.assert_allclose(p_ens["ensemble"]["cqr_gg_ci_lower"], p_full["ensemble"]["cqr_gg_ci_lower"], atol=1e-12)
        np.testing.assert_allclose(p_ens["ensemble"]["cqr_gg_ci_upper"], p_full["ensemble"]["cqr_gg_ci_upper"], atol=1e-12)

        row_ens = m_ens.iloc[0]
        row_full = m_full[m_full["Model"] == "Physics-Constrained Ensemble"].iloc[0]
        assert float(row_ens["G_Gmax_MAE"]) == pytest.approx(float(row_full["G_Gmax_MAE"]))
        assert float(row_ens["D_MAE_pct"]) == pytest.approx(float(row_full["D_MAE_pct"]))

        # Partial subset including catboost + ensemble must also execute lightgbm & extratrees
        _, p_part, _ = run_cross_validation(
            sharif_dataset,
            n_splits=2,
            models_to_run=["catboost", "ensemble"],
            compute_cqr=False,
            compute_shap=False,
        )
        np.testing.assert_allclose(p_part["ensemble"]["gg"], p_full["ensemble"]["gg"], atol=1e-12)

        # Single non-ensemble model should not leave unexecuted zero-arrays for ensemble in preds
        m_cb, p_cb, _ = run_cross_validation(
            sharif_dataset,
            n_splits=2,
            models_to_run=["catboost"],
            compute_cqr=False,
            compute_shap=False,
        )
        assert m_cb["Model"].tolist() == ["CatBoost (Monotonic)"]
        assert "ensemble" not in p_cb

    def test_far7_missing_custom_data_path_no_silent_fallback_and_cli_fail(self, tmp_path):
        """FAR-7: Missing custom data_path raises FileNotFoundError cleanly without writing fallback CSV."""
        import subprocess
        import sys

        missing_csv = tmp_path / "missing_custom_dataset.csv"
        assert not missing_csv.exists()

        with pytest.raises(FileNotFoundError):
            load_clean_data(data_path=str(missing_csv))
        assert not missing_csv.exists(), "load_clean_data must not create missing custom path via fallback"

        # CLI --custom-data must exit non-zero and not materialize the missing file
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.evaluate",
                "--custom-data",
                str(missing_csv),
                "--skip-loso",
                "--skip-audit",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert not missing_csv.exists()

    def test_far10_row_order_independent_gmax_and_csv_validation(self, tmp_path):
        """FAR-10: Shared strain-sorted Gmax/G_Gmax normalization + strict CSV validation & edge cases."""
        from src.data_loader import LEGACY_CORE_SCHEMA, recompute_gmax_definition

        # 1. Row-order invariance when Gmax_MPa / G_Gmax omitted (legacy CSV template)
        base_df = pd.DataFrame({
            "Specimen_ID": ["S1"] * 5 + ["S2"] * 4,
            "Soil_Type": ["CL"] * 5 + ["CH"] * 4,
            "Density_Mg_m3": [1.95] * 5 + [1.85] * 4,
            "Void_Ratio": [0.65] * 5 + [0.85] * 4,
            "PI_pct": [20.0] * 5 + [42.0] * 4,
            "Confining_Pressure_kPa": [150.0] * 5 + [250.0] * 4,
            "Shear_Strain_pct": [0.0001, 0.0003, 0.001, 0.01, 0.1, 0.0002, 0.0008, 0.02, 0.2],
            "Shear_Modulus_MPa": [100.0, 105.0, 98.0, 65.0, 25.0, 60.0, 58.0, 35.0, 14.0],
            "Damping_Ratio_pct": [np.nan, 1.4, 1.9, 5.2, 11.5, 2.1, 2.4, 7.8, 13.0],
        })
        p_ord = tmp_path / "ordered.csv"
        p_shuf = tmp_path / "shuffled.csv"
        base_df.to_csv(p_ord, index=False)
        base_df.sample(frac=1.0, random_state=7).to_csv(p_shuf, index=False)

        loaded_ord = load_clean_data(str(p_ord))
        loaded_shuf = load_clean_data(str(p_shuf))
        pd.testing.assert_frame_equal(loaded_ord, loaded_shuf)

        expected_norm = recompute_gmax_definition(base_df, definition="first3_max")
        np.testing.assert_allclose(loaded_ord["Gmax_MPa"].values, expected_norm["Gmax_MPa"].values)
        np.testing.assert_allclose(loaded_ord["G_Gmax"].values, expected_norm["G_Gmax"].values)
        # Small-strain missing damping on S1@0.0001 backfilled from S1@0.0003 (1.4%) and flagged False
        assert loaded_ord.loc[0, "Damping_Ratio_pct"] == pytest.approx(1.4)
        assert loaded_ord.loc[0, "D_is_measured"] == False  # noqa: E712
        assert int(loaded_ord["D_is_measured"].sum()) == 8

        # 2. Empty CSV raises ValueError
        empty_csv = tmp_path / "empty.csv"
        base_df.iloc[0:0].to_csv(empty_csv, index=False)
        with pytest.raises(ValueError, match="empty"):
            load_clean_data(str(empty_csv))

        # 3. Missing column raises ValueError
        missing_col_csv = tmp_path / "missing_col.csv"
        base_df.drop(columns=["Shear_Strain_pct"]).to_csv(missing_col_csv, index=False)
        with pytest.raises(ValueError, match="missing required columns"):
            load_clean_data(str(missing_col_csv))

        # 4. Non-finite / non-physical inputs raise ValueError
        bad_inf = base_df.copy()
        bad_inf.loc[1, "Shear_Modulus_MPa"] = np.inf
        p_inf = tmp_path / "bad_inf.csv"
        bad_inf.to_csv(p_inf, index=False)
        with pytest.raises(ValueError, match="non-finite"):
            load_clean_data(str(p_inf))

        bad_neg = base_df.copy()
        bad_neg.loc[2, "Shear_Strain_pct"] = -0.01
        p_neg = tmp_path / "bad_neg.csv"
        bad_neg.to_csv(p_neg, index=False)
        with pytest.raises(ValueError):
            load_clean_data(str(p_neg))

        bad_ocr = base_df.copy()
        bad_ocr["OCR"] = 0.5
        p_ocr = tmp_path / "bad_ocr.csv"
        bad_ocr.to_csv(p_ocr, index=False)
        with pytest.raises(ValueError, match="OCR"):
            load_clean_data(str(p_ocr))

        # 5. Inconsistent specimen metadata raises ValueError
        bad_meta = base_df.copy()
        bad_meta.loc[1, "PI_pct"] = 35.0  # conflicts with S1 PI_pct=20.0
        p_meta = tmp_path / "bad_meta.csv"
        bad_meta.to_csv(p_meta, index=False)
        with pytest.raises(ValueError, match="Inconsistent specimen metadata"):
            load_clean_data(str(p_meta))

        bad_soil = base_df.copy()
        bad_soil.loc[1, "Soil_Type"] = "CH"  # conflicts with S1 CL
        p_soil = tmp_path / "bad_soil.csv"
        bad_soil.to_csv(p_soil, index=False)
        with pytest.raises(ValueError, match="Inconsistent Soil_Type"):
            load_clean_data(str(p_soil))

        # 6. Completely missing damping (cannot backfill) raises ValueError
        no_damp = base_df.copy()
        no_damp.loc[no_damp["Specimen_ID"] == "S2", "Damping_Ratio_pct"] = np.nan
        p_nod = tmp_path / "no_damp.csv"
        no_damp.to_csv(p_nod, index=False)
        with pytest.raises(ValueError, match="backfilled"):
            load_clean_data(str(p_nod))

        # 7. String 'False' in D_is_measured parses as boolean False (not True)
        str_flag = loaded_ord.copy()
        str_flag["D_is_measured"] = ["False"] + ["True"] * (len(str_flag) - 1)
        p_flag = tmp_path / "str_flag.csv"
        str_flag.to_csv(p_flag, index=False)
        loaded_flag = load_clean_data(str(p_flag))
        assert loaded_flag.loc[0, "D_is_measured"] == False  # noqa: E712
        assert int(loaded_flag["D_is_measured"].sum()) == len(str_flag) - 1


class TestPhase3ReproducibilityCIFixtureAndPINN:
    """Regression tests for Phase 3 fixes (FAR-8, FAR-9, FAR-11, FAR-16, FAR-17, FAR-18)."""

    def test_far8_dependencies_and_reproducibility_metadata(self, tmp_path, sharif_dataset):
        """FAR-8: Verify minimum sklearn/joblib constraints and rich dataset-hashed reproducibility metadata."""
        import json
        from joblib import Parallel, delayed
        from sklearn.metrics import root_mean_squared_error
        from src.data_loader import build_reproducibility_metadata

        assert callable(Parallel) and callable(delayed) and callable(root_mean_squared_error)

        with open("requirements.txt", "r", encoding="utf-8") as f:
            req_txt = f.read()
        assert "scikit-learn>=1.4.0" in req_txt
        assert "joblib>=" in req_txt

        assert os.path.exists("constraints.txt")
        with open("constraints.txt", "r", encoding="utf-8") as f:
            lock_txt = f.read()
        assert "scikit-learn==" in lock_txt and "joblib==" in lock_txt

        meta = build_reproducibility_metadata(
            df=sharif_dataset,
            cleaned_data_path="data/sharif_lab_template.csv",
            raw_archive_path="data/fixtures/sample_italian_clays.xlsx",
            seeds={"custom_seed": 123},
            run_config={"protocol": "unit_test"},
        )
        assert meta["dataset_hashes"]["cleaned_csv_sha256"] is not None
        assert meta["dataset_hashes"]["raw_archive_sha256"] is not None
        assert len(meta["dataset_hashes"]["dataframe_sha256"]) == 64
        assert meta["seeds"]["default_random_seed"] == 42
        assert meta["seeds"]["custom_seed"] == 123
        assert meta["run_config"]["protocol"] == "unit_test"
        assert meta["library_versions"]["joblib"] != "not_installed"
        assert meta["library_versions"]["scikit-learn"] != "not_installed"

        out_json = tmp_path / "run_metadata.json"
        out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        reloaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert reloaded["dataset_hashes"]["dataframe_sha256"] == meta["dataset_hashes"]["dataframe_sha256"]

    def test_far9_tracked_excel_fixture_extraction_and_site_metadata(self, tmp_path):
        """FAR-9: Tracked minimal Excel fixture validates extract_and_clean_italian_clays and site extraction on fresh clones."""
        from src.data_loader import extract_and_clean_italian_clays, load_specimen_site_metadata

        fixture_xlsx = "data/fixtures/sample_italian_clays.xlsx"
        assert os.path.exists(fixture_xlsx), f"Tracked Excel fixture missing: {fixture_xlsx}"

        out_csv = tmp_path / "cleaned_fixture.csv"
        cleaned = extract_and_clean_italian_clays(
            raw_path=fixture_xlsx,
            output_path=str(out_csv),
            save_csv=True,
        )
        assert os.path.exists(out_csv)
        assert list(cleaned.columns) == STANDARDIZED_SCHEMA
        # SPEC_004 had invalid PI='-' so only SPEC_001..003 survive (12 rows total)
        assert cleaned["Specimen_ID"].nunique() == 3
        assert len(cleaned) == 12
        assert int(cleaned["D_is_measured"].sum()) == 11
        # SPEC_001 small-strain missing D backfilled cleanly from 1.4%
        sp1 = cleaned[cleaned["Specimen_ID"] == "SPEC_001"].sort_values("Shear_Strain_pct")
        assert sp1.iloc[0]["D_is_measured"] == False  # noqa: E712
        assert sp1.iloc[0]["Damping_Ratio_pct"] == pytest.approx(1.4)
        assert sp1.iloc[0]["Gmax_MPa"] == pytest.approx(81.0)
        # SPEC_002 USCS='S?' (PI=55)->'CH', missing e0 imputed via phase relation = 2.7*(1.4)/1.8 - 1 = 1.1
        sp2 = cleaned[cleaned["Specimen_ID"] == "SPEC_002"].iloc[0]
        assert sp2["Soil_Type"] == "CH"
        assert sp2["Void_Ratio"] == pytest.approx(1.1, rel=1e-4)
        assert sp2["OCR"] == pytest.approx(2.0)

        meta_df = load_specimen_site_metadata(raw_path=fixture_xlsx)
        assert set(meta_df["Specimen_ID"]) == {"SPEC_001", "SPEC_002", "SPEC_003", "SPEC_004"}
        site_map = dict(zip(meta_df["Specimen_ID"], meta_df["Site"]))
        assert site_map["SPEC_001"] == "Site_Alpha"
        assert site_map["SPEC_002"] == "Site_Alpha"
        assert site_map["SPEC_003"] == "Site_Beta"

    def test_far11_fresh_tmp_path_pipeline_smoke_and_ci_artifacts(self, tmp_path, sharif_dataset):
        """FAR-11: CI workflow exists and end-to-end artifacts generate cleanly from scratch into tmp_path."""
        import json
        from src.audit_v2 import audit_gmax_definitions, export_reproducibility_artifacts
        from src.evaluate import (
            export_strain_regime_metrics,
            export_uq_comparison,
            run_catboost_monotonicity_ablation,
            run_cross_validation,
            run_gmax_anchoring_sensitivity,
        )

        assert os.path.exists(".github/workflows/ci.yml")
        ci_text = open(".github/workflows/ci.yml", "r", encoding="utf-8").read()
        assert "pytest -v -rs" in ci_text

        eval_dir = tmp_path / "eval_out"
        abl_df, _ = run_catboost_monotonicity_ablation(sharif_dataset, n_splits=2, output_dir=str(eval_dir))
        assert len(abl_df) == 5
        assert (eval_dir / "catboost_monotonicity_ablation.csv").exists()
        assert (eval_dir / "catboost_monotonicity_ablation.md").exists()

        _, preds, _ = run_cross_validation(
            sharif_dataset,
            n_splits=2,
            models_to_run=["baseline", "catboost", "lightgbm", "extratrees", "ensemble"],
            compute_cqr=True,
            compute_shap=False,
        )
        uq_df = export_uq_comparison(sharif_dataset, preds, output_dir=str(eval_dir))
        assert len(uq_df) > 0
        assert (eval_dir / "uq_comparison.csv").exists()
        assert (eval_dir / "uq_split_roles.csv").exists()
        assert (eval_dir / "uq_pooled_oof_diagnostic.csv").exists()

        reg_df = export_strain_regime_metrics(
            sharif_dataset,
            preds,
            models_to_run=["baseline", "ensemble"],
            output_dir=str(eval_dir),
        )
        assert len(reg_df) > 0 and (eval_dir / "strain_regime_metrics.csv").exists()

        sens_df = run_gmax_anchoring_sensitivity(
            sharif_dataset,
            pred_gg_vrc=preds["ensemble"]["gg"],
            pred_gg_dar=preds["baseline"]["gg"],
            output_dir=str(eval_dir),
            n_mc=5,
        )
        assert len(sens_df) > 0 and (eval_dir / "gmax_anchoring_sensitivity.csv").exists()

        # Fresh audit_v2 Step 1 smoke test into isolated tmp_path
        audit_dir = tmp_path / "audit_v2_fresh"
        specs = sorted(sharif_dataset["Specimen_ID"].unique())
        meta_syn = pd.DataFrame({
            "Specimen_ID": specs,
            "Site": [f"Site_{i}" for i in range(len(specs))],
            "Borehole": [f"BH_{i}" for i in range(len(specs))],
            "LAT": 44.0,
            "LONG": 10.0,
            "Test_Type": "RC",
        })
        audit_gmax_definitions(
            sharif_dataset,
            raw_archive_path=str(tmp_path / "nonexistent_archive.xlsx"),
            output_dir=str(audit_dir),
        )
        paths = export_reproducibility_artifacts(
            sharif_dataset,
            meta_syn,
            raw_archive_path="data/fixtures/sample_italian_clays.xlsx",
            cleaned_data_path="data/sharif_lab_template.csv",
            output_dir=str(audit_dir),
        )
        assert os.path.exists(paths["run_metadata_json"])
        repro = json.loads(open(paths["run_metadata_json"], "r", encoding="utf-8").read())
        assert "dataset_hashes" in repro and "seeds" in repro and "joblib" in repro["library_versions"]

    def test_far16_far17_license_and_audit_doc_consistency(self):
        """FAR-16 & FAR-17: LICENSE matches MIT badge, archive provenance is documented, and stale notes are synced."""
        assert os.path.exists("LICENSE")
        lic_txt = open("LICENSE", "r", encoding="utf-8").read()
        assert "MIT License" in lic_txt and "Permission is hereby granted, free of charge" in lic_txt

        readme_txt = open("README.md", "r", encoding="utf-8").read()
        assert "LICENSE" in readme_txt
        assert "sample_italian_clays.xlsx" in readme_txt
        assert "2,863" in readme_txt and "164" in readme_txt and "55" in readme_txt
        assert "df9402610d3fba7f03ec8f50b19e625e1df468076f76a90fc4755a4bf94024d4" in readme_txt
        assert "65 tests" not in readme_txt

        if os.path.exists("results/catboost_monotonicity_ablation.md"):
            ab_txt = open("results/catboost_monotonicity_ablation.md", "r", encoding="utf-8").read()
            assert "190 back-filled low-strain plateau points ($< 10^{-4}\\%$)" not in ab_txt

        if os.path.exists("results/audit_v2_summary.md"):
            av2_txt = open("results/audit_v2_summary.md", "r", encoding="utf-8").read()
            assert "Historical Draft vs. Code Reconciliations (Resolved)" in av2_txt

    def test_far18_mono_pinn_val_data_early_stopping(self, sharif_dataset):
        """FAR-18: MonoPINNSurrogate.fit honors val_data validation loss monitoring and early stopping."""
        from src.surrogate_rc import FeatureEngineer

        fe = FeatureEngineer()
        X, _ = fe.transform(sharif_dataset)
        y_gg = sharif_dataset["G_Gmax"].values
        y_d = sharif_dataset["Damping_Ratio_pct"].values
        strains = sharif_dataset["Shear_Strain_pct"].values

        tr_mask = (sharif_dataset["Specimen_ID"].isin(["SUT-CLAY-01", "SUT-CLAY-02", "SUT-CLAY-03", "SUT-CLAY-04", "SUT-CLAY-05", "SUT-CLAY-06"])).values
        va_mask = ~tr_mask

        # Reject invalid val_data shapes cleanly
        bad_pinn = MonoPINNSurrogate(hidden_dim=16, num_layers=2, epochs=10)
        with pytest.raises(ValueError):
            bad_pinn.fit(X[tr_mask], y_gg[tr_mask], y_d[tr_mask], strains[tr_mask], val_data=(X[va_mask],))
        with pytest.raises(ValueError):
            bad_pinn.fit(X[tr_mask], y_gg[tr_mask], y_d[tr_mask], strains[tr_mask], val_data=(X[va_mask][:0], y_gg[va_mask][:0], y_d[va_mask][:0], strains[va_mask][:0]))

        # Baseline val_data=None monitors train_loss
        m_none = MonoPINNSurrogate(hidden_dim=16, num_layers=2, epochs=15, batch_size=32, seed=42)
        m_none.fit(X[tr_mask], y_gg[tr_mask], y_d[tr_mask], strains[tr_mask], val_data=None)
        assert m_none.history_["monitor"] == "train_loss"
        assert m_none.history_["val_loss"] is None
        assert len(m_none.history_["train_loss"]) == 15

        # Validation-monitored early stopping tracks val_loss and stops before max epochs on diverging validation target
        y_d_div = np.full_like(y_d[va_mask], 80.0)
        m_val = MonoPINNSurrogate(hidden_dim=16, num_layers=2, epochs=60, lr=0.05, patience=3, batch_size=32, seed=42)
        m_val.fit(
            X[tr_mask], y_gg[tr_mask], y_d[tr_mask], strains[tr_mask],
            val_data=(X[va_mask], y_gg[va_mask], y_d_div, strains[va_mask]),
        )
        assert m_val.history_["monitor"] == "val_loss"
        assert m_val.history_["val_loss"] is not None
        assert len(m_val.history_["val_loss"]) == len(m_val.history_["train_loss"])
        assert m_val.history_["stopped_epoch"] < 59
        assert m_val.history_["best_loss"] == pytest.approx(min(m_val.history_["val_loss"]))











