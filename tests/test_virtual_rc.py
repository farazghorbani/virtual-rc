"""
Unit tests for Virtual-RC modular soil dynamics pipeline (Solution 1: Normalized G/Gmax).
"""

import os
import pytest
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data_loader import STANDARDIZED_SCHEMA, load_clean_data, clean_soil_type
from src.physics_baseline import (
    HardinDrnevichModel,
    DarendeliModel,
    SimplifiedBaselineModel,
    SimplifiedBaseline,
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
    enforce_monotonicity
)
from src.pinn_rc import MonoPINN, MonoPINNSurrogate
from src.evaluate import compute_curve_physical_violation_rate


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


