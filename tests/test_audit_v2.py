"""
Unit tests for Virtual-RC v2 scientific audit pipeline (Steps 1-5).
"""

import os
import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_clean_data
from src.surrogate_rc import (
    CatBoostSurrogate,
    LightGBMSurrogate,
    ExtraTreesSurrogate,
    PhysicsEnsembleSurrogate,
)


class TestStep1GmaxAndReproducibility:
    """Tests for Gmax definition sensitivity and reproducibility artifact helpers."""

    def test_recompute_gmax_definition_first_valid_vs_first3(self):
        from src.data_loader import recompute_gmax_definition

        df_toy = pd.DataFrame({
            "Specimen_ID": ["S1", "S1", "S1", "S1", "S2", "S2", "S2"],
            "Shear_Strain_pct": [0.0002, 0.0001, 0.0005, 0.01, 0.0001, 0.0003, 0.05],
            "Shear_Modulus_MPa": [105.0, 100.0, 98.0, 60.0, 50.0, 52.0, 25.0],
            "Gmax_MPa": [105.0, 105.0, 105.0, 105.0, 52.0, 52.0, 52.0],
            "G_Gmax": [1.0, 100.0 / 105.0, 98.0 / 105.0, 60.0 / 105.0, 50.0 / 52.0, 1.0, 25.0 / 52.0],
        })

        # first3_max keeps max of first 3 strain-sorted points (S1->105.0, S2->52.0)
        df_f3 = recompute_gmax_definition(df_toy, definition="first3_max")
        assert np.isclose(df_f3.loc[df_f3["Specimen_ID"] == "S1", "Gmax_MPa"].iloc[0], 105.0)
        assert np.isclose(df_f3.loc[df_f3["Specimen_ID"] == "S2", "Gmax_MPa"].iloc[0], 52.0)

        # first_valid_reading uses modulus at smallest strain (S1@0.0001->100.0, S2@0.0001->50.0)
        df_fv = recompute_gmax_definition(df_toy, definition="first_valid_reading")
        assert np.isclose(df_fv.loc[df_fv["Specimen_ID"] == "S1", "Gmax_MPa"].iloc[0], 100.0)
        assert np.isclose(df_fv.loc[df_fv["Specimen_ID"] == "S2", "Gmax_MPa"].iloc[0], 50.0)
        # G_Gmax is clipped to [0.01, 1.0]
        assert (df_fv["G_Gmax"] <= 1.0).all()
        assert (df_fv["G_Gmax"] >= 0.01).all()

        with pytest.raises(ValueError):
            recompute_gmax_definition(df_toy, definition="invalid_def")

    def test_d_fit_mask_filters_training_damping_only(self):
        rng = np.random.RandomState(42)
        n = 40
        X = rng.randn(n, 17)
        X[:, 7] = np.linspace(-4, 0, n)
        y_gg = np.linspace(0.0, -0.05, n)
        y_d = np.linspace(0.0, 1.0, n)
        # Corrupt masked-out damping targets with huge outliers
        mask = np.ones(n, dtype=bool)
        mask[:10] = False
        y_d_corrupted = y_d.copy()
        y_d_corrupted[:10] = 9999.0

        for cls in [CatBoostSurrogate, LightGBMSurrogate, ExtraTreesSurrogate, PhysicsEnsembleSurrogate]:
            if cls is ExtraTreesSurrogate:
                model = cls(n_estimators=15, max_depth=4)
            elif cls is CatBoostSurrogate:
                model = cls(iterations=15, depth=3, gamma_feature_idx=7)
            else:
                model = cls(gamma_feature_idx=7, n_features=17) if cls is PhysicsEnsembleSurrogate else cls(n_estimators=15, max_depth=3, gamma_feature_idx=7, n_features=17)

            model.fit(X, y_gg, y_d_corrupted, d_fit_mask=mask)
            _, pred_d = model.predict(X, np.ones(n) * 0.8, np.ones(n) * 2.0)
            assert np.max(pred_d) < 50.0, f"{cls.__name__} leaked masked damping outliers into fit!"

    def test_audit_gmax_definitions_real_dataset(self, tmp_path):
        from src.audit_v2 import audit_gmax_definitions

        csv_path = "data/external/italian_clays_cleaned.csv"
        if not os.path.exists(csv_path):
            pytest.skip("Cleaned dataset not available")
        df = load_clean_data(csv_path)
        audit_df, summary = audit_gmax_definitions(df, output_dir=str(tmp_path))
        assert len(audit_df) == 164
        assert summary["n_specimens"] == 164
        assert summary["n_lacks_gamma_le_1e4"] == 74
        assert summary["n_lacks_gamma_le_002"] == 0
        assert summary["n_first3_differs_from_first_valid"] == 116


class TestStep2FourWayAblation:
    """Tests for 4-way ablation (direct_base, direct_phys, res_base, res_phys)."""

    def test_four_way_ablation_feature_and_target_configs(self):
        from src.audit_v2 import FOUR_WAY_CONFIGS, build_feature_matrix, BASE_SOIL_STRAIN_FEATURES, PHYS_ENGINEERED_FEATURES

        assert [c["key"] for c in FOUR_WAY_CONFIGS] == [
            "direct_base",
            "direct_phys",
            "res_base",
            "res_phys",
        ]
        assert len(BASE_SOIL_STRAIN_FEATURES) == 8
        assert len(PHYS_ENGINEERED_FEATURES) == 17

        df_toy = pd.DataFrame({
            "Specimen_ID": ["S1"] * 4,
            "Density_Mg_m3": [2.0] * 4,
            "Void_Ratio": [0.65] * 4,
            "PI_pct": [25.0] * 4,
            "LL_pct": [45.0] * 4,
            "Water_Content_pct": [24.0] * 4,
            "OCR": [1.5] * 4,
            "Confining_Pressure_kPa": [150.0] * 4,
            "Shear_Strain_pct": [1e-4, 1e-3, 1e-2, 1e-1],
        })
        X_base, _, idx_base = build_feature_matrix(df_toy, BASE_SOIL_STRAIN_FEATURES)
        X_phys, priors, idx_phys = build_feature_matrix(df_toy, PHYS_ENGINEERED_FEATURES)
        assert X_base.shape == (4, 8)
        assert X_phys.shape == (4, 17)
        assert BASE_SOIL_STRAIN_FEATURES[idx_base] == "log_gamma"
        assert PHYS_ENGINEERED_FEATURES[idx_phys] == "log_gamma"
        assert "G_Gmax_darendeli" in priors and "D_darendeli" in priors

    def test_compute_site_win_rates(self):
        from src.audit_v2 import compute_pairwise_site_win_rates

        site_df = pd.DataFrame({
            "Site": ["SiteA", "SiteB", "SiteC", "SiteA", "SiteB", "SiteC"],
            "Arm_Key": ["direct_base", "direct_base", "direct_base", "res_phys", "res_phys", "res_phys"],
            "Model": ["Physics-Constrained Ensemble"] * 6,
            "G_Gmax_MAE": [0.05, 0.04, 0.03, 0.02, 0.03, 0.04],
            "D_MAE_pct": [1.5, 1.2, 1.0, 0.8, 1.0, 1.1],
        })
        wr_df = compute_pairwise_site_win_rates(site_df)
        row = wr_df[(wr_df["Model"] == "Physics-Constrained Ensemble") & (wr_df["Arm_A"] == "res_phys") & (wr_df["Arm_B"] == "direct_base")].iloc[0]
        assert row["G_Gmax_Wins_A"] == 2
        assert row["N_Sites"] == 3
        assert np.isclose(row["G_Gmax_WinRate_A_pct"], 200.0 / 3.0, atol=0.05)
        assert row["D_Wins_A"] == 2


class TestStep3DampingDiagnostics:
    """Tests for Step 3 damping regime diagnostics and frequency sensitivity."""

    def test_damping_frequency_sweep_monotonic_with_f(self):
        from src.audit_v2 import compute_darendeli_frequency_sweep

        df_toy = pd.DataFrame({
            "Specimen_ID": ["S1"] * 4,
            "PI_pct": [25.0] * 4,
            "Confining_Pressure_kPa": [100.0] * 4,
            "OCR": [1.0] * 4,
            "Shear_Strain_pct": [1e-4, 1e-3, 1e-2, 1e-1],
            "Damping_Ratio_pct": [2.2, 2.5, 4.0, 9.5],
            "D_is_measured": [True, True, True, True],
            "Test_Type": ["RC"] * 4,
        })
        sweep_df = compute_darendeli_frequency_sweep(df_toy, frequencies_hz=[1.0, 10.0, 50.0])
        overall = sweep_df[sweep_df["Regime"] == "Overall (Measured D)"].sort_values("Frequency_Hz")
        assert list(overall["Frequency_Hz"]) == [1.0, 10.0, 50.0]
        # Higher f raises Dmin and thus raises signed bias (pred - true)
        biases = overall["D_Bias_pct"].values
        assert biases[1] > biases[0] and biases[2] > biases[1]

    def test_damping_only_targets_matches_full_targets(self):
        from sklearn.model_selection import GroupKFold
        from src.audit_v2 import run_surrogate_cv, BASE_SOIL_STRAIN_FEATURES

        sharif = pd.read_csv("data/sharif_lab_template.csv")
        groups = sharif["Specimen_ID"].values
        gkf = GroupKFold(n_splits=2)
        full = run_surrogate_cv(
            sharif, groups=groups, splitter=gkf,
            feature_names=BASE_SOIL_STRAIN_FEATURES, target_mode="residual",
            models=("catboost", "ensemble"),
        )
        d_only = run_surrogate_cv(
            sharif, groups=groups, splitter=gkf,
            feature_names=BASE_SOIL_STRAIN_FEATURES, target_mode="residual",
            models=("catboost", "ensemble"), targets=("d",),
        )
        np.testing.assert_allclose(full["catboost"]["d"], d_only["catboost"]["d"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(full["ensemble"]["d"], d_only["ensemble"]["d"], rtol=1e-12, atol=1e-12)


class TestStep4SiteDisjointUQ:
    """Tests for strictly site-disjoint Train/Cal/Test conformal & CQR splits."""

    def test_site_disjoint_split_zero_leakage(self):
        from src.audit_v2 import generate_site_disjoint_3way_splits

        sites = np.repeat([f"Site_{i:02d}" for i in range(15)], 6)
        specs = np.repeat([f"Spec_{i:02d}" for i in range(30)], 3)
        df_toy = pd.DataFrame({
            "Specimen_ID": specs,
            "Site": sites,
            "Shear_Strain_pct": np.tile([1e-4, 1e-3, 1e-2], 30),
        })
        splits = generate_site_disjoint_3way_splits(df_toy, df_toy["Site"].values, n_splits=5)
        assert len(splits) == 5
        all_test_idx = []
        for s in splits:
            tr_sites = set(sites[s["train_idx"]])
            cal_sites = set(sites[s["cal_idx"]])
            te_sites = set(sites[s["test_idx"]])
            assert len(tr_sites & cal_sites) == 0
            assert len(cal_sites & te_sites) == 0
            assert len(tr_sites & te_sites) == 0
            all_test_idx.extend(s["test_idx"].tolist())
        assert sorted(all_test_idx) == list(range(len(df_toy)))


class TestStep5LowInputProgression:
    """Tests for low-input progression transparency (no OCR leakage in Stage 1)."""

    def test_stage1_minimal_uses_ocr_override_not_true_ocr(self):
        from src.audit_v2 import build_feature_matrix, LOW_INPUT_STAGES

        stage1 = [s for s in LOW_INPUT_STAGES if s["key"] == "stage1_minimal_ocr1"][0]
        assert stage1["darendeli_ocr_override"] == 1.0
        assert "OCR" not in stage1["feature_names"]
        assert "Void_Ratio" not in stage1["feature_names"]

        df_low_ocr = pd.DataFrame({
            "Specimen_ID": ["S1"] * 3,
            "Density_Mg_m3": [2.0] * 3,
            "Void_Ratio": [0.6] * 3,
            "PI_pct": [25.0] * 3,
            "LL_pct": [45.0] * 3,
            "Water_Content_pct": [22.0] * 3,
            "OCR": [1.0] * 3,
            "Confining_Pressure_kPa": [150.0] * 3,
            "Shear_Strain_pct": [1e-4, 1e-2, 1e-1],
        })
        df_high_ocr = df_low_ocr.copy()
        df_high_ocr["OCR"] = 8.0

        X1, p1, _ = build_feature_matrix(
            df_low_ocr, stage1["feature_names"], darendeli_ocr_override=stage1["darendeli_ocr_override"]
        )
        X2, p2, _ = build_feature_matrix(
            df_high_ocr, stage1["feature_names"], darendeli_ocr_override=stage1["darendeli_ocr_override"]
        )
        np.testing.assert_allclose(X1, X2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p1["G_Gmax_darendeli"], p2["G_Gmax_darendeli"], rtol=1e-12, atol=1e-12)


class TestAuditV2ArtifactsIntegrity:
    """Verify all generated Step 1-5 artifacts exist and satisfy core invariants."""

    def test_all_audit_v2_outputs_exist_and_valid(self):
        import json

        required = [
            "results/audit_v2_summary.md",
            "results/audit_v2/run_metadata.json",
            "results/audit_v2/run_metadata.md",
            "results/audit_v2/specimen_summary_stats.csv",
            "results/audit_v2/specimen_summary_stats.md",
            "results/audit_v2/model_weights_and_features.csv",
            "results/audit_v2/splits_groupkfold_5fold.csv",
            "results/audit_v2/splits_loso_55sites.csv",
            "results/audit_v2/splits_site_disjoint_uq.csv",
            "results/audit_v2/gmax_definition_audit.csv",
            "results/audit_v2/gmax_definition_audit.md",
            "results/audit_v2/gmax_sensitivity_comparison.csv",
            "results/audit_v2/gmax_sensitivity_comparison.md",
            "results/audit_v2/gmax_sensitivity_comparison.png",
            "results/audit_v2/ablation_4way_loso55.csv",
            "results/audit_v2/ablation_4way_loso55.md",
            "results/audit_v2/ablation_4way_loso55.png",
            "results/audit_v2/ablation_4way_site_metrics.csv",
            "results/audit_v2/ablation_4way_winrates.csv",
            "results/audit_v2/damping_site_regime_errors_loso55.csv",
            "results/audit_v2/damping_site_regime_summary.md",
            "results/audit_v2/damping_error_by_site_and_regime.png",
            "results/audit_v2/damping_backfill_ablation.csv",
            "results/audit_v2/damping_backfill_ablation.md",
            "results/audit_v2/damping_frequency_sensitivity.csv",
            "results/audit_v2/damping_vrc_frequency_sensitivity.csv",
            "results/audit_v2/damping_frequency_sensitivity.md",
            "results/audit_v2/damping_frequency_sensitivity.png",
            "results/audit_v2/uq_site_disjoint_metrics.csv",
            "results/audit_v2/uq_site_disjoint_metrics.md",
            "results/audit_v2/uq_site_disjoint_coverage_mpiw.png",
            "results/audit_v2/low_input_progression_loso55.csv",
            "results/audit_v2/low_input_progression_loso55.md",
            "results/audit_v2/low_input_progression_loso55.png",
        ]
        for p in required:
            assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing or empty artifact: {p}"

        with open("results/audit_v2/run_metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["dataset_summary"]["n_points"] == 2863
        assert meta["dataset_summary"]["n_d_measured"] == 2673
        assert meta["dataset_summary"]["n_specimens"] == 164
        assert meta["dataset_summary"]["n_sites"] == 55

        uq_df = pd.read_csv("results/audit_v2/uq_site_disjoint_metrics.csv")
        assert uq_df["Protocol"].nunique() == 2
        assert (uq_df["Bounds_Violation_Rate_pct"] == 0.0).all()

        abl_df = pd.read_csv("results/audit_v2/ablation_4way_loso55.csv")
        assert set(["direct_base", "direct_phys", "res_base", "res_phys"]).issubset(set(abl_df["Arm_Key"]))


