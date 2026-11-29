"""
Physics-Guided Normalized Surrogate Modeling for Soil Dynamic Properties.

Solution 1: Normalized Modulus Reduction (G/Gmax) and Damping (D) modeling,
the industry standard for seismic site response analysis (DEEPSOIL / PLAXIS / SHAKE).

Implements:
1. FeatureEngineer: Dimensionless physics interaction features and Darendeli/Hardin priors.
2. Target Residuals:
   - delta_G_Gmax = (G/Gmax)_meas - (G/Gmax)_Darendeli
   - delta_D = D_meas - D_Darendeli
3. Monotonic Physics-Constrained Models:
   - CatBoostSurrogate (monotone_constraints)
   - LightGBMSurrogate (monotone_constraints)
   - ExtraTreesSurrogate (isotonic curve projection)
   - GPSurrogate (Gaussian Process Regressor)
   - PhysicsEnsembleSurrogate (monotonically constrained blend)
4. Split/CV Conformal Prediction 95% Confidence Intervals
5. Lab-Gmax-Conditioned (Prospective Field Vs) Modulus Reconstruction:
   G_reconstructed(gamma) = (G/Gmax)_pred * Gmax
"""

import logging
import warnings
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

from src.physics_baseline import DarendeliModel, HardinDrnevichModel, SimplifiedBaselineModel, SimplifiedBaseline


class FeatureEngineer:
    """Extracts geotechnical baseline physics and dimensionless interaction features."""

    def __init__(
        self,
        darendeli_model: Optional[DarendeliModel] = None,
        hd_model: Optional[HardinDrnevichModel] = None,
        simplified_model: Optional[SimplifiedBaselineModel] = None
    ):
        self.darendeli_model = darendeli_model if darendeli_model is not None else DarendeliModel()
        self.hd_model = hd_model if hd_model is not None else HardinDrnevichModel()
        self.simplified_model = simplified_model if simplified_model is not None else SimplifiedBaselineModel()
        self.pa = 100.0  # Atmospheric reference pressure in kPa

        self.feature_names = [
            "Density_Mg_m3",
            "Void_Ratio",
            "PI_pct",
            "LL_pct",
            "Water_Content_pct",
            "OCR",
            "log_confining",
            "log_gamma",
            "norm_strain",
            "Fe_jamiolkowski",
            "Fe_hardin",
            "liquidity_index",
            "G_Gmax_darendeli",
            "D_darendeli",
            "gamma_r_darendeli",
            "G_Gmax_hd",
            "D_hd"
        ]
        self.gamma_feature_idx = self.feature_names.index("log_gamma")

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Compute physics priors, dimensionless interaction features, and feature matrix.
        """
        e = df["Void_Ratio"].values
        pi = df["PI_pct"].values
        ll = df["LL_pct"].values if "LL_pct" in df.columns else (pi + 20.0)
        w = df["Water_Content_pct"].values if "Water_Content_pct" in df.columns else (e * 36.0).clip(10.0, 90.0)
        ocr = df["OCR"].values if "OCR" in df.columns else np.ones(len(df))
        s0 = df["Confining_Pressure_kPa"].values
        gamma = df["Shear_Strain_pct"].values
        density = df["Density_Mg_m3"].values

        # 1. Darendeli Normalized Priors
        g_red_dar = self.darendeli_model.predict_modulus_reduction(gamma, pi, s0, OCR=ocr)
        d_dar = self.darendeli_model.predict_damping(gamma, pi, s0, OCR=ocr)
        gamma_r = self.darendeli_model.predict_gamma_r(pi, s0, OCR=ocr)

        # 2. Hardin-Drnevich Normalized Priors
        g_red_hd = self.hd_model.predict_modulus_reduction(gamma)
        d_hd = self.hd_model.predict_damping(gamma)

        # 3. Simplified Baseline Priors
        g_red_simp = self.simplified_model.predict_modulus_reduction(gamma, pi, s0, OCR=ocr)
        d_simp = self.simplified_model.predict_damping(gamma, pi, s0, OCR=ocr)

        # 4. Dimensionless Physics Interaction Features
        log_gamma = np.log10(np.maximum(gamma, 1e-6))
        log_confining = np.log10(np.maximum(s0 / self.pa, 1e-3))
        norm_strain = gamma / np.maximum(gamma_r, 1e-6)
        fe_jam = e ** (-1.3)
        fe_hardin = (2.973 - e) ** 2 / (1.0 + e)
        liquidity_index = (w - (ll - pi)) / np.maximum(pi, 1.0)

        feat_dict = {
            "Density_Mg_m3": density,
            "Void_Ratio": e,
            "PI_pct": pi,
            "LL_pct": ll,
            "Water_Content_pct": w,
            "OCR": ocr,
            "log_confining": log_confining,
            "log_gamma": log_gamma,
            "norm_strain": norm_strain,
            "Fe_jamiolkowski": fe_jam,
            "Fe_hardin": fe_hardin,
            "liquidity_index": liquidity_index,
            "G_Gmax_darendeli": g_red_dar,
            "D_darendeli": d_dar,
            "gamma_r_darendeli": gamma_r,
            "G_Gmax_hd": g_red_hd,
            "D_hd": d_hd
        }

        X = np.column_stack([feat_dict[col] for col in self.feature_names])
        priors = {
            "G_Gmax_darendeli": g_red_dar,
            "D_darendeli": d_dar,
            "gamma_r": gamma_r,
            "G_Gmax_hd": g_red_hd,
            "D_hd": d_hd,
            "G_Gmax_simplified": g_red_simp,
            "D_simplified": d_simp
        }
        return X, priors


def enforce_monotonicity(
    strains: np.ndarray,
    values: np.ndarray,
    direction: str = "decreasing",
    anchor_at_zero: bool = True
) -> np.ndarray:
    """
    Project predictions onto monotonic space per specimen curve.
    For G/Gmax: monotonic decreasing in (0, 1] and anchored to 1.0 at small strains.
    For D: monotonic increasing with minimum damping plateau.
    """
    if len(values) <= 1:
        if direction == "decreasing":
            return np.clip(values, 0.01, 1.0)
        return np.maximum(values, 0.0)

    order = np.argsort(strains)
    reverse_order = np.argsort(order)
    sorted_strains = strains[order]
    sorted_vals = values[order]

    increasing = (direction == "increasing")
    try:
        iso = IsotonicRegression(increasing=increasing, out_of_bounds="clip")
        projected = iso.fit_transform(sorted_strains, sorted_vals)
    except Exception:
        if increasing:
            projected = np.maximum.accumulate(sorted_vals)
        else:
            projected = np.minimum.accumulate(sorted_vals)

    if not increasing:
        # G/Gmax must be strictly in [0.01, 1.0] and anchored at small strains
        projected = np.clip(projected, 0.01, 1.0)
        if anchor_at_zero and sorted_strains[0] <= 1e-4:
            projected[0] = 1.0
            projected = np.minimum.accumulate(projected)
    else:
        projected = np.maximum(projected, 0.0)

    return projected[reverse_order]


def assess_damping_stress_applicability(
    confining_pressures_kPa: Union[np.ndarray, List[float], float],
    low_stress_threshold_kPa: float = 100.0,
) -> Dict[str, Union[bool, int, float, str]]:
    """
    Assess whether effective confining pressures sigma'_0 lie outside the primary
    low-stress inversion regime (sigma'_0 < 100 kPa).

    Sparse low-stress Italian clay archive records (sigma'_0 <= 60 kPa, n=9 specimens,
    predominantly overconsolidated) can induce localized Vucetic-Dobry damping ordering
    inversions peaking above +1% near 50-90 kPa. Note also that unconstrained-stress
    tree residuals do not strictly enforce global dD/d(sigma'_0) <= 0 everywhere
    (smaller secondary tree-bin steps can still appear at higher stresses on dense grids).
    """
    s0 = np.atleast_1d(np.asarray(confining_pressures_kPa, dtype=float))
    n_low = int(np.sum(s0 < float(low_stress_threshold_kPa)))
    min_s0 = float(np.min(s0)) if len(s0) > 0 else float("nan")
    in_domain = (n_low == 0)
    warning_msg = ""
    if not in_domain:
        warning_msg = (
            f"Low confining stress damping applicability warning: {n_low}/{len(s0)} points have "
            f"sigma'_0 < {low_stress_threshold_kPa:.0f} kPa (min = {min_s0:.1f} kPa), where sparse "
            f"overconsolidated records cause peak damping ordering inversions (and stress-unconstrained "
            f"tree residuals do not guarantee global dD/d(sigma'_0) <= 0)."
        )
    return {
        "in_strict_monotonic_domain": bool(in_domain),
        "n_low_stress_points": n_low,
        "min_confining_pressure_kPa": min_s0,
        "threshold_kPa": float(low_stress_threshold_kPa),
        "warning_message": warning_msg,
    }


class CatBoostSurrogate:
    """
    Physics-Guided CatBoost Regressor for G/Gmax and Damping D.
    Enforces monotonic tree constraints:
    - d(G/Gmax)/d(gamma) <= 0 (-1 on log_gamma)
    - dD/d(gamma) >= 0 (+1 on log_gamma)
    """

    def __init__(
        self,
        iterations: int = 350,
        learning_rate: float = 0.06,
        depth: int = 6,
        l2_leaf_reg: float = 3.0,
        gamma_feature_idx: int = 7,
        random_seed: int = 42,
        enforce_monotone_constraints: bool = True,
        monotone_constraints: Optional[Union[bool, dict]] = None,
        extra_monotone_d: Optional[Dict[int, int]] = None,
    ):
        self.gamma_feature_idx = gamma_feature_idx

        # Determine whether monotonic residual constraints should be enforced
        if monotone_constraints is not None:
            if isinstance(monotone_constraints, bool):
                self.enforce_monotone_constraints = monotone_constraints
                mc_gg = {self.gamma_feature_idx: -1} if monotone_constraints else None
                mc_d = {self.gamma_feature_idx: 1} if monotone_constraints else None
            elif isinstance(monotone_constraints, dict):
                self.enforce_monotone_constraints = True
                mc_gg = monotone_constraints
                mc_d = dict(monotone_constraints)
            else:
                self.enforce_monotone_constraints = False
                mc_gg = None
                mc_d = None
        else:
            self.enforce_monotone_constraints = enforce_monotone_constraints
            mc_gg = {self.gamma_feature_idx: -1} if enforce_monotone_constraints else None
            mc_d = {self.gamma_feature_idx: 1} if enforce_monotone_constraints else None

        if extra_monotone_d:
            mc_d = dict(mc_d) if mc_d is not None else {}
            mc_d.update({int(k): int(v) for k, v in extra_monotone_d.items()})

        self.model_gg = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            monotone_constraints=mc_gg,
            verbose=0,
            random_seed=random_seed,
            allow_writing_files=False
        )
        self.model_d = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            monotone_constraints=mc_d,
            verbose=0,
            random_seed=random_seed,
            allow_writing_files=False
        )

    def fit(
        self,
        X: np.ndarray,
        y_res_gg: np.ndarray,
        y_res_d: np.ndarray,
        d_fit_mask: Optional[np.ndarray] = None
    ):
        self.model_gg.fit(X, y_res_gg)
        if d_fit_mask is not None:
            mask = np.asarray(d_fit_mask, dtype=bool)
            self.model_d.fit(X[mask], y_res_d[mask])
        else:
            self.model_d.fit(X, y_res_d)
        return self

    def predict(
        self,
        X: np.ndarray,
        val_gg_dar: np.ndarray,
        val_d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None,
        apply_isotonic: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        pred_res_gg = self.model_gg.predict(X)
        pred_gg = np.clip(val_gg_dar + pred_res_gg, 0.01, 1.0)

        pred_res_d = self.model_d.predict(X)
        pred_d = np.maximum(val_d_dar + pred_res_d, 0.0)

        if apply_isotonic and specimen_ids is not None and strains is not None:
            pred_gg = np.array(pred_gg, copy=True)
            pred_d = np.array(pred_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                pred_gg[idx] = enforce_monotonicity(strains[idx], pred_gg[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")

        return pred_gg, pred_d


class LightGBMSurrogate:
    """
    Physics-Guided LightGBM Regressor for G/Gmax and Damping D.
    """

    def __init__(
        self,
        n_estimators: int = 250,
        learning_rate: float = 0.06,
        max_depth: int = 6,
        num_leaves: int = 31,
        min_child_samples: int = 15,
        reg_lambda: float = 1.0,
        gamma_feature_idx: int = 7,
        n_features: int = 17,
        random_state: int = 42,
        extra_monotone_d: Optional[Dict[int, int]] = None,
    ):
        self.gamma_feature_idx = gamma_feature_idx
        mc_gg = [0] * n_features
        mc_gg[gamma_feature_idx] = -1
        mc_d = [0] * n_features
        mc_d[gamma_feature_idx] = 1
        if extra_monotone_d:
            for feat_idx, sign in extra_monotone_d.items():
                mc_d[int(feat_idx)] = int(sign)

        self.model_gg = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            reg_lambda=reg_lambda,
            monotone_constraints=mc_gg,
            random_state=random_state,
            verbose=-1
        )
        self.model_d = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            reg_lambda=reg_lambda,
            monotone_constraints=mc_d,
            random_state=random_state,
            verbose=-1
        )

    def fit(
        self,
        X: np.ndarray,
        y_res_gg: np.ndarray,
        y_res_d: np.ndarray,
        d_fit_mask: Optional[np.ndarray] = None
    ):
        self.model_gg.fit(X, y_res_gg)
        if d_fit_mask is not None:
            mask = np.asarray(d_fit_mask, dtype=bool)
            self.model_d.fit(X[mask], y_res_d[mask])
        else:
            self.model_d.fit(X, y_res_d)
        return self

    def predict(
        self,
        X: np.ndarray,
        val_gg_dar: np.ndarray,
        val_d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        pred_res_gg = self.model_gg.predict(X)
        pred_gg = np.clip(val_gg_dar + pred_res_gg, 0.01, 1.0)

        pred_res_d = self.model_d.predict(X)
        pred_d = np.maximum(val_d_dar + pred_res_d, 0.0)

        if specimen_ids is not None and strains is not None:
            pred_gg = np.array(pred_gg, copy=True)
            pred_d = np.array(pred_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                pred_gg[idx] = enforce_monotonicity(strains[idx], pred_gg[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")

        return pred_gg, pred_d


class ExtraTreesSurrogate:
    """
    Physics-Guided ExtraTrees Regressor with monotonic curve projection.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: Optional[int] = 14,
        min_samples_split: int = 4,
        random_state: int = 42
    ):
        self.model_gg = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1
        )
        self.model_d = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(
        self,
        X: np.ndarray,
        y_res_gg: np.ndarray,
        y_res_d: np.ndarray,
        d_fit_mask: Optional[np.ndarray] = None
    ):
        self.model_gg.fit(X, y_res_gg)
        if d_fit_mask is not None:
            mask = np.asarray(d_fit_mask, dtype=bool)
            self.model_d.fit(X[mask], y_res_d[mask])
        else:
            self.model_d.fit(X, y_res_d)
        return self

    def predict(
        self,
        X: np.ndarray,
        val_gg_dar: np.ndarray,
        val_d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        pred_res_gg = self.model_gg.predict(X)
        pred_gg = np.clip(val_gg_dar + pred_res_gg, 0.01, 1.0)

        pred_res_d = self.model_d.predict(X)
        pred_d = np.maximum(val_d_dar + pred_res_d, 0.0)

        if specimen_ids is not None and strains is not None:
            pred_gg = np.array(pred_gg, copy=True)
            pred_d = np.array(pred_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                pred_gg[idx] = enforce_monotonicity(strains[idx], pred_gg[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")

        return pred_gg, pred_d


class GPSurrogate:
    """
    Physics-Guided Gaussian Process Regressor providing 95% Confidence Intervals.
    """

    def __init__(
        self,
        max_train_samples: int = 800,
        random_state: int = 42
    ):
        self.max_train_samples = max_train_samples
        self.random_state = random_state
        self.scaler = StandardScaler()

        kernel_gg = C(1.0, (1e-2, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-1, 1e2), nu=2.5) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0))
        kernel_d = C(1.0, (1e-2, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-1, 1e2), nu=2.5) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0))

        self.model_gg = GaussianProcessRegressor(
            kernel=kernel_gg,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=random_state
        )
        self.model_d = GaussianProcessRegressor(
            kernel=kernel_d,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=random_state
        )

    def fit(self, X: np.ndarray, y_res_gg: np.ndarray, y_res_d: np.ndarray):
        X_scaled = self.scaler.fit_transform(X)
        n = len(X)
        if n > self.max_train_samples:
            rng = np.random.RandomState(self.random_state)
            sub_idx = rng.choice(n, size=self.max_train_samples, replace=False)
            X_fit, ygg_fit, yd_fit = X_scaled[sub_idx], y_res_gg[sub_idx], y_res_d[sub_idx]
        else:
            X_fit, ygg_fit, yd_fit = X_scaled, y_res_gg, y_res_d

        self.model_gg.fit(X_fit, ygg_fit)
        self.model_d.fit(X_fit, yd_fit)
        return self

    def predict(
        self,
        X: np.ndarray,
        val_gg_dar: np.ndarray,
        val_d_dar: np.ndarray,
        return_ci: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
        X_scaled = self.scaler.transform(X)
        mean_res_gg, std_res_gg = self.model_gg.predict(X_scaled, return_std=True)
        mean_res_d, std_res_d = self.model_d.predict(X_scaled, return_std=True)

        mean_gg = np.clip(val_gg_dar + mean_res_gg, 0.01, 1.0)
        mean_d = np.maximum(val_d_dar + mean_res_d, 0.0)

        ci_dict = {
            "gg_std": std_res_gg,
            "gg_ci_lower": np.clip(mean_gg - 1.96 * std_res_gg, 0.01, 1.0),
            "gg_ci_upper": np.clip(mean_gg + 1.96 * std_res_gg, 0.01, 1.0),
            "d_std": std_res_d,
            "d_ci_lower": np.maximum(mean_d - 1.96 * std_res_d, 0.0),
            "d_ci_upper": mean_d + 1.96 * std_res_d
        }

        return mean_gg, mean_d, ci_dict


class PhysicsEnsembleSurrogate:
    """
    Physics-Constrained Blending Ensemble combining CatBoost, ExtraTrees, and LightGBM.
    Enforces strict physical monotonicity along shear strain on G/Gmax and Damping D.

    Applicability domain note:
    Dense-grid confining-stress sweeps show peak damping ordering inversions below
    100 kPa (driven by sparse overconsolidated archive specimens <= 60 kPa) and do not
    guarantee global strict dD/d(sigma'_0) <= 0 monotonicity in unconstrained residuals.
    """

    def __init__(
        self,
        gamma_feature_idx: int = 7,
        n_features: int = 17,
        random_state: int = 42,
        extra_monotone_d: Optional[Dict[int, int]] = None,
    ):
        self.cb = CatBoostSurrogate(
            iterations=350, learning_rate=0.06, depth=6,
            gamma_feature_idx=gamma_feature_idx, random_seed=random_state,
            extra_monotone_d=extra_monotone_d,
        )
        self.lgb = LightGBMSurrogate(
            n_estimators=250, learning_rate=0.06, max_depth=6,
            gamma_feature_idx=gamma_feature_idx, n_features=n_features, random_state=random_state,
            extra_monotone_d=extra_monotone_d,
        )
        self.et = ExtraTreesSurrogate(n_estimators=200, max_depth=14, min_samples_split=4, random_state=random_state)

    def fit(
        self,
        X: np.ndarray,
        y_res_gg: np.ndarray,
        y_res_d: np.ndarray,
        d_fit_mask: Optional[np.ndarray] = None
    ):
        self.cb.fit(X, y_res_gg, y_res_d, d_fit_mask=d_fit_mask)
        self.lgb.fit(X, y_res_gg, y_res_d, d_fit_mask=d_fit_mask)
        self.et.fit(X, y_res_gg, y_res_d, d_fit_mask=d_fit_mask)
        return self

    def predict(
        self,
        X: np.ndarray,
        val_gg_dar: np.ndarray,
        val_d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None,
        confining_pressures_kPa: Optional[np.ndarray] = None,
        warn_low_stress: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if confining_pressures_kPa is not None and warn_low_stress:
            app_info = assess_damping_stress_applicability(confining_pressures_kPa)
            if not app_info["in_strict_monotonic_domain"]:
                warnings.warn(app_info["warning_message"], UserWarning, stacklevel=2)
                logging.getLogger(__name__).warning(app_info["warning_message"])

        gg_cb, d_cb = self.cb.predict(X, val_gg_dar, val_d_dar)
        gg_lgb, d_lgb = self.lgb.predict(X, val_gg_dar, val_d_dar)
        gg_et, d_et = self.et.predict(X, val_gg_dar, val_d_dar)

        # Weighted blend (40% CatBoost, 35% ExtraTrees, 25% LightGBM)
        blend_gg = 0.40 * gg_cb + 0.35 * gg_et + 0.25 * gg_lgb
        blend_d = 0.40 * d_cb + 0.35 * d_et + 0.25 * d_lgb

        if specimen_ids is not None and strains is not None:
            blend_gg = np.array(blend_gg, copy=True)
            blend_d = np.array(blend_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                blend_gg[idx] = enforce_monotonicity(strains[idx], blend_gg[idx], direction="decreasing")
                blend_d[idx] = enforce_monotonicity(strains[idx], blend_d[idx], direction="increasing")

        return blend_gg, blend_d


class ConformalPredictor:
    """
    Split/CV Conformal Prediction providing guaranteed 95% coverage intervals.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.q_gg = None
        self.q_d = None

    def calibrate(
        self,
        y_gg_true: np.ndarray,
        y_gg_pred: np.ndarray,
        y_d_true: np.ndarray,
        y_d_pred: np.ndarray
    ):
        """Compute nonconformity quantiles from out-of-fold predictions."""
        s_gg = np.abs(y_gg_true - y_gg_pred)
        n_gg = len(s_gg)
        quantile_level_gg = np.clip(np.ceil((n_gg + 1) * (1.0 - self.alpha)) / n_gg, 0.0, 1.0)
        self.q_gg = float(np.quantile(s_gg, quantile_level_gg))

        s_d = np.abs(y_d_true - y_d_pred)
        n_d = len(s_d)
        quantile_level_d = np.clip(np.ceil((n_d + 1) * (1.0 - self.alpha)) / n_d, 0.0, 1.0)
        self.q_d = float(np.quantile(s_d, quantile_level_d))

        return self

    def predict_intervals(
        self,
        y_gg_pred: np.ndarray,
        y_d_pred: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Compute 95% conformal prediction intervals around point predictions."""
        if self.q_gg is None or self.q_d is None:
            raise ValueError("ConformalPredictor must be calibrated before predicting intervals.")

        gg_lower = np.clip(y_gg_pred - self.q_gg, 0.01, 1.0)
        gg_upper = np.clip(y_gg_pred + self.q_gg, 0.01, 1.0)

        d_lower = np.maximum(y_d_pred - self.q_d, 0.0)
        d_upper = y_d_pred + self.q_d

        return {
            "gg_ci_lower": gg_lower,
            "gg_ci_upper": gg_upper,
            "d_ci_lower": d_lower,
            "d_ci_upper": d_upper,
            "q_gg": self.q_gg,
            "q_d": self.q_d
        }


class CatBoostQuantileSurrogate:
    """
    Heteroscedastic CatBoost Quantile Regressor predicting lower (alpha_low=0.025)
    and upper (alpha_high=0.975) residual quantiles relative to Exact Darendeli (2001).

    Applies specimen-wise isotonic projection to both reconstructed bounds
    (with anchor_at_zero=False on G/Gmax bounds so small-strain uncertainty
    remains unclipped from below) and enforces strict non-crossing (lower <= upper).
    """

    def __init__(
        self,
        alpha_low: float = 0.025,
        alpha_high: float = 0.975,
        iterations: int = 350,
        learning_rate: float = 0.05,
        depth: int = 4,
        l2_leaf_reg: float = 5.0,
        random_seed: int = 42
    ):
        self.alpha_low = alpha_low
        self.alpha_high = alpha_high

        common_params = dict(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            verbose=0,
            random_seed=random_seed,
            allow_writing_files=False
        )
        self.model_gg_low = CatBoostRegressor(loss_function=f"Quantile:alpha={alpha_low}", **common_params)
        self.model_gg_high = CatBoostRegressor(loss_function=f"Quantile:alpha={alpha_high}", **common_params)
        self.model_d_low = CatBoostRegressor(loss_function=f"Quantile:alpha={alpha_low}", **common_params)
        self.model_d_high = CatBoostRegressor(loss_function=f"Quantile:alpha={alpha_high}", **common_params)

    def fit(
        self,
        X: np.ndarray,
        y_res_gg: np.ndarray,
        y_res_d: np.ndarray,
        d_fit_mask: Optional[np.ndarray] = None
    ) -> "CatBoostQuantileSurrogate":
        self.model_gg_low.fit(X, y_res_gg)
        self.model_gg_high.fit(X, y_res_gg)

        if d_fit_mask is not None:
            mask = np.asarray(d_fit_mask, dtype=bool)
            X_d, y_d_fit = X[mask], y_res_d[mask]
        else:
            X_d, y_d_fit = X, y_res_d

        self.model_d_low.fit(X_d, y_d_fit)
        self.model_d_high.fit(X_d, y_d_fit)
        return self

    def predict(
        self,
        X: np.ndarray,
        val_gg_dar: np.ndarray,
        val_d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None,
        apply_isotonic: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        gg_lo_raw = np.clip(val_gg_dar + self.model_gg_low.predict(X), 0.01, 1.0)
        gg_hi_raw = np.clip(val_gg_dar + self.model_gg_high.predict(X), 0.01, 1.0)
        d_lo_raw = np.maximum(val_d_dar + self.model_d_low.predict(X), 0.0)
        d_hi_raw = np.maximum(val_d_dar + self.model_d_high.predict(X), 0.0)

        # Enforce non-crossing before specimen-wise isotonic projection
        gg_lo = np.minimum(gg_lo_raw, gg_hi_raw)
        gg_hi = np.maximum(gg_lo_raw, gg_hi_raw)
        d_lo = np.minimum(d_lo_raw, d_hi_raw)
        d_hi = np.maximum(d_lo_raw, d_hi_raw)

        if apply_isotonic and specimen_ids is not None and strains is not None:
            gg_lo = np.array(gg_lo, copy=True)
            gg_hi = np.array(gg_hi, copy=True)
            d_lo = np.array(d_lo, copy=True)
            d_hi = np.array(d_hi, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                gg_lo[idx] = enforce_monotonicity(
                    strains[idx], gg_lo[idx], direction="decreasing", anchor_at_zero=False
                )
                gg_hi[idx] = enforce_monotonicity(
                    strains[idx], gg_hi[idx], direction="decreasing", anchor_at_zero=False
                )
                d_lo[idx] = enforce_monotonicity(strains[idx], d_lo[idx], direction="increasing")
                d_hi[idx] = enforce_monotonicity(strains[idx], d_hi[idx], direction="increasing")

            # Pointwise min/max of two monotonic curves preserves monotonicity and guarantees lo <= hi
            gg_lo, gg_hi = np.minimum(gg_lo, gg_hi), np.maximum(gg_lo, gg_hi)
            d_lo, d_hi = np.minimum(d_lo, d_hi), np.maximum(d_lo, d_hi)

        return gg_lo, gg_hi, d_lo, d_hi


class CQRPredictor:
    """
    Conformalized Quantile Regression (Romano et al., 2019) for strain-adaptive
    heteroscedastic prediction intervals with guaranteed finite-sample coverage.

    Supports:
    - mode="scaled" (default): Normalizes conformity errors by the local quantile spread
      w_i = max(q_high - q_low, eps), preserving tight small-strain trumpet intervals
      while matching target conditional coverage at large nonlinear strains.
    - mode="additive": Classic additive CQR score E_i = max(q_low - y, y - q_high).
    """

    def __init__(
        self,
        alpha: float = 0.05,
        mode: str = "scaled",
        min_width_gg: float = 1e-3,
        min_width_d: float = 0.1
    ):
        mode_norm = mode.strip().lower()
        if mode_norm not in ("scaled", "additive"):
            raise ValueError(f"Unsupported CQR mode '{mode}'. Use 'scaled' or 'additive'.")
        self.alpha = alpha
        self.mode = mode_norm
        self.min_width_gg = min_width_gg
        self.min_width_d = min_width_d
        self.q_gg: Optional[float] = None
        self.q_d: Optional[float] = None

    def calibrate(
        self,
        y_gg_true: np.ndarray,
        gg_q_low: np.ndarray,
        gg_q_high: np.ndarray,
        y_d_true: np.ndarray,
        d_q_low: np.ndarray,
        d_q_high: np.ndarray
    ) -> "CQRPredictor":
        """Compute finite-sample conformal quantile corrections from OOF quantile bounds."""
        y_gg_true = np.asarray(y_gg_true, dtype=float)
        gg_lo = np.minimum(gg_q_low, gg_q_high)
        gg_hi = np.maximum(gg_q_low, gg_q_high)
        scores_gg = np.maximum(gg_lo - y_gg_true, y_gg_true - gg_hi)
        if self.mode == "scaled":
            w_gg = np.maximum(gg_hi - gg_lo, self.min_width_gg)
            scores_gg = scores_gg / w_gg

        n_gg = len(scores_gg)
        q_level_gg = np.clip(np.ceil((n_gg + 1) * (1.0 - self.alpha)) / n_gg, 0.0, 1.0)
        self.q_gg = float(np.quantile(scores_gg, q_level_gg))

        y_d_true = np.asarray(y_d_true, dtype=float)
        d_lo = np.minimum(d_q_low, d_q_high)
        d_hi = np.maximum(d_q_low, d_q_high)
        scores_d = np.maximum(d_lo - y_d_true, y_d_true - d_hi)
        if self.mode == "scaled":
            w_d = np.maximum(d_hi - d_lo, self.min_width_d)
            scores_d = scores_d / w_d

        n_d = len(scores_d)
        q_level_d = np.clip(np.ceil((n_d + 1) * (1.0 - self.alpha)) / n_d, 0.0, 1.0)
        self.q_d = float(np.quantile(scores_d, q_level_d))
        return self

    def predict_intervals(
        self,
        gg_q_low: np.ndarray,
        gg_q_high: np.ndarray,
        d_q_low: np.ndarray,
        d_q_high: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None,
        apply_isotonic: bool = True
    ) -> Dict[str, np.ndarray]:
        """Construct conformalized, physically bounded, monotonically projected intervals."""
        if self.q_gg is None or self.q_d is None:
            raise ValueError("CQRPredictor must be calibrated before predicting intervals.")

        gg_lo = np.minimum(gg_q_low, gg_q_high)
        gg_hi = np.maximum(gg_q_low, gg_q_high)
        d_lo = np.minimum(d_q_low, d_q_high)
        d_hi = np.maximum(d_q_low, d_q_high)

        if self.mode == "scaled":
            w_gg = np.maximum(gg_hi - gg_lo, self.min_width_gg)
            w_d = np.maximum(d_hi - d_lo, self.min_width_d)
            gg_lower = gg_lo - self.q_gg * w_gg
            gg_upper = gg_hi + self.q_gg * w_gg
            d_lower = d_lo - self.q_d * w_d
            d_upper = d_hi + self.q_d * w_d
        else:
            gg_lower = gg_lo - self.q_gg
            gg_upper = gg_hi + self.q_gg
            d_lower = d_lo - self.q_d
            d_upper = d_hi + self.q_d

        gg_lower = np.clip(gg_lower, 0.01, 1.0)
        gg_upper = np.clip(gg_upper, 0.01, 1.0)
        d_lower = np.maximum(d_lower, 0.0)
        d_upper = np.maximum(d_upper, 0.0)

        gg_lower, gg_upper = np.minimum(gg_lower, gg_upper), np.maximum(gg_lower, gg_upper)
        d_lower, d_upper = np.minimum(d_lower, d_upper), np.maximum(d_lower, d_upper)

        if apply_isotonic and specimen_ids is not None and strains is not None:
            gg_lower = np.array(gg_lower, copy=True)
            gg_upper = np.array(gg_upper, copy=True)
            d_lower = np.array(d_lower, copy=True)
            d_upper = np.array(d_upper, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                gg_lower[idx] = enforce_monotonicity(
                    strains[idx], gg_lower[idx], direction="decreasing", anchor_at_zero=False
                )
                gg_upper[idx] = enforce_monotonicity(
                    strains[idx], gg_upper[idx], direction="decreasing", anchor_at_zero=False
                )
                d_lower[idx] = enforce_monotonicity(strains[idx], d_lower[idx], direction="increasing")
                d_upper[idx] = enforce_monotonicity(strains[idx], d_upper[idx], direction="increasing")

            gg_lower, gg_upper = np.minimum(gg_lower, gg_upper), np.maximum(gg_lower, gg_upper)
            d_lower, d_upper = np.minimum(d_lower, d_upper), np.maximum(d_lower, d_upper)

        return {
            "gg_ci_lower": gg_lower,
            "gg_ci_upper": gg_upper,
            "d_ci_lower": d_lower,
            "d_ci_upper": d_upper,
            "q_gg": self.q_gg,
            "q_d": self.q_d
        }


def compute_uq_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.05
) -> Dict[str, float]:
    """
    Compute Empirical Coverage [%], Mean Prediction Interval Width (MPIW),
    and Winkler Score for interval predictions at level (1 - alpha).
    """
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if len(y_true) == 0:
        return {"coverage_pct": 0.0, "mpiw": 0.0, "winkler_score": 0.0}

    covered = (y_true >= lower) & (y_true <= upper)
    width = np.maximum(upper - lower, 0.0)
    penalty_low = (2.0 / alpha) * np.maximum(lower - y_true, 0.0)
    penalty_high = (2.0 / alpha) * np.maximum(y_true - upper, 0.0)
    winkler = width + penalty_low + penalty_high

    return {
        "coverage_pct": float(np.mean(covered) * 100.0),
        "mpiw": float(np.mean(width)),
        "winkler_score": float(np.mean(winkler))
    }


class BlackBoxCatBoostSurrogate:
    """
    Pure data-driven black-box CatBoost baseline predicting G/Gmax and D directly
    from soil index and strain features WITHOUT Darendeli/Hardin physics priors
    or residual decomposition (used for OOD extrapolation & physics auditing).
    """

    RAW_FEATURE_NAMES = [
        "Density_Mg_m3",
        "Void_Ratio",
        "PI_pct",
        "LL_pct",
        "Water_Content_pct",
        "OCR",
        "log_confining",
        "log_gamma",
        "Fe_jamiolkowski",
        "Fe_hardin",
        "liquidity_index"
    ]

    def __init__(
        self,
        iterations: int = 350,
        learning_rate: float = 0.06,
        depth: int = 6,
        l2_leaf_reg: float = 3.0,
        random_seed: int = 42,
        enforce_monotone_constraints: bool = True
    ):
        self.pa = 100.0
        self.gamma_feature_idx = self.RAW_FEATURE_NAMES.index("log_gamma")
        mc_gg = {self.gamma_feature_idx: -1} if enforce_monotone_constraints else None
        mc_d = {self.gamma_feature_idx: 1} if enforce_monotone_constraints else None

        self.model_gg = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            monotone_constraints=mc_gg,
            verbose=0,
            random_seed=random_seed,
            allow_writing_files=False
        )
        self.model_d = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            monotone_constraints=mc_d,
            verbose=0,
            random_seed=random_seed,
            allow_writing_files=False
        )

    def extract_raw_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract strictly non-prior soil index, stress, and log-strain features."""
        e = df["Void_Ratio"].values
        pi = df["PI_pct"].values
        ll = df["LL_pct"].values if "LL_pct" in df.columns else (pi + 20.0)
        w = df["Water_Content_pct"].values if "Water_Content_pct" in df.columns else (e * 36.0).clip(10.0, 90.0)
        ocr = df["OCR"].values if "OCR" in df.columns else np.ones(len(df))
        s0 = df["Confining_Pressure_kPa"].values
        gamma = df["Shear_Strain_pct"].values
        density = df["Density_Mg_m3"].values

        log_gamma = np.log10(np.maximum(gamma, 1e-6))
        log_confining = np.log10(np.maximum(s0 / self.pa, 1e-3))
        fe_jam = e ** (-1.3)
        fe_hardin = (2.973 - e) ** 2 / (1.0 + e)
        liquidity_index = (w - (ll - pi)) / np.maximum(pi, 1.0)

        feat_dict = {
            "Density_Mg_m3": density,
            "Void_Ratio": e,
            "PI_pct": pi,
            "LL_pct": ll,
            "Water_Content_pct": w,
            "OCR": ocr,
            "log_confining": log_confining,
            "log_gamma": log_gamma,
            "Fe_jamiolkowski": fe_jam,
            "Fe_hardin": fe_hardin,
            "liquidity_index": liquidity_index
        }
        return np.column_stack([feat_dict[c] for c in self.RAW_FEATURE_NAMES])

    def fit(self, X_raw: np.ndarray, y_gg: np.ndarray, y_d: np.ndarray) -> "BlackBoxCatBoostSurrogate":
        self.model_gg.fit(X_raw, y_gg)
        self.model_d.fit(X_raw, y_d)
        return self

    def predict(
        self,
        X_raw: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None,
        apply_isotonic: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        pred_gg = np.clip(self.model_gg.predict(X_raw), 0.01, 1.0)
        pred_d = np.maximum(self.model_d.predict(X_raw), 0.0)

        if apply_isotonic and specimen_ids is not None and strains is not None:
            pred_gg = np.array(pred_gg, copy=True)
            pred_d = np.array(pred_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                pred_gg[idx] = enforce_monotonicity(strains[idx], pred_gg[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")

        return pred_gg, pred_d
