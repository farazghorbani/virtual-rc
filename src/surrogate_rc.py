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
5. Field Vs / Bender-Element Gmax-Anchored Modulus Reconstruction:
   G_reconstructed(gamma) = (G/Gmax)_pred * Gmax
"""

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
        monotone_constraints: Optional[Union[bool, dict]] = None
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
                mc_d = monotone_constraints
            else:
                self.enforce_monotone_constraints = False
                mc_gg = None
                mc_d = None
        else:
            self.enforce_monotone_constraints = enforce_monotone_constraints
            mc_gg = {self.gamma_feature_idx: -1} if enforce_monotone_constraints else None
            mc_d = {self.gamma_feature_idx: 1} if enforce_monotone_constraints else None

        self.model_gg = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            monotone_constraints=mc_gg,
            verbose=0,
            random_seed=random_seed
        )
        self.model_d = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            monotone_constraints=mc_d,
            verbose=0,
            random_seed=random_seed
        )

    def fit(self, X: np.ndarray, y_res_gg: np.ndarray, y_res_d: np.ndarray):
        self.model_gg.fit(X, y_res_gg)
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
        random_state: int = 42
    ):
        self.gamma_feature_idx = gamma_feature_idx
        mc_gg = [0] * n_features
        mc_gg[gamma_feature_idx] = -1
        mc_d = [0] * n_features
        mc_d[gamma_feature_idx] = 1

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

    def fit(self, X: np.ndarray, y_res_gg: np.ndarray, y_res_d: np.ndarray):
        self.model_gg.fit(X, y_res_gg)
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

    def fit(self, X: np.ndarray, y_res_gg: np.ndarray, y_res_d: np.ndarray):
        self.model_gg.fit(X, y_res_gg)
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
    Enforces strict physical monotonicity on G/Gmax and Damping D.
    """

    def __init__(
        self,
        gamma_feature_idx: int = 7,
        n_features: int = 17,
        random_state: int = 42
    ):
        self.cb = CatBoostSurrogate(iterations=350, learning_rate=0.06, depth=6, gamma_feature_idx=gamma_feature_idx, random_seed=random_state)
        self.lgb = LightGBMSurrogate(n_estimators=250, learning_rate=0.06, max_depth=6, gamma_feature_idx=gamma_feature_idx, n_features=n_features, random_state=random_state)
        self.et = ExtraTreesSurrogate(n_estimators=200, max_depth=14, min_samples_split=4, random_state=random_state)

    def fit(self, X: np.ndarray, y_res_gg: np.ndarray, y_res_d: np.ndarray):
        self.cb.fit(X, y_res_gg, y_res_d)
        self.lgb.fit(X, y_res_gg, y_res_d)
        self.et.fit(X, y_res_gg, y_res_d)
        return self

    def predict(
        self,
        X: np.ndarray,
        val_gg_dar: np.ndarray,
        val_d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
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
