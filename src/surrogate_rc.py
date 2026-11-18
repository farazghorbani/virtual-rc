"""
Physics-Guided Surrogate Modeling for Soil Dynamic Properties.

Upgraded Publication-Grade Pipeline:
1. FeatureEngineer: Rich geotechnical index features & dimensionless physics interactions.
2. Log-Ratio Target Transformations:
   - Modulus: delta_log10_G = log10(G_meas) - log10(G_Darendeli)
   - Damping: delta_D = D_meas - D_Darendeli
3. Monotonic Physics-Constrained Models:
   - CatBoostSurrogate (monotone_constraints)
   - LightGBMSurrogate (monotone_constraints)
   - ExtraTreesSurrogate (isotonic curve projection)
   - GPSurrogate (Matern-kernel Gaussian Process Regressor)
4. PhysicsEnsembleSurrogate (monotonically constrained blend)
5. ConformalPredictor: Split/CV Conformal 95% Confidence Intervals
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

from src.physics_baseline import DarendeliModel, HardinDrnevichModel


class FeatureEngineer:
    """Extracts geotechnical baseline physics and transformed features."""

    def __init__(
        self,
        darendeli_model: Optional[DarendeliModel] = None,
        hd_model: Optional[HardinDrnevichModel] = None
    ):
        self.darendeli_model = darendeli_model if darendeli_model is not None else DarendeliModel()
        self.hd_model = hd_model if hd_model is not None else HardinDrnevichModel()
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
            "log_G_darendeli",
            "D_darendeli",
            "G_over_Gmax_darendeli",
            "G_hd",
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

        # 1. Physics Baselines
        g_dar, d_dar = self.darendeli_model.predict(
            void_ratio=e,
            PI_pct=pi,
            confining_pressure_kPa=s0,
            shear_strain_pct=gamma,
            OCR=ocr
        )
        gamma_r = self.darendeli_model.predict_gamma_r(pi, s0, OCR=ocr)
        g_red_dar = self.darendeli_model.predict_modulus_reduction(gamma, pi, s0, OCR=ocr)

        g_hd, d_hd = self.hd_model.predict(
            void_ratio=e,
            confining_pressure_kPa=s0,
            shear_strain_pct=gamma
        )

        # 2. Dimensionless Physics Interaction Features
        log_gamma = np.log10(np.maximum(gamma, 1e-6))
        log_confining = np.log10(np.maximum(s0 / self.pa, 1e-3))
        norm_strain = gamma / np.maximum(gamma_r, 1e-6)
        fe_jam = e ** (-1.3)
        fe_hardin = (2.973 - e) ** 2 / (1.0 + e)
        liquidity_index = (w - (ll - pi)) / np.maximum(pi, 1.0)
        log_g_dar = np.log10(np.maximum(g_dar, 1e-2))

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
            "log_G_darendeli": log_g_dar,
            "D_darendeli": d_dar,
            "G_over_Gmax_darendeli": g_red_dar,
            "G_hd": g_hd,
            "D_hd": d_hd
        }

        X = np.column_stack([feat_dict[col] for col in self.feature_names])
        priors = {
            "G_darendeli": g_dar,
            "D_darendeli": d_dar,
            "log_G_darendeli": log_g_dar,
            "gamma_r": gamma_r,
            "G_over_Gmax": g_red_dar,
            "G_hd": g_hd,
            "D_hd": d_hd
        }
        return X, priors


def enforce_monotonicity(
    strains: np.ndarray,
    values: np.ndarray,
    direction: str = "decreasing"
) -> np.ndarray:
    """Project predictions onto monotonic space per specimen curve."""
    if len(values) <= 1:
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

    return np.maximum(projected[reverse_order], 0.0)


class CatBoostSurrogate:
    """
    Physics-Guided CatBoost Regressor with monotonic constraints and log-ratio target.
    - Modulus: delta_log10_G = log10(G_meas) - log10(G_Darendeli)
    - Damping: delta_D = D_meas - D_Darendeli
    """

    def __init__(
        self,
        iterations: int = 350,
        learning_rate: float = 0.06,
        depth: int = 6,
        l2_leaf_reg: float = 3.0,
        gamma_feature_idx: int = 7,
        random_seed: int = 42
    ):
        self.gamma_feature_idx = gamma_feature_idx
        self.model_g = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            monotone_constraints={self.gamma_feature_idx: -1},
            verbose=0,
            random_seed=random_seed
        )
        self.model_d = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            monotone_constraints={self.gamma_feature_idx: 1},
            verbose=0,
            random_seed=random_seed
        )

    def fit(self, X: np.ndarray, y_log_g_res: np.ndarray, y_d_res: np.ndarray):
        self.model_g.fit(X, y_log_g_res)
        self.model_d.fit(X, y_d_res)
        return self

    def predict(
        self,
        X: np.ndarray,
        log_g_dar: np.ndarray,
        d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        pred_res_log_g = self.model_g.predict(X)
        pred_g = 10.0 ** (log_g_dar + pred_res_log_g)

        pred_res_d = self.model_d.predict(X)
        pred_d = np.maximum(d_dar + pred_res_d, 0.0)

        if specimen_ids is not None and strains is not None:
            pred_g = np.array(pred_g, copy=True)
            pred_d = np.array(pred_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                pred_g[idx] = enforce_monotonicity(strains[idx], pred_g[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")

        return pred_g, pred_d


class LightGBMSurrogate:
    """
    Physics-Guided LightGBM Regressor with monotonic constraints and log-ratio target.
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
        mc_g = [0] * n_features
        mc_g[gamma_feature_idx] = -1
        mc_d = [0] * n_features
        mc_d[gamma_feature_idx] = 1

        self.model_g = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            reg_lambda=reg_lambda,
            monotone_constraints=mc_g,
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

    def fit(self, X: np.ndarray, y_log_g_res: np.ndarray, y_d_res: np.ndarray):
        self.model_g.fit(X, y_log_g_res)
        self.model_d.fit(X, y_d_res)
        return self

    def predict(
        self,
        X: np.ndarray,
        log_g_dar: np.ndarray,
        d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        pred_res_log_g = self.model_g.predict(X)
        pred_g = 10.0 ** (log_g_dar + pred_res_log_g)

        pred_res_d = self.model_d.predict(X)
        pred_d = np.maximum(d_dar + pred_res_d, 0.0)

        if specimen_ids is not None and strains is not None:
            pred_g = np.array(pred_g, copy=True)
            pred_d = np.array(pred_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                pred_g[idx] = enforce_monotonicity(strains[idx], pred_g[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")

        return pred_g, pred_d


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
        self.model_g = ExtraTreesRegressor(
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

    def fit(self, X: np.ndarray, y_log_g_res: np.ndarray, y_d_res: np.ndarray):
        self.model_g.fit(X, y_log_g_res)
        self.model_d.fit(X, y_d_res)
        return self

    def predict(
        self,
        X: np.ndarray,
        log_g_dar: np.ndarray,
        d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        pred_res_log_g = self.model_g.predict(X)
        pred_g = 10.0 ** (log_g_dar + pred_res_log_g)

        pred_res_d = self.model_d.predict(X)
        pred_d = np.maximum(d_dar + pred_res_d, 0.0)

        if specimen_ids is not None and strains is not None:
            pred_g = np.array(pred_g, copy=True)
            pred_d = np.array(pred_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                pred_g[idx] = enforce_monotonicity(strains[idx], pred_g[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")

        return pred_g, pred_d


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

        kernel_g = C(1.0, (1e-2, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-1, 1e2), nu=2.5) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0))
        kernel_d = C(1.0, (1e-2, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-1, 1e2), nu=2.5) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1.0))

        self.model_g = GaussianProcessRegressor(
            kernel=kernel_g,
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

    def fit(self, X: np.ndarray, y_log_g_res: np.ndarray, y_d_res: np.ndarray):
        X_scaled = self.scaler.fit_transform(X)
        n = len(X)
        if n > self.max_train_samples:
            rng = np.random.RandomState(self.random_state)
            sub_idx = rng.choice(n, size=self.max_train_samples, replace=False)
            X_fit, yg_fit, yd_fit = X_scaled[sub_idx], y_log_g_res[sub_idx], y_d_res[sub_idx]
        else:
            X_fit, yg_fit, yd_fit = X_scaled, y_log_g_res, y_d_res

        self.model_g.fit(X_fit, yg_fit)
        self.model_d.fit(X_fit, yd_fit)
        return self

    def predict(
        self,
        X: np.ndarray,
        log_g_dar: np.ndarray,
        d_dar: np.ndarray,
        return_ci: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
        X_scaled = self.scaler.transform(X)
        mean_res_g, std_res_g = self.model_g.predict(X_scaled, return_std=True)
        mean_res_d, std_res_d = self.model_d.predict(X_scaled, return_std=True)

        mean_g = 10.0 ** (log_g_dar + mean_res_g)
        mean_d = np.maximum(d_dar + mean_res_d, 0.0)

        # 95% Confidence Intervals
        g_low = 10.0 ** (log_g_dar + mean_res_g - 1.96 * std_res_g)
        g_high = 10.0 ** (log_g_dar + mean_res_g + 1.96 * std_res_g)
        d_low = np.maximum(d_dar + mean_res_d - 1.96 * std_res_d, 0.0)
        d_high = d_dar + mean_res_d + 1.96 * std_res_d

        ci_dict = {
            "g_std": std_res_g,
            "g_ci_lower": g_low,
            "g_ci_upper": g_high,
            "d_std": std_res_d,
            "d_ci_lower": d_low,
            "d_ci_upper": d_high
        }

        return mean_g, mean_d, ci_dict


class PhysicsEnsembleSurrogate:
    """
    Physics-Constrained Blending Ensemble combining CatBoost, LightGBM, and ExtraTrees.
    Enforces strict physical monotonicity on the blended curves.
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

    def fit(self, X: np.ndarray, y_log_g_res: np.ndarray, y_d_res: np.ndarray):
        self.cb.fit(X, y_log_g_res, y_d_res)
        self.lgb.fit(X, y_log_g_res, y_d_res)
        self.et.fit(X, y_log_g_res, y_d_res)
        return self

    def predict(
        self,
        X: np.ndarray,
        log_g_dar: np.ndarray,
        d_dar: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        g_cb, d_cb = self.cb.predict(X, log_g_dar, d_dar)
        g_lgb, d_lgb = self.lgb.predict(X, log_g_dar, d_dar)
        g_et, d_et = self.et.predict(X, log_g_dar, d_dar)

        # Weighted blend (40% CatBoost, 35% ExtraTrees, 25% LightGBM)
        blend_g = 0.40 * g_cb + 0.35 * g_et + 0.25 * g_lgb
        blend_d = 0.40 * d_cb + 0.35 * d_et + 0.25 * d_lgb

        if specimen_ids is not None and strains is not None:
            blend_g = np.array(blend_g, copy=True)
            blend_d = np.array(blend_d, copy=True)
            for spec in np.unique(specimen_ids):
                idx = np.where(specimen_ids == spec)[0]
                blend_g[idx] = enforce_monotonicity(strains[idx], blend_g[idx], direction="decreasing")
                blend_d[idx] = enforce_monotonicity(strains[idx], blend_d[idx], direction="increasing")

        return blend_g, blend_d


class ConformalPredictor:
    """
    Split/CV Conformal Prediction providing guaranteed 95% coverage intervals.
    Uses log-scale nonconformity for modulus and absolute nonconformity for damping.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.q_g = None
        self.q_d = None

    def calibrate(
        self,
        y_g_true: np.ndarray,
        y_g_pred: np.ndarray,
        y_d_true: np.ndarray,
        y_d_pred: np.ndarray
    ):
        """Compute nonconformity quantiles from out-of-fold predictions."""
        # Log nonconformity score for G
        s_g = np.abs(np.log10(np.maximum(y_g_true, 1e-4)) - np.log10(np.maximum(y_g_pred, 1e-4)))
        n_g = len(s_g)
        quantile_level_g = np.clip(np.ceil((n_g + 1) * (1.0 - self.alpha)) / n_g, 0.0, 1.0)
        self.q_g = float(np.quantile(s_g, quantile_level_g))

        # Absolute nonconformity score for D
        s_d = np.abs(y_d_true - y_d_pred)
        n_d = len(s_d)
        quantile_level_d = np.clip(np.ceil((n_d + 1) * (1.0 - self.alpha)) / n_d, 0.0, 1.0)
        self.q_d = float(np.quantile(s_d, quantile_level_d))

        return self

    def predict_intervals(
        self,
        y_g_pred: np.ndarray,
        y_d_pred: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Compute 95% conformal prediction intervals around point predictions."""
        if self.q_g is None or self.q_d is None:
            raise ValueError("ConformalPredictor must be calibrated before predicting intervals.")

        g_lower = y_g_pred * (10.0 ** (-self.q_g))
        g_upper = y_g_pred * (10.0 ** (+self.q_g))

        d_lower = np.maximum(y_d_pred - self.q_d, 0.0)
        d_upper = y_d_pred + self.q_d

        return {
            "g_ci_lower": g_lower,
            "g_ci_upper": g_upper,
            "d_ci_lower": d_lower,
            "d_ci_upper": d_upper,
            "q_g_log": self.q_g,
            "q_d_abs": self.q_d
        }
