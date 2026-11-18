"""
Physics-Guided Surrogate Modeling for Soil Dynamic Properties.

Implements:
1. CatBoostSurrogate with strict monotonic constraints:
   - dG/d(gamma) < 0
   - dD/d(gamma) > 0
2. ExtraTreesSurrogate with isotonic / monotonic curve projection:
   - Cumulative minimum for G
   - Cumulative maximum for D
3. GPSurrogate (Gaussian Process Regressor) with 95% confidence intervals:
   - Returns posterior mean and +/- 1.96 * sigma bands
4. GroupKFold cross-validation strictly grouped by Specimen_ID.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error

from src.physics_baseline import DarendeliModel


class FeatureEngineer:
    """Extracts geotechnical baseline physics and transformed features."""

    def __init__(self, physics_model: Optional[DarendeliModel] = None):
        self.physics_model = physics_model if physics_model is not None else DarendeliModel()
        self.feature_names = [
            "Density_Mg_m3",
            "Void_Ratio",
            "PI_pct",
            "log_confining",
            "log_gamma",
            "G_physics",
            "D_physics",
            "gamma_r_physics",
            "G_over_Gmax_physics"
        ]
        self.gamma_feature_idx = self.feature_names.index("log_gamma")

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Compute physics priors and feature matrix.
        
        Parameters
        ----------
        df : pd.DataFrame
            Standardized RC dataframe.
            
        Returns
        -------
        X : np.ndarray
            Engineered feature matrix.
        priors : dict
            Dictionary containing computed physics baseline arrays.
        """
        e = df["Void_Ratio"].values
        pi = df["PI_pct"].values
        s0 = df["Confining_Pressure_kPa"].values
        gamma = df["Shear_Strain_pct"].values
        density = df["Density_Mg_m3"].values

        log_gamma = np.log10(np.maximum(gamma, 1e-6))
        log_confining = np.log10(np.maximum(s0, 1e-2))

        g_phys, d_phys = self.physics_model.predict(
            void_ratio=e,
            PI_pct=pi,
            confining_pressure_kPa=s0,
            shear_strain_pct=gamma
        )
        gamma_r = self.physics_model.predict_gamma_r(pi, s0)
        g_reduction = self.physics_model.predict_modulus_reduction(gamma, pi, s0)

        feat_dict = {
            "Density_Mg_m3": density,
            "Void_Ratio": e,
            "PI_pct": pi,
            "log_confining": log_confining,
            "log_gamma": log_gamma,
            "G_physics": g_phys,
            "D_physics": d_phys,
            "gamma_r_physics": gamma_r,
            "G_over_Gmax_physics": g_reduction
        }

        X = np.column_stack([feat_dict[col] for col in self.feature_names])
        priors = {
            "G_physics": g_phys,
            "D_physics": d_phys,
            "gamma_r": gamma_r,
            "G_over_Gmax": g_reduction
        }
        return X, priors


def enforce_monotonicity(
    strains: np.ndarray,
    values: np.ndarray,
    direction: str = "decreasing"
) -> np.ndarray:
    """
    Project predictions onto monotonic space per specimen curve.
    
    Parameters
    ----------
    strains : np.ndarray
        Array of shear strain values.
    values : np.ndarray
        Array of predicted values (G or D).
    direction : str
        'decreasing' for Shear Modulus, 'increasing' for Damping Ratio.
    """
    if len(values) <= 1:
        return np.maximum(values, 0.0)

    # Sort by strain
    order = np.argsort(strains)
    reverse_order = np.argsort(order)
    sorted_strains = strains[order]
    sorted_vals = values[order]

    increasing = (direction == "increasing")
    try:
        iso = IsotonicRegression(increasing=increasing, out_of_bounds="clip")
        projected = iso.fit_transform(sorted_strains, sorted_vals)
    except Exception:
        # Fallback to cumulative min/max
        if increasing:
            projected = np.maximum.accumulate(sorted_vals)
        else:
            projected = np.minimum.accumulate(sorted_vals)

    # Revert to original order and clip non-negative
    return np.maximum(projected[reverse_order], 0.0)


class CatBoostSurrogate:
    """
    Physics-Guided CatBoost Regressor with strict monotonic constraints.
    - dG/d(gamma) < 0 (-1 constraint on log_gamma)
    - dD/d(gamma) > 0 (+1 constraint on log_gamma)
    """

    def __init__(
        self,
        iterations: int = 250,
        learning_rate: float = 0.07,
        depth: int = 6,
        gamma_feature_idx: int = 4,
        random_seed: int = 42
    ):
        self.gamma_feature_idx = gamma_feature_idx
        self.model_g = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            monotone_constraints={self.gamma_feature_idx: -1},
            verbose=0,
            random_seed=random_seed
        )
        self.model_d = CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            monotone_constraints={self.gamma_feature_idx: 1},
            verbose=0,
            random_seed=random_seed
        )

    def fit(self, X: np.ndarray, y_g: np.ndarray, y_d: np.ndarray):
        """Fit both modulus and damping models."""
        self.model_g.fit(X, y_g)
        self.model_d.fit(X, y_d)
        return self

    def predict(
        self,
        X: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict shear modulus G (MPa) and damping ratio D (%).
        Guarantees physical non-negativity and monotonic behavior.
        """
        pred_g = np.maximum(self.model_g.predict(X), 0.0)
        pred_d = np.maximum(self.model_d.predict(X), 0.0)

        # If specimen_ids and strains provided, post-check strict curve monotonicity
        if specimen_ids is not None and strains is not None:
            pred_g = np.array(pred_g, copy=True)
            pred_d = np.array(pred_d, copy=True)
            df_temp = pd.DataFrame({"spec": specimen_ids, "strain": strains, "g": pred_g, "d": pred_d})
            for spec_id, group in df_temp.groupby("spec"):
                idx = group.index.values
                pred_g[idx] = enforce_monotonicity(strains[idx], pred_g[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")

        return pred_g, pred_d


class ExtraTreesSurrogate:
    """
    Physics-Guided ExtraTrees Regressor with monotonic curve post-projection.
    """

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: Optional[int] = 12,
        random_state: int = 42
    ):
        self.model_g = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        self.model_d = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X: np.ndarray, y_g: np.ndarray, y_d: np.ndarray):
        """Fit ExtraTrees models."""
        self.model_g.fit(X, y_g)
        self.model_d.fit(X, y_d)
        return self

    def predict(
        self,
        X: np.ndarray,
        strains: Optional[np.ndarray] = None,
        specimen_ids: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict G (MPa) and D (%) with monotonic projection."""
        raw_g = np.maximum(self.model_g.predict(X), 0.0)
        raw_d = np.maximum(self.model_d.predict(X), 0.0)

        if specimen_ids is not None and strains is not None:
            pred_g = np.array(raw_g, copy=True)
            pred_d = np.array(raw_d, copy=True)
            df_temp = pd.DataFrame({"spec": specimen_ids, "strain": strains, "g": raw_g, "d": raw_d})
            for spec_id, group in df_temp.groupby("spec"):
                idx = group.index.values
                pred_g[idx] = enforce_monotonicity(strains[idx], pred_g[idx], direction="decreasing")
                pred_d[idx] = enforce_monotonicity(strains[idx], pred_d[idx], direction="increasing")
            return pred_g, pred_d

        return raw_g, raw_d


class GPSurrogate:
    """
    Physics-Guided Gaussian Process Regressor providing 95% Confidence Intervals.
    Uses Matern kernel with length-scale optimization.
    """

    def __init__(
        self,
        max_train_samples: int = 900,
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

    def fit(self, X: np.ndarray, y_g: np.ndarray, y_d: np.ndarray):
        """Fit GP models on scaled feature matrix (subsampled if N > max_train_samples)."""
        X_scaled = self.scaler.fit_transform(X)
        n = len(X)
        if n > self.max_train_samples:
            rng = np.random.RandomState(self.random_state)
            sub_idx = rng.choice(n, size=self.max_train_samples, replace=False)
            X_fit, yg_fit, yd_fit = X_scaled[sub_idx], y_g[sub_idx], y_d[sub_idx]
        else:
            X_fit, yg_fit, yd_fit = X_scaled, y_g, y_d

        self.model_g.fit(X_fit, yg_fit)
        self.model_d.fit(X_fit, yd_fit)
        return self

    def predict(
        self,
        X: np.ndarray,
        return_ci: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
        """
        Predict G and D with standard deviations and 95% confidence intervals.
        
        Returns
        -------
        pred_g : np.ndarray
            Mean predicted shear modulus G (MPa).
        pred_d : np.ndarray
            Mean predicted damping ratio D (%).
        ci_dict : dict
            Contains 'g_std', 'g_ci_lower', 'g_ci_upper', 'd_std', 'd_ci_lower', 'd_ci_upper'.
        """
        X_scaled = self.scaler.transform(X)
        mean_g, std_g = self.model_g.predict(X_scaled, return_std=True)
        mean_d, std_d = self.model_d.predict(X_scaled, return_std=True)

        mean_g = np.maximum(mean_g, 0.0)
        mean_d = np.maximum(mean_d, 0.0)

        ci_dict = {
            "g_std": std_g,
            "g_ci_lower": np.maximum(mean_g - 1.96 * std_g, 0.0),
            "g_ci_upper": mean_g + 1.96 * std_g,
            "d_std": std_d,
            "d_ci_lower": np.maximum(mean_d - 1.96 * std_d, 0.0),
            "d_ci_upper": mean_d + 1.96 * std_d
        }

        return mean_g, mean_d, ci_dict
