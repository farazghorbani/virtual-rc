"""
Analytical Physics Baselines for Soil Dynamic Properties.

Includes:
1. Hardin-Drnevich (1972) hyperbolic backbone and damping formulations.
2. Darendeli (2001) calibrated empirical model for cohesive soils (G/Gmax and Damping).
"""

from typing import Union, Tuple, Optional
import numpy as np
import pandas as pd


class HardinDrnevichModel:
    """
    Hardin-Drnevich (1972) analytical baseline model for soil dynamic response.
    
    Equations:
    - Gmax = A * F(e) * (sigma0 / pa)^n
      where F(e) = (2.973 - e)^2 / (1 + e)
    - G / Gmax = 1 / (1 + gamma / gamma_r)
    - D = D_min + D_max * (1 - G / Gmax)
    """

    def __init__(
        self,
        A: float = 19.63,
        n: float = 0.5,
        pa: float = 100.0,
        gamma_r0: float = 0.05,
        D_min: float = 1.5,
        D_max: float = 22.0
    ):
        self.A = A
        self.n = n
        self.pa = pa
        self.gamma_r0 = gamma_r0
        self.D_min = D_min
        self.D_max = D_max

    def void_ratio_function(self, void_ratio: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Compute Hardin void ratio function F(e)."""
        e = np.asarray(void_ratio, dtype=float)
        return (2.973 - e) ** 2 / (1.0 + e)

    def predict_gmax(
        self,
        void_ratio: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        OCR: Union[float, np.ndarray] = 1.0,
        k: float = 0.0
    ) -> Union[float, np.ndarray]:
        """
        Predict small-strain maximum shear modulus Gmax (in MPa).
        """
        e = np.asarray(void_ratio, dtype=float)
        s0 = np.asarray(confining_pressure_kPa, dtype=float)
        ocr = np.asarray(OCR, dtype=float)

        fe = self.void_ratio_function(e)
        stress_ratio = np.maximum(s0 / self.pa, 1e-4)
        gmax = self.A * fe * (ocr ** k) * (stress_ratio ** self.n)
        return np.maximum(gmax, 1e-2)

    def predict_modulus_reduction(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        gamma_r: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """
        Predict normalized shear modulus degradation G / Gmax.
        Enforces physical monotonicity: d(G/Gmax)/d(gamma) < 0.
        """
        gamma = np.asarray(shear_strain_pct, dtype=float)
        if gamma_r is None:
            gamma_r = self.gamma_r0
        gr = np.asarray(gamma_r, dtype=float)
        
        ratio = gamma / np.maximum(gr, 1e-6)
        return 1.0 / (1.0 + ratio)

    def predict_damping(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        gamma_r: Optional[Union[float, np.ndarray]] = None,
        D_min: Optional[float] = None,
        D_max: Optional[float] = None
    ) -> Union[float, np.ndarray]:
        """
        Predict damping ratio D (%).
        Enforces physical monotonicity: dD/d(gamma) > 0.
        """
        d_min = self.D_min if D_min is None else D_min
        d_max = self.D_max if D_max is None else D_max
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, gamma_r)
        d = d_min + d_max * (1.0 - g_ratio)
        return np.maximum(d, 0.0)

    def predict(
        self,
        void_ratio: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        shear_strain_pct: Union[float, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict absolute shear modulus G (MPa) and damping ratio D (%).
        """
        gmax = self.predict_gmax(void_ratio, confining_pressure_kPa)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct)
        g = gmax * g_ratio
        d = self.predict_damping(shear_strain_pct)
        return g, d

    def fit_A(self, void_ratio: np.ndarray, confining_pressure_kPa: np.ndarray, gmax_observed: np.ndarray):
        """Calibrate constant A from observed Gmax measurements."""
        fe = self.void_ratio_function(void_ratio)
        stress_ratio = np.maximum(confining_pressure_kPa / self.pa, 1e-4) ** self.n
        denom = fe * stress_ratio
        valid = denom > 1e-4
        if np.any(valid):
            self.A = float(np.median(gmax_observed[valid] / denom[valid]))
        return self


class DarendeliModel:
    """
    Darendeli (2001) empirical standard model for cohesive and cohesionless soils.
    
    Equations:
    - gamma_r = (phi1 + phi2 * PI * OCR^phi3) * (sigma0 / pa)^phi4
    - G / Gmax = 1 / (1 + (gamma / gamma_r)^a)
    - D_min = (phi6 + phi7 * PI * OCR^phi8) * (sigma0 / pa)^phi9 * (1 + phi10 * ln(N))
    - D = D_min + b * D_masing * (G / Gmax)^0.1
    """

    def __init__(
        self,
        A_gmax: float = 19.63,
        pa: float = 100.0,
        phi1: float = 0.0352,
        phi2: float = 0.0010,
        phi3: float = 0.3246,
        phi4: float = 0.3483,
        a_curvature: float = 0.9190,
        phi6: float = 0.8005,
        phi7: float = 0.0129,
        phi8: float = -0.1069,
        phi9: float = -0.2889,
        phi10: float = -0.0547,
        cycles_N: float = 10.0,
        d_scale: float = 18.0
    ):
        self.A_gmax = A_gmax
        self.pa = pa
        self.phi1 = phi1
        self.phi2 = phi2
        self.phi3 = phi3
        self.phi4 = phi4
        self.a_curvature = a_curvature
        self.phi6 = phi6
        self.phi7 = phi7
        self.phi8 = phi8
        self.phi9 = phi9
        self.phi10 = phi10
        self.cycles_N = cycles_N
        self.d_scale = d_scale

    def predict_gamma_r(
        self,
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        OCR: Union[float, np.ndarray] = 1.0
    ) -> Union[float, np.ndarray]:
        """Compute Darendeli reference shear strain gamma_r (%)."""
        pi = np.asarray(PI_pct, dtype=float)
        s0 = np.asarray(confining_pressure_kPa, dtype=float)
        ocr = np.asarray(OCR, dtype=float)

        stress_term = np.maximum(s0 / self.pa, 1e-4) ** self.phi4
        gamma_r = (self.phi1 + self.phi2 * pi * (ocr ** self.phi3)) * stress_term
        return np.maximum(gamma_r, 1e-4)

    def predict_gmax(
        self,
        void_ratio: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict Gmax (in MPa) using Hardin formulation."""
        e = np.asarray(void_ratio, dtype=float)
        s0 = np.asarray(confining_pressure_kPa, dtype=float)
        fe = (2.973 - e) ** 2 / (1.0 + e)
        stress_ratio = np.maximum(s0 / self.pa, 1e-4) ** 0.5
        gmax = self.A_gmax * fe * stress_ratio
        return np.maximum(gmax, 1e-2)

    def predict_modulus_reduction(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        OCR: Union[float, np.ndarray] = 1.0
    ) -> Union[float, np.ndarray]:
        """
        Predict G / Gmax according to Darendeli (2001).
        Enforces physical monotonicity: d(G/Gmax)/d(gamma) < 0.
        """
        gamma = np.asarray(shear_strain_pct, dtype=float)
        gamma_r = self.predict_gamma_r(PI_pct, confining_pressure_kPa, OCR)
        strain_ratio = gamma / gamma_r
        reduction = 1.0 / (1.0 + (strain_ratio ** self.a_curvature))
        return np.clip(reduction, 0.0, 1.0)

    def predict_dmin(
        self,
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        OCR: Union[float, np.ndarray] = 1.0
    ) -> Union[float, np.ndarray]:
        """Predict small-strain minimum damping ratio Dmin (%)."""
        pi = np.asarray(PI_pct, dtype=float)
        s0 = np.asarray(confining_pressure_kPa, dtype=float)
        ocr = np.asarray(OCR, dtype=float)

        stress_term = np.maximum(s0 / self.pa, 1e-4) ** self.phi9
        cycle_factor = 1.0 + self.phi10 * np.log(self.cycles_N)
        dmin = (self.phi6 + self.phi7 * pi * (ocr ** self.phi8)) * stress_term * cycle_factor
        return np.maximum(dmin, 0.2)

    def predict_damping(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        OCR: Union[float, np.ndarray] = 1.0
    ) -> Union[float, np.ndarray]:
        """
        Predict Damping Ratio D (%) according to Darendeli (2001).
        Enforces physical monotonicity: dD/d(gamma) > 0.
        """
        dmin = self.predict_dmin(PI_pct, confining_pressure_kPa, OCR)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa, OCR)
        damping = dmin + self.d_scale * ((1.0 - g_ratio) ** 1.1)
        return np.maximum(damping, 0.0)

    def predict(
        self,
        void_ratio: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        shear_strain_pct: Union[float, np.ndarray],
        OCR: Union[float, np.ndarray] = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict absolute shear modulus G (MPa) and damping ratio D (%).
        """
        gmax = self.predict_gmax(void_ratio, confining_pressure_kPa)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa, OCR)
        g = gmax * g_ratio
        d = self.predict_damping(shear_strain_pct, PI_pct, confining_pressure_kPa, OCR)
        return g, d
