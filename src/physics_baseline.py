"""
Analytical Physics Baselines for Soil Dynamic Properties.

Includes:
1. Hardin-Drnevich (1972) hyperbolic backbone and damping formulations.
2. Simplified Baseline (approximate damping power law D = D_min + 18 * (1 - G/Gmax)^1.1).
3. Exact Darendeli (2001) empirical model (Equations 2.12–2.19 of the Strata manual, Kottke & Rathje 2008)
   incorporating closed-form Masing damping with curvature polynomial correction.
4. Ishibashi & Zhang (1993) unified sand-clay modulus reduction and damping model.
5. Zhang, Andrus & Juang (2005) geologic-age empirical models (Quaternary and Tertiary & older soils).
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


class SimplifiedBaselineModel:
    """
    Simplified Baseline analytical model for soil dynamic response.
    
    Preserves the approximate damping power-law formulation:
    - gamma_r = (phi1 + phi2 * PI * OCR^phi3) * (sigma0 / pa)^phi4
    - G / Gmax = 1 / (1 + (gamma / gamma_r)^a)
    - D_min = (phi6 + phi7 * PI * OCR^phi8) * (sigma0 / pa)^phi9 * (1 + phi10 * ln(N))
    - D = D_min + 18.0 * (1 - G / Gmax)^1.1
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
        confining_pressure_kPa: Optional[Union[float, np.ndarray]] = None,
        OCR: Union[float, np.ndarray] = 1.0,
        sigma0_over_pa: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """Compute reference shear strain gamma_r (%)."""
        pi = np.asarray(PI_pct, dtype=float)
        ocr = np.asarray(OCR, dtype=float)

        if sigma0_over_pa is not None:
            stress_ratio = np.asarray(sigma0_over_pa, dtype=float)
        elif confining_pressure_kPa is not None:
            stress_ratio = np.asarray(confining_pressure_kPa, dtype=float) / self.pa
        else:
            stress_ratio = np.ones_like(pi)

        stress_term = np.maximum(stress_ratio, 1e-4) ** self.phi4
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
        confining_pressure_kPa: Optional[Union[float, np.ndarray]] = None,
        OCR: Union[float, np.ndarray] = 1.0,
        sigma0_over_pa: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """Predict G / Gmax according to modified hyperbolic backbone."""
        gamma = np.asarray(shear_strain_pct, dtype=float)
        gamma_r = self.predict_gamma_r(PI_pct, confining_pressure_kPa, OCR, sigma0_over_pa=sigma0_over_pa)
        strain_ratio = gamma / gamma_r
        reduction = 1.0 / (1.0 + (strain_ratio ** self.a_curvature))
        return np.clip(reduction, 0.0, 1.0)

    def predict_dmin(
        self,
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Optional[Union[float, np.ndarray]] = None,
        OCR: Union[float, np.ndarray] = 1.0,
        sigma0_over_pa: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """Predict small-strain minimum damping ratio Dmin (%)."""
        pi = np.asarray(PI_pct, dtype=float)
        ocr = np.asarray(OCR, dtype=float)

        if sigma0_over_pa is not None:
            stress_ratio = np.asarray(sigma0_over_pa, dtype=float)
        elif confining_pressure_kPa is not None:
            stress_ratio = np.asarray(confining_pressure_kPa, dtype=float) / self.pa
        else:
            stress_ratio = np.ones_like(pi)

        stress_term = np.maximum(stress_ratio, 1e-4) ** self.phi9
        cycle_factor = 1.0 + self.phi10 * np.log(self.cycles_N)
        dmin = (self.phi6 + self.phi7 * pi * (ocr ** self.phi8)) * stress_term * cycle_factor
        return np.maximum(dmin, 0.2)

    def predict_damping(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Optional[Union[float, np.ndarray]] = None,
        OCR: Union[float, np.ndarray] = 1.0,
        sigma0_over_pa: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """Predict approximate damping ratio D (%) using power law."""
        dmin = self.predict_dmin(PI_pct, confining_pressure_kPa, OCR, sigma0_over_pa=sigma0_over_pa)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa, OCR, sigma0_over_pa=sigma0_over_pa)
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
        """Predict absolute shear modulus G (MPa) and damping ratio D (%)."""
        gmax = self.predict_gmax(void_ratio, confining_pressure_kPa)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa, OCR)
        g = gmax * g_ratio
        d = self.predict_damping(shear_strain_pct, PI_pct, confining_pressure_kPa, OCR)
        return g, d


# Alias for Simplified Baseline
SimplifiedBaseline = SimplifiedBaselineModel


class DarendeliModel:
    """
    Exact Darendeli (2001) empirical model for cohesive and cohesionless soils,
    following Equations 2.12–2.19 of the Strata manual (Kottke & Rathje, 2008).
    
    Equations:
    - gamma_r = (phi1 + phi2 * PI * OCR^phi3) * (sigma0 / pa)^phi4                    (Eq. 2.13)
    - G / Gmax = 1 / (1 + (gamma / gamma_r)^a)                                       (Eq. 2.12)
    - D_min = (phi6 + phi7 * PI * OCR^phi8) * (sigma0 / pa)^phi9 * (1 + phi10 * ln(f)) (Eq. 2.14)
    - D_masing,a=1 = (100 / pi) * [ 4 * ((gamma - gamma_r * ln(1 + gamma/gamma_r)) /
                     (gamma^2 / (gamma + gamma_r))) - 2 ]                            (Eq. 2.17)
    - c1 = -1.1143 * a^2 + 1.8618 * a + 0.2523                                       (Eq. 2.18)
    - c2 = 0.0805 * a^2 - 0.0710 * a - 0.0095                                        (Eq. 2.18)
    - c3 = -0.0005 * a^2 + 0.0002 * a + 0.0003                                       (Eq. 2.18)
    - D_masing = c1 * D_masing,a=1 + c2 * D_masing,a=1^2 + c3 * D_masing,a=1^3       (Eq. 2.19)
    - b = phi11 + phi12 * ln(N)                                                      (Eq. 2.16)
    - D = b * (G / Gmax)^0.1 * D_masing + D_min                                      (Eq. 2.15)
    
    Default parameters for laboratory resonant column / torsional shear:
    - excitation frequency f = 1.0 Hz (loading frequency, distinct from sampling rate)
    - number of loading cycles N = 10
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
        phi10: float = 0.2919,
        phi11: float = 0.6329,
        phi12: float = -0.0057,
        frequency_hz: float = 1.0,
        cycles_N: float = 10.0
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
        self.phi11 = phi11
        self.phi12 = phi12
        self.frequency_hz = frequency_hz
        self.cycles_N = cycles_N

    def predict_gamma_r(
        self,
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Optional[Union[float, np.ndarray]] = None,
        OCR: Union[float, np.ndarray] = 1.0,
        sigma0_over_pa: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """
        Compute Darendeli reference shear strain gamma_r (%) (Eq. 2.13).
        gamma_r = (phi1 + phi2 * PI * OCR^phi3) * (sigma0 / pa)^phi4
        """
        pi = np.asarray(PI_pct, dtype=float)
        ocr = np.asarray(OCR, dtype=float)

        if sigma0_over_pa is not None:
            stress_ratio = np.asarray(sigma0_over_pa, dtype=float)
        elif confining_pressure_kPa is not None:
            stress_ratio = np.asarray(confining_pressure_kPa, dtype=float) / self.pa
        else:
            stress_ratio = np.ones_like(pi)

        stress_term = np.maximum(stress_ratio, 1e-4) ** self.phi4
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
        confining_pressure_kPa: Optional[Union[float, np.ndarray]] = None,
        OCR: Union[float, np.ndarray] = 1.0,
        sigma0_over_pa: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """
        Predict G / Gmax according to Darendeli (2001) / Strata Eq. 2.12:
        G / Gmax = 1 / (1 + (gamma / gamma_r)^a)
        Enforces physical monotonicity: d(G/Gmax)/d(gamma) < 0.
        At gamma = gamma_r, G / Gmax = 0.5.
        """
        gamma = np.asarray(shear_strain_pct, dtype=float)
        gamma_r = self.predict_gamma_r(PI_pct, confining_pressure_kPa, OCR, sigma0_over_pa=sigma0_over_pa)
        strain_ratio = np.maximum(gamma, 0.0) / gamma_r
        reduction = 1.0 / (1.0 + (strain_ratio ** self.a_curvature))
        return np.clip(reduction, 0.0, 1.0)

    def predict_dmin(
        self,
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Optional[Union[float, np.ndarray]] = None,
        OCR: Union[float, np.ndarray] = 1.0,
        frequency_hz: Optional[Union[float, np.ndarray]] = None,
        sigma0_over_pa: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """
        Predict small-strain minimum damping ratio Dmin (%) (Strata Eq. 2.14).
        Dmin = (phi6 + phi7 * PI * OCR^phi8) * (sigma0 / pa)^phi9 * (1 + phi10 * ln(f))
        
        Args:
            PI_pct: Plasticity Index [%]
            confining_pressure_kPa: Effective confining stress [kPa]
            OCR: Overconsolidation ratio [-]
            frequency_hz: Excitation/loading frequency f [Hz] (defaults to self.frequency_hz = 1.0)
            sigma0_over_pa: Direct normalized stress ratio (sigma0 / pa) [-]
        """
        pi = np.asarray(PI_pct, dtype=float)
        ocr = np.asarray(OCR, dtype=float)
        f = self.frequency_hz if frequency_hz is None else frequency_hz
        f_arr = np.asarray(f, dtype=float)

        if sigma0_over_pa is not None:
            stress_ratio = np.asarray(sigma0_over_pa, dtype=float)
        elif confining_pressure_kPa is not None:
            stress_ratio = np.asarray(confining_pressure_kPa, dtype=float) / self.pa
        else:
            stress_ratio = np.ones_like(pi)

        stress_term = np.maximum(stress_ratio, 1e-4) ** self.phi9
        freq_term = 1.0 + self.phi10 * np.log(np.maximum(f_arr, 1e-4))
        pi_ocr_term = self.phi6 + self.phi7 * pi * (ocr ** self.phi8)
        dmin = pi_ocr_term * stress_term * freq_term
        return np.maximum(dmin, 0.0)

    def predict_masing_damping_a1(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        gamma_r: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """
        Compute base closed-form Masing damping for a=1 hyperbola in percent (Strata Eq. 2.17).
        D_masing,a=1 = (100 / pi) * [ 4 * ((gamma - gamma_r * ln(1 + gamma/gamma_r)) /
                                     (gamma^2 / (gamma + gamma_r))) - 2 ]
        Uses a stable Taylor series expansion for x = gamma/gamma_r < 1e-3 to prevent
        floating point cancellation near zero strain.
        """
        gamma = np.asarray(shear_strain_pct, dtype=float)
        gr = np.asarray(gamma_r, dtype=float)
        x = np.maximum(gamma / np.maximum(gr, 1e-6), 0.0)

        # Stable Taylor series expansion for x < 1e-3:
        # [4*(1+x)*(x - ln(1+x))/x^2 - 2] = 2/3*x - 1/3*x^2 + 1/5*x^3 - 1/7*x^4 + 1/9*x^5
        small_mask = x < 1e-3
        d_m1 = np.zeros_like(x)

        if np.any(small_mask):
            xs = x[small_mask]
            d_m1[small_mask] = (100.0 / np.pi) * (
                (2.0 / 3.0) * xs - (1.0 / 3.0) * (xs ** 2) + 0.2 * (xs ** 3) - (1.0 / 7.0) * (xs ** 4)
            )

        if np.any(~small_mask):
            xl = x[~small_mask]
            term = 4.0 * (1.0 + xl) * (xl - np.log(1.0 + xl)) / (xl ** 2) - 2.0
            d_m1[~small_mask] = (100.0 / np.pi) * term

        return np.maximum(d_m1, 0.0)

    def predict_masing_damping(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        gamma_r: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """
        Compute Masing damping D_masing(gamma) in percent adjusted for curvature a
        (Strata Eq. 2.18, 2.19).
        c1 = -1.1143 * a^2 + 1.8618 * a + 0.2523
        c2 = 0.0805 * a^2 - 0.0710 * a - 0.0095
        c3 = -0.0005 * a^2 + 0.0002 * a + 0.0003
        D_masing = c1 * D_m1 + c2 * D_m1^2 + c3 * D_m1^3
        """
        d_m1 = self.predict_masing_damping_a1(shear_strain_pct, gamma_r)
        a = self.a_curvature
        c1 = -1.1143 * (a ** 2) + 1.8618 * a + 0.2523
        c2 = 0.0805 * (a ** 2) - 0.0710 * a - 0.0095
        c3 = -0.0005 * (a ** 2) + 0.0002 * a + 0.0003

        d_masing = c1 * d_m1 + c2 * (d_m1 ** 2) + c3 * (d_m1 ** 3)
        return np.maximum(d_masing, 0.0)

    def predict_scaling_factor_b(
        self,
        cycles_N: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """Compute damping scaling factor b = phi11 + phi12 * ln(N) (Strata Eq. 2.16)."""
        n = self.cycles_N if cycles_N is None else cycles_N
        n_arr = np.asarray(n, dtype=float)
        b = self.phi11 + self.phi12 * np.log(np.maximum(n_arr, 1.0))
        return b

    def predict_damping(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Optional[Union[float, np.ndarray]] = None,
        OCR: Union[float, np.ndarray] = 1.0,
        frequency_hz: Optional[Union[float, np.ndarray]] = None,
        cycles_N: Optional[Union[float, np.ndarray]] = None,
        sigma0_over_pa: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        """
        Predict total material damping ratio D (%) according to exact Darendeli (2001) / Strata Eq. 2.15:
        D(gamma) = b * (G / Gmax)^0.1 * D_masing(gamma) + D_min
        Enforces physical monotonicity: dD/d(gamma) > 0.
        As gamma -> 0, D(gamma) -> D_min smoothly without NaN or Inf.
        """
        gamma = np.asarray(shear_strain_pct, dtype=float)
        dmin = self.predict_dmin(
            PI_pct=PI_pct,
            confining_pressure_kPa=confining_pressure_kPa,
            OCR=OCR,
            frequency_hz=frequency_hz,
            sigma0_over_pa=sigma0_over_pa
        )
        gamma_r = self.predict_gamma_r(
            PI_pct=PI_pct,
            confining_pressure_kPa=confining_pressure_kPa,
            OCR=OCR,
            sigma0_over_pa=sigma0_over_pa
        )
        g_ratio = self.predict_modulus_reduction(
            shear_strain_pct=gamma,
            PI_pct=PI_pct,
            confining_pressure_kPa=confining_pressure_kPa,
            OCR=OCR,
            sigma0_over_pa=sigma0_over_pa
        )
        d_masing = self.predict_masing_damping(gamma, gamma_r)
        b = self.predict_scaling_factor_b(cycles_N)

        damping = b * (np.maximum(g_ratio, 1e-6) ** 0.1) * d_masing + dmin
        return np.maximum(damping, 0.0)

    def predict(
        self,
        void_ratio: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        shear_strain_pct: Union[float, np.ndarray],
        OCR: Union[float, np.ndarray] = 1.0,
        frequency_hz: Optional[Union[float, np.ndarray]] = None,
        cycles_N: Optional[Union[float, np.ndarray]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict absolute shear modulus G (MPa) and damping ratio D (%).
        """
        gmax = self.predict_gmax(void_ratio, confining_pressure_kPa)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa, OCR)
        g = gmax * g_ratio
        d = self.predict_damping(
            shear_strain_pct, PI_pct, confining_pressure_kPa, OCR,
            frequency_hz=frequency_hz, cycles_N=cycles_N
        )
        return g, d


def compute_masing_damping_numerical(
    shear_strain_pct: float,
    gamma_r: float,
    a_curvature: float = 0.9190
) -> float:
    """
    Numerically integrate Masing hysteresis loop to compute damping ratio (%) directly from first principles.
    Backbone curve: tau(gamma) = gamma / (1 + (gamma / gamma_r)^a)
    Loop area: Delta_W = 8 * int_0^gamma_c tau(u) du - 4 * tau_c * gamma_c
    Max stored energy: W = 0.5 * tau_c * gamma_c
    D_masing = (100 / pi) * (4 * int_0^gamma_c tau(u) du / (tau_c * gamma_c) - 2)
    """
    import scipy.integrate as integrate

    def backbone(g):
        return g / (1.0 + (g / gamma_r) ** a_curvature)

    gamma_c = float(shear_strain_pct)
    if gamma_c <= 1e-12:
        return 0.0

    tau_c = backbone(gamma_c)
    if tau_c <= 1e-12:
        return 0.0

    integral, _ = integrate.quad(backbone, 0.0, gamma_c)
    d_masing_pct = (100.0 / np.pi) * (4.0 * integral / (tau_c * gamma_c) - 2.0)
    return float(max(d_masing_pct, 0.0))


def compute_exact_darendeli_damping_numerical(
    shear_strain_pct: float,
    PI_pct: float,
    confining_pressure_kPa: float,
    OCR: float = 1.0,
    frequency_hz: float = 1.0,
    cycles_N: float = 10.0,
    model: Optional[DarendeliModel] = None
) -> Tuple[float, float]:
    """
    Cross-checks Darendeli closed-form damping against independent numerical integration of Masing's rule.
    Returns (D_closed_form, D_numerical_integration) in percent [%].
    """
    if model is None:
        model = DarendeliModel(frequency_hz=frequency_hz, cycles_N=cycles_N)

    d_closed = float(model.predict_damping(
        shear_strain_pct, PI_pct, confining_pressure_kPa, OCR, frequency_hz, cycles_N
    ))
    gamma_r = float(model.predict_gamma_r(PI_pct, confining_pressure_kPa, OCR))
    dmin = float(model.predict_dmin(PI_pct, confining_pressure_kPa, OCR, frequency_hz))
    g_ratio = float(model.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa, OCR))
    b = float(model.predict_scaling_factor_b(cycles_N))

    d_masing_num = compute_masing_damping_numerical(shear_strain_pct, gamma_r, model.a_curvature)
    d_num = b * (max(g_ratio, 1e-6) ** 0.1) * d_masing_num + dmin
    return d_closed, float(max(d_num, 0.0))


class IshibashiZhang1993Model:
    """
    Ishibashi & Zhang (1993) unified empirical model for dynamic shear modulus
    reduction (G/Gmax) and material damping ratio (D) of sands and clays.

    Reference:
        Ishibashi, I., & Zhang, X. (1993). Unified dynamic shear moduli and
        damping ratios of sand and clay. Soils and Foundations, 33(1), 182–191.

    Equations (with shear strain gamma_dec = gamma_pct / 100, sigma0 in kPa):
        G / Gmax = clip(K(gamma, PI) * sigma0^(m(gamma, PI) - m0), 0.0, 1.0)
        K(gamma, PI) = 0.5 * {1 + tanh[0.492 * ln((0.000102 + n(PI)) / gamma_dec)]}
        m(gamma, PI) - m0 = 0.272 * {1 - tanh[0.4 * ln(0.000556 / gamma_dec)]} * exp(-0.0145 * PI^1.3)
        n(PI) = 0                               if PI <= 0
              = 3.37e-6 * PI^1.404              if 0 < PI <= 15
              = 7.0e-7  * PI^1.976              if 15 < PI <= 70
              = 2.7e-5  * PI^1.115              if PI > 70
        D [%] = 33.3 * 0.5 * (1 + exp(-0.0145 * PI^1.3)) * [0.586*(G/Gmax)^2 - 1.547*(G/Gmax) + 1.0]
    """

    def __init__(self, A_gmax: float = 19.63, pa: float = 100.0):
        self.A_gmax = A_gmax
        self.pa = pa

    def plasticity_factor_n(self, PI_pct: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Compute piecewise plasticity factor n(Ip)."""
        pi = np.maximum(np.asarray(PI_pct, dtype=float), 0.0)
        n_ip = np.where(
            pi <= 0.0,
            0.0,
            np.where(
                pi <= 15.0,
                3.37e-6 * (pi ** 1.404),
                np.where(
                    pi <= 70.0,
                    7.0e-7 * (pi ** 1.976),
                    2.7e-5 * (pi ** 1.115),
                ),
            ),
        )
        return n_ip

    def predict_k_factor(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Compute strain-and-plasticity factor K(gamma, PI)."""
        gamma_dec = np.maximum(np.asarray(shear_strain_pct, dtype=float) / 100.0, 1e-10)
        n_ip = self.plasticity_factor_n(PI_pct)
        arg = np.maximum((0.000102 + n_ip) / gamma_dec, 1e-12)
        return 0.5 * (1.0 + np.tanh(0.492 * np.log(arg)))

    def predict_stress_exponent_diff(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Compute stress-exponent differential m(gamma, PI) - m0."""
        gamma_dec = np.maximum(np.asarray(shear_strain_pct, dtype=float) / 100.0, 1e-10)
        pi = np.maximum(np.asarray(PI_pct, dtype=float), 0.0)
        arg = np.maximum(0.000556 / gamma_dec, 1e-12)
        return 0.272 * (1.0 - np.tanh(0.4 * np.log(arg))) * np.exp(-0.0145 * (pi ** 1.3))

    def predict_gmax(
        self,
        void_ratio: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict small-strain shear modulus Gmax (MPa) using Hardin void-ratio relation."""
        e = np.asarray(void_ratio, dtype=float)
        s0 = np.asarray(confining_pressure_kPa, dtype=float)
        fe = (2.973 - e) ** 2 / (1.0 + e)
        stress_ratio = np.maximum(s0 / self.pa, 1e-4) ** 0.5
        return np.maximum(self.A_gmax * fe * stress_ratio, 1e-2)

    def predict_modulus_reduction(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict normalized shear modulus G / Gmax in [0, 1]."""
        s0 = np.maximum(np.asarray(confining_pressure_kPa, dtype=float), 1e-4)
        k_factor = self.predict_k_factor(shear_strain_pct, PI_pct)
        m_diff = self.predict_stress_exponent_diff(shear_strain_pct, PI_pct)
        reduction = k_factor * (s0 ** m_diff)
        return np.clip(reduction, 0.0, 1.0)

    def predict_damping(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict material damping ratio D [%] from G/Gmax and PI."""
        pi = np.maximum(np.asarray(PI_pct, dtype=float), 0.0)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, pi, confining_pressure_kPa)
        plasticity_scale = 0.5 * (1.0 + np.exp(-0.0145 * (pi ** 1.3)))
        damping = 33.3 * plasticity_scale * (0.586 * (g_ratio ** 2) - 1.547 * g_ratio + 1.0)
        return np.maximum(damping, 0.0)

    def predict(
        self,
        void_ratio: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        shear_strain_pct: Union[float, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict absolute shear modulus G (MPa) and damping ratio D (%)."""
        gmax = self.predict_gmax(void_ratio, confining_pressure_kPa)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa)
        g = gmax * g_ratio
        d = self.predict_damping(shear_strain_pct, PI_pct, confining_pressure_kPa)
        return g, d


class Zhang2005Model:
    """
    Zhang, Andrus & Juang (2005) empirical dynamic modulus reduction and damping model
    for Quaternary and Tertiary (and older) soils.

    Reference:
        Zhang, J., Andrus, R. D., & Juang, C. H. (2005). Normalized shear modulus and
        material damping ratio relationships. Journal of Geotechnical and Geoenvironmental
        Engineering, ASCE, 131(4), 453–464.

    Equations:
        G / Gmax = 1 / (1 + (gamma / gamma_r)^alpha)
        gamma_r = gamma_r1 * (sigma0 / pa)^k
        Dmin = Dmin1 * (sigma0 / pa)^(-k / 2)
        D [%] = 10.6 * (G / Gmax)^2 - 31.6 * (G / Gmax) + 21.0 + Dmin

    Geologic age coefficients (as functions of Plasticity Index PI [%]):
        Quaternary:
            alpha = 0.0021 * PI + 0.834
            k     = 0.316 * exp(-0.0142 * PI)
            gamma_r1 [%] = 0.0749 + 0.0011 * PI
            Dmin1 [%]    = 0.0081 * PI + 0.82
        Tertiary and older:
            alpha = 0.0008 * PI + 1.026
            k     = 0.316 * exp(-0.0110 * PI)
            gamma_r1 [%] = 0.0310 + 0.00041 * PI
            Dmin1 [%]    = 0.0081 * PI + 0.82
    """

    def __init__(self, age: str = "quaternary", A_gmax: float = 19.63, pa: float = 100.0):
        age_norm = age.strip().lower()
        if age_norm not in ("quaternary", "tertiary"):
            raise ValueError(f"Unsupported geologic age '{age}'. Use 'quaternary' or 'tertiary'.")
        self.age = age_norm
        self.A_gmax = A_gmax
        self.pa = pa

    def predict_alpha(self, PI_pct: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Predict curvature exponent alpha."""
        pi = np.maximum(np.asarray(PI_pct, dtype=float), 0.0)
        if self.age == "quaternary":
            return 0.0021 * pi + 0.834
        return 0.0008 * pi + 1.026

    def predict_k(self, PI_pct: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Predict confining stress exponent k."""
        pi = np.maximum(np.asarray(PI_pct, dtype=float), 0.0)
        decay = 0.0142 if self.age == "quaternary" else 0.0110
        return 0.316 * np.exp(-decay * pi)

    def predict_gamma_r1(self, PI_pct: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Predict reference shear strain gamma_r1 [%] at pa = 100 kPa."""
        pi = np.maximum(np.asarray(PI_pct, dtype=float), 0.0)
        if self.age == "quaternary":
            return 0.0749 + 0.0011 * pi
        return 0.0310 + 0.00041 * pi

    def predict_gamma_r(
        self,
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict stress-adjusted reference shear strain gamma_r [%]."""
        gamma_r1 = self.predict_gamma_r1(PI_pct)
        k = self.predict_k(PI_pct)
        stress_ratio = np.maximum(np.asarray(confining_pressure_kPa, dtype=float) / self.pa, 1e-4)
        return np.maximum(gamma_r1 * (stress_ratio ** k), 1e-6)

    def predict_dmin1(self, PI_pct: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Predict small-strain minimum damping Dmin1 [%] at pa = 100 kPa."""
        pi = np.maximum(np.asarray(PI_pct, dtype=float), 0.0)
        return 0.0081 * pi + 0.82

    def predict_dmin(
        self,
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict stress-adjusted minimum damping ratio Dmin [%]."""
        dmin1 = self.predict_dmin1(PI_pct)
        k = self.predict_k(PI_pct)
        stress_ratio = np.maximum(np.asarray(confining_pressure_kPa, dtype=float) / self.pa, 1e-4)
        return np.maximum(dmin1 * (stress_ratio ** (-0.5 * k)), 0.0)

    def predict_gmax(
        self,
        void_ratio: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict Gmax (MPa) using Hardin formulation."""
        e = np.asarray(void_ratio, dtype=float)
        s0 = np.asarray(confining_pressure_kPa, dtype=float)
        fe = (2.973 - e) ** 2 / (1.0 + e)
        stress_ratio = np.maximum(s0 / self.pa, 1e-4) ** 0.5
        return np.maximum(self.A_gmax * fe * stress_ratio, 1e-2)

    def predict_modulus_reduction(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict normalized shear modulus G / Gmax in [0, 1]."""
        gamma = np.maximum(np.asarray(shear_strain_pct, dtype=float), 0.0)
        gamma_r = self.predict_gamma_r(PI_pct, confining_pressure_kPa)
        alpha = self.predict_alpha(PI_pct)
        reduction = 1.0 / (1.0 + ((gamma / gamma_r) ** alpha))
        return np.clip(reduction, 0.0, 1.0)

    def predict_damping(
        self,
        shear_strain_pct: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Predict material damping ratio D [%]."""
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa)
        dmin = self.predict_dmin(PI_pct, confining_pressure_kPa)
        d_poly = 10.6 * (g_ratio ** 2) - 31.6 * g_ratio + 21.0
        return np.maximum(d_poly + dmin, 0.0)

    def predict(
        self,
        void_ratio: Union[float, np.ndarray],
        PI_pct: Union[float, np.ndarray],
        confining_pressure_kPa: Union[float, np.ndarray],
        shear_strain_pct: Union[float, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict absolute shear modulus G (MPa) and damping ratio D [%]."""
        gmax = self.predict_gmax(void_ratio, confining_pressure_kPa)
        g_ratio = self.predict_modulus_reduction(shear_strain_pct, PI_pct, confining_pressure_kPa)
        g = gmax * g_ratio
        d = self.predict_damping(shear_strain_pct, PI_pct, confining_pressure_kPa)
        return g, d
