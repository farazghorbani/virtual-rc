"""
Downstream 1D Equivalent-Linear Seismic Site Response Analysis (SRA) Validation Module.

Implements a self-contained frequency-domain 1D viscoelastic wave propagation solver
following Kramer (1996, Chapter 7) and Strata (Kottke & Rathje, 2008) with:
- Viscoelastic complex shear modulus G* = G * (1 + 2iD)
- Iterative effective shear strain gamma_eff = 0.65 * gamma_max
- Exact Nigam & Jennings (1969) 5%-damped elastic response spectrum S_a(T)
- Out-of-fold 5-Fold GroupKFold comparison of Measured Lab RC (Ground Truth),
  Exact Darendeli (2001), and Virtual-RC (+ 4-Corner Deterministic Sensitivity Envelope).
"""

import os
import sys
import tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cache"))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.model_selection import GroupKFold

from src.data_loader import load_clean_data, load_specimen_site_metadata
from src.evaluate import run_cross_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

G_GRAVITY = 9.80665  # Standard gravitational acceleration [m/s^2]


def analytical_uniform_transfer_function(
    freqs_hz: np.ndarray,
    thickness_m: float,
    vs_mps: float,
    damping_decimal: float,
    vs_rock_mps: Optional[float] = None,
    rho_soil_kg_m3: float = 1900.0,
    rho_rock_kg_m3: float = 2400.0,
    damping_rock_decimal: float = 0.005,
) -> np.ndarray:
    """
    Exact analytical 1D viscoelastic transfer function for a uniform soil layer
    of thickness H with complex shear modulus G* = G * (1 + 2iD).

    - Rigid bedrock / within-base motion (vs_rock_mps is None):
      H(f) = 1 / cos(k* H)
    - Elastic bedrock outcrop motion (vs_rock_mps is provided):
      H(f) = 1 / [cos(k* H) + i * alpha* * sin(k* H)]
      where alpha* = (rho_soil * Vs*) / (rho_rock * Vs_rock*).
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    omega = 2.0 * np.pi * freqs
    vs_star = vs_mps * np.sqrt(1.0 + 2j * damping_decimal)
    k_star = omega / vs_star

    if vs_rock_mps is None:
        return 1.0 / np.cos(k_star * thickness_m)

    vs_rock_star = vs_rock_mps * np.sqrt(1.0 + 2j * damping_rock_decimal)
    alpha_star = (rho_soil_kg_m3 * vs_star) / (rho_rock_kg_m3 * vs_rock_star)
    return 1.0 / (np.cos(k_star * thickness_m) + 1j * alpha_star * np.sin(k_star * thickness_m))


def compute_layer_transfer_functions(
    freqs_hz: np.ndarray,
    thicknesses_m: np.ndarray,
    vs_mps: np.ndarray,
    densities_kg_m3: np.ndarray,
    damping_decimal: np.ndarray,
    vs_rock_mps: Optional[float] = 760.0,
    rho_rock_kg_m3: float = 2400.0,
    damping_rock_decimal: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 1D frequency-domain transfer functions for a horizontally layered
    viscoelastic soil column over rigid or elastic half-space bedrock (Kramer 1996).

    Uses G* = G * (1 + 2iD) and Fourier convention compatible with np.fft.rfft/irfft
    (synthesis exp(+i*omega*t)), where upward/downward waves attenuate cleanly.

    Returns:
        H_surface: Complex array (n_freqs,) mapping input acceleration to surface acceleration.
        H_strain: Complex array (n_layers, n_freqs) mapping input acceleration [m/s^2]
                  to midpoint dimensionless shear strain in each layer [m/m].
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    h = np.asarray(thicknesses_m, dtype=float)
    vs = np.asarray(vs_mps, dtype=float)
    rho = np.asarray(densities_kg_m3, dtype=float)
    d = np.asarray(damping_decimal, dtype=float)

    n_layers = len(h)
    n_freqs = len(freqs)
    omega = 2.0 * np.pi * freqs

    vs_star = vs * np.sqrt(1.0 + 2j * d)  # (n_layers,)
    g_star = rho * (vs_star ** 2)          # (n_layers,)

    # Precompute complex wavenumbers and layer propagation factors across all layers & frequencies
    k_mat = omega[np.newaxis, :] / vs_star[:, np.newaxis]       # (n_layers, n_freqs)
    kh_mat = k_mat * h[:, np.newaxis]
    exp_pos_all = np.exp(1j * kh_mat)
    exp_neg_all = np.exp(-1j * kh_mat)

    # Precompute impedance ratios alpha_m = (rho_m * Vs*_m) / (rho_{m+1} * Vs*_{m+1})
    if n_layers > 1:
        alphas = (rho[:-1] * vs_star[:-1]) / (rho[1:] * vs_star[1:])
    else:
        alphas = np.empty(0, dtype=np.complex128)

    # Initialize free-surface upward/downward wave amplitudes: E_1 = F_1 = 1 (u_surf = 2)
    E_layers = np.zeros((n_layers, n_freqs), dtype=np.complex128)
    F_layers = np.zeros((n_layers, n_freqs), dtype=np.complex128)
    E_curr = np.ones(n_freqs, dtype=np.complex128)
    F_curr = np.ones(n_freqs, dtype=np.complex128)

    for m in range(n_layers):
        E_layers[m] = E_curr
        F_layers[m] = F_curr

        exp_pos = exp_pos_all[m]
        exp_neg = exp_neg_all[m]

        if m < n_layers - 1:
            alpha_m = alphas[m]
            E_p = E_curr * exp_pos
            F_n = F_curr * exp_neg
            E_curr = 0.5 * ((1.0 + alpha_m) * E_p + (1.0 - alpha_m) * F_n)
            F_curr = 0.5 * ((1.0 - alpha_m) * E_p + (1.0 + alpha_m) * F_n)
        else:
            E_p = E_curr * exp_pos
            F_n = F_curr * exp_neg
            if vs_rock_mps is None:
                E_rock = E_p
                F_rock = F_n
            else:
                vs_rock_star = vs_rock_mps * np.sqrt(1.0 + 2j * damping_rock_decimal)
                alpha_rock = (rho[m] * vs_star[m]) / (rho_rock_kg_m3 * vs_rock_star)
                E_rock = 0.5 * ((1.0 + alpha_rock) * E_p + (1.0 - alpha_rock) * F_n)
                F_rock = 0.5 * ((1.0 - alpha_rock) * E_p + (1.0 + alpha_rock) * F_n)

    if vs_rock_mps is None:
        denom = E_rock + F_rock
        H_surface = 2.0 / denom
        input_u_amp = denom
    else:
        H_surface = 1.0 / E_rock
        input_u_amp = 2.0 * E_rock

    # Vectorized midpoint shear strain transfer function across all layers and frequencies
    H_strain = np.zeros((n_layers, n_freqs), dtype=np.complex128)
    nonzero_mask = omega > 0.0
    overburden_mass = np.cumsum(rho * h) - 0.5 * rho * h  # kg/m^2 above layer midpoint

    if np.any(nonzero_mask):
        half_kh_nz = 0.5 * kh_mat[:, nonzero_mask]
        term = (
            E_layers[:, nonzero_mask] * np.exp(1j * half_kh_nz)
            - F_layers[:, nonzero_mask] * np.exp(-1j * half_kh_nz)
        )
        denom_strain = (vs_star[:, np.newaxis] * omega[np.newaxis, nonzero_mask]) * input_u_amp[np.newaxis, nonzero_mask]
        H_strain[:, nonzero_mask] = (-1j * term) / denom_strain

    if not np.all(nonzero_mask):
        H_strain[:, ~nonzero_mask] = (overburden_mass / g_star)[:, np.newaxis]

    return H_surface, H_strain


def propagate_linear_1d(
    acc_rock_g: np.ndarray,
    dt: float,
    thicknesses_m: np.ndarray,
    vs_mps: np.ndarray,
    densities_kg_m3: np.ndarray,
    damping_decimal: np.ndarray,
    vs_rock_mps: Optional[float] = 760.0,
    rho_rock_kg_m3: float = 2400.0,
    damping_rock_decimal: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Propagate a bedrock acceleration time history [g] through a 1D layered
    viscoelastic soil column via zero-padded FFT.

    Returns:
        acc_surface_g: Surface acceleration time history [g], shape (n_samples,).
        strain_pct_layers: Midpoint shear strain time histories [%], shape (n_layers, n_samples).
    """
    acc = np.asarray(acc_rock_g, dtype=float)
    n_samples = len(acc)

    # Zero-pad to at least 2x length (and >= 8 s tail) to prevent circular FFT wrap-around
    min_pad_samples = max(2 * n_samples, n_samples + int(np.ceil(8.0 / dt)))
    n_fft = int(2 ** np.ceil(np.log2(min_pad_samples)))

    freqs = np.fft.rfftfreq(n_fft, d=dt)
    H_surface, H_strain = compute_layer_transfer_functions(
        freqs_hz=freqs,
        thicknesses_m=thicknesses_m,
        vs_mps=vs_mps,
        densities_kg_m3=densities_kg_m3,
        damping_decimal=damping_decimal,
        vs_rock_mps=vs_rock_mps,
        rho_rock_kg_m3=rho_rock_kg_m3,
        damping_rock_decimal=damping_rock_decimal,
    )

    acc_fft_g = np.fft.rfft(acc, n=n_fft)
    acc_surface_g = np.fft.irfft(acc_fft_g * H_surface, n=n_fft)[:n_samples]

    acc_fft_mps2 = acc_fft_g * G_GRAVITY
    strain_fft = H_strain * acc_fft_mps2[np.newaxis, :]
    strain_pct_layers = np.fft.irfft(strain_fft, n=n_fft, axis=1)[:, :n_samples] * 100.0

    return acc_surface_g, strain_pct_layers


def compute_response_spectrum(
    acc_g: np.ndarray,
    dt: float,
    periods_s: Optional[np.ndarray] = None,
    damping_decimal: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the 5%-damped (default) Elastic Pseudo-Spectral Acceleration S_a(T) [g]
    using the exact Nigam & Jennings (1969) piecewise-linear SDOF integration scheme
    executed via exact second-order IIR recurrence in SciPy.

    Sub-steps input accelerogram linearly whenever T / dt < 20 so short-period
    peaks (e.g. T = 0.05 s) are captured cleanly without discrete sampling loss.
    """
    acc = np.asarray(acc_g, dtype=float)
    if periods_s is None:
        periods = np.geomspace(0.05, 3.0, 60)
    else:
        periods = np.asarray(periods_s, dtype=float)

    zeta = float(damping_decimal)
    sqrt_1_z2 = np.sqrt(max(1.0 - zeta ** 2, 1e-12))
    sa_g = np.zeros(len(periods), dtype=float)

    # Precompute integer sub-stepping cache to avoid redundant interpolation
    sub_cache: Dict[int, Tuple[np.ndarray, float]] = {}

    for i, T in enumerate(periods):
        if T <= 0.0:
            sa_g[i] = float(np.max(np.abs(acc)))
            continue

        k_sub = max(1, int(np.ceil(20.0 * dt / T)))
        if k_sub not in sub_cache:
            if k_sub == 1:
                sub_cache[1] = (acc, dt)
            else:
                n_orig = len(acc)
                t_orig = np.arange(n_orig, dtype=float)
                t_fine = np.linspace(0.0, n_orig - 1.0, (n_orig - 1) * k_sub + 1)
                sub_cache[k_sub] = (np.interp(t_fine, t_orig, acc), dt / k_sub)

        acc_sub, dt_sub = sub_cache[k_sub]

        omega_n = 2.0 * np.pi / T
        omega_d = omega_n * sqrt_1_z2
        eh = np.exp(-zeta * omega_n * dt_sub)
        s = np.sin(omega_d * dt_sub)
        c = np.cos(omega_d * dt_sub)
        z_ratio = zeta / sqrt_1_z2

        A11 = eh * (c + z_ratio * s)
        A12 = eh * (s / omega_d)
        A21 = -eh * (omega_n / sqrt_1_z2) * s
        A22 = eh * (c - z_ratio * s)

        om2 = omega_n ** 2
        om3_dt = (omega_n ** 3) * dt_sub
        om2_dt = om2 * dt_sub

        one_minus_A11 = 1.0 - A11
        dt_minus_A12 = dt_sub - A12
        one_minus_A22 = 1.0 - A22

        B11 = -one_minus_A11 / om2 - (2.0 * zeta * one_minus_A11) / om3_dt + dt_minus_A12 / om2_dt
        B12 = (2.0 * zeta * one_minus_A11) / om3_dt - dt_minus_A12 / om2_dt
        B21 = A21 / om2 + (2.0 * zeta * A21) / om3_dt + one_minus_A22 / om2_dt
        B22 = -(2.0 * zeta * A21) / om3_dt - one_minus_A22 / om2_dt

        # Exact algebraic mapping of Nigam-Jennings 2x2 state-space into scalar 2nd-order IIR
        a_coef = np.array([1.0, -(A11 + A22), A11 * A22 - A12 * A21], dtype=float)
        b_coef = np.array([B12, B11 + A12 * B22 - A22 * B12, A12 * B21 - A22 * B11], dtype=float)
        zi = np.array([-b_coef[0] * acc_sub[0], (A22 * B12 - A12 * B22) * acc_sub[0]], dtype=float)

        u, _ = signal.lfilter(b_coef, a_coef, acc_sub, zi=zi)
        sa_g[i] = float(om2 * np.max(np.abs(u)))

    return periods, sa_g


def generate_broadband_rock_motions(
    pga_levels_g: Tuple[float, ...] = (0.10, 0.25, 0.40),
    dt: float = 0.005,
) -> Dict[str, Dict]:
    """
    Generate 3 deterministic synthetic broadband bedrock earthquake ground motions
    using Clough-Penzien / Kanai-Tajimi filtered Gaussian noise with Saragoni-Hart
    non-stationary time envelopes and fixed random seeds, scaled to requested PGA levels.
    """
    configs = [
        {
            "name": "GM1_HighFreq_Crustal",
            "label": "GM1: High-Freq Crustal (fg=4.5 Hz)",
            "seed": 101,
            "duration_s": 18.0,
            "t_peak_s": 3.5,
            "fg_hz": 4.5,
            "zeta_g": 0.45,
            "ff_hz": 0.30,
            "zeta_f": 0.70,
        },
        {
            "name": "GM2_Broadband_Moderate",
            "label": "GM2: Broadband Moderate (fg=2.5 Hz)",
            "seed": 202,
            "duration_s": 22.0,
            "t_peak_s": 5.5,
            "fg_hz": 2.5,
            "zeta_g": 0.50,
            "ff_hz": 0.25,
            "zeta_f": 0.70,
        },
        {
            "name": "GM3_LongPeriod_Subduction",
            "label": "GM3: Long-Period Rich (fg=1.4 Hz)",
            "seed": 303,
            "duration_s": 26.0,
            "t_peak_s": 7.5,
            "fg_hz": 1.4,
            "zeta_g": 0.55,
            "ff_hz": 0.20,
            "zeta_f": 0.70,
        },
    ]

    motions: Dict[str, Dict] = {}
    for cfg in configs:
        rng = np.random.default_rng(cfg["seed"])
        n_samples = int(round(cfg["duration_s"] / dt)) + 1
        t = np.arange(n_samples, dtype=float) * dt

        # Non-stationary Saragoni-Hart modulation envelope
        t_norm = np.maximum(t / cfg["t_peak_s"], 1e-9)
        env = (t_norm ** 1.8) * np.exp(1.8 * (1.0 - t_norm))
        # Smooth cosine boundary taper so start and end vanish identically
        taper = signal.windows.tukey(n_samples, alpha=0.10)
        taper[0] = 0.0
        taper[-1] = 0.0
        window = env * taper

        white = rng.standard_normal(n_samples) * window
        n_fft = int(2 ** np.ceil(np.log2(n_samples * 2)))
        freqs = np.fft.rfftfreq(n_fft, d=dt)
        omega = 2.0 * np.pi * freqs

        wg = 2.0 * np.pi * cfg["fg_hz"]
        wf = 2.0 * np.pi * cfg["ff_hz"]

        # Kanai-Tajimi rock filter * Clough-Penzien high-pass filter
        r_g = omega / wg
        h_kt = (1.0 + 2j * cfg["zeta_g"] * r_g) / ((1.0 - r_g ** 2) + 2j * cfg["zeta_g"] * r_g)
        r_f = omega / wf
        h_cp = -(r_f ** 2) / ((1.0 - r_f ** 2) + 2j * cfg["zeta_f"] * r_f)

        raw = np.fft.irfft(np.fft.rfft(white, n=n_fft) * h_kt * h_cp, n=n_fft)[:n_samples]
        raw = raw * taper
        # Enforce exact zero mean while keeping endpoints identically 0.0
        taper_mean = float(np.mean(taper))
        if taper_mean > 0:
            raw = raw - (float(np.mean(raw)) / taper_mean) * taper
        raw[0] = 0.0
        raw[-1] = 0.0

        peak = float(np.max(np.abs(raw)))
        base_acc_g = raw / peak  # Unit-PGA (1.0g) base time history

        scaled = {float(pga): base_acc_g * float(pga) for pga in pga_levels_g}
        motions[cfg["name"]] = {
            "name": cfg["name"],
            "label": cfg["label"],
            "dt": dt,
            "time_s": t,
            "base_acc_g": base_acc_g,
            "scaled": scaled,
        }

    return motions


def run_equivalent_linear_sra(
    acc_rock_g: np.ndarray,
    dt: float,
    gmax_MPa: float,
    density_Mg_m3: float,
    curve_strains_pct: np.ndarray,
    curve_gg: np.ndarray,
    curve_d_pct: np.ndarray,
    profile_height_m: float = 30.0,
    n_sublayers: int = 15,
    vs_rock_mps: float = 760.0,
    rho_rock_kg_m3: float = 2400.0,
    damping_rock_decimal: float = 0.005,
    eff_strain_ratio: float = 0.65,
    tol: float = 0.015,
    max_iter: int = 35,
    f_max_hz: Optional[float] = None,
) -> Dict:
    """
    Run 1D Equivalent-Linear Seismic Site Response Analysis (Kramer 1996 / Strata)
    using iterative effective shear strain gamma_eff = 0.65 * gamma_max and
    complex viscoelastic shear modulus G* = G(1 + 2iD).

    Curves are interpolated linearly in log10(gamma) space and cleanly clamped at
    [min(curve_strains_pct), max(curve_strains_pct)], flagging exceedance if
    effective shear strain exceeds the curve's maximum strain.
    """
    acc = np.asarray(acc_rock_g, dtype=float)
    n_samples = len(acc)

    strains_s = np.asarray(curve_strains_pct, dtype=float)
    gg_s = np.asarray(curve_gg, dtype=float)
    d_s = np.asarray(curve_d_pct, dtype=float)
    order = np.argsort(strains_s)
    strains_sorted = strains_s[order]
    log_strains_sorted = np.log10(np.maximum(strains_sorted, 1e-8))
    gg_sorted = np.clip(gg_s[order], 0.01, 1.0)
    d_sorted = np.maximum(d_s[order], 0.01)

    gmax_pa = float(gmax_MPa) * 1e6
    rho_soil = float(density_Mg_m3) * 1000.0
    densities = np.full(n_sublayers, rho_soil, dtype=float)
    thicknesses = np.full(n_sublayers, float(profile_height_m) / n_sublayers, dtype=float)

    # Precompute FFT of input bedrock motion once
    min_pad_samples = max(2 * n_samples, n_samples + int(np.ceil(8.0 / dt)))
    n_fft = int(2 ** np.ceil(np.log2(min_pad_samples)))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    if f_max_hz is not None:
        active_mask = freqs <= float(f_max_hz)
    else:
        active_mask = np.ones(len(freqs), dtype=bool)
    freqs_active = freqs[active_mask]

    acc_fft_g = np.fft.rfft(acc, n=n_fft)
    acc_fft_g_active = acc_fft_g[active_mask]
    acc_fft_mps2_active = acc_fft_g_active * G_GRAVITY

    # Initialize sublayers at small-strain plateau
    g_curr = np.full(n_sublayers, gmax_pa, dtype=float)
    d_curr = np.full(n_sublayers, max(d_sorted[0] / 100.0, 1e-4), dtype=float)

    converged = False
    n_iter = 0
    max_rel_err = np.inf
    gamma_eff = np.zeros(n_sublayers, dtype=float)
    strain_fft_full = np.zeros((n_sublayers, len(freqs)), dtype=np.complex128)

    for it in range(1, max_iter + 1):
        n_iter = it
        vs_curr = np.sqrt(g_curr / densities)
        _, H_strain = compute_layer_transfer_functions(
            freqs_hz=freqs_active,
            thicknesses_m=thicknesses,
            vs_mps=vs_curr,
            densities_kg_m3=densities,
            damping_decimal=d_curr,
            vs_rock_mps=vs_rock_mps,
            rho_rock_kg_m3=rho_rock_kg_m3,
            damping_rock_decimal=damping_rock_decimal,
        )

        strain_fft_full[:, active_mask] = H_strain * acc_fft_mps2_active[np.newaxis, :]
        strain_pct_layers = np.fft.irfft(strain_fft_full, n=n_fft, axis=1)[:, :n_samples] * 100.0
        gamma_max = np.max(np.abs(strain_pct_layers), axis=1)
        gamma_eff = eff_strain_ratio * gamma_max

        # Interpolate G/Gmax and D in log10(strain) space with clean endpoint capping
        log_geff = np.log10(np.maximum(gamma_eff, 1e-8))
        gg_new = np.interp(log_geff, log_strains_sorted, gg_sorted)
        d_new_pct = np.interp(log_geff, log_strains_sorted, d_sorted)

        g_new = np.clip(gg_new, 0.01, 1.0) * gmax_pa
        d_new = np.maximum(d_new_pct / 100.0, 1e-4)

        rel_err_g = float(np.max(np.abs(g_new - g_curr) / np.maximum(g_curr, 1e-6)))
        rel_err_d = float(np.max(np.abs(d_new - d_curr) / np.maximum(d_curr, 1e-6)))
        max_rel_err = max(rel_err_g, rel_err_d)

        if max_rel_err < tol:
            g_curr, d_curr = g_new, d_new
            converged = True
            break

        # Progressive relaxation breaks 2-cycle resonance oscillations under strong shaking
        if it >= 15:
            g_curr = 0.25 * g_new + 0.75 * g_curr
            d_curr = 0.25 * d_new + 0.75 * d_curr
        elif it >= 7:
            g_curr = 0.50 * g_new + 0.50 * g_curr
            d_curr = 0.50 * d_new + 0.50 * d_curr
        else:
            g_curr, d_curr = g_new, d_new

    # Final surface acceleration at converged equivalent-linear soil properties
    vs_final = np.sqrt(g_curr / densities)
    H_surface_active, _ = compute_layer_transfer_functions(
        freqs_hz=freqs_active,
        thicknesses_m=thicknesses,
        vs_mps=vs_final,
        densities_kg_m3=densities,
        damping_decimal=d_curr,
        vs_rock_mps=vs_rock_mps,
        rho_rock_kg_m3=rho_rock_kg_m3,
        damping_rock_decimal=damping_rock_decimal,
    )
    surface_fft_full = np.zeros(len(freqs), dtype=np.complex128)
    surface_fft_full[active_mask] = acc_fft_g_active * H_surface_active
    acc_surface_g = np.fft.irfft(surface_fft_full, n=n_fft)[:n_samples]
    pga_surface_g = float(np.max(np.abs(acc_surface_g)))
    max_eff_strain_pct = float(np.max(gamma_eff))
    max_curve_strain_pct = float(strains_sorted[-1])

    return {
        "acc_surface_g": acc_surface_g,
        "pga_surface_g": pga_surface_g,
        "converged": converged,
        "n_iter": n_iter,
        "max_rel_err": max_rel_err,
        "gamma_eff_pct_profile": gamma_eff,
        "max_eff_strain_pct": max_eff_strain_pct,
        "max_curve_strain_pct": max_curve_strain_pct,
        "exceeds_measured_strain": bool(max_eff_strain_pct > max_curve_strain_pct + 1e-9),
        "final_gg_profile": g_curr / gmax_pa,
        "final_d_pct_profile": d_curr * 100.0,
    }


def select_representative_profiles(
    df: pd.DataFrame,
    n_profiles: int = 6,
    min_max_strain_pct: float = 0.35,
    max_min_strain_pct: float = 0.0002,
    n_splits: int = 5,
) -> List[str]:
    """
    Deterministically select `n_profiles` diverse out-of-fold clay specimens
    from the broad-strain cohort (gamma_min <= 0.0002%, gamma_max >= 0.35%),
    stratified across Low/Medium/High PI terciles and soft-to-stiff Gmax/Vs
    while maintaining broad measured strain coverage and GroupKFold fold diversity.
    """
    specs = (
        df.groupby("Specimen_ID")
        .agg(
            PI=("PI_pct", "first"),
            Gmax=("Gmax_MPa", "first"),
            rho=("Density_Mg_m3", "first"),
            Soil_Type=("Soil_Type", "first"),
            g_min=("Shear_Strain_pct", "min"),
            g_max=("Shear_Strain_pct", "max"),
            d_meas_frac=("D_is_measured", "mean") if "D_is_measured" in df.columns else ("G_Gmax", "count"),
        )
        .reset_index()
    )
    specs["Vs_mps"] = np.sqrt(specs["Gmax"] * 1e6 / (specs["rho"] * 1e3))

    if len(specs) <= n_profiles:
        return list(specs["Specimen_ID"].values)

    # Map GroupKFold test fold per specimen for fold-diversity awareness
    n_eff_splits = min(n_splits, len(specs))
    gkf = GroupKFold(n_splits=n_eff_splits)
    fold_map: Dict[str, int] = {}
    for fold, (_, va) in enumerate(gkf.split(df, groups=df["Specimen_ID"].values), start=1):
        for sp in df.iloc[va]["Specimen_ID"].unique():
            fold_map[sp] = fold
    specs["fold"] = specs["Specimen_ID"].map(fold_map)

    pool = specs[(specs["g_min"] <= max_min_strain_pct) & (specs["g_max"] >= min_max_strain_pct)].copy()
    if len(pool) < n_profiles:
        pool = specs.sort_values("g_max", ascending=False).head(max(n_profiles * 2, len(specs))).copy()

    # Prefer specimens with Vs >= 165 m/s so 0.40g strain stays grounded near measured lab bounds
    grounded = pool[pool["Vs_mps"] >= 165.0]
    if len(grounded) >= n_profiles:
        pool = grounded.copy()

    # Partition into Low / Medium / High PI equal-width domain thirds across [PI_min, PI_max]
    pool = pool.sort_values(["PI", "Vs_mps"]).reset_index(drop=True)
    pi_min, pi_max = float(pool["PI"].min()), float(pool["PI"].max())
    if pi_max > pi_min + 1e-6:
        edges = np.linspace(pi_min - 1e-6, pi_max + 1e-6, 4)
        tercile_bins = [
            pool.index[(pool["PI"] >= edges[k]) & (pool["PI"] <= edges[k + 1])].values
            for k in range(3)
        ]
    else:
        tercile_bins = np.array_split(pool.index.values, 3)

    selected: List[str] = []
    used_folds = set()

    def _pick_best(sub_df: pd.DataFrame, target_mode: str) -> Optional[str]:
        avail = sub_df[~sub_df["Specimen_ID"].isin(selected)].copy()
        if len(avail) == 0:
            return None
        # Score candidates deterministically by stiffness target, broad strain, & new fold coverage
        avail["new_fold"] = (~avail["fold"].isin(used_folds)).astype(float)
        if target_mode == "stiff":
            avail["score"] = (
                avail["Vs_mps"] / pool["Vs_mps"].max()
                + 0.40 * (avail["g_max"] / pool["g_max"].max())
                + 0.60 * avail["new_fold"]
            )
        elif target_mode == "soft_high_pi":
            # Softest grounded specimen with maximum PI & broad strain range (>=0.50% preferred)
            avail["score"] = (
                (1.0 - avail["Vs_mps"] / pool["Vs_mps"].max())
                + 0.90 * (avail["PI"] / pool["PI"].max())
                + 0.60 * (avail["g_max"] / pool["g_max"].max())
                + 0.60 * avail["new_fold"]
            )
        elif target_mode == "low_pi_moderate":
            # Lowest-PI moderate stiffness specimen with broad strain coverage
            vs_target = 215.0
            avail["score"] = (
                -np.abs(avail["Vs_mps"] - vs_target) / 100.0
                - 0.80 * (avail["PI"] / max(pool["PI"].max(), 1.0))
                + 0.60 * (avail["g_max"] / pool["g_max"].max())
                + 0.60 * avail["new_fold"]
            )
        else:
            # Moderate stiffness (near 200-225 m/s) with broad lab strain and distinct PI
            vs_target = 215.0
            avail["score"] = (
                -np.abs(avail["Vs_mps"] - vs_target) / 100.0
                + 0.80 * (avail["g_max"] / pool["g_max"].max())
                + 0.60 * avail["new_fold"]
            )
        best_row = avail.sort_values("score", ascending=False).iloc[0]
        return str(best_row["Specimen_ID"])

    # Pick 2 per PI tercile: [Low PI: low-PI moderate + stiff], [Med PI: moderate + stiff], [High PI: soft + stiff]
    tercile_modes = [
        ("low_pi_moderate", "stiff"),
        ("moderate", "stiff"),
        ("soft_high_pi", "stiff"),
    ]
    for idx_arr, (mode_a, mode_b) in zip(tercile_bins, tercile_modes):
        if len(idx_arr) == 0:
            continue
        sub = pool.loc[idx_arr]
        for mode in (mode_a, mode_b):
            if len(selected) >= n_profiles:
                break
            sp = _pick_best(sub, mode)
            if sp is not None:
                selected.append(sp)
                used_folds.add(int(pool.loc[pool["Specimen_ID"] == sp, "fold"].iloc[0]))

    # Fill any remainder if bins had < 2 specimens
    while len(selected) < n_profiles and len(selected) < len(pool):
        sp = _pick_best(pool, "moderate")
        if sp is None:
            break
        selected.append(sp)

    # Order selected profiles monotonically by PI_pct for clear plotting & reporting
    order_df = pool[pool["Specimen_ID"].isin(selected)].sort_values(["PI", "Gmax"])
    return list(order_df["Specimen_ID"].values)


def propagate_cqr_envelope(
    acc_rock_g: np.ndarray,
    dt: float,
    gmax_MPa: float,
    density_Mg_m3: float,
    curve_strains_pct: np.ndarray,
    gg_point: np.ndarray,
    d_point_pct: np.ndarray,
    gg_ci_lower: np.ndarray,
    gg_ci_upper: np.ndarray,
    d_ci_lower: np.ndarray,
    d_ci_upper: np.ndarray,
    periods_s: Optional[np.ndarray] = None,
    **sra_kwargs,
) -> Dict:
    """
    Propagate 95% CQR (G/Gmax, D) bounds through 1D equivalent-linear SRA using the
    4-Corner Deterministic Envelope:
      (gg_lo, d_lo), (gg_lo, d_hi), (gg_hi, d_lo), (gg_hi, d_hi)
    and take the pointwise [min, max] across the 4 corners (enclosing the point
    prediction so nonlinear resonance shifts between corners remain bounded).
    """
    if periods_s is None:
        periods = np.geomspace(0.05, 3.0, 50)
    else:
        periods = np.asarray(periods_s, dtype=float)

    res_point = run_equivalent_linear_sra(
        acc_rock_g=acc_rock_g,
        dt=dt,
        gmax_MPa=gmax_MPa,
        density_Mg_m3=density_Mg_m3,
        curve_strains_pct=curve_strains_pct,
        curve_gg=gg_point,
        curve_d_pct=d_point_pct,
        **sra_kwargs,
    )
    _, sa_point = compute_response_spectrum(res_point["acc_surface_g"], dt=dt, periods_s=periods)

    # Skip redundant corner solves if bounds identically equal point prediction
    envelope_label = (
        "4-Corner Deterministic Sensitivity Envelope "
        "(CQR Input Bounds; not a calibrated 95% joint output CI)"
    )
    if (
        np.allclose(gg_ci_lower, gg_point)
        and np.allclose(gg_ci_upper, gg_point)
        and np.allclose(d_ci_lower, d_point_pct)
        and np.allclose(d_ci_upper, d_point_pct)
    ):
        return {
            "periods_s": periods,
            "sra_point": res_point,
            "pga_point_g": res_point["pga_surface_g"],
            "pga_cqr_lower_g": res_point["pga_surface_g"],
            "pga_cqr_upper_g": res_point["pga_surface_g"],
            "sa_point_g": sa_point,
            "sa_cqr_lower_g": sa_point.copy(),
            "sa_cqr_upper_g": sa_point.copy(),
            "all_converged": bool(res_point["converged"]),
            "any_exceeds_measured_strain": bool(res_point["exceeds_measured_strain"]),
            "point_converged": bool(res_point["converged"]),
            "point_n_iter": int(res_point["n_iter"]),
            "point_max_rel_err": float(res_point["max_rel_err"]),
            "n_corners_evaluated": 0,
            "n_corners_converged": 0,
            "max_corner_n_iter": int(res_point["n_iter"]),
            "max_corner_rel_err": float(res_point["max_rel_err"]),
            "n_corners_exceeds_measured_strain": 0,
            "corner_sa_list": [],
            "corner_pga_list": [],
            "corner_results": [],
            "envelope_type": envelope_label,
        }

    corners = [
        (gg_ci_lower, d_ci_lower),
        (gg_ci_lower, d_ci_upper),
        (gg_ci_upper, d_ci_lower),
        (gg_ci_upper, d_ci_upper),
    ]
    corner_sas = []
    corner_pgas = []
    corner_results = []
    corner_convs = []
    corner_n_iters = []
    corner_rel_errs = []
    corner_exceeds = []
    all_conv = bool(res_point["converged"])
    any_exceed = bool(res_point["exceeds_measured_strain"])

    for gg_c, d_c in corners:
        rc = run_equivalent_linear_sra(
            acc_rock_g=acc_rock_g,
            dt=dt,
            gmax_MPa=gmax_MPa,
            density_Mg_m3=density_Mg_m3,
            curve_strains_pct=curve_strains_pct,
            curve_gg=gg_c,
            curve_d_pct=d_c,
            **sra_kwargs,
        )
        _, sc = compute_response_spectrum(rc["acc_surface_g"], dt=dt, periods_s=periods)
        corner_sas.append(sc)
        corner_pgas.append(rc["pga_surface_g"])
        corner_results.append(rc)
        corner_convs.append(bool(rc["converged"]))
        corner_n_iters.append(int(rc["n_iter"]))
        corner_rel_errs.append(float(rc["max_rel_err"]))
        corner_exceeds.append(bool(rc["exceeds_measured_strain"]))
        all_conv = all_conv and bool(rc["converged"])
        any_exceed = any_exceed or bool(rc["exceeds_measured_strain"])

    corner_sas_arr = np.vstack(corner_sas)
    sa_lower = np.minimum(sa_point, np.min(corner_sas_arr, axis=0))
    sa_upper = np.maximum(sa_point, np.max(corner_sas_arr, axis=0))

    pga_lower = float(min(res_point["pga_surface_g"], min(corner_pgas)))
    pga_upper = float(max(res_point["pga_surface_g"], max(corner_pgas)))

    return {
        "periods_s": periods,
        "sra_point": res_point,
        "pga_point_g": res_point["pga_surface_g"],
        "pga_cqr_lower_g": pga_lower,
        "pga_cqr_upper_g": pga_upper,
        "sa_point_g": sa_point,
        "sa_cqr_lower_g": sa_lower,
        "sa_cqr_upper_g": sa_upper,
        "all_converged": all_conv,
        "any_exceeds_measured_strain": any_exceed,
        "point_converged": bool(res_point["converged"]),
        "point_n_iter": int(res_point["n_iter"]),
        "point_max_rel_err": float(res_point["max_rel_err"]),
        "n_corners_evaluated": 4,
        "n_corners_converged": int(sum(corner_convs)),
        "max_corner_n_iter": int(max([int(res_point["n_iter"])] + corner_n_iters)),
        "max_corner_rel_err": float(max([float(res_point["max_rel_err"])] + corner_rel_errs)),
        "n_corners_exceeds_measured_strain": int(sum(corner_exceeds)),
        "corner_sa_list": corner_sas,
        "corner_pga_list": corner_pgas,
        "corner_results": corner_results,
        "envelope_type": envelope_label,
    }


def _effective_column_period_s(
    res_dict: Dict,
    profile_height_m: float,
    gmax_MPa: float,
    density_Mg_m3: float,
) -> float:
    """Compute effective 1D fundamental site period T_1 = 4 * sum(h_i / V_{s,i}) [s]."""
    final_gg = np.maximum(np.asarray(res_dict["final_gg_profile"], dtype=float), 0.01)
    n_sub = max(len(final_gg), 1)
    h_sub = float(profile_height_m) / float(n_sub)
    vs0 = np.sqrt(float(gmax_MPa) * 1e6 / (float(density_Mg_m3) * 1000.0))
    vs_layers = vs0 * np.sqrt(final_gg)
    return float(4.0 * np.sum(h_sub / vs_layers))


def validate_sra_envelope_interior_and_resonance(
    acc_rock_g: np.ndarray,
    dt: float,
    gmax_MPa: float,
    density_Mg_m3: float,
    curve_strains_pct: np.ndarray,
    gg_ci_lower: np.ndarray,
    gg_ci_upper: np.ndarray,
    d_ci_lower: np.ndarray,
    d_ci_upper: np.ndarray,
    env_4corner: Dict,
    n_gg_levels: int = 5,
    n_d_levels: int = 3,
    **sra_kwargs,
) -> Dict:
    """
    Sample interior soil-curve combinations inside [gg_ci_lower, gg_ci_upper] x [d_ci_lower, d_ci_upper]
    to test non-monotonic resonance overshoot beyond the 4-corner deterministic envelope (FAR-13).
    """
    periods = env_4corner["periods_s"]
    sa_4_lo = env_4corner["sa_cqr_lower_g"]
    sa_4_hi = env_4corner["sa_cqr_upper_g"]
    profile_height_m = float(sra_kwargs.get("profile_height_m", 30.0))

    t_eff_list: List[float] = [
        _effective_column_period_s(env_4corner["sra_point"], profile_height_m, gmax_MPa, density_Mg_m3)
    ]
    for rc in env_4corner.get("corner_results", []):
        t_eff_list.append(_effective_column_period_s(rc, profile_height_m, gmax_MPa, density_Mg_m3))

    wg_grid = np.linspace(0.0, 1.0, max(int(n_gg_levels), 3))
    wd_grid = np.linspace(0.0, 1.0, max(int(n_d_levels), 2))

    interior_sas: List[np.ndarray] = []
    for wg in wg_grid:
        for wd in wd_grid:
            if (abs(wg) < 1e-9 or abs(wg - 1.0) < 1e-9) and (abs(wd) < 1e-9 or abs(wd - 1.0) < 1e-9):
                continue
            gg_int = (1.0 - wg) * gg_ci_lower + wg * gg_ci_upper
            d_int = (1.0 - wd) * d_ci_lower + wd * d_ci_upper
            r_int = run_equivalent_linear_sra(
                acc_rock_g=acc_rock_g,
                dt=dt,
                gmax_MPa=gmax_MPa,
                density_Mg_m3=density_Mg_m3,
                curve_strains_pct=curve_strains_pct,
                curve_gg=gg_int,
                curve_d_pct=d_int,
                **sra_kwargs,
            )
            _, sa_int = compute_response_spectrum(r_int["acc_surface_g"], dt=dt, periods_s=periods)
            interior_sas.append(sa_int)
            t_eff_list.append(_effective_column_period_s(r_int, profile_height_m, gmax_MPa, density_Mg_m3))

    if len(interior_sas) == 0:
        return {
            "n_interior_curves": 0,
            "interior_sa_inclusion_rate_pct": 100.0,
            "max_interior_overshoot_g": 0.0,
            "max_interior_undershoot_g": 0.0,
            "resonance_period_spread_s": float(max(t_eff_list) - min(t_eff_list)),
            "sa_interior_aug_lower_g": sa_4_lo.copy(),
            "sa_interior_aug_upper_g": sa_4_hi.copy(),
        }

    int_arr = np.vstack(interior_sas)
    inside = (int_arr >= sa_4_lo[None, :] - 1e-12) & (int_arr <= sa_4_hi[None, :] + 1e-12)
    inclusion_pct = float(np.mean(inside) * 100.0)
    overshoot_g = float(max(0.0, np.max(int_arr - sa_4_hi[None, :])))
    undershoot_g = float(max(0.0, np.max(sa_4_lo[None, :] - int_arr)))

    return {
        "n_interior_curves": int(len(interior_sas)),
        "interior_sa_inclusion_rate_pct": inclusion_pct,
        "max_interior_overshoot_g": overshoot_g,
        "max_interior_undershoot_g": undershoot_g,
        "resonance_period_spread_s": float(max(t_eff_list) - min(t_eff_list)),
        "sa_interior_aug_lower_g": np.minimum(sa_4_lo, np.min(int_arr, axis=0)),
        "sa_interior_aug_upper_g": np.maximum(sa_4_hi, np.max(int_arr, axis=0)),
    }


def run_site_response_benchmark(
    df: pd.DataFrame,
    preds: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    specimen_ids: Optional[List[str]] = None,
    pga_levels_g: Tuple[float, ...] = (0.10, 0.25, 0.40),
    profile_height_m: float = 30.0,
    vs_rock_mps: float = 760.0,
    n_splits: int = 5,
    max_motions: Optional[int] = None,
    periods_s: Optional[np.ndarray] = None,
    uq_groups: Optional[np.ndarray] = None,
    non_convergence_policy: str = "warn",
    exceedance_policy: str = "warn",
    validate_interior: bool = True,
    interior_grid: Tuple[int, int] = (5, 3),
    sra_solver_kwargs: Optional[Dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Run downstream 1D equivalent-linear SRA benchmark on out-of-fold test specimens
    comparing Measured Lab RC (Ground Truth), Exact Darendeli (2001), and Virtual-RC
    with a 4-Corner Deterministic Sensitivity Envelope (CQR Input Bounds), plus
    per-case solver convergence, strain-exceedance diagnostics, and interior resonance checks.
    """
    valid_policies = {"warn", "exclude", "raise"}
    if non_convergence_policy not in valid_policies:
        raise ValueError(f"Invalid non_convergence_policy='{non_convergence_policy}'; must be one of {valid_policies}.")
    if exceedance_policy not in valid_policies:
        raise ValueError(f"Invalid exceedance_policy='{exceedance_policy}'; must be one of {valid_policies}.")

    n_eff_splits = min(n_splits, df["Specimen_ID"].nunique())
    if preds is None:
        if uq_groups is None:
            raw_archive_path = "data/external/Italian_Clays_Archive.xlsx"
            if os.path.exists(raw_archive_path):
                site_meta = load_specimen_site_metadata(raw_archive_path)
                merged_sites = df[["Specimen_ID"]].merge(site_meta, on="Specimen_ID", how="left")["Site"]
                if merged_sites.notna().sum() == len(df):
                    uq_groups = merged_sites.values
        _, preds, _ = run_cross_validation(
            df,
            n_splits=n_eff_splits,
            models_to_run=["baseline", "catboost", "lightgbm", "extratrees", "ensemble"],
            compute_cqr=True,
            compute_shap=False,
            uq_groups=uq_groups,
        )

    gkf = GroupKFold(n_splits=n_eff_splits)
    fold_map: Dict[str, int] = {}
    for fold, (_, va) in enumerate(gkf.split(df, groups=df["Specimen_ID"].values), start=1):
        for sp in df.iloc[va]["Specimen_ID"].unique():
            fold_map[sp] = fold

    if specimen_ids is None:
        specimen_ids = select_representative_profiles(df, n_profiles=6, n_splits=n_eff_splits)

    if periods_s is None:
        periods = np.geomspace(0.05, 3.0, 50)
    else:
        periods = np.asarray(periods_s, dtype=float)

    motions = generate_broadband_rock_motions(pga_levels_g=pga_levels_g)
    if max_motions is not None:
        motion_items = list(motions.items())[:max_motions]
    else:
        motion_items = list(motions.items())

    sra_kwargs = {
        "profile_height_m": profile_height_m,
        "n_sublayers": 15,
        "vs_rock_mps": vs_rock_mps,
    }
    if sra_solver_kwargs:
        sra_kwargs.update(sra_solver_kwargs)

    case_records: List[Dict] = []
    profile_metadata: List[Dict] = []
    spectra_records: Dict[Tuple[str, str, float], Dict] = {}

    for spec in specimen_ids:
        sub = df[df["Specimen_ID"] == spec].sort_values("Shear_Strain_pct")
        idx = sub.index.values
        strains = sub["Shear_Strain_pct"].values
        gmax_MPa = float(sub["Gmax_MPa"].iloc[0])
        rho_Mg_m3 = float(sub["Density_Mg_m3"].iloc[0])
        pi_pct = float(sub["PI_pct"].iloc[0])
        soil_type = str(sub["Soil_Type"].iloc[0])
        vs_mps = float(np.sqrt(gmax_MPa * 1e6 / (rho_Mg_m3 * 1000.0)))
        fold_num = int(fold_map.get(spec, 1))

        profile_metadata.append({
            "Specimen_ID": spec,
            "Fold": fold_num,
            "Soil_Type": soil_type,
            "PI_pct": pi_pct,
            "Gmax_MPa": gmax_MPa,
            "Density_Mg_m3": rho_Mg_m3,
            "Vs_mps": vs_mps,
            "Max_Lab_Strain_pct": float(strains[-1]),
        })

        gg_gt = sub["G_Gmax"].values
        d_gt = sub["Damping_Ratio_pct"].values

        gg_dar = preds["baseline"]["gg"][idx]
        d_dar = preds["baseline"]["d"][idx]

        gg_vrc = preds["ensemble"]["gg"][idx]
        d_vrc = preds["ensemble"]["d"][idx]

        gg_lo = preds["ensemble"].get("cqr_gg_ci_lower", preds["ensemble"]["gg_ci_lower"])[idx]
        gg_hi = preds["ensemble"].get("cqr_gg_ci_upper", preds["ensemble"]["gg_ci_upper"])[idx]
        d_lo = preds["ensemble"].get("cqr_d_ci_lower", preds["ensemble"]["d_ci_lower"])[idx]
        d_hi = preds["ensemble"].get("cqr_d_ci_upper", preds["ensemble"]["d_ci_upper"])[idx]

        for m_name, m_dict in motion_items:
            dt = float(m_dict["dt"])
            for pga_rock in pga_levels_g:
                pga_f = float(pga_rock)
                acc_rock = m_dict["scaled"][pga_f]

                res_gt = run_equivalent_linear_sra(
                    acc_rock, dt, gmax_MPa, rho_Mg_m3, strains, gg_gt, d_gt, **sra_kwargs
                )
                _, sa_gt = compute_response_spectrum(res_gt["acc_surface_g"], dt=dt, periods_s=periods)

                res_dar = run_equivalent_linear_sra(
                    acc_rock, dt, gmax_MPa, rho_Mg_m3, strains, gg_dar, d_dar, **sra_kwargs
                )
                _, sa_dar = compute_response_spectrum(res_dar["acc_surface_g"], dt=dt, periods_s=periods)

                env_vrc = propagate_cqr_envelope(
                    acc_rock_g=acc_rock,
                    dt=dt,
                    gmax_MPa=gmax_MPa,
                    density_Mg_m3=rho_Mg_m3,
                    curve_strains_pct=strains,
                    gg_point=gg_vrc,
                    d_point_pct=d_vrc,
                    gg_ci_lower=gg_lo,
                    gg_ci_upper=gg_hi,
                    d_ci_lower=d_lo,
                    d_ci_upper=d_hi,
                    periods_s=periods,
                    **sra_kwargs,
                )

                sa_vrc = env_vrc["sa_point_g"]
                sa_lo = env_vrc["sa_cqr_lower_g"]
                sa_hi = env_vrc["sa_cqr_upper_g"]

                pga_gt_g = res_gt["pga_surface_g"]
                pga_dar_g = res_dar["pga_surface_g"]
                pga_vrc_g = env_vrc["pga_point_g"]

                pga_ae_dar = abs(pga_dar_g - pga_gt_g)
                pga_ae_vrc = abs(pga_vrc_g - pga_gt_g)
                sa_mae_dar = float(np.mean(np.abs(sa_dar - sa_gt)))
                sa_mae_vrc = float(np.mean(np.abs(sa_vrc - sa_gt)))
                cqr_cov = float(np.mean((sa_gt >= sa_lo) & (sa_gt <= sa_hi)) * 100.0)
                cqr_width = float(np.mean(sa_hi - sa_lo))

                if validate_interior:
                    int_val = validate_sra_envelope_interior_and_resonance(
                        acc_rock_g=acc_rock,
                        dt=dt,
                        gmax_MPa=gmax_MPa,
                        density_Mg_m3=rho_Mg_m3,
                        curve_strains_pct=strains,
                        gg_ci_lower=gg_lo,
                        gg_ci_upper=gg_hi,
                        d_ci_lower=d_lo,
                        d_ci_upper=d_hi,
                        env_4corner=env_vrc,
                        n_gg_levels=interior_grid[0],
                        n_d_levels=interior_grid[1],
                        **sra_kwargs,
                    )
                    sa_aug_lo = int_val["sa_interior_aug_lower_g"]
                    sa_aug_hi = int_val["sa_interior_aug_upper_g"]
                    aug_cov = float(np.mean((sa_gt >= sa_aug_lo) & (sa_gt <= sa_aug_hi)) * 100.0)
                else:
                    int_val = None
                    aug_cov = cqr_cov

                all_conv = bool(res_gt["converged"] and res_dar["converged"] and env_vrc["all_converged"])
                exceed_gt = bool(res_gt["exceeds_measured_strain"])
                exceed_dar = bool(res_dar["exceeds_measured_strain"])
                exceed_vrc = bool(env_vrc["sra_point"]["exceeds_measured_strain"])
                exceed_corners_n = int(env_vrc["n_corners_exceeds_measured_strain"])
                exceed_any = bool(exceed_gt or exceed_dar or bool(env_vrc["any_exceeds_measured_strain"]))

                include_case = True
                if non_convergence_policy == "exclude" and not all_conv:
                    include_case = False
                if exceedance_policy == "exclude" and exceed_any:
                    include_case = False

                spectra_records[(spec, m_name, pga_f)] = {
                    "sa_gt": sa_gt,
                    "sa_dar": sa_dar,
                    "sa_vrc": sa_vrc,
                    "sa_cqr_lo": sa_lo,
                    "sa_cqr_hi": sa_hi,
                    "pga_gt": pga_gt_g,
                    "pga_dar": pga_dar_g,
                    "pga_vrc": pga_vrc_g,
                }

                case_records.append({
                    "Specimen_ID": spec,
                    "Fold": fold_num,
                    "Soil_Type": soil_type,
                    "PI_pct": pi_pct,
                    "Gmax_MPa": round(gmax_MPa, 2),
                    "Vs_mps": round(vs_mps, 1),
                    "Motion_Name": m_name,
                    "PGA_Rock_g": pga_f,
                    "PGA_GT_g": round(pga_gt_g, 5),
                    "PGA_Darendeli_g": round(pga_dar_g, 5),
                    "PGA_VirtualRC_g": round(pga_vrc_g, 5),
                    "PGA_VRC_CQR_Low_g": round(env_vrc["pga_cqr_lower_g"], 5),
                    "PGA_VRC_CQR_High_g": round(env_vrc["pga_cqr_upper_g"], 5),
                    "PGA_AE_Darendeli_g": round(pga_ae_dar, 5),
                    "PGA_AE_VirtualRC_g": round(pga_ae_vrc, 5),
                    "Sa_MAE_Darendeli_g": round(sa_mae_dar, 5),
                    "Sa_MAE_VirtualRC_g": round(sa_mae_vrc, 5),
                    "CQR_Sa_Coverage_pct": round(cqr_cov, 2),
                    "Mean_CQR_Band_Width_g": round(cqr_width, 5),
                    "Max_Eff_Strain_GT_pct": round(res_gt["max_eff_strain_pct"], 4),
                    "Max_Eff_Strain_Dar_pct": round(res_dar["max_eff_strain_pct"], 4),
                    "Max_Eff_Strain_VRC_pct": round(env_vrc["sra_point"]["max_eff_strain_pct"], 4),
                    "Max_Lab_Strain_pct": round(float(strains[-1]), 4),
                    "GT_Converged": bool(res_gt["converged"]),
                    "GT_N_Iter": int(res_gt["n_iter"]),
                    "GT_Max_Rel_Err": round(float(res_gt["max_rel_err"]), 6),
                    "Dar_Converged": bool(res_dar["converged"]),
                    "Dar_N_Iter": int(res_dar["n_iter"]),
                    "Dar_Max_Rel_Err": round(float(res_dar["max_rel_err"]), 6),
                    "VRC_Point_Converged": bool(env_vrc["point_converged"]),
                    "VRC_Point_N_Iter": int(env_vrc["point_n_iter"]),
                    "VRC_Point_Max_Rel_Err": round(float(env_vrc["point_max_rel_err"]), 6),
                    "VRC_N_Corners_Converged": int(env_vrc["n_corners_converged"]),
                    "VRC_Max_Corner_N_Iter": int(env_vrc["max_corner_n_iter"]),
                    "VRC_Max_Corner_Rel_Err": round(float(env_vrc["max_corner_rel_err"]), 6),
                    "All_Converged": all_conv,
                    "Exceeds_Lab_Strain_GT": exceed_gt,
                    "Exceeds_Lab_Strain_Dar": exceed_dar,
                    "Exceeds_Lab_Strain_VRC": exceed_vrc,
                    "Exceeds_Lab_Strain_Corners_Count": exceed_corners_n,
                    "Any_Exceeds_Lab_Strain": exceed_any,
                    "Included_In_Primary_Summary": include_case,
                    "Envelope_Type": env_vrc["envelope_type"],
                    "Interior_Sa_Inclusion_pct": round(int_val["interior_sa_inclusion_rate_pct"], 2) if int_val else float("nan"),
                    "Max_Interior_Overshoot_g": round(int_val["max_interior_overshoot_g"], 5) if int_val else float("nan"),
                    "Max_Interior_Undershoot_g": round(int_val["max_interior_undershoot_g"], 5) if int_val else float("nan"),
                    "Resonance_Period_Spread_s": round(int_val["resonance_period_spread_s"], 4) if int_val else float("nan"),
                    "Interior_Aug_Sa_Coverage_pct": round(aug_cov, 2),
                })

    case_df = pd.DataFrame(case_records)

    n_non_conv = int((~case_df["All_Converged"]).sum())
    if n_non_conv > 0:
        msg = f"SRA solver did not converge within max_iter for {n_non_conv}/{len(case_df)} case runs."
        if non_convergence_policy == "raise":
            raise RuntimeError(msg)
        elif non_convergence_policy == "warn":
            logger.warning(msg)

    n_exceed_any = int(case_df["Any_Exceeds_Lab_Strain"].sum())
    if n_exceed_any > 0:
        msg = (
            f"Effective shear strain exceeded max measured laboratory strain in {n_exceed_any}/{len(case_df)} "
            f"cases (endpoint strain capping active across GT/Dar/VRC/corners)."
        )
        if exceedance_policy == "raise":
            raise RuntimeError(msg)
        elif exceedance_policy == "warn":
            logger.warning(msg)

    def _summarize(sub_df: pd.DataFrame, label: str) -> Dict:
        if len(sub_df) == 0:
            return {
                "Intensity_Level": label,
                "N_Cases": 0,
                "Non_Converged_Cases": 0,
                "Darendeli_PGA_MAE_g": 0.0,
                "VirtualRC_PGA_MAE_g": 0.0,
                "PGA_MAE_Reduction_pct": 0.0,
                "Darendeli_Sa_MAE_g": 0.0,
                "VirtualRC_Sa_MAE_g": 0.0,
                "Sa_MAE_Reduction_pct": 0.0,
                "CQR_Sa_Coverage_pct": 0.0,
                "Mean_CQR_Band_Width_g": 0.0,
                "Exceeds_Lab_Strain_Cases": 0,
                "Any_Exceeds_Lab_Strain_Cases": 0,
                "Interior_Sa_Inclusion_pct": 100.0 if validate_interior else float("nan"),
                "Max_Interior_Overshoot_g": 0.0 if validate_interior else float("nan"),
                "Envelope_Type": "4-Corner Deterministic Sensitivity Envelope",
            }
        dar_pga = float(sub_df["PGA_AE_Darendeli_g"].mean())
        vrc_pga = float(sub_df["PGA_AE_VirtualRC_g"].mean())
        dar_sa = float(sub_df["Sa_MAE_Darendeli_g"].mean())
        vrc_sa = float(sub_df["Sa_MAE_VirtualRC_g"].mean())
        pga_red = ((dar_pga - vrc_pga) / dar_pga * 100.0) if dar_pga > 0 else 0.0
        sa_red = ((dar_sa - vrc_sa) / dar_sa * 100.0) if dar_sa > 0 else 0.0
        return {
            "Intensity_Level": label,
            "N_Cases": int(len(sub_df)),
            "Non_Converged_Cases": int((~sub_df["All_Converged"]).sum()),
            "Darendeli_PGA_MAE_g": round(dar_pga, 5),
            "VirtualRC_PGA_MAE_g": round(vrc_pga, 5),
            "PGA_MAE_Reduction_pct": round(pga_red, 2),
            "Darendeli_Sa_MAE_g": round(dar_sa, 5),
            "VirtualRC_Sa_MAE_g": round(vrc_sa, 5),
            "Sa_MAE_Reduction_pct": round(sa_red, 2),
            "CQR_Sa_Coverage_pct": round(float(sub_df["CQR_Sa_Coverage_pct"].mean()), 2),
            "Mean_CQR_Band_Width_g": round(float(sub_df["Mean_CQR_Band_Width_g"].mean()), 5),
            "Exceeds_Lab_Strain_Cases": int(sub_df["Exceeds_Lab_Strain_GT"].sum()),
            "Any_Exceeds_Lab_Strain_Cases": int(sub_df["Any_Exceeds_Lab_Strain"].sum()),
            "Interior_Sa_Inclusion_pct": round(float(sub_df["Interior_Sa_Inclusion_pct"].mean()), 2) if validate_interior else float("nan"),
            "Max_Interior_Overshoot_g": round(float(sub_df["Max_Interior_Overshoot_g"].max()), 5) if validate_interior else float("nan"),
            "Envelope_Type": "4-Corner Deterministic Sensitivity Envelope",
        }

    primary_df = case_df[case_df["Included_In_Primary_Summary"]]
    summary_rows = [
        _summarize(primary_df[primary_df["PGA_Rock_g"] == float(pga)], f"PGA_rock = {float(pga):.2f}g")
        for pga in pga_levels_g
    ]
    summary_rows.append(_summarize(primary_df, "Overall (All Intensities)"))
    summary_rows.append(_summarize(case_df[case_df["All_Converged"]], "Converged Only (All Models)"))
    summary_rows.append(
        _summarize(
            case_df[case_df["All_Converged"] & (~case_df["Any_Exceeds_Lab_Strain"])],
            "Converged & In-Domain (<= Lab Max Strain)",
        )
    )
    summary_df = pd.DataFrame(summary_rows)

    interior_val_df = None
    if validate_interior:
        interior_val_df = case_df[[
            "Specimen_ID", "Fold", "Motion_Name", "PGA_Rock_g",
            "CQR_Sa_Coverage_pct", "Interior_Aug_Sa_Coverage_pct",
            "Interior_Sa_Inclusion_pct", "Max_Interior_Overshoot_g",
            "Max_Interior_Undershoot_g", "Resonance_Period_Spread_s",
        ]].copy()

    payload = {
        "periods_s": periods,
        "pga_levels_g": [float(p) for p in pga_levels_g],
        "motions": [m_name for m_name, _ in motion_items],
        "profiles": profile_metadata,
        "spectra": spectra_records,
        "profile_height_m": profile_height_m,
        "vs_rock_mps": vs_rock_mps,
        "non_convergence_policy": non_convergence_policy,
        "exceedance_policy": exceedance_policy,
        "envelope_type": "4-Corner Deterministic Sensitivity Envelope (CQR Input Bounds; not a calibrated 95% joint output CI)",
        "uq_split_roles": preds.get("uq_split_roles"),
        "interior_validation_df": interior_val_df,
    }
    return case_df, summary_df, payload


def export_site_response_results(
    case_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    payload: Dict,
    output_dir: str = "results",
) -> Tuple[str, str]:
    """
    Export downstream 1D site response benchmark summary tables, per-case convergence/
    strain diagnostics, and interior envelope validation to `output_dir`.
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "site_response_error_summary.csv")
    summary_df.to_csv(csv_path, index=False)
    logger.info(f"Saved site response summary CSV to: {csv_path}")

    case_csv_path = os.path.join(output_dir, "site_response_case_diagnostics.csv")
    case_df.to_csv(case_csv_path, index=False)
    logger.info(f"Saved per-case SRA diagnostics CSV to: {case_csv_path}")

    if isinstance(payload.get("interior_validation_df"), pd.DataFrame):
        int_csv_path = os.path.join(output_dir, "site_response_interior_validation.csv")
        payload["interior_validation_df"].to_csv(int_csv_path, index=False)
        logger.info(f"Saved interior SRA envelope validation CSV to: {int_csv_path}")

    if isinstance(payload.get("uq_split_roles"), pd.DataFrame):
        uq_roles_path = os.path.join(output_dir, "site_response_uq_split_roles.csv")
        payload["uq_split_roles"].to_csv(uq_roles_path, index=False)
        logger.info(f"Saved SRA UQ split roles CSV to: {uq_roles_path}")

    # Build per-profile summary breakdown
    prof_rows = []
    for pmeta in payload["profiles"]:
        sp = pmeta["Specimen_ID"]
        sub = case_df[case_df["Specimen_ID"] == sp]
        dar_pga = float(sub["PGA_AE_Darendeli_g"].mean())
        vrc_pga = float(sub["PGA_AE_VirtualRC_g"].mean())
        dar_sa = float(sub["Sa_MAE_Darendeli_g"].mean())
        vrc_sa = float(sub["Sa_MAE_VirtualRC_g"].mean())
        pga_red = ((dar_pga - vrc_pga) / dar_pga * 100.0) if dar_pga > 0 else 0.0
        sa_red = ((dar_sa - vrc_sa) / dar_sa * 100.0) if dar_sa > 0 else 0.0
        prof_rows.append({
            "Specimen_ID": sp,
            "Fold": pmeta["Fold"],
            "Soil_Type": pmeta["Soil_Type"],
            "PI_pct": pmeta["PI_pct"],
            "Gmax_MPa": pmeta["Gmax_MPa"],
            "Vs_mps": pmeta["Vs_mps"],
            "Max_Lab_Strain_pct": pmeta["Max_Lab_Strain_pct"],
            "Max_Eff_Strain_GT_pct": float(sub["Max_Eff_Strain_GT_pct"].max()),
            "Darendeli_PGA_MAE_g": dar_pga,
            "VirtualRC_PGA_MAE_g": vrc_pga,
            "PGA_MAE_Red_pct": pga_red,
            "Darendeli_Sa_MAE_g": dar_sa,
            "VirtualRC_Sa_MAE_g": vrc_sa,
            "Sa_MAE_Red_pct": sa_red,
            "CQR_Sa_Cov_pct": float(sub["CQR_Sa_Coverage_pct"].mean()),
        })
    prof_df = pd.DataFrame(prof_rows)

    overall = summary_df[summary_df["Intensity_Level"] == "Overall (All Intensities)"].iloc[0]
    in_dom_sub = summary_df[summary_df["Intensity_Level"] == "Converged & In-Domain (<= Lab Max Strain)"]
    conv_sub = summary_df[summary_df["Intensity_Level"] == "Converged Only (All Models)"]
    n_non_conv_total = int((~case_df["All_Converged"]).sum())
    n_exceed_gt_total = int(case_df["Exceeds_Lab_Strain_GT"].sum())
    n_exceed_any_total = int(case_df["Any_Exceeds_Lab_Strain"].sum())

    md_path = os.path.join(output_dir, "site_response_error_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Downstream 1D Equivalent-Linear Seismic Site Response Validation\n\n")
        f.write("Evaluates whether `Virtual-RC` out-of-fold $(G/G_{\\max}, D)$ predictions improve downstream geotechnical seismic site response predictions relative to **Exact Darendeli (2001)** when benchmarked against **Measured Laboratory RC Curves** (Ground Truth).\n\n")
        f.write("## Solver & Modeling Configuration\n\n")
        f.write(f"- **Wave Propagation Solver:** Self-contained 1D frequency-domain viscoelastic transfer function solver (Kramer 1996 / Strata) with complex modulus $G^* = G(1 + 2iD)$ and iterative effective strain $\\gamma_{{\\mathrm{{eff}}}} = 0.65 \\gamma_{{\\max}}$ (15 sublayers, 1.5% convergence tolerance).\n")
        f.write(f"- **Soil Column & Bedrock (Lab-$G_{{\\max}}$-Conditioned):** Uniform $H = {payload['profile_height_m']:.0f}\\text{{ m}}$ clay profile parameterized with each specimen's laboratory-measured $G_{{\\max}}$ and $\\rho$ (equivalent $V_s = \\sqrt{{G_{{\\max,\\mathrm{{lab}}}} / \\rho}}$; not field borehole $V_s$ measurements) overlying elastic bedrock ($V_{{s,\\mathrm{{rock}}}} = {payload['vs_rock_mps']:.0f}\\text{{ m/s}}$, $\\rho_{{\\mathrm{{rock}}}} = 2400\\text{{ kg/m}}^3$, $D_{{\\mathrm{{rock}}}} = 0.5\\%$, outcrop motion).\n")
        f.write(f"- **Input Ground Motions:** {len(payload['motions'])} deterministic synthetic broadband rock accelerograms (Clough-Penzien / Kanai-Tajimi filtered Gaussian noise with Saragoni-Hart envelopes) scaled to $PGA_{{\\mathrm{{rock}}}} \\in \\{{{', '.join(f'{p:.2f}g' for p in payload['pga_levels_g'])}\\}}$.\n")
        f.write(f"- **Response Spectra & Sensitivity Envelope:** 5%-damped Elastic $S_a(T)$ ($T \\in [0.05\\text{{ s}}, 3.0\\text{{ s}}]$) via exact Nigam & Jennings (1969) integration; input curve uncertainty is propagated as a **{payload.get('envelope_type', '4-Corner Deterministic Sensitivity Envelope')}** across disjoint Train/Cal/Test CQR curve bounds $(G/G_{{\\max,\\mathrm{{lo/hi}}}}, D_{{\\mathrm{{lo/hi}}}})$.\n")
        f.write(f"- **Convergence & Strain-Domain Audit:** Across all {len(case_df)} cases, **{len(case_df) - n_non_conv_total}/{len(case_df)}** achieved full convergence across Ground Truth, Darendeli, VRC point, and all 4 corners (`All_Converged`); effective strain exceeded max measured laboratory strain in **{n_exceed_gt_total}** GT cases (**{n_exceed_any_total}** cases across any model/corner; see `results/site_response_case_diagnostics.csv`).\n\n")

        f.write("## Surface PGA & Spectral Acceleration $S_a(T)$ Error Summary\n\n")
        f.write("| Intensity Level / Cohort | Cases | Non-Conv. | Darendeli PGA MAE [g] | Virtual-RC PGA MAE [g] | PGA MAE Red. [%] | Darendeli $S_a$ MAE [g] | Virtual-RC $S_a$ MAE [g] | $S_a$ MAE Red. [%] | 4-Corner $S_a$ Inclusion [%] | Mean Band Width [g] | Exceeds Lab $\\gamma_{\\max}$ (GT / Any) |\n")
        f.write("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, row in summary_df.iterrows():
            f.write(
                f"| {row['Intensity_Level']} | {int(row['N_Cases'])} | {int(row['Non_Converged_Cases'])} | "
                f"{row['Darendeli_PGA_MAE_g']:.4f} | {row['VirtualRC_PGA_MAE_g']:.4f} | {row['PGA_MAE_Reduction_pct']:+.2f}% | "
                f"{row['Darendeli_Sa_MAE_g']:.4f} | {row['VirtualRC_Sa_MAE_g']:.4f} | {row['Sa_MAE_Reduction_pct']:+.2f}% | "
                f"{row['CQR_Sa_Coverage_pct']:.2f}% | {row['Mean_CQR_Band_Width_g']:.4f} | "
                f"{int(row['Exceeds_Lab_Strain_Cases'])} / {int(row['Any_Exceeds_Lab_Strain_Cases'])} |\n"
            )
        f.write("\n")

        f.write("## Per-Profile Breakdown (Out-of-Fold Test Specimens)\n\n")
        f.write("| Specimen | Fold | USCS | $PI$ [%] | Lab $G_{\\max}$ [MPa] | Derived $V_s$ [m/s] | Lab $\\gamma_{\\max}$ [%] | Peak $\\gamma_{\\mathrm{eff}}$ [%] | Dar PGA MAE [g] | VRC PGA MAE [g] | PGA Red. [%] | Dar $S_a$ MAE [g] | VRC $S_a$ MAE [g] | $S_a$ Red. [%] | 4-Corner Incl. [%] |\n")
        f.write("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in prof_df.iterrows():
            f.write(
                f"| {r['Specimen_ID']} | {int(r['Fold'])} | {r['Soil_Type']} | {r['PI_pct']:.0f} | "
                f"{r['Gmax_MPa']:.1f} | {r['Vs_mps']:.1f} | {r['Max_Lab_Strain_pct']:.3f}% | {r['Max_Eff_Strain_GT_pct']:.3f}% | "
                f"{r['Darendeli_PGA_MAE_g']:.4f} | {r['VirtualRC_PGA_MAE_g']:.4f} | {r['PGA_MAE_Red_pct']:+.1f}% | "
                f"{r['Darendeli_Sa_MAE_g']:.4f} | {r['VirtualRC_Sa_MAE_g']:.4f} | {r['Sa_MAE_Red_pct']:+.1f}% | "
                f"{r['CQR_Sa_Cov_pct']:.1f}% |\n"
            )
        f.write("\n")

        f.write("## Key Findings & Methodological Qualifications\n\n")
        f.write(f"- **Surface PGA Accuracy (Primary {int(overall['N_Cases'])} Cases):** `Virtual-RC` reduces Surface PGA MAE from **{overall['Darendeli_PGA_MAE_g']:.4f}g** (Exact Darendeli 2001) to **{overall['VirtualRC_PGA_MAE_g']:.4f}g** (**{overall['PGA_MAE_Reduction_pct']:.2f}% reduction**).\n")
        f.write(f"- **Elastic Response Spectrum $S_a(T)$ Accuracy:** Across $T \\in [0.05\\text{{ s}}, 3.0\\text{{ s}}]$, `Virtual-RC` reduces Spectral Acceleration MAE from **{overall['Darendeli_Sa_MAE_g']:.4f}g** to **{overall['VirtualRC_Sa_MAE_g']:.4f}g** (**{overall['Sa_MAE_Reduction_pct']:.2f}% reduction**).\n")
        if len(in_dom_sub) > 0:
            ind = in_dom_sub.iloc[0]
            f.write(f"- **Strictly Converged & In-Domain Cohort ($\\gamma_{{\\mathrm{{eff}}}} \\le \\gamma_{{\\mathrm{{lab,max}}}}$, $N={int(ind['N_Cases'])}$):** PGA MAE reduction is **{ind['PGA_MAE_Reduction_pct']:.2f}%** and $S_a(T)$ MAE reduction is **{ind['Sa_MAE_Reduction_pct']:.2f}%**.\n")
        if len(conv_sub) > 0:
            cvr = conv_sub.iloc[0]
            f.write(f"- **All-Converged Cohort ($N={int(cvr['N_Cases'])}$):** PGA MAE reduction is **{cvr['PGA_MAE_Reduction_pct']:.2f}%** and $S_a(T)$ MAE reduction is **{cvr['Sa_MAE_Reduction_pct']:.2f}%**.\n")
        f.write(
            f"- **4-Corner Deterministic Sensitivity Envelope vs. Interior Nonlinearity:** The 4-corner envelope encloses Ground Truth $S_a(T)$ curves at **{overall['CQR_Sa_Coverage_pct']:.2f}%** mean period-wise rate (band width **{overall['Mean_CQR_Band_Width_g']:.4f}g**). "
            f"Note that this 4-corner propagation is a **deterministic sensitivity bracket** of disjoint CQR input bounds, not a formal 95% joint output prediction interval."
        )
        if pd.notna(overall.get("Interior_Sa_Inclusion_pct", np.nan)):
            f.write(
                f" Sampling intermediate interior $(G/G_{{\\max}}, D)$ curves confirms non-monotonic resonance-period shifting inside the box (`mean interior Sa inclusion = {overall['Interior_Sa_Inclusion_pct']:.2f}%`, max interior overshoot above the 4-corner upper envelope = **{overall['Max_Interior_Overshoot_g']:.4f}g**; see `results/site_response_interior_validation.csv`)."
            )
        f.write("\n")

    logger.info(f"Saved site response summary Markdown to: {md_path}")
    return csv_path, md_path


def plot_site_response_spectra(
    case_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    payload: Dict,
    output_dir: str = "results",
) -> str:
    """
    Generate publication-ready 300-DPI figure comparing 5%-damped surface
    response spectra S_a(T) from Measured Lab RC (Ground Truth), Exact Darendeli (2001),
    and Virtual-RC with 4-corner 95% CQR uncertainty bands.
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    profiles = payload["profiles"]
    pga_levels = payload["pga_levels_g"]
    motions = payload["motions"]
    periods = payload["periods_s"]
    spectra = payload["spectra"]

    n_rows = len(profiles)
    n_cols = len(pga_levels)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.3 * n_cols, 3.2 * n_rows + 1.1),
        sharex=True,
        squeeze=False,
    )

    col_max_sa = [0.0 for _ in range(n_cols)]

    for r_idx, pmeta in enumerate(profiles):
        sp = pmeta["Specimen_ID"]

        for c_idx, pga in enumerate(pga_levels):
            ax = axes[r_idx, c_idx]

            sa_gt_list = [spectra[(sp, m, pga)]["sa_gt"] for m in motions]
            sa_dar_list = [spectra[(sp, m, pga)]["sa_dar"] for m in motions]
            sa_vrc_list = [spectra[(sp, m, pga)]["sa_vrc"] for m in motions]
            sa_lo_list = [spectra[(sp, m, pga)]["sa_cqr_lo"] for m in motions]
            sa_hi_list = [spectra[(sp, m, pga)]["sa_cqr_hi"] for m in motions]

            sa_gt_mean = np.mean(sa_gt_list, axis=0)
            sa_dar_mean = np.mean(sa_dar_list, axis=0)
            sa_vrc_mean = np.mean(sa_vrc_list, axis=0)
            sa_lo_mean = np.mean(sa_lo_list, axis=0)
            sa_hi_mean = np.mean(sa_hi_list, axis=0)

            col_max_sa[c_idx] = max(
                col_max_sa[c_idx],
                float(np.max(sa_hi_mean)),
                float(np.max(sa_gt_mean)),
                float(np.max(sa_dar_mean)),
            )

            sub_case = case_df[(case_df["Specimen_ID"] == sp) & (case_df["PGA_Rock_g"] == pga)]
            dar_sa_mae = float(sub_case["Sa_MAE_Darendeli_g"].mean())
            vrc_sa_mae = float(sub_case["Sa_MAE_VirtualRC_g"].mean())
            cov_pct = float(sub_case["CQR_Sa_Coverage_pct"].mean())

            ax.fill_between(
                periods, sa_lo_mean, sa_hi_mean,
                color="forestgreen", alpha=0.22, label="VRC 4-Corner Sensitivity Band", zorder=2
            )
            ax.semilogx(
                periods, sa_dar_mean,
                color="#1f77b4", linestyle="--", linewidth=1.9, label="Exact Darendeli (2001)", zorder=4
            )
            ax.semilogx(
                periods, sa_gt_mean,
                color="black", linestyle="-", linewidth=2.2, label="Measured Lab RC (Ground Truth)", zorder=5
            )
            ax.semilogx(
                periods, sa_vrc_mean,
                color="forestgreen", linestyle="-", linewidth=2.2, label="Virtual-RC (Ensemble)", zorder=6
            )

            ax.grid(True, which="both", linestyle=":", alpha=0.55)
            ax.set_xlim(periods[0], periods[-1])

            if r_idx == 0:
                ax.set_title(f"$PGA_{{\\mathrm{{rock}}}} = {pga:.2f}g$", fontsize=12, fontweight="bold", pad=8)

            if c_idx == 0:
                ax.set_ylabel(
                    f"{sp} ({pmeta['Soil_Type']}, Fold {pmeta['Fold']})\n"
                    f"PI={pmeta['PI_pct']:.0f}%, $V_s$={pmeta['Vs_mps']:.0f} m/s\n"
                    r"Surface $S_a(T)$ [$g$]",
                    fontsize=9.5,
                    fontweight="bold",
                )

            if r_idx == n_rows - 1:
                ax.set_xlabel(r"Structural Period $T$ [s]", fontsize=10.5)

            ann = (
                f"$S_a$ MAE: Dar {dar_sa_mae:.3f}g | VRC {vrc_sa_mae:.3f}g\n"
                f"4-Corner Incl: {cov_pct:.1f}%"
            )
            ax.text(
                0.97, 0.94, ann,
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.88),
            )

    # Share y-axis scale column-wise so each shaking intensity remains clearly legible across profiles
    for c_idx in range(n_cols):
        y_top = max(col_max_sa[c_idx] * 1.24, 0.1)
        for r_idx in range(n_rows):
            axes[r_idx, c_idx].set_ylim(0.0, y_top)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    overall = summary_df[summary_df["Intensity_Level"] == "Overall (All Intensities)"].iloc[0]
    suptitle = (
        "1D Equivalent-Linear Site Response Validation: Surface 5%-Damped Elastic Response Spectra\n"
        f"(H = {payload['profile_height_m']:.0f} m over $V_{{s,\\mathrm{{rock}}}}$ = {payload['vs_rock_mps']:.0f} m/s | "
        f"Overall MAE Reduction: PGA {overall['PGA_MAE_Reduction_pct']:+.1f}%, $S_a(T)$ {overall['Sa_MAE_Reduction_pct']:+.1f}% | "
        f"4-Corner Sensitivity $S_a$ Inclusion: {overall['CQR_Sa_Coverage_pct']:.1f}%)"
    )
    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.992)
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968 if n_rows >= 4 else 0.945),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=10.5,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.952 if n_rows >= 4 else 0.90])

    fig_path = os.path.join(output_dir, "site_response_spectra_comparison.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved site response spectra comparison figure to: {fig_path}")
    return fig_path


def main():
    parser = argparse.ArgumentParser(
        description="Run downstream 1D Equivalent-Linear Site Response validation for Virtual-RC."
    )
    parser.add_argument(
        "--data-path", type=str, default="data/external/italian_clays_cleaned.csv",
        help="Path to cleaned dataset CSV",
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Directory to save site response summary tables and figure",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of GroupKFold splits")
    parser.add_argument("--height-m", type=float, default=30.0, help="Uniform soil deposit thickness [m]")
    parser.add_argument("--vs-rock", type=float, default=760.0, help="Elastic bedrock shear wave velocity [m/s]")
    args = parser.parse_args()

    df = load_clean_data(data_path=args.data_path)
    case_df, summary_df, payload = run_site_response_benchmark(
        df=df,
        profile_height_m=args.height_m,
        vs_rock_mps=args.vs_rock,
        n_splits=args.n_splits,
    )
    export_site_response_results(case_df, summary_df, payload, output_dir=args.output_dir)
    plot_site_response_spectra(case_df, summary_df, payload, output_dir=args.output_dir)

    print("\n" + "=" * 105)
    print("       DOWNSTREAM 1D EQUIVALENT-LINEAR SITE RESPONSE VALIDATION SUMMARY       ")
    print("=" * 105)
    print(summary_df.to_string(index=False))
    print("=" * 105 + "\n")


if __name__ == "__main__":
    main()


