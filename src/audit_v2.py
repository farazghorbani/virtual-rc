"""
Virtual-RC Audit v2 Pipeline: Reproducibility, Sensitivity, Ablations, Diagnostics,
Site-Disjoint Uncertainty Quantification, and Low-Input Engineering Progression.

Strictly uses real experimental data from the Italian Clays Archive.
"""

import os
import sys
import json
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cache"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import logging
import importlib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from src.data_loader import (
    DEFAULT_DATA_PATH,
    DEFAULT_RAW_ARCHIVE_PATH,
    build_reproducibility_metadata,
    load_clean_data,
    load_specimen_site_metadata,
    recompute_gmax_definition,
)
from src.physics_baseline import (
    DarendeliModel,
    SimplifiedBaselineModel,
    IshibashiZhang1993Model,
    Zhang2005Model,
)
from src.surrogate_rc import (
    FeatureEngineer,
    CatBoostSurrogate,
    LightGBMSurrogate,
    ExtraTreesSurrogate,
    CatBoostQuantileSurrogate,
    ConformalPredictor,
    CQRPredictor,
    compute_uq_metrics,
    enforce_monotonicity,
)
from src.evaluate import compute_a20_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ENSEMBLE_WEIGHTS = {
    "catboost": 0.40,
    "extratrees": 0.35,
    "lightgbm": 0.25,
}

BASE_SOIL_STRAIN_FEATURES = [
    "Density_Mg_m3",
    "Void_Ratio",
    "PI_pct",
    "LL_pct",
    "Water_Content_pct",
    "OCR",
    "log_confining",
    "log_gamma",
]

BLACKBOX_RAW_FEATURES = [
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
    "liquidity_index",
]

PHYS_ENGINEERED_FEATURES = FeatureEngineer().feature_names

STRAIN_REGIME_DEFS = [
    ("Low (< 1e-3%)", lambda g: g < 1e-3),
    ("Medium (1e-3% to 1e-2%)", lambda g: (g >= 1e-3) & (g < 1e-2)),
    ("High (>= 1e-2%)", lambda g: g >= 1e-2),
]


def _get_site_series(df: pd.DataFrame, meta_df: pd.DataFrame) -> np.ndarray:
    """Align geological Site strings to each row of df via Specimen_ID."""
    merged = df[["Specimen_ID"]].merge(meta_df[["Specimen_ID", "Site"]], on="Specimen_ID", how="left")
    if merged["Site"].isna().any():
        missing = df.loc[merged["Site"].isna(), "Specimen_ID"].unique().tolist()
        raise ValueError(f"Missing Site metadata for specimens: {missing}")
    return merged["Site"].values


def build_feature_matrix(
    df: pd.DataFrame,
    feature_names: List[str],
    darendeli_model: Optional[DarendeliModel] = None,
    darendeli_ocr_override: Optional[float] = None,
    darendeli_frequency_per_row: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], int]:
    """
    Build an arbitrary subset of engineered/base features cleanly.
    When darendeli_ocr_override is set (e.g., OCR=1.0 for Stage 1 low-input),
    Darendeli priors and normalized strain are computed strictly with that fixed OCR
    to guarantee zero leakage of true OCR.
    """
    df_for_fe = df.copy()
    if darendeli_ocr_override is not None:
        df_for_fe["OCR"] = float(darendeli_ocr_override)

    fe = FeatureEngineer(darendeli_model=darendeli_model)
    X_all, priors = fe.transform(df_for_fe)

    if darendeli_frequency_per_row is not None:
        dar = darendeli_model if darendeli_model is not None else fe.darendeli_model
        d_dar_freq = dar.predict_damping(
            shear_strain_pct=df_for_fe["Shear_Strain_pct"].values,
            PI_pct=df_for_fe["PI_pct"].values,
            confining_pressure_kPa=df_for_fe["Confining_Pressure_kPa"].values,
            OCR=df_for_fe["OCR"].values,
            frequency_hz=darendeli_frequency_per_row,
        )
        priors["D_darendeli"] = d_dar_freq
        d_col_idx = fe.feature_names.index("D_darendeli")
        X_all[:, d_col_idx] = d_dar_freq

    col_indices = [fe.feature_names.index(name) for name in feature_names]
    X_sub = X_all[:, col_indices]
    if "log_gamma" not in feature_names:
        raise ValueError("feature_names must include 'log_gamma' for monotonic constraints.")
    gamma_idx = feature_names.index("log_gamma")
    return X_sub, priors, gamma_idx


def _compute_regression_metrics(
    y_gg: np.ndarray,
    p_gg: np.ndarray,
    y_d: np.ndarray,
    p_d: np.ndarray,
    d_mask: np.ndarray,
    y_g: Optional[np.ndarray] = None,
    p_ga: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute standardized R2, MAE, RMSE, a20 metrics (damping strictly on d_mask)."""
    out = {
        "G_Gmax_R2": round(float(r2_score(y_gg, p_gg)), 4),
        "G_Gmax_MAE": round(float(mean_absolute_error(y_gg, p_gg)), 4),
        "G_Gmax_RMSE": round(float(root_mean_squared_error(y_gg, p_gg)), 4),
        "G_Gmax_a20": round(compute_a20_index(y_gg, p_gg), 4),
        "D_R2": round(float(r2_score(y_d[d_mask], p_d[d_mask])), 4),
        "D_MAE_pct": round(float(mean_absolute_error(y_d[d_mask], p_d[d_mask])), 4),
        "D_RMSE_pct": round(float(root_mean_squared_error(y_d[d_mask], p_d[d_mask])), 4),
        "D_Bias_pct": round(float(np.mean(p_d[d_mask] - y_d[d_mask])), 4),
        "D_a20": round(compute_a20_index(y_d[d_mask], p_d[d_mask]), 4),
    }
    if y_g is not None and p_ga is not None:
        out["G_Anchored_R2"] = round(float(r2_score(y_g, p_ga)), 4)
        out["G_Anchored_MAE_MPa"] = round(float(mean_absolute_error(y_g, p_ga)), 4)
        out["G_Anchored_a20"] = round(compute_a20_index(y_g, p_ga), 4)
    return out


def run_surrogate_cv(
    df: pd.DataFrame,
    groups: np.ndarray,
    splitter,
    feature_names: List[str],
    target_mode: str = "residual",
    d_train_measured_only: bool = False,
    darendeli_model: Optional[DarendeliModel] = None,
    darendeli_ocr_override: Optional[float] = None,
    darendeli_frequency_per_row: Optional[np.ndarray] = None,
    models: Tuple[str, ...] = ("catboost", "lightgbm", "extratrees", "ensemble"),
    targets: Tuple[str, ...] = ("gg", "d"),
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Unified grouped-CV runner supporting arbitrary feature subsets, direct vs Darendeli-residual
    targets, measured-only vs backfill-included damping training, and frequency sweeps.
    """
    if target_mode not in ("residual", "direct"):
        raise ValueError(f"Invalid target_mode '{target_mode}'. Expected 'residual' or 'direct'.")

    X, priors, gamma_idx = build_feature_matrix(
        df,
        feature_names=feature_names,
        darendeli_model=darendeli_model,
        darendeli_ocr_override=darendeli_ocr_override,
        darendeli_frequency_per_row=darendeli_frequency_per_row,
    )

    y_gg = df["G_Gmax"].values
    y_d = df["Damping_Ratio_pct"].values
    gmax = df["Gmax_MPa"].values
    strains = df["Shear_Strain_pct"].values
    spec_ids = df["Specimen_ID"].values
    d_meas_mask = (
        df["D_is_measured"].values.astype(bool)
        if "D_is_measured" in df.columns
        else np.ones(len(df), dtype=bool)
    )

    if target_mode == "residual":
        base_gg = priors["G_Gmax_darendeli"]
        base_d = priors["D_darendeli"]
    else:
        base_gg = np.zeros(len(df), dtype=float)
        base_d = np.zeros(len(df), dtype=float)

    target_gg = y_gg - base_gg
    target_d = y_d - base_d

    need_gg = "gg" in targets
    need_d = "d" in targets
    need_ens = "ensemble" in models
    run_cb = ("catboost" in models) or need_ens
    run_lgb = ("lightgbm" in models) or need_ens
    run_et = ("extratrees" in models) or need_ens

    preds: Dict[str, Dict[str, np.ndarray]] = {}
    for m in models:
        preds[m] = {
            "gg": np.zeros(len(df), dtype=float),
            "d": np.zeros(len(df), dtype=float),
            "g_anchored": np.zeros(len(df), dtype=float),
        }

    n_features = X.shape[1]
    fold_splits = list(splitter.split(df, groups=groups))
    use_parallel = len(fold_splits) >= 10
    cb_threads = 2 if use_parallel else -1
    inner_jobs = 1 if use_parallel else -1

    def _fit_predict_spec_mono(model_gg, model_d, X_tr, y_gg_tr, y_d_tr, d_mask_tr, X_va, va_base_gg, va_base_d, va_strains, va_specs):
        if need_gg:
            model_gg.fit(X_tr, y_gg_tr)
            p_gg = np.clip(va_base_gg + model_gg.predict(X_va), 0.01, 1.0)
        else:
            p_gg = np.zeros(len(X_va), dtype=float)

        if need_d:
            if d_mask_tr is not None:
                model_d.fit(X_tr[d_mask_tr], y_d_tr[d_mask_tr])
            else:
                model_d.fit(X_tr, y_d_tr)
            p_d = np.maximum(va_base_d + model_d.predict(X_va), 0.0)
        else:
            p_d = np.zeros(len(X_va), dtype=float)

        for sp in np.unique(va_specs):
            si = np.where(va_specs == sp)[0]
            if need_gg:
                p_gg[si] = enforce_monotonicity(va_strains[si], p_gg[si], direction="decreasing")
            if need_d:
                p_d[si] = enforce_monotonicity(va_strains[si], p_d[si], direction="increasing")
        return p_gg, p_d

    def _run_single_fold(train_idx: np.ndarray, val_idx: np.ndarray):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_gg_tr, y_d_tr = target_gg[train_idx], target_d[train_idx]
        d_mask_tr = d_meas_mask[train_idx] if d_train_measured_only else None

        va_base_gg = base_gg[val_idx]
        va_base_d = base_d[val_idx]
        va_strains = strains[val_idx]
        va_specs = spec_ids[val_idx]
        va_gmax = gmax[val_idx]

        out = {}
        gg_cb = d_cb = gg_lgb = d_lgb = gg_et = d_et = None

        if run_cb:
            cb = CatBoostSurrogate(
                iterations=350,
                learning_rate=0.06,
                depth=6,
                l2_leaf_reg=3.0,
                gamma_feature_idx=gamma_idx,
                random_seed=42,
            )
            cb.model_gg.set_params(thread_count=cb_threads)
            cb.model_d.set_params(thread_count=cb_threads)
            gg_cb, d_cb = _fit_predict_spec_mono(
                cb.model_gg, cb.model_d, X_tr, y_gg_tr, y_d_tr, d_mask_tr,
                X_va, va_base_gg, va_base_d, va_strains, va_specs
            )
            if "catboost" in models:
                out["catboost"] = (gg_cb, d_cb, gg_cb * va_gmax)

        if run_lgb:
            lgbm = LightGBMSurrogate(
                n_estimators=250,
                learning_rate=0.06,
                max_depth=6,
                gamma_feature_idx=gamma_idx,
                n_features=n_features,
                random_state=42,
            )
            lgbm.model_gg.set_params(n_jobs=1)
            lgbm.model_d.set_params(n_jobs=1)
            gg_lgb, d_lgb = _fit_predict_spec_mono(
                lgbm.model_gg, lgbm.model_d, X_tr, y_gg_tr, y_d_tr, d_mask_tr,
                X_va, va_base_gg, va_base_d, va_strains, va_specs
            )
            if "lightgbm" in models:
                out["lightgbm"] = (gg_lgb, d_lgb, gg_lgb * va_gmax)

        if run_et:
            et = ExtraTreesSurrogate(
                n_estimators=200,
                max_depth=14,
                min_samples_split=4,
                random_state=42,
            )
            et.model_gg.set_params(n_jobs=inner_jobs)
            et.model_d.set_params(n_jobs=inner_jobs)
            gg_et, d_et = _fit_predict_spec_mono(
                et.model_gg, et.model_d, X_tr, y_gg_tr, y_d_tr, d_mask_tr,
                X_va, va_base_gg, va_base_d, va_strains, va_specs
            )
            if "extratrees" in models:
                out["extratrees"] = (gg_et, d_et, gg_et * va_gmax)

        if need_ens:
            gg_ens = (
                ENSEMBLE_WEIGHTS["catboost"] * gg_cb
                + ENSEMBLE_WEIGHTS["extratrees"] * gg_et
                + ENSEMBLE_WEIGHTS["lightgbm"] * gg_lgb
            )
            d_ens = (
                ENSEMBLE_WEIGHTS["catboost"] * d_cb
                + ENSEMBLE_WEIGHTS["extratrees"] * d_et
                + ENSEMBLE_WEIGHTS["lightgbm"] * d_lgb
            )
            for sp in np.unique(va_specs):
                si = np.where(va_specs == sp)[0]
                if need_gg:
                    gg_ens[si] = enforce_monotonicity(va_strains[si], gg_ens[si], direction="decreasing")
                if need_d:
                    d_ens[si] = enforce_monotonicity(va_strains[si], d_ens[si], direction="increasing")
            out["ensemble"] = (gg_ens, d_ens, gg_ens * va_gmax)

        return val_idx, out

    if use_parallel:
        fold_results = Parallel(n_jobs=6)(
            delayed(_run_single_fold)(tr, va) for tr, va in fold_splits
        )
    else:
        fold_results = [_run_single_fold(tr, va) for tr, va in fold_splits]

    for val_idx, out in fold_results:
        for m, (gg_m, d_m, ga_m) in out.items():
            preds[m]["gg"][val_idx] = gg_m
            preds[m]["d"][val_idx] = d_m
            preds[m]["g_anchored"][val_idx] = ga_m

    return preds


# ==============================================================================
# STEP 1: Gmax Definition Sensitivity & Reproducibility Artifacts
# ==============================================================================

def audit_gmax_definitions(
    df: pd.DataFrame,
    raw_archive_path: str = "data/external/Italian_Clays_Archive.xlsx",
    output_dir: str = "results/audit_v2",
) -> Tuple[pd.DataFrame, Dict]:
    """
    Audit current Gmax extraction (max modulus in first 3 strain-sorted points)
    against the manuscript/README strain threshold (gamma <= 1e-4%), the code comment
    threshold (gamma <= 0.002%), and the alternative 'first_valid_reading' definition.
    """
    df_sorted = df.sort_values(["Specimen_ID", "Shear_Strain_pct"]).reset_index(drop=True)

    meta_extra = None
    g0c_map: Dict[str, float] = {}
    if os.path.exists(raw_archive_path):
        meta_df = load_specimen_site_metadata(raw_archive_path)
        meta_extra = meta_df.set_index("Specimen_ID")
        raw_df = pd.read_excel(raw_archive_path, sheet_name="Dataset", header=1).iloc[1:].copy()
        raw_df["No_num"] = pd.to_numeric(raw_df["No"], errors="coerce")
        raw_df = raw_df[raw_df["No_num"].notna()].copy()
        raw_df["Specimen_ID"] = raw_df["No_num"].apply(lambda x: f"SPEC_{int(x):03d}")
        raw_df["G0_c_num"] = pd.to_numeric(raw_df["G0,c"], errors="coerce")
        for sp, val in zip(raw_df["Specimen_ID"], raw_df["G0_c_num"]):
            if pd.notna(val) and sp not in g0c_map:
                g0c_map[sp] = float(val)

    rows = []
    for sp, grp in df_sorted.groupby("Specimen_ID", sort=True):
        strains = grp["Shear_Strain_pct"].values
        mods = grp["Shear_Modulus_MPa"].values
        first_strain = float(strains[0])
        first_mod = float(mods[0])

        k3 = min(3, len(grp))
        arg_idx = int(np.argmax(mods[:k3]))
        gmax_first3 = float(mods[arg_idx])
        strain_at_first3 = float(strains[arg_idx])
        gmax_stored = float(grp["Gmax_MPa"].iloc[0])

        site_name = str(meta_extra.loc[sp, "Site"]) if meta_extra is not None and sp in meta_extra.index else "Unknown"
        test_type = str(meta_extra.loc[sp, "Test_Type"]) if meta_extra is not None and sp in meta_extra.index else "Unknown"

        rows.append({
            "Specimen_ID": sp,
            "Site": site_name,
            "Test_Type": test_type,
            "N_Points": len(grp),
            "Min_Strain_pct": first_strain,
            "Lacks_Gamma_le_1e4": bool(first_strain > 1e-4),
            "Lacks_Gamma_le_1e3": bool(first_strain > 1e-3),
            "Lacks_Gamma_le_002": bool(first_strain > 0.002),
            "G_first_valid_MPa": first_mod,
            "Gmax_first3_MPa": gmax_first3,
            "Gmax_stored_MPa": gmax_stored,
            "Argmax_Idx_First3": arg_idx,
            "Strain_at_Gmax_first3_pct": strain_at_first3,
            "First3_Differs_From_FirstValid": bool(not np.isclose(gmax_first3, first_mod, rtol=1e-12, atol=1e-12)),
            "Ratio_First3_to_FirstValid": gmax_first3 / first_mod,
            "G0_c_Archive_MPa": g0c_map.get(sp, np.nan),
        })

    audit_df = pd.DataFrame(rows)
    df_fv = recompute_gmax_definition(df_sorted, definition="first_valid_reading")
    unclipped_gg_fv = df_sorted["Shear_Modulus_MPa"].values / df_fv["Gmax_MPa"].values

    argmax_counts = audit_df["Argmax_Idx_First3"].value_counts().to_dict()
    summary = {
        "n_specimens": int(len(audit_df)),
        "n_points": int(len(df_sorted)),
        "n_lacks_gamma_le_1e4": int(audit_df["Lacks_Gamma_le_1e4"].sum()),
        "pct_lacks_gamma_le_1e4": round(float(audit_df["Lacks_Gamma_le_1e4"].mean() * 100.0), 2),
        "n_lacks_gamma_le_1e3": int(audit_df["Lacks_Gamma_le_1e3"].sum()),
        "n_lacks_gamma_le_002": int(audit_df["Lacks_Gamma_le_002"].sum()),
        "argmax_idx_0_count": int(argmax_counts.get(0, 0)),
        "argmax_idx_1_count": int(argmax_counts.get(1, 0)),
        "argmax_idx_2_count": int(argmax_counts.get(2, 0)),
        "n_first3_differs_from_first_valid": int(audit_df["First3_Differs_From_FirstValid"].sum()),
        "n_first3_strain_gt_1e4": int((audit_df["Strain_at_Gmax_first3_pct"] > 1e-4).sum()),
        "n_first3_strain_gt_1e3": int((audit_df["Strain_at_Gmax_first3_pct"] > 1e-3).sum()),
        "n_first3_strain_gt_002": int((audit_df["Strain_at_Gmax_first3_pct"] > 0.002).sum()),
        "ratio_first3_to_first_valid_median": round(float(audit_df["Ratio_First3_to_FirstValid"].median()), 6),
        "ratio_first3_to_first_valid_max": round(float(audit_df["Ratio_First3_to_FirstValid"].max()), 6),
        "n_unclipped_gg_gt_1_under_first_valid": int(np.sum(unclipped_gg_fv > 1.0 + 1e-12)),
        "max_unclipped_gg_under_first_valid": round(float(np.max(unclipped_gg_fv)), 6),
        "mean_abs_gg_diff_clipped": round(float(np.mean(np.abs(df_sorted["G_Gmax"].values - df_fv["G_Gmax"].values))), 6),
        "n_raw_G0c_available": int(audit_df["G0_c_Archive_MPa"].notna().sum()),
    }

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "gmax_definition_audit.csv")
    audit_df.to_csv(csv_path, index=False)

    md_path = os.path.join(output_dir, "gmax_definition_audit.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 1.1: $G_{\\max}$ Definition Audit\n\n")
        f.write("## Code vs. Draft Reconciliation & Coverage\n\n")
        f.write("1. **Historical Draft Threshold (`gamma <= 1e-4%`) vs. Actual Dataset Coverage:**\n")
        f.write(f"   - **{summary['n_lacks_gamma_le_1e4']} / {summary['n_specimens']} specimens ({summary['pct_lacks_gamma_le_1e4']:.2f}%)** have their smallest valid strain reading strictly above $10^{{-4}}\\%$ (median minimum strain $= {audit_df['Min_Strain_pct'].median():.2e}\\%$, max minimum strain $= {audit_df['Min_Strain_pct'].max():.2e}\\%$).\n")
        f.write(f"   - All {summary['n_specimens']} specimens have readings at $\\gamma \\le 10^{{-3}}\\%$ (`n_lacks_gamma_le_1e3 = {summary['n_lacks_gamma_le_1e3']}`) and $\\gamma \\le 0.002\\%$ (`n_lacks_gamma_le_002 = {summary['n_lacks_gamma_le_002']}`).\n")
        f.write("2. **Reconciled `first3_max` Extraction Convention (`src/data_loader.py`):**\n")
        f.write("   - Earlier draft comments described a `gamma <= 0.002%` rule; `src/data_loader.py` (`apply_gmax_normalization`) consistently computes the maximum shear modulus among the **first 3 strain-ordered readings** (`first3_max`).\n")
        f.write(f"   - Under `first3_max`, the maximum occurs at index 0 for **{summary['argmax_idx_0_count']}** specimens, index 1 for **{summary['argmax_idx_1_count']}**, and index 2 for **{summary['argmax_idx_2_count']}** (so for **{summary['n_first3_differs_from_first_valid']} / {summary['n_specimens']}** specimens, `first3_max != first_valid_reading`).\n")
        f.write(f"   - In `{summary['n_first3_strain_gt_1e4']}` specimens the `first3_max` peak occurs at $\\gamma > 10^{{-4}}\\%$ (and `{summary['n_first3_strain_gt_1e3']}` at $\\gamma > 10^{{-3}}\\%$, `{summary['n_first3_strain_gt_002']}` at $\\gamma > 0.002\\%$; archive consolidation modulus `G0,c` is present for `{summary['n_raw_G0c_available']}/{summary['n_specimens']}` specimens).\n")
        f.write("3. **Quantitative Perturbation Between `first3_max` and `first_valid_reading`:**\n")
        f.write(f"   - Across all 164 specimens, the ratio $G_{{\\max,\\mathrm{{first3}}}} / G_{{\\max,\\mathrm{{first\\_valid}}}}$ has median **{summary['ratio_first3_to_first_valid_median']:.6f}** and maximum **{summary['ratio_first3_to_first_valid_max']:.6f}** (< 0.88% difference).\n")
        f.write(f"   - Under `first_valid_reading`, `{summary['n_unclipped_gg_gt_1_under_first_valid']}` / {summary['n_points']} points exhibit minor small-strain plateau scatter $G / G_{{\\max,\\mathrm{{first\\_valid}}}} > 1.0$ (max unclipped $= {summary['max_unclipped_gg_under_first_valid']:.6f}$) prior to `np.clip(..., 0.01, 1.0)`. After standard $[0.01, 1.0]$ clipping, mean $|(G/G_{{\\max}})_{{\\mathrm{{first3}}}} - (G/G_{{\\max}})_{{\\mathrm{{first\\_valid}}}}| = {summary['mean_abs_gg_diff_clipped']:.6f}$.\n")

    logger.info(f"Saved Step 1 Gmax audit to: {csv_path} and {md_path}")
    return audit_df, summary


def export_reproducibility_artifacts(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    raw_archive_path: str = DEFAULT_RAW_ARCHIVE_PATH,
    output_dir: str = "results/audit_v2",
    cleaned_data_path: str = DEFAULT_DATA_PATH,
    seeds: Optional[Dict[str, int]] = None,
    run_config: Optional[Dict] = None,
) -> Dict[str, str]:
    """
    Save exact specimen IDs & site IDs for every train/calibration/test split,
    exact library versions & run metadata, specimen summary statistics, and
    model weights/feature counts.
    """
    os.makedirs(output_dir, exist_ok=True)
    sites = _get_site_series(df, meta_df)
    spec_meta = (
        df.groupby("Specimen_ID", as_index=False)
        .agg(N_Points=("Shear_Strain_pct", "count"), N_D_Measured=("D_is_measured", "sum"))
        .merge(meta_df[["Specimen_ID", "Site", "Borehole", "Test_Type"]], on="Specimen_ID", how="left")
    )

    # 1. Exact split logs: GroupKFold (5-fold by Specimen_ID)
    gkf5_spec = GroupKFold(n_splits=5)
    rows_gkf5 = []
    spec_ids = df["Specimen_ID"].values
    for fold, (tr_idx, te_idx) in enumerate(gkf5_spec.split(df, groups=spec_ids), start=1):
        tr_specs = set(spec_ids[tr_idx])
        te_specs = set(spec_ids[te_idx])
        assert len(tr_specs & te_specs) == 0
        for role, sp_set in [("train", tr_specs), ("test", te_specs)]:
            sub = spec_meta[spec_meta["Specimen_ID"].isin(sp_set)].sort_values("Specimen_ID")
            for _, r in sub.iterrows():
                rows_gkf5.append({
                    "Protocol": "GroupKFold_5_SpecimenID",
                    "Fold": fold,
                    "Split_Role": role,
                    "Site": r["Site"],
                    "Specimen_ID": r["Specimen_ID"],
                    "N_Points": int(r["N_Points"]),
                    "N_D_Measured": int(r["N_D_Measured"]),
                })
    gkf5_path = os.path.join(output_dir, "splits_groupkfold_5fold.csv")
    pd.DataFrame(rows_gkf5).to_csv(gkf5_path, index=False)

    # 2. Exact split logs: LOSO (55 sites)
    logo = LeaveOneGroupOut()
    rows_loso = []
    for fold, (tr_idx, te_idx) in enumerate(logo.split(df, groups=sites), start=1):
        tr_sites = set(sites[tr_idx])
        te_sites = set(sites[te_idx])
        assert len(tr_sites & te_sites) == 0
        assert len(te_sites) == 1
        te_site_name = next(iter(te_sites))
        tr_specs = set(spec_ids[tr_idx])
        te_specs = set(spec_ids[te_idx])
        for role, sp_set in [("train", tr_specs), ("test", te_specs)]:
            sub = spec_meta[spec_meta["Specimen_ID"].isin(sp_set)].sort_values("Specimen_ID")
            for _, r in sub.iterrows():
                rows_loso.append({
                    "Protocol": "LOSO_55_Sites",
                    "Fold": fold,
                    "HeldOut_Site": te_site_name,
                    "Split_Role": role,
                    "Site": r["Site"],
                    "Specimen_ID": r["Specimen_ID"],
                    "N_Points": int(r["N_Points"]),
                    "N_D_Measured": int(r["N_D_Measured"]),
                })
    loso_path = os.path.join(output_dir, "splits_loso_55sites.csv")
    pd.DataFrame(rows_loso).to_csv(loso_path, index=False)

    # 3. Exact split logs: Site-Disjoint Train / Calibration / Test UQ Splits
    rows_uq_splits = []
    site_gkf5 = GroupKFold(n_splits=5)
    site_folds = list(site_gkf5.split(df, groups=sites))
    for k in range(5):
        te_idx = site_folds[k][1]
        cal_idx = site_folds[(k + 1) % 5][1]
        tr_idx = np.concatenate([site_folds[(k + j) % 5][1] for j in (2, 3, 4)])
        assert len(set(sites[tr_idx]) & set(sites[cal_idx])) == 0
        assert len(set(sites[cal_idx]) & set(sites[te_idx])) == 0
        assert len(set(sites[tr_idx]) & set(sites[te_idx])) == 0
        for role, idxs in [("train", tr_idx), ("calibration", cal_idx), ("test", te_idx)]:
            sub = spec_meta[spec_meta["Specimen_ID"].isin(set(spec_ids[idxs]))].sort_values("Specimen_ID")
            for _, r in sub.iterrows():
                rows_uq_splits.append({
                    "Protocol": "SiteDisjoint_5Fold_3_1_1",
                    "Fold": k + 1,
                    "Split_Role": role,
                    "Site": r["Site"],
                    "Specimen_ID": r["Specimen_ID"],
                    "N_Points": int(r["N_Points"]),
                    "N_D_Measured": int(r["N_D_Measured"]),
                })

    for fold, (non_te_idx, te_idx) in enumerate(logo.split(df, groups=sites), start=1):
        inner_gkf = GroupKFold(n_splits=5)
        inner_tr_rel, inner_cal_rel = next(inner_gkf.split(df.iloc[non_te_idx], groups=sites[non_te_idx]))
        tr_idx = non_te_idx[inner_tr_rel]
        cal_idx = non_te_idx[inner_cal_rel]
        assert len(set(sites[tr_idx]) & set(sites[cal_idx])) == 0
        assert len(set(sites[cal_idx]) & set(sites[te_idx])) == 0
        assert len(set(sites[tr_idx]) & set(sites[te_idx])) == 0
        for role, idxs in [("train", tr_idx), ("calibration", cal_idx), ("test", te_idx)]:
            sub = spec_meta[spec_meta["Specimen_ID"].isin(set(spec_ids[idxs]))].sort_values("Specimen_ID")
            for _, r in sub.iterrows():
                rows_uq_splits.append({
                    "Protocol": "SiteDisjoint_LOSO55_InnerSplit",
                    "Fold": fold,
                    "Split_Role": role,
                    "Site": r["Site"],
                    "Specimen_ID": r["Specimen_ID"],
                    "N_Points": int(r["N_Points"]),
                    "N_D_Measured": int(r["N_D_Measured"]),
                })
    uq_splits_path = os.path.join(output_dir, "splits_site_disjoint_uq.csv")
    pd.DataFrame(rows_uq_splits).to_csv(uq_splits_path, index=False)

    # 4. Specimen & point summary statistics
    df_fv = recompute_gmax_definition(df, definition="first_valid_reading")
    spec_df = df.groupby("Specimen_ID", as_index=False).first().merge(
        df_fv.groupby("Specimen_ID", as_index=False)["Gmax_MPa"].first().rename(columns={"Gmax_MPa": "Gmax_first_valid_MPa"}),
        on="Specimen_ID",
    )
    n_spec_c = len(spec_df)
    n_pt_c = len(df)
    n_d_meas_c = int(df["D_is_measured"].sum())
    n_d_bfill_c = int((~df["D_is_measured"]).sum())
    spec_cols = [
        ("Density_Mg_m3", f"Specimen (N={n_spec_c})", spec_df["Density_Mg_m3"].values),
        ("Void_Ratio", f"Specimen (N={n_spec_c})", spec_df["Void_Ratio"].values),
        ("PI_pct", f"Specimen (N={n_spec_c})", spec_df["PI_pct"].values),
        ("LL_pct", f"Specimen (N={n_spec_c})", spec_df["LL_pct"].values),
        ("Water_Content_pct", f"Specimen (N={n_spec_c})", spec_df["Water_Content_pct"].values),
        ("OCR", f"Specimen (N={n_spec_c})", spec_df["OCR"].values),
        ("Confining_Pressure_kPa", f"Specimen (N={n_spec_c})", spec_df["Confining_Pressure_kPa"].values),
        ("Gmax_MPa (first3_max)", f"Specimen (N={n_spec_c})", spec_df["Gmax_MPa"].values),
        ("Gmax_MPa (first_valid_reading)", f"Specimen (N={n_spec_c})", spec_df["Gmax_first_valid_MPa"].values),
        ("Points_per_Specimen", f"Specimen (N={n_spec_c})", spec_meta["N_Points"].values.astype(float)),
        ("Shear_Strain_pct", f"Point (N={n_pt_c})", df["Shear_Strain_pct"].values),
        ("Shear_Modulus_MPa", f"Point (N={n_pt_c})", df["Shear_Modulus_MPa"].values),
        ("G_Gmax (first3_max)", f"Point (N={n_pt_c})", df["G_Gmax"].values),
        ("G_Gmax (first_valid_reading)", f"Point (N={n_pt_c})", df_fv["G_Gmax"].values),
        ("Damping_Ratio_pct (measured)", f"Point (N={n_d_meas_c})", df.loc[df["D_is_measured"], "Damping_Ratio_pct"].values),
        ("Damping_Ratio_pct (backfilled)", f"Point (N={n_d_bfill_c})", df.loc[~df["D_is_measured"], "Damping_Ratio_pct"].values),
    ]
    stat_rows = []
    for var_name, level, arr in spec_cols:
        arr = np.asarray(arr, dtype=float)
        if len(arr) == 0:
            stat_rows.append({
                "Variable": var_name,
                "Level": level,
                "Count": 0,
                "Min": np.nan, "P05": np.nan, "P25": np.nan,
                "Median": np.nan, "Mean": np.nan, "Std": np.nan,
                "P75": np.nan, "P95": np.nan, "Max": np.nan,
            })
            continue
        stat_rows.append({
            "Variable": var_name,
            "Level": level,
            "Count": len(arr),
            "Min": round(float(np.min(arr)), 6),
            "P05": round(float(np.percentile(arr, 5)), 6),
            "P25": round(float(np.percentile(arr, 25)), 6),
            "Median": round(float(np.median(arr)), 6),
            "Mean": round(float(np.mean(arr)), 6),
            "Std": round(float(np.std(arr, ddof=1)), 6) if len(arr) > 1 else 0.0,
            "P75": round(float(np.percentile(arr, 75)), 6),
            "P95": round(float(np.percentile(arr, 95)), 6),
            "Max": round(float(np.max(arr)), 6),
        })
    stats_df = pd.DataFrame(stat_rows)
    stats_csv = os.path.join(output_dir, "specimen_summary_stats.csv")
    stats_df.to_csv(stats_csv, index=False)

    uscs_counts = spec_df["Soil_Type"].value_counts().to_dict()
    tt_counts = spec_meta["Test_Type"].value_counts().to_dict()
    stats_md = os.path.join(output_dir, "specimen_summary_stats.md")
    with open(stats_md, "w", encoding="utf-8") as f:
        f.write("# Specimen & Measurement Summary Statistics (Italian Clays Archive)\n\n")
        f.write(f"- **Total Points:** {len(df)} (`D_is_measured == True`: {int(df['D_is_measured'].sum())}, backfilled: {int((~df['D_is_measured']).sum())})\n")
        f.write(f"- **Unique Specimens:** {df['Specimen_ID'].nunique()} (6 raw specimens dropped: 5 missing `PI`, 1 missing `D`)\n")
        f.write(f"- **Unique Geological Sites:** {len(np.unique(sites))} (unique boreholes: {spec_meta['Borehole'].nunique()})\n")
        f.write(f"- **USCS Classification Counts (Specimens):** {uscs_counts}\n")
        f.write(f"- **Test Type Counts (Specimens):** {tt_counts}\n\n")
        f.write("| Variable | Level | Count | Min | P05 | Median | Mean | Std | P95 | Max |\n")
        f.write("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in stats_df.iterrows():
            f.write(
                f"| {r['Variable']} | {r['Level']} | {r['Count']} | {r['Min']:.4g} | {r['P05']:.4g} | "
                f"{r['Median']:.4g} | {r['Mean']:.4g} | {r['Std']:.4g} | {r['P95']:.4g} | {r['Max']:.4g} |\n"
            )

    # 5. Model weights and features summary
    fe = FeatureEngineer()
    model_rows = [
        {"Component": "FeatureEngineer", "Parameter": "Total_Features", "Value": str(len(fe.feature_names))},
        {"Component": "FeatureEngineer", "Parameter": "Feature_List", "Value": ", ".join(fe.feature_names)},
        {"Component": "Base_Features", "Parameter": "Total_Features", "Value": str(len(BASE_SOIL_STRAIN_FEATURES))},
        {"Component": "Base_Features", "Parameter": "Feature_List", "Value": ", ".join(BASE_SOIL_STRAIN_FEATURES)},
        {"Component": "BlackBoxCatBoostSurrogate", "Parameter": "Total_Features", "Value": str(len(BLACKBOX_RAW_FEATURES))},
        {"Component": "PhysicsEnsembleSurrogate", "Parameter": "Weight_CatBoost", "Value": str(ENSEMBLE_WEIGHTS["catboost"])},
        {"Component": "PhysicsEnsembleSurrogate", "Parameter": "Weight_ExtraTrees", "Value": str(ENSEMBLE_WEIGHTS["extratrees"])},
        {"Component": "PhysicsEnsembleSurrogate", "Parameter": "Weight_LightGBM", "Value": str(ENSEMBLE_WEIGHTS["lightgbm"])},
        {"Component": "CatBoostSurrogate", "Parameter": "Hyperparameters", "Value": "iterations=350, lr=0.06, depth=6, l2_leaf_reg=3.0, seed=42, monotone_constraints={log_gamma: -1/+1}"},
        {"Component": "LightGBMSurrogate", "Parameter": "Hyperparameters", "Value": "n_estimators=250, lr=0.06, max_depth=6, num_leaves=31, min_child_samples=15, reg_lambda=1.0, seed=42"},
        {"Component": "ExtraTreesSurrogate", "Parameter": "Hyperparameters", "Value": "n_estimators=200, max_depth=14, min_samples_split=4, seed=42"},
        {"Component": "CatBoostQuantileSurrogate", "Parameter": "Hyperparameters", "Value": "alpha=(0.025, 0.975), iterations=350, lr=0.05, depth=4, l2_leaf_reg=5.0, seed=42"},
        {"Component": "DarendeliModel", "Parameter": "Defaults", "Value": "pa=100.0 kPa, frequency_hz=1.0 Hz, cycles_N=10.0, a=0.9190"},
    ]
    model_cfg_csv = os.path.join(output_dir, "model_weights_and_features.csv")
    pd.DataFrame(model_rows).to_csv(model_cfg_csv, index=False)

    # 6. Run metadata JSON + Markdown with dataset SHA-256 hashes, seeds, config, versions & git info
    dataset_summary = {
        "n_points": int(len(df)),
        "n_d_measured": int(df["D_is_measured"].sum()),
        "n_d_backfilled": int((~df["D_is_measured"]).sum()),
        "n_specimens": int(df["Specimen_ID"].nunique()),
        "n_sites": int(len(np.unique(sites))),
        "uscs_specimen_counts": {str(k): int(v) for k, v in uscs_counts.items()},
        "test_type_specimen_counts": {str(k): int(v) for k, v in tt_counts.items()},
    }
    feature_counts = {
        "full_engineered_features": len(fe.feature_names),
        "base_soil_strain_features": len(BASE_SOIL_STRAIN_FEATURES),
        "blackbox_raw_features": len(BLACKBOX_RAW_FEATURES),
    }
    feature_names_map = {
        "full_engineered_features": fe.feature_names,
        "base_soil_strain_features": BASE_SOIL_STRAIN_FEATURES,
        "blackbox_raw_features": BLACKBOX_RAW_FEATURES,
    }
    metadata = build_reproducibility_metadata(
        df=df,
        cleaned_data_path=cleaned_data_path,
        raw_archive_path=raw_archive_path,
        seeds=seeds,
        run_config=run_config,
        extra={
            "dataset_summary": dataset_summary,
            "feature_counts": feature_counts,
            "feature_names": feature_names_map,
            "ensemble_weights": ENSEMBLE_WEIGHTS,
        },
    )
    lib_versions = metadata["library_versions"]
    hashes = metadata["dataset_hashes"]

    meta_json = os.path.join(output_dir, "run_metadata.json")
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    meta_md = os.path.join(output_dir, "run_metadata.md")
    with open(meta_md, "w", encoding="utf-8") as f:
        f.write("# Reproducibility Metadata & Software Environment\n\n")
        f.write(f"- **Timestamp (UTC):** `{metadata['timestamp_utc']}`\n")
        f.write(f"- **Git Commit:** `{metadata['git_commit']}` (working_tree_dirty: `{metadata['git_dirty']}`, code_dirty: `{metadata['code_git_dirty']}`)\n")
        f.write(f"- **Python:** `{sys.version.split()[0]}` on `{platform.platform()}`\n")
        f.write(f"- **Dataset:** {len(df)} points, {df['Specimen_ID'].nunique()} specimens, {len(np.unique(sites))} sites (`D_is_measured`: {int(df['D_is_measured'].sum())}, backfilled: {int((~df['D_is_measured']).sum())})\n")
        f.write(f"- **Dataset SHA-256 Hashes:** raw_archive=`{hashes['raw_archive_sha256']}`, cleaned_csv=`{hashes['cleaned_csv_sha256']}`, dataframe=`{hashes['dataframe_sha256']}`\n")
        f.write(f"- **Seeds & Config:** `{metadata['seeds']}` | `{metadata['run_config']}`\n")
        f.write(f"- **Feature Counts:** Full Virtual-RC = **{len(fe.feature_names)}**, Base Soil+Strain = **{len(BASE_SOIL_STRAIN_FEATURES)}**, Black-Box Raw = **{len(BLACKBOX_RAW_FEATURES)}**\n")
        f.write(f"- **Ensemble Weights:** CatBoost `{ENSEMBLE_WEIGHTS['catboost']}`, ExtraTrees `{ENSEMBLE_WEIGHTS['extratrees']}`, LightGBM `{ENSEMBLE_WEIGHTS['lightgbm']}`\n\n")
        f.write("## Library Versions\n\n")
        f.write("| Package | Version |\n| --- | --- |\n")
        for pkg, ver in lib_versions.items():
            f.write(f"| `{pkg}` | `{ver}` |\n")

    logger.info(f"Exported reproducibility artifacts to: {output_dir}/")
    return {
        "splits_groupkfold_5fold": gkf5_path,
        "splits_loso_55sites": loso_path,
        "splits_site_disjoint_uq": uq_splits_path,
        "specimen_summary_stats_csv": stats_csv,
        "specimen_summary_stats_md": stats_md,
        "model_weights_and_features": model_cfg_csv,
        "run_metadata_json": meta_json,
        "run_metadata_md": meta_md,
    }


def run_gmax_sensitivity_benchmark(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    output_dir: str = "results/audit_v2",
) -> pd.DataFrame:
    """
    Evaluate Virtual-RC vs analytical baselines and direct ML models across both
    Gmax definitions ('first3_max' vs 'first_valid_reading') on both
    5-Fold GroupKFold (Specimen_ID) and 55-Site LOSO.
    """
    os.makedirs(output_dir, exist_ok=True)
    records = []

    for gmax_def in ("first3_max", "first_valid_reading"):
        df_def = recompute_gmax_definition(df, definition=gmax_def)
        sites = _get_site_series(df_def, meta_df)
        spec_ids = df_def["Specimen_ID"].values
        strains = df_def["Shear_Strain_pct"].values
        pi_vals = df_def["PI_pct"].values
        s0_vals = df_def["Confining_Pressure_kPa"].values
        ocr_vals = df_def["OCR"].values
        gmax_vals = df_def["Gmax_MPa"].values
        y_gg = df_def["G_Gmax"].values
        y_d = df_def["Damping_Ratio_pct"].values
        y_g = df_def["Shear_Modulus_MPa"].values
        d_mask = df_def["D_is_measured"].values.astype(bool)

        # Analytical baselines (split-invariant)
        dar = DarendeliModel()
        simp = SimplifiedBaselineModel()
        iz = IshibashiZhang1993Model()
        zq = Zhang2005Model(age="quaternary")
        zt = Zhang2005Model(age="tertiary")

        baselines = {
            "Simplified Baseline": (
                simp.predict_modulus_reduction(strains, pi_vals, s0_vals, OCR=ocr_vals),
                simp.predict_damping(strains, pi_vals, s0_vals, OCR=ocr_vals),
            ),
            "Ishibashi & Zhang (1993)": (
                iz.predict_modulus_reduction(strains, pi_vals, s0_vals),
                iz.predict_damping(strains, pi_vals, s0_vals),
            ),
            "Zhang et al. (2005) - Quaternary": (
                zq.predict_modulus_reduction(strains, pi_vals, s0_vals),
                zq.predict_damping(strains, pi_vals, s0_vals),
            ),
            "Zhang et al. (2005) - Tertiary": (
                zt.predict_modulus_reduction(strains, pi_vals, s0_vals),
                zt.predict_damping(strains, pi_vals, s0_vals),
            ),
            "Exact Darendeli (2001)": (
                dar.predict_modulus_reduction(strains, pi_vals, s0_vals, OCR=ocr_vals),
                dar.predict_damping(strains, pi_vals, s0_vals, OCR=ocr_vals),
            ),
        }

        for cv_label, grp_arr, splitter in [
            ("GroupKFold (5 Folds, Specimen_ID)", spec_ids, GroupKFold(n_splits=5)),
            ("LOSO (55 Sites)", sites, LeaveOneGroupOut()),
        ]:
            for b_name, (b_gg, b_d) in baselines.items():
                m = _compute_regression_metrics(y_gg, b_gg, y_d, b_d, d_mask, y_g=y_g, p_ga=b_gg * gmax_vals)
                records.append({"Gmax_Definition": gmax_def, "CV_Protocol": cv_label, "Model": b_name, **m})

            # Direct models
            bb_preds = run_surrogate_cv(
                df_def, groups=grp_arr, splitter=splitter,
                feature_names=BLACKBOX_RAW_FEATURES, target_mode="direct",
                models=("catboost",),
            )
            m_bb = _compute_regression_metrics(
                y_gg, bb_preds["catboost"]["gg"], y_d, bb_preds["catboost"]["d"], d_mask,
                y_g=y_g, p_ga=bb_preds["catboost"]["g_anchored"],
            )
            records.append({"Gmax_Definition": gmax_def, "CV_Protocol": cv_label, "Model": "Direct Black-Box CatBoost (11 Raw)", **m_bb})

            dir_phys = run_surrogate_cv(
                df_def, groups=grp_arr, splitter=splitter,
                feature_names=PHYS_ENGINEERED_FEATURES, target_mode="direct",
                models=("catboost", "ensemble"),
            )
            for mk, mlabel in [("catboost", "Direct + Phys CatBoost (17 Feat)"), ("ensemble", "Direct + Phys Ensemble (17 Feat)")]:
                m_dp = _compute_regression_metrics(
                    y_gg, dir_phys[mk]["gg"], y_d, dir_phys[mk]["d"], d_mask,
                    y_g=y_g, p_ga=dir_phys[mk]["g_anchored"],
                )
                records.append({"Gmax_Definition": gmax_def, "CV_Protocol": cv_label, "Model": mlabel, **m_dp})

            # Virtual-RC residual models
            vrc_preds = run_surrogate_cv(
                df_def, groups=grp_arr, splitter=splitter,
                feature_names=PHYS_ENGINEERED_FEATURES, target_mode="residual",
                models=("catboost", "lightgbm", "extratrees", "ensemble"),
            )
            for mk, mlabel in [
                ("catboost", "Virtual-RC CatBoost (Residual + Phys)"),
                ("lightgbm", "Virtual-RC LightGBM (Residual + Phys)"),
                ("extratrees", "Virtual-RC ExtraTrees (Residual + Phys)"),
                ("ensemble", "Virtual-RC Physics Ensemble (Residual + Phys)"),
            ]:
                m_v = _compute_regression_metrics(
                    y_gg, vrc_preds[mk]["gg"], y_d, vrc_preds[mk]["d"], d_mask,
                    y_g=y_g, p_ga=vrc_preds[mk]["g_anchored"],
                )
                records.append({"Gmax_Definition": gmax_def, "CV_Protocol": cv_label, "Model": mlabel, **m_v})

    sens_df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "gmax_sensitivity_comparison.csv")
    sens_df.to_csv(csv_path, index=False)

    md_path = os.path.join(output_dir, "gmax_sensitivity_comparison.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 1.2: $G_{\\max}$ Definition Sensitivity (`first3_max` vs. `first_valid_reading`)\n\n")
        for cv_label in ["GroupKFold (5 Folds, Specimen_ID)", "LOSO (55 Sites)"]:
            f.write(f"## {cv_label}\n\n")
            f.write("| $G_{\\max}$ Definition | Model | $G/G_{\\max}$ $R^2$ | $G/G_{\\max}$ MAE | $G/G_{\\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | $G_{\\mathrm{anc}}$ $R^2$ | $G_{\\mathrm{anc}}$ MAE [MPa] |\n")
            f.write("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
            sub = sens_df[sens_df["CV_Protocol"] == cv_label]
            for _, r in sub.iterrows():
                f.write(
                    f"| `{r['Gmax_Definition']}` | {r['Model']} | {r['G_Gmax_R2']:.4f} | {r['G_Gmax_MAE']:.4f} | {r['G_Gmax_a20']:.4f} | "
                    f"{r['D_R2']:.4f} | {r['D_MAE_pct']:.4f} | {r['D_a20']:.4f} | "
                    f"{r['G_Anchored_R2']:.4f} | {r['G_Anchored_MAE_MPa']:.4f} |\n"
                )
            f.write("\n")

    # Diagnostic Plot
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    key_models = [
        ("Exact Darendeli (2001)", "Exact Darendeli"),
        ("Direct Black-Box CatBoost (11 Raw)", "Direct Black-Box CB"),
        ("Direct + Phys Ensemble (17 Feat)", "Direct + Phys Ens."),
        ("Virtual-RC CatBoost (Residual + Phys)", "Virtual-RC CB"),
        ("Virtual-RC Physics Ensemble (Residual + Phys)", "Virtual-RC Ensemble"),
    ]
    loso_sub = sens_df[sens_df["CV_Protocol"] == "LOSO (55 Sites)"]
    x = np.arange(len(key_models))
    width = 0.36
    for ax, metric_col, ylabel, title in [
        (axes[0], "G_Gmax_MAE", "$G/G_{\\max}$ MAE [-]", "(a) $G/G_{\\max}$ MAE (55-Site LOSO)"),
        (axes[1], "D_MAE_pct", "Material Damping $D$ MAE [%]", "(b) Measured $D$ MAE (55-Site LOSO)"),
    ]:
        v_f3 = [float(loso_sub[(loso_sub["Gmax_Definition"] == "first3_max") & (loso_sub["Model"] == m)][metric_col].iloc[0]) for m, _ in key_models]
        v_fv = [float(loso_sub[(loso_sub["Gmax_Definition"] == "first_valid_reading") & (loso_sub["Model"] == m)][metric_col].iloc[0]) for m, _ in key_models]
        ax.bar(x - width / 2, v_f3, width, label="first3_max (Current)", color="#2b5c8f")
        ax.bar(x + width / 2, v_fv, width, label="first_valid_reading", color="#e68a00")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in key_models], rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.suptitle("$G_{\\max}$ Definition Sensitivity Under 55-Site LOSO Generalization", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "gmax_sensitivity_comparison.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Saved Gmax sensitivity comparison to: {csv_path}, {md_path}, {fig_path}")
    return sens_df


# ==============================================================================
# STEP 2: Four-Way Ablation on the Exact 55 Site Splits
# ==============================================================================

FOUR_WAY_CONFIGS = [
    {
        "key": "direct_base",
        "label": "(A) Direct + Base Features (8)",
        "target_mode": "direct",
        "feature_names": BASE_SOIL_STRAIN_FEATURES,
    },
    {
        "key": "direct_phys",
        "label": "(B) Direct + Physical Features (17)",
        "target_mode": "direct",
        "feature_names": PHYS_ENGINEERED_FEATURES,
    },
    {
        "key": "res_base",
        "label": "(C) Darendeli Residual + Base Features (8)",
        "target_mode": "residual",
        "feature_names": BASE_SOIL_STRAIN_FEATURES,
    },
    {
        "key": "res_phys",
        "label": "(D) Darendeli Residual + Physical Features (17)",
        "target_mode": "residual",
        "feature_names": PHYS_ENGINEERED_FEATURES,
    },
]


def compute_pairwise_site_win_rates(site_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pairwise 55-site win rates (fraction of sites where Arm A achieves strictly
    lower MAE than Arm B, plus ties) for each model family.
    """
    comparisons = [
        ("res_phys", "direct_base", "Full Virtual-RC (D) vs Direct Base (A)"),
        ("res_phys", "direct_phys", "Residual Learning w/ Phys (D vs B)"),
        ("res_phys", "res_base", "Adding Phys Features w/ Residual (D vs C)"),
        ("direct_phys", "direct_base", "Adding Phys Features w/ Direct (B vs A)"),
        ("res_base", "direct_base", "Residual Learning w/ Base (C vs A)"),
        ("res_base", "direct_phys", "Residual Base (C) vs Direct Phys (B)"),
        ("res_phys", "darendeli", "Full Virtual-RC (D) vs Exact Darendeli"),
        ("direct_phys", "darendeli", "Direct Phys (B) vs Exact Darendeli"),
        ("res_base", "darendeli", "Residual Base (C) vs Exact Darendeli"),
        ("direct_base", "darendeli", "Direct Base (A) vs Exact Darendeli"),
    ]

    rows = []
    for model_name in site_df["Model"].unique():
        if model_name == "Exact Darendeli (2001)":
            continue
        sub_m = site_df[site_df["Model"] == model_name]
        dar_sub = site_df[site_df["Arm_Key"] == "darendeli"]

        for arm_a, arm_b, desc in comparisons:
            df_a = sub_m[sub_m["Arm_Key"] == arm_a]
            if arm_b == "darendeli":
                df_b = dar_sub
            else:
                df_b = sub_m[sub_m["Arm_Key"] == arm_b]
            if len(df_a) == 0 or len(df_b) == 0:
                continue

            merged = df_a.merge(df_b, on="Site", suffixes=("_A", "_B"))
            n_sites = len(merged)
            gg_wins = int(np.sum(merged["G_Gmax_MAE_A"].values < merged["G_Gmax_MAE_B"].values - 1e-12))
            gg_ties = int(np.sum(np.isclose(merged["G_Gmax_MAE_A"].values, merged["G_Gmax_MAE_B"].values, atol=1e-12)))
            d_wins = int(np.sum(merged["D_MAE_pct_A"].values < merged["D_MAE_pct_B"].values - 1e-12))
            d_ties = int(np.sum(np.isclose(merged["D_MAE_pct_A"].values, merged["D_MAE_pct_B"].values, atol=1e-12)))

            rows.append({
                "Model": model_name,
                "Comparison": desc,
                "Arm_A": arm_a,
                "Arm_B": arm_b,
                "N_Sites": n_sites,
                "G_Gmax_Wins_A": gg_wins,
                "G_Gmax_Ties": gg_ties,
                "G_Gmax_WinRate_A_pct": round(100.0 * gg_wins / n_sites, 2),
                "D_Wins_A": d_wins,
                "D_Ties": d_ties,
                "D_WinRate_A_pct": round(100.0 * d_wins / n_sites, 2),
            })

    return pd.DataFrame(rows)


def run_four_way_ablation_loso55(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    output_dir: str = "results/audit_v2",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Evaluate the 4-way factorial ablation (direct_base, direct_phys, res_base, res_phys)
    across the exact same 55 Leave-One-Site-Out (LOSO) splits for CatBoost and
    Physics-Constrained Ensemble.
    """
    os.makedirs(output_dir, exist_ok=True)
    sites = _get_site_series(df, meta_df)
    logo = LeaveOneGroupOut()

    y_gg = df["G_Gmax"].values
    y_d = df["Damping_Ratio_pct"].values
    y_g = df["Shear_Modulus_MPa"].values
    gmax_vals = df["Gmax_MPa"].values
    strains = df["Shear_Strain_pct"].values
    pi_vals = df["PI_pct"].values
    s0_vals = df["Confining_Pressure_kPa"].values
    ocr_vals = df["OCR"].values
    d_mask = df["D_is_measured"].values.astype(bool)

    dar = DarendeliModel()
    gg_dar = dar.predict_modulus_reduction(strains, pi_vals, s0_vals, OCR=ocr_vals)
    d_dar = dar.predict_damping(strains, pi_vals, s0_vals, OCR=ocr_vals)

    summary_rows = []
    site_rows = []

    def _collect_site_metrics(arm_key: str, arm_label: str, model_label: str, p_gg: np.ndarray, p_d: np.ndarray):
        for site_name in np.unique(sites):
            sm = sites == site_name
            sdm = sm & d_mask
            site_rows.append({
                "Site": site_name,
                "Arm_Key": arm_key,
                "Arm_Label": arm_label,
                "Model": model_label,
                "N_Points": int(np.sum(sm)),
                "N_D_Measured": int(np.sum(sdm)),
                "G_Gmax_MAE": float(mean_absolute_error(y_gg[sm], p_gg[sm])),
                "G_Gmax_a20": compute_a20_index(y_gg[sm], p_gg[sm]),
                "D_MAE_pct": float(mean_absolute_error(y_d[sdm], p_d[sdm])),
                "D_Bias_pct": float(np.mean(p_d[sdm] - y_d[sdm])),
                "D_a20": compute_a20_index(y_d[sdm], p_d[sdm]),
            })

    # Darendeli reference
    m_dar = _compute_regression_metrics(y_gg, gg_dar, y_d, d_dar, d_mask, y_g=y_g, p_ga=gg_dar * gmax_vals)
    _collect_site_metrics("darendeli", "Exact Darendeli (2001)", "Exact Darendeli (2001)", gg_dar, d_dar)
    dar_site_df = pd.DataFrame([r for r in site_rows if r["Arm_Key"] == "darendeli"])
    summary_rows.append({
        "Arm_Key": "darendeli",
        "Arm_Label": "Exact Darendeli (2001)",
        "Target_Mode": "analytical",
        "Feature_Set": "darendeli_4param",
        "N_Features": 4,
        "Model": "Exact Darendeli (2001)",
        **m_dar,
        "Site_Mean_G_Gmax_MAE": round(float(dar_site_df["G_Gmax_MAE"].mean()), 4),
        "Site_Median_G_Gmax_MAE": round(float(dar_site_df["G_Gmax_MAE"].median()), 4),
        "Site_Mean_D_MAE_pct": round(float(dar_site_df["D_MAE_pct"].mean()), 4),
        "Site_Median_D_MAE_pct": round(float(dar_site_df["D_MAE_pct"].median()), 4),
    })

    for cfg in FOUR_WAY_CONFIGS:
        logger.info(f"[Step 2] Running 55-Site LOSO for {cfg['label']}...")
        preds = run_surrogate_cv(
            df,
            groups=sites,
            splitter=logo,
            feature_names=cfg["feature_names"],
            target_mode=cfg["target_mode"],
            models=("catboost", "ensemble"),
        )
        for mk, mlabel in [("catboost", "CatBoost (Monotonic)"), ("ensemble", "Physics-Constrained Ensemble")]:
            p_gg = preds[mk]["gg"]
            p_d = preds[mk]["d"]
            p_ga = preds[mk]["g_anchored"]
            m = _compute_regression_metrics(y_gg, p_gg, y_d, p_d, d_mask, y_g=y_g, p_ga=p_ga)
            _collect_site_metrics(cfg["key"], cfg["label"], mlabel, p_gg, p_d)
            sub_s = [r for r in site_rows if r["Arm_Key"] == cfg["key"] and r["Model"] == mlabel]
            sub_s_df = pd.DataFrame(sub_s)
            summary_rows.append({
                "Arm_Key": cfg["key"],
                "Arm_Label": cfg["label"],
                "Target_Mode": cfg["target_mode"],
                "Feature_Set": "base_8" if len(cfg["feature_names"]) == 8 else "phys_17",
                "N_Features": len(cfg["feature_names"]),
                "Model": mlabel,
                **m,
                "Site_Mean_G_Gmax_MAE": round(float(sub_s_df["G_Gmax_MAE"].mean()), 4),
                "Site_Median_G_Gmax_MAE": round(float(sub_s_df["G_Gmax_MAE"].median()), 4),
                "Site_Mean_D_MAE_pct": round(float(sub_s_df["D_MAE_pct"].mean()), 4),
                "Site_Median_D_MAE_pct": round(float(sub_s_df["D_MAE_pct"].median()), 4),
            })

    summary_df = pd.DataFrame(summary_rows)
    site_df = pd.DataFrame(site_rows)
    winrate_df = compute_pairwise_site_win_rates(site_df)

    # 4-way best-arm tally across the 55 sites
    best_tally_rows = []
    for mlabel in ["CatBoost (Monotonic)", "Physics-Constrained Ensemble"]:
        sub = site_df[(site_df["Model"] == mlabel) & (site_df["Arm_Key"].isin(["direct_base", "direct_phys", "res_base", "res_phys"]))]
        piv_gg = sub.pivot(index="Site", columns="Arm_Key", values="G_Gmax_MAE")
        piv_d = sub.pivot(index="Site", columns="Arm_Key", values="D_MAE_pct")
        best_gg = piv_gg.idxmin(axis=1).value_counts().to_dict()
        best_d = piv_d.idxmin(axis=1).value_counts().to_dict()
        for ak in ["direct_base", "direct_phys", "res_base", "res_phys"]:
            best_tally_rows.append({
                "Model": mlabel,
                "Arm_Key": ak,
                "Best_of_4_GG_Sites": int(best_gg.get(ak, 0)),
                "Best_of_4_GG_pct": round(100.0 * best_gg.get(ak, 0) / len(piv_gg), 2),
                "Best_of_4_D_Sites": int(best_d.get(ak, 0)),
                "Best_of_4_D_pct": round(100.0 * best_d.get(ak, 0) / len(piv_d), 2),
            })
    best_tally_df = pd.DataFrame(best_tally_rows)

    sum_csv = os.path.join(output_dir, "ablation_4way_loso55.csv")
    site_csv = os.path.join(output_dir, "ablation_4way_site_metrics.csv")
    wr_csv = os.path.join(output_dir, "ablation_4way_winrates.csv")
    summary_df.to_csv(sum_csv, index=False)
    site_df.to_csv(site_csv, index=False)
    winrate_df.to_csv(wr_csv, index=False)

    md_path = os.path.join(output_dir, "ablation_4way_loso55.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 2: Four-Way Factorial Ablation on Exact 55-Site LOSO Splits\n\n")
        f.write("Evaluates the isolated contributions of (1) adding physical/engineered features (`base_8` $\\to$ `phys_17`) vs. (2) learning Darendeli (2001) residuals (`direct` $\\to$ `residual`) across all 55 held-out geological sites (`D` metrics evaluated strictly on `D_is_measured == True`, $N=2,673$).\n\n")
        f.write("## 1. Pooled & Site-Aggregated 55-Site LOSO Metrics\n\n")
        f.write("| Arm | Model | $G/G_{\\max}$ $R^2$ | $G/G_{\\max}$ MAE | $G/G_{\\max}$ $a_{20}$ | $D$ $R^2$ | $D$ MAE [%] | $D$ $a_{20}$ | Site Mean $G/G_{\\max}$ MAE | Site Mean $D$ MAE [%] |\n")
        f.write("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in summary_df.iterrows():
            f.write(
                f"| {r['Arm_Label']} | {r['Model']} | {r['G_Gmax_R2']:.4f} | {r['G_Gmax_MAE']:.4f} | {r['G_Gmax_a20']:.4f} | "
                f"{r['D_R2']:.4f} | {r['D_MAE_pct']:.4f} | {r['D_a20']:.4f} | "
                f"{r['Site_Mean_G_Gmax_MAE']:.4f} | {r['Site_Mean_D_MAE_pct']:.4f} |\n"
            )
        f.write("\n## 2. Pairwise Site Win-Rates Across All 55 Sites\n\n")
        f.write("| Model | Comparison | $G/G_{\\max}$ Wins (Win %) | $D$ Wins (Win %) |\n")
        f.write("| --- | --- | :---: | :---: |\n")
        for _, r in winrate_df.iterrows():
            f.write(
                f"| {r['Model']} | {r['Comparison']} | "
                f"{int(r['G_Gmax_Wins_A'])}/{int(r['N_Sites'])} ({r['G_Gmax_WinRate_A_pct']:.1f}%) | "
                f"{int(r['D_Wins_A'])}/{int(r['N_Sites'])} ({r['D_WinRate_A_pct']:.1f}%) |\n"
            )
        f.write("\n## 3. 4-Way Best-Arm Tally Across 55 Held-Out Sites\n\n")
        f.write("| Model | Arm | Lowest $G/G_{\\max}$ MAE Sites | Lowest $D$ MAE Sites |\n")
        f.write("| --- | --- | :---: | :---: |\n")
        for _, r in best_tally_df.iterrows():
            f.write(
                f"| {r['Model']} | `{r['Arm_Key']}` | "
                f"{int(r['Best_of_4_GG_Sites'])}/55 ({r['Best_of_4_GG_pct']:.1f}%) | "
                f"{int(r['Best_of_4_D_Sites'])}/55 ({r['Best_of_4_D_pct']:.1f}%) |\n"
            )

    fig_path = _plot_four_way_ablation(summary_df, winrate_df, output_dir=output_dir)
    logger.info(f"Saved Step 2 4-way ablation artifacts to: {output_dir}/ (plot: {fig_path})")
    return summary_df, site_df, winrate_df


def _plot_four_way_ablation(
    summary_df: pd.DataFrame,
    winrate_df: pd.DataFrame,
    output_dir: str = "results/audit_v2",
) -> str:
    """Render 3-panel 4-way ablation figure cleanly from summary and win-rate DataFrames."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    arm_keys = ["direct_base", "direct_phys", "res_base", "res_phys"]
    arm_short = ["(A)\ndirect_base", "(B)\ndirect_phys", "(C)\nres_base", "(D)\nres_phys"]
    x = np.arange(len(arm_keys))
    w = 0.35

    cb_sub = summary_df[summary_df["Model"] == "CatBoost (Monotonic)"]
    en_sub = summary_df[summary_df["Model"] == "Physics-Constrained Ensemble"]
    dar_row = summary_df[summary_df["Model"] == "Exact Darendeli (2001)"].iloc[0]

    axes[0].bar(x - w / 2, [float(cb_sub[cb_sub["Arm_Key"] == k]["G_Gmax_MAE"].iloc[0]) for k in arm_keys], w, label="CatBoost", color="#386cb0")
    axes[0].bar(x + w / 2, [float(en_sub[en_sub["Arm_Key"] == k]["G_Gmax_MAE"].iloc[0]) for k in arm_keys], w, label="Physics Ensemble", color="#1b9e77")
    axes[0].axhline(float(dar_row["G_Gmax_MAE"]), color="black", linestyle="--", linewidth=1.3, label=f"Exact Darendeli ({dar_row['G_Gmax_MAE']:.4f})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(arm_short, fontsize=9)
    axes[0].set_ylim(0, 0.053)
    axes[0].set_ylabel("$G/G_{\\max}$ MAE [-]")
    axes[0].set_title("(a) $G/G_{\\max}$ Error (55-Site LOSO)", fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right")

    axes[1].bar(x - w / 2, [float(cb_sub[cb_sub["Arm_Key"] == k]["D_MAE_pct"].iloc[0]) for k in arm_keys], w, label="CatBoost", color="#386cb0")
    axes[1].bar(x + w / 2, [float(en_sub[en_sub["Arm_Key"] == k]["D_MAE_pct"].iloc[0]) for k in arm_keys], w, label="Physics Ensemble", color="#1b9e77")
    axes[1].axhline(float(dar_row["D_MAE_pct"]), color="black", linestyle="--", linewidth=1.3, label=f"Exact Darendeli ({dar_row['D_MAE_pct']:.4f}%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(arm_short, fontsize=9)
    axes[1].set_ylim(0, 1.78)
    axes[1].set_ylabel("Measured $D$ MAE [%]")
    axes[1].set_title("(b) Damping Error (55-Site LOSO)", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper right")

    ens_wr = winrate_df[(winrate_df["Model"] == "Physics-Constrained Ensemble") & (winrate_df["Arm_A"] == "res_phys") & (winrate_df["Arm_B"].isin(["direct_base", "direct_phys", "res_base", "darendeli"]))]
    wr_labels = ["vs (A)\ndirect_base", "vs (B)\ndirect_phys", "vs (C)\nres_base", "vs Exact\nDarendeli"]
    wr_order = ["direct_base", "direct_phys", "res_base", "darendeli"]
    gg_wrs = [float(ens_wr[ens_wr["Arm_B"] == b]["G_Gmax_WinRate_A_pct"].iloc[0]) for b in wr_order]
    d_wrs = [float(ens_wr[ens_wr["Arm_B"] == b]["D_WinRate_A_pct"].iloc[0]) for b in wr_order]
    axes[2].bar(x - w / 2, gg_wrs, w, label="$G/G_{\\max}$ Win Rate", color="#386cb0")
    axes[2].bar(x + w / 2, d_wrs, w, label="Measured $D$ Win Rate", color="#d95f02")
    axes[2].axhline(50.0, color="gray", linestyle=":", linewidth=1.2)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(wr_labels, fontsize=9)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("(D) res_phys 55-Site Win Rate [%]")
    axes[2].set_title("(c) Ensemble (D) Pairwise 55-Site Win Rate", fontweight="bold")
    axes[2].legend(fontsize=8, loc="upper left")

    plt.suptitle("Four-Way Ablation Across 55 Held-Out Geological Sites (LOSO)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "ablation_4way_loso55.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig_path


# ==============================================================================
# STEP 3: Damping Error Diagnostics, Backfilled Points & Frequency Sensitivity
# ==============================================================================

def compute_damping_site_regime_diagnostics(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    output_dir: str = "results/audit_v2",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Step 3.1: Compute and plot per-site damping error across all 55 LOSO sites broken
    down by Low (<1e-3%), Medium (1e-3% to 1e-2%), High (>=1e-2%) strain regimes,
    evaluating strictly on genuinely measured points (D_is_measured == True).
    Also quantifies small-strain baseline offset vs high-strain damping growth error.
    """
    os.makedirs(output_dir, exist_ok=True)
    sites = _get_site_series(df, meta_df)
    logo = LeaveOneGroupOut()

    y_d = df["Damping_Ratio_pct"].values
    strains = df["Shear_Strain_pct"].values
    d_mask = df["D_is_measured"].values.astype(bool)

    dar = DarendeliModel()
    d_dar = dar.predict_damping(
        strains, df["PI_pct"].values, df["Confining_Pressure_kPa"].values, OCR=df["OCR"].values
    )

    preds = run_surrogate_cv(
        df,
        groups=sites,
        splitter=logo,
        feature_names=PHYS_ENGINEERED_FEATURES,
        target_mode="residual",
        models=("catboost", "ensemble"),
        targets=("d",),
    )

    model_preds = [
        ("Exact Darendeli (2001)", d_dar),
        ("CatBoost (Monotonic)", preds["catboost"]["d"]),
        ("Physics-Constrained Ensemble", preds["ensemble"]["d"]),
    ]

    regimes = [("Overall", lambda g: np.ones(len(g), dtype=bool))] + STRAIN_REGIME_DEFS

    site_rows = []
    for site_name in np.unique(sites):
        s_mask = (sites == site_name) & d_mask
        for reg_name, r_fn in regimes:
            rm = s_mask & r_fn(strains)
            if not np.any(rm):
                continue
            yt = y_d[rm]
            for mlabel, p_d in model_preds:
                yp = p_d[rm]
                err = yp - yt
                site_rows.append({
                    "Site": site_name,
                    "Regime": reg_name,
                    "Model": mlabel,
                    "N_Measured": int(np.sum(rm)),
                    "Mean_D_True": round(float(np.mean(yt)), 4),
                    "Mean_D_Pred": round(float(np.mean(yp)), 4),
                    "Bias_Pred_Minus_True": round(float(np.mean(err)), 4),
                    "MAE_pct": round(float(mean_absolute_error(yt, yp)), 4),
                    "RMSE_pct": round(float(root_mean_squared_error(yt, yp)), 4),
                })

    site_regime_df = pd.DataFrame(site_rows)
    site_csv = os.path.join(output_dir, "damping_site_regime_errors_loso55.csv")
    site_regime_df.to_csv(site_csv, index=False)

    # Pooled + site-level summary + small-strain baseline vs high-strain slope/growth error
    summary_rows = []
    for reg_name, r_fn in regimes:
        rm = d_mask & r_fn(strains)
        yt = y_d[rm]
        for mlabel, p_d in model_preds:
            yp = p_d[rm]
            sub_sr = site_regime_df[(site_regime_df["Regime"] == reg_name) & (site_regime_df["Model"] == mlabel)]
            summary_rows.append({
                "Regime": reg_name,
                "Model": mlabel,
                "N_Measured_Points": int(np.sum(rm)),
                "N_Sites": int(len(sub_sr)),
                "Mean_D_True": round(float(np.mean(yt)), 4),
                "Mean_D_Pred": round(float(np.mean(yp)), 4),
                "Pooled_Bias_pct": round(float(np.mean(yp - yt)), 4),
                "Pooled_MAE_pct": round(float(mean_absolute_error(yt, yp)), 4),
                "Pooled_RMSE_pct": round(float(root_mean_squared_error(yt, yp)), 4),
                "Pooled_R2": round(float(r2_score(yt, yp)), 4),
                "Pooled_a20": round(compute_a20_index(yt, yp), 4),
                "Site_Median_MAE_pct": round(float(sub_sr["MAE_pct"].median()), 4),
                "Site_IQR_MAE_pct": round(float(sub_sr["MAE_pct"].quantile(0.75) - sub_sr["MAE_pct"].quantile(0.25)), 4),
                "Site_Median_Bias_pct": round(float(sub_sr["Bias_Pred_Minus_True"].median()), 4),
            })
    summary_df = pd.DataFrame(summary_rows)

    # Compute specimen-level small-strain baseline error vs high-strain hysteresis growth error
    # Delta_D_growth = D(max_meas_strain) - D(min_meas_strain)
    growth_rows = []
    df_meas = df[d_mask].copy()
    for mlabel, p_d in model_preds:
        df_meas["_pred"] = p_d[d_mask]
        base_errs, growth_errs = [], []
        for _, grp in df_meas.groupby("Specimen_ID"):
            g_s = grp.sort_values("Shear_Strain_pct")
            if len(g_s) < 2:
                continue
            d_t0, d_p0 = float(g_s["Damping_Ratio_pct"].iloc[0]), float(g_s["_pred"].iloc[0])
            d_t1, d_p1 = float(g_s["Damping_Ratio_pct"].iloc[-1]), float(g_s["_pred"].iloc[-1])
            base_errs.append(d_p0 - d_t0)
            growth_errs.append((d_p1 - d_p0) - (d_t1 - d_t0))
        growth_rows.append({
            "Model": mlabel,
            "Mean_MinStrain_Offset_Bias_pct": round(float(np.mean(base_errs)), 4),
            "MAE_MinStrain_Offset_pct": round(float(np.mean(np.abs(base_errs))), 4),
            "Mean_Growth_DeltaD_Bias_pct": round(float(np.mean(growth_errs)), 4),
            "MAE_Growth_DeltaD_pct": round(float(np.mean(np.abs(growth_errs))), 4),
        })
    growth_df = pd.DataFrame(growth_rows)

    md_path = os.path.join(output_dir, "damping_site_regime_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 3.1: 55-Site LOSO Damping Error Diagnostics Across Strain Regimes\n\n")
        f.write("Evaluated strictly on genuinely measured experimental damping readings (`D_is_measured == True`, $N=2,673$ across all 55 sites). Signed bias is defined as $\\hat{D} - D_{\\mathrm{meas}}$ [percentage points].\n\n")
        f.write("## 1. Pooled & Per-Site Regime Breakdown\n\n")
        f.write("| Strain Regime | Model | $N_{\\mathrm{meas}}$ | Mean $D_{\\mathrm{true}}$ | Mean $\\hat{D}$ | Bias ($\\hat{D}-D$) | Pooled MAE [%] | Site Median MAE (IQR) | $R^2$ | $a_{20}$ |\n")
        f.write("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in summary_df.iterrows():
            f.write(
                f"| {r['Regime']} | {r['Model']} | {int(r['N_Measured_Points'])} | "
                f"{r['Mean_D_True']:.3f}% | {r['Mean_D_Pred']:.3f}% | {r['Pooled_Bias_pct']:+.4f}% | "
                f"{r['Pooled_MAE_pct']:.4f}% | {r['Site_Median_MAE_pct']:.4f}% ({r['Site_IQR_MAE_pct']:.4f}%) | "
                f"{r['Pooled_R2']:.4f} | {r['Pooled_a20']:.4f} |\n"
            )
        f.write("\n## 2. Small-Strain Baseline Offset vs. High-Strain Growth ($\\Delta D = D_{\\gamma_{\\max}} - D_{\\gamma_{\\min}}$)\n\n")
        f.write("| Model | Min-Strain Bias [%] | Min-Strain MAE [%] | Hysteretic Growth $\\Delta D$ Bias [%] | Hysteretic Growth $\\Delta D$ MAE [%] |\n")
        f.write("| --- | :---: | :---: | :---: | :---: |\n")
        for _, r in growth_df.iterrows():
            f.write(
                f"| {r['Model']} | {r['Mean_MinStrain_Offset_Bias_pct']:+.4f}% | {r['MAE_MinStrain_Offset_pct']:.4f}% | "
                f"{r['Mean_Growth_DeltaD_Bias_pct']:+.4f}% | {r['MAE_Growth_DeltaD_pct']:.4f}% |\n"
            )

    # Diagnostic 3-panel figure
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5))
    reg_order = ["Low (< 1e-3%)", "Medium (1e-3% to 1e-2%)", "High (>= 1e-2%)"]
    reg_short = ["Low\n(<1e-3%)", "Medium\n(1e-3..1e-2%)", "High\n(>=1e-2%)"]

    # Panel (a): 55-site MAE boxplot by regime
    pos = np.arange(len(reg_order))
    dar_mae_lists = [site_regime_df[(site_regime_df["Regime"] == r) & (site_regime_df["Model"] == "Exact Darendeli (2001)")]["MAE_pct"].values for r in reg_order]
    ens_mae_lists = [site_regime_df[(site_regime_df["Regime"] == r) & (site_regime_df["Model"] == "Physics-Constrained Ensemble")]["MAE_pct"].values for r in reg_order]
    bp1 = axes[0].boxplot(dar_mae_lists, positions=pos - 0.18, widths=0.30, patch_artist=True, showfliers=False)
    bp2 = axes[0].boxplot(ens_mae_lists, positions=pos + 0.18, widths=0.30, patch_artist=True, showfliers=False)
    for b in bp1["boxes"]:
        b.set_facecolor("#d95f02"); b.set_alpha(0.65)
    for b in bp2["boxes"]:
        b.set_facecolor("#1b9e77"); b.set_alpha(0.75)
    axes[0].plot([], [], color="#d95f02", linewidth=6, alpha=0.65, label="Exact Darendeli (2001)")
    axes[0].plot([], [], color="#1b9e77", linewidth=6, alpha=0.75, label="Virtual-RC Ensemble (LOSO)")
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(reg_short, fontsize=9.5)
    axes[0].set_ylabel("Per-Site Damping MAE [%]", fontsize=10.5)
    axes[0].set_title("(a) 55-Site Damping MAE Distribution", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    # Panel (b): 55-site Signed Bias distribution
    dar_bias_lists = [site_regime_df[(site_regime_df["Regime"] == r) & (site_regime_df["Model"] == "Exact Darendeli (2001)")]["Bias_Pred_Minus_True"].values for r in reg_order]
    ens_bias_lists = [site_regime_df[(site_regime_df["Regime"] == r) & (site_regime_df["Model"] == "Physics-Constrained Ensemble")]["Bias_Pred_Minus_True"].values for r in reg_order]
    bp3 = axes[1].boxplot(dar_bias_lists, positions=pos - 0.18, widths=0.30, patch_artist=True, showfliers=False)
    bp4 = axes[1].boxplot(ens_bias_lists, positions=pos + 0.18, widths=0.30, patch_artist=True, showfliers=False)
    for b in bp3["boxes"]:
        b.set_facecolor("#d95f02"); b.set_alpha(0.65)
    for b in bp4["boxes"]:
        b.set_facecolor("#1b9e77"); b.set_alpha(0.75)
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels(reg_short, fontsize=9.5)
    axes[1].set_ylabel(r"Per-Site Signed Bias $\hat{D} - D_{\mathrm{meas}}$ [%]", fontsize=10.5)
    axes[1].set_title("(b) Small-Strain Bias vs High-Strain Spread", fontweight="bold")

    # Panel (c): Binned signed residual profile across log10(gamma)
    log_g = np.log10(strains[d_mask])
    bins = np.linspace(log_g.min(), log_g.max(), 13)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for mlabel, p_d, col, ls in [
        ("Exact Darendeli (2001)", d_dar, "#d95f02", "--"),
        ("Virtual-RC Ensemble (LOSO)", preds["ensemble"]["d"], "#1b9e77", "-"),
    ]:
        err_m = p_d[d_mask] - y_d[d_mask]
        meds, q25, q75, cx = [], [], [], []
        for i in range(len(bins) - 1):
            bm = (log_g >= bins[i]) & (log_g < bins[i + 1] if i < len(bins) - 2 else log_g <= bins[i + 1])
            if np.sum(bm) >= 5:
                cx.append(10 ** centers[i])
                meds.append(np.median(err_m[bm]))
                q25.append(np.percentile(err_m[bm], 25))
                q75.append(np.percentile(err_m[bm], 75))
        axes[2].semilogx(cx, meds, color=col, linestyle=ls, linewidth=2.2, label=f"{mlabel} (Median)")
        axes[2].fill_between(cx, q25, q75, color=col, alpha=0.18)
    axes[2].axhline(0.0, color="black", linestyle=":", linewidth=1.2)
    axes[2].axvline(1e-3, color="gray", linestyle="--", linewidth=0.9)
    axes[2].axvline(1e-2, color="gray", linestyle="--", linewidth=0.9)
    axes[2].set_xlabel(r"Shear Strain $\gamma$ [%]", fontsize=10.5)
    axes[2].set_ylabel(r"Signed Error $\hat{D} - D_{\mathrm{meas}}$ [%] (Median & IQR)", fontsize=10.5)
    axes[2].set_title("(c) Error Profile Across Shear Strain", fontweight="bold")
    axes[2].legend(fontsize=8.5, loc="lower left")

    plt.suptitle("55-Site LOSO Damping Error Diagnostics Across Strain Regimes (Measured Points Only)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "damping_error_by_site_and_regime.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Saved Step 3.1 damping diagnostics to: {site_csv}, {md_path}, {fig_path}")
    return site_regime_df, summary_df


def run_damping_backfill_ablation(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    output_dir: str = "results/audit_v2",
) -> pd.DataFrame:
    """
    Step 3.2: Train damping models strictly on the 2,673 measured points (D_is_measured == True)
    vs all 2,863 points (including 190 backfilled points), evaluating BOTH strictly on the
    exact same 2,673 genuinely measured points across 5-Fold GroupKFold and 55-Site LOSO.
    """
    os.makedirs(output_dir, exist_ok=True)
    sites = _get_site_series(df, meta_df)
    spec_ids = df["Specimen_ID"].values
    strains = df["Shear_Strain_pct"].values
    y_d = df["Damping_Ratio_pct"].values
    d_mask = df["D_is_measured"].values.astype(bool)

    regimes = [("Overall (Measured D)", np.ones(len(df), dtype=bool))] + [
        (name, fn(strains)) for name, fn in STRAIN_REGIME_DEFS
    ]

    rows = []
    for cv_label, grp_arr, splitter in [
        ("GroupKFold (5 Folds, Specimen_ID)", spec_ids, GroupKFold(n_splits=5)),
        ("LOSO (55 Sites)", sites, LeaveOneGroupOut()),
    ]:
        for train_mode, d_only in [
            ("Measured-Only Training (N_D=2,673)", True),
            ("Backfill-Included Training (N_D=2,863)", False),
        ]:
            logger.info(f"[Step 3.2] {cv_label} | {train_mode}...")
            preds = run_surrogate_cv(
                df,
                groups=grp_arr,
                splitter=splitter,
                feature_names=PHYS_ENGINEERED_FEATURES,
                target_mode="residual",
                d_train_measured_only=d_only,
                models=("catboost", "lightgbm", "extratrees", "ensemble"),
                targets=("d",),
            )
            for mk, mlabel in [
                ("catboost", "CatBoost (Monotonic)"),
                ("lightgbm", "LightGBM (Monotonic)"),
                ("extratrees", "ExtraTrees (Isotonic)"),
                ("ensemble", "Physics-Constrained Ensemble"),
            ]:
                p_d = preds[mk]["d"]
                for rname, rmask in regimes:
                    eval_m = d_mask & rmask
                    yt = y_d[eval_m]
                    yp = p_d[eval_m]
                    rows.append({
                        "CV_Protocol": cv_label,
                        "Train_Damping_Data": train_mode,
                        "Model": mlabel,
                        "Regime": rname,
                        "N_Eval_Measured": int(np.sum(eval_m)),
                        "D_R2": round(float(r2_score(yt, yp)), 4),
                        "D_MAE_pct": round(float(mean_absolute_error(yt, yp)), 4),
                        "D_RMSE_pct": round(float(root_mean_squared_error(yt, yp)), 4),
                        "D_Bias_pct": round(float(np.mean(yp - yt)), 4),
                        "D_a20": round(compute_a20_index(yt, yp), 4),
                    })

    bf_df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "damping_backfill_ablation.csv")
    bf_df.to_csv(csv_path, index=False)

    md_path = os.path.join(output_dir, "damping_backfill_ablation.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 3.2: Measured-Only vs. Backfill-Included Damping Training Ablation\n\n")
        f.write(
            f"Compares training on strictly genuinely measured damping points (`D_is_measured == True`, $N={int(d_mask.sum())}$) vs. "
            f"including the `{int((~d_mask).sum())}` small-strain backfilled plateau points ($N={len(df)}$). **Both** variants are evaluated strictly on the exact same `{int(d_mask.sum())}` genuinely measured points.\n\n"
        )
        for cv_label in ["GroupKFold (5 Folds, Specimen_ID)", "LOSO (55 Sites)"]:
            f.write(f"## {cv_label}\n\n")
            f.write("| Strain Regime | Model | Training Set | $N_{\\mathrm{eval}}$ | $D$ $R^2$ | $D$ MAE [%] | Bias [%] | $D$ $a_{20}$ |\n")
            f.write("| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |\n")
            sub = bf_df[(bf_df["CV_Protocol"] == cv_label) & (bf_df["Model"].isin(["CatBoost (Monotonic)", "Physics-Constrained Ensemble"]))]
            for _, r in sub.iterrows():
                f.write(
                    f"| {r['Regime']} | {r['Model']} | {r['Train_Damping_Data']} | {int(r['N_Eval_Measured'])} | "
                    f"{r['D_R2']:.4f} | {r['D_MAE_pct']:.4f} | {r['D_Bias_pct']:+.4f} | {r['D_a20']:.4f} |\n"
                )
            f.write("\n")

    logger.info(f"Saved Step 3.2 backfill ablation to: {csv_path} and {md_path}")
    return bf_df


def compute_darendeli_frequency_sweep(
    df_with_test_type: pd.DataFrame,
    frequencies_hz: List[float] = None,
) -> pd.DataFrame:
    """
    Evaluate Exact Darendeli (2001) damping predictions across excitation frequencies f [Hz]
    strictly on genuinely measured damping points (D_is_measured == True).
    """
    if frequencies_hz is None:
        frequencies_hz = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0]

    d_mask = (
        df_with_test_type["D_is_measured"].values.astype(bool)
        if "D_is_measured" in df_with_test_type.columns
        else np.ones(len(df_with_test_type), dtype=bool)
    )
    strains = df_with_test_type["Shear_Strain_pct"].values
    pi_vals = df_with_test_type["PI_pct"].values
    s0_vals = df_with_test_type["Confining_Pressure_kPa"].values
    ocr_vals = df_with_test_type["OCR"].values
    y_d = df_with_test_type["Damping_Ratio_pct"].values
    tt = df_with_test_type["Test_Type"].values if "Test_Type" in df_with_test_type.columns else np.array(["RC"] * len(df_with_test_type))

    subsets = [
        ("Overall (Measured D)", d_mask),
        ("Low (< 1e-3%)", d_mask & (strains < 1e-3)),
        ("Medium (1e-3% to 1e-2%)", d_mask & (strains >= 1e-3) & (strains < 1e-2)),
        ("High (>= 1e-2%)", d_mask & (strains >= 1e-2)),
        ("RC Low (< 1e-3%)", d_mask & (strains < 1e-3) & (tt == "RC")),
        ("CTSRC Low (< 1e-3%)", d_mask & (strains < 1e-3) & (tt == "CTSRC")),
    ]

    rows = []
    for f_hz in frequencies_hz:
        dar = DarendeliModel(frequency_hz=float(f_hz))
        d_pred = dar.predict_damping(strains, pi_vals, s0_vals, OCR=ocr_vals)
        for sname, smask in subsets:
            if not np.any(smask):
                continue
            yt, yp = y_d[smask], d_pred[smask]
            rows.append({
                "Frequency_Hz": float(f_hz),
                "Regime": sname,
                "N_Measured": int(np.sum(smask)),
                "D_R2": round(float(r2_score(yt, yp)), 4) if len(yt) >= 2 else np.nan,
                "D_MAE_pct": round(float(mean_absolute_error(yt, yp)), 4),
                "D_RMSE_pct": round(float(root_mean_squared_error(yt, yp)), 4),
                "D_Bias_pct": round(float(np.mean(yp - yt)), 4),
                "D_a20": round(compute_a20_index(yt, yp), 4),
            })
    return pd.DataFrame(rows)


def run_damping_frequency_sensitivity(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    output_dir: str = "results/audit_v2",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Step 3.3: Frequency sensitivity sweep on the Darendeli baseline (0.1 Hz to 100 Hz)
    plus 55-Site LOSO Virtual-RC sensitivity across Darendeli baseline frequency choices.
    """
    os.makedirs(output_dir, exist_ok=True)
    df_tt = df.merge(meta_df[["Specimen_ID", "Test_Type", "Site"]], on="Specimen_ID", how="left")
    sweep_df = compute_darendeli_frequency_sweep(df_tt)
    sweep_csv = os.path.join(output_dir, "damping_frequency_sensitivity.csv")
    sweep_df.to_csv(sweep_csv, index=False)

    # Also test Virtual-RC 55-Site LOSO sensitivity to Darendeli nominal frequency assumption
    sites = df_tt["Site"].values
    logo = LeaveOneGroupOut()
    strains = df_tt["Shear_Strain_pct"].values
    y_d = df_tt["Damping_Ratio_pct"].values
    d_mask = df_tt["D_is_measured"].values.astype(bool)
    tt = df_tt["Test_Type"].values

    freq_configs = [
        ("f = 1.0 Hz (Default Strata/Darendeli)", 1.0, None),
        ("f = 20.0 Hz (Global Optimal Darendeli MAE)", 20.0, None),
        ("f = 50.0 Hz (Typical RC Resonant Freq)", 50.0, None),
        ("f = 80.0 Hz (High Stiffness RC Freq)", 80.0, None),
        ("Test-Aware (CTSRC=1 Hz, RC=50 Hz)", 1.0, np.where(tt == "CTSRC", 1.0, 50.0)),
    ]

    vrc_rows = []
    for cfg_name, f_val, f_arr in freq_configs:
        logger.info(f"[Step 3.3] 55-Site LOSO Virtual-RC sensitivity at {cfg_name}...")
        dar = DarendeliModel(frequency_hz=f_val)
        d_dar = dar.predict_damping(
            strains, df_tt["PI_pct"].values, df_tt["Confining_Pressure_kPa"].values,
            OCR=df_tt["OCR"].values, frequency_hz=f_arr,
        )
        preds = run_surrogate_cv(
            df_tt,
            groups=sites,
            splitter=logo,
            feature_names=PHYS_ENGINEERED_FEATURES,
            target_mode="residual",
            d_train_measured_only=True,
            darendeli_model=dar,
            darendeli_frequency_per_row=f_arr,
            models=("catboost", "ensemble"),
            targets=("d",),
        )
        low_m = d_mask & (strains < 1e-3)
        high_m = d_mask & (strains >= 1e-2)
        for mlabel, p_d in [
            ("Exact Darendeli Baseline", d_dar),
            ("Virtual-RC CatBoost (Measured-Only D)", preds["catboost"]["d"]),
            ("Virtual-RC Ensemble (Measured-Only D)", preds["ensemble"]["d"]),
        ]:
            vrc_rows.append({
                "Frequency_Config": cfg_name,
                "Model": mlabel,
                "Overall_D_R2": round(float(r2_score(y_d[d_mask], p_d[d_mask])), 4),
                "Overall_D_MAE_pct": round(float(mean_absolute_error(y_d[d_mask], p_d[d_mask])), 4),
                "Overall_D_Bias_pct": round(float(np.mean(p_d[d_mask] - y_d[d_mask])), 4),
                "Overall_D_a20": round(compute_a20_index(y_d[d_mask], p_d[d_mask]), 4),
                "Low_D_MAE_pct": round(float(mean_absolute_error(y_d[low_m], p_d[low_m])), 4),
                "Low_D_Bias_pct": round(float(np.mean(p_d[low_m] - y_d[low_m])), 4),
                "High_D_MAE_pct": round(float(mean_absolute_error(y_d[high_m], p_d[high_m])), 4),
                "High_D_Bias_pct": round(float(np.mean(p_d[high_m] - y_d[high_m])), 4),
            })
    vrc_freq_df = pd.DataFrame(vrc_rows)
    vrc_csv = os.path.join(output_dir, "damping_vrc_frequency_sensitivity.csv")
    vrc_freq_df.to_csv(vrc_csv, index=False)

    md_path = os.path.join(output_dir, "damping_frequency_sensitivity.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 3.3: Darendeli Excitation Frequency Sensitivity & Virtual-RC Robustness\n\n")
        f.write("Because Resonant Column (RC) tests oscillate at specimen-apparatus resonant frequencies ($\\sim 20\\text{–}100\\text{ Hz}$) rather than $f = 1.0\\text{ Hz}$ (and Cyclic Torsional Shear CTSRC tests use lower frequencies), Darendeli's frequency factor $(1 + 0.2919 \\ln f)$ substantially impacts small-strain damping $D_{\\min}$.\n\n")
        f.write("## 1. Exact Darendeli (2001) Frequency Sweep (Measured Points Only)\n\n")
        f.write("| $f$ [Hz] | Overall MAE [%] | Overall Bias [%] | Low-Strain MAE [%] | Low-Strain Bias [%] | High-Strain MAE [%] | High-Strain Bias [%] |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        ov = sweep_df[sweep_df["Regime"] == "Overall (Measured D)"].set_index("Frequency_Hz")
        lo = sweep_df[sweep_df["Regime"] == "Low (< 1e-3%)"].set_index("Frequency_Hz")
        hi = sweep_df[sweep_df["Regime"] == "High (>= 1e-2%)"].set_index("Frequency_Hz")
        for f_hz in ov.index:
            f.write(
                f"| {f_hz:.1f} | {ov.loc[f_hz, 'D_MAE_pct']:.4f} | {ov.loc[f_hz, 'D_Bias_pct']:+.4f} | "
                f"{lo.loc[f_hz, 'D_MAE_pct']:.4f} | {lo.loc[f_hz, 'D_Bias_pct']:+.4f} | "
                f"{hi.loc[f_hz, 'D_MAE_pct']:.4f} | {hi.loc[f_hz, 'D_Bias_pct']:+.4f} |\n"
            )
        f.write("\n## 2. 55-Site LOSO Virtual-RC Sensitivity to Baseline Frequency (Measured-Only D Training)\n\n")
        f.write("| Frequency Config | Model | Overall $D$ $R^2$ | Overall MAE [%] | Overall Bias [%] | Low MAE [%] | High MAE [%] |\n")
        f.write("| --- | --- | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in vrc_freq_df.iterrows():
            f.write(
                f"| {r['Frequency_Config']} | {r['Model']} | {r['Overall_D_R2']:.4f} | "
                f"{r['Overall_D_MAE_pct']:.4f} | {r['Overall_D_Bias_pct']:+.4f} | "
                f"{r['Low_D_MAE_pct']:.4f} | {r['High_D_MAE_pct']:.4f} |\n"
            )

    # 2-panel plot
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    freqs = ov.index.values
    axes[0].semilogx(freqs, ov["D_MAE_pct"].values, "o-", color="#386cb0", linewidth=2.0, label="Overall MAE")
    axes[0].semilogx(freqs, lo["D_MAE_pct"].values, "s-", color="#d95f02", linewidth=2.0, label="Low Strain (<1e-3%) MAE")
    axes[0].semilogx(freqs, hi["D_MAE_pct"].values, "^-", color="#7570b3", linewidth=2.0, label="High Strain (>=1e-2%) MAE")
    ens_1hz = vrc_freq_df[(vrc_freq_df["Frequency_Config"].str.startswith("f = 1.0 Hz")) & (vrc_freq_df["Model"] == "Virtual-RC Ensemble (Measured-Only D)")]["Overall_D_MAE_pct"].iloc[0]
    axes[0].axhline(ens_1hz, color="#1b9e77", linestyle="--", linewidth=1.8, label=f"Virtual-RC LOSO Ensemble (f=1 Hz prior): {ens_1hz:.3f}%")
    axes[0].set_xlabel("Darendeli Excitation Frequency $f$ [Hz]")
    axes[0].set_ylabel("Damping MAE [%]")
    axes[0].set_title("(a) Darendeli MAE Across Frequency vs. Virtual-RC", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    axes[1].semilogx(freqs, ov["D_Bias_pct"].values, "o-", color="#386cb0", linewidth=2.0, label="Overall Bias")
    axes[1].semilogx(freqs, lo["D_Bias_pct"].values, "s-", color="#d95f02", linewidth=2.0, label="Low Strain Bias")
    axes[1].semilogx(freqs, hi["D_Bias_pct"].values, "^-", color="#7570b3", linewidth=2.0, label="High Strain Bias")
    axes[1].axhline(0.0, color="black", linestyle=":", linewidth=1.2)
    axes[1].set_xlabel("Darendeli Excitation Frequency $f$ [Hz]")
    axes[1].set_ylabel(r"Signed Bias $\hat{D} - D_{\mathrm{meas}}$ [%]")
    axes[1].set_title("(b) Frequency Impact on Darendeli Signed Bias", fontweight="bold")
    axes[1].legend(fontsize=8.5)

    plt.suptitle("Darendeli (2001) Frequency Sensitivity Check ($N=2,673$ Measured Points)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "damping_frequency_sensitivity.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Saved Step 3.3 frequency sensitivity to: {sweep_csv}, {vrc_csv}, {md_path}, {fig_path}")
    return sweep_df, vrc_freq_df


# ==============================================================================
# STEP 4: Site-Disjoint Uncertainty & Strain-Regime Width/Coverage
# ==============================================================================

def generate_site_disjoint_3way_splits(
    df: pd.DataFrame,
    sites: np.ndarray,
    n_splits: int = 5,
) -> List[Dict[str, np.ndarray]]:
    """
    Construct strictly 3-way site-disjoint Train / Calibration / Test splits
    (3 folds Train / 1 fold Cal / 1 fold Test) via GroupKFold on Site.
    """
    gkf = GroupKFold(n_splits=n_splits)
    folds = [va for _, va in gkf.split(df, groups=sites)]
    splits = []
    for k in range(n_splits):
        te_idx = folds[k]
        cal_idx = folds[(k + 1) % n_splits]
        tr_idx = np.concatenate([folds[(k + j) % n_splits] for j in range(2, n_splits)])
        assert len(set(sites[tr_idx]) & set(sites[cal_idx])) == 0
        assert len(set(sites[cal_idx]) & set(sites[te_idx])) == 0
        assert len(set(sites[tr_idx]) & set(sites[te_idx])) == 0
        splits.append({"fold": k + 1, "train_idx": tr_idx, "cal_idx": cal_idx, "test_idx": te_idx})
    return splits


def _check_bounds_mono_rate(
    df: pd.DataFrame,
    lower: np.ndarray,
    upper: np.ndarray,
    direction: str = "decreasing",
    tol: float = 1e-6,
) -> float:
    specs = df["Specimen_ID"].unique()
    if len(specs) == 0:
        return 0.0
    viol = 0
    for sp in specs:
        idx = np.where(df["Specimen_ID"].values == sp)[0]
        order = np.argsort(df["Shear_Strain_pct"].values[idx])
        lo_s = lower[idx][order]
        hi_s = upper[idx][order]
        if direction == "decreasing":
            bad = np.any(np.diff(lo_s) > tol) or np.any(np.diff(hi_s) > tol)
        else:
            bad = np.any(np.diff(lo_s) < -tol) or np.any(np.diff(hi_s) < -tol)
        if bad:
            viol += 1
    return float(100.0 * viol / len(specs))


def run_site_disjoint_uq(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    output_dir: str = "results/audit_v2",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Step 4: Strictly site-disjoint Train / Calibration / Test uncertainty quantification
    evaluating Fixed Conformal, CQR (Additive), and CQR (Scaled) across Low, Medium,
    and High strain regimes under both 5-Fold Site-Grouped (3-1-1) and 55-Site LOSO.
    """
    os.makedirs(output_dir, exist_ok=True)
    sites = _get_site_series(df, meta_df)
    spec_ids = df["Specimen_ID"].values
    strains = df["Shear_Strain_pct"].values
    y_gg = df["G_Gmax"].values
    y_d = df["Damping_Ratio_pct"].values
    d_mask = df["D_is_measured"].values.astype(bool)

    X, priors, gamma_idx = build_feature_matrix(df, PHYS_ENGINEERED_FEATURES)
    gg_dar = priors["G_Gmax_darendeli"]
    d_dar = priors["D_darendeli"]
    y_res_gg = y_gg - gg_dar
    y_res_d = y_d - d_dar
    n_features = X.shape[1]

    def _run_disjoint_protocol(splits_list: List[Dict[str, np.ndarray]], use_parallel: bool) -> Dict[str, Dict[str, np.ndarray]]:
        cb_threads = 2 if use_parallel else -1
        inner_jobs = 1 if use_parallel else -1

        def _fit_cal_test(s: Dict[str, np.ndarray]):
            tr, cal, te = s["train_idx"], s["cal_idx"], s["test_idx"]
            assert len(set(sites[tr]) & set(sites[cal])) == 0
            assert len(set(sites[cal]) & set(sites[te])) == 0
            assert len(set(sites[tr]) & set(sites[te])) == 0

            cb = CatBoostSurrogate(iterations=350, learning_rate=0.06, depth=6, l2_leaf_reg=3.0, gamma_feature_idx=gamma_idx, random_seed=42)
            cb.model_gg.set_params(thread_count=cb_threads)
            cb.model_d.set_params(thread_count=cb_threads)
            cb.fit(X[tr], y_res_gg[tr], y_res_d[tr])

            lg = LightGBMSurrogate(n_estimators=250, learning_rate=0.06, max_depth=6, gamma_feature_idx=gamma_idx, n_features=n_features, random_state=42)
            lg.model_gg.set_params(n_jobs=1)
            lg.model_d.set_params(n_jobs=1)
            lg.fit(X[tr], y_res_gg[tr], y_res_d[tr])

            et = ExtraTreesSurrogate(n_estimators=200, max_depth=14, min_samples_split=4, random_state=42)
            et.model_gg.set_params(n_jobs=inner_jobs)
            et.model_d.set_params(n_jobs=inner_jobs)
            et.fit(X[tr], y_res_gg[tr], y_res_d[tr])

            def _pred_ens(idx):
                g1, d1 = cb.predict(X[idx], gg_dar[idx], d_dar[idx], strains=strains[idx], specimen_ids=spec_ids[idx])
                g2, d2 = lg.predict(X[idx], gg_dar[idx], d_dar[idx], strains=strains[idx], specimen_ids=spec_ids[idx])
                g3, d3 = et.predict(X[idx], gg_dar[idx], d_dar[idx], strains=strains[idx], specimen_ids=spec_ids[idx])
                ge = ENSEMBLE_WEIGHTS["catboost"] * g1 + ENSEMBLE_WEIGHTS["extratrees"] * g3 + ENSEMBLE_WEIGHTS["lightgbm"] * g2
                de = ENSEMBLE_WEIGHTS["catboost"] * d1 + ENSEMBLE_WEIGHTS["extratrees"] * d3 + ENSEMBLE_WEIGHTS["lightgbm"] * d2
                for sp in np.unique(spec_ids[idx]):
                    si = np.where(spec_ids[idx] == sp)[0]
                    ge[si] = enforce_monotonicity(strains[idx][si], ge[si], direction="decreasing")
                    de[si] = enforce_monotonicity(strains[idx][si], de[si], direction="increasing")
                return ge, de

            gg_cal, d_cal = _pred_ens(cal)
            gg_te, d_te = _pred_ens(te)

            cal_dm = d_mask[cal]
            cp = ConformalPredictor(alpha=alpha)
            cp.calibrate(y_gg[cal], gg_cal, y_d[cal][cal_dm], d_cal[cal_dm])
            ci_fix = cp.predict_intervals(gg_te, d_te)

            cbq = CatBoostQuantileSurrogate(
                alpha_low=alpha / 2.0, alpha_high=1.0 - alpha / 2.0,
                iterations=350, learning_rate=0.05, depth=4, l2_leaf_reg=5.0, random_seed=42
            )
            for m_q in (cbq.model_gg_low, cbq.model_gg_high, cbq.model_d_low, cbq.model_d_high):
                m_q.set_params(thread_count=cb_threads)
            cbq.fit(X[tr], y_res_gg[tr], y_res_d[tr], d_fit_mask=d_mask[tr])
            qgl_c, qgh_c, qdl_c, qdh_c = cbq.predict(
                X[cal], gg_dar[cal], d_dar[cal], strains=strains[cal], specimen_ids=spec_ids[cal], apply_isotonic=True
            )
            qgl_t, qgh_t, qdl_t, qdh_t = cbq.predict(
                X[te], gg_dar[te], d_dar[te], strains=strains[te], specimen_ids=spec_ids[te], apply_isotonic=True
            )

            cqr_add = CQRPredictor(alpha=alpha, mode="additive")
            cqr_add.calibrate(y_gg[cal], qgl_c, qgh_c, y_d[cal][cal_dm], qdl_c[cal_dm], qdh_c[cal_dm])
            ci_add = cqr_add.predict_intervals(qgl_t, qgh_t, qdl_t, qdh_t, strains=strains[te], specimen_ids=spec_ids[te], apply_isotonic=True)

            cqr_sc = CQRPredictor(alpha=alpha, mode="scaled")
            cqr_sc.calibrate(y_gg[cal], qgl_c, qgh_c, y_d[cal][cal_dm], qdl_c[cal_dm], qdh_c[cal_dm])
            ci_sc = cqr_sc.predict_intervals(qgl_t, qgh_t, qdl_t, qdh_t, strains=strains[te], specimen_ids=spec_ids[te], apply_isotonic=True)

            return te, {
                "Fixed Conformal": ci_fix,
                "CQR (Additive)": ci_add,
                "CQR (Scaled)": ci_sc,
            }

        if use_parallel:
            res_list = Parallel(n_jobs=6)(delayed(_fit_cal_test)(s) for s in splits_list)
        else:
            res_list = [_fit_cal_test(s) for s in splits_list]

        agg: Dict[str, Dict[str, np.ndarray]] = {}
        for mname in ["Fixed Conformal", "CQR (Additive)", "CQR (Scaled)"]:
            agg[mname] = {
                "gg_ci_lower": np.zeros(len(df)),
                "gg_ci_upper": np.zeros(len(df)),
                "d_ci_lower": np.zeros(len(df)),
                "d_ci_upper": np.zeros(len(df)),
            }
        for te, d_ci in res_list:
            for mname, ci in d_ci.items():
                for k in ("gg_ci_lower", "gg_ci_upper", "d_ci_lower", "d_ci_upper"):
                    agg[mname][k][te] = ci[k]
        return agg

    # Protocol 1: 5-Fold Site-Grouped 3-1-1
    splits_311 = generate_site_disjoint_3way_splits(df, sites, n_splits=5)
    logger.info("[Step 4] Running Site-Disjoint 5-Fold (3-1-1 Train/Cal/Test) UQ...")
    res_311 = _run_disjoint_protocol(splits_311, use_parallel=False)

    # Protocol 2: 55-Site LOSO with strictly site-disjoint Train/Calibration
    logo = LeaveOneGroupOut()
    splits_loso = []
    for fold, (non_te_idx, te_idx) in enumerate(logo.split(df, groups=sites), start=1):
        inner_gkf = GroupKFold(n_splits=5)
        itr, ical = next(inner_gkf.split(df.iloc[non_te_idx], groups=sites[non_te_idx]))
        splits_loso.append({
            "fold": fold,
            "train_idx": non_te_idx[itr],
            "cal_idx": non_te_idx[ical],
            "test_idx": te_idx,
        })
    logger.info("[Step 4] Running Site-Disjoint 55-Site LOSO (Train/Cal/Test) UQ...")
    res_loso = _run_disjoint_protocol(splits_loso, use_parallel=True)

    regimes = [("Overall (All Strains)", np.ones(len(df), dtype=bool))] + [
        (rname, rfn(strains)) for rname, rfn in STRAIN_REGIME_DEFS
    ]

    uq_rows = []
    for proto_label, res_dict in [
        ("Site-Disjoint 5-Fold (3 Train / 1 Cal / 1 Test)", res_311),
        ("Site-Disjoint 55-Site LOSO (4/5 Train / 1/5 Cal / 1 Test Site)", res_loso),
    ]:
        for method_name, ci in res_dict.items():
            gg_lo, gg_hi = ci["gg_ci_lower"], ci["gg_ci_upper"]
            d_lo, d_hi = ci["d_ci_lower"], ci["d_ci_upper"]
            gg_viol = _check_bounds_mono_rate(df, gg_lo, gg_hi, direction="decreasing")
            d_viol = _check_bounds_mono_rate(df, d_lo, d_hi, direction="increasing")

            for reg_name, rmask in regimes:
                mg = compute_uq_metrics(y_gg[rmask], gg_lo[rmask], gg_hi[rmask], alpha=alpha)
                uq_rows.append({
                    "Protocol": proto_label,
                    "Target": "G/Gmax",
                    "Regime": reg_name,
                    "N_Points": int(np.sum(rmask)),
                    "Method": method_name,
                    "Empirical_Coverage_pct": round(mg["coverage_pct"], 2),
                    "MPIW": round(mg["mpiw"], 4),
                    "Winkler_Score": round(mg["winkler_score"], 4),
                    "Bounds_Violation_Rate_pct": round(gg_viol, 2),
                })

                rdm = rmask & d_mask
                md = compute_uq_metrics(y_d[rdm], d_lo[rdm], d_hi[rdm], alpha=alpha)
                uq_rows.append({
                    "Protocol": proto_label,
                    "Target": "Damping D [%]",
                    "Regime": reg_name,
                    "N_Points": int(np.sum(rdm)),
                    "Method": method_name,
                    "Empirical_Coverage_pct": round(md["coverage_pct"], 2),
                    "MPIW": round(md["mpiw"], 4),
                    "Winkler_Score": round(md["winkler_score"], 4),
                    "Bounds_Violation_Rate_pct": round(d_viol, 2),
                })

    uq_df = pd.DataFrame(uq_rows)
    csv_path = os.path.join(output_dir, "uq_site_disjoint_metrics.csv")
    uq_df.to_csv(csv_path, index=False)

    md_path = os.path.join(output_dir, "uq_site_disjoint_metrics.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 4: Strictly Site-Disjoint Uncertainty Quantification (Coverage, MPIW & Winkler Score)\n\n")
        f.write("Evaluated at nominal $1 - \\alpha = 95\\%$ under **strictly site-disjoint Train / Calibration / Test splits** (zero site overlap across calibration and test sets). Damping $D$ is evaluated strictly on `D_is_measured == True` ($N=2,673$).\n\n")
        for proto_label in uq_df["Protocol"].unique():
            f.write(f"## Protocol: {proto_label}\n\n")
            for tgt in ["G/Gmax", "Damping D [%]"]:
                f.write(f"### Target: {tgt}\n\n")
                f.write("| Strain Regime | $N$ | Method | Empirical Coverage [%] | MPIW | Winkler Score | Bounds Violations [%] |\n")
                f.write("| --- | :---: | --- | :---: | :---: | :---: | :---: |\n")
                sub = uq_df[(uq_df["Protocol"] == proto_label) & (uq_df["Target"] == tgt)]
                for _, r in sub.iterrows():
                    f.write(
                        f"| {r['Regime']} | {int(r['N_Points'])} | {r['Method']} | "
                        f"{r['Empirical_Coverage_pct']:.2f}% | {r['MPIW']:.4f} | "
                        f"{r['Winkler_Score']:.4f} | {r['Bounds_Violation_Rate_pct']:.2f}% |\n"
                    )
                f.write("\n")

    # 2x2 plot for primary 55-Site LOSO Site-Disjoint protocol (Coverage + MPIW across strain regimes)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    loso_uq = uq_df[uq_df["Protocol"].str.startswith("Site-Disjoint 55-Site LOSO")]
    reg_order = ["Low (< 1e-3%)", "Medium (1e-3% to 1e-2%)", "High (>= 1e-2%)"]
    reg_short = ["Low\n(<1e-3%)", "Medium\n(1e-3..1e-2%)", "High\n(>=1e-2%)"]
    methods = [("Fixed Conformal", "#7570b3"), ("CQR (Additive)", "#d95f02"), ("CQR (Scaled)", "#1b9e77")]
    x = np.arange(len(reg_order))
    w = 0.26

    for row_idx, (tgt, ylabel_mpiw) in enumerate([("G/Gmax", "MPIW ($G/G_{\\max}$ [-])"), ("Damping D [%]", "MPIW ($D$ [%])")]):
        sub_t = loso_uq[loso_uq["Target"] == tgt]
        ax_cov = axes[row_idx, 0]
        ax_w = axes[row_idx, 1]
        for mi, (mname, col) in enumerate(methods):
            sm = sub_t[sub_t["Method"] == mname]
            covs = [float(sm[sm["Regime"] == r]["Empirical_Coverage_pct"].iloc[0]) for r in reg_order]
            mpiws = [float(sm[sm["Regime"] == r]["MPIW"].iloc[0]) for r in reg_order]
            ax_cov.bar(x + (mi - 1) * w, covs, w, label=mname, color=col)
            ax_w.bar(x + (mi - 1) * w, mpiws, w, label=mname, color=col)
        ax_cov.axhline(95.0, color="black", linestyle="--", linewidth=1.3, label="Nominal 95%")
        ax_cov.set_ylim(75, 103)
        ax_cov.set_xticks(x)
        ax_cov.set_xticklabels(reg_short)
        ax_cov.set_ylabel("Empirical Coverage [%]")
        ax_cov.set_title(f"({'a' if row_idx==0 else 'c'}) {tgt}: Conditional Coverage", fontweight="bold")
        ax_cov.legend(fontsize=8, loc="lower left")

        ax_w.set_xticks(x)
        ax_w.set_xticklabels(reg_short)
        ax_w.set_ylabel(ylabel_mpiw)
        ax_w.set_title(f"({'b' if row_idx==0 else 'd'}) {tgt}: Interval Sharpness (MPIW)", fontweight="bold")
        ax_w.legend(fontsize=8, loc="upper left")

    plt.suptitle("Strictly Site-Disjoint 55-Site LOSO Uncertainty Quantification Across Strain Regimes", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "uq_site_disjoint_coverage_mpiw.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Saved Step 4 site-disjoint UQ to: {csv_path}, {md_path}, {fig_path}")
    return uq_df


# ==============================================================================
# STEP 5: Practical Low-Input Progression for Real Engineering Projects
# ==============================================================================

LOW_INPUT_STAGES = [
    {
        "key": "stage0_direct_minimal",
        "label": "0. Direct Minimal (gamma, PI, sigma'0; no Darendeli)",
        "raw_inputs": "gamma, PI, sigma'0",
        "target_mode": "direct",
        "darendeli_ocr_override": None,
        "feature_names": ["PI_pct", "log_confining", "log_gamma"],
    },
    {
        "key": "stage1_minimal_ocr1",
        "label": "1. Virtual-RC Minimal (gamma, PI, sigma'0; Darendeli OCR=1.0)",
        "raw_inputs": "gamma, PI, sigma'0 (+ Darendeli OCR=1.0)",
        "target_mode": "residual",
        "darendeli_ocr_override": 1.0,
        "feature_names": [
            "PI_pct", "log_confining", "log_gamma",
            "norm_strain", "G_Gmax_darendeli", "D_darendeli", "gamma_r_darendeli",
        ],
    },
    {
        "key": "stage2_plus_ocr",
        "label": "2. + OCR (gamma, PI, sigma'0, OCR; Exact Darendeli)",
        "raw_inputs": "gamma, PI, sigma'0, OCR",
        "target_mode": "residual",
        "darendeli_ocr_override": None,
        "feature_names": [
            "PI_pct", "OCR", "log_confining", "log_gamma",
            "norm_strain", "G_Gmax_darendeli", "D_darendeli", "gamma_r_darendeli",
        ],
    },
    {
        "key": "stage3a_plus_e0_raw",
        "label": "3a. + Void Ratio e0 (raw e0)",
        "raw_inputs": "gamma, PI, sigma'0, OCR, e0",
        "target_mode": "residual",
        "darendeli_ocr_override": None,
        "feature_names": [
            "Void_Ratio", "PI_pct", "OCR", "log_confining", "log_gamma",
            "norm_strain", "G_Gmax_darendeli", "D_darendeli", "gamma_r_darendeli",
        ],
    },
    {
        "key": "stage3b_plus_e0_fe_hd",
        "label": "3b. + Void Ratio e0 + F(e) & Hardin Priors",
        "raw_inputs": "gamma, PI, sigma'0, OCR, e0 (with F(e), HD)",
        "target_mode": "residual",
        "darendeli_ocr_override": None,
        "feature_names": [
            "Void_Ratio", "PI_pct", "OCR", "log_confining", "log_gamma",
            "norm_strain", "Fe_jamiolkowski", "Fe_hardin",
            "G_Gmax_darendeli", "D_darendeli", "gamma_r_darendeli",
            "G_Gmax_hd", "D_hd",
        ],
    },
    {
        "key": "stage4_plus_density",
        "label": "4. + Bulk Density (rho)",
        "raw_inputs": "gamma, PI, sigma'0, OCR, e0, rho",
        "target_mode": "residual",
        "darendeli_ocr_override": None,
        "feature_names": [
            "Density_Mg_m3", "Void_Ratio", "PI_pct", "OCR", "log_confining", "log_gamma",
            "norm_strain", "Fe_jamiolkowski", "Fe_hardin",
            "G_Gmax_darendeli", "D_darendeli", "gamma_r_darendeli",
            "G_Gmax_hd", "D_hd",
        ],
    },
    {
        "key": "stage5_full_geotech",
        "label": "5. + Remaining Index Properties (LL, w_n, I_L -> Full 17)",
        "raw_inputs": "gamma, PI, sigma'0, OCR, e0, rho, LL, w_n",
        "target_mode": "residual",
        "darendeli_ocr_override": None,
        "feature_names": PHYS_ENGINEERED_FEATURES,
    },
]


def run_low_input_progression_loso55(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    output_dir: str = "results/audit_v2",
) -> pd.DataFrame:
    """
    Step 5: Evaluate practical low-input parameter progression on the exact 55 LOSO site splits,
    starting from (gamma, PI, sigma'_0) with OCR=1.0 Darendeli prior and incrementally adding
    OCR, void ratio e0, bulk density rho, and remaining index properties (LL, w_n, I_L).
    """
    os.makedirs(output_dir, exist_ok=True)
    sites = _get_site_series(df, meta_df)
    logo = LeaveOneGroupOut()

    y_gg = df["G_Gmax"].values
    y_d = df["Damping_Ratio_pct"].values
    y_g = df["Shear_Modulus_MPa"].values
    gmax_vals = df["Gmax_MPa"].values
    strains = df["Shear_Strain_pct"].values
    pi_vals = df["PI_pct"].values
    s0_vals = df["Confining_Pressure_kPa"].values
    ocr_vals = df["OCR"].values
    d_mask = df["D_is_measured"].values.astype(bool)

    dar = DarendeliModel()
    dar_rows = [
        (
            "Analytical Baseline: Darendeli (assumed OCR=1.0)",
            "gamma, PI, sigma'0 (OCR=1.0)",
            dar.predict_modulus_reduction(strains, pi_vals, s0_vals, OCR=np.ones_like(ocr_vals)),
            dar.predict_damping(strains, pi_vals, s0_vals, OCR=np.ones_like(ocr_vals)),
        ),
        (
            "Analytical Baseline: Exact Darendeli (measured OCR)",
            "gamma, PI, sigma'0, OCR",
            dar.predict_modulus_reduction(strains, pi_vals, s0_vals, OCR=ocr_vals),
            dar.predict_damping(strains, pi_vals, s0_vals, OCR=ocr_vals),
        ),
    ]

    rows = []
    for blabel, raw_in, b_gg, b_d in dar_rows:
        m = _compute_regression_metrics(y_gg, b_gg, y_d, b_d, d_mask, y_g=y_g, p_ga=b_gg * gmax_vals)
        rows.append({
            "Stage_Key": "analytical_ref",
            "Stage_Label": blabel,
            "Raw_Inputs_Used": raw_in,
            "Target_Mode": "analytical",
            "N_Features": 4 if "OCR=1.0" not in blabel else 3,
            "Model": blabel,
            **m,
            "Delta_GG_MAE_vs_Prev": np.nan,
            "Delta_D_MAE_vs_Prev": np.nan,
        })

    prev_mae: Dict[str, Tuple[float, float]] = {}
    for st in LOW_INPUT_STAGES:
        logger.info(f"[Step 5] Running 55-Site LOSO for {st['label']}...")
        preds = run_surrogate_cv(
            df,
            groups=sites,
            splitter=logo,
            feature_names=st["feature_names"],
            target_mode=st["target_mode"],
            darendeli_ocr_override=st["darendeli_ocr_override"],
            models=("catboost", "ensemble"),
        )
        for mk, mlabel in [("catboost", "CatBoost (Monotonic)"), ("ensemble", "Physics-Constrained Ensemble")]:
            m = _compute_regression_metrics(
                y_gg, preds[mk]["gg"], y_d, preds[mk]["d"], d_mask,
                y_g=y_g, p_ga=preds[mk]["g_anchored"],
            )
            # Compute marginal step improvement within the residual progression (Stage 1 -> 2 -> 3a/3b -> 4 -> 5)
            d_gg_mae = np.nan
            d_d_mae = np.nan
            if st["key"] != "stage0_direct_minimal" and mk in prev_mae:
                d_gg_mae = round(m["G_Gmax_MAE"] - prev_mae[mk][0], 4)
                d_d_mae = round(m["D_MAE_pct"] - prev_mae[mk][1], 4)
            if st["key"] != "stage0_direct_minimal":
                prev_mae[mk] = (m["G_Gmax_MAE"], m["D_MAE_pct"])

            rows.append({
                "Stage_Key": st["key"],
                "Stage_Label": st["label"],
                "Raw_Inputs_Used": st["raw_inputs"],
                "Target_Mode": st["target_mode"],
                "N_Features": len(st["feature_names"]),
                "Model": mlabel,
                **m,
                "Delta_GG_MAE_vs_Prev": d_gg_mae,
                "Delta_D_MAE_vs_Prev": d_d_mae,
            })

    prog_df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "low_input_progression_loso55.csv")
    prog_df.to_csv(csv_path, index=False)

    md_path = os.path.join(output_dir, "low_input_progression_loso55.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 5: Practical Low-Input Engineering Progression (55-Site LOSO)\n\n")
        f.write("Evaluates predictive accuracy across the exact 55 held-out geological sites when only minimal site parameters are measured. In **Stage 1**, Darendeli is computed strictly with `OCR = 1.0` (no leakage of measured `OCR`), and subsequent stages add `OCR`, `Void_Ratio (e0)`, `Density (rho)`, and Atterberg/moisture properties (`LL, w_n, I_L`).\n\n")
        f.write("| Stage | Raw Inputs | Model | $N_{\\mathrm{feat}}$ | $G/G_{\\max}$ $R^2$ | $G/G_{\\max}$ MAE | $\\Delta G/G_{\\max}$ MAE | $D$ $R^2$ | $D$ MAE [%] | $\\Delta D$ MAE [%] |\n")
        f.write("| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in prog_df.iterrows():
            dgg = f"{r['Delta_GG_MAE_vs_Prev']:+.4f}" if pd.notna(r["Delta_GG_MAE_vs_Prev"]) else "-"
            dd = f"{r['Delta_D_MAE_vs_Prev']:+.4f}" if pd.notna(r["Delta_D_MAE_vs_Prev"]) else "-"
            f.write(
                f"| {r['Stage_Label']} | {r['Raw_Inputs_Used']} | {r['Model']} | {int(r['N_Features'])} | "
                f"{r['G_Gmax_R2']:.4f} | {r['G_Gmax_MAE']:.4f} | {dgg} | "
                f"{r['D_R2']:.4f} | {r['D_MAE_pct']:.4f} | {dd} |\n"
            )

    # Progression plot for Ensemble + CatBoost
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    stage_order = [s["key"] for s in LOW_INPUT_STAGES]
    stage_short = ["0. Direct\nMinimal", "1. VRC\n(OCR=1)", "2. +OCR", "3a. +e0\n(raw)", "3b. +e0\n+F(e)/HD", "4. +rho", "5. Full\n(17 feat)"]
    x = np.arange(len(stage_order))

    dar_ocr1 = prog_df[prog_df["Model"] == "Analytical Baseline: Darendeli (assumed OCR=1.0)"].iloc[0]
    dar_true = prog_df[prog_df["Model"] == "Analytical Baseline: Exact Darendeli (measured OCR)"].iloc[0]

    for ax, metric_col, dar1_v, dart_v, ylabel, title in [
        (axes[0], "G_Gmax_MAE", float(dar_ocr1["G_Gmax_MAE"]), float(dar_true["G_Gmax_MAE"]), "$G/G_{\\max}$ MAE [-]", "(a) $G/G_{\\max}$ Error Progression"),
        (axes[1], "D_MAE_pct", float(dar_ocr1["D_MAE_pct"]), float(dar_true["D_MAE_pct"]), "Measured $D$ MAE [%]", "(b) Damping Error Progression"),
    ]:
        for mlabel, col, marker in [("CatBoost (Monotonic)", "#386cb0", "s-"), ("Physics-Constrained Ensemble", "#1b9e77", "o-")]:
            sub_m = prog_df[prog_df["Model"] == mlabel]
            vals = [float(sub_m[sub_m["Stage_Key"] == sk][metric_col].iloc[0]) for sk in stage_order]
            ax.plot(x, vals, marker, color=col, linewidth=2.2, markersize=7, label=mlabel)
        ax.axhline(dar1_v, color="#d95f02", linestyle=":", linewidth=1.4, label=f"Darendeli (OCR=1.0): {dar1_v:.4f}")
        ax.axhline(dart_v, color="black", linestyle="--", linewidth=1.4, label=f"Exact Darendeli (meas. OCR): {dart_v:.4f}")
        ax.set_xticks(x)
        ax.set_xticklabels(stage_short, fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)

    plt.suptitle("Practical Low-Input Engineering Progression Across 55 Held-Out Geological Sites (LOSO)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "low_input_progression_loso55.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Saved Step 5 low-input progression to: {csv_path}, {md_path}, {fig_path}")
    return prog_df


def run_all_audit_v2_steps(
    steps: List[int] = None,
    output_dir: str = "results/audit_v2",
) -> None:
    """Execute specified Virtual-RC v2 audit steps in exact order (1 through 5)."""
    if steps is None:
        steps = [1, 2, 3, 4, 5]
    steps = sorted(steps)

    df = load_clean_data()
    meta_df = load_specimen_site_metadata()

    if 1 in steps:
        logger.info("=== Executing Step 1: Gmax Sensitivity & Reproducibility Artifacts ===")
        audit_gmax_definitions(df, output_dir=output_dir)
        export_reproducibility_artifacts(df, meta_df, output_dir=output_dir)
        run_gmax_sensitivity_benchmark(df, meta_df, output_dir=output_dir)

    if 2 in steps:
        logger.info("=== Executing Step 2: Four-Way Ablation on 55 LOSO Site Splits ===")
        run_four_way_ablation_loso55(df, meta_df, output_dir=output_dir)

    if 3 in steps:
        logger.info("=== Executing Step 3: Damping Diagnostics, Backfill & Frequency Sensitivity ===")
        compute_damping_site_regime_diagnostics(df, meta_df, output_dir=output_dir)
        run_damping_backfill_ablation(df, meta_df, output_dir=output_dir)
        run_damping_frequency_sensitivity(df, meta_df, output_dir=output_dir)

    if 4 in steps:
        logger.info("=== Executing Step 4: Strictly Site-Disjoint Uncertainty Quantification ===")
        run_site_disjoint_uq(df, meta_df, output_dir=output_dir)

    if 5 in steps:
        logger.info("=== Executing Step 5: Practical Low-Input Progression (55-Site LOSO) ===")
        run_low_input_progression_loso55(df, meta_df, output_dir=output_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Virtual-RC Audit v2 experiments.")
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="Steps to run in order (1..5)",
    )
    parser.add_argument("--output-dir", type=str, default="results/audit_v2")
    args = parser.parse_args()
    run_all_audit_v2_steps(steps=args.steps, output_dir=args.output_dir)
