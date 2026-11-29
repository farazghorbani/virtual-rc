"""
Data loader and extraction module for Virtual-RC.
Extracts and cleans Resonant Column test curves from the Italian Clays Archive
into a standardized tabular schema including specimen-level Gmax and normalized
modulus reduction ratio (G/Gmax).
"""

import os
import argparse
import hashlib
import importlib
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Dict, Optional
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_PATH = "data/external/italian_clays_cleaned.csv"
DEFAULT_RAW_ARCHIVE_PATH = "data/external/Italian_Clays_Archive.xlsx"

STANDARDIZED_SCHEMA = [
    "Specimen_ID",
    "Soil_Type",
    "Density_Mg_m3",
    "Void_Ratio",
    "PI_pct",
    "LL_pct",
    "Water_Content_pct",
    "OCR",
    "Confining_Pressure_kPa",
    "Gmax_MPa",
    "Shear_Strain_pct",
    "Shear_Modulus_MPa",
    "G_Gmax",
    "Damping_Ratio_pct",
    "D_is_measured"
]

LEGACY_CORE_SCHEMA = [
    "Specimen_ID",
    "Soil_Type",
    "Density_Mg_m3",
    "Void_Ratio",
    "PI_pct",
    "Confining_Pressure_kPa",
    "Shear_Strain_pct",
    "Shear_Modulus_MPa",
    "Damping_Ratio_pct"
]


def clean_soil_type(soil_type_val, pi_val: float) -> str:
    """Standardize USCS soil classification codes."""
    if pd.isna(soil_type_val):
        return "CH" if pi_val > 50 else "CL"
    
    st = str(soil_type_val).strip()
    if st in ["-", "", "nan", "None", "S?"]:
        return "CH" if pi_val > 50 else "CL"
    
    return st


def extract_and_clean_italian_clays(
    raw_path: str = "data/external/Italian_Clays_Archive.xlsx",
    output_path: str = "data/external/italian_clays_cleaned.csv",
    save_csv: bool = True
) -> pd.DataFrame:
    """
    Extracts Resonant Column test curves, physical index properties,
    and specimen-level Gmax / G_Gmax from Italian_Clays_Archive.xlsx.
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Source archive not found at: {raw_path}")

    logger.info(f"Reading dataset sheet from {raw_path}...")
    raw_df = pd.read_excel(raw_path, sheet_name="Dataset", header=1).iloc[1:].copy()

    meta_cols = {
        "No": "No",
        "Sample": "Sample",
        "USCS": "Soil_Type",
        "r ": "Density_Mg_m3",
        "e0": "Void_Ratio",
        "PI": "PI_pct",
        "wl ": "LL_pct",
        "w ": "Water_Content_pct",
        "OCR*": "OCR_star",
        "s'p": "sp_kPa",
        "s'0 ": "Confining_Pressure_kPa",
        "GS ": "GS",
        "g": "Shear_Strain_pct",
        "G": "Shear_Modulus_kPa",
        "D": "Damping_Ratio_pct"
    }

    cols_to_use = [col for col in meta_cols.keys() if col in raw_df.columns]
    df = raw_df[cols_to_use].rename(columns=meta_cols)

    specimen_metadata_cols = [
        "No", "Sample", "Soil_Type", "Density_Mg_m3", "Void_Ratio", 
        "PI_pct", "LL_pct", "Water_Content_pct", "OCR_star", "sp_kPa",
        "Confining_Pressure_kPa", "GS"
    ]
    df[specimen_metadata_cols] = df[specimen_metadata_cols].ffill()

    numeric_fields = [
        "Density_Mg_m3", "Void_Ratio", "PI_pct", "LL_pct", "Water_Content_pct",
        "OCR_star", "sp_kPa", "Confining_Pressure_kPa", "GS",
        "Shear_Strain_pct", "Shear_Modulus_kPa", "Damping_Ratio_pct"
    ]
    for col in numeric_fields:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Impute void ratio via phase relation if missing
    missing_e0_mask = (
        df["Void_Ratio"].isna() & 
        df["GS"].notna() & 
        df["Water_Content_pct"].notna() & 
        df["Density_Mg_m3"].notna() & 
        (df["Density_Mg_m3"] > 0)
    )
    df.loc[missing_e0_mask, "Void_Ratio"] = (
        df.loc[missing_e0_mask, "GS"] * 
        (1.0 + df.loc[missing_e0_mask, "Water_Content_pct"] / 100.0) / 
        df.loc[missing_e0_mask, "Density_Mg_m3"]
    ) - 1.0

    # Overconsolidation Ratio (OCR)
    calc_ocr = df["sp_kPa"] / np.maximum(df["Confining_Pressure_kPa"], 1.0)
    df["OCR"] = df["OCR_star"].combine_first(calc_ocr).fillna(1.0).clip(lower=1.0, upper=20.0)

    # Liquid Limit (LL_pct)
    df["LL_pct"] = df["LL_pct"].fillna(df["PI_pct"] + 20.0).fillna(45.0)

    # Convert Shear Modulus to MPa
    df["Shear_Modulus_MPa"] = df["Shear_Modulus_kPa"] / 1000.0

    # Specimen_ID
    df["Specimen_ID"] = df["No"].apply(
        lambda x: f"SPEC_{int(x):03d}" if pd.notna(x) else None
    )

    # Clean Soil_Type
    df["Soil_Type"] = [
        clean_soil_type(st, pi) for st, pi in zip(df["Soil_Type"], df["PI_pct"])
    ]

    # Track measured vs. back-filled damping before bfill
    df["D_is_measured"] = df["Damping_Ratio_pct"].notna()

    # Geotechnical small-strain damping plateau bfill
    df["Damping_Ratio_pct"] = df.groupby("Specimen_ID")["Damping_Ratio_pct"].bfill()

    valid_mask = (
        df["Specimen_ID"].notna() &
        df["Shear_Strain_pct"].notna() & (df["Shear_Strain_pct"] > 0) &
        df["Shear_Modulus_MPa"].notna() & (df["Shear_Modulus_MPa"] > 0) &
        df["Damping_Ratio_pct"].notna() & (df["Damping_Ratio_pct"] >= 0) &
        df["Density_Mg_m3"].notna() & (df["Density_Mg_m3"] > 0) &
        df["Void_Ratio"].notna() & (df["Void_Ratio"] > 0) &
        df["PI_pct"].notna() & (df["PI_pct"] >= 0) &
        df["LL_pct"].notna() & (df["LL_pct"] > 0) &
        df["Water_Content_pct"].notna() & (df["Water_Content_pct"] > 0) &
        df["OCR"].notna() & (df["OCR"] >= 1.0) &
        df["Confining_Pressure_kPa"].notna() & (df["Confining_Pressure_kPa"] > 0)
    )
    cleaned_df = df[valid_mask].copy()

    # Determine specimen-level Gmax & G/Gmax via shared strain-ordered helper
    cleaned_df = apply_gmax_normalization(
        cleaned_df, definition="first3_max", recompute_gmax=True, recompute_gg=True
    )

    cleaned_df["D_is_measured"] = cleaned_df["D_is_measured"].astype(bool)
    cleaned_df = cleaned_df[STANDARDIZED_SCHEMA]

    n_meas = int(cleaned_df["D_is_measured"].sum())
    n_bfill = len(cleaned_df) - n_meas
    logger.info(
        f"Extracted {len(cleaned_df)} measurement points across "
        f"{cleaned_df['Specimen_ID'].nunique()} unique RC specimens "
        f"({n_meas} measured damping points, {n_bfill} back-filled points)."
    )

    if save_csv:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cleaned_df.to_csv(output_path, index=False)
        logger.info(f"Cleaned dataset saved successfully to: {output_path}")

    return cleaned_df


def _parse_bool_column(series: pd.Series, col_name: str = "D_is_measured") -> pd.Series:
    """Safely parse boolean/string flags without treating 'False' as True."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    mapping = {
        "true": True, "1": True, "yes": True, "t": True, "y": True,
        "false": False, "0": False, "no": False, "f": False, "n": False,
    }
    parsed = []
    for v in series:
        if isinstance(v, (bool, np.bool_)):
            parsed.append(bool(v))
        elif pd.isna(v):
            raise ValueError(f"Column '{col_name}' contains missing/NaN values.")
        else:
            key = str(v).strip().lower()
            if key not in mapping:
                raise ValueError(f"Column '{col_name}' contains invalid boolean value: {v!r}")
            parsed.append(mapping[key])
    return pd.Series(parsed, index=series.index, dtype=bool)


def apply_gmax_normalization(
    df: pd.DataFrame,
    definition: str = "first3_max",
    recompute_gmax: bool = True,
    recompute_gg: bool = True,
) -> pd.DataFrame:
    """
    Shared row-order-independent specimen-level Gmax_MPa and G_Gmax normalization helper.

    Always sorts by (Specimen_ID, Shear_Strain_pct ascending, Shear_Modulus_MPa descending)
    before computing Gmax_MPa so arbitrary CSV row permutations never alter normalized targets.
    """
    def_norm = definition.strip().lower()
    if def_norm not in ("first3_max", "first_valid_reading"):
        raise ValueError(
            f"Unsupported Gmax definition '{definition}'. Use 'first3_max' or 'first_valid_reading'."
        )

    out = df.sort_values(
        by=["Specimen_ID", "Shear_Strain_pct", "Shear_Modulus_MPa"],
        ascending=[True, True, False],
        kind="mergesort",
    ).reset_index(drop=True).copy()

    if recompute_gmax or "Gmax_MPa" not in out.columns:
        if def_norm == "first3_max":
            out["Gmax_MPa"] = out.groupby("Specimen_ID")["Shear_Modulus_MPa"].transform(
                lambda s: s.iloc[:min(3, len(s))].max()
            )
        else:
            out["Gmax_MPa"] = out.groupby("Specimen_ID")["Shear_Modulus_MPa"].transform("first")

    if recompute_gg or "G_Gmax" not in out.columns:
        out["G_Gmax"] = np.clip(out["Shear_Modulus_MPa"] / out["Gmax_MPa"], 0.01, 1.0)

    return out


def _validate_and_prepare_csv_dataframe(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    """Validate CSV schema, finiteness, physical bounds, metadata consistency, and missing damping."""
    if len(df) == 0:
        raise ValueError(f"Dataset at {source_label} is empty (0 rows).")

    missing_core = [c for c in LEGACY_CORE_SCHEMA if c not in df.columns]
    if missing_core:
        raise ValueError(f"Dataset at {source_label} is missing required columns: {missing_core}")

    work = df.copy()

    # Validate Specimen_ID
    if work["Specimen_ID"].isna().any():
        raise ValueError(f"Dataset at {source_label} contains missing/NaN Specimen_ID entries.")
    work["Specimen_ID"] = work["Specimen_ID"].astype(str).str.strip()
    if (work["Specimen_ID"] == "").any():
        raise ValueError(f"Dataset at {source_label} contains empty Specimen_ID entries.")

    # Coerce and validate numeric columns
    strict_positive_cols = [
        "Density_Mg_m3",
        "Void_Ratio",
        "Confining_Pressure_kPa",
        "Shear_Strain_pct",
        "Shear_Modulus_MPa",
    ]
    non_negative_cols = ["PI_pct"]
    optional_positive_cols = ["LL_pct", "Water_Content_pct", "Gmax_MPa"]

    def _to_numeric_strict(col: str, allow_nan: bool = False) -> pd.Series:
        raw = work[col]
        if allow_nan:
            non_blank = raw.notna() & (raw.astype(str).str.strip() != "")
        else:
            non_blank = pd.Series(True, index=work.index)
        num = pd.to_numeric(raw, errors="coerce")
        bad_parse = non_blank & num.isna()
        if bad_parse.any():
            raise ValueError(
                f"Column '{col}' in {source_label} contains missing or non-numeric values."
            )
        vals = num.to_numpy(dtype=float)
        check_vals = vals[num.notna()] if allow_nan else vals
        if not np.all(np.isfinite(check_vals)):
            raise ValueError(
                f"Column '{col}' in {source_label} contains non-finite values (NaN/Inf)."
            )
        return num

    for col in strict_positive_cols:
        num = _to_numeric_strict(col, allow_nan=False)
        if (num <= 0).any():
            raise ValueError(f"Column '{col}' in {source_label} must be strictly > 0.")
        work[col] = num.astype(float)

    for col in non_negative_cols:
        num = _to_numeric_strict(col, allow_nan=False)
        if (num < 0).any():
            raise ValueError(f"Column '{col}' in {source_label} must be >= 0.")
        work[col] = num.astype(float)

    for col in optional_positive_cols:
        if col in work.columns:
            num = _to_numeric_strict(col, allow_nan=False)
            if (num <= 0).any():
                raise ValueError(f"Column '{col}' in {source_label} must be strictly > 0.")
            work[col] = num.astype(float)

    if "OCR" in work.columns:
        num_ocr = _to_numeric_strict("OCR", allow_nan=False)
        if (num_ocr < 1.0).any():
            raise ValueError(f"Column 'OCR' in {source_label} must be >= 1.0.")
        work["OCR"] = num_ocr.astype(float)

    if "G_Gmax" in work.columns:
        num_gg = _to_numeric_strict("G_Gmax", allow_nan=False)
        if ((num_gg <= 0) | (num_gg > 1.0 + 1e-6)).any():
            raise ValueError(f"Column 'G_Gmax' in {source_label} must be in (0, 1].")
        work["G_Gmax"] = num_gg.astype(float)

    # Validate Damping_Ratio_pct (allow missing values only if backfillable from larger strains)
    d_num = _to_numeric_strict("Damping_Ratio_pct", allow_nan=True)
    if (d_num.dropna() < 0).any():
        raise ValueError(f"Column 'Damping_Ratio_pct' in {source_label} must be >= 0.")
    work["Damping_Ratio_pct"] = d_num.astype(float)

    # Optional index-property fills when columns are absent from custom CSVs
    if "LL_pct" not in work.columns:
        work["LL_pct"] = work["PI_pct"] + 20.0
    if "Water_Content_pct" not in work.columns:
        work["Water_Content_pct"] = (work["Void_Ratio"] * 36.0).clip(10.0, 90.0)
    if "OCR" not in work.columns:
        work["OCR"] = 1.0

    # Clean Soil_Type consistently and verify specimen-level metadata invariants
    if work["Soil_Type"].isna().any():
        raise ValueError(f"Column 'Soil_Type' in {source_label} contains missing/NaN entries.")
    work["Soil_Type"] = [clean_soil_type(st, pi) for st, pi in zip(work["Soil_Type"], work["PI_pct"])]

    for sp, grp in work.groupby("Specimen_ID", sort=False):
        if grp["Soil_Type"].nunique() > 1:
            raise ValueError(
                f"Inconsistent Soil_Type metadata for Specimen_ID '{sp}' in {source_label}: "
                f"{sorted(grp['Soil_Type'].unique().tolist())}"
            )
        spec_numeric_meta = [
            "Density_Mg_m3",
            "Void_Ratio",
            "PI_pct",
            "LL_pct",
            "Water_Content_pct",
            "OCR",
            "Confining_Pressure_kPa",
        ]
        if "Gmax_MPa" in work.columns:
            spec_numeric_meta.append("Gmax_MPa")
        for col in spec_numeric_meta:
            vals = grp[col].to_numpy(dtype=float)
            span = float(np.max(vals) - np.min(vals))
            tol = 1e-6 * max(1.0, abs(float(np.median(vals))))
            if span > tol:
                raise ValueError(
                    f"Inconsistent specimen metadata '{col}' for Specimen_ID '{sp}' in {source_label} "
                    f"(range {np.min(vals):.6g}..{np.max(vals):.6g})."
                )

    # Track measured vs missing damping before strain-ordered backfill
    orig_d_notna = work["Damping_Ratio_pct"].notna()
    if "D_is_measured" in work.columns:
        parsed_flag = _parse_bool_column(work["D_is_measured"], col_name="D_is_measured")
        work["D_is_measured"] = parsed_flag & orig_d_notna
    else:
        work["D_is_measured"] = orig_d_notna

    # Sort deterministically by strain before damping backfill and Gmax/G_Gmax normalization
    work = apply_gmax_normalization(
        work,
        definition="first3_max",
        recompute_gmax=("Gmax_MPa" not in work.columns),
        recompute_gg=("G_Gmax" not in work.columns),
    )

    if work["Damping_Ratio_pct"].isna().any():
        work["Damping_Ratio_pct"] = work.groupby("Specimen_ID")["Damping_Ratio_pct"].bfill()
        if work["Damping_Ratio_pct"].isna().any():
            bad_specs = sorted(work.loc[work["Damping_Ratio_pct"].isna(), "Specimen_ID"].unique().tolist())
            raise ValueError(
                f"Column 'Damping_Ratio_pct' in {source_label} contains missing values for specimen(s) "
                f"{bad_specs} that cannot be backfilled from larger-strain measurements."
            )

    if "Gmax_MPa" in df.columns and "G_Gmax" in df.columns:
        expected_gg = np.clip(work["Shear_Modulus_MPa"] / work["Gmax_MPa"], 0.01, 1.0)
        if np.max(np.abs(work["G_Gmax"] - expected_gg)) > 0.02:
            raise ValueError(
                f"Provided G_Gmax values in {source_label} are inconsistent with Shear_Modulus_MPa / Gmax_MPa."
            )

    work["D_is_measured"] = work["D_is_measured"].astype(bool)
    return work[STANDARDIZED_SCHEMA]


def load_clean_data(
    data_path: str = DEFAULT_DATA_PATH,
    raw_fallback_path: str = DEFAULT_RAW_ARCHIVE_PATH,
    allow_raw_extraction: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Load and validate the cleaned dataset from CSV, or extract from the raw archive
    only when targeting the default cleaned dataset path or explicitly opted in
    (``allow_raw_extraction=True``). Refuses silent fallback/creation on missing
    custom paths (FAR-7), and enforces row-order-independent Gmax/G_Gmax computation
    and physical/metadata input validation (FAR-10).
    """
    if os.path.exists(data_path):
        raw_csv_df = pd.read_csv(data_path)
        return _validate_and_prepare_csv_dataframe(raw_csv_df, source_label=data_path)

    is_default_path = (
        os.path.normpath(os.path.abspath(data_path))
        == os.path.normpath(os.path.abspath(DEFAULT_DATA_PATH))
    )
    can_extract = bool(allow_raw_extraction) if allow_raw_extraction is not None else is_default_path
    if not can_extract:
        raise FileNotFoundError(
            f"Dataset file not found at '{data_path}'. Refusing silent fallback extraction from "
            f"'{raw_fallback_path}' for non-default/custom path."
        )

    logger.info(f"{data_path} not found. Triggering extraction from {raw_fallback_path}...")
    return extract_and_clean_italian_clays(raw_path=raw_fallback_path, output_path=data_path)


def recompute_gmax_definition(
    df: pd.DataFrame,
    definition: str = "first3_max"
) -> pd.DataFrame:
    """
    Recompute specimen-level Gmax_MPa and G_Gmax under an explicit definition:
    - 'first3_max': max Shear_Modulus_MPa among the first 3 strain-ordered readings
      (current data_loader.py convention).
    - 'first_valid_reading': Shear_Modulus_MPa at the smallest valid strain reading
      per specimen (strain-ordered iloc[0]).
    """
    return apply_gmax_normalization(
        df, definition=definition, recompute_gmax=True, recompute_gg=True
    )


def load_specimen_site_metadata(
    raw_path: str = "data/external/Italian_Clays_Archive.xlsx"
) -> pd.DataFrame:
    """
    Extract specimen-level geological site and borehole metadata from
    Italian_Clays_Archive.xlsx without modifying the standardized modeling schema.

    Returns a DataFrame indexed cleanly with one row per Specimen_ID containing:
    ['Specimen_ID', 'Site', 'Borehole', 'LAT', 'LONG', 'Test_Type'].
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Source archive not found at: {raw_path}")

    raw_df = pd.read_excel(raw_path, sheet_name="Dataset", header=1).iloc[1:].copy()
    meta_cols = ["No", "Site", "BH", "LAT", "LONG", "Test"]
    available = [c for c in meta_cols if c in raw_df.columns]
    raw_df[available] = raw_df[available].ffill()

    raw_df["No_num"] = pd.to_numeric(raw_df["No"], errors="coerce")
    raw_df = raw_df[raw_df["No_num"].notna()].copy()
    raw_df["Specimen_ID"] = raw_df["No_num"].apply(lambda x: f"SPEC_{int(x):03d}")

    if "Site" in raw_df.columns:
        raw_df["Site"] = raw_df["Site"].astype(str).apply(lambda s: " ".join(s.split()))
    else:
        raw_df["Site"] = "Unknown"

    raw_df["Borehole"] = raw_df["BH"].astype(str).str.strip() if "BH" in raw_df.columns else "Unknown"
    raw_df["LAT"] = pd.to_numeric(raw_df["LAT"], errors="coerce") if "LAT" in raw_df.columns else np.nan
    raw_df["LONG"] = pd.to_numeric(raw_df["LONG"], errors="coerce") if "LONG" in raw_df.columns else np.nan
    raw_df["Test_Type"] = raw_df["Test"].astype(str).str.strip() if "Test" in raw_df.columns else "RC"

    meta_df = (
        raw_df[["Specimen_ID", "Site", "Borehole", "LAT", "LONG", "Test_Type"]]
        .drop_duplicates(subset=["Specimen_ID"])
        .reset_index(drop=True)
    )
    return meta_df


def sha256_file(file_path: str) -> Optional[str]:
    """Compute SHA-256 hex digest for an existing file path, or None if missing."""
    if not file_path or not os.path.exists(file_path):
        return None
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dataset_hashes(
    df: pd.DataFrame,
    cleaned_data_path: Optional[str] = DEFAULT_DATA_PATH,
    raw_archive_path: Optional[str] = DEFAULT_RAW_ARCHIVE_PATH,
) -> Dict[str, Optional[str]]:
    """Compute SHA-256 hashes for raw archive, cleaned CSV, and in-memory DataFrame (FAR-8)."""
    df_bytes = pd.util.hash_pandas_object(df.reset_index(drop=True), index=True).to_numpy().tobytes()
    col_header = "|".join(str(c) for c in df.columns).encode("utf-8")
    df_hash = hashlib.sha256(col_header + b"\n" + df_bytes).hexdigest()
    return {
        "raw_archive_sha256": sha256_file(raw_archive_path) if raw_archive_path else None,
        "cleaned_csv_sha256": sha256_file(cleaned_data_path) if cleaned_data_path else None,
        "dataframe_sha256": df_hash,
    }


def collect_runtime_environment() -> Dict[str, object]:
    """Collect git status (full & code-only) and verified dependency versions including joblib."""
    libs = [
        "numpy", "pandas", "scipy", "scikit-learn", "joblib",
        "catboost", "lightgbm", "torch", "shap", "matplotlib", "openpyxl", "pytest",
    ]
    lib_versions: Dict[str, str] = {}
    for pkg in libs:
        mod_name = "sklearn" if pkg == "scikit-learn" else pkg
        try:
            mod = importlib.import_module(mod_name)
            lib_versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            lib_versions[pkg] = "not_installed"

    git_commit = "unknown"
    git_dirty: Optional[bool] = None
    code_git_dirty: Optional[bool] = None
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        code_git_dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--", "src/", "tests/", "requirements.txt", "constraints.txt"],
                text=True,
            ).strip()
        )
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "code_git_dirty": code_git_dirty,
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "library_versions": lib_versions,
    }


def build_reproducibility_metadata(
    df: pd.DataFrame,
    cleaned_data_path: Optional[str] = DEFAULT_DATA_PATH,
    raw_archive_path: Optional[str] = DEFAULT_RAW_ARCHIVE_PATH,
    seeds: Optional[Dict[str, int]] = None,
    run_config: Optional[Dict] = None,
    extra: Optional[Dict] = None,
) -> Dict:
    """Build complete reproducibility manifest containing code git state, dataset SHA-256 hashes, seeds, config, and library versions."""
    env = collect_runtime_environment()
    hashes = compute_dataset_hashes(df, cleaned_data_path=cleaned_data_path, raw_archive_path=raw_archive_path)
    default_seeds = {
        "default_random_seed": 42,
        "catboost_seed": 42,
        "lightgbm_seed": 42,
        "extratrees_seed": 42,
        "quantile_cqr_seed": 42,
        "pinn_base_seed": 42,
    }
    if seeds:
        default_seeds.update(seeds)

    default_cfg = {
        "gmax_definition": "first3_max",
        "darendeli_pa_kPa": 100.0,
        "darendeli_frequency_hz": 1.0,
        "darendeli_cycles_N": 10.0,
        "uq_alpha": 0.05,
    }
    if run_config:
        default_cfg.update(run_config)

    manifest = {
        **{k: env[k] for k in ["timestamp_utc", "git_commit", "git_dirty", "code_git_dirty", "python_version", "platform", "processor"]},
        "raw_archive_path": raw_archive_path,
        "cleaned_data_path": cleaned_data_path,
        "dataset_hashes": hashes,
        "seeds": default_seeds,
        "run_config": default_cfg,
    }
    if extra:
        manifest.update(extra)
    manifest["library_versions"] = env["library_versions"]
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract and clean Italian Clays Resonant Column archive.")
    parser.add_argument("--raw-path", type=str, default="data/external/Italian_Clays_Archive.xlsx",
                        help="Path to Italian_Clays_Archive.xlsx")
    parser.add_argument("--output-path", type=str, default="data/external/italian_clays_cleaned.csv",
                        help="Target output CSV path")
    args = parser.parse_args()

    extract_and_clean_italian_clays(raw_path=args.raw_path, output_path=args.output_path)
