"""
Data loader and extraction module for Virtual-RC.
Extracts and cleans Resonant Column test curves from the Italian Clays Archive
into a standardized tabular schema including specimen-level Gmax and normalized
modulus reduction ratio (G/Gmax).
"""

import os
import argparse
import logging
from typing import Optional
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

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

    # Sort each specimen curve monotonically by shear strain
    cleaned_df = cleaned_df.sort_values(
        by=["Specimen_ID", "Shear_Strain_pct"]
    ).reset_index(drop=True)

    # Determine specimen-level Gmax (small-strain plateau maximum at gamma <= 0.002%)
    cleaned_df["Gmax_MPa"] = cleaned_df.groupby("Specimen_ID")["Shear_Modulus_MPa"].transform(
        lambda s: s.iloc[:min(3, len(s))].max()
    )

    # Compute Normalized Modulus Reduction Ratio G/Gmax in (0, 1]
    cleaned_df["G_Gmax"] = np.clip(
        cleaned_df["Shear_Modulus_MPa"] / cleaned_df["Gmax_MPa"],
        0.01,
        1.0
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


def load_clean_data(
    data_path: str = "data/external/italian_clays_cleaned.csv",
    raw_fallback_path: str = "data/external/Italian_Clays_Archive.xlsx"
) -> pd.DataFrame:
    """
    Load the cleaned dataset from CSV if available, or extract from raw archive.
    Auto-computes Gmax_MPa and G_Gmax if loading an older template.
    """
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        missing_core = [c for c in LEGACY_CORE_SCHEMA if c not in df.columns]
        if missing_core:
            raise ValueError(f"Dataset at {data_path} is missing required columns: {missing_core}")

        if "LL_pct" not in df.columns:
            df["LL_pct"] = (df["PI_pct"] + 20.0).fillna(45.0)
        if "Water_Content_pct" not in df.columns:
            df["Water_Content_pct"] = (df["Void_Ratio"] * 36.0).clip(10.0, 90.0)
        if "OCR" not in df.columns:
            df["OCR"] = 1.0

        if "Gmax_MPa" not in df.columns:
            df["Gmax_MPa"] = df.groupby("Specimen_ID")["Shear_Modulus_MPa"].transform(
                lambda s: s.iloc[:min(3, len(s))].max()
            )
        if "G_Gmax" not in df.columns:
            df["G_Gmax"] = np.clip(df["Shear_Modulus_MPa"] / df["Gmax_MPa"], 0.01, 1.0)
        if "D_is_measured" not in df.columns:
            df["D_is_measured"] = True
        else:
            df["D_is_measured"] = df["D_is_measured"].astype(bool)

        return df[STANDARDIZED_SCHEMA]
    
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
    def_norm = definition.strip().lower()
    if def_norm not in ("first3_max", "first_valid_reading"):
        raise ValueError(
            f"Unsupported Gmax definition '{definition}'. Use 'first3_max' or 'first_valid_reading'."
        )

    out = df.sort_values(by=["Specimen_ID", "Shear_Strain_pct"]).reset_index(drop=True).copy()
    if def_norm == "first3_max":
        out["Gmax_MPa"] = out.groupby("Specimen_ID")["Shear_Modulus_MPa"].transform(
            lambda s: s.iloc[:min(3, len(s))].max()
        )
    else:
        out["Gmax_MPa"] = out.groupby("Specimen_ID")["Shear_Modulus_MPa"].transform("first")

    out["G_Gmax"] = np.clip(out["Shear_Modulus_MPa"] / out["Gmax_MPa"], 0.01, 1.0)
    return out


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract and clean Italian Clays Resonant Column archive.")
    parser.add_argument("--raw-path", type=str, default="data/external/Italian_Clays_Archive.xlsx",
                        help="Path to Italian_Clays_Archive.xlsx")
    parser.add_argument("--output-path", type=str, default="data/external/italian_clays_cleaned.csv",
                        help="Target output CSV path")
    args = parser.parse_args()

    extract_and_clean_italian_clays(raw_path=args.raw_path, output_path=args.output_path)
