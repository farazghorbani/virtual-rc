"""
Data loader and extraction module for Virtual-RC.
Extracts and cleans Resonant Column test curves from the Italian Clays Archive
into a standardized tabular format with rich geotechnical index properties.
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
    "Shear_Strain_pct",
    "Shear_Modulus_MPa",
    "Damping_Ratio_pct"
]

LEGACY_SCHEMA = [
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
    Extracts Resonant Column test curves and physical index properties
    from Italian_Clays_Archive.xlsx.
    
    Parameters
    ----------
    raw_path : str
        Path to raw Italian_Clays_Archive.xlsx.
    output_path : str
        Target output path for the cleaned CSV file.
    save_csv : bool
        Whether to save the cleaned DataFrame to output_path.
        
    Returns
    -------
    pd.DataFrame
        Cleaned dataset adhering to STANDARDIZED_SCHEMA.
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

    # Forward fill specimen-level properties across curve measurement points
    specimen_metadata_cols = [
        "No", "Sample", "Soil_Type", "Density_Mg_m3", "Void_Ratio", 
        "PI_pct", "LL_pct", "Water_Content_pct", "OCR_star", "sp_kPa",
        "Confining_Pressure_kPa", "GS"
    ]
    df[specimen_metadata_cols] = df[specimen_metadata_cols].ffill()

    # Convert numeric fields
    numeric_fields = [
        "Density_Mg_m3", "Void_Ratio", "PI_pct", "LL_pct", "Water_Content_pct",
        "OCR_star", "sp_kPa", "Confining_Pressure_kPa", "GS",
        "Shear_Strain_pct", "Shear_Modulus_kPa", "Damping_Ratio_pct"
    ]
    for col in numeric_fields:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Impute missing void ratio via geotechnical phase relation:
    # e = (Gs * (1 + w/100) / rho) - 1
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

    # Overconsolidation Ratio (OCR): combine reported OCR* with s'p / s'0, default 1.0 for NC clays
    calc_ocr = df["sp_kPa"] / np.maximum(df["Confining_Pressure_kPa"], 1.0)
    df["OCR"] = df["OCR_star"].combine_first(calc_ocr).fillna(1.0).clip(lower=1.0, upper=20.0)

    # Liquid Limit (LL_pct): if unrecorded, estimate from PI + 20 or median
    df["LL_pct"] = df["LL_pct"].fillna(df["PI_pct"] + 20.0).fillna(45.0)

    # Convert Shear Modulus from kPa to MPa
    df["Shear_Modulus_MPa"] = df["Shear_Modulus_kPa"] / 1000.0

    # Assign standardized unique Specimen_ID
    df["Specimen_ID"] = df["No"].apply(
        lambda x: f"SPEC_{int(x):03d}" if pd.notna(x) else None
    )

    # Standardize Soil_Type
    df["Soil_Type"] = [
        clean_soil_type(st, pi) for st, pi in zip(df["Soil_Type"], df["PI_pct"])
    ]

    # Geotechnical physics: small-strain damping plateau (bfill within specimen curve)
    df["Damping_Ratio_pct"] = df.groupby("Specimen_ID")["Damping_Ratio_pct"].bfill()

    # Validate physical plausibility criteria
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

    # Select final standardized schema columns
    cleaned_df = cleaned_df[STANDARDIZED_SCHEMA]

    logger.info(
        f"Extracted {len(cleaned_df)} measurement points across "
        f"{cleaned_df['Specimen_ID'].nunique()} unique RC specimens."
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
    Auto-populates missing index properties (LL_pct, Water_Content_pct, OCR)
    if loading a legacy 9-column template.
    """
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        # Check required core columns
        missing_core = [c for c in LEGACY_SCHEMA if c not in df.columns]
        if missing_core:
            raise ValueError(f"Dataset at {data_path} is missing required columns: {missing_core}")

        # Graceful auto-imputation if legacy columns absent
        if "LL_pct" not in df.columns:
            df["LL_pct"] = (df["PI_pct"] + 20.0).fillna(45.0)
        if "Water_Content_pct" not in df.columns:
            df["Water_Content_pct"] = (df["Void_Ratio"] * 36.0).clip(10.0, 90.0)
        if "OCR" not in df.columns:
            df["OCR"] = 1.0

        return df[STANDARDIZED_SCHEMA]
    
    logger.info(f"{data_path} not found. Triggering extraction from {raw_fallback_path}...")
    return extract_and_clean_italian_clays(raw_path=raw_fallback_path, output_path=data_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract and clean Italian Clays Resonant Column archive.")
    parser.add_argument("--raw-path", type=str, default="data/external/Italian_Clays_Archive.xlsx",
                        help="Path to Italian_Clays_Archive.xlsx")
    parser.add_argument("--output-path", type=str, default="data/external/italian_clays_cleaned.csv",
                        help="Target output CSV path")
    args = parser.parse_args()

    extract_and_clean_italian_clays(raw_path=args.raw_path, output_path=args.output_path)
