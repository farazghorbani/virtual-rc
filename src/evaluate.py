"""
Evaluation and Cross-Validation Pipeline for Virtual-RC.

Runs strict GroupKFold cross-validation by Specimen_ID on the cleaned Italian clays
or user-supplied custom laboratory dataset (e.g., Sharif University lab data),
computing R2 and MAE metrics and exporting publication-grade comparison plots.
"""

import os
import argparse
import logging
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error

from src.data_loader import load_clean_data
from src.physics_baseline import DarendeliModel
from src.surrogate_rc import (
    FeatureEngineer,
    CatBoostSurrogate,
    ExtraTreesSurrogate,
    GPSurrogate
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Tuple[float, float]:
    """Calculate R2 and MAE."""
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    return r2, mae


def run_cross_validation(
    df: pd.DataFrame,
    n_splits: int = 5,
    models_to_run: List[str] = None
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    """
    Run strict GroupKFold cross-validation grouped by Specimen_ID.
    """
    if models_to_run is None:
        models_to_run = ["baseline", "catboost", "extratrees", "gpr"]

    logger.info(f"Setting up {n_splits}-fold GroupKFold by Specimen_ID across {len(df)} points...")
    groups = df["Specimen_ID"].values
    gkf = GroupKFold(n_splits=n_splits)

    feature_eng = FeatureEngineer()
    X, priors = feature_eng.transform(df)

    y_g = df["Shear_Modulus_MPa"].values
    y_d = df["Damping_Ratio_pct"].values
    strains = df["Shear_Strain_pct"].values
    spec_ids = df["Specimen_ID"].values

    # Pre-allocate out-of-fold prediction arrays
    preds = {
        "baseline": {"g": priors["G_physics"], "d": priors["D_physics"]},
        "catboost": {"g": np.zeros(len(df)), "d": np.zeros(len(df))},
        "extratrees": {"g": np.zeros(len(df)), "d": np.zeros(len(df))},
        "gpr": {
            "g": np.zeros(len(df)),
            "d": np.zeros(len(df)),
            "g_ci_lower": np.zeros(len(df)),
            "g_ci_upper": np.zeros(len(df)),
            "d_ci_lower": np.zeros(len(df)),
            "d_ci_upper": np.zeros(len(df))
        }
    }

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=groups), start=1):
        logger.info(f"Processing Fold {fold}/{n_splits}...")
        X_train, X_val = X[train_idx], X[val_idx]
        yg_train, yd_train = y_g[train_idx], y_d[train_idx]
        val_strains = strains[val_idx]
        val_specs = spec_ids[val_idx]

        if "catboost" in models_to_run:
            cb = CatBoostSurrogate(iterations=250, learning_rate=0.07, depth=6)
            cb.fit(X_train, yg_train, yd_train)
            pred_g_cb, pred_d_cb = cb.predict(X_val, strains=val_strains, specimen_ids=val_specs)
            preds["catboost"]["g"][val_idx] = pred_g_cb
            preds["catboost"]["d"][val_idx] = pred_d_cb

        if "extratrees" in models_to_run:
            et = ExtraTreesSurrogate(n_estimators=150, max_depth=12)
            et.fit(X_train, yg_train, yd_train)
            pred_g_et, pred_d_et = et.predict(X_val, strains=val_strains, specimen_ids=val_specs)
            preds["extratrees"]["g"][val_idx] = pred_g_et
            preds["extratrees"]["d"][val_idx] = pred_d_et

        if "gpr" in models_to_run:
            gp = GPSurrogate(max_train_samples=800)
            gp.fit(X_train, yg_train, yd_train)
            pred_g_gp, pred_d_gp, ci_gp = gp.predict(X_val, return_ci=True)
            preds["gpr"]["g"][val_idx] = pred_g_gp
            preds["gpr"]["d"][val_idx] = pred_d_gp
            preds["gpr"]["g_ci_lower"][val_idx] = ci_gp["g_ci_lower"]
            preds["gpr"]["g_ci_upper"][val_idx] = ci_gp["g_ci_upper"]
            preds["gpr"]["d_ci_lower"][val_idx] = ci_gp["d_ci_lower"]
            preds["gpr"]["d_ci_upper"][val_idx] = ci_gp["d_ci_upper"]

    # Compute metrics summary
    metrics_records = []
    for model_name in models_to_run:
        pred_g = preds[model_name]["g"]
        pred_d = preds[model_name]["d"]
        r2_g, mae_g = evaluate_predictions(y_g, pred_g)
        r2_d, mae_d = evaluate_predictions(y_d, pred_d)

        metrics_records.append({
            "Model": model_name.upper() if model_name != "baseline" else "Physics Baseline (Darendeli)",
            "G_R2": round(r2_g, 4),
            "G_MAE_MPa": round(mae_g, 4),
            "D_R2": round(r2_d, 4),
            "D_MAE_pct": round(mae_d, 4)
        })

    metrics_df = pd.DataFrame(metrics_records)
    return metrics_df, preds


def export_plots(
    df: pd.DataFrame,
    preds: Dict[str, Dict[str, np.ndarray]],
    output_dir: str = "results"
):
    """Generate and save publication-quality diagnostic and comparison figures."""
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    y_g = df["Shear_Modulus_MPa"].values
    y_d = df["Damping_Ratio_pct"].values

    # 1. Parity Plot for Shear Modulus G
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharex=True, sharey=True)
    models = [("baseline", "Physics Baseline (Darendeli)"), ("catboost", "CatBoost (Monotonic)"), ("gpr", "Gaussian Process Regressor")]
    max_g = max(np.max(y_g), 150) * 1.05

    for ax, (key, title) in zip(axes, models):
        pred = preds[key]["g"]
        r2, mae = evaluate_predictions(y_g, pred)
        ax.scatter(y_g, pred, alpha=0.35, edgecolors="none", s=25, c="#1f77b4")
        ax.plot([0, max_g], [0, max_g], "r--", linewidth=1.8, label="Ideal Parity 1:1")
        ax.set_title(f"{title}\n$R^2$: {r2:.4f} | MAE: {mae:.2f} MPa", fontsize=12, fontweight="bold")
        ax.set_xlabel("Experimental $G$ [MPa]", fontsize=11)
        ax.set_xlim(0, max_g)
        ax.set_ylim(0, max_g)
        ax.grid(True, linestyle=":", alpha=0.6)
        if ax == axes[0]:
            ax.set_ylabel("Predicted $G$ [MPa]", fontsize=11)
        ax.legend(loc="upper left")

    plt.suptitle("Shear Modulus $G$ Parity Across Unseen Test Specimens (GroupKFold)", fontsize=14, y=1.02)
    plt.tight_layout()
    g_parity_path = os.path.join(output_dir, "parity_plot_G.png")
    plt.savefig(g_parity_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {g_parity_path}")

    # 2. Parity Plot for Damping Ratio D
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharex=True, sharey=True)
    max_d = max(np.max(y_d), 20) * 1.05

    for ax, (key, title) in zip(axes, models):
        pred = preds[key]["d"]
        r2, mae = evaluate_predictions(y_d, pred)
        ax.scatter(y_d, pred, alpha=0.35, edgecolors="none", s=25, c="#ff7f0e")
        ax.plot([0, max_d], [0, max_d], "r--", linewidth=1.8, label="Ideal Parity 1:1")
        ax.set_title(f"{title}\n$R^2$: {r2:.4f} | MAE: {mae:.2f} %", fontsize=12, fontweight="bold")
        ax.set_xlabel("Experimental $D$ [%]", fontsize=11)
        ax.set_xlim(0, max_d)
        ax.set_ylim(0, max_d)
        ax.grid(True, linestyle=":", alpha=0.6)
        if ax == axes[0]:
            ax.set_ylabel("Predicted $D$ [%]", fontsize=11)
        ax.legend(loc="upper left")

    plt.suptitle("Damping Ratio $D$ Parity Across Unseen Test Specimens (GroupKFold)", fontsize=14, y=1.02)
    plt.tight_layout()
    d_parity_path = os.path.join(output_dir, "parity_plot_D.png")
    plt.savefig(d_parity_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {d_parity_path}")

    # 3. Dynamic Curves Comparison on Sample Unseen Test Specimens
    unique_specs = df["Specimen_ID"].unique()
    # Choose 3 diverse specimens with full curves
    selected_specs = [unique_specs[0], unique_specs[len(unique_specs) // 2], unique_specs[-1]]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for col_idx, spec in enumerate(selected_specs):
        spec_mask = (df["Specimen_ID"] == spec)
        sub_df = df[spec_mask].sort_values("Shear_Strain_pct")
        idx = sub_df.index.values

        gamma = sub_df["Shear_Strain_pct"].values
        true_g = sub_df["Shear_Modulus_MPa"].values
        true_d = sub_df["Damping_Ratio_pct"].values

        ax_g = axes[0, col_idx]
        ax_d = axes[1, col_idx]

        soil_info = f"Specimen: {spec} | {sub_df['Soil_Type'].iloc[0]}\n$\sigma'_0$={sub_df['Confining_Pressure_kPa'].iloc[0]} kPa, $e_0$={sub_df['Void_Ratio'].iloc[0]:.2f}, PI={sub_df['PI_pct'].iloc[0]:.0f}%"

        # Modulus plot
        ax_g.semilogx(gamma, true_g, "ko", markersize=6, label="Ground Truth", zorder=5)
        ax_g.semilogx(gamma, preds["baseline"]["g"][idx], "k--", alpha=0.7, label="Physics Baseline")
        ax_g.semilogx(gamma, preds["catboost"]["g"][idx], "b-", linewidth=2.0, label="CatBoost Surrogate")
        ax_g.semilogx(gamma, preds["extratrees"]["g"][idx], "g-.", linewidth=1.8, label="ExtraTrees Surrogate")
        ax_g.semilogx(gamma, preds["gpr"]["g"][idx], "m-", linewidth=1.5, label="GPR Mean")
        ax_g.fill_between(
            gamma,
            preds["gpr"]["g_ci_lower"][idx],
            preds["gpr"]["g_ci_upper"][idx],
            color="m",
            alpha=0.18,
            label="GPR 95% Conf. Interval"
        )
        ax_g.set_title(soil_info, fontsize=11)
        ax_g.set_xlabel("Shear Strain $\gamma$ [%]", fontsize=10)
        ax_g.set_ylabel("Shear Modulus $G$ [MPa]", fontsize=10)
        ax_g.grid(True, which="both", linestyle=":", alpha=0.6)
        if col_idx == 0:
            ax_g.legend(loc="upper right", fontsize=9)

        # Damping plot
        ax_d.semilogx(gamma, true_d, "ko", markersize=6, label="Ground Truth", zorder=5)
        ax_d.semilogx(gamma, preds["baseline"]["d"][idx], "k--", alpha=0.7, label="Physics Baseline")
        ax_d.semilogx(gamma, preds["catboost"]["d"][idx], "b-", linewidth=2.0, label="CatBoost Surrogate")
        ax_d.semilogx(gamma, preds["extratrees"]["d"][idx], "g-.", linewidth=1.8, label="ExtraTrees Surrogate")
        ax_d.semilogx(gamma, preds["gpr"]["d"][idx], "m-", linewidth=1.5, label="GPR Mean")
        ax_d.fill_between(
            gamma,
            preds["gpr"]["d_ci_lower"][idx],
            preds["gpr"]["d_ci_upper"][idx],
            color="m",
            alpha=0.18,
            label="GPR 95% Conf. Interval"
        )
        ax_d.set_xlabel("Shear Strain $\gamma$ [%]", fontsize=10)
        ax_d.set_ylabel("Damping Ratio $D$ [%]", fontsize=10)
        ax_d.grid(True, which="both", linestyle=":", alpha=0.6)

    plt.suptitle("Virtual-RC Dynamic Modulus Degradation & Damping Response Curves", fontsize=14, y=0.99)
    plt.tight_layout()
    curves_path = os.path.join(output_dir, "sample_curves_comparison.png")
    plt.savefig(curves_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {curves_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Physics-Guided Surrogate RC Modeling.")
    parser.add_argument("--data-path", type=str, default="data/external/italian_clays_cleaned.csv",
                        help="Path to cleaned dataset CSV")
    parser.add_argument("--custom-data", type=str, default=None,
                        help="Optional path to custom laboratory CSV dataset (e.g. data/sharif_lab_template.csv)")
    parser.add_argument("--n-splits", type=int, default=5,
                        help="Number of GroupKFold cross-validation folds")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="Directory to save evaluation plots and metrics summary")
    args = parser.parse_args()

    target_data_path = args.custom_data if args.custom_data is not None else args.data_path
    logger.info(f"Loading dynamic RC dataset from: {target_data_path}")
    df = load_clean_data(data_path=target_data_path)

    n_specimens = df["Specimen_ID"].nunique()
    logger.info(f"Dataset contains {len(df)} points from {n_specimens} distinct specimens.")
    
    n_splits = min(args.n_splits, n_specimens)
    if n_splits < args.n_splits:
        logger.warning(f"Adjusting n_splits to {n_splits} due to specimen count.")

    metrics_df, preds = run_cross_validation(df, n_splits=n_splits)

    print("\n" + "=" * 65)
    print("        VIRTUAL-RC GROUP-KFOLD CROSS-VALIDATION SUMMARY        ")
    print("=" * 65)
    print(metrics_df.to_string(index=False))
    print("=" * 65 + "\n")

    os.makedirs(args.output_dir, exist_ok=True)
    summary_csv = os.path.join(args.output_dir, "metrics_summary.csv")
    metrics_df.to_csv(summary_csv, index=False)
    logger.info(f"Saved metrics CSV to: {summary_csv}")

    summary_md = os.path.join(args.output_dir, "metrics_summary.md")
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# Virtual-RC Evaluation Summary\n\n")
        f.write(f"- **Evaluated Dataset**: `{target_data_path}`\n")
        f.write(f"- **Total Measurement Points**: {len(df)}\n")
        f.write(f"- **Specimens Count**: {n_specimens}\n")
        f.write(f"- **GroupKFold Splits**: {n_splits} (Grouped strictly by `Specimen_ID`)\n\n")
        f.write("### Cross-Validation Performance\n\n")
        try:
            f.write(metrics_df.to_markdown(index=False))
        except Exception:
            f.write("| " + " | ".join(metrics_df.columns) + " |\n")
            f.write("| " + " | ".join(["---"] * len(metrics_df.columns)) + " |\n")
            for _, row in metrics_df.iterrows():
                f.write("| " + " | ".join(str(val) for val in row.values) + " |\n")
        f.write("\n")
    logger.info(f"Saved metrics Markdown to: {summary_md}")

    export_plots(df, preds, output_dir=args.output_dir)
    logger.info(f"Evaluation complete. Results exported to: {args.output_dir}/")


if __name__ == "__main__":
    main()
