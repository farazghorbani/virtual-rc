"""
Evaluation and Cross-Validation Pipeline for Virtual-RC (Solution 1: Normalized G/Gmax).

Runs strict GroupKFold cross-validation by Specimen_ID on the cleaned Italian clays
or user-supplied custom laboratory dataset (e.g., Sharif University lab data),
evaluating:
1. Normalized Modulus Reduction G/Gmax in (0, 1]
2. Material Damping Ratio D [%]
3. Field Vs / Bender-Element Anchored Shear Modulus G_anchored = (G/Gmax)_pred * Gmax [MPa]
and exporting publication-grade comparison plots with Conformal Prediction 95% Confidence Intervals.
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
from src.surrogate_rc import (
    FeatureEngineer,
    CatBoostSurrogate,
    LightGBMSurrogate,
    ExtraTreesSurrogate,
    GPSurrogate,
    PhysicsEnsembleSurrogate,
    ConformalPredictor
)
from src.pinn_rc import MonoPINNSurrogate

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
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]], ConformalPredictor]:
    """
    Run strict GroupKFold cross-validation grouped by Specimen_ID.
    """
    if models_to_run is None:
        models_to_run = ["baseline", "catboost", "lightgbm", "extratrees", "gpr", "pinn", "ensemble"]

    logger.info(f"Setting up {n_splits}-fold GroupKFold by Specimen_ID across {len(df)} points...")
    groups = df["Specimen_ID"].values
    gkf = GroupKFold(n_splits=n_splits)

    feature_eng = FeatureEngineer()
    X, priors = feature_eng.transform(df)

    y_gg = df["G_Gmax"].values
    y_d = df["Damping_Ratio_pct"].values
    y_g = df["Shear_Modulus_MPa"].values
    gmax = df["Gmax_MPa"].values
    strains = df["Shear_Strain_pct"].values
    spec_ids = df["Specimen_ID"].values

    gg_dar = priors["G_Gmax_darendeli"]
    d_dar = priors["D_darendeli"]

    # Target residuals
    y_res_gg = y_gg - gg_dar
    y_res_d = y_d - d_dar

    # Pre-allocate prediction arrays
    preds = {
        "baseline": {
            "gg": gg_dar,
            "d": d_dar,
            "g_anchored": gg_dar * gmax
        },
        "catboost": {"gg": np.zeros(len(df)), "d": np.zeros(len(df)), "g_anchored": np.zeros(len(df))},
        "lightgbm": {"gg": np.zeros(len(df)), "d": np.zeros(len(df)), "g_anchored": np.zeros(len(df))},
        "extratrees": {"gg": np.zeros(len(df)), "d": np.zeros(len(df)), "g_anchored": np.zeros(len(df))},
        "gpr": {
            "gg": np.zeros(len(df)),
            "d": np.zeros(len(df)),
            "g_anchored": np.zeros(len(df)),
            "gg_ci_lower": np.zeros(len(df)),
            "gg_ci_upper": np.zeros(len(df)),
            "d_ci_lower": np.zeros(len(df)),
            "d_ci_upper": np.zeros(len(df))
        },
        "pinn": {
            "gg": np.zeros(len(df)),
            "d": np.zeros(len(df)),
            "g_anchored": np.zeros(len(df))
        },
        "ensemble": {
            "gg": np.zeros(len(df)),
            "d": np.zeros(len(df)),
            "g_anchored": np.zeros(len(df)),
            "gg_ci_lower": np.zeros(len(df)),
            "gg_ci_upper": np.zeros(len(df)),
            "d_ci_lower": np.zeros(len(df)),
            "d_ci_upper": np.zeros(len(df))
        }
    }

    gamma_idx = feature_eng.gamma_feature_idx
    n_features = len(feature_eng.feature_names)

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=groups), start=1):
        logger.info(f"Processing Fold {fold}/{n_splits}...")
        X_train, X_val = X[train_idx], X[val_idx]
        y_res_gg_train = y_res_gg[train_idx]
        y_res_d_train = y_res_d[train_idx]

        val_gg_dar = gg_dar[val_idx]
        val_d_dar = d_dar[val_idx]
        val_gmax = gmax[val_idx]
        val_strains = strains[val_idx]
        val_specs = spec_ids[val_idx]

        if "catboost" in models_to_run:
            cb = CatBoostSurrogate(iterations=350, learning_rate=0.06, depth=6, gamma_feature_idx=gamma_idx)
            cb.fit(X_train, y_res_gg_train, y_res_d_train)
            pred_gg_cb, pred_d_cb = cb.predict(X_val, val_gg_dar, val_d_dar, strains=val_strains, specimen_ids=val_specs)
            preds["catboost"]["gg"][val_idx] = pred_gg_cb
            preds["catboost"]["d"][val_idx] = pred_d_cb
            preds["catboost"]["g_anchored"][val_idx] = pred_gg_cb * val_gmax

        if "lightgbm" in models_to_run:
            lgbm = LightGBMSurrogate(n_estimators=250, learning_rate=0.06, max_depth=6, gamma_feature_idx=gamma_idx, n_features=n_features)
            lgbm.fit(X_train, y_res_gg_train, y_res_d_train)
            pred_gg_lgb, pred_d_lgb = lgbm.predict(X_val, val_gg_dar, val_d_dar, strains=val_strains, specimen_ids=val_specs)
            preds["lightgbm"]["gg"][val_idx] = pred_gg_lgb
            preds["lightgbm"]["d"][val_idx] = pred_d_lgb
            preds["lightgbm"]["g_anchored"][val_idx] = pred_gg_lgb * val_gmax

        if "extratrees" in models_to_run:
            et = ExtraTreesSurrogate(n_estimators=200, max_depth=14, min_samples_split=4)
            et.fit(X_train, y_res_gg_train, y_res_d_train)
            pred_gg_et, pred_d_et = et.predict(X_val, val_gg_dar, val_d_dar, strains=val_strains, specimen_ids=val_specs)
            preds["extratrees"]["gg"][val_idx] = pred_gg_et
            preds["extratrees"]["d"][val_idx] = pred_d_et
            preds["extratrees"]["g_anchored"][val_idx] = pred_gg_et * val_gmax

        if "gpr" in models_to_run:
            gp = GPSurrogate(max_train_samples=750)
            gp.fit(X_train, y_res_gg_train, y_res_d_train)
            pred_gg_gp, pred_d_gp, ci_gp = gp.predict(X_val, val_gg_dar, val_d_dar, return_ci=True)
            preds["gpr"]["gg"][val_idx] = pred_gg_gp
            preds["gpr"]["d"][val_idx] = pred_d_gp
            preds["gpr"]["g_anchored"][val_idx] = pred_gg_gp * val_gmax
            preds["gpr"]["gg_ci_lower"][val_idx] = ci_gp["gg_ci_lower"]
            preds["gpr"]["gg_ci_upper"][val_idx] = ci_gp["gg_ci_upper"]
            preds["gpr"]["d_ci_lower"][val_idx] = ci_gp["d_ci_lower"]
            preds["gpr"]["d_ci_upper"][val_idx] = ci_gp["d_ci_upper"]

        if "pinn" in models_to_run:
            pinn = MonoPINNSurrogate(
                hidden_dim=64,
                num_layers=3,
                lr=2e-3,
                epochs=350,
                batch_size=64,
                seed=42 + fold
            )
            pinn.fit(X_train, y_gg[train_idx], y_d[train_idx], strains=strains[train_idx])
            pred_gg_pinn, pred_d_pinn = pinn.predict(X_val, strains=val_strains)
            preds["pinn"]["gg"][val_idx] = pred_gg_pinn
            preds["pinn"]["d"][val_idx] = pred_d_pinn
            preds["pinn"]["g_anchored"][val_idx] = pred_gg_pinn * val_gmax

        if "ensemble" in models_to_run:
            # Weighted ensemble combination
            gg_ens = 0.40 * preds["catboost"]["gg"][val_idx] + 0.35 * preds["extratrees"]["gg"][val_idx] + 0.25 * preds["lightgbm"]["gg"][val_idx]
            d_ens = 0.40 * preds["catboost"]["d"][val_idx] + 0.35 * preds["extratrees"]["d"][val_idx] + 0.25 * preds["lightgbm"]["d"][val_idx]

            # Re-enforce strict curve monotonicity per specimen
            for spec in np.unique(val_specs):
                s_idx = np.where(val_specs == spec)[0]
                order = np.argsort(val_strains[s_idx])
                rev = np.argsort(order)
                gg_ens[s_idx] = np.clip(np.minimum.accumulate(gg_ens[s_idx][order])[rev], 0.01, 1.0)
                d_ens[s_idx] = np.maximum.accumulate(d_ens[s_idx][order])[rev]

            preds["ensemble"]["gg"][val_idx] = gg_ens
            preds["ensemble"]["d"][val_idx] = d_ens
            preds["ensemble"]["g_anchored"][val_idx] = gg_ens * val_gmax

    # Conformal Prediction Calibration on out-of-fold predictions
    conformal = ConformalPredictor(alpha=0.05)
    conformal.calibrate(
        y_gg_true=y_gg,
        y_gg_pred=preds["ensemble"]["gg"],
        y_d_true=y_d,
        y_d_pred=preds["ensemble"]["d"]
    )
    ci_ens = conformal.predict_intervals(preds["ensemble"]["gg"], preds["ensemble"]["d"])
    preds["ensemble"]["gg_ci_lower"] = ci_ens["gg_ci_lower"]
    preds["ensemble"]["gg_ci_upper"] = ci_ens["gg_ci_upper"]
    preds["ensemble"]["d_ci_lower"] = ci_ens["d_ci_lower"]
    preds["ensemble"]["d_ci_upper"] = ci_ens["d_ci_upper"]

    cov_gg = np.mean((y_gg >= ci_ens["gg_ci_lower"]) & (y_gg <= ci_ens["gg_ci_upper"])) * 100.0
    cov_d = np.mean((y_d >= ci_ens["d_ci_lower"]) & (y_d <= ci_ens["d_ci_upper"])) * 100.0
    logger.info(f"Conformal Prediction 95% Coverage: G/Gmax = {cov_gg:.2f}%, D = {cov_d:.2f}%")

    # Compute metrics summary
    metrics_records = []
    for model_name in models_to_run:
        pred_gg = preds[model_name]["gg"]
        pred_d = preds[model_name]["d"]
        pred_g_anchored = preds[model_name]["g_anchored"]

        r2_gg, mae_gg = evaluate_predictions(y_gg, pred_gg)
        r2_d, mae_d = evaluate_predictions(y_d, pred_d)
        r2_ga, mae_ga = evaluate_predictions(y_g, pred_g_anchored)

        label_map = {
            "baseline": "Physics Baseline (Darendeli)",
            "catboost": "CatBoost (Monotonic)",
            "lightgbm": "LightGBM (Monotonic)",
            "extratrees": "ExtraTrees (Isotonic)",
            "gpr": "Gaussian Process Regressor (GPR)",
            "pinn": "MONO-PINN (PyTorch)",
            "ensemble": "Physics-Constrained Ensemble"
        }

        metrics_records.append({
            "Model": label_map.get(model_name, model_name.upper()),
            "G_Gmax_R2": round(r2_gg, 4),
            "G_Gmax_MAE": round(mae_gg, 4),
            "D_R2": round(r2_d, 4),
            "D_MAE_pct": round(mae_d, 4),
            "G_Anchored_R2": round(r2_ga, 4),
            "G_Anchored_MAE_MPa": round(mae_ga, 4)
        })

    metrics_df = pd.DataFrame(metrics_records)
    return metrics_df, preds, conformal


def export_plots(
    df: pd.DataFrame,
    preds: Dict[str, Dict[str, np.ndarray]],
    output_dir: str = "results"
):
    """Generate and save publication-quality diagnostic and comparison figures."""
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    y_gg = df["G_Gmax"].values
    y_d = df["Damping_Ratio_pct"].values
    y_g = df["Shear_Modulus_MPa"].values

    models = [
        ("baseline", "Physics Baseline (Darendeli)"),
        ("catboost", "CatBoost (Monotonic)"),
        ("pinn", "MONO-PINN (PyTorch)"),
        ("extratrees", "ExtraTrees (Isotonic)"),
        ("ensemble", "Physics-Constrained Ensemble")
    ]

    # 1. Parity Plot for Normalized Modulus Reduction G/Gmax (5 Panels)
    fig, axes = plt.subplots(1, 5, figsize=(26, 5.2), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes, models):
        pred = preds[key]["gg"]
        r2, mae = evaluate_predictions(y_gg, pred)
        color = "#2ca02c" if key == "ensemble" else ("#d95f02" if key == "pinn" else "#1f77b4")
        ax.scatter(y_gg, pred, alpha=0.35, edgecolors="none", s=22, c=color)
        ax.plot([0, 1.0], [0, 1.0], "r--", linewidth=1.8, label="Ideal 1:1")
        ax.set_title(f"{title}\n$R^2$: {r2:.4f} | MAE: {mae:.4f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Experimental $G/G_{\\max}$ [-]", fontsize=11)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle=":", alpha=0.6)
        if ax == axes[0]:
            ax.set_ylabel("Predicted $G/G_{\\max}$ [-]", fontsize=11)
        ax.legend(loc="upper left", fontsize=8.5)

    plt.suptitle("Normalized Modulus Reduction $G/G_{\\max}$ Parity Across Unseen Test Specimens (GroupKFold)", fontsize=13, y=1.02)
    plt.tight_layout()
    gg_parity_path = os.path.join(output_dir, "parity_plot_G_Gmax.png")
    plt.savefig(gg_parity_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {gg_parity_path}")

    # 2. Parity Plot for Material Damping Ratio D (5 Panels)
    fig, axes = plt.subplots(1, 5, figsize=(26, 5.2), sharex=True, sharey=True)
    max_d = max(np.max(y_d), 20) * 1.05
    for ax, (key, title) in zip(axes, models):
        pred = preds[key]["d"]
        r2, mae = evaluate_predictions(y_d, pred)
        color = "#2ca02c" if key == "ensemble" else ("#d95f02" if key == "pinn" else "#ff7f0e")
        ax.scatter(y_d, pred, alpha=0.35, edgecolors="none", s=22, c=color)
        ax.plot([0, max_d], [0, max_d], "r--", linewidth=1.8, label="Ideal 1:1")
        ax.set_title(f"{title}\n$R^2$: {r2:.4f} | MAE: {mae:.2f} %", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Experimental $D$ [%]", fontsize=11)
        ax.set_xlim(0, max_d)
        ax.set_ylim(0, max_d)
        ax.grid(True, linestyle=":", alpha=0.6)
        if ax == axes[0]:
            ax.set_ylabel("Predicted $D$ [%]", fontsize=11)
        ax.legend(loc="upper left", fontsize=8.5)

    plt.suptitle("Material Damping Ratio $D$ Parity Across Unseen Test Specimens (GroupKFold)", fontsize=13, y=1.02)
    plt.tight_layout()
    d_parity_path = os.path.join(output_dir, "parity_plot_D.png")
    plt.savefig(d_parity_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {d_parity_path}")

    # 3. Parity Plot for Anchored Shear Modulus G = (G/Gmax)_pred * Gmax (5 Panels)
    fig, axes = plt.subplots(1, 5, figsize=(26, 5.2), sharex=True, sharey=True)
    max_g = max(np.max(y_g), 150) * 1.05
    for ax, (key, title) in zip(axes, models):
        pred = preds[key]["g_anchored"]
        r2, mae = evaluate_predictions(y_g, pred)
        color = "#2ca02c" if key == "ensemble" else ("#d95f02" if key == "pinn" else "#9467bd")
        ax.scatter(y_g, pred, alpha=0.35, edgecolors="none", s=22, c=color)
        ax.plot([0, max_g], [0, max_g], "r--", linewidth=1.8, label="Ideal 1:1")
        ax.set_title(f"{title}\n$R^2$: {r2:.4f} | MAE: {mae:.2f} MPa", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Experimental $G$ [MPa]", fontsize=11)
        ax.set_xlim(0, max_g)
        ax.set_ylim(0, max_g)
        ax.grid(True, linestyle=":", alpha=0.6)
        if ax == axes[0]:
            ax.set_ylabel("Anchored $G$ [MPa]", fontsize=11)
        ax.legend(loc="upper left", fontsize=8.5)

    plt.suptitle("Field $V_s$ / Bender-Element Anchored Modulus $G = (G/G_{\\max}) \\times G_{\\max}$ Parity", fontsize=13, y=1.02)
    plt.tight_layout()
    ga_parity_path = os.path.join(output_dir, "parity_plot_G_anchored.png")
    plt.savefig(ga_parity_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {ga_parity_path}")

    # 4. Multi-Specimen Normalized Dynamic Degradation Curves with Conformal 95% CI
    unique_specs = df["Specimen_ID"].unique()
    selected_specs = [unique_specs[0], unique_specs[len(unique_specs) // 2], unique_specs[-1]]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for col_idx, spec in enumerate(selected_specs):
        spec_mask = (df["Specimen_ID"] == spec)
        sub_df = df[spec_mask].sort_values("Shear_Strain_pct")
        idx = sub_df.index.values

        gamma = sub_df["Shear_Strain_pct"].values
        true_gg = sub_df["G_Gmax"].values
        true_d = sub_df["Damping_Ratio_pct"].values

        ax_g = axes[0, col_idx]
        ax_d = axes[1, col_idx]

        soil_info = (
            f"Specimen: {spec} | {sub_df['Soil_Type'].iloc[0]}\n"
            f"$\\sigma'_0$={sub_df['Confining_Pressure_kPa'].iloc[0]} kPa, "
            f"$G_{{\\max}}$={sub_df['Gmax_MPa'].iloc[0]:.1f} MPa, "
            f"PI={sub_df['PI_pct'].iloc[0]:.0f}%"
        )

        # Normalized modulus reduction curve G/Gmax
        ax_g.semilogx(gamma, true_gg, "ko", markersize=6, label="Ground Truth", zorder=6)
        ax_g.semilogx(gamma, preds["baseline"]["gg"][idx], "k--", alpha=0.7, label="Physics Baseline")
        ax_g.semilogx(gamma, preds["catboost"]["gg"][idx], "b:", linewidth=1.4, label="CatBoost")
        ax_g.semilogx(gamma, preds["extratrees"]["gg"][idx], "m-.", linewidth=1.4, label="ExtraTrees")
        ax_g.semilogx(gamma, preds["pinn"]["gg"][idx], color="#d95f02", linestyle="-.", linewidth=1.8, label="MONO-PINN (PyTorch)", zorder=4)
        ax_g.semilogx(gamma, preds["ensemble"]["gg"][idx], "forestgreen", linewidth=2.2, label="Physics Ensemble", zorder=5)
        ax_g.fill_between(
            gamma,
            preds["ensemble"]["gg_ci_lower"][idx],
            preds["ensemble"]["gg_ci_upper"][idx],
            color="forestgreen",
            alpha=0.18,
            label="Conformal 95% Conf. Interval"
        )
        ax_g.set_title(soil_info, fontsize=11)
        ax_g.set_xlabel(r"Shear Strain $\gamma$ [%]", fontsize=10)
        ax_g.set_ylabel(r"Normalized Modulus Reduction $G/G_{\max}$ [-]", fontsize=10)
        ax_g.set_ylim(-0.02, 1.08)
        ax_g.grid(True, which="both", linestyle=":", alpha=0.6)
        if col_idx == 0:
            ax_g.legend(loc="lower left", fontsize=8.0)

        # Damping curve D [%]
        ax_d.semilogx(gamma, true_d, "ko", markersize=6, label="Ground Truth", zorder=6)
        ax_d.semilogx(gamma, preds["baseline"]["d"][idx], "k--", alpha=0.7, label="Physics Baseline")
        ax_d.semilogx(gamma, preds["catboost"]["d"][idx], "b:", linewidth=1.4, label="CatBoost")
        ax_d.semilogx(gamma, preds["extratrees"]["d"][idx], "m-.", linewidth=1.4, label="ExtraTrees")
        ax_d.semilogx(gamma, preds["pinn"]["d"][idx], color="#d95f02", linestyle="-.", linewidth=1.8, label="MONO-PINN (PyTorch)", zorder=4)
        ax_d.semilogx(gamma, preds["ensemble"]["d"][idx], "forestgreen", linewidth=2.2, label="Physics Ensemble", zorder=5)
        ax_d.fill_between(
            gamma,
            preds["ensemble"]["d_ci_lower"][idx],
            preds["ensemble"]["d_ci_upper"][idx],
            color="forestgreen",
            alpha=0.18,
            label="Conformal 95% Conf. Interval"
        )
        ax_d.set_xlabel(r"Shear Strain $\gamma$ [%]", fontsize=10)
        ax_d.set_ylabel(r"Damping Ratio $D$ [%]", fontsize=10)
        ax_d.grid(True, which="both", linestyle=":", alpha=0.6)

    plt.suptitle("Virtual-RC Normalized Modulus Reduction $G/G_{\\max}$ and Damping Response Curves", fontsize=13, y=0.99)
    plt.tight_layout()
    curves_path = os.path.join(output_dir, "sample_curves_comparison.png")
    plt.savefig(curves_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {curves_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Physics-Guided Normalized Surrogate RC Modeling (Solution 1).")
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

    metrics_df, preds, conformal = run_cross_validation(df, n_splits=n_splits)

    print("\n" + "=" * 90)
    print("        VIRTUAL-RC GROUP-KFOLD NORMALIZED SURROGATE SUMMARY (SOLUTION 1)        ")
    print("=" * 90)
    print(metrics_df.to_string(index=False))
    print("=" * 90 + "\n")

    os.makedirs(args.output_dir, exist_ok=True)
    summary_csv = os.path.join(args.output_dir, "metrics_summary.csv")
    metrics_df.to_csv(summary_csv, index=False)
    logger.info(f"Saved metrics CSV to: {summary_csv}")

    summary_md = os.path.join(args.output_dir, "metrics_summary.md")
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# Virtual-RC Solution 1: Normalized Dynamic Modeling Summary\n\n")
        f.write(f"- **Evaluated Dataset**: `{target_data_path}`\n")
        f.write(f"- **Total Measurement Points**: {len(df)}\n")
        f.write(f"- **Specimens Count**: {n_specimens}\n")
        f.write(f"- **GroupKFold Splits**: {n_splits} (Grouped strictly by `Specimen_ID`)\n")
        f.write(f"- **Conformal 95% Quantiles**: $\\Delta(G/G_{{\\max}}) = {conformal.q_gg:.4f}$, $\\Delta D = {conformal.q_d:.2f}\\%$\n\n")
        f.write("### Cross-Validation Performance\n\n")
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
