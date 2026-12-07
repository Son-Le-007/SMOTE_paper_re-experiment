from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import auc


def prepare_roc_points(group):
    """
    Prepare ROC points for AUC calculation.

    - Keep the highest TPR for duplicate FPR values.
    - Add the paper's extrapolated endpoint (1, 1).
    - Sort points by increasing FPR.

    The raw-data operating point must already exist in group.
    """
    points = group[["FPR", "TPR"]].copy()
    points.columns = ["fpr", "tpr"]

    if points.empty:
        raise ValueError("ROC group contains no operating points.")

    if not np.isfinite(points.to_numpy()).all():
        raise ValueError("ROC points contain NaN or infinite values.")

    if not points["fpr"].between(0, 1).all():
        raise ValueError("FPR values must be between 0 and 1.")

    if not points["tpr"].between(0, 1).all():
        raise ValueError("TPR values must be between 0 and 1.")

    # Add the extrapolated endpoint required by the paper.
    points = pd.concat([
        points,
        pd.DataFrame({"fpr": [1.0], "tpr": [1.0]})
    ], ignore_index=True)

    # Keep the highest TPR for each FPR.
    points = (
        points.groupby("fpr", as_index=False)["tpr"]
        .max()
        .sort_values("fpr")
    )

    return points["fpr"].to_numpy(), points["tpr"].to_numpy()


def roc_convex_hull(fpr, tpr):
    """
    Calculate the upper convex hull of ROC operating points.

    Points must be sorted by increasing FPR.
    """
    points = np.column_stack((fpr, tpr))

    # Remove duplicate coordinates.
    points = np.unique(points, axis=0)

    # Sort by FPR, then TPR.
    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    hull = []

    for point in points:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]

            cross = (
                (b[0] - a[0]) * (point[1] - b[1])
                - (b[1] - a[1]) * (point[0] - b[0])
            )

            # Remove points that do not belong to the upper hull.
            if cross >= 0:
                hull.pop()
            else:
                break

        hull.append(point)

    hull = np.asarray(hull)

    return hull[:, 0], hull[:, 1]


def get_strategy_label(smote_pct):
    if smote_pct == 0:
        return "Under-C4.5"

    return f"{smote_pct}% SMOTE-C4.5"


def plot_roc_figure(results, smote_levels, output_path, title):
    """
    Plot selected ROC curves and one shared convex hull.

    smote_levels:
        [0, 400] for Figure 1.
        [0, 100, 200, 300, 400, 500] for Figure 2.
    """
    curve_data = []
    all_fpr = []
    all_tpr = []

    for smote_pct in smote_levels:
        group = results[
            results["smote_percentage"] == smote_pct
        ]

        if group.empty:
            raise ValueError(
                f"Missing results for SMOTE {smote_pct}%."
            )

        fpr, tpr = prepare_roc_points(group)

        roc_auc = auc(fpr, tpr)

        curve_data.append({
            "smote_percentage": smote_pct,
            "label": get_strategy_label(smote_pct),
            "fpr": fpr,
            "tpr": tpr,
            "auc": roc_auc
        })

        all_fpr.extend(fpr)
        all_tpr.extend(tpr)

    # One shared ROC convex hull for all selected strategies.
    hull_fpr, hull_tpr = roc_convex_hull(
        np.asarray(all_fpr),
        np.asarray(all_tpr)
    )

    plt.figure(figsize=(8, 6))

    for curve in curve_data:
        plt.plot(
            curve["fpr"],
            curve["tpr"],
            marker="o",
            markersize=4,
            linestyle="--",
            alpha=0.75,
            label=(
                f'{curve["label"]} '
                f'(AUC={curve["auc"]:.4f})'
            )
        )

    # Plot the shared convex hull only once.
    plt.plot(
        hull_fpr,
        hull_tpr,
        color="black",
        marker="o",
        markersize=5,
        linewidth=2,
        linestyle="-",
        label="ROC Convex Hull"
    )

    # Random classifier reference.
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle=":",
        color="gray",
        label="Random"
    )

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    return hull_fpr, hull_tpr


def plot_auc_comparison(auc_df, output_path):
    """
    Compare ROC AUC across sampling strategies.
    Use a zoomed y-axis to make small differences visible.
    """
    labels = [
        get_strategy_label(x)
        for x in auc_df["smote_percentage"]
    ]

    values = auc_df["ROC_AUC"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(labels, values)

    # Zoom the y-axis around the observed AUC values.
    value_range = values.max() - values.min()
    padding = max(0.002, value_range * 0.25)

    lower = max(0, values.min() - padding)
    upper = min(1, values.max() + padding)

    ax.set_ylim(lower, upper)

    ax.set_ylabel("ROC AUC (zoomed y-axis)")
    ax.set_title("ROC AUC Comparison - Mammography")

    # Display exact values above bars.
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_results(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required_columns = {
        "smote_percentage",
        "undersampling_percentage",
        "FPR",
        "TPR"
    }

    missing = required_columns - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    results = results.copy()

    # Save original operating points before ROC processing.
    results.to_csv(
        output_dir / "roc_points.csv",
        index=False
    )

    available_levels = sorted(
        results["smote_percentage"].unique()
    )

    if 0 not in available_levels:
        raise ValueError("Under-C4.5 results are missing.")

    if 400 not in available_levels:
        raise ValueError("400% SMOTE results are missing.")

    # Figure 1: Reproduction of the C4.5 comparison in Figure 17.
    plot_roc_figure(
        results=results,
        smote_levels=[0, 400],
        output_path=output_dir / "roc_reproduction.png",
        title="Mammography ROC - Under-C4.5 vs 400% SMOTE-C4.5"
    )

    # Figure 2: Extended comparison across all SMOTE levels.
    plot_roc_figure(
        results=results,
        smote_levels=available_levels,
        output_path=output_dir / "roc_extended.png",
        title="Mammography ROC - Extended SMOTE Comparison"
    )

    # Calculate ROC AUC for each individual strategy.
    strategy_auc = []

    for smote_pct in available_levels:
        group = results[
            results["smote_percentage"] == smote_pct
        ]

        fpr, tpr = prepare_roc_points(group)

        strategy_auc.append({
            "smote_percentage": smote_pct,
            "ROC_AUC": auc(fpr, tpr)
        })

    auc_df = pd.DataFrame(strategy_auc)

    # Save the per-strategy AUC table.
    auc_df.to_csv(
        output_dir / "strategy_auc.csv",
        index=False
    )

    # Plot AUC comparison.
    plot_auc_comparison(
        auc_df,
        output_dir / "auc_comparison.png"
    )

    return auc_df
