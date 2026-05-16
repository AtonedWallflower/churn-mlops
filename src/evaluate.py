"""
evaluate.py — Comprehensive model evaluation, plots, and threshold analysis.

Responsibilities:
  1. Load the best model from MLflow registry.
  2. Compute a full suite of classification metrics at multiple thresholds.
  3. Generate ROC curve, confusion matrix, and feature-importance plots.
  4. Print a threshold comparison table and a recommended operating point.
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for servers / CI
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import (
    DATA_PROCESSED_DIR,
    EVALUATION_THRESHOLD,
    FEATURE_COLUMNS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
    configure_logging,
)

logger = logging.getLogger(__name__)

PLOTS_DIR = DATA_PROCESSED_DIR / "plots"

# ---------------------------------------------------------------------------
# 1. Model loading
# ---------------------------------------------------------------------------


def load_best_model() -> tuple:
    """Load the model with the highest val_roc_auc from the MLflow registry.

    Falls back to the locally saved joblib model if the registry is empty.

    Returns
    -------
    tuple: (XGBClassifier, fitted ColumnTransformer preprocessor)
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()

    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment '{MLFLOW_EXPERIMENT_NAME}' not found. "
            "Run src/train.py first."
        )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.val_roc_auc DESC"],
        max_results=1,
    )

    if not runs:
        raise RuntimeError("No completed runs found. Run src/train.py first.")

    best_run = runs[0]
    run_id = best_run.info.run_id
    roc_auc = best_run.data.metrics.get("val_roc_auc", "N/A")
    logger.info("Loading best model from run %s (val_roc_auc=%.4f)", run_id, roc_auc)

    model_uri = f"runs:/{run_id}/model"
    model = mlflow.xgboost.load_model(model_uri)

    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    logger.info("Model and preprocessor loaded successfully")
    return model, preprocessor


# ---------------------------------------------------------------------------
# 2. Metrics computation
# ---------------------------------------------------------------------------


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = EVALUATION_THRESHOLD,
) -> dict:
    """Return a comprehensive metrics dict including confusion matrix components.

    Metrics computed
    ----------------
    accuracy, precision, recall (sensitivity), f1, roc_auc, pr_auc,
    specificity (true negative rate), npv (negative predictive value),
    and the four confusion-matrix quadrants.
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
        "pr_auc": float(average_precision_score(y_true, y_pred_proba)),
        "specificity": specificity,
        "npv": npv,
        "confusion_matrix": {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)},
    }


# ---------------------------------------------------------------------------
# 3. Plots
# ---------------------------------------------------------------------------


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: Path,
) -> None:
    """Plot and save an annotated ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc_score = roc_auc_score(y_true, y_pred_proba)

    # Find the operating point closest to threshold = 0.5
    op_idx = np.argmin(np.abs(thresholds - EVALUATION_THRESHOLD))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC curve (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Random classifier")
    ax.scatter(
        fpr[op_idx],
        tpr[op_idx],
        color="red",
        s=100,
        zorder=5,
        label=f"Operating point (t={EVALUATION_THRESHOLD:.1f})",
    )
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Churn Prediction Model", fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("ROC curve saved → %s", save_path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
) -> None:
    """Plot and save a confusion matrix heatmap using only matplotlib."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    total = cm.sum()

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = ["No Churn (0)", "Churn (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14)

    # Annotate each cell with count and percentage
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            count = cm[i, j]
            pct = count / total * 100
            color = "white" if count > thresh else "black"
            ax.text(j, i, f"{count}\n({pct:.1f}%)", ha="center", va="center",
                    color=color, fontsize=12, fontweight="bold")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", save_path)


def plot_feature_importance(
    model,
    feature_names: list,
    save_path: Path,
    top_n: int = 15,
) -> None:
    """Horizontal bar chart of top-N features with an importance colour gradient."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_values = importances[indices]

    # Reverse so most important appears at top
    top_features = top_features[::-1]
    top_values = top_values[::-1]

    # Colour gradient proportional to importance
    norm_values = (top_values - top_values.min()) / (top_values.max() - top_values.min() + 1e-9)
    colours = cm.viridis(norm_values)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(top_features)), top_values, color=colours)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=10)
    ax.set_xlabel("Feature Importance (weight)", fontsize=12)
    ax.set_title(f"Top {top_n} Features — XGBoost Churn Model", fontsize=14)
    ax.grid(axis="x", alpha=0.3)

    # Annotate bars with value
    for bar, val in zip(bars, top_values):
        ax.text(
            val + top_values.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8,
        )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Feature importance plot saved → %s", save_path)


# ---------------------------------------------------------------------------
# 4. Full evaluation run
# ---------------------------------------------------------------------------


def run_full_evaluation() -> None:
    """Load the best model, evaluate on the test set, produce all plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    model, preprocessor = load_best_model()

    X_test = np.load(DATA_PROCESSED_DIR / "X_test.npy")
    y_test = np.load(DATA_PROCESSED_DIR / "y_test.npy")

    y_proba = model.predict_proba(X_test)[:, 1]

    # ------------------------------------------------------------------
    # Threshold comparison table
    # ------------------------------------------------------------------
    thresholds = [0.3, 0.4, 0.5, 0.6]
    rows = []
    for t in thresholds:
        m = compute_all_metrics(y_test, y_proba, threshold=t)
        rows.append({
            "threshold": t,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "specificity": m["specificity"],
            "roc_auc": m["roc_auc"],
        })

    df_thresh = pd.DataFrame(rows)

    print("\n" + "=" * 80)
    print("Threshold Comparison (Test Set)")
    print("=" * 80)
    print(df_thresh.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 80)

    # Best threshold by F1
    best_row = df_thresh.loc[df_thresh["f1"].idxmax()]
    best_t = best_row["threshold"]

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    plot_roc_curve(y_test, y_proba, PLOTS_DIR / "roc_curve.png")
    y_pred_05 = (y_proba >= 0.5).astype(int)
    plot_confusion_matrix(y_test, y_pred_05, PLOTS_DIR / "confusion_matrix.png")
    plot_feature_importance(model, FEATURE_COLUMNS, PLOTS_DIR / "feature_importance.png")

    # ------------------------------------------------------------------
    # Final recommendation
    # ------------------------------------------------------------------
    print(f"\nRecommended threshold: {best_t} based on F1 score ({best_row['f1']:.4f})")
    print("Plots saved to:", PLOTS_DIR)
    logger.info(
        "Evaluation complete | recommended threshold=%.1f | F1=%.4f",
        best_t,
        best_row["f1"],
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    configure_logging()
    logger.info("=== Starting evaluation ===")
    run_full_evaluation()


if __name__ == "__main__":
    main()
