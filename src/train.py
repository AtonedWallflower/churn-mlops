"""
train.py — XGBoost training with full MLflow experiment tracking.

Responsibilities:
  1. Load processed data and preprocessor artefacts.
  2. Train an XGBClassifier with configurable hyperparameters.
  3. Log params, metrics, and artefacts to MLflow.
  4. Run a deterministic hyperparameter search across 5 trial configurations.
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from config import (
    DATA_PROCESSED_DIR,
    EVALUATION_THRESHOLD,
    FEATURE_COLUMNS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
    XGBOOST_DEFAULT_PARAMS,
    configure_logging,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_feature_importance(model: XGBClassifier, feature_names: list) -> pd.DataFrame:
    """Return a DataFrame of feature importances sorted descending by weight.

    'weight' counts how many times a feature is used to split across all trees.
    It is the most interpretable metric for stakeholder communication.
    """
    importances = model.feature_importances_
    df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def _metrics_at_threshold(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> dict:
    """Compute classification metrics for a given probability threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        f"accuracy_t{int(threshold * 10)}": float(accuracy_score(y_true, y_pred)),
        f"precision_t{int(threshold * 10)}": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        f"recall_t{int(threshold * 10)}": float(recall_score(y_true, y_pred, zero_division=0)),
        f"f1_t{int(threshold * 10)}": float(f1_score(y_true, y_pred, zero_division=0)),
    }


# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------


def train_model(
    params: Optional[dict] = None,
    run_name: Optional[str] = None,
) -> str:
    """Train an XGBClassifier, log everything to MLflow, persist the model.

    Parameters
    ----------
    params : dict, optional
        XGBoost parameters.  Defaults to XGBOOST_DEFAULT_PARAMS.
    run_name : str, optional
        Human-readable MLflow run name.

    Returns
    -------
    str
        MLflow run_id of the completed experiment run.
    """
    if params is None:
        params = XGBOOST_DEFAULT_PARAMS.copy()

    # ------------------------------------------------------------------
    # MLflow setup
    # ------------------------------------------------------------------
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # ------------------------------------------------------------------
    # Load processed data
    # ------------------------------------------------------------------
    logger.info("Loading processed data from %s", DATA_PROCESSED_DIR)
    X_train = np.load(DATA_PROCESSED_DIR / "X_train.npy")
    X_val = np.load(DATA_PROCESSED_DIR / "X_val.npy")
    y_train = np.load(DATA_PROCESSED_DIR / "y_train.npy")
    y_val = np.load(DATA_PROCESSED_DIR / "y_val.npy")

    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    # Derive feature names in transformer order: numerical then categorical
    feature_names = FEATURE_COLUMNS  # same order used in ColumnTransformer

    logger.info(
        "Data loaded | X_train=%s X_val=%s",
        X_train.shape,
        X_val.shape,
    )

    # ------------------------------------------------------------------
    # Training inside an MLflow run
    # ------------------------------------------------------------------
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        logger.info("MLflow run started: %s", run_id)

        # Log hyperparameters
        mlflow.log_params(params)

        # Train
        model = XGBClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        logger.info("Model training complete")

        # ------------------------------------------------------------------
        # Metrics
        # ------------------------------------------------------------------
        y_val_proba = model.predict_proba(X_val)[:, 1]

        val_roc_auc = float(roc_auc_score(y_val, y_val_proba))
        val_pr_auc = float(average_precision_score(y_val, y_val_proba))

        metrics: dict = {
            "val_roc_auc": val_roc_auc,
            "val_pr_auc": val_pr_auc,
        }

        # Threshold-specific metrics at 0.5 and 0.3
        metrics.update(_metrics_at_threshold(y_val, y_val_proba, 0.5))
        metrics.update(_metrics_at_threshold(y_val, y_val_proba, 0.3))

        mlflow.log_metrics(metrics)
        logger.info("Metrics logged: roc_auc=%.4f pr_auc=%.4f", val_roc_auc, val_pr_auc)

        # ------------------------------------------------------------------
        # Feature importance artefact
        # ------------------------------------------------------------------
        fi_df = get_feature_importance(model, feature_names)
        fi_path = DATA_PROCESSED_DIR / "feature_importance.csv"
        fi_df.to_csv(fi_path, index=False)
        mlflow.log_artifact(str(fi_path), artifact_path="evaluation")

        # ------------------------------------------------------------------
        # Persist model
        # ------------------------------------------------------------------
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_local_path = MODEL_DIR / "xgb_model.joblib"
        joblib.dump(model, model_local_path)
        logger.info("Model saved locally → %s", model_local_path)

        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name="churn_model",
        )
        logger.info("Model registered in MLflow as 'churn_model'")

        # ------------------------------------------------------------------
        # Pretty-print summary
        # ------------------------------------------------------------------
        _print_metrics_table(metrics, run_id, run_name)

    return run_id


# ---------------------------------------------------------------------------
# Hyperparameter search (deterministic grid)
# ---------------------------------------------------------------------------

TRIAL_PARAMS = [
    # Trial 1 — default baseline
    XGBOOST_DEFAULT_PARAMS.copy(),
    # Trial 2 — fewer, slower trees
    {**XGBOOST_DEFAULT_PARAMS, "n_estimators": 100, "learning_rate": 0.05},
    # Trial 3 — deeper, more trees
    {**XGBOOST_DEFAULT_PARAMS, "n_estimators": 300, "max_depth": 6},
    # Trial 4 — aggressive subsampling
    {**XGBOOST_DEFAULT_PARAMS, "n_estimators": 200, "subsample": 0.6, "colsample_bytree": 0.6},
    # Trial 5 — shallow, fast learner
    {**XGBOOST_DEFAULT_PARAMS, "n_estimators": 200, "max_depth": 3, "learning_rate": 0.2},
]

TRIAL_NAMES = [
    "trial_1_default",
    "trial_2_slow_learner",
    "trial_3_deep_trees",
    "trial_4_aggressive_subsample",
    "trial_5_shallow_fast",
]


def hyperparameter_search(n_trials: int = 5) -> str:
    """Run *n_trials* deterministic training experiments and return the best run_id.

    Trials are defined in TRIAL_PARAMS — no randomness, fully reproducible.

    Parameters
    ----------
    n_trials : int
        Number of trials to run (max = len(TRIAL_PARAMS) = 5).

    Returns
    -------
    str
        run_id of the trial with the highest val_roc_auc.
    """
    n_trials = min(n_trials, len(TRIAL_PARAMS))
    logger.info("Starting hyperparameter search: %d trials", n_trials)

    results: list[dict] = []
    for i in range(n_trials):
        trial_name = TRIAL_NAMES[i]
        logger.info("--- %s ---", trial_name)
        run_id = train_model(params=TRIAL_PARAMS[i].copy(), run_name=trial_name)

        # Retrieve the logged metric from MLflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.tracking.MlflowClient()
        run_data = client.get_run(run_id)
        roc_auc = run_data.data.metrics.get("val_roc_auc", 0.0)
        results.append({"run_id": run_id, "trial": trial_name, "val_roc_auc": roc_auc})
        logger.info("Trial %s finished | val_roc_auc=%.4f", trial_name, roc_auc)

    # ------------------------------------------------------------------
    # Compare and report
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results).sort_values("val_roc_auc", ascending=False)
    best = results_df.iloc[0]

    print("\n" + "=" * 60)
    print("Hyperparameter Search Results")
    print("=" * 60)
    print(results_df.to_string(index=False))
    print("-" * 60)
    print(f"Best trial : {best['trial']}")
    print(f"Best run_id: {best['run_id']}")
    print(f"Best AUC   : {best['val_roc_auc']:.4f}")
    print("=" * 60)

    logger.info("Best run: %s (val_roc_auc=%.4f)", best["run_id"], best["val_roc_auc"])
    return str(best["run_id"])


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _print_metrics_table(metrics: dict, run_id: str, run_name: Optional[str]) -> None:
    print("\n" + "=" * 60)
    print(f"Run: {run_name or run_id}")
    print("=" * 60)
    print(f"  {'Metric':<30} {'Value':>10}")
    print("  " + "-" * 40)
    for k, v in sorted(metrics.items()):
        print(f"  {k:<30} {v:>10.4f}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    configure_logging()
    logger.info("=== Starting training pipeline ===")
    best_run_id = hyperparameter_search()
    print(f"\nBest run_id: {best_run_id}")
    print("Training complete. Open MLflow UI with:")
    print("  mlflow ui --backend-store-uri sqlite:///mlruns.db")


if __name__ == "__main__":
    main()
