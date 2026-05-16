"""
config.py — Central configuration for the churn MLOps pipeline.
All constants, paths, and hyperparameters live here. Nothing is hardcoded elsewhere.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlruns.db'}"
MLFLOW_EXPERIMENT_NAME = "churn_prediction"

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Churn"

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERICAL_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

FEATURE_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS

# ---------------------------------------------------------------------------
# XGBoost hyperparameters
# ---------------------------------------------------------------------------
# scale_pos_weight handles class imbalance:
#   ratio = (# negative samples) / (# positive samples) ≈ 5163 / 1869 ≈ 2.76
#   Setting to 2.7 tells XGBoost to penalise misclassifying the minority class
#   (churners) ~2.7× more than non-churners, effectively oversampling churners.
XGBOOST_DEFAULT_PARAMS: dict = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 2.7,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
# In production, tune this threshold based on the business cost of
# false positives (unnecessary retention spend) vs false negatives
# (lost customers who were not targeted for retention).
EVALUATION_THRESHOLD: float = 0.5

# ---------------------------------------------------------------------------
# Logging helper — call once from entry-point scripts
# ---------------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a consistent format."""
    logging.basicConfig(format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT, level=level)
    logger.debug("Logging configured at level %s", logging.getLevelName(level))
