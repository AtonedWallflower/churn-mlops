"""
preprocess.py — Reproducible feature-engineering pipeline.

Responsibilities:
  1. Load and clean the raw CSV.
  2. Build a sklearn ColumnTransformer preprocessor.
  3. Stratified train / validation / test split.
  4. Fit the preprocessor on train only (no leakage) and persist artefacts.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from config import (
    CATEGORICAL_COLUMNS,
    DATA_PROCESSED_DIR,
    DATA_RAW_PATH,
    FEATURE_COLUMNS,
    MODEL_DIR,
    NUMERICAL_COLUMNS,
    TARGET_COLUMN,
    configure_logging,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------


def load_raw_data(path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Load the IBM Telco CSV, clean types, and drop irrelevant columns.

    Returns
    -------
    pd.DataFrame with:
      - TotalCharges coerced to float (non-parseable values → 0)
      - Churn encoded as 0 / 1
      - customerID dropped
    """
    logger.info("Loading raw data from %s", path)
    df = pd.read_csv(path)

    # TotalCharges is stored as object (space string for 11 new customers)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Binary-encode the target
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    # Drop the surrogate key — carries no predictive signal
    df = df.drop(columns=["customerID"])

    churn_rate = df[TARGET_COLUMN].mean()
    logger.info(
        "Loaded %d rows × %d columns | churn rate = %.2f%%",
        df.shape[0],
        df.shape[1],
        churn_rate * 100,
    )
    return df


# ---------------------------------------------------------------------------
# 2. Preprocessor
# ---------------------------------------------------------------------------


def build_preprocessor() -> ColumnTransformer:
    """Return a *fitted-ready* ColumnTransformer for the Telco dataset.

    Why OrdinalEncoder instead of OneHotEncoder for the categorical columns?
    -----------------------------------------------------------------------
    Tree-based models (XGBoost, LightGBM, Random Forests) split on feature
    thresholds; they do *not* assume linear relationships.  OneHotEncoding
    explodes the feature space and creates many sparse, correlated columns that
    can slow training and sometimes hurt generalisation.  OrdinalEncoder keeps
    each categorical variable as a single integer column, which is sufficient
    for tree models to learn arbitrary splits (e.g. "Contract == 'Month-to-month'
    (encoded 0) vs everything else").  It also keeps the feature-importance
    vector aligned 1-to-1 with the original column names, making
    interpretability straightforward.

    Returns
    -------
    ColumnTransformer (unfitted)
    """
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_COLUMNS),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )
    logger.debug("Preprocessor built with %d numerical and %d categorical columns",
                 len(NUMERICAL_COLUMNS), len(CATEGORICAL_COLUMNS))
    return preprocessor


# ---------------------------------------------------------------------------
# 3. Train / validation / test split
# ---------------------------------------------------------------------------


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
) -> tuple:
    """Return stratified (X_train, X_val, X_test, y_train, y_val, y_test).

    Split strategy
    --------------
    1. Separate 20 % as the held-out test set (never seen during training/tuning).
    2. From the remaining 80 %, carve out 10 % of the *original* dataset as
       validation (= 12.5 % of the 80 % remainder).
    Stratified on the target to preserve the class ratio in every split.
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Step 1: test split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # Step 2: validation split from trainval
    # val_size refers to fraction of the *full* dataset
    val_fraction_of_trainval = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_fraction_of_trainval,
        stratify=y_trainval,
        random_state=seed,
    )

    for split_name, y_split in [
        ("train", y_train),
        ("val", y_val),
        ("test", y_test),
    ]:
        logger.info(
            "Split %-5s | n=%5d | churn rate=%.2f%%",
            split_name,
            len(y_split),
            y_split.mean() * 100,
        )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# 4. Full pipeline execution
# ---------------------------------------------------------------------------


def run_preprocessing_pipeline() -> dict:
    """End-to-end preprocessing: load → split → fit/transform → persist.

    The preprocessor is fitted **only** on X_train to prevent any information
    from the validation or test sets leaking into the scaling/encoding
    statistics (mean, std, ordinal categories).

    Returns
    -------
    dict with keys: train_size, val_size, test_size, train_churn_rate,
                    val_churn_rate, test_churn_rate
    """
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    preprocessor = build_preprocessor()
    logger.info("Fitting preprocessor on training set only (no data leakage)")
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    # Persist processed arrays
    for name, arr in [
        ("X_train", X_train_proc),
        ("X_val", X_val_proc),
        ("X_test", X_test_proc),
        ("y_train", y_train.to_numpy()),
        ("y_val", y_val.to_numpy()),
        ("y_test", y_test.to_numpy()),
    ]:
        save_path = DATA_PROCESSED_DIR / f"{name}.npy"
        np.save(save_path, arr)
        logger.info("Saved %s → %s", name, save_path)

    # Persist fitted preprocessor
    preprocessor_path = MODEL_DIR / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    logger.info("Saved fitted preprocessor → %s", preprocessor_path)

    summary = {
        "train_size": int(X_train_proc.shape[0]),
        "val_size": int(X_val_proc.shape[0]),
        "test_size": int(X_test_proc.shape[0]),
        "train_churn_rate": float(y_train.mean()),
        "val_churn_rate": float(y_val.mean()),
        "test_churn_rate": float(y_test.mean()),
        "n_features": int(X_train_proc.shape[1]),
    }
    return summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    configure_logging()
    logger.info("=== Starting preprocessing pipeline ===")
    summary = run_preprocessing_pipeline()
    print("\n" + "=" * 50)
    print("Preprocessing complete")
    print("=" * 50)
    for key, value in summary.items():
        if "rate" in key:
            print(f"  {key:<25} {value * 100:.2f}%")
        else:
            print(f"  {key:<25} {value}")
    print("=" * 50)


if __name__ == "__main__":
    main()
