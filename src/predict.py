"""
predict.py — Inference module for single and batch predictions.

Provides a clean interface used by the FastAPI app and any other consumer.
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from config import (
    CATEGORICAL_COLUMNS,
    EVALUATION_THRESHOLD,
    FEATURE_COLUMNS,
    MODEL_DIR,
    NUMERICAL_COLUMNS,
    configure_logging,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_model_and_preprocessor(
    model_path: Optional[Path] = None,
    preprocessor_path: Optional[Path] = None,
) -> tuple:
    """Load the XGBoost model and fitted preprocessor from disk.

    Parameters
    ----------
    model_path : Path, optional
        Defaults to MODEL_DIR / 'xgb_model.joblib'.
    preprocessor_path : Path, optional
        Defaults to MODEL_DIR / 'preprocessor.joblib'.

    Returns
    -------
    tuple: (XGBClassifier, ColumnTransformer)

    Raises
    ------
    FileNotFoundError
        If either artefact is missing.  Callers should surface a 503.
    """
    model_path = model_path or (MODEL_DIR / "xgb_model.joblib")
    preprocessor_path = preprocessor_path or (MODEL_DIR / "preprocessor.joblib")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run 'make train' to generate the model artefact."
        )
    if not preprocessor_path.exists():
        raise FileNotFoundError(
            f"Preprocessor not found at {preprocessor_path}. "
            "Run 'make preprocess' to generate the preprocessor artefact."
        )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    logger.info("Loaded model from %s", model_path)
    logger.info("Loaded preprocessor from %s", preprocessor_path)
    return model, preprocessor


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------


def features_to_dataframe(features: dict) -> pd.DataFrame:
    """Convert a single customer feature dict to a properly ordered DataFrame."""
    df = pd.DataFrame([features])
    # Ensure column order matches what the preprocessor expects
    df = df[FEATURE_COLUMNS]
    return df


def predict_single(
    model,
    preprocessor,
    features: dict,
    threshold: float = EVALUATION_THRESHOLD,
) -> dict:
    """Run inference for one customer.

    Parameters
    ----------
    model : XGBClassifier
    preprocessor : ColumnTransformer
    features : dict
        Raw feature values matching FEATURE_COLUMNS.
    threshold : float
        Decision threshold.

    Returns
    -------
    dict with keys: churn_probability, churn_prediction, risk_level
    """
    df = features_to_dataframe(features)
    X = preprocessor.transform(df)
    proba = float(model.predict_proba(X)[0, 1])
    prediction = proba >= threshold
    risk_level = _risk_level(proba)

    logger.debug(
        "Single prediction | tenure=%s contract=%s | proba=%.4f risk=%s",
        features.get("tenure"),
        features.get("Contract"),
        proba,
        risk_level,
    )
    return {
        "churn_probability": proba,
        "churn_prediction": prediction,
        "risk_level": risk_level,
    }


def predict_batch(
    model,
    preprocessor,
    feature_list: list[dict],
    threshold: float = EVALUATION_THRESHOLD,
) -> list[dict]:
    """Run inference for a batch of customers in one vectorised call.

    Parameters
    ----------
    feature_list : list[dict]
        Each dict matches FEATURE_COLUMNS.

    Returns
    -------
    list[dict] — same length as feature_list.
    """
    df = pd.DataFrame(feature_list)[FEATURE_COLUMNS]
    X = preprocessor.transform(df)
    probas = model.predict_proba(X)[:, 1]

    results = []
    for proba in probas:
        proba = float(proba)
        results.append({
            "churn_probability": proba,
            "churn_prediction": proba >= threshold,
            "risk_level": _risk_level(proba),
        })

    logger.info(
        "Batch prediction | n=%d | mean_proba=%.4f | high_risk=%d",
        len(results),
        float(np.mean(probas)),
        sum(1 for r in results if r["risk_level"] in ("High", "Very High")),
    )
    return results


def get_top_risk_factors(
    model,
    preprocessor,
    input_df: pd.DataFrame,
    top_n: int = 3,
) -> list[str]:
    """Return the top-N most important features for a single customer's prediction.

    Strategy: weight global feature importance by the absolute normalised value
    of each feature in the customer's preprocessed row.  This gives a
    per-instance importance approximation without requiring SHAP.

    Returns
    -------
    list[str] — human-readable descriptions, e.g. "High MonthlyCharges (65.70)"
    """
    X = preprocessor.transform(input_df)
    global_importance = model.feature_importances_

    # Normalise the transformed row values to [0, 1] range for weighting
    row_vals = np.abs(X[0])
    row_norm = row_vals / (row_vals.max() + 1e-9)

    combined_score = global_importance * row_norm
    top_indices = np.argsort(combined_score)[::-1][:top_n]

    risk_factors = []
    for idx in top_indices:
        feature_name = FEATURE_COLUMNS[idx]
        raw_value = input_df.iloc[0][feature_name]
        risk_factors.append(f"{feature_name}: {raw_value}")

    return risk_factors


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _risk_level(proba: float) -> str:
    if proba < 0.3:
        return "Low"
    elif proba < 0.5:
        return "Medium"
    elif proba < 0.7:
        return "High"
    else:
        return "Very High"


# ---------------------------------------------------------------------------
# Quick sanity-check entry point
# ---------------------------------------------------------------------------


def main() -> None:
    configure_logging()
    logger.info("Running predict.py sanity check")

    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.70,
        "TotalCharges": 1028.40,
    }

    try:
        model, preprocessor = load_model_and_preprocessor()
        result = predict_single(model, preprocessor, sample_customer)
        print("\nSample prediction:")
        for k, v in result.items():
            print(f"  {k}: {v}")
    except FileNotFoundError as e:
        logger.error("Artefacts not found: %s", e)
        print("Run 'make preprocess && make train' first.")


if __name__ == "__main__":
    main()
