"""
test_predict.py — Unit tests for the prediction inference module.

These tests mock the model and preprocessor so they run without any trained
artefacts on disk.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from predict import (
    _risk_level,
    features_to_dataframe,
    predict_batch,
    predict_single,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_customer() -> dict:
    return {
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


@pytest.fixture
def mock_model():
    """XGBoost model mock that returns a fixed probability of 0.75."""
    model = MagicMock()
    model.predict_proba.return_value = np.array([[0.25, 0.75]])
    model.feature_importances_ = np.ones(19) / 19
    return model


@pytest.fixture
def mock_preprocessor():
    """Preprocessor mock that returns a zeroed feature matrix."""
    pp = MagicMock()
    pp.transform.return_value = np.zeros((1, 19))
    return pp


# ---------------------------------------------------------------------------
# Tests — _risk_level
# ---------------------------------------------------------------------------


class TestRiskLevel:
    def test_low(self):
        assert _risk_level(0.10) == "Low"
        assert _risk_level(0.29) == "Low"

    def test_medium(self):
        assert _risk_level(0.30) == "Medium"
        assert _risk_level(0.49) == "Medium"

    def test_high(self):
        assert _risk_level(0.50) == "High"
        assert _risk_level(0.69) == "High"

    def test_very_high(self):
        assert _risk_level(0.70) == "Very High"
        assert _risk_level(0.99) == "Very High"


# ---------------------------------------------------------------------------
# Tests — features_to_dataframe
# ---------------------------------------------------------------------------


class TestFeaturesToDataframe:
    def test_returns_single_row(self, sample_customer):
        df = features_to_dataframe(sample_customer)
        assert df.shape[0] == 1

    def test_all_feature_columns_present(self, sample_customer):
        from config import FEATURE_COLUMNS
        df = features_to_dataframe(sample_customer)
        assert list(df.columns) == FEATURE_COLUMNS


# ---------------------------------------------------------------------------
# Tests — predict_single
# ---------------------------------------------------------------------------


class TestPredictSingle:
    def test_returns_expected_keys(self, sample_customer, mock_model, mock_preprocessor):
        result = predict_single(mock_model, mock_preprocessor, sample_customer)
        assert "churn_probability" in result
        assert "churn_prediction" in result
        assert "risk_level" in result

    def test_probability_in_range(self, sample_customer, mock_model, mock_preprocessor):
        result = predict_single(mock_model, mock_preprocessor, sample_customer)
        assert 0.0 <= result["churn_probability"] <= 1.0

    def test_correct_probability_value(self, sample_customer, mock_model, mock_preprocessor):
        result = predict_single(mock_model, mock_preprocessor, sample_customer)
        assert abs(result["churn_probability"] - 0.75) < 1e-6

    def test_prediction_is_bool(self, sample_customer, mock_model, mock_preprocessor):
        result = predict_single(mock_model, mock_preprocessor, sample_customer)
        assert isinstance(result["churn_prediction"], (bool, np.bool_))

    def test_high_proba_predicts_churn(self, sample_customer, mock_model, mock_preprocessor):
        # mock_model returns 0.75 — above default threshold 0.5
        result = predict_single(mock_model, mock_preprocessor, sample_customer, threshold=0.5)
        assert result["churn_prediction"] is True

    def test_low_proba_does_not_predict_churn(self, sample_customer):
        model = MagicMock()
        model.predict_proba.return_value = np.array([[0.95, 0.05]])
        pp = MagicMock()
        pp.transform.return_value = np.zeros((1, 19))
        result = predict_single(model, pp, sample_customer, threshold=0.5)
        assert result["churn_prediction"] is False

    def test_risk_level_very_high(self, sample_customer, mock_model, mock_preprocessor):
        # mock returns 0.75 → Very High
        result = predict_single(mock_model, mock_preprocessor, sample_customer)
        assert result["risk_level"] == "Very High"


# ---------------------------------------------------------------------------
# Tests — predict_batch
# ---------------------------------------------------------------------------


class TestPredictBatch:
    def test_batch_length_matches_input(self, sample_customer):
        n = 5
        batch_model = MagicMock()
        batch_model.predict_proba.return_value = np.column_stack(
            [np.linspace(0.9, 0.5, n), np.linspace(0.1, 0.5, n)]
        )
        pp = MagicMock()
        pp.transform.return_value = np.zeros((n, 19))

        results = predict_batch(batch_model, pp, [sample_customer] * n)
        assert len(results) == n

    def test_batch_all_have_probability(self, sample_customer):
        n = 3
        batch_model = MagicMock()
        batch_model.predict_proba.return_value = np.array(
            [[0.3, 0.7], [0.6, 0.4], [0.2, 0.8]]
        )
        pp = MagicMock()
        pp.transform.return_value = np.zeros((n, 19))

        results = predict_batch(batch_model, pp, [sample_customer] * n)
        for r in results:
            assert 0.0 <= r["churn_probability"] <= 1.0
