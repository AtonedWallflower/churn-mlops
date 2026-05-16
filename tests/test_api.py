"""
test_api.py — pytest integration tests for the FastAPI churn prediction API.
Uses httpx.AsyncClient — required for ASGITransport in modern httpx versions.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import pytest_asyncio
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))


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


def _build_mock_model(proba: float = 0.65):
    model = MagicMock()
    model.predict_proba.side_effect = lambda X: np.column_stack(
        [np.full(X.shape[0], 1 - proba), np.full(X.shape[0], proba)]
    )
    model.feature_importances_ = np.ones(19) / 19
    return model


def _build_mock_preprocessor():
    pp = MagicMock()
    pp.transform.side_effect = lambda df: np.zeros((len(df), 19))
    return pp


@pytest_asyncio.fixture
async def test_client():
    from app import app

    mock_model = _build_mock_model()
    mock_preprocessor = _build_mock_preprocessor()

    with patch("app.load_model_and_preprocessor", return_value=(mock_model, mock_preprocessor)):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            app.state.model = mock_model
            app.state.preprocessor = mock_preprocessor
            app.state.model_version = "xgb-test-123"
            yield client


class TestHealthEndpoint:
    async def test_health_returns_200(self, test_client):
        resp = await test_client.get("/health")
        assert resp.status_code == 200

    async def test_health_status_field(self, test_client):
        resp = await test_client.get("/health")
        data = resp.json()
        assert "status" in data
        assert data["status"] in ("ok", "degraded")

    async def test_health_has_model_version(self, test_client):
        resp = await test_client.get("/health")
        data = resp.json()
        assert "model_version" in data

    async def test_health_uptime_non_negative(self, test_client):
        resp = await test_client.get("/health")
        data = resp.json()
        assert data["uptime_seconds"] >= 0


class TestPredictEndpoint:
    async def test_valid_customer_returns_200(self, test_client, sample_customer):
        resp = await test_client.post("/predict", json=sample_customer)
        assert resp.status_code == 200

    async def test_probability_between_0_and_1(self, test_client, sample_customer):
        resp = await test_client.post("/predict", json=sample_customer)
        data = resp.json()
        assert 0.0 <= data["churn_probability"] <= 1.0

    async def test_response_has_required_fields(self, test_client, sample_customer):
        resp = await test_client.post("/predict", json=sample_customer)
        data = resp.json()
        for field in [
            "churn_probability", "churn_prediction", "risk_level",
            "risk_factors", "recommendation", "model_version",
        ]:
            assert field in data, f"Missing field: {field}"

    async def test_risk_level_valid_value(self, test_client, sample_customer):
        resp = await test_client.post("/predict", json=sample_customer)
        data = resp.json()
        assert data["risk_level"] in ("Low", "Medium", "High", "Very High")

    async def test_risk_factors_is_list(self, test_client, sample_customer):
        resp = await test_client.post("/predict", json=sample_customer)
        data = resp.json()
        assert isinstance(data["risk_factors"], list)

    async def test_invalid_tenure_returns_422(self, test_client, sample_customer):
        resp = await test_client.post("/predict", json={**sample_customer, "tenure": -1})
        assert resp.status_code == 422

    async def test_missing_monthly_charges_returns_422(self, test_client, sample_customer):
        bad = {k: v for k, v in sample_customer.items() if k != "MonthlyCharges"}
        resp = await test_client.post("/predict", json=bad)
        assert resp.status_code == 422

    async def test_senior_citizen_out_of_range_returns_422(self, test_client, sample_customer):
        resp = await test_client.post("/predict", json={**sample_customer, "SeniorCitizen": 5})
        assert resp.status_code == 422

    async def test_negative_monthly_charges_returns_422(self, test_client, sample_customer):
        resp = await test_client.post("/predict", json={**sample_customer, "MonthlyCharges": -10.0})
        assert resp.status_code == 422


class TestBatchPredictEndpoint:
    async def test_batch_5_customers_returns_5_predictions(self, test_client, sample_customer):
        resp = await test_client.post("/predict/batch", json={"customers": [sample_customer] * 5})
        assert resp.status_code == 200
        assert len(resp.json()["predictions"]) == 5

    async def test_batch_response_has_summary(self, test_client, sample_customer):
        resp = await test_client.post("/predict/batch", json={"customers": [sample_customer] * 3})
        data = resp.json()
        assert "summary" in data
        for key in ["total", "high_risk_count", "churn_rate_predicted"]:
            assert key in data["summary"]

    async def test_batch_summary_total_correct(self, test_client, sample_customer):
        resp = await test_client.post("/predict/batch", json={"customers": [sample_customer] * 7})
        assert resp.json()["summary"]["total"] == 7

    async def test_batch_too_large_returns_422(self, test_client, sample_customer):
        resp = await test_client.post("/predict/batch", json={"customers": [sample_customer] * 101})
        assert resp.status_code == 422

    async def test_batch_single_customer_works(self, test_client, sample_customer):
        resp = await test_client.post("/predict/batch", json={"customers": [sample_customer]})
        assert resp.status_code == 200
        assert len(resp.json()["predictions"]) == 1


class TestModelInfoEndpoint:
    async def test_model_info_returns_200(self, test_client):
        resp = await test_client.get("/model/info")
        assert resp.status_code == 200

    async def test_model_info_has_feature_columns(self, test_client):
        resp = await test_client.get("/model/info")
        data = resp.json()
        assert "feature_columns" in data
        assert len(data["feature_columns"]) > 0