"""
schemas.py — Pydantic request / response models for the churn prediction API.
"""

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class CustomerFeatures(BaseModel):
    """Feature vector for a single customer.

    All fields mirror the IBM Telco dataset columns after dropping customerID.
    """

    gender: str = Field(
        ..., description="Customer's gender: 'Male' or 'Female'"
    )
    SeniorCitizen: int = Field(
        ..., ge=0, le=1, description="Whether the customer is a senior citizen (1) or not (0)"
    )
    Partner: str = Field(
        ..., description="Whether the customer has a partner: 'Yes' or 'No'"
    )
    Dependents: str = Field(
        ..., description="Whether the customer has dependents: 'Yes' or 'No'"
    )
    tenure: int = Field(
        ..., ge=0, le=100, description="Number of months the customer has been with the company"
    )
    PhoneService: str = Field(
        ..., description="Whether the customer has a phone service: 'Yes' or 'No'"
    )
    MultipleLines: str = Field(
        ...,
        description="Whether the customer has multiple lines: 'Yes', 'No', or 'No phone service'",
    )
    InternetService: str = Field(
        ...,
        description="Customer's internet service provider: 'DSL', 'Fiber optic', or 'No'",
    )
    OnlineSecurity: str = Field(
        ...,
        description="Whether the customer has online security: 'Yes', 'No', or 'No internet service'",
    )
    OnlineBackup: str = Field(
        ...,
        description="Whether the customer has online backup: 'Yes', 'No', or 'No internet service'",
    )
    DeviceProtection: str = Field(
        ...,
        description="Whether the customer has device protection: 'Yes', 'No', or 'No internet service'",
    )
    TechSupport: str = Field(
        ...,
        description="Whether the customer has tech support: 'Yes', 'No', or 'No internet service'",
    )
    StreamingTV: str = Field(
        ...,
        description="Whether the customer has streaming TV: 'Yes', 'No', or 'No internet service'",
    )
    StreamingMovies: str = Field(
        ...,
        description="Whether the customer has streaming movies: 'Yes', 'No', or 'No internet service'",
    )
    Contract: str = Field(
        ...,
        description="Contract term: 'Month-to-month', 'One year', or 'Two year'",
    )
    PaperlessBilling: str = Field(
        ..., description="Whether the customer uses paperless billing: 'Yes' or 'No'"
    )
    PaymentMethod: str = Field(
        ...,
        description=(
            "Payment method: 'Electronic check', 'Mailed check', "
            "'Bank transfer (automatic)', or 'Credit card (automatic)'"
        ),
    )
    MonthlyCharges: float = Field(
        ..., ge=0, description="The amount charged to the customer monthly (USD)"
    )
    TotalCharges: float = Field(
        ..., ge=0, description="Total amount charged to the customer over their tenure (USD)"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class BatchPredictionRequest(BaseModel):
    """Request body for batch predictions (max 100 customers per call)."""

    customers: list[CustomerFeatures] = Field(
        ..., max_length=100, description="List of customer feature vectors (max 100)"
    )


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class PredictionResponse(BaseModel):
    """Single-customer churn prediction response."""

    churn_probability: float = Field(
        ..., description="Model's estimated probability that this customer will churn (0–1)"
    )
    churn_prediction: bool = Field(
        ..., description="Binary churn prediction at the current operating threshold"
    )
    risk_level: Literal["Low", "Medium", "High", "Very High"] = Field(
        ...,
        description=(
            "Risk tier: Low (<30%), Medium (30–50%), High (50–70%), Very High (>70%)"
        ),
    )
    risk_factors: list[str] = Field(
        ..., description="Top 3 features most influential in this prediction"
    )
    recommendation: str = Field(
        ..., description="Actionable business recommendation tailored to this customer"
    )
    model_version: str = Field(..., description="Identifier of the model version used")


class BatchPredictionResponse(BaseModel):
    """Response for a batch of customer predictions."""

    predictions: list[PredictionResponse] = Field(
        ..., description="One PredictionResponse per customer in the request"
    )
    summary: dict = Field(
        ...,
        description=(
            "Aggregate stats: total, high_risk_count, churn_rate_predicted"
        ),
    )


class HealthResponse(BaseModel):
    """API health-check response."""

    status: str = Field(..., description="'ok' if the service is healthy")
    model_version: str = Field(..., description="Currently loaded model version")
    uptime_seconds: float = Field(..., description="Seconds since the API process started")
    predictions_served: int = Field(..., description="Total predictions served since last restart")
