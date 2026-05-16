"""
drift_report.py — Data drift monitoring using Evidently AI.

This module simulates the scenario where a model is deployed and, over the
following months, the incoming data distribution shifts — prices rise and the
customer base ages.  Run this regularly in production (e.g. weekly via cron)
and alert if drift_score > 0.5 on key features.
"""

import logging
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import DATA_RAW_PATH, configure_logging  # noqa: E402

logger = logging.getLogger(__name__)

MONITORING_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1. Drift simulation
# ---------------------------------------------------------------------------


def create_production_sample(df: pd.DataFrame, drift_fraction: float = 0.3) -> pd.DataFrame:
    """Simulate a production dataset with realistic feature drift.

    Drift injected
    --------------
    - MonthlyCharges × 1.5 for drift_fraction of rows  → price increase
    - tenure + 12 for 20% of rows                       → customer base ageing

    This simulates real drift you'd see 6 months after model deployment:
    pricing adjustments (e.g. annual rate review) and a maturing subscriber
    base (loyal customers staying longer, reducing the proportion of new tenures).

    Parameters
    ----------
    df : pd.DataFrame
        Reference dataset (training distribution).
    drift_fraction : float
        Fraction of rows to apply MonthlyCharges drift to.

    Returns
    -------
    pd.DataFrame — a copy with injected drift.
    """
    drifted = df.copy()
    n = len(drifted)

    rng = np.random.default_rng(seed=42)

    # Price drift — affects drift_fraction of rows
    price_mask = rng.random(n) < drift_fraction
    drifted.loc[price_mask, "MonthlyCharges"] = (
        drifted.loc[price_mask, "MonthlyCharges"] * 1.5
    ).clip(upper=150.0)
    logger.info(
        "Injected price drift: %.0f%% of rows have MonthlyCharges × 1.5",
        drift_fraction * 100,
    )

    # Tenure drift — 20% of rows shift +12 months
    tenure_mask = rng.random(n) < 0.20
    drifted.loc[tenure_mask, "tenure"] = (
        drifted.loc[tenure_mask, "tenure"] + 12
    ).clip(upper=72)
    logger.info("Injected tenure drift: 20%% of rows have tenure + 12 months")

    return drifted


# ---------------------------------------------------------------------------
# 2. Drift report
# ---------------------------------------------------------------------------


def run_drift_report(
    reference_path: Path = DATA_RAW_PATH,
    output_path: Path = MONITORING_DIR / "drift_report.html",
) -> dict:
    """Build an Evidently drift report comparing training vs production data.

    Parameters
    ----------
    reference_path : Path
        Path to the raw training CSV (Telco dataset).
    output_path : Path
        Where to save the HTML report.

    Returns
    -------
    dict with keys:
      - total_features: int
      - drifted_features: list[str]
      - drift_count: int
      - dataset_drift_detected: bool
      - share_of_drifted_columns: float
    """
    logger.info("Loading reference data from %s", reference_path)
    df = pd.read_csv(reference_path)

    # Clean up — same steps as preprocess.load_raw_data
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df = df.drop(columns=["customerID", "Churn"], errors="ignore")

    # 80/20 split: reference = training portion, current = drifted production sim
    reference_df = df.sample(frac=0.8, random_state=42).reset_index(drop=True)
    current_df = create_production_sample(
        df.sample(frac=0.2, random_state=99).reset_index(drop=True)
    )

    logger.info(
        "Reference set: %d rows | Current (production sim): %d rows",
        len(reference_df),
        len(current_df),
    )

    # ------------------------------------------------------------------
    # Build and run the Evidently report
    # ------------------------------------------------------------------
    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(reference_data=reference_df, current_data=current_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(output_path))
    logger.info("Drift report saved → %s", output_path)

    # ------------------------------------------------------------------
    # Extract drift summary
    # ------------------------------------------------------------------
    report_dict = report.as_dict()
    drift_summary = _extract_drift_summary(report_dict)

    drifted = drift_summary["drifted_features"]
    total = drift_summary["total_features"]
    print(f"\n{'=' * 60}")
    print(f"Drift Report Summary")
    print(f"{'=' * 60}")
    print(f"  Features analysed : {total}")
    print(f"  Features drifted  : {len(drifted)} / {total}")
    if drifted:
        print(f"  Drifted features  : {', '.join(drifted)}")
    print(f"  Dataset drift     : {'YES' if drift_summary['dataset_drift_detected'] else 'NO'}")
    print(f"{'=' * 60}")
    print(f"  Report saved to   : {output_path}")

    return drift_summary


def _extract_drift_summary(report_dict: dict) -> dict:
    """Parse the Evidently report dict to extract a structured drift summary."""
    drifted_features: list[str] = []
    total_features: int = 0
    dataset_drift: bool = False
    share_drifted: float = 0.0

    try:
        for metric in report_dict.get("metrics", []):
            result = metric.get("result", {})

            # DatasetDriftMetric
            if "dataset_drift" in result:
                dataset_drift = result["dataset_drift"]
                share_drifted = result.get("share_of_drifted_columns", 0.0)
                total_features = result.get("number_of_columns", 0)

            # Per-column drift
            drift_by_col = result.get("drift_by_columns", {})
            for col, col_result in drift_by_col.items():
                if col_result.get("drift_detected", False):
                    drifted_features.append(col)
    except Exception as exc:
        logger.warning("Could not fully parse Evidently report dict: %s", exc)

    return {
        "total_features": total_features,
        "drifted_features": list(set(drifted_features)),
        "drift_count": len(set(drifted_features)),
        "dataset_drift_detected": dataset_drift,
        "share_of_drifted_columns": share_drifted,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    configure_logging()
    output_path = MONITORING_DIR / "drift_report.html"
    summary = run_drift_report(output_path=output_path)
    logger.info("Drift detection complete: %s", summary)
    try:
        webbrowser.open(str(output_path))
        logger.info("Opened report in default browser")
    except Exception:
        logger.info("Could not auto-open browser. Open manually: %s", output_path)


if __name__ == "__main__":
    main()
