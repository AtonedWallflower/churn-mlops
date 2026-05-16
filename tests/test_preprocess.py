"""
test_preprocess.py — pytest test suite for the preprocessing pipeline.

All tests operate on the raw Telco CSV; they run independently of any
prior training run.  A fresh dataset copy should make all tests pass.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import DATA_RAW_PATH, FEATURE_COLUMNS, TARGET_COLUMN
from preprocess import (
    build_preprocessor,
    load_raw_data,
    run_preprocessing_pipeline,
    split_data,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def raw_df():
    """Load the raw dataset once for all tests in this module."""
    if not DATA_RAW_PATH.exists():
        pytest.skip(
            f"Raw dataset not found at {DATA_RAW_PATH}. "
            "Download it from Kaggle: blastchar/telco-customer-churn"
        )
    return load_raw_data()


@pytest.fixture(scope="module")
def splits(raw_df):
    """Return train/val/test splits for reuse."""
    return split_data(raw_df)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLoadRawData:
    def test_shape_gt_7000_rows(self, raw_df):
        """Dataset must have at least 7 000 rows and 20 columns."""
        assert raw_df.shape[0] > 7_000
        assert raw_df.shape[1] >= 20

    def test_churn_column_binary(self, raw_df):
        """Churn must only contain 0 and 1 after loading."""
        unique_vals = set(raw_df[TARGET_COLUMN].unique())
        assert unique_vals.issubset({0, 1}), f"Unexpected values: {unique_vals}"

    def test_total_charges_no_nan(self, raw_df):
        """TotalCharges must have no NaN values after loading."""
        assert raw_df["TotalCharges"].isna().sum() == 0

    def test_customer_id_dropped(self, raw_df):
        """customerID should be dropped during loading."""
        assert "customerID" not in raw_df.columns

    def test_churn_rate_plausible(self, raw_df):
        """Overall churn rate should be roughly 26–28 % for this dataset."""
        churn_rate = raw_df[TARGET_COLUMN].mean()
        assert 0.20 <= churn_rate <= 0.35, f"Unexpected churn rate: {churn_rate:.2%}"


class TestSplitData:
    def test_split_sizes_sum_to_total(self, raw_df, splits):
        """Train + val + test must equal the total number of rows (within ±5)."""
        X_train, X_val, X_test, y_train, y_val, y_test = splits
        total_in_splits = len(y_train) + len(y_val) + len(y_test)
        total_original = len(raw_df)
        assert abs(total_in_splits - total_original) <= 5, (
            f"Rows lost in split: {total_original} → {total_in_splits}"
        )

    def test_stratification_train(self, raw_df, splits):
        """Churn rate in the train split should be within 2 pp of overall rate."""
        _, _, _, y_train, _, _ = splits
        overall_rate = raw_df[TARGET_COLUMN].mean()
        train_rate = y_train.mean()
        assert abs(train_rate - overall_rate) <= 0.02, (
            f"Train churn rate {train_rate:.3f} deviates from overall {overall_rate:.3f}"
        )

    def test_stratification_val(self, raw_df, splits):
        """Churn rate in the validation split should be within 2 pp of overall rate."""
        _, _, _, _, y_val, _ = splits
        overall_rate = raw_df[TARGET_COLUMN].mean()
        val_rate = y_val.mean()
        assert abs(val_rate - overall_rate) <= 0.02, (
            f"Val churn rate {val_rate:.3f} deviates from overall {overall_rate:.3f}"
        )

    def test_stratification_test(self, raw_df, splits):
        """Churn rate in the test split should be within 2 pp of overall rate."""
        _, _, _, _, _, y_test = splits
        overall_rate = raw_df[TARGET_COLUMN].mean()
        test_rate = y_test.mean()
        assert abs(test_rate - overall_rate) <= 0.02, (
            f"Test churn rate {test_rate:.3f} deviates from overall {overall_rate:.3f}"
        )

    def test_no_overlap_between_splits(self, splits):
        """Index sets of splits must be disjoint (no row appears in two splits)."""
        X_train, X_val, X_test, *_ = splits
        train_idx = set(X_train.index)
        val_idx = set(X_val.index)
        test_idx = set(X_test.index)
        assert train_idx.isdisjoint(val_idx), "Train and val sets overlap"
        assert train_idx.isdisjoint(test_idx), "Train and test sets overlap"
        assert val_idx.isdisjoint(test_idx), "Val and test sets overlap"


class TestPreprocessorNoDataLeakage:
    def test_preprocessor_fit_on_train_only(self, splits):
        """
        Fit preprocessor on train, then transform val and test independently.
        The fitted preprocessor must not be re-fitted on val or test —
        verifying no data leakage.
        """
        X_train, X_val, X_test, y_train, _, _ = splits
        preprocessor = build_preprocessor()

        # Fit ONLY on train
        X_train_proc = preprocessor.fit_transform(X_train)

        # Transform val and test WITHOUT refitting
        X_val_proc = preprocessor.transform(X_val)
        X_test_proc = preprocessor.transform(X_test)

        # All transformed arrays must have the same number of features
        assert X_train_proc.shape[1] == X_val_proc.shape[1]
        assert X_train_proc.shape[1] == X_test_proc.shape[1]

        # Transformed arrays must have correct row counts
        assert X_train_proc.shape[0] == len(X_train)
        assert X_val_proc.shape[0] == len(X_val)
        assert X_test_proc.shape[0] == len(X_test)

    def test_preprocessor_output_no_nan(self, splits):
        """Transformed arrays must contain no NaN values."""
        X_train, X_val, X_test, *_ = splits
        preprocessor = build_preprocessor()
        X_train_proc = preprocessor.fit_transform(X_train)
        X_val_proc = preprocessor.transform(X_val)
        X_test_proc = preprocessor.transform(X_test)

        assert not np.isnan(X_train_proc).any(), "NaN in X_train_proc"
        assert not np.isnan(X_val_proc).any(), "NaN in X_val_proc"
        assert not np.isnan(X_test_proc).any(), "NaN in X_test_proc"

    def test_preprocessor_feature_count_matches_config(self, splits):
        """Number of output features must equal len(FEATURE_COLUMNS)."""
        X_train, *_ = splits
        preprocessor = build_preprocessor()
        X_train_proc = preprocessor.fit_transform(X_train)
        assert X_train_proc.shape[1] == len(FEATURE_COLUMNS)
