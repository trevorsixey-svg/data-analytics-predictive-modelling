import pandas as pd
import pytest

from src.data import FEATURES, REQUIRED_COLUMNS, TARGET, generate_synthetic_data, validate_dataset


def test_synthetic_data_is_reproducible():
    first = generate_synthetic_data(600, seed=17)
    second = generate_synthetic_data(600, seed=17)
    pd.testing.assert_frame_equal(first, second)


def test_synthetic_data_has_expected_schema_and_binary_target():
    frame = generate_synthetic_data(600, seed=9)
    assert list(frame.columns) == REQUIRED_COLUMNS
    assert set(frame[TARGET].unique()).issubset({0, 1})
    assert frame.customer_id.is_unique
    assert frame.snapshot_date.notna().all()


def test_customer_identifiers_and_dates_are_not_predictor_features():
    assert "customer_id" not in FEATURES
    assert "snapshot_date" not in FEATURES
    assert TARGET not in FEATURES


def test_small_sample_is_rejected():
    with pytest.raises(ValueError, match="at least 500"):
        generate_synthetic_data(100)


def test_validation_rejects_duplicate_customer_ids():
    frame = generate_synthetic_data(600)
    frame.loc[1, "customer_id"] = frame.loc[0, "customer_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_dataset(frame)


def test_validation_rejects_non_binary_target():
    frame = generate_synthetic_data(600)
    frame.loc[0, TARGET] = 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_dataset(frame)


def test_validation_rejects_missing_required_column():
    frame = generate_synthetic_data(600).drop(columns=["region"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(frame)
