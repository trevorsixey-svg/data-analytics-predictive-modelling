import pytest

from src.data import generate_synthetic_data
from src.splitting import temporal_split


def test_temporal_split_is_ordered_and_non_overlapping():
    train, validation, test = temporal_split(generate_synthetic_data(3000, seed=12))
    assert train.snapshot_date.max() < validation.snapshot_date.min()
    assert validation.snapshot_date.max() < test.snapshot_date.min()
    assert len(train) + len(validation) + len(test) == 3000


def test_temporal_split_contains_both_classes_in_each_partition():
    parts = temporal_split(generate_synthetic_data(3000, seed=21))
    assert all(part.churn_90d.nunique() == 2 for part in parts)


def test_temporal_split_rejects_reversed_cutoffs():
    frame = generate_synthetic_data(3000, seed=12)
    with pytest.raises(ValueError, match="earlier"):
        temporal_split(frame, train_end="2025-09-30", validation_end="2025-06-30")
