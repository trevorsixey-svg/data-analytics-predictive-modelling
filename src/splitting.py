"""Leakage-aware temporal data partitioning."""

from __future__ import annotations

import pandas as pd

from src.data import DATE_COLUMN, TARGET, validate_dataset


def temporal_split(
    frame: pd.DataFrame,
    train_end: str = "2025-06-30",
    validation_end: str = "2025-09-30",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split snapshots chronologically into train, validation and test partitions."""
    data = validate_dataset(frame)
    train_cutoff = pd.Timestamp(train_end)
    validation_cutoff = pd.Timestamp(validation_end)
    if train_cutoff >= validation_cutoff:
        raise ValueError("train_end must be earlier than validation_end.")

    train = data[data[DATE_COLUMN] <= train_cutoff].copy()
    validation = data[
        (data[DATE_COLUMN] > train_cutoff) & (data[DATE_COLUMN] <= validation_cutoff)
    ].copy()
    test = data[data[DATE_COLUMN] > validation_cutoff].copy()

    for name, part in [("training", train), ("validation", validation), ("test", test)]:
        if part.empty:
            raise ValueError(f"The {name} partition is empty. Check the date boundaries.")
        if part[TARGET].nunique() < 2:
            raise ValueError(f"The {name} partition must contain both target classes.")
    if not (train[DATE_COLUMN].max() < validation[DATE_COLUMN].min()):
        raise ValueError("Training and validation dates overlap.")
    if not (validation[DATE_COLUMN].max() < test[DATE_COLUMN].min()):
        raise ValueError("Validation and test dates overlap.")
    return train, validation, test
