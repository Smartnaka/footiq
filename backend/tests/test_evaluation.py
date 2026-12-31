import numpy as np
import pandas as pd
import pytest

from ml.evaluation import (
    align_probabilities,
    multiclass_brier_score,
    rolling_date_splits,
    season_label,
    top_label_calibration,
)


def test_multiclass_brier_score_known_values():
    score = multiclass_brier_score(
        ["H", "D"],
        [[0.8, 0.1, 0.1], [0.2, 0.6, 0.2]],
        ["H", "D", "A"],
    )
    assert score == pytest.approx(0.14)


def test_multiclass_brier_score_rejects_invalid_probability_rows():
    with pytest.raises(ValueError, match="sum to 1"):
        multiclass_brier_score(["H"], [[0.8, 0.1, 0.2]], ["H", "D", "A"])


def test_align_probabilities_uses_requested_class_order():
    aligned = align_probabilities(
        [[0.7, 0.2, 0.1]], ["A", "H", "D"], ["H", "D", "A"]
    )
    np.testing.assert_allclose(aligned, [[0.2, 0.1, 0.7]])


def test_rolling_splits_are_chronological_and_keep_dates_together():
    dates = pd.date_range("2020-01-01", periods=180, freq="D")
    frame = pd.DataFrame({
        "Date": np.repeat(dates, 2),
        "FTR": ["H", "D"] * len(dates),
    })
    splits = rolling_date_splits(frame, n_splits=3, initial_train_fraction=0.55)
    assert len(splits) == 3
    for train, valid in splits:
        assert train["Date"].max() < valid["Date"].min()
        assert set(train["Date"]).isdisjoint(set(valid["Date"]))
        assert len(train) % 2 == 0
        assert len(valid) % 2 == 0


def test_calibration_bins_report_confidence_and_accuracy():
    result = top_label_calibration(
        ["H", "D", "A"],
        [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]],
        ["H", "D", "A"],
    )
    assert sum(item["predictions"] for item in result) == 3
    assert all("mean_confidence" in item for item in result)


def test_season_label_uses_july_season_boundary():
    assert season_label("2025-08-15") == "2025/26"
    assert season_label("2026-02-10") == "2025/26"
