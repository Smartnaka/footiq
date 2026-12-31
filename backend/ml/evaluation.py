from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss


def align_probabilities(probabilities, model_classes, target_classes):
    """Return probability columns in a stable, explicitly requested class order."""
    positions = [list(model_classes).index(label) for label in target_classes]
    return np.asarray(probabilities)[:, positions]


def multiclass_brier_score(y_true, probabilities, classes):
    """Mean multiclass Brier score: mean over rows of sum_k (p_k - y_k)^2."""
    y_values = np.asarray(y_true)
    probs = np.asarray(probabilities, dtype=float)
    class_to_index = {label: index for index, label in enumerate(classes)}
    if probs.ndim != 2 or probs.shape != (len(y_values), len(classes)):
        raise ValueError("Probability matrix shape does not match targets and classes.")
    if not np.isfinite(probs).all():
        raise ValueError("Probabilities contain non-finite values.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Each probability row must sum to 1.")
    actual = np.zeros_like(probs)
    for row_index, label in enumerate(y_values):
        if label not in class_to_index:
            raise ValueError(f"Unknown target class: {label}")
        actual[row_index, class_to_index[label]] = 1.0
    return float(np.mean(np.sum((probs - actual) ** 2, axis=1)))


def top_label_calibration(y_true, probabilities, classes, bins=10):
    """Summarise confidence vs accuracy for the model's most likely class."""
    probs = np.asarray(probabilities, dtype=float)
    predicted_indices = np.argmax(probs, axis=1)
    confidence = probs[np.arange(len(probs)), predicted_indices]
    predicted_labels = np.asarray(classes, dtype=object)[predicted_indices]
    correct = (predicted_labels == np.asarray(y_true)).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == bins - 1 else confidence < upper
        )
        if mask.any():
            rows.append({
                "lower_confidence": round(float(lower), 2),
                "upper_confidence": round(float(upper), 2),
                "predictions": int(mask.sum()),
                "mean_confidence": round(float(confidence[mask].mean()), 4),
                "observed_accuracy": round(float(correct[mask].mean()), 4),
            })
    return rows


def rolling_date_splits(frame, n_splits=3, initial_train_fraction=0.55):
    """Create expanding-window train/validation splits without splitting a match date."""
    dates = np.array(sorted(pd.to_datetime(frame["Date"]).unique()))
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if not 0 < initial_train_fraction < 1:
        raise ValueError("initial_train_fraction must be between 0 and 1.")
    initial_end = int(len(dates) * initial_train_fraction)
    remaining = len(dates) - initial_end
    # Keep this helper usable with compact test datasets while still requiring
    # enough observations for meaningful expanding-window validation.
    if initial_end < 30 or remaining < n_splits * 10:
        raise ValueError("Not enough distinct dates for the requested rolling validation.")
    validation_width = remaining // n_splits
    splits = []
    for fold in range(n_splits):
        start = initial_end + fold * validation_width
        end = initial_end + (fold + 1) * validation_width if fold < n_splits - 1 else len(dates)
        train_dates = dates[:start]
        valid_dates = dates[start:end]
        train = frame[frame["Date"].isin(train_dates)].copy()
        valid = frame[frame["Date"].isin(valid_dates)].copy()
        if len(train) >= 100 and len(valid) >= 20:
            splits.append((train, valid))
    if len(splits) < 2:
        raise ValueError("Could not construct at least two usable rolling validation folds.")
    return splits


def season_label(date):
    date = pd.Timestamp(date)
    start_year = date.year if date.month >= 7 else date.year - 1
    return f"{start_year}/{str(start_year + 1)[-2:]}"


def season_metrics(frame, predictions, probabilities, classes):
    results = {}
    evaluated = frame[["Date", "FTR"]].copy()
    evaluated["prediction"] = predictions
    evaluated["probabilities"] = list(probabilities)
    evaluated["season"] = evaluated["Date"].map(season_label)
    for season, group in evaluated.groupby("season", sort=True):
        season_probs = np.vstack(group["probabilities"].to_numpy())
        results[season] = {
            "matches": int(len(group)),
            "accuracy": round(float(accuracy_score(group["FTR"], group["prediction"])), 4),
            "log_loss": round(float(log_loss(group["FTR"], season_probs, labels=classes)), 4),
            "brier_score": round(multiclass_brier_score(group["FTR"], season_probs, classes), 4),
        }
    return results
