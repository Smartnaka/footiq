from __future__ import annotations

from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, log_loss, classification_report, mean_absolute_error
import numpy as np

from ml.evaluation import (
    align_probabilities,
    multiclass_brier_score,
    rolling_date_splits,
    season_metrics,
    top_label_calibration,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.base import BaseEstimator, ClassifierMixin

from ml.data import load_matches
from ml.features import build_features, FEATURE_COLUMNS

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = ARTIFACT_DIR / "footiq_models.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


def _scaled_classifier(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def _tree_classifier(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator),
    ])


def make_classifier_candidates():
    return {
        "logistic_regression": _scaled_classifier(
            LogisticRegression(C=0.5, max_iter=2000, random_state=42)
        ),
        "random_forest": _tree_classifier(
            RandomForestClassifier(
                n_estimators=350, min_samples_leaf=12, max_features=0.8,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1,
            )
        ),
        "hist_gradient_boosting": _tree_classifier(
            HistGradientBoostingClassifier(
                max_iter=220, learning_rate=0.045, max_leaf_nodes=15,
                l2_regularization=2.0, random_state=42,
            )
        ),
        "xgboost": _tree_classifier(EncodedXGBClassifier()),
        "lightgbm": _tree_classifier(
            LGBMClassifier(
                objective="multiclass", n_estimators=250,
                learning_rate=0.03, max_depth=3, num_leaves=7,
                min_child_samples=30, reg_lambda=5.0,
                random_state=42, n_jobs=-1, verbosity=-1,
            )
        ),
        "catboost": _tree_classifier(
            CatBoostClassifier(
                loss_function="MultiClass", iterations=300, depth=4,
                learning_rate=0.03, l2_leaf_reg=5.0,
                random_seed=42, verbose=False, thread_count=-1,
            )
        ),
    }

class EncodedXGBClassifier(BaseEstimator, ClassifierMixin):
    """Preserve string outcome labels around XGBoost's numeric class requirement."""

    def __init__(
        self, n_estimators=250, max_depth=3, learning_rate=0.03,
        subsample=0.85, colsample_bytree=0.85, min_child_weight=8,
        reg_lambda=5.0, random_state=42, n_jobs=-1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder()
        encoded_y = self.label_encoder_.fit_transform(y)
        self.model_ = XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss",
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight, reg_lambda=self.reg_lambda,
            random_state=self.random_state, n_jobs=self.n_jobs,
        )
        self.model_.fit(X, encoded_y)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        encoded_predictions = self.model_.predict(X).astype(int)
        return self.label_encoder_.inverse_transform(encoded_predictions)


class FootballPredictionPipeline:
    def __init__(self):
        self.models = None
        self.feature_frame = None

    def _load(self):
        if self.models is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError("Model artifacts not found. Train the models first.")
            self.models = joblib.load(MODEL_PATH)
        if self.feature_frame is None:
            self.feature_frame = build_features(load_matches())
        return self.models

    def train(self):
        matches = load_matches()
        features = build_features(matches)
        usable = features[
            (features.home_matches_played >= 3) &
            (features.away_matches_played >= 3)
        ].copy()

        unique_dates = sorted(usable.Date.unique())
        split_index = int(len(unique_dates) * 0.8)
        if split_index <= 0 or split_index >= len(unique_dates):
            raise RuntimeError("Not enough distinct match dates for a chronological split.")
        cutoff_date = unique_dates[split_index]
        train = usable[usable.Date < cutoff_date].copy()
        test = usable[usable.Date >= cutoff_date].copy()
        if len(train) < 100 or len(test) < 20:
            raise RuntimeError("Not enough historical matches to train and evaluate the model.")

        X_train, X_test = train[FEATURE_COLUMNS], test[FEATURE_COLUMNS]
        y_train, y_test = train["FTR"], test["FTR"]
        classes = sorted(y_train.unique().tolist())
        if set(y_test.unique()) - set(classes):
            raise RuntimeError("The training period is missing an outcome class present in the test period.")

        # Candidate models share identical chronological folds and pre-match features.
        # Model selection uses inner validation only; the outer test is a development
        # benchmark because it has been inspected in earlier project iterations.


        fold_results = {name: [] for name in make_classifier_candidates()}
        validation_splits = rolling_date_splits(train, n_splits=3, initial_train_fraction=0.55)
        for fold_index, (fold_train, fold_valid) in enumerate(validation_splits, start=1):
            fold_classes = sorted(fold_train["FTR"].unique().tolist())
            if set(fold_valid["FTR"].unique()) - set(fold_classes):
                raise RuntimeError(
                    f"Rolling validation fold {fold_index} contains an outcome class "
                    "not present in its training period."
                )
            X_fold_train = fold_train[FEATURE_COLUMNS]
            X_fold_valid = fold_valid[FEATURE_COLUMNS]
            y_fold_train = fold_train["FTR"]
            y_fold_valid = fold_valid["FTR"]

            for name, candidate in make_classifier_candidates().items():
                candidate.fit(X_fold_train, y_fold_train)
                raw_probs = candidate.predict_proba(X_fold_valid)
                model_classes = candidate.named_steps["model"].classes_
                aligned = align_probabilities(raw_probs, model_classes, fold_classes)
                fold_results[name].append({
                    "fold": fold_index,
                    "training_matches": int(len(fold_train)),
                    "validation_matches": int(len(fold_valid)),
                    "validation_start": str(fold_valid.Date.min().date()),
                    "validation_end": str(fold_valid.Date.max().date()),
                    "accuracy": round(float(accuracy_score(
                        y_fold_valid, candidate.predict(X_fold_valid),
                    )), 4),
                    "log_loss": round(float(log_loss(
                        y_fold_valid, aligned, labels=fold_classes,
                    )), 4),
                    "brier_score": round(
                        multiclass_brier_score(y_fold_valid, aligned, fold_classes), 4
                    ),
                })

        candidate_metrics = {}
        for name, folds in fold_results.items():
            candidate_metrics[name] = {
                "mean_validation_accuracy": round(
                    float(np.mean([item["accuracy"] for item in folds])), 4
                ),
                "mean_validation_log_loss": round(
                    float(np.mean([item["log_loss"] for item in folds])), 4
                ),
                "mean_validation_brier_score": round(
                    float(np.mean([item["brier_score"] for item in folds])), 4
                ),
                "folds": folds,
            }

        # Choose using inner validation only, then refit on all outer training data.
        best_name = min(
            candidate_metrics,
            key=lambda name: candidate_metrics[name]["mean_validation_log_loss"],
        )
        outcome_model = make_classifier_candidates()[best_name]
        outcome_model.fit(X_train, y_train)
        probabilities = outcome_model.predict_proba(X_test)
        model_classes = list(outcome_model.named_steps["model"].classes_)
        aligned_probabilities = [[probabilities[i][model_classes.index(label)] for label in classes]
                                 for i in range(len(probabilities))]
        predictions = outcome_model.predict(X_test)
        test_brier = multiclass_brier_score(y_test, aligned_probabilities, classes)
        calibration = top_label_calibration(y_test, aligned_probabilities, classes)

        prior_model = DummyClassifier(strategy="prior")
        prior_model.fit(X_train, y_train)
        prior_probs = prior_model.predict_proba(X_test)
        prior_classes = list(prior_model.classes_)
        prior_aligned = [[prior_probs[i][prior_classes.index(label)] for label in classes]
                         for i in range(len(prior_probs))]
        baseline_log_loss = float(log_loss(y_test, prior_aligned, labels=classes))
        baseline_accuracy = float((y_test == y_train.value_counts().idxmax()).mean())

        home_goals_model = _tree_classifier(
            RandomForestRegressor(n_estimators=250, min_samples_leaf=5, random_state=42, n_jobs=-1)
        )
        away_goals_model = _tree_classifier(
            RandomForestRegressor(n_estimators=250, min_samples_leaf=5, random_state=43, n_jobs=-1)
        )
        home_goals_model.fit(X_train, train["FTHG"])
        away_goals_model.fit(X_train, train["FTAG"])
        home_goal_predictions = home_goals_model.predict(X_test)
        away_goal_predictions = away_goals_model.predict(X_test)
        home_goal_baseline = float(train["FTHG"].mean())
        away_goal_baseline = float(train["FTAG"].mean())
        model_step = outcome_model.named_steps["model"]
        feature_importance = []
        if hasattr(model_step, "feature_importances_"):
            feature_importance = [
                {"feature": feature, "importance": round(float(value), 6)}
                for feature, value in sorted(
                    zip(FEATURE_COLUMNS, model_step.feature_importances_),
                    key=lambda item: item[1],
                    reverse=True,
                )[:15]
            ]

        metrics = {
            "matches_used": int(len(usable)),
            "training_matches": int(len(train)),
            "testing_matches": int(len(test)),
            "train_period": f"{train.Date.min().date()} to {train.Date.max().date()}",
            "test_period": f"{test.Date.min().date()} to {test.Date.max().date()}",
            "outcome_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "outcome_log_loss": round(float(log_loss(y_test, aligned_probabilities, labels=classes)), 4),
            "outcome_brier_score": round(test_brier, 4),
            "probability_calibration": {
                "method": "top-label confidence bins; descriptive diagnostic, not a calibration transform",
                "bins": calibration,
            },
            "season_metrics": season_metrics(test, predictions, aligned_probabilities, classes),
            "feature_importance": feature_importance,
            "baseline": {
                "majority_class": str(y_train.value_counts().idxmax()),
                "majority_accuracy": round(baseline_accuracy, 4),
                "prior_log_loss": round(baseline_log_loss, 4),
                "prior_brier_score": round(
                    multiclass_brier_score(y_test, prior_aligned, classes), 4
                ),
            },
            "candidate_models": candidate_metrics,
            "selected_model": best_name,
            "goal_prediction": {
                "home": {
                    "model_mae": round(float(mean_absolute_error(test.FTHG, home_goal_predictions)), 4),
                    "training_mean_baseline_mae": round(float(mean_absolute_error(
                        test.FTHG, np.full(len(test), home_goal_baseline),
                    )), 4),
                    "training_mean_prediction": round(home_goal_baseline, 4),
                },
                "away": {
                    "model_mae": round(float(mean_absolute_error(test.FTAG, away_goal_predictions)), 4),
                    "training_mean_baseline_mae": round(float(mean_absolute_error(
                        test.FTAG, np.full(len(test), away_goal_baseline),
                    )), 4),
                    "training_mean_prediction": round(away_goal_baseline, 4),
                },
            },
            "home_goals_mae": round(float(mean_absolute_error(test.FTHG, home_goal_predictions)), 4),
            "away_goals_mae": round(float(mean_absolute_error(test.FTAG, away_goal_predictions)), 4),
            "outcome_report": classification_report(
                y_test, predictions, output_dict=True, zero_division=0,
            ),
            "classes": classes,
            "feature_count": len(FEATURE_COLUMNS),
            "model": f"{best_name} + RandomForestRegressor",
            "validation": (
                "Chronological 80/20 date holdout. All features are calculated from "
                "strictly prior match dates; fixtures on the same date share one snapshot. "
                "Classifier selection uses three expanding-window chronological validation folds; "
                "the outer test period is reported as a development benchmark. Multiclass Brier score is the mean "
                "sum of squared class-probability errors per match."
            ),
        }

        self.models = {
            "outcome": outcome_model,
            "home_goals": home_goals_model,
            "away_goals": away_goals_model,
            "features": FEATURE_COLUMNS,
            "teams": sorted(set(matches.HomeTeam) | set(matches.AwayTeam)),
            "selected_model": best_name,
        }
        self.feature_frame = features
        joblib.dump(self.models, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str))
        return {"message": "Models trained successfully", "metrics": metrics}

    def metrics(self):
        if not METRICS_PATH.exists():
            raise FileNotFoundError("Metrics not found")
        return json.loads(METRICS_PATH.read_text())

    def available_teams(self):
        self._load()
        return self.models["teams"]

    def predict(self, home_team: str, away_team: str):
        models = self._load()
        if home_team == away_team:
            raise ValueError("Home and away teams must be different.")
        known = set(models["teams"])
        if home_team not in known or away_team not in known:
            raise ValueError(f"Unknown team. Choose from: {', '.join(sorted(known))}")

        # Rebuild a synthetic next fixture so the exact training feature logic is reused.
        history = load_matches()
        next_date = history["Date"].max() + pd.Timedelta(days=1)
        fixture = pd.DataFrame([{
            "Date": next_date, "HomeTeam": home_team, "AwayTeam": away_team,
            "FTHG": 0, "FTAG": 0, "FTR": "D",
        }])
        prediction_frame = build_features(pd.concat([history, fixture], ignore_index=True))
        row = prediction_frame.iloc[-1]
        X = pd.DataFrame([{column: row[column] for column in FEATURE_COLUMNS}], columns=FEATURE_COLUMNS)

        probabilities = models["outcome"].predict_proba(X)[0]
        class_labels = models["outcome"].named_steps["model"].classes_
        labels = {"H": "home_win", "D": "draw", "A": "away_win"}
        probability_map = {
            labels[label]: round(float(probability), 4)
            for label, probability in zip(class_labels, probabilities)
        }
        home_goals = max(0.0, float(models["home_goals"].predict(X)[0]))
        away_goals = max(0.0, float(models["away_goals"].predict(X)[0]))
        return {
            "home_team": home_team,
            "away_team": away_team,
            "probabilities": probability_map,
            "expected_goals": {"home": round(home_goals, 2), "away": round(away_goals, 2)},
            "most_likely_outcome": max(probability_map, key=probability_map.get),
            "model_note": (
                "Experimental estimates from historical team and matchup data; "
                "not guarantees or betting advice."
            ),
            "feature_snapshot": {column: float(row[column]) for column in FEATURE_COLUMNS},
        }
