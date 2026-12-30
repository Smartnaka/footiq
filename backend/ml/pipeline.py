from __future__ import annotations

from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, classification_report, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

        # Reserve the outer test period for one final, untouched evaluation.
        inner_dates = sorted(train.Date.unique())
        inner_cutoff = inner_dates[int(len(inner_dates) * 0.8)]
        inner_train = train[train.Date < inner_cutoff]
        inner_valid = train[train.Date >= inner_cutoff]
        if len(inner_train) < 100 or len(inner_valid) < 20:
            raise RuntimeError("Not enough data for chronological model-selection validation.")

        X_inner_train = inner_train[FEATURE_COLUMNS]
        y_inner_train = inner_train["FTR"]
        X_inner_valid = inner_valid[FEATURE_COLUMNS]
        y_inner_valid = inner_valid["FTR"]
        selection_classes = sorted(y_inner_train.unique().tolist())
        if set(y_inner_valid.unique()) - set(selection_classes):
            raise RuntimeError("Inner validation contains an outcome class absent from its training period.")

        candidates = {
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
        }

        candidate_metrics = {}
        for name, candidate in candidates.items():
            candidate.fit(X_inner_train, y_inner_train)
            probabilities = candidate.predict_proba(X_inner_valid)
            model_classes = list(candidate.named_steps["model"].classes_)
            aligned = [[probabilities[i][model_classes.index(label)] for label in selection_classes]
                       for i in range(len(probabilities))]
            candidate_metrics[name] = {
                "validation_accuracy": round(float(accuracy_score(
                    y_inner_valid, candidate.predict(X_inner_valid),
                )), 4),
                "validation_log_loss": round(float(log_loss(
                    y_inner_valid, aligned, labels=selection_classes,
                )), 4),
            }

        # Choose using inner validation only, then refit on all outer training data.
        best_name = min(candidate_metrics, key=lambda name: candidate_metrics[name]["validation_log_loss"])
        outcome_model = candidates[best_name]
        outcome_model.fit(X_train, y_train)
        probabilities = outcome_model.predict_proba(X_test)
        model_classes = list(outcome_model.named_steps["model"].classes_)
        aligned_probabilities = [[probabilities[i][model_classes.index(label)] for label in classes]
                                 for i in range(len(probabilities))]
        predictions = outcome_model.predict(X_test)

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

        metrics = {
            "matches_used": int(len(usable)),
            "training_matches": int(len(train)),
            "testing_matches": int(len(test)),
            "train_period": f"{train.Date.min().date()} to {train.Date.max().date()}",
            "test_period": f"{test.Date.min().date()} to {test.Date.max().date()}",
            "outcome_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "outcome_log_loss": round(float(log_loss(y_test, aligned_probabilities, labels=classes)), 4),
            "baseline": {
                "majority_class": str(y_train.value_counts().idxmax()),
                "majority_accuracy": round(baseline_accuracy, 4),
                "prior_log_loss": round(baseline_log_loss, 4),
            },
            "candidate_models": candidate_metrics,
            "selected_model": best_name,
            "home_goals_mae": round(float(mean_absolute_error(
                test.FTHG, home_goals_model.predict(X_test),
            )), 4),
            "away_goals_mae": round(float(mean_absolute_error(
                test.FTAG, away_goals_model.predict(X_test),
            )), 4),
            "outcome_report": classification_report(
                y_test, predictions, output_dict=True, zero_division=0,
            ),
            "classes": classes,
            "feature_count": len(FEATURE_COLUMNS),
            "model": f"{best_name} + RandomForestRegressor",
            "validation": (
                "Chronological 80/20 date holdout. All features are calculated from "
                "strictly prior match dates; fixtures on the same date share one snapshot. "
                "Classifier selection uses an inner chronological validation split; the outer test period remains untouched."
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
