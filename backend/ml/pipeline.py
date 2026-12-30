from __future__ import annotations

from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss, classification_report, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.data import load_matches
from ml.features import build_features, FEATURE_COLUMNS

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = ARTIFACT_DIR / "footiq_models.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


class FootballPredictionPipeline:
    def __init__(self):
        self.models = None
        self.feature_frame = None

    def _load(self):
        if self.models is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError("Model artifacts not found")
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
        # Split on a date boundary so fixtures from one match date cannot land
        # on opposite sides of the train/test boundary.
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
        outcome_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", HistGradientBoostingClassifier(
                max_iter=180, learning_rate=0.06, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=42,
            )),
        ])
        outcome_model.fit(X_train, y_train)
        predictions = outcome_model.predict(X_test)
        probabilities = outcome_model.predict_proba(X_test)
        classes = list(outcome_model.named_steps["model"].classes_)

        home_goals_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=160, min_samples_leaf=4, random_state=42, n_jobs=-1,
            )),
        ])
        away_goals_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=160, min_samples_leaf=4, random_state=43, n_jobs=-1,
            )),
        ])
        home_goals_model.fit(X_train, train["FTHG"])
        away_goals_model.fit(X_train, train["FTAG"])

        majority_class = str(y_train.value_counts().idxmax())
        majority_accuracy = float((y_test == majority_class).mean())
        uniform_probabilities = [[1.0 / len(classes)] * len(classes) for _ in range(len(test))]
        metrics = {
            "matches_used": int(len(usable)),
            "training_matches": int(len(train)),
            "testing_matches": int(len(test)),
            "train_period": f"{train.Date.min().date()} to {train.Date.max().date()}",
            "test_period": f"{test.Date.min().date()} to {test.Date.max().date()}",
            "outcome_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "outcome_log_loss": round(float(log_loss(y_test, probabilities, labels=classes)), 4),
            "baseline": {
                "majority_class": majority_class,
                "majority_accuracy": round(majority_accuracy, 4),
                "uniform_log_loss": round(float(log_loss(
                    y_test, uniform_probabilities, labels=classes,
                )), 4),
            },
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
            "model": "HistGradientBoostingClassifier + RandomForestRegressor",
            "validation": (
                "Chronological 80/20 holdout; features use prior match dates only. "
                "Fixtures sharing a date use the same pre-date history snapshot."
            ),
        }
        self.models = {
            "outcome": outcome_model,
            "home_goals": home_goals_model,
            "away_goals": away_goals_model,
            "features": FEATURE_COLUMNS,
            "teams": sorted(set(matches.HomeTeam) | set(matches.AwayTeam)),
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

    def _latest_team_form(self, team: str) -> dict:
        """Calculate a team's latest form from all home and away appearances."""
        frame = self.feature_frame.sort_values("Date")
        history = []
        for match in frame.itertuples(index=False):
            if match.HomeTeam == team:
                goals_for, goals_against = float(match.FTHG), float(match.FTAG)
                points = 3 if goals_for > goals_against else 1 if goals_for == goals_against else 0
                history.append({
                    "date": match.Date, "points": points, "gf": goals_for,
                    "ga": goals_against, "gd": goals_for - goals_against,
                    "win": float(goals_for > goals_against),
                })
            elif match.AwayTeam == team:
                goals_for, goals_against = float(match.FTAG), float(match.FTHG)
                points = 3 if goals_for > goals_against else 1 if goals_for == goals_against else 0
                history.append({
                    "date": match.Date, "points": points, "gf": goals_for,
                    "ga": goals_against, "gd": goals_for - goals_against,
                    "win": float(goals_for > goals_against),
                })

        if not history:
            raise ValueError(f"No match history found for {team}.")

        recent = history[-5:]
        average = lambda key: sum(item[key] for item in recent) / len(recent)
        return {
            "matches_played": len(history),
            "points_avg": average("points"),
            "goals_for_avg": average("gf"),
            "goals_against_avg": average("ga"),
            "goal_diff_avg": average("gd"),
            "win_rate": average("win"),
        }

    def predict(self, home_team: str, away_team: str):
        models = self._load()
        if home_team == away_team:
            raise ValueError("Home and away teams must be different.")
        known = set(models["teams"])
        if home_team not in known or away_team not in known:
            raise ValueError(f"Unknown team. Choose from: {', '.join(sorted(known))}")

        home_form = self._latest_team_form(home_team)
        away_form = self._latest_team_form(away_team)
        row = {
            "home_matches_played": home_form["matches_played"],
            "away_matches_played": away_form["matches_played"],
            "home_points_avg": home_form["points_avg"],
            "away_points_avg": away_form["points_avg"],
            "home_goals_for_avg": home_form["goals_for_avg"],
            "away_goals_for_avg": away_form["goals_for_avg"],
            "home_goals_against_avg": home_form["goals_against_avg"],
            "away_goals_against_avg": away_form["goals_against_avg"],
            "home_goal_diff_avg": home_form["goal_diff_avg"],
            "away_goal_diff_avg": away_form["goal_diff_avg"],
            "home_win_rate": home_form["win_rate"],
            "away_win_rate": away_form["win_rate"],
            "home_rest_days": 7,
            "away_rest_days": 7,
        }
        X = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        probabilities = models["outcome"].predict_proba(X)[0]
        class_labels = models["outcome"].named_steps["model"].classes_
        outcome = {"H": "home_win", "D": "draw", "A": "away_win"}
        probability_map = {
            outcome[label]: round(float(prob), 4)
            for label, prob in zip(class_labels, probabilities)
        }
        home_goals = max(0.0, float(models["home_goals"].predict(X)[0]))
        away_goals = max(0.0, float(models["away_goals"].predict(X)[0]))
        return {
            "home_team": home_team,
            "away_team": away_team,
            "probabilities": probability_map,
            "expected_goals": {
                "home": round(home_goals, 2),
                "away": round(away_goals, 2),
            },
            "most_likely_outcome": max(probability_map, key=probability_map.get),
            "model_note": (
                "Experimental estimates based on the latest historical team form; "
                "not guarantees or betting advice."
            ),
            "feature_snapshot": row,
        }
