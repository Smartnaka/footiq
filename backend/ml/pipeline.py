from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier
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
            data = load_matches()
            self.feature_frame = build_features(data)
        return self.models

    def train(self):
        matches = load_matches()
        features = build_features(matches)
        # Drop the first few matches for each team: their form history is not informative.
        usable = features[(features.home_matches_played >= 3) & (features.away_matches_played >= 3)].copy()
        split = int(len(usable) * 0.8)
        train, test = usable.iloc[:split], usable.iloc[split:]
        if len(train) < 100 or len(test) < 20:
            raise RuntimeError("Not enough historical matches to train and evaluate the model.")

        X_train, X_test = train[FEATURE_COLUMNS], test[FEATURE_COLUMNS]
        y_train, y_test = train["FTR"], test["FTR"]
        outcome_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", HistGradientBoostingClassifier(max_iter=180, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)),
        ])
        outcome_model.fit(X_train, y_train)
        predictions = outcome_model.predict(X_test)
        probabilities = outcome_model.predict_proba(X_test)
        classes = list(outcome_model.named_steps["model"].classes_)

        home_goals_model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", RandomForestRegressor(n_estimators=160, min_samples_leaf=4, random_state=42, n_jobs=-1))])
        away_goals_model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", RandomForestRegressor(n_estimators=160, min_samples_leaf=4, random_state=43, n_jobs=-1))])
        home_goals_model.fit(X_train, train["FTHG"])
        away_goals_model.fit(X_train, train["FTAG"])

        metrics = {
            "matches_used": int(len(usable)),
            "training_matches": int(len(train)),
            "testing_matches": int(len(test)),
            "train_period": f"{train.Date.min().date()} to {train.Date.max().date()}",
            "test_period": f"{test.Date.min().date()} to {test.Date.max().date()}",
            "outcome_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "outcome_log_loss": round(float(log_loss(y_test, probabilities, labels=classes)), 4),
            "home_goals_mae": round(float(mean_absolute_error(test.FTHG, home_goals_model.predict(X_test))), 4),
            "away_goals_mae": round(float(mean_absolute_error(test.FTAG, away_goals_model.predict(X_test))), 4),
            "outcome_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
            "classes": classes,
            "model": "HistGradientBoostingClassifier + RandomForestRegressor",
            "validation": "Chronological 80/20 holdout; features use prior matches only.",
        }
        self.models = {"outcome": outcome_model, "home_goals": home_goals_model, "away_goals": away_goals_model, "features": FEATURE_COLUMNS, "teams": sorted(set(matches.HomeTeam) | set(matches.AwayTeam))}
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

        frame = self.feature_frame.sort_values("Date")
        latest = frame.iloc[-1]
        def latest_form(team: str, venue: str):
            # Use the latest available team-level rolling form from its historical fixtures.
            col = "HomeTeam" if venue == "home" else "AwayTeam"
            subset = frame[frame[col] == team].tail(5)
            if subset.empty:
                return None
            if venue == "home":
                return {
                    "matches_played": int(subset.home_matches_played.iloc[-1]) + 1,
                    "points_avg": float(subset.home_points_avg.iloc[-1]),
                    "goals_for_avg": float(subset.home_goals_for_avg.iloc[-1]),
                    "goals_against_avg": float(subset.home_goals_against_avg.iloc[-1]),
                    "goal_diff_avg": float(subset.home_goal_diff_avg.iloc[-1]),
                    "win_rate": float(subset.home_win_rate.iloc[-1]),
                }
            return {
                "matches_played": int(subset.away_matches_played.iloc[-1]) + 1,
                "points_avg": float(subset.away_points_avg.iloc[-1]),
                "goals_for_avg": float(subset.away_goals_for_avg.iloc[-1]),
                "goals_against_avg": float(subset.away_goals_against_avg.iloc[-1]),
                "goal_diff_avg": float(subset.away_goal_diff_avg.iloc[-1]),
                "win_rate": float(subset.away_win_rate.iloc[-1]),
            }

        h = latest_form(home_team, "home")
        a = latest_form(away_team, "away")
        row = {"home_matches_played": h["matches_played"], "away_matches_played": a["matches_played"],
               "home_points_avg": h["points_avg"], "away_points_avg": a["points_avg"],
               "home_goals_for_avg": h["goals_for_avg"], "away_goals_for_avg": a["goals_for_avg"],
               "home_goals_against_avg": h["goals_against_avg"], "away_goals_against_avg": a["goals_against_avg"],
               "home_goal_diff_avg": h["goal_diff_avg"], "away_goal_diff_avg": a["goal_diff_avg"],
               "home_win_rate": h["win_rate"], "away_win_rate": a["win_rate"],
               "home_rest_days": 7, "away_rest_days": 7}
        X = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        probabilities = models["outcome"].predict_proba(X)[0]
        class_labels = models["outcome"].named_steps["model"].classes_
        outcome = {"H": "home_win", "D": "draw", "A": "away_win"}
        probability_map = {outcome[label]: round(float(prob), 4) for label, prob in zip(class_labels, probabilities)}
        home_goals = max(0.0, float(models["home_goals"].predict(X)[0]))
        away_goals = max(0.0, float(models["away_goals"].predict(X)[0]))
        return {"home_team": home_team, "away_team": away_team, "probabilities": probability_map,
                "expected_goals": {"home": round(home_goals, 2), "away": round(away_goals, 2)},
                "most_likely_outcome": max(probability_map, key=probability_map.get),
                "model_note": "Experimental estimates based on historical team form; not guarantees.",
                "feature_snapshot": row}
