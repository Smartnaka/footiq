from __future__ import annotations

import pandas as pd

ROLLING_WINDOW = 5


def _average(history: list[dict], key: str) -> float:
    recent = history[-ROLLING_WINDOW:]
    return sum(item[key] for item in recent) / len(recent) if recent else 0.0


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build pre-match features. Fixtures on the same date share the same prior-history snapshot."""
    team_history: dict[str, list[dict]] = {}
    rows: list[dict] = []

    ordered = matches.sort_values(["Date", "HomeTeam", "AwayTeam"])
    for match_date, day_matches in ordered.groupby("Date", sort=True):
        # Build every fixture's features before adding any result from this date.
        for match in day_matches.itertuples(index=False):
            home, away = match.HomeTeam, match.AwayTeam
            home_hist = team_history.get(home, [])
            away_hist = team_history.get(away, [])

            row = {
                "Date": match.Date,
                "HomeTeam": home,
                "AwayTeam": away,
                "home_matches_played": len(home_hist),
                "away_matches_played": len(away_hist),
                "home_points_avg": _average(home_hist, "points"),
                "away_points_avg": _average(away_hist, "points"),
                "home_goals_for_avg": _average(home_hist, "gf"),
                "away_goals_for_avg": _average(away_hist, "gf"),
                "home_goals_against_avg": _average(home_hist, "ga"),
                "away_goals_against_avg": _average(away_hist, "ga"),
                "home_goal_diff_avg": _average(home_hist, "gd"),
                "away_goal_diff_avg": _average(away_hist, "gd"),
                "home_win_rate": _average(home_hist, "win"),
                "away_win_rate": _average(away_hist, "win"),
                "home_rest_days": min((match.Date - home_hist[-1]["date"]).days, 30) if home_hist else 7,
                "away_rest_days": min((match.Date - away_hist[-1]["date"]).days, 30) if away_hist else 7,
                "FTHG": int(match.FTHG),
                "FTAG": int(match.FTAG),
                "FTR": match.FTR,
            }
            rows.append(row)

        # Only after all fixtures on this date have features, add their outcomes.
        for match in day_matches.itertuples(index=False):
            home, away = match.HomeTeam, match.AwayTeam
            hg, ag = float(match.FTHG), float(match.FTAG)
            home_points = 3 if hg > ag else 1 if hg == ag else 0
            away_points = 3 if ag > hg else 1 if hg == ag else 0
            team_history.setdefault(home, []).append({
                "date": match.Date, "points": home_points, "gf": hg, "ga": ag,
                "gd": hg - ag, "win": float(hg > ag),
            })
            team_history.setdefault(away, []).append({
                "date": match.Date, "points": away_points, "gf": ag, "ga": hg,
                "gd": ag - hg, "win": float(ag > hg),
            })

    return pd.DataFrame(rows)


FEATURE_COLUMNS = [
    "home_matches_played", "away_matches_played", "home_points_avg", "away_points_avg",
    "home_goals_for_avg", "away_goals_for_avg", "home_goals_against_avg", "away_goals_against_avg",
    "home_goal_diff_avg", "away_goal_diff_avg", "home_win_rate", "away_win_rate",
    "home_rest_days", "away_rest_days",
]
