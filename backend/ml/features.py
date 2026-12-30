from __future__ import annotations

import pandas as pd

ROLLING_WINDOWS = (5, 10)
INITIAL_ELO = 1500.0
ELO_K = 20.0
HOME_ADVANTAGE_ELO = 60.0


def _avg(history: list[dict], key: str, window: int) -> float:
    recent = history[-window:]
    return sum(item[key] for item in recent) / len(recent) if recent else 0.0


def _team_features(history: list[dict], prefix: str) -> dict:
    result = {
        f"{prefix}_matches_played": len(history),
        f"{prefix}_rest_days": 7,
    }
    if history:
        result[f"{prefix}_rest_days"] = min(max((history[-1]["date"] - history[-1]["date"]).days, 0), 30)
    for window in ROLLING_WINDOWS:
        suffix = f"last_{window}"
        for source, target in (
            ("points", "points_avg"),
            ("gf", "goals_for_avg"),
            ("ga", "goals_against_avg"),
            ("gd", "goal_diff_avg"),
            ("win", "win_rate"),
        ):
            result[f"{prefix}_{suffix}_{target}"] = _avg(history, source, window)
    return result


def _form_features(history: list[dict], prefix: str, current_date: pd.Timestamp) -> dict:
    result = _team_features(history, prefix)
    if history:
        result[f"{prefix}_rest_days"] = min(max((current_date - history[-1]["date"]).days, 0), 30)
    return result


def _elo_expected(home_elo: float, away_elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((away_elo - (home_elo + HOME_ADVANTAGE_ELO)) / 400.0))


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe pre-match features; same-date fixtures share one snapshot."""
    team_history: dict[str, list[dict]] = {}
    venue_history: dict[tuple[str, str], list[dict]] = {}
    h2h_history: dict[tuple[str, str], list[dict]] = {}
    elo: dict[str, float] = {}
    table_points: dict[str, int] = {}
    table_gd: dict[str, int] = {}
    table_played: dict[str, int] = {}
    rows: list[dict] = []

    ordered = matches.sort_values(["Date", "HomeTeam", "AwayTeam"])
    for match_date, day_matches in ordered.groupby("Date", sort=True):
        for match in day_matches.itertuples(index=False):
            home, away = match.HomeTeam, match.AwayTeam
            home_hist = team_history.get(home, [])
            away_hist = team_history.get(away, [])
            home_venue = venue_history.get((home, "home"), [])
            away_venue = venue_history.get((away, "away"), [])
            meetings = h2h_history.get((home, away), [])
            home_elo = elo.get(home, INITIAL_ELO)
            away_elo = elo.get(away, INITIAL_ELO)

            row = {
                "Date": match.Date,
                "HomeTeam": home,
                "AwayTeam": away,
                **_form_features(home_hist, "home", match.Date),
                **_form_features(away_hist, "away", match.Date),
                "home_venue_points_avg": _avg(home_venue, "points", 5),
                "home_venue_goals_for_avg": _avg(home_venue, "gf", 5),
                "home_venue_goals_against_avg": _avg(home_venue, "ga", 5),
                "away_venue_points_avg": _avg(away_venue, "points", 5),
                "away_venue_goals_for_avg": _avg(away_venue, "gf", 5),
                "away_venue_goals_against_avg": _avg(away_venue, "ga", 5),
                "home_elo": home_elo,
                "away_elo": away_elo,
                "elo_difference": home_elo + HOME_ADVANTAGE_ELO - away_elo,
                "home_table_points_per_game": table_points.get(home, 0) / max(table_played.get(home, 0), 1),
                "away_table_points_per_game": table_points.get(away, 0) / max(table_played.get(away, 0), 1),
                "home_table_goal_diff_per_game": table_gd.get(home, 0) / max(table_played.get(home, 0), 1),
                "away_table_goal_diff_per_game": table_gd.get(away, 0) / max(table_played.get(away, 0), 1),
                "h2h_matches": len(meetings),
                "h2h_home_points_avg": _avg(meetings, "home_points", 5),
                "h2h_goal_diff_avg": _avg(meetings, "goal_diff", 5),
                "FTHG": int(match.FTHG),
                "FTAG": int(match.FTAG),
                "FTR": match.FTR,
            }
            rows.append(row)

        # Update histories only after every fixture on this date has its features.
        for match in day_matches.itertuples(index=False):
            home, away = match.HomeTeam, match.AwayTeam
            hg, ag = float(match.FTHG), float(match.FTAG)
            home_points = 3 if hg > ag else 1 if hg == ag else 0
            away_points = 3 if ag > hg else 1 if hg == ag else 0
            home_result = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
            expected_home = _elo_expected(elo.get(home, INITIAL_ELO), elo.get(away, INITIAL_ELO))
            elo[home] = elo.get(home, INITIAL_ELO) + ELO_K * (home_result - expected_home)
            elo[away] = elo.get(away, INITIAL_ELO) - ELO_K * (home_result - expected_home)

            home_item = {"date": match.Date, "points": home_points, "gf": hg, "ga": ag,
                         "gd": hg - ag, "win": float(hg > ag)}
            away_item = {"date": match.Date, "points": away_points, "gf": ag, "ga": hg,
                         "gd": ag - hg, "win": float(ag > hg)}
            team_history.setdefault(home, []).append(home_item)
            team_history.setdefault(away, []).append(away_item)
            venue_history.setdefault((home, "home"), []).append(home_item)
            venue_history.setdefault((away, "away"), []).append(away_item)
            h2h_history.setdefault((home, away), []).append({
                "home_points": home_points, "goal_diff": hg - ag,
            })
            table_points[home] = table_points.get(home, 0) + home_points
            table_points[away] = table_points.get(away, 0) + away_points
            table_gd[home] = table_gd.get(home, 0) + int(hg - ag)
            table_gd[away] = table_gd.get(away, 0) + int(ag - hg)
            table_played[home] = table_played.get(home, 0) + 1
            table_played[away] = table_played.get(away, 0) + 1

    return pd.DataFrame(rows)


FEATURE_COLUMNS = [
    "home_matches_played", "away_matches_played",
    "home_last_5_points_avg", "away_last_5_points_avg",
    "home_last_10_points_avg", "away_last_10_points_avg",
    "home_last_5_goals_for_avg", "away_last_5_goals_for_avg",
    "home_last_10_goals_for_avg", "away_last_10_goals_for_avg",
    "home_last_5_goals_against_avg", "away_last_5_goals_against_avg",
    "home_last_10_goals_against_avg", "away_last_10_goals_against_avg",
    "home_last_5_goal_diff_avg", "away_last_5_goal_diff_avg",
    "home_last_10_goal_diff_avg", "away_last_10_goal_diff_avg",
    "home_last_5_win_rate", "away_last_5_win_rate",
    "home_last_10_win_rate", "away_last_10_win_rate",
    "home_rest_days", "away_rest_days",
    "home_venue_points_avg", "home_venue_goals_for_avg", "home_venue_goals_against_avg",
    "away_venue_points_avg", "away_venue_goals_for_avg", "away_venue_goals_against_avg",
    "home_elo", "away_elo", "elo_difference",
    "home_table_points_per_game", "away_table_points_per_game",
    "home_table_goal_diff_per_game", "away_table_goal_diff_per_game",
    "h2h_matches", "h2h_home_points_avg", "h2h_goal_diff_avg",
]
