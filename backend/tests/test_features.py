import pandas as pd
import pytest

from ml.features import INITIAL_ELO, build_features


def _matches(rows):
    frame = pd.DataFrame(
        rows,
        columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"],
    )
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame


def test_same_date_fixtures_share_the_same_pre_match_snapshot():
    matches = _matches([
        ("2025-08-10", "Arsenal", "Chelsea", 3, 0, "H"),
        ("2025-08-10", "Arsenal", "Liverpool", 0, 2, "A"),
    ])

    features = build_features(matches)

    arsenal_rows = features[features["HomeTeam"] == "Arsenal"]
    assert len(arsenal_rows) == 2
    assert arsenal_rows["home_elo"].tolist() == [INITIAL_ELO, INITIAL_ELO]
    assert arsenal_rows["home_matches_played"].tolist() == [0, 0]


def test_elo_updates_are_aggregated_from_one_matchday_snapshot():
    matches = _matches([
        ("2025-08-10", "Arsenal", "Chelsea", 3, 0, "H"),
        ("2025-08-10", "Arsenal", "Liverpool", 0, 2, "A"),
        ("2025-08-17", "Arsenal", "Newcastle", 1, 1, "D"),
    ])

    features = build_features(matches)
    next_match = features[
        (features["Date"] == pd.Timestamp("2025-08-17"))
        & (features["HomeTeam"] == "Arsenal")
    ].iloc[0]

    # Both same-day results are evaluated against 1500/1500 with home advantage.
    expected = 1500.0 + (
        20.0 * (1.0 - 1.0 / (1.0 + 10.0 ** (-60.0 / 400.0)))
        + 20.0 * (0.0 - 1.0 / (1.0 + 10.0 ** (-60.0 / 400.0)))
    )
    assert next_match["home_elo"] == pytest.approx(expected)


def test_head_to_head_includes_reverse_fixtures_from_current_home_perspective():
    matches = _matches([
        ("2024-08-10", "Arsenal", "Chelsea", 2, 0, "H"),
        ("2025-02-10", "Chelsea", "Arsenal", 0, 1, "A"),
        ("2025-08-10", "Arsenal", "Chelsea", 1, 0, "H"),
    ])

    features = build_features(matches)
    current = features.iloc[-1]

    assert current["h2h_matches"] == 2
    assert current["h2h_home_points_avg"] == pytest.approx(3.0)
    assert current["h2h_goal_diff_avg"] == pytest.approx(1.5)


def test_h2h_features_do_not_include_same_date_results():
    matches = _matches([
        ("2024-08-10", "Arsenal", "Chelsea", 2, 0, "H"),
        ("2025-08-10", "Arsenal", "Chelsea", 4, 0, "H"),
        ("2025-08-10", "Chelsea", "Arsenal", 0, 3, "A"),
    ])

    features = build_features(matches)
    same_day = features[features["Date"] == pd.Timestamp("2025-08-10")]

    assert same_day["h2h_matches"].tolist() == [1, 1]
