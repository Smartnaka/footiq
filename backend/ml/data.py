from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Football-Data season codes: 2324 means the 2023/24 season.
# The current season may be partial. Missing seasons are skipped safely.
SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
REQUIRED_COLUMNS = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}


def load_matches(force_download: bool = False) -> pd.DataFrame:
    """Download EPL season CSVs, cache the raw files, and return cleaned matches."""
    combined_path = DATA_DIR / "epl_matches.csv"
    if combined_path.exists() and not force_download:
        cached = pd.read_csv(combined_path)
        # Keep the original date strings intact. _clean() parses them with
        # dayfirst=True to match Football-Data.co.uk date formatting.
        return _clean(cached)

    frames: list[pd.DataFrame] = []
    downloaded_seasons: list[str] = []

    for season in SEASONS:
        raw_path = RAW_DIR / f"epl_{season}.csv"
        try:
            if raw_path.exists() and not force_download:
                frame = pd.read_csv(raw_path, encoding="latin-1")
            else:
                response = requests.get(
                    BASE_URL.format(season=season),
                    timeout=25,
                    headers={"User-Agent": "FootIQ/0.1 (football analytics project)"},
                )
                response.raise_for_status()
                frame = pd.read_csv(BytesIO(response.content), encoding="latin-1")
                if not REQUIRED_COLUMNS.issubset(frame.columns):
                    continue
                frame.to_csv(raw_path, index=False)

            if REQUIRED_COLUMNS.issubset(frame.columns):
                frame["Season"] = season
                frames.append(frame)
                downloaded_seasons.append(season)
        except (requests.RequestException, pd.errors.ParserError, UnicodeDecodeError, ValueError):
            # Some historical/current season URLs may be unavailable or temporarily malformed.
            continue

    if not frames:
        raise RuntimeError(
            "No EPL data could be loaded. Check your internet connection and "
            "whether Football-Data.co.uk is reachable."
        )

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(combined_path, index=False)
    cleaned = _clean(combined)
    print(f"Loaded {len(cleaned):,} EPL matches from seasons: {', '.join(downloaded_seasons)}")
    print(f"Combined dataset saved to: {combined_path}")
    return cleaned


def _clean(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, errors="coerce")
    for column in ["FTHG", "FTAG"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    data = data[data["FTR"].isin(["H", "D", "A"])]
    data["FTHG"] = data["FTHG"].astype(int)
    data["FTAG"] = data["FTAG"].astype(int)
    data = data.sort_values("Date").drop_duplicates(
        subset=["Date", "HomeTeam", "AwayTeam"], keep="last"
    )
    return data.reset_index(drop=True)
