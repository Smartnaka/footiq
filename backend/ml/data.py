from __future__ import annotations

from pathlib import Path
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Football-Data season codes: 2324 = 2023/24, 2425 = 2024/25, etc.
SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/E0.csv"


def load_matches() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for season in SEASONS:
        url = BASE_URL.format(season=season)
        try:
            response = requests.get(url, timeout=20, headers={"User-Agent": "FootIQ/0.1"})
            response.raise_for_status()
            from io import BytesIO
            frame = pd.read_csv(BytesIO(response.content), encoding="latin-1")
            required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
            if required.issubset(frame.columns):
                frame["Season"] = season
                frames.append(frame)
        except (requests.RequestException, pd.errors.ParserError, ValueError):
            continue

    if not frames:
        raise RuntimeError("Could not download EPL match data. Check your internet connection or Football-Data.co.uk availability.")

    data = pd.concat(frames, ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, errors="coerce")
    for col in ["FTHG", "FTAG"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    data = data.sort_values("Date").drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="last")
    return data.reset_index(drop=True)
