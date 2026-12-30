from __future__ import annotations

from ml.data import DATA_DIR, load_matches


def main() -> None:
    matches = load_matches()

    print("\n=== FOOTIQ DATASET OVERVIEW ===")
    print(f"Rows (matches): {len(matches):,}")
    print(f"Columns: {len(matches.columns)}")
    print(f"Date range: {matches['Date'].min().date()} to {matches['Date'].max().date()}")
    print(f"Unique teams: {len(set(matches['HomeTeam']) | set(matches['AwayTeam']))}")
    print(f"Home wins: {(matches['FTR'] == 'H').sum():,}")
    print(f"Draws: {(matches['FTR'] == 'D').sum():,}")
    print(f"Away wins: {(matches['FTR'] == 'A').sum():,}")

    print("\n=== FIRST FIVE MATCHES ===")
    print(matches[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].head().to_string(index=False))

    print("\n=== MISSING VALUES ===")
    missing = matches.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "No missing values in loaded columns.")

    print(f"\nDataset file: {DATA_DIR / 'epl_matches.csv'}")


if __name__ == "__main__":
    main()
