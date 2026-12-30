# FootIQ

Football intelligence and prediction engine. FootIQ analyses historical match data, builds pre-match team features, estimates match outcomes and expected goals, and exposes results through an API.

## MVP
- English Premier League historical match ingestion from Football-Data.co.uk.
- Leakage-aware pre-match team form features.
- Chronological model evaluation.
- 1X2 outcome probabilities and expected goals.
- FastAPI endpoints for health, training, teams, metrics and predictions.

## Run locally

```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs and call `POST /api/v1/model/train` once. The training process downloads historical EPL CSV data, builds features, trains the models and saves local artifacts.

## Modelling notes
Features for each historical fixture use only results completed before that fixture. Evaluation uses a chronological holdout rather than a random split. The current MVP estimates match outcomes and team goals; player-level analytics will be added only after integrating a reliable player dataset. Predictions are estimates, not guarantees.


## Dataset collection and exploration

From the `backend` directory, run:

```bash
python -m ml.explore_data
```

This downloads available EPL season CSV files from Football-Data.co.uk, stores the original season files in `backend/data/raw/`, and writes the combined dataset to `backend/data/epl_matches.csv`. Dataset files are intentionally excluded from Git because they can be regenerated.

The script prints the dataset size, date range, teams, result distribution, sample rows and missing-value summary. Review this output before training.
