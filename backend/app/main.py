from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml.pipeline import FootballPredictionPipeline

app = FastAPI(
    title="FootIQ API",
    description="Football analytics and match prediction API.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = FootballPredictionPipeline()


class PredictionRequest(BaseModel):
    home_team: str = Field(min_length=2, examples=["Arsenal"])
    away_team: str = Field(min_length=2, examples=["Chelsea"])


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "service": "footiq-api", "version": "0.1.0"}


@app.get("/api/v1/teams")
def teams():
    try:
        return {"teams": pipeline.available_teams()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/model/train")
def train_model():
    try:
        return pipeline.train()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model training failed: {exc}") from exc


@app.post("/api/v1/predict")
def predict_match(payload: PredictionRequest):
    try:
        return pipeline.predict(payload.home_team, payload.away_team)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Train the model first using POST /api/v1/model/train.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/v1/model/metrics")
def model_metrics():
    try:
        return pipeline.metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="No trained model found. Train the model first.") from exc
