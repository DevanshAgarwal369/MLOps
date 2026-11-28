"""
FastAPI prediction service for Group G238, Problem MP004.
Lucknow Clean Air Cell — Tomorrow's PM2.5 Prediction.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys

from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel, Field
import yaml

ROOT = Path(__file__).resolve().parents[1]


class JsonFormatter(logging.Formatter):
    """Format log records as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "request"):
            log_entry["request"] = record.request
        if hasattr(record, "prediction"):
            log_entry["prediction"] = record.prediction
        return json.dumps(log_entry)


def configure_logger() -> logging.Logger:
    api_logger = logging.getLogger("mp004.api")
    api_logger.setLevel(logging.INFO)
    api_logger.propagate = False
    if not api_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        api_logger.addHandler(handler)
    return api_logger


logger = configure_logger()
model = None


def get_model_path() -> Path:
    params_path = ROOT / "params.yaml"
    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f) or {}
        rel_path = params.get("data", {}).get("model_output_path")
        if rel_path:
            return ROOT / rel_path
    return ROOT / "models" / "model.joblib"


def load_model():
    model_path = get_model_path()
    return joblib.load(model_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = load_model()
    yield


app = FastAPI(
    title="MP004 Air Quality Prediction API",
    description="Predicts next-day PM2.5 levels for Lucknow air-quality stations.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    pm25_today: float = Field(..., description="Average PM2.5 today (µg/m³)")
    wind_kmph: float = Field(..., ge=0, description="Average wind speed (km/h); must be >= 0")
    humidity_pct: float = Field(..., description="Relative humidity (%)")
    temp_c: float = Field(..., le=70, description="Average temperature (°C); must be <= 70")
    traffic_index: float = Field(..., description="Traffic count index")
    stubble_fires: float = Field(..., description="Satellite stubble fires count within 200 km")
    day_type: str = Field(..., description="Kind of day (weekday, weekend, festival)")
    station_zone: str = Field(..., description="Station zone (Central, Residential, Industrial)")


class PredictResponse(BaseModel):
    prediction: float


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    global model
    if model is None:
        model = load_model()

    request_data = payload.model_dump()
    features_df = pd.DataFrame(
        [
            {
                **request_data,
                "day_type": request_data["day_type"].strip().lower(),
                "station_zone": request_data["station_zone"].strip(),
            }
        ]
    )

    prediction = float(model.predict(features_df)[0])

    logger.info(
        "prediction_completed",
        extra={
            "request": request_data,
            "prediction": prediction,
        },
    )

    return PredictResponse(prediction=prediction)
