"""Prediction API for the green taxi trip-duration model.

Loads `green-taxi-ride-duration@production` from the MLflow model registry on startup.

Usage:
    uv run uvicorn src.api:app --reload --port 8000
"""

import logging
import os
from contextlib import asynccontextmanager

import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from src.train import REGISTERED_MODEL_NAME

MODEL_ALIAS = "production"

logging.getLogger("mlflow.utils").setLevel(logging.WARNING)


class TaxiRide(BaseModel):
    """A completed trip (historical replay, not a pickup-time estimate)."""

    model_config = ConfigDict(extra="forbid")

    PULocationID: int = Field(ge=1, description="Pickup TLC taxi zone ID", examples=[74])
    DOLocationID: int = Field(ge=1, description="Dropoff TLC taxi zone ID", examples=[75])
    trip_distance: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Taximeter distance in miles, measured during the trip",
        examples=[2.0],
    )


class TaxiRidePrediction(TaxiRide):
    duration_minutes: float = Field(description="Predicted trip duration in minutes")
    model_version: str = Field(description="Registry version that made the prediction")


def load_production_model():
    """Return (sklearn pipeline, version) for the registry alias `production`."""
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    try:
        version = MlflowClient().get_model_version_by_alias(REGISTERED_MODEL_NAME, MODEL_ALIAS)
    except mlflow.exceptions.MlflowException as exc:
        raise RuntimeError(
            f"No '{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}' in the MLflow registry. "
            "Run `uv run dvc repro` first."
        ) from exc
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}")
    return model, str(version.version)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.model_version = load_production_model()
    yield


app = FastAPI(
    title="Green Taxi Trip Duration API",
    description=(
        "Predicts the duration of NYC green taxi trips. Historical replay: "
        "`trip_distance` is the taximeter distance of a completed trip, "
        "not an estimate available at pickup."
    ),
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": f"{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}",
        "model_version": app.state.model_version,
    }


@app.post("/predict")
def predict(ride: TaxiRide) -> TaxiRidePrediction:
    # Same feature handling as src/preprocess.py: location IDs are categories.
    features = {
        "PULocationID": str(ride.PULocationID),
        "DOLocationID": str(ride.DOLocationID),
        "trip_distance": ride.trip_distance,
    }
    duration = float(app.state.model.predict([features])[0])
    return TaxiRidePrediction(
        **ride.model_dump(),
        duration_minutes=round(duration, 2),
        model_version=app.state.model_version,
    )
