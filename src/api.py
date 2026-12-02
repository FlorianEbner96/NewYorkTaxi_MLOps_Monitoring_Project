"""Prediction API for the green taxi trip-duration model.

Loads `green-taxi-ride-duration@production` (model + drift reference) from the
MLflow model registry, exposes Prometheus metrics and Evidently drift monitoring.

Usage:
    uv run uvicorn src.api:app --reload --port 8000
"""

import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter

import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import Response

from src.monitoring import REPORT_PATH, DriftMonitor
from src.train import REFERENCE_ARTIFACT, REGISTERED_MODEL_NAME

MODEL_ALIAS = "production"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logging.getLogger("mlflow.utils").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# Service health
HTTP_REQUESTS = Counter(
    "http_requests_total", "HTTP requests handled", ["method", "endpoint", "status"]
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds", "HTTP request latency in seconds", ["endpoint"]
)
# Pipeline: which model is served and how it was trained
MODEL_VERSION = Gauge("model_version", "Registry version of the served model")
MODEL_TRAINED = Gauge(
    "model_trained_timestamp_seconds", "Unix time the served model's training run started"
)
MODEL_RMSE = Gauge("model_rmse_test_minutes", "Test RMSE of the served model (minutes)")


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


def load_production_model() -> None:
    """Load model, metadata and drift reference of `production` into app.state."""
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    client = MlflowClient()
    version = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, MODEL_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version.version}")
    run = client.get_run(version.run_id)

    try:
        reference_path = mlflow.artifacts.download_artifacts(
            run_id=version.run_id, artifact_path=REFERENCE_ARTIFACT
        )
        monitor = DriftMonitor(pd.read_parquet(reference_path))
    except Exception:
        logger.warning("No drift reference in run %s, monitoring disabled", version.run_id)
        monitor = None

    app.state.model, app.state.model_version = model, str(version.version)
    app.state.monitor = monitor
    MODEL_VERSION.set(int(version.version))
    MODEL_TRAINED.set(run.info.start_time / 1000)
    MODEL_RMSE.set(run.data.metrics.get("rmse_test", float("nan")))
    logger.info("Serving %s version %s", REGISTERED_MODEL_NAME, version.version)


def ensure_model() -> None:
    """Load the model on first use, so the API can start before a model is registered."""
    if getattr(app.state, "model", None) is not None:
        return
    try:
        load_production_model()
    except Exception as exc:
        logger.warning("Model unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"No '{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}' available. "
            "Start MLflow and run `uv run dvc repro`, then retry.",
        ) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        ensure_model()
    except HTTPException:
        pass  # keep serving /health and /metrics; /predict retries the load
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


@app.middleware("http")
async def track_requests(request: Request, call_next):
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        endpoint = route.path if route else "unmatched"
        HTTP_REQUESTS.labels(request.method, endpoint, str(status)).inc()
        HTTP_LATENCY.labels(endpoint).observe(perf_counter() - start)


@app.get("/health")
def health() -> dict[str, str | None]:
    model_loaded = getattr(app.state, "model", None) is not None
    return {
        "status": "ok" if model_loaded else "model unavailable",
        "model": f"{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}",
        "model_version": getattr(app.state, "model_version", None),
    }


@app.post("/predict")
def predict(ride: TaxiRide) -> TaxiRidePrediction:
    ensure_model()
    # Same feature handling as src/preprocess.py: location IDs are categories.
    features = {
        "PULocationID": str(ride.PULocationID),
        "DOLocationID": str(ride.DOLocationID),
        "trip_distance": ride.trip_distance,
    }
    duration = float(app.state.model.predict([features])[0])
    if app.state.monitor is not None:
        app.state.monitor.add({**features, "prediction": duration})
    return TaxiRidePrediction(
        **ride.model_dump(),
        duration_minutes=round(duration, 2),
        model_version=app.state.model_version,
    )


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/report", response_class=FileResponse)
def report():
    """Latest Evidently drift report (after the first 500 predictions)."""
    if not REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="No drift report yet: send more predictions.")
    return FileResponse(REPORT_PATH, media_type="text/html")
