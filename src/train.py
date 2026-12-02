"""Train the taxi trip-duration model, save it locally and log it to MLflow.

Usage:
    uv run dvc repro                   # full pipeline with params.yaml
    uv run python -m src.train [--year 2024] [--month 1] [--color green]
"""

import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import click
import joblib
import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline

from src.download import ROOT_DIR, download_data
from src.preprocess import FEATURES, TARGET, preprocess

MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
METRICS_PATH = ROOT_DIR / "reports" / "metrics.json"
EXPERIMENT_NAME = "green-taxi-monitoring"
REGISTERED_MODEL_NAME = "green-taxi-ride-duration"
# Reference data for drift monitoring, stored next to the model in the MLflow run.
REFERENCE_ARTIFACT = "reference/reference.parquet"

logging.getLogger("mlflow.utils").setLevel(logging.WARNING)


def split(df: pd.DataFrame, test_size: float, random_state: int):
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size, random_state=random_state
    )


def train(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit DictVectorizer (one-hot zones) + LinearRegression."""
    pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(X_train.to_dict(orient="records"), y_train)
    return pipeline


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """Return the RMSE in minutes."""
    return float(root_mean_squared_error(y, pipeline.predict(X.to_dict(orient="records"))))


def file_md5(path: Path) -> str:
    """Same hash DVC records in dvc.lock, so a run can be traced to its data version."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def log_reference(pipeline: Pipeline, X_test: pd.DataFrame) -> None:
    """Log the test features + predictions as the drift reference of this model."""
    reference = X_test.copy()
    reference["prediction"] = pipeline.predict(X_test.to_dict(orient="records"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(REFERENCE_ARTIFACT).name
        reference.to_parquet(path, index=False)
        mlflow.log_artifact(str(path), artifact_path=str(Path(REFERENCE_ARTIFACT).parent))


def save_model(pipeline: Pipeline, path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def register_model(model_info, run_id: str) -> str:
    """Register the logged model and point the `production` alias at it."""
    client = MlflowClient()
    try:
        client.create_registered_model(
            name=REGISTERED_MODEL_NAME,
            tags={"framework": "scikit-learn"},
            description="Model to predict ride duration in NYC",
        )
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    mv = client.create_model_version(
        name=REGISTERED_MODEL_NAME,
        source=model_info.model_uri,
        model_id=model_info.model_id,
        run_id=run_id,
    )
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "production", mv.version)
    return mv.version


@click.command()
@click.option("--year", default=2024, show_default=True)
@click.option("--month", default=1, show_default=True)
@click.option("--color", default="green", show_default=True)
@click.option("--test-size", default=0.2, show_default=True)
@click.option("--random-state", default=42, show_default=True)
def main(year: int, month: int, color: str, test_size: float, random_state: int) -> None:
    # MLflow prints an emoji link when logging to a server; don't crash on
    # Windows consoles (cp1252) that cannot encode it.
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    data_file = download_data(year, month, color)
    df_raw = pd.read_parquet(data_file)
    df = preprocess(df_raw)
    X_train, X_test, y_train, y_test = split(df, test_size, random_state)

    with mlflow.start_run() as run:
        mlflow.set_tags(
            {
                "model": "linear regression",
                "developer": "Florian Ebner",
                "dataset": f"{color}-taxi",
                "features": FEATURES,
                "target": TARGET,
                "data_file": data_file.name,
                "data_md5": file_md5(data_file),
            }
        )
        mlflow.log_params(
            {
                "year": year,
                "month": month,
                "color": color,
                "test_size": test_size,
                "random_state": random_state,
                "model_type": "DictVectorizer+LinearRegression",
            }
        )

        pipeline = train(X_train, y_train)
        metrics = {
            "rmse_train": evaluate(pipeline, X_train, y_train),
            "rmse_test": evaluate(pipeline, X_test, y_test),
            "rows_before_filtering": len(df_raw),
            "rows_after_filtering": len(df),
        }
        mlflow.log_metrics(metrics)

        model_path = save_model(pipeline)
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n": identical bytes (and DVC hash) on Windows and Linux CI
        METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", newline="\n")
        mlflow.log_artifact(str(METRICS_PATH), artifact_path="reports")
        log_reference(pipeline, X_test)

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="mlflow-model", serialization_format="skops"
        )
        version = register_model(model_info, run.info.run_id)

    click.echo(json.dumps(metrics, indent=2))
    click.echo(f"Saved model: {model_path.relative_to(ROOT_DIR)}")
    click.echo(f"Registered {REGISTERED_MODEL_NAME} v{version} as 'production'")


if __name__ == "__main__":
    main()
