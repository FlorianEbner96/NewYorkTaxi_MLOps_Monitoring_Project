"""Train the taxi trip-duration model, save it locally and log it to MLflow.

Usage:
    uv run python -m src.train [--year 2024] [--month 1] [--color green]
"""

import logging
import os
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

from src.preprocess import FEATURES, ROOT_DIR, TARGET, load_data

MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
EXPERIMENT_NAME = "green-taxi-monitoring"
REGISTERED_MODEL_NAME = "green-taxi-ride-duration"
TEST_SIZE = 0.2
RANDOM_STATE = 42

logging.getLogger("mlflow.utils").setLevel(logging.WARNING)


def split(df: pd.DataFrame):
    """80/20 train/test split, same seed as the notebook baseline."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


def train(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit DictVectorizer (one-hot zones) + LinearRegression."""
    pipeline = make_pipeline(DictVectorizer(), LinearRegression())
    pipeline.fit(X_train.to_dict(orient="records"), y_train)
    return pipeline


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> float:
    """Return the test RMSE in minutes."""
    y_pred = pipeline.predict(X_test.to_dict(orient="records"))
    return float(root_mean_squared_error(y_test, y_pred))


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
def main(year: int, month: int, color: str) -> None:
    load_dotenv()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = split(load_data(year, month, color))

    with mlflow.start_run() as run:
        mlflow.set_tags(
            {
                "model": "linear regression",
                "developer": "Florian Ebner",
                "dataset": f"{color}-taxi",
                "year": year,
                "month": month,
                "features": FEATURES,
                "target": TARGET,
            }
        )
        pipeline = train(X_train, y_train)
        rmse = evaluate(pipeline, X_test, y_test)
        mlflow.log_metric("rmse", rmse)

        model_path = save_model(pipeline)
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="mlflow-model", serialization_format="skops"
        )
        version = register_model(model_info, run.info.run_id)

    click.echo(f"RMSE: {rmse:.4f}")
    click.echo(f"Saved model: {model_path.relative_to(ROOT_DIR)}")
    click.echo(f"Registered {REGISTERED_MODEL_NAME} v{version} as 'production'")


if __name__ == "__main__":
    main()
