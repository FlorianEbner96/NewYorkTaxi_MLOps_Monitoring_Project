"""Download, load and clean the NYC taxi trip data."""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"

FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]
TARGET = "duration"


def download_data(year: int, month: int, color: str = "green") -> Path:
    """Download one month of trip data unless it is already present."""
    filename = f"{color}_tripdata_{year}-{month:02d}.parquet"
    path = DATA_DIR / filename
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{DATA_URL}/{filename}", path)
    return path


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Compute trip duration in minutes, drop outliers, keep features + target.

    Location IDs become strings so DictVectorizer one-hot encodes them as zones.
    """
    df = df.copy()
    df[TARGET] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    df = df[df[TARGET].between(1, 60) & df["trip_distance"].between(0.1, 100)]
    df[["PULocationID", "DOLocationID"]] = df[["PULocationID", "DOLocationID"]].astype(str)
    return df[FEATURES + [TARGET]]


def load_data(year: int, month: int, color: str = "green") -> pd.DataFrame:
    """Download (if needed), read and preprocess one month of trip data."""
    return preprocess(pd.read_parquet(download_data(year, month, color)))
