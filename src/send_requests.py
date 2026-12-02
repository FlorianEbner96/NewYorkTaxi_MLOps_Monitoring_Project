"""Replay January 2024 green taxi trips against the prediction API.

Usage:
    uv run python -m src.send_requests                 # 1000 normal trips
    uv run python -m src.send_requests --drift         # deliberately shifted batch
    uv run python -m src.send_requests --n 600 --delay 0.05 --url http://127.0.0.1:8000
"""

import time

import click
import pandas as pd
import requests

from src.download import download_data
from src.preprocess import FEATURES, preprocess


def load_trips(n: int, drift: bool, seed: int) -> pd.DataFrame:
    trips = preprocess(pd.read_parquet(download_data(2024, 1)))[FEATURES].sample(
        n, random_state=seed
    )
    trips = trips.astype({"PULocationID": int, "DOLocationID": int})
    if drift:
        # Simulated shift: twice as long trips, all ending at JFK airport (zone 132).
        trips["trip_distance"] *= 2
        trips["DOLocationID"] = 132
    return trips


@click.command()
@click.option("--url", default="http://127.0.0.1:8000", show_default=True)
@click.option("--n", default=1000, show_default=True, help="Number of trips to send.")
@click.option("--drift", is_flag=True, help="Send a deliberately shifted batch.")
@click.option("--delay", default=0.0, show_default=True, help="Seconds between requests.")
@click.option("--seed", default=0, show_default=True)
def main(url: str, n: int, drift: bool, delay: float, seed: int) -> None:
    trips = load_trips(n, drift, seed)
    ok = failed = 0
    with requests.Session() as session:
        for ride in trips.to_dict(orient="records"):
            response = session.post(f"{url}/predict", json=ride, timeout=10)
            ok += response.ok
            failed += not response.ok
            time.sleep(delay)
    click.echo(f"Sent {n} {'shifted' if drift else 'normal'} trips: {ok} ok, {failed} failed")
    click.echo(f"Drift report: {url}/report")


if __name__ == "__main__":
    main()
