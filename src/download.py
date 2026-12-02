"""Download one month of NYC TLC trip data (DVC stage `download`).

Usage:
    uv run python -m src.download [--year 2024] [--month 1] [--color green]
"""

from pathlib import Path
from urllib.request import urlretrieve

import click

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"


def data_path(year: int, month: int, color: str = "green") -> Path:
    return DATA_DIR / f"{color}_tripdata_{year}-{month:02d}.parquet"


def download_data(year: int, month: int, color: str = "green") -> Path:
    """Download one month of trip data unless it is already present."""
    path = data_path(year, month, color)
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{DATA_URL}/{path.name}", path)
    return path


@click.command()
@click.option("--year", default=2024, show_default=True)
@click.option("--month", default=1, show_default=True)
@click.option("--color", default="green", show_default=True)
def main(year: int, month: int, color: str) -> None:
    path = download_data(year, month, color)
    click.echo(f"Data available at {path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
