"""Smoke test: start the API in-process and send one health and one prediction request.

Usage:
    uv run python -m src.check_api
"""

from fastapi.testclient import TestClient

from src.api import app

EXAMPLE_RIDE = {"PULocationID": 74, "DOLocationID": 75, "trip_distance": 2.0}


def main() -> None:
    with TestClient(app) as client:  # `with` runs the startup that loads the model
        health = client.get("/health")
        assert health.status_code == 200, health.text
        print("GET /health ->", health.json())

        response = client.post("/predict", json=EXAMPLE_RIDE)
        assert response.status_code == 200, response.text
        duration = response.json()["duration_minutes"]
        assert 1 <= duration <= 60, f"implausible duration: {duration}"
        print("POST /predict ->", response.json())

        invalid = client.post("/predict", json={**EXAMPLE_RIDE, "trip_distance": -1})
        assert invalid.status_code == 422, invalid.text
        print("POST /predict (invalid input) -> 422 as expected")

        metrics = client.get("/metrics").text
        for name in ("http_requests_total", "model_version", "model_rmse_test_minutes"):
            assert name in metrics, f"{name} missing from /metrics"
        print("GET /metrics -> Prometheus metrics present")

    print("API smoke test passed.")


if __name__ == "__main__":
    main()
