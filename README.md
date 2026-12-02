# NYC Green Taxi Trip Duration: an MLOps Project

[![Train taxi model](https://github.com/FlorianEbner96/NewYorkTaxi_MLOps_Monitoring_Project/actions/workflows/train.yaml/badge.svg?branch=main)](https://github.com/FlorianEbner96/NewYorkTaxi_MLOps_Monitoring_Project/actions/workflows/train.yaml?query=branch%3Amain)

A small but complete MLOps workflow around a trip-duration model for NYC green taxis: the training code is versioned with DVC, runs are tracked in MLflow, retraining is automated with GitHub Actions, the model is served by a FastAPI service, and the system is monitored with Evidently, Prometheus and Grafana.

The model is a `DictVectorizer` + `LinearRegression` pipeline on three features (pickup zone, dropoff zone, trip distance), trained on the [TLC green taxi trips](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) of January 2024. It was refactored from the training notebook of the neuefische lesson [mle-monitoring-in-ml](https://github.com/neuefische/mle-monitoring-in-ml).

> [!NOTE]
> **Scope: historical replay.** `trip_distance` is the taximeter distance measured during a completed trip ([TLC data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_green.pdf)), not an estimate available at pickup. The API and the monitoring therefore replay completed trips; they do not predict durations before a trip starts.

## Architecture

```mermaid
flowchart TD
    A["TLC trip data<br>(parquet)"] -->|dvc repro: download| B["DVC pipeline"]
    B -->|dvc repro: train| C["MLflow server<br>runs, model registry,<br>drift reference"]
    GH["GitHub Actions"] -->|dvc repro + smoke test<br>on every PR / push| B
    C -->|load @production| D["Prediction API<br>(FastAPI, Docker)"]
    D --> E["Evidently drift monitor<br>(inside the API)"]
    D -->|/metrics| F["Prometheus"]
    E -->|drift gauges| F
    E --> H["HTML drift report<br>/report"]
    F --> G["Grafana dashboard"]
```

## Project Progress

Deliverables from the [project description](project-description.md):

| Step | Deliverable | Status | Where |
|---|---|---|---|
| 1. Refactor training code | Training code outside the notebook | ✅ | [src/](src/), see [Train the Model](#train-the-model) |
| | A repeatable training command | ✅ | `uv run dvc repro` |
| | A saved model artifact | ✅ | `models/model.joblib` (DVC) + MLflow model registry |
| 2. Track data and experiments | DVC metadata committed to the repository | ✅ | [dvc.yaml](dvc.yaml), [dvc.lock](dvc.lock), [params.yaml](params.yaml), [.dvc/config](.dvc/config) |
| | An MLflow run showing a successful training execution | ✅ | Experiment `green-taxi-monitoring` on the MLflow server; every CI run uploads its MLflow store |
| 3. Automate training | A working GitHub Actions workflow | ✅ | [.github/workflows/train.yaml](.github/workflows/train.yaml), see [Automated Training](#automated-training-ci) |
| | Evidence that the workflow completes successfully | ✅ | Badge above, [successful runs on `main`](https://github.com/FlorianEbner96/NewYorkTaxi_MLOps_Monitoring_Project/actions/workflows/train.yaml?query=branch%3Amain+is%3Asuccess) |
| 4. Serve the model | Runnable API code | ✅ | [src/api.py](src/api.py), see [Serve the Model](#serve-the-model) |
| | An example request that returns a prediction | ✅ | [Example request](#example-request), smoke test [src/check_api.py](src/check_api.py) |
| 5. Add monitoring | Visible Prometheus metrics | ✅ | API `/metrics`, Prometheus at <http://127.0.0.1:9090>, see [Monitoring](#monitoring) |
| | A Grafana dashboard with at least one useful panel | ✅ | [Green Taxi Monitoring](monitoring/grafana/dashboards/green-taxi-monitoring.json): 13 panels |
| | Evidently output connected to the prediction flow | ✅ | [src/monitoring.py](src/monitoring.py): drift scores in Grafana + HTML report at `/report` |
| Bonus | Baseline vs. deliberately shifted batch | ✅ | `send_requests --drift`, see [Monitoring](#monitoring) |
| Bonus | Smoke test for the API / training entry point | ✅ | [src/check_api.py](src/check_api.py), runs in CI after training |

## Repository Structure

```text
.
├── .github/workflows/train.yaml   # CI: DVC pipeline, MLflow, smoke test, metrics report
├── .dvc/config                    # DVC remote (../dvc-local-remote)
├── src/
│   ├── download.py                # DVC stage `download`: fetch TLC parquet
│   ├── preprocess.py              # duration target, outlier filter, features
│   ├── train.py                   # DVC stage `train`: fit, evaluate, log + register in MLflow
│   ├── api.py                     # FastAPI prediction service + Prometheus metrics
│   ├── monitoring.py              # Evidently drift monitor used by the API
│   ├── check_api.py               # API smoke test
│   └── send_requests.py           # replay normal or shifted traffic
├── monitoring/
│   ├── prometheus.yaml            # scrape config
│   └── grafana/                   # provisioned data source + dashboard
├── reports/metrics.json           # DVC metrics of the last training run
├── dvc.yaml / dvc.lock            # pipeline definition / exact versions of the last run
├── params.yaml                    # data month and training parameters
├── Dockerfile                     # image for the API and the MLflow server
├── docker-compose.yaml            # MLflow, API, Prometheus, Grafana
├── .env.example                   # MLflow tracking URI template
├── pyproject.toml / uv.lock       # dependencies
└── project-description.md         # assignment brief
```

## Setup

Prerequisites:

- [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer (installs Python 3.13 from [.python-version](.python-version))
- [Docker Desktop](https://docs.docker.com/get-docker/), installed and **running**

```bash
git clone git@github.com:FlorianEbner96/NewYorkTaxi_MLOps_Monitoring_Project.git
cd NewYorkTaxi_MLOps_Monitoring_Project
uv sync                      # creates .venv/ with the locked dependencies
cp .env.example .env         # MLFLOW_TRACKING_URI=http://localhost:5001
```

> [!CAUTION]
> Never commit `.env`. It is git-ignored; only `.env.example` belongs in the repository.

Python commands use `uv run`, so no manual activation of the environment is needed. Open VS Code from the project root (`code .`) so it detects `.venv/`.

## Quick Start

```bash
docker compose up -d --build            # MLflow server, API, Prometheus, Grafana
uv run dvc repro                        # train + register the model in the MLflow server
                                        # (first time on a fresh MLflow volume: uv run dvc repro -f train)
docker compose restart api              # API loads the new @production model
uv run python -m src.send_requests      # replay 1000 normal January trips
uv run python -m src.send_requests --n 600 --drift   # replay a deliberately shifted batch
```

| Service | URL |
|---|---|
| MLflow UI (runs + model registry) | <http://127.0.0.1:5001> |
| Prediction API / Swagger UI | <http://127.0.0.1:8000/docs> |
| Evidently drift report | <http://127.0.0.1:8000/report> |
| Prometheus targets | <http://127.0.0.1:9090/targets> |
| Grafana dashboard (login `admin` / `admin`) | <http://127.0.0.1:3000/d/green-taxi-monitoring> |

Stop everything with `docker compose down` (add `-v` to also delete the MLflow volume with all runs and models). The services and default credentials are meant for local use, not public deployment.

## Train the Model

Training runs as a DVC pipeline:

```bash
uv run dvc repro          # download data (if needed) and train, using params.yaml
uv run dvc metrics show   # print reports/metrics.json
uv run dvc params diff    # compare params.yaml with the last committed run
```

The pipeline ([dvc.yaml](dvc.yaml)) has two stages:

| Stage | Command | Inputs | Outputs |
|---|---|---|---|
| `download` | `python -m src.download` | `params.yaml: data` | `data/green_tripdata_2024-01.parquet` |
| `train` | `python -m src.train` | data file, `src/`, `uv.lock`, `params.yaml: data, train` | `models/model.joblib`, `reports/metrics.json` |

DVC only re-runs a stage when one of its inputs changed. To train on another month, edit `data.year` / `data.month` in [params.yaml](params.yaml) and run `uv run dvc repro` again. `dvc.lock` records the exact hashes of the data, code and model of the last run; commit it together with your code changes.

The `train` stage:

1. Computes the trip duration in minutes, removes outliers (1–60 min, 0.1–100 miles) and keeps `PULocationID`, `DOLocationID` (as categories) and `trip_distance`.
2. Trains a `DictVectorizer` + `LinearRegression` pipeline on an 80/20 split (`random_state=42`).
3. Saves the model to `models/model.joblib` and the metrics to `reports/metrics.json`.
4. Logs params, metrics (`rmse_train`, `rmse_test`, row counts), tags and the model to the MLflow experiment `green-taxi-monitoring`. The tag `data_md5` equals the data hash in `dvc.lock`, linking every MLflow run to its DVC data version.
5. Logs the test features plus the model's predictions as `reference/reference.parquet`: the reference dataset for drift monitoring, always stored with the model it belongs to.
6. Registers the model as `green-taxi-ride-duration` and moves the `production` alias to the new version.

Result (green taxi, January 2024): **test RMSE = 5.07 minutes** (train RMSE 4.94), identical to the original notebook baseline.

MLflow tracking goes to the MLflow server from [docker-compose.yaml](docker-compose.yaml) (`MLFLOW_TRACKING_URI=http://localhost:5001` in `.env`), so start it first with `docker compose up -d mlflow`. Without Docker, set `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` in `.env` to use a local file store instead.

### Data storage

The raw data and the model live in DVC, not in Git. Locally they are pushed to a DVC remote in a sibling folder, `../dvc-local-remote`:

```bash
uv run dvc push   # store data + model in the local remote
uv run dvc pull   # restore them (e.g. in a fresh clone on the same machine)
```

Without access to that remote (for example in CI), `uv run dvc repro` re-downloads the data from the TLC source and rebuilds the model.

## Automated Training (CI)

[.github/workflows/train.yaml](.github/workflows/train.yaml) retrains the model with GitHub Actions. It runs on pull requests into `main` and pushes to `main` that touch `src/`, the DVC files, `params.yaml`, the dependencies or the workflow itself, and manually via **Actions → Train taxi model → Run workflow**.

| Step | What it does |
|---|---|
| `uv sync --locked` | Installs the exact dependencies from `uv.lock` (Python 3.13). |
| `dvc repro download` | Re-downloads the TLC data (the local DVC remote is not reachable from GitHub). |
| Data check | `git diff --exit-code dvc.lock` **fails** the run if the downloaded file differs from the hash committed in `dvc.lock`, i.e. the source data changed. |
| Stale-lock check | **Warns** if code, params or `uv.lock` changed without an updated `dvc.lock`. Fix: run `uv run dvc repro` locally and commit `dvc.lock`. |
| `dvc repro train` | Trains the model and logs the run to a fresh MLflow SQLite store. |
| API smoke test | `python -m src.check_api` loads the newly registered model in the API and checks `/health`, `/predict`, input validation and `/metrics`. |
| Metrics report | `dvc metrics show` and `dvc metrics diff origin/main`, written to the run's job summary and, on pull requests, posted as a comment via CML. |
| Artifact upload | `models/model.joblib`, `reports/metrics.json`, `mlflow.db` and `mlruns/` as `training-run-<commit-sha>`. |

To inspect a CI training run in MLflow, download the artifact from the run page, unzip it and run `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002` inside the unzipped folder.

Line endings are fixed to LF in [.gitattributes](.gitattributes) so that the hashes in `dvc.lock` are identical on Windows and in Linux CI.

## Serve the Model

[src/api.py](src/api.py) is a FastAPI app that loads `green-taxi-ride-duration@production` (model + drift reference) from the MLflow model registry. It runs as the `api` service in [docker-compose.yaml](docker-compose.yaml), built from the [Dockerfile](Dockerfile). If no model is registered yet, the API still starts and `/predict` answers 503 until one is available. After retraining, `docker compose restart api` loads the new `production` version.

Without Docker (port 8000 must be free, MLflow server or SQLite store reachable):

```bash
uv run uvicorn src.api:app --reload --port 8000
```

| Endpoint | Description |
|---|---|
| `GET /health` | Status and the registry version currently served. |
| `POST /predict` | Predicted trip duration in minutes for one trip. |
| `GET /metrics` | Prometheus metrics (service health, drift, served model). |
| `GET /report` | Latest Evidently drift report (HTML), available after 500 predictions. |
| `GET /docs` | Swagger UI with the request/response schema and a "Try it out" button. |

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 2.0}'
```

PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 2.0}'
```

Response (`model_version` depends on your registry):

```json
{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 2.0, "duration_minutes": 11.05, "model_version": "4"}
```

Unknown fields, zone IDs below 1 and non-positive distances are rejected with HTTP 422.

Smoke test without starting a server (also runs in CI):

```bash
uv run python -m src.check_api
```

## Monitoring

```mermaid
flowchart LR
    C["src/send_requests.py"] -->|POST /predict| A["API (FastAPI)"]
    M["MLflow server<br>model + reference"] -->|load @production| A
    A -->|rolling window<br>500 predictions| E["Evidently<br>(inside the API)"]
    E -->|drift gauges| A
    E --> R["/report<br>HTML"]
    P["Prometheus"] -->|scrape /metrics every 5s| A
    G["Grafana"] -->|PromQL| P
```

**Prometheus metrics** exposed by the API on `/metrics`:

| Metric | Meaning |
|---|---|
| `http_requests_total{method, endpoint, status}` | Request count per endpoint and status code. |
| `http_request_duration_seconds{endpoint}` | Latency histogram. |
| `evidently_drift_score{feature}`, `evidently_drift_threshold{feature}`, `evidently_drift_detected{feature}` | Latest drift result per feature. |
| `evidently_drifted_features_share`, `evidently_window_rows`, `evidently_last_report_timestamp_seconds` | Overall drift and monitoring freshness. |
| `model_version`, `model_trained_timestamp_seconds`, `model_rmse_test_minutes` | Which model is served, when it was trained and its test RMSE. |

**Grafana dashboard** [Green Taxi Monitoring](monitoring/grafana/dashboards/green-taxi-monitoring.json), provisioned automatically from [monitoring/grafana](monitoring/grafana/):

| Row | Panels |
|---|---|
| Service health | API up, requests per second, error rate (4xx vs 5xx), `/predict` latency p50/p95 |
| Drift (Evidently) | Drift score for `trip_distance` + `prediction` and for the two zones (with threshold lines), drift detected per feature, share of drifted features, rows in window, time since last report |
| Pipeline | Served model version, model age, test RMSE of the served model |

**Evidently** ([src/monitoring.py](src/monitoring.py)) runs inside the API. Every prediction goes into a rolling window of the last 500 predictions. Once the window is full, and then every 100 predictions, a background thread compares it with the reference data of the served model:

| Feature | Method | Threshold |
|---|---|---|
| `trip_distance`, `prediction` | Wasserstein distance (normed) | 0.2 |
| `PULocationID`, `DOLocationID` | Jensen-Shannon distance | 0.4 |

The thresholds come from replays of normal January trips: with 500 rows, random sampling noise alone reached up to 0.12 for the numeric features and 0.26 for the zones (~200 categories each), so Evidently's default of 0.1 would report drift on normal traffic. Measured results:

| Traffic | `trip_distance` | `prediction` | `PULocationID` | `DOLocationID` | Drifted |
|---|---|---|---|---|---|
| Normal (`send_requests`) | 0.06 | 0.05 | 0.17 | 0.23 | 0 % |
| Shifted (`send_requests --drift`: distance ×2, all drop-offs at JFK, zone 132) | 0.83 | 0.35 | 0.17 | 0.82 | 75 % |

The pickup zone is unchanged in the shifted batch, so it correctly stays below its threshold.

## Limitations

- **Historical replay only**: the model needs the measured trip distance, so it cannot predict before a trip starts.
- **Model reload**: the API loads the `production` model once; after retraining, restart it with `docker compose restart api`.
- **Separate registries**: local training logs to the MLflow server in Docker, CI logs to a throwaway SQLite store that is uploaded as a run artifact.
- **Local DVC remote**: `../dvc-local-remote` only exists on this machine; other machines and CI rebuild the data with `dvc repro`.
- **No ground truth in monitoring**: drift is measured on inputs and predictions; live accuracy is not tracked.

## References

- [DVC Pipelines](https://dvc.org/doc/user-guide/pipelines): version training inputs and reproduce dependent stages.
- [MLflow Model Registry Workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/): register models, manage versions, and assign aliases.
- [Evidently Reports](https://docs.evidentlyai.com/docs/library/report): compare reference and current datasets and export reports.
- [Prometheus Overview](https://prometheus.io/docs/introduction/overview/): metric scraping, time series, and PromQL queries.
- [Grafana Provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/): load data sources and dashboards from version-controlled files.
