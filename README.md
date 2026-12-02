# MLOps Project

Use this repository as a **template** for your MLOps project. You will turn a notebook-based taxi trip-duration model into a reproducible MLOps workflow. You version training data with DVC, track runs with MLflow, automate training with GitHub Actions, serve predictions through an API, and monitor the system with Evidently, Prometheus, and Grafana.

The training notebook is included so you can start from the model used in the monitoring lesson. Keep your project small and use pull requests in your own repository to track your work, even when working alone.

## Project Progress

Deliverables from [project-description.md](project-description.md), checked off as they are completed.

| Step | Deliverable | Status | Where |
|---|---|---|---|
| 1. Refactor training code | Training code outside the notebook | ✅ | [src/preprocess.py](src/preprocess.py), [src/train.py](src/train.py) |
| | A repeatable training command | ✅ | [Train the Model](#train-the-model) |
| | A saved model artifact | ✅ | `models/model.joblib` (git-ignored) + MLflow registry |
| 2. Track data and experiments | DVC metadata committed to the repository | ✅ | [dvc.yaml](dvc.yaml), [dvc.lock](dvc.lock), [params.yaml](params.yaml), [.dvc/config](.dvc/config) |
| | An MLflow run showing a successful training execution | ✅ | Experiment `green-taxi-monitoring` in `mlflow.db` (see [Train the Model](#train-the-model)) |
| 3. Automate training | A working GitHub Actions workflow | ✅ | [.github/workflows/train.yaml](.github/workflows/train.yaml), see [Automated Training (CI)](#automated-training-ci) |
| | Evidence that the workflow completes successfully | ✅ | [Successful run](<paste-run-url-here>) |
| 4. Serve the model | Runnable API code | ✅ | [src/api.py](src/api.py), see [Serve the Model](#serve-the-model) |
| | An example request that returns a prediction | ✅ | [Example request](#example-request), smoke test [src/check_api.py](src/check_api.py) |
| 5. Add monitoring | Visible Prometheus metrics | ✅ | API `/metrics`, Prometheus at <http://127.0.0.1:9090>, see [Monitoring](#monitoring) |
| | A Grafana dashboard with at least one useful panel | ✅ | [Green Taxi Monitoring](monitoring/grafana/dashboards/green-taxi-monitoring.json): 13 panels (service health, drift, pipeline) |
| | Evidently output connected to the prediction flow | ✅ | [src/monitoring.py](src/monitoring.py): drift scores in Prometheus/Grafana + HTML report at `/report` |

## Quick Start

Requires Docker Desktop running, `uv sync` and `cp .env.example .env` (see [Setup](#setup)).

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
| Prometheus | <http://127.0.0.1:9090> |
| Grafana dashboard (login `admin` / `admin`) | <http://127.0.0.1:3000/d/green-taxi-monitoring> |

Stop everything with `docker compose down` (add `-v` to also delete the MLflow volume with all runs and models).

## Train the Model

Training runs as a DVC pipeline. From the repository root (after `uv sync` and `cp .env.example .env`, see [Setup](#setup)):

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

1. Computes trip duration, removes outliers (1–60 min, 0.1–100 miles) and keeps `PULocationID`, `DOLocationID`, `trip_distance`.
2. Trains a `DictVectorizer` + `LinearRegression` pipeline on an 80/20 split (`random_state=42`).
3. Saves the model to `models/model.joblib` and the metrics to `reports/metrics.json`.
4. Logs params, metrics (`rmse_train`, `rmse_test`, row counts), tags and the model to the MLflow experiment `green-taxi-monitoring`. The tag `data_md5` equals the data hash in `dvc.lock`, linking every MLflow run to its DVC data version.
5. Logs the test features plus the model's predictions as `reference/reference.parquet`: the reference dataset for drift monitoring, always stored with the model it belongs to.
6. Registers the model as `green-taxi-ride-duration` and moves the `production` alias to the new version.

Baseline (green taxi, January 2024): **test RMSE = 5.0688 minutes**, identical to the original notebook.

MLflow tracking goes to the MLflow server from `docker-compose.yaml` (`MLFLOW_TRACKING_URI=http://localhost:5001` in `.env`); inspect runs at <http://127.0.0.1:5001>. Without Docker, set `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` in `.env` to use a local file store instead.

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
| API smoke test | `python -m src.check_api` loads the newly registered model in the API and sends a health, a prediction and an invalid request. |
| Metrics report | `dvc metrics show` and `dvc metrics diff origin/main`, written to the run's job summary and, on pull requests, posted as a comment via CML. |
| Artifact upload | `models/model.joblib`, `reports/metrics.json`, `mlflow.db` and `mlruns/` as `training-run-<commit-sha>`. |

To inspect a CI training run in MLflow, download the artifact from the run page, unzip it and run `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002` inside the unzipped folder.

Line endings are fixed to LF in [.gitattributes](.gitattributes) so that the hashes in `dvc.lock` are identical on Windows and in Linux CI.

## Serve the Model

[src/api.py](src/api.py) is a FastAPI app that loads `green-taxi-ride-duration@production` (model + drift reference) from the MLflow model registry. It runs as the `api` service in [docker-compose.yaml](docker-compose.yaml), built from the [Dockerfile](Dockerfile). If no model is registered yet, the API still starts and `/predict` answers 503 until one is available. After retraining, `docker compose restart api` loads the new `production` version.

Without Docker (port 8000 must be free):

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

Scope: this is a historical replay. `trip_distance` is the taximeter distance of a completed trip, not an estimate available at pickup.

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

Response:

```json
{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 2.0, "duration_minutes": 11.05, "model_version": "3"}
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

## Learning Objectives

By the end of this repository, you should be able to:

- Convert notebook experimentation into reusable training code.
- Automate retraining with GitHub Actions.
- Version training data and model artifacts with DVC and MLflow.
- Serve a trained model through an API.
- Monitor model behavior, data quality and operational metrics with an observability stack.

## Learning Path

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | Assignment brief, deliverables, and suggested milestones. |
| [**01 - Train an ML Model**](01-train-ml-model.ipynb) | Supplied taxi training notebook to refactor into reusable Python code. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**src**](src/) | Taxi pipeline code: `download`, `preprocess`, `train` (DVC stages), `api` (FastAPI) and `check_api` (smoke test). |
| [**assets**](assets/) | Visual aids referenced in the repository. |
| [**solution/README.md**](solution/README.md) | Optional reference workflow using Iris, DVC, MLflow, FastAPI, and monitoring. |
| [**solution/src**](solution/src/) | Data preparation, training, API, and report scripts for the reference solution. |
| [**solution/monitoring**](solution/monitoring/) | Prometheus configuration and provisioned Grafana dashboard. |
| [**solution/docker-compose.yaml**](solution/docker-compose.yaml) | The three-service reference stack. |
| [**.github/workflows/train.yaml**](.github/workflows/train.yaml) | Taxi training workflow: DVC pipeline, MLflow logging, metrics report. |
| [**.github/workflows/reference-solution.yaml**](.github/workflows/reference-solution.yaml) | Existing workflow that validates the reference pipeline and API. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file shared by the notebook and reference solution. |

The starter notebook comes from [mle-monitoring-in-ml](https://github.com/neuefische/mle-monitoring-in-ml/blob/2a805a98f7d6cf2266b291c0984c98f93bc6d9d3/01-train-ml-model.ipynb). The Iris solution illustrates the operational workflow; it is not a replacement for refactoring your taxi model.

## Project Flow

```mermaid
flowchart TD
    A["Training data"] --> B["DVC versioning"]
    B --> C["GitHub Actions training job"]
    C --> D["MLflow run tracking"]
    C --> E["Trained model artifact"]
    E --> F["Prediction API"]
    F --> G["Prometheus metrics"]
    F --> H["Evidently monitoring"]
    G --> I["Grafana dashboards"]
    H --> J["HTML drift report"]
```

## Local Data Services

The notebook uses a local MLflow SQLite tracking store. The reference solution provides an API, Prometheus, and Grafana through Docker Compose:

| Service | Local URL |
|---|---|
| Notebook MLflow UI (when started) | <http://127.0.0.1:5000> |
| Taxi prediction API / Swagger UI (`uv run uvicorn src.api:app --port 8000`) | <http://127.0.0.1:8000/docs> |
| Reference prediction API / Swagger UI | <http://127.0.0.1:8000/docs> |
| Prometheus targets | <http://127.0.0.1:9090/targets> |
| Grafana | <http://127.0.0.1:3000> |

Grafana's initial local login is `admin` / `admin`. These services and default credentials are for local learning, not public deployment. Follow [solution/README.md](solution/README.md) to start the reference stack.

## Prerequisites

- **Docker Desktop**: required for the reference monitoring stack and for validating a containerized project. Follow the [installation instructions](https://docs.docker.com/get-docker/) if you do not have it yet. Make sure it is **installed and running** before starting the containers.

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

Rebuild existing Docker images with `--pull --no-cache` after this update
to refresh their system certificates and dependencies.

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd mle-mlops-project`.

### 1. Use This Repository as a Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

This project uses Python 3.13. The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The notebook and `solution/` share this environment. Do not create another environment inside `solution/`.

---

### 5. Create the Environment File

Copy the template once:

```bash
cp .env.example .env
```

Keep the default local tracking URI for the taxi notebook. The Iris reference solution manages its own tracking store in `solution/mlflow.db`.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Then open [01-train-ml-model.ipynb](01-train-ml-model.ipynb) and select the Python environment created by `uv sync` as the kernel.

Run the notebook from the project root. Python commands use `uv run`, so the environment is selected automatically; no manual activation is needed.

## References & Further Reading

- [DVC Pipelines](https://dvc.org/doc/user-guide/pipelines): Version training inputs and reproduce dependent stages.
- [MLflow Model Registry Workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/): Register models, manage versions, and assign aliases.
- [Evidently Reports](https://docs.evidentlyai.com/docs/library/report): Compare reference and current datasets and export reports.
- [Prometheus Overview](https://prometheus.io/docs/introduction/overview/): Understand metric scraping, time series, and PromQL queries.
- [Grafana Provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/): Load data sources and dashboards from version-controlled files.
