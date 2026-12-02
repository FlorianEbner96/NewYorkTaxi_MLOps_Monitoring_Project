"""Evidently drift monitoring for the prediction API.

Keeps a rolling window of recent predictions, compares it with the model's
reference data every few requests in a background thread, exports the drift
scores as Prometheus gauges and keeps the latest Evidently HTML report.
"""

import logging
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from prometheus_client import Gauge

logger = logging.getLogger(__name__)

WINDOW_SIZE = 500  # rows compared with the reference
RECOMPUTE_EVERY = 100  # new rows between two reports once the window is full

# (method, threshold) per column. Thresholds were chosen from replays of normal
# January traffic: with 500 rows, random noise alone reaches ~0.12 for the numeric
# columns and ~0.26 for the ~200-category zone columns (see README).
DRIFT_TESTS = {
    "trip_distance": ("wasserstein", 0.2),
    "prediction": ("wasserstein", 0.2),
    "PULocationID": ("jensenshannon", 0.4),
    "DOLocationID": ("jensenshannon", 0.4),
}
COLUMNS = list(DRIFT_TESTS)
DATA_DEFINITION = DataDefinition(
    numerical_columns=["trip_distance", "prediction"],
    categorical_columns=["PULocationID", "DOLocationID"],
)
REPORT_PATH = Path(tempfile.gettempdir()) / "taxi_drift_report.html"

DRIFT_SCORE = Gauge("evidently_drift_score", "Drift score per feature", ["feature"])
DRIFT_THRESHOLD = Gauge("evidently_drift_threshold", "Drift threshold per feature", ["feature"])
DRIFT_DETECTED = Gauge("evidently_drift_detected", "1 if the feature drifted", ["feature"])
DRIFTED_SHARE = Gauge("evidently_drifted_features_share", "Share of drifted features")
WINDOW_ROWS = Gauge("evidently_window_rows", "Rows in the current monitoring window")
LAST_REPORT = Gauge(
    "evidently_last_report_timestamp_seconds", "Unix time of the last drift report"
)

for _feature, (_, _threshold) in DRIFT_TESTS.items():
    DRIFT_THRESHOLD.labels(feature=_feature).set(_threshold)


class DriftMonitor:
    def __init__(self, reference: pd.DataFrame):
        self.reference = Dataset.from_pandas(
            reference[COLUMNS].astype({"PULocationID": str, "DOLocationID": str}),
            data_definition=DATA_DEFINITION,
        )
        self.report = Report(
            metrics=[
                ValueDrift(column=column, method=method, threshold=threshold)
                for column, (method, threshold) in DRIFT_TESTS.items()
            ]
        )
        self.window: deque[dict] = deque(maxlen=WINDOW_SIZE)
        self.rows_since_report = 0
        self.lock = threading.Lock()
        self.running = threading.Lock()  # at most one report at a time
        REPORT_PATH.unlink(missing_ok=True)

    def add(self, row: dict) -> None:
        """Add one prediction; start a drift report in the background when due."""
        with self.lock:
            self.window.append(row)
            self.rows_since_report += 1
            WINDOW_ROWS.set(len(self.window))
            due = len(self.window) == WINDOW_SIZE and (
                self.rows_since_report >= RECOMPUTE_EVERY or not REPORT_PATH.exists()
            )
            if not due or not self.running.acquire(blocking=False):
                return
            self.rows_since_report = 0
            current = pd.DataFrame(list(self.window))
        threading.Thread(target=self._run, args=(current,), daemon=True).start()

    def _run(self, current: pd.DataFrame) -> None:
        try:
            snapshot = self.report.run(
                reference_data=self.reference,
                current_data=Dataset.from_pandas(current, data_definition=DATA_DEFINITION),
            )
            drifted = 0
            for metric in snapshot.dict()["metrics"]:
                feature = metric["config"]["column"]
                score = float(metric["value"])
                is_drift = score >= DRIFT_TESTS[feature][1]
                drifted += is_drift
                DRIFT_SCORE.labels(feature=feature).set(score)
                DRIFT_DETECTED.labels(feature=feature).set(int(is_drift))
            DRIFTED_SHARE.set(drifted / len(DRIFT_TESTS))

            tmp = REPORT_PATH.with_suffix(".tmp.html")
            snapshot.save_html(str(tmp))
            tmp.replace(REPORT_PATH)  # never serve a half-written report
            LAST_REPORT.set(time.time())
            logger.info("Drift report updated: %s/%s features drifted", drifted, len(DRIFT_TESTS))
        except Exception:
            logger.exception("Drift report failed")
        finally:
            self.running.release()
