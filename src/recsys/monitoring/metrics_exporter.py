"""Standalone Prometheus exporter for batch/offline model-health metrics.

The FastAPI service exports live request metrics; this exporter publishes
slower-moving signals (drift share, offline Recall@10, registry model version)
on a scrape endpoint so Grafana can chart model health alongside latency.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from prometheus_client import Gauge, start_http_server

from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)

DRIFT_SHARE = Gauge("recsys_drift_share", "Share of drifted features")
DATASET_DRIFT = Gauge("recsys_dataset_drift", "Dataset drift flag (1/0)")
OFFLINE_RECALL = Gauge("recsys_offline_recall_at_10", "Latest offline Recall@10")


def _read_summary(path: Path) -> None:
    if not path.exists():
        return
    payload = json.loads(path.read_text())
    if payload.get("share_drifted") is not None:
        DRIFT_SHARE.set(float(payload["share_drifted"]))
    DATASET_DRIFT.set(1.0 if payload.get("dataset_drift") else 0.0)


def main(port: int = 9300, interval: int = 30) -> None:  # pragma: no cover
    cfg = load_config()
    summary = Path(cfg.paths.artifacts_dir) / "monitoring" / "drift_summary.json"
    start_http_server(port)
    log.info("Metrics exporter listening on :%d", port)
    while True:
        _read_summary(summary)
        time.sleep(interval)


if __name__ == "__main__":
    main()
