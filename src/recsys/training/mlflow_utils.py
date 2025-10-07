"""Helpers for logging runs and registering models with MLflow."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import mlflow

from recsys.utils.logging import get_logger

log = get_logger(__name__)


@contextmanager
def mlflow_run(tracking_uri: str, experiment: str, run_name: str) -> Iterator[str]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        log.info("MLflow run %s started (experiment=%s)", run.info.run_id, experiment)
        yield run.info.run_id


def log_params(params: dict) -> None:
    mlflow.log_params({k: v for k, v in params.items() if not isinstance(v, (list, dict))})


def log_metrics(metrics: dict, step: int | None = None) -> None:
    mlflow.log_metrics(metrics, step=step)


def register_model(local_path: str, artifact_path: str, registered_name: str) -> None:
    """Log an artifact and register it in the MLflow Model Registry."""
    mlflow.log_artifact(local_path, artifact_path=artifact_path)
    uri = f"runs:/{mlflow.active_run().info.run_id}/{artifact_path}"
    mlflow.register_model(uri, registered_name)
    log.info("Registered model %s from %s", registered_name, uri)
