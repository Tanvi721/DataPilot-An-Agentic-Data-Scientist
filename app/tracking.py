"""Optional MLflow experiment tracking. Never lets a tracking problem break a run."""
from __future__ import annotations

import logging
from typing import Any

from app.config import ROOT

logger = logging.getLogger(__name__)


class Tracker:
    def __init__(self, experiment: str, run_name: str | None = None) -> None:
        self._mlflow = None
        try:
            import mlflow

            mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
            mlflow.set_experiment(experiment)
            mlflow.start_run(run_name=run_name)
            self._mlflow = mlflow
        except Exception as exc:  # pragma: no cover - depends on local env
            logger.warning("MLflow tracking disabled (%s)", exc)

    def log_params(self, params: dict[str, Any]) -> None:
        if self._mlflow:
            try:
                self._mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            except Exception as exc:  # pragma: no cover
                logger.warning("MLflow log_params failed: %s", exc)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self._mlflow:
            try:
                clean = {k: float(v) for k, v in metrics.items()}
                self._mlflow.log_metrics(clean, step=step)
            except Exception as exc:  # pragma: no cover
                logger.warning("MLflow log_metrics failed: %s", exc)

    def log_artifact(self, path: str) -> None:
        if self._mlflow:
            try:
                self._mlflow.log_artifact(path)
            except Exception as exc:  # pragma: no cover
                logger.warning("MLflow log_artifact failed: %s", exc)

    def end(self) -> None:
        if self._mlflow:
            try:
                self._mlflow.end_run()
            except Exception:  # pragma: no cover
                pass
