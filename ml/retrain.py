"""Drift-triggered retraining for the live prediction service.

:func:`retrain_on_recent_history` trains a new adaptive forecaster on the
most recent sensor history in PostgreSQL and compares it with the model in
service on the *same* validation period. The new model is promoted (made the
``latest`` version) only if its validation RMSE is lower; otherwise it is kept
on disk for inspection and the service continues with the current model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from ml.dataset import DatasetError, load_building
from ml.features import build_features
from ml.registry import ARTIFACT_ROOT, ModelBundle, promote
from ml.train import train_and_evaluate

logger = logging.getLogger(__name__)


@dataclass
class RetrainOutcome:
    promoted: bool
    bundle: ModelBundle | None
    reason: str
    new_validation_rmse: float | None = None
    incumbent_validation_rmse: float | None = None


def compare_and_promote(bundle: ModelBundle, metadata: dict[str, Any],
                        artifact_root: Path = ARTIFACT_ROOT) -> RetrainOutcome:
    """Promote ``bundle`` if it beats the incumbent on the shared validation period."""
    new = metadata["metrics"]["adaptive"]["validation"]["rmse"]
    old = metadata["metrics"].get("incumbent", {}).get("validation", {}).get("rmse")
    if old is not None and new >= old:
        return RetrainOutcome(False, bundle, "retrained model was not better on recent data", new, old)
    promote(bundle.spec.name, bundle.version, artifact_root)
    return RetrainOutcome(True, bundle, "retrained model is better on recent data", new, old)


def retrain_on_recent_history(database_config: Any, incumbent: ModelBundle, *, building_id: str,
                              history_days: float, artifact_root: Path = ARTIFACT_ROOT) -> RetrainOutcome:
    """Train on the last ``history_days`` of readings (by event time) and compare."""
    from database.db import Database

    try:
        with Database(database_config, name="ml_retrain") as db, db.transaction() as conn:
            latest = conn.execute("SELECT max(event_time) FROM sensor_readings WHERE building_id = %s",
                                  [building_id]).fetchone()[0]
            if latest is None:
                return RetrainOutcome(False, None, "no sensor history in the database")
            df, info = load_building(conn, start=latest - timedelta(days=history_days),
                                     building_id=building_id)
        frame = build_features(df, incumbent.spec)
        params = incumbent.metadata.get("adaptive", {}).get("xgb_params")
        bundle, metadata = train_and_evaluate(frame, incumbent.spec, info, primary="adaptive",
                                              xgb_params=params, incumbent=incumbent.model,
                                              artifact_root=artifact_root, set_latest=False,
                                              model_names=["linear_regression"])
    except (DatasetError, ValueError) as exc:
        return RetrainOutcome(False, None, f"retraining failed: {exc}")
    return compare_and_promote(bundle, metadata, artifact_root)
