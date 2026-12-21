"""Service: real-time energy prediction from Kafka sensor events.

Consumes ``building_sensor_data`` (own consumer group), keeps a short history
per zone, computes the same features as in training and publishes the
predicted average power of each zone's *next* interval to
``energy_predictions``. ``workers.record_persistence`` stores the predictions,
and the ``prediction_accuracy`` view compares them with the actual readings.

    python -m ml.train --dataset building ...      # train the deployable model first
    python -m workers.prediction_service
    python -m workers.prediction_service --model-version 20260105T120000Z

Drift-triggered retraining: every prediction is later compared with the
actual reading for that interval. When the error over the last
``--drift-window`` predictions is more than ``--drift-ratio`` times the error
the model had on its validation period, a new model is trained in the
background on the last ``--retrain-history-days`` of stored readings
(``ml.retrain``). It replaces the running model only if it is more accurate
on the same recent validation period; per-zone history is kept, so
predictions continue without a warm-up.

The KAG benchmark model cannot be deployed here: its features (nine rooms of a
house, Wh) do not exist in the building's sensor events.
"""

from __future__ import annotations

import argparse
import sys
import threading
import uuid
from collections import Counter, deque
from typing import Callable
from datetime import datetime, timedelta, timezone

from confluent_kafka import KafkaException

from config import ConfigurationError, get_config
from ml.dataset import BUILDING_COLUMNS, prepare_building_frame
from ml.adaptive import DriftMonitor
from ml.features import BUILDING_SPEC
from ml.predict import IncompatibleModelError, OnlinePredictor
from ml.registry import ModelBundle, ModelNotFoundError, load_bundle
from processors.data_validator import ValidationError, validate_sensor_event
from streaming.consumer import ConsumedMessage, JsonConsumer, KafkaConsumerFatalError
from streaming.kafka_config import KafkaUnavailableError, create_admin_client, wait_for_broker
from streaming.producer import JsonProducer
from streaming.topics import BUILDING_SENSOR_DATA, ENERGY_PREDICTIONS, ensure_topics
from utils.logging_config import configure_logging
from utils.shutdown import install_shutdown_handlers

SERVICE = "prediction_service"
_NAMESPACE = uuid.UUID("0c5a7a52-9b1e-4f34-8a63-2d4f7b6e1a01")
INTERVAL_MISMATCH_TOLERANCE = 0.10
DEFAULT_DRIFT_WINDOW = 288          # predictions (all zones)
DEFAULT_DRIFT_RATIO = 1.25
DEFAULT_RETRAIN_HISTORY_DAYS = 14.0


class PredictionHandler:
    """Turns validated sensor events into prediction messages."""

    def __init__(self, bundle: ModelBundle, producer: JsonProducer, logger, *,
                 retrainer: Callable[[ModelBundle], object] | None = None,
                 drift_window: int = DEFAULT_DRIFT_WINDOW,
                 drift_ratio: float = DEFAULT_DRIFT_RATIO) -> None:
        if bundle.spec.name != BUILDING_SPEC.name:
            raise IncompatibleModelError(
                f"Model '{bundle.spec.name}' cannot be served from building sensor events; "
                f"train one with: python -m ml.train --dataset building")
        self.bundle = bundle
        self.producer = producer
        self.logger = logger
        self.online = OnlinePredictor(bundle, prepare_building_frame)
        self.training_interval_s = bundle.metadata.get("data_interval_seconds")
        self.stats: Counter[str] = Counter()
        self._warned_interval = False
        self.retrainer = retrainer
        self.drift_window, self.drift_ratio = drift_window, drift_ratio
        self._pending: dict[str, deque[tuple[datetime, float]]] = {}
        self._retrain_thread: threading.Thread | None = None
        self._ready: ModelBundle | None = None
        self.retrain_log: list[dict] = []
        self.monitor = self._new_monitor(bundle)

    # -- drift monitoring -------------------------------------------------
    def _new_monitor(self, bundle: ModelBundle) -> DriftMonitor | None:
        reference = bundle.metadata.get("adaptive", {}).get("drift_reference_cv_pct")
        if not reference:
            return None                  # plain XGBoost bundle: no reference error, no monitoring
        return DriftMonitor(reference, window=self.drift_window, ratio=self.drift_ratio,
                            min_samples=self.drift_window // 2, cooldown=self.drift_window)

    def _scale(self, zone: str) -> float:
        return float(getattr(self.bundle.model, "scales_", {}).get(zone, 1.0))

    def _score_actual(self, zone: str, event_time: datetime, actual_kw: float, interval_s: float) -> None:
        """Compare pending predictions for this zone with the reading that just arrived."""
        pending = self._pending.get(zone)
        tolerance = timedelta(seconds=interval_s / 2)
        while pending and pending[0][0] < event_time - tolerance:
            pending.popleft()                              # interval never observed (gap)
            self.stats["unscored_predictions"] += 1
        if pending and abs(pending[0][0] - event_time) <= tolerance:
            _, predicted = pending.popleft()
            self.stats["scored_predictions"] += 1
            if self.monitor is not None:
                scale = self._scale(zone)
                self.monitor.add(actual_kw / scale, predicted / scale)
                self._maybe_retrain()

    def _maybe_retrain(self) -> None:
        status = self.monitor.status()
        if not status.triggered or self.retrainer is None:
            return
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            return
        self.stats["drift_triggers"] += 1
        self.logger.warning("Forecast drift: retraining", extra={
            "recent_cv_pct": round(status.recent_cv, 2), "reference_cv_pct": round(status.reference_cv, 2),
            "ratio": round(status.ratio, 2), "model_version": self.bundle.version})
        incumbent = self.bundle
        self.monitor.reset()             # wait a full window before judging again

        def work() -> None:
            try:
                outcome = self.retrainer(incumbent)
            except Exception as exc:     # never let retraining stop the service
                self.logger.error("Retraining crashed", extra={"error": str(exc)})
                return
            entry = {"at": datetime.now(timezone.utc).isoformat(), "trigger_ratio": round(status.ratio, 3),
                     "promoted": getattr(outcome, "promoted", False), "reason": getattr(outcome, "reason", ""),
                     "new_validation_rmse": getattr(outcome, "new_validation_rmse", None),
                     "incumbent_validation_rmse": getattr(outcome, "incumbent_validation_rmse", None)}
            self.retrain_log.append(entry)
            self.logger.info("Retraining finished", extra=entry)
            if entry["promoted"]:
                self._ready = outcome.bundle

        self._retrain_thread = threading.Thread(target=work, name="retrain", daemon=True)
        self._retrain_thread.start()

    def _swap_if_ready(self) -> None:
        ready, self._ready = self._ready, None
        if ready is None:
            return
        self.online.swap_bundle(ready)
        self.bundle = ready
        self.training_interval_s = ready.metadata.get("data_interval_seconds")
        self.monitor = self._new_monitor(ready)
        self._pending.clear()
        self.stats["model_swaps"] += 1
        self.logger.info("Now serving retrained model", extra={"version": ready.version})

    def __call__(self, message: ConsumedMessage) -> None:
        self._swap_if_ready()
        try:
            reading = validate_sensor_event(message.value)
        except ValidationError as exc:
            self.stats["invalid"] += 1
            self.logger.debug("Invalid event skipped", extra={"errors": exc.errors})
            return
        row = {column: getattr(reading, column) for column in BUILDING_COLUMNS}
        row["event_id"] = str(reading.event_id)
        self._check_interval(reading.interval_seconds)
        actual_kw = reading.energy_kwh * 3600 / reading.interval_seconds if reading.interval_seconds else None
        if actual_kw is not None:
            self._score_actual(reading.zone_id, reading.event_time, actual_kw, reading.interval_seconds)

        prediction = self.online.update(row)
        if prediction is None:
            self.stats["no_prediction"] += 1   # warming up, duplicate or gap
            return
        horizon_s = reading.interval_seconds * self.bundle.spec.horizon
        predicted_for = reading.event_time + timedelta(seconds=horizon_s)
        self.producer.send(ENERGY_PREDICTIONS, {
            "prediction_id": str(uuid.uuid5(_NAMESPACE, f"{reading.event_id}|{self.bundle.version}")),
            "source_event_id": str(reading.event_id),
            "building_id": reading.building_id,
            "zone_id": reading.zone_id,
            "event_time": reading.event_time.isoformat(),
            "predicted_for": predicted_for.isoformat(),
            "horizon_seconds": horizon_s,
            "predicted_power_kw": round(prediction.value, 4),
            "predicted_energy_kwh": round(prediction.value * horizon_s / 3600, 6),
            "model_name": self.bundle.model_name,
            "model_version": self.bundle.version,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        }, key=reading.zone_id)
        self._pending.setdefault(reading.zone_id, deque(maxlen=64)).append((predicted_for, prediction.value))
        self.stats["predictions"] += 1

    def _check_interval(self, interval_s: float) -> None:
        trained = self.training_interval_s
        if self._warned_interval or not trained:
            return
        if abs(interval_s - trained) > INTERVAL_MISMATCH_TOLERANCE * trained:
            self._warned_interval = True
            self.logger.warning(
                "Live reading interval differs from the training data; lag features cover a "
                "different time span and accuracy may drop",
                extra={"live_interval_s": interval_s, "training_interval_s": trained})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=f"python -m workers.{SERVICE}",
                                     description="Publish real-time energy predictions.")
    parser.add_argument("--model-version", help="model version (default: latest)")
    parser.add_argument("--max-messages", type=int)
    parser.add_argument("--idle-timeout", type=float)
    parser.add_argument("--broker-wait", type=float, default=60.0)
    parser.add_argument("--no-retrain", action="store_true", help="monitor drift but never retrain")
    parser.add_argument("--drift-window", type=int, default=DEFAULT_DRIFT_WINDOW)
    parser.add_argument("--drift-ratio", type=float, default=DEFAULT_DRIFT_RATIO)
    parser.add_argument("--retrain-history-days", type=float, default=DEFAULT_RETRAIN_HISTORY_DAYS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, stop_event: threading.Event | None = None) -> int:
    args = parse_args(argv)
    try:
        config = get_config()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    logger = configure_logging(config.LOGGING, SERVICE)
    if stop_event is None:
        stop_event = threading.Event()
        install_shutdown_handlers(stop_event)

    try:
        bundle = load_bundle(BUILDING_SPEC.name, args.model_version)
        wait_for_broker(config.KAFKA, timeout_s=args.broker_wait)
        ensure_topics(create_admin_client(config.KAFKA), config.KAFKA)
    except ModelNotFoundError as exc:
        logger.error("No model available", extra={"error": str(exc)})
        return 1
    except (KafkaUnavailableError, KafkaException) as exc:
        logger.error("Kafka not available", extra={"error": str(exc)})
        return 1

    producer = JsonProducer(config.KAFKA, name=SERVICE)
    try:
        retrainer = None
        if not args.no_retrain:
            from ml.retrain import retrain_on_recent_history

            def retrainer(incumbent: ModelBundle):
                return retrain_on_recent_history(config.DATABASE, incumbent,
                                                 building_id=config.SIMULATOR.building_id,
                                                 history_days=args.retrain_history_days)
        handler = PredictionHandler(bundle, producer, logger, retrainer=retrainer,
                                    drift_window=args.drift_window, drift_ratio=args.drift_ratio)
    except IncompatibleModelError as exc:
        logger.error("Incompatible model", extra={"error": str(exc)})
        producer.close()
        return 1
    test_metrics = bundle.metadata.get("metrics", {}).get(bundle.model_name, {}).get("test", {})
    logger.info("Prediction service started", extra={
        "model": bundle.model_name, "version": bundle.version,
        "history_required": bundle.spec.history_required,
        "training_interval_s": handler.training_interval_s, "offline_test_metrics": test_metrics,
        "drift_monitoring": handler.monitor is not None, "retraining": retrainer is not None})

    # Real-time service: a new consumer group starts at the newest events
    # instead of predicting thousands of historical readings.
    consumer = JsonConsumer(config.KAFKA, SERVICE, [BUILDING_SENSOR_DATA], auto_offset_reset="latest")
    try:
        consumer.run(handler, stop_event=stop_event, max_messages=args.max_messages,
                     idle_timeout_s=args.idle_timeout)
    except KafkaConsumerFatalError:
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted")
    finally:
        consumer.close()
        producer.close()
        logger.info("Prediction service stopped", extra=dict(handler.stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
