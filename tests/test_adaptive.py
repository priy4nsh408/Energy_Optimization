"""Tests for the adaptive forecaster, the drift monitor and drift-triggered retraining."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from config import SimulatorSettings
from ml.adaptive import AdaptiveForecaster, DriftMonitor
from ml.dataset import DatasetInfo, prepare_building_frame
from ml.features import BUILDING_SPEC, FeatureSpec, build_features
from ml.models import predict
from ml.registry import load_bundle
from ml.retrain import compare_and_promote
from ml.train import train_and_evaluate
from simulator.engine import BuildingSimulator
from streaming.consumer import ConsumedMessage
from tests.test_ml import building_rows


def two_building_frame(seed: int = 0):
    """Two buildings with the same daily shape; B is 50x larger and purely linear in its lags."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2016-01-01", periods=24 * 120, freq="h")
    shape = 1 + 0.5 * np.sin(2 * np.pi * t.hour / 24)
    a = shape * (1 + 0.3 * (t.day_of_week >= 5)) + rng.normal(0, 0.05, len(t))
    b = 50 * shape + rng.normal(0, 0.5, len(t))
    df = pd.concat([pd.DataFrame({"timestamp": t, "group": "A", "load": a}),
                    pd.DataFrame({"timestamp": t, "group": "B", "load": b})], ignore_index=True)
    spec = FeatureSpec(name="t", target="load", target_unit="kW", sensor_columns=(), lags=(1, 2, 24),
                       rolling_windows=(3, 24))
    return build_features(df, spec)


def split_masks(frame):
    cut1, cut2 = pd.Timestamp("2016-03-15"), pd.Timestamp("2016-04-10")
    tt, ts = frame.target_times, frame.timestamps
    return ((tt < cut1).to_numpy(), ((ts >= cut1) & (tt < cut2)).to_numpy(), (ts >= cut2).to_numpy())


def test_adaptive_forecaster_scales_groups_and_predicts_in_original_units():
    frame = two_building_frame()
    train, val, test = split_masks(frame)
    g = frame.groups.to_numpy()
    model = AdaptiveForecaster({"learning_rate": 0.1, "max_depth": 4}, n_jobs=1).fit(
        frame.X[train], frame.y[train], frame.X[val], frame.y[val], groups=g[train], groups_val=g[val])
    assert model.scales_["B"] == pytest.approx(50 * model.scales_["A"], rel=0.1)
    pred = model.predict(frame.X[test], g[test])
    y = frame.y[test].to_numpy()
    for group in ("A", "B"):
        rows = g[test] == group
        cv = 100 * np.sqrt(np.mean((pred[rows] - y[rows]) ** 2)) / y[rows].mean()
        assert cv < 15, (group, cv)
    assert model.validation_cv_["pooled"] > 0
    # fallback groups are a subset of the groups and change predictions only there
    plain = model.predict(frame.X[test], g[test], use_fallback=False)
    for group in set(g) - set(model.fallback_groups_):
        assert np.allclose(pred[g[test] == group], plain[g[test] == group])


def test_adaptive_forecaster_reads_groups_from_one_hot_and_handles_unseen_group():
    frame = two_building_frame()
    X = frame.X.copy()
    X["group_A"], X["group_B"] = (frame.groups == "A").astype(float), (frame.groups == "B").astype(float)
    train, val, _ = split_masks(frame)
    model = AdaptiveForecaster({"learning_rate": 0.1}, n_jobs=1, fallback=False).fit(
        X[train], frame.y[train], X[val], frame.y[val])
    assert set(model.scales_) == {"A", "B"} and model.fallback_groups_ == []
    assert np.allclose(model.predict(X[val]), model.predict(X[val], frame.groups[val].to_numpy()))
    unseen = model.predict(X[val].head(5), np.array(["C"] * 5))   # scale from its own recent level
    assert np.isfinite(unseen).all()


def test_drift_monitor_triggers_only_on_clearly_worse_error_and_respects_cooldown():
    monitor = DriftMonitor(reference_cv=10.0, window=5, ratio=1.25, min_samples=10, cooldown=3)
    for _ in range(5):
        monitor.add(np.ones(4), np.full(4, 1.10))          # CV 10 %: as on validation
    assert not monitor.status().triggered
    for _ in range(5):
        monitor.add(np.ones(4), np.full(4, 1.20))          # CV 20 %: twice as bad
    status = monitor.status()
    assert status.triggered and status.ratio == pytest.approx(2.0)
    monitor.reset(reference_cv=20.0)
    monitor.add(np.ones(4), np.full(4, 1.5))
    assert not monitor.status().triggered                  # cooldown + too few samples
    monitor.add([np.nan], [1.0])                           # non-finite values are ignored
    assert monitor.status().samples == 4


@pytest.fixture(scope="module")
def adaptive_bundle(tmp_path_factory):
    rows = building_rows(ticks=600)
    frame = build_features(prepare_building_frame(pd.DataFrame(rows)), BUILDING_SPEC)
    info = DatasetInfo("building_test", "simulator", len(rows), "", "")
    root = tmp_path_factory.mktemp("artifacts")
    bundle, metadata = train_and_evaluate(frame, BUILDING_SPEC, info, artifact_root=root, primary="adaptive",
                                          model_names=["linear_regression"])
    return bundle, metadata, frame, info, root


def test_train_saves_adaptive_bundle_that_serves_and_reports(adaptive_bundle):
    bundle, metadata, frame, _, root = adaptive_bundle
    loaded = load_bundle(BUILDING_SPEC.name, root=root)
    assert loaded.model_name == "adaptive" and loaded.version == bundle.version
    assert set(loaded.metadata["adaptive"]["group_scales"]) == {"Z1", "Z2", "Z3", "Z4", "Z5"}
    assert loaded.metadata["adaptive"]["drift_reference_cv_pct"] > 0
    assert "adaptive" in metadata["metrics"] and "adaptive" in metadata["test_metrics_by_group"]["Z1"]
    assert np.allclose(predict(loaded.model, frame.X.head(20)), predict(bundle.model, frame.X.head(20)))


def test_retrained_model_is_promoted_only_if_better(adaptive_bundle):
    bundle, _, frame, info, root = adaptive_bundle

    class Worse:          # an incumbent that always predicts zero is easy to beat
        def predict(self, X):
            return np.zeros(len(X))

    new, meta = train_and_evaluate(frame, BUILDING_SPEC, info, artifact_root=root, primary="adaptive",
                                   model_names=["linear_regression"], incumbent=Worse(), set_latest=False)
    assert load_bundle(BUILDING_SPEC.name, root=root).version == bundle.version   # not promoted yet
    outcome = compare_and_promote(new, meta, root)
    assert outcome.promoted and load_bundle(BUILDING_SPEC.name, root=root).version == new.version

    perfect = {**meta, "metrics": {**meta["metrics"], "incumbent": {"validation": {"rmse": 0.0}}}}
    outcome = compare_and_promote(bundle, perfect, root)
    assert not outcome.promoted and load_bundle(BUILDING_SPEC.name, root=root).version == new.version


def test_prediction_service_retrains_on_drift_and_swaps_model(adaptive_bundle):
    from workers.prediction_service import PredictionHandler

    bundle, *_ = adaptive_bundle

    class Producer:
        def send(self, topic, value, key=None):
            pass

    @dataclass
    class Outcome:
        promoted: bool
        bundle: object
        reason: str = "test"
        new_validation_rmse: float = 1.0
        incumbent_validation_rmse: float = 2.0

    calls = []

    def retrainer(incumbent):
        calls.append(incumbent.version)
        return Outcome(True, bundle)

    handler = PredictionHandler(bundle, Producer(), logging.getLogger("test"), retrainer=retrainer,
                                drift_window=10, drift_ratio=1.25)
    handler.monitor.reference_cv = 1e-6                    # any real error counts as drift
    simulator = BuildingSimulator(SimulatorSettings(interval_seconds=1, speed_factor=300, random_seed=3,
                                                    start_time=datetime(2026, 3, 2, tzinfo=timezone.utc)))
    for tick in range(20):
        for i, event in enumerate(simulator.tick()):
            handler(ConsumedMessage("building_sensor_data", event["zone_id"], event, 0, tick * 5 + i, None))
        if handler._retrain_thread is not None:
            handler._retrain_thread.join()
    assert handler.stats["scored_predictions"] > 0
    assert calls and handler.stats["drift_triggers"] >= 1
    assert handler.stats["model_swaps"] >= 1 and handler.retrain_log[0]["promoted"]


def test_prediction_service_without_reference_does_not_monitor(tmp_path):
    from workers.prediction_service import PredictionHandler

    rows = building_rows(ticks=300)
    frame = build_features(prepare_building_frame(pd.DataFrame(rows)), BUILDING_SPEC)
    bundle, _ = train_and_evaluate(frame, BUILDING_SPEC, DatasetInfo("b", "sim", len(rows), "", ""),
                                   artifact_root=tmp_path, model_names=["linear_regression"])
    handler = PredictionHandler(bundle, producer=None, logger=logging.getLogger("test"))
    assert handler.monitor is None
