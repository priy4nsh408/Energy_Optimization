"""Tests for experiments.forecast_improvements on a small synthetic series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments import forecast_improvements as fi
from ml.features import FeatureSpec, build_features


def _frame(level_jump: float = 0.0):
    rng = np.random.default_rng(1)
    ts = pd.date_range("2016-01-01", periods=24 * 7 * 10, freq="h")
    hour = ts.hour.to_numpy()
    load = 10 + 5 * ((hour >= 8) & (hour <= 18)) + rng.normal(0, 0.3, len(ts))
    load[int(len(ts) * 0.8):] += level_jump                  # level change inside the test period
    temp = np.linspace(0, 30, len(ts))                       # drifts out of the training range
    df = pd.DataFrame({"timestamp": ts, "group": "B1", "load": load, "temp": temp})
    spec = FeatureSpec(name="t", target="load", target_unit="kWh", sensor_columns=("temp",),
                       lags=(1, 24), rolling_windows=(3,))
    return build_features(df, spec)


def test_history_masks_only_use_targets_before_cutoff():
    frame = _frame()
    cutoff = frame.timestamps.iloc[len(frame.timestamps) // 2]
    fit, val = fi.history_masks(frame, cutoff)
    assert (frame.target_times[fit] < cutoff).all() and (frame.target_times[val] < cutoff).all()
    assert frame.timestamps[fit].max() < frame.timestamps[val].min()
    assert not (fit & val).any()


def test_test_blocks_cover_the_test_rows_once():
    frame = _frame()
    test = np.zeros(len(frame.timestamps), dtype=bool)
    test[-24 * 20:] = True
    blocks = fi.test_blocks(frame, test, "week")
    covered = np.zeros_like(test)
    for start, mask in blocks:
        assert not (covered & mask).any()
        covered |= mask
        assert frame.timestamps[mask].min() == start
    assert (covered == test).all() and len(blocks) == 3


def test_evaluate_all_variants_same_test_rows():
    frame = _frame(level_jump=4.0)
    result = fi.evaluate(frame, block_freq="week", models=["linear_regression", "xgboost"],
                         sensor_columns=("temp",))
    res = result["results"]
    expected = {f"{m} | {f} | {t} | {s}" for m in ("linear_regression", "xgboost")
                for f in fi.FEATURE_SETS for t in fi.TARGETS for s in fi.SCHEDULES}
    assert expected | {"persistence"} == set(res)
    n = {v["test"]["n"] for v in res.values()}
    assert len(n) == 1
    for key, v in res.items():
        assert (v["validation"] is None) == key.endswith("walk-forward")
    # after a level jump, retraining must help the tree model trained on levels
    assert (res["xgboost | all | level | walk-forward"]["test"]["rmse"]
            < res["xgboost | all | level | static"]["test"]["rmse"])
    text = fi.render("kag", result, "kWh")
    assert "walk-forward" in text and "Validation R²" in text


def test_delta_prediction_adds_back_current_value():
    frame = _frame()
    split_rows = np.zeros(len(frame.timestamps), dtype=bool)
    split_rows[-50:] = True
    fit, val = fi.history_masks(frame, frame.timestamps[split_rows].min())
    delta = fi.fit_predict("linear_regression", frame, fit, val, split_rows, "delta", 0)
    level = fi.fit_predict("linear_regression", frame, fit, val, split_rows, "level", 0)
    # the current value is a feature, so a linear delta model is the same model shifted by it
    assert delta == pytest.approx(level, abs=1e-6)
