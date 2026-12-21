"""Tests for experiments.forecast_steps on a small synthetic series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments import forecast_steps as fs
from ml.features import FeatureSpec, build_features


def _dataset() -> fs.Dataset:
    rng = np.random.default_rng(2)
    ts = pd.date_range("2016-01-01", periods=24 * 7 * 10, freq="h")
    hour = ts.hour.to_numpy()
    load = 10 + 5 * ((hour >= 8) & (hour <= 18)) * (ts.day_of_week < 5) + rng.normal(0, 0.3, len(ts))
    df = pd.DataFrame({"timestamp": ts, "group": "B1", "load": load,
                       "temp": np.linspace(-5, 30, len(ts))})
    spec = FeatureSpec(name="t", target="load", target_unit="kWh", sensor_columns=("temp",),
                       lags=(1, 24), rolling_windows=(3,))
    return fs.Dataset("kag", build_features(df, spec), ("temp",), "temp", {"B1": "US"}, "week")


def test_extra_features_holiday_and_degree_hours():
    ds = _dataset()
    X = fs.add_extra_features(ds.frame, ds)
    new_year = (ds.frame.target_times.dt.strftime("%m-%d") == "01-01").to_numpy()
    assert X.loc[new_year, "tgt_holiday"].eq(1).all()
    assert X.loc[~new_year & (ds.frame.target_times.dt.month == 1).to_numpy(), "tgt_holiday"].sum() > 0  # MLK day
    t = ds.frame.X["temp"]
    assert ((X["heating_degree_h"] > 0) == (t < 18)).all()
    assert (X["heating_degree_h"] - X["cooling_degree_h"]).round(9).equals((18 - t).round(9))


def test_design_drops_sensors_and_extras_by_config():
    ds = _dataset()
    X = fs.add_extra_features(ds.frame, ds)
    cols = fs._design(ds, X, fs.Config()).columns
    assert "temp" in cols and "tgt_holiday" not in cols
    cols = fs._design(ds, X, fs.Config(features="history", extras=True)).columns
    assert "temp" not in cols and "tgt_holiday" in cols


def test_run_keeps_only_steps_that_improve_validation(monkeypatch):
    ds = _dataset()
    monkeypatch.setattr(fs, "load_dataset", lambda name: ds)
    result = fs.run("kag")
    assert [s["step"] for s in result["steps"]] == [t for t, _ in fs.STEPS]
    best = None
    for s in result["steps"]:
        v = s["scores"]["validation"][s["best_model_on_validation"]]["rmse"]
        assert s["kept"] == (best is None or v < best)
        if s["kept"]:
            best = v
    assert "ensemble" in result["steps"][4]["scores"]["test"]
    assert "hybrid" in result["steps"][5]["scores"]["test"]
    assert "Kept" in fs.render(result)
