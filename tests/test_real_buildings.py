"""Tests for the Building Data Genome 2 real-building forecast experiment,
on a small synthetic copy of the BDG2 file layout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments import real_buildings_forecast as rbf
from ml.dataset import DatasetError


def _write_bdg2(directory, hours: int = 24 * 7 * 8) -> None:
    rng = np.random.default_rng(0)
    ts = pd.date_range("2016-01-01", periods=hours, freq="h")
    hour = ts.hour.to_numpy()
    profile = 1.0 + 0.8 * ((hour >= 8) & (hour <= 18)) * (ts.day_of_week.to_numpy() < 5)
    elec = {"timestamp": ts}
    meta = []
    for site in ("A", "B"):
        for i, size in enumerate((10.0, 100.0, 50.0)):
            b = f"{site}_office_{i}"
            elec[b] = size * profile + rng.normal(0, 0.05 * size, hours)
            meta.append({"building_id": b, "site_id": site, "primaryspaceusage": "Office", "sqm": 1000})
    for i in range(3):
        elec[f"A_office_{i}"][5 + i] = np.nan             # small gap, gets interpolated
    elec["B_office_2"] = np.full(hours, 7.0)              # stuck meter, must be rejected
    meta.append({"building_id": "A_lab", "site_id": "A", "primaryspaceusage": "Laboratory", "sqm": 1})
    elec["A_lab"] = rng.normal(5, 1, hours)
    pd.DataFrame(elec).to_csv(directory / "electricity_cleaned.csv", index=False)
    pd.DataFrame(meta).to_csv(directory / "metadata.csv", index=False)
    weather = pd.concat([pd.DataFrame({"timestamp": ts, "site_id": s,
                                       "airTemperature": 10 + 5 * np.sin(hour / 24 * 2 * np.pi),
                                       "dewTemperature": 5.0, "windSpeed": 3.0}) for s in ("A", "B")])
    weather.to_csv(directory / "weather.csv", index=False)


def test_longest_constant_run():
    assert rbf.longest_constant_run(pd.Series([1, 1, 2, 2, 2, np.nan, 3])) == 3
    assert rbf.longest_constant_run(pd.Series([], dtype=float)) == 0


def test_load_selects_quality_offices_per_site(tmp_path):
    _write_bdg2(tmp_path)
    data, info, quality = rbf.load_bdg2(tmp_path, per_site=2)
    groups = sorted(data["group"].unique())
    assert groups == ["A_office_0", "A_office_1", "B_office_0", "B_office_1"]
    assert "A_lab" not in quality["building_id"].tolist()          # not an office
    assert quality.attrs["summary"]["passing_quality"] == 5         # stuck meter rejected
    assert data["energy_kwh"].notna().all() and data["airTemperature"].notna().all()
    assert info.rows == len(data)


def test_load_raises_without_files(tmp_path):
    with pytest.raises(DatasetError):
        rbf.load_bdg2(tmp_path)


def test_scaling_uses_training_period_only(tmp_path):
    _write_bdg2(tmp_path)
    data, _, _ = rbf.load_bdg2(tmp_path, per_site=2)
    spec = rbf.make_spec(sorted(data["group"].unique()))
    changed = data.copy()
    late = changed["timestamp"] > changed["timestamp"].quantile(0.9)
    changed.loc[late, "energy_kwh"] *= 100                          # alter only the test period
    _, scales = rbf.scale_per_building(data, spec)
    _, scales_changed = rbf.scale_per_building(changed, spec)
    assert scales == pytest.approx(scales_changed)


@pytest.mark.parametrize("scale", [False, True])
def test_run_reports_per_building_metrics(tmp_path, monkeypatch, scale):
    _write_bdg2(tmp_path)
    monkeypatch.setattr(rbf, "ARTIFACT_ROOT", tmp_path / "artifacts")
    result = rbf.run(per_site=2, model_names=["linear_regression"], data_dir=tmp_path, scale=scale)
    assert set(result["per_building"]) == {"A_office_0", "A_office_1", "B_office_0", "B_office_1"}
    for name in ("persistence (naive)", "seasonal naive (1 week)", "xgboost", "linear_regression"):
        s = result["summary"][name]
        assert s["buildings"] == 4 and np.isfinite(s["median_cv_rmse_pct"])
    # the synthetic load is a clean weekly profile: the learned models beat persistence
    assert (result["summary"]["linear_regression"]["median_cv_rmse_pct"]
            < result["summary"]["persistence (naive)"]["median_cv_rmse_pct"])
    text = rbf.render(result)
    assert "ASHRAE" in text and "A_office_0" in text
