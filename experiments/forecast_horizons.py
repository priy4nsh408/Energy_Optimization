"""Step A: does a different forecast question work better?

Compares, on the same data and the same chronological split:

* **horizon** - next step (current setup) vs **day-ahead** (the same hour
  tomorrow, 24 h ahead), the horizon an optimiser needs for pre-heating and
  pre-cooling;
* **aggregation** (UCI house only) - 10-minute values (current) vs hourly totals;
* **weather** for day-ahead forecasts - none, the weather *now*, and the
  actually observed weather at the target hour. The last one is a *perfect*
  weather forecast, i.e. an upper bound for what a weather-forecast API could
  add; a real forecast is less accurate.

Because the difficulty differs between horizons, the main measure is
**skill** = 1 - RMSE(model) / RMSE(naive), where the naive forecast is the
value at forecast time (for day-ahead: the same hour yesterday). The seasonal
naive forecast (same hour last week) is also reported. Models: linear
regression and XGBoost with history features (the winners of the earlier
steps); random forest is left out here for run time.

Usage::

    python -m experiments.forecast_horizons --dataset kag|bdg2
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import BASE_DIR
from ml.evaluate import regression_metrics
from ml.features import FeatureSpec, build_features
from ml.models import fit_model, make_models
from ml.train import chronological_split

logger = logging.getLogger(__name__)

RESULTS_DIR = BASE_DIR / "docs" / "results"
MODELS = ("linear_regression", "xgboost")
KAG_WEATHER = ("T_out", "RH_out", "Windspeed", "Tdewpoint")
BDG2_WEATHER = ("airTemperature", "dewTemperature", "windSpeed")


def load(dataset: str) -> tuple[dict[str, pd.DataFrame], tuple[str, ...], str]:
    """Standardised frames per aggregation level, weather columns, target name."""
    if dataset == "kag":
        from ml.dataset import load_kag

        df, _ = load_kag()
        keep = ["timestamp", "group", "Appliances", *KAG_WEATHER]
        ten_min = df[keep].copy()
        hourly = (ten_min.set_index("timestamp")
                  .resample("h").agg({"Appliances": "sum", **{c: "mean" for c in KAG_WEATHER},
                                       "group": "first"}))
        counts = ten_min.set_index("timestamp")["Appliances"].resample("h").count()
        hourly = hourly[counts == 6].reset_index()             # complete hours only
        return {"10 min": ten_min, "hourly": hourly}, KAG_WEATHER, "Appliances"
    from experiments.real_buildings_forecast import load_bdg2, make_spec, scale_per_building

    data, _, _ = load_bdg2()
    spec = make_spec(sorted(data["group"].unique().tolist()))
    data, _ = scale_per_building(data, spec)
    return {"hourly": data[["timestamp", "group", "energy_kwh", *BDG2_WEATHER]]}, BDG2_WEATHER, "energy_kwh"


def make_frame(df: pd.DataFrame, target: str, weather: tuple[str, ...], steps_per_hour: int,
               horizon_h: int, weather_mode: str):
    """Feature frame for one horizon and weather option."""
    h = horizon_h * steps_per_hour
    day, week = 24 * steps_per_hour, 168 * steps_per_hour
    groups = tuple(sorted(df["group"].unique())) if df["group"].nunique() > 1 else ()
    df = df.sort_values(["group", "timestamp"]).copy()
    sensors: tuple[str, ...] = ()
    if weather_mode == "now":
        sensors = weather
    elif weather_mode == "at target (perfect forecast)":
        for c in weather:
            df[f"{c}_at_target"] = df.groupby("group")[c].shift(-h)
        df = df.dropna(subset=[f"{c}_at_target" for c in weather])
        sensors = tuple(f"{c}_at_target" for c in weather)
    # lag k = value k steps before forecast time; day - h / week - h = same hour yesterday / last week
    lags = sorted(k for k in {1, 2, 3, day - h, day, week - h, week} if k > 0)
    spec = FeatureSpec(name="horizon", target=target, target_unit="", sensor_columns=sensors,
                       lags=tuple(lags), rolling_windows=(3, day), horizon=h, group_values=groups)
    return build_features(df, spec), spec


def evaluate(frame, h: int, steps_per_hour: int) -> dict[str, Any]:
    split = chronological_split(frame)
    X, y = frame.X, frame.y
    test, val = split.test, split.validation
    week = 168 * steps_per_hour
    seasonal_lag = f"target_lag{week - h}" if week > h else f"target_lag{week}"
    out: dict[str, Any] = {"naive": regression_metrics(y[test], frame.current[test])}
    if seasonal_lag in X.columns:
        out["seasonal naive (1 week)"] = regression_metrics(y[test], X.loc[test, seasonal_lag])
    for name in MODELS:
        model = make_models(42)[name]
        fit_model(name, model, X[split.train], y[split.train], X[val], y[val])
        pred = np.clip(model.predict(X[test]), 0, None)
        out[name] = regression_metrics(y[test], pred)
        out[name]["validation_rmse"] = float(np.sqrt(np.mean(
            (np.clip(model.predict(X[val]), 0, None) - y[val]) ** 2)))
        # per-group CV(RMSE)
        groups = frame.groups[test].to_numpy()
        actual = y[test].to_numpy()
        cvs = [100 * np.sqrt(np.mean((pred[groups == g] - actual[groups == g]) ** 2)) / actual[groups == g].mean()
               for g in sorted(set(groups))]
        out[name]["median_cv_rmse_pct"] = float(np.median(cvs))
    naive_rmse = out["naive"]["rmse"]
    for k, v in out.items():
        v["skill_vs_naive"] = 1 - v["rmse"] / naive_rmse
    return {"metrics": out, "test": split.describe(frame)["test"]}


def run(dataset: str) -> dict[str, Any]:
    frames, weather, target = load(dataset)
    rows = []
    cases = [("10 min", 1 / 6), ("10 min", 24), ("hourly", 1), ("hourly", 24)] if dataset == "kag" \
        else [("hourly", 1), ("hourly", 24)]
    for agg, horizon_h in cases:
        steps_per_hour = 6 if agg == "10 min" else 1
        h_steps = max(1, round(horizon_h * steps_per_hour))
        modes = ["none", "now"] + (["at target (perfect forecast)"] if horizon_h >= 24 else [])
        for mode in modes:
            if horizon_h >= 1:
                frame, _ = make_frame(frames[agg], target, weather, steps_per_hour, int(horizon_h), mode)
            else:
                frame, _ = make_frame_next_step(frames[agg], target, weather, mode)
            result = evaluate(frame, h_steps, steps_per_hour)
            label = "next 10 min" if horizon_h < 1 else ("next hour" if horizon_h == 1 else "day-ahead (24 h)")
            rows.append({"aggregation": agg, "horizon": label, "weather": mode, **result})
            logger.info("%s %s weather=%s: %s", agg, label, mode,
                        {k: round(v["skill_vs_naive"], 3) for k, v in result["metrics"].items()})
    return {"dataset": dataset, "created_at": datetime.now(timezone.utc).isoformat(), "rows": rows}


def make_frame_next_step(df, target, weather, mode):
    """10-minute next-step frame (the original UCI task), with or without weather."""
    sensors = weather if mode == "now" else ()
    spec = FeatureSpec(name="h", target=target, target_unit="", sensor_columns=sensors,
                       lags=(1, 2, 3, 6, 144, 1008), rolling_windows=(3, 6, 36), horizon=1)
    return build_features(df, spec), spec


def render(result: dict[str, Any]) -> str:
    title = {"kag": "UCI Appliances house", "bdg2": "24 real offices (BDG2, per-building scaling)"}[result["dataset"]]
    lines = [
        f"# Step A - forecast horizon and weather: {title}",
        "",
        f"Generated by `python -m experiments.forecast_horizons --dataset {result['dataset']}` on "
        f"{result['created_at']}. All numbers come from this run.",
        "",
        "* Skill = 1 - RMSE(model) / RMSE(naive). Naive = value at forecast time (for day-ahead: the "
        "same hour yesterday). Skill > 0 means the model beats the naive forecast.",
        "* Weather `at target (perfect forecast)` uses the observed weather at the target hour: an upper "
        "bound for a weather-forecast API.",
        "",
        "| Data | Horizon | Weather input | Naive R² | Seasonal naive skill | LR skill | XGB skill | XGB R² | XGB median CV(RMSE) % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        m = r["metrics"]
        seasonal = m.get("seasonal naive (1 week)", {}).get("skill_vs_naive")
        lines.append(
            f"| {r['aggregation']} | {r['horizon']} | {r['weather']} | {m['naive']['r2']:.3f} | "
            f"{'-' if seasonal is None else f'{seasonal:+.3f}'} | {m['linear_regression']['skill_vs_naive']:+.3f} | "
            f"{m['xgboost']['skill_vs_naive']:+.3f} | {m['xgboost']['r2']:.3f} | "
            f"{m['xgboost']['median_cv_rmse_pct']:.1f} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("kag", "bdg2"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(args.dataset)
    stem = f"forecast_horizons_{args.dataset}"
    (RESULTS_DIR / f"{stem}.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
