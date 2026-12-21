"""Test the energy forecast on real office buildings (Building Data Genome 2).

The project's forecast pipeline (leakage-safe features, chronological
70/15/15 split, persistence / linear regression / random forest / XGBoost)
is trained and tested on measured hourly electricity of real offices instead
of the simulator.

Data: Building Data Genome 2 (Miller et al., Scientific Data 2020),
https://github.com/buds-lab/building-data-genome-project-2. Files expected in
``data/raw/bdg2/``: ``metadata.csv``, ``weather.csv``,
``electricity_cleaned.csv`` (hourly kWh, 2016-2017, local time).

Selection (repeatable, decided before looking at model results): offices whose
2-year series has <= 2 % missing hours, <= 1 % zero hours and no constant run
longer than 24 h (stuck meter); then the ``--per-site`` offices with the fewest
missing hours from every site that has that many.

Besides the pooled metrics of :func:`ml.train.train_and_evaluate`, per-building
normalised metrics are reported: CV(RMSE) and NMBE in % of the building's mean
test load (ASHRAE Guideline 14 calibration limits for hourly models are
CV(RMSE) <= 30 % and |NMBE| <= 10 %), plus a seasonal-naive baseline
(same hour one week earlier).

Usage::

    python -m experiments.real_buildings_forecast [--per-site 4] [--models xgboost,linear_regression]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import BASE_DIR
from ml.dataset import DatasetError, DatasetInfo, file_sha256
from ml.evaluate import regression_metrics
from ml.features import FeatureSpec, build_features
from ml.models import predict
from ml.train import chronological_split, train_and_evaluate

logger = logging.getLogger(__name__)

DATA_DIR = BASE_DIR / "data" / "raw" / "bdg2"
RESULTS_DIR = BASE_DIR / "docs" / "results"
ARTIFACT_ROOT = BASE_DIR / "ml" / "artifacts"
WEATHER_COLUMNS = ("airTemperature", "dewTemperature", "windSpeed")
MAX_MISSING_SHARE = 0.02
MAX_ZERO_SHARE = 0.01
MAX_CONSTANT_RUN_H = 24
MAX_FILL_GAP_H = 3
SEASONAL_LAG = 167          # target at t-167 h is the value one week before the target time t+1


def longest_constant_run(values: pd.Series) -> int:
    v = values.dropna()
    if v.empty:
        return 0
    change = v.ne(v.shift()).cumsum()
    return int(change.value_counts().max())


def building_quality(series: pd.Series) -> dict[str, float]:
    return {
        "missing_share": float(series.isna().mean()),
        "zero_share": float((series == 0).mean()),
        "longest_constant_run_h": longest_constant_run(series),
    }


def select_buildings(meta: pd.DataFrame, elec: pd.DataFrame, per_site: int) -> tuple[list[str], pd.DataFrame]:
    """Quality-filtered offices, ``per_site`` per site (fewest missing hours first)."""
    offices = meta[(meta["primaryspaceusage"] == "Office") & meta["building_id"].isin(elec.columns)]
    rows = []
    for _, b in offices.iterrows():
        q = building_quality(elec[b["building_id"]])
        rows.append({"building_id": b["building_id"], "site_id": b["site_id"], "sqm": b["sqm"], **q})
    quality = pd.DataFrame(rows)
    ok = quality[(quality["missing_share"] <= MAX_MISSING_SHARE)
                 & (quality["zero_share"] <= MAX_ZERO_SHARE)
                 & (quality["longest_constant_run_h"] <= MAX_CONSTANT_RUN_H)]
    chosen = []
    for _, site in ok.sort_values(["missing_share", "building_id"]).groupby("site_id", sort=True):
        if len(site) >= per_site:
            chosen.extend(site["building_id"].head(per_site).tolist())
    summary = {"offices_with_electricity": len(quality), "passing_quality": len(ok),
               "sites_passing": int(ok["site_id"].nunique())}
    quality.attrs["summary"] = summary
    return sorted(chosen), quality


def load_bdg2(data_dir: Path = DATA_DIR, per_site: int = 4) -> tuple[pd.DataFrame, DatasetInfo, pd.DataFrame]:
    paths = {n: data_dir / f"{n}.csv" for n in ("metadata", "weather", "electricity_cleaned")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise DatasetError(
            f"BDG2 files not found: {missing}. Download metadata.csv, weather.csv and "
            "electricity_cleaned.csv from github.com/buds-lab/building-data-genome-project-2 (data/) "
            f"into {data_dir}.")
    meta = pd.read_csv(paths["metadata"])
    elec = pd.read_csv(paths["electricity_cleaned"], parse_dates=["timestamp"]).set_index("timestamp")
    weather = pd.read_csv(paths["weather"], parse_dates=["timestamp"])

    buildings, quality = select_buildings(meta, elec, per_site)
    if not buildings:
        raise DatasetError("No office passed the quality rule.")
    site_of = meta.set_index("building_id")["site_id"]

    frames, filled, dropped = [], 0, 0
    for b in buildings:
        series = elec[b].astype(float)
        gaps = series.isna().sum()
        series = series.interpolate(limit=MAX_FILL_GAP_H, limit_area="inside")
        filled += int(gaps - series.isna().sum())
        df = series.rename("energy_kwh").reset_index()
        df["group"] = b
        df["site_id"] = site_of[b]
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)

    w = weather[weather["site_id"].isin(data["site_id"].unique())][["timestamp", "site_id", *WEATHER_COLUMNS]]
    w = w.drop_duplicates(["site_id", "timestamp"])
    grid = []
    for site, g in w.groupby("site_id"):
        g = g.set_index("timestamp").reindex(elec.index)
        g[list(WEATHER_COLUMNS)] = g[list(WEATHER_COLUMNS)].interpolate(limit=6, limit_area="inside")
        g["site_id"] = site
        grid.append(g.rename_axis("timestamp").reset_index())
    data = data.merge(pd.concat(grid, ignore_index=True), on=["timestamp", "site_id"], how="left")

    before = len(data)
    data = data.dropna(subset=["energy_kwh", *WEATHER_COLUMNS]).sort_values(["timestamp", "group"])
    dropped = before - len(data)
    data = data.reset_index(drop=True)

    sha = {n: file_sha256(p) for n, p in paths.items()}
    info = DatasetInfo(
        name="bdg2_offices",
        source="Building Data Genome 2 (electricity_cleaned.csv, weather.csv, metadata.csv)",
        rows=len(data), start=str(data["timestamp"].min()), end=str(data["timestamp"].max()),
        sha256=sha["electricity_cleaned"],
        dropped_rows={"missing_after_fill": int(dropped)},
        notes=[f"{len(buildings)} offices, {per_site} per site, sites "
               f"{sorted(data['site_id'].unique().tolist())}",
               f"gaps <= {MAX_FILL_GAP_H} h interpolated: {filled} values",
               f"quality rule: missing <= {MAX_MISSING_SHARE:.0%}, zero <= {MAX_ZERO_SHARE:.0%}, "
               f"constant run <= {MAX_CONSTANT_RUN_H} h",
               f"sha256 metadata {sha['metadata']}, weather {sha['weather']}"],
    )
    return data, info, quality


def make_spec(buildings: list[str]) -> FeatureSpec:
    return FeatureSpec(
        name="bdg2_offices", target="energy_kwh", target_unit="kWh per hour",
        sensor_columns=WEATHER_COLUMNS, lags=(1, 2, 3, 23, 24, SEASONAL_LAG, 168),
        rolling_windows=(3, 24), horizon=1, group_values=tuple(buildings))


def per_building_metrics(frame, split, bundle, fitted_models: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalised accuracy per building on the test split."""
    X, y = frame.X, frame.y
    lag_col = f"target_lag{SEASONAL_LAG}"
    out: dict[str, Any] = {}
    for b in sorted(frame.groups[split.test].unique()):
        mask = split.test & (frame.groups == b).to_numpy()
        actual = y[mask].to_numpy()
        mean = float(actual.mean())
        preds = {"persistence (naive)": frame.current[mask].to_numpy(),
                 "seasonal naive (1 week)": X.loc[mask, lag_col].to_numpy(),
                 "xgboost": predict(bundle.model, X[mask])}
        for name, model in (fitted_models or {}).items():
            preds[name] = predict(model, X[mask])
        out[str(b)] = {"mean_kwh": round(mean, 3), "n": int(mask.sum()), "models": {}}
        for name, p in preds.items():
            m = regression_metrics(actual, p)
            m["cv_rmse_pct"] = 100 * m["rmse"] / mean if mean else float("nan")
            m["nmbe_pct"] = 100 * float((p - actual).sum()) / (len(actual) * mean) if mean else float("nan")
            out[str(b)]["models"][name] = m
    return out


def summarise(per_building: dict[str, Any]) -> dict[str, Any]:
    models = next(iter(per_building.values()))["models"].keys()
    summary = {}
    for name in models:
        cv = np.array([v["models"][name]["cv_rmse_pct"] for v in per_building.values()])
        nmbe = np.array([v["models"][name]["nmbe_pct"] for v in per_building.values()])
        r2 = np.array([v["models"][name]["r2"] for v in per_building.values()])
        summary[name] = {
            "median_cv_rmse_pct": float(np.median(cv)), "mean_cv_rmse_pct": float(cv.mean()),
            "worst_cv_rmse_pct": float(cv.max()), "median_r2": float(np.median(r2)),
            "median_abs_nmbe_pct": float(np.median(np.abs(nmbe))),
            "buildings_meeting_ashrae14": int(((cv <= 30) & (np.abs(nmbe) <= 10)).sum()),
            "buildings": len(cv),
        }
    return summary


def render(result: dict[str, Any]) -> str:
    md, ds, sp = result["metadata"], result["metadata"]["dataset"], result["metadata"]["split"]
    pooled = md["metrics"]
    scaled, scales = result.get("per_building_scale"), result.get("training_mean_kwh") or {}
    unit = "multiples of the building's training-mean load" if scaled else "kWh"
    lines = [
        "# Energy forecast on real office buildings (Building Data Genome 2)"
        + (", per-building scaling" if scaled else ""),
        "",
        "Generated by `python -m experiments.real_buildings_forecast"
        + (" --scale" if scaled else "") + "`. All numbers come from this run.",
        *(["", "Each building's load is divided by its own mean over the training period before "
           "training (one shared model for all buildings, but every building has the same weight). "
           "Per-building CV(RMSE), NMBE and R² are not changed by this scaling."] if scaled else []),
        "",
        "* **Task:** predict the next hour's electricity (kWh) of each building from data available now.",
        f"* **Data:** {ds['source']}; {ds['rows']} building-hours, {ds['start']} to {ds['end']}.",
        *[f"* {n}" for n in ds["notes"][:3]],
        f"* **Selection:** {result['selection']['offices_with_electricity']} offices with electricity, "
        f"{result['selection']['passing_quality']} pass the quality rule (in "
        f"{result['selection']['sites_passing']} sites).",
        f"* **Split (chronological, all buildings share the dates):** train {sp['train']['start']} to "
        f"{sp['train']['end']}, validation {sp['validation']['start']} to {sp['validation']['end']}, "
        f"test {sp['test']['start']} to {sp['test']['end']} ({sp['test']['rows']} rows).",
        "* **Features:** target lags 1-3, 23-24, 167-168 h, rolling mean/std (3, 24 h), outdoor air "
        "temperature, dew point and wind speed of the building's site, calendar of the target hour, "
        "building one-hot.",
        "",
        f"## Pooled test metrics (all buildings, {unit})",
        "",
        "| Model | MAE | RMSE | R² |",
        "|---|---|---|---|",
        *[f"| {name} | {v['test']['mae']:.2f} | {v['test']['rmse']:.2f} | {v['test']['r2']:.4f} |"
          for name, v in pooled.items()],
        "",
        ("Pooled metrics weight every building equally because of the scaling; the per-building view "
         "below is still the fair one." if scaled else
         "Pooled R² is inflated by the size differences between buildings; the per-building view below "
         "is the fair one."),
        "",
        "## Per-building accuracy on the test period",
        "",
        "CV(RMSE) and NMBE are in % of each building's mean test load. ASHRAE Guideline 14 accepts "
        "hourly models with CV(RMSE) ≤ 30 % and |NMBE| ≤ 10 %.",
        "",
        "| Model | Median CV(RMSE) % | Mean CV(RMSE) % | Worst CV(RMSE) % | Median R² | Median abs NMBE % | Meets ASHRAE 14 |",
        "|---|---|---|---|---|---|---|",
        *[f"| {name} | {s['median_cv_rmse_pct']:.1f} | {s['mean_cv_rmse_pct']:.1f} | "
          f"{s['worst_cv_rmse_pct']:.1f} | {s['median_r2']:.3f} | {s['median_abs_nmbe_pct']:.2f} | "
          f"{s['buildings_meeting_ashrae14']}/{s['buildings']} |"
          for name, s in result["summary"].items()],
        "",
        "### Each building (XGBoost vs persistence)",
        "",
        "| Building | Mean kWh/h | XGB CV(RMSE) % | XGB R² | XGB NMBE % | Persistence CV(RMSE) % | Error reduction |",
        "|---|---|---|---|---|---|---|",
    ]
    for b, v in result["per_building"].items():
        x, p = v["models"]["xgboost"], v["models"]["persistence (naive)"]
        mean_kwh = v["mean_kwh"] * scales.get(b, 1.0)
        lines.append(f"| {b} | {mean_kwh:.1f} | {x['cv_rmse_pct']:.1f} | {x['r2']:.3f} | "
                     f"{x['nmbe_pct']:+.2f} | {p['cv_rmse_pct']:.1f} | "
                     f"{100 * (1 - x['rmse'] / p['rmse']):.0f} % |")
    lines += [
        "",
        "## Top XGBoost features (gain)",
        "",
        "| Feature | Importance |",
        "|---|---|",
        *[f"| {n} | {v:.4f} |" for n, v in md["feature_importance_gain_top20"][:10]
          if not n.startswith("group_")][:8],
        "",
        f"XGBoost best iteration: {md['xgboost_best_iteration']}. Fit seconds: {md['fit_seconds']}.",
        "",
    ]
    return "\n".join(lines)


def scale_per_building(data: pd.DataFrame, spec: FeatureSpec) -> tuple[pd.DataFrame, dict[str, float]]:
    """Divide each building's load by its mean over the *training* period only.

    The split depends only on timestamps, so the training cut-off is known
    before scaling; no validation or test value enters the scale factor.
    CV(RMSE), NMBE and R² per building are unchanged by this scaling.
    """
    cutoff = chronological_split(build_features(data, spec)).validation_start
    scales = data[data["timestamp"] < cutoff].groupby("group")["energy_kwh"].mean().to_dict()
    scaled = data.copy()
    scaled["energy_kwh"] = scaled["energy_kwh"] / scaled["group"].map(scales)
    return scaled, {k: float(v) for k, v in scales.items()}


def run(per_site: int = 4, model_names: list[str] | None = None, data_dir: Path = DATA_DIR,
        random_state: int = 42, scale: bool = False) -> dict[str, Any]:
    data, info, quality = load_bdg2(data_dir, per_site)
    buildings = sorted(data["group"].unique().tolist())
    spec = make_spec(buildings)
    scales: dict[str, float] = {}
    if scale:
        data, scales = scale_per_building(data, spec)
        spec = FeatureSpec(**{**spec.as_dict(), "name": "bdg2_offices_scaled",
                              "target_unit": "multiple of the building's training-mean load"})
    frame = build_features(data, spec)
    fitted: dict[str, Any] = {}
    bundle, metadata = train_and_evaluate(frame, spec, info, random_state=random_state,
                                          artifact_root=ARTIFACT_ROOT, model_names=model_names,
                                          fitted_out=fitted)
    split = chronological_split(frame)

    # Seasonal-naive pooled baseline for the pooled table.
    lag = frame.X[f"target_lag{SEASONAL_LAG}"]
    metadata["metrics"] = {"persistence (naive)": metadata["metrics"].pop("persistence (naive)"),
                           "seasonal naive (1 week)": {
                               "validation": regression_metrics(frame.y[split.validation], lag[split.validation]),
                               "test": regression_metrics(frame.y[split.test], lag[split.test])},
                           **metadata["metrics"]}
    per_building = per_building_metrics(
        frame, split, bundle, {n: m for n, m in fitted.items() if n != "xgboost"})
    result = {
        "metadata": metadata,
        "selection": quality.attrs["summary"],
        "buildings": buildings,
        "per_building_scale": bool(scale),
        "training_mean_kwh": scales,
        "per_building": per_building,
        "summary": summarise(per_building),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-site", type=int, default=4)
    parser.add_argument("--models", default="", help="comma list; xgboost always runs")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--scale", action="store_true",
                        help="divide each building's load by its training-period mean")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        result = run(args.per_site, [m for m in args.models.split(",") if m] or None, args.data,
                     scale=args.scale)
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 1
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = "energy_prediction_bdg2" + ("_scaled" if args.scale else "")
    (RESULTS_DIR / f"{stem}.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / f"{stem}.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
