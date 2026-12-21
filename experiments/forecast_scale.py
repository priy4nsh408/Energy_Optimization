"""Step D: more buildings, more building types and several test periods.

* **Buildings:** every Building Data Genome 2 office that passes the quality
  rule (``real_buildings_forecast``), plus education buildings (up to
  ``--education-per-site`` per site, fewest missing hours first).
* **Rolling-origin evaluation:** four test quarters of 2017. For each quarter
  the eight weeks before it are the validation period (XGBoost early stopping)
  and everything before the validation period is training data, so every
  model only sees the past.
* **Scaling:** each building's load is divided by its mean from 2016-01-01 to
  2016-10-31, a period that lies before every fold's validation period.
* **Models:** naive (value at forecast time), seasonal naive (same hour last
  week), one shared linear regression, linear regression per building, and one
  shared XGBoost with the tuned hyperparameters from step B. History features
  only; no building one-hot (the scaling already removes the size differences).

Usage::

    python -m experiments.forecast_scale [--education-per-site 15]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import BASE_DIR
from experiments.forecast_tuning import DEFAULT_PARAMS, xgb
from experiments.real_buildings_forecast import (DATA_DIR, MAX_CONSTANT_RUN_H, MAX_FILL_GAP_H,
                                                 MAX_MISSING_SHARE, MAX_ZERO_SHARE, building_quality)
from ml.features import FeatureSpec, build_features
from ml.models import make_models

logger = logging.getLogger(__name__)
RESULTS_DIR = BASE_DIR / "docs" / "results"
SCALE_END = pd.Timestamp("2016-11-01")
FOLDS = [("2017 Q1", "2017-01-01", "2017-04-01"), ("2017 Q2", "2017-04-01", "2017-07-01"),
         ("2017 Q3", "2017-07-01", "2017-10-01"), ("2017 Q4", "2017-10-01", "2018-01-01")]
VALIDATION = pd.Timedelta(weeks=8)
ASHRAE_CV, ASHRAE_NMBE = 30.0, 10.0


def select(meta: pd.DataFrame, elec: pd.DataFrame, education_per_site: int) -> pd.DataFrame:
    rows = []
    for _, b in meta[meta["building_id"].isin(elec.columns)].iterrows():
        if b["primaryspaceusage"] not in ("Office", "Education"):
            continue
        q = building_quality(elec[b["building_id"]])
        rows.append({"building_id": b["building_id"], "site_id": b["site_id"],
                     "type": b["primaryspaceusage"], **q})
    q = pd.DataFrame(rows)
    ok = q[(q["missing_share"] <= MAX_MISSING_SHARE) & (q["zero_share"] <= MAX_ZERO_SHARE)
           & (q["longest_constant_run_h"] <= MAX_CONSTANT_RUN_H)].sort_values(["missing_share", "building_id"])
    offices = ok[ok["type"] == "Office"]
    education = ok[ok["type"] == "Education"].groupby("site_id", group_keys=False).head(education_per_site)
    return pd.concat([offices, education]).sort_values("building_id").reset_index(drop=True)


def load(education_per_site: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(DATA_DIR / "metadata.csv")
    elec = pd.read_csv(DATA_DIR / "electricity_cleaned.csv", parse_dates=["timestamp"]).set_index("timestamp")
    chosen = select(meta, elec, education_per_site)
    frames = []
    for b in chosen["building_id"]:
        s = elec[b].astype(float).interpolate(limit=MAX_FILL_GAP_H, limit_area="inside")
        scale = s[s.index < SCALE_END].mean()
        df = (s / scale).rename("load").reset_index()
        df["group"] = b
        frames.append(df.dropna())
    return pd.concat(frames, ignore_index=True), chosen


def frame_for(data: pd.DataFrame, horizon: int):
    lags = sorted(k for k in {1, 2, 3, 24 - horizon, 24, 168 - horizon, 168} if k > 0)
    spec = FeatureSpec(name="scale", target="load", target_unit="x mean", sensor_columns=(),
                       lags=tuple(lags), rolling_windows=(3, 24), horizon=horizon)
    return build_features(data, spec), f"target_lag{168 - horizon}"


def evaluate_fold(frame, seasonal_col: str, test_start: pd.Timestamp, test_end: pd.Timestamp,
                  params: dict[str, float]) -> dict[str, np.ndarray]:
    ts, tt = frame.timestamps, frame.target_times
    val_start = test_start - VALIDATION
    train = ((tt < val_start)).to_numpy()
    val = ((ts >= val_start) & (tt < test_start)).to_numpy()
    test = ((ts >= test_start) & (tt < test_end)).to_numpy()
    X, y = frame.X, frame.y
    preds = {"naive": frame.current[test].to_numpy(),
             "seasonal naive (1 week)": X.loc[test, seasonal_col].to_numpy()}
    started = time.perf_counter()
    preds["linear regression (shared)"] = make_models(42)["linear_regression"].fit(X[train], y[train]).predict(X[test])
    per = np.empty(int(test.sum()))
    groups = frame.groups.to_numpy()
    tg = groups[test]
    for g in np.unique(tg):
        gm = groups == g
        if (train & gm).sum() < 500:
            per[tg == g] = preds["linear regression (shared)"][tg == g]
            continue
        per[tg == g] = make_models(42)["linear_regression"].fit(X[train & gm], y[train & gm]).predict(X[test & gm])
    preds["linear regression (per building)"] = per
    preds["XGBoost (shared, tuned)"] = xgb(params).fit(X[train], y[train], eval_set=[(X[val], y[val])],
                                                       verbose=False).predict(X[test])
    logger.info("fold %s fitted in %.0f s", test_start.date(), time.perf_counter() - started)
    return {"test": test, **{k: np.clip(v, 0, None) for k, v in preds.items()}}


def building_scores(frame, test: np.ndarray, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    actual = frame.y[test].to_numpy()
    groups = frame.groups[test].to_numpy()
    rows = []
    for g in np.unique(groups):
        s = groups == g
        a = actual[s]
        mean = a.mean()
        naive_rmse = np.sqrt(np.mean((preds["naive"][s] - a) ** 2))
        for name, p in preds.items():
            rmse = np.sqrt(np.mean((p[s] - a) ** 2))
            rows.append({"building": g, "model": name, "cv_rmse_pct": 100 * rmse / mean,
                         "nmbe_pct": 100 * (p[s] - a).sum() / (len(a) * mean),
                         "skill_vs_naive": 1 - rmse / naive_rmse if naive_rmse > 0 else np.nan})
    return pd.DataFrame(rows)


def run(education_per_site: int) -> dict[str, Any]:
    data, chosen = load(education_per_site)
    types = chosen.set_index("building_id")["type"]
    tuning = RESULTS_DIR / "forecast_tuning_bdg2.json"
    tuned = json.loads(tuning.read_text())["cases"] if tuning.is_file() else {}
    all_scores = []
    for horizon, label in ((1, "next hour"), (24, "day-ahead (24 h)")):
        frame, seasonal_col = frame_for(data, horizon)
        params = tuned.get(label, {}).get("best_params", DEFAULT_PARAMS)
        for fold, start, end in FOLDS:
            out = evaluate_fold(frame, seasonal_col, pd.Timestamp(start), pd.Timestamp(end), params)
            test = out.pop("test")
            scores = building_scores(frame, test, out)
            scores["fold"], scores["horizon"] = fold, label
            all_scores.append(scores)
            logger.info("%s %s done", label, fold)
    scores = pd.concat(all_scores, ignore_index=True)
    scores["type"] = scores["building"].map(types)
    scores["meets_ashrae14"] = (scores["cv_rmse_pct"] <= ASHRAE_CV) & (scores["nmbe_pct"].abs() <= ASHRAE_NMBE)
    return {"created_at": datetime.now(timezone.utc).isoformat(),
            "buildings": {t: int((chosen["type"] == t).sum()) for t in ("Office", "Education")},
            "sites": int(chosen["site_id"].nunique()),
            "education_per_site": education_per_site,
            "scores": scores.to_dict(orient="records")}


def render(result: dict[str, Any]) -> str:
    s = pd.DataFrame(result["scores"])
    b = result["buildings"]
    lines = [
        "# Step D - more buildings and rolling test periods (Building Data Genome 2)", "",
        f"Generated by `python -m experiments.forecast_scale --education-per-site {result['education_per_site']}` "
        f"on {result['created_at']}. All numbers come from this run.", "",
        f"* {b['Office']} offices (all that pass the quality rule) and {b['Education']} education buildings "
        f"in {result['sites']} sites.",
        "* Four test quarters of 2017; each model is trained only on data before an 8-week validation "
        "period that precedes the quarter.",
        "* Typical error = median CV(RMSE) over buildings; ASHRAE = share of building-quarters with "
        "CV(RMSE) <= 30 % and |NMBE| <= 10 %; beats naive = share of building-quarters with lower RMSE "
        "than the naive forecast.", ""]
    for horizon in s["horizon"].unique():
        h = s[s["horizon"] == horizon]
        lines += [f"## {horizon}", "", "### All building-quarters", "",
                  "| Model | Typical error % | 90th percentile error % | ASHRAE 14 | Beats naive | Median skill |",
                  "|---|---|---|---|---|---|"]
        for model, g in h.groupby("model", sort=False):
            lines.append(f"| {model} | {g['cv_rmse_pct'].median():.1f} | {g['cv_rmse_pct'].quantile(0.9):.1f} | "
                         f"{100 * g['meets_ashrae14'].mean():.0f} % | "
                         f"{'-' if model == 'naive' else f'{100 * (g.skill_vs_naive > 0).mean():.0f} %'} | "
                         f"{g['skill_vs_naive'].median():+.3f} |")
        lines += ["", "### Typical error % by quarter and building type", "",
                  "| Model | " + " | ".join(f"{q} {t}" for q in h["fold"].unique() for t in ("Office", "Education")) + " |",
                  "|---|" + "---|" * (2 * h["fold"].nunique())]
        for model, g in h.groupby("model", sort=False):
            cells = [f"{g[(g['fold'] == q) & (g['type'] == t)]['cv_rmse_pct'].median():.1f}"
                     for q in h["fold"].unique() for t in ("Office", "Education")]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--education-per-site", type=int, default=15)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(args.education_per_site)
    (RESULTS_DIR / "forecast_scale_bdg2.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / "forecast_scale_bdg2.json").write_text(json.dumps(result, indent=1, default=float),
                                                          encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
