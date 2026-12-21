"""Two improvements to the real-data forecasts, tested against the current setup.

Findings that motivate them (``docs/results/kag_drift_analysis.md``,
``docs/results/energy_prediction_bdg2_scaled.md``):

* UCI house: the test period (May) is warmer than anything in training
  (Jan-Apr); tree models cannot predict outside the range they were trained on.
* BDG2 offices: one model trained once falls behind persistence on buildings
  whose level changes after training (e.g. a 29 % drop).

Variants, each for linear regression, random forest and XGBoost:

* **target** ``level`` (current setup: predict the next value) or ``delta``
  (predict next value minus current value, then add the current value back).
  A delta model only has to learn the *change*, which stays in the training
  range even when the level does not.
* **features** ``all`` (current setup) or ``history`` (drop the sensor and
  weather readings, keep load history, calendar and building indicators):
  removes the inputs whose range drifts between seasons.
* **schedule** ``static`` (current setup: train once on the training split) or
  ``walk-forward`` (the test period is cut into blocks - calendar months for
  BDG2, weeks for UCI - and before each block the model is retrained on all
  data whose target lies before the block). In both schedules the last 15 % of
  the available history is held out for XGBoost early stopping and the rest is
  used for fitting, so the only difference is how recent the data are.

The test rows and metrics are identical for every variant; no test value is
used for any fitting decision.

Usage::

    python -m experiments.forecast_improvements --dataset bdg2|kag [--models ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import BASE_DIR
from ml.dataset import DatasetError, load_kag
from ml.evaluate import regression_metrics
from ml.features import KAG_SPEC, FeatureFrame, build_features
from ml.models import fit_model, make_models
from ml.train import chronological_split

logger = logging.getLogger(__name__)

RESULTS_DIR = BASE_DIR / "docs" / "results"
VALIDATION_SHARE = 0.15
ALL_MODELS = ("linear_regression", "random_forest", "xgboost")
TARGETS = ("level", "delta")
SCHEDULES = ("static", "walk-forward")
FEATURE_SETS = ("all", "history")


def history_masks(frame: FeatureFrame, cutoff: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Fit / validation masks from all rows whose target lies before ``cutoff``."""
    available = (frame.target_times < cutoff).to_numpy()
    times = np.sort(frame.timestamps[available].unique())
    val_start = pd.Timestamp(times[int(len(times) * (1 - VALIDATION_SHARE))])
    fit = available & (frame.target_times < val_start).to_numpy()
    val = available & (frame.timestamps >= val_start).to_numpy()
    return fit, val


def test_blocks(frame: FeatureFrame, test: np.ndarray, freq: str) -> list[tuple[pd.Timestamp, np.ndarray]]:
    """Cut the test rows into consecutive blocks; returns (block start, mask)."""
    ts = frame.timestamps
    start = ts[test].min()
    if freq == "month":
        keys = ts.dt.to_period("M").astype(str)
    else:
        keys = ((ts - start) // pd.Timedelta(days=7)).astype(int).astype(str)
    blocks = []
    for key in pd.unique(keys[test]):
        mask = test & (keys == key).to_numpy()
        blocks.append((ts[mask].min(), mask))
    return blocks


def fit_predict(name: str, frame: FeatureFrame, fit: np.ndarray, val: np.ndarray, rows: np.ndarray,
                target: str, random_state: int, drop: tuple[str, ...] = ()) -> np.ndarray:
    X, y, current = frame.X.drop(columns=list(drop)), frame.y, frame.current
    offset = current if target == "delta" else 0.0
    y_fit = y - offset
    model = make_models(random_state)[name]
    fit_model(name, model, X[fit], y_fit[fit], X[val], y_fit[val])
    raw = np.asarray(model.predict(X[rows]), dtype=float)
    if target == "delta":
        raw = raw + current[rows].to_numpy()
    return np.clip(raw, 0.0, None)


def per_group(frame: FeatureFrame, test: np.ndarray, pred: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    y_test, g_test = frame.y[test].to_numpy(), frame.groups[test].to_numpy()
    for g in sorted(set(g_test)):
        m = g_test == g
        actual, p = y_test[m], pred[m]
        mean = float(actual.mean())
        metrics = regression_metrics(actual, p)
        metrics["cv_rmse_pct"] = 100 * metrics["rmse"] / mean
        metrics["nmbe_pct"] = 100 * float((p - actual).sum()) / (len(actual) * mean)
        out[str(g)] = metrics
    return out


def evaluate(frame: FeatureFrame, *, block_freq: str, models: list[str], sensor_columns: tuple[str, ...],
             random_state: int = 42) -> dict[str, Any]:
    split = chronological_split(frame)
    test = split.test
    y_test = frame.y[test].to_numpy()
    persistence = frame.current[test].to_numpy()
    blocks = test_blocks(frame, test, block_freq)
    test_index = np.flatnonzero(test)
    position = {row: i for i, row in enumerate(test_index)}

    results: dict[str, Any] = {"persistence": {
        "test": regression_metrics(y_test, persistence),
        "validation": regression_metrics(frame.y[split.validation], frame.current[split.validation]),
        "by_group": per_group(frame, test, persistence)}}
    for name in models:
      for features in FEATURE_SETS:
        drop = tuple(c for c in sensor_columns if c in frame.X.columns) if features == "history" else ()
        for target in TARGETS:
            for schedule in SCHEDULES:
                started = time.perf_counter()
                pred = np.empty(len(test_index))
                validation_metrics = None
                if schedule == "static":
                    rows = test | split.validation
                    both = fit_predict(name, frame, split.train, split.validation, rows, target,
                                       random_state, drop)
                    in_test = test[rows]
                    pred[:] = both[in_test]
                    # Validation score: lets a variant be chosen without looking at the test split.
                    validation_metrics = regression_metrics(frame.y[split.validation], both[~in_test])
                else:
                    for block_start, mask in blocks:
                        fit, val = history_masks(frame, block_start)
                        idx = [position[r] for r in np.flatnonzero(mask)]
                        pred[idx] = fit_predict(name, frame, fit, val, mask, target, random_state, drop)
                key = f"{name} | {features} | {target} | {schedule}"
                results[key] = {"test": regression_metrics(y_test, pred),
                                "validation": validation_metrics,
                                "by_group": per_group(frame, test, pred),
                                "fit_seconds": round(time.perf_counter() - started, 1)}
                logger.info("%s: test %s", key, results[key]["test"])
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": split.describe(frame),
        "blocks": [str(b) for b, _ in blocks],
        "results": results,
    }


def group_summary(by_group: dict[str, dict[str, float]], persistence: dict[str, dict[str, float]]) -> dict[str, Any]:
    cv = np.array([v["cv_rmse_pct"] for v in by_group.values()])
    nmbe = np.array([v["nmbe_pct"] for v in by_group.values()])
    beats = sum(by_group[g]["rmse"] < persistence[g]["rmse"] for g in by_group)
    return {"median_cv_rmse_pct": float(np.median(cv)), "worst_cv_rmse_pct": float(cv.max()),
            "median_r2": float(np.median([v["r2"] for v in by_group.values()])),
            "beats_persistence": int(beats),
            "meets_ashrae14": int(((cv <= 30) & (np.abs(nmbe) <= 10)).sum()), "groups": len(cv)}


def render(dataset: str, result: dict[str, Any], unit: str) -> str:
    res = result["results"]
    multi = len(res["persistence"]["by_group"]) > 1
    title = {"bdg2": "24 real offices (Building Data Genome 2, per-building scaling)",
             "kag": "UCI Appliances house (KAG)"}[dataset]
    sp = result["split"]
    lines = [
        f"# Forecast improvements: {title}",
        "",
        f"Generated by `python -m experiments.forecast_improvements --dataset {dataset}` on "
        f"{result['created_at']}. All numbers come from this run.",
        "",
        f"* Test period: {sp['test']['start']} to {sp['test']['end']} ({sp['test']['rows']} rows), "
        "identical for every variant.",
        f"* Walk-forward blocks start at: {', '.join(result['blocks'])}.",
        "* Features `all` = current setup; `history` = without sensor/weather readings "
        "(load history, calendar, building indicators only).",
        "* Validation R² is shown for the static variants only: it is the score available *before* "
        "the test period, so a variant can be chosen on it.",
        "* `level` = predict the next value (current setup); `delta` = predict the change from the "
        "current value. `static` = trained once (current setup); `walk-forward` = retrained before "
        "each block on all earlier data.",
        "",
        f"| Model | Features | Target | Schedule | Validation R² | MAE ({unit}) | RMSE ({unit}) | R² |"
        + (" Median CV(RMSE) % | Worst CV(RMSE) % | Beats persistence | Meets ASHRAE 14 |" if multi else ""),
        "|---|---|---|---|---|---|---|---|" + ("---|---|---|---|" if multi else ""),
    ]
    pers = res["persistence"]["by_group"]
    for key, v in res.items():
        parts = key.split(" | ") if " | " in key else [key, "-", "-", "-"]
        t = v["test"]
        val = f"{v['validation']['r2']:.4f}" if v.get("validation") else "-"
        row = f"| {parts[0]} | {parts[1]} | {parts[2]} | {parts[3]} | {val} | {t['mae']:.3f} | {t['rmse']:.3f} | {t['r2']:.4f} |"
        if multi:
            s = group_summary(v["by_group"], pers)
            row += (f" {s['median_cv_rmse_pct']:.1f} | {s['worst_cv_rmse_pct']:.1f} | "
                    f"{'-' if key == 'persistence' else str(s['beats_persistence']) + '/' + str(s['groups'])} | "
                    f"{s['meets_ashrae14']}/{s['groups']} |")
        lines.append(row)
    lines.append("")
    return "\n".join(lines)


def load_frame(dataset: str) -> tuple[FeatureFrame, str, str, tuple[str, ...]]:
    if dataset == "kag":
        df, _ = load_kag()
        return build_features(df, KAG_SPEC), "week", "Wh", KAG_SPEC.sensor_columns
    from experiments.real_buildings_forecast import load_bdg2, make_spec, scale_per_building
    data, _, _ = load_bdg2()
    spec = make_spec(sorted(data["group"].unique().tolist()))
    data, _ = scale_per_building(data, spec)
    return build_features(data, spec), "month", "× mean", spec.sensor_columns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("bdg2", "kag"), required=True)
    parser.add_argument("--models", default=",".join(ALL_MODELS))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        frame, freq, unit, sensors = load_frame(args.dataset)
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 1
    result = evaluate(frame, block_freq=freq, models=[m for m in args.models.split(",") if m],
                      sensor_columns=sensors)
    stem = f"forecast_improvements_{args.dataset}"
    text = render(args.dataset, result, unit)
    (RESULTS_DIR / f"{stem}.md").write_text(text, encoding="utf-8")
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
