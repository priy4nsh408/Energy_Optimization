"""Step-by-step improvement of the real-data forecasts.

Each step changes one thing on top of the best configuration so far:

0. current setup: all features, predict the next value, train once;
1. history-only features (drop the sensor and weather readings);
2. predict the change from the current value instead of the value;
3. walk-forward retraining before every block (month for BDG2, week for UCI);
4. ensemble: average of linear regression, random forest and XGBoost;
5. hybrid: linear regression plus XGBoost trained on its errors;
6. extra features: public holiday of the target day and heating/cooling
   degree-hours (outdoor temperature relative to 18 °C).

**Fair decisions.** Every configuration is scored twice, with the same rule: on
the *validation* period (trained on data before it) and on the *test* period
(trained on data before it, i.e. including the validation period). A step is
kept only if it lowers the best validation RMSE; the test period never
influences a decision and is reported for every step so the effect of each
step can be seen. In both periods the last 15 % of the available history is
held out for XGBoost early stopping.

Usage::

    python -m experiments.forecast_steps --dataset kag|bdg2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import BASE_DIR
from experiments.forecast_improvements import history_masks, test_blocks
from ml.dataset import DatasetError
from ml.evaluate import regression_metrics
from ml.features import FeatureFrame
from ml.models import fit_model, make_models
from ml.train import chronological_split

logger = logging.getLogger(__name__)

RESULTS_DIR = BASE_DIR / "docs" / "results"
BASE_MODELS = ("linear_regression", "random_forest", "xgboost")
DEGREE_BASE_C = 18.0
EXTRA_FEATURES = ("tgt_holiday", "heating_degree_h", "cooling_degree_h")


@dataclass(frozen=True)
class Config:
    features: str = "all"            # all | history
    target: str = "level"            # level | delta
    schedule: str = "static"         # static | walk-forward
    ensemble: bool = False
    hybrid: bool = False
    extras: bool = False

    def label(self) -> str:
        parts = [f"features={self.features}", f"target={self.target}", f"schedule={self.schedule}"]
        parts += [p for p, on in (("ensemble", self.ensemble), ("hybrid", self.hybrid),
                                  ("holidays+degree-hours", self.extras)) if on]
        return ", ".join(parts)


STEPS: list[tuple[str, dict[str, Any]]] = [
    ("0 Current setup", {}),
    ("1 History-only features", {"features": "history"}),
    ("2 Predict the change", {"target": "delta"}),
    ("3 Walk-forward retraining", {"schedule": "walk-forward"}),
    ("4 Ensemble (LR + RF + XGB)", {"ensemble": True}),
    ("5 Hybrid (LR + XGB on its errors)", {"hybrid": True}),
    ("6 Holidays + degree-hours", {"extras": True}),
]


# ---------------------------------------------------------------- data

@dataclass
class Dataset:
    name: str
    frame: FeatureFrame
    sensor_columns: tuple[str, ...]
    outdoor_temperature: str
    countries: dict[str, str]          # group -> holiday country
    block_freq: str


def add_extra_features(frame: FeatureFrame, ds: Dataset) -> pd.DataFrame:
    """Holiday flag of the target day (per group's country) and degree-hours."""
    X = frame.X.copy()
    dates = frame.target_times.dt.normalize()
    years = range(int(dates.dt.year.min()), int(dates.dt.year.max()) + 1)
    import holidays

    calendars = {c: holidays.country_holidays(c, years=years) for c in set(ds.countries.values())}
    country = frame.groups.map(ds.countries)
    X["tgt_holiday"] = [float(d.date() in calendars[c]) for d, c in zip(dates, country)]
    temp = frame.X[ds.outdoor_temperature]
    X["heating_degree_h"] = (DEGREE_BASE_C - temp).clip(lower=0)
    X["cooling_degree_h"] = (temp - DEGREE_BASE_C).clip(lower=0)
    return X


def load_dataset(name: str) -> Dataset:
    if name == "kag":
        from ml.dataset import load_kag
        from ml.features import KAG_SPEC, build_features

        df, _ = load_kag()
        frame = build_features(df, KAG_SPEC)
        return Dataset(name, frame, KAG_SPEC.sensor_columns, "T_out",
                       {g: "BE" for g in frame.groups.unique()}, "week")
    from experiments.real_buildings_forecast import DATA_DIR, load_bdg2, make_spec, scale_per_building
    from ml.features import build_features

    data, _, _ = load_bdg2()
    spec = make_spec(sorted(data["group"].unique().tolist()))
    data, _ = scale_per_building(data, spec)
    meta = pd.read_csv(DATA_DIR / "metadata.csv").set_index("building_id")["timezone"]
    tz_country = {"Europe/London": "GB", "Europe/Dublin": "IE"}
    countries = {b: tz_country.get(meta[b], "US") for b in data["group"].unique()}
    return Dataset(name, build_features(data, spec), spec.sensor_columns, "airTemperature",
                   countries, "month")


# ---------------------------------------------------------------- models

def _design(ds: Dataset, X_full: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    drop = [c for c in ds.sensor_columns if c in X_full.columns] if cfg.features == "history" else []
    if not cfg.extras:
        drop += [c for c in EXTRA_FEATURES if c in X_full.columns]
    return X_full.drop(columns=drop)


def _fit_predict(name: str, X: pd.DataFrame, y: pd.Series, fit: np.ndarray, val: np.ndarray,
                 rows: np.ndarray, random_state: int = 42) -> np.ndarray:
    if name == "hybrid":
        base = make_models(random_state)["linear_regression"]
        base.fit(X[fit], y[fit])
        resid = y - base.predict(X)
        xgb = make_models(random_state)["xgboost"]
        fit_model("xgboost", xgb, X[fit], resid[fit], X[val], resid[val])
        return base.predict(X[rows]) + xgb.predict(X[rows])
    model = make_models(random_state)[name]
    fit_model(name, model, X[fit], y[fit], X[val], y[val])
    return np.asarray(model.predict(X[rows]), dtype=float)


def predict_period(ds: Dataset, X_full: pd.DataFrame, cfg: Config, period: np.ndarray,
                   cache: dict) -> dict[str, np.ndarray]:
    """Predictions of every model of ``cfg`` for the rows of ``period``."""
    frame = ds.frame
    X = _design(ds, X_full, cfg)
    current = frame.current
    y = frame.y - current if cfg.target == "delta" else frame.y
    names = [*BASE_MODELS, *(["hybrid"] if cfg.hybrid else [])]
    if cfg.schedule == "static":
        blocks = [(frame.timestamps[period].min(), period)]
    else:
        blocks = test_blocks(frame, period, ds.block_freq)
    index = np.flatnonzero(period)
    pos = {r: i for i, r in enumerate(index)}
    out: dict[str, np.ndarray] = {}
    for name in names:
        key = (name, cfg.features, cfg.target, cfg.schedule, cfg.extras, int(index[0]))
        if key not in cache:
            pred = np.empty(len(index))
            for start, mask in blocks:
                fit, val = history_masks(frame, start)
                idx = [pos[r] for r in np.flatnonzero(mask)]
                pred[idx] = _fit_predict(name, X, y, fit, val, mask)
            if cfg.target == "delta":
                pred = pred + current[period].to_numpy()
            cache[key] = np.clip(pred, 0.0, None)
            logger.info("fitted %s", key)
        out[name] = cache[key]
    if cfg.ensemble:
        out["ensemble"] = np.mean([out[n] for n in BASE_MODELS], axis=0)
    return out


def score(ds: Dataset, period: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    frame = ds.frame
    actual = frame.y[period].to_numpy()
    groups = frame.groups[period].to_numpy()
    persistence = frame.current[period].to_numpy()
    m = regression_metrics(actual, pred)
    cvs, beats = [], 0
    for g in sorted(set(groups)):
        sel = groups == g
        rmse = float(np.sqrt(np.mean((pred[sel] - actual[sel]) ** 2)))
        cvs.append(100 * rmse / float(actual[sel].mean()))
        beats += rmse < float(np.sqrt(np.mean((persistence[sel] - actual[sel]) ** 2)))
    m.update(median_cv_rmse_pct=float(np.median(cvs)), worst_cv_rmse_pct=float(np.max(cvs)),
             beats_persistence=int(beats), groups=len(cvs))
    return m


def run(name: str) -> dict[str, Any]:
    ds = load_dataset(name)
    frame = ds.frame
    split = chronological_split(frame)
    periods = {"validation": split.validation, "test": split.test}
    X_full = add_extra_features(frame, ds)
    cache: dict = {}

    persistence = {p: score(ds, mask, frame.current[mask].to_numpy()) for p, mask in periods.items()}
    best = Config()
    best_val = None
    steps = []
    for title, change in STEPS:
        cfg = replace(best, **change)
        scores = {p: {m: score(ds, mask, pred)
                      for m, pred in predict_period(ds, X_full, cfg, mask, cache).items()}
                  for p, mask in periods.items()}
        winner = min(scores["validation"], key=lambda m: scores["validation"][m]["rmse"])
        val_rmse = scores["validation"][winner]["rmse"]
        kept = best_val is None or val_rmse < best_val
        if kept:
            best, best_val = cfg, val_rmse
        steps.append({"step": title, "config": cfg.label(), "scores": scores,
                      "best_model_on_validation": winner, "kept": kept})
        logger.info("%s: best on validation %s rmse %.5f, kept=%s", title, winner, val_rmse, kept)
    return {"dataset": name, "created_at": datetime.now(timezone.utc).isoformat(),
            "split": split.describe(frame), "persistence": persistence, "steps": steps,
            "final_config": best.label()}


def render(result: dict[str, Any]) -> str:
    multi = result["persistence"]["test"]["groups"] > 1
    title = {"kag": "UCI Appliances house (KAG)",
             "bdg2": "24 real offices (BDG2, per-building scaling)"}[result["dataset"]]
    sp = result["split"]
    lines = [
        f"# Forecast improvements step by step: {title}",
        "",
        f"Generated by `python -m experiments.forecast_steps --dataset {result['dataset']}` on "
        f"{result['created_at']}. All numbers come from this run.",
        "",
        f"* Validation period {sp['validation']['start']} to {sp['validation']['end']}; test period "
        f"{sp['test']['start']} to {sp['test']['end']}. Both are predicted by models trained only on "
        "data before them.",
        "* A step is **kept** only if it lowers the best validation RMSE; the test period never "
        "influences a decision.",
        "",
        "## Summary (best model of each step, chosen on validation)",
        "",
        "| Step | Kept | Best model | Validation RMSE | Test MAE | Test RMSE | Test R² |"
        + (" Median CV(RMSE) % | Beats persistence |" if multi else ""),
        "|---|---|---|---|---|---|---|" + ("---|---|" if multi else ""),
    ]
    pv, pt = result["persistence"]["validation"], result["persistence"]["test"]
    lines.append(f"| Persistence (reference) | - | - | {pv['rmse']:.4f} | {pt['mae']:.4f} | "
                 f"{pt['rmse']:.4f} | {pt['r2']:.4f} |"
                 + (f" {pt['median_cv_rmse_pct']:.1f} | - |" if multi else ""))
    for s in result["steps"]:
        m = s["best_model_on_validation"]
        v, t = s["scores"]["validation"][m], s["scores"]["test"][m]
        lines.append(f"| {s['step']} | {'yes' if s['kept'] else 'no'} | {m} | {v['rmse']:.4f} | "
                     f"{t['mae']:.4f} | {t['rmse']:.4f} | {t['r2']:.4f} |"
                     + (f" {t['median_cv_rmse_pct']:.1f} | {t['beats_persistence']}/{t['groups']} |"
                        if multi else ""))
    lines += ["", f"Final configuration: {result['final_config']}.", "", "## Every model at every step", "",
              "| Step | Model | Validation RMSE | Test MAE | Test RMSE | Test R² |"
              + (" Median CV(RMSE) % | Worst CV(RMSE) % | Beats persistence |" if multi else ""),
              "|---|---|---|---|---|---|" + ("---|---|---|" if multi else "")]
    for s in result["steps"]:
        for m, t in s["scores"]["test"].items():
            v = s["scores"]["validation"][m]
            lines.append(f"| {s['step']} | {m} | {v['rmse']:.4f} | {t['mae']:.4f} | {t['rmse']:.4f} | "
                         f"{t['r2']:.4f} |"
                         + (f" {t['median_cv_rmse_pct']:.1f} | {t['worst_cv_rmse_pct']:.1f} | "
                            f"{t['beats_persistence']}/{t['groups']} |" if multi else ""))
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("kag", "bdg2"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        result = run(args.dataset)
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 1
    stem = f"forecast_steps_{args.dataset}"
    (RESULTS_DIR / f"{stem}.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
