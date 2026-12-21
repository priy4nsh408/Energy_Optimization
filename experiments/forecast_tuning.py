"""Step B: hyperparameter tuning and one model per building.

* **Tuning:** random search over XGBoost hyperparameters (fixed seed, N
  candidates). Every candidate is trained on the training split with early
  stopping on the validation split; the candidate with the lowest
  *validation* RMSE is selected and evaluated once on the test split.
* **Global vs local** (BDG2 only): one shared model for all buildings
  (current setup) vs one model per building, for linear regression and
  XGBoost (default and tuned hyperparameters).

Features: history only (the winner of the earlier steps). Horizons: next step
and day-ahead (BDG2), next 10 minutes (UCI house).

Usage::

    python -m experiments.forecast_tuning --dataset kag|bdg2 [--candidates 25]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
from xgboost import XGBRegressor

from config import BASE_DIR
from experiments.forecast_horizons import load, make_frame, make_frame_next_step
from ml.evaluate import regression_metrics
from ml.models import XGB_EARLY_STOPPING_ROUNDS, XGB_MAX_ESTIMATORS, fit_model, make_models
from ml.train import chronological_split

logger = logging.getLogger(__name__)
RESULTS_DIR = BASE_DIR / "docs" / "results"

DEFAULT_PARAMS = {"learning_rate": 0.03, "max_depth": 6, "min_child_weight": 5, "subsample": 0.8,
                  "colsample_bytree": 0.8, "reg_lambda": 1.0}


def sample_params(rng: np.random.Generator) -> dict[str, float]:
    return {
        "learning_rate": float(10 ** rng.uniform(-2, -0.7)),       # 0.01 - 0.2
        "max_depth": int(rng.integers(3, 11)),
        "min_child_weight": float(10 ** rng.uniform(0, 2)),        # 1 - 100
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.4, 1.0)),
        "reg_lambda": float(10 ** rng.uniform(-1, 1.5)),           # 0.1 - 30
    }


def xgb(params: dict[str, float]) -> XGBRegressor:
    return XGBRegressor(n_estimators=XGB_MAX_ESTIMATORS, early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
                        eval_metric="rmse", objective="reg:squarederror", tree_method="hist",
                        n_jobs=-1, random_state=42, **params)


def tune(X, y, split, candidates: int) -> tuple[dict[str, float], list[dict[str, Any]]]:
    rng = np.random.default_rng(2026)
    trials = []
    for i in range(candidates + 1):
        params = DEFAULT_PARAMS if i == 0 else sample_params(rng)
        model = xgb(params).fit(X[split.train], y[split.train],
                                eval_set=[(X[split.validation], y[split.validation])], verbose=False)
        val_rmse = float(np.sqrt(np.mean((model.predict(X[split.validation]) - y[split.validation]) ** 2)))
        trials.append({"params": params, "validation_rmse": val_rmse,
                       "best_iteration": int(model.best_iteration)})
        logger.info("trial %d val rmse %.5f %s", i, val_rmse, params)
    best = min(trials, key=lambda t: t["validation_rmse"])
    return best["params"], trials


def per_group_scores(frame, test, pred) -> dict[str, Any]:
    groups = frame.groups[test].to_numpy()
    actual = frame.y[test].to_numpy()
    naive = frame.current[test].to_numpy()
    cvs, beats = [], 0
    for g in sorted(set(groups)):
        s = groups == g
        rmse = np.sqrt(np.mean((pred[s] - actual[s]) ** 2))
        cvs.append(100 * rmse / actual[s].mean())
        beats += rmse < np.sqrt(np.mean((naive[s] - actual[s]) ** 2))
    m = regression_metrics(actual, pred)
    m.update(median_cv_rmse_pct=float(np.median(cvs)), worst_cv_rmse_pct=float(np.max(cvs)),
             beats_naive=int(beats), groups=len(cvs),
             skill_vs_naive=float(1 - m["rmse"] / np.sqrt(np.mean((naive - actual) ** 2))))
    return m


def evaluate_case(frame, candidates: int, local: bool) -> dict[str, Any]:
    split = chronological_split(frame)
    X, y, test = frame.X, frame.y, split.test
    out: dict[str, Any] = {"naive": per_group_scores(frame, test, frame.current[test].to_numpy())}

    lr = make_models(42)["linear_regression"]
    fit_model("linear_regression", lr, X[split.train], y[split.train], None, None)
    out["global linear regression"] = per_group_scores(frame, test, np.clip(lr.predict(X[test]), 0, None))

    started = time.perf_counter()
    best_params, trials = tune(X, y, split, candidates)
    tuning_s = time.perf_counter() - started
    for label, params in (("global XGBoost (default)", DEFAULT_PARAMS), ("global XGBoost (tuned)", best_params)):
        model = xgb(params).fit(X[split.train], y[split.train],
                                eval_set=[(X[split.validation], y[split.validation])], verbose=False)
        out[label] = per_group_scores(frame, test, np.clip(model.predict(X[test]), 0, None))

    if local:
        group_cols = [c for c in X.columns if c.startswith("group_")]
        Xl = X.drop(columns=group_cols)
        for label, kind, params in (("per-building linear regression", "lr", None),
                                    ("per-building XGBoost (default)", "xgb", DEFAULT_PARAMS),
                                    ("per-building XGBoost (tuned)", "xgb", best_params)):
            pred = np.empty(int(test.sum()))
            test_groups = frame.groups[test].to_numpy()
            for g in sorted(set(test_groups)):
                gm = (frame.groups == g).to_numpy()
                tr, va, te = split.train & gm, split.validation & gm, test & gm
                if kind == "lr":
                    m = make_models(42)["linear_regression"].fit(Xl[tr], y[tr])
                else:
                    m = xgb(params).fit(Xl[tr], y[tr], eval_set=[(Xl[va], y[va])], verbose=False)
                pred[test_groups == g] = np.clip(m.predict(Xl[te]), 0, None)
            out[label] = per_group_scores(frame, test, pred)
            logger.info("%s done", label)
    return {"metrics": out, "best_params": best_params, "trials": trials,
            "tuning_seconds": round(tuning_s, 1)}


def run(dataset: str, candidates: int) -> dict[str, Any]:
    frames, weather, target = load(dataset)
    cases = []
    if dataset == "kag":
        frame, _ = make_frame_next_step(frames["10 min"], target, weather, "none")
        cases.append(("next 10 min", evaluate_case(frame, candidates, local=False)))
    else:
        for horizon in (1, 24):
            frame, _ = make_frame(frames["hourly"], target, weather, 1, horizon, "none")
            label = "next hour" if horizon == 1 else "day-ahead (24 h)"
            cases.append((label, evaluate_case(frame, candidates, local=True)))
    return {"dataset": dataset, "created_at": datetime.now(timezone.utc).isoformat(),
            "candidates": candidates, "cases": dict(cases)}


def render(result: dict[str, Any]) -> str:
    title = {"kag": "UCI Appliances house", "bdg2": "24 real offices (BDG2, per-building scaling)"}[result["dataset"]]
    lines = [f"# Step B - tuning and per-building models: {title}", "",
             f"Generated by `python -m experiments.forecast_tuning --dataset {result['dataset']}` on "
             f"{result['created_at']}. Random search over {result['candidates']} XGBoost candidates plus "
             "the default, chosen on validation RMSE only. All numbers come from this run.", ""]
    for horizon, case in result["cases"].items():
        lines += [f"## {horizon}", "",
                  "| Model | Test MAE | Test RMSE | Test R² | Skill vs naive | Median CV(RMSE) % | Worst CV(RMSE) % | Beats naive |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, m in case["metrics"].items():
            lines.append(f"| {name} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['r2']:.4f} | {m['skill_vs_naive']:+.3f} | "
                         f"{m['median_cv_rmse_pct']:.1f} | {m['worst_cv_rmse_pct']:.1f} | "
                         f"{'-' if name == 'naive' else str(m['beats_naive']) + '/' + str(m['groups'])} |")
        p = case["best_params"]
        default_val = case["trials"][0]["validation_rmse"]
        best_val = min(t["validation_rmse"] for t in case["trials"])
        lines += ["", f"Tuned parameters: " + ", ".join(f"{k}={v:.3g}" for k, v in p.items())
                  + f". Validation RMSE default {default_val:.4f} -> tuned {best_val:.4f} "
                  f"({case['tuning_seconds']} s of search).", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("kag", "bdg2"), required=True)
    parser.add_argument("--candidates", type=int, default=25)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(args.dataset, args.candidates)
    stem = f"forecast_tuning_{args.dataset}"
    (RESULTS_DIR / f"{stem}.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
