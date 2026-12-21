"""Step C: stronger baselines and statistical significance.

Adds two neural forecasters to the comparison and tests whether differences
between models are statistically significant:

* **MLP** - a feed-forward neural network on the same features as XGBoost
  (scikit-learn, early stopping on a held-out part of the training data).
* **LSTM** - a recurrent network that reads the raw load sequence (48 steps
  for next-step, 168 h for day-ahead) plus the calendar of the target time and
  the building indicator (PyTorch, early stopping on the validation split).
* **Diebold-Mariano test** (squared-error loss, Newey-West variance with
  ``horizon - 1`` lags, Harvey small-sample correction): is the reference
  model's error significantly different from each other model's? With several
  buildings, the loss difference is averaged over buildings per time step.

All models use the same test rows; XGBoost uses the tuned hyperparameters of
step B when ``docs/results/forecast_tuning_<dataset>.json`` exists.

Usage::

    python -m experiments.forecast_baselines --dataset kag|bdg2
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import BASE_DIR
from experiments.forecast_horizons import load, make_frame, make_frame_next_step
from experiments.forecast_tuning import DEFAULT_PARAMS, xgb
from ml.evaluate import regression_metrics
from ml.models import make_models
from ml.train import chronological_split

logger = logging.getLogger(__name__)
RESULTS_DIR = BASE_DIR / "docs" / "results"
CALENDAR = ("tgt_tod_sin", "tgt_tod_cos", "tgt_dayofweek", "tgt_weekend")


# ------------------------------------------------------------------ statistics

def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int) -> dict[str, float]:
    """DM test of equal accuracy; negative statistic = model A has lower loss."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    mean = d.mean()
    lags = max(horizon - 1, 0)
    centred = d - mean
    gamma = [np.dot(centred[k:], centred[:n - k]) / n for k in range(lags + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))
    dm = mean / math.sqrt(var / n) if var > 0 else 0.0
    correction = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)   # Harvey et al. 1997
    dm *= correction
    p = 2 * (1 - stats.t.cdf(abs(dm), df=n - 1))
    return {"dm_statistic": float(dm), "p_value": float(p), "n": int(n), "mean_loss_difference": float(mean)}


def loss_series(frame, test: np.ndarray, pred: np.ndarray) -> pd.Series:
    """Squared error averaged over groups per time step (time-ordered)."""
    err = (pred - frame.y[test].to_numpy()) ** 2
    return pd.Series(err, index=frame.timestamps[test].to_numpy()).groupby(level=0).mean().sort_index()


# ------------------------------------------------------------------ LSTM

def sequences(data: pd.DataFrame, target: str, frame, rows: np.ndarray, length: int, step: pd.Timedelta) -> np.ndarray:
    """Load windows ending at each row's forecast time (gaps forward-filled)."""
    out = np.empty((int(rows.sum()), length), dtype=np.float32)
    groups = frame.groups[rows].to_numpy()
    times = frame.timestamps[rows].to_numpy()
    series = {g: d.set_index("timestamp")[target].sort_index() for g, d in data.groupby("group")}
    for g in np.unique(groups):
        s = series[g]
        grid = pd.date_range(s.index.min(), s.index.max(), freq=step)
        values = s.reindex(grid).ffill().to_numpy(dtype=np.float32)
        pos = grid.get_indexer(times[groups == g])
        idx = pos[:, None] + np.arange(-length + 1, 1)[None, :]
        out[groups == g] = values[np.clip(idx, 0, None)]
    return out


def fit_lstm(train, val, test, seed: int = 42, epochs: int = 12, max_train: int = 120_000,
             batch: int = 512, hidden: int = 64, max_val: int = 20_000) -> np.ndarray:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    (s_tr, c_tr, y_tr), (s_va, c_va, y_va), (s_te, c_te, _) = train, val, test
    mu, sd = float(y_tr.mean()), float(y_tr.std()) or 1.0
    c_mu, c_sd = c_tr.mean(0), c_tr.std(0) + 1e-6

    def tensors(s, c, y=None):
        out = [torch.tensor((s - mu) / sd, dtype=torch.float32).unsqueeze(-1),
               torch.tensor((c - c_mu) / c_sd, dtype=torch.float32)]
        if y is not None:
            out.append(torch.tensor((y - mu) / sd, dtype=torch.float32))
        return out

    class Net(nn.Module):
        def __init__(self, n_static: int):
            super().__init__()
            self.lstm = nn.LSTM(1, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden + n_static, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, s, c):
            _, (h, _) = self.lstm(s)
            return self.head(torch.cat([h[-1], c], dim=1)).squeeze(-1)

    net = Net(c_tr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    # early stopping on a fixed random subset of the validation windows (run time)
    vsel = rng.permutation(len(y_va))[:max_val]
    s_va, c_va, y_va = s_va[vsel], c_va[vsel], y_va[vsel]

    def predict(s, c):
        net.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(s), 4096):
                ts, tc = tensors(s[i:i + 4096], c[i:i + 4096])
                outs.append(net(ts, tc).numpy())
        return np.concatenate(outs) * sd + mu

    best, best_state, patience = float("inf"), None, 0
    for epoch in range(epochs):
        net.train()
        idx = rng.permutation(len(y_tr))[:max_train]
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            ts, tc, ty = tensors(s_tr[b], c_tr[b], y_tr[b])
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(ts, tc), ty)
            loss.backward()
            opt.step()
        val_rmse = float(np.sqrt(np.mean((predict(s_va, c_va) - y_va) ** 2)))
        logger.info("LSTM epoch %d validation rmse %.5f", epoch, val_rmse)
        if val_rmse < best - 1e-6:
            best, patience = val_rmse, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            patience += 1
            if patience >= 3:
                break
    net.load_state_dict(best_state)
    return predict(s_te, c_te)


# ------------------------------------------------------------------ experiment

def tuned_params(dataset: str, horizon_label: str) -> dict[str, float]:
    path = RESULTS_DIR / f"forecast_tuning_{dataset}.json"
    if path.is_file():
        cases = json.loads(path.read_text())["cases"]
        if horizon_label in cases:
            return cases[horizon_label]["best_params"]
    return DEFAULT_PARAMS


def evaluate_case(dataset, data, target, frame, h_steps: int, seq_len: int, step: pd.Timedelta,
                  horizon_label: str, lstm_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    split = chronological_split(frame)
    X, y = frame.X, frame.y
    tr, va, te = split.train, split.validation, split.test
    preds: dict[str, np.ndarray] = {"naive": frame.current[te].to_numpy()}
    timings: dict[str, float] = {}

    def timed(name, fn):
        started = time.perf_counter()
        preds[name] = np.clip(fn(), 0, None)
        timings[name] = round(time.perf_counter() - started, 1)
        logger.info("%s %s done in %.1f s", horizon_label, name, timings[name])

    lr = make_models(42)["linear_regression"]
    timed("linear regression", lambda: lr.fit(X[tr], y[tr]).predict(X[te]))
    if frame.groups.nunique() > 1:          # the step-B winner for next-hour: one LR per building
        def per_building_lr():
            group_cols = [c for c in X.columns if c.startswith("group_")]
            Xl = X.drop(columns=group_cols)
            pred = np.empty(int(te.sum()))
            test_groups = frame.groups[te].to_numpy()
            for g in sorted(set(test_groups)):
                gm = (frame.groups == g).to_numpy()
                m = make_models(42)["linear_regression"].fit(Xl[tr & gm], y[tr & gm])
                pred[test_groups == g] = m.predict(Xl[te & gm])
            return pred
        timed("per-building linear regression", per_building_lr)
    params = tuned_params(dataset, horizon_label)
    timed("XGBoost (tuned)", lambda: xgb(params).fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
                                                      verbose=False).predict(X[te]))
    mlp = Pipeline([("scale", StandardScaler()),
                    ("model", MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True,
                                           validation_fraction=0.15, max_iter=200, random_state=42))])
    timed("MLP neural network", lambda: mlp.fit(X[tr], y[tr]).predict(X[te]))

    static_cols = [c for c in X.columns if c in CALENDAR or c.startswith("group_")]

    def lstm():
        parts = []
        for mask in (tr, va, te):
            parts.append((sequences(data, target, frame, mask, seq_len, step),
                          X.loc[mask, static_cols].to_numpy(np.float32), y[mask].to_numpy(np.float32)))
        return fit_lstm(*parts, **(lstm_kwargs or {}))
    timed("LSTM", lstm)

    metrics = {}
    actual = y[te].to_numpy()
    naive_rmse = float(np.sqrt(np.mean((preds["naive"] - actual) ** 2)))
    for name, p in preds.items():
        m = regression_metrics(actual, p)
        m["skill_vs_naive"] = 1 - m["rmse"] / naive_rmse
        metrics[name] = m
    reference = min((n for n in preds if n != "naive"), key=lambda n: metrics[n]["rmse"])
    losses = {n: loss_series(frame, te, p) for n, p in preds.items()}
    tests = {n: diebold_mariano(losses[reference].to_numpy(), losses[n].to_numpy(), h_steps)
             for n in preds if n != reference}
    return {"metrics": metrics, "reference": reference, "dm_tests": tests, "fit_seconds": timings,
            "xgboost_params": params}


def run(dataset: str) -> dict[str, Any]:
    frames, weather, target = load(dataset)
    cases = {}
    if dataset == "kag":
        frame, _ = make_frame_next_step(frames["10 min"], target, weather, "none")
        cases["next 10 min"] = evaluate_case(dataset, frames["10 min"], target, frame, 1, 48,
                                             pd.Timedelta(minutes=10), "next 10 min")
    else:
        for horizon, label, seq in ((1, "next hour", 48), (24, "day-ahead (24 h)", 168)):
            frame, _ = make_frame(frames["hourly"], target, weather, 1, horizon, "none")
            # shortened LSTM training for the large office data set (run time): a random sample
            # of training windows per epoch; stated in the report
            cases[label] = evaluate_case(dataset, frames["hourly"], target, frame, horizon, seq,
                                         pd.Timedelta(hours=1), label,
                                         {"max_train": 30_000, "epochs": 8})
    return {"dataset": dataset, "created_at": datetime.now(timezone.utc).isoformat(), "cases": cases}


def render(result: dict[str, Any]) -> str:
    title = {"kag": "UCI Appliances house", "bdg2": "24 real offices (BDG2, per-building scaling)"}[result["dataset"]]
    lines = [f"# Step C - neural baselines and significance tests: {title}", "",
             f"Generated by `python -m experiments.forecast_baselines --dataset {result['dataset']}` on "
             f"{result['created_at']}. All numbers come from this run.", "",
             "Diebold-Mariano: compares each model with the most accurate one (squared error). "
             "p < 0.05 means the difference is statistically significant.",
             *(["LSTM on the offices: 30 000 randomly sampled training windows per epoch, at most 8 "
                "epochs, early stopping on 20 000 validation windows (shortened for run time)."]
               if result["dataset"] == "bdg2" else []), ""]
    for horizon, case in result["cases"].items():
        ref = case["reference"]
        lines += [f"## {horizon}", "",
                  "| Model | Test MAE | Test RMSE | Test R² | Skill vs naive | DM statistic vs best | p-value | Fit (s) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, m in sorted(case["metrics"].items(), key=lambda kv: kv[1]["rmse"]):
            t = case["dm_tests"].get(name)
            dm = "(best)" if name == ref else f"{t['dm_statistic']:+.2f}"
            p = "-" if name == ref else (f"{t['p_value']:.3g}" if t["p_value"] >= 1e-4 else "< 0.0001")
            lines.append(f"| {name} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['r2']:.4f} | "
                         f"{m['skill_vs_naive']:+.3f} | {dm} | {p} | {case['fit_seconds'].get(name, '-')} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("kag", "bdg2"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(args.dataset)
    stem = f"forecast_baselines_{args.dataset}"
    (RESULTS_DIR / f"{stem}.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
