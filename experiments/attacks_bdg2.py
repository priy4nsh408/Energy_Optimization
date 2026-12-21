"""Cyber-attacks injected into REAL building meters (Building Data Genome 2).

The live system's attack tests run on the simulator. This experiment checks
whether the same detection methods work on real electricity meters: labelled
false-data attacks are injected into the 2017 readings of the step D
buildings (offices + education), and every detector is calibrated only on
clean 2016 data.

Attacks (one of each per building and seed, each in a different month of 2017):

=====================  ============================================  ========
attack                 manipulation                                  duration
=====================  ============================================  ========
scaling +10 %          readings x 1.10 (stealthy over-reporting)     24 h
scaling +25 %          readings x 1.25                               24 h
scaling +50 %          readings x 1.50                               24 h
pulse x3               readings x 3 (abnormal power)                 1 h
replay                 readings copied from the same hours 1 week    24 h
                       earlier (exact values)
ramp to +30 %          bias growing linearly from 0 to +30 %         7 days
frozen meter           the last value repeated                       12 h
=====================  ============================================  ========

Detectors (calibrated per building on 2016; 2016-11/12 is the clean
calibration period for thresholds):

* **rules** - the live system's single-meter rules: value above 1.5 x the
  training maximum, change per hour above 1.5 x the largest training change,
  a run of identical values longer than any in training (frozen meter), and
  an exact repeat of three consecutive non-constant values from the previous
  30 days (replay; disabled for buildings where it fires on clean data).
* **isolation forest** - per building, on scaled load, its hourly change and
  time of day/week; threshold = 99.9th percentile of the calibration scores
  (the live system's method).
* **forecast residual** (new) - the step E adaptive forecaster predicts each
  hour from the (possibly manipulated) history; the residual is standardised
  per building and monitored with a point test (|z| above 1.2 x the
  calibration maximum) and a two-sided CUSUM (k = 1, threshold 1.2 x the
  calibration maximum).

Metrics per attack type and detector: detection rate (alarm during the
attack), median hours to detection and false alarms (alarm episodes on clean
hours, at least 48 h after any attack) per building-week. Five random attack
schedules (seeds) give a mean and a 95 % confidence interval.

    python -m experiments.attacks_bdg2 [--seeds 5] [--education-per-site 15]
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
from scipy import stats
from sklearn.ensemble import IsolationForest

from config import BASE_DIR
from experiments.forecast_retraining import load_raw
from experiments.forecast_scale import frame_for
from ml.adaptive import AdaptiveForecaster

logger = logging.getLogger(__name__)
RESULTS_DIR = BASE_DIR / "docs" / "results"
START, CALIB, TEST, END = (pd.Timestamp(s) for s in ("2016-01-01", "2016-11-01", "2017-01-01", "2018-01-01"))
ATTACKS = {   # name: (duration h, kind, parameter)
    "scaling +10 %": (24, "scale", 0.10),
    "scaling +25 %": (24, "scale", 0.25),
    "scaling +50 %": (24, "scale", 0.50),
    "pulse x3": (1, "scale", 2.0),
    "replay": (24, "replay", 168),
    "ramp to +30 %": (168, "ramp", 0.30),
    "frozen meter": (12, "frozen", 0),
}
DETECTORS = ("rules", "isolation forest", "forecast residual", "all combined")
SAFETY = 1.5
CUSUM_K = 1.0
CALIBRATION_MARGIN = 1.2
REPLAY_LOOKBACK_H = 720
SETTLE_H = 48


# --------------------------------------------------------------------------- data + attacks
def wide(data: pd.DataFrame) -> pd.DataFrame:
    hours = pd.date_range(START, END, freq="h", inclusive="left")
    return data.pivot(index="timestamp", columns="group", values="load").reindex(hours)


def schedule(columns: list[str], seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out = []
    for b in columns:
        months = rng.choice(12, size=len(ATTACKS), replace=False) + 1
        for (name, (duration, _, _)), month in zip(ATTACKS.items(), months):
            first = pd.Timestamp(2017, int(month), 1)
            start = first + pd.Timedelta(days=int(rng.integers(0, 20)), hours=int(rng.integers(0, 24)))
            out.append({"building": b, "attack": name, "start": start,
                        "end": start + pd.Timedelta(hours=duration)})
    return out


def inject(Y: pd.DataFrame, attacks: list[dict[str, Any]]) -> pd.DataFrame:
    A = Y.copy()
    index = {t: i for i, t in enumerate(Y.index)}
    for a in attacks:
        col = Y.columns.get_loc(a["building"])
        i0, i1 = index[a["start"]], index[a["end"]]
        _, kind, p = ATTACKS[a["attack"]]
        x = A.iloc[i0:i1, col].to_numpy(dtype=float)
        if kind == "scale":
            x = x * (1 + p)
        elif kind == "ramp":
            x = x * (1 + p * np.arange(1, i1 - i0 + 1) / (i1 - i0))
        elif kind == "replay":
            x = Y.iloc[i0 - p:i1 - p, col].to_numpy(dtype=float)
        elif kind == "frozen":
            last = A.iloc[i0 - 1, col]
            x = np.full(i1 - i0, last)
        A.iloc[i0:i1, col] = x
    return A


# --------------------------------------------------------------------------- detectors
def run_lengths(x: np.ndarray) -> np.ndarray:
    """Length of the run of identical values ending at each position."""
    out = np.ones(len(x))
    for i in range(1, len(x)):
        if x[i] == x[i - 1] and not np.isnan(x[i]):
            out[i] = out[i - 1] + 1
    return out


def replay_hits(x: np.ndarray) -> np.ndarray:
    hits = np.zeros(len(x), dtype=bool)
    seen: dict[tuple[float, float, float], int] = {}
    for i in range(2, len(x)):
        triple = (x[i - 2], x[i - 1], x[i])
        if np.isnan(triple).any() or triple[0] == triple[1] == triple[2]:
            continue
        j = seen.get(triple)
        if j is not None and i - j <= REPLAY_LOOKBACK_H:
            hits[i] = True
        seen[triple] = i
    return hits


class Rules:
    def fit(self, Y: pd.DataFrame) -> "Rules":
        train = Y[Y.index < CALIB]
        clean = Y[Y.index < TEST]
        self.high = SAFETY * train.max()
        self.rate = SAFETY * train.diff().abs().max()
        self.max_run = {b: int(np.nanmax(run_lengths(train[b].to_numpy()))) for b in Y.columns}
        self.replay_ok = {b: not replay_hits(clean[b].to_numpy()).any() for b in Y.columns}
        return self

    def alarms(self, A: pd.DataFrame) -> np.ndarray:
        out = np.zeros(A.shape, dtype=bool)
        diff = A.diff().abs()
        for j, b in enumerate(A.columns):
            x = A[b].to_numpy(dtype=float)
            hit = (x > self.high[b]) | (x < 0) | (diff[b].to_numpy() > self.rate[b])
            hit |= run_lengths(x) > max(self.max_run[b], 2)
            if self.replay_ok[b]:
                hit |= replay_hits(x)
            out[:, j] = hit
        return out


def if_features(x: np.ndarray, index: pd.DatetimeIndex, scale: float) -> np.ndarray:
    hour = index.hour.to_numpy()
    return np.column_stack([x / scale, np.r_[np.nan, np.diff(x)] / scale, np.sin(2 * np.pi * hour / 24),
                            np.cos(2 * np.pi * hour / 24), (index.day_of_week >= 5).astype(float)])


class Forest:
    def fit(self, Y: pd.DataFrame) -> "Forest":
        self.models = {}
        for b in Y.columns:
            x = Y[b].to_numpy(dtype=float)
            scale = np.nanmean(x[Y.index < CALIB])
            F = if_features(x, Y.index, scale)
            ok = ~np.isnan(F).any(axis=1)
            tr, ca = ok & (Y.index < CALIB), ok & (Y.index >= CALIB) & (Y.index < TEST)
            forest = IsolationForest(n_estimators=200, max_samples=512, random_state=0).fit(F[tr])
            threshold = np.quantile(-forest.score_samples(F[ca]), 0.999)
            self.models[b] = (forest, threshold, scale)
        return self

    def alarms(self, A: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        out = np.zeros(A.shape, dtype=bool)
        for j, b in enumerate(A.columns):
            forest, threshold, scale = self.models[b]
            F = if_features(A[b].to_numpy(dtype=float), A.index, scale)
            use = rows & ~np.isnan(F).any(axis=1)
            out[use, j] = -forest.score_samples(F[use]) > threshold
        return out


def cusum(z: np.ndarray, k: float) -> np.ndarray:
    s = np.zeros(len(z))
    hi = lo = 0.0
    for i, v in enumerate(z):
        if np.isnan(v):
            s[i] = max(hi, lo)
            continue
        hi, lo = max(0.0, hi + v - k), max(0.0, lo - v - k)
        s[i] = max(hi, lo)
    return s


def cusum_alarms(z: np.ndarray, k: float, h: float) -> np.ndarray:
    """CUSUM that restarts after every alarm."""
    out = np.zeros(len(z), dtype=bool)
    hi = lo = 0.0
    for i, v in enumerate(z):
        if np.isnan(v):
            continue
        hi, lo = max(0.0, hi + v - k), max(0.0, lo - v - k)
        if max(hi, lo) > h:
            out[i] = True
            hi = lo = 0.0
    return out


class Residual:
    def __init__(self, params: dict[str, Any] | None) -> None:
        self.params = params

    def predictions(self, A: pd.DataFrame) -> pd.DataFrame:
        long = A.stack(future_stack=True).rename("load").reset_index()
        long.columns = ["timestamp", "group", "load"]
        frame, _ = frame_for(long.dropna(), 1)
        return frame

    def fit(self, Y: pd.DataFrame) -> "Residual":
        frame = self.predictions(Y)
        ts, tt, g = frame.timestamps, frame.target_times, frame.groups.to_numpy()
        train = (tt < CALIB).to_numpy()
        val = ((ts >= CALIB) & (tt < TEST)).to_numpy()
        started = time.perf_counter()
        self.model = AdaptiveForecaster(self.params).fit(frame.X[train], frame.y[train], frame.X[val],
                                                         frame.y[val], groups=g[train], groups_val=g[val])
        logger.info("forecaster fitted in %.0f s", time.perf_counter() - started)
        z = self.z(Y, frame)
        calib = (Y.index >= CALIB) & (Y.index < TEST)
        self.point = CALIBRATION_MARGIN * np.nanmax(np.abs(z[calib]), axis=0)
        self.h = CALIBRATION_MARGIN * np.array([np.nanmax(cusum(z[calib, j], CUSUM_K))
                                                for j in range(z.shape[1])])
        return self

    def z(self, A: pd.DataFrame, frame=None) -> np.ndarray:
        frame = self.predictions(A) if frame is None else frame
        g = frame.groups.to_numpy()
        pred = np.clip(self.model.predict(frame.X, g), 0, None)
        P = pd.DataFrame({"timestamp": frame.target_times, "group": g, "pred": pred}) \
            .pivot(index="timestamp", columns="group", values="pred").reindex(index=A.index, columns=A.columns)
        scale = np.array([self.model.scales_[b] for b in A.columns])
        R = (A.to_numpy(dtype=float) - P.to_numpy()) / scale
        if not hasattr(self, "sigma"):
            calib = (A.index >= CALIB) & (A.index < TEST)
            self.sigma = np.nanstd(R[calib], axis=0)
        return R / self.sigma

    def alarms(self, A: pd.DataFrame) -> np.ndarray:
        z = self.z(A)
        out = np.abs(np.nan_to_num(z)) > self.point
        for j in range(z.shape[1]):
            out[:, j] |= cusum_alarms(z[:, j], CUSUM_K, self.h[j])
        return out


# --------------------------------------------------------------------------- evaluation
def evaluate(A: pd.DataFrame, alarms: dict[str, np.ndarray], attacks: list[dict[str, Any]]) -> dict[str, Any]:
    index = {t: i for i, t in enumerate(A.index)}
    test = A.index >= TEST
    attacked = np.zeros(A.shape, dtype=bool)        # attack + settle period: not counted as false alarms
    rows = []
    for a in attacks:
        j = A.columns.get_loc(a["building"])
        i0, i1 = index[a["start"]], index[a["end"]]
        attacked[i0:min(i1 + SETTLE_H, len(A)), j] = True
        for d, M in alarms.items():
            hit = np.flatnonzero(M[i0:i1, j])
            rows.append({"attack": a["attack"], "detector": d, "detected": len(hit) > 0,
                         "hours_to_detect": float(hit[0] + 1) if len(hit) else np.nan})
    clean = test[:, None] & ~attacked & ~np.isnan(A.to_numpy(dtype=float))
    weeks = clean.sum() / 168
    fa = {}
    for d, M in alarms.items():
        m = M & clean
        episodes = (m & ~np.vstack([np.zeros((1, m.shape[1]), dtype=bool), m[:-1]])).sum()
        fa[d] = float(episodes / weeks)
    return {"instances": rows, "false_alarms_per_building_week": fa}


def ci95(values: list[float]) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def run(seeds: int, education_per_site: int, max_buildings: int | None) -> dict[str, Any]:
    data, chosen = load_raw(education_per_site, max_buildings)
    Y = wide(data)
    tuning = RESULTS_DIR / "forecast_tuning_bdg2.json"
    params = json.loads(tuning.read_text())["cases"]["next hour"]["best_params"] if tuning.is_file() else None
    rules, forest, residual = Rules().fit(Y), Forest().fit(Y), Residual(params).fit(Y)
    logger.info("detectors calibrated; replay rule active for %d of %d buildings",
                sum(rules.replay_ok.values()), len(Y.columns))
    test_rows = np.asarray(Y.index >= TEST)
    per_seed = []
    for seed in range(seeds):
        attacks = schedule(list(Y.columns), seed)
        A = inject(Y, attacks)
        alarms = {"rules": rules.alarms(A), "isolation forest": forest.alarms(A, test_rows),
                  "forecast residual": residual.alarms(A)}
        alarms = {k: v & test_rows[:, None] for k, v in alarms.items()}
        alarms["all combined"] = alarms["rules"] | alarms["isolation forest"] | alarms["forecast residual"]
        per_seed.append(evaluate(A, alarms, attacks))
        logger.info("seed %d done", seed)

    summary: dict[str, Any] = {}
    for d in DETECTORS:
        summary[d] = {"false_alarms_per_building_week": ci95([s["false_alarms_per_building_week"][d]
                                                               for s in per_seed])}
        for name in [*ATTACKS, "all attacks"]:
            rates, ttd = [], []
            for s in per_seed:
                inst = pd.DataFrame(s["instances"])
                inst = inst[inst["detector"] == d]
                if name != "all attacks":
                    inst = inst[inst["attack"] == name]
                rates.append(100 * inst["detected"].mean())
                ttd += inst["hours_to_detect"].dropna().tolist()
            summary[d][name] = {"detection_pct": ci95(rates),
                                "median_hours_to_detect": float(np.median(ttd)) if ttd else None}
    return {"created_at": datetime.now(timezone.utc).isoformat(), "seeds": seeds,
            "buildings": {t: int((chosen["type"] == t).sum()) for t in ("Office", "Education")},
            "sites": int(chosen["site_id"].nunique()),
            "replay_rule_active_share": float(np.mean(list(rules.replay_ok.values()))),
            "summary": summary}


def render(r: dict[str, Any]) -> str:
    b = r["buildings"]
    s = r["summary"]
    fmt = lambda m, c: f"{m:.1f} ± {c:.1f}"   # noqa: E731
    lines = [
        "# Cyber-attacks injected into real building meters (Building Data Genome 2)", "",
        f"Generated by `python -m experiments.attacks_bdg2` on {r['created_at']}. All numbers come from this run.", "",
        f"* {b['Office']} offices and {b['Education']} education buildings in {r['sites']} sites; detectors calibrated "
        "on clean 2016 data, attacks injected into 2017.",
        f"* {r['seeds']} random attack schedules; each building gets every attack once per schedule "
        f"({len(ATTACKS) * (b['Office'] + b['Education'])} attacks per schedule). Values are mean ± 95 % "
        "confidence interval over schedules.",
        f"* The replay rule is active for {100 * r['replay_rule_active_share']:.0f} % of buildings (switched off "
        "where real meters repeat values on clean data).", "",
        "## Detection rate (%)", "",
        "| Attack | " + " | ".join(DETECTORS) + " |", "|---" * (len(DETECTORS) + 1) + "|"]
    for name in [*ATTACKS, "all attacks"]:
        lines.append(f"| {name} | " + " | ".join(fmt(*s[d][name]["detection_pct"]) for d in DETECTORS) + " |")
    lines += ["", "## Median hours to detection", "",
              "| Attack | " + " | ".join(DETECTORS) + " |", "|---" * (len(DETECTORS) + 1) + "|"]
    for name in ATTACKS:
        cells = [s[d][name]["median_hours_to_detect"] for d in DETECTORS]
        lines.append(f"| {name} | " + " | ".join("-" if c is None else f"{c:.0f}" for c in cells) + " |")
    lines += ["", "## False alarms on clean data", "",
              "| Detector | False alarms per building-week |", "|---|---|"]
    for d in DETECTORS:
        lines.append(f"| {d} | {s[d]['false_alarms_per_building_week'][0]:.3f} ± "
                     f"{s[d]['false_alarms_per_building_week'][1]:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--education-per-site", type=int, default=15)
    parser.add_argument("--max-buildings", type=int)
    parser.add_argument("--output-suffix", default="")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(args.seeds, args.education_per_site, args.max_buildings)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"attacks_bdg2{args.output_suffix}.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / f"attacks_bdg2{args.output_suffix}.json").write_text(json.dumps(result, indent=1, default=float),
                                                                       encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
