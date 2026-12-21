"""Step E: when should the live model be retrained? (Building Data Genome 2)

Replays 2017 day by day, as if the forecaster were running live, and compares
four retraining policies for the adaptive forecaster (:mod:`ml.adaptive`:
scaled shared XGBoost plus per-building linear-regression fallback):

* **static** - trained once on data up to 2016-12-31, never retrained;
* **quarterly** and **monthly** - retrained on a fixed calendar;
* **drift-triggered** - retrained only when :class:`ml.adaptive.DriftMonitor`
  reports that the last 14 days' error is more than 1.2 x the error on the
  model's validation period (at most once every 28 days).

Each retraining uses all data before the retraining day: the last 8 weeks for
validation (early stopping, fallback choice), everything before for training.
The monitor only sees errors whose actual value is already known on that day.
Buildings: the same offices and education buildings as step D, unscaled (the
forecaster scales internally).

    python -m experiments.forecast_retraining [--education-per-site 15]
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
from experiments.forecast_scale import ASHRAE_CV, ASHRAE_NMBE, VALIDATION, frame_for, select
from experiments.real_buildings_forecast import DATA_DIR, MAX_FILL_GAP_H
from ml.adaptive import AdaptiveForecaster, DriftMonitor

logger = logging.getLogger(__name__)
RESULTS_DIR = BASE_DIR / "docs" / "results"
TEST_START, TEST_END = pd.Timestamp("2017-01-01"), pd.Timestamp("2018-01-01")
DRIFT = {"window_days": 14, "ratio": 1.2, "cooldown_days": 28}
QUARTERS = [("Q1", "2017-01-01", "2017-04-01"), ("Q2", "2017-04-01", "2017-07-01"),
            ("Q3", "2017-07-01", "2017-10-01"), ("Q4", "2017-10-01", "2018-01-01")]


def load_raw(education_per_site: int, max_buildings: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(DATA_DIR / "metadata.csv")
    elec = pd.read_csv(DATA_DIR / "electricity_cleaned.csv", parse_dates=["timestamp"]).set_index("timestamp")
    chosen = select(meta, elec, education_per_site)
    if max_buildings:
        chosen = chosen.head(max_buildings)
    frames = []
    for b in chosen["building_id"]:
        s = elec[b].astype(float).interpolate(limit=MAX_FILL_GAP_H, limit_area="inside")
        df = s.rename("load").reset_index()
        df["group"] = b
        frames.append(df.dropna())
    return pd.concat(frames, ignore_index=True), chosen


class Replay:
    """Fits models at given cut dates (cached) and replays a policy over 2017."""

    def __init__(self, frame, params: dict[str, Any]) -> None:
        self.frame, self.params = frame, params
        self.ts, self.tt = frame.timestamps.to_numpy(), frame.target_times.to_numpy()
        self.groups = frame.groups.to_numpy()
        self.y = frame.y.to_numpy()
        self.test = (self.ts >= TEST_START.to_datetime64()) & (self.tt < TEST_END.to_datetime64())
        self.cache: dict[pd.Timestamp, tuple[AdaptiveForecaster, float]] = {}

    def model_at(self, cut: pd.Timestamp) -> AdaptiveForecaster:
        if cut not in self.cache:
            val_start = (cut - VALIDATION).to_datetime64()
            train = self.tt < val_start
            val = (self.ts >= val_start) & (self.tt < cut.to_datetime64())
            started = time.perf_counter()
            model = AdaptiveForecaster(self.params).fit(
                self.frame.X[train], self.y[train], self.frame.X[val], self.y[val],
                groups=self.groups[train], groups_val=self.groups[val])
            seconds = time.perf_counter() - started
            logger.info("fit at %s: %.0f s, %d fallback groups", cut.date(), seconds,
                        len(model.fallback_groups_))
            self.cache[cut] = (model, seconds)
        return self.cache[cut][0]

    def _predict_from(self, model: AdaptiveForecaster, cut: pd.Timestamp, pred: np.ndarray,
                      pred_plain: np.ndarray) -> None:
        """Predictions of every test row made at or after ``cut`` come from ``model``."""
        rows = self.test & (self.ts >= cut.to_datetime64())
        X, g = self.frame.X[rows], self.groups[rows]
        pred[rows] = np.clip(model.predict(X, g), 0, None)
        pred_plain[rows] = np.clip(model.predict(X, g, use_fallback=False), 0, None)

    def run(self, policy: str, scales: dict[str, float]) -> dict[str, Any]:
        """Replay 2017. A prediction made at time t uses the model in service at t, so each
        model predicts all rows from its cut date onward (later models overwrite later rows)."""
        days = pd.date_range(TEST_START, TEST_END, freq="D", inclusive="left")
        pred = np.full(len(self.y), np.nan)
        pred_plain = np.full(len(self.y), np.nan)
        model = self.model_at(TEST_START)
        self._predict_from(model, TEST_START, pred, pred_plain)
        cuts, triggers = [TEST_START], []
        if policy in ("monthly", "quarterly"):
            months = range(2, 13) if policy == "monthly" else (4, 7, 10)
            for month in months:
                cut = pd.Timestamp(2017, month, 1)
                self._predict_from(self.model_at(cut), cut, pred, pred_plain)
                cuts.append(cut)
        elif policy == "drift-triggered":
            monitor = DriftMonitor(model.validation_cv_["pooled"], window=DRIFT["window_days"],
                                   ratio=DRIFT["ratio"], min_samples=1000, cooldown=DRIFT["cooldown_days"])
            scale = pd.Series(self.groups).map(scales).to_numpy(dtype=float)
            # rows whose actual value becomes known on each day (target time on the previous day)
            test_idx = np.flatnonzero(self.test)
            known_day = ((self.tt[test_idx] - TEST_START.to_datetime64()) // np.timedelta64(1, "D")).astype(int) + 1
            order = np.argsort(known_day, kind="stable")
            bounds = np.searchsorted(known_day[order], np.arange(len(days) + 1))
            for d, day in enumerate(days):
                if d == 0:
                    continue
                known = test_idx[order[bounds[d]:bounds[d + 1]]]
                monitor.add(self.y[known] / scale[known], pred[known] / scale[known])
                status = monitor.status()
                if status.triggered:
                    triggers.append({"date": str(day.date()), "recent_cv": round(status.recent_cv, 2),
                                     "reference_cv": round(status.reference_cv, 2),
                                     "ratio": round(status.ratio, 2)})
                    model = self.model_at(day)
                    self._predict_from(model, day, pred, pred_plain)
                    cuts.append(day)
                    monitor.reset(model.validation_cv_["pooled"])
        return {"pred": pred, "pred_plain": pred_plain, "cuts": [str(c.date()) for c in cuts],
                "triggers": triggers, "fit_seconds": sum(self.cache[c][1] for c in set(cuts))}


def scores(replay: Replay, pred: np.ndarray) -> pd.DataFrame:
    t = replay.test
    df = pd.DataFrame({"building": replay.groups[t], "ts": replay.ts[t], "tt": replay.tt[t],
                       "a": replay.y[t], "p": pred[t]})
    df["e2"], df["e"] = (df["p"] - df["a"]) ** 2, df["p"] - df["a"]
    parts = []
    for label, start, end in [("2017", "2017-01-01", "2018-01-01"), *QUARTERS]:
        s = df[(df["ts"] >= pd.Timestamp(start)) & (df["tt"] < pd.Timestamp(end))]
        g = s.groupby("building").agg(a=("a", "mean"), e2=("e2", "mean"), e=("e", "mean")).reset_index()
        parts.append(pd.DataFrame({"building": g["building"], "period": label,
                                   "cv_rmse_pct": 100 * np.sqrt(g["e2"]) / g["a"],
                                   "nmbe_pct": 100 * g["e"] / g["a"]}))
    return pd.concat(parts, ignore_index=True)


def run(education_per_site: int, max_buildings: int | None = None) -> dict[str, Any]:
    data, chosen = load_raw(education_per_site, max_buildings)
    tuning = RESULTS_DIR / "forecast_tuning_bdg2.json"
    tuned = json.loads(tuning.read_text())["cases"] if tuning.is_file() else {}
    results: dict[str, Any] = {}
    for horizon, label in ((1, "next hour"), (24, "day-ahead (24 h)")):
        frame, _ = frame_for(data, horizon)
        replay = Replay(frame, tuned.get(label, {}).get("best_params"))
        scales = replay.model_at(TEST_START).scales_
        out = {}
        for policy in ("static", "quarterly", "monthly", "drift-triggered"):
            r = replay.run(policy, scales)
            for variant, key in (("with fallback", "pred"), ("XGBoost only", "pred_plain")):
                s = scores(replay, r[key])
                s["meets_ashrae14"] = (s["cv_rmse_pct"] <= ASHRAE_CV) & (s["nmbe_pct"].abs() <= ASHRAE_NMBE)
                out[f"{policy} | {variant}"] = {
                    "policy": policy, "variant": variant, "retrains": len(r["cuts"]) - 1,
                    "cuts": r["cuts"], "triggers": r["triggers"], "fit_seconds": round(r["fit_seconds"], 1),
                    "scores": s.to_dict(orient="records")}
            logger.info("%s %s: %d retrains", label, policy, len(r["cuts"]) - 1)
        results[label] = {"policies": out,
                          "fallback_share": len(replay.model_at(TEST_START).fallback_groups_) / len(scales)}
    return {"created_at": datetime.now(timezone.utc).isoformat(),
            "buildings": {t: int((chosen["type"] == t).sum()) for t in ("Office", "Education")},
            "sites": int(chosen["site_id"].nunique()), "drift_rule": DRIFT, "horizons": results}


def render(result: dict[str, Any]) -> str:
    b = result["buildings"]
    d = result["drift_rule"]
    lines = [
        "# Step E - retraining policies for the live forecaster (Building Data Genome 2)", "",
        f"Generated by `python -m experiments.forecast_retraining` on {result['created_at']}. "
        "All numbers come from this run.", "",
        f"* {b['Office']} offices and {b['Education']} education buildings in {result['sites']} sites; "
        "2017 replayed day by day.",
        "* Forecaster: scaled shared XGBoost (tuned, step B) with a per-building linear-regression fallback "
        "where that was better on the validation weeks.",
        f"* Drift rule: retrain when the last {d['window_days']} days' CV(RMSE) > {d['ratio']} x the "
        f"validation CV(RMSE), at most once every {d['cooldown_days']} days.",
        "* Typical error = median CV(RMSE) over buildings for the whole of 2017; ASHRAE = share of buildings "
        "meeting CV <= 30 % and |NMBE| <= 10 % over 2017.", ""]
    for label, h in result["horizons"].items():
        lines += [f"## {label}", "",
                  f"Buildings using the linear-regression fallback (first model): {100 * h['fallback_share']:.0f} %", "",
                  "| Policy | Model | Retrains | Fit time (s) | Typical error % | 90th pct % | ASHRAE 14 | "
                  "Q1 | Q2 | Q3 | Q4 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, p in h["policies"].items():
            s = pd.DataFrame(p["scores"])
            year = s[s["period"] == "2017"]
            q = [f"{s[s['period'] == name]['cv_rmse_pct'].median():.1f}" for name, *_ in QUARTERS]
            lines.append(f"| {p['policy']} | {p['variant']} | {p['retrains']} | {p['fit_seconds']:.0f} | "
                         f"{year['cv_rmse_pct'].median():.2f} | {year['cv_rmse_pct'].quantile(0.9):.1f} | "
                         f"{100 * year['meets_ashrae14'].mean():.0f} % | " + " | ".join(q) + " |")
        trig = h["policies"]["drift-triggered | with fallback"]["triggers"]
        lines += ["", "Drift triggers: " + (", ".join(f"{t['date']} (ratio {t['ratio']})" for t in trig) or "none"), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--education-per-site", type=int, default=15)
    parser.add_argument("--max-buildings", type=int, help="smoke test: use only the first N buildings")
    parser.add_argument("--output-suffix", default="")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(args.education_per_site, args.max_buildings)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"forecast_retraining_bdg2{args.output_suffix}.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / f"forecast_retraining_bdg2{args.output_suffix}.json").write_text(json.dumps(result, indent=1, default=float),
                                                               encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
