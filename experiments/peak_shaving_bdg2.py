"""What is a better forecast worth? Battery peak shaving on real buildings (BDG2).

Each building gets a battery sized to its own load (capacity = 2 h of its
2016 mean load, power = 1 x its 2016 mean load). For every day of 2017 the
battery controller decides, *the day before*, a demand threshold T from the
day-ahead forecast of the 24 hourly loads: the lowest T such that the
forecast energy above a fraction ``alpha`` of the battery capacity fits in it
(the rest is a reserve against forecast errors), and never below the peak
already reached this month (that demand charge is already incurred).
``alpha`` is chosen per forecast type on the 2016 validation months
(November-December), never on 2017. During the day it discharges
whenever the actual load exceeds T (limited by power and remaining energy)
and recharges below T at night (00-06 h). The only thing that differs between
runs is the forecast used to set T:

* **oracle** - the actual loads (perfect forecast; upper bound);
* **adaptive forecaster** - step E model (scaled shared XGBoost + per-building
  linear fallback), 24 h ahead, trained on data before November 2016;
* **seasonal naive** - the same hour one week earlier;
* **naive** - the same hour one day earlier.

Metric: reduction of each building's *monthly peak* (what demand charges
bill) vs no battery, averaged over months, and the share of the oracle's
reduction that each forecast achieves. Peaks are what a facility manager pays
for, so this turns forecast accuracy into an operational number.

    python -m experiments.peak_shaving_bdg2 [--education-per-site 15]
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
from experiments.attacks_bdg2 import wide
from experiments.forecast_retraining import load_raw
from experiments.forecast_scale import VALIDATION, frame_for
from ml.adaptive import AdaptiveForecaster

logger = logging.getLogger(__name__)
RESULTS_DIR = BASE_DIR / "docs" / "results"
CALIB, TEST, END = pd.Timestamp("2016-11-01"), pd.Timestamp("2017-01-01"), pd.Timestamp("2018-01-01")
CAPACITY_H, POWER_X = 2.0, 1.0
CHARGE_HOURS = range(0, 6)
EFFICIENCY = 0.9                     # round trip


def threshold(forecast: np.ndarray, energy: float) -> float:
    """Lowest T with sum(max(forecast - T, 0)) <= energy (bisection)."""
    lo, hi = 0.0, float(np.nanmax(forecast))
    for _ in range(40):
        mid = (lo + hi) / 2
        if np.nansum(np.clip(forecast - mid, 0, None)) > energy:
            lo = mid
        else:
            hi = mid
    return hi


ALPHAS = (1.0, 0.8, 0.6, 0.4, 0.2)


def simulate(actual: np.ndarray, forecast: np.ndarray, capacity: float, power: float,
             index: pd.DatetimeIndex, alpha: float = 1.0) -> np.ndarray:
    """Net hourly load with the battery (days of 24 h starting at midnight)."""
    net = actual.copy()
    soc = capacity
    month, month_peak = None, 0.0
    for d in range(len(actual) // 24):
        sl = slice(24 * d, 24 * d + 24)
        if index[24 * d].month != month:
            month, month_peak = index[24 * d].month, 0.0
        f = forecast[sl]
        if np.isnan(f).all():
            continue
        f = np.where(np.isnan(f), np.nanmean(f), f)
        T = max(threshold(f, alpha * capacity), month_peak)
        for h in range(24):
            i = 24 * d + h
            a = actual[i]
            if np.isnan(a):
                continue
            if a > T and soc > 0:
                discharge = min(a - T, power, soc)
                soc -= discharge
                net[i] = a - discharge
            elif h in CHARGE_HOURS and soc < capacity:
                charge = min(power, (capacity - soc) / EFFICIENCY, max(T - a, 0))
                soc += charge * EFFICIENCY
                net[i] = a + charge
            month_peak = max(month_peak, net[i])
    return net


def monthly_peak_reduction(actual: np.ndarray, net: np.ndarray, index: pd.DatetimeIndex) -> float:
    a = pd.Series(actual, index=index).groupby(index.month).max()
    n = pd.Series(net, index=index).groupby(index.month).max()
    return float((100 * (a - n) / a).mean())


def run(education_per_site: int, max_buildings: int | None) -> dict[str, Any]:
    data, chosen = load_raw(education_per_site, max_buildings)
    Y = wide(data)
    tuning = RESULTS_DIR / "forecast_tuning_bdg2.json"
    params = json.loads(tuning.read_text())["cases"]["day-ahead (24 h)"]["best_params"] if tuning.is_file() else None
    frame, _ = frame_for(data, 24)
    ts, tt, g = frame.timestamps, frame.target_times, frame.groups.to_numpy()
    # The forecaster's own validation ends before the calibration months, so the
    # reserve (alpha) is chosen on forecasts the model has never seen.
    val_start = CALIB - VALIDATION
    train, val = (tt < val_start).to_numpy(), ((ts >= val_start) & (tt < CALIB)).to_numpy()
    model = AdaptiveForecaster(params).fit(frame.X[train], frame.y[train], frame.X[val], frame.y[val],
                                           groups=g[train], groups_val=g[val])
    rows = (tt >= CALIB).to_numpy() & (tt < END).to_numpy()
    pred = np.clip(model.predict(frame.X[rows], g[rows]), 0, None)
    F = pd.DataFrame({"t": tt[rows].to_numpy(), "g": g[rows], "p": pred}).pivot(index="t", columns="g", values="p")
    index = pd.date_range(CALIB, END, freq="h", inclusive="left")
    forecasts = {"oracle": Y.reindex(index), "adaptive forecaster": F.reindex(index=index, columns=Y.columns),
                 "seasonal naive (1 week)": Y.shift(168).reindex(index),
                 "naive (1 day)": Y.shift(24).reindex(index)}
    A = Y.reindex(index)
    scale = Y[Y.index < TEST].mean()
    calib, test = index < TEST, index >= TEST
    buildings = [b for b in Y.columns if np.isnan(A.loc[test, b].to_numpy(dtype=float)).mean() <= 0.05
                 and np.isnan(A.loc[calib, b].to_numpy(dtype=float)).mean() <= 0.05]

    def reductions(name: str, alpha: float, period: np.ndarray) -> dict[str, float]:
        out = {}
        for b in buildings:
            actual = A.loc[period, b].to_numpy(dtype=float)
            net = simulate(actual, forecasts[name].loc[period, b].to_numpy(dtype=float),
                           CAPACITY_H * scale[b], POWER_X * scale[b], index[period], alpha)
            out[b] = monthly_peak_reduction(actual, net, index[period])
        return out

    chosen_alpha = {"oracle": 1.0}
    for name in forecasts:
        if name == "oracle":
            continue
        scores = {a: float(np.mean(list(reductions(name, a, calib).values()))) for a in ALPHAS}
        chosen_alpha[name] = max(scores, key=scores.get)
        logger.info("%s: validation peak reduction by alpha %s -> alpha %.1f", name,
                    {a: round(v, 2) for a, v in scores.items()}, chosen_alpha[name])
    rows_out = []
    for name in forecasts:
        for alpha in sorted({1.0, chosen_alpha[name]}):
            for b, red in reductions(name, alpha, test).items():
                rows_out.append({"building": b, "forecast": name, "alpha": alpha,
                                 "tuned": alpha == chosen_alpha[name], "peak_reduction_pct": red})
    df = pd.DataFrame(rows_out)
    oracle = df[(df["forecast"] == "oracle")].set_index("building")["peak_reduction_pct"]
    df["share_of_oracle_pct"] = 100 * df["peak_reduction_pct"] / df["building"].map(oracle)
    return {"created_at": datetime.now(timezone.utc).isoformat(),
            "buildings": {t: int((chosen["type"] == t).sum()) for t in ("Office", "Education")},
            "evaluated_buildings": int(df["building"].nunique()), "sites": int(chosen["site_id"].nunique()),
            "battery": {"capacity_h_of_mean_load": CAPACITY_H, "power_x_mean_load": POWER_X,
                        "round_trip_efficiency": EFFICIENCY},
            "chosen_alpha": chosen_alpha,
            "rows": df.to_dict(orient="records")}


def render(r: dict[str, Any]) -> str:
    df = pd.DataFrame(r["rows"])
    b = r["battery"]
    lines = ["# Battery peak shaving with day-ahead forecasts (Building Data Genome 2)", "",
             f"Generated by `python -m experiments.peak_shaving_bdg2` on {r['created_at']}. "
             "All numbers come from this run.", "",
             f"* {r['evaluated_buildings']} buildings ({r['buildings']['Office']} offices, "
             f"{r['buildings']['Education']} education; buildings with > 5 % missing 2017 hours skipped), 2017.",
             f"* Battery per building: {b['capacity_h_of_mean_load']:.0f} h of its 2016 mean load, power "
             f"{b['power_x_mean_load']:.0f} x mean load, round-trip efficiency {b['round_trip_efficiency']:.0%}.",
             "* Peak reduction = mean over months of (monthly peak without - with battery) / peak without.",
             "* alpha = share of the battery the plan may use (the rest is a reserve against forecast errors); "
             "'tuned' = chosen on Nov-Dec 2016.", "",
             "| Forecast used to plan | alpha | Median peak reduction % | Mean peak reduction % | "
             "Median share of oracle % | Buildings with peak reduction > 5 % |", "|---|---|---|---|---|---|"]
    for (name, alpha), g in df.groupby(["forecast", "alpha"], sort=False):
        tag = f"{alpha:.1f}" + (" (tuned)" if g["tuned"].iloc[0] and name != "oracle" else "")
        lines.append(f"| {name} | {tag} | {g['peak_reduction_pct'].median():.1f} | {g['peak_reduction_pct'].mean():.1f} | "
                     f"{g['share_of_oracle_pct'].median():.0f} | {100 * (g['peak_reduction_pct'] > 5).mean():.0f} % |")
    from scipy.stats import wilcoxon

    tuned = df[df["tuned"]].pivot(index="building", columns="forecast", values="peak_reduction_pct")
    lines += ["", "Paired comparison per building (tuned alpha, Wilcoxon signed-rank test):", "",
              "| Adaptive forecaster vs | Median difference (pp) | Adaptive better in | p-value |", "|---|---|---|---|"]
    for other in ("seasonal naive (1 week)", "naive (1 day)"):
        d = (tuned["adaptive forecaster"] - tuned[other]).dropna()
        lines.append(f"| {other} | {d.median():+.2f} | {100 * (d > 0).mean():.0f} % | {wilcoxon(d).pvalue:.2g} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--education-per-site", type=int, default=15)
    parser.add_argument("--max-buildings", type=int)
    parser.add_argument("--output-suffix", default="")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run(args.education_per_site, args.max_buildings)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"peak_shaving_bdg2{args.output_suffix}.md").write_text(render(result), encoding="utf-8")
    (RESULTS_DIR / f"peak_shaving_bdg2{args.output_suffix}.json").write_text(
        json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
