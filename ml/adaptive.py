"""Adaptive forecaster and drift monitor (the setup that won steps A-D).

:class:`AdaptiveForecaster`
    One shared XGBoost model trained on *scaled* history: every zone's or
    building's load is divided by its own training mean, so one model can learn
    from buildings of very different sizes. For zones where a linear regression
    fitted to that zone alone was more accurate on the validation period, the
    linear model is used instead (the "fallback").

:class:`DriftMonitor`
    Keeps a rolling window of forecast errors and reports when the recent
    CV(RMSE) is clearly worse than the error the model had on its validation
    period. The prediction service uses it to decide when to retrain.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from ml.models import XGB_EARLY_STOPPING_ROUNDS, XGB_MAX_ESTIMATORS

TARGET_PREFIX = "target_"
GROUP_PREFIX = "group_"
DEFAULT_XGB_PARAMS = {"learning_rate": 0.03, "max_depth": 6, "min_child_weight": 5, "subsample": 0.8,
                      "colsample_bytree": 0.8, "reg_lambda": 1.0}


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


class AdaptiveForecaster:
    """Scaled shared XGBoost with a per-group linear-regression fallback."""

    def __init__(self, xgb_params: dict[str, Any] | None = None, *, fallback: bool = True,
                 min_group_rows: int = 200, random_state: int = 42, n_jobs: int = -1) -> None:
        self.xgb_params = dict(xgb_params or DEFAULT_XGB_PARAMS)
        self.fallback = fallback
        self.min_group_rows = min_group_rows
        self.random_state = random_state
        self.n_jobs = n_jobs

    # -- helpers ---------------------------------------------------------
    def _target_columns(self, X: pd.DataFrame) -> list[str]:
        return [c for c in X.columns if c.startswith(TARGET_PREFIX)]

    def _groups_from_onehot(self, X: pd.DataFrame) -> np.ndarray:
        columns = [c for c in X.columns if c.startswith(GROUP_PREFIX)]
        if not columns:                 # single-series data: one group
            return np.full(len(X), "all", dtype=object)
        names = np.array([c[len(GROUP_PREFIX):] for c in columns])
        return names[X[columns].to_numpy().argmax(axis=1)]

    def _scales_for(self, X: pd.DataFrame, groups: np.ndarray) -> np.ndarray:
        known = pd.Series(groups).map(self.scales_).to_numpy(dtype=float, copy=True)
        unseen = np.isnan(known)
        if unseen.any():   # a zone never seen in training: use its own recent level
            level_col = max((c for c in X.columns if c.startswith(TARGET_PREFIX + "roll_mean")),
                            key=lambda c: int(c.rsplit("mean", 1)[1]), default=TARGET_PREFIX + "lag0")
            known[unseen] = np.maximum(X[level_col].to_numpy(dtype=float)[unseen], 1e-9)
        return known

    def _scaled(self, X: pd.DataFrame, scales: np.ndarray) -> pd.DataFrame:
        Xs = X.copy()
        cols = self._target_columns(X)
        Xs[cols] = X[cols].to_numpy(dtype=float) / scales[:, None]
        return Xs

    # -- fit / predict ---------------------------------------------------
    def fit(self, X: pd.DataFrame, y, X_val: pd.DataFrame, y_val, *, groups=None,
            groups_val=None) -> "AdaptiveForecaster":
        groups = self._groups_from_onehot(X) if groups is None else np.asarray(groups)
        groups_val = self._groups_from_onehot(X_val) if groups_val is None else np.asarray(groups_val)
        level = X[TARGET_PREFIX + "lag0"].to_numpy(dtype=float)
        means = pd.Series(level).groupby(groups).mean()
        self.scales_ = {str(g): float(max(v, 1e-9)) for g, v in means.items()}
        s_tr, s_va = self._scales_for(X, groups), self._scales_for(X_val, groups_val)
        Xs, Xv = self._scaled(X, s_tr), self._scaled(X_val, s_va)
        ys, yv = np.asarray(y, dtype=float) / s_tr, np.asarray(y_val, dtype=float) / s_va

        self.primary_ = XGBRegressor(
            n_estimators=XGB_MAX_ESTIMATORS, early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
            eval_metric="rmse", objective="reg:squarederror", tree_method="hist",
            n_jobs=self.n_jobs, random_state=self.random_state, **self.xgb_params)
        self.primary_.fit(Xs, ys, eval_set=[(Xv, yv)], verbose=False)
        primary_val = self.primary_.predict(Xv)

        self.local_: dict[str, Pipeline] = {}
        self.fallback_groups_: list[str] = []
        self.validation_cv_: dict[str, float] = {}
        chosen_val = primary_val.copy()
        for g in np.unique(groups):
            tr, va = groups == g, groups_val == g
            if not self.fallback or tr.sum() < self.min_group_rows or va.sum() == 0:
                continue
            local = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
            local.fit(Xs[tr], ys[tr])
            local_val = local.predict(Xv[va])
            if _rmse(local_val, yv[va]) < _rmse(primary_val[va], yv[va]):
                self.local_[str(g)] = local
                self.fallback_groups_.append(str(g))
                chosen_val[va] = local_val
        # Validation CV(RMSE) on the scaled target, pooled over groups: the
        # reference level for the drift monitor.
        self.validation_cv_["pooled"] = 100 * _rmse(np.clip(chosen_val, 0, None), yv) / max(yv.mean(), 1e-9)
        self.feature_names_in_ = list(X.columns)
        return self

    def predict(self, X: pd.DataFrame, groups=None, *, use_fallback: bool = True) -> np.ndarray:
        groups = self._groups_from_onehot(X) if groups is None else np.asarray(groups)
        scales = self._scales_for(X, groups)
        Xs = self._scaled(X, scales)
        out = self.primary_.predict(Xs).astype(float)
        if use_fallback:
            for g, local in self.local_.items():
                rows = groups == g
                if rows.any():
                    out[rows] = local.predict(Xs[rows])
        return out * scales

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.primary_.feature_importances_


@dataclass
class DriftStatus:
    triggered: bool
    recent_cv: float | None
    reference_cv: float
    ratio: float | None
    samples: int


class DriftMonitor:
    """Rolling forecast-error monitor.

    Errors arrive in batches (one batch per reading in the live service, one
    per day in the offline experiment). The monitor is *triggered* when the
    CV(RMSE) over the last ``window`` batches is more than ``ratio`` times the
    reference CV, with at least ``min_samples`` errors and ``cooldown``
    batches since the last reset.

    Errors are relative: pass values divided by each zone's scale so zones of
    different size count equally.
    """

    def __init__(self, reference_cv: float, *, window: int, ratio: float = 1.25,
                 min_samples: int = 50, cooldown: int = 0) -> None:
        self.reference_cv = float(reference_cv)
        self.window = window
        self.ratio = ratio
        self.min_samples = min_samples
        self.cooldown = cooldown
        self._batches: deque[tuple[float, float, int]] = deque(maxlen=window)
        self._since_reset = 0

    def add(self, actual, predicted) -> None:
        a = np.atleast_1d(np.asarray(actual, dtype=float))
        p = np.atleast_1d(np.asarray(predicted, dtype=float))
        ok = np.isfinite(a) & np.isfinite(p)
        self._batches.append((float(((a[ok] - p[ok]) ** 2).sum()), float(a[ok].sum()), int(ok.sum())))
        self._since_reset += 1

    def status(self) -> DriftStatus:
        sq = sum(b[0] for b in self._batches)
        total = sum(b[1] for b in self._batches)
        n = sum(b[2] for b in self._batches)
        if n == 0 or total <= 0:
            return DriftStatus(False, None, self.reference_cv, None, n)
        cv = 100 * float(np.sqrt(sq / n)) / (total / n)
        ratio = cv / self.reference_cv if self.reference_cv > 0 else None
        triggered = (n >= self.min_samples and self._since_reset >= self.cooldown
                     and ratio is not None and ratio > self.ratio)
        return DriftStatus(triggered, cv, self.reference_cv, ratio, n)

    def reset(self, reference_cv: float | None = None) -> None:
        if reference_cv is not None:
            self.reference_cv = float(reference_cv)
        self._batches.clear()
        self._since_reset = 0
