"""Fixed-origin forecasts. predict returns the next len(X) steps in time order."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Ridge


class HistoryForecaster(RegressorMixin, BaseEstimator):
    def __init__(self, method, period=1, calendar=None, horizon=1):
        self.calendar = calendar
        self.horizon = horizon
        self.method = method
        self.period = period

    def fit(self, X, y):
        values = np.asarray(y, dtype=float).ravel()
        if self.calendar is not None:
            self.calendar_ = clone(self.calendar).fit(X, y)
        p = self.period
        if len(values) < p:
            raise ValueError("Insufficient history for the seasonal period")
        self.window_ = values[-p:].copy()
        if self.method == "LocalLevel":
            self.window_ = np.array([values[-2:].mean()])
        elif self.method == "SeasonalMean":
            cycles = min(8, len(values) // p)
            self.window_ = values[-cycles * p :].reshape(cycles, p).mean(axis=0)
        elif self.method == "DampedSeasonal":
            cycles = min(12, len(values)//p)
            if cycles < 3:
                raise ValueError("Need three complete seasons")
            history = values[-cycles*p:].reshape(cycles,p)
            levels = history.mean(axis=1)
            self.slope_ = np.median(np.diff(levels))
            self.window_ = np.median(history-levels[:,None],axis=0)+levels[-1]
        elif self.method == "AutoRidge":
            lags = sorted({1, 2, 3, p, 2 * p, max(p - 1, 1), p + 1})
            start = max(lags)
            if len(values) <= start + len(lags):
                raise ValueError("Insufficient history for lag regression")
            self.lags_ = np.array(lags)
            matrix = np.column_stack([values[start - i : -i] for i in lags])
            self.regressor_ = Ridge(alpha=max(float(values.var()), 1e-8)).fit(
                matrix, values[start:]
            )
            self.window_ = values[-start:].copy()
        return self

    def predict(self, X):
        if self.method != "AutoRidge":
            result = np.resize(self.window_, len(X))
            if self.method == "DampedSeasonal":
                lead = 1 + np.arange(len(X)) // self.period
                result += self.slope_ * (1 - .8**lead) / .2
            if self.calendar is not None and len(X) > self.horizon:
                # Fade short-term persistence beyond one season or the requested block.
                tail = result[self.horizon :]
                weight = np.exp(-np.arange(1, len(tail) + 1) / self.horizon)
                trend = np.asarray(self.calendar_.predict(X[self.horizon :])).ravel()
                tail[:] = weight * tail + (1 - weight) * trend
            return result
        start = len(self.window_)
        values = np.empty(start + len(X))
        values[:start] = self.window_
        for i in range(start, len(values)):
            values[i] = self.regressor_.intercept_ + values[i - self.lags_] @ self.regressor_.coef_
        if not np.isfinite(values).all():
            raise ValueError("Unstable recursive forecast")
        return values[start:]


def season_length(times):
    seconds = times.diff().dropna().dt.total_seconds().median()
    if seconds < 86400:
        # Weekly patterns for subdaily demand, capped for high-frequency telemetry.
        return min(1008, max(1, round(604800 / seconds)))
    if seconds <= 86400:
        return 7
    if seconds <= 7 * 86400:
        return 52
    if seconds <= 31 * 86400:
        return 12
    return 1


def rolling_predictions(model, observed, future_x, actual, horizon):
    """Reveal outcomes only when the corresponding forecast block has ended."""

    observed = np.asarray(observed).ravel()
    actual = np.asarray(actual).ravel()
    pred = np.empty(len(actual))
    naive = np.empty(len(actual))
    fitted = model
    for start in range(0, len(actual), horizon):
        end = min(start + horizon, len(actual))
        if start and isinstance(model, HistoryForecaster):
            fitted = HistoryForecaster(model.method, model.period).fit(
                None, np.concatenate((observed, actual[:start]))
            )
            if model.calendar is not None:
                fitted.calendar = model.calendar
                fitted.calendar_ = model.calendar_
                fitted.horizon = model.horizon
        pred[start:end] = np.asarray(fitted.predict(future_x.iloc[start:end])).ravel()
        naive[start:end] = actual[start - 1] if start else observed[-1]
    return pred, naive
