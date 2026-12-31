"""Stage 1: a cheap forecaster per channel and its residual score.

Each target channel is predicted from its own last 3 values and the
current and previous values of the other channels in its group. The
forecasters are ridge regressions fitted on nominal training data, so the
whole stage is a few matrix products: small enough for an onboard computer.
"""
from __future__ import annotations

import numpy as np

LAGS = (1, 2, 3)


def standardise(Xlast, nominal):
    mu = np.nanmean(Xlast[nominal], 0)
    sd = np.nanstd(Xlast[nominal], 0)
    sd[sd < 1e-9] = 1.0
    Z = (Xlast - mu) / sd
    return np.nan_to_num(Z, nan=0.0).astype(np.float32), mu, sd


def _design(Z, c, peers):
    T = Z.shape[0]
    cols = []
    for lag in LAGS:
        v = np.empty(T, np.float32)
        v[:lag] = Z[0, c]
        v[lag:] = Z[:-lag, c]
        cols.append(v)
    for p in peers:
        cols.append(Z[:, p])
        v = np.empty(T, np.float32)
        v[0] = Z[0, p]
        v[1:] = Z[:-1, p]
        cols.append(v)
    cols.append(np.ones(T, np.float32))
    return np.stack(cols, 1)


class Forecaster:
    def __init__(self, groups, targets, alpha=1.0, fit_stride=4):
        self.groups = np.asarray(groups)     # group id per channel
        self.targets = list(targets)         # channel indices to score
        self.alpha = alpha
        self.fit_stride = fit_stride

    def peers(self, c):
        return [p for p in np.flatnonzero(self.groups == self.groups[c]) if p != c]

    def fit(self, Z, nominal):
        self.coef, self.scale = {}, {}
        rows = np.flatnonzero(nominal)[:: self.fit_stride]
        for c in self.targets:
            A = _design(Z, c, self.peers(c))[rows]
            y = Z[rows, c]
            G = A.T @ A + self.alpha * np.eye(A.shape[1], dtype=np.float32)
            w = np.linalg.solve(G, A.T @ y)
            r = y - A @ w
            mad = np.median(np.abs(r - np.median(r))) * 1.4826
            self.coef[c] = w
            self.scale[c] = max(float(mad), 1e-3)
        return self

    def residual_z(self, Z, signed=False):
        """residual / robust scale, one column per target channel (absolute unless signed)."""
        out = np.empty((Z.shape[0], len(self.targets)), np.float32)
        for j, c in enumerate(self.targets):
            A = _design(Z, c, self.peers(c))
            r = (Z[:, c] - A @ self.coef[c]) / self.scale[c]
            out[:, j] = r if signed else np.abs(r)
        return out


def ewma(x, span):
    """Exponentially weighted moving average down the time axis."""
    from scipy.signal import lfilter
    a = 2.0 / (span + 1.0)
    zi = (1 - a) * x[:1].astype(np.float64)
    y, _ = lfilter([a], [1, -(1 - a)], x.astype(np.float64), axis=0, zi=zi)
    return y.astype(np.float32)


def drift_free(r, span_long, span_short):
    """Score a signed residual against its own recent level.

    Slow drift (ageing, seasonal changes) moves the long average along with
    it and stops raising alarms; sudden changes still stand out. Everything
    is causal: only past samples are used.
    """
    base = ewma(r, span_long)
    lagged = np.empty_like(base)
    lagged[0] = base[0]
    lagged[1:] = base[:-1]
    return ewma(np.abs(r - lagged), span_short)
