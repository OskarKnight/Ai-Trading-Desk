"""Technical indicators, implemented from scratch with numpy.

Every function takes plain float arrays (oldest first) and returns an array of
the same length. Values during the warm-up period are NaN.

Conventions (these match TA-Lib, which the tests use as the reference):

* EMA(n): alpha = 2/(n+1), seeded with the SMA of the first n values.
  First value at index n-1.
* RSI(n): Wilder's smoothing (alpha = 1/n) of gains and losses, seeded with the
  simple average of the first n changes. First value at index n.
* ATR(n): Wilder's smoothing of True Range, seeded with the SMA of the first n
  true ranges (TR starts at index 1, because it needs the previous close).
  First value at index n.
* ADX(n): Wilder's method. +DM/-DM/TR are Wilder-smoothed, +DI/-DI and DX are
  derived from them, and ADX is the Wilder-smoothed DX, seeded with the mean of
  the first n DX values. First value at index 2n-1.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _as_array(values: ArrayLike) -> FloatArray:
    return np.asarray(values, dtype=np.float64)


def _wilder_from_seed(values: FloatArray, seed_index: int, seed: float, n: int) -> FloatArray:
    """Wilder-smooth `values` starting from `seed` placed at `seed_index`."""
    out = np.full(values.shape[0], np.nan)
    if seed_index >= values.shape[0]:
        return out
    out[seed_index] = seed
    prev = seed
    for i in range(seed_index + 1, values.shape[0]):
        prev = (prev * (n - 1) + values[i]) / n
        out[i] = prev
    return out


def ema(values: ArrayLike, n: int) -> FloatArray:
    """Exponential moving average, alpha = 2/(n+1), SMA-seeded."""
    x = _as_array(values)
    out = np.full(x.shape[0], np.nan)
    if n < 1 or x.shape[0] < n:
        return out
    alpha = 2.0 / (n + 1)
    prev = float(np.mean(x[:n]))
    out[n - 1] = prev
    for i in range(n, x.shape[0]):
        prev = alpha * x[i] + (1 - alpha) * prev
        out[i] = prev
    return out


def rsi(close: ArrayLike, n: int = 14) -> FloatArray:
    """Relative Strength Index with Wilder's smoothing."""
    c = _as_array(close)
    out = np.full(c.shape[0], np.nan)
    if c.shape[0] <= n:
        return out
    diff = np.diff(c)  # diff[i-1] is the change into bar i
    gains = np.where(diff > 0, diff, 0.0)
    losses = np.where(diff < 0, -diff, 0.0)
    # Index everything by bar: change into bar i lives at position i.
    gains = np.concatenate(([np.nan], gains))
    losses = np.concatenate(([np.nan], losses))
    avg_gain = _wilder_from_seed(gains, n, float(np.mean(gains[1 : n + 1])), n)
    avg_loss = _wilder_from_seed(losses, n, float(np.mean(losses[1 : n + 1])), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        total = avg_gain + avg_loss
        out = np.where(total > 0, 100.0 * avg_gain / total, 0.0)
    out[:n] = np.nan
    return out


def true_range(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> FloatArray:
    """True Range. Index 0 is NaN because it needs the previous close."""
    h, l, c = _as_array(high), _as_array(low), _as_array(close)
    tr = np.full(h.shape[0], np.nan)
    if h.shape[0] < 2:
        return tr
    prev_close = c[:-1]
    tr[1:] = np.maximum.reduce(
        [h[1:] - l[1:], np.abs(h[1:] - prev_close), np.abs(l[1:] - prev_close)]
    )
    return tr


def atr(high: ArrayLike, low: ArrayLike, close: ArrayLike, n: int = 14) -> FloatArray:
    """Average True Range with Wilder's smoothing."""
    tr = true_range(high, low, close)
    if tr.shape[0] <= n:
        return np.full(tr.shape[0], np.nan)
    return _wilder_from_seed(tr, n, float(np.mean(tr[1 : n + 1])), n)


def adx(high: ArrayLike, low: ArrayLike, close: ArrayLike, n: int = 14) -> FloatArray:
    """Average Directional Index (Wilder)."""
    h, l = _as_array(high), _as_array(low)
    size = h.shape[0]
    out = np.full(size, np.nan)
    if size < 2 * n:
        return out

    up = np.full(size, np.nan)
    down = np.full(size, np.nan)
    up[1:] = h[1:] - h[:-1]
    down[1:] = l[:-1] - l[1:]
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm[0] = minus_dm[0] = np.nan
    tr = true_range(high, low, close)

    def wilder_sum(x: FloatArray) -> FloatArray:
        # Wilder's running sum: S[n] = sum(x[1..n]); S[t] = S[t-1] - S[t-1]/n + x[t].
        s = np.full(size, np.nan)
        prev = float(np.sum(x[1 : n + 1]))
        s[n] = prev
        for i in range(n + 1, size):
            prev = prev - prev / n + x[i]
            s[i] = prev
        return s

    tr_s = wilder_sum(tr)
    plus_s = wilder_sum(plus_dm)
    minus_s = wilder_sum(minus_dm)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = np.where(tr_s > 0, 100.0 * plus_s / tr_s, 0.0)
        minus_di = np.where(tr_s > 0, 100.0 * minus_s / tr_s, 0.0)
        di_sum = plus_di + minus_di
        dx = np.where(di_sum > 0, 100.0 * np.abs(plus_di - minus_di) / di_sum, 0.0)
    dx[:n] = np.nan

    first = 2 * n - 1
    seed = float(np.mean(dx[n : first + 1]))
    return _wilder_from_seed(dx, first, seed, n)
