from __future__ import annotations

import numpy as np
import pytest

from app.strategy import Candle


def make_ohlc(n: int = 600, seed: int = 1, start_price: float = 100.0):
    rng = np.random.default_rng(seed)
    close = start_price * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n))
    return open_, high, low, close


@pytest.fixture
def ohlc():
    return make_ohlc()


def candles_from_closes(closes, start: int = 1_700_000_100 // 900 * 900, spread: float = 0.002):
    out = []
    prev = closes[0]
    for i, c in enumerate(closes):
        hi = max(prev, c) * (1 + spread)
        lo = min(prev, c) * (1 - spread)
        out.append(Candle(start + i * 900, prev, hi, lo, c, 1.0))
        prev = c
    return out
