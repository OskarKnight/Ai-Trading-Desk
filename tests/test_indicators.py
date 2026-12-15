"""Indicator tests.

1. Small hand-checked cases (no extra libraries needed).
2. Comparison with TA-Lib on a 600-bar series and on real BTC-GBP candles,
   tolerance 1e-6 after warm-up. Skipped if TA-Lib is not installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app import indicators as I
from tests.conftest import make_ohlc

FIXTURE = Path(__file__).parent / "fixtures" / "btc_gbp_15m.json"
TOL = 1e-6
WARMUP = 300  # the app always loads >= 300 candles before trading


def test_ema_hand_example():
    out = I.ema([1, 2, 3, 4, 5], 3)
    # seed SMA(1,2,3)=2, alpha=0.5 -> 3.0, 4.0
    assert np.isnan(out[:2]).all()
    np.testing.assert_allclose(out[2:], [2.0, 3.0, 4.0])


def test_rsi_all_gains_is_100_and_all_losses_is_0():
    assert I.rsi(np.arange(1, 31, dtype=float), 14)[-1] == pytest.approx(100.0)
    assert I.rsi(np.arange(30, 0, -1, dtype=float), 14)[-1] == pytest.approx(0.0)


def test_rsi_flat_series_is_zero_not_nan():
    out = I.rsi(np.full(30, 5.0), 14)
    assert out[-1] == 0.0


def test_true_range_uses_previous_close():
    tr = I.true_range([10, 12], [9, 11], [9.5, 11.5])
    # bar 1: max(12-11, |12-9.5|, |11-9.5|) = 2.5
    assert np.isnan(tr[0]) and tr[1] == pytest.approx(2.5)


def test_atr_constant_range():
    n = 40
    high = np.full(n, 11.0)
    low = np.full(n, 9.0)
    close = np.full(n, 10.0)
    out = I.atr(high, low, close, 14)
    assert np.isnan(out[:14]).all()
    np.testing.assert_allclose(out[14:], 2.0)


def test_adx_strong_uptrend_is_high():
    close = np.linspace(100, 200, 100)
    high, low = close + 0.5, close - 0.5
    out = I.adx(high, low, close, 14)
    assert np.isnan(out[:27]).all() and not np.isnan(out[27])
    assert out[-1] > 90


def test_warmup_lengths():
    o, h, l, c = make_ohlc(300)
    assert np.isnan(I.ema(c, 200)[:199]).all() and not np.isnan(I.ema(c, 200)[199])
    assert np.isnan(I.rsi(c)[:14]).all() and not np.isnan(I.rsi(c)[14])
    assert np.isnan(I.atr(h, l, c)[:14]).all() and not np.isnan(I.atr(h, l, c)[14])
    assert np.isnan(I.adx(h, l, c)[:27]).all() and not np.isnan(I.adx(h, l, c)[27])


def test_short_input_returns_all_nan():
    assert np.isnan(I.ema([1.0, 2.0], 5)).all()
    assert np.isnan(I.rsi([1.0, 2.0], 14)).all()
    assert np.isnan(I.adx([1.0] * 10, [1.0] * 10, [1.0] * 10, 14)).all()


# ---------------------------------------------------------------- reference --

talib = pytest.importorskip("talib", reason="TA-Lib reference not installed")


def _series():
    yield "synthetic", make_ohlc(600)
    if FIXTURE.exists():
        rows = json.loads(FIXTURE.read_text())
        arr = np.array([[r["open"], r["high"], r["low"], r["close"]] for r in rows], dtype=float)
        yield "btc_gbp", (arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])


@pytest.mark.parametrize("name,data", list(_series()))
@pytest.mark.parametrize("period", [20, 50, 200])
def test_ema_matches_talib(name, data, period):
    _, _, _, c = data
    np.testing.assert_allclose(I.ema(c, period)[WARMUP:], talib.EMA(c, period)[WARMUP:], atol=TOL, rtol=0)
    # EMA is seeded exactly like TA-Lib, so it matches from the first value
    np.testing.assert_allclose(I.ema(c, period), talib.EMA(c, period), atol=TOL, rtol=0, equal_nan=True)


@pytest.mark.parametrize("name,data", list(_series()))
def test_rsi_matches_talib(name, data):
    _, _, _, c = data
    np.testing.assert_allclose(I.rsi(c), talib.RSI(c, 14), atol=TOL, rtol=0, equal_nan=True)


@pytest.mark.parametrize("name,data", list(_series()))
def test_atr_matches_talib(name, data):
    _, h, l, c = data
    np.testing.assert_allclose(I.atr(h, l, c), talib.ATR(h, l, c, 14), atol=TOL, rtol=0, equal_nan=True)


@pytest.mark.parametrize("name,data", list(_series()))
def test_adx_matches_talib_after_warmup(name, data):
    # TA-Lib seeds its Wilder sums slightly differently from the textbook method
    # used here; the seed difference decays geometrically and is < 1e-6 well
    # before the 300-candle warm-up the app uses.
    _, h, l, c = data
    np.testing.assert_allclose(I.adx(h, l, c)[WARMUP:], talib.ADX(h, l, c, 14)[WARMUP:], atol=TOL, rtol=0)
