from __future__ import annotations

import math

import numpy as np
import pytest

from app import strategy as S
from tests.conftest import candles_from_closes


def _ind_with(**overrides):
    """A 3-bar Indicators object where every entry condition passes at t=2,
    with selected arrays overridden."""
    base = dict(
        start=np.array([0, 900, 1800]),
        open=np.array([100.0, 100.0, 100.0]),
        high=np.array([101.0, 101.0, 101.0]),
        low=np.array([99.0, 99.0, 99.0]),
        close=np.array([100.0, 100.0, 105.0]),
        ema20=np.array([102.0, 102.0, 102.0]),
        ema50=np.array([101.0, 101.0, 101.0]),
        ema200=np.array([100.0, 100.0, 100.0]),
        rsi14=np.array([40.0, 44.0, 47.0]),
        atr14=np.array([1.0, 1.0, 1.0]),
        adx14=np.array([20.0, 22.0, 23.0]),
    )
    for k, v in overrides.items():
        base[k] = np.array(v, dtype=float)
    return S.Indicators(**base)


P = S.StrategyParams()


def test_all_conditions_pass():
    d = S.evaluate_entry(_ind_with(), 2, P)
    assert d.enter, [c.detail for c in d.failed]
    assert len(d.conditions) == 7


@pytest.mark.parametrize(
    "override,key",
    [
        ({"close": [100, 100, 99.0]}, "trend"),
        ({"ema20": [100, 100, 100.5]}, "ema_stack"),
        ({"adx14": [19, 19.5, 20.0]}, "adx_level"),  # must be strictly > 20
        ({"adx14": [20, 25, 24.0]}, "adx_rising"),
        ({"rsi14": [40, 46, 47]}, "rsi_cross"),  # already above, no cross
        ({"rsi14": [40, 44, 45]}, "rsi_cross"),  # 45 is not > 45
    ],
)
def test_each_condition_can_block(override, key):
    d = S.evaluate_entry(_ind_with(**override), 2, P)
    assert not d.enter
    assert [c.key for c in d.failed] == [key]


def test_rsi_prev_exactly_at_trigger_counts_as_cross():
    d = S.evaluate_entry(_ind_with(rsi14=[40, 45.0, 45.1]), 2, P)
    assert d.enter


def test_position_and_desk_block():
    assert not S.should_enter(_ind_with(), 2, P, has_position=True)
    assert not S.should_enter(_ind_with(), 2, P, desk_ok=False)


def test_thresholds_configurable():
    p = S.StrategyParams(adx_threshold=25, rsi_trigger=40)
    assert not S.should_enter(_ind_with(), 2, p)  # ADX 23 < 25
    assert S.should_enter(_ind_with(adx14=[20, 26, 27], rsi14=[30, 39, 41]), 2, p)


def test_nan_indicators_never_enter():
    d = S.evaluate_entry(_ind_with(ema200=[math.nan] * 3), 2, P)
    assert not d.enter


def test_session_filter_uses_uk_time():
    p = S.StrategyParams(session_filter=True)
    # 2026-07-01 07:45 UTC candle closes 08:00 UTC = 09:00 BST -> in session
    summer = 1782891900
    ind = _ind_with(start=[summer - 1800, summer - 900, summer])
    assert S.evaluate_entry(ind, 2, p).enter
    # 2026-01-15 16:45 UTC candle closes 17:00 GMT -> outside (end exclusive)
    winter = 1768495500
    ind = _ind_with(start=[winter - 1800, winter - 900, winter])
    d = S.evaluate_entry(ind, 2, p)
    assert [c.key for c in d.failed] == ["session"]


def test_should_exit():
    assert S.should_exit(_ind_with(close=[100, 100, 100.5]), 2)
    assert not S.should_exit(_ind_with(), 2)
    assert not S.should_exit(_ind_with(ema50=[math.nan] * 3), 2)


def test_stop_price():
    assert S.stop_price(100.0, 1.5, 2.0) == pytest.approx(97.0)
    assert S.stop_limit_price(97.0) == pytest.approx(97.0 * 0.995)
    with pytest.raises(ValueError):
        S.stop_price(100.0, 0.0, 2.0)
    with pytest.raises(ValueError):
        S.stop_price(1.0, 1.0, 2.0)


def test_format_decision_matches_brief_style():
    d = S.evaluate_entry(_ind_with(adx14=[17, 18.0, 18.2]), 2, P)
    line = S.format_decision("ETH", d)
    assert line.startswith("ETH ")
    assert "no entry: ADX 18.2 (needs >20)" in line
    assert "EMA20 > EMA50 ✓" in line


def test_compute_indicators_end_to_end():
    rng = np.random.default_rng(3)
    closes = list(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.004, 400))))
    ind = S.compute_indicators(candles_from_closes(closes))
    assert len(ind) == 400
    assert not math.isnan(ind.ema200[-1]) and not math.isnan(ind.adx14[-1])
    # evaluating every bar must never crash and must return 7 conditions
    for t in range(1, 400):
        assert len(S.evaluate_entry(ind, t, P).conditions) == 7
