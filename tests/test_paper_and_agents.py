from __future__ import annotations

import asyncio
import dataclasses
from decimal import Decimal

import numpy as np
import pytest

from app import risk
from app.broker.base import BrokerError
from app.broker.paper import PaperBroker
from app.config import Config
from app.data import ProductInfo, ReplayFeed, resample
from app.db import Database
from app.desk import Desk
from app.strategy import Candle

PID = "BTC-GBP"


def run(c):
    return asyncio.run(c)


def broker(cash=1000.0):
    return PaperBroker(Database(":memory:"), cash, fee_rate=0.006, slippage=0.0005)


# ------------------------------------------------------------------ risk ----

def test_position_size_takes_smallest_and_rounds_down():
    r = risk.position_size(1000, 1000, 100.0, 98.0, 0.01, 0.20, Decimal("0.001"))
    # risk: 10/2 = 5; cap: 200/100 = 2; cash: 980/100 = 9.8 -> 2
    assert r.qty == Decimal("2.000")
    r = risk.position_size(1000, 50, 100.0, 98.0, 0.01, 0.20, Decimal("0.01"))
    assert r.qty == Decimal("0.49")  # cash-limited, rounded down


def test_position_size_below_minimum_is_skipped():
    r = risk.position_size(50, 50, 30000.0, 29500.0, 0.01, 0.20, Decimal("0.00000001"), Decimal("0.001"))
    assert r.qty == 0 and "below minimum" in r.reason


def test_daily_limit_and_desk_check():
    assert risk.daily_limit_hit(100, 97, 3)
    assert not risk.daily_limit_hit(100, 97.5, 3)
    assert not risk.desk_check(2, 2, False).ok
    assert risk.desk_check(1, 2, False).ok
    assert risk.desk_check(0, 2, True).reason == "daily loss limit hit"


def test_slippage_guard():
    assert risk.slippage_ok(100.4, 100, 0.005)
    assert not risk.slippage_ok(100.6, 100, 0.005)


def test_uk_day_resets_at_uk_midnight():
    # 2026-07-01 23:30 UTC is already 2 July in the UK (BST)
    assert risk.uk_day(1782948600) == "2026-07-02"


# ----------------------------------------------------------- paper broker ---

def test_paper_buy_sell_fees_and_slippage():
    b = broker()
    f = run(b.market_buy(PID, Decimal("1"), 100.0, 0))
    assert f.price == pytest.approx(100.05) and f.fee == pytest.approx(100.05 * 0.006)
    assert b.cash == pytest.approx(1000 - 100.05 * 1.006)
    s = run(b.market_sell(PID, Decimal("1"), 110.0, 1))
    assert s.price == pytest.approx(110 * 0.9995)


def test_paper_refuses_overspend_and_selling_reserved_qty():
    b = broker(50)
    with pytest.raises(BrokerError):
        run(b.market_buy(PID, Decimal("1"), 100.0, 0))
    b = broker()
    run(b.market_buy(PID, Decimal("1"), 100.0, 0))
    run(b.place_stop_limit_sell(PID, Decimal("1"), 95.0, 94.5))
    with pytest.raises(BrokerError):
        run(b.market_sell(PID, Decimal("1"), 100.0, 1))


def test_paper_stop_triggers_on_low_and_gap_rules():
    b = broker()
    run(b.market_buy(PID, Decimal("2"), 100.0, 0))
    o = run(b.place_stop_limit_sell(PID, Decimal("1"), 95.0, 94.525))
    assert run(b.on_candle(PID, 99, 100, 96, 900)) == []
    fills = run(b.on_candle(PID, 98, 99, 94.9, 1800))
    assert len(fills) == 1 and fills[0].price == pytest.approx(95 * 0.9995)
    assert run(b.get_order(o.order_id)).status == "FILLED"
    # gap below the limit: rests, then fills when price returns to the limit
    o2 = run(b.place_stop_limit_sell(PID, Decimal("1"), 95.0, 94.525))
    assert run(b.on_candle(PID, 90, 92, 89, 2700)) == []
    fills = run(b.on_candle(PID, 93, 95, 92, 3600))
    assert len(fills) == 1 and fills[0].price == pytest.approx(94.525)


def test_cancel_after_fill_reports_filled():
    b = broker()
    run(b.market_buy(PID, Decimal("1"), 100.0, 0))
    o = run(b.place_stop_limit_sell(PID, Decimal("1"), 95.0, 94.5))
    run(b.on_candle(PID, 96, 96, 90, 900))
    assert run(b.cancel(o.order_id)).status == "FILLED"


def test_paper_state_survives_restart():
    db = Database(":memory:")
    b = PaperBroker(db, 1000, 0.006)
    run(b.market_buy(PID, Decimal("1"), 100.0, 0))
    run(b.place_stop_limit_sell(PID, Decimal("1"), 95.0, 94.5))
    b2 = PaperBroker(db, 1000, 0.006)
    assert b2.cash == pytest.approx(b.cash)
    assert b2.holdings[PID] == Decimal("1")
    assert len(run(b2.open_orders())) == 1


# ------------------------------------------------------------- resample ----

def test_resample_drops_unclosed_bucket():
    cs = [Candle(i * 900, 1, 2, 0.5, 1.5, 1) for i in range(20)]
    bars = resample(cs, 16, now=20 * 900)
    assert len(bars) == 1 and bars[0].start == 0 and bars[0].volume == 16


# ------------------------------------------------------------ desk/agents ---

def _trend_candles(n: int, seed: int = 0) -> list[Candle]:
    """Down, then a steady recovery with pullbacks, so the 4h rules eventually fire."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = 100 + 0.004 * t + 3 * np.sin(t / 40.0)
    closes = base * np.exp(rng.normal(0, 0.002, n))
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        out.append(Candle(1_700_000_000 // 900 * 900 + i * 900, prev, max(prev, c) * 1.001, min(prev, c) * 0.999, c, 5.0))
        prev = c
    return out


def _desk(candles, cfg_over=None):
    prod = ProductInfo(PID, Decimal("0.0001"), Decimal("0.01"), Decimal("0.0001"), Decimal("1"), True)
    over = {"markets": ("BTC",), "quote": "GBP", "timeframe": "15m", "require_close_above_ema50": True,
            "paper_starting_equity": 1000.0, **(cfg_over or {})}
    cfg = dataclasses.replace(Config(), **over)
    db = Database(":memory:")
    b = PaperBroker(db, 1000.0, cfg.fee_rate_taker, cfg.paper_slippage_pct)
    clock = {"t": candles[0].start}
    feed = ReplayFeed({PID: candles}, {PID: prod})
    return Desk(cfg, b, feed, db, clock=lambda: clock["t"]), clock, db, b


def _replay(desk, clock, candles, start_i):
    run(desk.start())
    for c in candles[start_i:]:
        clock["t"] = c.close_time + 5
        run(desk.run_cycle(c.close_time))


def test_agent_trades_end_to_end_and_always_has_a_stop():
    cs = _trend_candles(1500)
    desk, clock, db, b = _desk(cs)
    clock["t"] = cs[400].start
    run(desk.start())
    stops_ok = True
    for c in cs[400:]:
        clock["t"] = c.close_time + 5
        run(desk.run_cycle(c.close_time))
        a = desk.agents["BTC"]
        if a.position is not None:
            o = run(b.get_order(a.position.stop_order_id))
            stops_ok &= o is not None and o.status == "OPEN"
    trades = db.trades(10000)
    assert any(t["side"] == "BUY" for t in trades), "expected at least one entry"
    assert stops_ok
    # every closed round trip has P/L recorded
    assert all(t["pnl"] is not None for t in trades if t["side"] == "SELL")
    # cash never negative
    assert b.cash >= 0


def test_kill_switch_cancels_orders_and_blocks_entries():
    cs = _trend_candles(1500)
    desk, clock, db, b = _desk(cs)
    clock["t"] = cs[400].start
    run(desk.start())
    for c in cs[400:]:
        clock["t"] = c.close_time + 5
        run(desk.run_cycle(c.close_time))
        if desk.agents["BTC"].position is not None:
            break
    assert desk.agents["BTC"].position is not None
    msg = run(desk.kill_switch())
    assert "NO stop" in msg and run(b.open_orders()) == []
    assert not desk.desk_check().ok
    run(desk.close_all())
    assert desk.agents["BTC"].position is None
    assert b.holdings.get(PID, Decimal(0)) == 0


def test_restart_reconciliation_restores_position_and_missing_stop():
    cs = _trend_candles(1500)
    desk, clock, db, b = _desk(cs)
    clock["t"] = cs[400].start
    run(desk.start())
    for c in cs[400:]:
        clock["t"] = c.close_time + 5
        run(desk.run_cycle(c.close_time))
        if desk.agents["BTC"].position is not None:
            break
    pos = desk.agents["BTC"].position
    run(b.cancel(pos.stop_order_id))  # simulate a stop that went missing
    desk2 = Desk(desk.cfg, PaperBroker(db, 1000.0, 0.006), desk.feed, db, clock=desk.clock)
    run(desk2.start())
    a2 = desk2.agents["BTC"]
    assert a2.position is not None and a2.position.qty == pos.qty
    o = run(desk2.broker.get_order(a2.position.stop_order_id))
    assert o is not None and o.status == "OPEN"
    assert any("no stop" in x["text"].lower() for x in desk2.alerts)


def test_unavailable_market_is_marked_not_substituted():
    cs = _trend_candles(400)
    desk, clock, db, b = _desk(cs, {"markets": ("BTC", "XRP")})
    run(desk.start())
    assert desk.agents["XRP"].view.status == "UNAVAILABLE"
    assert "not listed" in desk.agents["XRP"].view.note
