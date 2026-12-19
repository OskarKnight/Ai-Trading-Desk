"""Honest reviews, the week summary and persisted chat."""
from __future__ import annotations

from app import review, weekly
from app.db import Database
from app.strategy import Candle, StrategyParams
from tests.test_paper_and_agents import _desk, _trend_candles, run

P = StrategyParams(require_close_above_ema50=True)


def test_entry_grades_are_honest():
    # strong trend, close to EMA50, good volume, wide stop: solid
    g = review.grade_entry(close=101, ema50=100, atr=2, adx=30, adx_prev=28, volume_ratio=1.6,
                           fill=101, stop=97, fee_rate=0.006, params=P)
    assert g.grade == "solid"
    # barely trending, chasing, thin volume, tight stop vs fees: weak
    g = review.grade_entry(close=110, ema50=100, atr=2, adx=20.5, adx_prev=20.4, volume_ratio=0.5,
                           fill=110, stop=109, fee_rate=0.006, params=P)
    assert g.grade == "weak"
    assert any("chasing" in b for b in g.bad) and any("break even" in b for b in g.bad)
    lines = review.entry_chat("BTC", g, 110, 109)
    assert lines[0][0] == "BTC" and lines[1][0] == review.REVIEWER["BTC"]
    assert "weak trade" in lines[1][1]


def test_exit_verdicts_count_fees():
    assert review.grade_exit(100, 105, 1, 0.6, 0.63).verdict == "good trade"
    assert review.grade_exit(100, 101.5, 1, 0.6, 0.61).verdict == "small win"
    g = review.grade_exit(100, 100.8, 1, 0.6, 0.6)  # price up, but fees bigger than the gain
    assert g.verdict == "fees ate it" and g.pnl < 0 < g.gross
    g = review.grade_exit(100, 96, 1, 0.6, 0.58)
    assert g.verdict == "bad trade"
    assert "hit the stop" in review.exit_chat("SOL", g, "stop hit", 3600)[1][1]


def test_holdings_spans():
    h = weekly.Holdings([{"ts": 100, "market": "BTC", "side": "BUY"}, {"ts": 200, "market": "BTC", "side": "SELL"},
                         {"ts": 300, "market": "BTC", "side": "BUY"}])
    assert h.held("BTC", 150, 160) and not h.held("BTC", 200, 300) and h.held("BTC", 400, 500)
    assert not h.held("ETH", 0, 1000)


def _day_candles(n_days=80, start=1_765_843_200):  # 2025-12-16 00:00 UTC (UK = UTC in winter)
    cs = _trend_candles(n_days * 96)
    return [Candle(start + i * 900, c.open, c.high, c.low, c.close, c.volume) for i, c in enumerate(cs)]


def test_day_stats_best_and_worst_three():
    cs = _day_candles()
    now = cs[-1].start + 900
    prep = weekly.prepare({"BTC": cs, "ETH": cs[:]}, now, 16)
    day = weekly.uk_day(now - 2 * 86400)
    s = weekly.day_stats(prep, day, now, 16, P, [])
    assert len(s["best"]) == 3 and len(s["worst"]) == 3
    assert s["best"][0]["pct"] >= s["best"][-1]["pct"] and s["worst"][0]["pct"] <= s["worst"][-1]["pct"]
    assert s["complete"] and s["agents"]["BTC"]["bars"] == 6
    assert s["text"].startswith(weekly.day_label(day))
    w = weekly.week_summary({"BTC": cs}, [], weekly.uk_day(now - 10 * 86400), now, 16, P)
    assert len(w["days"]) == 7


def test_chat_is_persisted_and_trades_get_reviews():
    cs = _trend_candles(1500)
    desk, clock, db, b = _desk(cs)
    clock["t"] = cs[400].start
    run(desk.start())
    for c in cs[400:]:
        clock["t"] = c.close_time + 5
        run(desk.run_cycle(c.close_time))
    chat = db.chat()
    assert any(m["action"] == "entry" and m["agent"] == "BTC" for m in chat)
    assert any(m["agent"] == review.REVIEWER["BTC"] and "Second opinion" in m["line"] for m in chat)
    if any(t["side"] == "SELL" for t in db.trades(1000)):
        assert any("Honest verdict" in m["line"] for m in chat)
    # a restarted desk reloads the chat from the database
    from app.desk import Desk
    d2 = Desk(desk.cfg, b, desk.feed, db, clock=desk.clock)
    assert len(d2.chat) > 0


def test_db_chat_since():
    db = Database(":memory:")
    for ts in (10, 20, 30):
        db.add_chat(ts, "BTC", "decision", f"line {ts}")
    assert [m["ts"] for m in db.chat(since=20)] == [20, 30]


def test_agent_budget_caps_each_trade_to_its_own_pot():
    cs = _trend_candles(1500)
    desk, clock, db, b = _desk(cs, {"agent_budget": 10.0})
    clock["t"] = cs[400].start
    run(desk.start())
    for c in cs[400:]:
        clock["t"] = c.close_time + 5
        run(desk.run_cycle(c.close_time))
    buys = [t for t in db.trades(10000) if t["side"] == "BUY"]
    assert buys, "expected at least one entry"
    for t in buys:
        assert t["qty"] * t["price"] + t["fee"] <= 10.0 + 1e-6
    assert desk.agents["BTC"].pot() == 10.0 + sum(t["pnl"] or 0 for t in db.trades(10000) if t["side"] == "SELL")


def test_day_trading_is_flat_every_night():
    cs = _trend_candles(1500)
    desk, clock, db, b = _desk(cs, {"flat_by_day_end": True})
    clock["t"] = cs[400].start
    run(desk.start())
    for c in cs[400:]:
        clock["t"] = c.close_time + 5
        run(desk.run_cycle(c.close_time))
    rows = sorted(db.trades(10000), key=lambda r: (r["ts"], r["id"]))
    buys = [r for r in rows if r["side"] == "BUY"]
    assert buys
    for buy in buys:
        sell = next((r for r in rows if r["side"] == "SELL" and r["ts"] >= buy["ts"]), None)
        if sell is not None:
            assert weekly.uk_day(sell["ts"] - 1) == weekly.uk_day(buy["ts"])
    assert any(r["reason"].startswith("end of day") for r in rows) or all(r["reason"] != "entry" for r in rows[-1:])
