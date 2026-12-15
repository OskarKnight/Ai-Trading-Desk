"""Run the real desk (agents + PaperBroker + risk) over recent history with a
simulated clock, to see it working end to end without waiting days.

Usage: python -m scripts.replay --days 30 [--quote GBP] [--equity 50]
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import time
from datetime import datetime, timezone

from app.broker.paper import PaperBroker
from app.config import load_config
from app.data import MarketData, ReplayFeed
from app.db import Database
from app.desk import Desk
from app.strategy import CANDLE_SECONDS, UK_TZ


async def main(days: int, quote: str, equity: float, show: int) -> None:
    cfg = dataclasses.replace(load_config(), quote=quote, paper_starting_equity=equity)
    warm = 300 * cfg.candle_factor * CANDLE_SECONDS // 86400 + 3
    md = MarketData(db=Database())
    candles, products = {}, {}
    try:
        for b in cfg.markets:
            pid = cfg.product_id(b)
            info = await md.product(pid)
            if info is not None:
                products[pid] = info
                candles[pid] = await md.history(pid, days + warm)
    finally:
        await md.close()
    end = int(time.time()) // CANDLE_SECONDS * CANDLE_SECONDS
    start = end - days * 86400
    clock = {"t": start}
    db = Database(":memory:")
    broker = PaperBroker(db, equity, cfg.fee_rate_taker, cfg.paper_slippage_pct)
    desk = Desk(cfg, broker, ReplayFeed(candles, products), db, clock=lambda: clock["t"])
    await desk.start()
    t = start + CANDLE_SECONDS
    while t <= end:
        clock["t"] = t + 5
        await desk.run_cycle(t)
        t += CANDLE_SECONDS
    rows = list(reversed(db.decisions(limit=100000)))
    fmt = lambda ts: datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(UK_TZ).strftime("%d %b %H:%M")
    print(f"Replayed {days} days, {cfg.timeframe} rules, {quote}, start equity {equity}. "
          f"{len(rows)} log entries.\n")
    events = [r for r in rows if r["action"] != "decision"]
    print("Trades and events:")
    for r in events:
        print(f"  {fmt(r['ts'])}  {r['line']}")
    print(f"\nLast {show} decision log entries:")
    for r in ([r for r in rows if r["action"] == "decision"][-show:] if show else []):
        print(f"  {fmt(r['ts'])}  {r['line']}")
    snap = desk.snapshot()
    print(f"\nEnd equity {snap['equity']:.2f} {quote}, open positions {snap['open_positions']}, "
          f"trades recorded {len(db.trades())}")
    for a in snap["agents"]:
        print(f"  {a['base']:<5} {a['status']:<12} {a['note']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--quote", default=None)
    ap.add_argument("--equity", type=float, default=None)
    ap.add_argument("--show", type=int, default=12)
    a = ap.parse_args()
    cfg = load_config()
    asyncio.run(main(a.days, a.quote or cfg.quote, a.equity or cfg.paper_starting_equity, a.show))
