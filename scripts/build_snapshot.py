"""Build web/snapshot.html: the dashboard with a frozen copy of live data embedded,
for viewing somewhere the app's server isn't running (for example inside Claude).

Usage: python -m scripts.build_snapshot [--days 90]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from app.backtest import backtest_from_coinbase, result_to_json
from app.broker.paper import PaperBroker
from app.config import ROOT, load_config
from app.data import LiveFeed, MarketData, resample
from app.db import Database
from app.desk import Desk
from app.strategy import MIN_CANDLES, compute_indicators, evaluate_entry, format_decision


async def build(days: int) -> dict:
    cfg = load_config()
    cache = Database()
    md = MarketData(db=cache)
    try:
        mem = Database(":memory:")
        desk = Desk(cfg, PaperBroker(mem, cfg.paper_starting_equity, cfg.fee_rate_taker),
                    LiveFeed(md, (MIN_CANDLES + 100) * cfg.candle_factor), mem)
        desk.quote_note = f"No Coinbase account connected. Paper trading with {cfg.paper_starting_equity:g} virtual {cfg.quote}."
        await desk.start()
        now = int(time.time())
        decisions = []
        for a in desk.agents.values():
            await a.preview(now)
            if not a.candles:
                continue
            bars = resample(a.candles, cfg.candle_factor, now=now)
            ind = compute_indicators(bars, 900 * cfg.candle_factor)
            for t in range(len(ind) - 6, len(ind)):
                d = evaluate_entry(ind, t, cfg.strategy)
                decisions.append({"ts": d.candle_close_time, "market": a.base, "action": "decision",
                                  "line": format_decision(a.base, d)})
        decisions.sort(key=lambda r: -r["ts"])
        bt = result_to_json(await backtest_from_coinbase(cfg, days, cfg.paper_starting_equity, cfg.fee_rate_taker,
                                                         db=cache, candle_factor=cfg.candle_factor))
        step = max(1, len(bt["equity_curve"]) // 400)
        bt["equity_curve"] = bt["equity_curve"][::step]
        bt.pop("trades", None)
        state = desk.snapshot()
        state["chat"] = []
        return {"state": state, "decisions": decisions, "trades": [], "backtest": bt, "week": desk.week(now=now)}
    finally:
        await md.close()


def inject(snap: dict) -> str:
    """The dashboard HTML with `snap` embedded as window.SNAPSHOT."""
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    data = json.dumps(snap, default=float).replace("</", "<\\/")
    marker = "<script>\nconst THEMES"
    assert marker in html
    return html.replace(marker, f"<script>window.SNAPSHOT = {data};</script>\n{marker}", 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    html = inject(asyncio.run(build(ap.parse_args().days)))
    out = ROOT / "web" / "snapshot.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(html) // 1024} KB)")


if __name__ == "__main__":
    main()
