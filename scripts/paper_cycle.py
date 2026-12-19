"""A paper-trading run that lasts days, without a computer left on.

Each time this runs it loads the run's saved state (paper cash, positions,
stops, chat), replays every 15-minute step since the last run through the real
desk (agents + PaperBroker + risk, stops checked against real 15m lows), saves
the state again and rebuilds the dashboard snapshot. Running it twice a day
gives exactly the same trades as running it every 15 minutes; only the
dashboard is less fresh.

No orders ever reach Coinbase: only public candle data is read.

Usage:
  python -m scripts.paper_cycle [--state /mnt/project-files/paper] [--days 7] [--reset]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.backtest import backtest_from_coinbase, result_to_json
from app.broker.paper import PaperBroker
from app.config import ROOT, load_config
from app.data import MarketData, ReplayFeed
from app.db import Database
from app.desk import Desk
from app.strategy import CANDLE_SECONDS, MIN_CANDLES, UK_TZ
from app.weekly import day_bounds, uk_day
from scripts.build_snapshot import inject

WORK = Path("/tmp/paper_work.db")


def _first_day(ts: int) -> str:
    """The week's first full UK day: today if the run starts before noon, else tomorrow."""
    local = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(UK_TZ)
    if local.hour >= 12:
        local += timedelta(days=1)
    return local.strftime("%Y-%m-%d")


async def run(state_dir: Path, days: int, reset: bool, backdate: int = 0, config: str | None = None,
              title: str = "") -> dict:
    state_dir.mkdir(parents=True, exist_ok=True)
    saved = state_dir / "paper.db"
    if saved.exists() and not reset:
        shutil.copyfile(saved, WORK)
    elif WORK.exists():
        WORK.unlink()
    db = Database(WORK)
    cfg = load_config(ROOT / config if config else None)
    factor = cfg.candle_factor
    now = int(time.time())
    # The newest step we can simulate: its fill price is the next 15m candle's open,
    # which must already exist.
    t_max = now // CANDLE_SECONDS * CANDLE_SECONDS - CANDLE_SECONDS
    runst = db.get_state("paper_run")
    if runst is None:
        start = t_max - backdate * 86400
        first = _first_day(start)
        runst = {"start_ts": start, "last_t": start, "first_day": first,
                 "end_ts": day_bounds(first)[0] + days * 86400}
    warm_days = (MIN_CANDLES + 160) * factor * CANDLE_SECONDS // 86400 + 2
    hist_days = warm_days + (now - runst["start_ts"]) // 86400 + 1
    md = MarketData(db=db)
    candles, products = {}, {}
    try:
        for b in cfg.markets:
            pid = cfg.product_id(b)
            info = await md.product(pid)
            if info is not None:
                products[pid] = info
                candles[pid] = await md.history(pid, hist_days)
    finally:
        await md.close()

    clock = {"t": runst["last_t"]}
    broker = PaperBroker(db, cfg.paper_starting_equity, cfg.fee_rate_taker, cfg.paper_slippage_pct)
    desk = Desk(cfg, broker, ReplayFeed(candles, products), db, clock=lambda: clock["t"])
    desk.quote_note = title + (f"Week-long paper run with {cfg.paper_starting_equity:g} virtual {cfg.quote}. "
                       f"No Coinbase account is connected and no real orders are placed.")
    await desk.start()
    end = min(t_max, runst["end_ts"])
    t = runst["last_t"] + CANDLE_SECONDS
    steps = 0
    while t <= end:
        clock["t"] = t + 5
        await desk.run_cycle(t)
        runst["last_t"] = t
        t += CANDLE_SECONDS
        steps += 1
    clock["t"] = runst["last_t"] + 5
    for a in desk.agents.values():
        if a.view.ind is None:
            await a.preview(runst["last_t"])
    db.set_state("paper_run", runst)

    # ----------------------------------------------------------- snapshot data
    sim_now = runst["last_t"]
    trades = [dict(r) for r in db.trades(limit=10000)]
    week = desk.week(first_day=runst["first_day"], now=sim_now)
    week["preview"] = False
    if not week["days"]:
        # The run's first full day hasn't started: show the last 7 days of market
        # moves so the layout is filled in (no paper trades in these).
        week = desk.week(now=sim_now)
        week["preview"] = True
    bt_cache = db.get_state("backtest_cache") or {}
    today = uk_day(now)
    if bt_cache.get("day") != today:
        bt = result_to_json(await backtest_from_coinbase(cfg, 90, cfg.paper_starting_equity, cfg.fee_rate_taker,
                                                         db=db, candle_factor=factor))
        step = max(1, len(bt["equity_curve"]) // 400)
        bt["equity_curve"] = bt["equity_curve"][::step]
        bt.pop("trades", None)
        bt_cache = {"day": today, "result": bt}
        db.set_state("backtest_cache", bt_cache)

    state = desk.snapshot()
    state["ts"] = now
    state["chat"] = db.chat(since=runst["start_ts"] - 3600)
    day_n = max(0, (sim_now - day_bounds(runst["first_day"])[0]) // 86400 + 1)
    state["run"] = {**runst, "day": min(day_n, days), "days": days, "steps_this_cycle": steps,
                    "finished": runst["last_t"] >= runst["end_ts"]}
    decisions = [dict(r) for r in db.decisions(limit=400)]
    charts = {a.base: a.chart_candles() for a in desk.agents.values() if a.candles}
    snap = {"charts": charts, "state": state, "decisions": decisions, "trades": trades, "backtest": bt_cache["result"], "week": week}
    db.conn.close()

    # save state back (copy then rename, so a half-written file never replaces a good one)
    tmp = state_dir / "paper.db.tmp"
    shutil.copyfile(WORK, tmp)
    os.replace(tmp, saved)
    html = inject(snap)
    (state_dir / "dashboard.html").write_text(html, encoding="utf-8")
    status = {
        "now": now, "sim_time": sim_now, "steps": steps, "equity": state["equity"], "cash": state["cash"],
        "start_equity": cfg.paper_starting_equity, "open_positions": [
            {"base": a["base"], **a["position"]} for a in state["agents"] if a.get("position")],
        "trades": trades[:20], "run": state["run"], "week": week,
        "agents": [{"base": a["base"], "status": a["status"], "blocker": a.get("blocker", "")} for a in state["agents"]],
        "chat_today": [c for c in state["chat"] if c["ts"] >= day_bounds(uk_day(sim_now))[0]
                       and c["action"] != "decision"],
    }
    (state_dir / "status.json").write_text(json.dumps(status, indent=1, default=float), encoding="utf-8")
    return status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="/mnt/project-files/paper")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--config", default=None, help="config file in the repo, e.g. config-daytrade.yaml")
    ap.add_argument("--title", default="")
    ap.add_argument("--backdate", type=int, default=0, help="testing only: start the run N days in the past")
    a = ap.parse_args()
    st = asyncio.run(run(Path(a.state), a.days, a.reset, a.backdate, a.config, a.title))
    r = st["run"]
    print(f"Simulated {st['steps']} steps. Day {r['day']}/{r['days']}. Equity {st['equity']:.2f}. "
          f"Open: {[p['base'] for p in st['open_positions']] or 'none'}. Trades so far: {len(st['trades'])}.")
    for d in st["week"]["days"]:
        print(" ", d["text"])


if __name__ == "__main__":
    main()
