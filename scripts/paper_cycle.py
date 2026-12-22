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
import dataclasses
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
from app.rotation import GBP_UNIVERSE, HungryScanner, MoverScanner, TeamScanner
from app.weekly import day_bounds, day_label, uk_day, week_summary
from scripts.build_snapshot import inject

WORK = Path("/tmp/paper_work.db")


def _hhmm(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(UK_TZ).strftime("%H:%M")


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
    universe = GBP_UNIVERSE if cfg.rotate_daily and cfg.quote == "GBP" else list(cfg.markets)
    md = MarketData(db=db)
    candles, products = {}, {}
    try:
        for b in universe:
            pid = f"{b}-{cfg.quote}"
            info = await md.product(pid)
            if info is not None and info.tradable:
                products[pid] = info
                candles[pid] = await md.history(pid, hist_days)
    finally:
        await md.close()
    by_base = {pid.split("-")[0]: cs for pid, cs in candles.items() if cs}
    if len(by_base) < max(1, len(universe) // 2):
        # Coinbase didn't answer for most coins: don't simulate with an empty desk.
        # Nothing is advanced, so the next run catches up on these 15-minute steps.
        db.conn.close()
        raise SystemExit(f"Coinbase data unavailable ({len(by_base)}/{len(universe)} markets loaded); "
                         "skipped this cycle, the next one will catch up.")

    clock = {"t": runst["last_t"]}
    broker = PaperBroker(db, cfg.paper_starting_equity, cfg.fee_rate_taker, cfg.paper_slippage_pct)
    feed = ReplayFeed(candles, products)
    note = title + (f"Week-long paper run with {cfg.paper_starting_equity:g} virtual {cfg.quote}. "
                    f"No Coinbase account is connected and no real orders are placed.")

    teams = cfg.teams and cfg.rotate_daily
    scanner = ((HungryScanner(by_base) if cfg.hungry else TeamScanner(by_base)) if teams else MoverScanner(by_base)) if cfg.rotate_daily else None

    async def desk_for(markets: tuple[str, ...] | None) -> Desk:
        c = dataclasses.replace(cfg, markets=markets) if markets else cfg
        d = Desk(c, broker, feed, db, clock=lambda: clock["t"])
        if teams:
            d.team_of = {p["base"]: p["team"] for p in runst.get("lineup", [])}
        d.quote_note = note
        await d.start()
        return d

    def rescan_teams(d: Desk | None, t: int) -> list[dict] | None:
        """Team desk: new line-up if the coins at their lows or the fastest risers changed."""
        cur = runst.get("lineup", [])
        held = {c["slot"]: c["base"] for c in cur
                if d is not None and c["base"] in d.agents and d.agents[c["base"]].position is not None}
        picks = scanner.pick_teams(t, held, {c["slot"]: c["base"] for c in cur})
        if d is not None and [(p["slot"], p["base"]) for p in picks] == [(c["slot"], c["base"]) for c in cur]:
            return None
        old = {c["base"] for c in cur}
        new = [p for p in picks if p["base"] not in old]
        gone = [c["base"] for c in cur if c["base"] not in {p["base"] for p in picks}]
        talk = [p for p in new if (p["team"] == "dip" and p.get("change_24h_pct", 0) <= -5)
                or (p["team"] == "momentum" and p.get("move_pct", 0) >= 1)]
        if cfg.hungry:
            talk = [p for p in new if abs(p.get("move_pct", 0)) >= 1]
        if d is not None and talk and cfg.hungry:
            d.chatter("HUB", "rotation", (", ".join(gone) + " out. " if gone else "") + ", ".join(
                f"{p['base']} in ({p['move_pct']:+.1f}% in the last hour)" for p in talk) + ".", t)
        elif d is not None and talk:
            d.chatter("HUB", "rotation", (", ".join(gone) + " out. " if gone else "") + ", ".join(
                f"{p['base']} to the dip hunters ({p['change_24h_pct']:+.1f}% in 24h, {p['off_low_pct']:.1f}% off its low)"
                if p["team"] == "dip" else f"{p['base']} to the momentum chasers ({p['move_pct']:+.1f}% in the last hour)"
                for p in talk) + ".", t)
        runst["lineup"] = picks
        runst["swaps"] = runst.get("swaps", 0) + 1
        return picks

    def rescan(d: Desk | None, t: int) -> list[dict] | None:
        """New line-up if the biggest movers changed, else None."""
        if teams:
            return rescan_teams(d, t)
        held = [a.base for a in d.agents.values() if a.position is not None] if d else []
        picks = scanner.pick(t, held)
        cur = runst.get("lineup", [])
        want = {p["base"] for p in picks}
        if d is not None and want == {c["base"] for c in cur}:
            return None
        # keep coins that stay in their slots; new movers take the freed slots
        info = {p["base"]: p for p in picks}
        kept = [info[c["base"]] if c["base"] in want else None for c in cur]
        new = [p for p in picks if p["base"] not in {c["base"] for c in cur}]
        gone = [c["base"] for c in cur if c["base"] not in want]
        it = iter(new)
        lineup = [k if k is not None else next(it, None) for k in kept]
        lineup = [x for x in lineup if x is not None] + list(it)
        if d is not None and any(p["move_pct"] >= 1.0 for p in new):  # only talk about real movers
            d.chatter("HUB", "rotation", (", ".join(gone) + " out. " if gone else "") + ", ".join(
                f"{p['base']} in ({p['move_pct']:+.1f}% in the last hour)" for p in new)
                + ". Free agents follow the biggest movers; agents in a trade keep their coin.", t)
        picks = lineup
        runst["lineup"] = picks
        runst["swaps"] = runst.get("swaps", 0) + 1
        return picks

    desk = None
    if scanner:
        if not runst.get("lineup") or (teams and "slot" not in runst["lineup"][0]):
            rescan(None, runst["last_t"] // CANDLE_SECONDS * CANDLE_SECONDS)  # first cycle: nobody holds anything yet
        desk = await desk_for(tuple(p["base"] for p in runst["lineup"]))
    else:
        desk = await desk_for(None)
    end = min(t_max, runst["end_ts"])
    t = runst["last_t"] + CANDLE_SECONDS
    steps = 0
    while t <= end:
        clock["t"] = t + 5
        if scanner:
            if uk_day(t) != uk_day(t - CANDLE_SECONDS):
                desk.recap_day(uk_day(t - CANDLE_SECONDS), t)
            if (picks := rescan(desk, t)) is not None:
                desk = await desk_for(tuple(p["base"] for p in picks))
        await desk.run_cycle(t)
        runst["last_t"] = t
        t += CANDLE_SECONDS
        steps += 1
    clock["t"] = runst["last_t"] + 5
    if teams and steps and cfg.hungry:
        top = scanner.ranked_active(runst["last_t"] + CANDLE_SECONDS)[:3]
        desk.chatter("HUB", "scan", f"Scanned all {len(by_base)} GBP coins {steps} times up to {_hhmm(runst['last_t'] + CANDLE_SECONDS)}. "
                     + ("Moving most this hour: " + ", ".join(f"{r['base']} {r['move_pct']:+.1f}%" for r in top) + ". " if top else "")
                     + "Desks on " + (", ".join(p["base"] for p in runst.get("lineup", [])) or "nothing") + ".",
                     runst["last_t"] + CANDLE_SECONDS)
    elif teams and steps:
        lows = scanner.ranked_dips(runst["last_t"] + CANDLE_SECONDS)[:3]
        top = scanner.ranked(runst["last_t"] + CANDLE_SECONDS)[:3]
        lu = runst.get("lineup", [])
        desk.chatter("HUB", "scan", f"Scanned all {len(by_base)} GBP coins {steps} times up to {_hhmm(runst['last_t'] + CANDLE_SECONDS)}. "
                     + (("At their lows: " if lows[0]["change_24h_pct"] < 0 else "Nothing is down on the day; weakest: ")
                        + ", ".join(f"{r['base']} {r['change_24h_pct']:+.1f}% (24h)" for r in lows) + ". " if lows else "")
                     + ("Fastest risers: " + ", ".join(f"{r['base']} {r['move_pct']:+.1f}% (1h)" for r in top) + ". " if top else "")
                     + "Dip hunters on " + (", ".join(p["base"] for p in lu if p["team"] == "dip") or "nothing")
                     + "; momentum chasers on " + (", ".join(p["base"] for p in lu if p["team"] == "momentum") or "nothing") + ".",
                     runst["last_t"] + CANDLE_SECONDS)
    elif scanner and steps:
        top = scanner.ranked(runst["last_t"] + CANDLE_SECONDS)[:3]
        desk.chatter("HUB", "scan", f"Caught up {steps} fifteen-minute checks to {_hhmm(runst['last_t'] + CANDLE_SECONDS)}. "
                     + ("Top movers now: " + ", ".join(f"{r['base']} {r['move_pct']:+.1f}%" for r in top) + ". " if top else "")
                     + "Desks: " + ", ".join(p["base"] for p in runst.get("lineup", [])) + ".", runst["last_t"] + CANDLE_SECONDS)
    runst["cycles"] = runst.get("cycles", 0) + 1
    runst["scans"] = runst.get("scans", 0) + (steps if scanner else 0)
    for a in desk.agents.values():
        if a.view.ind is None:
            await a.preview(runst["last_t"])
    db.set_state("paper_run", runst)

    # ----------------------------------------------------------- snapshot data
    sim_now = runst["last_t"]
    trades = [dict(r) for r in db.trades(limit=10000)]
    if cfg.rotate_daily:
        week = week_summary(by_base, trades, runst["first_day"], sim_now, factor,
                            None if teams else cfg.strategy, cfg.fee_rate_taker)
    else:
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

    await desk.refresh_cash()  # snapshot must use the broker's current cash
    state = desk.snapshot()
    state["ts"] = now
    state["chat"] = db.chat(since=runst["start_ts"] - 3600)
    day_n = max(0, (sim_now - day_bounds(runst["first_day"])[0]) // 86400 + 1)
    if cfg.rotate_daily:
        state["rotation"] = {"lineup": runst.get("lineup", []), "swaps": runst.get("swaps", 0),
                             "ranked": (scanner.ranked_active if cfg.hungry else scanner.ranked)(sim_now + CANDLE_SECONDS)[:10]}
        if teams:
            state["rotation"]["lows"] = scanner.ranked_dips(sim_now + CANDLE_SECONDS)[:10]
            state["teams"] = team_scores(trades)
    state["style"] = cfg.dashboard_style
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


def team_scores(trades: list[dict]) -> dict:
    """P/L, trades and wins per team. A sell belongs to the team that made the buy before it."""
    out = {t: {"pnl": 0.0, "trades": 0, "wins": 0, "open": 0} for t in ("dip", "momentum", "hungry")}
    last_team: dict[str, str] = {}
    for r in sorted(trades, key=lambda r: (r["ts"], r["side"] == "BUY")):  # a sell and a re-buy in one step: sell first
        if r["side"] == "BUY":
            reason = r.get("reason") or ""
            last_team[r["market"]] = next((t for t in ("dip", "momentum", "hungry") if f"({t})" in reason), "")
            if last_team[r["market"]]:
                out[last_team[r["market"]]]["open"] += 1
        else:
            team = last_team.pop(r["market"], "")
            if team:
                o = out[team]
                o["open"] -= 1
                o["trades"] += 1
                o["pnl"] += r["pnl"] or 0
                o["wins"] += (r["pnl"] or 0) > 0
    return out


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
