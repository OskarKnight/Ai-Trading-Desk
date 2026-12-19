"""The Desk: owns the six agents, the shared broker, risk limits and the clock."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import asdict
from typing import Callable

from app import review, risk, weekly
from app.agent import Agent
from app.broker.base import Broker, BrokerError
from app.config import Config
from app.db import Database
from app.notify import Notifier
from app.strategy import CANDLE_SECONDS

log = logging.getLogger(__name__)
CYCLE_DELAY = 5  # seconds after each :00/:15/:30/:45


class Desk:
    def __init__(self, cfg: Config, broker: Broker, feed, db: Database, notifier: Notifier | None = None,
                 clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self.broker = broker
        self.feed = feed
        self.db = db
        self.notifier = notifier or Notifier(None, None)
        self.clock = clock
        self.team_of: dict[str, str] = {}  # base -> "dip" | "momentum" (team day desk only)
        self.agents = {b: Agent(b, cfg.product_id(b), self) for b in cfg.markets}
        self.entry_lock = asyncio.Lock()
        self.paused = False  # kill switch
        self.live_confirmed = False  # never persisted: must be typed every run
        self.day = ""
        self.day_start_equity = 0.0
        self.limit_hit = False
        self.alerts: deque[dict] = deque(maxlen=50)
        self.chat: deque[dict] = deque(db.chat(since=int(clock()) - 7 * 86400), maxlen=3000)
        self.last_cycle_ts = 0
        self.connected = True
        self.quote_note = ""

    # ------------------------------------------------------------- messaging
    def chatter(self, base: str, action: str, line: str, ts: int) -> None:
        self.chat.append({"ts": ts, "agent": base, "action": action, "line": line})
        self.db.add_chat(ts, base, action, line)

    def recap_day(self, day: str, now: int) -> None:
        """End-of-day honest recap in the crew chat: best/worst moves and
        what we caught, missed or dodged."""
        candles = {a.base: a.candles for a in self.agents.values() if a.product is not None}
        trades = [dict(r) for r in self.db.trades(limit=10000)]
        try:
            prep = weekly.prepare(candles, now, self.cfg.candle_factor)
            s = weekly.day_stats(prep, day, now, self.cfg.candle_factor, None if self.cfg.teams else self.cfg.strategy, trades,
                                 fee_rate=self.cfg.fee_rate_taker)
        except Exception:  # noqa: BLE001 - a recap must never stop trading
            log.exception("day recap failed")
            return
        if s is None:
            return
        self.chatter("HUB", "recap", "Day recap. " + s["text"], now)
        for n in s["notes"]:
            self.chatter(n["agent"], "recap", n["line"], now)

    async def alert(self, text: str) -> None:
        log.warning(text)
        self.alerts.append({"ts": int(self.clock()), "text": text})
        await self.notifier.send(f"⚠️ {text}")

    async def notify(self, text: str) -> None:
        await self.notifier.send(text)

    # ----------------------------------------------------------------- money
    async def refresh_cash(self) -> None:
        self._cash = (await self.broker.balances()).quote_available

    def equity(self) -> float:
        total = self._cash
        for a in self.agents.values():
            if a.position is not None:
                total += float(a.position.qty) * (a.last_price or a.position.entry_price)
        return total

    _cash = 0.0

    def open_positions(self) -> int:
        return sum(1 for a in self.agents.values() if a.position is not None)

    def desk_check(self) -> risk.DeskCheck:
        return risk.desk_check(self.open_positions(), self.cfg.max_open_positions, self.limit_hit, self.paused)

    def daily_limit_amount(self) -> float:
        return risk.daily_loss_limit_amount(self.day_start_equity, self.cfg.daily_loss_limit_pct,
                                            self.cfg.daily_loss_limit_fixed)

    async def _update_daily(self, now: int) -> None:
        await self.refresh_cash()
        eq = self.equity()
        d = risk.uk_day(now)
        if d != self.day:
            if self.day:
                self.recap_day(self.day, now)
            self.day = d
            self.db.set_day_start_equity(d, eq)
            self.day_start_equity = self.db.day_start_equity(d) or eq
            self.limit_hit = False
        if not self.limit_hit and risk.daily_limit_hit(self.day_start_equity, eq, self.daily_limit_amount()):
            self.limit_hit = True
            self.alerts.append({"ts": now, "text": "Daily loss limit hit: no new entries until 00:00 UK"})
            await self.notify("⛔ Daily loss limit hit. No new entries until 00:00 UK.")

    async def reference_price(self, product_id: str, now: int, side: str) -> float | None:
        """Price a market order would get right now: best ask (buy) / bid (sell).
        In replay, the next candle's open."""
        open_at = getattr(self.feed, "open_at", None)
        if open_at is not None:
            return open_at(product_id, now)
        q = await self.feed.quote(product_id)
        if q is None:
            return None
        return q.ask if side == "BUY" else q.bid

    # ---------------------------------------------------------------- startup
    async def start(self) -> None:
        now = int(self.clock())
        for a in self.agents.values():
            await a.load_product()
        unavailable = [a.base for a in self.agents.values() if a.unavailable_reason]
        if unavailable:
            await self.alert("Unavailable markets: " + "; ".join(self.agents[b].unavailable_reason for b in unavailable))
        await asyncio.gather(*(a.refresh(now) for a in self.agents.values()))
        for a in self.agents.values():
            await a.reconcile(now)
            a._update_view(now)
        await self._update_daily(now)

    # ------------------------------------------------------------------ cycle
    async def run_cycle(self, now: int | None = None) -> None:
        now = int(self.clock()) if now is None else now
        now = now // CANDLE_SECONDS * CANDLE_SECONDS  # decisions belong to the candle boundary
        await asyncio.gather(*(a.refresh(now) for a in self.agents.values()))
        await self._update_daily(now)
        check = self.desk_check()
        # exits first, then entries, so a freed slot can be used in the same cycle
        agents = sorted(self.agents.values(), key=lambda a: a.position is None)
        for a in agents:
            try:
                await a.decide(now, check if a.position is None else risk.DeskCheck(True))
            except Exception as e:  # noqa: BLE001 - keep the other agents running
                log.exception("agent %s failed", a.base)
                a.error = f"{type(e).__name__}: {e}"
                a.view.status, a.view.note = "ERROR", a.error
                await self.alert(f"{a.base} agent error: {a.error}")
            check = self.desk_check()
        self.last_cycle_ts = now

    async def run_forever(self) -> None:
        while True:
            now = self.clock()
            nxt = (int(now) // CANDLE_SECONDS + 1) * CANDLE_SECONDS + CYCLE_DELAY
            await asyncio.sleep(max(0.0, nxt - now))
            try:
                await self.run_cycle()
                self.connected = True
            except Exception as e:  # noqa: BLE001
                self.connected = False
                log.exception("cycle failed")
                await self.alert(f"Cycle failed: {type(e).__name__}")

    # --------------------------------------------------------------- controls
    async def kill_switch(self) -> str:
        """Pause all agents and cancel all open orders (this removes the stops)."""
        self.paused = True
        cancelled = 0
        for o in await self.broker.open_orders():
            try:
                await self.broker.cancel(o.order_id)
                cancelled += 1
            except BrokerError as e:
                await self.alert(f"Kill switch: cancel {o.order_id} failed: {e}")
        for a in self.agents.values():
            if a.position is not None:
                a.position.stop_order_id = None
                a._save_position()
        msg = f"Kill switch: desk paused, {cancelled} open orders cancelled."
        if self.open_positions():
            msg += " Open positions now have NO stop."
        await self.alert(msg)
        return msg

    def resume(self) -> None:
        self.paused = False

    async def close_all(self) -> str:
        now = int(self.clock())
        closed = []
        for a in self.agents.values():
            if a.position is not None:
                await a.close_now(now, "close all (manual)")
                if a.position is None:
                    closed.append(a.base)
        msg = f"Closed {len(closed)} positions: {', '.join(closed) or 'none'}"
        await self.alert(msg)
        return msg

    def set_agent_paused(self, base: str, paused: bool) -> None:
        a = self.agents[base]
        a.paused = paused
        self.db.set_state(f"agent:{base}", {"last_processed_ts": a.last_processed_ts, "paused": paused})
        a._update_view(int(self.clock()))

    def week(self, first_day: str | None = None, now: int | None = None) -> dict:
        """Week in review: up to 7 UK days from first_day (default: the last 7 days)."""
        now = int(self.clock()) if now is None else now
        if first_day is None:
            first_day = weekly.uk_day(now - 6 * 86400)
        candles = {a.base: a.candles for a in self.agents.values() if a.product is not None and a.candles}
        trades = [dict(r) for r in self.db.trades(limit=10000)]
        return weekly.week_summary(candles, trades, first_day, now, self.cfg.candle_factor, self.cfg.strategy,
                                   self.cfg.fee_rate_taker)

    # -------------------------------------------------------------- snapshot
    def snapshot(self) -> dict:
        now = self.clock()
        eq = self.equity()
        pnl_today = eq - self.day_start_equity if self.day_start_equity else 0.0
        return {
            "ts": now,
            "mode": "LIVE" if (self.broker.mode == "live" and self.live_confirmed) else "PAPER",
            "live_allowed_by_env": self.cfg.live_allowed_by_env,
            "quote": self.cfg.quote,
            "quote_note": self.quote_note,
            "timeframe": self.cfg.timeframe,
            "fee_rate": self.cfg.fee_rate_taker,
            "equity": eq,
            "cash": self._cash,
            "day_start_equity": self.day_start_equity,
            "pnl_today": pnl_today,
            "daily_limit": self.daily_limit_amount(),
            "limit_hit": self.limit_hit,
            "open_positions": self.open_positions(),
            "max_open_positions": self.cfg.max_open_positions,
            "paused": self.paused,
            "connected": self.connected,
            "last_cycle_ts": self.last_cycle_ts,
            "agents": [asdict(a.view) for a in self.agents.values()],
            "alerts": list(self.alerts)[-10:],
            "chat": list(self.chat)[-120:],
        }
