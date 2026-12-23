"""One agent per market. Agents never call Coinbase; they only use the Broker
and the candle feed, and they ask the Desk for permission to open a position."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from typing import TYPE_CHECKING

from app import review, risk
from app.broker.base import BrokerError, StopOrder
from app.data import ProductInfo, resample
from app.strategy import (
    CANDLE_SECONDS,
    MIN_CANDLES,
    Candle,
    compute_indicators,
    evaluate_entry,
    format_decision,
    should_exit,
    stop_limit_price,
    stop_price,
    UK_TZ,
    TeamRules,
    evaluate_team_entry,
    team_moves,
)
from app.strategy import _fmt as fp

if TYPE_CHECKING:
    from app.desk import Desk

log = logging.getLogger(__name__)

IDLE, IN_POSITION, PAUSED, UNAVAILABLE, ERROR = "IDLE", "IN POSITION", "PAUSED", "UNAVAILABLE", "ERROR"
STALE_AFTER = 60 * 60  # newest candle older than this = data feed problem


@dataclass
class Position:
    qty: Decimal
    entry_price: float
    entry_ts: int
    entry_fee: float
    stop: float
    stop_order_id: str | None


@dataclass
class AgentView:
    """What the dashboard shows for one agent."""

    base: str
    product_id: str
    status: str = IDLE
    note: str = ""
    last_price: float | None = None
    sparkline: list[float] = field(default_factory=list)
    conditions: list[dict] = field(default_factory=list)
    last_decision: str = ""
    last_eval_ts: int | None = None
    next_eval_ts: int | None = None
    volume_ratio: float | None = None  # last strategy candle volume vs 20-candle average
    ind: dict | None = None  # latest indicator values, for the dashboard
    position: dict | None = None
    blocker: str = ""  # the main reason it isn't buying, in plain English
    pot: float | None = None  # this agent's own money (budget + realised P/L)
    team: str | None = None  # "dip" | "momentum" on the team day desk


def _round_price(p: float, inc: Decimal, down: bool = True) -> float:
    q = (Decimal(str(p)) / inc).to_integral_value(rounding=ROUND_DOWN if down else ROUND_UP) * inc
    return float(q)


class Agent:
    def __init__(self, base: str, product_id: str, desk: "Desk"):
        self.base = base
        self.product_id = product_id
        self.desk = desk
        self.product: ProductInfo | None = None
        self.position: Position | None = None
        self.paused = False
        self.unavailable_reason = ""
        self.candles: list[Candle] = []
        self.last_processed_ts = 0  # last 15m candle start fed to the stop simulator
        self.stale = False
        self.view = AgentView(base, product_id)
        self.error = ""

    # ----------------------------------------------------------------- helpers
    @property
    def cfg(self):
        return self.desk.cfg

    @property
    def last_price(self) -> float | None:
        return self.candles[-1].close if self.candles else None

    def pot(self) -> float | None:
        """This agent's own money: its budget plus its realised P/L (None = shared pot)."""
        if not self.cfg.agent_budget:
            return None
        if self.cfg.rotate_daily:  # coins change daily: each agent gets an equal share of the morning's money
            return (self.desk.day_start_equity or self.cfg.paper_starting_equity) / max(1, len(self.desk.agents))
        pnl = sum(r["pnl"] or 0 for r in self.desk.db.trades(limit=100000)
                  if r["market"] == self.base and r["side"] == "SELL")
        return self.cfg.agent_budget + pnl

    @property
    def team(self) -> str | None:
        """'dip' or 'momentum' on the team day desk, else None."""
        return self.desk.team_of.get(self.base) if self.cfg.teams else None

    def chart_candles(self, n: int = 288) -> list[list[float]]:
        """Recent closed 15m candles as [start, open, high, low, close], for the price chart."""
        return [[c.start, c.open, c.high, c.low, c.close] for c in self.candles[-n:]]

    def _period(self) -> int:
        return CANDLE_SECONDS * self.cfg.candle_factor

    async def _log(self, ts: int, action: str, line: str, chat: str | None = None) -> None:
        """Write to the decision log; `chat` is the plain-English version for the crew chat."""
        self.desk.db.add_decision(ts, self.base, action, line)
        self.view.last_decision = line if action == "decision" else self.view.last_decision
        said = chat or line
        if action == "decision":  # only speak up when the picture changes, never repeat yourself
            if said == getattr(self, "_last_said", None):
                return
            self._last_said = said
        self.desk.chatter(self.base, action, said, ts)

    def _say(self, lines: list[tuple[str, str]], ts: int, action: str = "review") -> None:
        for who, text in lines:
            self.desk.chatter(who, action, text, ts)

    def _save_position(self) -> None:
        p = self.position
        if p is None:
            self.desk.db.delete_position(self.base)
        else:
            self.desk.db.save_position(self.base, self.product_id, str(p.qty), p.entry_price, p.entry_ts,
                                       p.entry_fee, p.stop, p.stop_order_id)

    # ------------------------------------------------------------------- setup
    async def load_product(self) -> None:
        info = await self.desk.feed.product(self.product_id)
        if info is None:
            self.unavailable_reason = f"{self.product_id} is not listed on Coinbase"
        elif not info.tradable:
            self.unavailable_reason = f"{self.product_id}: {info.reason}"
        else:
            self.product = info
        if self.unavailable_reason:
            self.view.status = UNAVAILABLE
            self.view.note = self.unavailable_reason

    async def reconcile(self, now: int) -> None:
        """Rebuild state from the broker so a restart never forgets a position
        or leaves one without a stop."""
        if self.product is None:
            return
        bal = await self.desk.broker.balances()
        held = bal.base.get(self.product_id, Decimal(0))
        saved = self.desk.db.positions().get(self.base)
        st = self.desk.db.get_state(f"agent:{self.base}") or {}
        # never go back in time: replaying old candles would fill a new stop at stale prices
        self.last_processed_ts = max(self.last_processed_ts, int(st.get("last_processed_ts", 0)))
        self.paused = bool(st.get("paused", False))
        if held < self.product.base_min_size or held <= 0:
            if saved is not None:
                await self._log(now, "reconcile", f"{self.base}: saved position no longer held; cleared")
                self.desk.db.delete_position(self.base)
            return
        if saved is not None:
            self.position = Position(Decimal(saved["qty"]), saved["entry_price"], saved["entry_ts"],
                                     saved["entry_fee"], saved["stop"], saved["stop_order_id"])
        else:
            price = self.last_price or self.product.price
            self.position = Position(held, price, now, 0.0, 0.0, None)
            await self.desk.alert(f"{self.base}: found {held} held with no record; adopted it at {price}")
        order = await self.desk.broker.get_order(self.position.stop_order_id) if self.position.stop_order_id else None
        if order is None or order.status != "OPEN":
            await self._place_missing_stop(now)
        self._save_position()

    async def _place_missing_stop(self, now: int) -> None:
        p = self.position
        assert p is not None and self.product is not None
        price = self.last_price or self.product.price
        stop = p.stop
        if not stop or stop >= price:
            atr = self._current_atr()
            stop = price - self.cfg.atr_stop_mult * atr if atr else price * 0.95
        stop = _round_price(stop, self.product.quote_increment)
        limit = _round_price(stop_limit_price(stop), self.product.quote_increment)
        try:
            o = await self.desk.broker.place_stop_limit_sell(self.product_id, p.qty, stop, limit)
            p.stop, p.stop_order_id = stop, o.order_id
            await self.desk.alert(f"{self.base}: position had no stop. Placed stop {stop} (limit {limit}).")
        except BrokerError as e:
            await self.desk.alert(f"{self.base}: position has NO STOP and placing one failed: {e}")

    def _current_atr(self) -> float | None:
        bars = resample(self.candles[-60 * self.cfg.candle_factor:], self.cfg.candle_factor)
        if len(bars) < 20:
            return None
        v = compute_indicators(bars).atr14[-1]
        return None if math.isnan(v) else float(v)

    # ------------------------------------------------------------------- cycle
    async def refresh(self, now: int) -> None:
        """Phase 1 of a cycle: new candles, stop fills, dashboard numbers."""
        if self.product is None:
            return
        try:
            self.candles = await self.desk.feed.closed_15m(self.product_id, now)
            self.error = ""
        except Exception as e:  # noqa: BLE001 - one market's outage must not stop the desk
            self.error = f"data error: {type(e).__name__}"
            self.stale = True
            self.view.status, self.view.note = ERROR, self.error
            return
        newest = self.candles[-1].close_time if self.candles else 0
        self.stale = (now - newest) > STALE_AFTER
        # feed every unseen 15m candle to the broker so paper stops trigger on real lows
        i = len(self.candles)
        while i > 0 and self.candles[i - 1].start > self.last_processed_ts:
            i -= 1
        initial = not self.last_processed_ts  # first load: history only, nothing to feed
        for c in self.candles[i:]:
            if not initial:
                for f in await self.desk.broker.on_candle(self.product_id, c.open, c.high, c.low, c.start):
                    await self._on_stop_fill(f.price, f.fee, f.qty, c.close_time)
            self.last_processed_ts = c.start
        if self.position and self.position.stop_order_id:
            o = await self.desk.broker.get_order(self.position.stop_order_id)
            if o is not None and o.status == "FILLED" and o.fill is not None:
                await self._on_stop_fill(o.fill.price, o.fill.fee, o.fill.qty, now)
        self.desk.db.set_state(f"agent:{self.base}", {"last_processed_ts": self.last_processed_ts,
                                                      "paused": self.paused})
        self._update_view(now)

    async def _on_stop_fill(self, price: float, fee: float, qty: Decimal, ts: int) -> None:
        p = self.position
        if p is None:
            return
        pnl = float(qty) * (price - p.entry_price) - p.entry_fee - fee
        self.desk.db.add_trade(ts, self.desk.broker.mode, self.base, "SELL", float(qty), price, fee, pnl, "stop hit")
        self.position = None
        self._save_position()
        await self.desk.refresh_cash()
        await self._log(ts, "stop", f"{self.base} stop hit: sold {qty} at {fp(price)}, P/L {pnl:+.2f}")
        g = review.grade_exit(p.entry_price, price, float(qty), p.entry_fee, fee)
        self._say(review.exit_chat(self.base, g, "stop hit", ts - p.entry_ts), ts)
        await self.desk.notify(f"🛑 {self.base} stop hit at {fp(price)}. P/L {pnl:+.2f} {self.cfg.quote}")

    def is_eval_time(self, now: int) -> bool:
        return now % self._period() < CANDLE_SECONDS

    async def decide(self, now: int, desk_ok: risk.DeskCheck) -> None:
        """Phase 2: on a closed strategy candle, check exit or entry."""
        if self.product is None or not self.is_eval_time(now):
            return
        window = self.candles[-(MIN_CANDLES + 100) * self.cfg.candle_factor:]
        bars = resample(window, self.cfg.candle_factor, now=now)
        if len(bars) < MIN_CANDLES:
            await self._log(now, "decision", f"{self.base}: only {len(bars)} candles, need {MIN_CANDLES}; waiting")
            return
        ind = compute_indicators(bars, self._period())
        t = len(ind) - 1
        uk_min = datetime.fromtimestamp(now, tz=timezone.utc).astimezone(UK_TZ)
        uk_min = uk_min.hour * 60 + uk_min.minute
        if self.cfg.flat_by_day_end and self.position is not None and uk_min >= 23 * 60 + 45:
            await self._exit(now, ind.close[t], "end of day (day trading)")
            self._update_view(now, ind)
            return
        if self.position is not None and self.team:
            p = self.position
            tp, _ = TeamRules().exits(self.team)
            target = p.entry_price * (1 + tp)
            move = (ind.close[t] / p.entry_price - 1) * 100
            if ind.close[t] >= target:
                await self._exit(now, ind.close[t], f"take profit (+{tp * 100:g}%)")
            else:
                await self._log(now, "decision", f"{self.base}: holding. close {fp(ind.close[t])}, target {fp(target)}, stop {fp(p.stop)}",
                                f"{self.base}: still holding, {move:+.1f}% since I bought. "
                                f"Target {fp(target)}, stop {fp(p.stop)}.")
            self._update_view(now, ind)
            return
        if self.position is not None:
            if should_exit(ind, t, self.cfg.strategy):
                await self._exit(now, ind.close[t], "rule exit (close < EMA50)")
            else:
                p = self.position
                await self._log(now, "decision", f"{self.base}: holding. close {fp(ind.close[t])} >= EMA50 {fp(ind.ema50[t])}",
                                f"{self.base}: still holding, price is above its 50 EMA "
                                f"({(ind.close[t] / p.entry_price - 1) * 100:+.1f}% since I bought).")
            self._update_view(now, ind)
            return
        chk = desk_ok
        if self.paused:
            chk = risk.DeskCheck(False, "agent paused")
        elif self.stale:
            chk = risk.DeskCheck(False, "no fresh candles for over an hour")
        elif self.cfg.flat_by_day_end and uk_min >= 23 * 60:
            chk = risk.DeskCheck(False, "day trading: no new trades after 23:00 UK")
        if self.team:
            d = evaluate_team_entry(ind, t, self.team, has_position=False, desk_ok=chk.ok, desk_reason=chk.reason)
        else:
            d = evaluate_entry(ind, t, self.cfg.strategy, has_position=False, desk_ok=chk.ok, desk_reason=chk.reason)
        await self._log(now, "decision", format_decision(self.base, d), review.plain_decision(self.base, d))
        self._update_view(now, ind, d)
        if d.enter:
            await self._enter(now, ind, t)

    async def preview(self, now: int) -> None:
        """Fill the dashboard with the latest closed strategy candle's checks
        (used at startup). Never trades and is not written to the log."""
        if self.product is None or not self.candles:
            return
        bars = resample(self.candles[-(MIN_CANDLES + 100) * self.cfg.candle_factor:], self.cfg.candle_factor, now=now)
        if len(bars) < MIN_CANDLES:
            return
        ind = compute_indicators(bars, self._period())
        t = len(ind) - 1
        ck = self.desk.desk_check()
        if self.team:
            d = evaluate_team_entry(ind, t, self.team, has_position=self.position is not None,
                                    desk_ok=ck.ok, desk_reason=ck.reason)
        else:
            d = evaluate_entry(ind, t, self.cfg.strategy, has_position=self.position is not None,
                               desk_ok=ck.ok, desk_reason=ck.reason)
        self._update_view(now, ind, d)
        self.view.last_eval_ts = int(ind.start[t]) + self._period()
        self.view.last_decision = format_decision(self.base, d)

    # --------------------------------------------------------------- entry/exit
    async def _enter(self, now: int, ind, t: int) -> None:
        assert self.product is not None
        async with self.desk.entry_lock:
            chk = self.desk.desk_check()  # re-check under the lock (max positions race)
            if not chk.ok:
                await self._log(now, "skip", f"{self.base}: entry skipped, {chk.reason}")
                return
            last_close = float(ind.close[t])
            ref = await self.desk.reference_price(self.product_id, now, "BUY")
            if ref is None:
                await self._log(now, "skip", f"{self.base}: entry skipped, no price quote")
                return
            if not risk.slippage_ok(ref, last_close, self.cfg.slippage_guard_pct):
                await self._log(now, "skip", f"{self.base}: entry skipped, ask {fp(ref)} is "
                                             f"{abs(ref / last_close - 1):.2%} from last close (limit {self.cfg.slippage_guard_pct:.1%})")
                return
            atr = float(ind.atr14[t])
            team = self.team
            tp, sl = TeamRules().exits(team) if team else (0.0, 0.0)
            est_stop = ref * (1 - sl) if team else stop_price(ref, atr, self.cfg.atr_stop_mult)
            await self.desk.refresh_cash()
            bal = await self.desk.broker.balances()
            avail = bal.quote_available
            pot = self.pot()
            if pot is not None:
                avail = min(avail, pot)
            size = risk.position_size(
                self.desk.equity(), avail / (1 + self.cfg.fee_rate_taker), ref, est_stop,
                self.cfg.risk_pct, self.cfg.max_alloc_pct, self.product.base_increment,
                self.product.base_min_size, self.product.quote_min_size,
            )
            if size.qty <= 0:
                await self._log(now, "skip", f"{self.base}: entry skipped, {size.reason}")
                return
            try:
                fill = await self.desk.broker.market_buy(self.product_id, size.qty, ref, now)
            except BrokerError as e:
                await self._log(now, "error", f"{self.base}: buy failed: {e}")
                return
            raw_stop = fill.price * (1 - sl) if team else stop_price(fill.price, atr, self.cfg.atr_stop_mult)
            stop = _round_price(raw_stop, self.product.quote_increment)
            limit = _round_price(stop_limit_price(stop), self.product.quote_increment)
            self.position = Position(fill.qty, fill.price, now, fill.fee, stop, None)
            self._save_position()
            self.desk.db.add_trade(now, self.desk.broker.mode, self.base, "BUY", float(fill.qty), fill.price, fill.fee,
                                   None, f"entry ({team})" if team else "entry")
            try:
                o = await self.desk.broker.place_stop_limit_sell(self.product_id, fill.qty, stop, limit)
                self.position.stop_order_id = o.order_id
                self._save_position()
            except BrokerError as e:
                await self.desk.alert(f"{self.base}: bought but placing the stop FAILED: {e}")
            self.desk.db.add_decision(now, self.base, "entry", f"{self.base} BOUGHT {fill.qty} at {fp(fill.price)} "
                                                              f"(fee {fill.fee:.2f}), stop {fp(stop)}")
            if team:
                chg24, chg1h = team_moves(ind, t)
                rival = next((a.base for a in self.desk.agents.values() if a.team and a.team != team), "HUB")
                self._say(review.team_entry_chat(self.base, team, chg24, chg1h, fill.price, stop,
                                                 fill.price * (1 + tp), self.cfg.fee_rate_taker, rival), now, "entry")
                await self.desk.notify(f"🟢 {self.base} entry filled: {fill.qty} at {fp(fill.price)}, stop {fp(stop)}")
                return
            g = review.grade_entry(last_close, float(ind.ema50[t]), atr, float(ind.adx14[t]), float(ind.adx14[t - 1]),
                                   self.view.volume_ratio, fill.price, stop, self.cfg.fee_rate_taker, self.cfg.strategy)
            self._say(review.entry_chat(self.base, g, fill.price, stop), now, "entry")
            await self.desk.notify(f"🟢 {self.base} entry filled: {fill.qty} at {fp(fill.price)}, stop {fp(stop)}")

    async def _exit(self, now: int, last_close: float, reason: str) -> None:
        """Cancel the stop first, confirm it, then market-sell. If the stop
        filled during the cancel, record that instead (never double-sell)."""
        p = self.position
        if p is None:
            return
        if p.stop_order_id:
            try:
                o: StopOrder = await self.desk.broker.cancel(p.stop_order_id)
            except BrokerError as e:
                await self._log(now, "error", f"{self.base}: could not cancel stop ({e}); not selling")
                return
            if o.status == "FILLED" and o.fill is not None:
                await self._on_stop_fill(o.fill.price, o.fill.fee, o.fill.qty, now)
                return
            if o.status != "CANCELLED":
                await self._log(now, "error", f"{self.base}: stop cancel not confirmed ({o.status}); will retry next cycle")
                return
        ref = await self.desk.reference_price(self.product_id, now, "SELL") or last_close
        try:
            fill = await self.desk.broker.market_sell(self.product_id, p.qty, ref, now)
        except BrokerError as e:
            await self.desk.alert(f"{self.base}: exit sell FAILED after cancelling the stop: {e}")
            p.stop_order_id = None
            self._save_position()
            return
        pnl = float(fill.qty) * (fill.price - p.entry_price) - p.entry_fee - fill.fee
        self.desk.db.add_trade(now, self.desk.broker.mode, self.base, "SELL", float(fill.qty), fill.price, fill.fee,
                               pnl, reason)
        self.position = None
        self._save_position()
        await self.desk.refresh_cash()  # keep equity right after a sell (cash was stale until next cycle)
        self.desk.db.add_decision(now, self.base, "exit", f"{self.base} SOLD {fill.qty} at {fp(fill.price)}, {reason}, P/L {pnl:+.2f}")
        g = review.grade_exit(p.entry_price, fill.price, float(fill.qty), p.entry_fee, fill.fee)
        self._say(review.exit_chat(self.base, g, reason, now - p.entry_ts), now, "exit")
        await self.desk.notify(f"🔴 {self.base} exit filled at {fp(fill.price)} ({reason}). P/L {pnl:+.2f} {self.cfg.quote}")

    async def close_now(self, now: int, reason: str) -> None:
        if self.position is not None:
            await self._exit(now, self.last_price or self.position.entry_price, reason)

    # -------------------------------------------------------------- dashboard
    def _update_view(self, now: int, ind=None, decision=None) -> None:
        v = self.view
        if self.unavailable_reason:
            v.status, v.note = UNAVAILABLE, self.unavailable_reason
            return
        v.last_price = self.last_price
        v.pot = self.pot()
        v.team = self.team
        v.sparkline = [round(c.close, 8) for c in self.candles[-96:]]
        period = self._period()
        v.next_eval_ts = (now // period + 1) * period
        if ind is not None:
            v.last_eval_ts = now
            def f(x):
                return None if x is None or math.isnan(float(x)) else float(x)
            t = len(ind) - 1
            v.ind = {"close": f(ind.close[t]), "ema20": f(ind.ema20[t]), "ema50": f(ind.ema50[t]),
                     "ema200": f(ind.ema200[t]), "rsi": f(ind.rsi14[t]), "rsi_prev": f(ind.rsi14[t - 1]),
                     "adx": f(ind.adx14[t]), "adx_prev": f(ind.adx14[t - 1]), "atr": f(ind.atr14[t])}
            vol = [b.volume for b in resample(self.candles[-22 * self.cfg.candle_factor:], self.cfg.candle_factor, now=now)[-21:]]
            if len(vol) == 21 and sum(vol[:-1]) > 0:
                v.volume_ratio = vol[-1] / (sum(vol[:-1]) / 20)
        if decision is not None:
            v.conditions = [{"key": c.key, "label": c.label, "passed": c.passed, "detail": c.detail,
                             "plain": review.PLAIN.get(c.key, c.label)} for c in decision.conditions]
            k = review.main_blocker(decision)
            v.blocker = "" if k is None else review.BLOCKER.get(k, k)
        if self.error:
            v.status, v.note = ERROR, self.error
        elif self.paused:
            v.status, v.note = PAUSED, "paused"
        elif self.position is not None:
            v.status, v.note = IN_POSITION, ""
        else:
            v.status, v.note = IDLE, "no trades for over an hour (thin market); entries on hold" if self.stale else ""
        p = self.position
        if p is not None and self.last_price:
            upnl = float(p.qty) * (self.last_price - p.entry_price) - p.entry_fee
            v.position = {"qty": str(p.qty), "entry_price": p.entry_price, "stop": p.stop, "entry_ts": p.entry_ts,
                          "unrealised": upnl, "minutes": max(0, (now - p.entry_ts) // 60),
                          "stop_order": p.stop_order_id}
        else:
            v.position = None


def now_ts() -> int:
    return int(time.time())
