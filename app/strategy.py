"""The trading rules, as pure functions.

The live agents and the backtester both call these functions, so there is only
one copy of the rules. Nothing here talks to an exchange or reads a clock.

Entry (long only), on the closed candle t, when ALL are true:
  1. close[t] > EMA200[t]
  2. EMA20[t] > EMA50[t]
  3. ADX14[t] > adx_threshold
  4. ADX14[t] > ADX14[t-1]
  5. RSI14[t-1] <= rsi_trigger and RSI14[t] > rsi_trigger
  6. no open position in this market
  7. desk-level checks pass (risk.py decides; passed in here as a flag)
  (+ optional session filter: entry only 08:00-17:00 UK time)

Exit, when ANY is true:
  * close[t] < EMA50[t] (rule exit, on the closed candle)
  * the protective stop is hit (handled by the exchange-side stop order)

Stop: entry_fill_price - atr_stop_mult * ATR14[t] (ATR of the entry candle).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from typing import Sequence
from zoneinfo import ZoneInfo

import numpy as np

from app import indicators

UK_TZ = ZoneInfo("Europe/London")
CANDLE_SECONDS = 15 * 60
MIN_CANDLES = 300  # minimum history for indicator warm-up (EMA200 + margin)


@dataclass(frozen=True)
class StrategyParams:
    adx_threshold: float = 20.0
    rsi_trigger: float = 45.0
    atr_stop_mult: float = 2.0
    session_filter: bool = False
    session_start: time = time(8, 0)
    session_end: time = time(17, 0)
    # Variant switches (off = the original brief's rules)
    require_close_above_ema50: bool = False
    exit_rule: str = "close_below_ema50"  # or "ema20_below_ema50"
    require_ema200: bool = True  # off = allow buying below the long-term average
    require_adx_rising: bool = True


@dataclass(frozen=True)
class Candle:
    start: int  # unix seconds, candle open time (UTC)
    open: float
    high: float
    low: float
    close: float
    volume: float

    @property
    def close_time(self) -> int:
        return self.start + CANDLE_SECONDS


@dataclass
class Indicators:
    """Indicator arrays aligned with the candle list (oldest first)."""

    start: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    ema20: np.ndarray
    ema50: np.ndarray
    ema200: np.ndarray
    rsi14: np.ndarray
    atr14: np.ndarray
    adx14: np.ndarray
    candle_seconds: int = CANDLE_SECONDS

    def __len__(self) -> int:
        return int(self.close.shape[0])


def compute_indicators(candles: Sequence[Candle], candle_seconds: int = CANDLE_SECONDS) -> Indicators:
    start = np.array([c.start for c in candles], dtype=np.int64)
    o = np.array([c.open for c in candles], dtype=np.float64)
    h = np.array([c.high for c in candles], dtype=np.float64)
    l = np.array([c.low for c in candles], dtype=np.float64)
    c = np.array([c.close for c in candles], dtype=np.float64)
    return Indicators(
        start=start,
        open=o,
        high=h,
        low=l,
        close=c,
        ema20=indicators.ema(c, 20),
        ema50=indicators.ema(c, 50),
        ema200=indicators.ema(c, 200),
        rsi14=indicators.rsi(c, 14),
        atr14=indicators.atr(h, l, c, 14),
        adx14=indicators.adx(h, l, c, 14),
        candle_seconds=candle_seconds,
    )


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    passed: bool
    detail: str


@dataclass
class EntryDecision:
    index: int
    candle_close_time: int
    conditions: list[Condition] = field(default_factory=list)

    @property
    def enter(self) -> bool:
        return bool(self.conditions) and all(c.passed for c in self.conditions)

    @property
    def failed(self) -> list[Condition]:
        return [c for c in self.conditions if not c.passed]


def _ok(x: float) -> bool:
    return not math.isnan(x)


def _fmt(x: float) -> str:
    """Compact price formatting that works for BTC (~70,000) and ADA (~0.5)."""
    if not _ok(x):
        return "n/a"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 1:
        return f"{x:.2f}"
    return f"{x:.4f}"


def in_session(close_time_utc: int, params: StrategyParams) -> bool:
    local = datetime.fromtimestamp(close_time_utc, tz=timezone.utc).astimezone(UK_TZ).time()
    return params.session_start <= local < params.session_end


def evaluate_entry(
    ind: Indicators,
    t: int,
    params: StrategyParams,
    has_position: bool = False,
    desk_ok: bool = True,
    desk_reason: str = "",
) -> EntryDecision:
    """Check every entry condition on closed candle index t."""
    if t < 0:
        t += len(ind)
    close_time = int(ind.start[t]) + ind.candle_seconds
    d = EntryDecision(index=t, candle_close_time=close_time)

    close, e20, e50, e200 = (float(x) for x in (ind.close[t], ind.ema20[t], ind.ema50[t], ind.ema200[t]))
    adx_now = float(ind.adx14[t])
    adx_prev = float(ind.adx14[t - 1]) if t >= 1 else math.nan
    rsi_now = float(ind.rsi14[t])
    rsi_prev = float(ind.rsi14[t - 1]) if t >= 1 else math.nan

    if params.require_ema200:
        c1 = bool(_ok(e200) and close > e200)
        d.conditions.append(
            Condition("trend", "close > EMA200", c1, f"close {_fmt(close)} vs EMA200 {_fmt(e200)}")
        )
    if params.require_close_above_ema50:
        ok50 = bool(_ok(e50) and close > e50)
        d.conditions.append(
            Condition("above_ema50", "close > EMA50", ok50, f"close {_fmt(close)} vs EMA50 {_fmt(e50)}")
        )
    c2 = bool(_ok(e20) and _ok(e50) and e20 > e50)
    d.conditions.append(
        Condition("ema_stack", "EMA20 > EMA50", c2, f"EMA20 {_fmt(e20)} vs EMA50 {_fmt(e50)}")
    )
    c3 = bool(_ok(adx_now) and adx_now > params.adx_threshold)
    d.conditions.append(
        Condition(
            "adx_level",
            f"ADX > {params.adx_threshold:g}",
            c3,
            f"ADX {adx_now:.1f}" + ("" if c3 else f" (needs >{params.adx_threshold:g})"),
        )
    )
    if params.require_adx_rising:
        c4 = bool(_ok(adx_now) and _ok(adx_prev) and adx_now > adx_prev)
        d.conditions.append(
            Condition("adx_rising", "ADX rising", c4, f"ADX {adx_prev:.1f} -> {adx_now:.1f}")
        )
    c5 = bool(
        _ok(rsi_now)
        and _ok(rsi_prev)
        and rsi_prev <= params.rsi_trigger
        and rsi_now > params.rsi_trigger
    )
    d.conditions.append(
        Condition(
            "rsi_cross",
            f"RSI crosses above {params.rsi_trigger:g}",
            c5,
            f"RSI {rsi_prev:.1f} -> {rsi_now:.1f}" + ("" if c5 else " (no cross)"),
        )
    )
    d.conditions.append(
        Condition(
            "no_position",
            "No open position",
            not has_position,
            "flat" if not has_position else "already in a position",
        )
    )
    d.conditions.append(
        Condition("desk", "Desk checks", desk_ok, "ok" if desk_ok else (desk_reason or "blocked"))
    )
    if params.session_filter:
        s = in_session(close_time, params)
        d.conditions.append(
            Condition(
                "session",
                "UK session 08:00-17:00",
                s,
                "in session" if s else "outside 08:00-17:00 UK",
            )
        )
    return d


def should_enter(
    ind: Indicators,
    t: int,
    params: StrategyParams,
    has_position: bool = False,
    desk_ok: bool = True,
) -> bool:
    return evaluate_entry(ind, t, params, has_position, desk_ok).enter


def should_exit(ind: Indicators, t: int, params: StrategyParams | None = None) -> bool:
    """Rule exit on closed candle t. Default (the brief): close < EMA50.
    Variant "ema20_below_ema50": EMA20 crosses under EMA50 (slower exit)."""
    e50 = ind.ema50[t]
    if params is not None and params.exit_rule == "ema20_below_ema50":
        return _ok(e50) and _ok(ind.ema20[t]) and bool(ind.ema20[t] < e50)
    return _ok(e50) and bool(ind.close[t] < e50)


def stop_price(entry_fill_price: float, atr_at_entry: float, atr_stop_mult: float) -> float:
    if not (atr_at_entry > 0):
        raise ValueError(f"ATR must be positive, got {atr_at_entry}")
    stop = entry_fill_price - atr_stop_mult * atr_at_entry
    if stop <= 0:
        raise ValueError("Stop price would be at or below zero")
    return stop


def stop_limit_price(stop: float, buffer_pct: float = 0.005) -> float:
    """Limit price for the exchange-side stop-limit sell (stop x (1 - 0.5%))."""
    return stop * (1 - buffer_pct)


def format_decision(market: str, d: EntryDecision) -> str:
    """One-line decision log entry, e.g.
    ETH 21:45 — no entry: ADX 18.2 (needs >20) | EMA20>EMA50 ✓ | ...
    Times are UK local, the candle's close time."""
    hhmm = (
        datetime.fromtimestamp(d.candle_close_time, tz=timezone.utc)
        .astimezone(UK_TZ)
        .strftime("%H:%M")
    )
    head = "ENTRY SIGNAL" if d.enter else "no entry"
    failed = [c.detail for c in d.failed]
    passed = [f"{c.label} ✓" for c in d.conditions if c.passed]
    parts = failed + passed
    return f"{market} {hhmm} — {head}: " + " | ".join(parts)


# --------------------------------------------------------------------------
# Team rules for the day-trading desk (paper only). Picked from
# scripts/dip_test.py (90 days, every GBP coin); see reports/dip_vs_momentum_90d_gbp.txt.
DIP, MOMENTUM, HUNGRY = "dip", "momentum", "hungry"


@dataclass(frozen=True)
class TeamRules:
    dip_drop_24h: float = 0.08     # dip hunters: coin down at least 8% over 24h...
    dip_rsi: float = 25.0          # ...and the 15m RSI crosses back above 25 (selling is easing)
    dip_take_profit: float = 0.06
    dip_stop: float = 0.04
    mom_rise_1h: float = 0.03      # momentum chasers: up at least 3% in the last hour...
    mom_take_profit: float = 0.06  # ...and the 15m close is above its 20 EMA
    mom_stop: float = 0.03
    hungry_take_profit: float = 0.015  # money-hungry desk: grab +1.5% and go again...
    hungry_stop: float = 0.01          # ...or cut at -1%. Entry: any 15m candle that closes higher.

    def exits(self, team: str) -> tuple[float, float]:
        """(take profit, stop) as fractions of the entry price."""
        if team == HUNGRY:
            return self.hungry_take_profit, self.hungry_stop
        return (self.dip_take_profit, self.dip_stop) if team == DIP else (self.mom_take_profit, self.mom_stop)


def team_moves(ind: Indicators, t: int) -> tuple[float, float]:
    """(24h change, 1h change) on 15m candles at index t (nan when too short)."""
    c = ind.close
    chg24 = float(c[t] / c[t - 96] - 1) if t >= 96 else math.nan
    chg1h = float(c[t] / c[t - 4] - 1) if t >= 4 else math.nan
    return chg24, chg1h


def evaluate_team_entry(ind: Indicators, t: int, team: str, rules: TeamRules = TeamRules(),
                        has_position: bool = False, desk_ok: bool = True, desk_reason: str = "") -> EntryDecision:
    """Entry check for a dip hunter or a momentum chaser on 15m candle t."""
    if t < 0:
        t += len(ind)
    d = EntryDecision(index=t, candle_close_time=int(ind.start[t]) + ind.candle_seconds)
    chg24, chg1h = team_moves(ind, t)
    rsi_now, rsi_prev = float(ind.rsi14[t]), float(ind.rsi14[t - 1]) if t >= 1 else math.nan
    if team == HUNGRY:
        prev = float(ind.close[t - 1]) if t >= 1 else math.nan
        ok = _ok(prev) and float(ind.close[t]) > prev
        d.conditions.append(Condition("hungry_up", "Last 15 min closed higher", bool(ok),
                                      f"close {_fmt(float(ind.close[t]))} vs {_fmt(prev)}" if _ok(prev) else "no candle yet"))
    elif team == DIP:
        ok = _ok(chg24) and chg24 <= -rules.dip_drop_24h
        d.conditions.append(Condition("dip_24h", f"Down {rules.dip_drop_24h:.0%}+ in 24h", bool(ok),
                                      f"24h {chg24:+.1%}" if _ok(chg24) else "not enough history"))
        ok = _ok(rsi_now) and _ok(rsi_prev) and rsi_prev <= rules.dip_rsi < rsi_now
        d.conditions.append(Condition("dip_bounce", f"RSI back above {rules.dip_rsi:g}", bool(ok),
                                      f"RSI {rsi_prev:.1f} -> {rsi_now:.1f}"))
    else:
        ok = _ok(chg1h) and chg1h >= rules.mom_rise_1h
        d.conditions.append(Condition("mom_1h", f"Up {rules.mom_rise_1h:.0%}+ in 1h", bool(ok),
                                      f"1h {chg1h:+.1%}" if _ok(chg1h) else "not enough history"))
        e20 = float(ind.ema20[t])
        ok = _ok(e20) and float(ind.close[t]) > e20
        d.conditions.append(Condition("mom_ema20", "Close > EMA20", bool(ok),
                                      f"close {_fmt(float(ind.close[t]))} vs EMA20 {_fmt(e20)}"))
    d.conditions.append(Condition("no_position", "No open position", not has_position,
                                  "flat" if not has_position else "already in a position"))
    d.conditions.append(Condition("desk", "Desk checks", desk_ok, "ok" if desk_ok else (desk_reason or "blocked")))
    return d
