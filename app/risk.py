"""Desk-level risk: position sizing, max open positions, daily loss limit.

Pure functions, shared by the live agents and the backtester.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal

from app.strategy import UK_TZ


@dataclass(frozen=True)
class SizeResult:
    qty: Decimal
    reason: str  # "" when the trade can go ahead
    qty_risk: float = 0.0
    qty_cap: float = 0.0
    qty_cash: float = 0.0


def round_down(value: float, increment: Decimal) -> Decimal:
    if value <= 0:
        return Decimal(0)
    return (Decimal(str(value)) / increment).to_integral_value(rounding=ROUND_DOWN) * increment


def position_size(
    equity: float,
    available_quote: float,
    entry_price: float,
    stop_price: float,
    risk_pct: float,
    max_alloc_pct: float,
    base_increment: Decimal,
    base_min_size: Decimal = Decimal(0),
    quote_min_size: Decimal = Decimal(0),
) -> SizeResult:
    """qty = min(risk-based, allocation cap, 98% of cash), rounded DOWN."""
    stop_distance = entry_price - stop_price
    if stop_distance <= 0:
        return SizeResult(Decimal(0), "stop is not below entry")
    qty_risk = equity * risk_pct / stop_distance
    qty_cap = equity * max_alloc_pct / entry_price
    qty_cash = max(available_quote, 0.0) * 0.98 / entry_price
    qty = round_down(min(qty_risk, qty_cap, qty_cash), base_increment)
    if qty <= 0 or qty < base_min_size:
        return SizeResult(Decimal(0), f"size {qty} below minimum {base_min_size}", qty_risk, qty_cap, qty_cash)
    if qty * Decimal(str(entry_price)) < quote_min_size:
        return SizeResult(Decimal(0), f"order value below minimum {quote_min_size}", qty_risk, qty_cap, qty_cash)
    return SizeResult(qty, "", qty_risk, qty_cap, qty_cash)


def uk_day(ts: float) -> str:
    """UK calendar date (the daily loss limit resets at 00:00 UK time)."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(UK_TZ).strftime("%Y-%m-%d")


def daily_loss_limit_amount(day_start_equity: float, pct: float | None, fixed: float | None) -> float:
    if fixed is not None:
        return float(fixed)
    return day_start_equity * float(pct or 0.0)


def daily_limit_hit(day_start_equity: float, current_equity: float, limit_amount: float) -> bool:
    """Realised + unrealised P/L since 00:00 UK is current - start equity."""
    return limit_amount > 0 and (day_start_equity - current_equity) >= limit_amount


def slippage_ok(best_ask: float, last_close: float, max_gap_pct: float) -> bool:
    return last_close > 0 and abs(best_ask - last_close) / last_close <= max_gap_pct


@dataclass(frozen=True)
class DeskCheck:
    ok: bool
    reason: str = ""


def desk_check(open_positions: int, max_open: int, daily_limit_hit_: bool,
               paused: bool = False, stale_data: bool = False) -> DeskCheck:
    if paused:
        return DeskCheck(False, "desk paused")
    if daily_limit_hit_:
        return DeskCheck(False, "daily loss limit hit")
    if stale_data:
        return DeskCheck(False, "stale data")
    if open_positions >= max_open:
        return DeskCheck(False, f"max open positions {open_positions}/{max_open}")
    return DeskCheck(True)
