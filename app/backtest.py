"""Desk backtester.

Runs the exact same rule functions as the live agents (app.strategy and
app.risk) over historical 15-minute candles for all markets at once, so the
desk-level limits (max open positions, shared cash, daily loss limit) apply.

Fill model (same as PaperBroker):
* Signal on candle t's close -> market buy at candle t+1's open + slippage, taker fee.
* Stop = fill - atr_stop_mult x ATR14[t]. Exchange-side stop-limit sell,
  limit = stop x (1 - 0.5%). Triggers when a candle's low <= stop. If the candle
  opens below the stop (a gap), it fills at the open, as long as the open is still
  at or above the limit. Below the limit, the order rests until the price
  comes back up to the limit.
* Rule exit on candle t's close -> market sell at candle t+1's open - slippage.

Usage:
  python -m app.backtest --days 90 --equity 50
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path

from app import risk
from app.config import Config, load_config
from app.data import MarketData, ProductInfo, find_gaps, resample
from app.db import Database
from app.strategy import (
    Candle,
    StrategyParams,
    compute_indicators,
    evaluate_entry,
    should_exit,
    stop_limit_price,
    stop_price,
)

STOP_LIMIT_BUFFER = 0.005


@dataclass
class RoundTrip:
    market: str
    entry_ts: int
    exit_ts: int
    qty: float
    entry_price: float
    exit_price: float
    fees: float
    pnl: float  # net, after both fees
    exit_reason: str


@dataclass
class _Pos:
    qty: float
    entry_price: float
    entry_ts: int
    entry_fee: float
    stop: float
    limit: float
    triggered: bool = False


@dataclass
class MarketStats:
    market: str
    trades: int = 0
    wins: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float | None = None
    max_drawdown: float = 0.0
    net_pnl: float = 0.0
    fees: float = 0.0
    gross_pnl: float = 0.0  # before fees
    buy_and_hold_pct: float = 0.0
    signals_skipped: int = 0
    unavailable: str = ""


@dataclass
class BacktestResult:
    start_equity: float
    end_equity: float
    fee_rate: float
    days: int
    desk: MarketStats
    markets: list[MarketStats]
    equity_curve: list[tuple[int, float]] = field(default_factory=list)
    trades: list[RoundTrip] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _stats(market: str, trips: list[RoundTrip]) -> MarketStats:
    s = MarketStats(market=market, trades=len(trips))
    if not trips:
        return s
    wins = [t.pnl for t in trips if t.pnl > 0]
    losses = [t.pnl for t in trips if t.pnl <= 0]
    s.wins = len(wins)
    s.win_rate = len(wins) / len(trips)
    s.avg_win = sum(wins) / len(wins) if wins else 0.0
    s.avg_loss = sum(losses) / len(losses) if losses else 0.0
    gl = -sum(losses)
    s.profit_factor = (sum(wins) / gl) if gl > 0 else None
    s.net_pnl = sum(t.pnl for t in trips)
    s.fees = sum(t.fees for t in trips)
    s.gross_pnl = s.net_pnl + s.fees
    peak = cum = 0.0
    for t in sorted(trips, key=lambda x: x.exit_ts):
        cum += t.pnl
        peak = max(peak, cum)
        s.max_drawdown = max(s.max_drawdown, peak - cum)
    return s


def run_backtest(
    candles: dict[str, list[Candle]],
    products: dict[str, ProductInfo],
    params: StrategyParams,
    start_equity: float,
    fee_rate: float,
    risk_pct: float,
    max_alloc_pct: float,
    max_open: int,
    daily_loss_pct: float | None,
    daily_loss_fixed: float | None = None,
    slippage: float = 0.0005,
    trade_from_ts: int | None = None,
    trade_until_ts: int | None = None,
    candle_seconds: int = 900,
) -> BacktestResult:
    """Simulate the whole desk. `candles` should include warm-up history; trading
    starts at `trade_from_ts` (default: once every indicator has warmed up)."""
    inds = {m: compute_indicators(cs, candle_seconds) for m, cs in candles.items() if cs}
    index = {m: {int(ts): i for i, ts in enumerate(ind.start)} for m, ind in inds.items()}
    all_ts = sorted({ts for idx in index.values() for ts in idx})

    cash = start_equity
    positions: dict[str, _Pos] = {}
    pending_entry: dict[str, int] = {}  # market -> signal candle index
    pending_exit: set[str] = set()
    last_close: dict[str, float] = {}
    trips: list[RoundTrip] = []
    curve: list[tuple[int, float]] = []
    skipped: dict[str, int] = {m: 0 for m in inds}
    day = ""
    day_start_eq = start_equity

    def equity() -> float:
        return cash + sum(p.qty * last_close.get(m, p.entry_price) for m, p in positions.items())

    def close_pos(m: str, ts: int, price: float, reason: str) -> None:
        nonlocal cash
        p = positions.pop(m)
        fee = p.qty * price * fee_rate
        cash += p.qty * price - fee
        pnl = p.qty * (price - p.entry_price) - p.entry_fee - fee
        trips.append(RoundTrip(m, p.entry_ts, ts, p.qty, p.entry_price, price, p.entry_fee + fee, pnl, reason))

    if trade_until_ts is not None:
        all_ts = [t for t in all_ts if t < trade_until_ts]
    for ts in all_ts:
        d = risk.uk_day(ts)
        if d != day:
            day, day_start_eq = d, equity()
        for m, ind in inds.items():
            i = index[m].get(ts)
            if i is None:
                continue
            o, h, l, c = ind.open[i], ind.high[i], ind.low[i], ind.close[i]

            # 1. orders queued at the previous close fill at this open
            if m in pending_exit:
                pending_exit.discard(m)
                if m in positions:
                    close_pos(m, ts, o * (1 - slippage), "rule exit (close < EMA50)")
            if m in pending_entry:
                t_sig = pending_entry.pop(m)
                fill = o * (1 + slippage)
                try:
                    stop = stop_price(fill, float(ind.atr14[t_sig]), params.atr_stop_mult)
                except ValueError:
                    stop = math.nan
                prod = products[m]
                eq = equity()
                size = risk.position_size(
                    eq, cash / (1 + fee_rate), fill, stop, risk_pct, max_alloc_pct,
                    prod.base_increment, prod.base_min_size, prod.quote_min_size,
                ) if not math.isnan(stop) else risk.SizeResult(Decimal(0), "bad stop")
                if size.qty > 0:
                    qty = float(size.qty)
                    fee = qty * fill * fee_rate
                    cash -= qty * fill + fee
                    positions[m] = _Pos(qty, fill, ts, fee, stop, stop_limit_price(stop, STOP_LIMIT_BUFFER))
                else:
                    skipped[m] += 1

            # 2. exchange-side stop-limit during this candle
            p = positions.get(m)
            if p is not None:
                if not p.triggered and l <= p.stop:
                    p.triggered = True
                    trigger_px = min(o, p.stop)  # gap down -> triggers at the open
                    if trigger_px >= p.limit:
                        close_pos(m, ts, trigger_px * (1 - slippage), "stop hit")
                elif p.triggered and h >= p.limit:
                    close_pos(m, ts, max(o, p.limit), "stop hit (late limit fill)")

            last_close[m] = c

        # 3. decisions on this candle's close (after every market has updated)
        eq = equity()
        limit_amt = risk.daily_loss_limit_amount(day_start_eq, daily_loss_pct, daily_loss_fixed)
        limit_hit = risk.daily_limit_hit(day_start_eq, eq, limit_amt)
        for m, ind in inds.items():
            i = index[m].get(ts)
            if i is None or i < 1:
                continue
            if trade_from_ts is not None and ts < trade_from_ts:
                continue
            if m in positions:
                if not positions[m].triggered and should_exit(ind, i, params):
                    pending_exit.add(m)
                continue
            if m in pending_entry:
                continue
            busy = len(positions) + len(pending_entry)
            chk = risk.desk_check(busy, max_open, limit_hit)
            dec = evaluate_entry(ind, i, params, has_position=False, desk_ok=chk.ok, desk_reason=chk.reason)
            if dec.enter:
                pending_entry[m] = i
            elif all(c.passed for c in dec.conditions if c.key != "desk"):
                skipped[m] += 1  # a real signal blocked by a desk limit
        curve.append((ts, round(eq, 6)))

    # close anything still open at the last close, so P/L is comparable
    for m in list(positions):
        close_pos(m, all_ts[-1], last_close[m], "end of test (marked at last close)")

    per_market = []
    for m in candles:
        if m not in inds:
            per_market.append(MarketStats(market=m, unavailable="no data"))
            continue
        s = _stats(m, [t for t in trips if t.market == m])
        cs = candles[m]
        first = next((x for x in cs if trade_from_ts is None or x.start >= trade_from_ts), cs[0])
        s.buy_and_hold_pct = (cs[-1].close / first.open - 1) if first.open else 0.0
        s.signals_skipped = skipped.get(m, 0)
        per_market.append(s)
    desk = _stats("DESK", trips)
    peak = start_equity
    desk.max_drawdown = 0.0
    for _, e in curve:
        peak = max(peak, e)
        desk.max_drawdown = max(desk.max_drawdown, peak - e)
    end_eq = cash
    return BacktestResult(
        start_equity=start_equity, end_equity=end_eq, fee_rate=fee_rate,
        days=0, desk=desk, markets=per_market, equity_curve=curve, trades=trips,
    )


def format_report(r: BacktestResult, quote: str) -> str:
    sym = "£" if quote == "GBP" else ""
    lines = [
        f"Backtest: {r.days} days, start equity {sym}{r.start_equity:,.2f}, taker fee {r.fee_rate:.2%} per side",
        "",
        f"{'Market':<7}{'Trades':>7}{'Win%':>7}{'AvgWin':>9}{'AvgLoss':>9}{'PF':>6}{'MaxDD':>9}"
        f"{'Gross':>9}{'Fees':>8}{'Net':>9}{'B&H':>8}",
    ]
    for s in r.markets + [r.desk]:
        if s.unavailable:
            lines.append(f"{s.market:<7}  UNAVAILABLE: {s.unavailable}")
            continue
        pf = f"{s.profit_factor:.2f}" if s.profit_factor is not None else "-"
        bh = f"{s.buy_and_hold_pct:+.1%}" if s.market != "DESK" else ""
        flag = "  << LOSES MONEY AFTER FEES" if s.trades and s.net_pnl < 0 else ""
        lines.append(
            f"{s.market:<7}{s.trades:>7}{s.win_rate:>7.0%}{s.avg_win:>9.2f}{s.avg_loss:>9.2f}{pf:>6}"
            f"{s.max_drawdown:>9.2f}{s.gross_pnl:>9.2f}{s.fees:>8.2f}{s.net_pnl:>9.2f}{bh:>8}{flag}"
        )
    pct = r.end_equity / r.start_equity - 1
    lines += ["", f"Desk end equity {sym}{r.end_equity:,.2f} ({pct:+.2%}) after {sym}{r.desk.fees:,.2f} fees."]
    if r.desk.net_pnl < 0:
        lines.append("VERDICT: the strategy LOST money after fees over this period.")
    elif r.desk.profit_factor is not None and r.desk.profit_factor < 1.3:
        lines.append("VERDICT: barely profitable after fees; not clearly profitable.")
    else:
        lines.append("VERDICT: profitable after fees over this period (past results do not guarantee future returns).")
    lines += r.notes
    return "\n".join(lines)


async def backtest_from_coinbase(cfg: Config, days: int, equity: float, fee_rate: float,
                                 db: Database | None = None, params: StrategyParams | None = None,
                                 candle_factor: int | None = None) -> BacktestResult:
    factor = cfg.candle_factor if candle_factor is None else candle_factor
    md = MarketData(db=db)
    try:
        warmup_days = 300 * factor * 900 // 86400 + 3  # >= 300 strategy candles for EMA200 warm-up
        products: dict[str, ProductInfo] = {}
        candles: dict[str, list[Candle]] = {}
        notes = []
        for base in cfg.markets:
            pid = cfg.product_id(base)
            info = await md.product(pid)
            if info is None or not info.tradable:
                notes.append(f"{base}: {pid} UNAVAILABLE ({'not listed' if info is None else info.reason})")
                candles[base] = []
                continue
            products[base] = info
            cs = await md.history(pid, days + warmup_days)
            gaps = find_gaps(cs)
            if gaps:
                notes.append(f"{base}: {gaps} empty 15-minute slots (no trades), skipped")
            candles[base] = resample(cs, factor)
    finally:
        await md.close()
    all_starts = [c.start for cs in candles.values() for c in cs]
    trade_from = (max(all_starts) // 86400 * 86400) - days * 86400 if all_starts else None
    r = run_backtest(
        candles, products, params or cfg.strategy, equity, fee_rate, cfg.risk_pct, cfg.max_alloc_pct,
        cfg.max_open_positions, cfg.daily_loss_limit_pct, cfg.daily_loss_limit_fixed,
        cfg.paper_slippage_pct, trade_from_ts=trade_from, candle_seconds=900 * factor,
    )
    r.days = days
    r.notes = notes
    return r


def result_to_json(r: BacktestResult) -> dict:
    d = asdict(r)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest the desk on Coinbase candles")
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--equity", type=float, default=None)
    ap.add_argument("--fee", type=float, default=None, help="taker fee per side, e.g. 0.006")
    ap.add_argument("--json", type=Path, default=None, help="also write results as JSON")
    args = ap.parse_args()
    cfg = load_config()
    fee = cfg.fee_rate_taker if args.fee is None else args.fee
    equity = cfg.paper_starting_equity if args.equity is None else args.equity
    r = asyncio.run(backtest_from_coinbase(cfg, args.days, equity, fee, db=Database()))
    print(format_report(r, cfg.quote))
    if args.json:
        args.json.write_text(json.dumps(result_to_json(r)))


if __name__ == "__main__":
    main()
