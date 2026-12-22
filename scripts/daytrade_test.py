"""Backtest simple day-trading systems: every position is closed by the end
of the UK day. Uses the 15-minute candles cached in data/desk.db.

Each coin trades its own 10-unit pot; every trade uses the whole pot. Results
are shown at Coinbase taker fees (0.6%/side), maker fees (0.25%) and zero fees.
Year 1 / Year 2 split like scripts/variants.py.

Usage: python -m scripts.daytrade_test [--quote USDC]
"""
from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from app.db import Database
from app.strategy import UK_TZ, StrategyParams, compute_indicators, evaluate_entry

POT = 10.0
COINS = ["BTC", "ETH", "SOL", "XRP", "ADA", "LINK"]


def uk(ts):
    d = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(UK_TZ)
    return d.strftime("%Y-%m-%d"), d.hour * 60 + d.minute


def group_days(cs):
    days = defaultdict(list)
    for c in cs:
        days[uk(c.start)[0]].append(c)
    return [days[k] for k in sorted(days)]


def _run_from(day, i, stop):
    """Buy at open of candle i, exit at stop or at the day's last close. Returns (entry, exit)."""
    entry = day[i].open
    for c in day[i:]:
        if c.low <= stop:
            return entry, min(stop, c.open)
    return entry, day[-1].close


def orb(days, trend_filter=False):
    """Opening-range breakout: range = 00:00-08:00 UK; buy the first 15m close above
    the range high after 08:00; stop at the range midpoint; flat at day end."""
    out, closes = [], []
    for day in days:
        rng = [c for c in day if uk(c.start)[1] < 480]
        rest = [i for i, c in enumerate(day) if uk(c.start)[1] >= 480]
        ok_trend = True
        if trend_filter and len(closes) >= 20:
            ema = closes[0]
            for x in closes[-60:]:
                ema = ema + (x - ema) * 2 / 21
            ok_trend = closes[-1] > ema
        if len(rng) >= 24 and rest and ok_trend:
            hi, lo = max(c.high for c in rng), min(c.low for c in rng)
            for i in rest[:-1]:
                if day[i].close > hi:
                    out.append((day[i].start, *_run_from(day, i + 1, (hi + lo) / 2)))
                    break
        closes.append(day[-1].close)
    return out


def gap_momentum(days, thresh=0.03):
    """If the previous UK day rose more than 3%, buy at 08:00, stop -2%, flat at day end."""
    out = []
    for prev, day in zip(days, days[1:]):
        if prev[-1].close / prev[0].open - 1 > thresh:
            idx = [i for i, c in enumerate(day) if uk(c.start)[1] >= 480]
            if idx:
                i = idx[0]
                out.append((day[i].start, *_run_from(day, i, day[i].open * 0.98)))
    return out


def trend_pullback_15m(cs):
    """The brief's 15m rules (+close>EMA50), but every trade closed by the end of the UK day."""
    p = StrategyParams(require_close_above_ema50=True)
    ind = compute_indicators(cs, 900)
    out, i, n = [], 300, len(cs)
    while i < n - 1:
        if evaluate_entry(ind, i, p).enter:
            d0 = uk(cs[i + 1].start)[0]
            entry = cs[i + 1].open
            stop = entry - 2 * float(ind.atr14[i])
            j, exit_ = i + 1, None
            while j < n:
                c = cs[j]
                if uk(c.start)[0] != d0:
                    exit_ = cs[j - 1].close; break
                if c.low <= stop:
                    exit_ = min(stop, c.open); break
                if ind.close[j] < ind.ema50[j] and j + 1 < n and uk(cs[j + 1].start)[0] == d0:
                    exit_ = cs[j + 1].open; j += 1; break
                j += 1
            if exit_ is None:
                break
            out.append((cs[i + 1].start, entry, exit_))
            i = j
        i += 1
    return out


SYSTEMS = [
    ("D1 opening-range breakout", lambda cs, days: orb(days)),
    ("D2 D1 + daily uptrend filter", lambda cs, days: orb(days, True)),
    ("D3 after a +3% day, buy 08:00", lambda cs, days: gap_momentum(days)),
    ("D4 15m trend rules, flat by night", lambda cs, days: trend_pullback_15m(cs)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quote", default="USDC")
    a = ap.parse_args()
    db = Database()
    end = int(time.time())
    y2, y1 = end - 365 * 86400, end - 730 * 86400
    data = {}
    for b in COINS:
        cs = db.load_candles(f"{b}-{a.quote}", "FIFTEEN_MINUTE", y1 - 10 * 86400, end)
        if cs:
            data[b] = (cs, group_days(cs))
    trades = {name: [(b, t) for b, (cs, days) in data.items() for t in fn(cs, days)] for name, fn in SYSTEMS}
    pot = POT * len(data)
    for pname, s, e in [("Year 1", y1, y2), ("Year 2 (held out)", y2, end)]:
        print(f"\n{pname}: {a.quote}, {len(data)} coins x {POT:g} = {pot:g} pot, every trade closed by end of UK day")
        print(f"{'System':<36}{'Trades':>7}{'Win%':>6}{'Avg move':>9}{'Net @0.6%':>11}{'@0.19%':>9}{'@0.09%':>9}{'@0%':>8}")
        for name, _ in SYSTEMS:
            ts = [(b, t) for b, t in trades[name] if s <= t[0] < e]
            moves = np.array([x / en - 1 for _, (_, en, x) in ts]) if ts else np.zeros(0)
            def net(fee):
                eq = {b: POT for b in data}
                for (b, (_, en, x)) in ts:
                    eq[b] *= (x / en) * (1 - fee) / (1 + fee)
                return sum(eq.values()) - pot
            win = (moves * 1 > 0.012).mean() if len(moves) else 0
            print(f"{name:<36}{len(ts):>7}{win:>6.0%}{(moves.mean() if len(moves) else 0):>+9.2%}"
                  f"{net(0.006):>+11.2f}{net(0.0019):>+9.2f}{net(0.0009):>+9.2f}{net(0.0):>+8.2f}")
    print("\nWin% = trades whose price move beat the 1.2% round-trip taker fee.")
    print("Fee columns: Coinbase 0.6% a side; Revolut X 0.09% taker + 0.10% spread/slippage (0.19%); Revolut X fee alone; none.")


if __name__ == "__main__":
    main()
