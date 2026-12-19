"""Backtest picking the 6 coins fresh each UK day from every GBP market on
Coinbase, then day trading only those (flat by end of day).

Pick rules (use only the previous day's data, never today's):
  momentum: the 6 biggest gainers yesterday (with at least 20k GBP traded)
  volume:   the 6 most traded yesterday
  fixed:    BTC ETH SOL ADA LINK (today's set, for comparison)
Systems: D4 = our 15m trend rules, flat by night; D5 = just buy at 08:00 and
sell at 23:45 (pure 'ride today's winners').

Usage: python -m scripts.rotation_test [--days 90]
"""
from __future__ import annotations

import argparse
import asyncio
import time

import numpy as np

from app.data import MarketData
from app.db import Database
from scripts.daytrade_test import POT, group_days, trend_pullback_15m, uk

GBP = ["BTC", "ETH", "SOL", "DOT", "ADA", "ETC", "LTC", "FIL", "BCH", "ALGO", "DOGE", "AAVE", "LINK", "ATOM", "SHIB",
       "UNI", "XTZ", "CRV"]
FIXED = ["BTC", "ETH", "SOL", "ADA", "LINK"]
MIN_VOL = 20_000


async def load(days):
    md = MarketData(db=Database())
    try:
        out = {}
        for b in GBP:
            cs = await md.history(f"{b}-GBP", days + 2)
            if cs:
                out[b] = cs
            print(f"{b}: {len(cs)} candles", flush=True)
        return out
    finally:
        await md.close()


def day_open(day):
    return next((c for c in day if uk(c.start)[1] >= 480), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    a = ap.parse_args()
    data = asyncio.run(load(a.days + 3))
    days = {b: {uk(d[0].start)[0]: d for d in group_days(cs)} for b, cs in data.items()}
    all_days = sorted({k for v in days.values() for k in v})[-a.days - 1:]
    stats = {}  # (coin, day) -> (return, gbp volume)
    for b, dd in days.items():
        for k, d in dd.items():
            stats[(b, k)] = (d[-1].close / d[0].open - 1, sum(c.close * c.volume for c in d), len(d))
    picks = {"momentum": {}, "volume": {}, "fixed": {}}
    for prev, k in zip(all_days, all_days[1:]):
        cand = [(b, *stats[(b, prev)]) for b in data if (b, prev) in stats and stats[(b, prev)][2] >= 80]
        liquid = [c for c in cand if c[2] >= MIN_VOL]
        picks["momentum"][k] = [c[0] for c in sorted(liquid, key=lambda c: -c[1])[:6]]
        picks["volume"][k] = [c[0] for c in sorted(cand, key=lambda c: -c[2])[:6]]
        picks["fixed"][k] = FIXED
    d4 = {b: trend_pullback_15m(cs) for b, cs in data.items()}
    print(f"\nLast {a.days} days, GBP, 6 agents x {POT:g} = {6 * POT:g} pot, flat by end of each UK day")
    print(f"{'Pick rule':<10}{'System':<34}{'Trades':>7}{'Avg move':>9}{'Net @0.6%':>11}{'@0.25%':>9}{'@0%':>8}")
    for rule, pk in picks.items():
        for sname in ("D4 15m trend rules", "D5 buy 08:00, sell 23:45"):
            trades = []  # (agent slot, move)
            for k, coins in pk.items():
                for slot, b in enumerate(coins):
                    if sname.startswith("D4"):
                        trades += [(slot, x / en) for (ts, en, x) in d4[b] if uk(ts)[0] == k]
                    else:
                        d = days[b].get(k)
                        o = d and day_open(d)
                        if o:
                            trades.append((slot, d[-1].close / o.open))
            moves = np.array([m - 1 for _, m in trades]) if trades else np.zeros(0)
            def net(fee):
                eq = [POT] * 6
                for slot, m in trades:
                    eq[slot] *= m * (1 - fee) / (1 + fee)
                return sum(eq) - 6 * POT
            print(f"{rule:<10}{sname:<34}{len(trades):>7}{(moves.mean() if len(moves) else 0):>+9.2%}"
                  f"{net(0.006):>+11.2f}{net(0.0025):>+9.2f}{net(0.0):>+8.2f}")
    last = all_days[-1]
    print(f"\nPicks for {last}: momentum {picks['momentum'].get(last)}, volume {picks['volume'].get(last)}")


if __name__ == "__main__":
    main()
