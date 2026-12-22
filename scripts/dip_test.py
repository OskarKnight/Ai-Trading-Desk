"""Backtest 'buy the dip' and 'chase the movers' day trading across every GBP
coin on Coinbase, rescanning every 15 minutes.

Each team has 3 agents with a 10-unit pot each. Every 15 minutes the team
scans all liquid GBP coins (at least 10k GBP traded in the last 24h) and free
agents buy the best candidates. Signals use only closed candles; the buy is
at the next candle's open. Exits: take profit, stop loss, or the end of the
UK day (23:45); no new buys from 23:00.

Dip rules (coins at their lows):
  B1  among coins down 3%+ over 24h, buy when 15m RSI14 crosses back above 30; +2.5% / -2.5%
  B2  buy the coins down 5%+ over 24h straight away (biggest drop first);   +2.5% / -2.5%
  B3  B1 with a wider target and stop;                                     +4%   / -3%
  B4  price within 0.5% of its 24h low and RSI14 under 30, buy straight away; +2.5% / -2.5%
  B5  down 8%+ over 24h, buy when RSI14 crosses back above 25;            +6%   / -4%  (paper desk)
Momentum rules (fastest risers):
  M1  the biggest 1h riser (up 1.5%+) straight away;                       +2.5% / -2.5%
  M2  the biggest 1h riser (up 1.5%+), 15m close above EMA20;              +4%   / -3%
  M3  up 3%+ in the last hour and above EMA20;                             +6%   / -3%  (paper desk)
Money-hungry desk (6 agents, no day-end sell-off, no filters):
  H1  the 6 coins moving most this hour; buy any 15m candle that closes higher; +1.5% / -1%

Fee columns: Coinbase 0.6% a side; Revolut X 0.09% taker plus 0.10% for spread/slippage
(0.19% a side); Revolut X fee alone (0.09%); no fees.

Usage: python -m scripts.dip_test [--days 90]
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass

import numpy as np

from app import indicators
from app.data import MarketData
from app.db import Database
from scripts.daytrade_test import POT, uk

GBP = ["BTC", "ETH", "SOL", "DOT", "ADA", "ETC", "LTC", "FIL", "BCH", "ALGO", "DOGE", "AAVE", "LINK", "ATOM", "SHIB",
       "UNI", "XTZ", "CRV"]
MIN_GBP_24H = 10_000
SLOTS = 3
STEP = 900


@dataclass
class Rule:
    name: str
    kind: str        # "dip" or "mom"
    tp: float
    sl: float
    signal: str      # which entry test
    slots: int = SLOTS
    flat: bool = True  # sell everything by 23:45 UK


RULES = [
    Rule("B1 down 3%+, RSI back above 30", "dip", 0.025, 0.025, "rsi_cross"),
    Rule("B2 down 5%+, buy straight away", "dip", 0.025, 0.025, "drop5"),
    Rule("B3 B1 with +4% / -3%", "dip", 0.04, 0.03, "rsi_cross"),
    Rule("B4 at 24h low, RSI under 30", "dip", 0.025, 0.025, "at_low"),
    Rule("B5 down 8%+, RSI back above 25, +6/-4", "dip", 0.06, 0.04, "deep_dip"),
    Rule("M1 top 1h riser, straight away", "mom", 0.025, 0.025, "riser"),
    Rule("M2 top 1h riser over EMA20, +4/-3", "mom", 0.04, 0.03, "riser_ema"),
    Rule("M3 up 3%+ in 1h over EMA20, +6/-3", "mom", 0.06, 0.03, "riser3_ema"),
    Rule("H1 hungry: any up-close, top-6 movers", "hungry", 0.015, 0.01, "hungry", slots=6, flat=False),
]
FEES = [("Net @0.6%", 0.006), ("@0.19%", 0.0019), ("@0.09%", 0.0009), ("@0%", 0.0)]


async def load(days):
    md = MarketData(db=Database())
    try:
        out = {}
        for b in GBP:
            cs = await md.history(f"{b}-GBP", days + 2)
            if cs:
                out[b] = cs
        return out
    finally:
        await md.close()


class Coin:
    def __init__(self, cs):
        self.cs = cs
        self.t = np.array([c.start for c in cs])
        self.o = np.array([c.open for c in cs]); self.h = np.array([c.high for c in cs])
        self.l = np.array([c.low for c in cs]); self.c = np.array([c.close for c in cs])
        self.gbp = self.c * np.array([c.volume for c in cs])
        self.rsi = indicators.rsi(self.c, 14)
        self.ema20 = indicators.ema(self.c, 20)
        self.ix = {int(t): i for i, t in enumerate(self.t)}

    def stats(self, t):
        """Numbers from candles that closed before t (the last one started at t-900)."""
        i = self.ix.get(t - STEP)
        if i is None or i < 100:
            return None
        lo = int(np.searchsorted(self.t, t - 86400))
        if i - lo < 60:
            return None
        vol = float(self.gbp[lo:i + 1].sum())
        if vol < MIN_GBP_24H:
            return None
        j = self.ix.get(t - 3600)
        return {
            "i": i,
            "chg24": self.c[i] / self.o[lo] - 1,
            "chg1h": (self.c[i] / self.o[j] - 1) if j is not None else 0.0,
            "off_low": self.c[i] / self.l[lo:i + 1].min() - 1,
            "rsi": self.rsi[i], "rsi_prev": self.rsi[i - 1],
            "above_ema20": self.c[i] > self.ema20[i],
            "up_close": self.c[i] > self.c[i - 1],
        }


def candidates(rule, coins, t):
    rows = []
    if rule.signal == "hungry":
        st = [(abs(s["chg1h"]), b, s) for b, co in coins.items() if (s := co.stats(t)) is not None]
        st.sort(key=lambda x: -x[0])
        return [b for _, b, s in st[:6] if s["up_close"]]
    for b, co in coins.items():
        s = co.stats(t)
        if s is None:
            continue
        g = rule.signal
        if g == "rsi_cross" and s["chg24"] <= -0.03 and s["rsi_prev"] <= 30 < s["rsi"]:
            rows.append((s["chg24"], b))
        elif g == "drop5" and s["chg24"] <= -0.05:
            rows.append((s["chg24"], b))
        elif g == "at_low" and s["off_low"] <= 0.005 and s["rsi"] < 30:
            rows.append((s["chg24"], b))
        elif g == "deep_dip" and s["chg24"] <= -0.08 and s["rsi_prev"] <= 25 < s["rsi"]:
            rows.append((s["chg24"], b))
        elif g == "riser3_ema" and s["chg1h"] >= 0.03 and s["above_ema20"]:
            rows.append((-s["chg1h"], b))
        elif g == "riser" and s["chg1h"] >= 0.015:
            rows.append((-s["chg1h"], b))
        elif g == "riser_ema" and s["chg1h"] >= 0.015 and s["above_ema20"]:
            rows.append((-s["chg1h"], b))
    rows.sort()
    return [b for _, b in rows]


def simulate(rule, coins, steps):
    """Returns list of (slot, gross move) per closed trade."""
    open_ = {}   # slot -> (coin, entry, day)
    trades = []
    for t in steps:
        day, mins = uk(t)
        for slot, (b, entry, d0) in list(open_.items()):
            co = coins[b]
            i = co.ix.get(t)
            if i is None:
                continue
            tp, sl = entry * (1 + rule.tp), entry * (1 - rule.sl)
            ex = None
            if rule.flat and (uk(t)[0] != d0 or mins >= 23 * 60 + 45):
                ex = co.o[i]
            elif co.l[i] <= sl:                      # stop first when both are hit: the cautious read
                ex = min(sl, co.o[i])
            elif co.h[i] >= tp:
                ex = max(tp, co.o[i])
            if ex is not None:
                trades.append((slot, ex / entry))
                del open_[slot]
        if rule.flat and (mins >= 23 * 60 or mins < 0):
            continue
        free = [s for s in range(rule.slots) if s not in open_]
        if not free:
            continue
        held = {v[0] for v in open_.values()}
        for b in candidates(rule, coins, t):
            if not free:
                break
            if b in held:
                continue
            i = coins[b].ix.get(t)
            if i is None:
                continue
            open_[free.pop(0)] = (b, coins[b].o[i], day)
            held.add(b)
    return trades


def net(trades, fee, slots=SLOTS):
    eq = [POT] * slots
    for slot, m in trades:
        eq[slot] *= m * (1 - fee) / (1 + fee)
    return sum(eq) - slots * POT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    a = ap.parse_args()
    data = asyncio.run(load(a.days + 2))
    coins = {b: Coin(cs) for b, cs in data.items()}
    end = max(int(co.t[-1]) for co in coins.values())
    steps = range(end - a.days * 86400, end + 1, STEP)
    first = {b: co.c[co.ix.get(int(steps[0]), 0)] for b, co in coins.items()}
    mkt = np.mean([co.c[-1] / first[b] - 1 for b, co in coins.items()])
    print(f"Last {a.days} days, all {len(coins)} GBP coins, rescan every 15 min, 3 agents x {POT:g} = "
          f"{SLOTS * POT:g} per team, flat by 23:45 UK. Average coin moved {mkt:+.1%} over the period.")
    print("Pot: 30 per team for B/M rules (3 agents x 10); 60 for H1 (6 agents x 10).")
    print(f"{'Rule':<40}{'Trades':>7}{'Win%':>6}{'Avg move':>9}" + "".join(f"{n:>11}" for n, _ in FEES))
    for r in RULES:
        tr = simulate(r, coins, steps)
        mv = np.array([m - 1 for _, m in tr]) if tr else np.zeros(1)
        win = (mv > 0).mean() if tr else 0
        print(f"{r.name:<40}{len(tr):>7}{win:>6.0%}{mv.mean():>+9.2%}"
              + "".join(f"{net(tr, f, r.slots):>+11.2f}" for _, f in FEES), flush=True)


if __name__ == "__main__":
    main()
