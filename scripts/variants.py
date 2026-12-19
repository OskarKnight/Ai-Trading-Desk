"""Backtest a small, fixed set of rule variants on two years of candles.

Year 1 is used to pick a variant; year 2 is held out as a fair check.
Usage: python -m scripts.variants [--quote USDC] [--equity 50] [--fee 0.006]
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import time

from app.backtest import run_backtest
from app.config import load_config
from app.data import MarketData, resample
from app.db import Database

import os
LOOSE = [
    ("V5 current 4h rules", 16, {"require_close_above_ema50": True}),
    ("L1 V5 without EMA200", 16, {"require_close_above_ema50": True, "require_ema200": False}),
    ("L2 L1 + ADX>15", 16, {"require_close_above_ema50": True, "require_ema200": False, "adx_threshold": 15}),
    ("L3 L1, ADX rising not needed", 16, {"require_close_above_ema50": True, "require_ema200": False, "require_adx_rising": False}),
    ("L4 L3 + ADX>15, RSI 50", 16, {"require_close_above_ema50": True, "require_ema200": False, "require_adx_rising": False, "adx_threshold": 15, "rsi_trigger": 50}),
    ("L5 V5, ADX rising not needed", 16, {"require_close_above_ema50": True, "require_adx_rising": False}),
    ("L6 L1 on 1h candles", 4, {"require_close_above_ema50": True, "require_ema200": False}),
]
VARIANTS = LOOSE if os.environ.get("LOOSE") else [
    # name, candle factor (x 15 min), strategy overrides
    ("V0 brief rules, 15m", 1, {}),
    ("V1 +close>EMA50 entry, 15m", 1, {"require_close_above_ema50": True}),
    ("V2 V1 + slow exit, 15m", 1, {"require_close_above_ema50": True, "exit_rule": "ema20_below_ema50"}),
    ("V3 +close>EMA50 entry, 1h", 4, {"require_close_above_ema50": True}),
    ("V4 V3 + slow exit, 1h", 4, {"require_close_above_ema50": True, "exit_rule": "ema20_below_ema50"}),
    ("V5 +close>EMA50 entry, 4h", 16, {"require_close_above_ema50": True}),
    ("V6 V5 + slow exit, 4h", 16, {"require_close_above_ema50": True, "exit_rule": "ema20_below_ema50"}),
]


async def load(cfg, days: int):
    md = MarketData(db=Database())
    try:
        products, candles = {}, {}
        for base in cfg.markets:
            info = await md.product(cfg.product_id(base))
            if info is None or not info.tradable:
                print(f"{base}: unavailable")
                continue
            products[base] = info
            candles[base] = await md.history(cfg.product_id(base), days)
            print(f"{base}: {len(candles[base])} candles", flush=True)
        return products, candles
    finally:
        await md.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quote", default="USDC")
    ap.add_argument("--equity", type=float, default=50.0)
    ap.add_argument("--fee", type=float, default=None)
    args = ap.parse_args()
    cfg = dataclasses.replace(load_config(), quote=args.quote)
    fee = cfg.fee_rate_taker if args.fee is None else args.fee
    products, raw = asyncio.run(load(cfg, 730 + 60))
    now = int(time.time()) // 900 * 900
    y2_start, y1_start = now - 365 * 86400, now - 730 * 86400
    periods = [("Year 1 (choose)", y1_start, y2_start), ("Year 2 (held out)", y2_start, None)]

    for pname, start, end in periods:
        bh = []
        for m, cs in raw.items():
            sel = [c for c in cs if c.start >= start and (end is None or c.start < end)]
            if sel:
                bh.append(sel[-1].close / sel[0].open - 1)
        print(f"\n{pname}: avg buy-and-hold across coins {sum(bh) / len(bh):+.1%}, fee {fee:.2%}/side")
        print(f"{'Variant':<30}{'Trades':>7}{'Win%':>6}{'PF':>6}{'Net %':>8}{'Fees %':>8}{'MaxDD %':>9}{'Net@0fee %':>11}")
        for name, factor, over in VARIANTS:
            params = dataclasses.replace(cfg.strategy, **over)
            cands = {m: resample(cs, factor) for m, cs in raw.items()}
            row = []
            for f in (fee, 0.0):
                r = run_backtest(
                    cands, products, params, args.equity, f, cfg.risk_pct, cfg.max_alloc_pct,
                    cfg.max_open_positions, cfg.daily_loss_limit_pct, None, cfg.paper_slippage_pct,
                    trade_from_ts=start, trade_until_ts=end, candle_seconds=900 * factor,
                )
                row.append(r)
            r, r0 = row
            pf = f"{r.desk.profit_factor:.2f}" if r.desk.profit_factor is not None else "-"
            print(
                f"{name:<30}{r.desk.trades:>7}{r.desk.win_rate:>6.0%}{pf:>6}"
                f"{r.end_equity / args.equity - 1:>+8.1%}{r.desk.fees / args.equity:>8.1%}"
                f"{r.desk.max_drawdown / args.equity:>9.1%}{r0.end_equity / args.equity - 1:>+11.1%}",
                flush=True,
            )


if __name__ == "__main__":
    main()
