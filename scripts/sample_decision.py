"""Print strategy decisions for a saved candle file (oldest first JSON list).

Usage: python -m scripts.sample_decision tests/fixtures/btc_gbp_15m.json BTC
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from app.strategy import Candle, StrategyParams, compute_indicators, evaluate_entry, format_decision, should_exit


def main(path: str, market: str) -> None:
    candles = [Candle(**row) for row in json.loads(Path(path).read_text())]
    ind = compute_indicators(candles)
    p = StrategyParams()
    t = len(ind) - 1
    print(f"{len(candles)} closed candles. Latest decision:\n")
    print(format_decision(market, evaluate_entry(ind, t, p)))
    print(f"\nRule exit (close < EMA50) would fire: {should_exit(ind, t)}")
    print(f"ATR14 {ind.atr14[t]:.2f} -> stop if entered at close: {ind.close[t] - p.atr_stop_mult * ind.atr14[t]:,.2f}")
    print("\nLast 4 candles:")
    for i in range(t - 3, t + 1):
        print("  " + format_decision(market, evaluate_entry(ind, i, p)))
    signals = [i for i in range(200, len(ind)) if evaluate_entry(ind, i, p).enter]
    print(f"\nEntry signals in the {len(ind) - 200} candles after EMA200 warm-up: {len(signals)}")
    for i in signals:
        print("  " + format_decision(market, evaluate_entry(ind, i, p)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "BTC")
