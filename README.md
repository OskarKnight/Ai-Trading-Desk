# 6-Agent Crypto Trading Desk (Coinbase)

> Work in progress. Built in stages; this README is completed in stage 7.
> This is a tool for executing the owner's own rules. It is not financial advice,
> and past backtest results do not guarantee future returns.

## Read this first

- **Coinbase in the UK is spot trading only.** No leverage, no shorting for UK retail.
  The agents are **long-only**: they buy when the entry rules fire and sell back to
  cash on exit.
- **Fees matter a lot on 15-minute trades.** The backtester uses your real fee tier.
  If the backtest is not clearly profitable after fees, the app says so plainly.
- **The app always starts in PAPER mode.** Live trading needs `MODE=live` in `.env`
  *and* typing `I UNDERSTAND THIS USES REAL MONEY` in the dashboard each run.
- **API key setup (on Coinbase):** create a Coinbase Developer Platform (CDP) API key
  for Advanced Trade with **View + Trade only, never Transfer/Withdraw**, add an IP
  allowlist with your home IP, and put the key in `.env` (see `.env.example`).

## Strategy (summary)

15-minute candles, evaluated only on closed candles. Long entry when close > EMA200,
EMA20 > EMA50, ADX14 > 20 and rising, and RSI14 crosses above 45. Exit when close <
EMA50 or the exchange-side stop (entry − 2×ATR14) is hit. Max 2 positions across the desk.

## Development

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest
python -m scripts.sample_decision tests/fixtures/btc_gbp_15m.json BTC
```
