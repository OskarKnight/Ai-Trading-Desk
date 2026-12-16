# Starship Trading Desk

Six AI agents, one per coin (BTC, ETH, SOL, XRP, ADA, LINK), trading long-only on
Coinbase with shared risk limits, a backtester, and an animated neon starship
dashboard where each agent is a hero walking between themed rooms.

> **Paper trading only for now.** This is a tool for executing the owner's own rules.
> It is not financial advice, and past backtest results do not guarantee future returns.

## Read this first

- **Coinbase in the UK is spot trading only.** No leverage, no shorting. The agents are
  long-only: they buy when the entry rules fire and sell back to cash on exit.
- **Fees matter a lot.** At a 0.6% taker fee, every round trip costs 1.2%.
- **The backtest does not show a profitable strategy.** See [Backtest results](#backtest-results).
- **The app always starts in PAPER mode.** The live Coinbase broker isn't built yet, and
  when it is, live trading will need `MODE=live` in `.env` *and* typing
  `I UNDERSTAND THIS USES REAL MONEY` in the dashboard on every run.
- **API keys (later):** create a Coinbase Developer Platform key with **View + Trade only,
  never Transfer/Withdraw**, add an IP allowlist, and keep it only in `.env` (never commit it).

## Run it

Needs Python 3.11+.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.main
```

Open http://localhost:8000. The computer must stay on for the agents to trade. Paper
mode starts with 50 virtual GBP (`paper_starting_equity` in `config.yaml`).

## The rules (config.yaml)

Evaluated only on **closed 4-hour candles** (built from Coinbase 15-minute candles).

**Enter long** when all are true: close > EMA200, close > EMA50, EMA20 > EMA50,
ADX14 > 20 and rising, RSI14 crosses above 45, no open position in that coin, and the
desk checks pass.

**Exit** when close < EMA50, or when the exchange-side stop-limit at
`entry − 2 × ATR14` is hit.

**Desk risk:** 1% equity risk per trade, max 20% of equity per position, max 2 open
positions, 3% daily loss limit (resets 00:00 UK), 0.5% slippage guard, stale-data guard,
kill switch, close-all, and restart reconciliation so a position is never left without a stop.

XRP-GBP isn't listed on Coinbase, so XRP shows as offline with `quote: GBP`. Use
`quote: USDC` to trade all six.

## Backtest results

Two years of Coinbase data, £50 start, 0.6% fee per side. Year 1 was used to choose
the rules and year 2 was held out. Coins fell 37% and 55% over those years.

| Rules | Year 1 | Year 2 (held out) |
|---|---|---|
| Original brief (15m, no close > EMA50) | −30.6% | −29.0% |
| + close > EMA50 at entry, 15m | −14.9% | −14.8% |
| Same on 1h candles | −10.9% | −5.0% |
| **Same on 4h candles (in use)** | **−1.9%** | **−0.6%** |

None made money out of sample. The 4h rules lose least, mostly by staying in cash.
Full tables are in `reports/`. Rerun with:

```
python -m app.backtest --days 90 --equity 50
python -m scripts.variants
```

## Project layout

```
app/
  indicators.py   EMA, RSI, ATR, ADX (Wilder), tested against TA-Lib
  strategy.py     pure rule functions shared by agents and backtester
  risk.py         sizing, daily limit, desk checks
  agent.py        one agent per coin
  desk.py         scheduler, kill switch, reconciliation
  broker/         Broker interface + PaperBroker (CoinbaseBroker comes later)
  data.py         Coinbase public candles + SQLite cache
  backtest.py     desk backtester
  main.py         FastAPI app + WebSocket
web/index.html    the starship dashboard (no build step)
scripts/          replay, rule variants, snapshot builder
tests/            pytest suite
```

## Development

```
pip install -r requirements-dev.txt
pytest
python -m scripts.replay --days 30          # run the real agents over recent history
python -m scripts.build_snapshot            # dashboard with frozen data, for sharing
```

## Notifications (optional)

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` to get messages for entries,
exits, stops, the daily limit and errors. Create a bot with @BotFather on Telegram, send it
a message, then read your chat id from `https://api.telegram.org/bot<TOKEN>/getUpdates`.
