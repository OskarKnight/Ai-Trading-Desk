"""Load config.yaml and .env.

The app ALWAYS starts in paper mode. `env_mode` only records whether .env asks
for live; live trading additionally needs the owner to type the confirmation
phrase in the dashboard at runtime (that state is never persisted).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.strategy import StrategyParams

ROOT = Path(__file__).resolve().parent.parent
LIVE_CONFIRM_PHRASE = "I UNDERSTAND THIS USES REAL MONEY"
ALLOWED_QUOTES = ("GBP", "USDC")
TIMEFRAMES = {"15m": 1, "1h": 4, "4h": 16}


@dataclass(frozen=True)
class Config:
    quote: str = "GBP"
    markets: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP", "ADA", "LINK")
    timeframe: str = "15m"
    risk_pct: float = 0.01
    max_alloc_pct: float = 0.20
    max_open_positions: int = 2
    daily_loss_limit_pct: float | None = 0.03
    daily_loss_limit_fixed: float | None = None
    adx_threshold: float = 20.0
    rsi_trigger: float = 45.0
    atr_stop_mult: float = 2.0
    session_filter: bool = False
    require_close_above_ema50: bool = False
    exit_rule: str = "close_below_ema50"
    require_ema200: bool = True
    require_adx_rising: bool = True
    fee_rate_taker: float = 0.006
    slippage_guard_pct: float = 0.005
    paper_slippage_pct: float = 0.0005
    paper_starting_equity: float = 1000.0
    flat_by_day_end: bool = False  # day trading: sell everything at 23:45 UK, no entries after 23:00
    rotate_daily: bool = False  # pick the 6 most-traded GBP coins each UK day (paper runs only)
    hungry: bool = False  # money-hungry desk: all 6 agents trade every up-tick on the busiest movers, filters off
    teams: bool = False  # day desk: slots 1-3 hunt dips (coins at their lows), 4-6 chase the fastest risers
    dashboard_style: str = "matrix"  # or "floor" (day-trading desk look)
    agent_budget: float = 0.0  # >0: each agent trades only its own pot (budget + its realised P/L)
    env_mode: str = "paper"
    secrets: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def strategy(self) -> StrategyParams:
        return StrategyParams(
            adx_threshold=self.adx_threshold,
            rsi_trigger=self.rsi_trigger,
            atr_stop_mult=self.atr_stop_mult,
            session_filter=self.session_filter,
            require_close_above_ema50=self.require_close_above_ema50,
            exit_rule=self.exit_rule,
            require_ema200=self.require_ema200,
            require_adx_rising=self.require_adx_rising,
        )

    @property
    def candle_factor(self) -> int:
        """Strategy candle length in 15-minute candles."""
        return TIMEFRAMES[self.timeframe]

    def product_id(self, base: str) -> str:
        return f"{base}-{self.quote}"

    @property
    def live_allowed_by_env(self) -> bool:
        return self.env_mode == "live"


def _validate(raw: dict[str, Any]) -> None:
    quote = str(raw.get("quote", "GBP")).upper()
    if quote not in ALLOWED_QUOTES:
        raise ValueError(f"quote must be one of {ALLOWED_QUOTES}, got {quote}")
    if str(raw.get("timeframe", "15m")) not in TIMEFRAMES:
        raise ValueError(f"timeframe must be one of {list(TIMEFRAMES)}")
    if raw.get("exit_rule", "close_below_ema50") not in ("close_below_ema50", "ema20_below_ema50"):
        raise ValueError("exit_rule must be close_below_ema50 or ema20_below_ema50")
    for key in ("risk_pct", "max_alloc_pct", "fee_rate_taker", "slippage_guard_pct"):
        if key in raw and not (0 <= float(raw[key]) < 1):
            raise ValueError(f"{key} must be a fraction between 0 and 1")
    if float(raw.get("risk_pct", 0.01)) > 0.05:
        raise ValueError("risk_pct above 5% per trade is refused")


def load_config(path: Path | None = None, env_path: Path | None = None) -> Config:
    from dotenv import dotenv_values

    path = path or ROOT / "config.yaml"
    raw: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    _validate(raw)

    env_file = env_path or ROOT / ".env"
    env = {k: v for k, v in dotenv_values(env_file).items() if v} if env_file.exists() else {}
    for k in ("MODE", "COINBASE_API_KEY", "COINBASE_API_SECRET", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        if os.environ.get(k):
            env[k] = os.environ[k]

    known = set(Config.__dataclass_fields__) - {"env_mode", "secrets"}
    kwargs = {k: v for k, v in raw.items() if k in known}
    if "markets" in kwargs:
        kwargs["markets"] = tuple(str(m).upper() for m in kwargs["markets"])
    if "quote" in kwargs:
        kwargs["quote"] = str(kwargs["quote"]).upper()
    mode = str(env.get("MODE", "paper")).strip().lower()
    return Config(**kwargs, env_mode="live" if mode == "live" else "paper", secrets=env)
