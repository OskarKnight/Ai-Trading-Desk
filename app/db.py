"""SQLite storage: candles (cache), trades, decisions, daily equity."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

from app.strategy import Candle

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "desk.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    product_id TEXT NOT NULL,
    granularity TEXT NOT NULL,
    start INTEGER NOT NULL,
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
    volume REAL NOT NULL,
    PRIMARY KEY (product_id, granularity, start)
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    mode TEXT NOT NULL,
    market TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    price REAL NOT NULL,
    fee REAL NOT NULL,
    pnl REAL,
    reason TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    market TEXT NOT NULL,
    action TEXT NOT NULL,
    line TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    market TEXT PRIMARY KEY,
    product_id TEXT NOT NULL,
    qty TEXT NOT NULL,
    entry_price REAL NOT NULL,
    entry_ts INTEGER NOT NULL,
    entry_fee REAL NOT NULL,
    stop REAL NOT NULL,
    stop_order_id TEXT
);
CREATE TABLE IF NOT EXISTS chat (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    agent TEXT NOT NULL,
    action TEXT NOT NULL,
    line TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_equity (
    day TEXT PRIMARY KEY,          -- UK date, YYYY-MM-DD
    start_equity REAL NOT NULL
);
"""


class Database:
    def __init__(self, path: Path | str = DEFAULT_DB):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    # ---------------------------------------------------------------- candles
    def save_candles(self, product_id: str, granularity: str, candles: Iterable[Candle]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?)",
            [(product_id, granularity, c.start, c.open, c.high, c.low, c.close, c.volume) for c in candles],
        )
        self.conn.commit()

    def load_candles(self, product_id: str, granularity: str, start: int, end: int) -> list[Candle]:
        """Candles with start in [start, end), oldest first."""
        rows = self.conn.execute(
            "SELECT start, open, high, low, close, volume FROM candles "
            "WHERE product_id=? AND granularity=? AND start>=? AND start<? ORDER BY start",
            (product_id, granularity, start, end),
        ).fetchall()
        return [Candle(*tuple(r)) for r in rows]

    # ----------------------------------------------------------------- trades
    def add_trade(self, ts: int, mode: str, market: str, side: str, qty: float, price: float,
                  fee: float, pnl: float | None = None, reason: str = "") -> None:
        self.conn.execute(
            "INSERT INTO trades (ts, mode, market, side, qty, price, fee, pnl, reason) VALUES (?,?,?,?,?,?,?,?,?)",
            (ts, mode, market, side, qty, price, fee, pnl, reason),
        )
        self.conn.commit()

    def trades(self, limit: int = 500) -> Sequence[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM trades ORDER BY ts DESC, id DESC LIMIT ?", (limit,)).fetchall()

    # -------------------------------------------------------------- decisions
    def add_decision(self, ts: int, market: str, action: str, line: str) -> None:
        self.conn.execute(
            "INSERT INTO decisions (ts, market, action, line) VALUES (?,?,?,?)", (ts, market, action, line)
        )
        self.conn.commit()

    def decisions(self, market: str | None = None, limit: int = 200) -> Sequence[sqlite3.Row]:
        if market:
            return self.conn.execute(
                "SELECT * FROM decisions WHERE market=? ORDER BY id DESC LIMIT ?", (market, limit)
            ).fetchall()
        return self.conn.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    # ------------------------------------------------------------------- chat
    def add_chat(self, ts: int, agent: str, action: str, line: str) -> None:
        self.conn.execute("INSERT INTO chat (ts, agent, action, line) VALUES (?,?,?,?)", (ts, agent, action, line))
        self.conn.commit()

    def chat(self, since: int = 0, limit: int = 5000) -> list[dict]:
        """Chat lines with ts >= since, oldest first."""
        rows = self.conn.execute(
            "SELECT ts, agent, action, line FROM (SELECT * FROM chat WHERE ts>=? ORDER BY id DESC LIMIT ?) "
            "ORDER BY id", (since, limit)).fetchall()
        return [dict(r) for r in rows]

    # ----------------------------------------------------------- daily equity
    def day_start_equity(self, day: str) -> float | None:
        row = self.conn.execute("SELECT start_equity FROM daily_equity WHERE day=?", (day,)).fetchone()
        return None if row is None else float(row[0])

    def set_day_start_equity(self, day: str, equity: float) -> None:
        self.conn.execute("INSERT OR IGNORE INTO daily_equity VALUES (?,?)", (day, equity))
        self.conn.commit()

    # ------------------------------------------------------------- key/value
    def get_state(self, key: str) -> dict | None:
        row = self.conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def set_state(self, key: str, value: dict) -> None:
        self.conn.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(value)))
        self.conn.commit()

    # -------------------------------------------------------------- positions
    def save_position(self, market: str, product_id: str, qty: str, entry_price: float, entry_ts: int,
                      entry_fee: float, stop: float, stop_order_id: str | None) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO positions VALUES (?,?,?,?,?,?,?,?)",
            (market, product_id, qty, entry_price, entry_ts, entry_fee, stop, stop_order_id),
        )
        self.conn.commit()

    def delete_position(self, market: str) -> None:
        self.conn.execute("DELETE FROM positions WHERE market=?", (market,))
        self.conn.commit()

    def positions(self) -> dict[str, sqlite3.Row]:
        return {r["market"]: r for r in self.conn.execute("SELECT * FROM positions").fetchall()}
