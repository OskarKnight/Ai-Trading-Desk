"""Market data from Coinbase's public Advanced Trade endpoints (no API key needed).

Facts checked against the current docs (Dec 2026):
* GET /api/v3/brokerage/market/products/{id}/candles
  params start/end (unix seconds), granularity (FIFTEEN_MINUTE), limit (max 350).
* Candles come back newest first, and the newest one can be the candle that is
  still open. `fetch_closed_candles` drops any candle whose close time is in the
  future, so the strategy only ever sees closed candles.
* GET /api/v3/brokerage/market/products/{id} gives base_increment,
  quote_increment, base_min_size, quote_min_size, is_disabled, trading_disabled,
  status.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from decimal import Decimal

import httpx

from app.db import Database
from app.strategy import CANDLE_SECONDS, Candle

log = logging.getLogger(__name__)

BASE_URL = "https://api.coinbase.com/api/v3/brokerage/market"
GRANULARITY = "FIFTEEN_MINUTE"
MAX_PER_REQUEST = 350


@dataclass(frozen=True)
class ProductInfo:
    product_id: str
    base_increment: Decimal
    quote_increment: Decimal
    base_min_size: Decimal
    quote_min_size: Decimal
    tradable: bool
    reason: str = ""
    price: float = 0.0

    @classmethod
    def from_api(cls, d: dict) -> "ProductInfo":
        problems = []
        if d.get("is_disabled"):
            problems.append("disabled")
        if d.get("trading_disabled"):
            problems.append("trading disabled")
        if d.get("cancel_only"):
            problems.append("cancel only")
        if d.get("view_only"):
            problems.append("view only")
        status = str(d.get("status", "online")).lower()
        if status not in ("online", ""):
            problems.append(f"status {status}")
        return cls(
            product_id=d["product_id"],
            base_increment=Decimal(d["base_increment"]),
            quote_increment=Decimal(d["quote_increment"]),
            base_min_size=Decimal(d.get("base_min_size") or "0"),
            quote_min_size=Decimal(d.get("quote_min_size") or "0"),
            tradable=not problems,
            reason=", ".join(problems),
            price=float(d.get("price") or 0),
        )


def _parse(rows: list[dict]) -> list[Candle]:
    out = [
        Candle(int(r["start"]), float(r["open"]), float(r["high"]), float(r["low"]),
               float(r["close"]), float(r["volume"]))
        for r in rows
        # Coinbase occasionally returns a bucket with empty price fields; skip it.
        if all(r.get(k) not in (None, "") for k in ("start", "open", "high", "low", "close"))
    ]
    out.sort(key=lambda c: c.start)
    return out


class MarketData:
    def __init__(self, db: Database | None = None, client: httpx.AsyncClient | None = None):
        self.db = db
        self.client = client or httpx.AsyncClient(timeout=20.0, headers={"User-Agent": "trading-desk/0.1"})
        self._sem = asyncio.Semaphore(4)  # stay well inside public rate limits

    async def close(self) -> None:
        await self.client.aclose()

    async def _get(self, path: str, params: dict | None = None) -> dict:
        async with self._sem:
            for attempt in range(4):
                try:
                    r = await self.client.get(f"{BASE_URL}{path}", params=params)
                    if r.status_code == 429:
                        await asyncio.sleep(1.0 + attempt)
                        continue
                    r.raise_for_status()
                    return r.json()
                except httpx.TransportError:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(1.0 + attempt)
            raise RuntimeError(f"Coinbase kept rate-limiting {path}")

    async def product(self, product_id: str) -> ProductInfo | None:
        try:
            return ProductInfo.from_api(await self._get(f"/products/{product_id}"))
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (400, 404):
                return None
            raise

    async def candles_range(self, product_id: str, start: int, end: int) -> list[Candle]:
        """All candles with start in [start, end), paginated, oldest first."""
        out: dict[int, Candle] = {}
        chunk = MAX_PER_REQUEST * CANDLE_SECONDS
        tasks = []
        s = start
        while s < end:
            e = min(s + chunk, end)
            tasks.append(self._get(
                f"/products/{product_id}/candles",
                {"start": str(s), "end": str(e - 1), "granularity": GRANULARITY, "limit": MAX_PER_REQUEST},
            ))
            s = e
        for res in await asyncio.gather(*tasks):
            for c in _parse(res.get("candles", [])):
                if start <= c.start < end:
                    out[c.start] = c
        return [out[k] for k in sorted(out)]

    async def fetch_closed_candles(self, product_id: str, count: int = MAX_PER_REQUEST - 1,
                                   now: float | None = None) -> list[Candle]:
        """The latest `count` CLOSED 15-minute candles, oldest first."""
        now = time.time() if now is None else now
        last_open = int(now) // CANDLE_SECONDS * CANDLE_SECONDS  # start of the still-open candle
        start = last_open - count * CANDLE_SECONDS
        candles = await self.candles_range(product_id, start, last_open)
        return [c for c in candles if c.close_time <= now]

    async def history(self, product_id: str, days: int, now: float | None = None) -> list[Candle]:
        """`days` of closed candles, using the SQLite cache for what it already has."""
        now = time.time() if now is None else now
        end = int(now) // CANDLE_SECONDS * CANDLE_SECONDS
        start = end - days * 86400
        if self.db is None:
            return await self.candles_range(product_id, start, end)
        cached = self.db.load_candles(product_id, GRANULARITY, start, end)
        have = {c.start for c in cached}
        expected = set(range(start, end, CANDLE_SECONDS))
        missing = sorted(expected - have)
        if missing:
            # Fetch from the first missing candle onward (cheap: at most 25 calls for 90 days).
            fresh = await self.candles_range(product_id, missing[0], end)
            self.db.save_candles(product_id, GRANULARITY, fresh)
            cached = self.db.load_candles(product_id, GRANULARITY, start, end)
        return cached


def find_gaps(candles: list[Candle]) -> int:
    """Number of missing 15-minute slots (Coinbase omits candles with no trades)."""
    return sum((b.start - a.start) // CANDLE_SECONDS - 1 for a, b in zip(candles, candles[1:]))


def resample(candles: list[Candle], factor: int) -> list[Candle]:
    """Combine 15-minute candles into longer ones (factor 4 = 1 hour, 16 = 4 hours).
    Buckets are aligned to UTC multiples of the new period; partial buckets are kept."""
    if factor <= 1:
        return list(candles)
    period = CANDLE_SECONDS * factor
    out: list[Candle] = []
    bucket: list[Candle] = []
    for c in candles:
        if bucket and c.start // period != bucket[0].start // period:
            out.append(_merge(bucket, period))
            bucket = []
        bucket.append(c)
    if bucket:
        out.append(_merge(bucket, period))
    return out


def _merge(b: list[Candle], period: int) -> Candle:
    return Candle(b[0].start // period * period, b[0].open, max(c.high for c in b),
                  min(c.low for c in b), b[-1].close, sum(c.volume for c in b))
