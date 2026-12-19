"""Daily coin rotation: each UK day the 6 agents trade the 6 GBP coins that
were traded most (in GBP) on the previous UK day. Uses only yesterday's data."""
from __future__ import annotations

from app.strategy import Candle
from app.weekly import day_bounds

# Every crypto with a GBP market on Coinbase (checked 19 Dec 2026), stablecoins left out.
GBP_UNIVERSE = ["BTC", "ETH", "SOL", "DOT", "ADA", "ETC", "LTC", "FIL", "BCH", "ALGO", "DOGE", "AAVE", "LINK",
                "ATOM", "SHIB", "UNI", "XTZ", "CRV"]
MIN_CANDLES_YESTERDAY = 80  # of 96: skip markets that barely traded


def yesterday(day: str) -> tuple[int, int]:
    s, _ = day_bounds(day)
    return s - 86400 + 3600 * 3, s  # tolerant of the clock change: any day ending at s


def pick_coins(candles: dict[str, list[Candle]], day: str, n: int = 6) -> list[dict]:
    """[{base, volume_gbp, change_pct}] for the n most traded coins on the day before `day`."""
    ds, _ = day_bounds(day)
    from app.weekly import uk_day
    prev = uk_day(ds - 1)
    ps, pe = day_bounds(prev)
    rows = []
    for b, cs in candles.items():
        y = [c for c in cs if ps <= c.start < pe]
        if len(y) < MIN_CANDLES_YESTERDAY:
            continue
        rows.append({"base": b, "volume_gbp": sum(c.close * c.volume for c in y),
                     "change_pct": (y[-1].close / y[0].open - 1) * 100})
    rows.sort(key=lambda r: -r["volume_gbp"])
    return rows[:n]


MIN_GBP_24H = 10_000  # skip coins with too little trading to fill orders sensibly
LOOKBACK = 3600       # "moving the most" = biggest rise over the last hour


class MoverScanner:
    """Every step, rank the GBP coins by how much they rose over the last hour.
    Agents holding a position keep their coin; free agents move to the top movers."""

    def __init__(self, candles: dict[str, list[Candle]]):
        self.candles = candles
        self.idx = {b: {c.start: i for i, c in enumerate(cs)} for b, cs in candles.items()}

    def ranked(self, t: int) -> list[dict]:
        rows = []
        for b, cs in self.candles.items():
            ix = self.idx[b]
            last, first = ix.get(t - 900), ix.get(t - LOOKBACK)
            if last is None or first is None:
                continue
            day = [cs[i] for i in range(max(0, last - 95), last + 1) if cs[i].start >= t - 86400]
            vol = sum(c.close * c.volume for c in day)
            if len(day) < 60 or vol < MIN_GBP_24H:
                continue
            rows.append({"base": b, "move_pct": (cs[last].close / cs[first].open - 1) * 100, "volume_gbp": vol})
        rows.sort(key=lambda r: -r["move_pct"])
        return rows

    def pick(self, t: int, held: list[str], n: int = 6) -> list[dict]:
        ranked = self.ranked(t)
        by = {r["base"]: r for r in ranked}
        out = [by.get(b, {"base": b, "move_pct": 0.0, "volume_gbp": 0.0, "held": True}) | {"held": True} for b in held]
        for r in ranked:
            if len(out) >= n:
                break
            if r["base"] not in held:
                out.append(r)
        return out
