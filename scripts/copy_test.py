"""Copy-the-top-traders test (paper, research only).

Replays the public trades of top Hyperliquid wallets at a £60 scale and asks
"what would we have made copying them?". Two versions per wallet:

  as-is    : copy every position change (longs, shorts, their leverage),
             scaled to £60 of their account value.
  buy-only : like our desks: long only, no leverage (cash can't go below 0),
             only the 18 coins our desks can trade on Coinbase GBP.

Both versions pay Coinbase's 0.6% taker fee on every trade and act DELAY
minutes after the leader's fill (at the close of the 5-minute candle that
holds fill time + DELAY), so we never get the leader's own price.

Fair selection: leaders are picked on the profit they made BEFORE the test
week (month P/L minus week P/L), then measured on the test week, which they
did not know about when picked. A second "hindsight" pick (last week's top
earners) is shown only to show how misleading a leaderboard is.

Run:  PYTHONPATH=. python -m scripts.copy_test [--out reports/copy_top_traders.txt]
Needs network access to api.hyperliquid.xyz and stats-data.hyperliquid.xyz.
USD amounts are treated as GBP after scaling (only ratios matter).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field

API = "https://api.hyperliquid.xyz/info"
LEADERBOARD = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
POT = 60.0
FEE = 0.006
DELAY_MIN = 5
DESK_COINS = {"BTC", "ETH", "SOL", "DOT", "ADA", "ETC", "LTC", "FIL", "BCH", "ALGO",
              "DOGE", "AAVE", "LINK", "ATOM", "kSHIB", "UNI", "XTZ", "CRV"}
MIN_ACCOUNT = 10_000      # USD; ignore tiny accounts
MIN_TURNOVER = 20         # month volume / account value: actively trading
MAX_FILLS = 9_900         # API keeps only the last 10,000 fills; more = bot/MM
CACHE = os.environ.get("COPY_CACHE", "/tmp/hl")


def post(body: dict, tries: int = 4):
    data = json.dumps(body).encode()
    for i in range(tries):
        try:
            req = urllib.request.Request(API, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def leaderboard() -> list[dict]:
    path = os.path.join(CACHE, "lb.json")
    if not os.path.exists(path) or time.time() - os.path.getmtime(path) > 6 * 3600:
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(LEADERBOARD, path)
    rows = json.load(open(path))["leaderboardRows"]
    out = []
    for x in rows:
        av = float(x["accountValue"])
        if av < MIN_ACCOUNT:
            continue
        w = {k: v for k, v in x["windowPerformances"]}
        week, month = float(w["week"]["pnl"]), float(w["month"]["pnl"])
        out.append({"addr": x["ethAddress"], "name": x.get("displayName"), "value": av,
                    "week_pnl": week, "prior_pnl": month - week,
                    "turnover": float(w["month"]["vlm"]) / av})
    return out


def fills(addr: str, start_ms: int, end_ms: int) -> list[dict]:
    path = os.path.join(CACHE, f"fills_{addr}_{start_ms}_{end_ms}.json")
    if os.path.exists(path):
        return json.load(open(path))
    got, t = [], start_ms
    while True:
        page = post({"type": "userFillsByTime", "user": addr, "startTime": t, "endTime": end_ms})
        if not page:
            break
        got.extend(page)
        if len(page) < 2000 or len(got) > MAX_FILLS:
            break
        t = page[-1]["time"] + 1
        time.sleep(0.3)
    seen, uniq = set(), []
    for f in sorted(got, key=lambda f: (f["time"], f.get("tid", 0))):
        key = (f.get("tid"), f["time"], f["coin"], f["sz"], f["px"])
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    os.makedirs(CACHE, exist_ok=True)
    json.dump(uniq, open(path, "w"))
    return uniq


_candles: dict[str, list] = {}


def candles(coin: str, start_ms: int, end_ms: int) -> list:
    if coin not in _candles:
        rows = post({"type": "candleSnapshot",
                     "req": {"coin": coin, "interval": "5m", "startTime": start_ms - 3600_000,
                             "endTime": end_ms}}) or []
        _candles[coin] = [(int(c["t"]), float(c["c"])) for c in rows]
        time.sleep(0.2)
    return _candles[coin]


def price_at(coin: str, t_ms: int, start_ms: int, end_ms: int) -> float | None:
    cs = candles(coin, start_ms, end_ms)
    if not cs:
        return None
    # close of the 5m candle that contains t (or the last one before it)
    lo, hi = 0, len(cs) - 1
    if t_ms < cs[0][0]:
        return cs[0][1]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cs[mid][0] <= t_ms:
            lo = mid
        else:
            hi = mid - 1
    return cs[lo][1]


def tradable(coin: str) -> bool:
    return not (coin.startswith("@") or "/" in coin or ":" in coin)


@dataclass
class Book:
    long_only: bool
    cash: float = POT
    pos: dict = field(default_factory=lambda: defaultdict(float))   # coin -> qty
    fees: float = 0.0
    trades: int = 0
    curve: list = field(default_factory=list)                       # (t, equity)
    wiped: bool = False                                             # liquidated: stays at £0

    def set_target(self, coin: str, qty: float, px: float):
        if self.wiped:
            return
        cur = self.pos[coin]
        d = qty - cur
        if self.long_only and d > 0:               # spot: can't spend cash we don't have
            afford = max(0.0, self.cash) / (px * (1 + FEE))
            d = min(d, afford)
        if abs(d * px) < 0.01:                     # below a penny: skip
            return
        fee = abs(d) * px * FEE
        self.cash -= d * px + fee
        self.fees += fee
        self.pos[coin] = cur + d
        self.trades += 1

    def equity(self, t, start, end) -> float:
        if self.wiped:
            return 0.0
        eq = self.cash + sum(q * price_at(c, t, start, end) for c, q in self.pos.items() if q)
        if eq <= 0:                    # a £60 account can't lose more than £60: liquidated
            self.wiped, self.cash, self.pos = True, 0.0, defaultdict(float)
            return 0.0
        return eq


def group_fills(fs):
    """Fills of one order arrive with the same millisecond and no reliable order."""
    groups = defaultdict(list)
    for f in fs:
        groups[(f["time"], f["coin"])].append(f)
    return sorted(groups.items())


def batch_result(group):
    """Position after a same-millisecond batch, and its average price.

    The batch's fills chain start -> end; the final position is the end that is
    not the start of another fill in the batch."""
    ends = [float(f["startPosition"]) + float(f["sz"]) * (1 if f["side"] == "B" else -1) for f in group]
    starts = [float(f["startPosition"]) for f in group]
    tol = 1e-9 + 1e-7 * max(abs(x) for x in ends + starts)
    final = None
    for e in ends:
        if not any(abs(e - s) <= tol for s in starts):
            final = e
            break
    if final is None:     # no clean chain: net the batch from its smallest-move start
        final = ends[-1]
    qty = sum(float(f["sz"]) for f in group)
    vwap = sum(float(f["sz"]) * float(f["px"]) for f in group) / qty if qty else float(group[-1]["px"])
    return final, vwap


def replay(w: dict, start: int, end: int, cut_times: list[int]) -> dict | None:
    raw = fills(w["addr"], start, end)
    if len(raw) > MAX_FILLS:
        return {"skip": f"{len(raw)}+ fills in a week (a bot or market maker; can't be copied)"}
    if not raw:
        return {"skip": "no trades in the test week"}
    fs = [f for f in raw if tradable(f["coin"])]
    if len(fs) < 0.7 * len(raw):
        return {"skip": "mostly trades stock, gold or spot contracts, not crypto"}
    # positions at the start of the week: startPosition of each coin's first fill,
    # and current open positions for coins they didn't touch this week.
    start_pos = {}
    for (t, coin), group in group_fills(fs):
        if coin in start_pos:
            continue
        ends = [float(f["startPosition"]) + float(f["sz"]) * (1 if f["side"] == "B" else -1) for f in group]
        tol = 1e-9 + 1e-7 * max(abs(x) for x in ends + [float(f["startPosition"]) for f in group])
        firsts = [float(f["startPosition"]) for f in group
                  if not any(abs(float(f["startPosition"]) - e) <= tol for e in ends)]
        start_pos[coin] = firsts[0] if firsts else float(group[0]["startPosition"])
    try:
        st = post({"type": "clearinghouseState", "user": w["addr"]})
        for p in st.get("assetPositions", []):
            c = p["position"]["coin"]
            if tradable(c):
                start_pos.setdefault(c, float(p["position"]["szi"]))
    except Exception:
        pass
    start_value = max(w["value"] - w["week_pnl"], w["value"] * 0.2)
    scale = POT / start_value
    books = {"as-is": Book(long_only=False), "buy-only": Book(long_only=True)}

    def apply(coin, their_pos, t, fill_px):
        # with no delay we get the leader's own price (calibration run)
        px = fill_px if (DELAY_MIN == 0 and fill_px) else price_at(coin, t, start, end)
        if px is None:
            return
        books["as-is"].set_target(coin, their_pos * scale, px)
        if coin in DESK_COINS:
            books["buy-only"].set_target(coin, max(0.0, their_pos) * scale, px)

    events = [(start, c, q, None) for c, q in start_pos.items() if q]
    for (t, coin), group in group_fills(fs):
        final, vwap = batch_result(group)
        events.append((t + DELAY_MIN * 60_000, coin, final, vwap))
    events.sort(key=lambda e: e[0])
    # collapse fills of the same order: only the last target per coin per 5m bucket matters
    if DELAY_MIN:
        collapsed = {}
        for e in events:
            collapsed[(e[0] // 300_000, e[1])] = e
        events = sorted(collapsed.values(), key=lambda e: e[0])
    cuts = sorted(cut_times)
    ci = 0
    for t, c, q, fpx in events:
        while ci < len(cuts) and cuts[ci] <= t:
            for b in books.values():
                b.curve.append((cuts[ci], b.equity(cuts[ci], start, end)))
            ci += 1
        if t <= end:
            apply(c, q, t, fpx)
            if not books["as-is"].long_only and books["as-is"].pos:
                books["as-is"].equity(t, start, end)      # liquidation check
    while ci < len(cuts):
        for b in books.values():
            b.curve.append((cuts[ci], b.equity(cuts[ci], start, end)))
        ci += 1
    out = {"fills": len(fs), "coins": len({f["coin"] for f in fs}),
           "their_week_pct": 100 * w["week_pnl"] / start_value}
    for k, b in books.items():
        eq = b.equity(end, start, end)
        out[k] = {"equity": eq, "fees": b.fees, "trades": b.trades, "curve": b.curve, "wiped": b.wiped,
                  "min": min([e for _, e in b.curve] + [eq])}
    return out


def pick(rows, key, n, start, end, cuts, label, log):
    chosen = []
    for w in sorted(rows, key=lambda r: r[key], reverse=True):
        if len(chosen) >= n:
            break
        if w["turnover"] < MIN_TURNOVER or w[key] <= 0:
            continue
        r = replay(w, start, end, cuts)
        tag = w["name"] or w["addr"][:10]
        if r is None or "skip" in r:
            log(f"  skipped {tag}: {r['skip'] if r else 'no data'}")
            continue
        chosen.append((w, r))
        log(f"  {label} #{len(chosen)} {tag}: they made {r['their_week_pct']:+.1f}%; "
            f"copy as-is £{r['as-is']['equity']:.2f}{' (wiped out)' if r['as-is']['wiped'] else ''}, "
            f"buy-only £{r['buy-only']['equity']:.2f}")
    return chosen


def main():
    global FEE, DELAY_MIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/copy_top_traders.txt")
    ap.add_argument("--json", default="reports/copy_top_traders.json")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--fee", type=float, default=FEE, help="fee per trade (0.006 = Coinbase taker)")
    ap.add_argument("--delay", type=int, default=DELAY_MIN, help="minutes behind the leader")
    ap.add_argument("--end", type=int, default=0, help="test week end, epoch ms (default: now)")
    ap.add_argument("--since", action="append", default=[],
                    help="extra cut points 'label=epoch_ms' (e.g. desk start times)")
    a = ap.parse_args()
    FEE, DELAY_MIN = a.fee, a.delay
    end = a.end or int(time.time() * 1000) - 10 * 60_000
    start = end - 7 * 86_400_000
    cuts = {"end": end}
    for s in a.since:
        k, v = s.split("=", 1)
        cuts[k] = int(v)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    rows = leaderboard()
    log(f"Copy-the-top-traders test, Hyperliquid public trades, £{POT:.0f} per leader")
    log(f"Test week (UTC): {time.strftime('%d %b %H:%M', time.gmtime(start/1000))} to "
        f"{time.strftime('%d %b %H:%M', time.gmtime(end/1000))}. Fees {FEE:.1%} per trade, "
        f"copying {DELAY_MIN} min after each of their trades.")
    log(f"Candidates: {len(rows)} accounts over ${MIN_ACCOUNT:,}; day traders = monthly volume "
        f"at least {MIN_TURNOVER}x their account.")
    result = {}
    for key, label, title in [("prior_pnl", "fair", "FAIR: top earners of the 3 weeks BEFORE the test week"),
                              ("week_pnl", "hindsight", "HINDSIGHT (cheating): top earners OF the test week")]:
        log()
        log(title)
        chosen = pick(rows, key, a.n, start, end, list(cuts.values()), label, log)
        result[label] = []
        for w, r in chosen:
            entry = {"name": w["name"] or w["addr"][:10], "addr": w["addr"],
                     "picked_on": w[key], "their_week_pct": r["their_week_pct"],
                     "fills": r["fills"]}
            for v in ("as-is", "buy-only"):
                curve = dict(r[v]["curve"])
                entry[v] = {"end": r[v]["equity"], "fees": r[v]["fees"], "trades": r[v]["trades"],
                            "wiped": r[v]["wiped"],
                            "low": r[v]["min"], **{f"at_{k}": curve.get(t) for k, t in cuts.items()}}
            result[label].append(entry)
        for v in ("as-is", "buy-only"):
            ends = [e[v]["end"] for e in result[label]]
            if ends:
                tot = sum(ends) - POT * len(ends)
                log(f"  {v:9s}: £{POT*len(ends):.0f} split over {len(ends)} leaders -> "
                    f"£{sum(ends):.2f} ({tot:+.2f}); winners {sum(e > POT for e in ends)}/{len(ends)}; "
                    f"fees £{sum(e[v]['fees'] for e in result[label]):.2f}")
    result["meta"] = {"start": start, "end": end, "cuts": cuts, "fee": FEE, "delay_min": DELAY_MIN}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    json.dump(result, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
