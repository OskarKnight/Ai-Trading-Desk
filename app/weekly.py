"""The week in review: for each UK day, the 3 best and 3 worst 4-hour moves
across all coins, what each agent did, and an honest recap of what the desk
caught, missed and dodged (with the real reason it stayed out)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone

from app.data import resample
from app.review import BLOCKER, main_blocker
from app.strategy import CANDLE_SECONDS, MIN_CANDLES, Candle, Indicators, StrategyParams, compute_indicators, evaluate_entry
from app.strategy import DIP, MOMENTUM, UK_TZ, evaluate_team_entry


def day_bounds(day: str) -> tuple[int, int]:
    d = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UK_TZ)
    n = (d + timedelta(days=1)).replace(tzinfo=UK_TZ)
    return int(d.timestamp()), int(n.timestamp())


def uk_day(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(UK_TZ).strftime("%Y-%m-%d")


def day_label(day: str) -> str:
    return datetime.strptime(day, "%Y-%m-%d").strftime("%a %d %b")


def window_label(start: int, period: int) -> str:
    fmt = "%H" if period >= 3600 else "%H:%M"
    f = lambda ts: datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(UK_TZ).strftime(fmt)
    end = f(start + period)
    return f"{f(start)}–{'24' if end == '00' else '24:00' if end == '00:00' else end}"


def _pct(x: float) -> str:
    return f"{x:+.1f}%".replace("-", "−")


class Holdings:
    """When each agent held a position, rebuilt from the trade list."""

    def __init__(self, trades: list[dict]):
        self.spans: dict[str, list[list[int | None]]] = {}
        for t in sorted(trades, key=lambda r: (r["ts"], r.get("id", 0))):
            spans = self.spans.setdefault(t["market"], [])
            if t["side"] == "BUY":
                spans.append([t["ts"], None])
            elif spans and spans[-1][1] is None:
                spans[-1][1] = t["ts"]

    def held(self, base: str, a: int, b: int) -> bool:
        """True if a position in base was open at any point in [a, b)."""
        for s, e in self.spans.get(base, []):
            if s < b and (e is None or e > a):
                return True
        return False


def prepare(candles: dict[str, list[Candle]], now: int, factor: int) -> dict[str, tuple[list[Candle], Indicators]]:
    out = {}
    for base, cs in candles.items():
        if not cs:
            continue
        bars = resample(cs[-(MIN_CANDLES + 100 + 60) * factor:], factor, now=now)
        if len(bars) < MIN_CANDLES:
            continue
        out[base] = (bars, compute_indicators(bars, CANDLE_SECONDS * factor))
    return out


def day_stats(prepared: dict, day: str, now: int, factor: int, params: StrategyParams, trades: list[dict],
              hold: Holdings | None = None, fee_rate: float = 0.006) -> dict | None:
    period = CANDLE_SECONDS * factor
    ds, de = day_bounds(day)
    hold = hold or Holdings(trades)
    moves, agents = [], {}
    day_trades = [t for t in trades if ds <= t["ts"] < de]
    for base, (bars, ind) in prepared.items():
        idx = [i for i, b in enumerate(bars) if ds <= b.start < de and b.start + period <= now]
        if not idx:
            continue
        blockers = Counter()
        signals = 0
        for i in idx:
            if params is None:  # team desk: a signal for either team counts
                ok = any(evaluate_team_entry(ind, i, tm).enter for tm in (DIP, MOMENTUM))
                k = None if ok else "no_team_signal"
            else:
                k = main_blocker(evaluate_entry(ind, i, params))
            if k is None:
                signals += 1
            else:
                blockers[k] += 1
            b = bars[i]
            moves.append({"base": base, "pct": (b.close / b.open - 1) * 100, "start": b.start,
                          "window": window_label(b.start, period), "i": i})
        first, last = bars[idx[0]], bars[idx[-1]]
        mine = [m for m in moves if m["base"] == base]
        best = max(mine, key=lambda m: m["pct"])
        worst = min(mine, key=lambda m: m["pct"])
        acts = []
        for t in [t for t in day_trades if t["market"] == base]:
            if t["side"] == "BUY":
                acts.append(f"bought at {t['price']:.6g}")
            else:
                acts.append(f"sold at {t['price']:.6g} ({t.get('reason') or 'exit'}), P/L {t['pnl']:+.2f}")
        if acts:
            did = "; ".join(acts).capitalize()
        elif hold.held(base, ds, de):
            did = "Held the position all day"
        elif signals:
            did = (f"Got {signals} entry signal(s) but wasn't on the desk then (the desk was full, "
                   f"or the GBP market was too thin to pick it)")
        else:
            k = blockers.most_common(1)[0][0]
            did = f"Stayed out: {BLOCKER.get(k, k)}"
        agents[base] = {"change": (last.close / first.open - 1) * 100, "best": _strip(best), "worst": _strip(worst),
                        "did": did, "bars": len(idx)}
    if not moves:
        return None
    best3 = sorted(moves, key=lambda m: -m["pct"])[:3]
    worst3 = sorted(moves, key=lambda m: m["pct"])[:3]
    realised = sum(t["pnl"] or 0 for t in day_trades if t["side"] == "SELL")
    notes = _honest_notes(prepared, best3[0], worst3[0], hold, params, period, fee_rate)
    trade_txt = (f"{len(day_trades)} paper trade(s), realised {realised:+.2f}" if day_trades else "no trades")
    text = (f"{day_label(day)}: Best {', '.join(_mv(m) for m in best3)}. "
            f"Worst {', '.join(_mv(m) for m in worst3)}. Desk: {trade_txt}.")
    return {"day": day, "label": day_label(day), "best": [_strip(m) for m in best3],
            "worst": [_strip(m) for m in worst3], "trades": len(day_trades), "realised": realised,
            "complete": de <= now, "agents": agents, "notes": notes, "text": text}


def _strip(m: dict) -> dict:
    return {"base": m["base"], "pct": round(m["pct"], 2), "window": m["window"]}


def _mv(m: dict) -> str:
    return f"{m['base']} {_pct(m['pct'])} ({m['window']})"


def _honest_notes(prepared, best, worst, hold: Holdings, params, period, fee_rate: float) -> list[dict]:
    """What we caught, missed and dodged, with the true reason."""
    notes = []
    hurdle = 2 * fee_rate * 100
    if 0 < best["pct"] < hurdle and not hold.held(best["base"], best["start"], best["start"] + period):
        notes.append({"agent": best["base"], "line": f"Biggest 4h move was only {best['base']} {_pct(best['pct'])} "
                                                     f"({best['window']}). That's under our {hurdle:.1f}% fee round "
                                                     f"trip, so there was nothing worth catching."})
    elif best["pct"] > 0:
        b = best["base"]
        if hold.held(b, best["start"], best["start"] + period):
            notes.append({"agent": b, "line": f"Caught it: we were holding {b} for its {_pct(best['pct'])} run "
                                              f"({best['window']})."})
        else:
            if params is None:  # team day desk: dip hunters and momentum chasers
                why = ("no team signal before it: it wasn't an 8% dip turning up, and it hadn't already "
                       "risen 3% in an hour")
            else:
                bars, ind = prepared[b]
                d = evaluate_entry(ind, best["i"] - 1, params)  # the decision just before the move
                k = main_blocker(d)
                why = BLOCKER.get(k, k) if k else "the signal fired but the desk was full or blocked"
            notes.append({"agent": b, "line": f"Missed {b} {_pct(best['pct'])} ({best['window']}). Honest reason: "
                                              f"{why}. That's the rules working as designed, but it's still a "
                                              f"move we didn't get."})
    if worst["pct"] < 0:
        b = worst["base"]
        if hold.held(b, worst["start"], worst["start"] + period):
            notes.append({"agent": b, "line": f"Took the hit: we were holding {b} through its "
                                              f"{_pct(worst['pct'])} drop ({worst['window']})."})
        else:
            notes.append({"agent": b, "line": f"Dodged {b} {_pct(worst['pct'])} ({worst['window']}): we were in cash."})
    return notes


def week_summary(candles: dict[str, list[Candle]], trades: list[dict], first_day: str, now: int, factor: int,
                 params: StrategyParams, fee_rate: float = 0.006) -> dict:
    """Up to 7 UK days from first_day (YYYY-MM-DD), oldest first."""
    prepared = prepare(candles, now, factor)
    hold = Holdings(trades)
    days = []
    d = first_day
    last = uk_day(now)
    while d <= last:
        days.append(d)
        d = (datetime.strptime(d, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    days = days[:7]
    out = []
    for day in days:
        s = day_stats(prepared, day, now, factor, params, trades, hold, fee_rate)
        if s is not None:
            out.append(s)
    return {"first_day": first_day, "days": out}
