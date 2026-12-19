"""Team day desk: dip hunters vs momentum chasers (paper only)."""
import math

from app.rotation import TeamScanner
from app.strategy import DIP, MOMENTUM, Candle, TeamRules, compute_indicators, evaluate_team_entry
from scripts.paper_cycle import team_scores

T0 = 1_766_000_000 // 900 * 900


def series(closes, vol=1000.0):
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        out.append(Candle(T0 + i * 900, prev, max(prev, c) * 1.001, min(prev, c) * 0.999, c, vol))
        prev = c
    return out


def test_dip_entry_needs_big_drop_and_bounce():
    # 300 flat candles, then a steady 12% slide over 24h, then two up candles
    closes = [100.0] * 300 + [100 * (1 - 0.12 * i / 96) for i in range(1, 97)] + [88.3, 89.5]
    ind = compute_indicators(series(closes))
    t = len(ind) - 1
    d = evaluate_team_entry(ind, t, DIP)
    keys = {c.key: c.passed for c in d.conditions}
    assert keys["dip_24h"] is True
    rsi_prev, rsi_now = float(ind.rsi14[t - 1]), float(ind.rsi14[t])
    assert keys["dip_bounce"] == (rsi_prev <= 25 < rsi_now)
    # no dip on a flat coin
    flat = compute_indicators(series([100.0 + 0.01 * (i % 3) for i in range(400)]))
    assert not evaluate_team_entry(flat, len(flat) - 1, DIP).enter


def test_momentum_entry():
    closes = [100.0] * 396 + [101.0, 102.0, 103.0, 104.5]
    ind = compute_indicators(series(closes))
    d = evaluate_team_entry(ind, len(ind) - 1, MOMENTUM)
    assert d.enter, [(c.key, c.detail) for c in d.failed]
    assert not evaluate_team_entry(ind, len(ind) - 1, MOMENTUM, has_position=True).enter


def test_team_exits():
    r = TeamRules()
    assert r.exits(DIP) == (0.06, 0.04)
    assert r.exits(MOMENTUM) == (0.06, 0.03)


def _universe():
    n = 200
    out = {}
    moves = {"AAA": -0.15, "BBB": -0.10, "CCC": -0.06, "DDD": 0.0, "EEE": 0.02, "FFF": 0.03, "GGG": 0.05}
    for b, m in moves.items():
        closes = [100.0] * (n - 100) + [100 * (1 + m * i / 100) for i in range(1, 101)]
        out[b] = series(closes, vol=1000)
    return out


def test_pick_teams_splits_without_overlap():
    sc = TeamScanner(_universe())
    t = T0 + 200 * 900
    picks = sc.pick_teams(t, {})
    dip = [p["base"] for p in picks if p["team"] == "dip"]
    mom = [p["base"] for p in picks if p["team"] == "momentum"]
    assert dip == ["AAA", "BBB", "CCC"]
    assert mom[0] == "GGG" and len(mom) == 3
    assert not set(dip) & set(mom)
    assert [p["slot"] for p in picks] == list(range(6))


def test_pick_teams_keeps_held_and_current():
    sc = TeamScanner(_universe())
    t = T0 + 200 * 900
    picks = sc.pick_teams(t, {0: "DDD"}, {1: "CCC"})
    by = {p["slot"]: p["base"] for p in picks}
    assert by[0] == "DDD"           # in a trade: keeps its coin
    assert by[1] == "CCC"           # still a top-3 dip: stays put
    assert by[2] == "AAA"


def test_team_scores():
    tr = [
        {"ts": 1, "side": "BUY", "market": "SOL", "pnl": None, "reason": "entry (dip)"},
        {"ts": 2, "side": "SELL", "market": "SOL", "pnl": 0.5, "reason": "take profit (+6%)"},
        {"ts": 3, "side": "BUY", "market": "ETH", "pnl": None, "reason": "entry (momentum)"},
        {"ts": 4, "side": "SELL", "market": "ETH", "pnl": -0.3, "reason": "stop hit"},
        {"ts": 5, "side": "BUY", "market": "BTC", "pnl": None, "reason": "entry (momentum)"},
    ]
    s = team_scores(tr)
    assert s["dip"] == {"pnl": 0.5, "trades": 1, "wins": 1, "open": 0}
    assert s["momentum"]["trades"] == 1 and math.isclose(s["momentum"]["pnl"], -0.3) and s["momentum"]["open"] == 1
