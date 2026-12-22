"""Honest trade reviews, in plain English.

When an agent buys, it states its case and a second agent grades the setup.
When it sells, both say whether it was actually a good trade once fees are
counted. Nothing here changes a trading decision: the rules in strategy.py
decide; this only tells the truth about how good the decision looks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.strategy import EntryDecision, StrategyParams
from app.strategy import _fmt as fp

# Who reviews whom. Each agent gets a second opinion from a different desk.
REVIEWER = {"BTC": "ETH", "ETH": "BTC", "SOL": "ADA", "ADA": "SOL", "XRP": "LINK", "LINK": "SOL"}

# Entry checks in plain English: what it means when the check FAILS.
BLOCKER = {
    "trend": "price is under its 200 EMA (long-term downtrend)",
    "above_ema50": "price is under its 50 EMA",
    "ema_stack": "the 20 EMA is under the 50 EMA (short-term trend is down)",
    "adx_level": "the trend is too weak (ADX under the threshold)",
    "adx_rising": "trend strength is fading (ADX falling)",
    "rsi_cross": "no dip-and-bounce signal (RSI didn't cross back up)",
    "no_position": "already holding",
    "desk": "desk limits",
    "session": "outside UK trading hours",
    "dip_24h": "it isn't down enough over 24h to count as a dip",
    "dip_bounce": "still falling, no sign of a bounce yet (RSI)",
    "mom_1h": "it isn't rising fast enough this hour",
    "mom_ema20": "price is under its 20 EMA",
    "no_team_signal": "no dip-bounce or momentum signal",
}
# And what it means when the check PASSES, for the checklist.
PLAIN = {
    "trend": "Long-term uptrend (price above 200 EMA)",
    "above_ema50": "Price above its 50 EMA",
    "ema_stack": "Short-term trend up (20 EMA above 50 EMA)",
    "adx_level": "Trend is strong enough (ADX)",
    "adx_rising": "Trend getting stronger (ADX rising)",
    "rsi_cross": "Dip-and-bounce signal (RSI crosses up)",
    "no_position": "Not already holding",
    "desk": "Desk limits OK",
    "session": "Inside UK trading hours",
    "dip_24h": "Big drop in the last 24h (a coin at its lows)",
    "dip_bounce": "Selling easing off (RSI turning up)",
    "mom_1h": "Rising fast in the last hour",
    "mom_ema20": "Price above its 20 EMA",
}

# The order blockers are reported in: the big picture first.
_BLOCK_ORDER = ["dip_24h", "mom_1h", "dip_bounce", "mom_ema20", "trend", "above_ema50", "ema_stack", "adx_level", "adx_rising", "rsi_cross", "desk", "session",
                "no_position"]


def main_blocker(d: EntryDecision) -> str | None:
    failed = {c.key for c in d.failed}
    for k in _BLOCK_ORDER:
        if k in failed:
            return k
    return None


def plain_decision(base: str, d: EntryDecision) -> str:
    """A one-line, human version of a decision for the crew chat."""
    if d.enter:
        return f"{base}: every check passed. Entry signal."
    k = main_blocker(d)
    n_ok = sum(1 for c in d.conditions if c.passed and c.key not in ("no_position", "desk"))
    n_all = sum(1 for c in d.conditions if c.key not in ("no_position", "desk"))
    return f"{base}: staying out, {BLOCKER.get(k, k)}. {n_ok}/{n_all} checks pass."


# ------------------------------------------------------------------ entries
@dataclass
class EntryGrade:
    grade: str  # "solid" | "marginal" | "weak"
    good: list[str] = field(default_factory=list)
    bad: list[str] = field(default_factory=list)
    breakeven_pct: float = 0.0


def grade_entry(close: float, ema50: float, atr: float, adx: float, adx_prev: float, volume_ratio: float | None,
                fill: float, stop: float, fee_rate: float, params: StrategyParams) -> EntryGrade:
    g = EntryGrade("marginal", breakeven_pct=2 * fee_rate * 100)
    margin = adx - params.adx_threshold
    if margin >= 5:
        g.good.append(f"the trend is properly strong (ADX {adx:.0f})")
    elif margin < 2:
        g.bad.append(f"ADX {adx:.0f} only just clears {params.adx_threshold:g}, so the trend is weak")
    if adx - adx_prev >= 1:
        g.good.append("trend strength is building")
    if atr > 0 and not math.isnan(ema50):
        ext = (close - ema50) / atr
        if ext > 2.5:
            g.bad.append(f"price is already {ext:.1f} ATR above its 50 EMA, so we're chasing")
        elif ext <= 1.5:
            g.good.append("we bought close to the 50 EMA, not chasing")
    if volume_ratio is not None:
        if volume_ratio >= 1.3:
            g.good.append(f"volume is {volume_ratio:.1f}x normal, so buyers are behind it")
        elif volume_ratio < 0.8:
            g.bad.append(f"volume is only {volume_ratio:.1f}x normal, so not many buyers are behind it")
    stop_pct = (fill - stop) / fill if fill > 0 else 0
    fee_rt = 2 * fee_rate
    if stop_pct > 0:
        share = fee_rt / stop_pct
        if share >= 0.5:
            g.bad.append(f"fees ({fee_rt:.1%} round trip) are {share:.0%} of the stop distance, "
                         f"so it needs +{fee_rt:.1%} just to break even")
        elif share < 0.25:
            g.good.append("the stop is wide enough that fees are a small part of the risk")
    score = len(g.good) - len(g.bad)
    g.grade = "solid" if score >= 2 and not any("chasing" in b for b in g.bad) else "weak" if score <= -1 else "marginal"
    return g


def entry_chat(base: str, g: EntryGrade, fill: float, stop: float) -> list[tuple[str, str]]:
    """[(speaker, line)]: the agent's case, then an honest second opinion."""
    case = "; ".join(g.good[:2]) if g.good else "the rules fired, but I don't have much else going for it"
    out = [(base, f"Bought {base} at {fp(fill)}, stop {fp(stop)}. My case: {case}.")]
    rv = REVIEWER.get(base, base)
    if g.grade == "solid":
        watch = g.bad[0] if g.bad else f"it still needs +{g.breakeven_pct:.1f}% just to cover fees"
        out.append((rv, f"Second opinion on {base}: solid setup, I'd take it too. One thing to watch: {watch}."))
    elif g.grade == "marginal":
        con = g.bad[0] if g.bad else "nothing stands out as strong"
        out.append((rv, f"Second opinion on {base}: borderline. {con[0].upper() + con[1:]}. "
                        f"It's allowed by the rules, but it's not a great one."))
    else:
        out.append((rv, f"Second opinion on {base}, and I'll be straight: weak trade. "
                        + " Also, ".join(b[0].upper() + b[1:] for b in g.bad[:2])
                        + ". The rules fired, but I wouldn't bet on this one."))
    return out


def team_entry_chat(base: str, team: str, chg24: float, chg1h: float, fill: float, stop: float, target: float,
                    fee_rate: float, rival: str) -> list[tuple[str, str]]:
    """A dip hunter or momentum chaser explains the buy; the other team pushes back."""
    be = 2 * fee_rate * 100
    if team == "hungry":
        me = (f"Bought {base} at {fp(fill)} on a 15-minute up-close ({chg1h * 100:+.1f}% this hour). "
              f"Quick target {fp(target)}, stop {fp(stop)}.")
        them = (f"Risk desk here: that target is +{(target / fill - 1) * 100:.1f}% but fees take {be:.1f}% of it, "
                f"so a win nets about {(target / fill - 1) * 100 - be:+.1f}% and a stop costs about {-(1 - stop / fill) * 100 - be:.1f}%.")
        return [(base, me), ("HUB", them)]
    if team == "dip":
        me = (f"Bought {base} at {fp(fill)} after a {chg24 * 100:+.1f}% day. Selling looks like it's easing. "
              f"Target {fp(target)}, stop {fp(stop)}.")
        them = (f"Momentum side here: you're catching a falling knife on {base}. It's still down "
                f"{abs(chg24) * 100:.1f}% on the day and needs +{be:.1f}% just to pay fees. Prove me wrong.")
    else:
        me = (f"Bought {base} at {fp(fill)}, it's up {chg1h * 100:+.1f}% this hour and holding above its 20 EMA. "
              f"Target {fp(target)}, stop {fp(stop)}.")
        them = (f"Dip side here: buying {base} after a {chg1h * 100:+.1f}% hour means buying from people "
                f"taking profit. Fees are {be:.1f}% round trip, so it has to keep going.")
    return [(base, me), (rival, them)]


# -------------------------------------------------------------------- exits
@dataclass
class ExitGrade:
    verdict: str  # "good trade" | "small win" | "fees ate it" | "bad trade"
    pnl: float
    gross: float
    fees: float
    move_pct: float


def grade_exit(entry_price: float, exit_price: float, qty: float, entry_fee: float, exit_fee: float) -> ExitGrade:
    gross = qty * (exit_price - entry_price)
    fees = entry_fee + exit_fee
    pnl = gross - fees
    move = (exit_price / entry_price - 1) * 100 if entry_price else 0.0
    if pnl > 0 and gross >= 2 * fees:
        v = "good trade"
    elif pnl > 0:
        v = "small win"
    elif gross > 0:
        v = "fees ate it"
    else:
        v = "bad trade"
    return ExitGrade(v, pnl, gross, fees, move)


def _hold(seconds: int) -> str:
    h = seconds // 3600
    return f"{h // 24}d {h % 24}h" if h >= 24 else f"{h}h"


def exit_chat(base: str, g: ExitGrade, reason: str, hold_seconds: int) -> list[tuple[str, str]]:
    held = _hold(max(0, hold_seconds))
    me = (f"Closed {base} after {held} ({reason}). Price moved {g.move_pct:+.1f}%, "
          f"P/L {g.pnl:+.2f} after {g.fees:.2f} fees.")
    rv = REVIEWER.get(base, base)
    if g.verdict == "good trade":
        them = f"Honest verdict on {base}: good trade. The move was big enough to clear fees comfortably."
    elif g.verdict == "small win":
        them = (f"Honest verdict on {base}: a win, but a small one. Fees took {g.fees / g.gross:.0%} "
                f"of the gain.")
    elif g.verdict == "fees ate it":
        them = (f"Honest verdict on {base}: the call was right but it still lost. Price went up "
                f"{g.move_pct:.1f}%, and {g.fees:.2f} in fees turned that into {g.pnl:+.2f}.")
    elif "stop" in reason:
        them = (f"Honest verdict on {base}: bad trade. It fell {abs(g.move_pct):.1f}% and hit the stop. "
                f"The stop did its job, but the entry was wrong.")
    else:
        them = (f"Honest verdict on {base}: bad trade. The trend faded and we sold {abs(g.move_pct):.1f}% "
                f"lower. Fees made it worse.")
    return [(base, me), (rv, them)]
