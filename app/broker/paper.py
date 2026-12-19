"""PaperBroker: simulated fills, fees, slippage and exchange-side stop-limits.

* Market orders fill at the reference price (the best ask/bid just after the
  candle closed, i.e. the next candle's open) +/- slippage, plus the taker fee.
* Stop-limit sells trigger when a candle's low reaches the stop. A gap below
  the stop fills at the candle open if that is still at or above the limit;
  below the limit the order rests until the price comes back up to the limit.
  (Same model as the backtester.)
* State (cash, holdings, orders) is saved in SQLite, so a restart remembers
  paper positions and their stops.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from decimal import Decimal

from app.broker.base import Balances, Broker, BrokerError, Fill, StopOrder
from app.db import Database


class PaperBroker(Broker):
    mode = "paper"

    def __init__(self, db: Database, starting_cash: float, fee_rate: float, slippage: float = 0.0005):
        self.db = db
        self.fee_rate = fee_rate
        self.slippage = slippage
        st = db.get_state("paper_broker")
        if st:
            self.cash = float(st["cash"])
            self.holdings = {k: Decimal(v) for k, v in st["holdings"].items()}
            self.orders = {k: _order_from_json(v) for k, v in st["orders"].items()}
        else:
            self.cash = float(starting_cash)
            self.holdings: dict[str, Decimal] = {}
            self.orders: dict[str, StopOrder] = {}
            self._save()

    # ------------------------------------------------------------- persistence
    def _save(self) -> None:
        self.db.set_state("paper_broker", {
            "cash": self.cash,
            "holdings": {k: str(v) for k, v in self.holdings.items() if v > 0},
            "orders": {k: _order_to_json(o) for k, o in self.orders.items()},
        })

    def reset(self, starting_cash: float) -> None:
        self.cash, self.holdings, self.orders = float(starting_cash), {}, {}
        self._save()

    # ---------------------------------------------------------------- queries
    def _reserved(self, product_id: str) -> Decimal:
        return sum((o.qty for o in self.orders.values()
                    if o.product_id == product_id and o.status == "OPEN"), Decimal(0))

    async def balances(self) -> Balances:
        return Balances(quote_available=self.cash, base=dict(self.holdings))

    async def get_order(self, order_id: str) -> StopOrder | None:
        return self.orders.get(order_id)

    async def open_orders(self) -> list[StopOrder]:
        return [o for o in self.orders.values() if o.status == "OPEN"]

    # ----------------------------------------------------------------- orders
    async def market_buy(self, product_id: str, qty: Decimal, ref_price: float, ts: int) -> Fill:
        if qty <= 0:
            raise BrokerError("qty must be positive")
        price = ref_price * (1 + self.slippage)
        cost = float(qty) * price
        fee = cost * self.fee_rate
        if cost + fee > self.cash + 1e-9:
            raise BrokerError(f"insufficient funds: need {cost + fee:.2f}, have {self.cash:.2f}")
        self.cash -= cost + fee
        self.holdings[product_id] = self.holdings.get(product_id, Decimal(0)) + qty
        self._save()
        return Fill(f"paper-{uuid.uuid4().hex[:10]}", product_id, "BUY", qty, price, fee, ts)

    async def market_sell(self, product_id: str, qty: Decimal, ref_price: float, ts: int) -> Fill:
        free = self.holdings.get(product_id, Decimal(0)) - self._reserved(product_id)
        if qty <= 0 or qty > free:
            raise BrokerError(f"cannot sell {qty} {product_id}: {free} free (rest is held by open stop orders)")
        return self._sell(product_id, qty, ref_price * (1 - self.slippage), ts)

    def _sell(self, product_id: str, qty: Decimal, price: float, ts: int, order_id: str | None = None) -> Fill:
        proceeds = float(qty) * price
        fee = proceeds * self.fee_rate
        self.cash += proceeds - fee
        self.holdings[product_id] = self.holdings.get(product_id, Decimal(0)) - qty
        self._save()
        return Fill(order_id or f"paper-{uuid.uuid4().hex[:10]}", product_id, "SELL", qty, price, fee, ts)

    async def place_stop_limit_sell(self, product_id: str, qty: Decimal, stop: float, limit: float) -> StopOrder:
        free = self.holdings.get(product_id, Decimal(0)) - self._reserved(product_id)
        if qty > free:
            raise BrokerError(f"stop qty {qty} exceeds free {free}")
        if not (0 < limit <= stop):
            raise BrokerError("limit must be positive and not above the stop")
        o = StopOrder(f"paper-stop-{uuid.uuid4().hex[:10]}", product_id, qty, stop, limit)
        self.orders[o.order_id] = o
        self._save()
        return o

    async def cancel(self, order_id: str) -> StopOrder:
        o = self.orders.get(order_id)
        if o is None:
            raise BrokerError(f"unknown order {order_id}")
        if o.status == "OPEN":
            o.status = "CANCELLED"
            self._save()
        return o

    async def on_candle(self, product_id: str, open_: float, high: float, low: float, ts: int) -> list[Fill]:
        fills = []
        touched = False
        for o in list(self.orders.values()):
            if o.product_id != product_id or o.status != "OPEN":
                continue
            touched = True
            price = None
            if not o.triggered and low <= o.stop:
                o.triggered = True
                trigger_px = min(open_, o.stop)
                if trigger_px >= o.limit:
                    price = trigger_px * (1 - self.slippage)
            elif o.triggered and high >= o.limit:
                price = max(open_, o.limit)
            if price is not None:
                o.status = "FILLED"
                o.fill = self._sell(product_id, o.qty, price, ts, o.order_id)
                fills.append(o.fill)
        if touched:  # nothing to save when this market has no open orders
            self._save()
        return fills


def _order_to_json(o: StopOrder) -> dict:
    d = asdict(o)
    d["qty"] = str(o.qty)
    if o.fill:
        d["fill"]["qty"] = str(o.fill.qty)
    return d


def _order_from_json(d: dict) -> StopOrder:
    fill = d.get("fill")
    if fill:
        fill = Fill(**{**fill, "qty": Decimal(fill["qty"])})
    return StopOrder(**{**d, "qty": Decimal(d["qty"]), "fill": fill})
