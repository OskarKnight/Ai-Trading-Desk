"""The Broker interface. Agents only ever talk to a Broker, never to Coinbase."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

OrderStatus = Literal["OPEN", "FILLED", "CANCELLED", "PENDING_CANCEL"]


@dataclass
class Fill:
    order_id: str
    product_id: str
    side: Literal["BUY", "SELL"]
    qty: Decimal
    price: float
    fee: float
    ts: int


@dataclass
class StopOrder:
    order_id: str
    product_id: str
    qty: Decimal
    stop: float
    limit: float
    status: OrderStatus = "OPEN"
    triggered: bool = False
    fill: Fill | None = None


@dataclass
class Balances:
    quote_available: float
    quote_hold: float = 0.0
    base: dict[str, Decimal] = field(default_factory=dict)  # product_id -> base qty held


class BrokerError(RuntimeError):
    pass


class Broker(abc.ABC):
    mode: str = "paper"

    @abc.abstractmethod
    async def balances(self) -> Balances: ...

    @abc.abstractmethod
    async def market_buy(self, product_id: str, qty: Decimal, ref_price: float, ts: int) -> Fill: ...

    @abc.abstractmethod
    async def market_sell(self, product_id: str, qty: Decimal, ref_price: float, ts: int) -> Fill: ...

    @abc.abstractmethod
    async def place_stop_limit_sell(self, product_id: str, qty: Decimal, stop: float, limit: float) -> StopOrder: ...

    @abc.abstractmethod
    async def cancel(self, order_id: str) -> StopOrder:
        """Cancel and return the order's final state. If it filled before the
        cancel landed, the returned status is FILLED (never double-sell)."""

    @abc.abstractmethod
    async def get_order(self, order_id: str) -> StopOrder | None: ...

    @abc.abstractmethod
    async def open_orders(self) -> list[StopOrder]: ...

    async def on_candle(self, product_id: str, open_: float, high: float, low: float, ts: int) -> list[Fill]:
        """Paper only: let the simulator check resting stops against a new candle."""
        return []
