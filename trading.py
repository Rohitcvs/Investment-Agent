"""
Order placement for customers.

The agents only write the Buy/Hold/Sell recommendation. Plain code (not an LLM)
turns it into an order, checks it against the customer's limits, and only places
it after the customer approves.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field


@dataclass
class Account:
    cash: float
    equity: float          # cash + value of all holdings


@dataclass
class Position:
    symbol: str
    qty: float
    market_value: float


@dataclass
class OrderProposal:
    """An order the system wants to place, before anyone has approved it."""
    customer_id: str
    ticker: str
    side: str                 # "buy" or "sell"
    qty: int
    limit_price: float
    latest_price: float
    estimated_value: float    # qty x limit price
    mode: str                 # "paper" or "live"
    reason: str
    client_order_id: str = field(default_factory=lambda: f"ia-{uuid.uuid4().hex[:20]}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CustomerTradingProfile:
    """Per-customer switches and limits. Trading is off until the customer turns it on."""
    enabled: bool = False
    max_order_usd: float = 500.0          # largest single order
    max_position_pct: float = 0.10        # largest share of the account in one stock
    max_daily_usd: float = 1000.0         # total value of orders placed per day


@dataclass(frozen=True)
class TradingConfig:
    """System-wide trading settings. Everything is off or as safe as possible by default."""
    enabled: bool = False
    mode: str = "paper"
    limit_buffer_pct: float = 0.005       # limit price = latest price +/- 0.5%


def plan_order(customer_id: str, ticker: str, recommendation: str | None, latest_price: float,
               account: Account, positions: list[Position], profile: CustomerTradingProfile,
               config: TradingConfig, mode: str) -> tuple[OrderProposal | None, str]:
    """
    Turn a recommendation into an order, or explain why there is none.

    Buy:  spend up to the customer's max order, limited by cash and by room left under the
          per-stock limit, as a limit order slightly above the latest price.
    Sell: sell the whole position, as a limit order slightly below the latest price.
    Hold: no order.
    """
    rec = (recommendation or "").strip().lower()
    held = next((p for p in positions if p.symbol.upper() == ticker.upper()), None)

    if rec == "buy":
        limit = round(latest_price * (1 + config.limit_buffer_pct), 2)
        room = profile.max_position_pct * account.equity - (held.market_value if held else 0)
        budget = min(profile.max_order_usd, account.cash, room)
        qty = math.floor(budget / limit) if budget > 0 else 0
        if qty < 1:
            return None, (f"Buy recommended, but the budget (${max(budget, 0):,.2f}) doesn't cover one share "
                          f"at ${limit:,.2f}.")
        reason = f"Buy recommended: {qty} shares, up to ${profile.max_order_usd:,.0f} per order."
        return OrderProposal(customer_id, ticker, "buy", qty, limit, latest_price,
                             round(qty * limit, 2), mode, reason), reason

    if rec == "sell":
        if not held or held.qty < 1:
            return None, "Sell recommended, but the customer holds no shares."
        qty = math.floor(held.qty)
        limit = round(latest_price * (1 - config.limit_buffer_pct), 2)
        reason = f"Sell recommended: sell the whole position of {qty} shares."
        return OrderProposal(customer_id, ticker, "sell", qty, limit, latest_price,
                             round(qty * limit, 2), mode, reason), reason

    return None, "Hold recommended: no order." if rec == "hold" else "No clear recommendation: no order."
