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

    def validate(self, system: "TradingConfig") -> "CustomerTradingProfile":
        if self.max_order_usd <= 0 or self.max_daily_usd <= 0:
            raise ValueError("Order and daily limits must be positive.")
        if not 0 < self.max_position_pct <= 1:
            raise ValueError("max_position_pct must be between 0 and 1.")
        # A customer can choose tighter limits than the system's, never looser ones.
        if self.max_order_usd > system.max_order_usd:
            raise ValueError(f"max_order_usd can't be above the system limit of {system.max_order_usd}.")
        if self.max_daily_usd > system.max_daily_usd:
            raise ValueError(f"max_daily_usd can't be above the system limit of {system.max_daily_usd}.")
        if self.max_position_pct > system.max_position_pct:
            raise ValueError(f"max_position_pct can't be above the system limit of {system.max_position_pct}.")
        return self


@dataclass(frozen=True)
class TradingConfig:
    """System-wide trading settings. Everything is off or as safe as possible by default."""
    enabled: bool = False                 # master switch for the whole feature
    mode: str = "paper"                   # "paper" or "live"
    live_confirmed: bool = False          # must be set on purpose to allow live mode
    kill_switch: bool = False             # blocks every new order immediately
    require_order_approval: bool = True   # can be turned off for paper only, never for live
    limit_buffer_pct: float = 0.005       # limit price = latest price +/- 0.5%
    max_price_deviation_pct: float = 0.05 # reject a limit price more than 5% from the latest price
    max_order_usd: float = 1000.0         # system ceilings: customers can only go lower
    max_position_pct: float = 0.20
    max_daily_usd: float = 5000.0

    @property
    def approval_required(self) -> bool:
        return self.require_order_approval or self.mode == "live"  # live always needs approval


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


def pre_trade_checks(proposal: OrderProposal, account: Account, positions: list[Position],
                     profile: CustomerTradingProfile, config: TradingConfig,
                     placed_today_usd: float, market_open: bool) -> list[str]:
    """Every reason this order must not be placed. An empty list means it may go ahead."""
    issues = []
    if config.kill_switch:
        issues.append("The trading kill switch is on.")
    if not config.enabled:
        issues.append("Trading is turned off for this system.")
    if not profile.enabled:
        issues.append("Trading is turned off for this customer.")
    if not market_open:
        issues.append("The market is closed.")
    if proposal.qty < 1 or proposal.qty != int(proposal.qty):
        issues.append("Quantity must be a whole number of at least 1.")
    if proposal.side not in ("buy", "sell"):
        issues.append(f"Unknown side {proposal.side!r}.")
    if proposal.latest_price <= 0:
        issues.append("No valid latest price.")
    elif abs(proposal.limit_price - proposal.latest_price) / proposal.latest_price > config.max_price_deviation_pct:
        issues.append("The limit price is too far from the latest price.")
    if proposal.estimated_value > profile.max_order_usd:
        issues.append(f"Order value ${proposal.estimated_value:,.2f} is above the per-order limit "
                      f"of ${profile.max_order_usd:,.2f}.")
    if placed_today_usd + proposal.estimated_value > profile.max_daily_usd:
        issues.append(f"This order would take today's total above the daily limit of ${profile.max_daily_usd:,.2f}.")

    held = next((p for p in positions if p.symbol.upper() == proposal.ticker.upper()), None)
    if proposal.side == "buy":
        if proposal.estimated_value > account.cash:
            issues.append("Not enough cash for this order.")
        after = (held.market_value if held else 0) + proposal.estimated_value
        if account.equity > 0 and after / account.equity > profile.max_position_pct:
            issues.append(f"This would put more than {profile.max_position_pct:.0%} of the account in "
                          f"{proposal.ticker}.")
    if proposal.side == "sell" and (not held or proposal.qty > held.qty):
        issues.append("Can't sell more shares than the customer holds.")
    return issues
