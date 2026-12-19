"""
Order placement for customers.

The agents only write the Buy/Hold/Sell recommendation. Plain code (not an LLM)
turns it into an order, checks it against the customer's limits, and only places
it after the customer approves.

Brokers sit behind one small interface:
- FakeBroker:    in memory, used by tests and CI, so no test can ever reach a real broker.
- AlpacaBroker:  Alpaca's REST API, in "paper" mode (simulated money, the default)
                 or "live" mode (real money, off unless every live safeguard is set).

Note: placing real-money orders for other people is regulated (broker-dealer or
investment adviser rules). A production version would connect each customer's own
account through a registered broker's API (for example Alpaca's Broker API) with
OAuth, rather than sharing one account. Paper mode has none of these concerns.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Protocol

import httpx

from core.settings import settings

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"


class LiveTradingNotAllowed(RuntimeError):
    """Raised when live mode is requested without every safeguard in place."""


class BrokerError(RuntimeError):
    """The broker refused or failed a request."""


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

    @classmethod
    def from_settings(cls) -> "TradingConfig":
        return cls(
            enabled=settings.trading_enabled,
            mode=settings.trading_mode,
            live_confirmed=settings.live_trading_confirmed,
            kill_switch=settings.trading_kill_switch,
            require_order_approval=settings.require_order_approval,
            max_order_usd=settings.max_order_usd,
            max_position_pct=settings.max_position_pct,
            max_daily_usd=settings.max_daily_usd,
        )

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


# --- Brokers ------------------------------------------------------------------

class Broker(Protocol):
    """What the rest of the code needs from any broker. FakeBroker and AlpacaBroker both provide it."""
    mode: str

    def latest_price(self, symbol: str) -> float: ...
    def get_account(self) -> Account: ...
    def get_positions(self) -> list[Position]: ...
    def is_market_open(self) -> bool: ...
    def place_limit_order(self, symbol: str, qty: int, side: str, limit_price: float,
                          client_order_id: str) -> dict: ...
    def get_order(self, broker_order_id: str) -> dict: ...
    def cancel_order(self, broker_order_id: str) -> None: ...


class FakeBroker:
    """An in-memory broker for tests and demos. Limit orders fill at once if the price allows."""

    def __init__(self, prices: dict[str, float] | None = None, cash: float = 10_000.0,
                 positions: dict[str, float] | None = None, market_open: bool = True,
                 mode: str = "fake", fill_immediately: bool = True):
        self.mode = mode
        self.prices = {k.upper(): v for k, v in (prices or {}).items()}
        self.cash = cash
        self.positions = {k.upper(): v for k, v in (positions or {}).items()}  # symbol -> qty
        self.market_open = market_open
        self.fill_immediately = fill_immediately
        self.orders: dict[str, dict] = {}
        self.calls: list[str] = []          # what was called, so tests can check nothing was placed

    def latest_price(self, symbol: str) -> float:
        if symbol.upper() not in self.prices:
            raise BrokerError(f"No price for {symbol}.")
        return self.prices[symbol.upper()]

    def get_account(self) -> Account:
        holdings = sum(q * self.prices.get(s, 0) for s, q in self.positions.items())
        return Account(cash=self.cash, equity=self.cash + holdings)

    def get_positions(self) -> list[Position]:
        return [Position(s, q, q * self.prices.get(s, 0)) for s, q in self.positions.items() if q]

    def is_market_open(self) -> bool:
        return self.market_open

    def place_limit_order(self, symbol, qty, side, limit_price, client_order_id) -> dict:
        self.calls.append("place_limit_order")
        if any(o["client_order_id"] == client_order_id for o in self.orders.values()):
            raise BrokerError("client_order_id must be unique")   # same rule as real brokers
        order_id = uuid.uuid4().hex[:12]
        order = {"id": order_id, "client_order_id": client_order_id, "symbol": symbol.upper(),
                 "qty": qty, "side": side, "limit_price": limit_price, "status": "accepted",
                 "filled_qty": 0, "filled_avg_price": None}
        price = self.prices.get(symbol.upper())
        crosses = price is not None and (price <= limit_price if side == "buy" else price >= limit_price)
        if self.fill_immediately and crosses:
            order.update(status="filled", filled_qty=qty, filled_avg_price=price)
            sign = 1 if side == "buy" else -1
            self.cash -= sign * qty * price
            self.positions[symbol.upper()] = self.positions.get(symbol.upper(), 0) + sign * qty
        self.orders[order_id] = order
        return dict(order)

    def get_order(self, broker_order_id: str) -> dict:
        return dict(self.orders[broker_order_id])

    def cancel_order(self, broker_order_id: str) -> None:
        order = self.orders[broker_order_id]
        if order["status"] != "filled":
            order["status"] = "canceled"


class AlpacaBroker:
    """Alpaca's Trading API. The same code serves paper and live; only the URL and keys differ."""

    def __init__(self, key_id: str, secret_key: str, mode: str = "paper",
                 client: httpx.Client | None = None, data_client: httpx.Client | None = None):
        if mode not in ("paper", "live"):
            raise ValueError("mode must be 'paper' or 'live'")
        self.mode = mode
        headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret_key}
        self._trading = client or httpx.Client(base_url=PAPER_URL if mode == "paper" else LIVE_URL,
                                               headers=headers, timeout=10)
        self._data = data_client or httpx.Client(base_url=DATA_URL, headers=headers, timeout=10)

    @staticmethod
    def _check(response: httpx.Response) -> dict | list:
        if response.status_code >= 400:
            raise BrokerError(f"Alpaca returned {response.status_code}: {response.text[:300]}")
        return response.json() if response.content else {}

    def latest_price(self, symbol: str) -> float:
        data = self._check(self._data.get(f"/v2/stocks/{symbol}/trades/latest"))
        return float(data["trade"]["p"])

    def get_account(self) -> Account:
        data = self._check(self._trading.get("/v2/account"))
        return Account(cash=float(data["cash"]), equity=float(data["equity"]))

    def get_positions(self) -> list[Position]:
        data = self._check(self._trading.get("/v2/positions"))
        return [Position(p["symbol"], float(p["qty"]), float(p["market_value"])) for p in data]

    def is_market_open(self) -> bool:
        return bool(self._check(self._trading.get("/v2/clock"))["is_open"])

    def place_limit_order(self, symbol, qty, side, limit_price, client_order_id) -> dict:
        body = {"symbol": symbol, "qty": str(qty), "side": side, "type": "limit",
                "time_in_force": "day", "limit_price": f"{limit_price:.2f}",
                "client_order_id": client_order_id}
        return self._check(self._trading.post("/v2/orders", json=body))

    def get_order(self, broker_order_id: str) -> dict:
        return self._check(self._trading.get(f"/v2/orders/{broker_order_id}"))

    def cancel_order(self, broker_order_id: str) -> None:
        self._check(self._trading.delete(f"/v2/orders/{broker_order_id}"))


def make_broker(config: TradingConfig) -> Broker:
    """Build the broker for the configured mode. Live mode refuses to start unless every safeguard is set."""
    if config.mode == "paper":
        if not (settings.alpaca_paper_key_id and settings.alpaca_paper_secret):
            raise BrokerError("Paper trading needs ALPACA_PAPER_KEY_ID and ALPACA_PAPER_SECRET.")
        return AlpacaBroker(settings.alpaca_paper_key_id, settings.alpaca_paper_secret, mode="paper")
    if config.mode == "live":
        problems = []
        if not config.live_confirmed:
            problems.append("set LIVE_TRADING_CONFIRMED=true")
        if not (settings.alpaca_live_key_id and settings.alpaca_live_secret):
            problems.append("set ALPACA_LIVE_KEY_ID and ALPACA_LIVE_SECRET")
        elif settings.alpaca_live_key_id == settings.alpaca_paper_key_id:
            problems.append("use different keys for live and paper")
        if problems:
            raise LiveTradingNotAllowed("Live trading is off: " + "; ".join(problems) + ".")
        return AlpacaBroker(settings.alpaca_live_key_id, settings.alpaca_live_secret, mode="live")
    raise ValueError(f"Unknown TRADING_MODE {config.mode!r} (use 'paper' or 'live').")


# --- Saving profiles and orders -------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TradingStore:
    """Customer trading profiles and every order (proposed, blocked, placed, filled, cancelled)."""

    ORDER_COLUMNS = ("client_order_id", "run_id", "customer_id", "ticker", "side", "qty", "limit_price",
                     "estimated_value", "mode", "status", "broker_order_id", "filled_qty",
                     "filled_avg_price", "error", "created_at", "updated_at")
    COUNTED = ("placed", "accepted", "new", "partially_filled", "filled")   # counts toward the daily limit

    def __init__(self, path: str = ":memory:"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS trading_profiles ("
                "customer_id TEXT PRIMARY KEY, profile TEXT NOT NULL, updated_at TEXT NOT NULL)")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS orders ("
                "client_order_id TEXT PRIMARY KEY, run_id TEXT, customer_id TEXT, ticker TEXT, side TEXT, "
                "qty INTEGER, limit_price REAL, estimated_value REAL, mode TEXT, status TEXT, "
                "broker_order_id TEXT, filled_qty REAL, filled_avg_price REAL, error TEXT, "
                "created_at TEXT, updated_at TEXT)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS orders_customer ON orders (customer_id, created_at)")
            self._conn.commit()

    # Profiles
    def get_profile(self, customer_id: str) -> CustomerTradingProfile:
        with self._lock:
            row = self._conn.execute("SELECT profile FROM trading_profiles WHERE customer_id = ?",
                                     (customer_id,)).fetchone()
        return CustomerTradingProfile(**json.loads(row[0])) if row else CustomerTradingProfile()

    def set_profile(self, customer_id: str, profile: CustomerTradingProfile,
                    config: TradingConfig) -> CustomerTradingProfile:
        profile.validate(config)
        with self._lock:
            self._conn.execute(
                "INSERT INTO trading_profiles (customer_id, profile, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(customer_id) DO UPDATE SET profile = excluded.profile, updated_at = excluded.updated_at",
                (customer_id, json.dumps(asdict(profile)), _now()))
            self._conn.commit()
        return profile

    # Orders
    def record_order(self, run_id: str, proposal: OrderProposal, status: str, error: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO orders (client_order_id, run_id, customer_id, ticker, side, qty, "
                "limit_price, estimated_value, mode, status, error, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (proposal.client_order_id, run_id, proposal.customer_id, proposal.ticker, proposal.side,
                 proposal.qty, proposal.limit_price, proposal.estimated_value, proposal.mode, status,
                 error, _now(), _now()))
            self._conn.commit()

    def update_order(self, client_order_id: str, **fields) -> None:
        fields = {k: v for k, v in fields.items() if k in self.ORDER_COLUMNS}   # only known columns
        if not fields:
            return
        assignments = ", ".join(f"{k} = ?" for k in fields) + ", updated_at = ?"
        with self._lock:
            self._conn.execute(f"UPDATE orders SET {assignments} WHERE client_order_id = ?",
                               (*fields.values(), _now(), client_order_id))
            self._conn.commit()

    def get_order(self, client_order_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(f"SELECT {', '.join(self.ORDER_COLUMNS)} FROM orders "
                                     "WHERE client_order_id = ?", (client_order_id,)).fetchone()
        return dict(zip(self.ORDER_COLUMNS, row)) if row else None

    def orders_for(self, customer_id: str, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(f"SELECT {', '.join(self.ORDER_COLUMNS)} FROM orders "
                                      "WHERE customer_id = ? ORDER BY created_at DESC LIMIT ?",
                                      (customer_id, limit)).fetchall()
        return [dict(zip(self.ORDER_COLUMNS, r)) for r in rows]

    def placed_today_usd(self, customer_id: str) -> float:
        today = datetime.now(timezone.utc).date().isoformat()
        marks = ",".join("?" for _ in self.COUNTED)
        with self._lock:
            row = self._conn.execute(
                f"SELECT COALESCE(SUM(estimated_value), 0) FROM orders WHERE customer_id = ? "
                f"AND created_at >= ? AND status IN ({marks})", (customer_id, today, *self.COUNTED)).fetchone()
        return float(row[0])
