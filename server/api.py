"""
REST API for the investment agent (FastAPI).

Run it with:  uvicorn api:app --reload
Then open http://127.0.0.1:8000/docs to try every endpoint.

Flow:
  PUT  /customers/{id}/context      set a customer's risk tolerance, horizon and notes
  POST /reports                     start an analysis (?async_mode=true returns 202 right away)
  GET  /reports/{run_id}            check status, the report, skill versions, cost and latency
  POST /reports/{run_id}/decision   approve or reject the draft
  PUT  /customers/{id}/trading      turn order placement on or off and set limits (off by default)
  GET  /orders                      the caller's orders (proposed, blocked, placed, filled, cancelled)
  GET  /orders/{client_order_id}    one order, refreshed from the broker
  POST /orders/{client_order_id}/cancel   cancel an order that hasn't filled
  GET  /risk/var                    Value at Risk and Expected Shortfall for a portfolio (see risk/)
  POST /customers/{id}/portfolio-review   review a client's holdings against their risk tolerance (advisory only)
  GET  /audit                       every decision the system made (admin only)
  GET  /skills                      every registered skill and version
  GET  /metrics                     health of recent runs (admin only)

Security (see security.py):
  - Send X-API-Key. The key decides the customer, so customers only see their own runs and context.
  - POST /reports is rate limited per customer (429 + Retry-After when over the limit).
  - Send an Idempotency-Key header with POST /reports so a retried request can't start a second run.

Orders: when a customer has trading on, an approved report leads to a proposed order and the
run pauses with status "awaiting_order_approval". Approve or reject it with the same
POST /reports/{run_id}/decision. Paper trading by default (see trading.py).
"""
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from agents.context import CustomerContextStore
from agents.guardrails import validate_ticker
from agents.skills import list_skills
from core.audit import AuditLog
from core.settings import settings
from risk.portfolio_review import DEFAULT_CONCENTRATION_LIMIT, GOALS, TOLERANCE_LIMITS
from server.security import ApiKeyAuth, Principal, RateLimiter
from server.service import PortfolioReviewService
from trading.orders import BrokerError, CustomerTradingProfile, TradingConfig, TradingStore


class ReportRequest(BaseModel):
    ticker: str
    customer_id: str = Field(default="default", pattern=r"^[A-Za-z0-9_\-]{1,64}$")


class Decision(BaseModel):
    approved: bool
    reason: str | None = None
    reviewer: str = "reviewer"


class TradingProfileIn(BaseModel):
    enabled: bool = False
    max_order_usd: float = 500.0
    max_position_pct: float = 0.10
    max_daily_usd: float = 1000.0


class CustomerContext(BaseModel):
    risk_tolerance: str | None = None
    time_horizon: str | None = None
    notes: str | None = None


class HoldingIn(BaseModel):
    """One position: market_value, or shares and price."""
    ticker: str
    market_value: float | None = Field(default=None, gt=0)
    shares: float | None = Field(default=None, gt=0)
    price: float | None = Field(default=None, gt=0)

    @field_validator("ticker")
    @classmethod
    def _valid_ticker(cls, value: str) -> str:
        ok, result = validate_ticker(value)
        if not ok:
            raise ValueError(result)
        return result

    @model_validator(mode="after")
    def _one_way_to_value_it(self):
        by_value = self.market_value is not None
        by_shares = self.shares is not None or self.price is not None
        if by_value == by_shares or (by_shares and (self.shares is None or self.price is None)):
            raise ValueError("Give market_value, or both shares and price (not both).")
        return self


class ClientProfileIn(BaseModel):
    risk_tolerance: Literal[tuple(TOLERANCE_LIMITS)]  # conservative, moderate, aggressive
    goal: Literal[GOALS]
    horizon_years: float = Field(gt=0, le=100)


class PortfolioReviewRequest(BaseModel):
    holdings: list[HoldingIn] = Field(min_length=1, max_length=50)
    profile: ClientProfileIn
    concentration_limit: float = Field(default=DEFAULT_CONCENTRATION_LIMIT, gt=0, le=1)
    period: Literal["1y", "2y", "5y"] = "1y"


def create_app(service, audit: AuditLog, context_store: CustomerContextStore | None = None,
               auth: ApiKeyAuth | None = None, rate_limiter: RateLimiter | None = None,
               trading_store: TradingStore | None = None, trading_config: TradingConfig | None = None,
               broker_for=None, price_loader=None, review_service: PortfolioReviewService | None = None) -> FastAPI:
    """price_loader(ticker, period) -> OHLCV DataFrame; defaults to the cached Yahoo Finance loader.

    review_service: defaults to a PortfolioReviewService with no model, so portfolio reviews use
    the template summary. Pass one with a model to turn on the grounded LLM rewrite.
    """
    app = FastAPI(title="Investment Agent API")
    trading_store = trading_store or TradingStore()
    trading_config = trading_config or TradingConfig.from_settings()
    context_store = context_store or CustomerContextStore()
    auth = auth or ApiKeyAuth(settings.api_keys, settings.admin_api_keys)
    rate_limiter = rate_limiter or RateLimiter(settings.rate_limit_per_minute)
    review_service = review_service or PortfolioReviewService(price_loader=price_loader)

    def caller(x_api_key: str | None = Header(default=None)) -> Principal:
        principal = auth.authenticate(x_api_key)
        if principal is None:
            raise HTTPException(status_code=401, detail="Missing or invalid API key.",
                                headers={"WWW-Authenticate": "ApiKey"})
        return principal

    def admin_only(principal: Principal = Depends(caller)) -> Principal:
        if not principal.is_admin:
            raise HTTPException(status_code=403, detail="Admin access required.")
        return principal

    def own_run(run_id: str, principal: Principal) -> None:
        """404 (not 403) for another customer's run, so run IDs can't be probed."""
        try:
            owner = service.owner(run_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Run not found.")
        if not principal.can_access(owner):
            raise HTTPException(status_code=404, detail="Run not found.")

    def enforce_rate_limit(key: str, message: str) -> None:
        """429 with a Retry-After header when this caller's bucket is empty."""
        allowed, retry_after = rate_limiter.allow(key)
        if not allowed:
            raise HTTPException(status_code=429, detail=message,
                                headers={"Retry-After": str(max(1, round(retry_after)))})

    @app.get("/health")
    def health():
        return {"status": "ok", "require_approval": settings.require_approval, "auth_enabled": auth.enabled,
                "models": {"main": settings.main_model, "critic": settings.critic_model},
                "trading": {"enabled": trading_config.enabled, "mode": trading_config.mode,
                            "kill_switch": trading_config.kill_switch}}

    @app.post("/reports")
    def create_report(req: ReportRequest, response: Response, async_mode: bool = False,
                      idempotency_key: str | None = Header(default=None, max_length=128),
                      principal: Principal = Depends(caller)):
        # A customer key always acts as its own customer; admins and dev mode may name one.
        customer_id = principal.customer_id or req.customer_id
        ok, message = validate_ticker(req.ticker)
        if not ok:  # fail fast with a clear 400 instead of starting a run
            raise HTTPException(status_code=400, detail=message)
        enforce_rate_limit(customer_id, "Too many analyses started. Try again shortly.")
        if async_mode:
            response.status_code = 202  # accepted: poll GET /reports/{run_id} for the result
            return service.submit(req.ticker, customer_id, idempotency_key=idempotency_key)
        return service.start(req.ticker, customer_id, idempotency_key=idempotency_key)

    @app.post("/reports/{run_id}/decision")
    def decide(run_id: str, decision: Decision, principal: Principal = Depends(caller)):
        own_run(run_id, principal)
        try:
            return service.decide(run_id, decision.approved, decision.reason, by=decision.reviewer)
        except KeyError:
            raise HTTPException(status_code=404, detail="Run not found.")
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.get("/reports/{run_id}")
    def get_report(run_id: str, principal: Principal = Depends(caller)):
        own_run(run_id, principal)
        try:
            return service.get(run_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Run not found.")

    @app.get("/customers/{customer_id}/context")
    def get_context(customer_id: str, principal: Principal = Depends(caller)):
        if not principal.can_access(customer_id):
            raise HTTPException(status_code=403, detail="You can only read your own context.")
        return context_store.get(customer_id)

    @app.put("/customers/{customer_id}/context")
    def set_context(customer_id: str, context: CustomerContext, principal: Principal = Depends(caller)):
        if not principal.can_access(customer_id):
            raise HTTPException(status_code=403, detail="You can only change your own context.")
        try:
            return context_store.set(customer_id, context.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.get("/customers/{customer_id}/trading")
    def get_trading(customer_id: str, principal: Principal = Depends(caller)):
        if not principal.can_access(customer_id):
            raise HTTPException(status_code=403, detail="You can only read your own trading settings.")
        return {**trading_store.get_profile(customer_id).__dict__, "mode": trading_config.mode,
                "system_enabled": trading_config.enabled}

    @app.put("/customers/{customer_id}/trading")
    def set_trading(customer_id: str, profile: TradingProfileIn, principal: Principal = Depends(caller)):
        if not principal.can_access(customer_id):
            raise HTTPException(status_code=403, detail="You can only change your own trading settings.")
        try:
            saved = trading_store.set_profile(customer_id, CustomerTradingProfile(**profile.model_dump()),
                                              trading_config)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        audit.record("trading_profile_set", customer_id=customer_id, **saved.__dict__)
        return saved.__dict__

    def own_order(client_order_id: str, principal: Principal) -> dict:
        order = trading_store.get_order(client_order_id)
        if order is None or not principal.can_access(order["customer_id"]):
            raise HTTPException(status_code=404, detail="Order not found.")
        return order

    @app.get("/orders")
    def list_orders(customer_id: str = "default", limit: int = 50, principal: Principal = Depends(caller)):
        customer_id = principal.customer_id or customer_id
        if not principal.can_access(customer_id):
            raise HTTPException(status_code=403, detail="You can only see your own orders.")
        return trading_store.orders_for(customer_id, limit=min(limit, 200))

    @app.get("/orders/{client_order_id}")
    def get_order(client_order_id: str, principal: Principal = Depends(caller)):
        order = own_order(client_order_id, principal)
        if order["broker_order_id"] and broker_for is not None:
            try:  # refresh fills from the broker
                live = broker_for(order["customer_id"]).get_order(order["broker_order_id"])
                trading_store.update_order(client_order_id, status=str(live.get("status")),
                                           filled_qty=live.get("filled_qty"),
                                           filled_avg_price=live.get("filled_avg_price"))
                order = trading_store.get_order(client_order_id)
            except BrokerError:
                pass  # show the last known state if the broker can't be reached
        return order

    @app.post("/orders/{client_order_id}/cancel")
    def cancel_order(client_order_id: str, principal: Principal = Depends(caller)):
        order = own_order(client_order_id, principal)
        if order["status"] in ("filled", "canceled", "rejected_by_customer", "blocked", "failed"):
            raise HTTPException(status_code=409, detail=f"Order is already {order['status']}.")
        if order["broker_order_id"] and broker_for is not None:
            try:
                broker_for(order["customer_id"]).cancel_order(order["broker_order_id"])
            except BrokerError as exc:
                raise HTTPException(status_code=502, detail=str(exc))
        trading_store.update_order(client_order_id, status="canceled")
        audit.record("order_canceled", ticker=order["ticker"], customer_id=order["customer_id"],
                     client_order_id=client_order_id)
        return trading_store.get_order(client_order_id)

    @app.get("/risk/var")
    def risk_var(
        tickers: str = Query(..., description="Comma-separated tickers, e.g. SPY,AAPL,MSFT"),
        weights: str | None = Query(None, description="Comma-separated weights adding up to 1; equal if omitted"),
        confidence: float = Query(0.95, ge=0.5, lt=1),
        horizon: int = Query(1, ge=1, le=250, description="Days; 1-day VaR is scaled by sqrt(horizon)"),
        method: Literal["all", "historical", "parametric", "monte_carlo"] = "all",
        portfolio_value: float = Query(1_000_000, gt=0),
        period: Literal["1y", "2y", "5y"] = "1y",
        principal: Principal = Depends(caller),
    ):
        from core.market_data import get_price_history
        from risk.returns import load_prices, log_returns
        from risk.var import METHODS, compute_var

        symbols = []
        for raw in tickers.split(","):
            ok, result = validate_ticker(raw)
            if not ok:
                raise HTTPException(status_code=400, detail=result)
            symbols.append(result)
        if not 1 <= len(symbols) <= 20 or len(set(symbols)) != len(symbols):
            raise HTTPException(status_code=400, detail="Give between 1 and 20 different tickers.")
        try:
            w = ([float(x) for x in weights.split(",")] if weights
                 else [1 / len(symbols)] * len(symbols))
        except ValueError:
            raise HTTPException(status_code=400, detail="Weights must be comma-separated numbers.")
        # Same per-customer limit as POST /reports, in its own bucket: each call can download
        # up to 20 tickers, but price queries shouldn't use up a customer's analysis budget.
        enforce_rate_limit(f"risk:{principal.customer_id or 'default'}",
                           "Too many risk requests. Try again shortly.")
        try:
            prices = load_prices(symbols, period, loader=price_loader or get_price_history)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception:
            raise HTTPException(status_code=502, detail="Could not load price data. Try again shortly.")
        try:
            results = compute_var(log_returns(prices), w, confidences=[confidence], horizon_days=horizon,
                                  methods=METHODS if method == "all" else [method],
                                  portfolio_value=portfolio_value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "tickers": symbols, "weights": w, "period": period,
            "start": str(prices.index[0].date()), "end": str(prices.index[-1].date()),
            "assumptions": ("1-day figures scaled by sqrt(horizon); parametric assumes normal returns; "
                            "Monte Carlo draws 10,000 correlated normal paths (seed 42)."),
            "results": [r.to_dict() for r in results],
        }

    @app.post("/customers/{customer_id}/portfolio-review")
    def portfolio_review(customer_id: str, req: PortfolioReviewRequest, principal: Principal = Depends(caller)):
        """Review a client's holdings against their risk tolerance. Advisory only: never creates an order."""
        if not principal.can_access(customer_id):
            raise HTTPException(status_code=403, detail="You can only review your own portfolio.")
        # Same per-customer bucket as GET /risk/var: both download price history.
        enforce_rate_limit(f"risk:{customer_id}", "Too many risk requests. Try again shortly.")
        holdings = [h.model_dump() for h in req.holdings]
        try:
            result = review_service.review(holdings, req.profile.model_dump(), req.concentration_limit, req.period)
        except ValueError as exc:  # e.g. no price data for a ticker, or too little history
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception:
            raise HTTPException(status_code=502, detail="Could not load price data. Try again shortly.")
        review = result["review"]
        audit.record("portfolio_reviewed", customer_id=customer_id, tickers=list(review["weights_pct"]),
                     risk_status=review["risk_status"], concentrated=review["concentrated_positions"],
                     suggestions=len(review["suggestions"]), summary_source=result["summary"]["source"])
        return {"customer_id": customer_id, **result}

    @app.get("/audit")
    def audit_log(ticker: str | None = None, limit: int = 100, _: Principal = Depends(admin_only)):
        return audit.entries(ticker=ticker, limit=limit)

    @app.get("/skills")
    def skills():
        return list_skills()

    @app.get("/metrics")
    def metrics(hours: float = 24, _: Principal = Depends(admin_only)):
        return service.runs.metrics(hours=hours)

    return app


def _default_app() -> FastAPI:
    from langchain_openai import ChatOpenAI

    from agents.graph import build_graph
    from agents.report_index import ReportIndex
    from core.store import RunStore, sqlite_checkpointer
    from server.service import AnalysisService

    # Create the models first: without an API key this fails before any files are written.
    main_model = ChatOpenAI(model=settings.main_model, temperature=0)
    critic_model = ChatOpenAI(model=settings.critic_model, temperature=0)

    from trading.orders import make_broker

    audit = AuditLog(settings.audit_file)
    context_store = CustomerContextStore(settings.database_file)
    trading_config = TradingConfig.from_settings()
    trading_store = TradingStore(settings.database_file)
    brokers = {}

    def broker_for(customer_id: str):
        # One shared paper account for the demo. Production: each customer's own linked account.
        if "shared" not in brokers:
            brokers["shared"] = make_broker(trading_config)
        return brokers["shared"]

    graph = build_graph(
        main_model,
        critic_model=critic_model,
        audit=audit,
        context_store=context_store,
        checkpointer=sqlite_checkpointer(settings.database_file),  # paused runs survive restarts
        trading_config=trading_config,
        trading_store=trading_store,
        broker_for=broker_for,
        report_index=ReportIndex.from_settings(),  # None when RAG_ENABLED=false
    )
    service = AnalysisService(graph, runs=RunStore(settings.database_file))
    return create_app(service, audit, context_store, trading_store=trading_store,
                      trading_config=trading_config, broker_for=broker_for)


try:
    app = _default_app()
except Exception:  # e.g. no OPENAI_API_KEY yet: let tests import create_app without failing
    app = None
