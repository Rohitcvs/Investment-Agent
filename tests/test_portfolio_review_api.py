"""POST /customers/{customer_id}/portfolio-review: advisory only, own portfolio only. No network."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from risk.portfolio_review import NOT_ADVICE
from server.api import create_app
from server.security import ApiKeyAuth, RateLimiter
from server.service import AnalysisService, PortfolioReviewService
from tests.conftest import FakeModel
from tests.test_api import _fake_price_loader
from trading.orders import TradingStore

ACME, GLOBEX, ADMIN = {"X-API-Key": "key-acme"}, {"X-API-Key": "key-globex"}, {"X-API-Key": "key-admin"}
BODY = {
    "holdings": [{"ticker": "AAPL", "market_value": 60_000}, {"ticker": "MSFT", "market_value": 10_000},
                 {"ticker": "JNJ", "shares": 50, "price": 200.0}, {"ticker": "KO", "market_value": 10_000},
                 {"ticker": "XOM", "market_value": 10_000}],
    "profile": {"risk_tolerance": "moderate", "goal": "retirement", "horizon_years": 20},
}


@pytest.fixture
def setup(make_graph):
    def _make(rate_limiter=None, review_service=None, price_loader=None):
        graph, _, _, audit = make_graph(["APPROVED"], ["Draft: Buy.\nRecommendation: BUY"])
        calls = []
        trading_store = TradingStore()
        app = create_app(AnalysisService(graph), audit,
                         auth=ApiKeyAuth({"key-acme": "acme", "key-globex": "globex"}, {"key-admin"}),
                         rate_limiter=rate_limiter or RateLimiter(0), trading_store=trading_store,
                         price_loader=price_loader or _fake_price_loader(calls), review_service=review_service)
        return TestClient(app), audit, trading_store, calls
    return _make


def test_review_returns_metrics_suggestions_and_a_summary(setup):
    client, audit, trading_store, calls = setup()
    response = client.post("/customers/acme/portfolio-review", json=BODY, headers=ACME)
    assert response.status_code == 200
    body = response.json()

    assert body["customer_id"] == "acme" and body["advisory_only"] is True
    assert "No orders were created" in body["note"]
    review = body["review"]
    assert review["total_value"] == 100_000 and review["largest_ticker"] == "AAPL"
    assert review["largest_position_pct"] == 60.0 and review["concentrated_positions"] == ["AAPL"]
    assert review["hhi"] == 0.4 and review["effective_holdings"] == 2.5
    assert {"avg_correlation", "volatility_pct", "var_pct", "es_pct", "risk_status", "limits"} <= set(review)
    assert review["suggestions"] and all({"action", "ticker", "reason"} <= set(s) for s in review["suggestions"])
    assert all(w <= 20.01 for t, w in review["target_weights_pct"].items() if t != "CASH")

    summary = body["summary"]
    assert summary["source"] == "template" and summary["text"].endswith(NOT_ADVICE)   # no model unless passed in
    assert "AAPL" in summary["text"] and "60%" in summary["text"]
    assert body["data"]["period"] == "1y" and [t for t, _ in calls] == ["AAPL", "MSFT", "JNJ", "KO", "XOM"]


def test_review_never_creates_proposes_or_places_orders(setup):
    client, audit, trading_store, _ = setup()
    assert client.post("/customers/acme/portfolio-review", json=BODY, headers=ACME).status_code == 200
    assert trading_store.orders_for("acme") == []
    events = [e["event"] for e in audit.entries()]
    assert events == ["portfolio_reviewed"]                                  # audited, and nothing order-related
    assert audit.entries()[0]["details"]["risk_status"] in ("within", "above", "well above")


@pytest.mark.parametrize("change", [
    {"holdings": []},
    {"holdings": [{"ticker": "AAPL", "market_value": -5}]},
    {"holdings": [{"ticker": "AAPL", "market_value": 0}]},
    {"holdings": [{"ticker": "AAPL"}]},
    {"holdings": [{"ticker": "AAPL", "shares": 10}]},
    {"holdings": [{"ticker": "AAPL", "market_value": 10, "shares": 1, "price": 10}]},
    {"holdings": [{"ticker": "drop table", "market_value": 10}]},
    {"profile": {"risk_tolerance": "yolo", "goal": "retirement", "horizon_years": 5}},
    {"profile": {"risk_tolerance": "moderate", "goal": "lottery", "horizon_years": 5}},
    {"profile": {"risk_tolerance": "moderate", "goal": "growth", "horizon_years": 0}},
    {"concentration_limit": 0},
    {"period": "10y"},
])
def test_invalid_input_is_rejected_with_422(setup, change):
    client, _, _, calls = setup()
    response = client.post("/customers/acme/portfolio-review", json={**BODY, **change}, headers=ACME)
    assert response.status_code == 422, change
    assert calls == []                                                       # rejected before any download


def test_too_little_price_history_is_a_422_with_the_reason(setup):
    import pandas as pd

    short = lambda ticker, period: pd.DataFrame({"Close": [100.0, 101.0, 102.0]},  # noqa: E731
                                                 index=pd.bdate_range("2026-01-01", periods=3))
    client, _, _, _ = setup(price_loader=short)
    response = client.post("/customers/acme/portfolio-review", json=BODY, headers=ACME)
    assert response.status_code == 422 and "at least 30" in response.json()["detail"]


def test_price_data_outage_is_a_502(setup):
    def down(ticker, period):
        raise ConnectionError("yahoo is down")

    client, _, _, _ = setup(price_loader=down)
    assert client.post("/customers/acme/portfolio-review", json=BODY, headers=ACME).status_code == 502


def test_customers_can_only_review_their_own_portfolio(setup):
    client, audit, _, calls = setup()
    assert client.post("/customers/acme/portfolio-review", json=BODY).status_code == 401
    other = client.post("/customers/acme/portfolio-review", json=BODY, headers=GLOBEX)
    assert other.status_code == 403 and calls == [] and audit.entries() == []
    assert client.post("/customers/acme/portfolio-review", json=BODY, headers=ADMIN).status_code == 200


def test_reviews_are_rate_limited_per_customer(setup):
    now = [0.0]
    client, _, _, _ = setup(rate_limiter=RateLimiter(per_minute=1, clock=lambda: now[0]))
    assert client.post("/customers/acme/portfolio-review", json=BODY, headers=ACME).status_code == 200
    limited = client.post("/customers/acme/portfolio-review", json=BODY, headers=ACME)
    assert limited.status_code == 429 and "Retry-After" in limited.headers
    assert client.post("/customers/globex/portfolio-review", json=BODY, headers=GLOBEX).status_code == 200


def test_the_ai_rewrite_is_used_only_when_a_model_is_passed_in(setup):
    reply = "AAPL is 60% of your money, more than the 20% we suggest for one holding."
    model = FakeModel([AIMessage(content=reply)])
    client, _, _, _ = setup(review_service=PortfolioReviewService(price_loader=_fake_price_loader([]), model=model))
    summary = client.post("/customers/acme/portfolio-review", json=BODY, headers=ACME).json()["summary"]
    assert summary["source"] == "llm" and summary["skill"] == "portfolio_summary@1.0.0"
    assert summary["text"] == f"{reply} {NOT_ADVICE}"
