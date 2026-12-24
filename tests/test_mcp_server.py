"""The MCP server, called the way an AI assistant calls it, against the real API with scripted models."""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

from mcp_server.server import ApiClient, ApiError, build_server
from server.api import create_app
from server.security import ApiKeyAuth, RateLimiter
from server.service import AnalysisService
from tests.test_api import _fake_price_loader


def make_mcp(make_graph, api_key="key-acme", graph_options=None, customer_id="acme", **app_options):
    graph, _, _, audit = make_graph(["APPROVED"] * 3, ["Draft: Buy.\nRecommendation: BUY"] * 3, require_approval=True,
                                    **(graph_options or {}))
    auth = ApiKeyAuth({"key-acme": "acme", "key-globex": "globex"}, {"key-admin"})
    app_options.setdefault("rate_limiter", RateLimiter(0))  # 0 = no limit
    app = create_app(AnalysisService(graph), audit, auth=auth, price_loader=_fake_price_loader([]), **app_options)
    http = TestClient(app)
    return build_server(ApiClient(api_key=api_key, http=http), poll_interval=0.05, customer_id=customer_id), http


def call(server, name, **args):
    """Call a tool and return its JSON result, as an MCP client would see it."""
    try:
        result = asyncio.run(server.call_tool(name, args))
    except ToolError as exc:  # the assistant receives this message as a tool error
        raise ApiError(str(exc)) from exc
    if result.is_error:
        raise ApiError(result.content[0].text)
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


def test_server_offers_no_tool_that_approves_or_places_anything(make_graph):
    server, _ = make_mcp(make_graph)
    names = {tool.name for tool in asyncio.run(server.list_tools())}
    assert names == {"health", "list_skills", "get_report", "portfolio_risk", "portfolio_review",
                     "start_analysis", "list_orders", "get_order"}
    assert not any(word in name for name in names for word in ("approve", "decide", "place", "cancel", "order_"))


def test_health_and_skills(make_graph):
    server, _ = make_mcp(make_graph)
    assert call(server, "health")["status"] == "ok"
    skills = call(server, "list_skills")["skills"]
    assert skills and all({"name", "version"} <= set(s) for s in skills)


def test_get_report_returns_a_summary_for_the_owner(make_graph):
    server, http = make_mcp(make_graph)
    run = http.post("/reports", json={"ticker": "AAPL"}, headers={"X-API-Key": "key-acme"}).json()
    report = call(server, "get_report", run_id=run["run_id"])
    assert report["status"] == "awaiting_approval" and report["ticker"] == "AAPL"
    assert "messages" not in report  # the assistant gets a summary, not the whole run


def test_a_customer_cannot_read_another_customers_report(make_graph):
    server, http = make_mcp(make_graph, api_key="key-globex")
    run = http.post("/reports", json={"ticker": "AAPL"}, headers={"X-API-Key": "key-acme"}).json()
    with pytest.raises(ApiError, match="404"):
        call(server, "get_report", run_id=run["run_id"])


def test_portfolio_risk(make_graph):
    server, _ = make_mcp(make_graph)
    result = call(server, "portfolio_risk", tickers="SPY,AAPL", weights="0.6,0.4", confidence=0.99)
    assert result["tickers"] == ["SPY", "AAPL"] and result["results"]


def test_api_errors_reach_the_assistant_as_tool_errors(make_graph):
    server, _ = make_mcp(make_graph)
    with pytest.raises(ApiError, match="400"):
        call(server, "portfolio_risk", tickers="drop table")


def test_unreachable_api_gives_a_clear_error():
    import httpx
    client = ApiClient(api_key="k", http=httpx.Client(base_url="http://127.0.0.1:9"))
    with pytest.raises(ApiError, match="Could not reach"):
        client.request("GET", "/health")


# --- Step 2: starting analyses and reading orders -----------------------------------

def test_start_analysis_waits_for_the_run_and_stops_at_human_approval(make_graph):
    server, http = make_mcp(make_graph)
    result = call(server, "start_analysis", ticker="aapl", wait_seconds=30)
    assert result["status"] == "awaiting_approval" and result["ticker"] == "AAPL"
    assert "can't approve" in result["next_step"]
    # Still waiting: nothing the assistant did approved it.
    run = http.get(f"/reports/{result['run_id']}", headers={"X-API-Key": "key-acme"}).json()
    assert run["status"] == "awaiting_approval"


def test_start_analysis_with_no_wait_returns_right_away(make_graph):
    server, _ = make_mcp(make_graph)
    result = call(server, "start_analysis", ticker="AAPL", wait_seconds=0)
    assert result["run_id"] and result["status"] in {"queued", "running", "awaiting_approval"}


def test_retrying_with_the_same_request_id_reuses_the_run(make_graph):
    server, _ = make_mcp(make_graph)
    first = call(server, "start_analysis", ticker="AAPL", request_id="chat-42", wait_seconds=30)
    second = call(server, "start_analysis", ticker="AAPL", request_id="chat-42", wait_seconds=30)
    assert first["run_id"] == second["run_id"]


def test_start_analysis_rejects_a_bad_ticker(make_graph):
    server, _ = make_mcp(make_graph)
    with pytest.raises(ApiError, match="400"):
        call(server, "start_analysis", ticker="drop table")


def test_start_analysis_respects_the_rate_limit(make_graph):
    server, _ = make_mcp(make_graph, rate_limiter=RateLimiter(1))
    call(server, "start_analysis", ticker="AAPL", wait_seconds=0)
    with pytest.raises(ApiError, match="429"):
        call(server, "start_analysis", ticker="MSFT", wait_seconds=0)


def _order_setup(make_graph, api_key="key-acme"):
    from trading.orders import CustomerTradingProfile, FakeBroker, TradingConfig, TradingStore

    config = TradingConfig(enabled=True, mode="paper")
    store = TradingStore()
    store.set_profile("acme", CustomerTradingProfile(enabled=True, max_order_usd=500), config)
    broker = FakeBroker(prices={"AAPL": 100.0}, cash=10_000)
    options = {"trading_config": config, "trading_store": store, "broker_for": lambda customer_id: broker}
    return make_mcp(make_graph, api_key=api_key, graph_options=options, trading_store=store,
                    trading_config=config, broker_for=lambda customer_id: broker)


def test_orders_are_listed_but_only_a_person_can_approve_them(make_graph):
    server, http = _order_setup(make_graph)
    acme = {"X-API-Key": "key-acme"}
    run = call(server, "start_analysis", ticker="AAPL", wait_seconds=30)
    http.post(f"/reports/{run['run_id']}/decision", json={"approved": True}, headers=acme)  # a person approves

    report = call(server, "get_report", run_id=run["run_id"])
    assert report["status"] == "awaiting_order_approval" and "can't approve" in report["next_step"]
    orders = call(server, "list_orders")["orders"]
    assert len(orders) == 1 and orders[0]["status"] == "proposed"
    order = call(server, "get_order", client_order_id=orders[0]["client_order_id"])
    assert order["ticker"] == "AAPL" and order["side"] == "buy"


def test_customers_cannot_read_each_others_orders_through_mcp(make_graph):
    server, http = _order_setup(make_graph, api_key="key-globex")
    acme = {"X-API-Key": "key-acme"}
    run = http.post("/reports", json={"ticker": "AAPL"}, headers=acme).json()
    http.post(f"/reports/{run['run_id']}/decision", json={"approved": True}, headers=acme)
    acme_order = http.get("/orders", headers=acme).json()[0]

    assert call(server, "list_orders")["orders"] == []
    with pytest.raises(ApiError, match="404"):
        call(server, "get_order", client_order_id=acme_order["client_order_id"])


# --- Step 4: client portfolio review (advisory only) --------------------------------

REVIEW_ARGS = {
    "holdings": [{"ticker": "AAPL", "market_value": 60_000}, {"ticker": "MSFT", "market_value": 10_000},
                 {"ticker": "JNJ", "shares": 50, "price": 200.0}, {"ticker": "KO", "market_value": 10_000},
                 {"ticker": "XOM", "market_value": 10_000}],
    "risk_tolerance": "moderate", "goal": "retirement", "horizon_years": 20,
}


def test_portfolio_review_is_marked_read_only():
    server = build_server(ApiClient(api_key="k", http=TestClient(create_app(None, None))), customer_id="acme")
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    review = tools["portfolio_review"]
    assert review.annotations.read_only_hint is True and review.annotations.destructive_hint is False
    assert "Advisory only" in review.description
    assert set(review.input_schema["properties"]) >= {"holdings", "risk_tolerance", "goal", "horizon_years"}


def test_portfolio_review_returns_metrics_suggestions_and_summary_without_orders(make_graph):
    from trading.orders import TradingStore

    store = TradingStore()
    server, _ = make_mcp(make_graph, trading_store=store)
    result = call(server, "portfolio_review", **REVIEW_ARGS)

    assert result["customer_id"] == "acme" and result["advisory_only"] is True
    assert result["review"]["largest_ticker"] == "AAPL" and result["review"]["concentrated_positions"] == ["AAPL"]
    assert result["review"]["suggestions"] and result["summary"]["source"] == "template"
    assert "can't create, propose or place orders" in result["next_step"]
    assert store.orders_for("acme") == []                     # nothing was ordered


def test_portfolio_review_cannot_review_another_customer(make_graph):
    server, _ = make_mcp(make_graph, api_key="key-globex", customer_id="globex")
    with pytest.raises(ApiError, match="403"):
        call(server, "portfolio_review", **REVIEW_ARGS, customer_id="acme")
    assert call(server, "portfolio_review", **REVIEW_ARGS)["customer_id"] == "globex"   # its own is fine


def test_portfolio_review_bad_input_is_a_clear_tool_error(make_graph):
    server, _ = make_mcp(make_graph)
    with pytest.raises(ApiError, match="422"):
        call(server, "portfolio_review", **{**REVIEW_ARGS, "risk_tolerance": "yolo"})
    with pytest.raises(ApiError, match="422"):
        call(server, "portfolio_review", **{**REVIEW_ARGS, "holdings": [{"ticker": "AAPL", "market_value": -1}]})


def test_portfolio_review_needs_a_customer_id(make_graph, monkeypatch):
    monkeypatch.delenv("INVESTMENT_AGENT_CUSTOMER_ID", raising=False)
    server, _ = make_mcp(make_graph, customer_id=None)
    with pytest.raises(ApiError, match="INVESTMENT_AGENT_CUSTOMER_ID"):
        call(server, "portfolio_review", **REVIEW_ARGS)
    monkeypatch.setenv("INVESTMENT_AGENT_CUSTOMER_ID", "acme")
    server, _ = make_mcp(make_graph, customer_id=None)
    assert call(server, "portfolio_review", **REVIEW_ARGS)["customer_id"] == "acme"

