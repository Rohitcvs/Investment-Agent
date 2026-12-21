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


def make_mcp(make_graph, api_key="key-acme", **app_options):
    graph, _, _, audit = make_graph(["APPROVED"] * 3, ["Draft: Buy."] * 3, require_approval=True)
    auth = ApiKeyAuth({"key-acme": "acme", "key-globex": "globex"}, {"key-admin"})
    app = create_app(AnalysisService(graph), audit, auth=auth, rate_limiter=RateLimiter(0),
                     price_loader=_fake_price_loader([]), **app_options)
    http = TestClient(app)
    return build_server(ApiClient(api_key=api_key, http=http)), http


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


def test_server_lists_only_read_only_tools(make_graph):
    server, _ = make_mcp(make_graph)
    names = {tool.name for tool in asyncio.run(server.list_tools())}
    assert names == {"health", "list_skills", "get_report", "portfolio_risk"}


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
