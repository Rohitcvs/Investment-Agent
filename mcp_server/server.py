"""
MCP server for the Investment Agent.

MCP (Model Context Protocol) lets an AI assistant such as Claude Desktop or
Claude Code call this project's features as tools. This server is a thin
client over the REST API: every tool makes an ordinary API call with the
customer's API key, so the API's authentication, ownership checks, rate
limits and audit trail all still apply. The server adds no new permissions.

What the tools can and can't do:
- Read: health, skills, reports, orders, portfolio risk.
- Start an analysis: the same as POST /reports, including its rate limit.
- Never: approve a report, approve or place an order, or change trading settings.
  Those decisions stay with a person in the app, so an assistant can't approve
  its own work.

Run it (Claude Desktop starts it for you once configured):
    INVESTMENT_AGENT_URL=http://localhost:8000 INVESTMENT_AGENT_API_KEY=... python -m mcp_server.server
"""
from __future__ import annotations

import os
import time

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

INSTRUCTIONS = (
    "Tools for the Investment Agent, a multi-agent stock analysis system. Reports are research, "
    "not financial advice. A person approves every report and every order in the app itself; "
    "these tools can't approve anything."
)


class ApiError(ToolError):
    """The API refused a request or couldn't be reached.

    A ToolError, so MCP sends the message back to the assistant as a tool error
    (the API's messages are written to be safe to show) instead of hiding it.
    """


class ApiClient:
    """Calls the Investment Agent REST API with one customer's API key."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 http: httpx.Client | None = None, timeout: float = 30.0):
        base_url = base_url or os.getenv("INVESTMENT_AGENT_URL", "http://localhost:8000")
        api_key = api_key if api_key is not None else os.getenv("INVESTMENT_AGENT_API_KEY", "")
        headers = {"X-API-Key": api_key} if api_key else {}
        self._http = http or httpx.Client(base_url=base_url, headers=headers, timeout=timeout)
        if http is not None and api_key:
            self._http.headers["X-API-Key"] = api_key

    def request(self, method: str, path: str, **kwargs):
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"Could not reach the Investment Agent API: {exc}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(f"API returned {response.status_code}: {detail}")
        return response.json()


IN_PROGRESS = {"queued", "running"}
NEXT_STEPS = {
    "awaiting_approval": "The report is waiting for a person to approve it in the app. This tool can't approve it.",
    "awaiting_order_approval": "A proposed order is waiting for the customer to approve it in the app. "
                               "This tool can't approve or place orders.",
    "queued": "Still running. Check again with get_report.",
    "running": "Still running. Check again with get_report.",
}


def _report_summary(run: dict) -> dict:
    """The fields an assistant needs, without the full message history."""
    keys = ("run_id", "ticker", "status", "recommendation", "report", "error", "pending_question",
            "skill_versions", "order")
    summary = {k: run[k] for k in keys if k in run}
    if run.get("status") in NEXT_STEPS:
        summary["next_step"] = NEXT_STEPS[run["status"]]
    return summary


def build_server(client: ApiClient | None = None, poll_interval: float = 2.0) -> MCPServer:
    client = client or ApiClient()
    server = MCPServer("investment-agent", instructions=INSTRUCTIONS)

    @server.tool()
    def health() -> dict:
        """Check the API is up and show which models and trading mode it uses."""
        return client.request("GET", "/health")

    @server.tool()
    def list_skills() -> dict:
        """List every versioned prompt skill (for example writer@1.1.0) the agents use."""
        return {"skills": client.request("GET", "/skills")}

    @server.tool()
    def get_report(run_id: str) -> dict:
        """Get a report's status, recommendation and text by its run ID."""
        return _report_summary(client.request("GET", f"/reports/{run_id}"))

    @server.tool()
    def portfolio_risk(tickers: str, weights: str | None = None, confidence: float = 0.95,
                       horizon_days: int = 1, portfolio_value: float = 1_000_000) -> dict:
        """Value at Risk and Expected Shortfall for a portfolio.

        tickers: comma-separated, e.g. "SPY,AAPL,MSFT". weights: comma-separated and adding up
        to 1 (equal weights if left out). Uses one year of daily prices.
        """
        params = {"tickers": tickers, "confidence": confidence, "horizon": horizon_days,
                  "portfolio_value": portfolio_value}
        if weights:
            params["weights"] = weights
        return client.request("GET", "/risk/var", params=params)

    @server.tool()
    def start_analysis(ticker: str, wait_seconds: int = 120, request_id: str | None = None) -> dict:
        """Start a stock analysis (research, technical analysis, a written report and a review).

        Waits up to wait_seconds (max 300) for it to finish or pause for approval, then returns
        its status; if it's still running, check later with get_report. A full run makes several
        LLM calls and counts toward the customer's rate limit, so don't start the same ticker
        twice: pass the same request_id when retrying and the API returns the original run.
        """
        headers = {"Idempotency-Key": request_id} if request_id else {}
        run = client.request("POST", "/reports", params={"async_mode": "true"},
                             json={"ticker": ticker}, headers=headers)
        deadline = time.monotonic() + max(0, min(wait_seconds, 300))
        while run.get("status") in IN_PROGRESS and time.monotonic() < deadline:
            time.sleep(poll_interval)
            run = client.request("GET", f"/reports/{run['run_id']}")
        return _report_summary(run)

    @server.tool()
    def list_orders(limit: int = 20) -> dict:
        """List this customer's orders, newest first: proposed, blocked, placed, filled or cancelled."""
        return {"orders": client.request("GET", "/orders", params={"limit": max(1, min(limit, 200))})}

    @server.tool()
    def get_order(client_order_id: str) -> dict:
        """Get one order by its client_order_id, with the latest fill status from the broker."""
        return client.request("GET", f"/orders/{client_order_id}")

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
