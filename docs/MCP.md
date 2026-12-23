# MCP server

The MCP server lets an AI assistant such as Claude Desktop or Claude Code use the Investment Agent as a set of tools. You can ask "Analyze NVDA", "What's the 99% VaR of 60% SPY and 40% AAPL?" or "Review my client's portfolio: 60% AAPL, the rest split across MSFT, JNJ, KO and XOM; they're moderate and saving for retirement", and the assistant calls this project's API to answer. Back to the [README](../README.md).

## How it works

[MCP (Model Context Protocol)](https://modelcontextprotocol.io) is an open standard for connecting AI assistants to tools. `mcp_server/server.py` is a thin client over the REST API: every tool makes an ordinary API request with one customer's API key. So authentication, per-customer data isolation, rate limits and the audit trail all still apply, and the MCP server has no permissions of its own.

```
Claude Desktop / Claude Code  --MCP (stdio)-->  mcp_server/server.py  --HTTP + X-API-Key-->  REST API  -->  agents, risk, orders
```

## Tools

| Tool | What it does |
|---|---|
| `health` | Checks the API is up; shows the models and trading mode |
| `list_skills` | Lists the versioned prompt skills, e.g. `writer@1.1.0` |
| `start_analysis` | Starts an analysis and waits up to 2 minutes (configurable, max 5) for it to finish or pause for approval. A `request_id` makes retries safe: the same ID returns the original run instead of paying for a second one |
| `get_report` | A report's status, recommendation, text and next step |
| `portfolio_risk` | Value at Risk and Expected Shortfall for any weighted portfolio |
| `portfolio_review` | Reviews a client's holdings against their risk tolerance: concentration (largest position, top 3, HHI, effective holdings), diversification, VaR/ES against the tolerance limits, rebalancing suggestions with reasons and a plain-English summary. **Advisory only** and annotated read-only: it never creates, proposes or places an order. Reviews the customer set in `INVESTMENT_AGENT_CUSTOMER_ID` unless `customer_id` is given, and the API refuses another customer's portfolio |
| `list_orders`, `get_order` | The customer's orders and their latest fill status |

**There is deliberately no tool to approve a report, approve or place an order, or change trading settings.** When a run pauses, the tool tells the assistant that a person has to decide in the app. An assistant can analyze freely but can never approve its own work, which keeps the project's rule: analysis runs freely; actions need approval.

## Setup

1. Start the API with authentication on. In `.env`, give each customer a key, for example `API_KEYS=key-abc=acme`, then run:

   ```bash
   uvicorn server.api:app
   ```

2. Install the MCP package if you haven't (it's in `requirements.txt`): `pip install "mcp>=2.3.0"`.

3. Connect an assistant, using that customer's key.

### Claude Desktop

Open **Settings → Developer → Edit Config** and add the server to `claude_desktop_config.json` (on Windows it's in `%APPDATA%\Claude\`). Use full paths: the project's Python and `mcp_server/server.py`. The server only needs `httpx` and `mcp`, so it runs directly as a script.

```json
{
  "mcpServers": {
    "investment-agent": {
      "command": "C:\\path\\to\\Investment-Agent\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\Investment-Agent\\mcp_server\\server.py"],
      "env": {
        "INVESTMENT_AGENT_URL": "http://127.0.0.1:8000",
        "INVESTMENT_AGENT_API_KEY": "key-abc",
        "INVESTMENT_AGENT_CUSTOMER_ID": "acme"
      }
    }
  }
}
```

On macOS or Linux, use `.venv/bin/python` and forward slashes. Restart Claude Desktop; the tools appear under the tools icon in the chat box.

### Claude Code

From the project folder:

```bash
claude mcp add investment-agent -e INVESTMENT_AGENT_URL=http://127.0.0.1:8000 -e INVESTMENT_AGENT_API_KEY=key-abc -e INVESTMENT_AGENT_CUSTOMER_ID=acme -- python -m mcp_server.server
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `INVESTMENT_AGENT_URL` | `http://localhost:8000` | Where the REST API runs |
| `INVESTMENT_AGENT_API_KEY` | none | The customer's API key, sent as `X-API-Key` |
| `INVESTMENT_AGENT_CUSTOMER_ID` | none | The customer that key belongs to, used by `portfolio_review`. The API still checks that the key matches |

Keep the key in the assistant's config, not in the code or the repo. It's a customer key, so the assistant sees only that customer's reports and orders.

## Tests

`tests/test_mcp_server.py` calls each tool the way an assistant does, against the real API with scripted models (no API keys needed). It checks that no tool can approve or place anything, that runs stop at human approval, that retries with the same `request_id` reuse the run, that rate limits and bad input come back as clear tool errors, and that one customer can't read another's reports or orders. For `portfolio_review` it checks the read-only annotation, that a review creates no orders, that another customer's portfolio is refused (`403`), and that bad input comes back as a `422` tool error.
