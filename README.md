# Multi-Agent Investment Analysis

[![CI](https://github.com/Rohitcvs/Investment-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Rohitcvs/Investment-Agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/built%20with-LangGraph-1C3C3C)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A stock analysis system where specialized AI agents research a company, analyze its price trends, write a Buy/Hold/Sell report, review each other's work, and wait for a person's approval before anything is saved. Customers can also turn on order placement: the approved recommendation becomes a proposed order that is checked against their limits and only placed after they approve it, in paper (simulated) trading by default. Built with LangGraph.

It started as a prototype. This version hardens it into something closer to a production agent system: guardrails, human approval, an audit trail, observability, evaluations, retries and caching, a secured REST API, an MCP server for AI assistants, and CI. The full system design (architecture, data model, failure modes, scaling path) is in [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md).

> A learning project. Reports are not investment advice.

## Why I built it

I didn't just want to use AI agents. I wanted to understand how they really work underneath: how agents hand work to each other and share state, how you stop one from looping forever, how much it should be trusted to act on its own, and how you'd know if it was quietly getting things wrong. Building a complete system was the only way I knew to answer those questions. Stock analysis made a great testbed, because it naturally splits into separate jobs (research, technical analysis, writing, and review), and because a report is only useful if it's grounded in real numbers, mistakes are easy to spot.

That's exactly what happened. My first version produced convincing reports, but when I traced the data step by step, the writer was receiving the agents' *requests* for data instead of the data itself. Nothing crashed; the output just looked right. That lesson, that a good-looking answer isn't proof a system works, is what drove everything after it. Each layer in this version exists because I wanted to understand one more part of building agents people can trust: guardrails and human approval to learn where autonomy should stop, tracing to see what every step really did, evaluations to measure quality instead of eyeballing it, and retries, caching, and an API to see what it takes to make an agent reliable in real use.

## How it works

```mermaid
graph LR
    S([start]) --> V[validate input]
    V -->|invalid| E([end])
    V --> R[research agent]
    V --> T[technical agent]
    R --> RC[recall related past reports]
    T --> RC
    RC --> W[writer]
    W --> C[critic]
    C -->|revise, max 3| W
    C -->|approved and output check passes| A{human approval}
    A -->|approve| M[save to memory + index for recall]
    A -->|reject| E
    M -->|trading off| E
    M -->|trading on| P[plan order + pre-trade checks]
    P -->|no order or blocked| E
    P --> OA{customer approves order}
    OA -->|reject| E
    OA -->|approve| PL[re-check, then place order]
    PL --> E
```

| Step | What it does |
|---|---|
| **Validate** | Rejects anything that isn't a valid ticker before any tokens are spent |
| **Research agent** | Fetches price data, recent news, and past reports for the ticker (ReAct tool loop) |
| **Technical agent** | Computes RSI, MACD, SMA-20 and 20-day Bollinger Bands (ReAct tool loop) |
| **Recall** | Finds this customer's related approved reports in a Chroma vector index and passes short excerpts to the writer as background ([RAG](#memory-of-past-reports-rag)). Skipped when RAG is off; if the index fails, the run goes on without it |
| **Writer** | Combines both into a report, using only the data provided, that ends with one fixed line: `Recommendation: BUY`, `HOLD` or `SELL`. Only that line is read; with no single clear line, the report is sent back and no order is ever planned |
| **Critic** | Checks recency, grounding, and clarity; approves or sends feedback, up to 3 revisions |
| **Approval** | Pauses the run until a person approves or rejects the report |
| **Memory** | Saves the approved report per ticker, and adds it to the vector index so later runs for the same customer can recall it. Only approved reports are saved or indexed |
| **Plan order** *(optional)* | Plain code turns Buy/Sell into a limit order sized to the customer's limits (Hold: no order) and runs pre-trade checks |
| **Order approval** | Pauses until the customer approves this exact order (always required in live mode) |
| **Place order** | Checks again with fresh prices, then places the order through the broker and records it |

Research and technical analysis run **in parallel**, since neither depends on the other; recall waits for both, then the writer starts. Revisions loop back to the writer without searching again.

## Production layers

| Layer | What's implemented | Where |
|---|---|---|
| **Guardrails** | Input validation; a step limit on each sub-agent's tool loop; critic with revision cap; a code-based output check the critic can't skip; web results wrapped as untrusted data with injection phrases removed; read-only tools for agents; human approval before saving | `agents/guardrails.py`, `agents/graph.py`, `agents/tools.py` |
| **Audit** | Every decision (input rejected, critic verdict, approval, save) logged with its trace ID | `core/audit.py`, `GET /audit` |
| **Observability** | JSON logs with a trace ID per run; per-step timing and token usage; optional LangSmith tracing | `core/observability.py` |
| **Evaluation** | Fixed ticker dataset; scorers for recommendation, disclaimer, and grounding (do the report's numbers appear in the source data?); optional LLM judge; comparison against a baseline run | `evals/` |
| **Resilience** | Retries with exponential backoff on data downloads; time-based cache | `core/resilience.py`, `core/market_data.py` |
| **Optimization** | Price history fetched once and shared by the agents' tools and `risk/`; cheaper model for the critic; cost estimate per run | `core/market_data.py`, `core/settings.py`, `server/service.py` |
| **Serving** | REST API with an approval workflow; Streamlit UI with Approve/Reject | `server/api.py`, `playground.py` |
| **Security** | API keys mapped to customers, so each customer only sees its own runs and context; admin-only audit and metrics; per-customer rate limit (token bucket); `Idempotency-Key` so a retried request never starts a second paid run | `server/security.py`, `server/api.py`, `core/store.py` |
| **Versioned skills** | Every prompt is a registered, versioned skill (e.g. `writer@1.1.0`); runs record the versions they used; pin an old version to roll back without a code change | `agents/skills.py`, `GET /skills` |
| **Memory of past reports (RAG)** | Approved reports chunked, embedded (OpenAI `text-embedding-3-small`) and stored in Chroma; a recall step finds the customer's related past reports (cosine distance, relevance threshold) for the writer. Searches are limited to one customer; only approved reports are indexed; failures never stop a run | `agents/report_index.py`, `agents/graph.py` |
| **Customer context** | Validated per-customer profile (risk tolerance, time horizon, notes), loaded once per run and read by the writer and critic | `agents/context.py`, `/customers/{id}/context` |
| **Persistence** | SQLite checkpointer, so a run paused for approval survives a restart; a run store records every run's status, trace ID, cost and latency | `core/store.py` |
| **Async processing** | `?async_mode=true` returns `202` right away and runs the analysis on a worker thread; crashed runs are recorded as `failed`, never lost | `server/service.py` |
| **Deployment gate and hypercare** | A release only ships if eval results meet the thresholds; after release, `/metrics` tracks failure rate, approval rate, latency and cost | `evals/gate.py`, `evals/thresholds.json`, `GET /metrics` |
| **Order placement** | Off by default. `Broker` interface with a `FakeBroker` (tests) and Alpaca (paper by default, live only with `LIVE_TRADING_CONFIRMED=true` and separate keys); rule-based sizing with limit orders; pre-trade checks (kill switch, market hours, per-order, per-day and per-stock limits, cash, holdings, price sanity), run before approval and again right before placing; customer approval per order; unique `client_order_id` per order; every order stored and audited | `trading/orders.py`, `agents/graph.py`, `/customers/{id}/trading`, `/orders` |
| **Risk analytics** | Value at Risk three ways (historical, parametric, Monte Carlo) and Expected Shortfall for any weighted portfolio; rolling VaR backtest with Kupiec's test; Black-Scholes price and greeks; a 1-day 95% VaR/ES tool for the technical agent, which adds a short "Risk" section to reports | `risk/`, `agents/tools.py`, `GET /risk/var` |
| **Client portfolio review** | Advisory only: concentration (largest position, top 3, HHI, effective holdings), diversification (average correlation, volatility), 1-day 95% VaR/ES against limits for the client's risk tolerance, rebalancing suggestions with reasons, and a plain-English client summary (template by default; an optional LLM rewrite must pass number and ticker grounding checks). Never creates an order | `risk/portfolio_review.py`, `agents/portfolio_summary.py`, `POST /customers/{id}/portfolio-review` |
| **MCP server** | Lets Claude Desktop or Claude Code use the system as tools: start analyses, read reports and orders, calculate portfolio risk, review a client's portfolio. A thin client over the REST API, so auth, tenant isolation and rate limits still apply; deliberately no tool can approve or place anything | `mcp_server/server.py`, [docs/MCP.md](docs/MCP.md) |
| **Delivery** | 251 tests with scripted fake models (no API keys needed); CI runs lint, tests and a Docker build on every PR; Dependabot keeps dependencies current; non-root Docker image with a health check | `tests/`, `.github/`, `Dockerfile` |

## Project structure

```
agents/               The AI side
  graph.py            LangGraph workflow: state, nodes, routing
  tools.py            Data, indicator, search, formatting and memory tools
  skills.py           Versioned skill registry (every prompt lives here)
  guardrails.py       Input, untrusted-content and output checks
  context.py          Per-customer context store
  report_index.py     Chroma index of approved reports, searched per customer (RAG memory)
  portfolio_summary.py  Client summary of a portfolio review, with an optional grounded LLM rewrite
trading/
  orders.py           Brokers (fake, Alpaca paper/live), order planning, pre-trade checks, order store
risk/                 Market-risk analytics (NumPy, pandas, SciPy; no LLM)
  returns.py          Prices to daily log returns to portfolio returns
  var.py              Historical, parametric and Monte Carlo VaR, and Expected Shortfall
  backtest.py         Rolling VaR backtest and Kupiec's proportion-of-failures test
  greeks.py           Black-Scholes price, delta, gamma, vega, theta, rho
  portfolio_review.py Client portfolio review: concentration, diversification, risk vs. tolerance, rebalancing
server/               Serving the system
  api.py              FastAPI REST API
  security.py         API-key auth, tenant isolation, rate limiting
  service.py          Start (sync or async), pause, resume and inspect runs; portfolio reviews
mcp_server/
  server.py           MCP server: the API's features as tools for AI assistants
core/                 Shared platform pieces
  settings.py         All configuration, from environment variables
  market_data.py      Cached, retried Yahoo Finance price history (shared by tools and risk/)
  store.py            SQLite checkpointer and run store (status, cost, metrics)
  audit.py            Append-only decision log
  observability.py    Trace IDs, structured logs, usage and cost tracking
  resilience.py       Retries and caching
evals/                Dataset, scorers, evaluation runner and deployment gate
tests/                Unit and integration tests
docs/                 System design and MCP setup
playground.py         Streamlit UI
requirements.txt      Runtime dependencies (what the Docker image installs)
requirements-dev.txt  Runtime plus pytest and ruff
pyproject.toml        pytest and ruff settings
.github/              CI workflow (lint, tests, Docker build) and Dependabot
```

## Running it

```bash
pip install -r requirements-dev.txt   # app plus test and lint tools (requirements.txt alone for production)
cp .env.example .env                  # then add your OPENAI_API_KEY

pytest -v                             # 251 tests, no API key or broker needed
ruff check .                          # lint (the same check CI runs)
streamlit run playground.py           # UI with Approve/Reject
uvicorn server.api:app --reload       # REST API, docs at http://127.0.0.1:8000/docs
python -m evals.run_evals --gate      # evaluation run over 10 tickers, then the deployment gate
python -m mcp_server.server           # MCP server for Claude Desktop/Code (see docs/MCP.md)
```

Or run the API in Docker:

```bash
docker build -t investment-agent .
docker run -p 8000:8000 --env-file .env investment-agent
```

### API

Set `API_KEYS` (and optionally `ADMIN_API_KEYS`) in `.env` to turn on authentication, then send `X-API-Key` with each request. With no keys set, auth is off for local development.

| Endpoint | Purpose |
|---|---|
| `PUT /customers/{id}/context` `{"risk_tolerance": "low"}` | Set a customer's context (`GET` reads it) |
| `POST /reports` `{"ticker": "AAPL"}` | Start an analysis; returns `awaiting_approval` with the draft. Optional `Idempotency-Key` header; rate limited per customer |
| `POST /reports?async_mode=true` | Same, but returns `202` immediately; poll `GET /reports/{run_id}` |
| `POST /reports/{run_id}/decision` `{"approved": true}` | Approve or reject the draft |
| `GET /reports/{run_id}` | Status, report, and metrics (time, tokens, estimated cost) |
| `GET /audit?ticker=AAPL` | Every decision made for a ticker (admin) |
| `GET /risk/var?tickers=SPY,AAPL,MSFT&weights=0.4,0.3,0.3` | VaR and Expected Shortfall for a portfolio; optional `confidence` (0.95), `horizon` days (1), `method` (`all`, `historical`, `parametric`, `monte_carlo`), `portfolio_value` (1,000,000), `period` (`1y`, `2y`, `5y`). Needs an API key; rate limited per customer |
| `POST /customers/{id}/portfolio-review` | Review a client's holdings against their risk tolerance: metrics, rebalancing suggestions and a plain-English summary. Advisory only, never creates an order. A customer key can only review its own portfolio; shares the `/risk/var` rate limit (see [Client portfolio review](#client-portfolio-review)) |
| `GET /skills` | Every registered skill and version |
| `GET /metrics?hours=24` | Recent runs: counts by status, failure rate, approval rate, latency, cost (admin) |
| `PUT /customers/{id}/trading` `{"enabled": true, "max_order_usd": 500}` | Turn order placement on and set the customer's limits, never above the system's (`GET` reads them) |
| `GET /orders` | The customer's orders: proposed, blocked, placed, filled, cancelled |
| `GET /orders/{client_order_id}` | One order, refreshed from the broker |
| `POST /orders/{client_order_id}/cancel` | Cancel an order that hasn't filled (also stops one still waiting for approval) |
| `GET /health` | Status, configured models, and trading mode |

With trading on, a run pauses a second time with status `awaiting_order_approval` and a plain-English question (for example "Place this PAPER order: buy 4 AAPL at a limit of $100.50?"). Approve or reject it with the same `POST /reports/{run_id}/decision`.

## Risk analytics

The `risk/` package measures how much a portfolio could lose. It's plain NumPy, pandas and SciPy, with no LLM involved, and it loads prices through the same cached Yahoo Finance loader the agents use.

**Value at Risk (VaR)** answers "what loss won't we exceed on 95% (or 99%) of days?" A 1-day 95% VaR of 2% means a loss of 2% or more on about 1 day in 20. **Expected Shortfall (ES)** is the average loss on those worst days, the part VaR says nothing about, so ES is always at least VaR. Both are reported as positive numbers, in percent and in dollars.

| Method | How it works | Main assumption |
|---|---|---|
| **Historical simulation** | Replays the portfolio's actual past daily returns and takes the 5th-worst percentile | The future looks like the window it saw; it can't see a loss that never happened |
| **Parametric** (variance-covariance) | VaR = z × portfolio volatility − mean, from the assets' mean returns and covariance matrix | Returns are **normal**, so fat tails (crashes) are understated |
| **Monte Carlo** | Simulates 10,000 days of correlated returns (Cholesky factor of the covariance matrix, fixed seed) and takes the percentile of the simulated losses | Also normal here, so it lands close to the parametric answer; its strength is portfolios that aren't linear, such as options |

Assumptions to keep in mind:

- **Square-root-of-time.** Every method computes a 1-day figure and scales it by √horizon (10-day VaR ≈ 3.16 × 1-day VaR). That assumes days are independent with constant volatility, which is a simplification: volatility clusters.
- **Constant weights.** Portfolio returns are the weighted sum of the assets' simple returns each day (daily rebalancing).
- **Black-Scholes** (`risk/greeks.py`) assumes constant volatility and interest rates and European exercise. Vega and rho are per 1.00 change (divide by 100 for per percentage point), theta is per year (divide by 365 for per day).

**Backtest.** `backtest_var` checks historical VaR the way a risk desk would. Each day it estimates VaR from the previous 250 days, then counts an *exception* if that day's loss was bigger. A 95% VaR should be broken on about 5% of days. **Kupiec's test** turns the count into a p-value: below 0.05 means the exception rate is too far from the expected one to be luck, and the model is rejected.

```python
from risk import backtest_var, compute_var, load_prices, log_returns, portfolio_returns

returns = log_returns(load_prices(["SPY", "AAPL", "MSFT"], period="2y"))
weights = [1 / 3, 1 / 3, 1 / 3]
for r in compute_var(returns, weights, confidences=(0.95, 0.99), horizon_days=1, portfolio_value=1_000_000):
    print(r.method, r.confidence, f"VaR ${r.var_usd:,.0f}", f"ES ${r.es_usd:,.0f}")
print(backtest_var(portfolio_returns(returns, weights), window=250, confidence=0.95))
```

Or over the API: `GET /risk/var?tickers=SPY,AAPL,MSFT&confidence=0.99&horizon=10&period=2y`.

**Example on real data:** SPY, AAPL and MSFT, equal-weighted, $1,000,000, daily prices from 2024-12-19 to 2026-12-18 (500 daily returns; run on 2026-12-20):

| 1-day | VaR 95% | ES 95% | VaR 99% | ES 99% |
|---|---|---|---|---|
| Historical | 1.85% ($18,530) | 2.80% ($28,005) | 3.19% ($31,897) | 4.32% ($43,220) |
| Parametric | 2.10% ($20,960) | 2.64% ($26,422) | 2.99% ($29,867) | 3.43% ($34,296) |
| Monte Carlo | 2.09% ($20,874) | 2.59% ($25,863) | 2.86% ($28,595) | 3.27% ($32,653) |

The normal-based methods put the 95% VaR a little higher than history does. They understate the tail, though: historical 99% VaR and every historical ES are larger, the signature of fat tails. Backtest over the last 250 days: at 95%, **16 exceptions against 12.5 expected** (6.4%), Kupiec p-value 0.33; at 99%, **3 against 2.5** (1.2%), p-value 0.76. Neither is rejected. Numbers change as new prices arrive.

The technical agent also has a `Risk_Metrics_Calculator` tool (1-day 95% historical VaR and ES on a $10,000 position), and the writer adds a two- or three-sentence "Risk" section when those figures are present (`technical@1.1.0`, `writer@1.2.0`).

## Memory of past reports (RAG)

The writer can draw on what was said before. **Retrieval-augmented generation (RAG)** here means: before the writer drafts a report, the system *retrieves* this customer's related approved reports and adds short excerpts to the writer's prompt.

1. **Indexing, after approval only.** When a person approves a report, the memory step splits it into chunks of about 1,000 characters (without the title and disclaimer, which every report shares), turns each chunk into an embedding with OpenAI's `text-embedding-3-small`, and stores the chunks in a [Chroma](https://www.trychroma.com) vector database with the ticker, customer, run ID and date. A draft waiting for approval, or a rejected one, is never indexed.
2. **Recall, before the writer.** After research and technical analysis, the recall step searches the index with the ticker and the new research and technical summaries. It looks only at **this customer's** reports, keeps only hits within a cosine distance of 0.75 (closer is more similar), and passes the best excerpt from up to 3 past reports to the writer as "Past approved reports for this customer".
3. **Background, not facts.** The writer is told to take figures from the current data and to use past reports only to explain what has changed, so old numbers don't reappear as new ones. `GET /reports/{run_id}` shows which past reports the writer saw, and the audit log records `related_reports_recalled`, `report_indexed` and `report_index_failed`.

If the index can't be opened or a search fails, the run carries on without past reports; if indexing fails, the report is still saved. With `RAG_ENABLED=false` the workflow behaves exactly as before. Evaluation runs keep memory off so their results stay comparable.

| Setting | Default | Meaning |
|---|---|---|
| `RAG_ENABLED` | `true` | Index approved reports and recall them for the writer |
| `VECTOR_DIR` | `report_index` | Where Chroma keeps the index (git-ignored) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI model used for embeddings (uses `OPENAI_API_KEY`) |
| `RAG_TOP_K` | `3` | Most related reports given to the writer |

## Client portfolio review

A wealth advisor gives the system a client's holdings, goal, time horizon and risk tolerance (`conservative`, `moderate` or `aggressive`). It explains how risky the portfolio is in plain English and suggests how to rebalance. **It is advisory only:** it returns numbers and suggestions, never creates, proposes or places an order, and `risk/portfolio_review.py` imports nothing from `trading/`.

What it measures:

- **Concentration:** the largest position, the top 3, and the Herfindahl-Hirschman Index (HHI, the sum of squared weights: 1.0 for one stock, 0.2 for five equal ones). Its inverse is the *effective number of holdings*: 60% in one stock out of five behaves like 2.5 equal holdings. Any position above 20% is flagged.
- **Diversification:** the average correlation between holdings (near 1 means they move together, so owning several helps little) and annual volatility.
- **Risk vs. tolerance:** the 1-day 95% Value at Risk and Expected Shortfall (from `risk/var.py`) and volatility, compared with the limits for the client's tolerance: `within`, `above`, or `well above` (more than 1.5×).

| Tolerance | Max 1-day 95% VaR | Max annual volatility |
|---|---|---|
| Conservative | 1.0% | 10% |
| Moderate | 1.75% | 16% |
| Aggressive | 3.0% | 28% |

The limits live in one constant, `TOLERANCE_LIMITS`. They're consistent with each other: for normal returns, 1-day 95% VaR is about 0.104 × annual volatility.

- **Rebalancing suggestions:** trim any position above 20% and spread the excess over the other holdings. If the portfolio is still too risky, hold part of it in cash, assumed to earn 0% over a day, so risk scales down in proportion. Each suggestion has a target weight and a reason, and the response shows the VaR and volatility the targets would have.
- **Client summary:** 5 to 8 sentences built from the numbers by a template, with Value at Risk and correlation each explained once and a "not investment advice" line at the end. A chat model can optionally rewrite it in warmer language (the `portfolio_summary` skill). The rewrite is used only if every number it quotes appears in the computed review and every ticker it names is one the client holds; otherwise the template is returned with the reason. The API and MCP tool use the template unless a model is passed in.

Example: a moderate investor saving for retirement over 20 years, $100,000 with 60% in AAPL and 10% each in MSFT, JNJ, KO and XOM. Daily prices from 2025-12-23 to 2026-12-22, run on 2026-12-22.

```bash
curl -X POST http://127.0.0.1:8000/customers/acme/portfolio-review \
  -H "X-API-Key: key-abc" -H "Content-Type: application/json" -d '{
    "holdings": [{"ticker": "AAPL", "market_value": 60000}, {"ticker": "MSFT", "market_value": 10000},
                 {"ticker": "JNJ", "shares": 50, "price": 200}, {"ticker": "KO", "market_value": 10000},
                 {"ticker": "XOM", "market_value": 10000}],
    "profile": {"risk_tolerance": "moderate", "goal": "retirement", "horizon_years": 20}}'
```

```json
{
  "customer_id": "acme",
  "review": {
    "largest_ticker": "AAPL", "largest_position_pct": 60.0, "top3_pct": 80.0,
    "hhi": 0.4, "effective_holdings": 2.5, "concentrated_positions": ["AAPL"],
    "avg_correlation": 0.09, "volatility_pct": 17.37,
    "var_pct": 1.54, "var_usd": 1537.26, "es_pct": 2.32, "es_usd": 2324.9,
    "limits": {"max_var_95_1d_pct": 1.75, "max_volatility_pct": 16.0},
    "var_status": "within", "volatility_status": "above", "risk_status": "above",
    "suggestions": [
      {"action": "reduce", "ticker": "AAPL", "current_weight_pct": 60.0, "target_weight_pct": 20.0,
       "reason": "AAPL is 60.0% of the portfolio, above the 20.0% limit for one position. ..."},
      {"action": "increase", "ticker": "MSFT", "current_weight_pct": 10.0, "target_weight_pct": 20.0, "reason": "..."}
    ],
    "target_weights_pct": {"AAPL": 20.0, "MSFT": 20.0, "JNJ": 20.0, "KO": 20.0, "XOM": 20.0},
    "target_var_pct": 1.28, "target_volatility_pct": 13.12
  },
  "summary": {"source": "template", "text": "Your $100,000 portfolio holds 5 investments, ... To bring it in line, we'd suggest trimming AAPL from 60% to 20% and spreading that money across the other holdings, which would lower its volatility to about 13.12% and the daily Value at Risk to about 1.28%. This summary is for discussion with your advisor and is not investment advice; ..."},
  "advisory_only": true,
  "note": "Advisory only: these are suggestions for an advisor to discuss with the client. No orders were created, proposed or placed."
}
```

The same five stocks held equally (20% each) give HHI 0.2, 5 effective holdings, 13.12% volatility and a 1.28% VaR: `within` the moderate limits, with no suggestions. Numbers change as new prices arrive.

## Evaluation

`python -m evals.run_evals` runs the system on a fixed set of 10 tickers and reports:

- **Completion rate** and **recommendation rate**
- **Grounding ratio:** share of figures in the report that appear in the agents' source data, a cheap check for made-up numbers
- **Average revisions, latency, tokens, and estimated cost**
- **LLM judge score** (with `--judge`): a 1 to 5 grounding score

Results are saved to `evals/results/`, and `--baseline <file>` compares a new run against an earlier one, so prompt or model changes are judged by numbers, not by a few examples.

### Releasing a prompt or model change

1. Register the change as a **new skill version** in `agents/skills.py` (published versions are never edited).
2. Run `python -m evals.run_evals --gate --baseline <last good run>`. The **deployment gate** fails the release if completion, recommendation, disclaimer or grounding rates drop below `evals/thresholds.json`, or cost or latency go above it.
3. After release, watch `GET /metrics` closely (**hypercare**). If failure or approval rates get worse, **roll back** by pinning the old version: `SKILL_VERSIONS=writer=1.0.0`.

## Design decisions

- **One job per agent, with only the tools it needs.** Focused prompts are more reliable, and each agent can be debugged alone.
- **LLMs for judgment, code for guarantees.** Validation, formatting, saving, and audit logging always happen, so they're plain code rather than something a prompt asks the model to do.
- **Analysis runs freely; actions need approval.** Reading data is low risk. Saving a report that others may rely on goes through a person first, and agents are only given read-only tools.
- **Never trust outside text.** Web results are data, not instructions: they're wrapped and scrubbed before reaching a prompt, and the customer always comes from the API key, never the request body.
- **Every dependency is injectable.** Models, tools, memory, and the audit log are passed into `build_graph`, which is how the whole workflow is tested with scripted models.
- **Fail gracefully.** A data outage is retried; a sub-agent that loops too long stops with a note instead of hanging the run; a crashed background run is recorded as `failed`.
- **Agents recommend; code and people decide what to trade.** The LLM never chooses an order size or calls a broker. Plain code sizes the order from the customer's limits, checks it twice (before approval and right before placing), and nothing is placed without the customer's approval. Live trading is off unless explicitly confirmed with separate keys, and approval can't be turned off in live mode. Placing real-money orders for other people is regulated, so a production version would connect each customer's own account through a registered broker's API (for example Alpaca's Broker API) instead of a shared account.
- **Prompts are versioned like code.** Changing a prompt means publishing a new skill version, so every report can be traced back to the exact prompts that produced it, and a bad release is one setting away from a rollback.

## Next steps

- Add a fundamentals agent (earnings, revenue, valuation), the biggest gap in the analysis today
- Swap SQLite for Postgres and the worker threads for a real queue (SQS or Celery) to run across several servers
- Replace env-variable API keys with OAuth/SSO and hashed, rotatable keys
- Track how recommendations change between runs for the same ticker
- Link each customer's own brokerage account with OAuth (Alpaca Broker API) instead of one shared paper account
- Track paper-trading performance against a buy-and-hold benchmark to measure the recommendations

## License

[MIT](LICENSE). This is a learning project, not investment advice, and nothing here should place real-money orders without your own review.
