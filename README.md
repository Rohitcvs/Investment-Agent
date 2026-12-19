# Multi-Agent Investment Analysis

[![CI](https://github.com/Rohitcvs/Investment-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Rohitcvs/Investment-Agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/built%20with-LangGraph-1C3C3C)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A stock analysis system where specialized AI agents research a company, analyze its price trends, write a Buy/Hold/Sell report, review each other's work, and wait for a person's approval before anything is saved. Customers can also turn on order placement: the approved recommendation becomes a proposed order that is checked against their limits and only placed after they approve it, in paper (simulated) trading by default. Built with LangGraph.

It started as a prototype. This version hardens it into something closer to a production agent system: guardrails, human approval, an audit trail, observability, evaluations, retries and caching, a secured REST API, and CI. The full system design (architecture, data model, failure modes, scaling path) is in [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md).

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
    R --> W[writer]
    T --> W
    W --> C[critic]
    C -->|revise, max 3| W
    C -->|approved and output check passes| A{human approval}
    A -->|approve| M[save to memory]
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
| **Writer** | Combines both into a report with a Buy/Hold/Sell call, using only the data provided |
| **Critic** | Checks recency, grounding, and clarity; approves or sends feedback, up to 3 revisions |
| **Approval** | Pauses the run until a person approves or rejects the report |
| **Memory** | Saves the approved report per ticker, so the next run has historical context |
| **Plan order** *(optional)* | Plain code turns Buy/Sell into a limit order sized to the customer's limits (Hold: no order) and runs pre-trade checks |
| **Order approval** | Pauses until the customer approves this exact order (always required in live mode) |
| **Place order** | Checks again with fresh prices, then places the order through the broker and records it |

Research and technical analysis run **in parallel**, since neither depends on the other; the writer waits for both.

## Production layers

| Layer | What's implemented | Where |
|---|---|---|
| **Guardrails** | Input validation; a step limit on each sub-agent's tool loop; critic with revision cap; a code-based output check the critic can't skip; web results wrapped as untrusted data with injection phrases removed; read-only tools for agents; human approval before saving | `agents/guardrails.py`, `agents/graph.py`, `agents/tools.py` |
| **Audit** | Every decision (input rejected, critic verdict, approval, save) logged with its trace ID | `core/audit.py`, `GET /audit` |
| **Observability** | JSON logs with a trace ID per run; per-step timing and token usage; optional LangSmith tracing | `core/observability.py` |
| **Evaluation** | Fixed ticker dataset; scorers for recommendation, disclaimer, and grounding (do the report's numbers appear in the source data?); optional LLM judge; comparison against a baseline run | `evals/` |
| **Resilience** | Retries with exponential backoff on data downloads; time-based cache | `core/resilience.py`, `agents/tools.py` |
| **Optimization** | Price history fetched once and shared by both agents; cheaper model for the critic; cost estimate per run | `agents/tools.py`, `core/settings.py`, `server/service.py` |
| **Serving** | REST API with an approval workflow; Streamlit UI with Approve/Reject | `server/api.py`, `playground.py` |
| **Security** | API keys mapped to customers, so each customer only sees its own runs and context; admin-only audit and metrics; per-customer rate limit (token bucket); `Idempotency-Key` so a retried request never starts a second paid run | `server/security.py`, `server/api.py`, `core/store.py` |
| **Versioned skills** | Every prompt is a registered, versioned skill (e.g. `writer@1.1.0`); runs record the versions they used; pin an old version to roll back without a code change | `agents/skills.py`, `GET /skills` |
| **Customer context** | Validated per-customer profile (risk tolerance, time horizon, notes), loaded once per run and read by the writer and critic | `agents/context.py`, `/customers/{id}/context` |
| **Persistence** | SQLite checkpointer, so a run paused for approval survives a restart; a run store records every run's status, trace ID, cost and latency | `core/store.py` |
| **Async processing** | `?async_mode=true` returns `202` right away and runs the analysis on a worker thread; crashed runs are recorded as `failed`, never lost | `server/service.py` |
| **Deployment gate and hypercare** | A release only ships if eval results meet the thresholds; after release, `/metrics` tracks failure rate, approval rate, latency and cost | `evals/gate.py`, `evals/thresholds.json`, `GET /metrics` |
| **Order placement** | Off by default. `Broker` interface with a `FakeBroker` (tests) and Alpaca (paper by default, live only with `LIVE_TRADING_CONFIRMED=true` and separate keys); rule-based sizing with limit orders; pre-trade checks (kill switch, market hours, per-order, per-day and per-stock limits, cash, holdings, price sanity), run before approval and again right before placing; customer approval per order; unique `client_order_id` per order; every order stored and audited | `trading/orders.py`, `agents/graph.py`, `/customers/{id}/trading`, `/orders` |
| **Delivery** | 104 tests with scripted fake models (no API keys needed); CI runs lint, tests and a Docker build on every PR; Dependabot keeps dependencies current; non-root Docker image with a health check | `tests/`, `.github/`, `Dockerfile` |

## Project structure

```
agents/               The AI side
  graph.py            LangGraph workflow: state, nodes, routing
  tools.py            Data, indicator, search, formatting and memory tools
  skills.py           Versioned skill registry (every prompt lives here)
  guardrails.py       Input, untrusted-content and output checks
  context.py          Per-customer context store
trading/
  orders.py           Brokers (fake, Alpaca paper/live), order planning, pre-trade checks, order store
server/               Serving the system
  api.py              FastAPI REST API
  security.py         API-key auth, tenant isolation, rate limiting
  service.py          Start (sync or async), pause, resume and inspect runs
core/                 Shared platform pieces
  settings.py         All configuration, from environment variables
  store.py            SQLite checkpointer and run store (status, cost, metrics)
  audit.py            Append-only decision log
  observability.py    Trace IDs, structured logs, usage and cost tracking
  resilience.py       Retries and caching
evals/                Dataset, scorers, evaluation runner and deployment gate
tests/                Unit and integration tests
docs/                 System design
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

pytest -v                             # 104 tests, no API key or broker needed
ruff check .                          # lint (the same check CI runs)
streamlit run playground.py           # UI with Approve/Reject
uvicorn server.api:app --reload       # REST API, docs at http://127.0.0.1:8000/docs
python -m evals.run_evals --gate      # evaluation run over 10 tickers, then the deployment gate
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
| `GET /skills` | Every registered skill and version |
| `GET /metrics?hours=24` | Recent runs: counts by status, failure rate, approval rate, latency, cost (admin) |
| `PUT /customers/{id}/trading` `{"enabled": true, "max_order_usd": 500}` | Turn order placement on and set the customer's limits, never above the system's (`GET` reads them) |
| `GET /orders` | The customer's orders: proposed, blocked, placed, filled, cancelled |
| `GET /orders/{client_order_id}` | One order, refreshed from the broker |
| `POST /orders/{client_order_id}/cancel` | Cancel an order that hasn't filled (also stops one still waiting for approval) |
| `GET /health` | Status, configured models, and trading mode |

With trading on, a run pauses a second time with status `awaiting_order_approval` and a plain-English question (for example "Place this PAPER order: buy 4 AAPL at a limit of $100.50?"). Approve or reject it with the same `POST /reports/{run_id}/decision`.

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
