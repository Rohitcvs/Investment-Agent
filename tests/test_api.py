"""The REST API, end to end with scripted models."""
from fastapi.testclient import TestClient

from server.api import create_app
from server.service import AnalysisService


def test_api_full_approval_flow(make_graph):
    graph, _, _, audit = make_graph(["APPROVED"], ["Draft 1: Buy.\nRecommendation: BUY"], require_approval=True)
    client = TestClient(create_app(AnalysisService(graph), audit))

    assert client.get("/health").json()["status"] == "ok"

    run = client.post("/reports", json={"ticker": "AAPL"}).json()
    assert run["status"] == "awaiting_approval"

    done = client.post(f"/reports/{run['run_id']}/decision", json={"approved": True, "reviewer": "rohit"}).json()
    assert done["status"] == "saved"
    assert client.get(f"/reports/{run['run_id']}").json()["status"] == "saved"
    assert any(e["event"] == "report_saved" for e in client.get("/audit", params={"ticker": "AAPL"}).json())


def test_api_rejects_bad_input_and_unknown_runs(make_graph):
    graph, _, _, audit = make_graph(["APPROVED"], ["Draft"], require_approval=True)
    client = TestClient(create_app(AnalysisService(graph), audit))

    assert client.post("/reports", json={"ticker": "drop table"}).status_code == 400
    assert client.get("/reports/does-not-exist").status_code == 404


# --- GET /risk/var -------------------------------------------------------------

def _fake_price_loader(calls):
    import numpy as np
    import pandas as pd

    index = pd.bdate_range("2025-01-01", periods=300)

    def loader(ticker, period):
        calls.append((ticker, period))
        seed = sum(map(ord, ticker))  # different, fixed prices per ticker
        close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, len(index))))
        return pd.DataFrame({"Close": close}, index=index)

    return loader


def risk_client(make_graph, calls, rate_limiter=None):
    from server.security import ApiKeyAuth, RateLimiter

    graph, _, _, audit = make_graph(["APPROVED"] * 3, ["Draft: Buy.\nRecommendation: BUY"] * 3)
    auth = ApiKeyAuth({"key-acme": "acme", "key-globex": "globex"}, {"key-admin"})
    return TestClient(create_app(AnalysisService(graph), audit, auth=auth, price_loader=_fake_price_loader(calls),
                                 rate_limiter=rate_limiter or RateLimiter(0)))


def test_risk_var_endpoint_returns_every_method(make_graph):
    calls = []
    client = risk_client(make_graph, calls)
    params = {"tickers": "SPY,aapl,MSFT", "weights": "0.5,0.3,0.2", "confidence": 0.99, "horizon": 10,
              "portfolio_value": 250000, "period": "2y"}

    assert client.get("/risk/var", params=params).status_code == 401          # behind the API key
    body = client.get("/risk/var", params=params, headers={"X-API-Key": "key-acme"}).json()

    assert calls == [("SPY", "2y"), ("AAPL", "2y"), ("MSFT", "2y")]
    assert body["tickers"] == ["SPY", "AAPL", "MSFT"] and body["weights"] == [0.5, 0.3, 0.2]
    assert [r["method"] for r in body["results"]] == ["historical", "parametric", "monte_carlo"]
    for r in body["results"]:
        assert set(r) == {"method", "confidence", "horizon_days", "var_pct", "es_pct", "var_usd", "es_usd",
                          "portfolio_value", "observations"}
        assert r["confidence"] == 0.99 and r["horizon_days"] == 10 and r["observations"] == 299
        assert r["es_usd"] >= r["var_usd"] > 0
        assert abs(r["var_usd"] - r["var_pct"] / 100 * 250000) < 1e-6


def test_risk_var_endpoint_defaults_and_validation(make_graph):
    client = risk_client(make_graph, [])
    key = {"X-API-Key": "key-acme"}

    body = client.get("/risk/var", params={"tickers": "SPY,QQQ", "method": "historical"}, headers=key).json()
    assert body["weights"] == [0.5, 0.5] and len(body["results"]) == 1          # equal weights by default
    assert body["results"][0]["confidence"] == 0.95 and body["results"][0]["horizon_days"] == 1

    bad = [{"tickers": "drop table"}, {"tickers": "SPY,SPY"}, {"tickers": "SPY,QQQ", "weights": "0.9,0.9"},
           {"tickers": "SPY", "weights": "one"}]
    for params in bad:
        assert client.get("/risk/var", params=params, headers=key).status_code == 400, params
    for params in [{"tickers": "SPY", "confidence": 1.5}, {"tickers": "SPY", "method": "garch"},
                   {"tickers": "SPY", "horizon": 0}]:
        assert client.get("/risk/var", params=params, headers=key).status_code == 422, params


def test_risk_var_endpoint_is_rate_limited_per_customer(make_graph):
    from server.security import RateLimiter

    now = [0.0]
    calls = []
    client = risk_client(make_graph, calls, rate_limiter=RateLimiter(per_minute=2, clock=lambda: now[0]))
    acme, globex = {"X-API-Key": "key-acme"}, {"X-API-Key": "key-globex"}
    params = {"tickers": "SPY", "method": "historical"}

    assert client.get("/risk/var", params=params, headers=acme).status_code == 200
    assert client.get("/risk/var", params=params, headers=acme).status_code == 200
    blocked = client.get("/risk/var", params=params, headers=acme)
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) >= 1
    assert len(calls) == 2                                                     # no download for a blocked call

    assert client.get("/risk/var", params=params, headers=globex).status_code == 200   # each customer has its own
    assert client.post("/reports", json={"ticker": "AAPL"}, headers=acme).status_code == 200  # analyses unaffected

    now[0] += 30                                                               # one token refills in 30 s
    assert client.get("/risk/var", params=params, headers=acme).status_code == 200
