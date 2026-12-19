"""The full order flow through the graph and the service, with a fake broker (no real orders)."""
from langgraph.types import Command

from agents.graph import initial_state
from core.store import RunStore
from server.service import AnalysisService
from trading.orders import CustomerTradingProfile, FakeBroker, TradingConfig, TradingStore

CONFIG = {"configurable": {"thread_id": "order-test"}}
PAPER = TradingConfig(enabled=True, mode="paper")
PROFILE = CustomerTradingProfile(enabled=True, max_order_usd=500, max_position_pct=0.10, max_daily_usd=1000)


def setup(make_graph, report="Strong quarter. Recommendation: Buy.", config=PAPER, profile=PROFILE, **broker_kwargs):
    store = TradingStore()
    store.set_profile("acme", profile, config)
    broker = FakeBroker(prices={"AAPL": 100.0}, cash=10_000, **broker_kwargs)
    graph, _, _, audit = make_graph(["APPROVED"], [report], trading_config=config, trading_store=store,
                                    broker_for=lambda customer_id: broker)
    return graph, broker, store, audit


def events(audit):
    return [e["event"] for e in audit.entries()]


def test_trading_off_means_the_broker_is_never_touched(make_graph):
    graph, broker, _, _ = setup(make_graph, config=TradingConfig(enabled=False))
    result = graph.invoke(initial_state("AAPL", "acme"), CONFIG)
    assert result["status"] == "saved" and result["order"] is None
    assert broker.calls == []


def test_buy_report_pauses_for_the_customer_then_places_the_order(make_graph):
    graph, broker, store, audit = setup(make_graph)
    paused = graph.invoke(initial_state("AAPL", "acme", run_id="r1"), CONFIG)
    order = paused["order"]
    assert order["status"] == "proposed" and broker.calls == []       # nothing placed before approval
    assert (order["side"], order["qty"], order["limit_price"], order["mode"]) == ("buy", 4, 100.5, "fake")

    result = graph.invoke(Command(resume={"approved": True, "by": "acme"}), CONFIG)
    assert result["status"] == "order_placed" and result["order"]["status"] == "filled"
    assert broker.positions["AAPL"] == 4
    saved = store.get_order(order["client_order_id"])
    assert saved["status"] == "filled" and saved["run_id"] == "r1"
    assert events(audit)[-3:] == ["order_proposed", "order_decision", "order_placed"]


def test_customer_can_reject_the_order(make_graph):
    graph, broker, store, _ = setup(make_graph)
    order = graph.invoke(initial_state("AAPL", "acme"), CONFIG)["order"]
    result = graph.invoke(Command(resume={"approved": False, "reason": "not now"}), CONFIG)
    assert result["status"] == "order_rejected" and broker.calls == []
    assert store.get_order(order["client_order_id"])["status"] == "rejected_by_customer"


def test_checks_run_again_right_before_placing(make_graph):
    graph, broker, store, audit = setup(make_graph)
    order = graph.invoke(initial_state("AAPL", "acme"), CONFIG)["order"]
    broker.market_open = False                                         # the market closed while waiting
    result = graph.invoke(Command(resume={"approved": True}), CONFIG)
    assert result["status"] == "order_blocked" and broker.calls == []
    assert "The market is closed." in result["order"]["issues"]
    assert store.get_order(order["client_order_id"])["status"] == "blocked"


def test_hold_report_gives_no_order(make_graph):
    graph, broker, _, audit = setup(make_graph, report="Mixed signals. Recommendation: Hold.")
    result = graph.invoke(initial_state("AAPL", "acme"), CONFIG)
    assert result["order"]["status"] == "no_order" and broker.calls == []
    assert "order_skipped" in events(audit)


def test_order_that_fails_checks_is_blocked_before_asking_the_customer(make_graph):
    graph, broker, _, _ = setup(make_graph, market_open=False)
    result = graph.invoke(initial_state("AAPL", "acme"), CONFIG)
    assert result["status"] == "order_blocked" and broker.calls == []


def test_live_mode_always_asks_even_if_approval_is_turned_off(make_graph):
    live = TradingConfig(enabled=True, mode="live", live_confirmed=True, require_order_approval=False)
    graph, broker, _, _ = setup(make_graph, config=live)
    result = graph.invoke(initial_state("AAPL", "acme"), CONFIG)
    assert result["order"]["status"] == "proposed" and broker.calls == []   # still paused for approval


def test_paper_mode_can_skip_order_approval_when_configured(make_graph):
    auto = TradingConfig(enabled=True, mode="paper", require_order_approval=False)
    graph, broker, _, _ = setup(make_graph, config=auto)
    result = graph.invoke(initial_state("AAPL", "acme"), CONFIG)
    assert result["status"] == "order_placed" and broker.calls == ["place_limit_order"]


def test_service_reports_the_order_approval_and_resumes_it(make_graph):
    graph, broker, _, _ = setup(make_graph)
    service = AnalysisService(graph, runs=RunStore())
    run = service.start("AAPL", "acme")
    assert run["status"] == "awaiting_order_approval"
    assert "Place this FAKE order: buy 4 AAPL" in run["pending_question"]

    done = service.decide(run["run_id"], approved=True, by="acme")
    assert done["status"] == "order_placed" and done["order"]["status"] == "filled"


# --- REST API -----------------------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402

from server.api import create_app  # noqa: E402
from server.security import ApiKeyAuth  # noqa: E402


def api_client(make_graph, **auth_kwargs):
    store = TradingStore()
    broker = FakeBroker(prices={"AAPL": 100.0}, cash=10_000)
    graph, _, _, audit = make_graph(["APPROVED"], ["Recommendation: Buy."], trading_config=PAPER,
                                    trading_store=store, broker_for=lambda c: broker)
    auth = ApiKeyAuth(*auth_kwargs["keys"]) if auth_kwargs else None
    app = create_app(AnalysisService(graph, runs=RunStore()), audit, trading_store=store,
                     trading_config=PAPER, broker_for=lambda c: broker, auth=auth)
    return TestClient(app), broker


def test_api_turns_trading_on_then_approves_and_places_an_order(make_graph):
    client, broker = api_client(make_graph)
    assert client.get("/health").json()["trading"] == {"enabled": True, "mode": "paper", "kill_switch": False}

    settings = {"enabled": True, "max_order_usd": 500, "max_position_pct": 0.1, "max_daily_usd": 1000}
    assert client.put("/customers/acme/trading", json=settings).status_code == 200

    run = client.post("/reports", json={"ticker": "AAPL", "customer_id": "acme"}).json()
    assert run["status"] == "awaiting_order_approval"
    done = client.post(f"/reports/{run['run_id']}/decision", json={"approved": True, "reviewer": "acme"}).json()
    assert done["status"] == "order_placed"

    orders = client.get("/orders", params={"customer_id": "acme"}).json()
    assert orders[0]["status"] == "filled" and orders[0]["qty"] == 4
    assert client.get(f"/orders/{orders[0]['client_order_id']}").json()["status"] == "filled"
    assert client.post(f"/orders/{orders[0]['client_order_id']}/cancel").status_code == 409  # already filled


def test_api_refuses_limits_above_the_system_ceiling(make_graph):
    client, _ = api_client(make_graph)
    too_big = {"enabled": True, "max_order_usd": 1_000_000}
    assert client.put("/customers/acme/trading", json=too_big).status_code == 422


def test_customers_cannot_see_or_cancel_each_others_orders(make_graph):
    client, _ = api_client(make_graph, keys=({"key-acme": "acme", "key-glob": "globex"}, set()))
    acme, globex = {"X-API-Key": "key-acme"}, {"X-API-Key": "key-glob"}
    client.put("/customers/acme/trading", headers=acme, json={"enabled": True})
    run = client.post("/reports", headers=acme, json={"ticker": "AAPL"}).json()
    order_id = run["order"]["client_order_id"]

    assert client.get(f"/orders/{order_id}", headers=globex).status_code == 404
    assert client.post(f"/orders/{order_id}/cancel", headers=globex).status_code == 404
    assert client.put("/customers/acme/trading", headers=globex, json={"enabled": False}).status_code == 403
    assert client.get("/orders", headers=globex).json() == []


def test_an_order_cancelled_while_waiting_is_never_placed(make_graph):
    client, broker = api_client(make_graph)
    client.put("/customers/acme/trading", json={"enabled": True})
    run = client.post("/reports", json={"ticker": "AAPL", "customer_id": "acme"}).json()
    assert client.post(f"/orders/{run['order']['client_order_id']}/cancel").json()["status"] == "canceled"

    done = client.post(f"/reports/{run['run_id']}/decision", json={"approved": True}).json()
    assert done["order"]["status"] == "canceled" and broker.calls == []
