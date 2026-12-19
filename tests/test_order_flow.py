"""The full order flow through the graph and the service, with a fake broker (no real orders)."""
from langgraph.types import Command

from graph import initial_state
from service import AnalysisService
from store import RunStore
from trading import CustomerTradingProfile, FakeBroker, TradingConfig, TradingStore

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
