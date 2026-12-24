"""The recommendation is read only from the report's fixed "Recommendation: BUY/HOLD/SELL" line."""
from agents.graph import initial_state
from agents.guardrails import RECOMMENDATION_LINES, check_report, extract_recommendation
from agents.skills import get_skill
from agents.tools import FinancialReportFormatter
from trading.orders import (
    Account,
    CustomerTradingProfile,
    FakeBroker,
    TradingConfig,
    TradingStore,
    plan_order,
)

CONFIG = {"configurable": {"thread_id": "rec-test"}}

# From a real eval run (AAPL, 2026-12-23): a Hold report whose last Buy/Hold/Sell word is "Buy".
# The old extractor took the last word and read this report as Buy.
AAPL_HOLD = """## Recommendation

**Hold:** Given the strong annual performance, high trading volumes, and technical indicators suggesting a
potential recovery, a "Hold" recommendation is appropriate. A "Buy" recommendation would be considered if the
stock price crosses above the SMA-20 and the MACD confirms a bullish crossover, signaling a stronger upward trend.

## Fit for Investors

For investors with a moderate risk tolerance, holding AAPL is suitable."""


def test_the_aapl_hold_report_is_read_as_hold():
    report = FinancialReportFormatter().invoke({"data": AAPL_HOLD + "\n\nRecommendation: HOLD"})
    assert extract_recommendation(report) == "HOLD"                     # the disclaimer comes after the line


def test_without_the_line_there_is_no_recommendation_not_a_guess():
    assert extract_recommendation(AAPL_HOLD) is None                    # the old extractor said "Buy"
    assert extract_recommendation("Strong quarter. Recommendation: Buy.") is None   # not on its own line
    assert extract_recommendation("") is None and extract_recommendation(None) is None


def test_the_line_is_matched_strictly_but_tolerates_markdown():
    assert extract_recommendation("Text.\nRecommendation: SELL") == "SELL"
    assert extract_recommendation("Text.\n**Recommendation: BUY**") == "BUY"
    assert extract_recommendation("Text.\nRecommendation: **Hold**.") == "HOLD"
    assert extract_recommendation("Text.\n  recommendation: hold  ") == "HOLD"
    assert extract_recommendation("Text.\nRecommendation: Strong Buy") is None
    assert extract_recommendation("Text.\nRecommendation: BUY, or HOLD if the price falls") is None


def test_lines_that_disagree_are_ambiguous():
    assert extract_recommendation("Recommendation: BUY\n\nLater...\nRecommendation: SELL") is None
    assert extract_recommendation("Recommendation: HOLD\n\nRecommendation: HOLD") == "HOLD"   # same call twice


def test_the_output_check_asks_for_the_line():
    issues = check_report(AAPL_HOLD)
    assert len(issues) == 1 and all(line in issues[0] for line in RECOMMENDATION_LINES)
    assert check_report(AAPL_HOLD + "\nRecommendation: HOLD") == []


def test_writer_1_3_0_ends_with_the_line_and_1_2_0_is_one_pin_away():
    writer = get_skill("writer", pins={})
    assert writer.version == "1.3.0"
    assert "'Recommendation: BUY', 'Recommendation: HOLD' or 'Recommendation: SELL'" in writer.prompt
    assert get_skill("writer", pins={"writer": "1.2.0"}).version == "1.2.0"   # SKILL_VERSIONS=writer=1.2.0


# --- Trading never guesses an order side -------------------------------------------

PAPER = TradingConfig(enabled=True, mode="paper")
PROFILE = CustomerTradingProfile(enabled=True, max_order_usd=500, max_position_pct=0.10, max_daily_usd=1000)


def run_with_report(make_graph, report):
    store = TradingStore()
    store.set_profile("acme", PROFILE, PAPER)
    broker = FakeBroker(prices={"AAPL": 100.0}, cash=10_000)
    graph, _, _, audit = make_graph(["APPROVED"] * 4, [report] * 4, trading_config=PAPER, trading_store=store,
                                    broker_for=lambda customer_id: broker)
    return graph.invoke(initial_state("AAPL", "acme"), CONFIG), broker, store, audit


def test_no_recommendation_line_means_no_order_and_the_reason_is_logged(make_graph):
    result, broker, store, audit = run_with_report(make_graph, AAPL_HOLD)   # no line, even after revisions
    assert result["order"]["status"] == "no_order"
    assert "no single 'Recommendation: BUY/HOLD/SELL' line" in result["order"]["reason"]
    assert broker.calls == [] and store.orders_for("acme") == []           # broker never asked, nothing recorded
    skipped = [e for e in audit.entries() if e["event"] == "order_skipped"]
    assert len(skipped) == 1 and "Recommendation" in skipped[0]["details"]["reason"]
    assert any("plan_order: No order" in line for line in result["log"])


def test_the_aapl_hold_report_gives_no_order(make_graph):
    result, broker, store, _ = run_with_report(make_graph, AAPL_HOLD + "\n\nRecommendation: HOLD")
    assert result["order"] == {"status": "no_order", "reason": "Hold recommended: no order."}
    assert store.orders_for("acme") == []


def test_plan_order_does_not_default_to_buy():
    account = Account(cash=10_000, equity=10_000)
    for rec in (None, "", "STRONG BUY", "maybe"):
        proposal, reason = plan_order("acme", "AAPL", rec, 100.0, account, [], PROFILE, PAPER, "paper")
        assert proposal is None and reason == "No clear recommendation: no order."
    proposal, _ = plan_order("acme", "AAPL", "BUY", 100.0, account, [], PROFILE, PAPER, "paper")
    assert proposal is not None and proposal.side == "buy"
