"""Order planning and pre-trade checks (no broker, no LLM)."""
import pytest

from trading import (Account, CustomerTradingProfile, Position, TradingConfig, plan_order,
                     pre_trade_checks)

CONFIG = TradingConfig(enabled=True, mode="paper")
PROFILE = CustomerTradingProfile(enabled=True, max_order_usd=500, max_position_pct=0.10, max_daily_usd=1000)
ACCOUNT = Account(cash=10_000, equity=10_000)


def plan(rec, price=100.0, account=ACCOUNT, positions=()):
    return plan_order("acme", "AAPL", rec, price, account, list(positions), PROFILE, CONFIG, "paper")


def test_buy_spends_up_to_the_order_limit_as_a_limit_order_above_the_price():
    proposal, _ = plan("Buy")
    assert proposal.side == "buy"
    assert proposal.limit_price == 100.50          # latest price + 0.5%
    assert proposal.qty == 4                        # floor(500 / 100.50)
    assert proposal.estimated_value <= PROFILE.max_order_usd


def test_buy_is_capped_by_room_left_under_the_position_limit():
    held = [Position("AAPL", 8, 800.0)]             # 8% already; the limit is 10% of $10,000
    proposal, _ = plan("Buy", positions=held)
    assert proposal.qty == 1                        # only about $200 of room left


def test_buy_with_no_budget_gives_no_order_and_a_reason():
    proposal, reason = plan("Buy", account=Account(cash=50, equity=10_000))
    assert proposal is None and "doesn't cover one share" in reason


def test_sell_sells_the_whole_position_below_the_price():
    proposal, _ = plan("Sell", positions=[Position("AAPL", 3, 300.0)])
    assert (proposal.side, proposal.qty, proposal.limit_price) == ("sell", 3, 99.50)


def test_sell_without_shares_and_hold_give_no_order():
    assert plan("Sell")[0] is None
    proposal, reason = plan("Hold")
    assert proposal is None and "Hold" in reason


def test_recommendation_text_is_not_case_sensitive():
    assert plan(" BUY ")[0].side == "buy"


def test_each_proposal_gets_a_unique_client_order_id():
    assert plan("Buy")[0].client_order_id != plan("Buy")[0].client_order_id



# --- Pre-trade checks (step 2) ----------------------------------------------------

def checks(proposal, config=CONFIG, profile=PROFILE, placed_today=0.0, market_open=True, positions=()):
    return pre_trade_checks(proposal, ACCOUNT, list(positions), profile, config, placed_today, market_open)


def test_a_normal_order_passes_every_check():
    assert checks(plan("Buy")[0]) == []


@pytest.mark.parametrize("kwargs, expected", [
    ({"config": TradingConfig(enabled=True, kill_switch=True)}, "kill switch"),
    ({"config": TradingConfig(enabled=False)}, "turned off for this system"),
    ({"profile": CustomerTradingProfile(enabled=False)}, "turned off for this customer"),
    ({"market_open": False}, "market is closed"),
    ({"placed_today": 900.0}, "daily limit"),
])
def test_checks_block_unsafe_orders(kwargs, expected):
    assert any(expected in issue for issue in checks(plan("Buy")[0], **kwargs))


def test_checks_catch_a_tampered_order():
    proposal = plan("Buy")[0]
    proposal.qty, proposal.estimated_value = 50, 5025.0       # bigger than anything the planner makes
    issues = checks(proposal)
    assert any("per-order limit" in i for i in issues)
    assert any("more than 10%" in i for i in issues)


def test_checks_reject_a_limit_price_far_from_the_market():
    proposal = plan("Buy")[0]
    proposal.limit_price = 120.0
    assert any("too far" in i for i in checks(proposal))


def test_checks_block_selling_more_than_held():
    held = [Position("AAPL", 3, 300.0)]
    proposal = plan("Sell", positions=held)[0]
    proposal.qty = 10
    assert any("more shares than" in i for i in checks(proposal, positions=held))


def test_customers_cannot_loosen_system_limits():
    with pytest.raises(ValueError):
        CustomerTradingProfile(enabled=True, max_order_usd=CONFIG.max_order_usd + 1).validate(CONFIG)


def test_live_mode_always_requires_order_approval():
    assert TradingConfig(mode="live", require_order_approval=False).approval_required is True
    assert TradingConfig(mode="paper", require_order_approval=False).approval_required is False
