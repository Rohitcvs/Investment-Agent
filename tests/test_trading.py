"""Order planning (no broker, no LLM)."""
from trading import Account, CustomerTradingProfile, Position, TradingConfig, plan_order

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
