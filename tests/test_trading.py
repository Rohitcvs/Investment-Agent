"""Order planning, pre-trade checks and brokers (no real broker is ever called)."""
import dataclasses

import httpx
import pytest

from trading import orders as trading
from trading.orders import (
    Account,
    AlpacaBroker,
    BrokerError,
    CustomerTradingProfile,
    FakeBroker,
    LiveTradingNotAllowed,
    Position,
    TradingConfig,
    TradingStore,
    make_broker,
    plan_order,
    pre_trade_checks,
)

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



# --- Brokers (step 3) ---------------------------------------------------------------

def test_fake_broker_fills_a_crossing_limit_order_and_rejects_a_repeated_id():
    broker = FakeBroker(prices={"AAPL": 100.0}, cash=1000)
    order = broker.place_limit_order("AAPL", 2, "buy", 100.5, "id-1")
    assert order["status"] == "filled" and broker.positions["AAPL"] == 2
    assert broker.get_account().cash == 800
    with pytest.raises(BrokerError):
        broker.place_limit_order("AAPL", 1, "buy", 100.5, "id-1")


def test_fake_broker_leaves_an_order_open_if_the_price_is_not_reached():
    broker = FakeBroker(prices={"AAPL": 100.0})
    order = broker.place_limit_order("AAPL", 1, "buy", 99.0, "id-2")   # wants to pay less than market
    assert order["status"] == "accepted"
    broker.cancel_order(order["id"])
    assert broker.get_order(order["id"])["status"] == "canceled"


def test_alpaca_broker_sends_a_limit_order_in_the_right_format():
    """Uses httpx's MockTransport, so no request leaves the computer."""
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent["path"], sent["body"] = request.url.path, request.read().decode()
        sent["key"] = request.headers["APCA-API-KEY-ID"]
        return httpx.Response(200, json={"id": "abc", "status": "accepted"})

    client = httpx.Client(base_url=trading.PAPER_URL, transport=httpx.MockTransport(handler),
                          headers={"APCA-API-KEY-ID": "k", "APCA-API-SECRET-KEY": "s"})
    broker = AlpacaBroker("k", "s", mode="paper", client=client, data_client=client)
    result = broker.place_limit_order("AAPL", 4, "buy", 100.5, "ia-123")
    assert result["status"] == "accepted" and sent["path"] == "/v2/orders" and sent["key"] == "k"
    for expected in ('"type":"limit"', '"limit_price":"100.50"', '"qty":"4"', '"client_order_id":"ia-123"'):
        assert expected in sent["body"].replace(" ", "")


def test_alpaca_errors_become_broker_errors():
    client = httpx.Client(base_url=trading.PAPER_URL,
                          transport=httpx.MockTransport(lambda r: httpx.Response(403, text="forbidden")))
    with pytest.raises(BrokerError, match="403"):
        AlpacaBroker("k", "s", client=client, data_client=client).get_account()


def _keys(monkeypatch, **values):
    """Settings is frozen, so swap in a copy with the keys we want."""
    names = ("alpaca_paper_key_id", "alpaca_paper_secret", "alpaca_live_key_id", "alpaca_live_secret")
    patched = dataclasses.replace(trading.settings, **{n: values.get(n, "") for n in names})
    monkeypatch.setattr(trading, "settings", patched)


def test_paper_mode_needs_paper_keys(monkeypatch):
    _keys(monkeypatch)
    with pytest.raises(BrokerError, match="ALPACA_PAPER_KEY_ID"):
        make_broker(TradingConfig(enabled=True, mode="paper"))


def test_live_mode_refuses_without_confirmation_and_live_keys(monkeypatch):
    _keys(monkeypatch)
    with pytest.raises(LiveTradingNotAllowed) as err:
        make_broker(TradingConfig(enabled=True, mode="live"))
    assert "LIVE_TRADING_CONFIRMED" in str(err.value) and "ALPACA_LIVE_KEY_ID" in str(err.value)


def test_live_mode_refuses_to_reuse_paper_keys(monkeypatch):
    _keys(monkeypatch, alpaca_paper_key_id="same", alpaca_paper_secret="p",
          alpaca_live_key_id="same", alpaca_live_secret="l")
    with pytest.raises(LiveTradingNotAllowed, match="different keys"):
        make_broker(TradingConfig(enabled=True, mode="live", live_confirmed=True))


def test_live_mode_starts_only_when_every_safeguard_is_set(monkeypatch):
    _keys(monkeypatch, alpaca_paper_key_id="paper", alpaca_paper_secret="p",
          alpaca_live_key_id="live", alpaca_live_secret="l")
    broker = make_broker(TradingConfig(enabled=True, mode="live", live_confirmed=True))
    assert broker.mode == "live"                          # built, but nothing has been sent anywhere



# --- Saving profiles and orders (step 4) -------------------------------------------------

def test_trading_is_off_for_a_customer_until_they_turn_it_on():
    store = TradingStore()
    assert store.get_profile("acme").enabled is False
    store.set_profile("acme", CustomerTradingProfile(enabled=True, max_order_usd=300), CONFIG)
    assert store.get_profile("acme").enabled is True and store.get_profile("acme").max_order_usd == 300


def test_store_refuses_limits_above_the_system_ceiling():
    with pytest.raises(ValueError):
        TradingStore().set_profile("acme", CustomerTradingProfile(enabled=True, max_order_usd=10**6), CONFIG)


def test_store_tracks_an_order_through_its_life():
    store = TradingStore()
    proposal = plan("Buy")[0]
    store.record_order("run1", proposal, status="proposed")
    store.update_order(proposal.client_order_id, status="filled", broker_order_id="b-1", filled_qty=4)
    saved = store.get_order(proposal.client_order_id)
    assert (saved["status"], saved["broker_order_id"], saved["run_id"]) == ("filled", "b-1", "run1")
    assert store.orders_for("acme")[0]["client_order_id"] == proposal.client_order_id
    assert store.orders_for("someone-else") == []


def test_only_placed_orders_count_toward_the_daily_limit():
    store = TradingStore()
    proposed, blocked, filled = plan("Buy")[0], plan("Buy")[0], plan("Buy")[0]
    store.record_order("r", proposed, status="proposed")
    store.record_order("r", blocked, status="blocked")
    store.record_order("r", filled, status="filled")
    assert store.placed_today_usd("acme") == filled.estimated_value


def test_recording_the_same_order_twice_keeps_one_copy():
    store = TradingStore()
    proposal = plan("Buy")[0]
    store.record_order("r", proposal, status="proposed")
    store.record_order("r", proposal, status="proposed")
    assert len(store.orders_for("acme")) == 1


def test_profiles_and_orders_survive_a_restart(tmp_path):
    path = str(tmp_path / "trading.db")
    store = TradingStore(path)
    store.set_profile("acme", CustomerTradingProfile(enabled=True), CONFIG)
    store.record_order("r", plan("Buy")[0], status="proposed")
    reopened = TradingStore(path)
    assert reopened.get_profile("acme").enabled and len(reopened.orders_for("acme")) == 1
