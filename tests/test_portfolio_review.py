"""Client portfolio review: concentration, diversification, risk vs. tolerance and rebalancing.

Synthetic, seeded returns only: nothing touches the network.
"""
import numpy as np
import pandas as pd
import pytest

from risk.portfolio_review import (
    TOLERANCE_LIMITS,
    ClientProfile,
    Holding,
    cap_weights,
    compare_to_limit,
    review_portfolio,
)

MODERATE = {"risk_tolerance": "moderate", "goal": "retirement", "horizon_years": 20}


def returns(n_assets=5, daily_vol=0.01, corr=0.2, n=1_000, seed=3) -> pd.DataFrame:
    """Correlated normal daily log returns, columns T0..T{n-1}."""
    c = np.full((n_assets, n_assets), corr) + (1 - corr) * np.eye(n_assets)
    draws = np.random.default_rng(seed).multivariate_normal(np.zeros(n_assets), c * daily_vol**2, size=n)
    return pd.DataFrame(draws, columns=[f"T{i}" for i in range(n_assets)], index=pd.bdate_range("2022-01-03", periods=n))


def holdings(values: dict) -> list[dict]:
    return [{"ticker": t, "market_value": v} for t, v in values.items()]


# --- Allocation and concentration --------------------------------------------------------

def test_equal_weights():
    review = review_portfolio(holdings({f"T{i}": 20_000 for i in range(5)}), MODERATE, returns())
    assert review.total_value == 100_000
    assert review.weights_pct == {f"T{i}": 20.0 for i in range(5)}
    assert review.largest_position_pct == 20.0 and review.top3_pct == 60.0
    assert review.hhi == pytest.approx(0.2) and review.effective_holdings == pytest.approx(5.0)
    assert review.concentrated_positions == []          # exactly at the 20% limit is not above it


def test_one_dominant_position_is_flagged():
    values = {"T0": 60_000, "T1": 10_000, "T2": 10_000, "T3": 10_000, "T4": 10_000}
    review = review_portfolio(holdings(values), MODERATE, returns())
    assert review.largest_ticker == "T0" and review.largest_position_pct == 60.0
    assert review.top3_pct == 80.0
    assert review.hhi == pytest.approx(0.6**2 + 4 * 0.1**2)               # 0.40
    assert review.effective_holdings == pytest.approx(2.5)
    assert review.concentrated_positions == ["T0"]
    assert list(review.weights_pct) == ["T0", "T1", "T2", "T3", "T4"]     # largest first


def test_shares_times_price_and_duplicate_tickers_are_combined():
    rets = returns(2)
    review = review_portfolio([{"ticker": "t0", "shares": 100, "price": 50.0},
                               Holding("T0", market_value=5_000), Holding("T1", shares=10, price=1_000.0)],
                              MODERATE, rets)
    assert review.total_value == 20_000 and review.weights_pct == {"T0": 50.0, "T1": 50.0}


# --- Diversification ---------------------------------------------------------------------

def test_perfectly_correlated_vs_uncorrelated_assets():
    base = returns(1, n=2_000, seed=8)["T0"]
    same = pd.DataFrame({"A": base, "B": base, "C": base})
    independent = pd.DataFrame(np.random.default_rng(8).normal(0, 0.01, (2_000, 3)), columns=["A", "B", "C"])
    equal = holdings({"A": 1, "B": 1, "C": 1})
    profile = {**MODERATE, "risk_tolerance": "aggressive"}

    correlated = review_portfolio(equal, profile, same, concentration_limit=0.5)
    spread = review_portfolio(equal, profile, independent, concentration_limit=0.5)
    assert correlated.avg_correlation == pytest.approx(1.0)
    assert abs(spread.avg_correlation) < 0.05
    # Same daily volatility per asset, but owning uncorrelated ones cuts portfolio volatility by ~1/sqrt(3).
    single_vol = base.std() * np.sqrt(252) * 100
    assert correlated.volatility_pct == pytest.approx(single_vol, rel=0.01)
    assert spread.volatility_pct == pytest.approx(correlated.volatility_pct / np.sqrt(3), rel=0.08)
    assert spread.var_pct < correlated.var_pct


def test_single_holding_has_no_correlation():
    review = review_portfolio(holdings({"T0": 1_000}), {**MODERATE, "risk_tolerance": "aggressive"},
                              returns(1), concentration_limit=1.0)
    assert review.avg_correlation is None and review.hhi == 1.0 and review.effective_holdings == 1.0


# --- Risk vs. tolerance ------------------------------------------------------------------

def test_compare_to_limit():
    assert compare_to_limit(1.0, 1.0) == "within"
    assert compare_to_limit(1.4, 1.0) == "above"
    assert compare_to_limit(1.6, 1.0) == "well above"


@pytest.mark.parametrize("tolerance, expected", [("conservative", "well above"), ("moderate", "above"),
                                                 ("aggressive", "within")])
def test_each_tolerance_level(tolerance, expected):
    # ~1.27% daily vol, correlation 0.2 across 5 holdings: ~20% annual volatility.
    rets = returns(daily_vol=0.0127 / np.sqrt(0.36), corr=0.2, n=3_000, seed=11)
    review = review_portfolio(holdings({f"T{i}": 1 for i in range(5)}), {**MODERATE, "risk_tolerance": tolerance},
                              rets)
    limits = TOLERANCE_LIMITS[tolerance]
    assert review.limits == {"max_var_95_1d_pct": limits.max_var_95_1d_pct,
                             "max_volatility_pct": limits.max_volatility_pct}
    assert review.risk_status == expected
    assert review.var_status in ("within", "above", "well above") and review.volatility_status == expected
    assert review.es_pct >= review.var_pct > 0
    assert review.var_usd == pytest.approx(review.var_pct / 100 * review.total_value, abs=0.01)
    if expected == "within":
        assert review.suggestions == [] and review.target_weights_pct == {}
    else:
        # Advice brings both measures within the client's limits.
        assert review.target_var_pct <= limits.max_var_95_1d_pct
        assert review.target_volatility_pct <= limits.max_volatility_pct
        assert any(s.action == "add_cash" for s in review.suggestions)


# --- Rebalancing -------------------------------------------------------------------------

@pytest.mark.parametrize("values", [
    {"T0": 60, "T1": 10, "T2": 10, "T3": 10, "T4": 10},
    {"T0": 45, "T1": 30, "T2": 10, "T3": 5, "T4": 5, "T5": 5},
    {"T0": 25, "T1": 25, "T2": 25, "T3": 15, "T4": 5, "T5": 5},
])
def test_suggestions_bring_every_position_under_the_cap(values):
    rets = returns(n_assets=len(values), daily_vol=0.004)  # low risk, so only concentration is fixed
    review = review_portfolio(holdings(values), {**MODERATE, "risk_tolerance": "aggressive"}, rets)
    assert review.concentrated_positions and review.risk_status == "within"
    targets = review.target_weights_pct
    assert set(targets) == set(values) and sum(targets.values()) == pytest.approx(100, abs=0.05)
    assert all(w <= review.concentration_limit_pct + 0.01 for w in targets.values())
    for s in review.suggestions:
        assert s.action in ("reduce", "increase") and s.target_weight_pct == targets[s.ticker]
        assert s.reason
    reduced = {s.ticker for s in review.suggestions if s.action == "reduce"}
    assert reduced == set(review.concentrated_positions)
    assert "above the 20.0% limit" in next(s.reason for s in review.suggestions if s.action == "reduce")


def test_too_few_holdings_to_meet_the_cap_suggests_diversifying():
    review = review_portfolio(holdings({"T0": 70, "T1": 20, "T2": 10}), {**MODERATE, "risk_tolerance": "aggressive"},
                              returns(3, daily_vol=0.004))
    diversify = [s for s in review.suggestions if s.action == "diversify"]
    assert len(diversify) == 1 and "at least 2 more" in diversify[0].reason
    assert review.target_weights_pct == {"T0": 33.33, "T1": 33.33, "T2": 33.33}


def test_cap_weights_spreads_excess_in_proportion():
    w = cap_weights({"A": 0.6, "B": 0.3, "C": 0.1, "D": 0.0}, cap=0.4)
    assert w["A"] == pytest.approx(0.4) and sum(w.values()) == pytest.approx(1.0)
    assert w["B"] == pytest.approx(0.4)          # B would go to 0.45, so it's capped too
    assert w["C"] == pytest.approx(0.2) and w["D"] == 0.0


def test_review_never_touches_trading_code():
    import ast

    import risk.portfolio_review as module

    tree = ast.parse(open(module.__file__, encoding="utf-8").read())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert imported and not any(name.split(".")[0] == "trading" for name in imported)


def test_to_dict_is_plain_data():
    review = review_portfolio(holdings({"T0": 60, "T1": 40}), MODERATE, returns(2))
    data = review.to_dict()
    assert data["profile"] == {"risk_tolerance": "moderate", "goal": "retirement", "horizon_years": 20.0}
    assert isinstance(data["suggestions"][0], dict) and {"action", "ticker", "reason"} <= set(data["suggestions"][0])


# --- Validation --------------------------------------------------------------------------

@pytest.mark.parametrize("bad_holdings, message", [
    ([], "empty"),
    ([{"ticker": "T0", "market_value": -5}], "positive"),
    ([{"ticker": "T0", "market_value": 0}], "positive"),
    ([{"ticker": "T0", "shares": -1, "price": 10}], "positive"),
    ([{"ticker": "T0", "shares": 10}], "both shares and price"),
    ([{"ticker": "T0", "market_value": 10, "shares": 1, "price": 10}], "not both"),
    ([{"ticker": " ", "market_value": 10}], "ticker"),
    ([{"ticker": "ZZZ", "market_value": 10}], "No return history for: ZZZ"),
])
def test_invalid_holdings(bad_holdings, message):
    with pytest.raises(ValueError, match=message):
        review_portfolio(bad_holdings, MODERATE, returns())


@pytest.mark.parametrize("profile, message", [
    ({**MODERATE, "risk_tolerance": "yolo"}, "Unknown risk tolerance"),
    ({**MODERATE, "goal": "lottery"}, "Unknown goal"),
    ({**MODERATE, "horizon_years": 0}, "horizon"),
    ({**MODERATE, "horizon_years": -3}, "horizon"),
])
def test_invalid_profile(profile, message):
    with pytest.raises(ValueError, match=message):
        review_portfolio(holdings({"T0": 1}), profile, returns())


def test_profile_is_normalized_and_limit_is_checked():
    review = review_portfolio(holdings({"T0": 1, "T1": 1}), ClientProfile(" Moderate ", "Growth", 5), returns(2),
                              concentration_limit=0.5)
    assert review.profile["risk_tolerance"] == "moderate" and review.profile["goal"] == "growth"
    with pytest.raises(ValueError, match="concentration_limit"):
        review_portfolio(holdings({"T0": 1}), MODERATE, returns(), concentration_limit=0)


def test_figures_are_plain_python_floats():
    review = review_portfolio(holdings({"T0": 60, "T1": 40}), MODERATE, returns(2))
    for key in ("var_pct", "es_pct", "var_usd", "es_usd", "volatility_pct", "hhi", "target_var_pct"):
        assert type(getattr(review, key)) is float, key
