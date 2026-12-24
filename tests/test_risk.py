"""Market-risk analytics: VaR three ways, Expected Shortfall, the backtest and Black-Scholes greeks.

Every test uses synthetic prices from a fixed seed, so nothing touches the network.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from agents import tools
from core import market_data
from risk import backtest_var, black_scholes, compute_var, evaluate_forecasts, kupiec_pof, portfolio_var
from risk.backtest import rolling_historical_var
from risk.returns import load_prices, log_returns, portfolio_returns


def synthetic_log_returns(n=2_000, vols=(0.01, 0.015, 0.02), corr=0.3, mean=0.0003, seed=7) -> pd.DataFrame:
    """Correlated normal daily log returns, one column per asset."""
    vols = np.asarray(vols)
    k = len(vols)
    c = np.full((k, k), corr) + (1 - corr) * np.eye(k)
    cov = c * np.outer(vols, vols)
    draws = np.random.default_rng(seed).multivariate_normal(np.full(k, mean), cov, size=n)
    index = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame(draws, index=index, columns=[f"A{i}" for i in range(k)])


def prices_from(log_rets: pd.DataFrame | pd.Series, start=100.0):
    return start * np.exp(log_rets.cumsum())


def ohlcv(close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1_000})


# --- Returns ------------------------------------------------------------------

def test_log_returns_and_portfolio_returns():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0], "B": [50.0, 50.0, 55.0]})
    lr = log_returns(prices)
    assert np.allclose(lr["A"], [np.log(1.1), np.log(0.9)])
    # Portfolios add simple returns: 50/50 of +10% and 0% is +5%.
    assert portfolio_returns(lr, [0.5, 0.5]).iloc[0] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="add up to 1"):
        portfolio_returns(lr, [0.5, 0.6])
    with pytest.raises(ValueError, match="2 tickers"):
        portfolio_returns(lr, [1.0])


def test_load_prices_uses_the_loader_and_aligns_dates():
    idx = pd.date_range("2026-01-05", periods=4, freq="B", tz="America/New_York")
    data = {"AAA": ohlcv(pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)),
            "BBB": ohlcv(pd.Series([5.0, 6.0, 7.0], index=idx[1:]))}
    calls = []
    prices = load_prices(["aaa", "bbb"], "2y", loader=lambda t, p: calls.append((t, p)) or data[t.upper()])
    assert calls == [("aaa", "2y"), ("bbb", "2y")]
    assert list(prices.columns) == ["AAA", "BBB"] and len(prices) == 3   # only dates both traded
    assert prices.index.tz is None


# --- VaR and Expected Shortfall ----------------------------------------------------------

def test_parametric_var_matches_the_normal_closed_form():
    lr = synthetic_log_returns(n=5_000, vols=(0.012,), seed=1)
    simple = np.expm1(lr["A0"])
    mu, sigma = simple.mean(), simple.std()
    for c in (0.95, 0.99):
        r = portfolio_var(lr, [1.0], confidence=c, method="parametric")
        assert r.var_pct / 100 == pytest.approx(-norm.ppf(1 - c, mu, sigma), rel=1e-9)
        # ES = -E[R | R below the VaR quantile], integrated numerically.
        q = norm.ppf(1 - c, mu, sigma)
        tail_mean = norm.expect(lambda x: x, loc=mu, scale=sigma, ub=q) / (1 - c)
        assert r.es_pct / 100 == pytest.approx(-tail_mean, rel=1e-6)


def test_historical_and_monte_carlo_converge_to_parametric_on_normal_data():
    lr = synthetic_log_returns(n=200_000, seed=2)
    w = [0.5, 0.3, 0.2]
    for c in (0.95, 0.99):
        p = portfolio_var(lr, w, c, method="parametric")
        h = portfolio_var(lr, w, c, method="historical")
        m = portfolio_var(lr, w, c, method="monte_carlo", n_paths=200_000, seed=3)
        assert h.var_pct == pytest.approx(p.var_pct, rel=0.03)
        assert m.var_pct == pytest.approx(p.var_pct, rel=0.03)
        assert h.es_pct == pytest.approx(p.es_pct, rel=0.04)
        assert m.es_pct == pytest.approx(p.es_pct, rel=0.04)


def test_es_is_at_least_var_and_var_grows_with_confidence_and_horizon():
    lr = synthetic_log_returns()
    w = [0.4, 0.4, 0.2]
    results = {(r.method, r.confidence): r for r in compute_var(lr, w, portfolio_value=1_000_000)}
    assert len(results) == 6
    for (method, _), r in results.items():
        assert r.es_pct >= r.var_pct > 0
        assert r.var_usd == pytest.approx(r.var_pct / 100 * 1_000_000)
    for method in ("historical", "parametric", "monte_carlo"):
        assert results[(method, 0.99)].var_pct > results[(method, 0.95)].var_pct
        one = portfolio_var(lr, w, 0.95, 1, method)
        ten = portfolio_var(lr, w, 0.95, 10, method)
        assert ten.var_pct == pytest.approx(one.var_pct * np.sqrt(10))   # square-root-of-time rule
        assert ten.es_pct == pytest.approx(one.es_pct * np.sqrt(10))


def test_single_asset_portfolio_matches_the_single_ticker_result():
    lr = synthetic_log_returns()
    for method in ("historical", "parametric"):
        assert portfolio_var(lr, [0, 1, 0], method=method).var_pct == pytest.approx(
            portfolio_var(lr[["A1"]], [1.0], method=method).var_pct, rel=1e-9)
    # Monte Carlo draws different random numbers in 3 dimensions than in 1: same distribution, so close.
    assert portfolio_var(lr, [0, 1, 0], method="monte_carlo", n_paths=100_000).var_pct == pytest.approx(
        portfolio_var(lr[["A1"]], [1.0], method="monte_carlo", n_paths=100_000).var_pct, rel=0.03)


def test_monte_carlo_is_reproducible_with_a_seed():
    lr = synthetic_log_returns()
    a = portfolio_var(lr, [0.5, 0.3, 0.2], method="monte_carlo", seed=11)
    b = portfolio_var(lr, [0.5, 0.3, 0.2], method="monte_carlo", seed=11)
    c = portfolio_var(lr, [0.5, 0.3, 0.2], method="monte_carlo", seed=12)
    assert a == b and a.var_pct != c.var_pct


def test_var_rejects_bad_inputs():
    lr = synthetic_log_returns()
    with pytest.raises(ValueError, match="Unknown method"):
        portfolio_var(lr, [0.5, 0.3, 0.2], method="garch")
    with pytest.raises(ValueError, match="Confidence"):
        portfolio_var(lr, [0.5, 0.3, 0.2], confidence=1.0)
    with pytest.raises(ValueError, match="Horizon"):
        portfolio_var(lr, [0.5, 0.3, 0.2], horizon_days=0)
    with pytest.raises(ValueError, match="at least 30"):
        portfolio_var(lr.iloc[:10], [0.5, 0.3, 0.2])
    duplicated = pd.concat([lr["A0"], lr["A0"]], axis=1, keys=["X", "Y"])
    with pytest.raises(ValueError, match="positive definite"):
        portfolio_var(duplicated, [0.5, 0.5], method="monte_carlo")


# --- Backtest -----------------------------------------------------------------------------

def test_backtest_on_data_from_the_assumed_distribution_is_not_rejected():
    rets = np.random.default_rng(5).normal(0.0, 0.01, size=2_250)
    result = backtest_var(pd.Series(rets), window=250, confidence=0.95)
    assert result.days_tested == 2_000
    assert result.expected_exceptions == pytest.approx(100)
    assert 0.04 <= result.exception_rate <= 0.06
    assert result.kupiec_p_value > 0.05 and not result.rejected


def test_backtest_rejects_a_var_that_is_too_small():
    returns = pd.Series(np.random.default_rng(5).normal(0.0, 0.01, size=2_250))
    honest = rolling_historical_var(returns, 250, 0.95)
    result = evaluate_forecasts(returns, honest * 0.5, confidence=0.95)   # half the VaR it should be
    assert result.exception_rate > 0.15
    assert result.kupiec_p_value < 0.001 and result.rejected


def test_rolling_var_uses_only_past_days():
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, size=300))
    forecasts = rolling_historical_var(returns, 250, 0.95)
    assert forecasts.iloc[:250].isna().all()
    assert forecasts.iloc[250] == pytest.approx(np.quantile(-returns.iloc[:250], 0.95))


def test_kupiec_statistic():
    lr, p = kupiec_pof(5, 100, 0.95)                    # exactly the expected rate
    assert lr == pytest.approx(0.0) and p == pytest.approx(1.0)
    lr, p = kupiec_pof(0, 250, 0.99)                    # no exceptions: 0 * log 0 = 0, no crash
    assert lr == pytest.approx(-2 * 250 * np.log(0.99)) and 0 < p < 1
    lr, p = kupiec_pof(10, 250, 0.99)                   # textbook: 10 exceptions in 250 days at 99%
    assert lr == pytest.approx(12.96, abs=0.01) and p < 0.001
    with pytest.raises(ValueError):
        kupiec_pof(5, 3, 0.95)
    with pytest.raises(ValueError, match="more than 250"):
        backtest_var(pd.Series(np.zeros(100)))


# --- Black-Scholes greeks -----------------------------------------------------------------

def test_hull_textbook_prices_and_greeks():
    # Hull, Options, Futures and Other Derivatives, example 15.6: S=42, K=40, r=10%, sigma=20%, T=0.5.
    assert float(black_scholes(42, 40, 0.5, 0.10, 0.20, kind="call").price) == pytest.approx(4.76, abs=0.005)
    assert float(black_scholes(42, 40, 0.5, 0.10, 0.20, kind="put").price) == pytest.approx(0.81, abs=0.005)
    # Hull's greeks example (chapter 19): S=49, K=50, r=5%, sigma=20%, T=20 weeks.
    g = black_scholes(49, 50, 20 / 52, 0.05, 0.20, kind="call")
    assert float(g.price) == pytest.approx(2.40, abs=0.01)
    assert float(g.delta) == pytest.approx(0.522, abs=0.001)
    assert float(g.gamma) == pytest.approx(0.066, abs=0.001)
    assert float(g.vega) == pytest.approx(12.1, abs=0.05)
    assert float(g.theta) == pytest.approx(-4.31, abs=0.01)
    assert float(g.rho) == pytest.approx(8.91, abs=0.01)


def test_put_call_parity_with_dividends_over_arrays():
    rng = np.random.default_rng(9)
    n = 500
    S, K = rng.uniform(50, 150, n), rng.uniform(50, 150, n)
    T, r, sigma, q = rng.uniform(0.05, 3, n), rng.uniform(0, 0.08, n), rng.uniform(0.05, 0.8, n), rng.uniform(0, 0.04, n)
    call = black_scholes(S, K, T, r, sigma, q, "call")
    put = black_scholes(S, K, T, r, sigma, q, "put")
    assert call.price.shape == (n,)
    assert np.allclose(call.price - put.price, S * np.exp(-q * T) - K * np.exp(-r * T))
    assert np.allclose(call.delta - put.delta, np.exp(-q * T))
    assert np.allclose(call.gamma, put.gamma) and np.allclose(call.vega, put.vega)
    mixed = black_scholes(S[:2], K[:2], T[:2], r[:2], sigma[:2], q[:2], ["call", "put"])
    assert np.allclose(mixed.price, [call.price[0], put.price[1]])


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    S, K, T, r, sigma, q = 100.0, 95.0, 0.75, 0.04, 0.25, 0.015
    g = black_scholes(S, K, T, r, sigma, q, kind)

    def price(**bump):
        args = {"S": S, "K": K, "T": T, "r": r, "sigma": sigma, "q": q, **bump}
        return float(black_scholes(kind=kind, **args).price)

    h = 1e-3
    assert float(g.delta) == pytest.approx((price(S=S + h) - price(S=S - h)) / (2 * h), rel=1e-5)
    assert float(g.gamma) == pytest.approx((price(S=S + h) - 2 * price() + price(S=S - h)) / h**2, rel=1e-3)
    assert float(g.vega) == pytest.approx((price(sigma=sigma + h) - price(sigma=sigma - h)) / (2 * h), rel=1e-5)
    assert float(g.rho) == pytest.approx((price(r=r + h) - price(r=r - h)) / (2 * h), rel=1e-5)
    # Theta is the change as time passes, i.e. as T shrinks.
    assert float(g.theta) == pytest.approx(-(price(T=T + h) - price(T=T - h)) / (2 * h), rel=1e-4)


def test_black_scholes_rejects_bad_inputs():
    with pytest.raises(ValueError, match="kind"):
        black_scholes(100, 100, 1, 0.05, 0.2, kind="straddle")
    with pytest.raises(ValueError, match="positive"):
        black_scholes(100, 100, 0, 0.05, 0.2)


# --- Agent tool ---------------------------------------------------------------------------

def test_risk_tool_reports_one_day_95_historical_var_and_es(monkeypatch):
    lr = synthetic_log_returns(n=251, vols=(0.015,), seed=4)["A0"]
    hist = ohlcv(prices_from(lr))
    monkeypatch.setattr(market_data, "_download_history", lambda t, period="1y": hist)
    market_data._history_cache.clear()

    text = tools.RiskMetricsTool().invoke({"ticker": "aapl"})
    expected = portfolio_var(log_returns(hist[["Close"]]), [1.0], 0.95, 1, "historical", 10_000)
    assert text.startswith("Risk for AAPL (1-day, 95% confidence, historical simulation over 250 trading days)")
    assert f"Value at Risk (VaR): {expected.var_pct:.2f}% (${expected.var_usd:,.0f} on a $10,000 position)" in text
    assert f"Expected Shortfall (ES): {expected.es_pct:.2f}% (${expected.es_usd:,.0f})" in text
    assert tools.RiskMetricsTool().invoke({"ticker": "drop table"}).startswith("Error:")
    market_data._history_cache.clear()


def test_technical_and_writer_skills_ask_for_a_risk_section():
    from agents.skills import get_skill

    technical, writer = get_skill("technical", pins={}), get_skill("writer", pins={})
    assert (technical.version, writer.version) == ("1.1.0", "1.3.0")
    assert "Value at Risk" in technical.prompt and "'Risk' section" in writer.prompt
    assert "Never invent risk figures" in writer.prompt
