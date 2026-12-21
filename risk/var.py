"""
Value at Risk (VaR) and Expected Shortfall (ES) for a portfolio, three ways.

VaR at 95% is the loss that was not exceeded on 95% of days. ES (also called CVaR) is
the average loss on the remaining 5%, the bad days VaR says nothing about. Both are
reported as positive numbers: a VaR of 2% means "a loss of 2% or more on 1 day in 20".

- historical:  the empirical quantile of the portfolio's past daily returns. No model,
               but it can only see losses that already happened in the window.
- parametric:  assumes portfolio returns are normal, with the mean and the covariance
               matrix estimated from history: VaR = z * sigma_p - mu_p. Fast, but it
               understates fat tails.
- monte_carlo: simulates correlated asset log returns from a multivariate normal (using a
               Cholesky factor of the covariance matrix), revalues the portfolio, and takes
               the quantile. With normal shocks it converges to the parametric answer; its
               value is for positions that aren't linear in returns, such as options.

Horizon: every method computes a 1-day figure and scales it by sqrt(horizon_days)
(the square-root-of-time rule). That assumes daily returns are independent with constant
volatility, and it ignores the drift over the horizon. It is a standard simplification,
not a law: volatility clusters, so treat multi-day figures as approximate.
"""
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from risk.returns import check_weights, portfolio_returns

METHODS = ("historical", "parametric", "monte_carlo")
MIN_OBSERVATIONS = 30


@dataclass(frozen=True)
class VaRResult:
    """One VaR/ES estimate. *_pct are percent of portfolio value (2.5 means 2.5%)."""
    method: str
    confidence: float
    horizon_days: int
    var_pct: float
    es_pct: float
    var_usd: float
    es_usd: float
    portfolio_value: float
    observations: int

    def to_dict(self) -> dict:
        return asdict(self)


# --- 1-day estimates from returns (fractions, e.g. 0.021 = 2.1%) ---------------------------

def historical_var_es(returns: np.ndarray, confidence: float) -> tuple[float, float]:
    """Empirical 1-day VaR and ES of a sample of returns."""
    losses = -np.asarray(returns, dtype=float)
    var = float(np.quantile(losses, confidence))
    es = float(losses[losses >= var].mean())
    return var, es


def parametric_var_es(mu: float, sigma: float, confidence: float) -> tuple[float, float]:
    """Closed-form 1-day VaR and ES of a normal return with mean mu and standard deviation sigma."""
    z = norm.ppf(confidence)
    var = z * sigma - mu
    es = sigma * norm.pdf(z) / (1 - confidence) - mu
    return float(var), float(es)


def simulate_portfolio_returns(log_rets: pd.DataFrame, weights: Sequence[float], n_paths: int = 10_000,
                               seed: int | None = 42) -> np.ndarray:
    """Simulated 1-day portfolio returns: correlated normal log returns via a Cholesky factor."""
    w = check_weights(weights, log_rets.shape[1])
    mu = log_rets.mean().to_numpy()
    cov = np.atleast_2d(log_rets.cov().to_numpy())
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        raise ValueError("The covariance matrix is not positive definite (duplicate or "
                         "perfectly correlated tickers?), so Monte Carlo VaR can't be computed.")
    shocks = np.random.default_rng(seed).standard_normal((n_paths, len(mu)))
    simulated_log = mu + shocks @ chol.T
    return np.expm1(simulated_log) @ w


# --- Portfolio-level API -----------------------------------------------------------------

def _check_inputs(log_rets: pd.DataFrame, confidence: float, horizon_days: int, method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. Use one of {', '.join(METHODS)}.")
    if not 0.5 <= confidence < 1:
        raise ValueError("Confidence must be at least 0.5 and below 1 (e.g. 0.95).")
    if int(horizon_days) != horizon_days or horizon_days < 1:
        raise ValueError("Horizon must be a whole number of days, at least 1.")
    if len(log_rets) < MIN_OBSERVATIONS:
        raise ValueError(f"Need at least {MIN_OBSERVATIONS} daily returns, got {len(log_rets)}.")


def portfolio_var(log_rets: pd.DataFrame, weights: Sequence[float], confidence: float = 0.95,
                  horizon_days: int = 1, method: str = "historical", portfolio_value: float = 1.0,
                  n_paths: int = 10_000, seed: int | None = 42) -> VaRResult:
    """VaR and ES of a constant-weight portfolio.

    log_rets: daily log returns, one column per asset (see risk.returns.log_returns).
    weights: one per column, adding up to 1.
    """
    if isinstance(log_rets, pd.Series):
        log_rets = log_rets.to_frame()
    _check_inputs(log_rets, confidence, horizon_days, method)

    if method == "historical":
        var1, es1 = historical_var_es(portfolio_returns(log_rets, weights).to_numpy(), confidence)
    elif method == "parametric":
        w = check_weights(weights, log_rets.shape[1])
        simple = np.expm1(log_rets)                     # variance-covariance on simple returns,
        mu_p = float(simple.mean().to_numpy() @ w)      # which add up across assets
        sigma_p = float(np.sqrt(w @ np.atleast_2d(simple.cov().to_numpy()) @ w))
        var1, es1 = parametric_var_es(mu_p, sigma_p, confidence)
    else:
        if n_paths < 1000:
            raise ValueError("Use at least 1,000 Monte Carlo paths.")
        var1, es1 = historical_var_es(simulate_portfolio_returns(log_rets, weights, n_paths, seed), confidence)

    scale = np.sqrt(horizon_days)  # square-root-of-time rule (see module docstring)
    var, es = var1 * scale, es1 * scale
    return VaRResult(method=method, confidence=confidence, horizon_days=int(horizon_days),
                     var_pct=var * 100, es_pct=es * 100,
                     var_usd=var * portfolio_value, es_usd=es * portfolio_value,
                     portfolio_value=portfolio_value, observations=len(log_rets))


def compute_var(log_rets: pd.DataFrame, weights: Sequence[float], confidences: Iterable[float] = (0.95, 0.99),
                horizon_days: int = 1, methods: Iterable[str] = METHODS, portfolio_value: float = 1.0,
                n_paths: int = 10_000, seed: int | None = 42) -> list[VaRResult]:
    """Every combination of method and confidence level, for one portfolio."""
    return [portfolio_var(log_rets, weights, c, horizon_days, m, portfolio_value, n_paths, seed)
            for m in methods for c in confidences]
