"""
Backtesting VaR: would the model have been right?

Each day, historical VaR is estimated from the previous `window` days (250 by default,
about a trading year) and compared with that day's actual loss. A day whose loss is
bigger than the VaR is an *exception*. At 95% confidence a good model has exceptions on
about 5% of days: many more means it understates risk, many fewer means it overstates it.

Kupiec's proportion-of-failures (POF) test asks whether the exception rate is consistent
with the expected rate. Its likelihood ratio

    LR = -2 ln[ (1-p)^(T-N) p^N ] + 2 ln[ (1-N/T)^(T-N) (N/T)^N ]

(T days, N exceptions, p = 1 - confidence) follows a chi-squared distribution with one
degree of freedom if the model is right. A small p-value (below 0.05) rejects the model.
The test only checks the count, not whether exceptions cluster together.
"""
from dataclasses import asdict, dataclass

import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2


@dataclass(frozen=True)
class BacktestResult:
    confidence: float
    window: int
    days_tested: int
    exceptions: int
    expected_exceptions: float
    exception_rate: float
    kupiec_lr: float
    kupiec_p_value: float
    rejected: bool  # at the 5% significance level

    def to_dict(self) -> dict:
        return asdict(self)


def kupiec_pof(exceptions: int, days: int, confidence: float) -> tuple[float, float]:
    """Kupiec's likelihood ratio and its p-value. Handles 0 or all-day exceptions (0 * log 0 = 0)."""
    if days <= 0 or not 0 <= exceptions <= days:
        raise ValueError("Need 0 <= exceptions <= days and days > 0.")
    n, t, p = exceptions, days, 1 - confidence
    pi = n / t
    log_null = xlogy(t - n, 1 - p) + xlogy(n, p)
    log_alt = xlogy(t - n, 1 - pi) + xlogy(n, pi)
    lr = max(0.0, float(-2 * (log_null - log_alt)))  # clip tiny negative rounding errors
    return lr, float(chi2.sf(lr, df=1))


def rolling_historical_var(returns: pd.Series, window: int = 250, confidence: float = 0.95) -> pd.Series:
    """For each day, the historical VaR estimated from the `window` days *before* it (no look-ahead)."""
    losses = -returns.astype(float)
    return losses.rolling(window).quantile(confidence, interpolation="linear").shift(1)


def evaluate_forecasts(returns: pd.Series, var_forecasts: pd.Series, confidence: float,
                       window: int = 0) -> BacktestResult:
    """Count exceptions of any VaR forecast series (as positive loss fractions) and run Kupiec's test."""
    frame = pd.DataFrame({"loss": -returns.astype(float), "var": var_forecasts}).dropna()
    if frame.empty:
        raise ValueError("No days to test: need more returns than the window.")
    days = len(frame)
    exceptions = int((frame["loss"] > frame["var"]).sum())
    lr, p_value = kupiec_pof(exceptions, days, confidence)
    return BacktestResult(confidence=confidence, window=window, days_tested=days, exceptions=exceptions,
                          expected_exceptions=days * (1 - confidence), exception_rate=exceptions / days,
                          kupiec_lr=lr, kupiec_p_value=p_value, rejected=bool(p_value < 0.05))


def backtest_var(returns: pd.Series, window: int = 250, confidence: float = 0.95) -> BacktestResult:
    """Rolling historical-VaR backtest of a daily return series (e.g. risk.returns.portfolio_returns)."""
    returns = pd.Series(returns, dtype=float)
    if len(returns) <= window:
        raise ValueError(f"Need more than {window} daily returns to backtest, got {len(returns)}.")
    return evaluate_forecasts(returns, rolling_historical_var(returns, window, confidence), confidence, window)
