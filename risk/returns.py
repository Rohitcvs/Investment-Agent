"""
Returns: from prices to daily log returns, and from asset returns to portfolio returns.

Log returns, ln(P_t / P_{t-1}), add up over time but not across assets. A portfolio's
return is the weighted sum of its assets' *simple* returns, so portfolio_returns converts
first: R = exp(r) - 1, then R_p = w . R. This assumes the weights are rebalanced daily
(constant weights), the usual convention for VaR.
"""
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from core.market_data import get_price_history


def check_weights(weights: Sequence[float], n_assets: int) -> np.ndarray:
    """Weights as a float array: one per asset, finite, adding up to 1. Shorts (negative weights) are allowed."""
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != n_assets:
        raise ValueError(f"Got {w.size} weights for {n_assets} tickers.")
    if not np.all(np.isfinite(w)):
        raise ValueError("Weights must be finite numbers.")
    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Weights must add up to 1 (they add up to {w.sum():.6f}).")
    return w


def load_prices(tickers: Sequence[str], period: str = "2y",
                loader: Callable[..., pd.DataFrame] = get_price_history) -> pd.DataFrame:
    """Daily closing prices, one column per ticker, on the dates every ticker traded.

    Uses the project's cached, retried Yahoo Finance loader by default; pass `loader`
    (ticker, period) -> OHLCV DataFrame to use another source.
    """
    if not tickers:
        raise ValueError("At least one ticker is required.")
    columns = {}
    for ticker in tickers:
        hist = loader(ticker, period)
        if hist is None or hist.empty or "Close" not in hist:
            raise ValueError(f"No price data for {ticker}.")
        close = hist["Close"].astype(float)
        index = pd.DatetimeIndex(close.index)
        if index.tz is not None:  # align exchanges in different time zones on the calendar date
            index = index.tz_localize(None)
        close.index = index.normalize()
        columns[ticker.upper()] = close[~close.index.duplicated(keep="last")]
    return pd.DataFrame(columns).dropna()


def log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Daily log returns ln(P_t / P_{t-1}). The first row (no previous price) is dropped."""
    if (prices <= 0).to_numpy().any():
        raise ValueError("Prices must be positive to take log returns.")
    return np.log(prices).diff().iloc[1:]


def portfolio_returns(log_rets: pd.DataFrame, weights: Sequence[float]) -> pd.Series:
    """Daily simple returns of a constant-weight portfolio, from its assets' log returns."""
    w = check_weights(weights, log_rets.shape[1])
    return pd.Series(np.expm1(log_rets.to_numpy()) @ w, index=log_rets.index, name="portfolio")
