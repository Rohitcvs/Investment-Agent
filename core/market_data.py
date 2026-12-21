"""
Daily price history from Yahoo Finance, retried on failure and cached.

The agents' tools and the risk package both load prices through here, so a
single analysis downloads each ticker once. yfinance is imported inside the
download function, so the rest of the project (and the tests) load without it.
"""
from core.resilience import TTLCache, with_retry
from core.settings import settings

_history_cache = TTLCache(settings.cache_ttl_seconds)


def _download_history(ticker: str, period: str = "1y"):
    """Raw download from Yahoo Finance. Kept separate so tests can replace it."""
    import yfinance as yf

    return yf.Ticker(ticker).history(period=period)


@with_retry(attempts=settings.retry_attempts)
def _download_with_retry(ticker: str, period: str):
    return _download_history(ticker, period)


def get_price_history(ticker: str, period: str = "1y"):
    """Daily OHLCV prices for `period` (a yfinance period such as "1y" or "2y"), retried and cached."""
    key = ("history", ticker.upper(), period)
    return _history_cache.get_or_compute(key, lambda: _download_with_retry(ticker, period))
