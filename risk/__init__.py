"""
Market-risk analytics: Value at Risk three ways, Expected Shortfall, a VaR backtest,
and Black-Scholes option greeks. Plain NumPy, pandas and SciPy: no LLM involved.

    returns.py   prices -> daily log returns -> portfolio returns
    var.py       historical, parametric and Monte Carlo VaR and Expected Shortfall
    backtest.py  rolling historical VaR backtest with Kupiec's proportion-of-failures test
    greeks.py    Black-Scholes price and greeks for European calls and puts
"""
from risk.backtest import BacktestResult, backtest_var, evaluate_forecasts, kupiec_pof
from risk.greeks import Greeks, black_scholes
from risk.returns import load_prices, log_returns, portfolio_returns
from risk.var import METHODS, VaRResult, compute_var, portfolio_var

__all__ = [
    "METHODS", "BacktestResult", "Greeks", "VaRResult", "backtest_var", "black_scholes", "compute_var",
    "evaluate_forecasts", "kupiec_pof", "load_prices", "log_returns", "portfolio_returns", "portfolio_var",
]
