"""
Black-Scholes(-Merton) price and greeks for European options, with a continuous dividend yield q.

Every input can be a scalar or a NumPy array (they broadcast together), so a whole option
chain is priced in one call. `kind` is "call", "put", or an array of those.

Assumptions: the underlying follows geometric Brownian motion with *constant* volatility
and interest rate, no transaction costs, and exercise only at expiry. Real markets show a
volatility smile, so the sigma here is the option's implied volatility, not a forecast.

Units:
- T in years, r, q and sigma as annual decimals (0.05 = 5%).
- vega and rho per 1.00 change in sigma or r: divide by 100 for "per 1 percentage point".
- theta per year: divide by 365 for per calendar day (or 252 for per trading day).
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm


@dataclass(frozen=True)
class Greeks:
    price: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta: np.ndarray
    rho: np.ndarray


def black_scholes(S, K, T, r, sigma, q=0.0, kind="call") -> Greeks:
    """Price, delta, gamma, vega, theta and rho of European calls and/or puts."""
    S, K, T, r, sigma, q = (np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    kind = np.char.lower(np.asarray(kind, dtype=str))
    if not np.all(np.isin(kind, ("call", "put"))):
        raise ValueError("kind must be 'call' or 'put'.")
    if np.any(S <= 0) or np.any(K <= 0) or np.any(T <= 0) or np.any(sigma <= 0):
        raise ValueError("S, K, T and sigma must be positive.")
    is_call = kind == "call"

    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    call = S * disc_q * ndtr(d1) - K * disc_r * ndtr(d2)
    put = K * disc_r * ndtr(-d2) - S * disc_q * ndtr(-d1)
    decay = -S * disc_q * pdf_d1 * sigma / (2 * sqrt_t)  # the time-decay term shared by calls and puts

    return Greeks(
        price=np.where(is_call, call, put),
        delta=np.where(is_call, disc_q * ndtr(d1), disc_q * (ndtr(d1) - 1)),
        gamma=disc_q * pdf_d1 / (S * sigma * sqrt_t),
        vega=S * disc_q * pdf_d1 * sqrt_t,
        theta=np.where(is_call,
                       decay - r * K * disc_r * ndtr(d2) + q * S * disc_q * ndtr(d1),
                       decay + r * K * disc_r * ndtr(-d2) - q * S * disc_q * ndtr(-d1)),
        rho=np.where(is_call, K * T * disc_r * ndtr(d2), -K * T * disc_r * ndtr(-d2)),
    )
