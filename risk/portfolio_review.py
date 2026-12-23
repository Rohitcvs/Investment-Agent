"""
Client portfolio review: how concentrated, how diversified and how risky a client's
portfolio is, compared with what their risk tolerance allows, plus rebalancing ideas.

Advisory only. Nothing here creates, proposes or places orders: suggestions are text and
target weights for an advisor to discuss with the client. This module imports nothing
from trading/.

Measures:
- Allocation: each holding's share of the portfolio's market value.
- Concentration: the largest position, the top 3, the Herfindahl-Hirschman Index
  (HHI = sum of squared weights: 1.0 for a single stock, 1/N for N equal positions) and
  the "effective number of holdings" (1 / HHI). Any position above `concentration_limit`
  (20% by default) is flagged.
- Diversification: the average correlation between every pair of holdings (near 1 means
  they move together, so owning several gives little protection) and the portfolio's
  annualized volatility (daily volatility x sqrt(252)).
- Risk vs. tolerance: the 1-day 95% Value at Risk from risk.var, compared with the limits
  for the client's tolerance in TOLERANCE_LIMITS.

Rebalancing: positions above the limit are trimmed to it and the excess is spread over
the other holdings in proportion to their size. If the result is still too risky for the
client, part of the portfolio moves to cash (assumed to return 0% over a day, so risk
scales down in proportion). Positions are never sold to zero and no new tickers are named.
"""
import math
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from risk.returns import portfolio_returns
from risk.var import portfolio_var

TRADING_DAYS = 252
DEFAULT_CONCENTRATION_LIMIT = 0.20   # flag any single position above 20% of the portfolio
WELL_ABOVE_FACTOR = 1.5              # "well above" a limit means more than 1.5x it
MIN_CHANGE_PCT = 0.5                 # ignore rebalancing moves smaller than half a percentage point


@dataclass(frozen=True)
class RiskLimits:
    """The most risk a client with this tolerance should carry."""
    max_var_95_1d_pct: float      # 1-day 95% Value at Risk, % of portfolio value
    max_volatility_pct: float     # annualized volatility, %


# The single place to change what each risk tolerance allows. The two limits are
# consistent with each other: for normal returns, 1-day 95% VaR ~= 1.645 * vol / sqrt(252)
# ~= 0.104 * annual vol. "moderate" is roughly a broad stock index (~16% volatility).
TOLERANCE_LIMITS: dict[str, RiskLimits] = {
    "conservative": RiskLimits(max_var_95_1d_pct=1.0, max_volatility_pct=10.0),
    "moderate": RiskLimits(max_var_95_1d_pct=1.75, max_volatility_pct=16.0),
    "aggressive": RiskLimits(max_var_95_1d_pct=3.0, max_volatility_pct=28.0),
}
GOALS = ("retirement", "growth", "income", "preservation", "education")


# --- Inputs ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Holding:
    """One position: give market_value, or shares and price (not both)."""
    ticker: str
    market_value: float | None = None
    shares: float | None = None
    price: float | None = None

    @property
    def value(self) -> float:
        if self.market_value is not None:
            if self.shares is not None or self.price is not None:
                raise ValueError(f"{self.ticker}: give market_value, or shares and price, not both.")
            value = self.market_value
        elif self.shares is not None and self.price is not None:
            if self.shares <= 0 or self.price <= 0:
                raise ValueError(f"{self.ticker}: shares and price must be positive.")
            value = self.shares * self.price
        else:
            raise ValueError(f"{self.ticker}: give market_value, or both shares and price.")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{self.ticker}: market value must be a positive number.")
        return float(value)


@dataclass(frozen=True)
class ClientProfile:
    risk_tolerance: str
    goal: str
    horizon_years: float

    def validated(self) -> "ClientProfile":
        tolerance, goal = str(self.risk_tolerance).strip().lower(), str(self.goal).strip().lower()
        if tolerance not in TOLERANCE_LIMITS:
            raise ValueError(f"Unknown risk tolerance {self.risk_tolerance!r}. "
                             f"Use one of: {', '.join(TOLERANCE_LIMITS)}.")
        if goal not in GOALS:
            raise ValueError(f"Unknown goal {self.goal!r}. Use one of: {', '.join(GOALS)}.")
        if not 0 < self.horizon_years <= 100:
            raise ValueError("Time horizon must be more than 0 and at most 100 years.")
        return ClientProfile(tolerance, goal, float(self.horizon_years))


def _as_holdings(holdings: Iterable[Holding | Mapping]) -> dict[str, float]:
    """Market value per ticker. The same ticker listed twice (e.g. two accounts) is added up."""
    values: dict[str, float] = {}
    for h in holdings:
        h = h if isinstance(h, Holding) else Holding(**h)
        ticker = str(h.ticker or "").strip().upper()
        if not ticker:
            raise ValueError("Every holding needs a ticker.")
        values[ticker] = values.get(ticker, 0.0) + Holding(ticker, h.market_value, h.shares, h.price).value
    if not values:
        raise ValueError("The portfolio is empty: add at least one holding.")
    return values


# --- Result ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Suggestion:
    """A rebalancing idea for an advisor to discuss. Not an order."""
    action: str                    # "reduce", "increase", "add_cash" or "diversify"
    ticker: str | None             # None for cash or portfolio-wide ideas
    current_weight_pct: float
    target_weight_pct: float
    reason: str


@dataclass(frozen=True)
class PortfolioReview:
    """Figures are rounded once, here, so every consumer (summary, API, checks) sees the same numbers."""
    profile: dict
    total_value: float
    weights_pct: dict[str, float]           # largest first
    largest_ticker: str
    largest_position_pct: float
    top3_pct: float
    hhi: float                              # 0-1; 1.0 = a single holding
    effective_holdings: float               # 1 / HHI
    concentration_limit_pct: float
    concentrated_positions: list[str]       # above the limit
    avg_correlation: float | None           # None with a single holding
    volatility_pct: float                   # annualized
    var_pct: float                          # 1-day 95%
    es_pct: float
    var_usd: float
    es_usd: float
    limits: dict
    var_status: str                         # "within", "above" or "well above"
    volatility_status: str
    risk_status: str                        # the worse of the two
    suggestions: list[Suggestion] = field(default_factory=list)
    target_weights_pct: dict[str, float] = field(default_factory=dict)   # includes "CASH" when suggested
    target_var_pct: float | None = None
    target_volatility_pct: float | None = None
    observations: int = 0
    method: str = "historical"

    def to_dict(self) -> dict:
        return asdict(self)


# --- Analytics ---------------------------------------------------------------------------

def compare_to_limit(value: float, limit: float) -> str:
    """'within' the limit, 'above' it, or 'well above' it (more than WELL_ABOVE_FACTOR x)."""
    if value <= limit:
        return "within"
    return "above" if value <= limit * WELL_ABOVE_FACTOR else "well above"


def _worse(*statuses: str) -> str:
    order = ("within", "above", "well above")
    return max(statuses, key=order.index)


def concentration(weights: Mapping[str, float]) -> tuple[float, float, float, float]:
    """(largest weight, top-3 weight, HHI, effective number of holdings), from weights adding up to 1."""
    w = np.sort(np.asarray(list(weights.values()), dtype=float))[::-1]
    hhi = float(np.sum(w**2))
    return float(w[0]), float(w[:3].sum()), hhi, 1 / hhi


def average_correlation(log_rets: pd.DataFrame) -> float | None:
    """Mean correlation over every pair of columns; None with fewer than two."""
    if log_rets.shape[1] < 2:
        return None
    corr = log_rets.corr().to_numpy()
    pairs = corr[np.triu_indices_from(corr, k=1)]
    return float(np.nanmean(pairs))


def annual_volatility(log_rets: pd.DataFrame, weights: Iterable[float]) -> float:
    """Annualized volatility of the constant-weight portfolio (sqrt-of-time, like risk.var)."""
    return float(portfolio_returns(log_rets, list(weights)).std() * np.sqrt(TRADING_DAYS))


def cap_weights(weights: Mapping[str, float], cap: float) -> dict[str, float]:
    """Trim every weight to `cap` and spread the excess over the others in proportion to their size.

    Repeats until nothing is above the cap, since spreading can push another holding over.
    If there are too few holdings to stay under the cap (N x cap < 1), returns equal weights.
    """
    w = dict(weights)
    if cap * len(w) < 1 - 1e-12:
        return {t: 1 / len(w) for t in w}
    for _ in range(len(w)):
        over = [t for t, x in w.items() if x > cap + 1e-12]
        if not over:
            break
        excess = sum(w[t] - cap for t in over)
        for t in over:
            w[t] = cap
        under = {t: x for t, x in w.items() if x < cap - 1e-12}
        room = sum(under.values())
        for t, x in under.items():
            w[t] = x + excess * x / room
    return w


def review_portfolio(holdings: Iterable[Holding | Mapping], profile: ClientProfile | Mapping,
                     log_rets: pd.DataFrame, concentration_limit: float = DEFAULT_CONCENTRATION_LIMIT,
                     method: str = "historical") -> PortfolioReview:
    """Review a client's portfolio against their risk tolerance.

    holdings: Holding objects or dicts with ticker and market_value (or shares and price).
    profile: ClientProfile or a dict with risk_tolerance, goal and horizon_years.
    log_rets: daily log returns with a column for every holding (risk.returns.log_returns).
    """
    profile = (profile if isinstance(profile, ClientProfile) else ClientProfile(**profile)).validated()
    if not 0 < concentration_limit <= 1:
        raise ValueError("concentration_limit must be more than 0 and at most 1 (e.g. 0.20).")
    values = _as_holdings(holdings)
    missing = [t for t in values if t not in log_rets.columns]
    if missing:
        raise ValueError(f"No return history for: {', '.join(missing)}.")

    total = sum(values.values())
    weights = dict(sorted(((t, v / total) for t, v in values.items()), key=lambda kv: -kv[1]))
    tickers = list(weights)
    rets = log_rets[tickers].dropna()
    limits = TOLERANCE_LIMITS[profile.risk_tolerance]

    largest, top3, hhi, effective = concentration(weights)
    risk = portfolio_var(rets, list(weights.values()), confidence=0.95, horizon_days=1, method=method,
                         portfolio_value=total)
    vol = annual_volatility(rets, weights.values()) * 100
    var_status = compare_to_limit(risk.var_pct, limits.max_var_95_1d_pct)
    vol_status = compare_to_limit(vol, limits.max_volatility_pct)
    concentrated = [t for t, w in weights.items() if w > concentration_limit + 1e-12]

    suggestions, targets, target_var, target_vol = _rebalance(
        weights, rets, concentration_limit, limits, method, too_concentrated=bool(concentrated),
        too_risky=_worse(var_status, vol_status) != "within", tolerance=profile.risk_tolerance)

    pct = lambda x: round(float(x) * 100, 2)  # noqa: E731
    corr = average_correlation(rets)
    return PortfolioReview(
        profile=asdict(profile),
        total_value=round(total, 2),
        weights_pct={t: pct(w) for t, w in weights.items()},
        largest_ticker=tickers[0],
        largest_position_pct=pct(largest),
        top3_pct=pct(top3),
        hhi=round(hhi, 4),
        effective_holdings=round(effective, 2),
        concentration_limit_pct=pct(concentration_limit),
        concentrated_positions=concentrated,
        avg_correlation=None if corr is None else round(corr, 2),
        volatility_pct=round(vol, 2),
        var_pct=round(float(risk.var_pct), 2),
        es_pct=round(float(risk.es_pct), 2),
        var_usd=round(float(risk.var_usd), 2),
        es_usd=round(float(risk.es_usd), 2),
        limits=asdict(limits),
        var_status=var_status,
        volatility_status=vol_status,
        risk_status=_worse(var_status, vol_status),
        suggestions=suggestions,
        target_weights_pct=targets,
        target_var_pct=target_var,
        target_volatility_pct=target_vol,
        observations=risk.observations,
        method=method,
    )


def _rebalance(weights: dict[str, float], rets: pd.DataFrame, cap: float, limits: RiskLimits, method: str,
               too_concentrated: bool, too_risky: bool, tolerance: str):
    """Target weights and the suggestions that get there. Returns ([], {}, None, None) if nothing to fix."""
    if not (too_concentrated or too_risky):
        return [], {}, None, None
    suggestions: list[Suggestion] = []
    cap_pct = round(cap * 100, 2)

    target = cap_weights(weights, cap) if too_concentrated else dict(weights)
    if too_concentrated and cap * len(weights) < 1 - 1e-12:
        needed = math.ceil(1 / cap - 1e-9) - len(weights)
        suggestions.append(Suggestion(
            action="diversify", ticker=None, current_weight_pct=0.0, target_weight_pct=0.0,
            reason=(f"With only {len(weights)} holding(s), at least one must be above {cap_pct}% of the "
                    f"portfolio. Adding at least {needed} more holding(s) would let every position stay under it.")))

    # Risk of the trimmed portfolio; if still above the limits, move part of it to cash.
    w = list(target.values())
    var_t = float(portfolio_var(rets, w, 0.95, 1, method).var_pct)
    vol_t = annual_volatility(rets, w) * 100
    cash = 0.0
    if var_t > limits.max_var_95_1d_pct or vol_t > limits.max_volatility_pct:
        keep = min(limits.max_var_95_1d_pct / var_t, limits.max_volatility_pct / vol_t)
        cash = math.ceil((1 - keep) * 100) / 100   # whole percent, rounded up so the result is within the limits
        target = {t: x * (1 - cash) for t, x in target.items()}
        var_t, vol_t = var_t * (1 - cash), vol_t * (1 - cash)

    for ticker, current in weights.items():
        change = (target[ticker] - current) * 100
        if abs(change) < MIN_CHANGE_PCT:
            continue
        if change < 0 and current > cap + 1e-12:
            reason = (f"{ticker} is {round(current * 100, 2)}% of the portfolio, above the {cap_pct}% limit "
                      f"for one position. A single company's bad news would hit the whole portfolio.")
        elif change < 0:
            reason = f"Part of the move to cash, to bring risk within the {tolerance} limits."
        else:
            reason = "Receives part of the amount trimmed from the largest position(s), to spread risk more evenly."
        suggestions.append(Suggestion(action="reduce" if change < 0 else "increase", ticker=ticker,
                                      current_weight_pct=round(current * 100, 2),
                                      target_weight_pct=round(target[ticker] * 100, 2), reason=reason))
    if cash:
        suggestions.append(Suggestion(
            action="add_cash", ticker=None, current_weight_pct=0.0, target_weight_pct=round(cash * 100, 2),
            reason=(f"Even after spreading the holdings, the 1-day VaR or volatility would be above the {tolerance} "
                    f"limits ({limits.max_var_95_1d_pct}% VaR, {limits.max_volatility_pct}% volatility). Holding "
                    f"{round(cash * 100, 2)}% in cash or short-term bonds brings both within them.")))

    targets = {t: round(x * 100, 2) for t, x in target.items()}
    if cash:
        targets["CASH"] = round(cash * 100, 2)
    return suggestions, targets, round(var_t, 2), round(vol_t, 2)


# --- Plain-English summary ---------------------------------------------------------------

NOT_ADVICE = ("This summary is for discussion with your advisor and is not investment advice; "
              "past returns don't guarantee future results.")


def _pct(x: float) -> str:
    """60.0 -> "60%", 21.32 -> "21.32%"."""
    return f"{x:,.2f}".rstrip("0").rstrip(".") + "%"


def _usd(x: float) -> str:
    return f"${x:,.0f}"


def _years(x: float) -> str:
    return "year" if x == 1 else f"{x:g} years"


GOAL_PHRASES = {"retirement": "saving for retirement", "growth": "investing for growth",
                "income": "investing for income", "preservation": "protecting your savings",
                "education": "saving for education"}


def _article(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def client_summary(review: PortfolioReview) -> str:
    """A short, plain-English summary for the client, built only from the review's numbers.

    Deterministic (a template, no LLM), so it's testable and every figure is grounded.
    """
    p = review.profile
    n = len(review.weights_pct)
    investor = _article(p["risk_tolerance"]) + " investor"
    sentences = [
        f"Your {_usd(review.total_value)} portfolio holds {n} investment{'s' if n != 1 else ''}, and you've told "
        f"us you're {investor} {GOAL_PHRASES[p['goal']]} over the next {_years(p['horizon_years'])}."
    ]

    # Concentration.
    if n == 1:
        sentences.append(f"Everything is in {review.largest_ticker}, so your portfolio rises and falls with that "
                         f"one investment.")
    else:
        limit = _pct(review.concentration_limit_pct)
        if review.concentrated_positions:
            flagged = _join(review.concentrated_positions)
            sentences.append(
                f"The largest holding, {review.largest_ticker}, is {_pct(review.largest_position_pct)} of the "
                f"portfolio and the top three make up {_pct(review.top3_pct)}; {flagged} "
                f"{'is' if len(review.concentrated_positions) == 1 else 'are'} above the {limit} we suggest for any "
                f"single holding, so your portfolio behaves like about {review.effective_holdings:g} equal-sized "
                f"holdings rather than {n}.")
        else:
            sentences.append(
                f"No single holding is above the {limit} we suggest (the largest, {review.largest_ticker}, is "
                f"{_pct(review.largest_position_pct)}), so the money is spread across the equivalent of about "
                f"{review.effective_holdings:g} equal-sized holdings.")

    # Diversification.
    vol = (f"over a year your portfolio's value typically moves up or down by about {_pct(review.volatility_pct)} "
           f"(its volatility)")
    if review.avg_correlation is None:
        sentences.append(f"With a single holding there's no diversification, and {vol}.")
    else:
        corr = review.avg_correlation
        together = ("move largely independently of each other" if corr < 0.2 else
                    "tend to move together to some degree" if corr < 0.5 else "tend to move together closely")
        sentences.append(f"Your holdings {together} (an average correlation of {corr:g}, where 1 means they always "
                         f"move in step), and {vol}.")

    # Risk vs. tolerance.
    sentences.append(
        f"Your portfolio's Value at Risk, the loss we'd expect to exceed on only 1 day in 20, is {_pct(review.var_pct)} "
        f"({_usd(review.var_usd)}), and on those bad days the average loss is {_pct(review.es_pct)} "
        f"({_usd(review.es_usd)}).")
    limits = review.limits
    status = review.risk_status
    sentences.append(
        f"That puts your portfolio's risk {status} what we'd suggest for {investor}: a daily "
        f"Value at Risk of up to {_pct(limits['max_var_95_1d_pct'])} and volatility of up to "
        f"{_pct(limits['max_volatility_pct'])}.")

    # Suggestions.
    sentences.append(_suggestion_sentence(review))
    sentences.append(NOT_ADVICE)
    return " ".join(sentences)


def _suggestion_sentence(review: PortfolioReview) -> str:
    if not review.suggestions:
        return ("No changes are needed for now; it's worth reviewing again if the holdings or your goals change.")
    steps = []
    for s in review.suggestions:
        if s.action == "reduce" and s.ticker in review.concentrated_positions:
            steps.append(f"trimming {s.ticker} from {_pct(s.current_weight_pct)} to {_pct(s.target_weight_pct)}")
    if any(s.action == "increase" for s in review.suggestions):
        steps.append("spreading that money across the other holdings")
    if any(s.action == "reduce" and s.ticker not in review.concentrated_positions for s in review.suggestions) \
            and not review.concentrated_positions:
        steps.append("reducing each holding a little")
    cash = next((s for s in review.suggestions if s.action == "add_cash"), None)
    if cash:
        steps.append(f"keeping {_pct(cash.target_weight_pct)} in cash or short-term bonds")
    if any(s.action == "diversify" for s in review.suggestions):
        steps.append("adding more holdings so no single one has to be so large")
    # Say what the change achieves, leading with whichever measure is over the client's limit.
    effects = []
    if (review.volatility_status != "within" and review.target_volatility_pct is not None
            and review.target_volatility_pct < review.volatility_pct):
        effects.append(f"its volatility to about {_pct(review.target_volatility_pct)}")
    if review.target_var_pct is not None and review.target_var_pct < review.var_pct:
        effects.append(f"the daily Value at Risk to about {_pct(review.target_var_pct)}")
    effect = f", which would lower {_join(effects)}" if effects else ""
    lead = "To bring it in line" if review.risk_status != "within" else "To spread the risk more evenly"
    return f"{lead}, we'd suggest {_join(steps)}{effect}."
