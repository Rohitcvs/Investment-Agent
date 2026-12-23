"""
Client-friendly summary of a portfolio review, with an optional LLM rewrite.

By default the summary is the deterministic template from risk.portfolio_review
(client_summary): testable, and every figure comes straight from the review.

If a chat model is passed, it may rewrite the template in warmer language, using the
versioned `portfolio_summary` skill. The rewrite is only used if it passes the grounding
guardrails: every number in it must appear in the template or the computed review, and
every ticker it names must be one of the client's holdings. One made-up number, an
unknown ticker, an empty answer, an error or an over-long answer falls back to the
template, with the reason recorded. The "not investment advice" line is always added by code, never left to the model.
"""
import re
from dataclasses import asdict, dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agents.guardrails import numbers_in, ungrounded_numbers, unknown_tickers
from agents.skills import get_skill
from core.observability import log_event
from risk.portfolio_review import NOT_ADVICE, PortfolioReview, client_summary

MAX_SUMMARY_CHARS = 2_000
_OWN_DISCLAIMER = re.compile(r"[^.!?]*\b(?:not|isn't|is not)\b[^.!?]*\b(?:investment|financial) advice\b[^.!?]*[.!?]",
                             re.IGNORECASE)


@dataclass(frozen=True)
class ClientSummary:
    text: str
    source: str                                  # "template" or "llm"
    skill: str | None = None                     # e.g. "portfolio_summary@1.0.0" when a model was asked
    fallback_reason: str | None = None           # why an LLM rewrite wasn't used
    ungrounded_numbers: list[float] = field(default_factory=list)
    unknown_tickers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def review_numbers(review: PortfolioReview) -> set[float]:
    """Every number in the review: its fields, and any inside its text (e.g. suggestion reasons)."""
    found: set[float] = set()

    def walk(value):
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            found.add(round(float(value), 4))
        elif isinstance(value, str):
            found.update(numbers_in(value))
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)

    walk(review.to_dict())
    return found


def _text_of(message) -> str:
    text = message.text  # a property in newer LangChain versions, a method in older ones
    return text if isinstance(text, str) else text()


def summarize_for_client(review: PortfolioReview, model: BaseChatModel | None = None,
                         skill_versions: dict | None = None) -> ClientSummary:
    """The client summary: the template, or a grounded LLM rewrite of it when a model is given."""
    template = client_summary(review)
    if model is None:
        return ClientSummary(text=template, source="template")

    skill = get_skill("portfolio_summary", pins=skill_versions)

    def fallback(reason: str, numbers: list[float] | None = None, tickers: list[str] | None = None) -> ClientSummary:
        log_event("portfolio_summary_fallback", reason=reason, skill=skill.key, ungrounded=numbers or [],
                  unknown_tickers=tickers or [])
        return ClientSummary(text=template, source="template", skill=skill.key, fallback_reason=reason,
                             ungrounded_numbers=numbers or [], unknown_tickers=tickers or [])

    draft = template.replace(NOT_ADVICE, "").strip()
    try:
        response = model.invoke([SystemMessage(skill.prompt), HumanMessage(f"Summary to rewrite:\n\n{draft}")])
    except Exception as exc:  # noqa: BLE001  (any model failure means: use the template)
        return fallback(f"model error: {exc!r}"[:200])

    body = _OWN_DISCLAIMER.sub("", _text_of(response)).strip()  # the code adds the one disclaimer
    if not body:
        return fallback("empty answer")
    if len(body) > MAX_SUMMARY_CHARS:
        return fallback("answer too long")
    made_up = ungrounded_numbers(body, [template], allowed=review_numbers(review))
    if made_up:
        return fallback("numbers not in the review", made_up)
    strangers = unknown_tickers(body, set(review.weights_pct), sources=[template])
    if strangers:
        return fallback("tickers not in the client's holdings", tickers=strangers)
    return ClientSummary(text=f"{body} {NOT_ADVICE}", source="llm", skill=skill.key)
