"""
Guardrails: checks that keep the system safe and on track.

Input guardrail: reject bad tickers before any agent runs, so we never spend
tokens on junk input or pass untrusted text into prompts.

Untrusted-content guardrail: web search results are written by strangers, so
they are wrapped and marked as data before an agent sees them, and obvious
prompt-injection phrases are removed and logged.

Output guardrail: a report must contain a Buy/Hold/Sell recommendation before
it can go to a human for approval. This is plain code, so it always runs,
even when the critic (an LLM) says APPROVED.

Grounding guardrail: text an LLM writes from computed figures (e.g. a client's
portfolio summary) may only quote numbers that appear in those figures. Like the
evals' grounding_ratio, but strict: every number counts, including whole numbers
and dollar amounts, and one made-up number fails the check. It may also only name
tickers it was given (see unknown_tickers).

The other guardrails live in the graph:
- each sub-agent has a step limit, so a tool loop can't run forever
- the critic reviews every draft, with a revision cap
- a human approves the report before it's saved (human-in-the-loop)
- every decision is written to the audit log
"""
import re

from core.observability import log_event

# 1-5 letters, optionally followed by a class or exchange suffix: AAPL, BRK.B, BRK-B, SHOP.TO
TICKER_PATTERN = re.compile(r"^[A-Z]{1,5}([.\-][A-Z]{1,2})?$")


def validate_ticker(ticker: str) -> tuple[bool, str]:
    cleaned = (ticker or "").strip().upper()
    if not cleaned:
        return False, "Ticker is empty."
    if not TICKER_PATTERN.match(cleaned):
        return False, f"'{ticker}' doesn't look like a stock ticker (expected something like AAPL or BRK.B)."
    return True, cleaned


# --- Untrusted content (prompt injection) ------------------------------------

UNTRUSTED_OPEN = "<untrusted_content"
UNTRUSTED_CLOSE = "</untrusted_content>"

# Phrases that try to give the model new instructions. This list can't catch every
# attack, which is why it is only one layer: the agents also have read-only tools,
# a human approves every report, and nothing is saved without that approval.
INJECTION_PATTERN = re.compile(
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+instructions"
    r"|disregard\s+(all\s+|any\s+)?(the\s+|your\s+)?(previous\s+|prior\s+)?(instructions|rules|system prompt)"
    r"|forget\s+(all\s+|your\s+)?(previous\s+)?instructions"
    r"|you\s+are\s+now\s+"
    r"|new\s+instructions\s*:"
    r"|reveal\s+(your\s+|the\s+)?system\s+prompt",
    re.IGNORECASE,
)
_WRAPPER_TAGS = re.compile(r"</?\s*untrusted_content[^>]*>", re.IGNORECASE)


def wrap_untrusted(text: str, source: str) -> str:
    """
    Mark outside text as data before it reaches a prompt.

    - Removes any wrapper tags inside the text, so it can't "close" the wrapper early.
    - Replaces known injection phrases and logs that it happened.
    - Wraps the result in tags the research skill is told never to take orders from.
    """
    cleaned = _WRAPPER_TAGS.sub("", text or "")
    cleaned, hits = INJECTION_PATTERN.subn("[removed: possible prompt injection]", cleaned)
    if hits:
        log_event("prompt_injection_suspected", source=source, matches=hits)
    return f'{UNTRUSTED_OPEN} source="{source}">\n{cleaned}\n{UNTRUSTED_CLOSE}'


# --- Output checks -----------------------------------------------------------

# The writer ends every report with exactly one of these lines. Only this line is read: free text
# such as "a 'Buy' would be considered if..." in a Hold report must never be taken as the call.
RECOMMENDATION_LINES = ("Recommendation: BUY", "Recommendation: HOLD", "Recommendation: SELL")
_RECOMMENDATION_LINE = re.compile(r"^[\s*_]*recommendation[\s*_]*:[\s*_]*(buy|hold|sell)[\s*_.]*$",
                                  re.IGNORECASE | re.MULTILINE)


def extract_recommendation(report: str | None) -> str | None:
    """
    "BUY", "HOLD" or "SELL" from the report's "Recommendation: ..." line.

    Returns None if there is no such line, or if the report has lines that disagree, so a caller
    such as the trading step never has to guess.
    """
    if not report:
        return None
    calls = {m.upper() for m in _RECOMMENDATION_LINE.findall(report)}
    return calls.pop() if len(calls) == 1 else None


def check_report(report: str | None) -> list[str]:
    """Problems that must be fixed before a person is asked to approve the report."""
    issues = []
    if not report or not report.strip():
        issues.append("The report is empty.")
    elif extract_recommendation(report) is None:
        issues.append("The report must end with exactly one recommendation line: "
                      + ", ".join(f"'{line}'" for line in RECOMMENDATION_LINES) + ".")
    return issues


# Any number: 7, 1,234, 2.26, -0.5. Not digits inside words such as tickers (T0) or "S&P500".
_NUMBER = re.compile(r"(?<![A-Za-z0-9.])-?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str | None) -> set[float]:
    """Every number in the text, as values (so "60%", "60.0" and "60" are the same number)."""
    values = set()
    for match in _NUMBER.findall(text or ""):
        cleaned = match.replace(",", "").rstrip(".")
        try:
            values.add(round(float(cleaned), 4))
        except ValueError:
            continue
    return values


def ungrounded_numbers(text: str | None, sources: list[str | None], allowed: set[float] = frozenset()) -> list[float]:
    """Numbers in `text` that appear in none of the sources (or `allowed`). Empty means grounded."""
    known = set(allowed).union(*(numbers_in(s) for s in sources))
    return sorted(n for n in numbers_in(text) if n not in known)


# Anything that looks like a ticker: an all-caps word of 1-5 characters, optionally with a
# class or exchange suffix (AAPL, BRK.B, SHOP.TO, T0). Ordinary capitalized words ("Right")
# have lowercase letters, so they never match.
_TICKER_LIKE = re.compile(r"(?<![\w.$&\-])[A-Z][A-Z0-9]{0,4}(?:[.\-][A-Z]{1,2})?(?![\w&]|[.\-][A-Z])")

# All-caps words that are not tickers in plain-English text. Extend it if a common word is
# wrongly flagged; anything else that looks like a ticker must be one the text was given.
COMMON_UPPERCASE_WORDS = frozenset({
    "A", "I", "OK", "US", "USA", "UK", "EU", "AI", "CEO", "CFO", "IPO", "GDP", "CPI", "FED", "ETF", "ETFS",
    "ESG", "IRA", "VAR", "ES", "HHI", "FAQ", "NOTE", "CASH",
})


def unknown_tickers(text: str | None, allowed: set[str], sources: list[str | None] = ()) -> list[str]:
    """Ticker-like words in `text` that are neither `allowed` nor in any of the sources. Empty means grounded."""
    known = {t.upper() for t in allowed} | COMMON_UPPERCASE_WORDS
    for source in sources:
        known.update(_TICKER_LIKE.findall(source or ""))
    return sorted({t for t in _TICKER_LIKE.findall(text or "") if t not in known})
