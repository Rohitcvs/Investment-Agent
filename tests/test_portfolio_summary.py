"""The client summary: the deterministic template, and the grounded LLM rewrite (scripted fake models only)."""
import re

import pytest
from langchain_core.messages import AIMessage

from agents.guardrails import numbers_in, ungrounded_numbers, unknown_tickers
from agents.portfolio_summary import review_numbers, summarize_for_client
from agents.skills import get_skill
from risk.portfolio_review import NOT_ADVICE, client_summary, review_portfolio
from tests.conftest import FakeModel
from tests.test_portfolio_review import MODERATE, holdings, returns

CONCENTRATED = {"T0": 600_000, "T1": 100_000, "T2": 100_000, "T3": 100_000, "T4": 100_000}


def concentrated_review(**profile):
    rets = returns(daily_vol=0.018, corr=0.3, n=750, seed=1)
    return review_portfolio(holdings(CONCENTRATED), {**MODERATE, **profile}, rets)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def pct(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") + "%"


# --- Template ----------------------------------------------------------------------------

def test_template_contains_the_key_numbers():
    review = concentrated_review()
    text = client_summary(review)
    for figure in (pct(review.largest_position_pct), pct(review.top3_pct), f"{review.effective_holdings:g}",
                   pct(review.volatility_pct), pct(review.var_pct), pct(review.es_pct),
                   f"${review.var_usd:,.0f}", f"${review.es_usd:,.0f}", f"${review.total_value:,.0f}",
                   pct(review.limits["max_var_95_1d_pct"]), pct(review.target_var_pct)):
        assert figure in text, figure
    assert "T0 is above the 20% we suggest" in text
    assert f"risk {review.risk_status} what we'd suggest for a moderate investor" in text
    assert "trimming T0 from 60% to" in text



def test_template_names_the_measure_that_is_over_the_limit():
    review = concentrated_review()
    assert review.volatility_status != "within"
    assert (f"which would lower its volatility to about {pct(review.target_volatility_pct)} and the daily "
            f"Value at Risk to about {pct(review.target_var_pct)}") in client_summary(review)

def test_template_is_short_plain_and_ends_with_the_disclaimer():
    text = client_summary(concentrated_review())
    assert 5 <= len(sentences(text)) <= 8
    assert text.endswith(NOT_ADVICE) and text.count("not investment advice") == 1
    # Jargon is explained once, and the technical scores stay out of the client's text.
    assert text.count("Value at Risk, the loss we'd expect to exceed on only 1 day in 20") == 1
    assert "where 1 means they always move in step" in text
    assert "HHI" not in text and "Herfindahl" not in text


def test_template_for_a_portfolio_within_its_limits():
    rets = returns(n_assets=5, daily_vol=0.004)
    review = review_portfolio(holdings({f"T{i}": 1 for i in range(5)}),
                              {**MODERATE, "risk_tolerance": "aggressive", "goal": "income"}, rets)
    text = client_summary(review)
    assert "you're an aggressive investor investing for income" in text
    assert "No single holding is above the 20%" in text and "risk within what we'd suggest" in text
    assert "No changes are needed for now" in text
    assert 5 <= len(sentences(text)) <= 8


def test_template_for_a_single_holding():
    review = review_portfolio(holdings({"T0": 5_000}), {**MODERATE, "horizon_years": 1}, returns(1),
                              concentration_limit=1.0)
    text = client_summary(review)
    assert "holds 1 investment," in text and "over the next year" in text
    assert "Everything is in T0" in text and "no diversification" in text


# --- Grounding guardrail -----------------------------------------------------------------

def test_numbers_in_reads_values_not_ticker_digits():
    assert numbers_in("T0 is 60.0% ($22,635) on 1 day in 20, or -0.5.") == {60.0, 22635.0, 1.0, 20.0, -0.5}
    assert ungrounded_numbers("VaR is 2.26%, about $50,000.", ["VaR 2.26"]) == [50000.0]
    assert ungrounded_numbers("Up 60%.", [], allowed={60.0}) == []


def test_review_numbers_include_every_computed_figure():
    review = concentrated_review()
    numbers = review_numbers(review)
    assert {review.var_pct, review.es_usd, review.hhi, review.target_weights_pct["CASH"]} <= numbers


# --- LLM rewrite -------------------------------------------------------------------------

def grounded_rewrite(review) -> str:
    """A rewrite that only quotes numbers from the template, as the skill asks."""
    return (f"Right now T0 makes up {pct(review.largest_position_pct)} of your money, which is a lot to have in "
            f"one place. On a bad day, the kind that comes about 1 day in 20, you could lose "
            f"{pct(review.var_pct)} or more, and that's {review.risk_status} the {pct(review.limits['max_var_95_1d_pct'])} "
            f"we'd suggest for you. Spreading things out and holding some cash would bring that down to about "
            f"{pct(review.target_var_pct)}.")


def test_no_model_means_the_template():
    review = concentrated_review()
    summary = summarize_for_client(review)
    assert summary.source == "template" and summary.text == client_summary(review) and summary.skill is None


def test_a_grounded_rewrite_is_used_and_keeps_the_disclaimer():
    review = concentrated_review()
    model = FakeModel([AIMessage(content=grounded_rewrite(review))])
    summary = summarize_for_client(review, model=model)
    assert summary.source == "llm" and summary.skill == "portfolio_summary@1.0.0"
    assert summary.text.startswith("Right now T0") and summary.text.endswith(NOT_ADVICE)
    # The model was asked with the versioned skill and given the template's facts, minus the disclaimer.
    prompt = model.prompts[0]
    assert get_skill("portfolio_summary", pins={}).prompt in prompt
    assert pct(review.var_pct) in prompt and NOT_ADVICE not in prompt


def test_a_made_up_number_falls_back_to_the_template():
    review = concentrated_review()
    invented = grounded_rewrite(review) + " Historically this mix returned 12.5% a year."
    summary = summarize_for_client(review, model=FakeModel([AIMessage(content=invented)]))
    assert summary.source == "template" and summary.text == client_summary(review)
    assert summary.ungrounded_numbers == [12.5] and summary.fallback_reason == "numbers not in the review"


def test_a_rounded_number_also_falls_back():
    review = concentrated_review()
    rounded = f"About {round(review.var_pct)}% could be lost on a bad day."   # 2.26% -> "2%" is not a computed figure
    assert summarize_for_client(review, model=FakeModel([AIMessage(content=rounded)])).source == "template"


@pytest.mark.parametrize("reply, reason", [("   ", "empty answer"), ("Too long. " * 300, "answer too long")])
def test_empty_or_rambling_answers_fall_back(reply, reason):
    summary = summarize_for_client(concentrated_review(), model=FakeModel([AIMessage(content=reply)]))
    assert summary.source == "template" and summary.fallback_reason == reason


def test_a_model_error_falls_back_to_the_template():
    class BrokenModel(FakeModel):
        def _generate(self, *args, **kwargs):
            raise TimeoutError("provider timed out")

    summary = summarize_for_client(concentrated_review(), model=BrokenModel([]))
    assert summary.source == "template" and "TimeoutError" in summary.fallback_reason


def test_the_models_own_disclaimer_is_replaced_by_the_standard_one():
    review = concentrated_review()
    reply = grounded_rewrite(review) + " Please remember this is not financial advice."
    summary = summarize_for_client(review, model=FakeModel([AIMessage(content=reply)]))
    assert summary.source == "llm"
    assert "not financial advice" not in summary.text and summary.text.count(NOT_ADVICE) == 1


def test_a_pinned_skill_version_is_recorded():
    review = concentrated_review()
    summary = summarize_for_client(review, model=FakeModel([AIMessage(content=grounded_rewrite(review))]),
                                   skill_versions={"portfolio_summary": "1.0.0"})
    assert summary.to_dict()["skill"] == "portfolio_summary@1.0.0"


# --- Ticker check ------------------------------------------------------------------------

def test_unknown_tickers_ignores_common_words_and_the_clients_own_tickers():
    text = "T0, BRK.B and BRK-B are yours. A US ETF tracking the S&P 500 is different, I think. Done. OK?"
    assert unknown_tickers(text, {"T0", "BRK.B", "BRK-B"}) == []
    assert unknown_tickers("Unlike TSLA, TSLA's rivals or NVDA-like names.", {"T0"}) == ["NVDA", "TSLA"]
    assert unknown_tickers("Moving 15% to CASH.", set()) == []
    assert unknown_tickers("Like the template's ZZZ.", set(), sources=["about ZZZ"]) == []


def test_a_rewrite_naming_a_ticker_the_client_doesnt_hold_falls_back():
    review = concentrated_review()
    reply = grounded_rewrite(review) + " You could also look at NVDA."
    summary = summarize_for_client(review, model=FakeModel([AIMessage(content=reply)]))
    assert summary.source == "template" and summary.text == client_summary(review)
    assert summary.fallback_reason == "tickers not in the client's holdings"
    assert summary.unknown_tickers == ["NVDA"] and summary.ungrounded_numbers == []


def test_a_rewrite_naming_only_the_clients_tickers_is_used():
    review = concentrated_review()
    reply = grounded_rewrite(review) + " T1, T2, T3 and T4 would each take a share of what's trimmed from T0."
    summary = summarize_for_client(review, model=FakeModel([AIMessage(content=reply)]))
    assert summary.source == "llm" and summary.unknown_tickers == []
