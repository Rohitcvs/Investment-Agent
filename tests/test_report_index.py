"""The report index (RAG memory): chunking, search, customer isolation and relevance.

Offline: hashed_embedding and in-memory indexes only, so no network or API key is needed.
"""
import pytest

from agents import report_index
from agents.report_index import (
    ReportHit,
    ReportIndex,
    chunk_report,
    hashed_embedding,
    related_reports_as_prompt,
)
from agents.tools import DISCLAIMER, FinancialReportFormatter

# hashed_embedding is a bag of words, so related texts are farther apart than with a real
# embedding model; tests use a looser relevance threshold than the 0.75 default.
LOOSE = 0.95

APPLE = FinancialReportFormatter().invoke({"data": (
    "## Apple iPhone demand\nApple iPhone sales grew strongly and services revenue hit a record. "
    "RSI near 61 shows moderate momentum.\n\nRecommendation: Buy Apple on iPhone strength.")})
EXXON = FinancialReportFormatter().invoke({"data": (
    "## Exxon oil prices\nExxon earnings fell with crude oil prices and refining margins. "
    "Recommendation: Hold Exxon until oil prices recover.")})


def make_index(**options) -> ReportIndex:
    return ReportIndex(embed=hashed_embedding, max_distance=options.pop("max_distance", LOOSE), **options)


# --- Chunking ------------------------------------------------------------------------------

def test_chunking_drops_the_wrapper_and_respects_the_size():
    long_report = FinancialReportFormatter().invoke({"data": "\n\n".join(
        f"## Section {i}\n" + " ".join(f"Sentence {i}.{j} about the stock." for j in range(40)) for i in range(4))})
    chunks = chunk_report(long_report, max_chars=500)
    assert len(chunks) > 4
    assert all(len(c) <= 500 + len("## Section 0\n\n") for c in chunks)
    joined = " ".join(chunks)
    assert "Financial Report" not in joined and DISCLAIMER not in joined
    assert "Sentence 3.39 about the stock." in joined                    # nothing lost at the end
    assert chunks[0].startswith("## Section 0\nSentence 0.0")              # a heading stays with its text


def test_a_heading_on_its_own_paragraph_joins_the_text_below_it():
    chunks = chunk_report("## Outlook\n\n" + "Demand is strong. " * 60, max_chars=300)
    assert chunks[0].startswith("## Outlook\n\nDemand is strong.")
    assert not any(c.strip() == "## Outlook" for c in chunks)


def test_short_reports_are_one_chunk_and_empty_reports_none():
    assert chunk_report(APPLE) == [chunk_report(APPLE)[0]] and "iPhone" in chunk_report(APPLE)[0]
    assert "\\$" not in chunk_report(FinancialReportFormatter().invoke({"data": "Price $100. Hold."}))[0]
    assert chunk_report("") == [] and chunk_report(FinancialReportFormatter().invoke({"data": ""})) == []


def test_a_very_long_sentence_is_split():
    chunks = chunk_report("x" * 2_500, max_chars=1_000)
    assert [len(c) for c in chunks] == [1_000, 1_000, 500]


# --- Embeddings ----------------------------------------------------------------------------

def test_hashed_embedding_is_deterministic_and_unit_length():
    a, b, c = hashed_embedding(["Apple iPhone sales", "Apple iPhone sales", "crude oil prices"])
    assert a == b and a != c
    assert sum(v * v for v in a) == pytest.approx(1.0)


# --- Add and search ------------------------------------------------------------------------

def test_add_and_search_finds_the_related_report():
    index = make_index()
    index.add_report("run1", "aapl", "acme", APPLE, saved_at="2026-11-02T10:00:00+00:00")
    index.add_report("run2", "XOM", "acme", EXXON, saved_at="2026-11-03T10:00:00+00:00")

    hits = index.search("Apple iPhone sales and services revenue", "acme")
    assert hits and hits[0].run_id == "run1" and hits[0].ticker == "AAPL"
    assert hits[0].saved_at == "2026-11-02T10:00:00+00:00" and 0 <= hits[0].distance <= LOOSE
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)


def test_customers_never_see_each_others_reports():
    index = make_index()
    index.add_report("a1", "AAPL", "acme", APPLE)
    assert index.search("Apple iPhone sales", "globex", max_distance=2.0) == []    # even with no threshold
    index.add_report("g1", "AAPL", "globex", APPLE)
    assert {h.customer_id for h in index.search("Apple iPhone sales", "globex", max_distance=2.0)} == {"globex"}
    assert {h.run_id for h in index.search("Apple iPhone sales", "acme", max_distance=2.0)} == {"a1"}


def test_only_hits_within_the_relevance_threshold_are_returned():
    index = make_index()
    index.add_report("run1", "AAPL", "acme", APPLE)
    query = "Apple iPhone sales"
    distance = index.search(query, "acme", max_distance=2.0)[0].distance
    assert index.search(query, "acme", max_distance=distance - 0.01) == []
    assert index.search(query, "acme", max_distance=distance + 0.01)[0].run_id == "run1"
    assert index.search("quarterly dividend for utility bonds", "acme") == []       # unrelated: no hit
    assert make_index(max_distance=0.0).search(query, "acme") == []                 # constructor default applies


def test_default_threshold_is_0_75():
    assert ReportIndex(embed=hashed_embedding).max_distance == 0.75


def test_search_returns_at_most_k_reports_one_hit_each():
    index = make_index()
    for i in range(5):
        index.add_report(f"run{i}", "AAPL", "acme", APPLE.replace("record", f"record {i}"))
    hits = index.search("Apple iPhone sales", "acme", k=3)
    assert len(hits) == 3 and len({h.run_id for h in hits}) == 3
    assert len(index.search("Apple iPhone sales", "acme")) == 3                     # RAG_TOP_K default


def test_upserting_the_same_run_does_not_duplicate():
    index = make_index()
    n = index.add_report("run1", "AAPL", "acme", APPLE)
    index.add_report("run1", "AAPL", "acme", APPLE)
    assert index.count() == n
    long_version = FinancialReportFormatter().invoke({"data": "\n\n".join([APPLE] * 8)})
    assert index.add_report("run1", "AAPL", "acme", long_version) > n
    index.add_report("run1", "AAPL", "acme", APPLE)                               # shorter again: no stale chunks
    assert index.count() == n


def test_count_and_empty_index():
    index = make_index()
    assert index.count() == 0 and index.search("anything", "acme") == []
    assert index.add_report("empty", "AAPL", "acme", "") == 0 and index.count() == 0
    index.add_report("run1", "AAPL", "acme", APPLE)
    index.add_report("run2", "XOM", "acme", EXXON)
    assert index.count() == len(chunk_report(APPLE)) + len(chunk_report(EXXON))
    assert index.search("   ", "acme") == []


def test_two_in_memory_indexes_do_not_share_data():
    first, second = make_index(), make_index()
    first.add_report("run1", "AAPL", "acme", APPLE)
    assert first.count() > 0 and second.count() == 0
    assert second.search("Apple iPhone sales", "acme", max_distance=2.0) == []


def test_a_persistent_index_survives_reopening(tmp_path):
    ReportIndex(path=str(tmp_path / "idx"), embed=hashed_embedding).add_report("run1", "AAPL", "acme", APPLE)
    reopened = ReportIndex(path=str(tmp_path / "idx"), embed=hashed_embedding, max_distance=LOOSE)
    assert reopened.count() > 0 and reopened.search("Apple iPhone sales", "acme")[0].run_id == "run1"


# --- Settings ------------------------------------------------------------------------------

def test_from_settings_returns_none_when_rag_is_disabled(monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(report_index, "settings", replace(report_index.settings, rag_enabled=False))
    assert ReportIndex.from_settings() is None


def test_from_settings_uses_the_configured_folder_and_top_k(monkeypatch, tmp_path):
    from dataclasses import replace

    configured = replace(report_index.settings, rag_enabled=True, vector_dir=str(tmp_path / "vectors"), rag_top_k=2)
    monkeypatch.setattr(report_index, "settings", configured)
    index = ReportIndex.from_settings()
    assert index is not None and index.top_k == 2 and index.embed is report_index.openai_embedding
    assert (tmp_path / "vectors").exists()


# --- Prompt formatting ---------------------------------------------------------------------

def test_related_reports_as_prompt():
    assert related_reports_as_prompt([]) == ""
    hits = [ReportHit("run1", "AAPL", "acme", "2026-11-02T10:00:00+00:00", "Apple iPhone sales grew. " * 40, 0.2),
            ReportHit("run2", "XOM", "acme", "2026-10-01T09:00:00+00:00", "Exxon held up\n\nwell.", 0.4)]
    prompt = related_reports_as_prompt(hits)
    assert prompt.startswith("## Past approved reports for this customer")
    assert "- AAPL, approved 2026-11-02: Apple iPhone sales grew." in prompt
    assert "- XOM, approved 2026-10-01: Exxon held up well." in prompt
    aapl_line = next(line for line in prompt.splitlines() if line.startswith("- AAPL"))
    assert aapl_line.endswith("...") and len(aapl_line) < 460                       # excerpt, not the whole report


def test_from_settings_returns_none_if_the_index_cannot_be_opened(monkeypatch, tmp_path):
    from dataclasses import replace

    blocker = tmp_path / "not-a-folder"
    blocker.write_text("a file where Chroma expects a folder")
    monkeypatch.setattr(report_index, "settings", replace(report_index.settings, rag_enabled=True,
                                                          vector_dir=str(blocker)))
    assert ReportIndex.from_settings() is None       # logged; the app starts without memory
