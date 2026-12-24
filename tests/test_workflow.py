"""The core workflow: data flow, the critic loop, memory, and parallel execution."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agents.graph import initial_state
from agents.tools import DISCLAIMER, FinancialReportFormatter, MemoryTool, strip_report_wrapper

CONFIG = {"configurable": {"thread_id": "test"}}


def test_agents_see_tool_results_and_writer_gets_real_data(make_graph):
    graph, models, _, _ = make_graph(["APPROVED"], ["Draft 1: Hold AAPL.\nRecommendation: HOLD"])
    result = graph.invoke(initial_state("aapl"), CONFIG)

    assert "RSI_14=61.2" in models["technical"].prompts[1]   # the agent read its tool's output
    writer_prompt = models["writer"].prompts[0]
    assert "strong iPhone sales news" in writer_prompt         # writer got real summaries,
    assert "RSI 61.2 shows moderate momentum" in writer_prompt
    assert "tool_calls" not in writer_prompt                   # not tool-call requests
    assert "Draft 1: Hold AAPL.\nRecommendation: HOLD" in result["final_report"]


def test_final_report_is_saved_to_memory(make_graph):
    graph, _, memory, _ = make_graph(["APPROVED"], ["Draft 1: Buy.\nRecommendation: BUY"])
    result = graph.invoke(initial_state("AAPL"), CONFIG)

    saved = json.loads(Path(memory.file_path).read_text())
    assert "Draft 1: Buy.\nRecommendation: BUY" in saved["AAPL"][0]
    assert result["status"] == "saved"


def test_critic_feedback_reaches_writer_with_previous_draft(make_graph):
    graph, models, _, _ = make_graph(["Mention the RSI value.", "APPROVED"],
                                     ["Draft 1: Hold.\nRecommendation: HOLD", "Draft 2: Hold, RSI is 61.\nRecommendation: HOLD"])
    result = graph.invoke(initial_state("AAPL"), CONFIG)

    revision_prompt = models["writer"].prompts[1]
    assert "Mention the RSI value." in revision_prompt
    assert "Draft 1: Hold.\nRecommendation: HOLD" in revision_prompt                 # revises instead of starting over
    assert "Draft 2" in result["final_report"]
    assert result["revision_number"] == 1


def test_revision_loop_stops_after_max_revisions(make_graph):
    graph, models, _, _ = make_graph(["Needs work."] * 4, [f"Draft {i}" for i in range(1, 5)])
    result = graph.invoke(initial_state("AAPL"), CONFIG)

    assert len(models["writer"].prompts) == 4                  # first draft + 3 revisions
    assert "Draft 4" in result["final_report"]
    assert any("revision limit" in line for line in result["log"])


def test_research_and_technical_run_in_parallel_before_writer(make_graph):
    graph, _, _, _ = make_graph(["APPROVED"], ["Draft 1: Hold.\nRecommendation: HOLD"])
    steps = [list(u)[0] for u in graph.stream(initial_state("AAPL"), CONFIG, stream_mode="updates")]

    assert steps[0] == "validate"
    assert set(steps[1:3]) == {"research", "technical"}
    assert steps[3:] == ["recall", "writer", "critic", "approval", "memory"]   # recall waits for both


def test_approved_must_be_the_verdict_not_just_a_word(make_graph):
    graph, _, _, _ = make_graph(["This is not approved yet: add dates.", "APPROVED"], ["Draft 1: Hold.\nRecommendation: HOLD", "Draft 2: Hold.\nRecommendation: HOLD"])
    result = graph.invoke(initial_state("AAPL"), CONFIG)
    assert "Draft 2" in result["final_report"]


def test_formatter_escapes_dollar_signs_once():
    report = FinancialReportFormatter().invoke({"data": "Price $100, already escaped \\$5"})
    assert "\\$100" in report and "\\\\$5" not in report
    assert "not financial advice" in report


def test_formatter_is_idempotent():
    # Formatting an already formatted report must not add a second title or disclaimer.
    once = FinancialReportFormatter().invoke({"data": "AAPL looks fine at $100.\nRecommendation: HOLD"})
    twice = FinancialReportFormatter().invoke({"data": once})
    assert twice == once
    assert once.count("# Financial Report") == 1
    assert once.count(DISCLAIMER) == 1
    assert "\\$100" in once and "\\\\$100" not in once


def test_formatter_removes_a_wrapper_the_model_copied_back():
    # The shape that showed up in a real 3-revision run: the model repeated the
    # title, the summary heading and the disclaimer section from its previous draft.
    copied = (
        "# Financial Report\n\n## Analysis Summary\n# Financial Report\n"
        "## Analysis of Apple Inc. (AAPL)\nRSI is 45.39. Recommendation: Hold.\n\n"
        f"## Disclaimer\n{DISCLAIMER}\n\n**Disclaimer:** {DISCLAIMER}\n"
    )
    report = FinancialReportFormatter().invoke({"data": copied})
    assert report.count("Financial Report") == 1
    assert report.count("Analysis Summary") == 1
    assert report.count(DISCLAIMER) == 1
    assert report.count("## Disclaimer") == 1
    assert "## Analysis of Apple Inc. (AAPL)" in report and "RSI is 45.39" in report


def test_strip_report_wrapper_keeps_the_analysis():
    body = "## Trend\nPrice rose to $120.\n\nRecommendation: Buy."
    assert strip_report_wrapper(FinancialReportFormatter().invoke({"data": body})) == body


def test_revisions_never_duplicate_the_title_or_disclaimer(make_graph):
    # Each scripted draft copies the title and disclaimer back, as GPT-4o did in a real
    # run that went through all 3 revisions.
    copied = [f"# Financial Report\n\n## Analysis Summary\nDraft {i}: Hold.\n\n## Disclaimer\n{DISCLAIMER}"
              for i in range(1, 5)]
    graph, models, _, _ = make_graph(["Needs work."] * 4, copied)

    result = graph.invoke(initial_state("AAPL"), CONFIG)
    report = result["final_report"]
    assert report.count("# Financial Report") == 1
    assert report.count(DISCLAIMER) == 1
    # The writer is shown its previous draft without the wrapper, so it has nothing to copy.
    for prompt in models["writer"].prompts[1:]:
        previous = prompt.split("## Your previous draft", 1)[1].split("## Editor feedback", 1)[0]
        assert "Financial Report" not in previous and DISCLAIMER not in previous


def test_concurrent_memory_saves_are_not_lost(tmp_path):
    memory = MemoryTool(file_path=str(tmp_path / "memory.json"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: memory.save("AAPL", f"report {i}"), range(50)))

    saved = json.loads(Path(memory.file_path).read_text())
    assert sorted(saved["AAPL"]) == sorted(f"report {i}" for i in range(50))


# --- Memory of past reports (RAG) ----------------------------------------------------

RAG_DRAFT = "Strong iPhone sales news and RSI 61.2 moderate momentum support AAPL.\nRecommendation: BUY"
PAST_HEADER = "## Past approved reports for this customer"


def rag_index():
    from agents.report_index import ReportIndex, hashed_embedding

    return ReportIndex(embed=hashed_embedding, max_distance=0.95)  # offline embedding, looser threshold


def test_recall_is_off_without_an_index_and_the_writer_prompt_is_unchanged(make_graph):
    graph, models, _, _ = make_graph(["APPROVED"], ["Draft 1: Hold.\nRecommendation: HOLD"])
    result = graph.invoke(initial_state("AAPL", "acme"), CONFIG)
    assert "recall: off" in result["log"] and result["related_reports"] is None
    assert PAST_HEADER not in models["writer"].prompts[0]
    assert "Stock: AAPL\n\n## Research data and news\n" in models["writer"].prompts[0]   # nothing inserted


def test_an_approved_report_is_indexed(make_graph):
    index = rag_index()
    graph, _, _, audit = make_graph(["APPROVED"], [RAG_DRAFT], report_index=index)
    result = graph.invoke(initial_state("AAPL", "acme", run_id="run-1"), CONFIG)

    assert result["status"] == "saved" and index.count() > 0
    hits = index.search("iPhone sales", "acme")
    assert hits and hits[0].run_id == "run-1" and hits[0].ticker == "AAPL"
    assert any(e["event"] == "report_indexed" and e["details"]["run_id"] == "run-1" for e in audit.entries())


def test_a_report_is_not_indexed_before_approval_or_when_rejected(make_graph):
    from server.service import AnalysisService

    index = rag_index()
    graph, _, _, _ = make_graph(["APPROVED"], [RAG_DRAFT], require_approval=True, report_index=index)
    service = AnalysisService(graph)
    run = service.start("AAPL", "acme")
    assert run["status"] == "awaiting_approval" and index.count() == 0      # paused: nothing indexed yet

    assert service.decide(run["run_id"], approved=False, reason="not convinced")["status"] == "rejected"
    assert index.count() == 0


def test_the_next_run_for_the_same_customer_gets_the_related_report(make_graph):
    from server.service import AnalysisService

    index = rag_index()
    first, _, _, _ = make_graph(["APPROVED"], [RAG_DRAFT], require_approval=True, report_index=index)
    service = AnalysisService(first)
    approved = service.decide(service.start("AAPL", "acme")["run_id"], approved=True)
    assert approved["status"] == "saved" and index.count() > 0

    second, models, _, audit = make_graph(["APPROVED"], ["Draft 2: Hold.\nRecommendation: HOLD"], report_index=index)
    result = second.invoke(initial_state("AAPL", "acme", run_id="run-2"), {"configurable": {"thread_id": "next"}})
    prompt = models["writer"].prompts[0]
    assert PAST_HEADER in prompt and "AAPL, approved" in prompt and "Strong iPhone sales news" in prompt
    assert result["related_reports"].startswith(PAST_HEADER) and "recall: 1 related report(s)" in result["log"]
    recalled = [e for e in audit.entries() if e["event"] == "related_reports_recalled"]
    assert recalled and recalled[-1]["details"]["run_ids"] == [approved["run_id"]]


def test_another_customer_does_not_get_the_report(make_graph):
    index = rag_index()
    index.add_report("acme-run", "AAPL", "acme", RAG_DRAFT)

    graph, models, _, _ = make_graph(["APPROVED"], ["Draft: Hold.\nRecommendation: HOLD"], report_index=index)
    result = graph.invoke(initial_state("AAPL", "globex", run_id="g-1"), CONFIG)
    assert PAST_HEADER not in models["writer"].prompts[0] and "Strong iPhone sales news" not in models["writer"].prompts[0]
    assert "recall: 0 related report(s)" in result["log"]
    assert {h.customer_id for h in index.search("iPhone sales", "globex", max_distance=2.0)} == {"globex"}


def test_an_index_error_does_not_break_the_workflow(make_graph):
    class BrokenIndex:
        def search(self, *args, **kwargs):
            raise ConnectionError("vector store is down")

        def add_report(self, *args, **kwargs):
            raise ConnectionError("vector store is down")

    graph, models, memory, audit = make_graph(["APPROVED"], [RAG_DRAFT], report_index=BrokenIndex())
    result = graph.invoke(initial_state("AAPL", "acme", run_id="run-x"), CONFIG)

    assert result["status"] == "saved"                                          # the report is still saved
    assert "Strong iPhone sales news" in json.loads(Path(memory.file_path).read_text())["AAPL"][0]
    assert "recall: index unavailable (ConnectionError)" in result["log"]
    assert "memory: not indexed (ConnectionError)" in result["log"]
    assert PAST_HEADER not in models["writer"].prompts[0]
    assert any(e["event"] == "report_index_failed" for e in audit.entries())


def test_the_api_shows_which_related_reports_the_writer_saw(make_graph):
    from fastapi.testclient import TestClient

    from server.api import create_app
    from server.service import AnalysisService

    index = rag_index()
    index.add_report("old-run", "AAPL", "default", RAG_DRAFT)
    graph, _, _, audit = make_graph(["APPROVED"], ["Draft: Buy.\nRecommendation: BUY"], require_approval=True, report_index=index)
    run = TestClient(create_app(AnalysisService(graph), audit)).post("/reports", json={"ticker": "AAPL"}).json()
    assert run["status"] == "awaiting_approval" and run["related_reports"].startswith(PAST_HEADER)
