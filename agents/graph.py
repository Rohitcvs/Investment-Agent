"""
Multi-agent investment analysis workflow, built with LangGraph.

    START ─► validate ─┬─► research ──┐
              │        └─► technical ─┴─► recall ─► writer ─► critic ─(approved / cap)─► approval ─(yes)─► memory ─┐
              │                                        ▲          │                          │                       │
           (invalid)                                   └──────────┘                        (no)                      │
              ▼                            (revise)                               ▼                       │
             END                                                                 END                      │
                                                                                                          │
    (trading on for this customer; otherwise memory ─► END) ◄───────────────────────────────────────────────────────────────────────────┘
        plan_order ─(order, checks pass)─► order_approval ─(yes)─► place_order ─► END
             │ (no order / blocked)              │ (no)
             ▼                                   ▼
            END                                 END

Layers covered:
- Guardrails: input validation, a step limit on each sub-agent, the critic with
  a revision cap, a code-based output check, and human approval before anything is saved.
- Observability: every node is timed and logged with the run's trace ID, and its
  token usage is recorded for cost estimates.
- Audit: every decision (input rejected, critic verdict, approval, save) is logged.
- Production: price data is retried and cached (see tools.py).
- Optimization: the critic can use a cheaper model than the writer.
- Skills: every prompt comes from a versioned skill (skills.py), and each run
  records which versions it used.
- Customer context: loaded once in `validate`, then read by the writer and critic.
- Memory of past reports (RAG, report_index.py): `recall` finds this customer's related
  approved reports and gives them to the writer as background. Reports are indexed in
  `memory`, which only runs after approval. If the index is off or fails, the run goes on
  without it.
- Trading (trading.py): plain code, not an LLM, turns an approved report into an order,
  checks it against the customer's limits, waits for the customer's approval, and
  checks again right before placing it. Paper mode by default; off unless turned on.
"""
import operator
import uuid
from typing import Annotated, Optional, TypedDict

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.context import CustomerContextStore, context_as_prompt
from agents.guardrails import check_report, extract_recommendation, validate_ticker
from agents.report_index import ReportIndex, related_reports_as_prompt
from agents.skills import get_skill
from agents.tools import (
    EconomicResearcherTool,
    FinancialReportFormatter,
    MemoryTool,
    RiskMetricsTool,
    StockDataTool,
    TechnicalIndicatorTool,
    strip_report_wrapper,
)
from core.audit import AuditLog
from core.observability import log_event, traced_node
from core.settings import settings
from trading.orders import Broker, BrokerError, TradingConfig, TradingStore, make_broker, plan_order, pre_trade_checks


class AgentState(TypedDict):
    ticker: str
    customer_id: str
    run_id: Optional[str]             # links orders back to the run that proposed them
    customer_context: Optional[dict]  # loaded once at the start; every later node reads it
    skills: Optional[dict]            # skill versions used, e.g. {"writer": "1.1.0"}
    status: str                       # running, rejected_input, approved, rejected, saved
    error: Optional[str]
    research_data: Optional[str]
    technical_analysis: Optional[str]
    related_reports: Optional[str]    # this customer's related approved reports, formatted for the writer
    draft_report: Optional[str]
    criticism: Optional[str]
    final_report: Optional[str]
    revision_number: int
    approval: Optional[dict]          # {"approved": bool, "by": ..., "reason": ...}
    warnings: list[str]               # output-check problems still open when the revision cap was hit
    order: Optional[dict]             # the proposed or placed order, and why (see trading.py)
    log: Annotated[list[str], operator.add]      # short human-readable trace
    usage: Annotated[list[dict], operator.add]   # per-node timing and token usage


def text_of(message: BaseMessage) -> str:
    """Message text, across LangChain versions (.text is a property in newer ones, a method in older)."""
    text = message.text
    return text if isinstance(text, str) else text()


def model_name(model: BaseChatModel) -> str | None:
    return getattr(model, "model_name", None) or getattr(model, "model", None)


def build_graph(
    model: BaseChatModel,
    *,
    research_model: BaseChatModel | None = None,
    technical_model: BaseChatModel | None = None,
    writer_model: BaseChatModel | None = None,
    critic_model: BaseChatModel | None = None,
    research_tools: list | None = None,
    technical_tools: list | None = None,
    memory: MemoryTool | None = None,
    audit: AuditLog | None = None,
    require_approval: bool | None = None,
    max_revisions: int | None = None,
    checkpointer=None,
    context_store: CustomerContextStore | None = None,
    skill_versions: dict | None = None,
    trading_config: TradingConfig | None = None,
    trading_store: TradingStore | None = None,
    broker_for=None,
    report_index: ReportIndex | None = None,
):
    """Build the workflow. Every dependency can be swapped, which is how the tests run without real APIs."""
    memory = memory or MemoryTool(file_path=settings.memory_file)
    audit = audit or AuditLog(settings.audit_file)
    context_store = context_store or CustomerContextStore()
    require_approval = settings.require_approval if require_approval is None else require_approval
    max_revisions = settings.max_revisions if max_revisions is None else max_revisions
    formatter = FinancialReportFormatter()
    trading_config = trading_config or TradingConfig.from_settings()
    trading_store = trading_store or TradingStore()
    _brokers: dict[str, Broker] = {}

    def get_broker(customer_id: str) -> Broker:
        """The broker for this customer. Built only when an order is planned, so analysis never needs keys."""
        if broker_for is not None:
            return broker_for(customer_id)
        if "shared" not in _brokers:
            # One shared account for the demo; production would use each customer's own linked account.
            _brokers["shared"] = make_broker(trading_config)
        return _brokers["shared"]

    # Prompts come from the versioned skill registry, not hard-coded strings.
    skills = {name: get_skill(name, pins=skill_versions)
              for name in ("research", "technical", "writer", "critic")}
    skill_record = {name: skill.version for name, skill in skills.items()}

    research_llm = research_model or model
    technical_llm = technical_model or model
    writer_llm = writer_model or model
    critic_llm = critic_model or model
    agent_config = {"recursion_limit": settings.agent_step_limit}  # guardrail: caps each sub-agent's loop

    research_agent = create_agent(
        research_llm,
        research_tools if research_tools is not None else [StockDataTool(), EconomicResearcherTool(),
                                                             memory.read_only_view()],  # can read, never save
        system_prompt=skills["research"].prompt,
    )
    technical_agent = create_agent(
        technical_llm,
        technical_tools if technical_tools is not None else [TechnicalIndicatorTool(), RiskMetricsTool()],
        system_prompt=skills["technical"].prompt,
    )

    def run_sub_agent(agent, request: str, label: str) -> dict:
        """Run a ReAct sub-agent and return its summary, tools used, and messages (for usage)."""
        try:
            result = agent.invoke({"messages": [HumanMessage(request)]}, config=agent_config)
        except GraphRecursionError:
            log_event("step_limit_reached", agent=label, limit=settings.agent_step_limit)
            return {"summary": f"{label} stopped after {settings.agent_step_limit} steps without finishing.",
                    "tools": [], "messages": []}
        messages = result["messages"]
        return {"summary": text_of(messages[-1]),
                "tools": [m.name for m in messages if m.type == "tool"],
                "messages": messages}

    # --- Nodes -------------------------------------------------------------

    @traced_node("validate")
    def validate_node(state: AgentState) -> dict:
        customer_id = state.get("customer_id", "default")
        audit.record("run_started", ticker=state["ticker"], customer_id=customer_id,
                     require_approval=require_approval, skills=skill_record)
        ok, result = validate_ticker(state["ticker"])
        if not ok:
            audit.record("input_rejected", ticker=state["ticker"], reason=result)
            return {"status": "rejected_input", "error": result, "skills": skill_record,
                    "log": [f"validate: rejected ({result})"]}
        # Load the customer's context once, so every later agent works from the same facts.
        return {"ticker": result, "status": "running", "skills": skill_record,
                "customer_context": context_store.get(customer_id),
                "log": ["validate: ok"]}

    @traced_node("research", model_name(research_llm))
    def research_node(state: AgentState) -> dict:
        out = run_sub_agent(research_agent, f"Research the stock {state['ticker']}.", "Research agent")
        return {"research_data": out["summary"], "log": [f"research: used {out['tools']}"],
                "_messages": out["messages"]}

    @traced_node("technical", model_name(technical_llm))
    def technical_node(state: AgentState) -> dict:
        out = run_sub_agent(technical_agent, f"Analyze the stock {state['ticker']}.", "Technical agent")
        return {"technical_analysis": out["summary"], "log": [f"technical: used {out['tools']}"],
                "_messages": out["messages"]}

    @traced_node("recall")
    def recall_node(state: AgentState) -> dict:
        """Find this customer's related approved reports. Never fails the run."""
        if report_index is None:
            return {"related_reports": None, "log": ["recall: off"]}
        customer_id = state.get("customer_id", "default")
        query = f"{state['ticker']}\n{state.get('research_data') or ''}\n{state.get('technical_analysis') or ''}"
        try:
            hits = report_index.search(query[:4000], customer_id=customer_id)
        except Exception as exc:  # noqa: BLE001  (memory is optional: carry on without it)
            log_event("recall_failed", ticker=state["ticker"], error=repr(exc))
            return {"related_reports": None, "log": [f"recall: index unavailable ({type(exc).__name__})"]}
        if hits:
            audit.record("related_reports_recalled", ticker=state["ticker"], customer_id=customer_id,
                         run_ids=[h.run_id for h in hits])
        return {"related_reports": related_reports_as_prompt(hits) or None,
                "log": [f"recall: {len(hits)} related report(s)"]}

    @traced_node("writer", model_name(writer_llm))
    def writer_node(state: AgentState) -> dict:
        prompt = (
            f"Stock: {state['ticker']}\n\n"
            f"{context_as_prompt(state.get('customer_context'))}"
            f"{state.get('related_reports') or ''}"
            f"## Research data and news\n{state['research_data']}\n\n"
            f"## Technical analysis\n{state['technical_analysis']}\n"
        )
        if state.get("criticism"):
            # Revise the previous draft instead of starting over.
            prompt += (
                f"\n## Your previous draft\n{strip_report_wrapper(state['draft_report'])}\n\n"
                f"## Editor feedback (revision {state['revision_number']} of {max_revisions})\n"
                f"{state['criticism']}\n\nRevise the draft to address every point."
            )
        response = writer_llm.invoke([SystemMessage(skills["writer"].prompt), HumanMessage(prompt)])
        report = formatter.invoke({"data": text_of(response)})
        return {"draft_report": report, "log": [f"writer: draft {state['revision_number'] + 1}"],
                "_messages": [response]}

    @traced_node("critic", model_name(critic_llm))
    def critic_node(state: AgentState) -> dict:
        prompt = (
            f"{context_as_prompt(state.get('customer_context'))}"
            f"## Research data\n{state['research_data']}\n\n"
            f"## Technical analysis\n{state['technical_analysis']}\n\n"
            f"## Draft report\n{state['draft_report']}"
        )
        response = critic_llm.invoke([SystemMessage(skills["critic"].prompt), HumanMessage(prompt)])
        verdict = text_of(response).strip()
        critic_approved = verdict.upper().startswith("APPROVED")
        # Output guardrail: code checks the draft too, so an LLM's "APPROVED" can't skip it.
        issues = check_report(state["draft_report"])
        if issues:
            audit.record("output_check_failed", ticker=state["ticker"], issues=issues,
                         revisions=state["revision_number"])

        if critic_approved and not issues:
            audit.record("critic_decision", ticker=state["ticker"], decision="approved",
                         revisions=state["revision_number"])
            return {"final_report": state["draft_report"], "criticism": None, "warnings": [],
                    "log": ["critic: approved"], "_messages": [response]}
        if state["revision_number"] >= max_revisions:
            audit.record("critic_decision", ticker=state["ticker"], decision="revision_limit_reached",
                         revisions=state["revision_number"], open_issues=issues)
            # Hand the latest draft to the reviewer, with any open problems shown as warnings.
            return {"final_report": state["draft_report"], "criticism": None, "warnings": issues,
                    "log": [f"critic: revision limit ({max_revisions}) reached, using latest draft"],
                    "_messages": [response]}
        feedback = "\n".join(([] if critic_approved else [verdict]) + [f"Required fix: {i}" for i in issues])
        audit.record("critic_decision", ticker=state["ticker"], decision="revise",
                     revisions=state["revision_number"], feedback=feedback[:500])
        return {"criticism": feedback, "revision_number": state["revision_number"] + 1,
                "log": ["critic: revision requested"], "_messages": [response]}

    @traced_node("approval")
    def approval_node(state: AgentState) -> dict:
        if not require_approval:
            decision = {"approved": True, "by": "auto", "reason": "approval not required in this environment"}
        else:
            # Human-in-the-loop: pause here until someone resumes the graph with a decision.
            # Nothing before this line has side effects, because the node re-runs when resumed.
            answer = interrupt({
                "ticker": state["ticker"],
                "report": state["final_report"],
                "warnings": state.get("warnings", []),
                "question": "Approve this report before it's saved and published?",
            })
            decision = {"approved": bool(answer.get("approved")),
                        "by": answer.get("by", "reviewer"),
                        "reason": answer.get("reason")}
        audit.record("approval_decision", ticker=state["ticker"], **decision)
        status = "approved" if decision["approved"] else "rejected"
        return {"approval": decision, "status": status, "log": [f"approval: {status} by {decision['by']}"]}

    @traced_node("memory")
    def memory_node(state: AgentState) -> dict:
        # Saving must always happen once approved, so it's plain code, not an LLM's choice.
        result = memory.save(state["ticker"], state["final_report"])
        audit.record("report_saved", ticker=state["ticker"])
        log = [f"memory: {result}"]
        if report_index is not None:
            # Only approved reports are remembered: this node runs only after approval.
            customer_id = state.get("customer_id", "default")
            run_id = state.get("run_id") or uuid.uuid4().hex[:10]
            try:
                chunks = report_index.add_report(run_id, state["ticker"], customer_id, state["final_report"])
                audit.record("report_indexed", ticker=state["ticker"], customer_id=customer_id, run_id=run_id,
                             chunks=chunks)
                log.append(f"memory: indexed {chunks} chunk(s)")
            except Exception as exc:  # noqa: BLE001  (the report is saved; only the index update failed)
                log_event("report_index_failed", ticker=state["ticker"], error=repr(exc))
                audit.record("report_index_failed", ticker=state["ticker"], customer_id=customer_id, run_id=run_id,
                             error=repr(exc)[:300])
                log.append(f"memory: not indexed ({type(exc).__name__})")
        return {"status": "saved", "log": log}

    @traced_node("plan_order")
    def plan_order_node(state: AgentState) -> dict:
        customer_id = state.get("customer_id", "default")
        run_id = state.get("run_id") or ""
        profile = trading_store.get_profile(customer_id)
        recommendation = extract_recommendation(state.get("final_report"))
        if recommendation is None:
            # Never guess an order side: without one clear "Recommendation: ..." line there is no order.
            reason = "No order: the report has no single 'Recommendation: BUY/HOLD/SELL' line."
            log_event("order_refused", ticker=state["ticker"], customer_id=customer_id, reason=reason)
            audit.record("order_skipped", ticker=state["ticker"], customer_id=customer_id, reason=reason)
            return {"order": {"status": "no_order", "reason": reason}, "log": [f"plan_order: {reason}"]}
        try:
            broker = get_broker(customer_id)
            price = broker.latest_price(state["ticker"])
            account, positions = broker.get_account(), broker.get_positions()
            market_open = broker.is_market_open()
        except (BrokerError, ValueError) as exc:
            audit.record("order_failed", ticker=state["ticker"], customer_id=customer_id, stage="plan",
                         error=str(exc))
            return {"order": {"status": "failed", "reason": str(exc)}, "status": "order_failed",
                    "log": [f"plan_order: broker error ({exc})"]}
        proposal, reason = plan_order(customer_id, state["ticker"], recommendation, price, account,
                                      positions, profile, trading_config, broker.mode)
        if proposal is None:
            audit.record("order_skipped", ticker=state["ticker"], customer_id=customer_id, reason=reason)
            return {"order": {"status": "no_order", "reason": reason}, "log": [f"plan_order: {reason}"]}
        issues = pre_trade_checks(proposal, account, positions, profile, trading_config,
                                  trading_store.placed_today_usd(customer_id), market_open)
        if issues:
            trading_store.record_order(run_id, proposal, status="blocked", error="; ".join(issues))
            audit.record("order_blocked", ticker=state["ticker"], customer_id=customer_id,
                         order=proposal.to_dict(), issues=issues)
            return {"order": {**proposal.to_dict(), "status": "blocked", "issues": issues},
                    "status": "order_blocked", "log": [f"plan_order: blocked ({len(issues)} checks failed)"]}
        trading_store.record_order(run_id, proposal, status="proposed")
        audit.record("order_proposed", ticker=state["ticker"], customer_id=customer_id, order=proposal.to_dict())
        return {"order": {**proposal.to_dict(), "status": "proposed"},
                "log": [f"plan_order: proposed {proposal.side} {proposal.qty} @ {proposal.limit_price} ({proposal.mode})"]}

    @traced_node("order_approval")
    def order_approval_node(state: AgentState) -> dict:
        order = state["order"]
        if not trading_config.approval_required:      # paper only: live mode always asks
            decision = {"approved": True, "by": "auto", "reason": "order approval not required (paper mode)"}
        else:
            # Pause until the customer approves this exact order. No side effects before this line.
            answer = interrupt({
                "kind": "order",
                "ticker": state["ticker"],
                "order": order,
                "question": (f"Place this {order['mode'].upper()} order: {order['side']} {order['qty']} "
                             f"{state['ticker']} at a limit of ${order['limit_price']:,.2f} "
                             f"(about ${order['estimated_value']:,.2f})?"),
            })
            decision = {"approved": bool(answer.get("approved")), "by": answer.get("by", "customer"),
                        "reason": answer.get("reason")}
        audit.record("order_decision", ticker=state["ticker"], client_order_id=order["client_order_id"],
                     mode=order["mode"], **decision)
        if decision["approved"]:
            return {"order": {**order, "approval": decision}, "log": [f"order_approval: approved by {decision['by']}"]}
        trading_store.update_order(order["client_order_id"], status="rejected_by_customer")
        return {"order": {**order, "status": "rejected_by_customer", "approval": decision},
                "status": "order_rejected", "log": ["order_approval: rejected"]}

    @traced_node("place_order")
    def place_order_node(state: AgentState) -> dict:
        order = state["order"]
        customer_id = state.get("customer_id", "default")
        profile = trading_store.get_profile(customer_id)
        coid = order["client_order_id"]
        if (trading_store.get_order(coid) or {}).get("status") == "canceled":
            # The customer cancelled it (POST /orders/{id}/cancel) while it waited for approval.
            audit.record("order_skipped", ticker=state["ticker"], customer_id=customer_id,
                         client_order_id=coid, reason="cancelled before placing")
            return {"order": {**order, "status": "canceled"}, "status": "order_rejected",
                    "log": ["place_order: cancelled before placing"]}
        try:
            broker = get_broker(customer_id)
            # Check again with fresh data: time has passed since planning (approval can take hours).
            price = broker.latest_price(state["ticker"])
            account, positions = broker.get_account(), broker.get_positions()
            proposal = _proposal_from(order, price)
            issues = pre_trade_checks(proposal, account, positions, profile, trading_config,
                                      trading_store.placed_today_usd(customer_id), broker.is_market_open())
            if issues:
                trading_store.update_order(coid, status="blocked", error="; ".join(issues))
                audit.record("order_blocked", ticker=state["ticker"], customer_id=customer_id,
                             client_order_id=coid, issues=issues, stage="before_placing")
                return {"order": {**order, "status": "blocked", "issues": issues}, "status": "order_blocked",
                        "log": ["place_order: blocked by checks before placing"]}
            placed = broker.place_limit_order(state["ticker"], order["qty"], order["side"],
                                              order["limit_price"], coid)
        except BrokerError as exc:
            trading_store.update_order(coid, status="failed", error=str(exc))
            audit.record("order_failed", ticker=state["ticker"], customer_id=customer_id,
                         client_order_id=coid, error=str(exc))
            return {"order": {**order, "status": "failed", "error": str(exc)}, "status": "order_failed",
                    "log": [f"place_order: failed ({exc})"]}
        broker_status = str(placed.get("status", "accepted"))
        trading_store.update_order(coid, status=broker_status, broker_order_id=placed.get("id"),
                                   filled_qty=placed.get("filled_qty"), filled_avg_price=placed.get("filled_avg_price"))
        audit.record("order_placed", ticker=state["ticker"], customer_id=customer_id, client_order_id=coid,
                     broker_order_id=placed.get("id"), mode=order["mode"], broker_status=broker_status)
        return {"order": {**order, "status": broker_status, "broker_order_id": placed.get("id")},
                "status": "order_placed", "log": [f"place_order: {broker_status} ({order['mode']})"]}

    # --- Routing -----------------------------------------------------------

    def route_after_validate(state: AgentState):
        if state["status"] == "rejected_input":
            return END
        return ["research", "technical"]  # fan out: both run in parallel

    def route_after_critic(state: AgentState) -> str:
        return "approval" if state.get("final_report") else "writer"

    def route_after_approval(state: AgentState) -> str:
        return "memory" if state["approval"]["approved"] else END

    def route_after_memory(state: AgentState) -> str:
        if not trading_config.enabled:
            return END
        return "plan_order" if trading_store.get_profile(state.get("customer_id", "default")).enabled else END

    def route_after_plan(state: AgentState) -> str:
        return "order_approval" if (state.get("order") or {}).get("status") == "proposed" else END

    def route_after_order_approval(state: AgentState) -> str:
        return "place_order" if state["order"].get("status") == "proposed" else END

    # --- Graph -------------------------------------------------------------

    workflow = StateGraph(AgentState)
    workflow.add_node("validate", validate_node)
    workflow.add_node("research", research_node)
    workflow.add_node("technical", technical_node)
    workflow.add_node("recall", recall_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("approval", approval_node)
    workflow.add_node("memory", memory_node)
    workflow.add_node("plan_order", plan_order_node)
    workflow.add_node("order_approval", order_approval_node)
    workflow.add_node("place_order", place_order_node)

    workflow.add_edge(START, "validate")
    workflow.add_conditional_edges("validate", route_after_validate, ["research", "technical", END])
    workflow.add_edge(["research", "technical"], "recall")  # recall waits for BOTH branches
    workflow.add_edge("recall", "writer")                   # revisions loop back to the writer, not recall
    workflow.add_edge("writer", "critic")
    workflow.add_conditional_edges("critic", route_after_critic, ["writer", "approval"])
    workflow.add_conditional_edges("approval", route_after_approval, ["memory", END])
    workflow.add_conditional_edges("memory", route_after_memory, ["plan_order", END])
    workflow.add_conditional_edges("plan_order", route_after_plan, ["order_approval", END])
    workflow.add_conditional_edges("order_approval", route_after_order_approval, ["place_order", END])
    workflow.add_edge("place_order", END)

    # A checkpointer saves the graph's state after every step. It's what lets a run pause for
    # approval and resume later, and lets us look up any run's status by its ID.
    # MemorySaver keeps it in memory (fine for tests); the API and UI pass a SQLite-backed
    # checkpointer (store.sqlite_checkpointer) so paused runs survive a restart.
    if checkpointer is None:
        checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


def _proposal_from(order: dict, latest_price: float):
    """Rebuild a proposal from state, with the fresh latest price, so it can be checked again."""
    from trading.orders import OrderProposal
    fields = {k: order[k] for k in ("customer_id", "ticker", "side", "qty", "limit_price",
                                     "estimated_value", "mode", "reason", "client_order_id")}
    return OrderProposal(latest_price=latest_price, **fields)


def initial_state(ticker: str, customer_id: str = "default", run_id: str | None = None) -> AgentState:
    return {
        "ticker": (ticker or "").strip().upper(),
        "customer_id": customer_id,
        "run_id": run_id,
        "customer_context": None,
        "skills": None,
        "status": "running",
        "error": None,
        "research_data": None,
        "technical_analysis": None,
        "related_reports": None,
        "draft_report": None,
        "criticism": None,
        "final_report": None,
        "revision_number": 0,
        "approval": None,
        "warnings": [],
        "order": None,
        "log": [],
        "usage": [],
    }
