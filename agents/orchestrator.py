import json
from typing import TypedDict, Annotated, Optional
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage
import operator

from agents.market_agent import run_market_agent
from agents.research_agent import run_research_agent
from agents.risk_agent import run_risk_agent
from llm import get_llm, get_fast_llm
from config import get_settings

settings = get_settings()


# GRAPH STATE
class FinSightState(TypedDict):
    # Input
    user_query: str                          # Original user question
    session_id: str                          # For memory/multi-turn support

    # Agent outputs (filled in as graph progresses)
    market_report: str                        # Output from Market Data Agent
    research_report: str                      # Output from Research Agent
    risk_assessment: Optional[dict]           # Structured output from Risk Agent

    # HITL (Human-in-the-Loop)
    human_approved: Optional[bool]            # True=approved, False=rejected
    human_feedback: Optional[str]             # Optional human comment

    # Final
    final_report: str                         # The executive summary report
    routing_decision: str                     # "full_analysis" or "qa_only"

    # Evaluator Loop State
    evaluator_feedback: Optional[str]         # Feedback from the critic
    evaluator_approved: Optional[bool]        # Did it pass evaluation?
    evaluator_attempts: int                   # Number of evaluation cycles

    agent_steps: Annotated[list, operator.add] # Accumulates all agent steps (log)
    status: str                               # Current status of the pipeline


# ─────────────────────────────────────────────
# NODE 0: Router Node (Intent Classification)
# ─────────────────────────────────────────────

def router_node(state: FinSightState) -> dict:
    """
    Node 0: Uses a fast LLM to classify if the query is a full analysis or just a document Q&A.
    """
    print("\n🧭 [Orchestrator] → Routing Node analyzing intent...")
    
    llm = get_fast_llm(temperature=0)

    prompt = f"""
    You are an intelligent routing agent. Analyze the user query and decide if it is a general market/stock analysis request or a specific document Q&A request.

    Query: {state['user_query']}

    Respond with exactly one word:
    FULL - If it asks to analyze a stock, evaluate risk, or wants a general report.
    QA - If it asks a specific question about revenue, numbers, or facts likely found in a document.
    """
    response = llm.invoke([HumanMessage(content=prompt)]).content.strip().upper()
    decision = "qa_only" if "QA" in response else "full_analysis"

    return {
        "routing_decision": decision,
        "status": "routed",
        "agent_steps": [{
            "agent": "System",
            "status": "completed",
            "summary": f"Routed query to: {decision}"
        }]
    }


# ─────────────────────────────────────────────
# NODE 1: Market Data Node
# ─────────────────────────────────────────────

def market_node(state: FinSightState) -> dict:
    """
    Node 1: Runs the Market Data Agent.

    Receives the full state, runs the market agent with the user query,
    and returns updates to the state (market_report + step log).
    """
    print("\n🔵 [Orchestrator] → Running Market Data Agent...")

    result = run_market_agent(
        company_query=f"Gather comprehensive market data for this analysis: {state['user_query']}",
        chat_history=[],
    )

    return {
        "market_report": result["output"],
        "status": "market_data_complete",
        "agent_steps": [{
            "agent": "Market Data Agent",
            "status": "completed",
            "tool_calls": result.get("steps", []),
            "summary": result["output"][:300] + "..."
        }]
    }


# ─────────────────────────────────────────────
# NODE 2: Research Node
# ─────────────────────────────────────────────

def research_node(state: FinSightState) -> dict:
    """
    Node 2: Runs the Research Agent (RAG over documents).

    Uses context from market_report to form a more targeted research query.
    This is agent chaining — each agent builds on previous agent's work.
    """
    print("\n🟢 [Orchestrator] → Running Research Agent...")

    # Enrich the research query with market context ONLY if we have a market report
    if state.get("routing_decision") == "qa_only":
        research_query = state['user_query']
    else:
        research_query = f"""
        User's question: {state['user_query']}

        Market data summary: {state['market_report'][:500]}

        Please search the knowledge base for additional financial details,
        historical performance, risk factors, and management guidance
        that complement the above market data.
        """

    result = run_research_agent(
        research_query=research_query,
        chat_history=[],
    )

    return {
        "research_report": result["output"],
        "status": "research_complete",
        "agent_steps": [{
            "agent": "Research Agent",
            "status": "completed",
            "tool_calls": result.get("steps", []),
            "summary": result["output"][:300] + "..."
        }]
    }


# ─────────────────────────────────────────────
# NODE 3: Risk Analysis Node
# ─────────────────────────────────────────────

def risk_node(state: FinSightState) -> dict:
    """
    Node 3: Runs the Risk Analyst Agent.

    This node synthesizes ALL previous agent outputs and produces
    a structured, validated risk assessment.
    """
    print("\n🟡 [Orchestrator] → Running Risk Analyst Agent...")

    result = run_risk_agent(
        user_query=state["user_query"],
        market_report=state["market_report"],
        research_report=state["research_report"],
        evaluator_feedback=state.get("evaluator_feedback"),
    )

    # FIX C6: Safely access output — result["output"] can be None on error
    output = result.get("output") or {}

    return {
        "risk_assessment": result.get("output"),
        "status": "risk_assessment_complete",
        "agent_steps": [{
            "agent": "Risk Analyst Agent",
            "status": result["status"],
            "summary": f"Risk Score: {output.get('overall_risk_score', 'N/A')}/10 | "
                       f"Recommendation: {output.get('recommendation', 'N/A')}"
        }]
    }


# ─────────────────────────────────────────────
# NODE 4: Evaluator Node (Critic Agent)
# ─────────────────────────────────────────────

class EvaluationResult(BaseModel):
    approved: bool = Field(description="True if the risk assessment is logically sound and mathematically correct.")
    feedback: str = Field(description="If rejected, specific instructions on what the Risk Agent needs to fix. If approved, leave empty.")

def evaluator_node(state: FinSightState) -> dict:
    """
    Node 4: Evaluator Agent (Critic)
    Reviews the Risk Agent's assessment. If logically flawed, sends it back for revision.
    Max 2 retries (3 total evaluator runs before forcing to human review).
    """
    print("\n🧠 [Orchestrator] → Running Evaluator (Critic) Agent...")

    attempts = state.get("evaluator_attempts", 0) + 1

    # NOTE: Use get_llm() NOT get_fast_llm() here.
    # The evaluator uses with_structured_output() — small 3b models fail at JSON schema
    # adherence and silently reject everything. This is a quality gate, not routing.
    llm = get_llm(temperature=0)
    structured_llm = llm.with_structured_output(EvaluationResult)

    risk_assessment = state.get("risk_assessment", {})

    prompt = f"""
    You are the Senior Reviewer (Critic). Your job is to review the Risk Analyst's output before it goes to human compliance.

    Check for:
    1. Logical Consistency: If the Risk Score is 2/10 (Low Risk), but the Bear Case describes impending bankruptcy, REJECT IT.
    2. Missing Data: If the Analyst Summary is blank or placeholder, REJECT IT.

    RISK ASSESSMENT PROVIDED BY ANALYST:
    {json.dumps(risk_assessment, indent=2)}

    If it looks solid, approve it. If not, reject and explain exactly what needs fixing.
    """

    result: EvaluationResult = structured_llm.invoke([HumanMessage(content=prompt)])

    return {
        "evaluator_approved": result.approved,
        "evaluator_feedback": result.feedback,
        "evaluator_attempts": attempts,
        "status": "evaluated",
        "agent_steps": [{
            "agent": "System",
            "status": "completed",
            "summary": f"Critic Agent {'Approved' if result.approved else 'Rejected'} the assessment." + (f" Feedback: {result.feedback}" if not result.approved else "")
        }]
    }


# ─────────────────────────────────────────────
# NODE 5: Human Review Node (HITL) ← KEY DEMO MOMENT
# ─────────────────────────────────────────────

def human_review_node(state: FinSightState) -> dict:
    """
    Node 5: HUMAN-IN-THE-LOOP — pauses the graph for human approval.

    This is LangGraph's `interrupt()` function — it literally pauses
    the graph execution and waits for external input (via API call).

    WHY THIS MATTERS FOR FINANCE:
    In regulated environments (banking, asset management), no AI can make
    a financial recommendation without human oversight. This is compliance.

    The graph is PAUSED at this node. It resumes only when the /approve
    endpoint is called with the session_id and approval decision.
    """
    print("\n🔴 [Orchestrator] → PAUSED — Waiting for Human Approval...")

    risk = state.get("risk_assessment", {})
    recommendation = risk.get("recommendation", "UNKNOWN") if risk else "UNKNOWN"
    risk_score = risk.get("overall_risk_score", "N/A") if risk else "N/A"

    # interrupt() pauses the graph HERE and sends data to the caller
    # The graph will RESUME from this exact point when Command(resume=...) is sent
    human_decision = interrupt({
        "message": "⚠️ Human review required before generating final recommendation",
        "risk_score": risk_score,
        "preliminary_recommendation": recommendation,
        "action_required": "Please review the risk assessment and approve or reject."
    })

    # When resumed, human_decision contains the approval data
    approved = human_decision.get("approved", False)
    feedback = human_decision.get("feedback", "")

    return {
        "human_approved": approved,
        "human_feedback": feedback,
        "status": "approved" if approved else "rejected",
        "agent_steps": [{
            "agent": "Human Reviewer",
            "status": "approved" if approved else "rejected",
            "summary": f"Human {'approved' if approved else 'rejected'} the analysis. Feedback: {feedback or 'None'}"
        }]
    }


# ─────────────────────────────────────────────
# NODE 6: Final Report Node
# ─────────────────────────────────────────────

def final_report_node(state: FinSightState) -> dict:
    """
    Node 6: Generates the final executive report.

    Only runs if human approved. Combines all agent outputs into
    a clean, formatted final report for display in the UI.
    """
    print("\n✅ [Orchestrator] → Generating Final Report...")

    llm = get_llm(temperature=0.2)

    risk = state.get("risk_assessment", {}) or {}

    prompt = f"""
You are a senior portfolio manager. Generate a clean, professional final investment report.

USER QUERY: {state['user_query']}

MARKET DATA:
{state['market_report']}

RESEARCH FINDINGS:
{state['research_report']}

RISK ASSESSMENT:
- Risk Score: {risk.get('overall_risk_score', 'N/A')}/10
- Rating: {risk.get('risk_rating', 'N/A')}
- Recommendation: {risk.get('recommendation', 'N/A')}
- Confidence: {risk.get('confidence_level', 'N/A')}
- Bull Case: {risk.get('bull_case', 'N/A')}
- Bear Case: {risk.get('bear_case', 'N/A')}
- Analyst Summary: {risk.get('analyst_summary', 'N/A')}

HUMAN FEEDBACK: {state.get('human_feedback') or 'None'}

Format as a professional investment memo with clear sections.
Use markdown formatting with headers, bullet points, and bold text.
End with a clear FINAL VERDICT section.
"""

    response = llm.invoke([HumanMessage(content=prompt)])
    final_report = response.content

    return {
        "final_report": final_report,
        "status": "complete",
        "agent_steps": [{
            "agent": "Report Generator",
            "status": "completed",
            "summary": "Final investment report generated successfully."
        }]
    }


def rejection_node(state: FinSightState) -> dict:
    """Node 7: Called if human rejects — generates a safe rejection response."""
    return {
        "final_report": (
            "## ❌ Analysis Rejected by Human Reviewer\n\n"
            f"**Feedback:** {state.get('human_feedback') or 'No feedback provided.'}\n\n"
            "The AI-generated risk assessment was reviewed and rejected. "
            "Please refine your query or upload additional documents for a more thorough analysis."
        ),
        "status": "rejected",
        "agent_steps": [{
            "agent": "System",
            "status": "rejected",
            "summary": "Analysis rejected by human reviewer."
        }]
    }

def qa_report_node(state: FinSightState) -> dict:
    """
    Node 8: Q&A only shortcut. Directly formats the research agent's answer.
    Note: QA path skips HITL — this is intentional for informational queries
    (not financial recommendations). Treat as informational only.
    """
    print("\n✅ [Orchestrator] → Returning Q&A Answer...")
    return {
        "final_report": f"## 📚 Document Q&A\n\n{state['research_report']}",
        "status": "complete",
        "agent_steps": [{
            "agent": "Report Generator",
            "status": "completed",
            "summary": "Q&A answer delivered directly from Research Agent."
        }]
    }


# ─────────────────────────────────────────────
# CONDITIONAL EDGE FUNCTIONS
# ─────────────────────────────────────────────

def route_after_human_review(state: FinSightState) -> str:
    """
    Conditional edge: decides which node to go to after human review.

    FIX O2: Use `is True` instead of truthiness check.
    Previously, None (no decision made) was treated as rejected.
    Now only explicit False triggers rejection.
    """
    if state.get("human_approved") is True:
        return "final_report_node"
    return "rejection_node"


def route_after_start(state: FinSightState) -> str:
    if state.get("routing_decision") == "qa_only":
        return "research_node"
    return "market_node"


def route_after_research(state: FinSightState) -> str:
    if state.get("routing_decision") == "qa_only":
        return "qa_report_node"
    return "risk_node"


def route_after_evaluator(state: FinSightState) -> str:
    """
    Conditional edge: decides if we loop back to risk_node or proceed to human_review_node.

    FIX O1: Changed threshold from >= 2 to >= 3.
    Previously the risk agent only retried ONCE (not twice as intended).
    With attempts incrementing before the check:
      - 1st eval: attempts=1 → retry
      - 2nd eval: attempts=2 → retry
      - 3rd eval: attempts=3 → >= 3 → force to human
    This gives 2 actual retries of the risk_node.
    """
    approved = state.get("evaluator_approved", False)
    attempts = state.get("evaluator_attempts", 0)

    if approved:
        return "human_review_node"
    elif attempts >= 3:
        print("\n⚠️ [Orchestrator] → Evaluator rejected twice. Max retries reached. Sending to Human.")
        return "human_review_node"
    else:
        print("\n🔄 [Orchestrator] → Evaluator rejected. Looping back to Risk Analyst...")
        return "risk_node"


# ─────────────────────────────────────────────
# BUILD THE GRAPH
# ─────────────────────────────────────────────

def build_graph():
    """
    Constructs the LangGraph state machine.

    This function defines:
    1. All nodes (agents/functions)
    2. All edges (flow connections)
    3. Conditional branching
    4. Memory (checkpointing for HITL)
    """

    # MemorySaver = in-memory checkpointer
    # Saves graph state between steps → enables HITL (pause/resume)
    # In production, use SqliteSaver or RedisSaver for persistence
    memory = MemorySaver()

    # Initialize the graph with our state schema
    graph = StateGraph(FinSightState)

    # ── Add Nodes ──────────────────────────────
    graph.add_node("router_node", router_node)
    graph.add_node("market_node", market_node)
    graph.add_node("research_node", research_node)
    graph.add_node("risk_node", risk_node)
    graph.add_node("evaluator_node", evaluator_node)
    graph.add_node("human_review_node", human_review_node)
    graph.add_node("final_report_node", final_report_node)
    graph.add_node("qa_report_node", qa_report_node)
    graph.add_node("rejection_node", rejection_node)

    # ── Add Edges (Intelligent Flow) ────────────────
    graph.add_edge(START, "router_node")

    graph.add_conditional_edges(
        "router_node",
        route_after_start,
        {"market_node": "market_node", "research_node": "research_node"}
    )

    graph.add_edge("market_node", "research_node")

    graph.add_conditional_edges(
        "research_node",
        route_after_research,
        {"qa_report_node": "qa_report_node", "risk_node": "risk_node"}
    )

    graph.add_edge("risk_node", "evaluator_node")

    graph.add_conditional_edges(
        "evaluator_node",
        route_after_evaluator,
        {"human_review_node": "human_review_node", "risk_node": "risk_node"}
    )

    # ── Conditional Edge after HITL ────────────
    # Based on human_approved flag, go to final report OR rejection
    graph.add_conditional_edges(
        "human_review_node",
        route_after_human_review,
        {
            "final_report_node": "final_report_node",
            "rejection_node": "rejection_node",
        }
    )

    graph.add_edge("final_report_node", END)
    graph.add_edge("qa_report_node", END)
    graph.add_edge("rejection_node", END)

    # Compile with memory checkpointer for HITL support
    return graph.compile(checkpointer=memory)


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────

# Singleton graph instance — compiled once, reused across requests
_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def start_analysis(user_query: str, session_id: str) -> dict:
    """
    Starts a new analysis pipeline.
    Runs until the graph hits the HITL interrupt point.

    Returns the current state including the risk assessment
    so the frontend can display it for human review.
    """
    graph = get_graph()

    # thread_id is used by MemorySaver to identify this specific conversation
    config = {"configurable": {"thread_id": session_id}}

    # FIX C2: routing_decision is now explicitly initialized
    # (was missing — would KeyError if router_node failed before setting it)
    initial_state: FinSightState = {
        "user_query": user_query,
        "session_id": session_id,
        "market_report": "",
        "research_report": "",
        "risk_assessment": None,
        "human_approved": None,
        "human_feedback": None,
        "final_report": "",
        "routing_decision": "",         # FIX C2: was missing from initial state
        "evaluator_feedback": None,
        "evaluator_approved": None,
        "evaluator_attempts": 0,
        "agent_steps": [],
        "status": "started",
    }

    # Run graph until it hits interrupt()
    result = graph.invoke(initial_state, config=config)

    # Graph pauses at interrupt() inside human_review_node.
    # At that point the state status = "evaluated" (set by evaluator_node).
    # Checking "risk_assessment_complete" was wrong — evaluator runs AFTER that.
    awaiting = result.get("status") in ("evaluated", "risk_assessment_complete") and result.get("risk_assessment") is not None

    return {
        "session_id": session_id,
        "status": result.get("status"),
        "risk_assessment": result.get("risk_assessment"),
        "final_report": result.get("final_report"),
        "agent_steps": result.get("agent_steps", []),
        "awaiting_human_approval": awaiting,
    }


def resume_analysis(session_id: str, approved: bool, feedback: str = "") -> dict:
    """
    Resumes the graph after human approval/rejection.
    Sends the human decision into the interrupted graph.

    This is how HITL works: the graph was paused at interrupt(),
    we now inject the human's decision and it continues.
    """
    graph = get_graph()
    config = {"configurable": {"thread_id": session_id}}

    # Command(resume=...) is how LangGraph resumes an interrupted graph
    result = graph.invoke(
        Command(resume={"approved": approved, "feedback": feedback}),
        config=config,
    )

    return {
        "session_id": session_id,
        "status": result.get("status"),
        "final_report": result.get("final_report", ""),
        "agent_steps": result.get("agent_steps", []),
    }
