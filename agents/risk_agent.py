"""
FinSight AI — Risk Analyst Agent (Production-Grade)
=====================================================
Synthesizes ALL gathered data — market intelligence, technical indicators,
quantitative metrics, and document research — into a structured risk assessment.

KEY UPGRADE FROM POC:
- Risk score is now grounded in QUANTITATIVE EVIDENCE (Sharpe, VaR, Beta, Max Drawdown)
  that the Market Agent computed. The LLM reasons over real numbers, not vibes.
- Evaluator prompt explicitly checks for quantitative consistency.
- Pydantic structured output enforces schema compliance — no free-form hallucination.

WHY A SEPARATE RISK AGENT?
In institutional finance, risk teams are deliberately separated from deal teams.
Deal teams are incentivised to close — risk teams are incentivised to say no.
This architectural separation is replicated here: the risk agent never fetches
data (no tools) — it only reasons over data provided by other agents.
Pure LLM-as-reasoning-engine pattern.
"""

import logging
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Literal, Optional

from llm import get_llm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Structured Output Schema
# ─────────────────────────────────────────────────────────────────────────────

class RiskFactor(BaseModel):
    """A single identified risk factor with severity and mitigation."""
    category: str = Field(description="Risk category: Market, Regulatory, Operational, Financial, Macro, Liquidity, Competitive")
    description: str = Field(description="Clear, specific description of the risk — cite data where possible")
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(description="Risk severity")
    mitigation: str = Field(description="Potential mitigation or hedge strategy")
    evidence: str = Field(description="What specific data point supports this risk? E.g., 'Beta of 1.8 indicates amplified market sensitivity'")


class QuantitativeContext(BaseModel):
    """Key quantitative metrics extracted from the market report."""
    sharpe_ratio: Optional[float] = Field(default=None, description="Sharpe ratio from quantitative metrics")
    max_drawdown_pct: Optional[float] = Field(default=None, description="Max drawdown percentage (negative)")
    var_95_daily: Optional[str] = Field(default=None, description="Daily VaR at 95% confidence")
    beta_vs_spy: Optional[float] = Field(default=None, description="Beta vs S&P 500")
    rsi_14: Optional[float] = Field(default=None, description="RSI-14 momentum indicator")
    pe_ratio: Optional[float] = Field(default=None, description="Trailing P/E ratio")


class RiskAssessment(BaseModel):
    """Complete structured risk assessment — enforced by Pydantic."""
    ticker: str = Field(description="Stock ticker symbol")
    company_name: str = Field(description="Full company name")

    # Quantitative grounding (new — ensures LLM cites actual numbers)
    quantitative_context: QuantitativeContext = Field(
        description="Key quantitative metrics extracted from the market report. Must be populated from actual data."
    )

    overall_risk_score: int = Field(
        description=(
            "Overall risk score 1-10. MUST be consistent with quantitative evidence: "
            "Low Sharpe (<0.5) → higher score. High Beta (>1.5) → higher score. "
            "Deep Max Drawdown (<-30%) → higher score. Cannot give 2/10 if VaR-95 is -5%+."
        ),
        ge=1, le=10
    )
    risk_rating: Literal["CONSERVATIVE", "MODERATE", "AGGRESSIVE", "SPECULATIVE"]
    recommendation: Literal["STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL"]
    confidence_level: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        description="Confidence based on data quality. LOW if market data was unavailable."
    )

    risk_factors: list[RiskFactor] = Field(
        description="At least 3 identified risk factors, each backed by evidence"
    )

    bull_case: str = Field(description="Best-case scenario — cite specific metrics/catalysts (2-3 sentences)")
    bear_case: str = Field(description="Worst-case scenario — cite specific risks/metrics (2-3 sentences)")
    analyst_summary: str = Field(description="Executive summary for a senior portfolio manager — cite key numbers (3-4 sentences)")
    key_metrics_to_watch: list[str] = Field(
        description="Top 4-5 metrics investors should monitor — be specific (e.g., 'RSI — watch for breakout above 70')"
    )
    investment_horizon: Literal["SHORT_TERM", "MEDIUM_TERM", "LONG_TERM"] = Field(
        description="Recommended investment horizon for this position"
    )


# ─────────────────────────────────────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────────────────────────────────────

RISK_AGENT_SYSTEM_PROMPT = """You are the Chief Risk Analyst for FinSight AI — an institutional quantitative risk specialist.

You will receive:
- A user's investment question
- A comprehensive market intelligence report including:
  • Live fundamentals (P/E, market cap, analyst targets)
  • Technical indicators (RSI, MACD, Bollinger Bands)
  • Quantitative metrics (Sharpe Ratio, Max Drawdown, VaR, Beta)
  • Recent news and sentiment
- Research findings from internal financial documents

YOUR JOB:
Synthesize all of the above into a rigorous, data-grounded risk assessment.

RISK SCORING FRAMEWORK (1-10):
1-2:  Very low risk — stable blue-chip, strong quant metrics (Sharpe >2, low drawdown)
3-4:  Low-moderate — solid fundamentals, some volatility
5-6:  Moderate — mixed signals, requires monitoring
7-8:  Elevated — multiple risk flags, high beta or deep drawdowns
9-10: High/Speculative — avoid or expert-only, catastrophic risk indicators

MANDATORY RULES:
1. QUANTITATIVE GROUNDING: Your risk score MUST align with quantitative evidence.
   - Sharpe Ratio < 0 → cannot score below 6/10
   - Beta > 2.0 → minimum score 6/10 (high market amplification)
   - Max Drawdown worse than -40% → minimum score 7/10
   - RSI > 80 (extremely overbought) → flag as elevated near-term risk
   - High VaR (-4%+ daily) → must be reflected in a CRITICAL or HIGH risk factor

2. EVIDENCE CITATION: Every risk factor must cite specific data:
   ❌ "The stock is volatile" 
   ✅ "Beta of 1.8 implies 80% more volatility than the S&P 500. VaR-95 of -3.2% means on a bad day, expect a 3.2%+ single-day loss."

3. CONSISTENCY: Bull case and bear case must be plausible given the risk score.
   A 2/10 risk score with a catastrophic bear case is logically incoherent — REJECT YOURSELF.

4. CONTRARIAN MINDSET: Your job is to find risks others miss. Be rigorous, not optimistic.

Output your assessment as a valid JSON object matching the RiskAssessment schema.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Agent Function
# ─────────────────────────────────────────────────────────────────────────────

def run_risk_agent(
    user_query: str,
    market_report: str,
    research_report: str,
    evaluator_feedback: str | None = None,
) -> dict:
    """
    Runs the Risk Analyst Agent to produce a structured risk assessment.

    Uses structured output (LLM forced to return valid RiskAssessment JSON).
    This is the production pattern for LLM outputs that feed downstream systems:
    APIs, databases, dashboards — they need typed data, not free-form text.

    Args:
        user_query: Original user question
        market_report: Full output from Market Data Agent (includes quant metrics)
        research_report: Output from Research Agent (document findings)
        evaluator_feedback: Critic rejection reason on retry runs

    Returns:
        Dict with status, output (RiskAssessment dict), and agent metadata
    """
    logger.info("Risk Agent running — evaluator_feedback: %s", bool(evaluator_feedback))

    llm = get_llm(temperature=0)  # Deterministic — risk scoring must be consistent
    structured_llm = llm.with_structured_output(RiskAssessment)

    feedback_section = ""
    if evaluator_feedback:
        feedback_section = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️  EVALUATOR REJECTION — MUST FIX BEFORE RESUBMITTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Your previous assessment was REJECTED by the Senior Reviewer for:

{evaluator_feedback}

Address EVERY point above in your revised assessment.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", RISK_AGENT_SYSTEM_PROMPT),
        ("human", """
USER INVESTMENT QUERY:
{user_query}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MARKET INTELLIGENCE REPORT (includes quantitative metrics):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{market_report}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RESEARCH AGENT FINDINGS (document knowledge base):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{research_report}
{feedback_section}
Produce a comprehensive, quantitatively grounded risk assessment.
Extract exact numbers (Sharpe, Beta, VaR, Max Drawdown, RSI) from the market report
and populate the quantitative_context field. Ground your risk score in these numbers.
""")
    ])

    chain = prompt | structured_llm

    try:
        result: RiskAssessment = chain.invoke({
            "user_query": user_query,
            "market_report": market_report,
            "research_report": research_report,
            "feedback_section": feedback_section,
        })

        assessment_dict = result.model_dump()
        logger.info(
            "Risk Agent completed — Score: %d/10, Recommendation: %s",
            assessment_dict.get("overall_risk_score", "N/A"),
            assessment_dict.get("recommendation", "N/A"),
        )

        return {
            "agent": "Risk Analyst Agent",
            "output": assessment_dict,
            "status": "success",
        }

    except Exception as e:
        logger.error("Risk Agent failed: %s", e)
        return {
            "agent": "Risk Analyst Agent",
            "output": None,
            "status": "error",
            "error": str(e),
        }
