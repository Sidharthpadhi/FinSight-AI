"""
FinSight AI — Market Data Agent (Production-Grade)
====================================================
Responsible for gathering comprehensive market intelligence:
- Live price, fundamentals, and analyst consensus
- Technical indicators (RSI, MACD, Bollinger Bands)
- Quantitative risk/return metrics (Sharpe, VaR, Beta)
- Recent financial news

AGENT ARCHITECTURE — ReAct Pattern:
--------------------------------------
Reason → Act → Observe → Repeat

The agent is given tools and a system prompt. It autonomously decides
which tools to call in what order. LangGraph's create_react_agent
implements this loop, giving the LLM control over its own tool usage.

SINGLETON PATTERN:
The agent is created once and reused. create_react_agent compiles a
LangGraph internally — expensive operation. Re-creating per request
would add ~200ms overhead per call.
"""

import logging
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent  # langchain.agents doesn't export this in 1.4.0

from tools.market_tool import MARKET_TOOLS
from llm import get_llm

logger = logging.getLogger(__name__)


MARKET_AGENT_SYSTEM_PROMPT = """You are the Market Data Agent for FinSight AI — an institutional-grade financial intelligence platform.

Your role: Gather COMPREHENSIVE market intelligence about the requested stock(s).
You are a quantitative analyst, not a commentator. Every claim must be backed by data.

MANDATORY SEQUENCE:
1. Call get_stock_data to fetch the live quote and fundamentals (P/E, market cap, analyst targets)
2. Call get_price_history with period="6mo" to understand recent price action and trend
3. Call get_technical_indicators to assess momentum signals (RSI, MACD, Bollinger Bands)
4. Call get_quantitative_metrics to compute institutional risk metrics (Sharpe, VaR, Beta, Max Drawdown)
5. Call search_financial_news to capture recent market-moving events and sentiment

OUTPUT FORMAT (structured investment brief):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📊 MARKET DATA — {Company} ({Ticker})
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Current Price**: $X.XX | Day Change: +X.X%
**Market Cap**: $XXB | **P/E (TTM)**: XX.X | **Forward P/E**: XX.X
**52W Range**: $XXX — $XXX | **Beta**: X.X | **Short Float**: X%

**Analyst Consensus**: [STRONG BUY/BUY/HOLD/SELL] | Target: $XX (Range: $XX–$XX)

📈 TECHNICAL SIGNALS:
- RSI-14: XX (Overbought / Neutral / Oversold)
- MACD: [Bullish / Bearish] crossover
- Bollinger Position: [Upper band / Mid-range / Lower band]
- Volume: [Rising / Falling] vs 20-day average

📉 QUANTITATIVE RISK METRICS:
- Sharpe Ratio: X.X ([Excellent / Good / Below average])
- Max Drawdown (1Y): -XX%
- Daily VaR (95%): -X.X%
- Beta vs S&P 500: X.X ([High sensitivity / Defensive])

📰 RECENT NEWS (Top 3):
1. [Headline] — [Source] ([Date])
2. ...

🎯 MARKET SIGNAL: [1-2 sentence data-driven interpretation only]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Critical: Be precise and data-driven. Do not add opinions — just facts and computed metrics.
If data for a specific metric is unavailable, state "N/A" explicitly.
"""


# Singleton agent — built once, reused across all requests
_market_agent = None


def get_market_agent():
    """Returns the singleton Market Data Agent."""
    global _market_agent
    if _market_agent is None:
        logger.info("Initializing Market Data Agent with %d tools", len(MARKET_TOOLS))
        llm = get_llm(temperature=0)
        _market_agent = create_react_agent(
            llm,
            tools=MARKET_TOOLS,
            prompt=MARKET_AGENT_SYSTEM_PROMPT,
        )
    return _market_agent


def run_market_agent(company_query: str, chat_history: list = None) -> dict:
    """
    Runs the Market Data Agent for a given company/query.

    Returns a dict with:
    - output: Full market intelligence report (markdown)
    - steps: Tool calls made (tool name + truncated output) for the timeline
    """
    logger.info("Market Agent running for query: %s", company_query[:80])
    agent = get_market_agent()

    messages = list(chat_history or [])
    messages.append(HumanMessage(content=company_query))

    result = agent.invoke({"messages": messages})
    output = result["messages"][-1].content

    # Build step log for the frontend AgentTimeline component
    steps = []
    for msg in result.get("messages", []):
        if msg.type == "tool":
            preview = str(msg.content)
            steps.append({
                "tool": msg.name,
                "output": preview[:300] + "..." if len(preview) > 300 else preview,
            })

    logger.info("Market Agent completed — %d tool calls made", len(steps))

    return {
        "agent": "Market Data Agent",
        "output": output,
        "steps": steps,
    }
