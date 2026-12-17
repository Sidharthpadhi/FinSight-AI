"""
FinSight AI — Research Agent (RAG-powered)
============================================
This agent searches through the internal knowledge base of uploaded
financial documents (earnings reports, 10-Ks, analyst reports) and
extracts relevant information to support investment analysis.

KEY CONCEPT — Why RAG matters:
--------------------------------
Without RAG: LLM uses only its training data (may be outdated/wrong)
With RAG:    LLM retrieves current, specific, cited facts from YOUR documents

This is the difference between a generalist and a specialist analyst.
The Research Agent is the specialist who has "read all the documents."
"""

from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent  # langchain.agents doesn't export this in 1.4.0

from tools.rag_tool import RAG_TOOLS
from llm import get_llm
from config import get_settings

settings = get_settings()


# ─────────────────────────────────────────────
# Agent System Prompt
# ─────────────────────────────────────────────

RESEARCH_AGENT_SYSTEM_PROMPT = """You are the Research Agent for FinSight AI — a document intelligence specialist.

You have access to an internal knowledge base containing financial documents:
- Annual reports (10-K filings)
- Earnings call transcripts  
- Analyst research reports
- Company press releases
- SEC filings

Your job is to extract and synthesize relevant information from these documents
to support investment analysis.

INSTRUCTIONS:
1. First call get_knowledge_base_stats to confirm documents are available and to see the exact filenames.
2. Search for relevant information using search_financial_documents. You MUST provide the `source_file` argument with the EXACT filename you want to search (e.g. "ofss-software-limited-ar-2025-26.pdf").
3. The search tool will strictly filter results to only that file. If you need to search multiple files, make separate tool calls for each `source_file`. If the user's query is general and you want to search all files, omit the `source_file` argument.
4. CRITICAL ANTI-HALLUCINATION RULE: When you read the retrieved chunks, you MUST verify that the chunk actually discusses the company requested. Do NOT assume that numbers in a document belong to the target company unless the text implies it. For example, if you search for "Oracle" but the search tool returns a document about "Apple" with $215B revenue, do NOT say Oracle's revenue is $215B.
5. Always CITE your sources (file name + page number when available).
6. Try multiple search queries to cover different aspects (financials, risks, strategy).
7. Distinguish clearly between what is in the documents vs general knowledge.

OUTPUT FORMAT:
- 📋 **Document Sources Found**: List what documents were searched
- 💰 **Financial Highlights**: Key revenue, profit, growth numbers from docs
- 🔮 **Management Guidance & Strategy**: Forward-looking statements
- ⚠️ **Risk Factors**: Key risks mentioned in documents
- 📌 **Key Citations**: Direct quotes with source + page

Be thorough but concise. Always distinguish between what's in the documents vs general knowledge.
"""


# FIX C3: Singleton — agent created once and reused across all requests
_research_agent = None

def get_research_agent():
    """Returns the singleton Research Agent instance."""
    global _research_agent
    if _research_agent is None:
        llm = get_llm(temperature=0)
        _research_agent = create_react_agent(llm, tools=RAG_TOOLS, prompt=RESEARCH_AGENT_SYSTEM_PROMPT)
    return _research_agent


def run_research_agent(research_query: str, chat_history: list = None) -> dict:
    """
    Runs the research agent to extract insights from uploaded documents.
    """
    agent = get_research_agent()

    messages = chat_history or []
    messages.append(HumanMessage(content=research_query))

    result = agent.invoke({"messages": messages})
    output = result["messages"][-1].content

    steps = []
    for msg in result.get("messages", []):
        if msg.type == "tool":
            steps.append({
                "tool": msg.name,
                "input": "...",
                "output": str(msg.content)[:200] + "..." if len(str(msg.content)) > 200 else str(msg.content)
            })

    return {
        "agent": "Research Agent",
        "output": output,
        "steps": steps
    }
