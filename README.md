# FinSight AI

**Agentic Financial Intelligence Platform**

FinSight AI is a multi-agent financial analysis system. It leverages four specialized AI agents to autonomously gather market data, perform technical and quantitative analysis, research internal documents, and produce an institutional-grade investment risk assessment. The system includes a mandatory Human-in-the-Loop (HITL) checkpoint for compliance.

## 🏗 Architecture

The platform uses a **LangGraph state machine** to orchestrate the agents:

1. **Router**: Classifies the user's intent.
2. **Market Data Agent** (ReAct): Fetches live quotes, technical indicators (RSI, MACD, Bollinger Bands), quantitative metrics (Sharpe, VaR, Beta), and recent news.
3. **Research Agent** (RAG): Uses hybrid search (BM25 + Dense Vectors) to find relevant information in uploaded financial documents.
4. **Risk Analyst Agent**: Synthesizes the data into a structured risk assessment, grounded in quantitative evidence.
5. **Evaluator / Critic**: Reviews the risk assessment for logical consistency. Loops back to the Risk Agent if rejected.
6. **Human-in-the-Loop**: Execution pauses. A human reviewer must approve or reject the assessment.
7. **Final Report Generator**: Compiles the approved assessment into a comprehensive investment memo.

## 🚀 Features

- **Multi-Agent Orchestration**: Specialized agents using the ReAct pattern.
- **Hybrid RAG**: Ensemble retrieval using BM25 and ChromaDB vector search with Reciprocal Rank Fusion.
- **Quantitative Grounding**: Risk scores are backed by real math (Sharpe Ratio, Max Drawdown, VaR, Beta) computed from `yfinance` data.
- **Production-Ready Backend**: FastAPI with `tenacity` retries and session TTL.
- **Modern UI**: React + Vite frontend for interacting with the agents and reviewing the timeline.

## 🛠 Tech Stack

- **AI/LLM**: LangChain, LangGraph, OpenAI (gpt-4o, gpt-4o-mini), text-embedding-3-small
- **Backend**: Python 3.11, FastAPI, ChromaDB
- **Frontend**: React, Vite, Axios
- **Infrastructure**: Docker, Docker Compose, Pytest

## ⚙️ Quick Start

1. Copy `.env.example` to `.env` and add your OpenAI API key.
2. Start the services using Docker:
   ```bash
   docker-compose up --build
   ```
3. Open `http://localhost:5173` to access the frontend.

## 🧪 Testing

The project includes a comprehensive `pytest` suite that uses mocking to avoid real API calls.
```bash
pytest tests/ -v
```
