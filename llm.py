"""
FinSight AI — LLM Factory (Multi-Provider: OpenAI + Ollama + Hybrid)
=====================================================================
Supports three providers, switchable entirely via .env:

  LLM_PROVIDER=openai   → All agents use OpenAI (fast, ~15-30s total)
  LLM_PROVIDER=ollama   → All agents use local Ollama (free, ~3-8 min total)
  LLM_PROVIDER=hybrid   → Best of both worlds:
                            get_llm()      → OpenAI (quality for heavy agents)
                            get_fast_llm() → Ollama (free for router + evaluator)

WHICH AGENTS USE WHICH FUNCTION:
----------------------------------
  get_llm()      → Market Agent, Research Agent, Risk Agent, Report Generator
  get_fast_llm() → Router Node (intent: "FULL" vs "QA"), Evaluator Critic

HYBRID COST SAVINGS:
  Router + Evaluator = ~2,000 tokens per analysis (tiny classification tasks)
  Running these on Ollama saves ~$0.0003 per call — but more importantly,
  the fast Ollama 3b model handles classification well (no quality loss).

OLLAMA SETUP (for ollama or hybrid mode):
  1. Install Ollama: https://ollama.com
  2. ollama pull llama3.1  (for get_llm)
  3. ollama pull llama3.2  (for get_fast_llm)
  4. Set LLM_PROVIDER in .env
"""

import logging
from config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


# ─────────────────────────────────────────────────────────────────────────────
# LLM Factory — Provider-Aware
# ─────────────────────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.0, model: str = None):
    """
    Returns the primary LLM for heavy analysis tasks.
    Used by: Market Agent, Research Agent, Risk Agent, Report Generator.

    Provider routing:
      openai / hybrid → OpenAI  (quality, speed, structured output)
      ollama          → Ollama  (free, slower)
    """
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        chosen_model = model or settings.ollama_model
        logger.info("LLM → Ollama | model: %s | temp: %s", chosen_model, temperature)
        return ChatOllama(
            model=chosen_model,
            temperature=temperature,
            base_url=settings.ollama_base_url,
        )
    else:
        # openai or hybrid — both use OpenAI for the heavy agents
        from langchain_openai import ChatOpenAI
        chosen_model = model or settings.openai_model
        logger.info("LLM → OpenAI | model: %s | temp: %s", chosen_model, temperature)
        return ChatOpenAI(
            model=chosen_model,
            temperature=temperature,
            openai_api_key=settings.openai_api_key,
            request_timeout=settings.openai_request_timeout,
            max_retries=settings.openai_max_retries,
        )


def get_fast_llm(temperature: float = 0.0):
    """
    Returns a fast/cheap LLM for lightweight classification tasks.
    Used by: Router Node (FULL vs QA), Evaluator Critic (approve/reject).

    Provider routing:
      openai  → OpenAI OPENAI_FAST_MODEL (gpt-4o-mini)
      ollama  → Ollama OLLAMA_FAST_MODEL (llama3.2:3b)
      hybrid  → Ollama OLLAMA_FAST_MODEL (free! router+evaluator don't need GPT quality)
    """
    provider = settings.llm_provider.lower()

    if provider in ("ollama", "hybrid"):
        from langchain_ollama import ChatOllama
        chosen_model = settings.ollama_fast_model
        logger.info("FastLLM → Ollama | model: %s | temp: %s", chosen_model, temperature)
        return ChatOllama(
            model=chosen_model,
            temperature=temperature,
            base_url=settings.ollama_base_url,
        )
    else:
        from langchain_openai import ChatOpenAI
        chosen_model = settings.openai_fast_model
        logger.info("FastLLM → OpenAI | model: %s | temp: %s", chosen_model, temperature)
        return ChatOpenAI(
            model=chosen_model,
            temperature=temperature,
            openai_api_key=settings.openai_api_key,
            request_timeout=settings.openai_request_timeout,
            max_retries=settings.openai_max_retries,
        )

