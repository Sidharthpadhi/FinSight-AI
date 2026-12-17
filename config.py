"""
FinSight AI — Configuration Module
===================================
Central place for all config values loaded from .env file.
Using pydantic-settings so values are type-safe and validated at startup.

ENVIRONMENT VARIABLES (see .env.example):
  OPENAI_API_KEY           - Required. Your OpenAI API key.
  OPENAI_MODEL             - Default: gpt-4o
"""

import logging
from pydantic_settings import BaseSettings
from functools import lru_cache

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """
    All app settings loaded from environment variables / .env file.
    pydantic-settings automatically reads the .env file.
    """

    # ── Auth ───────────────────────────────────────────────
    api_auth_key: str = "finsight-secret-key-123"

    # ── LLM Provider ───────────────────────────────────────
    # Set to "openai" or "ollama"
    # ollama = free local models, no API key required
    llm_provider: str = "openai"

    # ── OpenAI ─────────────────────────────────────────────
    openai_api_key: str = ""          # Required only if llm_provider=openai
    openai_model: str = "gpt-4o-mini" # Primary model (Risk Agent, Report Generator)
    openai_fast_model: str = "gpt-4o-mini"  # Fast/cheap model (Router, Evaluator)
    openai_max_retries: int = 3          # Retry attempts on transient errors
    openai_request_timeout: int = 120    # Seconds before LLM call times out

    # ── Ollama (Local Models) ──────────────────────────────
    # Run `ollama pull llama3.1` then set LLM_PROVIDER=ollama
    ollama_model: str = "llama3.1"       # Primary model — good for complex reasoning
    ollama_fast_model: str = "llama3.2"  # Fast model — routing, classification
    ollama_base_url: str = "http://localhost:11434"  # Default Ollama server URL

    # ── ChromaDB ───────────────────────────────────────────
    chroma_db_path: str = "./data/chroma_db"
    chroma_collection_name: str = "finsight_docs"

    # ── App ────────────────────────────────────────────────
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = True

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """
    Returns a cached singleton of Settings.
    lru_cache ensures .env is only read once — efficient for production.
    """
    settings = Settings()



    return settings
