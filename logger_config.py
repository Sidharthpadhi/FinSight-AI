"""
FinSight AI — Logging Configuration
=====================================
Centralised logging setup. Call configure_logging() once at startup.

In production: logs go to stdout (captured by Docker/Kubernetes).
In dev: coloured console output with timestamps.

Logging replaces all print() statements — this is the production standard.
Every significant event (agent start/stop, tool calls, errors, latency)
should be logged so you can debug production issues without reproducing them.
"""

import logging
import sys
from config import get_settings

settings = get_settings()


def configure_logging():
    """
    Configure application-wide logging.
    Called once at startup in api/main.py.
    """
    log_level = logging.DEBUG if settings.debug else logging.INFO

    # Root logger
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Silence noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    logger = logging.getLogger("finsight")
    logger.info(
        "Logging configured — level: %s, debug: %s",
        logging.getLevelName(log_level),
        settings.debug,
    )
