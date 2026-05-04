from __future__ import annotations

import os

from loguru import logger


def configure_langsmith() -> None:
    enabled = os.getenv("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes"}
    if not enabled:
        return
    if not os.getenv("LANGSMITH_API_KEY"):
        logger.warning("LANGSMITH_TRACING is enabled but LANGSMITH_API_KEY is missing.")
        return
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    logger.info("LangSmith tracing enabled via environment configuration.")

