from __future__ import annotations

import os
from typing import Any, Dict

# For custom OpenAI-compatible endpoints, default to 0 so cost is opt-in.
PRICE_INPUT_PER_1M = float(os.getenv("PRICE_INPUT_PER_1M", "0"))
PRICE_OUTPUT_PER_1M = float(os.getenv("PRICE_OUTPUT_PER_1M", "0"))


def estimate_cost_usd(tokens_in: int, tokens_out: int) -> float:
    return (
        (tokens_in / 1_000_000) * PRICE_INPUT_PER_1M
        + (tokens_out / 1_000_000) * PRICE_OUTPUT_PER_1M
    )


def extract_openai_usage(response: Any) -> Dict[str, int]:
    """
    Extract token usage from LangChain ChatOpenAI response object.
    Returns zeros if no usage fields are present.
    """
    usage = {}
    if hasattr(response, "response_metadata") and isinstance(response.response_metadata, dict):
        usage = response.response_metadata.get("token_usage", {}) or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    return {"tokens_in": prompt_tokens, "tokens_out": completion_tokens}
