from __future__ import annotations

import os
from pathlib import Path

from src.guardrails.actions import check_customer_id_format, check_extreme_discount
from src.guardrails.exceptions import DiscountPolicyViolationError, InvalidCustomerIdError


def _nemo_enabled() -> bool:
    return os.getenv("ENABLE_NEMO_GUARDRAILS", "").lower() in {"1", "true", "yes"}


def _maybe_run_nemo(text: str) -> str:
    if not _nemo_enabled():
        return text
    config_dir = Path(os.getenv("NEMO_GUARDRAILS_CONFIG_DIR", "src/guardrails/nemo_config"))
    if not config_dir.exists():
        return text
    try:
        from nemoguardrails import LLMRails, RailsConfig
    except Exception:
        return text
    try:
        rails = LLMRails(RailsConfig.from_path(str(config_dir)))
        response = rails.generate(messages=[{"role": "user", "content": text}])
        return str(response.get("content", text))
    except Exception:
        return text


def apply_input_guardrails(customer_id: str) -> str:
    customer_id = str(customer_id)
    if not check_customer_id_format(customer_id):
        raise InvalidCustomerIdError(f"customer_id `{customer_id}` fails expected format [A-Za-z0-9]{{4,8}}")
    # Optional NeMo pass-through hook for future conversational input rules.
    _maybe_run_nemo(f"Validate customer id: {customer_id}")
    return customer_id


def apply_output_guardrails(text: str) -> str:
    if check_extreme_discount(text):
        raise DiscountPolicyViolationError("output contains disallowed discount above 25%")
    guarded = _maybe_run_nemo(text)
    if check_extreme_discount(guarded):
        raise DiscountPolicyViolationError("guarded output contains disallowed discount above 25%")
    return guarded


def maybe_apply_nemo_output_guardrail(text: str) -> str:
    return apply_output_guardrails(text)

