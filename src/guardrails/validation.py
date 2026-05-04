from __future__ import annotations

import json
from typing import Iterable

from src.agent.schemas import FinalOutput
from src.guardrails.actions import check_customer_id_format, check_extreme_discount, check_runtime_error_leak
from src.guardrails.exceptions import (
    DiscountPolicyViolationError,
    InvalidCustomerIdError,
    InvalidItemCodeError,
)


def validate_customer_id(customer_id: str) -> None:
    if not check_customer_id_format(customer_id):
        raise InvalidCustomerIdError(f"customer_id `{customer_id}` fails expected format [A-Za-z0-9]{{4,8}}")


def validate_final_output(parsed: dict, *, known_vocab: Iterable[str] | None = None) -> FinalOutput:
    out = FinalOutput.model_validate(parsed)
    if check_extreme_discount(out.strategy):
        raise DiscountPolicyViolationError("strategy contains disallowed discount above 25%")
    if check_runtime_error_leak(out.strategy):
        raise DiscountPolicyViolationError("strategy contains runtime error/code execution leakage")

    if known_vocab is not None:
        vocab = set(known_vocab)
        bad = [r.item_code for r in out.recommendations if r.item_code not in vocab]
        if bad:
            raise InvalidItemCodeError(f"recommendations contain invalid item_code(s): {bad}")

    if check_extreme_discount(json.dumps([r.model_dump() for r in out.recommendations])):
        raise DiscountPolicyViolationError("recommendation payload contains disallowed discount above 25%")
    if check_runtime_error_leak(json.dumps([r.model_dump() for r in out.recommendations])):
        raise DiscountPolicyViolationError("recommendation payload contains runtime error/code execution leakage")

    return out

