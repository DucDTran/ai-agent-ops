from __future__ import annotations

import json
from enum import Enum

import openai
from concurrent.futures import TimeoutError as FutureTimeoutError
from pydantic import ValidationError

from src.guardrails.exceptions import (
    DiscountPolicyViolationError,
    GuardrailViolation,
    InvalidCustomerIdError,
    InvalidItemCodeError,
)


class AgentErrorCode(str, Enum):
    INVALID_CUSTOMER_ID = "INVALID_CUSTOMER_ID"
    GUARDRAIL_DISCOUNT_CAP = "GUARDRAIL_DISCOUNT_CAP"
    GUARDRAIL_INVALID_ITEM_CODE = "GUARDRAIL_INVALID_ITEM_CODE"
    SCHEMA_VALIDATION_FAILED = "SCHEMA_VALIDATION_FAILED"
    FINAL_JSON_PARSE_FAILED = "FINAL_JSON_PARSE_FAILED"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_UPSTREAM_ERROR = "LLM_UPSTREAM_ERROR"
    ARTIFACT_MISSING = "ARTIFACT_MISSING"
    INTERNAL_ERROR = "INTERNAL_ERROR"


def classify_error(exc: Exception) -> AgentErrorCode:
    if isinstance(exc, InvalidCustomerIdError):
        return AgentErrorCode.INVALID_CUSTOMER_ID
    if isinstance(exc, DiscountPolicyViolationError):
        return AgentErrorCode.GUARDRAIL_DISCOUNT_CAP
    if isinstance(exc, InvalidItemCodeError):
        return AgentErrorCode.GUARDRAIL_INVALID_ITEM_CODE
    if isinstance(exc, ValidationError):
        return AgentErrorCode.SCHEMA_VALIDATION_FAILED
    if isinstance(exc, json.JSONDecodeError):
        return AgentErrorCode.FINAL_JSON_PARSE_FAILED
    if isinstance(exc, GuardrailViolation):
        return AgentErrorCode.SCHEMA_VALIDATION_FAILED
    if isinstance(exc, (FutureTimeoutError, TimeoutError, openai.APITimeoutError)):
        return AgentErrorCode.LLM_TIMEOUT
    if isinstance(exc, (openai.APIConnectionError, openai.RateLimitError)):
        return AgentErrorCode.LLM_UPSTREAM_ERROR
    if isinstance(exc, FileNotFoundError):
        return AgentErrorCode.ARTIFACT_MISSING
    return AgentErrorCode.INTERNAL_ERROR

