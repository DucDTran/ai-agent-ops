from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict

from fastapi.responses import JSONResponse

from src.api.app import predict_customer
from src.api.schemas import AnalyzeCustomerRequest


def _as_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, JSONResponse):
        return json.loads(obj.body.decode("utf-8")) if obj.body else {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(obj)


def _is_tracing_enabled() -> bool:
    return os.getenv("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one prediction and verify LangSmith tracing setup.")
    parser.add_argument("--customer-id", default=os.getenv("HEALTHCHECK_CUSTOMER_ID", "14833"))
    args = parser.parse_args()

    missing = []
    if not _is_tracing_enabled():
        missing.append("LANGSMITH_TRACING=true")
    if not os.getenv("LANGSMITH_API_KEY"):
        missing.append("LANGSMITH_API_KEY")
    if missing:
        print("LangSmith env missing:", ", ".join(missing))
        return 1

    res = predict_customer(AnalyzeCustomerRequest(customer_id=str(args.customer_id)))
    body = _as_dict(res)
    print("status:", body.get("status"))
    print("run_id:", body.get("run_id"))
    if body.get("status") != "ok":
        print("error_code:", body.get("error_code"))
        print("error_message:", body.get("error_message"))
        return 2

    project = os.getenv("LANGSMITH_PROJECT", "").strip()
    if project:
        print(f"check project in UI: {project}")
    print("next: open LangSmith and confirm one run with tool-call traces is present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

