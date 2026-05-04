from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.agent.errors import classify_error
from src.agent.graph import agent_graph
from src.agent.schemas import FinalOutput
from src.agent.tools import get_churn_score
from src.api.schemas import (
    AnalyzeCustomerRequest,
    AnalyzeCustomerResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    EvalSummaryResponse,
    RunDetailResponse,
)
from src.observability.db import get_run, get_tool_calls
from src.guardrails.validation import validate_customer_id

app = FastAPI(title="Churn Prevention Agent API", version="0.1.0")
RESULTS_DIR = Path("eval/results")


def _to_error_response(*, code: str, message: str, run_id: Optional[str] = None) -> AnalyzeCustomerResponse:
    return AnalyzeCustomerResponse(
        run_id=run_id,
        status="error",
        error_code=code,
        error_message=message,
    )


def _final_output_from_state(state: Dict[str, Any]) -> FinalOutput:
    return FinalOutput.model_validate(
        {
            "strategy": state.get("retention_strategy", ""),
            "recommendations": state.get("final_recommendations", []),
            "cited_doc_ids": state.get("cited_doc_ids", []),
        }
    )


def _predict_sync(customer_id: str, thread_id: str) -> AnalyzeCustomerResponse:
    validate_customer_id(customer_id)
    state = agent_graph.invoke(
        {"customer_id": customer_id},
        config={"configurable": {"thread_id": thread_id}},
    )
    if state.get("error"):
        return _to_error_response(
            code=state.get("error_code", "INTERNAL_ERROR"),
            message=str(state.get("error")),
            run_id=state.get("run_id"),
        )
    output = _final_output_from_state(state)
    return AnalyzeCustomerResponse(
        run_id=state.get("run_id"),
        status="ok",
        output=output,
        draft_email=state.get("draft_email"),
    )


def _safe_json_load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _run_health_probe(customer_id: str) -> Dict[str, Any]:
    return get_churn_score.invoke({"customer_id": customer_id})


@app.get("/health")
def health() -> dict:
    health_customer_id = os.getenv("HEALTHCHECK_CUSTOMER_ID", "14833")
    try:
        probe = _run_health_probe(health_customer_id)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"healthcheck_failed: {e}") from e
    if probe.get("error"):
        raise HTTPException(status_code=503, detail=f"healthcheck_failed: {probe['error']}")
    return {"status": "ok", "checked_customer_id": health_customer_id}


@app.post("/predict", response_model=AnalyzeCustomerResponse)
def predict_customer(payload: AnalyzeCustomerRequest):
    customer_id = str(payload.customer_id)
    thread_id = payload.thread_id or f"api-{customer_id}-{uuid4().hex[:8]}"

    try:
        return _predict_sync(customer_id, thread_id)
    except ValidationError as e:
        code = classify_error(e).value
        return JSONResponse(
            status_code=422,
            content=_to_error_response(code=code, message=str(e)).model_dump(),
        )
    except Exception as e:
        code = classify_error(e).value
        status = 400 if code == "INVALID_CUSTOMER_ID" else 500
        return JSONResponse(
            status_code=status,
            content=_to_error_response(code=code, message=str(e)).model_dump(),
        )


@app.post("/v1/retention/analyze", response_model=AnalyzeCustomerResponse)
def analyze_customer(payload: AnalyzeCustomerRequest):
    return predict_customer(payload)


@app.post("/batch", response_model=BatchPredictResponse)
async def batch_predict(payload: BatchPredictRequest):
    async def _run_one(idx: int, cid: str) -> AnalyzeCustomerResponse:
        thread_id = f"{payload.thread_prefix}-{idx}-{cid}"
        try:
            return await asyncio.to_thread(_predict_sync, str(cid), thread_id)
        except Exception as e:
            code = classify_error(e).value
            return _to_error_response(code=code, message=str(e))

    responses = await asyncio.gather(*[_run_one(i, cid) for i, cid in enumerate(payload.customer_ids)])
    success_count = sum(1 for r in responses if r.status == "ok")
    return BatchPredictResponse(
        total=len(responses),
        success_count=success_count,
        error_count=len(responses) - success_count,
        results=responses,
    )


@app.get("/runs/{run_id}", response_model=RunDetailResponse)
def get_run_detail(run_id: str):
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    tool_calls = get_tool_calls(run_id)
    return RunDetailResponse(run=run, tool_calls=tool_calls)


@app.get("/eval/summary", response_model=EvalSummaryResponse)
def eval_summary():
    files = {
        "ml_metrics": RESULTS_DIR / "ml_metrics.json",
        "recall_at_k": RESULTS_DIR / "recall_at_k.json",
        "agent_task_eval": RESULTS_DIR / "agent_task_eval.json",
        "llm_judge": RESULTS_DIR / "llm_judge.json",
        "baseline_judge": RESULTS_DIR / "baseline_judge.json",
    }
    metrics: Dict[str, Any] = {}
    missing: list[str] = []
    for key, path in files.items():
        loaded = _safe_json_load(path)
        if loaded is None:
            missing.append(str(path))
            continue
        metrics[key] = loaded

    image_paths = {
        "roc_curve_png": str(RESULTS_DIR / "roc_curve.png"),
        "agent_vs_baseline_png": str(RESULTS_DIR / "agent_vs_baseline.png"),
    }
    metrics["images"] = image_paths
    return EvalSummaryResponse(metrics=metrics, missing_files=missing)

