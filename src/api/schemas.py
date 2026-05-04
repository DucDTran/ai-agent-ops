from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.agent.schemas import FinalOutput


class AnalyzeCustomerRequest(BaseModel):
    customer_id: str = Field(min_length=4, max_length=8)
    thread_id: Optional[str] = None


class AnalyzeCustomerResponse(BaseModel):
    run_id: Optional[str] = None
    status: str
    output: Optional[FinalOutput] = None
    draft_email: Optional[Dict[str, Any]] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None


class BatchPredictRequest(BaseModel):
    customer_ids: List[str] = Field(min_length=1, max_length=50)
    thread_prefix: str = "batch"


class BatchPredictResponse(BaseModel):
    total: int
    success_count: int
    error_count: int
    results: List[AnalyzeCustomerResponse]


class RunDetailResponse(BaseModel):
    run: Dict[str, Any]
    tool_calls: List[Dict[str, Any]]


class EvalSummaryResponse(BaseModel):
    metrics: Dict[str, Any]
    missing_files: List[str]

