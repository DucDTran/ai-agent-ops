from __future__ import annotations

from operator import add
from typing import Any, Dict, List, Optional, TypedDict

from typing_extensions import Annotated


class AgentState(TypedDict, total=False):
    customer_id: str
    run_id: str
    messages: Annotated[List, add]
    tool_call_count: int
    previous_interventions: List[Dict]
    final_recommendations: Optional[List[Dict]]
    retention_strategy: Optional[str]
    cited_doc_ids: List[str]
    draft_email: Optional[Dict[str, Any]]
    error: Optional[str]
    error_code: Optional[str]
