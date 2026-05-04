from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class Recommendation(BaseModel):
    item_code: str = Field(min_length=1)
    reason: str = Field(min_length=3)


class FinalOutput(BaseModel):
    strategy: str = Field(min_length=50)
    recommendations: List[Recommendation] = Field(min_length=3)
    cited_doc_ids: List[str] = Field(min_length=1)

