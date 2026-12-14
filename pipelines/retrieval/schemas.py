from typing import Literal, Optional

from pydantic import BaseModel, Field


RetrievalStrategy = Literal["vector", "keyword", "hybrid"]


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    page: int
    section: Optional[str] = None
    text: str
    dataset_version: str
    score: float


class RetrievalOutput(BaseModel):
    query_id: str
    run_id: str
    experiment_id: str
    task: Literal["retrieval"] = "retrieval"
    retrieval_strategy: RetrievalStrategy
    top_k: int = Field(ge=1)
    retrieved_chunk_ids: list[str]
    retrieval_scores: list[float]
    model_id: str
    dataset_version: str
