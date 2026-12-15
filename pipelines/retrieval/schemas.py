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


class PoolAuditRow(BaseModel):
    query_id: str
    query: str
    chunk_id: str
    document_id: str
    page: int
    section: Optional[str] = None
    dataset_version: str
    text: str
    found_by: Literal["vector", "keyword", "vector+keyword"]
    vector_rank: Optional[int] = None
    vector_score: Optional[float] = None
    keyword_rank: Optional[int] = None
    keyword_score: Optional[float] = None


class PoolSummary(BaseModel):
    run_id: str
    experiment_id: str
    created_at: str
    dataset_version: str
    top_k: int
    vector_model_id: str
    keyword_model_id: str
    shuffle_seed: int
    total_queries: int
    total_pool_pairs: int
    vector_only_pairs: int
    keyword_only_pairs: int
    overlap_pairs: int
    overlap_rate: float
    annotation_csv_path: str
    audit_csv_path: str
    vector_outputs_path: str
    keyword_outputs_path: str
