from typing import Literal, Optional

from pydantic import BaseModel, Field

from pipelines.retrieval.schemas import RetrievalStrategy

SCHEMA_VERSION = "v0.1"

RelationLabel = Literal[
    "não relacionada",
    "redundante",
    "complementar",
    "potencialmente incongruente",
    "contraditória",
    "indeterminada",
]


class Evidence(BaseModel):
    """Evidência rastreável copiada diretamente da tabela chunks (nunca gerada pelo LLM)."""

    chunk_id: str
    document_id: str
    page: int
    dataset_version: str
    text: str


class LLMRelationOutput(BaseModel):
    """Saída estruturada solicitada ao LLM antes do grounding de evidências."""

    label: RelationLabel = Field(
        description=(
            "Classificação semântica da relação entre o trecho A e o trecho B. "
            "Use exatamente uma das classes do vocabulário fechado."
        )
    )
    rationale: str = Field(
        description=(
            "Justificativa curta e objetiva baseada estritamente nos trechos fornecidos."
        )
    )
    evidence_chunk_ids: list[str] = Field(
        min_length=1,
        description=(
            "Lista não vazia com os chunk_id exatos fornecidos no contexto que "
            "sustentam a classificação."
        ),
    )


class RelationPrediction(BaseModel):
    """Envelope de saída alinhado às seções 7.7 e 7.8 (E3.2)."""

    input_id: str
    run_id: str
    experiment_id: str
    task: Literal["relation_classification"] = "relation_classification"
    use_rag: bool
    retrieval_strategy: Optional[RetrievalStrategy] = None
    top_k: int = 0
    pair: list[str] = Field(min_length=2, max_length=2)
    context_chunk_ids: list[str]
    label: RelationLabel
    rationale: str
    evidence: list[Evidence] = Field(min_length=1)
    model_id: str
    prompt_version: str
    schema_version: str
    dataset_version: str


class RagRunLog(BaseModel):
    """Log de execução por run para auditoria e reprodutibilidade."""

    run_id: str
    experiment_id: str
    task: Literal["relation_classification"] = "relation_classification"
    use_rag: bool
    retrieval_strategy: Optional[RetrievalStrategy] = None
    top_k: int
    model_id: str
    prompt_version: str
    schema_version: str
    dataset_version: str
    predictions_path: str
    failures_path: str
    started_at: str
    finished_at: str
    duration_seconds: float
    max_workers: int
    resume: bool
    pairs_total_in_input: int
    pairs_skipped_resume: int
    pairs_processed: int
    valid_outputs: int
    invalid_outputs: int
    api_failures: int
    valid_output_rate: float
