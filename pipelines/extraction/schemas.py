from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from shared.config import SILVER_DATASET_COLUMNS

SCHEMA_VERSION = "v0.1"

PROPOSALS_PARQUET_COLUMNS = (
    SILVER_DATASET_COLUMNS
    + [
        "run_id",
        "experiment_id",
        "model_id",
        "prompt_version",
        "schema_version",
        "is_proposal",
        "theme",
        "objective",
        "proposed_action",
        "target_population",
        "quantitative_target",
        "deadline",
    ]
)


class ProposalSchema(BaseModel):
    # Campo fechado/categórico
    is_proposal: Literal["sim", "nao"] = Field(
        description=(
            "Obrigatório. Indica se o trecho contém uma proposta política. "
            "Retorne exatamente 'sim' ou 'nao'."
        )
    )
    # Campo categórico/temático
    theme: str = Field(
        description="Obrigatório. O tema geral do trecho (ex: saúde, educação, segurança)."
    )
    # Campos de texto livre
    objective: Optional[str] = Field(
        default=None,
        description="O que se quer alcançar com a ação. Retorne null se ausente.",
    )
    proposed_action: Optional[str] = Field(
        default=None,
        description="A ação concreta proposta. Retorne null se ausente.",
    )
    target_population: Optional[str] = Field(
        default=None,
        description="O público atingido. Retorne null se não houver citação explícita.",
    )
    # Campos numéricos / prazo
    quantitative_target: Optional[str] = Field(
        default=None,
        description="Metas numéricas explícitas. Retorne null se não houver citação explícita.",
    )
    deadline: Optional[str] = Field(
        default=None,
        description="Prazos explícitos. Retorne null se não houver citação explícita.",
    )


class ExtractionPrediction(BaseModel):
    """Envelope alinhado ao contrato de predictions de EV-2 (seção 6.2)."""

    input_id: str
    run_id: str
    experiment_id: str
    task: Literal["structured_extraction"] = "structured_extraction"
    model_id: str
    prompt_version: str
    schema_version: str
    dataset_version: str
    chunk_id: str
    document_id: str
    page: int
    output: ProposalSchema


class ProposalDatasetRow(BaseModel):
    """Linha do Proposal Dataset (Parquet) com provenance completo da Silver."""

    chunk_id: str
    document_id: str
    page: int
    section: Optional[str] = None
    chunk_index: int
    text: str
    n_chars: int
    dataset_version: str
    run_id: str
    experiment_id: str
    model_id: str
    prompt_version: str
    schema_version: str
    is_proposal: Literal["sim", "nao"]
    theme: str
    objective: Optional[str] = None
    proposed_action: Optional[str] = None
    target_population: Optional[str] = None
    quantitative_target: Optional[str] = None
    deadline: Optional[str] = None


class ExtractionRunLog(BaseModel):
    """Log de execução por run (seção 6.5)."""

    run_id: str
    experiment_id: str
    task: Literal["structured_extraction"] = "structured_extraction"
    model_id: str
    prompt_version: str
    schema_version: str
    dataset_version: str
    input_path: str
    predictions_path: str
    proposals_parquet_path: str
    failures_path: str
    started_at: str
    finished_at: str
    duration_seconds: float
    max_workers: int
    resume: bool
    chunks_total_in_input: int
    chunks_skipped_resume: int
    chunks_processed: int
    valid_outputs: int
    invalid_outputs: int
    api_failures: int
    chunks_without_proposal: int
    proposals_extracted: int
    valid_output_rate: float


def build_prediction(
    chunk: dict[str, Any],
    proposal: ProposalSchema,
    *,
    run_id: str,
    experiment_id: str,
    model_id: str,
    prompt_version: str,
    schema_version: str = SCHEMA_VERSION,
) -> ExtractionPrediction:
    """Monta o envelope copiando provenance diretamente do chunk Silver."""
    return ExtractionPrediction(
        input_id=str(chunk["chunk_id"]),
        run_id=run_id,
        experiment_id=experiment_id,
        model_id=model_id,
        prompt_version=prompt_version,
        schema_version=schema_version,
        dataset_version=str(chunk["dataset_version"]),
        chunk_id=str(chunk["chunk_id"]),
        document_id=str(chunk["document_id"]),
        page=int(chunk["page"]),
        output=proposal,
    )


def build_proposal_row(
    chunk: dict[str, Any],
    proposal: ProposalSchema,
    *,
    run_id: str,
    experiment_id: str,
    model_id: str,
    prompt_version: str,
    schema_version: str = SCHEMA_VERSION,
) -> ProposalDatasetRow:
    """Combina provenance Silver + metadados da run + saída validada do LLM."""
    silver_chunk = {col: chunk[col] for col in SILVER_DATASET_COLUMNS}
    return ProposalDatasetRow(
        **silver_chunk,
        run_id=run_id,
        experiment_id=experiment_id,
        model_id=model_id,
        prompt_version=prompt_version,
        schema_version=schema_version,
        **proposal.model_dump(),
    )
