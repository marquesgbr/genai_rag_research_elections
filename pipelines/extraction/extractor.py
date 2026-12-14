from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import random
import threading
import time
from typing import Any, Literal

import polars as pl
from agno.agent import Agent
from pydantic import ValidationError

from pipelines.extraction.prompts import DEFAULT_PROMPT_VERSION, get_prompt
from pipelines.extraction.schemas import (
    PROPOSALS_PARQUET_COLUMNS,
    SCHEMA_VERSION,
    ExtractionPrediction,
    ExtractionRunLog,
    ProposalDatasetRow,
    ProposalSchema,
    build_prediction,
    build_proposal_row,
)
from shared.artifacts import (
    FailureRecord,
    append_jsonl,
    generate_run_id,
    load_processed_chunk_ids,
    utc_now_iso,
    write_json,
)
from shared.config import GEMINI_API_KEY, GEMINI_MODEL_ID, LLM_PROVIDER
from shared.llm import build_llm_model
from shared.silver import load_silver_dataset

TRANSIENT_ERROR_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "rate limit",
    "resource_exhausted",
    "resource exhausted",
    "quota",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "connection reset",
    "connection aborted",
)


class InvalidModelOutputError(Exception):
    """Indica que o modelo respondeu, mas fora do ProposalSchema esperado."""

    def __init__(self, message: str, raw_output: str | None = None) -> None:
        super().__init__(message)
        self.raw_output = raw_output


@dataclass
class _ChunkResult:
    chunk: dict[str, Any]
    status: Literal["ok", "invalid_output", "api_error"]
    proposal: ProposalSchema | None = None
    error_reason: str | None = None
    raw_output: str | None = None


def _is_transient_error(error: Exception) -> bool:
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    msg = str(error).lower()
    return any(marker in msg for marker in TRANSIENT_ERROR_MARKERS)


def build_extraction_agent(
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    model_id: str | None = None,
    provider: str | str = LLM_PROVIDER,
) -> Agent:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY não foi definida no ambiente.")

    resolved_model_id = model_id or GEMINI_MODEL_ID
    if not resolved_model_id:
        raise ValueError("GEMINI_MODEL_ID não foi definida no ambiente.")

    prompt = get_prompt(prompt_version)
    return Agent(
        model=build_llm_model(provider=provider, model_id=resolved_model_id),
        output_schema=ProposalSchema,
        structured_outputs=True,
        description=prompt.description,
        instructions=prompt.instructions,
    )


def extract_proposal(agent: Agent, text: str) -> ProposalSchema:
    """Executa uma chamada ao agente e valida estritamente contra ProposalSchema."""
    response = agent.run(text)
    content = getattr(response, "content", None)

    if isinstance(content, ProposalSchema):
        return content

    data = getattr(response, "data", None)
    if isinstance(data, ProposalSchema):
        return data

    # Detecta erro serializado de API retornado como string/dict pelo wrapper
    if isinstance(content, str):
        stripped = content.strip()
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and "error" in parsed:
            raise RuntimeError(f"Erro retornado pela API Gemini: {stripped}")

    raw_preview = repr(content)[:500] if content is not None else None
    raise InvalidModelOutputError(
        f"Agente retornou tipo inesperado ({type(content).__name__}) em vez de ProposalSchema.",
        raw_output=raw_preview,
    )


def _extract_with_retry(
    agent: Agent,
    chunk: dict[str, Any],
    *,
    max_retries: int,
    base_delay: float,
) -> _ChunkResult:
    attempt = 0
    while True:
        try:
            proposal = extract_proposal(agent, str(chunk["text"]))
            return _ChunkResult(chunk=chunk, status="ok", proposal=proposal)
        except InvalidModelOutputError as err:
            return _ChunkResult(
                chunk=chunk,
                status="invalid_output",
                error_reason=str(err),
                raw_output=err.raw_output,
            )
        except ValidationError as err:
            return _ChunkResult(
                chunk=chunk,
                status="invalid_output",
                error_reason=f"Falha de validação Pydantic: {err}",
            )
        except Exception as err:
            if attempt < max_retries and _is_transient_error(err):
                delay = base_delay * (2**attempt) + random.uniform(0.0, 0.5)
                time.sleep(delay)
                attempt += 1
                continue
            return _ChunkResult(
                chunk=chunk,
                status="api_error",
                error_reason=f"{type(err).__name__}: {err}",
            )


def upsert_proposals_parquet(
    rows: list[ProposalDatasetRow], output_path: Path
) -> Path:
    """Atualiza propostas válidas no Parquet mantendo unicidade por (dataset_version, chunk_id)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        if not output_path.exists():
            empty_df = pl.DataFrame(
                {col: [] for col in PROPOSALS_PARQUET_COLUMNS}
            )
            empty_df.write_parquet(output_path)
        return output_path

    new_df = pl.DataFrame([row.model_dump() for row in rows]).select(
        PROPOSALS_PARQUET_COLUMNS
    )

    if output_path.exists():
        existing_df = pl.read_parquet(output_path)
        if existing_df.height > 0:
            existing_df = existing_df.select(PROPOSALS_PARQUET_COLUMNS)
            new_df = pl.concat([existing_df, new_df], how="vertical_relaxed")

    new_df = new_df.select(PROPOSALS_PARQUET_COLUMNS).unique(
        subset=["dataset_version", "chunk_id"], keep="last", maintain_order=True
    )
    new_df.write_parquet(output_path)
    return output_path


def process_dataset(
    input_path: str | Path,
    output_dir: str | Path = "data/outputs/extraction",
    *,
    run_id: str | None = None,
    experiment_id: str = "E2",
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    model_id: str | None = None,
    limit: int | None = None,
    max_workers: int = 5,
    max_retries: int = 3,
    retry_base_delay: float = 1.5,
    resume: bool = False,
) -> ExtractionRunLog:
    if max_workers < 1:
        raise ValueError("max_workers deve ser maior que zero.")
    if max_retries < 0:
        raise ValueError("max_retries deve ser maior ou igual a zero.")

    resolved_model_id = model_id or GEMINI_MODEL_ID
    if not resolved_model_id:
        raise ValueError("GEMINI_MODEL_ID não foi definida no ambiente.")
    get_prompt(prompt_version)  # falha rápido se prompt_version não existir

    df_silver = load_silver_dataset(input_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("O limite deve ser maior que zero.")
        df_silver = df_silver.head(limit)

    if df_silver.height == 0:
        raise ValueError("O dataset não contém chunks para processar.")

    versions = sorted(df_silver["dataset_version"].unique().to_list())
    dataset_version_label = (
        str(versions[0]) if len(versions) == 1 else ",".join(map(str, versions))
    )

    resolved_run_id = run_id or generate_run_id("ext")
    out_dir = Path(output_dir)
    predictions_path = out_dir / "predictions.jsonl"
    failures_path = out_dir / "failures.jsonl"
    proposals_parquet_path = out_dir / "proposals.parquet"
    run_log_path = out_dir / "logs" / f"{resolved_run_id}.json"

    total_in_input = df_silver.height
    chunks = list(df_silver.iter_rows(named=True))

    skipped_resume = 0
    if resume:
        processed_keys = load_processed_chunk_ids(
            predictions_path,
            model_id=resolved_model_id,
            prompt_version=prompt_version,
            schema_version=SCHEMA_VERSION,
        )
        pending_chunks = [
            c
            for c in chunks
            if (str(c["dataset_version"]), str(c["chunk_id"])) not in processed_keys
        ]
        skipped_resume = len(chunks) - len(pending_chunks)
        chunks = pending_chunks

    started_at = utc_now_iso()
    t0 = time.perf_counter()

    valid_outputs = 0
    invalid_outputs = 0
    api_failures = 0
    chunks_without_proposal = 0
    proposal_rows: list[ProposalDatasetRow] = []

    thread_local = threading.local()

    def _get_thread_agent() -> Agent:
        if not hasattr(thread_local, "agent"):
            thread_local.agent = build_extraction_agent(
                prompt_version=prompt_version,
                model_id=resolved_model_id,
            )
        return thread_local.agent

    def _worker(chunk_dict: dict[str, Any]) -> _ChunkResult:
        return _extract_with_retry(
            _get_thread_agent(),
            chunk_dict,
            max_retries=max_retries,
            base_delay=retry_base_delay,
        )

    if chunks:
        worker_count = min(max_workers, len(chunks))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(_worker, chunk) for chunk in chunks]
            for future in as_completed(futures):
                result = future.result()
                chunk = result.chunk

                if result.status == "ok" and result.proposal is not None:
                    valid_outputs += 1
                    prediction: ExtractionPrediction = build_prediction(
                        chunk,
                        result.proposal,
                        run_id=resolved_run_id,
                        experiment_id=experiment_id,
                        model_id=resolved_model_id,
                        prompt_version=prompt_version,
                        schema_version=SCHEMA_VERSION,
                    )
                    append_jsonl(predictions_path, prediction)

                    if result.proposal.is_proposal == "sim":
                        proposal_rows.append(
                            build_proposal_row(
                                chunk,
                                result.proposal,
                                run_id=resolved_run_id,
                                experiment_id=experiment_id,
                                model_id=resolved_model_id,
                                prompt_version=prompt_version,
                                schema_version=SCHEMA_VERSION,
                            )
                        )
                    else:
                        chunks_without_proposal += 1
                        append_jsonl(
                            failures_path,
                            FailureRecord(
                                run_id=resolved_run_id,
                                experiment_id=experiment_id,
                                task="structured_extraction",
                                chunk_id=str(chunk["chunk_id"]),
                                document_id=str(chunk["document_id"]),
                                page=int(chunk["page"]),
                                dataset_version=str(chunk["dataset_version"]),
                                error_type="no_proposal",
                                reason="Chunk classificado como is_proposal='nao'.",
                                timestamp=utc_now_iso(),
                            ),
                        )
                else:
                    if result.status == "invalid_output":
                        invalid_outputs += 1
                    else:
                        api_failures += 1

                    append_jsonl(
                        failures_path,
                        FailureRecord(
                            run_id=resolved_run_id,
                            experiment_id=experiment_id,
                            task="structured_extraction",
                            chunk_id=str(chunk["chunk_id"]),
                            document_id=str(chunk["document_id"]),
                            page=int(chunk["page"]),
                            dataset_version=str(chunk["dataset_version"]),
                            error_type=result.status,
                            reason=result.error_reason or "Erro desconhecido.",
                            timestamp=utc_now_iso(),
                            raw_output=result.raw_output,
                        ),
                    )

    upsert_proposals_parquet(proposal_rows, proposals_parquet_path)

    finished_at = utc_now_iso()
    duration_seconds = round(time.perf_counter() - t0, 3)
    chunks_processed = len(chunks)
    valid_output_rate = (
        round(valid_outputs / chunks_processed, 4) if chunks_processed > 0 else 1.0
    )

    run_log = ExtractionRunLog(
        run_id=resolved_run_id,
        experiment_id=experiment_id,
        model_id=resolved_model_id,
        prompt_version=prompt_version,
        schema_version=SCHEMA_VERSION,
        dataset_version=dataset_version_label,
        input_path=str(input_path),
        predictions_path=str(predictions_path),
        proposals_parquet_path=str(proposals_parquet_path),
        failures_path=str(failures_path),
        started_at=started_at,
        finished_at=finished_at,
        duration_seconds=duration_seconds,
        max_workers=max_workers,
        resume=resume,
        chunks_total_in_input=total_in_input,
        chunks_skipped_resume=skipped_resume,
        chunks_processed=chunks_processed,
        valid_outputs=valid_outputs,
        invalid_outputs=invalid_outputs,
        api_failures=api_failures,
        chunks_without_proposal=chunks_without_proposal,
        proposals_extracted=len(proposal_rows),
        valid_output_rate=valid_output_rate,
    )
    write_json(run_log_path, run_log)
    return run_log
