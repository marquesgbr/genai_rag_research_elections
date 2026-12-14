from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import random
import threading
import time
from typing import Any, Literal

from agno.agent import Agent
from agno.models.google import Gemini
import psycopg
from pydantic import ValidationError
from sentence_transformers import SentenceTransformer

from pipelines.rag.prompts import (
    DEFAULT_PROMPT_VERSION,
    build_classification_input,
    get_prompt,
)
from pipelines.rag.schemas import (
    SCHEMA_VERSION,
    Evidence,
    LLMRelationOutput,
    RagRunLog,
    RelationPrediction,
)
from pipelines.retrieval.db import get_connection
from pipelines.retrieval.ingest import instantiate_model
from pipelines.retrieval.schemas import RetrievalStrategy, RetrievedChunk
from pipelines.retrieval.search import search_keyword, search_vector
from shared.artifacts import (
    FailureRecord,
    append_jsonl,
    generate_run_id,
    utc_now_iso,
    write_json,
)
from shared.config import (
    EMBEDDING_MODEL_LOCAL_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL_ID,
)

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


class InvalidRagOutputError(Exception):
    """Indica saída fora do schema ou sem evidência rastreável."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "invalid_output",
        raw_output: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.raw_output = raw_output


@dataclass(frozen=True)
class PairJob:
    input_id: str
    chunk_a: RetrievedChunk
    chunk_b: RetrievedChunk
    extra_context: list[RetrievedChunk]


@dataclass
class _PairResult:
    job: PairJob
    status: Literal["ok", "invalid_output", "api_error"]
    llm_output: LLMRelationOutput | None = None
    evidences: list[Evidence] | None = None
    error_type: str | None = None
    error_reason: str | None = None
    raw_output: str | None = None


def _is_transient_error(error: Exception) -> bool:
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    msg = str(error).lower()
    return any(marker in msg for marker in TRANSIENT_ERROR_MARKERS)


def fetch_chunks_by_ids(
    chunk_ids: list[str],
    *,
    dataset_version: str | None = None,
    conn: psycopg.Connection | None = None,
) -> dict[str, RetrievedChunk]:
    """Carrega chunks reais do PostgreSQL preservando provenance."""
    unique_ids = list(dict.fromkeys(chunk_ids))
    if not unique_ids:
        return {}

    version_filter = "AND dataset_version = %s" if dataset_version else ""
    query = f"""
        SELECT
            chunk_id,
            document_id,
            page,
            section,
            text,
            dataset_version
        FROM chunks
        WHERE chunk_id = ANY(%s)
        {version_filter}
        ORDER BY dataset_version DESC;
    """
    params: tuple = (
        (unique_ids, dataset_version) if dataset_version else (unique_ids,)
    )

    own_conn = conn is None
    active_conn = get_connection() if own_conn else conn
    try:
        with active_conn.cursor() as cursor:
            cursor.execute(query, params)
            rows = cursor.fetchall()
    finally:
        if own_conn:
            active_conn.close()

    found: dict[str, RetrievedChunk] = {}
    for row in rows:
        cid = str(row[0])
        if cid not in found:
            found[cid] = RetrievedChunk(
                chunk_id=cid,
                document_id=str(row[1]),
                page=int(row[2]),
                section=row[3],
                text=str(row[4]),
                dataset_version=str(row[5]),
                score=1.0,
            )
    return found


def retrieve_related_chunks(
    query_text: str,
    *,
    strategy: Literal["vector", "keyword"],
    top_k: int,
    exclude_chunk_ids: set[str],
    model: SentenceTransformer | None = None,
    dataset_version: str | None = None,
    conn: psycopg.Connection | None = None,
) -> list[RetrievedChunk]:
    """Busca Top-K chunks excluindo IDs já presentes no par/âncora."""
    fetch_k = top_k + len(exclude_chunk_ids)
    if strategy == "vector":
        if model is None:
            raise ValueError("strategy='vector' exige modelo de embedding carregado.")
        candidates = search_vector(
            model=model,
            query_text=query_text,
            top_k=fetch_k,
            dataset_version=dataset_version,
            conn=conn,
        )
    elif strategy == "keyword":
        candidates = search_keyword(
            query_text=query_text,
            top_k=fetch_k,
            dataset_version=dataset_version,
            conn=conn,
        )
    else:
        raise ValueError(f"Estratégia não suportada no RAG: {strategy}")

    filtered = [c for c in candidates if c.chunk_id not in exclude_chunk_ids]
    return filtered[:top_k]


def build_rag_agent(
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    model_id: str | None = None,
) -> Agent:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY não foi definida no ambiente.")

    resolved_model_id = model_id or GEMINI_MODEL_ID
    if not resolved_model_id:
        raise ValueError("GEMINI_MODEL_ID não foi definida no ambiente.")

    prompt = get_prompt(prompt_version)
    return Agent(
        model=Gemini(id=resolved_model_id, api_key=GEMINI_API_KEY),
        output_schema=LLMRelationOutput,
        structured_outputs=True,
        description=prompt.description,
        instructions=prompt.instructions,
    )


def ground_evidences(
    evidence_chunk_ids: list[str],
    allowed_chunks: dict[str, RetrievedChunk],
) -> list[Evidence]:
    """Valida que todas as citações existem no contexto e copia provenance real."""
    cleaned_ids = [cid.strip() for cid in evidence_chunk_ids if cid and cid.strip()]
    if not cleaned_ids:
        raise InvalidRagOutputError(
            "Classificação retornada sem nenhuma evidência.",
            error_type="missing_evidence",
        )

    unknown_ids = [cid for cid in cleaned_ids if cid not in allowed_chunks]
    if unknown_ids:
        raise InvalidRagOutputError(
            f"LLM citou chunk_id(s) ausentes do contexto: {', '.join(unknown_ids)}.",
            error_type="ungrounded_evidence",
            raw_output=json.dumps(cleaned_ids, ensure_ascii=False),
        )

    evidences: list[Evidence] = []
    for cid in dict.fromkeys(cleaned_ids):
        chunk = allowed_chunks[cid]
        evidences.append(
            Evidence(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                page=chunk.page,
                dataset_version=chunk.dataset_version,
                text=chunk.text,
            )
        )
    return evidences


def classify_pair(
    agent: Agent,
    job: PairJob,
) -> tuple[LLMRelationOutput, list[Evidence]]:
    allowed_chunks: dict[str, RetrievedChunk] = {
        job.chunk_a.chunk_id: job.chunk_a,
        job.chunk_b.chunk_id: job.chunk_b,
        **{ctx.chunk_id: ctx for ctx in job.extra_context},
    }
    prompt_text = build_classification_input(
        job.chunk_a, job.chunk_b, job.extra_context
    )

    response = agent.run(prompt_text)
    content = getattr(response, "content", None)
    if not isinstance(content, LLMRelationOutput):
        data = getattr(response, "data", None)
        content = data if isinstance(data, LLMRelationOutput) else content

    if not isinstance(content, LLMRelationOutput):
        if isinstance(content, str):
            stripped = content.strip()
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and "error" in parsed:
                raise RuntimeError(f"Erro retornado pela API Gemini: {stripped}")

        raise InvalidRagOutputError(
            f"Agente retornou tipo inesperado ({type(content).__name__}) em vez de LLMRelationOutput.",
            error_type="invalid_output",
            raw_output=repr(content)[:500] if content is not None else None,
        )

    evidences = ground_evidences(content.evidence_chunk_ids, allowed_chunks)
    return content, evidences


def _classify_with_retry(
    agent: Agent,
    job: PairJob,
    *,
    max_retries: int,
    base_delay: float,
    request_delay: float,
) -> _PairResult:
    if request_delay > 0:
        time.sleep(request_delay)

    attempt = 0
    while True:
        try:
            llm_output, evidences = classify_pair(agent, job)
            return _PairResult(
                job=job,
                status="ok",
                llm_output=llm_output,
                evidences=evidences,
            )
        except InvalidRagOutputError as err:
            return _PairResult(
                job=job,
                status="invalid_output",
                error_type=err.error_type,
                error_reason=str(err),
                raw_output=err.raw_output,
            )
        except ValidationError as err:
            return _PairResult(
                job=job,
                status="invalid_output",
                error_type="validation_error",
                error_reason=f"Falha de validação Pydantic: {err}",
            )
        except Exception as err:
            if attempt < max_retries and _is_transient_error(err):
                delay = base_delay * (2**attempt) + random.uniform(0.0, 0.5)
                time.sleep(delay)
                attempt += 1
                continue
            return _PairResult(
                job=job,
                status="api_error",
                error_type="api_error",
                error_reason=f"{type(err).__name__}: {err}",
            )


def _load_processed_rag_inputs(
    jsonl_path: Path,
    *,
    model_id: str,
    prompt_version: str,
    schema_version: str,
    use_rag: bool,
    retrieval_strategy: RetrievalStrategy | None,
) -> set[str]:
    if not jsonl_path.exists():
        return set()

    processed: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as fp:
        for raw_line in fp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (
                item.get("model_id") == model_id
                and item.get("prompt_version") == prompt_version
                and item.get("schema_version") == schema_version
                and item.get("use_rag") is use_rag
                and item.get("retrieval_strategy") == retrieval_strategy
            ):
                iid = item.get("input_id")
                if iid:
                    processed.add(str(iid))
    return processed


def build_jobs_from_pairs(
    pair_specs: list[dict[str, str]],
    *,
    use_rag: bool,
    strategy: Literal["vector", "keyword"],
    top_k: int,
    dataset_version: str | None = None,
    model: SentenceTransformer | None = None,
) -> list[PairJob]:
    """Prepara jobs para pares explícitos [A, B], com ou sem contexto RAG adicional."""
    all_ids = [
        cid
        for spec in pair_specs
        for cid in (spec["chunk_id_a"], spec["chunk_id_b"])
    ]
    with get_connection() as conn:
        chunk_map = fetch_chunks_by_ids(
            all_ids, dataset_version=dataset_version, conn=conn
        )

        missing = [cid for cid in dict.fromkeys(all_ids) if cid not in chunk_map]
        if missing:
            raise ValueError(
                "Chunks não encontrados na tabela 'chunks' do Postgres: "
                + ", ".join(missing)
            )

        jobs: list[PairJob] = []
        for idx, spec in enumerate(pair_specs, start=1):
            chunk_a = chunk_map[spec["chunk_id_a"]]
            chunk_b = chunk_map[spec["chunk_id_b"]]
            input_id = spec.get("input_id") or f"pair_{idx:03d}"

            extra_context: list[RetrievedChunk] = []
            if use_rag and top_k > 0:
                combined_query = f"{chunk_a.text} {chunk_b.text}"
                extra_context = retrieve_related_chunks(
                    combined_query,
                    strategy=strategy,
                    top_k=top_k,
                    exclude_chunk_ids={chunk_a.chunk_id, chunk_b.chunk_id},
                    model=model,
                    dataset_version=dataset_version or chunk_a.dataset_version,
                    conn=conn,
                )

            jobs.append(
                PairJob(
                    input_id=input_id,
                    chunk_a=chunk_a,
                    chunk_b=chunk_b,
                    extra_context=extra_context,
                )
            )
    return jobs


def build_jobs_from_anchor(
    anchor_chunk_id: str,
    *,
    strategy: Literal["vector", "keyword"],
    top_k: int,
    dataset_version: str | None = None,
    model: SentenceTransformer | None = None,
) -> list[PairJob]:
    """Fluxo primeiro RAG (seção 7.7): chunk âncora -> Top-K recuperados -> pares [A, B_i]."""
    with get_connection() as conn:
        found = fetch_chunks_by_ids(
            [anchor_chunk_id], dataset_version=dataset_version, conn=conn
        )
        if anchor_chunk_id not in found:
            raise ValueError(
                f"Chunk âncora '{anchor_chunk_id}' não encontrado no Postgres."
            )

        anchor = found[anchor_chunk_id]
        retrieved = retrieve_related_chunks(
            anchor.text,
            strategy=strategy,
            top_k=top_k,
            exclude_chunk_ids={anchor.chunk_id},
            model=model,
            dataset_version=dataset_version or anchor.dataset_version,
            conn=conn,
        )

    jobs: list[PairJob] = []
    for rank, candidate in enumerate(retrieved, start=1):
        sibling_context = [c for c in retrieved if c.chunk_id != candidate.chunk_id]
        jobs.append(
            PairJob(
                input_id=f"{anchor.chunk_id}__top{rank}__{candidate.chunk_id}",
                chunk_a=anchor,
                chunk_b=candidate,
                extra_context=sibling_context,
            )
        )
    return jobs


def process_rag_jobs(
    jobs: list[PairJob],
    output_dir: str | Path = "data/outputs/rag",
    *,
    use_rag: bool = True,
    retrieval_strategy: RetrievalStrategy | None = "vector",
    top_k: int = 3,
    run_id: str | None = None,
    experiment_id: str = "E3.2",
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    model_id: str | None = None,
    max_workers: int = 1,
    max_retries: int = 3,
    retry_base_delay: float = 2.0,
    request_delay: float = 0.0,
    resume: bool = False,
) -> tuple[RagRunLog, list[RelationPrediction]]:
    if not jobs:
        raise ValueError("Nenhum par disponível para classificação.")
    if max_workers < 1:
        raise ValueError("max_workers deve ser maior que zero.")

    resolved_model_id = model_id or GEMINI_MODEL_ID
    if not resolved_model_id:
        raise ValueError("GEMINI_MODEL_ID não foi definida no ambiente.")
    get_prompt(prompt_version)

    effective_strategy = retrieval_strategy if use_rag else None
    effective_top_k = top_k if use_rag else 0

    versions = sorted({job.chunk_a.dataset_version for job in jobs})
    dataset_version_label = (
        versions[0] if len(versions) == 1 else ",".join(versions)
    )

    resolved_run_id = run_id or generate_run_id("rag" if use_rag else "norag")
    out_dir = Path(output_dir)
    predictions_path = out_dir / "predictions.jsonl"
    failures_path = out_dir / "failures.jsonl"
    run_log_path = out_dir / "logs" / f"{resolved_run_id}.json"

    total_in_input = len(jobs)
    skipped_resume = 0
    if resume:
        processed_ids = _load_processed_rag_inputs(
            predictions_path,
            model_id=resolved_model_id,
            prompt_version=prompt_version,
            schema_version=SCHEMA_VERSION,
            use_rag=use_rag,
            retrieval_strategy=effective_strategy,
        )
        pending_jobs = [j for j in jobs if j.input_id not in processed_ids]
        skipped_resume = len(jobs) - len(pending_jobs)
        jobs = pending_jobs

    started_at = utc_now_iso()
    t0 = time.perf_counter()

    valid_outputs = 0
    invalid_outputs = 0
    api_failures = 0
    predictions: list[RelationPrediction] = []

    thread_local = threading.local()

    def _get_thread_agent() -> Agent:
        if not hasattr(thread_local, "agent"):
            thread_local.agent = build_rag_agent(
                prompt_version=prompt_version,
                model_id=resolved_model_id,
            )
        return thread_local.agent

    def _worker(job: PairJob) -> _PairResult:
        return _classify_with_retry(
            _get_thread_agent(),
            job,
            max_retries=max_retries,
            base_delay=retry_base_delay,
            request_delay=request_delay,
        )

    if jobs:
        worker_count = min(max_workers, len(jobs))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(_worker, job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                job = result.job

                if (
                    result.status == "ok"
                    and result.llm_output is not None
                    and result.evidences is not None
                ):
                    valid_outputs += 1
                    context_ids = [
                        job.chunk_a.chunk_id,
                        job.chunk_b.chunk_id,
                        *[c.chunk_id for c in job.extra_context],
                    ]
                    prediction = RelationPrediction(
                        input_id=job.input_id,
                        run_id=resolved_run_id,
                        experiment_id=experiment_id,
                        use_rag=use_rag,
                        retrieval_strategy=effective_strategy,
                        top_k=effective_top_k,
                        pair=[job.chunk_a.chunk_id, job.chunk_b.chunk_id],
                        context_chunk_ids=context_ids,
                        label=result.llm_output.label,
                        rationale=result.llm_output.rationale,
                        evidence=result.evidences,
                        model_id=resolved_model_id,
                        prompt_version=prompt_version,
                        schema_version=SCHEMA_VERSION,
                        dataset_version=job.chunk_a.dataset_version,
                    )
                    append_jsonl(predictions_path, prediction)
                    predictions.append(prediction)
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
                            task="relation_classification",
                            chunk_id=f"{job.chunk_a.chunk_id}|{job.chunk_b.chunk_id}",
                            document_id=job.chunk_a.document_id,
                            page=job.chunk_a.page,
                            dataset_version=job.chunk_a.dataset_version,
                            error_type=result.error_type or result.status,
                            reason=result.error_reason or "Erro desconhecido.",
                            timestamp=utc_now_iso(),
                            raw_output=result.raw_output,
                        ),
                    )

    finished_at = utc_now_iso()
    duration_seconds = round(time.perf_counter() - t0, 3)
    pairs_processed = len(jobs)
    valid_output_rate = (
        round(valid_outputs / pairs_processed, 4) if pairs_processed > 0 else 1.0
    )

    run_log = RagRunLog(
        run_id=resolved_run_id,
        experiment_id=experiment_id,
        use_rag=use_rag,
        retrieval_strategy=effective_strategy,
        top_k=effective_top_k,
        model_id=resolved_model_id,
        prompt_version=prompt_version,
        schema_version=SCHEMA_VERSION,
        dataset_version=dataset_version_label,
        predictions_path=str(predictions_path),
        failures_path=str(failures_path),
        started_at=started_at,
        finished_at=finished_at,
        duration_seconds=duration_seconds,
        max_workers=max_workers,
        resume=resume,
        pairs_total_in_input=total_in_input,
        pairs_skipped_resume=skipped_resume,
        pairs_processed=pairs_processed,
        valid_outputs=valid_outputs,
        invalid_outputs=invalid_outputs,
        api_failures=api_failures,
        valid_output_rate=valid_output_rate,
    )
    write_json(run_log_path, run_log)
    return run_log, predictions


def load_embedding_if_needed(
    *, use_rag: bool, strategy: Literal["vector", "keyword"]
) -> SentenceTransformer | None:
    if use_rag and strategy == "vector":
        return instantiate_model(EMBEDDING_MODEL_LOCAL_PATH)
    return None
