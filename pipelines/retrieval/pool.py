import csv
from pathlib import Path
import random

import psycopg
from sentence_transformers import SentenceTransformer

from pipelines.retrieval.db import get_connection
from pipelines.retrieval.schemas import (
    PoolAuditRow,
    PoolSummary,
    RetrievalOutput,
    RetrievedChunk,
)
from pipelines.retrieval.search import KEYWORD_MODEL_ID, run_retrieval
from shared.artifacts import generate_run_id, utc_now_iso, write_json
from shared.config import EMBEDDING_MODEL_NAME

ANNOTATION_COLUMNS = [
    "query_id",
    "query",
    "chunk_id",
    "document_id",
    "page",
    "section",
    "dataset_version",
    "text",
    "relevance_label",
    "annotator_notes",
]

AUDIT_COLUMNS = [
    "query_id",
    "query",
    "chunk_id",
    "document_id",
    "page",
    "section",
    "dataset_version",
    "text",
    "found_by",
    "vector_rank",
    "vector_score",
    "keyword_rank",
    "keyword_score",
]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: Path, records: list[RetrievalOutput]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(rec.model_dump_json() for rec in records)
    path.write_text((content + "\n") if content else "", encoding="utf-8")


def generate_retrieval_pool(
    queries: list[dict[str, str]],
    output_dir: str | Path,
    *,
    model: SentenceTransformer,
    top_k: int = 5,
    dataset_version: str | None = None,
    run_id: str | None = None,
    experiment_id: str = "E3.1",
    shuffle_seed: int = 42,
    conn: psycopg.Connection | None = None,
) -> PoolSummary:
    if not queries:
        raise ValueError("A lista de queries para geração do pool está vazia.")
    if top_k < 1:
        raise ValueError("top_k deve ser maior que zero.")

    resolved_run_id = run_id or generate_run_id("pool")
    out_dir = Path(output_dir)

    vector_outputs: list[RetrievalOutput] = []
    keyword_outputs: list[RetrievalOutput] = []
    audit_rows: list[PoolAuditRow] = []
    annotation_rows: list[dict] = []
    seen_versions: set[str] = set()

    own_conn = conn is None
    active_conn = get_connection() if own_conn else conn

    try:
        for item in queries:
            qid = item["query_id"]
            qtext = item["query"]
            
            vector_run_id = f"{resolved_run_id}_vector"
            keyword_run_id = f"{resolved_run_id}_keyword"

            vec_out, vec_chunks = run_retrieval(
                strategy="vector",
                query_id=qid,
                query_text=qtext,
                run_id=vector_run_id,
                experiment_id=experiment_id,
                top_k=top_k,
                model=model,
                dataset_version=dataset_version,
                conn=active_conn,
            )

            kw_out, kw_chunks = run_retrieval(
                strategy="keyword",
                query_id=qid,
                query_text=qtext,
                run_id=keyword_run_id,
                experiment_id=experiment_id,
                top_k=top_k,
                model=None,
                dataset_version=dataset_version,
                conn=active_conn,
            )

            # Evita dataset_version='unknown' no keyword quando a query tiver 0 hits
            if kw_out.dataset_version == "unknown" and vec_out.dataset_version != "unknown":
                kw_out = kw_out.model_copy(
                    update={"dataset_version": vec_out.dataset_version}
                )

            vector_outputs.append(vec_out)
            keyword_outputs.append(kw_out)

            if vec_out.dataset_version != "unknown":
                seen_versions.add(vec_out.dataset_version)
            if kw_out.dataset_version != "unknown":
                seen_versions.add(kw_out.dataset_version)

            merged: dict[str, dict] = {}

            def _register(
                chunks: list[RetrievedChunk], strategy_name: str
            ) -> None:
                for rank, chunk in enumerate(chunks, start=1):
                    entry = merged.setdefault(
                        chunk.chunk_id,
                        {
                            "chunk": chunk,
                            "vector_rank": None,
                            "vector_score": None,
                            "keyword_rank": None,
                            "keyword_score": None,
                        },
                    )
                    entry[f"{strategy_name}_rank"] = rank
                    entry[f"{strategy_name}_score"] = chunk.score

            _register(vec_chunks, "vector")
            _register(kw_chunks, "keyword")

            query_audit_rows: list[PoolAuditRow] = []
            for entry in merged.values():
                chunk: RetrievedChunk = entry["chunk"]
                in_vec = entry["vector_rank"] is not None
                in_kw = entry["keyword_rank"] is not None
                if in_vec and in_kw:
                    found_by = "vector+keyword"
                elif in_vec:
                    found_by = "vector"
                else:
                    found_by = "keyword"

                query_audit_rows.append(
                    PoolAuditRow(
                        query_id=qid,
                        query=qtext,
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        page=chunk.page,
                        section=chunk.section,
                        dataset_version=chunk.dataset_version,
                        text=chunk.text,
                        found_by=found_by,
                        vector_rank=entry["vector_rank"],
                        vector_score=entry["vector_score"],
                        keyword_rank=entry["keyword_rank"],
                        keyword_score=entry["keyword_score"],
                    )
                )

            # Ordenação determinística na auditoria (overlap primeiro, depois melhor rank)
            query_audit_rows.sort(
                key=lambda r: (
                    0 if r.found_by == "vector+keyword" else 1,
                    min(
                        r.vector_rank if r.vector_rank is not None else 9999,
                        r.keyword_rank if r.keyword_rank is not None else 9999,
                    ),
                    r.chunk_id,
                )
            )
            audit_rows.extend(query_audit_rows)

            # Embaralhamento determinístico na planilha de EV-1 (cega estratégia e rank)
            blind_order = list(query_audit_rows)
            rng = random.Random(f"{shuffle_seed}:{qid}")
            rng.shuffle(blind_order)

            for row in blind_order:
                annotation_rows.append(
                    {
                        "query_id": row.query_id,
                        "query": row.query,
                        "chunk_id": row.chunk_id,
                        "document_id": row.document_id,
                        "page": row.page,
                        "section": row.section or "",
                        "dataset_version": row.dataset_version,
                        "text": row.text,
                        "relevance_label": "",
                        "annotator_notes": "",
                    }
                )
    finally:
        if own_conn:
            active_conn.close()

    vector_outputs_path = out_dir / "vector_outputs.jsonl"
    keyword_outputs_path = out_dir / "keyword_outputs.jsonl"
    annotation_csv_path = out_dir / "retrieval_pool_for_annotation.csv"
    audit_csv_path = out_dir / "retrieval_pool_audit.csv"
    summary_path = out_dir / "pool_summary.json"

    _write_jsonl(vector_outputs_path, vector_outputs)
    _write_jsonl(keyword_outputs_path, keyword_outputs)
    _write_csv(annotation_csv_path, ANNOTATION_COLUMNS, annotation_rows)
    _write_csv(
        audit_csv_path,
        AUDIT_COLUMNS,
        [row.model_dump() for row in audit_rows],
    )

    total_pairs = len(audit_rows)
    overlap_pairs = sum(1 for r in audit_rows if r.found_by == "vector+keyword")
    vector_only = sum(1 for r in audit_rows if r.found_by == "vector")
    keyword_only = sum(1 for r in audit_rows if r.found_by == "keyword")
    overlap_rate = round(overlap_pairs / total_pairs, 4) if total_pairs > 0 else 0.0

    resolved_version = (
        dataset_version
        or (",".join(sorted(seen_versions)) if seen_versions else "unknown")
    )

    summary = PoolSummary(
        run_id=resolved_run_id,
        experiment_id=experiment_id,
        created_at=utc_now_iso(),
        dataset_version=resolved_version,
        top_k=top_k,
        vector_model_id=EMBEDDING_MODEL_NAME,
        keyword_model_id=KEYWORD_MODEL_ID,
        shuffle_seed=shuffle_seed,
        total_queries=len(queries),
        total_pool_pairs=total_pairs,
        vector_only_pairs=vector_only,
        keyword_only_pairs=keyword_only,
        overlap_pairs=overlap_pairs,
        overlap_rate=overlap_rate,
        annotation_csv_path=annotation_csv_path.as_posix(),
        audit_csv_path=audit_csv_path.as_posix(),
        vector_outputs_path=vector_outputs_path.as_posix(),
        keyword_outputs_path=keyword_outputs_path.as_posix(),
    )
    write_json(summary_path, summary)
    return summary
