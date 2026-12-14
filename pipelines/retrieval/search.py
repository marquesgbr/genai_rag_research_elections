from contextlib import nullcontext
from typing import Literal

import psycopg
from sentence_transformers import SentenceTransformer

from pipelines.retrieval.db import get_connection
from pipelines.retrieval.schemas import RetrievalOutput, RetrievedChunk
from shared.config import EMBEDDING_MODEL_NAME

KEYWORD_MODEL_ID = "postgres_fts_portuguese"


def _rows_to_chunks(rows: list[tuple]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=row[0],
            document_id=row[1],
            page=int(row[2]),
            section=row[3],
            text=row[4],
            dataset_version=row[5],
            score=round(float(row[6]), 6),
        )
        for row in rows
    ]


def search_vector(
    model: SentenceTransformer,
    query_text: str,
    top_k: int = 5,
    dataset_version: str | None = None,
    conn: psycopg.Connection | None = None,
) -> list[RetrievedChunk]:
    embedding = model.encode(
        query_text, normalize_embeddings=True
    ).tolist()

    where_clause = "WHERE dataset_version = %s" if dataset_version else ""
    query = f"""
        SELECT
            chunk_id,
            document_id,
            page,
            section,
            text,
            dataset_version,
            1 - (embedding <=> %s::vector) AS score
        FROM chunks
        {where_clause}
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s;
    """
    params: tuple = (
        (embedding, dataset_version, embedding, top_k)
        if dataset_version
        else (embedding, embedding, top_k)
    )

    conn_ctx = nullcontext(conn) if conn is not None else get_connection()
    with conn_ctx as active_conn:
        with active_conn.cursor() as cursor:
            cursor.execute(query, params)
            return _rows_to_chunks(cursor.fetchall())


def search_keyword(
    query_text: str,
    top_k: int = 5,
    dataset_version: str | None = None,
    conn: psycopg.Connection | None = None,
) -> list[RetrievedChunk]:
    version_filter = "AND c.dataset_version = %s" if dataset_version else ""
    query = f"""
        WITH q AS (
            SELECT replace(
                plainto_tsquery('portuguese', %s)::text,
                ' & ',
                ' | '
            )::tsquery AS tsq
        )
        SELECT
            c.chunk_id,
            c.document_id,
            c.page,
            c.section,
            c.text,
            c.dataset_version,
            ts_rank_cd(c.text_tsv, q.tsq, 32) AS score
        FROM chunks c, q
        WHERE numnode(q.tsq) > 0
          AND c.text_tsv @@ q.tsq
          {version_filter}
        ORDER BY score DESC, c.chunk_id ASC
        LIMIT %s;
    """
    params: tuple = (
        (query_text, dataset_version, top_k)
        if dataset_version
        else (query_text, top_k)
    )

    conn_ctx = nullcontext(conn) if conn is not None else get_connection()
    with conn_ctx as active_conn:
        with active_conn.cursor() as cursor:
            cursor.execute(query, params)
            return _rows_to_chunks(cursor.fetchall())


def run_retrieval(
    strategy: Literal["vector", "keyword"],
    query_id: str,
    query_text: str,
    run_id: str,
    experiment_id: str,
    top_k: int = 5,
    model: SentenceTransformer | None = None,
    dataset_version: str | None = None,
    conn: psycopg.Connection | None = None,
) -> tuple[RetrievalOutput, list[RetrievedChunk]]:
    if strategy == "vector":
        if model is None:
            raise ValueError("strategy='vector' exige um modelo de embedding.")
        chunks = search_vector(
            model=model,
            query_text=query_text,
            top_k=top_k,
            dataset_version=dataset_version,
            conn=conn,
        )
        model_id = EMBEDDING_MODEL_NAME
    elif strategy == "keyword":
        chunks = search_keyword(
            query_text=query_text,
            top_k=top_k,
            dataset_version=dataset_version,
            conn=conn,
        )
        model_id = KEYWORD_MODEL_ID
    else:
        raise ValueError(f"Estratégia não suportada: {strategy}")

    resolved_version = (
        dataset_version
        or (chunks[0].dataset_version if chunks else "unknown")
    )

    output = RetrievalOutput(
        query_id=query_id,
        run_id=run_id,
        experiment_id=experiment_id,
        retrieval_strategy=strategy,
        top_k=top_k,
        retrieved_chunk_ids=[c.chunk_id for c in chunks],
        retrieval_scores=[c.score for c in chunks],
        model_id=model_id,
        dataset_version=resolved_version,
    )
    return output, chunks


def show_results(results: list[RetrievedChunk]) -> None:
    if not results:
        print("Nenhum chunk retornado.\n")
        return

    for i, item in enumerate(results, start=1):
        print(
            f"{i}. {item.chunk_id} ({item.document_id} | {item.dataset_version}) "
            f"| score: {item.score:.4f} | página: {item.page} | seção: {item.section}"
        )
        print(f"   {item.text}\n")
