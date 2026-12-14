from contextlib import nullcontext

import psycopg
from sentence_transformers import SentenceTransformer

from pipelines.retrieval.db import get_connection


def search_similar_texts(
    model: SentenceTransformer,
    query_text: str,
    top_k: int = 3,
    dataset_version: str | None = None,
    conn: psycopg.Connection | None = None,
) -> list[tuple]:
    embedding = model.encode(
        query_text, normalize_embeddings=True
    ).tolist()

    where_clause = "WHERE dataset_version = %s" if dataset_version else ""
    search_query = f"""
        SELECT
            chunk_id,
            document_id,
            page,
            section,
            text,
            dataset_version,
            1 - (embedding <=> %s::vector) AS similarity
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
            cursor.execute(search_query, params)
            return cursor.fetchall()


def show_results(results: list[tuple]) -> None:
    for i, row in enumerate(results, start=1):
        (
            chunk_id,
            document_id,
            page,
            section,
            text,
            dataset_version,
            similarity,
        ) = row
        print(
            f"{i}. {chunk_id} ({document_id} | {dataset_version}) "
            f"| score: {similarity:.2f} | página: {page} | seção: {section}"
        )
        print(f"   {text}\n")
