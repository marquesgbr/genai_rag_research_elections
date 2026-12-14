from pathlib import Path

from sentence_transformers import SentenceTransformer

from pipelines.retrieval.db import get_connection
from shared.config import EMBEDDING_MODEL_LOCAL_PATH, EMBEDDING_VECTOR_DIM
from shared.silver import load_silver_dataset

UPSERT_QUERY = """
INSERT INTO chunks (
    chunk_id,
    dataset_version,
    document_id,
    page,
    section,
    text,
    chunk_index,
    n_chars,
    embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (dataset_version, chunk_id) DO UPDATE SET
    document_id = EXCLUDED.document_id,
    page = EXCLUDED.page,
    section = EXCLUDED.section,
    text = EXCLUDED.text,
    chunk_index = EXCLUDED.chunk_index,
    n_chars = EXCLUDED.n_chars,
    embedding = EXCLUDED.embedding;
"""


def instantiate_model(
    model_path: str = EMBEDDING_MODEL_LOCAL_PATH,
) -> SentenceTransformer:
    return SentenceTransformer(model_path)


def ingest_dataset(
    file_path: str | Path = "data/mocks/silver_dataset.parquet",
    model: SentenceTransformer | None = None,
    batch_size: int = 256,
    encode_batch_size: int = 64,
) -> int:
    if batch_size < 1 or encode_batch_size < 1:
        raise ValueError(
            "batch_size e encode_batch_size devem ser maiores que zero."
        )

    df = load_silver_dataset(file_path)
    if df.height == 0:
        raise ValueError("O dataset não contém chunks para ingerir.")

    emb_model = model or instantiate_model()
    total_ingested = 0

    with get_connection() as conn:
        with conn.cursor() as cursor:
            for batch_df in df.iter_slices(n_rows=batch_size):
                texts = batch_df["text"].to_list()
                embeddings = emb_model.encode(
                    texts,
                    batch_size=encode_batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )

                if embeddings.shape[1] != EMBEDDING_VECTOR_DIM:
                    raise ValueError(
                        f"Dimensão do embedding ({embeddings.shape[1]}) difere de "
                        f"EMBEDDING_VECTOR_DIM ({EMBEDDING_VECTOR_DIM})."
                    )

                records = [
                    (
                        row["chunk_id"],
                        row["dataset_version"],
                        row["document_id"],
                        int(row["page"]),
                        row["section"],
                        row["text"],
                        int(row["chunk_index"]),
                        int(row["n_chars"]),
                        emb.tolist(),
                    )
                    for row, emb in zip(
                        batch_df.iter_rows(named=True), embeddings
                    )
                ]

                cursor.executemany(UPSERT_QUERY, records)
                conn.commit()
                total_ingested += len(records)

    return total_ingested
