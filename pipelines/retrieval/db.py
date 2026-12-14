import psycopg
from psycopg import sql

from shared.config import DB_URL, EMBEDDING_VECTOR_DIM


def get_connection(autocommit: bool = False) -> psycopg.Connection:
    return psycopg.connect(DB_URL, autocommit=autocommit)


def init_db_table(reset: bool = False) -> None:
    try:
        with get_connection(autocommit=True) as conn:
            with conn.cursor() as cursor:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")

                if reset:
                    cursor.execute("DROP TABLE IF EXISTS chunks;")

                create_table_query = sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT NOT NULL,
                        dataset_version TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        page INT NOT NULL CHECK (page >= 1),
                        section TEXT,
                        text TEXT NOT NULL,
                        chunk_index INT NOT NULL,
                        n_chars INT NOT NULL,
                        embedding vector({dim}),
                        text_tsv tsvector GENERATED ALWAYS AS (
                            to_tsvector('portuguese', text)
                        ) STORED,
                        PRIMARY KEY (dataset_version, chunk_id)
                    );
                    """
                ).format(dim=sql.Literal(int(EMBEDDING_VECTOR_DIM)))

                cursor.execute(create_table_query)

                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                        ON chunks USING hnsw (embedding vector_cosine_ops);
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_text_tsv_gin
                        ON chunks USING gin (text_tsv);
                    """
                )
    except Exception as e:
        print(f"Erro ao inicializar o banco de dados: {e}")
        raise
