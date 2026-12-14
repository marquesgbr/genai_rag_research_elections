from pathlib import Path

import polars as pl

from shared.config import (
    SILVER_DATASET_COLUMNS,
    SILVER_REQUIRED_NON_NULL_COLUMNS,
)


def _read_dataset(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset não encontrado: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        return pl.read_json(path)
    if suffix == ".parquet":
        return pl.read_parquet(path)
    raise ValueError("Formato não suportado. Use um arquivo .json ou .parquet.")


def load_silver_dataset(dataset_path: str | Path) -> pl.DataFrame:
    """Carrega JSON ou Parquet e valida o contrato mínimo Silver V1."""
    df = _read_dataset(Path(dataset_path))

    missing_columns = [
        col for col in SILVER_DATASET_COLUMNS if col not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Dataset sem colunas Silver obrigatórias: "
            + ", ".join(missing_columns)
        )

    df = df.select(SILVER_DATASET_COLUMNS)

    null_counts = df.select(
        [
            pl.col(col).is_null().sum().alias(col)
            for col in SILVER_REQUIRED_NON_NULL_COLUMNS
        ]
    ).row(0, named=True)
    invalid_nulls = [col for col, count in null_counts.items() if count > 0]
    if invalid_nulls:
        raise ValueError(
            "Dataset Silver com valores nulos em colunas obrigatórias: "
            + ", ".join(invalid_nulls)
        )

    if df.filter(pl.col("page") < 1).height > 0:
        raise ValueError("Dataset Silver contém registros com page < 1.")

    duplicate_count = (
        df.height - df.unique(subset=["dataset_version", "chunk_id"]).height
    )
    if duplicate_count > 0:
        raise ValueError(
            f"Dataset Silver contém {duplicate_count} chave(s) "
            "(dataset_version, chunk_id) duplicada(s)."
        )

    return df


def json_to_parquet(json_path: str | Path, parquet_path: str | Path) -> Path:
    """Materializa um dataset JSON validado no formato Silver Parquet."""
    df = load_silver_dataset(json_path)
    output_path = Path(parquet_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    return output_path
