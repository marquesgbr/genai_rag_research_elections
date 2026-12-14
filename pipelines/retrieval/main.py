import argparse

from pipelines.retrieval.db import init_db_table
from pipelines.retrieval.ingest import ingest_dataset, instantiate_model
from pipelines.retrieval.search import search_similar_texts, show_results
from shared.config import EMBEDDING_MODEL_LOCAL_PATH

DEFAULT_QUERY = "melhorar o atendimento médico remoto"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inicializa, ingere (Silver V1) e consulta o pipeline de retrieval."
    )
    parser.add_argument(
        "--input",
        default="data/silver_dataset.parquet",
        help="Dataset Silver de entrada (.parquet ou .json).",
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help="Consulta textual enviada ao retrieval.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--dataset-version",
        default=None,
        help="Filtra a busca para uma dataset_version específica.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--skip-setup", action="store_true")
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Remove e recria a tabela 'chunks' antes da ingestão.",
    )
    parser.add_argument("--skip-ingest", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k < 1:
        print("Erro: --top-k deve ser maior que zero.")
        return 1

    try:
        if not args.skip_setup:
            init_db_table(reset=args.reset_db)

        model = instantiate_model(EMBEDDING_MODEL_LOCAL_PATH)

        if not args.skip_ingest:
            total = ingest_dataset(
                args.input, model=model, batch_size=args.batch_size
            )
            print(f"Chunks ingeridos: {total}")

        results = search_similar_texts(
            model=model,
            query_text=args.query,
            top_k=args.top_k,
            dataset_version=args.dataset_version,
        )
    except Exception as error:
        print(f"Erro no pipeline de retrieval: {error}")
        return 1

    print(f"\nQUERY: {args.query}\nTOP-{args.top_k} RESULTADOS\n")
    show_results(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
