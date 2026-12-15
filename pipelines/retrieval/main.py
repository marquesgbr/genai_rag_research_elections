import argparse
import json
from pathlib import Path

from pipelines.retrieval.db import get_connection, init_db_table
from pipelines.retrieval.ingest import ingest_dataset, instantiate_model
from pipelines.retrieval.pool import generate_retrieval_pool
from pipelines.retrieval.search import run_retrieval, show_results
from shared.artifacts import generate_run_id
from shared.config import EMBEDDING_MODEL_LOCAL_PATH

DEFAULT_QUERY = "melhorar o atendimento médico remoto"


def _load_queries(
    queries_file: Path | None, query_id: str, query_text: str
) -> list[dict[str, str]]:
    if queries_file is None:
        return [{"query_id": query_id, "query": query_text}]

    if not queries_file.exists():
        raise FileNotFoundError(
            f"Arquivo de queries não encontrado: {queries_file}"
        )

    suffix = queries_file.suffix.lower()
    if suffix == ".jsonl":
        items = [
            json.loads(line)
            for line in queries_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix == ".json":
        items = json.loads(queries_file.read_text(encoding="utf-8"))
    else:
        raise ValueError("--queries-file deve ser .json ou .jsonl.")

    validated: list[dict[str, str]] = []
    for idx, item in enumerate(items, start=1):
        qid = str(item.get("query_id") or f"q{idx:03d}")
        qtext = str(item.get("query") or "").strip()
        if not qtext:
            raise ValueError(f"Query vazia no item {idx} ({qid}).")
        validated.append({"query_id": qid, "query": qtext})
    return validated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inicializa, ingere (Silver V1), executa retrieval (vector/keyword) "
            "e gera pool para EV-1."
        )
    )
    parser.add_argument(
        "--input",
        default="data/mocks/silver_dataset.parquet",
        help="Dataset Silver de entrada (.parquet ou .json).",
    )
    parser.add_argument(
        "--strategy",
        choices=["vector", "keyword"],
        default="vector",
        help="Estratégia de retrieval (ignorada quando --export-pool-dir é usado).",
    )
    parser.add_argument("--query-id", default="q001")
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help="Consulta textual única (ignorada se --queries-file for informado).",
    )
    parser.add_argument(
        "--queries-file",
        type=Path,
        default=None,
        help="Arquivo .json ou .jsonl com lista de {'query_id', 'query'}.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--dataset-version",
        default=None,
        help="Filtra a busca para uma dataset_version específica.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--experiment-id", default="E3.1")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Caminho JSONL para gravar outputs no contrato de EV-2 (seção 7.6).",
    )
    parser.add_argument(
        "--export-pool-dir",
        type=Path,
        default=None,
        help=(
            "Se informado, executa Vector + Keyword sobre as queries e exporta "
            "o pool deduplicado para EV-1 + os dois JSONLs de E3.1 neste diretório."
        ),
    )
    parser.add_argument(
        "--pool-seed",
        type=int,
        default=42,
        help="Seed para embaralhamento determinístico dos chunks na planilha de EV-1.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--skip-setup", action="store_true")
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Remove e recria a tabela 'chunks' e índices antes da ingestão.",
    )
    parser.add_argument("--skip-ingest", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k < 1:
        print("Erro: --top-k deve ser maior que zero.")
        return 1

    pool_mode = args.export_pool_dir is not None
    run_id = args.run_id or generate_run_id(
        "pool" if pool_mode else f"ret_{args.strategy}"
    )

    try:
        if not args.skip_setup:
            init_db_table(reset=args.reset_db)

        needs_model = (
            (not args.skip_ingest) or pool_mode or (args.strategy == "vector")
        )
        model = (
            instantiate_model(EMBEDDING_MODEL_LOCAL_PATH)
            if needs_model
            else None
        )

        if not args.skip_ingest:
            total = ingest_dataset(
                args.input, model=model, batch_size=args.batch_size
            )
            print(f"Chunks ingeridos: {total}")

        queries = _load_queries(args.queries_file, args.query_id, args.query)

        if pool_mode:
            assert model is not None
            summary = generate_retrieval_pool(
                queries=queries,
                output_dir=args.export_pool_dir,
                model=model,
                top_k=args.top_k,
                dataset_version=args.dataset_version,
                run_id=run_id,
                experiment_id=args.experiment_id,
                shuffle_seed=args.pool_seed,
            )
            print(
                f"Pool gerado com sucesso: {summary.run_id}\n"
                f"  Queries: {summary.total_queries} | Top-K por estratégia: {summary.top_k}\n"
                f"  Pares únicos no pool: {summary.total_pool_pairs} "
                f"(ambas: {summary.overlap_pairs} [{summary.overlap_rate:.1%}] "
                f"| só vector: {summary.vector_only_pairs} "
                f"| só keyword: {summary.keyword_only_pairs})\n"
                f"  Planilha EV-1 (cega):  {summary.annotation_csv_path}\n"
                f"  Auditoria AI-2/EV-2:   {summary.audit_csv_path}\n"
                f"  Vector JSONL (E3.1):   {summary.vector_outputs_path}\n"
                f"  Keyword JSONL (E3.1):  {summary.keyword_outputs_path}"
            )
            return 0

        outputs_jsonl: list[str] = []
        with get_connection() as conn:
            for item in queries:
                output, chunks = run_retrieval(
                    strategy=args.strategy,
                    query_id=item["query_id"],
                    query_text=item["query"],
                    run_id=run_id,
                    experiment_id=args.experiment_id,
                    top_k=args.top_k,
                    model=model,
                    dataset_version=args.dataset_version,
                    conn=conn,
                )
                outputs_jsonl.append(output.model_dump_json())

                if args.queries_file is None:
                    print(
                        f"\n[{args.strategy.upper()}] QUERY ({item['query_id']}): "
                        f"{item['query']}\nTOP-{args.top_k} RESULTADOS\n"
                    )
                    show_results(chunks)

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                "\n".join(outputs_jsonl) + "\n", encoding="utf-8"
            )
            print(f"Outputs salvos no contrato EV-2 em: {args.output}")
        elif args.queries_file is not None:
            print("\n".join(outputs_jsonl))

    except Exception as error:
        print(f"Erro no pipeline de retrieval: {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
