import argparse
import json
from pathlib import Path

from pipelines.rag.classifier import (
    build_jobs_from_anchor,
    build_jobs_from_pairs,
    load_embedding_if_needed,
    process_rag_jobs,
)
from pipelines.rag.prompts import DEFAULT_PROMPT_VERSION
from shared.config import GEMINI_MODEL_ID


def _load_pairs_file(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de pares não encontrado: {path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        raw_items = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix == ".json":
        raw_items = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError("--pairs-file deve ser .json ou .jsonl.")

    pairs: list[dict[str, str]] = []
    for idx, item in enumerate(raw_items, start=1):
        if "pair" in item and isinstance(item["pair"], list) and len(item["pair"]) == 2:
            chunk_a, chunk_b = str(item["pair"][0]), str(item["pair"][1])
        else:
            chunk_a = str(item.get("chunk_id_a") or "").strip()
            chunk_b = str(item.get("chunk_id_b") or "").strip()

        if not chunk_a or not chunk_b:
            raise ValueError(
                f"Item {idx} inválido: informe 'pair': [A, B] ou 'chunk_id_a' e 'chunk_id_b'."
            )
        pairs.append(
            {
                "input_id": str(item.get("input_id") or f"pair_{idx:03d}"),
                "chunk_id_a": chunk_a,
                "chunk_id_b": chunk_b,
            }
        )
    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa o primeiro RAG e classificação estruturada de relações (AI-2)."
    )
    parser.add_argument(
        "--mode",
        choices=["rag", "no-rag"],
        default="rag",
        help="'rag' recupera contexto Top-K do Postgres; 'no-rag' classifica apenas o par (E3.2).",
    )
    parser.add_argument(
        "--strategy",
        choices=["vector", "keyword"],
        default="vector",
        help="Estratégia de retrieval usada quando --mode=rag.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--dataset-version", default=None)

    # Três formas de entrada (mutuamente exclusivas na lógica)
    parser.add_argument("--chunk-a", default=None, help="chunk_id da Proposta A.")
    parser.add_argument("--chunk-b", default=None, help="chunk_id da Proposta B.")
    parser.add_argument(
        "--anchor-chunk",
        default=None,
        help="chunk_id âncora para fluxo RAG completo (âncora -> Top-K -> classificação).",
    )
    parser.add_argument(
        "--pairs-file",
        type=Path,
        default=None,
        help="Arquivo .json ou .jsonl com pares para classificação em lote.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/outputs/rag",
        help="Diretório de saída para predictions.jsonl, failures.jsonl e logs/.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--experiment-id", default="E3.2")
    parser.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION)
    parser.add_argument("--model-id", default=GEMINI_MODEL_ID)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.0,
        help="Atraso em segundos antes de cada chamada ao LLM (útil em APIs gratuitas).",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    use_rag = args.mode == "rag"

    if args.top_k < 1 and use_rag:
        print("Erro: --top-k deve ser maior que zero quando --mode=rag.")
        return 1

    try:
        model = load_embedding_if_needed(use_rag=use_rag, strategy=args.strategy)

        if args.anchor_chunk:
            if not use_rag:
                raise ValueError("--anchor-chunk requer --mode rag.")
            jobs = build_jobs_from_anchor(
                args.anchor_chunk,
                strategy=args.strategy,
                top_k=args.top_k,
                dataset_version=args.dataset_version,
                model=model,
            )
        elif args.pairs_file is not None:
            pair_specs = _load_pairs_file(args.pairs_file)
            jobs = build_jobs_from_pairs(
                pair_specs,
                use_rag=use_rag,
                strategy=args.strategy,
                top_k=args.top_k,
                dataset_version=args.dataset_version,
                model=model,
            )
        elif args.chunk_a and args.chunk_b:
            jobs = build_jobs_from_pairs(
                [
                    {
                        "input_id": f"{args.chunk_a}__{args.chunk_b}",
                        "chunk_id_a": args.chunk_a,
                        "chunk_id_b": args.chunk_b,
                    }
                ],
                use_rag=use_rag,
                strategy=args.strategy,
                top_k=args.top_k,
                dataset_version=args.dataset_version,
                model=model,
            )
        else:
            raise ValueError(
                "Informe --chunk-a e --chunk-b, ou --pairs-file, ou --anchor-chunk."
            )

        run_log, predictions = process_rag_jobs(
            jobs,
            output_dir=args.output_dir,
            use_rag=use_rag,
            retrieval_strategy=args.strategy,
            top_k=args.top_k,
            run_id=args.run_id,
            experiment_id=args.experiment_id,
            prompt_version=args.prompt_version,
            model_id=args.model_id,
            max_workers=args.max_workers,
            max_retries=args.max_retries,
            request_delay=args.request_delay,
            resume=args.resume,
        )
    except Exception as error:
        print(f"Erro no pipeline RAG: {error}")
        return 1

    print(
        f"Run concluída: {run_log.run_id} ({run_log.duration_seconds}s) "
        f"| mode={'rag' if run_log.use_rag else 'no-rag'}\n"
        f"  Pares processados: {run_log.pairs_processed} "
        f"(pulados via --resume: {run_log.pairs_skipped_resume})\n"
        f"  Válidos: {run_log.valid_outputs} | Inválidos: {run_log.invalid_outputs} "
        f"| Erros API: {run_log.api_failures} | Valid Output Rate: {run_log.valid_output_rate:.2%}\n"
        f"  Predictions: {run_log.predictions_path}"
    )

    for pred in predictions:
        ev_ids = ", ".join(e.chunk_id for e in pred.evidence)
        print(
            f"\n- [{pred.pair[0]} <-> {pred.pair[1]}] => {pred.label}\n"
            f"  Evidências: {ev_ids}\n"
            f"  Justificativa: {pred.rationale}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
