import argparse

from pipelines.extraction.extractor import process_dataset
from pipelines.extraction.prompts import DEFAULT_PROMPT_VERSION
from shared.config import GEMINI_MODEL_ID


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa o pipeline de extração estruturada de propostas (AI-1)."
    )
    parser.add_argument(
        "--input",
        default="data/mocks/silver_dataset.parquet",
        help="Arquivo Silver de entrada (.parquet ou .json).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/outputs/extraction",
        help="Diretório para predictions.jsonl, proposals.parquet, failures.jsonl e logs/.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--experiment-id", default="E2")
    parser.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION)
    parser.add_argument("--model-id", default=GEMINI_MODEL_ID)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Processa somente os primeiros N chunks.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="Número de chamadas concorrentes ao LLM.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Tentativas extras para falhas transitórias de API (429/5xx/timeout).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Pula chunks já presentes em predictions.jsonl com a mesma configuração.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_log = process_dataset(
            input_path=args.input,
            output_dir=args.output_dir,
            run_id=args.run_id,
            experiment_id=args.experiment_id,
            prompt_version=args.prompt_version,
            model_id=args.model_id,
            limit=args.limit,
            max_workers=args.max_workers,
            max_retries=args.max_retries,
            resume=args.resume,
        )
    except Exception as error:
        print(f"Erro na extração estruturada: {error}")
        return 1

    print(
        f"Run concluída: {run_log.run_id} ({run_log.duration_seconds}s)\n"
        f"  Chunks processados: {run_log.chunks_processed} "
        f"(pulados via --resume: {run_log.chunks_skipped_resume})\n"
        f"  Saídas válidas: {run_log.valid_outputs} "
        f"| Inválidas: {run_log.invalid_outputs} "
        f"| Erros de API: {run_log.api_failures} "
        f"| Valid Output Rate: {run_log.valid_output_rate:.2%}\n"
        f"  Propostas (is_proposal='sim'): {run_log.proposals_extracted} "
        f"| Sem proposta: {run_log.chunks_without_proposal}\n"
        f"  Predictions (EV-2): {run_log.predictions_path}\n"
        f"  Proposal Dataset:   {run_log.proposals_parquet_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
