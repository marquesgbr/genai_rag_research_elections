from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def generate_run_id(prefix: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}_{uuid4().hex[:6]}"


def append_jsonl(path: Path, record: BaseModel | dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (
        record.model_dump_json()
        if isinstance(record, BaseModel)
        else json.dumps(record, ensure_ascii=False)
    )
    with path.open("a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def write_json(path: Path, payload: BaseModel | dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        payload.model_dump_json(indent=2)
        if isinstance(payload, BaseModel)
        else json.dumps(payload, ensure_ascii=False, indent=2)
    )
    path.write_text(text + "\n", encoding="utf-8")


def load_processed_chunk_ids(
    jsonl_path: Path,
    *,
    model_id: str,
    prompt_version: str,
    schema_version: str,
    dataset_version: str | None = None,
) -> set[tuple[str, str]]:
    """Retorna pares (dataset_version, chunk_id) já processados para a mesma config."""
    if not jsonl_path.exists():
        return set()

    processed: set[tuple[str, str]] = set()
    with jsonl_path.open("r", encoding="utf-8") as fp:
        for raw_line in fp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (
                item.get("model_id") == model_id
                and item.get("prompt_version") == prompt_version
                and item.get("schema_version") == schema_version
                and (
                    dataset_version is None
                    or item.get("dataset_version") == dataset_version
                )
            ):
                dv = item.get("dataset_version")
                cid = item.get("chunk_id")
                if dv and cid:
                    processed.add((str(dv), str(cid)))
    return processed


class FailureRecord(BaseModel):
    run_id: str
    experiment_id: str
    task: str
    chunk_id: str
    document_id: str
    page: int
    dataset_version: str
    error_type: str
    reason: str
    timestamp: str
    raw_output: Optional[str] = None
