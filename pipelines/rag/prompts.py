from dataclasses import dataclass

from pipelines.retrieval.schemas import RetrievedChunk


@dataclass(frozen=True)
class RagPrompt:
    version: str
    description: str
    instructions: str


DEFAULT_PROMPT_VERSION = "v0.1"

PROMPTS: dict[str, RagPrompt] = {
    "v0.1": RagPrompt(
        version="v0.1",
        description=(
            "Você é um analista especializado em comparar propostas de planos de "
            "governo e classificar a relação semântica entre elas com rigor factual."
        ),
        instructions=(
            "Compare a Proposta A e a Proposta B usando exclusivamente os trechos "
            "fornecidos (incluindo eventual contexto recuperado). "
            "Não confunda similaridade de tema com concordância ou contradição.\n"
            "Classifique a relação usando EXATAMENTE uma destas classes:\n"
            "- 'não relacionada': tratam de assuntos ou ações sem relação direta.\n"
            "- 'redundante': propõem essencialmente a mesma ação ou meta.\n"
            "- 'complementar': atuam em frentes diferentes que se reforçam no mesmo objetivo.\n"
            "- 'potencialmente incongruente': apresentam tensão, trade-off ou risco de conflito, sem negação explícita.\n"
            "- 'contraditória': defendem ações ou direções diretamente opostas ou incompatíveis.\n"
            "- 'indeterminada': o texto disponível não permite classificar com segurança.\n"
            "Em evidence_chunk_ids, cite APENAS chunk_id exatos presentes na entrada que sustentam "
            "sua classificação (pelo menos 1 chunk_id obrigatório). Nunca invente IDs ou fatos externos."
        ),
    )
}


def get_prompt(version: str = DEFAULT_PROMPT_VERSION) -> RagPrompt:
    if version not in PROMPTS:
        available = ", ".join(sorted(PROMPTS))
        raise ValueError(
            f"prompt_version '{version}' não encontrada. Disponíveis: {available}."
        )
    return PROMPTS[version]


def _format_chunk(chunk: RetrievedChunk, role: str) -> str:
    section = chunk.section or "N/A"
    return (
        f"[{role}] chunk_id={chunk.chunk_id} | document_id={chunk.document_id} "
        f"| page={chunk.page} | section={section}\n"
        f"Texto: {chunk.text}"
    )


def build_classification_input(
    chunk_a: RetrievedChunk,
    chunk_b: RetrievedChunk,
    extra_context: list[RetrievedChunk] | None = None,
) -> str:
    blocks = [
        _format_chunk(chunk_a, "PROPOSTA_A"),
        _format_chunk(chunk_b, "PROPOSTA_B"),
    ]
    if extra_context:
        context_lines = [
            _format_chunk(ctx, f"CONTEXTO_{idx}")
            for idx, ctx in enumerate(extra_context, start=1)
        ]
        blocks.append("CONTEXTO RECUPERADO ADICIONAL:\n" + "\n\n".join(context_lines))

    return "\n\n".join(blocks)
