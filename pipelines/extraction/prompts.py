from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractionPrompt:
    version: str
    description: str
    instructions: str


DEFAULT_PROMPT_VERSION = "v0.1"

PROMPTS: dict[str, ExtractionPrompt] = {
    "v0.1": ExtractionPrompt(
        version="v0.1",
        description=(
            "Você é um especialista em analisar planos de governo "
            "e extrair propostas políticas estruturadas."
        ),
        instructions=(
            "Analise apenas o trecho fornecido, sem inferir ou inventar informações. "
            "Defina is_proposal como 'sim' se houver uma proposta política concreta ou "
            "'nao' caso contrário. "
            "Qualquer campo opcional ausente no texto (objective, proposed_action, "
            "target_population, quantitative_target, deadline) deve ser retornado como null."
        ),
    )
}


def get_prompt(version: str = DEFAULT_PROMPT_VERSION) -> ExtractionPrompt:
    if version not in PROMPTS:
        available = ", ".join(sorted(PROMPTS))
        raise ValueError(
            f"prompt_version '{version}' não encontrada. Disponíveis: {available}."
        )
    return PROMPTS[version]
