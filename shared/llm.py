import os

from shared.config import GEMINI_API_KEY, GEMINI_MODEL_ID


def build_llm_model(
    provider: str | None = None,
    model_id: str | None = None,
):
    resolved_provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).lower()

    if resolved_provider == "gemini":
        from agno.models.google import Gemini

        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY não definida.")
        return Gemini(id=model_id or GEMINI_MODEL_ID, api_key=GEMINI_API_KEY)

    if resolved_provider == "ollama":
        from agno.models.ollama import Ollama

        return Ollama(
            id=model_id or os.getenv("OLLAMA_MODEL_ID", "qwen2.5:7b"),
            host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            api_key=None,
        )

    if resolved_provider == "groq":
        from agno.models.groq import Groq

        return Groq(
            id=model_id or os.getenv("GROQ_MODEL_ID", "openai/gpt-oss-20b"),
            api_key=os.getenv("GROQ_API_KEY"),
        )

    if resolved_provider == "openrouter":
        from agno.models.openrouter import OpenRouter

        return OpenRouter(
            id=model_id or os.getenv("OPENROUTER_MODEL_ID", "openrouter/free"),
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )

    raise ValueError(f"Provedor não suportado: {resolved_provider}")
