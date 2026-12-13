import os
import pathlib
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(pathlib.Path(__file__).with_name(".env"), override=False)


def get_llm(temperature: float = 0.2, model: str | None = None) -> ChatGoogleGenerativeAI:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Gemini key missing. Put GEMINI_API_KEY=... in .env next to llm.py.")
    model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    kwargs = dict(model=model, google_api_key=key, max_retries=2)

    if not model.startswith(("gemini-3", "gemini-4")):
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


def get_fallback_llm() -> ChatGoogleGenerativeAI | None:
    """Second model, used ONLY when the primary model returns malformed output
    after its retries (good-to-have: 'retries or a fallback model'). Disabled
    unless GEMINI_FALLBACK_MODEL is set in .env, so the ladder ends in the
    deterministic fallback instead of a model that may not exist."""
    name = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
    if not name:
        return None
    return get_llm(model=name) 