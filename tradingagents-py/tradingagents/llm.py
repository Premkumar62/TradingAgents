"""Dual-tier LLM factory separating fast (quick_think_llm) vs deep-reasoning (deep_think_llm).

Supports local Ollama out of the box plus OpenAI, Google Gemini, Anthropic,
and any OpenAI-compatible server (OpenRouter, DeepSeek, Groq, LM Studio, vLLM).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tradingagents.config import ProviderName, Settings


@dataclass
class ModelTier:
    """Holds both model tiers so analysts stay fast/cheap and judges reason deeply."""

    quick_think_llm: Any
    deep_think_llm: Any
    quick_provider: str
    quick_model: str
    deep_provider: str
    deep_model: str


def build_chat_model(
    provider: ProviderName,
    model_name: str,
    settings: Settings,
    *,
    role: str = "quick",
) -> Any:
    """Instantiate a LangChain ChatModel for the requested provider and tier."""
    # Deep models run slightly more deterministically for final scoring
    temperature = settings.llm_temperature if role == "quick" else min(settings.llm_temperature, 0.2)

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Ollama support requires langchain-ollama. Run: pip install langchain-ollama"
            ) from exc
        return ChatOllama(
            model=model_name,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            num_predict=1024 if role == "quick" else 2048,
            timeout=settings.llm_timeout_seconds,
        )

    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "OpenAI support requires langchain-openai. Run: pip install langchain-openai"
            ) from exc
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is missing. Set it in .env or your environment.")
        return ChatOpenAI(
            model=model_name,
            api_key=settings.openai_api_key,
            temperature=temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # We handle retries centrally in reliability.py
        )

    if provider == "google":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Google Gemini support requires langchain-google-genai. "
                "Run: pip install langchain-google-genai"
            ) from exc
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is missing. Set it in .env or your environment."
            )
        kwargs: dict[str, Any] = {
            "model": model_name,
            "google_api_key": settings.gemini_api_key,
            "temperature": temperature,
            "max_output_tokens": 1024 if role == "quick" else 2048,
            "timeout": settings.llm_timeout_seconds,
            "max_retries": 0,
        }
        if settings.gemini_thinking_budget is not None:
            kwargs["thinking_budget"] = settings.gemini_thinking_budget
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Anthropic support requires langchain-anthropic. Run: pip install langchain-anthropic"
            ) from exc
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is missing. Set it in .env or your environment.")
        return ChatAnthropic(
            model=model_name,
            api_key=settings.anthropic_api_key,
            temperature=temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )

    if provider == "openai-compatible":
        try:
            from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "OpenAI-compatible support requires langchain-openai. "
                "Run: pip install langchain-openai"
            ) from exc
        if not settings.openai_compat_base_url:
            raise ValueError(
                "OPENAI_COMPAT_BASE_URL is missing. Example: https://openrouter.ai/api/v1"
            )
        return ChatOpenAI(
            model=model_name,
            base_url=settings.openai_compat_base_url,
            api_key=settings.openai_compat_api_key or "not-required",
            temperature=temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


def create_model_tier(settings: Settings) -> ModelTier:
    """Create both quick_think_llm and deep_think_llm from Settings."""
    quick_provider = settings.effective_quick_provider
    deep_provider = settings.effective_deep_provider
    return ModelTier(
        quick_think_llm=build_chat_model(
            quick_provider, settings.quick_think_model, settings, role="quick"
        ),
        deep_think_llm=build_chat_model(
            deep_provider, settings.deep_think_model, settings, role="deep"
        ),
        quick_provider=quick_provider,
        quick_model=settings.quick_think_model,
        deep_provider=deep_provider,
        deep_model=settings.deep_think_model,
    )
