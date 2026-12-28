"""Centralized Pydantic configuration loaded from environment variables."""

from __future__ import annotations

import os
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ProviderName = Literal["ollama", "openai", "google", "anthropic", "openai-compatible"]


def _default_models(provider: ProviderName) -> tuple[str, str]:
    """Return sensible (quick_think_model, deep_think_model) defaults per provider."""
    defaults: dict[ProviderName, tuple[str, str]] = {
        "ollama": ("llama3.2:3b", "llama3.1:8b"),
        "openai": ("gpt-4o-mini", "gpt-4o"),
        "google": ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite"),
        "anthropic": ("claude-3-5-haiku-latest", "claude-sonnet-4-20250514"),
        "openai-compatible": ("gpt-4o-mini", "gpt-4o"),
    }
    return defaults[provider]


class Settings(BaseModel):
    """Runtime settings for LLMs, workflow depth, persistence, tracing, and retries."""

    # Provider & dual-tier models
    llm_provider: ProviderName = "ollama"
    quick_llm_provider: Optional[ProviderName] = None
    deep_llm_provider: Optional[ProviderName] = None
    quick_think_model: str = "llama3.2:3b"
    deep_think_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434"

    # API keys & OpenAI-compatible server
    openai_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    openai_compat_base_url: Optional[str] = None
    openai_compat_api_key: Optional[str] = None

    # Workflow controls
    max_debate_rounds: int = Field(default=2, ge=1, le=5)
    max_risk_rounds: int = Field(default=1, ge=1, le=4)
    lookback_days: int = Field(default=365, ge=60, le=1825)
    benchmark_ticker: Optional[str] = None  # None = auto-select by ticker exchange suffix

    # Storage paths
    sqlite_db_path: str = "data/tradingagents.db"
    reports_dir: str = "reports"

    # Langfuse observability
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_user_id: str = "local-user"

    # Reliability controls (retry + rate limit)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_base_delay: float = Field(default=1.0, ge=0.0, le=30.0)
    retry_max_delay: float = Field(default=20.0, ge=0.5, le=120.0)
    requests_per_minute: int = Field(default=30, ge=1, le=600)
    data_requests_per_minute: int = Field(default=60, ge=1, le=600)
    gemini_thinking_budget: Optional[int] = None
    llm_temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    llm_timeout_seconds: int = Field(default=120, ge=10, le=600)

    @property
    def effective_quick_provider(self) -> ProviderName:
        return self.quick_llm_provider or self.llm_provider

    @property
    def effective_deep_provider(self) -> ProviderName:
        return self.deep_llm_provider or self.llm_provider

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


def _opt_env(name: str) -> Optional[str]:
    value = os.getenv(name, "").strip()
    return value or None


def load_settings(
    *,
    provider: Optional[ProviderName] = None,
    quick_model: Optional[str] = None,
    deep_model: Optional[str] = None,
    debate_rounds: Optional[int] = None,
    risk_rounds: Optional[int] = None,
    db_path: Optional[str] = None,
    dotenv_path: Optional[str] = None,
) -> Settings:
    """Load settings from `.env`, environment variables, and CLI overrides."""
    load_dotenv(dotenv_path=dotenv_path, override=False)

    env_provider = (_opt_env("LLM_PROVIDER") or "ollama").lower()
    chosen_provider: ProviderName = provider or env_provider  # type: ignore[assignment]
    default_quick, default_deep = _default_models(chosen_provider)

    # Only fall back to provider defaults if user did not pass explicit env overrides
    quick_env = _opt_env("QUICK_THINK_MODEL")
    deep_env = _opt_env("DEEP_THINK_MODEL")

    # If CLI switched provider without overriding model names, use that provider's defaults
    if provider is not None and provider != env_provider:
        resolved_quick = quick_model or default_quick
        resolved_deep = deep_model or default_deep
    else:
        resolved_quick = quick_model or quick_env or default_quick
        resolved_deep = deep_model or deep_env or default_deep

    quick_prov = _opt_env("QUICK_LLM_PROVIDER")
    deep_prov = _opt_env("DEEP_LLM_PROVIDER")

    return Settings(
        llm_provider=chosen_provider,
        quick_llm_provider=quick_prov.lower() if quick_prov else None,  # type: ignore[arg-type]
        deep_llm_provider=deep_prov.lower() if deep_prov else None,  # type: ignore[arg-type]
        quick_think_model=resolved_quick,
        deep_think_model=resolved_deep,
        ollama_base_url=_opt_env("OLLAMA_BASE_URL") or "http://localhost:11434",
        openai_api_key=_opt_env("OPENAI_API_KEY"),
        gemini_api_key=(
            _opt_env("GEMINI_API_KEY")
            or _opt_env("GOOGLE_API_KEY")
            or _opt_env("GOOGLE_GENERATIVE_AI_API_KEY")
        ),
        anthropic_api_key=_opt_env("ANTHROPIC_API_KEY"),
        openai_compat_base_url=_opt_env("OPENAI_COMPAT_BASE_URL"),
        openai_compat_api_key=_opt_env("OPENAI_COMPAT_API_KEY"),
        max_debate_rounds=debate_rounds or int(_opt_env("MAX_DEBATE_ROUNDS") or "2"),
        max_risk_rounds=risk_rounds or int(_opt_env("MAX_RISK_ROUNDS") or "1"),
        lookback_days=int(_opt_env("LOOKBACK_DAYS") or "365"),
        benchmark_ticker=(_opt_env("BENCHMARK_TICKER").upper() if _opt_env("BENCHMARK_TICKER") else None),
        sqlite_db_path=db_path or _opt_env("SQLITE_DB_PATH") or "data/tradingagents.db",
        reports_dir=_opt_env("REPORTS_DIR") or "reports",
        langfuse_public_key=_opt_env("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=_opt_env("LANGFUSE_SECRET_KEY"),
        langfuse_host=_opt_env("LANGFUSE_HOST") or "https://cloud.langfuse.com",
        langfuse_user_id=_opt_env("LANGFUSE_USER_ID") or "local-user",
        max_retries=int(_opt_env("MAX_RETRIES") or "3"),
        retry_base_delay=float(_opt_env("RETRY_BASE_DELAY") or "1.0"),
        retry_max_delay=float(_opt_env("RETRY_MAX_DELAY") or "20.0"),
        requests_per_minute=int(_opt_env("REQUESTS_PER_MINUTE") or "30"),
        data_requests_per_minute=int(_opt_env("DATA_REQUESTS_PER_MINUTE") or "60"),
        gemini_thinking_budget=(
            int(_opt_env("GEMINI_THINKING_BUDGET"))  # type: ignore[arg-type]
            if _opt_env("GEMINI_THINKING_BUDGET") is not None
            else None
        ),
        llm_temperature=float(_opt_env("LLM_TEMPERATURE") or "0.2"),
        llm_timeout_seconds=int(_opt_env("LLM_TIMEOUT_SECONDS") or "120"),
    )
