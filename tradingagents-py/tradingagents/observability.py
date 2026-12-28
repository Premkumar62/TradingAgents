"""Langfuse observability integration with per-run sessions and tags.

Uses the modern Langfuse Python SDK (v3+) `langfuse.langchain.CallbackHandler`,
passing `langfuse_session_id`, `langfuse_user_id`, and `langfuse_tags` through
LangChain's `config["metadata"]`. Safely disables itself when keys are absent
so the project runs cleanly offline without Langfuse credentials.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from tradingagents.config import Settings

logger = logging.getLogger(__name__)


def make_session_id(ticker: str, analysis_date: str, run_id: str) -> str:
    """Build the canonical per-run Langfuse session identifier: TICKER:DATE:run_id."""
    return f"{ticker.strip().upper()}:{analysis_date.strip()}:{run_id.strip()}"


def make_thread_id(ticker: str, analysis_date: str, run_id: Optional[str] = None) -> str:
    """Build a SQLite checkpoint thread_id scoped to a ticker (and optional date/run)."""
    base = f"{ticker.strip().upper()}:{analysis_date.strip()}"
    return f"{base}:{run_id.strip()}" if run_id else base


def build_trace_tags(
    *,
    ticker: str,
    analysis_date: str,
    quick_provider: str,
    deep_provider: str,
    extra_tags: Optional[list[str]] = None,
) -> list[str]:
    """Build consistent tags for filtering traces in Langfuse."""
    tags = [
        "tradingagents-py",
        f"ticker:{ticker.strip().upper()}",
        f"date:{analysis_date.strip()}",
        f"quick_provider:{quick_provider}",
        f"deep_provider:{deep_provider}",
    ]
    if extra_tags:
        for tag in extra_tags:
            if tag and tag not in tags:
                tags.append(tag)
    return tags


@dataclass
class TracingContext:
    """Bundles Langfuse callback handler, session metadata, and cleanup logic."""

    session_id: str
    user_id: str
    tags: list[str]
    enabled: bool = False
    callbacks: list[Any] = field(default_factory=list)
    _client: Any = None
    status_message: str = "Langfuse disabled (keys not configured)"

    def langgraph_config(
        self,
        *,
        thread_id: str,
        extra_tags: Optional[list[str]] = None,
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Return a LangGraph / LangChain runnable config carrying checkpoint + trace info."""
        all_tags = list(self.tags)
        if extra_tags:
            for tag in extra_tags:
                if tag and tag not in all_tags:
                    all_tags.append(tag)

        metadata: dict[str, Any] = {
            "langfuse_session_id": self.session_id,
            "langfuse_user_id": self.user_id,
            "langfuse_tags": all_tags,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "tags": all_tags,
            "metadata": metadata,
        }
        if self.callbacks:
            config["callbacks"] = list(self.callbacks)
        return config

    def flush(self) -> None:
        """Flush buffered traces to Langfuse before exiting."""
        if not self.enabled:
            return
        try:
            if self._client is not None and hasattr(self._client, "flush"):
                self._client.flush()
            else:
                for cb in self.callbacks:
                    if hasattr(cb, "flush"):
                        cb.flush()
        except Exception as exc:
            logger.warning("Failed to flush Langfuse traces: %s", exc)


def create_tracing_context(
    settings: Settings,
    *,
    ticker: str,
    analysis_date: str,
    run_id: str,
) -> TracingContext:
    """Create a TracingContext; never fails if Langfuse is unconfigured or unavailable."""
    session_id = make_session_id(ticker, analysis_date, run_id)
    tags = build_trace_tags(
        ticker=ticker,
        analysis_date=analysis_date,
        quick_provider=settings.effective_quick_provider,
        deep_provider=settings.effective_deep_provider,
    )

    if not settings.langfuse_enabled:
        return TracingContext(
            session_id=session_id,
            user_id=settings.langfuse_user_id,
            tags=tags,
            enabled=False,
            status_message="Langfuse disabled (set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to enable)",
        )

    # Ensure environment variables are populated for Langfuse SDK v3+
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key or ""
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key or ""
    os.environ["LANGFUSE_HOST"] = settings.langfuse_host

    try:
        from langfuse.langchain import CallbackHandler  # type: ignore[import-not-found]
    except ImportError:
        try:
            # Older Langfuse v2 fallback
            from langfuse.callback import CallbackHandler  # type: ignore[import-not-found]
        except ImportError:
            return TracingContext(
                session_id=session_id,
                user_id=settings.langfuse_user_id,
                tags=tags,
                enabled=False,
                status_message="Langfuse package not installed (run: pip install langfuse)",
            )

    client: Any = None
    try:
        from langfuse import get_client  # type: ignore[import-not-found]

        client = get_client()
    except Exception:
        client = None

    try:
        handler = CallbackHandler()
    except TypeError:
        # Legacy Langfuse v2 constructor accepting attributes directly
        handler = CallbackHandler(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
            session_id=session_id,
            user_id=settings.langfuse_user_id,
            tags=tags,
        )
    except Exception as exc:
        logger.warning("Could not initialize Langfuse CallbackHandler: %s", exc)
        return TracingContext(
            session_id=session_id,
            user_id=settings.langfuse_user_id,
            tags=tags,
            enabled=False,
            status_message=f"Langfuse init failed: {exc}",
        )

    return TracingContext(
        session_id=session_id,
        user_id=settings.langfuse_user_id,
        tags=tags,
        enabled=True,
        callbacks=[handler],
        _client=client,
        status_message=f"Langfuse active (session={session_id}, host={settings.langfuse_host})",
    )
