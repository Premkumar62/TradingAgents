"""Tests for Langfuse session IDs, tags, and safe disabled fallback."""

from tradingagents.config import Settings
from tradingagents.observability import (
    build_trace_tags,
    create_tracing_context,
    make_session_id,
    make_thread_id,
)


def test_session_and_thread_ids():
    assert make_session_id("aapl", "2026-12-28", "abc123") == "AAPL:2026-12-28:abc123"
    assert make_thread_id("msft", "2026-12-28") == "MSFT:2026-12-28"
    assert make_thread_id("msft", "2026-12-28", "r1") == "MSFT:2026-12-28:r1"


def test_trace_tags_include_ticker_and_providers():
    tags = build_trace_tags(
        ticker="nvda",
        analysis_date="2026-12-28",
        quick_provider="ollama",
        deep_provider="google",
    )
    assert "ticker:NVDA" in tags
    assert "quick_provider:ollama" in tags
    assert "deep_provider:google" in tags
    assert "date:2026-12-28" in tags


def test_disabled_langfuse_still_produces_valid_langgraph_config():
    settings = Settings(langfuse_public_key=None, langfuse_secret_key=None)
    ctx = create_tracing_context(settings, ticker="AAPL", analysis_date="2026-12-28", run_id="r42")
    assert ctx.enabled is False
    assert ctx.callbacks == []
    cfg = ctx.langgraph_config(thread_id="AAPL:2026-12-28:r42")
    assert cfg["configurable"]["thread_id"] == "AAPL:2026-12-28:r42"
    assert cfg["metadata"]["langfuse_session_id"] == "AAPL:2026-12-28:r42"
    assert "ticker:AAPL" in cfg["metadata"]["langfuse_tags"]
    ctx.flush()  # safe no-op
