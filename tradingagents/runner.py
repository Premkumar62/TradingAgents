"""High-level orchestration for running and resuming analyses with SQLite checkpointing."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from tradingagents.charts import generate_price_chart
from tradingagents.config import Settings
from tradingagents.graph import build_trading_graph
from tradingagents.llm import ModelTier, create_model_tier
from tradingagents.observability import (
    TracingContext,
    create_tracing_context,
    make_session_id,
    make_thread_id,
)
from tradingagents.reliability import RateLimiter, RetryPolicy
from tradingagents.reporter import save_reports
from tradingagents.schemas import FinalDecision
from tradingagents.storage import ensure_parent_dir, save_decision
from tradingagents.tools import MarketDataClient, default_benchmark_for_ticker


@dataclass
class AnalysisResult:
    """Returned after a completed (or resumed) workflow run."""

    decision: FinalDecision
    state: dict[str, Any]
    thread_id: str
    session_id: str
    md_report_path: str
    json_report_path: str
    html_report_path: str
    chart_path: Optional[str]
    resumed: bool
    tracing_status: str


def _new_run_id() -> str:
    return uuid.uuid4().hex[:8]


def _execute_with_checkpointer(
    *,
    settings: Settings,
    ticker: str,
    analysis_date: str,
    thread_id: str,
    run_id: str,
    resume: bool,
    fast_mode: bool = False,
    model_tier: Optional[ModelTier] = None,
    data_client: Optional[MarketDataClient] = None,
    tracing: Optional[TracingContext] = None,
    on_stage: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> AnalysisResult:
    symbol = ticker.strip().upper()
    retry_policy = RetryPolicy(
        max_retries=settings.max_retries,
        base_delay=settings.retry_base_delay,
        max_delay=settings.retry_max_delay,
    )
    # Separate LLM and yfinance rate limiters so market-data calls never stall LLM calls!
    # In --fast mode, skip min-interval sleeps so parallel waves burst concurrently (RetryPolicy still handles 429s).
    llm_rate_limiter = None if fast_mode else RateLimiter(settings.requests_per_minute)
    data_rate_limiter = RateLimiter(settings.data_requests_per_minute)
    resolved_tier = model_tier or create_model_tier(settings)
    resolved_data = data_client or MarketDataClient(
        retry_policy=retry_policy, rate_limiter=data_rate_limiter
    )
    resolved_tracing = tracing or create_tracing_context(
        settings,
        ticker=symbol,
        analysis_date=analysis_date,
        run_id=run_id,
    )

    ensure_parent_dir(settings.sqlite_db_path)

    with SqliteSaver.from_conn_string(settings.sqlite_db_path) as checkpointer:
        graph = build_trading_graph(
            resolved_tier,
            resolved_data,
            retry_policy=retry_policy,
            rate_limiter=llm_rate_limiter,
            checkpointer=checkpointer,
            fast_mode=fast_mode,
        )
        run_config = resolved_tracing.langgraph_config(thread_id=thread_id)
        snapshot = graph.get_state(run_config)

        actually_resumed = False
        if resume and snapshot.values:
            if not snapshot.next:
                # Thread already finished — return its saved state immediately
                final_state = dict(snapshot.values)
                decision = FinalDecision.model_validate(final_state["final_decision"])
                chart_path = _try_build_chart(resolved_data, symbol, analysis_date, settings, decision)
                md_path, json_path, html_path = save_reports(
                    settings.reports_dir, final_state, decision, chart_path=chart_path
                )
                return AnalysisResult(
                    decision=decision,
                    state=final_state,
                    thread_id=thread_id,
                    session_id=str(final_state.get("session_id", resolved_tracing.session_id)),
                    md_report_path=md_path,
                    json_report_path=json_path,
                    html_report_path=html_path,
                    chart_path=chart_path,
                    resumed=True,
                    tracing_status=resolved_tracing.status_message,
                )
            payload: Optional[dict[str, Any]] = None
            actually_resumed = True
        else:
            benchmark = settings.benchmark_ticker or default_benchmark_for_ticker(symbol)
            payload = {
                "ticker": symbol,
                "analysis_date": analysis_date,
                "run_id": run_id,
                "session_id": resolved_tracing.session_id,
                "benchmark_ticker": benchmark,
                "lookback_days": settings.lookback_days,
                "quick_provider": resolved_tier.quick_provider,
                "quick_model": resolved_tier.quick_model,
                "deep_provider": resolved_tier.deep_provider,
                "deep_model": resolved_tier.deep_model,
                "max_debate_rounds": settings.max_debate_rounds,
                "max_risk_rounds": settings.max_risk_rounds,
                "citations": [],
                "currency": "USD",
                "debate_round": 0,
                "bull_arguments": [],
                "bear_arguments": [],
                "research_debate_transcript": "",
                "risk_round": 0,
                "aggressive_arguments": [],
                "conservative_arguments": [],
                "neutral_arguments": [],
                "risk_debate_transcript": "",
                "completed_stages": [],
                "stage_metrics": [],
            }

        try:
            for update in graph.stream(payload, config=run_config, stream_mode="updates"):
                if isinstance(update, dict) and on_stage is not None:
                    for node_name, node_delta in update.items():
                        on_stage(node_name, node_delta if isinstance(node_delta, dict) else {})
        finally:
            resolved_tracing.flush()

        final_state = dict(graph.get_state(run_config).values)

    if "final_decision" not in final_state:
        raise RuntimeError(f"Workflow ended without a final_decision for thread '{thread_id}'.")

    decision = FinalDecision.model_validate(final_state["final_decision"])
    chart_path = _try_build_chart(resolved_data, symbol, analysis_date, settings, decision)
    md_path, json_path, html_path = save_reports(
        settings.reports_dir, final_state, decision, chart_path=chart_path
    )
    save_decision(
        settings.sqlite_db_path,
        decision,
        thread_id=thread_id,
        session_id=str(final_state.get("session_id", make_session_id(symbol, analysis_date, run_id))),
        quick_model=f"{resolved_tier.quick_provider}/{resolved_tier.quick_model}",
        deep_model=f"{resolved_tier.deep_provider}/{resolved_tier.deep_model}",
        report_path=md_path,
    )
    return AnalysisResult(
        decision=decision,
        state=final_state,
        thread_id=thread_id,
        session_id=str(final_state.get("session_id", resolved_tracing.session_id)),
        md_report_path=md_path,
        json_report_path=json_path,
        html_report_path=html_path,
        chart_path=chart_path,
        resumed=actually_resumed,
        tracing_status=resolved_tracing.status_message,
    )


def _try_build_chart(
    data_client: Any,
    symbol: str,
    analysis_date: str,
    settings: Settings,
    decision: FinalDecision,
) -> Optional[str]:
    if not hasattr(data_client, "get_history"):
        return None
    try:
        df = data_client.get_history(symbol, analysis_date, settings.lookback_days)
        chart_file = Path(settings.reports_dir) / f"{decision.ticker}_{decision.analysis_date}_{decision.run_id}.png"
        return generate_price_chart(df, decision, chart_file)
    except Exception:
        return None


def run_analysis(
    ticker: str,
    settings: Settings,
    *,
    analysis_date: Optional[str] = None,
    run_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    resume_if_exists: bool = False,
    fast_mode: bool = False,
    model_tier: Optional[ModelTier] = None,
    data_client: Optional[MarketDataClient] = None,
    tracing: Optional[TracingContext] = None,
    on_stage: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> AnalysisResult:
    """Run a fresh multi-agent analysis (or resume an interrupted per-ticker thread)."""
    resolved_date = analysis_date or date.today().isoformat()
    resolved_run_id = run_id or _new_run_id()
    resolved_thread_id = thread_id or make_thread_id(
        ticker, resolved_date, None if resume_if_exists else resolved_run_id
    )
    return _execute_with_checkpointer(
        settings=settings,
        ticker=ticker,
        analysis_date=resolved_date,
        thread_id=resolved_thread_id,
        run_id=resolved_run_id,
        resume=resume_if_exists,
        fast_mode=fast_mode,
        model_tier=model_tier,
        data_client=data_client,
        tracing=tracing,
        on_stage=on_stage,
    )


def resume_analysis(
    thread_id: str,
    settings: Settings,
    *,
    model_tier: Optional[ModelTier] = None,
    data_client: Optional[MarketDataClient] = None,
    tracing: Optional[TracingContext] = None,
    on_stage: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> AnalysisResult:
    """Resume an existing SQLite-checkpointed thread from its last completed stage."""
    parts = thread_id.split(":")
    ticker = parts[0] if parts and parts[0] else "UNKNOWN"
    analysis_date = parts[1] if len(parts) >= 2 else date.today().isoformat()
    run_id = parts[2] if len(parts) >= 3 else _new_run_id()
    return _execute_with_checkpointer(
        settings=settings,
        ticker=ticker,
        analysis_date=analysis_date,
        thread_id=thread_id,
        run_id=run_id,
        resume=True,
        model_tier=model_tier,
        data_client=data_client,
        tracing=tracing,
        on_stage=on_stage,
    )
