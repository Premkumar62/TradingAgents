"""LangGraph shared state passed across every trading-desk stage.

All values are plain JSON/msgpack-serializable Python types so LangGraph's
SqliteSaver can cleanly checkpoint and resume at any stage boundary.
"""

from __future__ import annotations

from typing import TypedDict


class TradingDeskState(TypedDict, total=False):
    # --- Run identity ---
    ticker: str
    analysis_date: str
    run_id: str
    session_id: str          # Format: TICKER:DATE:run_id
    benchmark_ticker: str
    lookback_days: int
    quick_provider: str
    quick_model: str
    deep_provider: str
    deep_model: str

    # --- Loop limits ---
    max_debate_rounds: int
    max_risk_rounds: int

    # --- Citations (JSON dicts matching Citation schema) ---
    citations: list[dict]

    # --- Stage 1: Analyst reports (quick_think_llm) ---
    market_report: str
    sentiment_report: str
    news_report: str
    fundamentals_report: str
    reference_price: float | None
    currency: str
    price_history_records: list[dict]

    # --- Stage 2: Bull vs Bear research debate ---
    debate_round: int
    bull_arguments: list[str]
    bear_arguments: list[str]
    research_debate_transcript: str
    research_synthesis: str

    # --- Stage 3: Trader proposal ---
    trader_plan: str
    trade_proposal: dict

    # --- Stage 4: 3-way Risk debate (Aggressive / Conservative / Neutral) ---
    risk_round: int
    aggressive_arguments: list[str]
    conservative_arguments: list[str]
    neutral_arguments: list[str]
    risk_debate_transcript: str

    # --- Stage 5: Portfolio Manager final 5-tier Pydantic decision ---
    final_decision: dict
    final_rating: str
    completed_stages: list[str]

    # --- Telemetry (latency & token usage per stage) ---
    stage_metrics: list[dict]
