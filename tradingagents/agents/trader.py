"""Stage 3: Trader node turning the research synthesis into a concrete TradeProposal."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Optional

from langchain_core.runnables import RunnableConfig

from tradingagents.agents.helpers import (
    append_metric,
    append_stage,
    build_stage_config,
    extract_json_object,
    invoke_llm_with_metrics,
)
from tradingagents.reliability import RateLimiter, RetryPolicy, call_with_retry
from tradingagents.schemas import DecisionRating, TradeProposal
from tradingagents.state import TradingDeskState

NodeFn = Callable[[TradingDeskState, RunnableConfig], dict[str, Any]]


def _format_proposal_markdown(proposal: TradeProposal) -> str:
    return (
        f"Proposed Action: **{proposal.action.value}**\n"
        f"Time Horizon: {proposal.time_horizon}\n"
        f"Suggested Allocation: {proposal.suggested_position_pct:.1f}%\n"
        f"Target Price: {proposal.target_price if proposal.target_price is not None else 'N/A'}\n"
        f"Stop-Loss Price: {proposal.stop_loss_price if proposal.stop_loss_price is not None else 'N/A'}\n"
        f"Entry Strategy: {proposal.entry_strategy}\n"
        f"Rationale: {proposal.rationale}"
    )


def make_trader(
    deep_llm: Any,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "deep",
) -> NodeFn:
    """Create the Trader node using deep_think_llm to draft a structured TradeProposal."""

    def trader(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        ticker = state["ticker"]
        ref_price = state.get("reference_price")
        stage_cfg = build_stage_config(config, stage="trader", tier="deep", model=model_name)

        system_prompt = (
            "You are the Desk Trader. Translate the research synthesis into a concrete, "
            "disciplined trade proposal (research simulation only). Choose a 5-tier rating: "
            "STRONG_BUY, BUY, HOLD, SELL, or STRONG_SELL. Propose realistic entry strategy, "
            "target price, stop-loss price, time horizon, and illustrative portfolio % allocation "
            "(conservative sizing, typically 0-15% for a single stock). Keep inline [n] citations."
        )
        user_prompt = (
            f"Ticker: {ticker} | Date: {state['analysis_date']} | Reference Price: {ref_price}\n\n"
            f"=== RESEARCH SYNTHESIS ===\n{state.get('research_synthesis', '')}\n\n"
            f"=== MARKET SNAPSHOT ===\n{state.get('market_report', '')}\n\n"
            f"=== FUNDAMENTALS SNAPSHOT ===\n{state.get('fundamentals_report', '')}\n\n"
            "Return JSON matching TradeProposal fields: action, entry_strategy, target_price, "
            "stop_loss_price, suggested_position_pct, time_horizon, rationale."
        )

        proposal: Optional[TradeProposal] = None
        start = time.perf_counter()
        tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        # Preferred path: native LangChain structured output (Ollama/OpenAI/Gemini/Anthropic)
        if hasattr(deep_llm, "with_structured_output"):
            try:
                structured = deep_llm.with_structured_output(TradeProposal)

                def _call_structured() -> TradeProposal:
                    res = structured.invoke(
                        [("system", system_prompt), ("human", user_prompt)],
                        config=stage_cfg,
                    )
                    if isinstance(res, TradeProposal):
                        return res
                    return TradeProposal.model_validate(res)

                proposal = call_with_retry(
                    _call_structured,
                    policy=retry_policy,
                    rate_limiter=rate_limiter,
                    label="trader_structured",
                )
            except Exception:
                proposal = None

        # Fallback path for models without native structured output
        if proposal is None:
            raw, fallback_metric = invoke_llm_with_metrics(
                deep_llm,
                system_prompt + " Respond with valid JSON only.",
                user_prompt,
                config=stage_cfg,
                retry_policy=retry_policy,
                rate_limiter=rate_limiter,
                label="trader_json_fallback",
            )
            tokens = {
                "input_tokens": int(fallback_metric["input_tokens"]),
                "output_tokens": int(fallback_metric["output_tokens"]),
                "total_tokens": int(fallback_metric["total_tokens"]),
            }
            try:
                proposal = TradeProposal.model_validate(extract_json_object(raw))
            except Exception:
                proposal = TradeProposal(
                    action=DecisionRating.HOLD,
                    entry_strategy="Wait for clearer confirmation before allocating capital.",
                    target_price=None,
                    stop_loss_price=None,
                    suggested_position_pct=0.0,
                    time_horizon="MEDIUM_TERM",
                    rationale=raw[:600] or "Fallback hold proposal due to unparseable trader output.",
                )

        metric = {
            "stage": "trader",
            "duration_s": round(time.perf_counter() - start, 2),
            **tokens,
        }
        return {
            "trade_proposal": proposal.model_dump(mode="json"),
            "trader_plan": _format_proposal_markdown(proposal)
            + f"\n\n(JSON snapshot: {json.dumps(proposal.model_dump(mode='json'))})",
            "completed_stages": append_stage(state.get("completed_stages"), "trader"),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return trader
