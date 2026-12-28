"""Stage 5: Portfolio Manager producing a 5-tier Pydantic-validated FinalDecision."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Optional

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from tradingagents.agents.helpers import (
    append_metric,
    append_stage,
    build_stage_config,
    extract_json_object,
    invoke_llm_with_metrics,
)
from tradingagents.reliability import RateLimiter, RetryPolicy, call_with_retry
from tradingagents.schemas import FinalDecision, FinalDecisionDraft
from tradingagents.state import TradingDeskState
from tradingagents.tools.citations import sanitize_citation_markers

NodeFn = Callable[[TradingDeskState, RunnableConfig], dict[str, Any]]


def _to_final_decision(
    draft: FinalDecisionDraft,
    state: TradingDeskState,
) -> FinalDecision:
    all_cids = [int(c["id"]) for c in (state.get("citations") or []) if "id" in c]
    chosen_cids = draft.citation_ids or all_cids
    # Keep only IDs that actually exist in our recorded evidence list
    valid_cids = [cid for cid in chosen_cids if not all_cids or cid in all_cids] or all_cids
    clean = lambda text: sanitize_citation_markers(text, valid_ids=all_cids or None)
    return FinalDecision(
        ticker=state["ticker"],
        analysis_date=state["analysis_date"],
        run_id=state["run_id"],
        currency=str(state.get("currency") or "USD").upper(),
        rating=draft.rating,
        confidence=draft.confidence,
        conviction=draft.conviction,
        risk_level=draft.risk_level,
        time_horizon=draft.time_horizon,
        suggested_position_pct=draft.suggested_position_pct,
        entry_price=draft.entry_price if draft.entry_price is not None else state.get("reference_price"),
        target_price=draft.target_price,
        stop_loss_price=draft.stop_loss_price,
        executive_summary=clean(draft.executive_summary),
        bull_case_summary=clean(draft.bull_case_summary),
        bear_case_summary=clean(draft.bear_case_summary),
        key_catalysts=[clean(item) for item in draft.key_catalysts],
        key_risks=[clean(item) for item in draft.key_risks],
        risk_mitigations=[clean(item) for item in draft.risk_mitigations],
        action_plan=clean(draft.action_plan),
        citation_ids=valid_cids,
    )


def make_portfolio_manager(
    deep_llm: Any,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "deep",
) -> NodeFn:
    """Create the Portfolio Manager judge node outputting a validated 5-tier FinalDecision."""

    def portfolio_manager(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        stage_cfg = build_stage_config(
            config, stage="portfolio_manager", tier="deep", model=model_name
        )
        citation_ids = [int(c["id"]) for c in (state.get("citations") or []) if "id" in c]

        system_prompt = (
            "You are the Portfolio Manager making the final investment decision (research simulation "
            "only; no real trade is placed). Output a rigorous 5-tier rating: "
            "STRONG_BUY, BUY, HOLD, SELL, or STRONG_SELL. "
            "Keep your rating strictly consistent with your executive_summary, and populate "
            "target_price, stop_loss_price, key_catalysts, and key_risks fields directly (do not "
            "leave them blank when you mention numbers in prose). "
            "Ensure confidence is in [0.0, 1.0]. For BUY/STRONG_BUY, target_price must exceed "
            "stop_loss_price. For SELL/STRONG_SELL, target_price must be below stop_loss_price. "
            f"Use only positive bracket IDs from {citation_ids} (never negative IDs like [-2])."
        )
        user_prompt = (
            f"Ticker: {state['ticker']} | Date: {state['analysis_date']} | "
            f"Currency: {state.get('currency', 'USD')} | "
            f"Reference Price: {state.get('reference_price')}\n\n"
            f"=== RESEARCH SYNTHESIS ===\n{state.get('research_synthesis', '')}\n\n"
            f"=== TRADER PROPOSAL ===\n{state.get('trader_plan', '')}\n\n"
            f"=== 3-WAY RISK DEBATE ===\n{state.get('risk_debate_transcript', '')}\n\n"
            "Return the complete decision adhering strictly to the FinalDecisionDraft schema."
        )

        decision: Optional[FinalDecision] = None
        last_error: Optional[Exception] = None
        start = time.perf_counter()
        tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        # Attempt 1: native Pydantic structured output
        if hasattr(deep_llm, "with_structured_output"):
            try:
                structured = deep_llm.with_structured_output(FinalDecisionDraft)

                def _call_structured() -> FinalDecisionDraft:
                    res = structured.invoke(
                        [("system", system_prompt), ("human", user_prompt)],
                        config=stage_cfg,
                    )
                    if isinstance(res, FinalDecisionDraft):
                        return res
                    return FinalDecisionDraft.model_validate(res)

                draft = call_with_retry(
                    _call_structured,
                    policy=retry_policy,
                    rate_limiter=rate_limiter,
                    label="portfolio_manager_structured",
                )
                decision = _to_final_decision(draft, state)
            except Exception as exc:
                last_error = exc

        # Attempt 2: JSON prompt fallback (+ one Pydantic validation repair retry)
        if decision is None:
            schema_hint = json.dumps(FinalDecisionDraft.model_json_schema(), indent=2)
            json_user_prompt = (
                f"{user_prompt}\n\n"
                f"Respond ONLY with a single JSON object matching this schema:\n{schema_hint}"
            )
            for repair_attempt in range(2):
                prompt_text = json_user_prompt
                if repair_attempt == 1 and last_error is not None:
                    prompt_text += (
                        f"\n\nYour previous JSON failed Pydantic validation with:\n{last_error}\n"
                        "Fix every validation error and return ONLY the corrected JSON object."
                    )
                raw, fallback_metric = invoke_llm_with_metrics(
                    deep_llm,
                    system_prompt + " Output valid JSON only — no markdown prose outside the JSON.",
                    prompt_text,
                    config=stage_cfg,
                    retry_policy=retry_policy,
                    rate_limiter=rate_limiter,
                    label=f"portfolio_manager_json_attempt_{repair_attempt + 1}",
                )
                tokens["input_tokens"] += int(fallback_metric["input_tokens"])
                tokens["output_tokens"] += int(fallback_metric["output_tokens"])
                tokens["total_tokens"] += int(fallback_metric["total_tokens"])
                try:
                    draft = FinalDecisionDraft.model_validate(extract_json_object(raw))
                    decision = _to_final_decision(draft, state)
                    break
                except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                    last_error = exc

        if decision is None:
            raise ValueError(
                f"Portfolio Manager failed to produce a valid 5-tier FinalDecision: {last_error}"
            )

        metric = {
            "stage": "portfolio_manager",
            "duration_s": round(time.perf_counter() - start, 2),
            **tokens,
        }
        return {
            "final_decision": decision.model_dump(mode="json"),
            "final_rating": decision.rating.value,
            "completed_stages": append_stage(state.get("completed_stages"), "portfolio_manager"),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return portfolio_manager
