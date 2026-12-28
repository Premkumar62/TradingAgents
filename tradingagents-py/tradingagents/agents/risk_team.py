"""Stage 4: 3-way Risk Management debate (Aggressive, Conservative, Neutral)."""

from __future__ import annotations

from typing import Any, Callable, Optional

from langchain_core.runnables import RunnableConfig

from tradingagents.agents.helpers import (
    append_metric,
    append_stage,
    build_stage_config,
    invoke_llm_with_metrics,
    last_item,
)
from tradingagents.reliability import RateLimiter, RetryPolicy
from tradingagents.state import TradingDeskState

NodeFn = Callable[[TradingDeskState, RunnableConfig], dict[str, Any]]


def _risk_context(state: TradingDeskState) -> str:
    return (
        f"Ticker: {state['ticker']} | Date: {state['analysis_date']}\n\n"
        f"=== TRADER PROPOSAL ===\n{state.get('trader_plan', '')}\n\n"
        f"=== RESEARCH SYNTHESIS ===\n{state.get('research_synthesis', '')}\n\n"
        f"=== MARKET RISK DATA ===\n{state.get('market_report', '')}"
    )


def make_risk_aggressive(
    quick_llm: Any,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> NodeFn:
    def risk_aggressive(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        round_num = int(state.get("risk_round", 0)) + 1
        stage_cfg = build_stage_config(
            config, stage=f"risk_aggressive_r{round_num}", tier="quick", model=model_name
        )
        prior_neutral = last_item(
            state.get("neutral_arguments"), "No prior neutral critique yet (opening round)."
        )
        system_prompt = (
            "You are the Aggressive (Risk-Seeking) Analyst on the Risk Committee. "
            "Argue why the desk should lean into the upside opportunity, avoid excessive caution, "
            "and highlight asymmetric reward-to-risk. Cite figures inline [n]. Keep it 120-180 words."
        )
        user_prompt = (
            f"{_risk_context(state)}\n\n"
            f"Risk Round {round_num} — Prior Neutral View:\n{prior_neutral}"
        )
        arg, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label=f"risk_aggressive_r{round_num}",
        )
        args = list(state.get("aggressive_arguments") or []) + [f"[Round {round_num}] {arg}"]
        transcript = (state.get("risk_debate_transcript") or "").strip()
        transcript = f"{transcript}\n\n### Aggressive Risk Analyst (Round {round_num})\n{arg}".strip()
        return {
            "aggressive_arguments": args,
            "risk_debate_transcript": transcript,
            "completed_stages": append_stage(
                state.get("completed_stages"), f"risk_aggressive_r{round_num}"
            ),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return risk_aggressive


def make_risk_conservative(
    quick_llm: Any,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> NodeFn:
    def risk_conservative(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        round_num = int(state.get("risk_round", 0)) + 1
        stage_cfg = build_stage_config(
            config, stage=f"risk_conservative_r{round_num}", tier="quick", model=model_name
        )
        prior_agg = last_item(state.get("aggressive_arguments"))
        system_prompt = (
            "You are the Conservative (Risk-Averse) Analyst on the Risk Committee. "
            "Focus on capital preservation, max drawdown, 1-day VaR/CVaR tail risk, leverage, "
            "valuation compression, and concrete downside triggers. Counter the Aggressive view. "
            "Cite figures inline [n]. Keep it 120-180 words."
        )
        user_prompt = (
            f"{_risk_context(state)}\n\n"
            f"Risk Round {round_num} — Aggressive View to challenge:\n{prior_agg}"
        )
        arg, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label=f"risk_conservative_r{round_num}",
        )
        args = list(state.get("conservative_arguments") or []) + [f"[Round {round_num}] {arg}"]
        transcript = (state.get("risk_debate_transcript") or "").strip()
        transcript = (
            f"{transcript}\n\n### Conservative Risk Analyst (Round {round_num})\n{arg}".strip()
        )
        return {
            "conservative_arguments": args,
            "risk_debate_transcript": transcript,
            "completed_stages": append_stage(
                state.get("completed_stages"), f"risk_conservative_r{round_num}"
            ),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return risk_conservative


def make_risk_neutral(
    quick_llm: Any,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> NodeFn:
    def risk_neutral(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        round_num = int(state.get("risk_round", 0)) + 1
        stage_cfg = build_stage_config(
            config, stage=f"risk_neutral_r{round_num}", tier="quick", model=model_name
        )
        prior_agg = last_item(state.get("aggressive_arguments"))
        prior_con = last_item(state.get("conservative_arguments"))
        system_prompt = (
            "You are the Neutral Risk Analyst on the Risk Committee. "
            "Balance the Aggressive and Conservative arguments objectively, recommending "
            "calibrated position sizing, stop-loss placement, and early-warning risk triggers. "
            "Cite figures inline [n]. Keep it 120-180 words."
        )
        user_prompt = (
            f"{_risk_context(state)}\n\n"
            f"Risk Round {round_num}:\n"
            f"Aggressive view:\n{prior_agg}\n\n"
            f"Conservative view:\n{prior_con}"
        )
        arg, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label=f"risk_neutral_r{round_num}",
        )
        args = list(state.get("neutral_arguments") or []) + [f"[Round {round_num}] {arg}"]
        transcript = (state.get("risk_debate_transcript") or "").strip()
        transcript = f"{transcript}\n\n### Neutral Risk Analyst (Round {round_num})\n{arg}".strip()
        return {
            "risk_round": round_num,
            "neutral_arguments": args,
            "risk_debate_transcript": transcript,
            "completed_stages": append_stage(
                state.get("completed_stages"), f"risk_neutral_r{round_num}"
            ),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return risk_neutral
