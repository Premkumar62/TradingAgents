"""Stage 2: Bull vs Bear Researcher debate (quick_think_llm) + Research Manager (deep_think_llm)."""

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


def _research_context(state: TradingDeskState) -> str:
    return (
        f"Ticker: {state['ticker']} | Date: {state['analysis_date']}\n\n"
        f"=== MARKET REPORT ===\n{state.get('market_report', '')}\n\n"
        f"=== SENTIMENT REPORT ===\n{state.get('sentiment_report', '')}\n\n"
        f"=== NEWS REPORT ===\n{state.get('news_report', '')}\n\n"
        f"=== FUNDAMENTALS REPORT ===\n{state.get('fundamentals_report', '')}"
    )


def make_bull_researcher(
    quick_llm: Any,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> NodeFn:
    def bull_researcher(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        round_num = int(state.get("debate_round", 0)) + 1
        stage_cfg = build_stage_config(
            config, stage=f"bull_researcher_r{round_num}", tier="quick", model=model_name
        )
        prior_bear = last_item(state.get("bear_arguments"), "No bear argument yet (opening round).")
        system_prompt = (
            "You are the Bull Researcher. Build the strongest evidence-backed case FOR buying "
            "or holding the stock, and directly rebut the Bear's latest points. Keep inline [n] citations. "
            "Stay concise (180-250 words)."
        )
        user_prompt = (
            f"{_research_context(state)}\n\n"
            f"Debate Round {round_num} — Latest Bear Argument to rebut:\n{prior_bear}"
        )
        arg, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label=f"bull_researcher_r{round_num}",
        )
        bull_list = list(state.get("bull_arguments") or []) + [f"[Round {round_num}] {arg}"]
        transcript = (state.get("research_debate_transcript") or "").strip()
        transcript = f"{transcript}\n\n### Bull Researcher (Round {round_num})\n{arg}".strip()
        return {
            "bull_arguments": bull_list,
            "research_debate_transcript": transcript,
            "completed_stages": append_stage(
                state.get("completed_stages"), f"bull_researcher_r{round_num}"
            ),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return bull_researcher


def make_bear_researcher(
    quick_llm: Any,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> NodeFn:
    def bear_researcher(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        round_num = int(state.get("debate_round", 0)) + 1
        stage_cfg = build_stage_config(
            config, stage=f"bear_researcher_r{round_num}", tier="quick", model=model_name
        )
        prior_bull = last_item(state.get("bull_arguments"))
        system_prompt = (
            "You are the Bear Researcher. Build the strongest evidence-backed case AGAINST "
            "the stock (valuation risk, technical weakness, macro/news threats, balance-sheet risk), "
            "and directly rebut the Bull's latest points. Keep inline [n] citations. "
            "Stay concise (180-250 words)."
        )
        user_prompt = (
            f"{_research_context(state)}\n\n"
            f"Debate Round {round_num} — Latest Bull Argument to rebut:\n{prior_bull}"
        )
        arg, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label=f"bear_researcher_r{round_num}",
        )
        bear_list = list(state.get("bear_arguments") or []) + [f"[Round {round_num}] {arg}"]
        transcript = (state.get("research_debate_transcript") or "").strip()
        transcript = f"{transcript}\n\n### Bear Researcher (Round {round_num})\n{arg}".strip()
        return {
            "debate_round": round_num,
            "bear_arguments": bear_list,
            "research_debate_transcript": transcript,
            "completed_stages": append_stage(
                state.get("completed_stages"), f"bear_researcher_r{round_num}"
            ),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return bear_researcher


def make_research_manager(
    deep_llm: Any,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "deep",
) -> NodeFn:
    """Deep-reasoning judge that synthesizes the Bull vs Bear debate into a balanced verdict."""

    def research_manager(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        stage_cfg = build_stage_config(
            config, stage="research_manager", tier="deep", model=model_name
        )
        system_prompt = (
            "You are the Head of Research (deep-reasoning judge). Weigh the 4 analyst reports "
            "and the Bull vs Bear debate objectively. Identify: (1) where the evidence is strongest, "
            "(2) unresolved disagreements, (3) which side won the debate, and "
            "(4) a directional lean on the 5-tier scale: STRONG_BUY / BUY / HOLD / SELL / STRONG_SELL. "
            "Preserve inline [n] citations. Keep it crisp (220-320 words)."
        )
        user_prompt = (
            f"{_research_context(state)}\n\n"
            f"=== BULL vs BEAR DEBATE ===\n{state.get('research_debate_transcript', '')}"
        )
        synthesis, metric = invoke_llm_with_metrics(
            deep_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label="research_manager",
        )
        return {
            "research_synthesis": synthesis,
            "completed_stages": append_stage(state.get("completed_stages"), "research_manager"),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return research_manager
