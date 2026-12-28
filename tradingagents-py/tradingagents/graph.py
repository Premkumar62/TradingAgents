"""Builds and compiles the multi-agent Trading Desk LangGraph workflow."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from tradingagents.agents import (
    make_bear_researcher,
    make_bull_researcher,
    make_fundamentals_analyst,
    make_market_analyst,
    make_news_analyst,
    make_portfolio_manager,
    make_research_manager,
    make_risk_aggressive,
    make_risk_conservative,
    make_risk_neutral,
    make_sentiment_analyst,
    make_trader,
)
from tradingagents.llm import ModelTier
from tradingagents.reliability import RateLimiter, RetryPolicy
from tradingagents.state import TradingDeskState
from tradingagents.tools import MarketDataClient, build_langchain_tools


def _should_continue_research_debate(state: TradingDeskState) -> str:
    """Loop Bull <-> Bear until `max_debate_rounds` is reached, then judge."""
    current = int(state.get("debate_round", 0))
    limit = int(state.get("max_debate_rounds", 2))
    return "bull_researcher" if current < limit else "research_manager"


def _should_continue_risk_debate(state: TradingDeskState) -> str:
    """Loop Aggressive -> Conservative -> Neutral until `max_risk_rounds` is reached."""
    current = int(state.get("risk_round", 0))
    limit = int(state.get("max_risk_rounds", 1))
    return "risk_aggressive" if current < limit else "portfolio_manager"


def build_trading_graph(
    model_tier: ModelTier,
    data_client: MarketDataClient,
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    checkpointer: Any = None,
    fast_mode: bool = False,
) -> Any:
    """Assemble and compile the trading-desk StateGraph.

    Default (`fast_mode=False`, 12 sequential nodes — best for Ollama & per-analyst checkpoints):
      market_analyst -> sentiment_analyst -> news_analyst -> fundamentals_analyst
        -> (bull_researcher <-> bear_researcher) x max_debate_rounds
        -> research_manager -> trader
        -> (risk_aggressive -> risk_conservative -> risk_neutral) x max_risk_rounds
        -> portfolio_manager -> END

    Fast (`fast_mode=True`, 6 parallel waves — ~4x-5x faster on cloud APIs like Gemini):
      parallel_analysts (4 concurrent) -> parallel_research_debate (Bull+Bear concurrent)
        -> research_manager -> trader
        -> parallel_risk_debate (Agg+Con+Neu concurrent) -> portfolio_manager -> END
    """
    tools = build_langchain_tools(data_client)
    quick_llm = model_tier.quick_think_llm
    deep_llm = model_tier.deep_think_llm
    quick_name = f"{model_tier.quick_provider}/{model_tier.quick_model}"
    deep_name = f"{model_tier.deep_provider}/{model_tier.deep_model}"

    market_fn = make_market_analyst(
        quick_llm, tools, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    sentiment_fn = make_sentiment_analyst(
        quick_llm, tools, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    news_fn = make_news_analyst(
        quick_llm, tools, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    fundamentals_fn = make_fundamentals_analyst(
        quick_llm, tools, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    bull_fn = make_bull_researcher(
        quick_llm, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    bear_fn = make_bear_researcher(
        quick_llm, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    rm_fn = make_research_manager(
        deep_llm, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=deep_name
    )
    trader_fn = make_trader(
        deep_llm, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=deep_name
    )
    agg_fn = make_risk_aggressive(
        quick_llm, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    con_fn = make_risk_conservative(
        quick_llm, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    neu_fn = make_risk_neutral(
        quick_llm, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=quick_name
    )
    pm_fn = make_portfolio_manager(
        deep_llm, retry_policy=retry_policy, rate_limiter=rate_limiter, model_name=deep_name
    )

    builder = StateGraph(TradingDeskState)

    if fast_mode:
        def parallel_analysts(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
            ticker = state["ticker"]
            as_of = state["analysis_date"]
            lookback = int(state.get("lookback_days", 365))
            benchmark = state.get("benchmark_ticker", "SPY")
            # Pre-seed exact citation records so concurrent workers share deterministic [1..5] IDs
            seeded_citations = [
                {"id": 1, "tool": "quote", "query": f"{ticker} snapshot", "source": "yfinance", "as_of": as_of},
                {
                    "id": 2,
                    "tool": "technicals_and_risk",
                    "query": f"{ticker} {lookback}d daily vs {benchmark}",
                    "source": "computed from yfinance",
                    "as_of": as_of,
                },
                {
                    "id": 3,
                    "tool": "sentiment_signals",
                    "query": f"{ticker} headline tone & analyst consensus",
                    "source": "yfinance + lexicon score",
                    "as_of": as_of,
                },
                {"id": 4, "tool": "news", "query": f"{ticker} latest headlines", "source": "yfinance", "as_of": as_of},
                {
                    "id": 5,
                    "tool": "fundamentals",
                    "query": f"{ticker} ratios & annual statements",
                    "source": "yfinance",
                    "as_of": as_of,
                },
            ]
            worker_state: TradingDeskState = {
                **state,
                "citations": seeded_citations,
                "completed_stages": [],
                "stage_metrics": [],
            }
            with ThreadPoolExecutor(max_workers=4) as pool:
                f_mkt = pool.submit(market_fn, dict(worker_state), config)
                f_sent = pool.submit(sentiment_fn, dict(worker_state), config)
                f_news = pool.submit(news_fn, dict(worker_state), config)
                f_fund = pool.submit(fundamentals_fn, dict(worker_state), config)
                r_mkt = f_mkt.result()
                r_sent = f_sent.result()
                r_news = f_news.result()
                r_fund = f_fund.result()

            merged_stages = list(state.get("completed_stages") or []) + [
                "market_analyst",
                "sentiment_analyst",
                "news_analyst",
                "fundamentals_analyst",
            ]
            merged_metrics = (
                list(state.get("stage_metrics") or [])
                + list(r_mkt.get("stage_metrics") or [])
                + list(r_sent.get("stage_metrics") or [])
                + list(r_news.get("stage_metrics") or [])
                + list(r_fund.get("stage_metrics") or [])
            )
            return {
                "market_report": r_mkt["market_report"],
                "reference_price": r_mkt.get("reference_price"),
                "currency": r_mkt.get("currency", "USD"),
                "sentiment_report": r_sent["sentiment_report"],
                "news_report": r_news["news_report"],
                "fundamentals_report": r_fund["fundamentals_report"],
                "citations": seeded_citations,
                "completed_stages": merged_stages,
                "stage_metrics": merged_metrics,
            }

        def parallel_research_debate(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
            worker_state: TradingDeskState = {
                **state,
                "completed_stages": [],
                "stage_metrics": [],
            }
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_bull = pool.submit(bull_fn, dict(worker_state), config)
                f_bear = pool.submit(bear_fn, dict(worker_state), config)
                r_bull = f_bull.result()
                r_bear = f_bear.result()

            bull_args = list(state.get("bull_arguments") or []) + [r_bull["bull_arguments"][-1]]
            bear_args = list(state.get("bear_arguments") or []) + [r_bear["bear_arguments"][-1]]
            bull_text = r_bull["research_debate_transcript"]
            bear_text = r_bear["research_debate_transcript"]
            transcript = f"{bull_text}\n\n{bear_text}".strip()
            return {
                "debate_round": int(state.get("debate_round", 0)) + 1,
                "bull_arguments": bull_args,
                "bear_arguments": bear_args,
                "research_debate_transcript": transcript,
                "completed_stages": list(state.get("completed_stages") or [])
                + list(r_bull.get("completed_stages") or [])
                + list(r_bear.get("completed_stages") or []),
                "stage_metrics": list(state.get("stage_metrics") or [])
                + list(r_bull.get("stage_metrics") or [])
                + list(r_bear.get("stage_metrics") or []),
            }

        def parallel_risk_debate(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
            worker_state: TradingDeskState = {
                **state,
                "completed_stages": [],
                "stage_metrics": [],
            }
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_agg = pool.submit(agg_fn, dict(worker_state), config)
                f_con = pool.submit(con_fn, dict(worker_state), config)
                f_neu = pool.submit(neu_fn, dict(worker_state), config)
                r_agg = f_agg.result()
                r_con = f_con.result()
                r_neu = f_neu.result()

            transcript = "\n\n".join(
                [
                    r_agg["risk_debate_transcript"],
                    r_con["risk_debate_transcript"],
                    r_neu["risk_debate_transcript"],
                ]
            ).strip()
            return {
                "risk_round": int(state.get("risk_round", 0)) + 1,
                "aggressive_arguments": list(state.get("aggressive_arguments") or [])
                + [r_agg["aggressive_arguments"][-1]],
                "conservative_arguments": list(state.get("conservative_arguments") or [])
                + [r_con["conservative_arguments"][-1]],
                "neutral_arguments": list(state.get("neutral_arguments") or [])
                + [r_neu["neutral_arguments"][-1]],
                "risk_debate_transcript": transcript,
                "completed_stages": list(state.get("completed_stages") or [])
                + list(r_agg.get("completed_stages") or [])
                + list(r_con.get("completed_stages") or [])
                + list(r_neu.get("completed_stages") or []),
                "stage_metrics": list(state.get("stage_metrics") or [])
                + list(r_agg.get("stage_metrics") or [])
                + list(r_con.get("stage_metrics") or [])
                + list(r_neu.get("stage_metrics") or []),
            }

        builder.add_node("parallel_analysts", parallel_analysts)
        builder.add_node("parallel_research_debate", parallel_research_debate)
        builder.add_node("research_manager", rm_fn)
        builder.add_node("trader", trader_fn)
        builder.add_node("parallel_risk_debate", parallel_risk_debate)
        builder.add_node("portfolio_manager", pm_fn)

        builder.add_edge(START, "parallel_analysts")
        builder.add_edge("parallel_analysts", "parallel_research_debate")
        builder.add_edge("parallel_research_debate", "research_manager")
        builder.add_edge("research_manager", "trader")
        builder.add_edge("trader", "parallel_risk_debate")
        builder.add_edge("parallel_risk_debate", "portfolio_manager")
        builder.add_edge("portfolio_manager", END)
        return builder.compile(checkpointer=checkpointer)

    # Sequential 12-node trading desk (resumable after every individual stage)
    builder.add_node("market_analyst", market_fn)
    builder.add_node("sentiment_analyst", sentiment_fn)
    builder.add_node("news_analyst", news_fn)
    builder.add_node("fundamentals_analyst", fundamentals_fn)
    builder.add_node("bull_researcher", bull_fn)
    builder.add_node("bear_researcher", bear_fn)
    builder.add_node("research_manager", rm_fn)
    builder.add_node("trader", trader_fn)
    builder.add_node("risk_aggressive", agg_fn)
    builder.add_node("risk_conservative", con_fn)
    builder.add_node("risk_neutral", neu_fn)
    builder.add_node("portfolio_manager", pm_fn)

    builder.add_edge(START, "market_analyst")
    builder.add_edge("market_analyst", "sentiment_analyst")
    builder.add_edge("sentiment_analyst", "news_analyst")
    builder.add_edge("news_analyst", "fundamentals_analyst")
    builder.add_edge("fundamentals_analyst", "bull_researcher")

    builder.add_edge("bull_researcher", "bear_researcher")
    builder.add_conditional_edges(
        "bear_researcher",
        _should_continue_research_debate,
        {
            "bull_researcher": "bull_researcher",
            "research_manager": "research_manager",
        },
    )

    builder.add_edge("research_manager", "trader")
    builder.add_edge("trader", "risk_aggressive")
    builder.add_edge("risk_aggressive", "risk_conservative")
    builder.add_edge("risk_conservative", "risk_neutral")
    builder.add_conditional_edges(
        "risk_neutral",
        _should_continue_risk_debate,
        {
            "risk_aggressive": "risk_aggressive",
            "portfolio_manager": "portfolio_manager",
        },
    )

    builder.add_edge("portfolio_manager", END)
    return builder.compile(checkpointer=checkpointer)


def render_workflow_mermaid() -> str:
    """Return a clean Mermaid diagram of the trading-desk workflow for docs/CLI."""
    return """flowchart TD
    START([START]) --> market[Market Analyst<br/>quick_think_llm]
    market --> sentiment[Sentiment Analyst<br/>quick_think_llm]
    sentiment --> news[News Analyst<br/>quick_think_llm]
    news --> fundamentals[Fundamentals Analyst<br/>quick_think_llm]
    fundamentals --> bull[Bull Researcher<br/>quick_think_llm]
    bull --> bear[Bear Researcher<br/>quick_think_llm]
    bear -->|more rounds| bull
    bear -->|debate complete| rm[Research Manager<br/>deep_think_llm]
    rm --> trader[Trader<br/>deep_think_llm]
    trader --> agg[Risk: Aggressive<br/>quick_think_llm]
    agg --> con[Risk: Conservative<br/>quick_think_llm]
    con --> neu[Risk: Neutral<br/>quick_think_llm]
    neu -->|more rounds| agg
    neu -->|risk complete| pm[Portfolio Manager<br/>deep_think_llm + Pydantic 5-tier]
    pm --> FINISH([END])"""
