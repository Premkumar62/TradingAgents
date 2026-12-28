"""Stage 1 analyst nodes (Market, Sentiment, News, Fundamentals) using quick_think_llm.

Each analyst fetches authoritative data via LangChain @tool calls (so Langfuse
traces every tool call AND we record exact numbered [1], [2] citations), then
asks `quick_think_llm` to synthesize a concise, evidence-grounded memo.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from langchain_core.runnables import RunnableConfig

from tradingagents.agents.helpers import (
    append_metric,
    append_stage,
    build_stage_config,
    invoke_llm_with_metrics,
)
from tradingagents.reliability import RateLimiter, RetryPolicy
from tradingagents.state import TradingDeskState
from tradingagents.tools.citations import add_citation

AnalystNode = Callable[[TradingDeskState, RunnableConfig], dict[str, Any]]


def _extract_quote_fields(quote_json: str) -> tuple[Optional[float], str]:
    try:
        data = json.loads(quote_json)
        currency = str(data.get("currency") or "USD").upper()
        price = data.get("price")
        if price is not None and float(price) > 0:
            return float(price), currency
        return None, currency
    except (ValueError, TypeError):
        return None, "USD"


def make_market_analyst(
    quick_llm: Any,
    tools: dict[str, Any],
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> AnalystNode:
    """Analyze price trend, moving averages, RSI/MACD, volatility, VaR/CVaR, and beta."""

    def market_analyst(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        ticker = state["ticker"]
        analysis_date = state["analysis_date"]
        lookback_days = int(state.get("lookback_days", 365))
        benchmark = state.get("benchmark_ticker", "SPY")
        stage_cfg = build_stage_config(config, stage="market_analyst", tier="quick", model=model_name)

        quote_raw = tools["fetch_quote"].invoke(
            {"ticker": ticker, "analysis_date": analysis_date}, config=stage_cfg
        )
        tech_raw = tools["fetch_technicals_and_risk"].invoke(
            {
                "ticker": ticker,
                "analysis_date": analysis_date,
                "lookback_days": lookback_days,
                "benchmark_ticker": benchmark,
            },
            config=stage_cfg,
        )

        citations, quote_cid = add_citation(
            state.get("citations"),
            tool="quote",
            query=f"{ticker} snapshot",
            source="yfinance",
            as_of=analysis_date,
        )
        citations, tech_cid = add_citation(
            citations,
            tool="technicals_and_risk",
            query=f"{ticker} {lookback_days}d daily vs {benchmark}",
            source="computed from yfinance",
            as_of=analysis_date,
        )

        system_prompt = (
            "You are the Market & Technical Analyst on a trading desk. "
            "Write a concise, evidence-based memo (250-350 words) covering trend, moving averages, "
            "RSI/MACD momentum, Bollinger Bands & ATR volatility, 20-day support/resistance, "
            "drawdowns, 1-day 95% VaR/CVaR, and beta vs benchmark. "
            "Use the pre-computed `day_change`, `day_change_pct`, and `day_direction` fields verbatim "
            "so you never flip UP vs DOWN. Include the quote `currency` next to prices. "
            "Cite EVERY figure inline with positive bracket IDs ([1], [2], etc.). "
            "Never invent numbers not present in the tool data."
        )
        user_prompt = (
            f"Ticker: {ticker} | Date: {analysis_date}\n\n"
            f"[{quote_cid}] Latest Quote Data:\n{quote_raw}\n\n"
            f"[{tech_cid}] Technical Indicators & Risk Metrics:\n{tech_raw}\n\n"
            "End with a one-line Signal: BULLISH / NEUTRAL / BEARISH."
        )
        report, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label="market_analyst",
        )
        ref_price, currency = _extract_quote_fields(quote_raw)
        return {
            "market_report": report,
            "reference_price": ref_price,
            "currency": currency,
            "citations": citations,
            "completed_stages": append_stage(state.get("completed_stages"), "market_analyst"),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return market_analyst


def make_sentiment_analyst(
    quick_llm: Any,
    tools: dict[str, Any],
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> AnalystNode:
    """Analyze news headline sentiment, Wall Street analyst consensus, and short interest."""

    def sentiment_analyst(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        ticker = state["ticker"]
        analysis_date = state["analysis_date"]
        stage_cfg = build_stage_config(
            config, stage="sentiment_analyst", tier="quick", model=model_name
        )

        sentiment_raw = tools["fetch_sentiment_signals"].invoke(
            {"ticker": ticker}, config=stage_cfg
        )
        citations, cid = add_citation(
            state.get("citations"),
            tool="sentiment_signals",
            query=f"{ticker} headline tone & analyst consensus",
            source="yfinance + lexicon score",
            as_of=analysis_date,
        )

        system_prompt = (
            "You are the Sentiment & Positioning Analyst on a trading desk. "
            "Write a concise memo (200-300 words) interpreting headline sentiment counts, "
            "analyst recommendation consensus, average/high/low price targets, and short interest. "
            f"Cite figures inline using [{cid}]. Call out any data gaps explicitly."
        )
        user_prompt = (
            f"Ticker: {ticker} | Date: {analysis_date}\n\n"
            f"[{cid}] Sentiment & Analyst Signals:\n{sentiment_raw}\n\n"
            "End with a one-line Signal: BULLISH / NEUTRAL / BEARISH."
        )
        report, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label="sentiment_analyst",
        )
        return {
            "sentiment_report": report,
            "citations": citations,
            "completed_stages": append_stage(state.get("completed_stages"), "sentiment_analyst"),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return sentiment_analyst


def make_news_analyst(
    quick_llm: Any,
    tools: dict[str, Any],
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> AnalystNode:
    """Summarize recent company news, catalysts, and headline risks."""

    def news_analyst(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        ticker = state["ticker"]
        analysis_date = state["analysis_date"]
        stage_cfg = build_stage_config(config, stage="news_analyst", tier="quick", model=model_name)

        news_raw = tools["fetch_news"].invoke({"ticker": ticker, "limit": 12}, config=stage_cfg)
        citations, cid = add_citation(
            state.get("citations"),
            tool="news",
            query=f"{ticker} latest headlines",
            source="yfinance",
            as_of=analysis_date,
        )

        system_prompt = (
            "You are the News & Catalyst Analyst on a trading desk. "
            "Summarize the most market-moving headlines (200-300 words): group into "
            "Positive Catalysts, Negative/Risk Headlines, and Macro/Sector Context. "
            f"Reference [{cid}] for every headline cited. Do not fabricate news if the list is empty."
        )
        user_prompt = (
            f"Ticker: {ticker} | Date: {analysis_date}\n\n"
            f"[{cid}] Recent Headlines:\n{news_raw}\n\n"
            "End with a one-line Signal: BULLISH / NEUTRAL / BEARISH."
        )
        report, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label="news_analyst",
        )
        return {
            "news_report": report,
            "citations": citations,
            "completed_stages": append_stage(state.get("completed_stages"), "news_analyst"),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return news_analyst


def make_fundamentals_analyst(
    quick_llm: Any,
    tools: dict[str, Any],
    *,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    model_name: str = "quick",
) -> AnalystNode:
    """Analyze valuation multiples, profitability, growth, cash flow, and balance-sheet strength."""

    def fundamentals_analyst(state: TradingDeskState, config: RunnableConfig) -> dict[str, Any]:
        ticker = state["ticker"]
        analysis_date = state["analysis_date"]
        stage_cfg = build_stage_config(
            config, stage="fundamentals_analyst", tier="quick", model=model_name
        )

        fundamentals_raw = tools["fetch_fundamentals"].invoke(
            {"ticker": ticker}, config=stage_cfg
        )
        citations, cid = add_citation(
            state.get("citations"),
            tool="fundamentals",
            query=f"{ticker} ratios & annual statements",
            source="yfinance",
            as_of=analysis_date,
        )

        system_prompt = (
            "You are the Fundamentals & Equity Research Analyst on a trading desk. "
            "Write a concise memo (250-350 words) covering business quality, valuation multiples "
            "(P/E, forward P/E, P/S, P/B, EV/EBITDA), growth and margins, ROE, free cash flow, "
            f"and debt/liquidity. Cite every metric inline with [{cid}]. "
            "State clearly if any statement field is missing."
        )
        user_prompt = (
            f"Ticker: {ticker} | Date: {analysis_date}\n\n"
            f"[{cid}] Fundamental Data & Statements:\n{fundamentals_raw}\n\n"
            "End with a one-line Signal: BULLISH / NEUTRAL / BEARISH."
        )
        report, metric = invoke_llm_with_metrics(
            quick_llm,
            system_prompt,
            user_prompt,
            config=stage_cfg,
            retry_policy=retry_policy,
            rate_limiter=rate_limiter,
            label="fundamentals_analyst",
        )
        return {
            "fundamentals_report": report,
            "citations": citations,
            "completed_stages": append_stage(state.get("completed_stages"), "fundamentals_analyst"),
            "stage_metrics": append_metric(state.get("stage_metrics"), metric),
        }

    return fundamentals_analyst
