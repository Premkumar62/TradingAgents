"""Real market data client (yfinance) and LangChain @tool wrappers.

All network calls go through the configurable RetryPolicy and RateLimiter so
transient Yahoo Finance 429/timeout failures recover cleanly.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

import pandas as pd
from langchain_core.tools import tool

from tradingagents.reliability import RateLimiter, RetryPolicy, call_with_retry
from tradingagents.tools.indicators import compute_technical_summary

# Auto-selected benchmark index based on Yahoo Finance exchange suffix
_BENCHMARK_BY_SUFFIX: tuple[tuple[str, str], ...] = (
    (".NS", "^NSEI"),   # India NSE -> Nifty 50
    (".BO", "^BSESN"),  # India BSE -> SENSEX
    (".L", "^FTSE"),    # London -> FTSE 100
    (".T", "^N225"),    # Tokyo -> Nikkei 225
    (".HK", "^HSI"),    # Hong Kong -> Hang Seng
    (".TO", "^GSPTSE"), # Toronto -> S&P/TSX
)


def default_benchmark_for_ticker(symbol: str) -> str:
    """Choose the natural regional market benchmark index for a ticker."""
    upper = symbol.strip().upper()
    for suffix, benchmark in _BENCHMARK_BY_SUFFIX:
        if upper.endswith(suffix):
            return benchmark
    return "SPY"


# Expanded financial lexicon + multi-word phrases so real news isn't marked 100% neutral
_POSITIVE_WORDS = {
    "beat", "beats", "beating", "surge", "surges", "surged", "rally", "rallies",
    "growth", "record", "upgrade", "upgrades", "upgraded", "bullish", "strong",
    "outperform", "profit", "profits", "gain", "gains", "soar", "soars",
    "expand", "expands", "expansion", "positive", "buy", "raise", "raises",
    "raised", "optimistic", "breakthrough", "innovation", "dividend", "buyback",
    "partnership", "venture", "deal", "agreement", "win", "wins", "won",
    "launch", "launches", "resolved", "resolution", "concludes", "cleared",
    "rebound", "recovery", "boost", "boosts", "upside", "robust", "momentum",
    "accelerate", "accelerates", "exceeds", "exceeded", "milestone", "acquire",
    "approval", "approved", "invest", "investment", "backlog", "order", "orders",
}
_NEGATIVE_WORDS = {
    "miss", "misses", "missed", "drop", "drops", "dropped", "plunge", "plunges",
    "fall", "falls", "fell", "downgrade", "downgrades", "downgraded", "bearish",
    "weak", "underperform", "loss", "losses", "decline", "declines", "cut", "cuts",
    "lawsuit", "probe", "investigation", "recall", "warning", "slump", "layoff",
    "layoffs", "debt", "risk", "risks", "sell", "slowdown", "crash", "negative",
    "dispute", "penalty", "fine", "fined", "settlement", "pressure", "headwind",
    "headwinds", "outflow", "drain", "overhang", "shortfall", "tariff", "tariffs",
    "delay", "delayed", "suspend", "suspended", "fraud", "default", "downturn",
    "slash", "slashed", "slimmer", "squeeze", "peaked", "concern", "concerns",
    "volatile", "volatility", "uncertainty", "selloff", "tumble", "tumbles",
}
_POSITIVE_PHRASES = (
    "beats estimates",
    "raises guidance",
    "strong buy",
    "price target raised",
    "free cash flow",
    "dispute resolution",
    "clears overhang",
    "margin expansion",
    "revenue growth",
    "record high",
)
_NEGATIVE_PHRASES = (
    "misses estimates",
    "lowers guidance",
    "cuts guidance",
    "price target cut",
    "fair value cut",
    "regulatory probe",
    "class action",
    "cash drain",
    "demand peaked",
    "value trap",
    "debt burden",
    "profit warning",
)


def score_headline_sentiment(headlines: list[str]) -> dict[str, Any]:
    """Return transparent keyword + phrase sentiment counts and average score (-1..+1)."""
    if not headlines:
        return {
            "count": 0,
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "average_score": 0.0,
            "label": "NO_DATA",
            "per_item": [],
        }

    pos_count = 0
    neg_count = 0
    neu_count = 0
    total_score = 0.0
    per_item: list[dict[str, Any]] = []

    for text in headlines:
        lower = text.lower()
        words = re.findall(r"[a-z]+", lower)
        p = sum(1 for w in words if w in _POSITIVE_WORDS)
        n = sum(1 for w in words if w in _NEGATIVE_WORDS)
        p += 2 * sum(1 for ph in _POSITIVE_PHRASES if ph in lower)
        n += 2 * sum(1 for ph in _NEGATIVE_PHRASES if ph in lower)
        score = round((p - n) / max(p + n, 1), 3)
        total_score += score
        if score > 0:
            pos_count += 1
            item_label = "POSITIVE"
        elif score < 0:
            neg_count += 1
            item_label = "NEGATIVE"
        else:
            neu_count += 1
            item_label = "NEUTRAL"
        per_item.append({"text": text[:140], "score": score, "label": item_label})

    avg = round(total_score / len(headlines), 3)
    if avg >= 0.12:
        label = "BULLISH"
    elif avg <= -0.12:
        label = "BEARISH"
    else:
        label = "MIXED_OR_NEUTRAL"

    return {
        "count": len(headlines),
        "positive": pos_count,
        "neutral": neu_count,
        "negative": neg_count,
        "average_score": avg,
        "label": label,
        "per_item": per_item[:8],
    }


def _normalize_news_item(item: dict[str, Any]) -> dict[str, str]:
    """Normalize both new yfinance (>=0.2.50 nested `content`) and flat news formats."""
    content = item.get("content") if isinstance(item.get("content"), dict) else item
    title = str(content.get("title") or "").strip()
    summary = str(content.get("summary") or content.get("description") or "").strip()

    provider = content.get("provider")
    if isinstance(provider, dict):
        publisher = str(provider.get("displayName") or "Yahoo Finance")
    else:
        publisher = str(content.get("publisher") or "Yahoo Finance")

    pub_raw = content.get("pubDate") or content.get("providerPublishTime") or ""
    if isinstance(pub_raw, (int, float)):
        published = datetime.fromtimestamp(pub_raw, tz=timezone.utc).strftime("%Y-%m-%d")
    elif isinstance(pub_raw, str) and len(pub_raw) >= 10:
        published = pub_raw[:10]
    else:
        published = ""

    return {
        "title": title,
        "publisher": publisher,
        "published": published,
        "summary": summary[:280],
    }


def _clean_number(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if pd.isna(value):
            return None
        return round(float(value), 4)
    return value


def _extract_statement_snapshot(
    df: Optional[pd.DataFrame],
    *,
    max_cols: int = 2,
    max_rows: int = 8,
) -> dict[str, dict[str, Any]]:
    """Convert a yfinance financial statement DataFrame into a compact JSON dict.

    Keeping the latest 2 periods x 8 key lines cuts fundamentals tokens by ~65%
    without losing the figures analysts actually cite.
    """
    if df is None or df.empty:
        return {}
    cols = list(df.columns)[:max_cols]
    out: dict[str, dict[str, Any]] = {}
    for col in cols:
        label = col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)
        period_vals: dict[str, Any] = {}
        for row_name in df.index[:max_rows]:
            val = _clean_number(df.at[row_name, col])
            if val is not None:
                period_vals[str(row_name)] = val
        if period_vals:
            out[label] = period_vals
    return out


class MarketDataClient:
    """Thin yfinance wrapper with retries, rate limiting, and thread-safe in-run caching."""

    def __init__(
        self,
        *,
        retry_policy: Optional[RetryPolicy] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ) -> None:
        self.retry_policy = retry_policy or RetryPolicy(max_retries=2, base_delay=0.5, max_delay=5.0)
        self.rate_limiter = rate_limiter
        self._lock = threading.Lock()
        self._history_cache: dict[tuple[str, str, int], pd.DataFrame] = {}
        self._info_cache: dict[str, dict[str, Any]] = {}
        self._news_cache: dict[tuple[str, int], list[dict[str, str]]] = {}

    def _run(self, label: str, fn: Any) -> Any:
        return call_with_retry(
            fn,
            policy=self.retry_policy,
            rate_limiter=self.rate_limiter,
            label=label,
        )

    def _ticker(self, symbol: str) -> Any:
        try:
            import yfinance as yf  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("yfinance is required for market data. Run: pip install yfinance") from exc
        return yf.Ticker(symbol.strip().upper())

    def get_history(self, symbol: str, analysis_date: str, lookback_days: int = 365) -> pd.DataFrame:
        key = (symbol.strip().upper(), analysis_date, lookback_days)
        with self._lock:
            if key in self._history_cache:
                return self._history_cache[key]

        end_dt = date.fromisoformat(analysis_date) + timedelta(days=1)
        start_dt = end_dt - timedelta(days=lookback_days + 5)

        def _fetch() -> pd.DataFrame:
            df = self._ticker(symbol).history(
                start=start_dt.isoformat(),
                end=end_dt.isoformat(),
                interval="1d",
                auto_adjust=True,
            )
            return df if df is not None else pd.DataFrame()

        df = self._run(f"yfinance.history({symbol})", _fetch)
        with self._lock:
            self._history_cache[key] = df
        return df

    def get_info(self, symbol: str) -> dict[str, Any]:
        sym = symbol.strip().upper()
        with self._lock:
            if sym in self._info_cache:
                return self._info_cache[sym]
        info = self._run(f"yfinance.info({sym})", lambda: self._ticker(sym).info or {})
        with self._lock:
            self._info_cache[sym] = info
        return info

    def get_quote(self, symbol: str, analysis_date: str) -> dict[str, Any]:
        info = self.get_info(symbol)
        hist = self.get_history(symbol, analysis_date, lookback_days=60)
        latest_close = round(float(hist["Close"].iloc[-1]), 2) if not hist.empty else None
        price = _clean_number(info.get("currentPrice") or info.get("regularMarketPrice") or latest_close)
        prev_close = _clean_number(info.get("previousClose"))
        high_52w = _clean_number(info.get("fiftyTwoWeekHigh"))
        low_52w = _clean_number(info.get("fiftyTwoWeekLow"))

        # Pre-compute day change & range distance so LLMs never misread UP vs DOWN
        day_change = None
        day_change_pct = None
        day_direction = None
        if price is not None and prev_close is not None and prev_close > 0:
            day_change = round(float(price) - float(prev_close), 2)
            day_change_pct = round((day_change / float(prev_close)) * 100.0, 2)
            day_direction = "UP" if day_change > 0 else ("DOWN" if day_change < 0 else "FLAT")

        pct_from_52w_high = (
            round(((float(price) / float(high_52w)) - 1.0) * 100.0, 2)
            if price is not None and high_52w is not None and high_52w > 0
            else None
        )
        pct_from_52w_low = (
            round(((float(price) / float(low_52w)) - 1.0) * 100.0, 2)
            if price is not None and low_52w is not None and low_52w > 0
            else None
        )

        return {
            "ticker": symbol.upper(),
            "company_name": info.get("shortName") or info.get("longName") or symbol.upper(),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "currency": info.get("currency") or "USD",
            "price": price,
            "previous_close": prev_close,
            "day_change": day_change,
            "day_change_pct": day_change_pct,
            "day_direction": day_direction,
            "day_high": _clean_number(info.get("dayHigh")),
            "day_low": _clean_number(info.get("dayLow")),
            "fifty_two_week_high": high_52w,
            "fifty_two_week_low": low_52w,
            "pct_from_52w_high": pct_from_52w_high,
            "pct_from_52w_low": pct_from_52w_low,
            "volume": info.get("volume"),
            "avg_volume": info.get("averageVolume"),
            "market_cap": info.get("marketCap"),
            "as_of": analysis_date,
        }

    def get_technicals(
        self,
        symbol: str,
        analysis_date: str,
        lookback_days: int = 365,
        benchmark_ticker: str = "SPY",
    ) -> dict[str, Any]:
        df = self.get_history(symbol, analysis_date, lookback_days)
        bench_df: Optional[pd.DataFrame] = None
        if benchmark_ticker and benchmark_ticker.upper() != symbol.upper():
            try:
                bench_df = self.get_history(benchmark_ticker, analysis_date, lookback_days)
            except Exception:
                bench_df = None
        summary = compute_technical_summary(df, bench_df)
        summary["ticker"] = symbol.upper()
        summary["benchmark"] = benchmark_ticker.upper()
        return summary

    def get_news(self, symbol: str, limit: int = 12) -> list[dict[str, str]]:
        sym = symbol.strip().upper()
        cache_key = (sym, max(limit, 15))
        with self._lock:
            cached = self._news_cache.get(cache_key)
        if cached is not None:
            return cached[:limit]

        def _fetch() -> list[dict[str, Any]]:
            return list(self._ticker(sym).news or [])

        raw_items = self._run(f"yfinance.news({sym})", _fetch)
        normalized = [_normalize_news_item(item) for item in raw_items[: max(limit, 15)]]
        cleaned = [item for item in normalized if item["title"]]
        with self._lock:
            self._news_cache[cache_key] = cleaned
        return cleaned[:limit]

    def get_sentiment_signals(self, symbol: str) -> dict[str, Any]:
        info = self.get_info(symbol)
        news = self.get_news(symbol, limit=15)
        # Score title + summary together so financial context isn't lost on short headlines
        texts = [f"{n['title']}. {n['summary']}".strip() for n in news]
        headlines = [n["title"] for n in news]
        headline_scores = score_headline_sentiment(texts)

        current_price = _clean_number(info.get("currentPrice") or info.get("regularMarketPrice"))
        target_mean = _clean_number(info.get("targetMeanPrice"))
        implied_upside_pct = (
            round(((float(target_mean) / float(current_price)) - 1.0) * 100.0, 2)
            if current_price and target_mean and current_price > 0
            else None
        )

        rec_summary: dict[str, Any] = {}
        try:
            recs = self._run(
                f"yfinance.recommendations_summary({symbol})",
                lambda: self._ticker(symbol).recommendations_summary,
            )
            if recs is not None and not recs.empty:
                latest = recs.iloc[0].to_dict()
                rec_summary = {str(k): _clean_number(v) for k, v in latest.items()}
        except Exception:
            rec_summary = {}

        return {
            "ticker": symbol.upper(),
            "currency": info.get("currency") or "USD",
            "headline_sentiment": headline_scores,
            "analyst_consensus": info.get("recommendationKey"),
            "analyst_count": info.get("numberOfAnalystOpinions"),
            "current_price": current_price,
            "target_mean_price": target_mean,
            "implied_upside_to_mean_target_pct": implied_upside_pct,
            "target_high_price": _clean_number(info.get("targetHighPrice")),
            "target_low_price": _clean_number(info.get("targetLowPrice")),
            "recommendations_summary": rec_summary,
            "short_percent_of_float": _clean_number(info.get("shortPercentOfFloat")),
            "beta": _clean_number(info.get("beta")),
            "sample_headlines": headlines[:8],
        }

    def get_fundamentals(self, symbol: str) -> dict[str, Any]:
        info = self.get_info(symbol)
        income_snap: dict[str, dict[str, Any]] = {}
        balance_snap: dict[str, dict[str, Any]] = {}
        cashflow_snap: dict[str, dict[str, Any]] = {}

        ticker_obj = self._ticker(symbol)
        try:
            income_snap = _extract_statement_snapshot(
                self._run(f"yfinance.income_stmt({symbol})", lambda: ticker_obj.income_stmt)
            )
        except Exception:
            pass
        try:
            balance_snap = _extract_statement_snapshot(
                self._run(f"yfinance.balance_sheet({symbol})", lambda: ticker_obj.balance_sheet)
            )
        except Exception:
            pass
        try:
            cashflow_snap = _extract_statement_snapshot(
                self._run(f"yfinance.cashflow({symbol})", lambda: ticker_obj.cashflow)
            )
        except Exception:
            pass

        return {
            "ticker": symbol.upper(),
            "company_name": info.get("shortName") or info.get("longName") or symbol.upper(),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "business_summary": (info.get("longBusinessSummary") or "")[:500],
            "valuation": {
                "market_cap": info.get("marketCap"),
                "enterprise_value": info.get("enterpriseValue"),
                "trailing_pe": _clean_number(info.get("trailingPE")),
                "forward_pe": _clean_number(info.get("forwardPE")),
                "peg_ratio": _clean_number(info.get("pegRatio")),
                "price_to_book": _clean_number(info.get("priceToBook")),
                "price_to_sales_ttm": _clean_number(info.get("priceToSalesTrailing12Months")),
                "ev_to_ebitda": _clean_number(info.get("enterpriseToEbitda")),
                "dividend_yield": _clean_number(info.get("dividendYield")),
            },
            "profitability_and_growth": {
                "revenue_growth_yoy": _clean_number(info.get("revenueGrowth")),
                "earnings_growth_yoy": _clean_number(info.get("earningsGrowth")),
                "gross_margins": _clean_number(info.get("grossMargins")),
                "operating_margins": _clean_number(info.get("operatingMargins")),
                "profit_margins": _clean_number(info.get("profitMargins")),
                "return_on_equity": _clean_number(info.get("returnOnEquity")),
                "return_on_assets": _clean_number(info.get("returnOnAssets")),
            },
            "balance_sheet_health": {
                "total_cash": info.get("totalCash"),
                "total_debt": info.get("totalDebt"),
                "debt_to_equity_pct": _clean_number(info.get("debtToEquity")),
                "current_ratio": _clean_number(info.get("currentRatio")),
                "free_cash_flow": info.get("freeCashflow"),
                "operating_cash_flow": info.get("operatingCashflow"),
            },
            "income_statement": income_snap,
            "balance_sheet": balance_snap,
            "cash_flow": cashflow_snap,
        }


def build_langchain_tools(client: MarketDataClient) -> dict[str, Any]:
    """Wrap MarketDataClient methods as LangChain @tool objects for Langfuse tracing."""

    @tool
    def fetch_quote(ticker: str, analysis_date: str) -> str:
        """Fetch latest price quote, 52-week range, volume, and market cap."""
        return json.dumps(client.get_quote(ticker, analysis_date), indent=2, default=str)

    @tool
    def fetch_technicals_and_risk(
        ticker: str,
        analysis_date: str,
        lookback_days: int = 365,
        benchmark_ticker: str = "SPY",
    ) -> str:
        """Compute SMA/EMA, RSI, MACD, Bollinger Bands, ATR, drawdown, VaR, CVaR, and beta."""
        return json.dumps(
            client.get_technicals(ticker, analysis_date, lookback_days, benchmark_ticker),
            indent=2,
            default=str,
        )

    @tool
    def fetch_news(ticker: str, limit: int = 12) -> str:
        """Fetch recent dated company news headlines and summaries."""
        return json.dumps(client.get_news(ticker, limit=limit), indent=2, default=str)

    @tool
    def fetch_sentiment_signals(ticker: str) -> str:
        """Fetch headline sentiment counts, analyst ratings consensus, and price targets."""
        return json.dumps(client.get_sentiment_signals(ticker), indent=2, default=str)

    @tool
    def fetch_fundamentals(ticker: str) -> str:
        """Fetch valuation multiples, margins, balance-sheet health, and annual statements."""
        return json.dumps(client.get_fundamentals(ticker), indent=2, default=str)

    return {
        "fetch_quote": fetch_quote,
        "fetch_technicals_and_risk": fetch_technicals_and_risk,
        "fetch_news": fetch_news,
        "fetch_sentiment_signals": fetch_sentiment_signals,
        "fetch_fundamentals": fetch_fundamentals,
    }
