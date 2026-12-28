"""End-to-end LangGraph + SqliteSaver + Pydantic test using fake LLMs and fake data."""

import json
from types import SimpleNamespace

import pytest

from tradingagents.config import Settings
from tradingagents.llm import ModelTier
from tradingagents.runner import resume_analysis, run_analysis
from tradingagents.schemas import DecisionRating
from tradingagents.storage import get_decision, list_checkpoint_threads, list_decisions


class FakeMarketDataClient:
    """Deterministic stub returning realistic market/news/sentiment/fundamental dicts."""

    def __init__(self, fail_news_once: bool = False):
        self.calls: list[str] = []
        self.fail_news_once = fail_news_once

    def get_quote(self, symbol: str, analysis_date: str):
        self.calls.append("quote")
        return {"ticker": symbol.upper(), "price": 200.0, "currency": "USD", "as_of": analysis_date}

    def get_technicals(self, symbol: str, analysis_date: str, lookback_days: int = 365, benchmark_ticker: str = "SPY"):
        self.calls.append("technicals")
        return {
            "ticker": symbol.upper(),
            "latest_close": 200.0,
            "trend_summary": "UPTREND (price > SMA200)",
            "momentum": {"rsi_14": 58.2, "macd_state": "BULLISH (histogram > 0)"},
            "risk_metrics": {"max_drawdown_pct": -14.5, "var_95_1d_pct": -2.1, "beta_vs_benchmark": 1.12},
        }

    def get_sentiment_signals(self, symbol: str):
        self.calls.append("sentiment")
        return {
            "ticker": symbol.upper(),
            "headline_sentiment": {"count": 2, "positive": 2, "neutral": 0, "negative": 0, "label": "BULLISH"},
            "analyst_consensus": "buy",
            "target_mean_price": 228.0,
        }

    def get_news(self, symbol: str, limit: int = 12):
        self.calls.append("news")
        if self.fail_news_once:
            self.fail_news_once = False
            raise ValueError("Simulated non-transient crash inside news_analyst")
        return [{"title": "Strong quarterly growth beats estimates", "publisher": "DemoWire", "published": "2026-12-27"}]

    def get_fundamentals(self, symbol: str):
        self.calls.append("fundamentals")
        return {
            "ticker": symbol.upper(),
            "valuation": {"trailing_pe": 27.5, "forward_pe": 24.1},
            "profitability_and_growth": {"revenue_growth_yoy": 0.11, "profit_margins": 0.25},
        }


class FakeChatModel:
    """Minimal LangChain-compatible fake chat model (supports text + JSON fallback)."""

    def __init__(self, role: str):
        self.role = role
        self.invocations = 0

    def invoke(self, messages, config=None):
        self.invocations += 1
        combined = " ".join(str(m.content) for m in messages).lower()
        if "finaldecisiondraft" in combined:
            payload = {
                "rating": "BUY",
                "confidence": 0.78,
                "conviction": "HIGH",
                "risk_level": "MEDIUM",
                "time_horizon": "MEDIUM_TERM",
                "suggested_position_pct": 6.0,
                "entry_price": 200.0,
                "target_price": 230.0,
                "stop_loss_price": 184.0,
                "executive_summary": "Uptrend [-2], bullish sentiment [3], and solid margins [5] support a BUY.",
                "bull_case_summary": "Growth beats estimates [4] with positive analyst consensus [3].",
                "bear_case_summary": "P/E of 27.5x [5] and 1-day VaR of -2.1% [2] require sizing discipline.",
                "key_catalysts": ["Next earnings release [4]"],
                "key_risks": ["Valuation pullback [5]", "Drawdown risk [2]"],
                "risk_mitigations": ["Use stop-loss at 184.0 [2]"],
                "action_plan": "Accumulate 6% position near 200.0; exit below 184.0.",
                "citation_ids": [1, 2, 3, 4, 5],
            }
            return SimpleNamespace(content=json.dumps(payload))
        if "tradeproposal" in combined:
            payload = {
                "action": "BUY",
                "entry_strategy": "Staged entry around 200.0",
                "target_price": 230.0,
                "stop_loss_price": 184.0,
                "suggested_position_pct": 6.0,
                "time_horizon": "MEDIUM_TERM",
                "rationale": "Favorable technical [2] and fundamental [5] alignment.",
            }
            return SimpleNamespace(content=json.dumps(payload), usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150})
        return SimpleNamespace(content=f"[{self.role}] Evidence-based memo citing [1] [2]. Signal: BULLISH", usage_metadata={"input_tokens": 80, "output_tokens": 40, "total_tokens": 120})


def _make_settings(tmp_path):
    return Settings(
        llm_provider="ollama",
        quick_think_model="fake-quick",
        deep_think_model="fake-deep",
        max_debate_rounds=2,
        max_risk_rounds=1,
        max_retries=1,
        retry_base_delay=0.0,
        requests_per_minute=600,
        sqlite_db_path=str(tmp_path / "test.db"),
        reports_dir=str(tmp_path / "reports"),
    )


def test_full_12_node_workflow_and_sqlite_persistence(tmp_path):
    settings = _make_settings(tmp_path)
    tier = ModelTier(
        quick_think_llm=FakeChatModel("quick"),
        deep_think_llm=FakeChatModel("deep"),
        quick_provider="ollama",
        quick_model="fake-quick",
        deep_provider="ollama",
        deep_model="fake-deep",
    )
    data = FakeMarketDataClient()
    seen_stages = []

    result = run_analysis(
        "AAPL",
        settings,
        analysis_date="2026-12-28",
        run_id="test01",
        model_tier=tier,
        data_client=data,
        on_stage=lambda name, _d: seen_stages.append(name),
    )

    assert result.decision.rating == DecisionRating.BUY
    assert result.decision.confidence == 0.78
    assert "[-2]" not in result.decision.executive_summary and "[2]" in result.decision.executive_summary
    assert result.session_id == "AAPL:2026-12-28:test01"
    assert len(result.state["citations"]) == 5
    # 4 analysts + 2x(bull+bear) + research_manager + trader + 1x(agg+con+neu) + portfolio_manager = 14 steps
    assert len(seen_stages) == 14
    assert len(result.state["stage_metrics"]) == 14
    assert seen_stages[0] == "market_analyst"
    assert seen_stages[-1] == "portfolio_manager"

    # SQLite history and report files exist
    rows = list_decisions(settings.sqlite_db_path, ticker="AAPL")
    assert len(rows) == 1
    assert rows[0]["rating"] == "BUY"
    reloaded = get_decision(settings.sqlite_db_path, "test01")
    assert reloaded is not None and reloaded.target_price == 230.0
    assert (tmp_path / "reports" / "AAPL_2026-12-28_test01.md").exists()
    assert (tmp_path / "reports" / "AAPL_2026-12-28_test01.json").exists()
    assert (tmp_path / "reports" / "AAPL_2026-12-28_test01.html").exists()


def test_resumes_from_sqlite_checkpoint_without_repeating_finished_analysts(tmp_path):
    settings = _make_settings(tmp_path)
    tier = ModelTier(
        quick_think_llm=FakeChatModel("quick"),
        deep_think_llm=FakeChatModel("deep"),
        quick_provider="ollama",
        quick_model="fake-quick",
        deep_provider="ollama",
        deep_model="fake-deep",
    )
    data = FakeMarketDataClient(fail_news_once=True)
    thread_id = "AAPL:2026-12-28:crashrun"

    # First attempt fails inside news_analyst AFTER market & sentiment checkpoints are saved
    with pytest.raises(ValueError, match="Simulated non-transient crash"):
        run_analysis(
            "AAPL",
            settings,
            analysis_date="2026-12-28",
            run_id="crashrun",
            thread_id=thread_id,
            model_tier=tier,
            data_client=data,
        )

    assert data.calls == ["quote", "technicals", "sentiment", "news"]
    threads = list_checkpoint_threads(settings.sqlite_db_path)
    assert any(t["thread_id"] == thread_id for t in threads)

    # Clear call log and resume — market_analyst & sentiment_analyst must NOT re-run!
    data.calls.clear()
    resumed = resume_analysis(thread_id, settings, model_tier=tier, data_client=data)
    assert resumed.resumed is True
    assert resumed.decision.rating == DecisionRating.BUY
    assert data.calls == ["news", "fundamentals"]


def test_fast_parallel_mode_keeps_citations_and_decision(tmp_path):
    settings = _make_settings(tmp_path)
    tier = ModelTier(
        quick_think_llm=FakeChatModel("quick"),
        deep_think_llm=FakeChatModel("deep"),
        quick_provider="ollama",
        quick_model="fake-quick",
        deep_provider="ollama",
        deep_model="fake-deep",
    )
    data = FakeMarketDataClient()
    waves = []

    result = run_analysis(
        "RELIANCE.NS",
        settings,
        analysis_date="2026-12-28",
        run_id="fast01",
        fast_mode=True,
        model_tier=tier,
        data_client=data,
        on_stage=lambda name, _d: waves.append(name),
    )

    assert result.decision.rating == DecisionRating.BUY
    assert result.state["benchmark_ticker"] == "^NSEI"
    assert [c["id"] for c in result.state["citations"]] == [1, 2, 3, 4, 5]
    assert waves == [
        "parallel_analysts",
        "parallel_research_debate",
        "research_manager",
        "trader",
        "parallel_risk_debate",
        "portfolio_manager",
    ]
    assert len(result.state["completed_stages"]) == 12
    assert len(result.state["stage_metrics"]) == 12
