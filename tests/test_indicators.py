"""Tests for technical indicators, risk metrics, and headline sentiment."""

import numpy as np
import pandas as pd

from tradingagents.tools.indicators import compute_technical_summary, returns_and_risk, rsi
from tradingagents.tools.market_data import default_benchmark_for_ticker, score_headline_sentiment


def _synthetic_ohlcv(days: int = 260, drift: float = 0.001, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-12-01", periods=days)
    returns = rng.normal(drift, 0.015, size=days)
    close = 100.0 * np.cumprod(1.0 + returns)
    high = close * (1.0 + rng.uniform(0.002, 0.015, size=days))
    low = close * (1.0 - rng.uniform(0.002, 0.015, size=days))
    open_ = close * (1.0 + rng.uniform(-0.005, 0.005, size=days))
    volume = rng.integers(1_000_000, 5_000_000, size=days)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def test_rsi_bounds_on_monotonic_series():
    up = pd.Series(np.linspace(100.0, 200.0, 40))
    down = pd.Series(np.linspace(200.0, 100.0, 40))
    assert float(rsi(up).iloc[-1]) == 100.0
    assert float(rsi(down).iloc[-1]) == 0.0


def test_technical_summary_and_beta():
    asset = _synthetic_ohlcv(days=260, drift=0.001, seed=1)
    bench = _synthetic_ohlcv(days=260, drift=0.0005, seed=2)
    summary = compute_technical_summary(asset, bench)
    assert summary["moving_averages"]["sma_20"] is not None
    assert summary["moving_averages"]["sma_200"] is not None
    assert 0.0 <= summary["momentum"]["rsi_14"] <= 100.0
    assert summary["volatility"]["atr_14"] > 0
    risk = summary["risk_metrics"]
    assert risk["max_drawdown_pct"] <= 0.0
    assert risk["cvar_95_1d_pct"] <= risk["var_95_1d_pct"]
    assert "beta_vs_benchmark" in risk


def test_returns_and_risk_short_series_guard():
    short = pd.Series([100.0, 101.0, 102.0])
    assert "error" in returns_and_risk(short)


def test_headline_sentiment_scoring():
    res = score_headline_sentiment(
        [
            "Company beats estimates with record profit and raises guidance",
            "Shares surge after analyst upgrade on strong growth",
            "Routine board meeting scheduled for next month",
        ]
    )
    assert res["count"] == 3
    assert res["positive"] == 2
    assert res["neutral"] == 1
    assert res["negative"] == 0
    assert res["label"] == "BULLISH"


def test_financial_phrase_sentiment_and_auto_benchmark():
    res = score_headline_sentiment(
        [
            "Reliance enters partnership venture clearing dispute resolution overhang",
            "Analysts issue price target cut citing cash drain and debt burden",
        ]
    )
    assert res["positive"] == 1
    assert res["negative"] == 1
    assert default_benchmark_for_ticker("RELIANCE.NS") == "^NSEI"
    assert default_benchmark_for_ticker("TCS.BO") == "^BSESN"
    assert default_benchmark_for_ticker("AAPL") == "SPY"
