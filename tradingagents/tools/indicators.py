"""Technical indicators and portfolio risk math computed with pandas & numpy."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed Relative Strength Index (0-100)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    # Handle flat / all-gain / all-loss windows cleanly
    result = result.where(avg_loss != 0.0, 100.0)
    result = result.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return result


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = sma(series, period)
    std = series.rolling(window=period, min_periods=period).std(ddof=0)
    return mid + num_std * std, mid, mid - num_std * std


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range measuring daily price volatility."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _safe_round(value: Any, digits: int = 2) -> Optional[float]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, digits)


def _window_return(close: pd.Series, trading_days: int) -> Optional[float]:
    if len(close) <= trading_days:
        return None
    prev = float(close.iloc[-trading_days - 1])
    curr = float(close.iloc[-1])
    if prev == 0:
        return None
    return round((curr / prev - 1.0) * 100.0, 2)


def returns_and_risk(
    close: pd.Series,
    benchmark_close: Optional[pd.Series] = None,
    *,
    risk_free_rate: float = 0.04,
) -> dict[str, Any]:
    """Compute window returns, volatility, max drawdown, Sharpe, VaR/CVaR, and beta."""
    s = close.dropna().astype(float)
    if len(s) < 5:
        return {"error": "Insufficient price history (need at least 5 bars)."}

    daily_ret = s.pct_change().dropna()
    ann_factor = 252.0

    ann_vol = float(daily_ret.std(ddof=1) * math.sqrt(ann_factor)) if len(daily_ret) > 1 else 0.0
    ann_ret = (
        float((s.iloc[-1] / s.iloc[0]) ** (ann_factor / max(len(daily_ret), 1)) - 1.0)
        if s.iloc[0] > 0
        else 0.0
    )
    sharpe = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 0 else None

    # Drawdown series
    running_peak = s.cummax()
    drawdown = (s / running_peak) - 1.0
    max_dd = float(drawdown.min())
    trough_idx = drawdown.idxmin()
    peak_idx = s.loc[:trough_idx].idxmax()

    # Historical 1-day 95% VaR and Expected Shortfall (CVaR)
    var_95 = float(np.percentile(daily_ret, 5))
    tail = daily_ret[daily_ret <= var_95]
    cvar_95 = float(tail.mean()) if len(tail) > 0 else var_95

    metrics: dict[str, Any] = {
        "window_bars": int(len(s)),
        "start_date": str(s.index[0].date()) if hasattr(s.index[0], "date") else str(s.index[0]),
        "end_date": str(s.index[-1].date()) if hasattr(s.index[-1], "date") else str(s.index[-1]),
        "returns_pct": {
            "5d": _window_return(s, 5),
            "1m": _window_return(s, 21),
            "3m": _window_return(s, 63),
            "6m": _window_return(s, 126),
            "1y": _window_return(s, 252),
            "total_window": round((float(s.iloc[-1]) / float(s.iloc[0]) - 1.0) * 100.0, 2)
            if s.iloc[0] > 0
            else None,
        },
        "annualized_return_pct": _safe_round(ann_ret * 100.0, 2),
        "annualized_volatility_pct": _safe_round(ann_vol * 100.0, 2),
        "sharpe_estimate": _safe_round(sharpe, 2),
        "max_drawdown_pct": _safe_round(max_dd * 100.0, 2),
        "max_drawdown_peak_date": str(peak_idx.date()) if hasattr(peak_idx, "date") else str(peak_idx),
        "max_drawdown_trough_date": str(trough_idx.date())
        if hasattr(trough_idx, "date")
        else str(trough_idx),
        "current_drawdown_pct": _safe_round(float(drawdown.iloc[-1]) * 100.0, 2),
        "var_95_1d_pct": _safe_round(var_95 * 100.0, 2),
        "cvar_95_1d_pct": _safe_round(cvar_95 * 100.0, 2),
    }

    if benchmark_close is not None and not benchmark_close.empty:
        b = benchmark_close.dropna().astype(float)
        aligned = pd.concat([daily_ret.rename("asset"), b.pct_change().rename("bench")], axis=1).dropna()
        if len(aligned) >= 15:
            bench_var = float(aligned["bench"].var(ddof=1))
            cov = float(aligned["asset"].cov(aligned["bench"]))
            beta = cov / bench_var if bench_var > 0 else None
            corr = float(aligned["asset"].corr(aligned["bench"]))
            metrics["beta_vs_benchmark"] = _safe_round(beta, 2)
            metrics["correlation_vs_benchmark"] = _safe_round(corr, 2)
            metrics["aligned_days"] = int(len(aligned))

    return metrics


def compute_technical_summary(
    df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Compute a complete snapshot of trend, momentum, volatility, and risk metrics."""
    if df is None or df.empty:
        return {"error": "Empty OHLCV DataFrame."}

    close = df["Close"].dropna().astype(float)
    last_close = float(close.iloc[-1])

    sma_20 = sma(close, 20)
    sma_50 = sma(close, 50)
    sma_200 = sma(close, 200)
    ema_12 = ema(close, 12)
    ema_26 = ema(close, 26)
    rsi_14 = rsi(close, 14)
    macd_line, macd_sig, macd_hist = macd(close)
    bb_upper, bb_mid, bb_lower = bollinger_bands(close)
    atr_14 = atr(df, 14) if {"High", "Low", "Close"}.issubset(df.columns) else pd.Series(dtype=float)

    latest_sma20 = _safe_round(sma_20.iloc[-1]) if len(sma_20) else None
    latest_sma50 = _safe_round(sma_50.iloc[-1]) if len(sma_50) else None
    latest_sma200 = _safe_round(sma_200.iloc[-1]) if len(sma_200) else None
    latest_rsi = _safe_round(rsi_14.iloc[-1]) if len(rsi_14) else None
    latest_macd = _safe_round(macd_line.iloc[-1], 3) if len(macd_line) else None
    latest_sig = _safe_round(macd_sig.iloc[-1], 3) if len(macd_sig) else None
    latest_hist = _safe_round(macd_hist.iloc[-1], 3) if len(macd_hist) else None
    latest_bb_upper = _safe_round(bb_upper.iloc[-1]) if len(bb_upper) else None
    latest_bb_mid = _safe_round(bb_mid.iloc[-1]) if len(bb_mid) else None
    latest_bb_lower = _safe_round(bb_lower.iloc[-1]) if len(bb_lower) else None
    latest_atr = _safe_round(atr_14.iloc[-1]) if len(atr_14) else None

    # Simple interpretable trend & momentum labels
    trend = "NEUTRAL"
    if latest_sma50 is not None and latest_sma200 is not None:
        if last_close > latest_sma50 > latest_sma200:
            trend = "STRONG_UPTREND (price > SMA50 > SMA200)"
        elif last_close > latest_sma200:
            trend = "UPTREND (price > SMA200)"
        elif last_close < latest_sma50 < latest_sma200:
            trend = "STRONG_DOWNTREND (price < SMA50 < SMA200)"
        elif last_close < latest_sma200:
            trend = "DOWNTREND (price < SMA200)"
    elif latest_sma50 is not None:
        trend = "ABOVE_SMA50" if last_close > latest_sma50 else "BELOW_SMA50"

    rsi_signal = "NEUTRAL"
    if latest_rsi is not None:
        if latest_rsi >= 70:
            rsi_signal = "OVERBOUGHT (>=70)"
        elif latest_rsi <= 30:
            rsi_signal = "OVERSOLD (<=30)"

    macd_signal = "NEUTRAL"
    if latest_hist is not None:
        macd_signal = "BULLISH (histogram > 0)" if latest_hist > 0 else "BEARISH (histogram < 0)"

    support_20d = _safe_round(df["Low"].tail(20).min()) if "Low" in df.columns else None
    resistance_20d = _safe_round(df["High"].tail(20).max()) if "High" in df.columns else None

    bench_close = (
        benchmark_df["Close"].astype(float)
        if benchmark_df is not None and not benchmark_df.empty and "Close" in benchmark_df.columns
        else None
    )

    return {
        "latest_close": _safe_round(last_close),
        "latest_date": str(close.index[-1].date()) if hasattr(close.index[-1], "date") else str(close.index[-1]),
        "moving_averages": {
            "sma_20": latest_sma20,
            "sma_50": latest_sma50,
            "sma_200": latest_sma200,
            "ema_12": _safe_round(ema_12.iloc[-1]) if len(ema_12) else None,
            "ema_26": _safe_round(ema_26.iloc[-1]) if len(ema_26) else None,
        },
        "momentum": {
            "rsi_14": latest_rsi,
            "rsi_signal": rsi_signal,
            "macd": latest_macd,
            "macd_signal_line": latest_sig,
            "macd_histogram": latest_hist,
            "macd_state": macd_signal,
        },
        "volatility": {
            "bollinger_upper": latest_bb_upper,
            "bollinger_mid": latest_bb_mid,
            "bollinger_lower": latest_bb_lower,
            "atr_14": latest_atr,
            "atr_pct_of_price": _safe_round((latest_atr / last_close) * 100.0, 2)
            if latest_atr and last_close > 0
            else None,
        },
        "levels_20d": {
            "support": support_20d,
            "resistance": resistance_20d,
        },
        "trend_summary": trend,
        "risk_metrics": returns_and_risk(close, bench_close),
    }
