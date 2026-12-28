"""Price + moving averages + RSI(14) + decision-level chart generator (matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from tradingagents.schemas import FinalDecision
from tradingagents.tools.indicators import rsi, sma


def generate_price_chart(
    df: Optional[pd.DataFrame],
    decision: FinalDecision,
    output_path: str | Path,
) -> Optional[str]:
    """Render a clean 2-panel PNG chart (price/SMAs/levels + RSI) for reports.

    Returns the saved PNG path as a string, or None if matplotlib is unavailable
    or price history is insufficient.
    """
    if df is None or len(df) < 20 or "Close" not in df.columns:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    # Show up to ~180 trading days for readability
    plot_df = df.tail(180).copy()
    close = plot_df["Close"].astype(float)
    full_close = df["Close"].astype(float)
    sma20 = sma(full_close, 20).reindex(plot_df.index)
    sma50 = sma(full_close, 50).reindex(plot_df.index)
    sma200 = sma(full_close, 200).reindex(plot_df.index)
    rsi14 = rsi(full_close, 14).reindex(plot_df.index)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_price, ax_rsi) = plt.subplots(
        2,
        1,
        figsize=(10.5, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.1]},
    )
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax_price, ax_rsi):
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(True, color="#1f2937", linewidth=0.7, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Price + Moving Averages
    ax_price.plot(plot_df.index, close, color="#f8fafc", linewidth=1.8, label="Close")
    if sma20.notna().any():
        ax_price.plot(plot_df.index, sma20, color="#38bdf8", linewidth=1.1, label="SMA 20")
    if sma50.notna().any():
        ax_price.plot(plot_df.index, sma50, color="#f59e0b", linewidth=1.2, label="SMA 50")
    if sma200.notna().any():
        ax_price.plot(plot_df.index, sma200, color="#a78bfa", linewidth=1.2, label="SMA 200")

    # Horizontal decision levels
    level_items: list[tuple[Optional[float], str, str, str]] = [
        (decision.entry_price, f"Entry {decision.entry_price:.2f}" if decision.entry_price else "", "#94a3b8", ":"),
        (decision.target_price, f"Target {decision.target_price:.2f}" if decision.target_price else "", "#22c55e", "--"),
        (decision.stop_loss_price, f"Stop {decision.stop_loss_price:.2f}" if decision.stop_loss_price else "", "#ef4444", "--"),
    ]
    for price, label, color, style in level_items:
        if price is not None and price > 0:
            ax_price.axhline(price, color=color, linestyle=style, linewidth=1.1, alpha=0.9, label=label)

    title = (
        f"{decision.ticker} ({decision.analysis_date}) — "
        f"{decision.rating.value} | Confidence {decision.confidence:.0%}"
    )
    ax_price.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax_price.set_ylabel(f"Price ({decision.currency})", color="#cbd5e1", fontsize=9)
    ax_price.legend(
        loc="upper left",
        ncol=4,
        fontsize=7.8,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
    )

    # RSI(14) panel
    ax_rsi.plot(plot_df.index, rsi14, color="#38bdf8", linewidth=1.3, label="RSI (14)")
    ax_rsi.axhline(70, color="#ef4444", linestyle="--", linewidth=0.8, alpha=0.8)
    ax_rsi.axhline(30, color="#22c55e", linestyle="--", linewidth=0.8, alpha=0.8)
    ax_rsi.fill_between(plot_df.index, rsi14, 70, where=(rsi14 >= 70), color="#ef4444", alpha=0.18)
    ax_rsi.fill_between(plot_df.index, rsi14, 30, where=(rsi14 <= 30), color="#22c55e", alpha=0.18)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI 14", color="#cbd5e1", fontsize=9)
    ax_rsi.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate(rotation=25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out_path)
