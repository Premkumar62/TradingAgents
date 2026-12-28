"""CLI entry point for TradingAgents-Py.

Examples:
    python main.py analyze AAPL
    python main.py analyze NVDA --provider google --debate-rounds 2 --risk-rounds 1
    python main.py analyze AAPL --date 2026-12-28 --resume-ticker
    python main.py checkpoints
    python main.py resume AAPL:2026-12-28:ab12cd34
    python main.py history --ticker AAPL
    python main.py compare AAPL
    python main.py graph
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional

from rich.console import Console
from rich.table import Table

from tradingagents.config import load_settings
from tradingagents.graph import render_workflow_mermaid
from tradingagents.reporter import print_decision_summary
from tradingagents.runner import resume_analysis, run_analysis
from tradingagents.storage import get_decision, list_checkpoint_threads, list_decisions
from tradingagents.tools import default_benchmark_for_ticker

console = Console()


def _stage_printer(node_name: str, delta: dict) -> None:
    metrics = delta.get("stage_metrics") or []
    suffix = ""
    if metrics and isinstance(metrics[-1], dict):
        if node_name.startswith("parallel_"):
            wave_size = 4 if "analysts" in node_name else (3 if "risk" in node_name else 2)
            wave = [m for m in metrics[-wave_size:] if isinstance(m, dict)]
            dur = max(float(m.get("duration_s") or 0.0) for m in wave)
            tok = sum(int(m.get("total_tokens") or 0) for m in wave)
            suffix = f" [dim](~{dur:.1f}s wall{f', {tok:,} tok' if tok else ''})[/dim]"
        else:
            m = metrics[-1]
            dur = float(m.get("duration_s") or 0.0)
            tok = int(m.get("total_tokens") or 0)
            suffix = f" [dim]({dur:.1f}s{f', {tok:,} tok' if tok else ''})[/dim]"
    console.print(f"  [green]✓[/green] Completed stage: [bold]{node_name}[/bold]{suffix}")


def _cmd_analyze(args: argparse.Namespace) -> int:
    settings = load_settings(
        provider=args.provider,
        quick_model=args.quick_model,
        deep_model=args.deep_model,
        debate_rounds=args.debate_rounds,
        risk_rounds=args.risk_rounds,
        db_path=args.db_path,
    )
    mode_label = "fast-parallel" if args.fast else "sequential"
    benchmark = settings.benchmark_ticker or default_benchmark_for_ticker(args.ticker)
    console.print(
        f"[bold cyan]TradingAgents-Py[/bold cyan] analyzing [bold]{args.ticker.upper()}[/bold] | "
        f"mode={mode_label} | benchmark={benchmark} | "
        f"quick={settings.effective_quick_provider}/{settings.quick_think_model} | "
        f"deep={settings.effective_deep_provider}/{settings.deep_think_model}"
    )
    console.print(
        f"[dim]SQLite DB: {settings.sqlite_db_path} | "
        f"Langfuse: {'enabled' if settings.langfuse_enabled else 'disabled'}[/dim]\n"
    )

    result = run_analysis(
        args.ticker,
        settings,
        analysis_date=args.date,
        thread_id=args.thread_id,
        resume_if_exists=args.resume_ticker,
        fast_mode=args.fast,
        on_stage=_stage_printer,
    )
    if result.resumed:
        console.print(f"[yellow]Resumed from SQLite checkpoint thread:[/yellow] {result.thread_id}")
    print_decision_summary(
        console,
        result.state,
        result.decision,
        md_path=result.md_report_path,
        json_path=result.json_report_path,
        html_path=result.html_report_path,
        chart_path=result.chart_path,
    )
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    settings = load_settings(
        provider=args.provider,
        quick_model=args.quick_model,
        deep_model=args.deep_model,
        db_path=args.db_path,
    )
    console.print(f"[bold cyan]Resuming thread:[/bold cyan] {args.thread_id}\n")
    result = resume_analysis(args.thread_id, settings, on_stage=_stage_printer)
    print_decision_summary(
        console,
        result.state,
        result.decision,
        md_path=result.md_report_path,
        json_path=result.json_report_path,
        html_path=result.html_report_path,
        chart_path=result.chart_path,
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    settings = load_settings(db_path=args.db_path)
    ticker_filter = None if args.all else args.ticker
    rows = list_decisions(settings.sqlite_db_path, ticker=ticker_filter, limit=args.limit)
    if not rows:
        console.print("[yellow]No saved decisions found to compare.[/yellow]")
        return 0

    title = "Decision Comparison (All Tickers)" if args.all else f"Decision Comparison — {args.ticker.upper()}"
    table = Table(title=title)
    for col in ("Run ID", "Ticker", "Date", "Models (Q / D)", "Rating", "Conf.", "Risk", "Entry", "Target", "Stop", "Upside", "R/R"):
        table.add_column(col)

    for row in rows:
        dec = get_decision(settings.sqlite_db_path, str(row["run_id"]))
        if dec is None:
            continue
        tm = dec.trade_math()
        cur = dec.currency
        entry = f"{dec.entry_price:.2f} {cur}" if dec.entry_price is not None else "N/A"
        target = f"{dec.target_price:.2f}" if dec.target_price is not None else "N/A"
        stop = f"{dec.stop_loss_price:.2f}" if dec.stop_loss_price is not None else "N/A"
        upside = f"{tm['upside_pct']:+.1f}%" if tm["upside_pct"] is not None else "N/A"
        rr = f"{tm['risk_reward_ratio']:.2f}x" if tm["risk_reward_ratio"] is not None else "N/A"
        models = (
            str(row["quick_model"])
            if row["quick_model"] == row["deep_model"]
            else f"{row['quick_model']} / {row['deep_model']}"
        )
        table.add_row(
            str(row["run_id"]),
            str(row["ticker"]),
            str(row["analysis_date"]),
            models,
            dec.rating.value,
            f"{dec.confidence:.0%}",
            dec.risk_level,
            entry,
            target,
            stop,
            upside,
            rr,
        )
    console.print(table)
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    settings = load_settings(db_path=args.db_path)
    rows = list_decisions(settings.sqlite_db_path, ticker=args.ticker, limit=args.limit)
    if not rows:
        console.print("[yellow]No saved decisions found yet.[/yellow]")
        return 0
    table = Table(title="Saved Decisions")
    for col in ("Run ID", "Ticker", "Date", "Rating", "Conf.", "Risk", "Models", "Report"):
        table.add_column(col)
    for row in rows:
        table.add_row(
            str(row["run_id"]),
            str(row["ticker"]),
            str(row["analysis_date"]),
            str(row["rating"]),
            f"{float(row['confidence']):.0%}",
            str(row["risk_level"]),
            f"{row['quick_model']} / {row['deep_model']}",
            str(row["report_path"] or ""),
        )
    console.print(table)
    return 0


def _cmd_checkpoints(args: argparse.Namespace) -> int:
    settings = load_settings(db_path=args.db_path)
    rows = list_checkpoint_threads(settings.sqlite_db_path, limit=args.limit)
    if not rows:
        console.print("[yellow]No SQLite checkpoints found yet.[/yellow]")
        return 0
    table = Table(title="SQLite Checkpoint Threads")
    table.add_column("Thread ID")
    table.add_column("Checkpoints", justify="right")
    table.add_column("Latest Checkpoint ID")
    for row in rows:
        table.add_row(
            str(row["thread_id"]),
            str(row["checkpoint_count"]),
            str(row["latest_checkpoint_id"]),
        )
    console.print(table)
    return 0


def _cmd_graph(_args: argparse.Namespace) -> int:
    console.print(render_workflow_mermaid())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tradingagents-py",
        description="Multi-Agent Financial Research & Trading Framework (LangGraph + Ollama + Langfuse + SQLite + Pydantic)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    sub = parser.add_subparsers(dest="command", required=True)

    # Shared model/DB options
    def add_common_model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--provider",
            choices=["ollama", "openai", "google", "anthropic", "openai-compatible"],
            default=None,
            help="Override LLM_PROVIDER from .env.",
        )
        p.add_argument("--quick-model", default=None, help="Override QUICK_THINK_MODEL.")
        p.add_argument("--deep-model", default=None, help="Override DEEP_THINK_MODEL.")
        p.add_argument("--db-path", default=None, help="Override SQLITE_DB_PATH.")

    p_analyze = sub.add_parser("analyze", help="Run the full multi-agent trading desk workflow.")
    p_analyze.add_argument("ticker", help="Stock ticker symbol, e.g. AAPL, MSFT, RELIANCE.NS.")
    p_analyze.add_argument("--date", default=None, help="Analysis date YYYY-MM-DD (default: today).")
    p_analyze.add_argument("--debate-rounds", type=int, default=None, help="Bull/Bear debate rounds.")
    p_analyze.add_argument("--risk-rounds", type=int, default=None, help="3-way risk debate rounds.")
    p_analyze.add_argument("--thread-id", default=None, help="Custom SQLite checkpoint thread_id.")
    p_analyze.add_argument(
        "--fast",
        action="store_true",
        help="Run analysts, Bull/Bear, and Risk debate in parallel waves (~4x-5x faster on cloud APIs).",
    )
    p_analyze.add_argument(
        "--resume-ticker",
        action="store_true",
        help="Use TICKER:DATE as thread_id and resume if an unfinished checkpoint exists.",
    )
    add_common_model_args(p_analyze)
    p_analyze.set_defaults(func=_cmd_analyze)

    p_resume = sub.add_parser("resume", help="Resume an interrupted SQLite checkpoint thread.")
    p_resume.add_argument("thread_id", help="Thread ID shown by `python main.py checkpoints`.")
    add_common_model_args(p_resume)
    p_resume.set_defaults(func=_cmd_resume)

    p_history = sub.add_parser("history", help="List saved 5-tier decisions from SQLite.")
    p_history.add_argument("--ticker", default=None, help="Filter by ticker.")
    p_history.add_argument("--limit", type=int, default=20)
    p_history.add_argument("--db-path", default=None)
    p_history.set_defaults(func=_cmd_history)

    p_ckpt = sub.add_parser("checkpoints", help="List SQLite checkpoint threads.")
    p_ckpt.add_argument("--limit", type=int, default=30)
    p_ckpt.add_argument("--db-path", default=None)
    p_ckpt.set_defaults(func=_cmd_checkpoints)

    p_cmp = sub.add_parser("compare", help="Compare saved runs side-by-side (e.g. Ollama vs Gemini).")
    p_cmp.add_argument("ticker", nargs="?", default="AAPL", help="Ticker to compare (ignored with --all).")
    p_cmp.add_argument("--all", action="store_true", help="Compare across all tickers.")
    p_cmp.add_argument("--limit", type=int, default=20)
    p_cmp.add_argument("--db-path", default=None)
    p_cmp.set_defaults(func=_cmd_compare)

    p_graph = sub.add_parser("graph", help="Print the LangGraph workflow as a Mermaid diagram.")
    p_graph.set_defaults(func=_cmd_graph)

    return parser


def cli(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted — progress saved in SQLite checkpoints.[/yellow]")
        return 130
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(cli())
