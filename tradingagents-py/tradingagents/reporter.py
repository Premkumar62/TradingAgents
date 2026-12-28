"""Formats Markdown/JSON reports and prints clean Rich terminal summaries."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tradingagents.schemas import DecisionRating, FinalDecision
from tradingagents.tools.citations import format_sources_block

_RATING_COLORS = {
    DecisionRating.STRONG_BUY: "bold bright_green",
    DecisionRating.BUY: "green",
    DecisionRating.HOLD: "yellow",
    DecisionRating.SELL: "red",
    DecisionRating.STRONG_SELL: "bold bright_red",
}

_RATING_HEX = {
    DecisionRating.STRONG_BUY: "#16a34a",
    DecisionRating.BUY: "#22c55e",
    DecisionRating.HOLD: "#eab308",
    DecisionRating.SELL: "#ef4444",
    DecisionRating.STRONG_SELL: "#b91c1c",
}


def summarize_telemetry(stage_metrics: Optional[list[dict]]) -> dict[str, Any]:
    """Aggregate total runtime seconds and token usage across all stages."""
    rows = list(stage_metrics or [])
    total_s = round(sum(float(r.get("duration_s") or 0.0) for r in rows), 2)
    inp = sum(int(r.get("input_tokens") or 0) for r in rows)
    out = sum(int(r.get("output_tokens") or 0) for r in rows)
    tot = sum(int(r.get("total_tokens") or 0) for r in rows) or (inp + out)
    return {
        "total_duration_s": total_s,
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": tot,
        "stages": rows,
    }


def _fmt_price(value: Optional[float], currency: str) -> str:
    return f"{value:.2f} {currency}" if value is not None else "N/A"


def _fmt_pct(value: Optional[float]) -> str:
    return f"{value:+.2f}%" if value is not None else "N/A"


def build_markdown_report(
    state: dict[str, Any],
    decision: FinalDecision,
    *,
    chart_path: Optional[str] = None,
) -> str:
    """Build a complete, readable Markdown report matching TradingAgents citation style."""
    citations_block = format_sources_block(state.get("citations"))
    trade_math = decision.trade_math()
    telemetry = summarize_telemetry(state.get("stage_metrics"))
    cur = decision.currency

    def _bullets(items: list[str]) -> str:
        if not items:
            return "- (None specified)"
        return "\n".join(f"- {item}" for item in items)

    chart_section = ""
    if chart_path:
        chart_section = f"\n![{decision.ticker} Price & RSI Chart]({Path(chart_path).name})\n"

    metrics_rows = ""
    if telemetry["stages"]:
        lines = [
            "## Run Telemetry (Latency & Tokens)",
            "",
            f"- **Total LLM Time:** {telemetry['total_duration_s']:.2f}s | "
            f"**Total Tokens:** {telemetry['total_tokens']:,} "
            f"(in: {telemetry['input_tokens']:,}, out: {telemetry['output_tokens']:,})",
            "",
            "| Stage | Duration (s) | Input Tokens | Output Tokens |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in telemetry["stages"]:
            lines.append(
                f"| `{row.get('stage')}` | {float(row.get('duration_s') or 0.0):.2f} | "
                f"{int(row.get('input_tokens') or 0):,} | {int(row.get('output_tokens') or 0):,} |"
            )
        metrics_rows = "\n" + "\n".join(lines) + "\n"

    return f"""# TradingAgents Report: {decision.ticker} ({decision.analysis_date})

> **Disclaimer:** Research simulation only. This framework does not place trades or provide financial advice.

- **Run ID:** `{decision.run_id}`
- **Langfuse Session:** `{state.get("session_id", "")}`
- **Benchmark:** `{state.get("benchmark_ticker", "SPY")}`
- **Quick Model:** `{state.get("quick_provider", "")}/{state.get("quick_model", "")}`
- **Deep Model:** `{state.get("deep_provider", "")}/{state.get("deep_model", "")}`
{chart_section}
## Final Portfolio Manager Decision

| Field | Value |
| --- | --- |
| **Rating (5-Tier)** | **{decision.rating.value}** |
| **Confidence** | {decision.confidence:.0%} |
| **Conviction** | {decision.conviction} |
| **Risk Level** | {decision.risk_level} |
| **Time Horizon** | {decision.time_horizon} |
| **Suggested Allocation** | {decision.suggested_position_pct:.1f}% |
| **Reference / Entry Price** | {_fmt_price(decision.entry_price, cur)} |
| **Target Price** | {_fmt_price(decision.target_price, cur)} ({_fmt_pct(trade_math['upside_pct'])}) |
| **Stop-Loss Price** | {_fmt_price(decision.stop_loss_price, cur)} ({_fmt_pct(trade_math['downside_pct'])}) |
| **Risk / Reward Ratio** | {f"{trade_math['risk_reward_ratio']:.2f}x" if trade_math['risk_reward_ratio'] is not None else "N/A"} |

### Executive Summary
{decision.executive_summary}

### Bull Case Summary
{decision.bull_case_summary}

### Bear Case Summary
{decision.bear_case_summary}

### Key Catalysts
{_bullets(decision.key_catalysts)}

### Key Risks
{_bullets(decision.key_risks)}

### Risk Mitigations
{_bullets(decision.risk_mitigations)}

### Action Plan
{decision.action_plan}

---

## Stage 1 — Analyst Desk

### Market & Technical Analyst
{state.get("market_report", "_Not available_")}

### Sentiment & Positioning Analyst
{state.get("sentiment_report", "_Not available_")}

### News & Catalyst Analyst
{state.get("news_report", "_Not available_")}

### Fundamentals & Equity Research Analyst
{state.get("fundamentals_report", "_Not available_")}

---

## Stage 2 — Bull vs Bear Research Debate
{state.get("research_debate_transcript", "_Not available_")}

### Research Manager Synthesis
{state.get("research_synthesis", "_Not available_")}

---

## Stage 3 — Trader Proposal
{state.get("trader_plan", "_Not available_")}

---

## Stage 4 — 3-Way Risk Debate
{state.get("risk_debate_transcript", "_Not available_")}

---
{metrics_rows}
{citations_block}
"""


def build_html_report(
    state: dict[str, Any],
    decision: FinalDecision,
    *,
    chart_path: Optional[str] = None,
) -> str:
    """Build a self-contained single-file HTML dashboard report (safe for printing/PDF)."""
    badge_color = _RATING_HEX[decision.rating]
    trade_math = decision.trade_math()
    telemetry = summarize_telemetry(state.get("stage_metrics"))
    cur = decision.currency
    esc = html.escape

    chart_html = ""
    if chart_path and Path(chart_path).exists():
        b64 = base64.b64encode(Path(chart_path).read_bytes()).decode("ascii")
        chart_html = (
            f'<div class="card"><h2>Price, Moving Averages &amp; RSI</h2>'
            f'<img class="chart" src="data:image/png;base64,{b64}" alt="{esc(decision.ticker)} chart"/></div>'
        )

    def _li(items: list[str]) -> str:
        if not items:
            return "<li>(None specified)</li>"
        return "".join(f"<li>{esc(item)}</li>" for item in items)

    def _pre_card(title: str, content: str) -> str:
        body = esc(content or "Not available")
        return f'<details class="card" open><summary>{esc(title)}</summary><pre>{body}</pre></details>'

    metrics_html = ""
    if telemetry["stages"]:
        rows = "".join(
            f"<tr><td><code>{esc(str(r.get('stage')))}</code></td>"
            f"<td>{float(r.get('duration_s') or 0.0):.2f}s</td>"
            f"<td>{int(r.get('input_tokens') or 0):,}</td>"
            f"<td>{int(r.get('output_tokens') or 0):,}</td></tr>"
            for r in telemetry["stages"]
        )
        metrics_html = (
            f'<div class="card"><h2>Run Telemetry</h2>'
            f'<p class="meta">Total Time: <strong>{telemetry["total_duration_s"]:.2f}s</strong> · '
            f'Total Tokens: <strong>{telemetry["total_tokens"]:,}</strong></p>'
            f'<table><thead><tr><th>Stage</th><th>Duration</th><th>In Tokens</th><th>Out Tokens</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>'
        )

    sources_html = esc(format_sources_block(state.get("citations")))
    rr_text = f"{trade_math['risk_reward_ratio']:.2f}x" if trade_math["risk_reward_ratio"] is not None else "N/A"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>TradingAgents Report — {esc(decision.ticker)} ({esc(decision.analysis_date)})</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; line-height:1.55; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  .header {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:16px; }}
  .badge {{ background:{badge_color}; color:#fff; padding:8px 16px; border-radius:999px; font-weight:700; font-size:15px; letter-spacing:0.4px; }}
  .meta {{ color:#94a3b8; font-size:13px; margin:4px 0; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:12px; padding:18px 20px; margin-bottom:16px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }}
  .kpi {{ background:#0f172a; border:1px solid #1f2937; border-radius:10px; padding:12px; }}
  .kpi .lbl {{ color:#94a3b8; font-size:12px; }}
  .kpi .val {{ font-size:18px; font-weight:700; margin-top:2px; }}
  .chart {{ width:100%; border-radius:8px; margin-top:8px; }}
  h1 {{ margin:0; font-size:24px; }} h2 {{ margin:0 0 10px 0; font-size:17px; color:#f8fafc; }}
  h3 {{ margin:14px 0 6px 0; font-size:14px; color:#38bdf8; }}
  summary {{ cursor:pointer; font-weight:700; font-size:15px; color:#f8fafc; }}
  pre {{ white-space:pre-wrap; font-family:inherit; font-size:13.5px; color:#cbd5e1; margin:10px 0 0 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid #1f2937; }}
  th {{ color:#94a3b8; }}
  .two {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media (max-width:700px) {{ .two {{ grid-template-columns:1fr; }} }}
  @media print {{ body {{ background:#fff; color:#111; }} .card, .kpi {{ border-color:#ddd; background:#fff; }} pre {{ color:#222; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>{esc(decision.ticker)} — Research Report</h1>
      <p class="meta">{esc(decision.analysis_date)} · Run <code>{esc(decision.run_id)}</code> · Benchmark <code>{esc(str(state.get('benchmark_ticker', 'SPY')))}</code> · Session <code>{esc(str(state.get('session_id', '')))}</code></p>
      <p class="meta">Quick: <code>{esc(str(state.get('quick_provider')))}/{esc(str(state.get('quick_model')))}</code> · Deep: <code>{esc(str(state.get('deep_provider')))}/{esc(str(state.get('deep_model')))}</code></p>
    </div>
    <div class="badge">{esc(decision.rating.value)} · {decision.confidence:.0%}</div>
  </div>
  <div class="card">
    <p class="meta"><em>Disclaimer: Research simulation only. Does not place trades or constitute financial advice.</em></p>
    <div class="grid">
      <div class="kpi"><div class="lbl">Conviction / Risk</div><div class="val">{esc(decision.conviction)} / {esc(decision.risk_level)}</div></div>
      <div class="kpi"><div class="lbl">Allocation / Horizon</div><div class="val">{decision.suggested_position_pct:.1f}% · {esc(decision.time_horizon)}</div></div>
      <div class="kpi"><div class="lbl">Entry / Reference</div><div class="val">{esc(_fmt_price(decision.entry_price, cur))}</div></div>
      <div class="kpi"><div class="lbl">Target ({esc(_fmt_pct(trade_math['upside_pct']))})</div><div class="val">{esc(_fmt_price(decision.target_price, cur))}</div></div>
      <div class="kpi"><div class="lbl">Stop-Loss ({esc(_fmt_pct(trade_math['downside_pct']))})</div><div class="val">{esc(_fmt_price(decision.stop_loss_price, cur))}</div></div>
      <div class="kpi"><div class="lbl">Risk / Reward</div><div class="val">{esc(rr_text)}</div></div>
    </div>
    <h3>Executive Summary</h3><p>{esc(decision.executive_summary)}</p>
    <div class="two">
      <div><h3>Bull Case</h3><p>{esc(decision.bull_case_summary)}</p></div>
      <div><h3>Bear Case</h3><p>{esc(decision.bear_case_summary)}</p></div>
    </div>
    <div class="two">
      <div><h3>Key Catalysts</h3><ul>{_li(decision.key_catalysts)}</ul></div>
      <div><h3>Key Risks</h3><ul>{_li(decision.key_risks)}</ul></div>
    </div>
    <h3>Risk Mitigations</h3><ul>{_li(decision.risk_mitigations)}</ul>
    <h3>Action Plan</h3><p>{esc(decision.action_plan)}</p>
  </div>
  {chart_html}
  {_pre_card("Stage 1 — Market & Technical Analyst", state.get("market_report", ""))}
  {_pre_card("Stage 1 — Sentiment & Positioning Analyst", state.get("sentiment_report", ""))}
  {_pre_card("Stage 1 — News & Catalyst Analyst", state.get("news_report", ""))}
  {_pre_card("Stage 1 — Fundamentals Analyst", state.get("fundamentals_report", ""))}
  {_pre_card("Stage 2 — Bull vs Bear Debate", state.get("research_debate_transcript", ""))}
  {_pre_card("Stage 2 — Research Manager Synthesis", state.get("research_synthesis", ""))}
  {_pre_card("Stage 3 — Trader Proposal", state.get("trader_plan", ""))}
  {_pre_card("Stage 4 — 3-Way Risk Debate", state.get("risk_debate_transcript", ""))}
  {metrics_html}
  <div class="card"><h2>Sources</h2><pre>{sources_html}</pre></div>
</div>
</body>
</html>
"""


def save_reports(
    reports_dir: str,
    state: dict[str, Any],
    decision: FinalDecision,
    *,
    chart_path: Optional[str] = None,
) -> tuple[str, str, str]:
    """Write Markdown, JSON, and standalone HTML reports to `reports_dir`."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{decision.ticker}_{decision.analysis_date}_{decision.run_id}"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    html_path = out_dir / f"{stem}.html"

    md_path.write_text(build_markdown_report(state, decision, chart_path=chart_path), encoding="utf-8")
    html_path.write_text(build_html_report(state, decision, chart_path=chart_path), encoding="utf-8")

    payload = {
        "decision": decision.model_dump(mode="json"),
        "trade_math": decision.trade_math(),
        "benchmark": state.get("benchmark_ticker"),
        "session_id": state.get("session_id"),
        "models": {
            "quick": f"{state.get('quick_provider')}/{state.get('quick_model')}",
            "deep": f"{state.get('deep_provider')}/{state.get('deep_model')}",
        },
        "telemetry": summarize_telemetry(state.get("stage_metrics")),
        "chart_path": chart_path,
        "completed_stages": state.get("completed_stages", []),
        "citations": state.get("citations", []),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(md_path), str(json_path), str(html_path)


def print_decision_summary(
    console: Console,
    state: dict[str, Any],
    decision: FinalDecision,
    *,
    md_path: Optional[str] = None,
    json_path: Optional[str] = None,
    html_path: Optional[str] = None,
    chart_path: Optional[str] = None,
) -> None:
    """Display a clean color-coded summary panel, telemetry, and Sources list."""
    color = _RATING_COLORS[decision.rating]
    cur = decision.currency
    trade_math = decision.trade_math()
    telemetry = summarize_telemetry(state.get("stage_metrics"))

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Rating", f"[{color}]{decision.rating.value}[/{color}]")
    table.add_row("Confidence", f"{decision.confidence:.0%}")
    table.add_row("Conviction", decision.conviction)
    table.add_row("Risk Level", decision.risk_level)
    table.add_row("Horizon", decision.time_horizon)
    table.add_row("Allocation", f"{decision.suggested_position_pct:.1f}%")
    if decision.entry_price is not None:
        table.add_row("Entry / Ref", _fmt_price(decision.entry_price, cur))
    if decision.target_price is not None:
        table.add_row("Target", f"{_fmt_price(decision.target_price, cur)} ({_fmt_pct(trade_math['upside_pct'])})")
    if decision.stop_loss_price is not None:
        table.add_row("Stop-Loss", f"{_fmt_price(decision.stop_loss_price, cur)} ({_fmt_pct(trade_math['downside_pct'])})")
    if trade_math["risk_reward_ratio"] is not None:
        table.add_row("Risk / Reward", f"{trade_math['risk_reward_ratio']:.2f}x")
    table.add_row("Benchmark", str(state.get("benchmark_ticker", "SPY")))
    if telemetry["stages"]:
        table.add_row(
            "Telemetry",
            f"{telemetry['total_duration_s']:.1f}s · {telemetry['total_tokens']:,} tokens",
        )
    table.add_row("Run ID", decision.run_id)
    table.add_row("Session", str(state.get("session_id", "")))

    console.print()
    console.print(
        Panel(
            table,
            title=f"[bold]{decision.ticker} — Final Decision ({decision.analysis_date})[/bold]",
            border_style=color.split()[-1],
        )
    )
    console.print(f"[bold]Executive Summary:[/bold] {decision.executive_summary}\n")
    console.print(f"[bold]Action Plan:[/bold] {decision.action_plan}\n")
    console.print(format_sources_block(state.get("citations")))
    if md_path:
        console.print(f"\n[dim]Markdown report saved:[/dim] {md_path}")
    if html_path:
        console.print(f"[dim]HTML dashboard saved:  [/dim] {html_path}")
    if json_path:
        console.print(f"[dim]JSON decision saved:   [/dim] {json_path}")
    if chart_path:
        console.print(f"[dim]Price/RSI chart saved: [/dim] {chart_path}")
