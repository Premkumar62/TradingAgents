# TradingAgents-Py

A clean, college-project-friendly **multi-agent financial research & trading desk framework** written from scratch in Python using **LangGraph, LangChain, Ollama, Langfuse, SQLite, and Pydantic**.

> **Disclaimer:** Educational and research simulation only. This application never places live trades and does not provide financial advice.

## What It Does

It simulates a full institutional trading desk as a **12-node LangGraph `StateGraph`**:

```mermaid
flowchart TD
    START([START]) --> market["Market Analyst (quick_think_llm)"]
    market --> sentiment["Sentiment Analyst (quick_think_llm)"]
    sentiment --> news["News Analyst (quick_think_llm)"]
    news --> fundamentals["Fundamentals Analyst (quick_think_llm)"]
    fundamentals --> bull["Bull Researcher (quick_think_llm)"]
    bull --> bear["Bear Researcher (quick_think_llm)"]
    bear -->|more rounds| bull
    bear -->|debate complete| rm["Research Manager (deep_think_llm)"]
    rm --> trader["Trader (deep_think_llm)"]
    trader --> agg["Risk: Aggressive (quick_think_llm)"]
    agg --> con["Risk: Conservative (quick_think_llm)"]
    con --> neu["Risk: Neutral (quick_think_llm)"]
    neu -->|more rounds| agg
    neu -->|risk complete| pm["Portfolio Manager (deep_think_llm + 5-tier Pydantic)"]
    pm --> FINISH([END])
```

### Key Features
1. **Trading Desk Simulation (12 nodes)** — Market, Sentiment, News, and Fundamentals analysts; Bull/Bear researchers + Research Manager; Trader; 3-way Risk debate (Aggressive / Conservative / Neutral); Portfolio Manager.
2. **5-Tier Pydantic Decision Output** — Validated `FinalDecision` (`STRONG_BUY`, `BUY`, `HOLD`, `SELL`, `STRONG_SELL`) with confidence `[0..1]`, conviction, risk level, target/stop-loss directional checks, action plan, and numbered citations `[1]`, `[2]` matching the `Sources:` list.
3. **Dual Model Tiers (`quick_think_llm` vs `deep_think_llm`)** — Fast/cheap model handles analyst memos and debate rounds; deep-reasoning model handles the Research Manager, Trader, and Portfolio Manager. Runs locally for free with **Ollama**, or with **Gemini / OpenAI / Anthropic / OpenAI-compatible** APIs.
4. **Per-Ticker SQLite Checkpointing (`SqliteSaver`)** — Saves a checkpoint after every stage in `data/tradingagents.db`. If a run fails or you press Ctrl+C mid-way, resume right from the last completed analyst stage without re-running finished nodes.
5. **Langfuse Observability (`CallbackHandler`)** — Groups every LLM and tool span under session `TICKER:DATE:run_id` with provider, ticker, stage, and model-tier tags. Safely disables itself when keys are blank.
6. **Configurable Retry & Rate Limiting** — Thread-safe minimum-interval rate limiter + exponential backoff with jitter for transient HTTP 429, timeout, and 5xx errors across both LLM and `yfinance` calls.
7. **Auto-Benchmark, Charts, HTML Dashboard & Telemetry** — Auto-selects `^NSEI` for `.NS`, `^BSESN` for `.BO`, and `SPY` for US stocks; generates a dark-themed Price/SMA/RSI PNG chart and self-contained printable HTML report; tracks per-stage latency & token usage; includes `compare` to benchmark runs side-by-side (e.g., Ollama vs Gemini).

---

## Project Structure

```text
TradingAgents/
├── main.py                      # CLI: analyze, resume, checkpoints, history, compare, graph
├── requirements.txt             # Dependencies
├── .env.example                 # Configuration template
├── tradingagents/
│   ├── config.py                # Pydantic settings loaded from .env
│   ├── schemas.py               # 5-tier DecisionRating, FinalDecision, TradeProposal, Citation
│   ├── state.py                 # LangGraph TradingDeskState (serializable TypedDict)
│   ├── llm.py                   # Dual-tier LLM factory (Ollama, OpenAI, Gemini, Anthropic, compat)
│   ├── reliability.py           # RetryPolicy (exp backoff + jitter) & RateLimiter
│   ├── observability.py         # Langfuse CallbackHandler + TICKER:DATE:run_id session helper
│   ├── storage.py               # SQLite helpers (saved decisions + checkpoint thread listing)
│   ├── charts.py                # Dark-theme Price/SMA/RSI PNG chart generator (matplotlib)
│   ├── graph.py                 # 12-node LangGraph StateGraph + parallel --fast mode
│   ├── reporter.py              # Rich terminal summary + Markdown, JSON & HTML report writer
│   ├── runner.py                # run_analysis() & resume_analysis() with SqliteSaver
│   ├── tools/
│   │   ├── citations.py         # Numbered [1], [2] evidence tracker & Sources formatter
│   │   ├── indicators.py        # SMA, EMA, RSI, MACD, Bollinger, ATR, drawdown, VaR/CVaR, beta
│   │   └── market_data.py       # yfinance client + LangChain @tool wrappers + lexicon sentiment
│   └── agents/
│       ├── helpers.py           # Retry-wrapped LLM calls, JSON extractor, stage tags
│       ├── analysts.py          # Market, Sentiment, News, Fundamentals nodes
│       ├── researchers.py       # Bull, Bear, Research Manager nodes
│       ├── trader.py            # Trader node (TradeProposal)
│       ├── risk_team.py         # Aggressive, Conservative, Neutral risk debate nodes
│       └── portfolio_manager.py # Portfolio Manager (5-tier Pydantic FinalDecision + repair retry)
└── tests/                       # Unit & end-to-end LangGraph/SQLite tests (no API keys needed)
```

---

## Quick Start (Windows PowerShell)

### 1. Create a virtual environment and install packages
```powershell
cd TradingAgents
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Pick your LLM provider

**Option A — Free & Local with Ollama (Recommended for students)**
1. Install Ollama from https://ollama.com/download
2. Pull a fast model and a stronger reasoning model:
   ```powershell
   ollama pull llama3.2:3b
   ollama pull llama3.1:8b
   ```
3. `.env` already defaults to `LLM_PROVIDER=ollama`, `QUICK_THINK_MODEL=llama3.2:3b`, `DEEP_THINK_MODEL=llama3.1:8b`.

**Option B — Google Gemini (Cloud)**
Set in `.env`:
```env
LLM_PROVIDER=google
QUICK_THINK_MODEL=gemini-2.0-flash
DEEP_THINK_MODEL=gemini-2.5-pro
GEMINI_API_KEY=your-key-here
```

**Option C — Mix local quick + cloud deep**
```env
QUICK_LLM_PROVIDER=ollama
QUICK_THINK_MODEL=llama3.2:3b
DEEP_LLM_PROVIDER=openai
DEEP_THINK_MODEL=gpt-4o
OPENAI_API_KEY=your-key-here
```

### 3. (Optional) Enable Langfuse Tracing
Create a free project at https://cloud.langfuse.com (or self-host via Docker) and set in `.env`:
```env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```
Every run is grouped under session ID `TICKER:DATE:run_id` with tags like `ticker:AAPL`, `quick_provider:ollama`, `stage:market_analyst`, and `tier:deep`.

---

## Commands

```powershell
# Run full 12-node analysis (saves reports/*.md, *.html, *.json, *.png, and SQLite record)
python main.py analyze AAPL

# Fast parallel mode (~4x-5x faster on cloud APIs like Gemini/OpenAI/Groq)
python main.py analyze RELIANCE.NS --fast

# Override provider / models / debate depth from CLI
python main.py analyze NVDA --provider google --debate-rounds 2 --risk-rounds 1

# Indian NSE stocks work too via Yahoo Finance suffixes
python main.py analyze RELIANCE.NS

# Use per-ticker checkpointing (resumes automatically if interrupted)
python main.py analyze AAPL --date 2026-12-28 --resume-ticker

# List saved SQLite checkpoint threads and resume a specific one
python main.py checkpoints
python main.py resume AAPL:2026-12-28:ab12cd34

# Browse past 5-tier decisions or compare models side-by-side
python main.py history
python main.py history --ticker AAPL
python main.py compare AAPL
python main.py compare --all

# Print the LangGraph Mermaid diagram
python main.py graph
```

---

## Running Tests

All tests use deterministic fake LLMs and synthetic market data (no API key or internet required):
```powershell
pytest -v
```

---

## Viva / Presentation Talking Points

| Question | Answer |
| --- | --- |
| **Why separate `quick_think_llm` and `deep_think_llm`?** | Analysts and debate turns make 8–10 calls per run and mostly summarize data, so a smaller/faster model cuts latency and cost dramatically. Only the 3 judgment nodes (Research Manager, Trader, Portfolio Manager) need deep reasoning. |
| **How does SQLite checkpointing make runs resumable?** | LangGraph's `SqliteSaver` persists `TradingDeskState` after every node under `thread_id`. Calling `graph.invoke(None, config)` resumes directly at `snapshot.next` instead of restarting from `START`. |
| **Why Pydantic for the Portfolio Manager?** | LLMs can return typos (`"BUY_NOW"`), confidence `> 1.0`, or contradictory stop-loss/target prices. `FinalDecision` enforces the 5-tier enum, numeric bounds, and directional sanity checks, with an automatic repair retry if validation fails. |
| **Why sequential analysts instead of parallel fan-out?** | Easier state debugging, deterministic per-stage checkpoints on crash, lower RAM usage on local Ollama laptops, and strict compliance with API rate limits. |
| **How does Langfuse observability work?** | A `CallbackHandler` is injected via LangGraph's `RunnableConfig`, carrying `langfuse_session_id` (`TICKER:DATE:run_id`) and provider/ticker/stage tags, so all LLM and `@tool` spans group into one trace session. |
