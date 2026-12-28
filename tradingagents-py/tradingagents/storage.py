"""SQLite persistence helpers for LangGraph checkpoints and final decisions."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from tradingagents.schemas import FinalDecision


def ensure_parent_dir(db_path: str) -> Path:
    """Create parent directories for the SQLite file if needed."""
    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect(db_path: str) -> sqlite3.Connection:
    ensure_parent_dir(db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_app_tables(db_path: str) -> None:
    """Create the application-level `decisions` table alongside LangGraph tables."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                run_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                ticker TEXT NOT NULL,
                analysis_date TEXT NOT NULL,
                rating TEXT NOT NULL,
                confidence REAL NOT NULL,
                conviction TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                quick_model TEXT NOT NULL,
                deep_model TEXT NOT NULL,
                decision_json TEXT NOT NULL,
                report_path TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_decisions_ticker_date "
            "ON decisions(ticker, analysis_date)"
        )
        conn.commit()


def save_decision(
    db_path: str,
    decision: FinalDecision,
    *,
    thread_id: str,
    session_id: str,
    quick_model: str,
    deep_model: str,
    report_path: Optional[str] = None,
) -> None:
    """Insert or replace a validated FinalDecision record in SQLite."""
    init_app_tables(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO decisions (
                run_id, thread_id, session_id, ticker, analysis_date,
                rating, confidence, conviction, risk_level,
                quick_model, deep_model, decision_json, report_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.run_id,
                thread_id,
                session_id,
                decision.ticker,
                decision.analysis_date,
                decision.rating.value,
                decision.confidence,
                decision.conviction,
                decision.risk_level,
                quick_model,
                deep_model,
                decision.model_dump_json(indent=2),
                report_path,
                created_at,
            ),
        )
        conn.commit()


def list_decisions(
    db_path: str,
    *,
    ticker: Optional[str] = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return recent saved decisions, newest first."""
    path = Path(db_path)
    if not path.exists():
        return []
    init_app_tables(db_path)
    with _connect(db_path) as conn:
        if ticker:
            rows = conn.execute(
                """
                SELECT run_id, thread_id, session_id, ticker, analysis_date,
                       rating, confidence, conviction, risk_level,
                       quick_model, deep_model, report_path, created_at
                FROM decisions
                WHERE ticker = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (ticker.strip().upper(), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT run_id, thread_id, session_id, ticker, analysis_date,
                       rating, confidence, conviction, risk_level,
                       quick_model, deep_model, report_path, created_at
                FROM decisions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(row) for row in rows]


def get_decision(db_path: str, run_id: str) -> Optional[FinalDecision]:
    """Load a full FinalDecision from SQLite by run_id."""
    path = Path(db_path)
    if not path.exists():
        return None
    init_app_tables(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT decision_json FROM decisions WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    if not row:
        return None
    return FinalDecision.model_validate(json.loads(row["decision_json"]))


def list_checkpoint_threads(db_path: str, *, limit: int = 30) -> list[dict[str, Any]]:
    """Inspect LangGraph's `checkpoints` table to list resumable thread IDs."""
    path = Path(db_path)
    if not path.exists():
        return []
    with _connect(db_path) as conn:
        table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        ).fetchone()
        if not table:
            return []
        rows = conn.execute(
            """
            SELECT thread_id,
                   COUNT(*) AS checkpoint_count,
                   MAX(checkpoint_id) AS latest_checkpoint_id
            FROM checkpoints
            GROUP BY thread_id
            ORDER BY latest_checkpoint_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
