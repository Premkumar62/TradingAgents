"""Citation tracking so every figure in the final report maps to a numbered Source."""

from __future__ import annotations

import re
from typing import Optional

from tradingagents.schemas import Citation


def sanitize_citation_markers(text: str, valid_ids: Optional[list[int]] = None) -> str:
    """Fix common LLM citation typos like `[-2]` -> `[2]` when the positive ID exists."""
    if not text:
        return text
    allowed = set(valid_ids) if valid_ids else None

    def _replace(match: re.Match[str]) -> str:
        num = int(match.group(1))
        if allowed is None or num in allowed:
            return f"[{num}]"
        return match.group(0)

    return re.sub(r"\[-(\d+)\]", _replace, text)


def add_citation(
    existing: Optional[list[dict]],
    *,
    tool: str,
    query: str,
    source: str,
    as_of: str,
) -> tuple[list[dict], int]:
    """Append a citation (or reuse an identical one) and return (updated_list, citation_id)."""
    citations = [dict(item) for item in (existing or [])]
    for item in citations:
        if (
            item.get("tool") == tool
            and item.get("query") == query
            and item.get("source") == source
            and item.get("as_of") == as_of
        ):
            return citations, int(item["id"])

    next_id = max((int(c["id"]) for c in citations), default=0) + 1
    record = Citation(
        id=next_id,
        tool=tool,
        query=query,
        source=source,
        as_of=as_of,
    )
    citations.append(record.model_dump())
    return citations, next_id


def format_sources_block(citations: Optional[list[dict]]) -> str:
    """Format citations as the numbered Sources section matching TradingAgents output."""
    if not citations:
        return "Sources:\n(No external data citations recorded.)"
    lines = ["Sources:"]
    for raw in sorted(citations, key=lambda c: int(c["id"])):
        c = Citation.model_validate(raw)
        lines.append(c.format_line())
    return "\n".join(lines)
