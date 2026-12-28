"""Shared helpers for invoking LLMs safely, extracting JSON, and tracking stages."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from tradingagents.reliability import RateLimiter, RetryPolicy, call_with_retry


def extract_usage_tokens(response: Any) -> dict[str, int]:
    """Read standard LangChain usage_metadata token counts when provided by the LLM."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        tot = int(usage.get("total_tokens") or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def append_metric(existing: Optional[list[dict]], metric: dict[str, Any]) -> list[dict]:
    items = list(existing or [])
    items.append(metric)
    return items


def message_content_to_text(content: Any) -> str:
    """Normalize LangChain message content (string or block list) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def invoke_llm_with_metrics(
    llm: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    config: Optional[RunnableConfig] = None,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    label: str = "llm_call",
) -> tuple[str, dict[str, Any]]:
    """Invoke a chat model with retries, rate limiting, latency timing, and token counts."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    start = time.perf_counter()

    def _call() -> Any:
        return llm.invoke(messages, config=config) if config else llm.invoke(messages)

    response = call_with_retry(
        _call,
        policy=retry_policy,
        rate_limiter=rate_limiter,
        label=label,
    )
    elapsed = round(time.perf_counter() - start, 2)
    tokens = extract_usage_tokens(response)
    content = response.content if hasattr(response, "content") else response
    text = message_content_to_text(content)
    metric = {"stage": label, "duration_s": elapsed, **tokens}
    return text, metric


def invoke_llm_text(
    llm: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    config: Optional[RunnableConfig] = None,
    retry_policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    label: str = "llm_call",
) -> str:
    """Invoke a chat model with retries, rate limiting, and Langfuse callbacks."""
    text, _metric = invoke_llm_with_metrics(
        llm,
        system_prompt,
        user_prompt,
        config=config,
        retry_policy=retry_policy,
        rate_limiter=rate_limiter,
        label=label,
    )
    return text


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from plain text or fenced ```json blocks."""
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output.")
    return json.loads(text[start : end + 1])


def append_stage(existing: Optional[list[str]], stage_name: str) -> list[str]:
    stages = list(existing or [])
    stages.append(stage_name)
    return stages


def last_item(items: Optional[list[str]], default: str = "(none yet)") -> str:
    return items[-1] if items else default


def build_stage_config(
    config: Optional[RunnableConfig],
    *,
    stage: str,
    tier: str,
    model: str,
) -> RunnableConfig:
    """Attach stage/tier tags onto the existing LangGraph RunnableConfig."""
    base: dict[str, Any] = dict(config or {})
    tags = list(base.get("tags") or [])
    for tag in (f"stage:{stage}", f"tier:{tier}", f"model:{model}"):
        if tag not in tags:
            tags.append(tag)
    base["tags"] = tags

    metadata = dict(base.get("metadata") or {})
    metadata["stage"] = stage
    metadata["model_tier"] = tier
    metadata["model_name"] = model
    lf_tags = list(metadata.get("langfuse_tags") or [])
    for tag in (f"stage:{stage}", f"tier:{tier}"):
        if tag not in lf_tags:
            lf_tags.append(tag)
    if lf_tags:
        metadata["langfuse_tags"] = lf_tags
    base["metadata"] = metadata
    return base  # type: ignore[return-value]
