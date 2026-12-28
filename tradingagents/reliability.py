"""Configurable retry (exponential backoff + jitter) and rate-limit helpers."""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)

# Substrings commonly seen in transient LLM / market-data errors across providers
_TRANSIENT_HINTS = (
    "429",
    "rate limit",
    "rate_limit",
    "too many requests",
    "quota exceeded",
    "temporarily unavailable",
    "service unavailable",
    "overloaded",
    "timeout",
    "timed out",
    "connection reset",
    "connection error",
    "bad gateway",
    "502",
    "503",
    "504",
    "try again",
)


@dataclass(frozen=True)
class RetryPolicy:
    """Controls retry attempts and exponential backoff timing."""

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 20.0
    jitter_ratio: float = 0.25

    def delay_for_attempt(self, attempt: int) -> float:
        """Return backoff sleep duration for 1-based failed attempt number."""
        raw = min(self.max_delay, self.base_delay * (2 ** max(0, attempt - 1)))
        if raw <= 0:
            return 0.0
        jitter = raw * self.jitter_ratio * random.uniform(-1.0, 1.0)
        return max(0.0, raw + jitter)


def is_transient_error(exc: BaseException) -> bool:
    """Return True if an exception looks retryable (rate limit, timeout, 5xx)."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    name = type(exc).__name__.lower()
    if any(k in name for k in ("ratelimit", "timeout", "apiconnection", "serviceunavailable")):
        return True
    msg = str(exc).lower()
    return any(hint in msg for hint in _TRANSIENT_HINTS)


class RateLimiter:
    """Simple thread-safe token-bucket / min-interval rate limiter."""

    def __init__(
        self,
        requests_per_minute: int = 30,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be >= 1")
        self.requests_per_minute = requests_per_minute
        self._min_interval = 60.0 / float(requests_per_minute)
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> float:
        """Wait until the next request slot is available. Returns seconds waited."""
        with self._lock:
            now = self._clock()
            wait = max(0.0, self._next_allowed - now)
            scheduled = max(now, self._next_allowed)
            self._next_allowed = scheduled + self._min_interval
        if wait > 0:
            self._sleep(wait)
        return wait


def call_with_retry(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    rate_limiter: Optional[RateLimiter] = None,
    label: str = "operation",
    sleep_fn: Callable[[float], None] = time.sleep,
    retry_if: Callable[[BaseException], bool] = is_transient_error,
    on_retry: Optional[Callable[[int, float, BaseException], None]] = None,
) -> T:
    """Execute `fn` under rate limiting and exponential backoff retries."""
    attempt = 0
    while True:
        if rate_limiter is not None:
            rate_limiter.acquire()
        try:
            return fn()
        except Exception as exc:
            attempt += 1
            if attempt > policy.max_retries or not retry_if(exc):
                raise
            delay = policy.delay_for_attempt(attempt)
            logger.warning(
                "Retrying %s (%d/%d) in %.2fs after %s: %s",
                label,
                attempt,
                policy.max_retries,
                delay,
                type(exc).__name__,
                exc,
            )
            if on_retry is not None:
                on_retry(attempt, delay, exc)
            if delay > 0:
                sleep_fn(delay)
