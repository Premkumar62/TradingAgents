"""Tests for RetryPolicy, transient error detection, and RateLimiter."""

import pytest

from tradingagents.reliability import RateLimiter, RetryPolicy, call_with_retry, is_transient_error


def test_retries_transient_error_then_succeeds():
    attempts = {"count": 0}
    sleeps = []

    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("HTTP 429 rate limit exceeded")
        return "ok"

    result = call_with_retry(
        flaky,
        policy=RetryPolicy(max_retries=3, base_delay=0.5, max_delay=4.0, jitter_ratio=0.0),
        sleep_fn=sleeps.append,
        label="test_flaky",
    )
    assert result == "ok"
    assert attempts["count"] == 3
    assert sleeps == [0.5, 1.0]


def test_non_transient_error_fails_immediately():
    attempts = {"count": 0}

    def bad_input():
        attempts["count"] += 1
        raise ValueError("invalid ticker format")

    with pytest.raises(ValueError):
        call_with_retry(
            bad_input,
            policy=RetryPolicy(max_retries=3, base_delay=0.5),
            sleep_fn=lambda _s: None,
        )
    assert attempts["count"] == 1
    assert is_transient_error(TimeoutError("timed out")) is True


def test_rate_limiter_enforces_spacing():
    now = {"t": 0.0}
    slept = []

    def fake_clock():
        return now["t"]

    def fake_sleep(seconds):
        slept.append(round(seconds, 4))
        now["t"] += seconds

    limiter = RateLimiter(requests_per_minute=60, clock=fake_clock, sleep_fn=fake_sleep)
    assert limiter.acquire() == 0.0
    assert limiter.acquire() == pytest.approx(1.0)
    assert limiter.acquire() == pytest.approx(1.0)
    assert slept == [1.0, 1.0]
