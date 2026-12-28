"""Tests for 5-tier Pydantic decision output and Citation validation."""

import pytest
from pydantic import ValidationError

from tradingagents.schemas import Citation, DecisionRating, FinalDecision


def _valid_payload(**overrides):
    data = {
        "ticker": " aapl ",
        "analysis_date": "2026-12-28",
        "run_id": "run123",
        "rating": DecisionRating.BUY,
        "confidence": 0.72,
        "conviction": "MEDIUM",
        "risk_level": "MEDIUM",
        "time_horizon": "MEDIUM_TERM",
        "suggested_position_pct": 5.0,
        "entry_price": 200.0,
        "target_price": 230.0,
        "stop_loss_price": 185.0,
        "executive_summary": "Balanced upside supported by strong cash flow [1] and uptrend [2].",
        "bull_case_summary": "Services margins and buybacks continue expanding [5].",
        "bear_case_summary": "Valuation multiple leaves limited margin of safety [5].",
        "key_catalysts": ["Next quarterly earnings"],
        "key_risks": ["Multiple compression"],
        "risk_mitigations": ["Hard stop at 185"],
        "action_plan": "Scale into half position near 200, reassess on earnings.",
        "citation_ids": [1, 2, 2, 5, -1, 0],
    }
    data.update(overrides)
    return data


def test_all_five_decision_tiers_supported():
    tiers = [r.value for r in DecisionRating]
    assert tiers == ["STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"]


def test_final_decision_normalizes_ticker_and_citations():
    decision = FinalDecision.model_validate(_valid_payload())
    assert decision.ticker == "AAPL"
    assert decision.citation_ids == [1, 2, 5]


def test_confidence_out_of_range_rejected():
    with pytest.raises(ValidationError):
        FinalDecision.model_validate(_valid_payload(confidence=1.2))


def test_buy_requires_target_above_stop_loss():
    with pytest.raises(ValidationError):
        FinalDecision.model_validate(
            _valid_payload(rating=DecisionRating.STRONG_BUY, target_price=170.0, stop_loss_price=190.0)
        )


def test_sell_requires_target_below_stop_loss():
    decision = FinalDecision.model_validate(
        _valid_payload(rating=DecisionRating.SELL, target_price=170.0, stop_loss_price=215.0)
    )
    assert decision.rating == DecisionRating.SELL
    with pytest.raises(ValidationError):
        FinalDecision.model_validate(
            _valid_payload(rating=DecisionRating.STRONG_SELL, target_price=230.0, stop_loss_price=210.0)
        )


def test_citation_format_line():
    c = Citation(id=1, tool="quote", query="AAPL snapshot", source="yfinance", as_of="2026-12-28")
    assert c.format_line() == "[1] quote AAPL snapshot (yfinance, as of 2026-12-28)"


def test_trade_math_upside_downside_and_rr():
    decision = FinalDecision.model_validate(_valid_payload(entry_price=200.0, target_price=230.0, stop_loss_price=185.0))
    tm = decision.trade_math()
    assert tm["upside_pct"] == 15.0
    assert tm["downside_pct"] == -7.5
    assert tm["risk_reward_ratio"] == 2.0
