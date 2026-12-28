"""Trading-desk agent node factories for LangGraph."""

from tradingagents.agents.analysts import (
    make_fundamentals_analyst,
    make_market_analyst,
    make_news_analyst,
    make_sentiment_analyst,
)
from tradingagents.agents.portfolio_manager import make_portfolio_manager
from tradingagents.agents.researchers import (
    make_bear_researcher,
    make_bull_researcher,
    make_research_manager,
)
from tradingagents.agents.risk_team import (
    make_risk_aggressive,
    make_risk_conservative,
    make_risk_neutral,
)
from tradingagents.agents.trader import make_trader

__all__ = [
    "make_bear_researcher",
    "make_bull_researcher",
    "make_fundamentals_analyst",
    "make_market_analyst",
    "make_news_analyst",
    "make_portfolio_manager",
    "make_research_manager",
    "make_risk_aggressive",
    "make_risk_conservative",
    "make_risk_neutral",
    "make_sentiment_analyst",
    "make_trader",
]
