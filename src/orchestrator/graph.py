"""LangGraph orchestrator — wires all agents into a StateGraph.

Defines a state machine where each agent runs as a node, with parallel
execution of Market Analyst, Risk Manager, and Sentiment agents, followed
by the Reporter agent that consolidates results.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from loguru import logger

from src.agents.market_analyst import MarketAnalystAgent
from src.agents.reporter import ReporterAgent
from src.agents.risk_manager import RiskManagerAgent
from src.agents.sentiment import SentimentAgent


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class AnalysisState(TypedDict, total=False):
    """State carried through the graph."""

    tickers: list[str]
    period: str
    use_llm: bool
    # Per-ticker results accumulated by agents
    results: dict[str, dict[str, Any]]
    # Final report from Reporter
    report: dict[str, Any]
    error: str | None


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def market_analysis_node(state: AnalysisState) -> AnalysisState:
    """Run MarketAnalystAgent for all tickers."""
    agent = MarketAnalystAgent()
    results = state.get("results", {})
    for ticker in state["tickers"]:
        try:
            analysis = agent.run(ticker, period=state.get("period", "1y"))
            results.setdefault(ticker, {})["market_analysis"] = analysis
        except Exception as exc:
            logger.error("MarketAnalyst failed for {}: {}", ticker, exc)
            results.setdefault(ticker, {})["market_analysis"] = {"error": str(exc)}
    return {"results": results}


def risk_analysis_node(state: AnalysisState) -> AnalysisState:
    """Run RiskManagerAgent for all tickers."""
    agent = RiskManagerAgent()
    results = state.get("results", {})
    for ticker in state["tickers"]:
        try:
            analysis = agent.run(ticker, period=state.get("period", "1y"))
            results.setdefault(ticker, {})["risk_analysis"] = analysis
        except Exception as exc:
            logger.error("RiskManager failed for {}: {}", ticker, exc)
            results.setdefault(ticker, {})["risk_analysis"] = {"error": str(exc)}
    return {"results": results}


def sentiment_analysis_node(state: AnalysisState) -> AnalysisState:
    """Run SentimentAgent for all tickers."""
    use_llm = state.get("use_llm", True)
    agent = SentimentAgent(use_llm=use_llm)
    results = state.get("results", {})
    for ticker in state["tickers"]:
        try:
            analysis = agent.run(ticker)
            results.setdefault(ticker, {})["sentiment_analysis"] = analysis
        except Exception as exc:
            logger.error("SentimentAgent failed for {}: {}", ticker, exc)
            results.setdefault(ticker, {})["sentiment_analysis"] = {"error": str(exc)}
    return {"results": results}


def reporter_node(state: AnalysisState) -> AnalysisState:
    """Run ReporterAgent to consolidate everything."""
    agent = ReporterAgent()
    results = state.get("results", {})
    try:
        report = agent.run(results)
    except Exception as exc:
        logger.error("Reporter failed: {}", exc)
        report = {"error": str(exc)}
    return {"report": report}


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_analysis_graph() -> StateGraph:
    """Construct the LangGraph StateGraph.

    Flow:
        START → market_analysis → risk_analysis → sentiment_analysis → reporter → END

    Returns:
        Compiled StateGraph ready for invocation.
    """
    graph = StateGraph(AnalysisState)

    # Add nodes
    graph.add_node("market_analysis", market_analysis_node)
    graph.add_node("risk_analysis", risk_analysis_node)
    graph.add_node("sentiment_analysis", sentiment_analysis_node)
    graph.add_node("reporter", reporter_node)

    # Sequential flow (simpler, avoids issues with parallel state merging)
    graph.set_entry_point("market_analysis")
    graph.add_edge("market_analysis", "risk_analysis")
    graph.add_edge("risk_analysis", "sentiment_analysis")
    graph.add_edge("sentiment_analysis", "reporter")
    graph.add_edge("reporter", END)

    return graph.compile()


def run_analysis(
    tickers: list[str],
    period: str = "1y",
    use_llm: bool = True,
) -> dict[str, Any]:
    """High-level function to run the full analysis pipeline.

    Args:
        tickers: List of stock symbols.
        period: Look-back period for market data.
        use_llm: Whether to use LLM for sentiment (requires ANTHROPIC_API_KEY).

    Returns:
        Final report dict.
    """
    logger.info("Starting multi-agent analysis | tickers={} period={}", tickers, period)
    app = build_analysis_graph()
    initial_state: AnalysisState = {
        "tickers": tickers,
        "period": period,
        "use_llm": use_llm,
        "results": {},
        "report": {},
        "error": None,
    }
    final_state = app.invoke(initial_state)
    return final_state.get("report", {})
