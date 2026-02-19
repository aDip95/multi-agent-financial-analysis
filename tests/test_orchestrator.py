"""Additional tests for orchestrator and edge cases."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.tools.finance_tools import compute_sharpe_ratio


# ---------------------------------------------------------------------------
# Edge cases for finance tools
# ---------------------------------------------------------------------------

class TestFinanceToolsEdgeCases:

    def test_sharpe_zero_std(self) -> None:
        """Sharpe should return 0 when std is zero (constant returns)."""
        sharpe = compute_sharpe_ratio(pd.Series(np.zeros(100)))
        assert sharpe == 0.0

    def test_var_horizon_scaling(self) -> None:
        """VaR scales with sqrt of horizon."""
        from src.tools.finance_tools import compute_var
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0, 0.02, 500))
        var_1d = compute_var(returns, confidence=0.95, horizon_days=1)
        var_10d = compute_var(returns, confidence=0.95, horizon_days=10)
        assert var_10d > var_1d  # multi-day VaR is larger


# ---------------------------------------------------------------------------
# Orchestrator graph construction
# ---------------------------------------------------------------------------

class TestOrchestrator:

    def test_build_graph_returns_compiled(self) -> None:
        from src.orchestrator.graph import build_analysis_graph
        app = build_analysis_graph()
        # compiled graph should be invokable
        assert hasattr(app, "invoke")

    @patch("src.orchestrator.graph.MarketAnalystAgent")
    @patch("src.orchestrator.graph.RiskManagerAgent")
    @patch("src.orchestrator.graph.SentimentAgent")
    def test_market_analysis_node_handles_error(
        self, mock_sent: MagicMock, mock_risk: MagicMock, mock_market: MagicMock,
    ) -> None:
        from src.orchestrator.graph import market_analysis_node

        mock_agent = MagicMock()
        mock_agent.run.side_effect = ValueError("API error")
        mock_market.return_value = mock_agent

        state = {"tickers": ["FAIL"], "period": "1y", "results": {}}
        result = market_analysis_node(state)
        assert "FAIL" in result["results"]
        assert "error" in result["results"]["FAIL"]["market_analysis"]

    @patch("src.orchestrator.graph.RiskManagerAgent")
    def test_risk_analysis_node_handles_error(self, mock_cls: MagicMock) -> None:
        from src.orchestrator.graph import risk_analysis_node

        mock_agent = MagicMock()
        mock_agent.run.side_effect = RuntimeError("fail")
        mock_cls.return_value = mock_agent

        state = {"tickers": ["X"], "period": "1y", "results": {}}
        result = risk_analysis_node(state)
        assert "error" in result["results"]["X"]["risk_analysis"]

    @patch("src.orchestrator.graph.SentimentAgent")
    def test_sentiment_node_handles_error(self, mock_cls: MagicMock) -> None:
        from src.orchestrator.graph import sentiment_analysis_node

        mock_agent = MagicMock()
        mock_agent.run.side_effect = RuntimeError("fail")
        mock_cls.return_value = mock_agent

        state = {"tickers": ["X"], "period": "1y", "use_llm": False, "results": {}}
        result = sentiment_analysis_node(state)
        assert "error" in result["results"]["X"]["sentiment_analysis"]


# ---------------------------------------------------------------------------
# Sentiment fallback scoring detail
# ---------------------------------------------------------------------------

class TestSentimentFallback:

    @patch("src.agents.sentiment._fetch_headlines")
    def test_negative_dominant_flag(self, mock_fetch: MagicMock) -> None:
        from src.agents.sentiment import SentimentAgent

        mock_fetch.return_value = [
            "Stock crashes amid market sell-off",
            "Revenue drops sharply, analysts downgrade",
            "Company faces decline in key markets",
            "Risk of further losses grows",
            "Market fall continues for third day",
        ]
        result = SentimentAgent(use_llm=False).run("TEST")
        assert result["aggregate_sentiment"] == "negative"
        # Should flag majority negative
        flag_texts = " ".join(result["flags"])
        assert "NEGATIVE" in flag_texts or result["aggregate_score"] < 0
