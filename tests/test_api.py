"""Tests for API endpoints and agent components."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.tools.finance_tools import (
    compute_bollinger_bands,
    compute_macd,
    compute_max_drawdown,
    compute_returns,
    compute_rsi,
    compute_sharpe_ratio,
    compute_var,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def sample_prices() -> pd.Series:
    """Generate a synthetic price series for testing."""
    np.random.seed(42)
    n = 300
    returns = np.random.normal(0.0005, 0.02, n)
    prices = 100 * np.exp(np.cumsum(returns))
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.Series(prices, index=dates, name="Close")


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Generate synthetic OHLCV DataFrame."""
    np.random.seed(42)
    n = 300
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    df = pd.DataFrame({
        "Open": close - np.random.rand(n) * 0.5,
        "High": close + np.random.rand(n) * 1.0,
        "Low": close - np.random.rand(n) * 1.0,
        "Close": close,
        "Volume": np.random.randint(1_000_000, 50_000_000, n),
    }, index=dates)
    return df


# ---------------------------------------------------------------------------
# Finance tools tests
# ---------------------------------------------------------------------------

class TestFinanceTools:
    """Tests for technical indicators and risk metrics."""

    def test_compute_rsi_range(self, sample_prices: pd.Series) -> None:
        rsi = compute_rsi(sample_prices)
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_compute_rsi_length(self, sample_prices: pd.Series) -> None:
        rsi = compute_rsi(sample_prices, window=14)
        assert len(rsi) == len(sample_prices)

    def test_compute_macd_columns(self, sample_prices: pd.Series) -> None:
        macd_df = compute_macd(sample_prices)
        assert set(macd_df.columns) == {"macd", "signal", "histogram"}

    def test_compute_macd_histogram_is_diff(self, sample_prices: pd.Series) -> None:
        macd_df = compute_macd(sample_prices)
        diff = macd_df["macd"] - macd_df["signal"]
        pd.testing.assert_series_equal(macd_df["histogram"], diff, check_names=False)

    def test_bollinger_bands_structure(self, sample_prices: pd.Series) -> None:
        bb = compute_bollinger_bands(sample_prices)
        assert set(bb.columns) == {"middle", "upper", "lower"}
        valid = bb.dropna()
        assert (valid["upper"] >= valid["middle"]).all()
        assert (valid["lower"] <= valid["middle"]).all()

    def test_compute_returns_length(self, sample_prices: pd.Series) -> None:
        ret = compute_returns(sample_prices)
        assert len(ret) == len(sample_prices) - 1

    def test_var_positive(self, sample_prices: pd.Series) -> None:
        ret = compute_returns(sample_prices)
        var = compute_var(ret, confidence=0.95)
        assert var > 0

    def test_var_99_greater_than_95(self, sample_prices: pd.Series) -> None:
        ret = compute_returns(sample_prices)
        var_95 = compute_var(ret, confidence=0.95)
        var_99 = compute_var(ret, confidence=0.99)
        assert var_99 >= var_95

    def test_sharpe_ratio_finite(self, sample_prices: pd.Series) -> None:
        ret = compute_returns(sample_prices)
        sharpe = compute_sharpe_ratio(ret)
        assert np.isfinite(sharpe)

    def test_max_drawdown_positive(self, sample_prices: pd.Series) -> None:
        dd = compute_max_drawdown(sample_prices)
        assert dd["max_drawdown"] >= 0
        assert "peak_date" in dd
        assert "trough_date" in dd


# ---------------------------------------------------------------------------
# Agent tests (mocked yfinance)
# ---------------------------------------------------------------------------

class TestMarketAnalystAgent:
    """Tests for MarketAnalystAgent with mocked data."""

    @patch("src.agents.market_analyst.fetch_ohlcv")
    @patch("src.agents.market_analyst.get_ticker_info")
    def test_run_returns_expected_keys(
        self,
        mock_info: MagicMock,
        mock_ohlcv: MagicMock,
        sample_ohlcv: pd.DataFrame,
    ) -> None:
        from src.agents.market_analyst import MarketAnalystAgent

        mock_ohlcv.return_value = sample_ohlcv
        mock_info.return_value = {"symbol": "TEST", "name": "Test Corp", "sector": "Tech"}

        agent = MarketAnalystAgent()
        result = agent.run("TEST", period="1y")

        assert "latest_price" in result
        assert "indicators" in result
        assert "signal" in result
        assert result["signal"] in {"STRONG_BUY", "BUY", "NEUTRAL", "SELL", "STRONG_SELL"}

    @patch("src.agents.market_analyst.fetch_ohlcv")
    @patch("src.agents.market_analyst.get_ticker_info")
    def test_indicators_populated(
        self,
        mock_info: MagicMock,
        mock_ohlcv: MagicMock,
        sample_ohlcv: pd.DataFrame,
    ) -> None:
        from src.agents.market_analyst import MarketAnalystAgent

        mock_ohlcv.return_value = sample_ohlcv
        mock_info.return_value = {"symbol": "TEST", "name": "Test Corp"}

        result = MarketAnalystAgent().run("TEST")
        indicators = result["indicators"]
        assert "rsi_14" in indicators
        assert "macd" in indicators
        assert "bollinger_upper" in indicators


class TestRiskManagerAgent:
    """Tests for RiskManagerAgent with mocked data."""

    @patch("src.agents.risk_manager.fetch_ohlcv")
    def test_run_returns_risk_level(
        self,
        mock_ohlcv: MagicMock,
        sample_ohlcv: pd.DataFrame,
    ) -> None:
        from src.agents.risk_manager import RiskManagerAgent

        mock_ohlcv.return_value = sample_ohlcv
        agent = RiskManagerAgent()
        result = agent.run("TEST")

        assert result["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
        assert "risk_metrics" in result
        assert "return_stats" in result


class TestSentimentAgent:
    """Tests for SentimentAgent with fallback scoring."""

    @patch("src.agents.sentiment._fetch_headlines")
    def test_fallback_scoring(self, mock_fetch: MagicMock) -> None:
        from src.agents.sentiment import SentimentAgent

        mock_fetch.return_value = [
            "Stock surges to record high after earnings beat",
            "Market crash fears mount as recession looms",
            "Company announces quarterly dividend",
        ]

        agent = SentimentAgent(use_llm=False)
        result = agent.run("TEST")

        assert result["headline_count"] == 3
        assert result["aggregate_sentiment"] in {"positive", "negative", "neutral"}
        assert isinstance(result["aggregate_score"], float)

    @patch("src.agents.sentiment._fetch_headlines")
    def test_no_headlines(self, mock_fetch: MagicMock) -> None:
        from src.agents.sentiment import SentimentAgent

        mock_fetch.return_value = []
        result = SentimentAgent(use_llm=False).run("TEST")
        assert result["headline_count"] == 0
        assert result["aggregate_sentiment"] == "neutral"


class TestReporterAgent:
    """Tests for ReporterAgent."""

    def test_reporter_generates_report(self) -> None:
        from src.agents.reporter import ReporterAgent

        mock_results = {
            "AAPL": {
                "market_analysis": {
                    "ticker_info": {"name": "Apple Inc", "symbol": "AAPL"},
                    "latest_price": 195.0,
                    "signal": "BUY",
                    "indicators": {"rsi_14": 55.0},
                },
                "risk_analysis": {
                    "risk_level": "LOW",
                    "risk_metrics": {"sharpe_ratio": 1.2, "max_drawdown": 0.08, "var_95_1d": 0.018},
                    "flags": [],
                },
                "sentiment_analysis": {
                    "aggregate_sentiment": "positive",
                    "aggregate_score": 0.35,
                    "flags": [],
                },
            }
        }

        agent = ReporterAgent()
        report = agent.run(mock_results)

        assert "ticker_summaries" in report
        assert "AAPL" in report["ticker_summaries"]
        assert "composite_scores" in report
        assert "ranking" in report
        assert "executive_narrative" in report


# ---------------------------------------------------------------------------
# API tests
# ---------------------------------------------------------------------------

class TestAPI:
    """Tests for FastAPI endpoints."""

    def test_health(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    @patch("src.api.main.run_analysis")
    def test_analyze_success(self, mock_run: MagicMock, client: TestClient) -> None:
        mock_run.return_value = {
            "report_metadata": {"tickers_analyzed": ["AAPL"]},
            "ticker_summaries": {},
            "composite_scores": {"AAPL": 25.0},
            "ranking": ["AAPL"],
        }

        response = client.post("/analyze", json={
            "tickers": ["AAPL"],
            "period": "1y",
            "use_llm": False,
        })
        assert response.status_code == 200
        assert "composite_scores" in response.json()

    def test_analyze_invalid_period(self, client: TestClient) -> None:
        response = client.post("/analyze", json={
            "tickers": ["AAPL"],
            "period": "invalid",
        })
        assert response.status_code == 422

    def test_analyze_empty_tickers(self, client: TestClient) -> None:
        response = client.post("/analyze", json={
            "tickers": [],
            "period": "1y",
        })
        assert response.status_code == 422
