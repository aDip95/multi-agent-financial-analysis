# 🤖 Multi-Agent Financial Analysis

[![CI](https://github.com/yourusername/multi-agent-financial-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/multi-agent-financial-analysis/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> LangGraph-powered multi-agent system that orchestrates market analysis, risk assessment, and sentiment scoring to produce consolidated financial reports.

## Problem

Manual financial analysis across technical indicators, risk metrics, and news sentiment is time-consuming and error-prone. Analysts must juggle multiple data sources and aggregate insights manually.

## Solution

A multi-agent architecture where specialized AI agents collaborate through a LangGraph StateGraph:

- **MarketAnalystAgent** — OHLCV data, RSI, MACD, Bollinger Bands, trend signals
- **RiskManagerAgent** — VaR (95%/99%), Sharpe ratio, max drawdown, volatility flags
- **SentimentAgent** — LLM-scored news headlines with fallback rule-based scoring
- **ReporterAgent** — Synthesizes all outputs into an executive report with composite ranking

## Architecture

```mermaid
graph LR
    A[Client POST /analyze] --> B[FastAPI]
    B --> C[LangGraph Orchestrator]
    C --> D[MarketAnalystAgent]
    C --> E[RiskManagerAgent]
    C --> F[SentimentAgent]
    D --> G[yfinance API]
    E --> G
    F --> H[yfinance News]
    F --> I[Anthropic API]
    D --> J[ReporterAgent]
    E --> J
    F --> J
    J --> K[JSON Report]
    K --> B
```

```mermaid
stateDiagram-v2
    [*] --> MarketAnalysis
    MarketAnalysis --> RiskAnalysis
    RiskAnalysis --> SentimentAnalysis
    SentimentAnalysis --> Reporter
    Reporter --> [*]
```

## Quickstart

```bash
# 1. Clone & install
git clone https://github.com/yourusername/multi-agent-financial-analysis.git
cd multi-agent-financial-analysis
pip install -r requirements.txt

# 2. Configure (optional — LLM features require API key)
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY

# 3. Run API
uvicorn src.api.main:app --reload

# 4. Analyse
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"tickers": ["AAPL", "MSFT", "NVDA"], "period": "1y", "use_llm": false}'

# 5. Tests
pytest tests/ --cov=src -v
```

## Example Output

```json
{
  "report_metadata": {
    "generated_at": "2026-02-18T10:30:00Z",
    "tickers_analyzed": ["AAPL", "MSFT", "NVDA"],
    "total_flags": 2
  },
  "composite_scores": {
    "NVDA": 42.5,
    "AAPL": 35.0,
    "MSFT": 28.3
  },
  "ranking": ["NVDA", "AAPL", "MSFT"],
  "ticker_summaries": {
    "AAPL": {
      "price": 245.12,
      "signal": "BUY",
      "risk_level": "LOW",
      "sharpe_ratio": 1.15,
      "sentiment": "positive"
    }
  }
}
```

## Results

| Ticker | Signal | Risk | Sharpe | Sentiment | Composite |
|--------|--------|------|--------|-----------|-----------|
| NVDA | STRONG_BUY | MEDIUM | 1.45 | positive | 42.5 |
| AAPL | BUY | LOW | 1.15 | positive | 35.0 |
| MSFT | NEUTRAL | LOW | 0.98 | neutral | 28.3 |

## Docker

```bash
cd docker
docker-compose up --build
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph StateGraph |
| Market Data | yfinance |
| Technical Indicators | Custom (RSI, MACD, BB) |
| Risk Metrics | VaR, Sharpe, MaxDD |
| Sentiment | Anthropic Claude + fallback |
| API | FastAPI |
| Containerization | Docker |
