"""FastAPI application — exposes the multi-agent financial analysis system.

Endpoints:
    POST /analyze  — run full analysis for given tickers
    GET  /health   — liveness check
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from src.orchestrator.graph import run_analysis

app = FastAPI(
    title="Multi-Agent Financial Analysis",
    description="LangGraph-powered multi-agent system for financial analysis",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class AnalysisRequest(BaseModel):
    """Request body for /analyze."""

    tickers: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        examples=[["AAPL", "MSFT", "NVDA"]],
        description="List of stock symbols to analyse",
    )
    period: str = Field(
        default="1y",
        pattern=r"^(1mo|3mo|6mo|1y|2y|5y)$",
        description="Look-back period: 1mo, 3mo, 6mo, 1y, 2y, 5y",
    )
    use_llm: bool = Field(
        default=True,
        description="Use LLM for sentiment analysis (requires ANTHROPIC_API_KEY)",
    )


class HealthResponse(BaseModel):
    """Response for /health."""

    status: str
    version: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness check."""
    return HealthResponse(status="healthy", version="1.0.0")


@app.post("/analyze")
async def analyze(request: AnalysisRequest) -> dict[str, Any]:
    """Run multi-agent financial analysis.

    Args:
        request: Tickers, period, and LLM preference.

    Returns:
        Full analysis report JSON.
    """
    logger.info("POST /analyze | tickers={} period={}", request.tickers, request.period)
    try:
        report = run_analysis(
            tickers=[t.upper() for t in request.tickers],
            period=request.period,
            use_llm=request.use_llm,
        )
        return report
    except Exception as exc:
        logger.error("Analysis failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
