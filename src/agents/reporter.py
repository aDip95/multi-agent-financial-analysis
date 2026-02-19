"""Reporter Agent — synthesizes analysis from all other agents into a report.

Produces a structured JSON report and optionally a PDF summary using the
Anthropic API for executive narrative generation.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from loguru import logger

try:
    import anthropic
except ImportError:
    anthropic = None  # type: ignore[assignment]


_REPORT_SYSTEM = """\
You are a senior financial analyst writing an executive summary.
Given the structured analysis data, write a concise 3-paragraph report:
1. Market overview & technical signals
2. Risk assessment highlights
3. Sentiment landscape & recommendation

Be specific: reference numbers, signals, and flags from the data.
Write in professional but accessible English. Max 300 words total."""


def _generate_narrative(analysis_data: dict[str, Any]) -> str:
    """Use LLM to generate executive narrative."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or anthropic is None:
        return _fallback_narrative(analysis_data)

    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            system=_REPORT_SYSTEM,
            messages=[{
                "role": "user",
                "content": f"Analysis data:\n{json.dumps(analysis_data, indent=2, default=str)}",
            }],
        )
        return response.content[0].text.strip()
    except Exception as exc:
        logger.warning("LLM narrative generation failed: {}", exc)
        return _fallback_narrative(analysis_data)


def _fallback_narrative(data: dict[str, Any]) -> str:
    """Template-based fallback when LLM is unavailable."""
    parts: list[str] = []
    for ticker_data in data.get("tickers", {}).values():
        t = ticker_data.get("ticker", "N/A")
        market = ticker_data.get("market_analysis", {})
        risk = ticker_data.get("risk_analysis", {})
        sentiment = ticker_data.get("sentiment_analysis", {})

        signal = market.get("signal", "N/A")
        rsi = market.get("indicators", {}).get("rsi_14", "N/A")
        risk_level = risk.get("risk_level", "N/A")
        sharpe = risk.get("risk_metrics", {}).get("sharpe_ratio", "N/A")
        sent_score = sentiment.get("aggregate_score", "N/A")

        parts.append(
            f"{t}: Signal={signal}, RSI={rsi}, Risk={risk_level}, "
            f"Sharpe={sharpe}, Sentiment={sent_score}"
        )

    summary = " | ".join(parts) if parts else "No data available."
    return f"Executive Summary (auto-generated): {summary}"


def _collect_all_flags(ticker_data: dict[str, Any]) -> list[str]:
    """Merge flags from all agents."""
    flags: list[str] = []
    for section in ["risk_analysis", "sentiment_analysis"]:
        section_flags = ticker_data.get(section, {}).get("flags", [])
        flags.extend(section_flags)
    return flags


class ReporterAgent:
    """Synthesizes a consolidated report from all agent outputs."""

    name: str = "Reporter"

    def run(self, analysis_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Generate consolidated report.

        Args:
            analysis_results: Dict mapping ticker → {market_analysis, risk_analysis, sentiment_analysis}.

        Returns:
            Full report dict with per-ticker summaries, executive narrative,
            and overall recommendation.
        """
        logger.info("[{}] Generating consolidated report for {} tickers",
                     self.name, len(analysis_results))

        ticker_summaries: dict[str, Any] = {}
        all_flags: list[str] = []

        for ticker, data in analysis_results.items():
            market = data.get("market_analysis", {})
            risk = data.get("risk_analysis", {})
            sentiment = data.get("sentiment_analysis", {})

            flags = _collect_all_flags(data)
            all_flags.extend([f"[{ticker}] {f}" for f in flags])

            ticker_summaries[ticker] = {
                "name": market.get("ticker_info", {}).get("name", ticker),
                "price": market.get("latest_price"),
                "signal": market.get("signal"),
                "risk_level": risk.get("risk_level"),
                "sharpe_ratio": risk.get("risk_metrics", {}).get("sharpe_ratio"),
                "max_drawdown": risk.get("risk_metrics", {}).get("max_drawdown"),
                "var_95": risk.get("risk_metrics", {}).get("var_95_1d"),
                "sentiment": sentiment.get("aggregate_sentiment"),
                "sentiment_score": sentiment.get("aggregate_score"),
                "flags": flags,
            }

        # Overall composite score (simple heuristic)
        composite_scores: dict[str, float] = {}
        for ticker, summary in ticker_summaries.items():
            score = 0.0
            # Signal component
            signal_map = {"STRONG_BUY": 2, "BUY": 1, "NEUTRAL": 0, "SELL": -1, "STRONG_SELL": -2}
            score += signal_map.get(summary.get("signal", "NEUTRAL"), 0) * 15

            # Risk component (lower is better)
            risk_map = {"LOW": 20, "MEDIUM": 0, "HIGH": -20}
            score += risk_map.get(summary.get("risk_level", "MEDIUM"), 0)

            # Sharpe component
            sharpe = summary.get("sharpe_ratio", 0) or 0
            score += min(max(sharpe * 10, -20), 20)

            # Sentiment component
            sent = summary.get("sentiment_score", 0) or 0
            score += sent * 20

            composite_scores[ticker] = round(score, 1)

        # Generate narrative
        narrative_data = {"tickers": analysis_results}
        narrative = _generate_narrative(narrative_data)

        report: dict[str, Any] = {
            "report_metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "tickers_analyzed": list(analysis_results.keys()),
                "total_flags": len(all_flags),
            },
            "executive_narrative": narrative,
            "ticker_summaries": ticker_summaries,
            "composite_scores": composite_scores,
            "ranking": sorted(composite_scores, key=composite_scores.get, reverse=True),  # type: ignore[arg-type]
            "all_flags": all_flags,
        }

        logger.info("[{}] Report complete. Ranking: {} | Flags: {}",
                     self.name, report["ranking"], len(all_flags))
        return report
