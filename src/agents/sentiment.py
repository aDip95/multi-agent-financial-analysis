"""Sentiment Agent — analyses news headlines using an LLM.

Uses the Anthropic API to score financial news headlines for sentiment,
producing a per-ticker aggregated sentiment score.
"""

from __future__ import annotations

import json
import os
from typing import Any

import yfinance as yf
from loguru import logger

try:
    import anthropic
except ImportError:
    anthropic = None  # type: ignore[assignment]


_SYSTEM_PROMPT = """\
You are a financial sentiment analyst. For each headline, output a JSON object:
{"headline": "<original>", "sentiment": "positive"|"negative"|"neutral", "score": <float -1 to 1>, "reasoning": "<one sentence>"}
Respond ONLY with a JSON array of such objects, no markdown fences."""


def _fetch_headlines(ticker: str, max_headlines: int = 15) -> list[str]:
    """Fetch recent news headlines from yfinance."""
    logger.info("Fetching headlines for {}", ticker)
    tk = yf.Ticker(ticker)
    news = tk.news or []
    headlines: list[str] = []
    for item in news[:max_headlines]:
        title = item.get("title", "")
        if title:
            headlines.append(title)
    logger.info("Got {} headlines for {}", len(headlines), ticker)
    return headlines


def _score_with_llm(headlines: list[str]) -> list[dict[str, Any]]:
    """Call Anthropic API to score headlines."""
    if anthropic is None:
        raise ImportError("anthropic package not installed — pip install anthropic")

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set")

    client = anthropic.Anthropic(api_key=api_key)
    user_msg = "Analyse these financial headlines:\n" + "\n".join(
        f"{i+1}. {h}" for i, h in enumerate(headlines)
    )

    logger.info("Calling Anthropic API for {} headlines", len(headlines))
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )

    text = response.content[0].text.strip()
    # Strip possible markdown fences
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    scored: list[dict[str, Any]] = json.loads(text)
    return scored


def _fallback_rule_based(headlines: list[str]) -> list[dict[str, Any]]:
    """Simple keyword-based fallback when LLM is unavailable."""
    positive_words = {"surge", "gain", "rally", "up", "beat", "record", "growth", "profit", "bullish", "upgrade"}
    negative_words = {"drop", "fall", "crash", "down", "miss", "loss", "decline", "bearish", "downgrade", "cut", "risk"}

    results: list[dict[str, Any]] = []
    for h in headlines:
        lower = h.lower()
        pos = sum(1 for w in positive_words if w in lower)
        neg = sum(1 for w in negative_words if w in lower)
        total = pos + neg
        if total == 0:
            sentiment, score = "neutral", 0.0
        elif pos > neg:
            sentiment, score = "positive", round(min(pos / max(total, 1), 1.0), 2)
        else:
            sentiment, score = "negative", round(-min(neg / max(total, 1), 1.0), 2)
        results.append({
            "headline": h,
            "sentiment": sentiment,
            "score": score,
            "reasoning": "rule-based fallback",
        })
    return results


class SentimentAgent:
    """Analyses news sentiment for a stock ticker."""

    name: str = "SentimentAnalyst"

    def __init__(self, use_llm: bool = True) -> None:
        self.use_llm = use_llm

    def run(self, ticker: str) -> dict[str, Any]:
        """Execute sentiment analysis.

        Args:
            ticker: Stock symbol.

        Returns:
            Dict with headline_scores list, aggregate sentiment, overall score.
        """
        logger.info("[{}] Sentiment analysis for {}", self.name, ticker)

        headlines = _fetch_headlines(ticker)
        if not headlines:
            return {
                "ticker": ticker,
                "headline_count": 0,
                "headline_scores": [],
                "aggregate_sentiment": "neutral",
                "aggregate_score": 0.0,
                "flags": ["NO_HEADLINES: Could not retrieve any recent headlines"],
            }

        # Score headlines
        try:
            if self.use_llm:
                scored = _score_with_llm(headlines)
            else:
                scored = _fallback_rule_based(headlines)
        except Exception as exc:
            logger.warning("LLM scoring failed ({}), using fallback", exc)
            scored = _fallback_rule_based(headlines)

        # Aggregate
        scores = [s.get("score", 0.0) for s in scored]
        avg_score = sum(scores) / len(scores) if scores else 0.0

        if avg_score > 0.15:
            agg_sentiment = "positive"
        elif avg_score < -0.15:
            agg_sentiment = "negative"
        else:
            agg_sentiment = "neutral"

        # Flags
        flags: list[str] = []
        if avg_score < -0.5:
            flags.append("STRONG_NEGATIVE_SENTIMENT: avg score below -0.5")
        neg_count = sum(1 for s in scored if s.get("sentiment") == "negative")
        if len(scored) > 0 and neg_count / len(scored) > 0.6:
            flags.append(f"MAJORITY_NEGATIVE: {neg_count}/{len(scored)} headlines negative")

        result: dict[str, Any] = {
            "ticker": ticker,
            "headline_count": len(scored),
            "headline_scores": scored,
            "aggregate_sentiment": agg_sentiment,
            "aggregate_score": round(avg_score, 3),
            "flags": flags,
        }

        logger.info("[{}] {} sentiment={} score={:.3f}",
                     self.name, ticker, agg_sentiment, avg_score)
        return result
