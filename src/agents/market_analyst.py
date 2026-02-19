"""Market Analyst Agent — retrieves OHLCV data and computes technical indicators.

Outputs a structured analysis with current price, trend signals, and
technical indicator values for a given ticker.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from loguru import logger

from src.tools.finance_tools import (
    compute_bollinger_bands,
    compute_macd,
    compute_rsi,
    fetch_ohlcv,
    get_ticker_info,
)


def _trend_signal(rsi: float, macd_hist: float, bb_position: str) -> str:
    """Heuristic trend signal from indicators."""
    bullish = 0
    if rsi < 30:
        bullish += 1
    elif rsi > 70:
        bullish -= 1
    if macd_hist > 0:
        bullish += 1
    else:
        bullish -= 1
    if bb_position == "below_lower":
        bullish += 1
    elif bb_position == "above_upper":
        bullish -= 1
    if bullish >= 2:
        return "STRONG_BUY"
    if bullish == 1:
        return "BUY"
    if bullish <= -2:
        return "STRONG_SELL"
    if bullish == -1:
        return "SELL"
    return "NEUTRAL"


def _bb_position(close: float, upper: float, lower: float) -> str:
    if close > upper:
        return "above_upper"
    if close < lower:
        return "below_lower"
    return "within_bands"


class MarketAnalystAgent:
    """Retrieves market data and produces a technical analysis snapshot."""

    name: str = "MarketAnalyst"

    def run(self, ticker: str, period: str = "1y") -> dict[str, Any]:
        """Execute market analysis.

        Args:
            ticker: Stock symbol.
            period: Look-back window for yfinance.

        Returns:
            Dict with keys: ticker_info, latest_price, indicators, signal,
            price_history (last 30 rows as records).
        """
        logger.info("[{}] Analysing {} (period={})", self.name, ticker, period)

        # Fetch data
        df: pd.DataFrame = fetch_ohlcv(ticker, period=period)
        info = get_ticker_info(ticker)

        close: pd.Series = df["Close"]

        # Indicators
        rsi_series = compute_rsi(close)
        macd_df = compute_macd(close)
        bb_df = compute_bollinger_bands(close)

        latest_close = float(close.iloc[-1])
        latest_rsi = float(rsi_series.iloc[-1])
        latest_macd = float(macd_df["macd"].iloc[-1])
        latest_macd_signal = float(macd_df["signal"].iloc[-1])
        latest_macd_hist = float(macd_df["histogram"].iloc[-1])
        latest_bb_upper = float(bb_df["upper"].iloc[-1])
        latest_bb_lower = float(bb_df["lower"].iloc[-1])
        latest_bb_middle = float(bb_df["middle"].iloc[-1])

        bb_pos = _bb_position(latest_close, latest_bb_upper, latest_bb_lower)
        signal = _trend_signal(latest_rsi, latest_macd_hist, bb_pos)

        # 30-day price history for charts
        recent = df.tail(30).copy()
        recent.index = recent.index.strftime("%Y-%m-%d")
        price_history = recent[["Open", "High", "Low", "Close", "Volume"]].reset_index()
        price_history.columns = ["date", "open", "high", "low", "close", "volume"]

        result: dict[str, Any] = {
            "ticker_info": info,
            "latest_price": latest_close,
            "indicators": {
                "rsi_14": round(latest_rsi, 2),
                "macd": round(latest_macd, 4),
                "macd_signal": round(latest_macd_signal, 4),
                "macd_histogram": round(latest_macd_hist, 4),
                "bollinger_upper": round(latest_bb_upper, 2),
                "bollinger_middle": round(latest_bb_middle, 2),
                "bollinger_lower": round(latest_bb_lower, 2),
                "bollinger_position": bb_pos,
            },
            "signal": signal,
            "price_history": price_history.to_dict(orient="records"),
        }

        logger.info("[{}] {} signal={} RSI={} MACD_hist={}",
                     self.name, ticker, signal, latest_rsi, latest_macd_hist)
        return result
