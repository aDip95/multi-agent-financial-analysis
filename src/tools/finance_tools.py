"""Financial tools: yfinance wrapper and technical indicator calculations.

Provides market data retrieval and computation of RSI, MACD, Bollinger Bands,
VaR, Sharpe ratio, and maximum drawdown.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger


# ---------------------------------------------------------------------------
# Market data helpers
# ---------------------------------------------------------------------------

def fetch_ohlcv(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance.

    Args:
        ticker: Stock symbol (e.g. "AAPL").
        period: Look-back window ("1mo", "3mo", "6mo", "1y", "2y", "5y").
        interval: Bar size ("1d", "1wk", "1mo").

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume] and
        DatetimeIndex.

    Raises:
        ValueError: If no data is returned for the given ticker/period.
    """
    logger.info("Fetching OHLCV for {} | period={} interval={}", ticker, period, interval)
    data: pd.DataFrame = yf.download(
        ticker, period=period, interval=interval, progress=False, auto_adjust=True,
    )
    if data.empty:
        raise ValueError(f"No data returned for ticker={ticker}, period={period}")
    # Flatten multi-level columns that yfinance sometimes returns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    logger.info("Received {} rows for {}", len(data), ticker)
    return data


def get_ticker_info(ticker: str) -> dict[str, Any]:
    """Return basic company info dict from yfinance."""
    info = yf.Ticker(ticker).info
    return {
        "symbol": ticker,
        "name": info.get("shortName", "N/A"),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "market_cap": info.get("marketCap"),
        "currency": info.get("currency", "USD"),
    }


# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------

def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Relative Strength Index.

    Args:
        series: Price series (typically Close).
        window: RSI look-back period.

    Returns:
        RSI series (0-100).
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Compute MACD, signal line, and histogram.

    Args:
        series: Price series.
        fast: Fast EMA period.
        slow: Slow EMA period.
        signal: Signal EMA period.

    Returns:
        DataFrame with columns [macd, signal, histogram].
    """
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "signal": signal_line, "histogram": histogram})


def compute_bollinger_bands(
    series: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Compute Bollinger Bands.

    Args:
        series: Price series.
        window: Rolling window for SMA.
        num_std: Number of standard deviations for bands.

    Returns:
        DataFrame with columns [middle, upper, lower].
    """
    middle = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    return pd.DataFrame({
        "middle": middle,
        "upper": middle + num_std * std,
        "lower": middle - num_std * std,
    })


# ---------------------------------------------------------------------------
# Risk metrics
# ---------------------------------------------------------------------------

def compute_returns(prices: pd.Series) -> pd.Series:
    """Compute daily log returns from price series."""
    return np.log(prices / prices.shift(1)).dropna()


def compute_var(
    returns: pd.Series,
    confidence: float = 0.95,
    horizon_days: int = 1,
) -> float:
    """Historical Value-at-Risk.

    Args:
        returns: Daily log returns.
        confidence: Confidence level (e.g. 0.95 → 95 %).
        horizon_days: Holding period in days.

    Returns:
        VaR as a positive loss number.
    """
    sorted_returns = returns.sort_values()
    index = int((1 - confidence) * len(sorted_returns))
    var_1d = abs(sorted_returns.iloc[index])
    return float(var_1d * np.sqrt(horizon_days))


def compute_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
) -> float:
    """Annualised Sharpe Ratio.

    Args:
        returns: Daily log returns.
        risk_free_rate: Annualised risk-free rate.
        trading_days: Trading days per year.

    Returns:
        Sharpe ratio (float).
    """
    excess = returns.mean() - risk_free_rate / trading_days
    if returns.std() == 0:
        return 0.0
    return float(excess / returns.std() * np.sqrt(trading_days))


def compute_max_drawdown(prices: pd.Series) -> dict[str, Any]:
    """Compute maximum drawdown and its period.

    Args:
        prices: Price series.

    Returns:
        Dict with keys max_drawdown (positive pct), peak_date, trough_date.
    """
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax
    trough_idx = drawdown.idxmin()
    peak_idx = prices.loc[:trough_idx].idxmax()
    return {
        "max_drawdown": float(abs(drawdown.min())),
        "peak_date": str(peak_idx.date()) if hasattr(peak_idx, "date") else str(peak_idx),
        "trough_date": str(trough_idx.date()) if hasattr(trough_idx, "date") else str(trough_idx),
    }
