"""Risk Manager Agent — computes portfolio risk metrics.

Calculates Value-at-Risk, Sharpe ratio, maximum drawdown, volatility,
and flags anomalies based on configurable thresholds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.tools.finance_tools import (
    compute_max_drawdown,
    compute_returns,
    compute_sharpe_ratio,
    compute_var,
    fetch_ohlcv,
)


_DEFAULT_THRESHOLDS = {
    "var_95_warning": 0.03,       # 3 % daily VaR
    "sharpe_warning": 0.5,        # below this → poor risk-adjusted return
    "drawdown_warning": 0.20,     # 20 % max drawdown
    "volatility_warning": 0.40,   # annualised vol
}


class RiskManagerAgent:
    """Evaluates risk profile for a given ticker."""

    name: str = "RiskManager"

    def __init__(self, thresholds: dict[str, float] | None = None) -> None:
        self.thresholds = thresholds or _DEFAULT_THRESHOLDS

    def run(self, ticker: str, period: str = "1y") -> dict[str, Any]:
        """Execute risk analysis.

        Args:
            ticker: Stock symbol.
            period: Look-back period.

        Returns:
            Dict with risk metrics, flags, and return statistics.
        """
        logger.info("[{}] Risk analysis for {} (period={})", self.name, ticker, period)

        df = fetch_ohlcv(ticker, period=period)
        close: pd.Series = df["Close"]
        returns = compute_returns(close)

        # Core metrics
        var_95 = compute_var(returns, confidence=0.95)
        var_99 = compute_var(returns, confidence=0.99)
        sharpe = compute_sharpe_ratio(returns)
        dd = compute_max_drawdown(close)
        annualised_vol = float(returns.std() * np.sqrt(252))
        annualised_return = float(returns.mean() * 252)

        # Anomaly flags
        flags: list[str] = []
        if var_95 > self.thresholds["var_95_warning"]:
            flags.append(f"HIGH_VAR: 95% VaR={var_95:.2%} exceeds {self.thresholds['var_95_warning']:.0%} threshold")
        if sharpe < self.thresholds["sharpe_warning"]:
            flags.append(f"LOW_SHARPE: {sharpe:.2f} below {self.thresholds['sharpe_warning']}")
        if dd["max_drawdown"] > self.thresholds["drawdown_warning"]:
            flags.append(f"HIGH_DRAWDOWN: {dd['max_drawdown']:.2%} exceeds {self.thresholds['drawdown_warning']:.0%}")
        if annualised_vol > self.thresholds["volatility_warning"]:
            flags.append(f"HIGH_VOLATILITY: {annualised_vol:.2%} annualised")

        # Risk level
        if len(flags) >= 3:
            risk_level = "HIGH"
        elif len(flags) >= 1:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        result: dict[str, Any] = {
            "ticker": ticker,
            "period": period,
            "risk_metrics": {
                "var_95_1d": round(var_95, 4),
                "var_99_1d": round(var_99, 4),
                "sharpe_ratio": round(sharpe, 2),
                "max_drawdown": round(dd["max_drawdown"], 4),
                "drawdown_peak": dd["peak_date"],
                "drawdown_trough": dd["trough_date"],
                "annualised_volatility": round(annualised_vol, 4),
                "annualised_return": round(annualised_return, 4),
            },
            "return_stats": {
                "mean_daily": round(float(returns.mean()), 6),
                "std_daily": round(float(returns.std()), 6),
                "skewness": round(float(returns.skew()), 4),
                "kurtosis": round(float(returns.kurtosis()), 4),
                "best_day": round(float(returns.max()), 4),
                "worst_day": round(float(returns.min()), 4),
            },
            "risk_level": risk_level,
            "flags": flags,
        }

        logger.info("[{}] {} risk_level={} flags={}", self.name, ticker, risk_level, len(flags))
        return result
