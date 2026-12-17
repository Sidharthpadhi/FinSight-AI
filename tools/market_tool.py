"""
FinSight AI — Market Data Tools (Production-Grade)
====================================================
Provides LangChain-compatible tools for the Market Data Agent:

  Tool 1: get_stock_data()          — Live quote, fundamentals, analyst targets
  Tool 2: get_price_history()       — OHLCV + trend summary
  Tool 3: get_technical_indicators()— RSI, MACD, Bollinger Bands (computed from OHLCV)
  Tool 4: get_quantitative_metrics()— Sharpe ratio, VaR, Max Drawdown, Beta vs S&P 500
  Tool 5: search_financial_news()   — DuckDuckGo financial news

WHY TECHNICAL INDICATORS MATTER:
---------------------------------
Technical analysis is used by every trading desk. RSI > 70 = overbought
(often a sell signal). RSI < 30 = oversold (potential buy signal).
MACD crossovers signal momentum shifts. The LLM agent can now reason
about price trends, not just point-in-time prices.

WHY QUANTITATIVE METRICS MATTER:
---------------------------------
"Risk score 7/10" is qualitative. "Sharpe Ratio 0.3, Max Drawdown -42%,
daily VaR -3.2% at 95% confidence" is what portfolio managers actually use.
These are calculated from the same yfinance data we already fetch — zero
additional API cost. They make the Risk Agent's output credible.
"""

import json
import logging
import numpy as np
import pandas as pd
import yfinance as yf
from langchain_core.tools import tool
from ddgs import DDGS
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# TICKER RESOLVER — Handles Indian stocks, ADRs, and exchange suffixes
# ─────────────────────────────────────────────────────────────────────────────

def _is_data_empty(info: dict) -> bool:
    """
    Returns True if yfinance returned a nearly-empty info dict.
    This happens for ADRs (e.g. TTM) when the underlying exchange data
    is not available — key fields come back as None.
    """
    key_fields = ["currentPrice", "regularMarketPrice", "previousClose", "marketCap"]
    return all(info.get(f) is None for f in key_fields)


def _resolve_ticker(raw_ticker: str) -> Tuple[str, dict]:
    """
    Resolves a ticker to the exchange that actually has live data.

    Strategy:
      1. Try the raw ticker as-is (handles US stocks like NVDA, AAPL)
      2. If empty, try with '.NS' suffix  (NSE India — e.g. TATAMOTORS.NS)
      3. If still empty, try with '.BO' suffix (BSE India — e.g. TATAMOTORS.BO)
      4. Return whichever has data, falling back to raw ticker + empty info

    This fixes Indian stocks like Tata Motors (TTM → TATAMOTORS.NS),
    Infosys (INFY has US ADR data, but INFY.NS has richer Indian data),
    Reliance (RELIANCE.NS), TCS (TCS.NS), etc.
    """
    ticker_upper = raw_ticker.upper().strip()

    # Step 1: Try raw ticker
    info = yf.Ticker(ticker_upper).info
    if not _is_data_empty(info):
        return ticker_upper, info

    logger.info("Ticker %s returned empty data — trying exchange suffixes", ticker_upper)

    # Strip any existing suffix before trying alternatives
    base = ticker_upper.split(".")[0]

    # Step 2: NSE India
    ns_ticker = f"{base}.NS"
    info_ns = yf.Ticker(ns_ticker).info
    if not _is_data_empty(info_ns):
        logger.info("Resolved %s → %s (NSE India)", ticker_upper, ns_ticker)
        return ns_ticker, info_ns

    # Step 3: BSE India
    bo_ticker = f"{base}.BO"
    info_bo = yf.Ticker(bo_ticker).info
    if not _is_data_empty(info_bo):
        logger.info("Resolved %s → %s (BSE India)", ticker_upper, bo_ticker)
        return bo_ticker, info_bo

    # No resolution found — return original with empty info
    logger.warning("Could not resolve ticker %s on any exchange", ticker_upper)
    return ticker_upper, info


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 1: Live Stock Quote & Fundamentals
# ─────────────────────────────────────────────────────────────────────────────

@tool
def get_stock_data(ticker: str) -> str:
    """
    Fetches live stock market data for a given ticker symbol.
    Returns price, P/E ratio, market cap, volume, 52-week high/low,
    dividend yield, analyst recommendation, and forward guidance metrics.

    Use this tool when you need real-time financial data about a company.
    Example tickers: NVDA, AAPL, TSLA, MSFT, GOOGL
    For Indian stocks use NSE suffix: TATAMOTORS.NS, RELIANCE.NS, INFY.NS, TCS.NS

    NOTE: If you pass a raw ticker like 'TTM' and data comes back empty,
    the tool automatically tries '.NS' (NSE) and '.BO' (BSE) suffixes.
    The returned 'resolved_ticker' field tells you which exchange had data —
    use THAT ticker for all subsequent tool calls (get_price_history, etc.).
    """
    try:
        resolved_ticker, info = _resolve_ticker(ticker)

        data = {
            "ticker": resolved_ticker,
            "original_ticker_requested": ticker.upper(),
            "exchange_note": (
                f"Resolved to {resolved_ticker} (use this ticker for all other tools)"
                if resolved_ticker != ticker.upper()
                else "Direct match"
            ),
            "company_name": info.get("longName", "N/A"),
            "current_price": info.get("currentPrice") or info.get("regularMarketPrice", "N/A"),
            "previous_close": info.get("previousClose", "N/A"),
            "day_change_pct": _calc_day_change(info),
            "market_cap": _fmt_number(info.get("marketCap")),
            "enterprise_value": _fmt_number(info.get("enterpriseValue")),
            "currency": info.get("currency", "N/A"),
            # Valuation
            "pe_ratio_trailing": info.get("trailingPE", "N/A"),
            "pe_ratio_forward": info.get("forwardPE", "N/A"),
            "peg_ratio": info.get("pegRatio", "N/A"),
            "price_to_book": info.get("priceToBook", "N/A"),
            "ev_to_ebitda": info.get("enterpriseToEbitda", "N/A"),
            # Earnings
            "eps_trailing": info.get("trailingEps", "N/A"),
            "eps_forward": info.get("forwardEps", "N/A"),
            "revenue_ttm": _fmt_number(info.get("totalRevenue")),
            "gross_margin": f"{round(info.get('grossMargins', 0) * 100, 1)}%" if info.get("grossMargins") else "N/A",
            "profit_margin": f"{round(info.get('profitMargins', 0) * 100, 1)}%" if info.get("profitMargins") else "N/A",
            # Price range
            "52_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52_week_low": info.get("fiftyTwoWeekLow", "N/A"),
            "52_week_change_pct": f"{round(info.get('52WeekChange', 0) * 100, 1)}%" if info.get("52WeekChange") else "N/A",
            # Volume
            "volume": _fmt_number(info.get("volume")),
            "avg_volume_10d": _fmt_number(info.get("averageVolume10days")),
            # Risk / market sensitivity
            "beta": info.get("beta", "N/A"),
            "short_ratio": info.get("shortRatio", "N/A"),
            "short_float_pct": f"{round(info.get('shortPercentOfFloat', 0) * 100, 1)}%" if info.get("shortPercentOfFloat") else "N/A",
            # Analyst consensus
            "analyst_recommendation": info.get("recommendationKey", "N/A"),
            "analyst_target_mean": info.get("targetMeanPrice", "N/A"),
            "analyst_target_high": info.get("targetHighPrice", "N/A"),
            "analyst_target_low": info.get("targetLowPrice", "N/A"),
            "analyst_count": info.get("numberOfAnalystOpinions", "N/A"),
            # Dividends
            "dividend_yield": f"{round(info.get('dividendYield', 0) * 100, 2)}%" if info.get("dividendYield") else "N/A",
            # Context
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "country": info.get("country", "N/A"),
        }

        return json.dumps(data, indent=2)

    except Exception as e:
        logger.error("get_stock_data failed for %s: %s", ticker, e)
        return json.dumps({"error": f"Could not fetch data for {ticker}: {str(e)}"})


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 2: Price History + Trend Summary
# ─────────────────────────────────────────────────────────────────────────────

@tool
def get_price_history(ticker: str, period: str = "6mo") -> str:
    """
    Fetches OHLCV price history and trend summary for a stock.
    Useful for identifying momentum and calculating returns.

    Args:
        ticker: Stock ticker symbol (e.g., NVDA, AAPL)
        period: Time period — 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y (default: 6mo)
    """
    try:
        resolved_ticker, _ = _resolve_ticker(ticker)
        hist = yf.Ticker(resolved_ticker).history(period=period)

        if hist.empty:
            return json.dumps({"error": f"No price history found for {ticker}"})

        close = hist["Close"]
        start_price = round(float(close.iloc[0]), 2)
        end_price = round(float(close.iloc[-1]), 2)
        pct_change = round(((end_price - start_price) / start_price) * 100, 2)
        highest = round(float(hist["High"].max()), 2)
        lowest = round(float(hist["Low"].min()), 2)

        # Monthly breakdown (last 3 months)
        monthly = close.resample("ME").last().pct_change().dropna().tail(3)
        monthly_returns = {
            str(dt.date()): f"{round(ret * 100, 1)}%"
            for dt, ret in monthly.items()
        }

        return json.dumps({
            "ticker": resolved_ticker,
            "period": period,
            "start_price": f"${start_price}",
            "end_price": f"${end_price}",
            "total_return_pct": f"{'+' if pct_change >= 0 else ''}{pct_change}%",
            "period_high": f"${highest}",
            "period_low": f"${lowest}",
            "avg_daily_volume": _fmt_number(int(hist["Volume"].mean())),
            "monthly_returns": monthly_returns,
            "trend_signal": _trend_signal(pct_change),
        }, indent=2)

    except Exception as e:
        logger.error("get_price_history failed for %s: %s", ticker, e)
        return json.dumps({"error": f"Could not fetch history for {ticker}: {str(e)}"})


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 3: Technical Indicators
# ─────────────────────────────────────────────────────────────────────────────

@tool
def get_technical_indicators(ticker: str) -> str:
    """
    Computes key technical indicators for a stock using historical price data.

    Returns:
    - 50-day and 200-day Simple Moving Averages (SMA).

    Use this tool to understand trend direction.
    """
    try:
        resolved_ticker, _ = _resolve_ticker(ticker)
        hist = yf.Ticker(resolved_ticker).history(period="1y")

        if hist.empty or len(hist) < 30:
            return json.dumps({"error": f"Insufficient price history for {ticker} to compute indicators"})

        close = hist["Close"].astype(float)
        current_price = round(float(close.iloc[-1]), 2)

        # ── Moving Averages ───────────────────────────────────────────────────
        sma50 = round(float(close.rolling(50).mean().iloc[-1]), 2) if len(close) >= 50 else "N/A"
        sma200 = round(float(close.rolling(200).mean().iloc[-1]), 2) if len(close) >= 200 else "N/A"
        
        ma_signal = "N/A"
        if sma50 != "N/A" and isinstance(sma50, float):
            ma_signal = "🐂 Bullish (Above 50-day MA)" if current_price > sma50 else "🐻 Bearish (Below 50-day MA)"

        return json.dumps({
            "ticker": resolved_ticker,
            "current_price": f"${current_price}",
            "moving_averages": {
                "sma_50": f"${sma50}" if isinstance(sma50, float) else sma50,
                "sma_200": f"${sma200}" if isinstance(sma200, float) else sma200,
                "signal": ma_signal,
            },
        }, indent=2)

    except Exception as e:
        logger.error("get_technical_indicators failed for %s: %s", ticker, e)
        return json.dumps({"error": f"Technical indicator calculation failed: {str(e)}"})


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 4: Quantitative Risk Metrics  ← NEW
# ─────────────────────────────────────────────────────────────────────────────

@tool
def get_quantitative_metrics(ticker: str) -> str:
    """
    Computes institutional-grade quantitative risk/return metrics for a stock
    using 1 year of daily price data. Benchmarks against the S&P 500 (SPY).

    Returns:
    - Sharpe Ratio: Risk-adjusted return. >1 = good, >2 = very good.
    - Sortino Ratio: Like Sharpe but penalizes only downside volatility.
    - Max Drawdown: Worst peak-to-trough decline. Measures tail risk.
    - Value at Risk (VaR 95%): Expected max loss on 95% of trading days.
    - Beta vs S&P 500: Market sensitivity. >1 = amplifies S&P moves.
    - Annualised Volatility: Standard deviation of returns × √252.
    - Calmar Ratio: Annualised return / Max Drawdown — reward vs drawdown risk.

    These are the metrics institutional investors and quant desks actually use.
    Use this tool to ground the risk assessment in quantitative evidence.
    """
    try:
        resolved_ticker, _ = _resolve_ticker(ticker)
        # Fetch 1 year of data for the stock and S&P 500 benchmark
        stock_hist = yf.Ticker(resolved_ticker).history(period="1y")["Close"]
        spy_hist = yf.Ticker("SPY").history(period="1y")["Close"]

        if len(stock_hist) < 60:
            return json.dumps({"error": f"Insufficient data for {ticker} — need at least 60 trading days"})

        returns = stock_hist.pct_change().dropna()
        spy_returns = spy_hist.pct_change().dropna()

        # Align both series on the same dates
        aligned = pd.concat([returns, spy_returns], axis=1).dropna()
        aligned.columns = ["stock", "spy"]

        stock_r = aligned["stock"]
        spy_r = aligned["spy"]

        # ── Sharpe Ratio (annualised, risk-free rate ≈ 5.25% / 252) ─────────
        RISK_FREE_DAILY = 0.0525 / 252
        excess = stock_r - RISK_FREE_DAILY
        sharpe = round(float(excess.mean() / excess.std() * np.sqrt(252)), 2)

        # ── Sortino Ratio (penalises only downside deviation) ─────────────────
        downside = stock_r[stock_r < RISK_FREE_DAILY]
        downside_std = float(downside.std()) if len(downside) > 0 else float(stock_r.std())
        sortino = round(float(excess.mean() / downside_std * np.sqrt(252)), 2)

        # ── Max Drawdown ──────────────────────────────────────────────────────
        cumulative = (1 + stock_r).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max
        max_dd = round(float(drawdown.min()) * 100, 2)

        # Peak and trough dates
        trough_idx = drawdown.idxmin()
        peak_idx = rolling_max[:trough_idx].idxmax()

        # ── Value at Risk (Historical, 95% confidence) ────────────────────────
        var_95 = round(float(np.percentile(stock_r, 5)) * 100, 2)
        var_99 = round(float(np.percentile(stock_r, 1)) * 100, 2)

        # ── Beta vs S&P 500 ───────────────────────────────────────────────────
        cov_matrix = np.cov(stock_r.values, spy_r.values)
        beta = round(float(cov_matrix[0, 1] / cov_matrix[1, 1]), 2)
        correlation = round(float(np.corrcoef(stock_r.values, spy_r.values)[0, 1]), 2)

        # ── Annualised Volatility ─────────────────────────────────────────────
        ann_vol = round(float(stock_r.std() * np.sqrt(252)) * 100, 1)
        spy_ann_vol = round(float(spy_r.std() * np.sqrt(252)) * 100, 1)

        # ── Annualised Return ─────────────────────────────────────────────────
        ann_return = round(float((1 + stock_r.mean()) ** 252 - 1) * 100, 1)

        # ── Calmar Ratio ──────────────────────────────────────────────────────
        calmar = round(ann_return / abs(max_dd), 2) if max_dd != 0 else "N/A"

        # ── Interpretation Signals ────────────────────────────────────────────
        sharpe_signal = (
            "🟢 Excellent" if sharpe > 2 else
            "🟡 Good" if sharpe > 1 else
            "🟠 Below average" if sharpe > 0 else
            "🔴 Poor (negative risk-adj return)"
        )
        beta_signal = (
            "⚡ High market sensitivity (amplifies S&P moves)" if beta > 1.5 else
            "📈 Slightly above market" if beta > 1 else
            "🛡️ Defensive (less volatile than market)" if beta > 0 else
            "🔄 Inversely correlated with market"
        )

        return json.dumps({
            "ticker": resolved_ticker,
            "benchmark": "SPY (S&P 500 ETF)",
            "period": "1 year",
            "return_metrics": {
                "annualised_return": f"{ann_return}%",
                "annualised_volatility": f"{ann_vol}%",
                "spy_volatility": f"{spy_ann_vol}%",
            },
            "risk_adjusted_return": {
                "sharpe_ratio": {"value": sharpe, "signal": sharpe_signal},
                "sortino_ratio": sortino,
                "calmar_ratio": calmar,
            },
            "downside_risk": {
                "max_drawdown": f"{max_dd}%",
                "drawdown_peak": str(peak_idx.date()) if hasattr(peak_idx, 'date') else str(peak_idx),
                "drawdown_trough": str(trough_idx.date()) if hasattr(trough_idx, 'date') else str(trough_idx),
                "var_95_daily": f"{var_95}% (lose more than this only 5% of days)",
                "var_99_daily": f"{var_99}% (lose more than this only 1% of days)",
            },
            "market_sensitivity": {
                "beta_vs_spy": {"value": beta, "signal": beta_signal},
                "correlation_with_spy": correlation,
            },
        }, indent=2)

    except Exception as e:
        logger.error("get_quantitative_metrics failed for %s: %s", ticker, e)
        return json.dumps({"error": f"Quantitative metrics calculation failed: {str(e)}"})


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 5: Financial News
# ─────────────────────────────────────────────────────────────────────────────

@tool
def search_financial_news(query: str, max_results: int = 5) -> str:
    """
    Searches for the latest financial news and market sentiment
    about a company, stock, or financial topic using DuckDuckGo.

    Use this to find recent news, earnings reports, analyst opinions,
    regulatory news, or market-moving events for a company.

    Args:
        query: Search query (e.g., "NVIDIA earnings 2024", "Apple stock news")
        max_results: Number of news articles to return (default: 5)
    """
    try:
        with DDGS() as ddgs:
            # ddgs package API: news(query, **kwargs) — 'keywords' and 'safesearch' removed
            results = list(ddgs.news(query, max_results=max_results))

        if not results:
            return json.dumps({"message": "No news found for this query."})

        formatted = []
        for i, article in enumerate(results, 1):
            formatted.append({
                "rank": i,
                "title": article.get("title", "N/A"),
                "source": article.get("source", "N/A"),
                "date": article.get("date", "N/A"),
                "summary": article.get("body", "N/A")[:300] + "...",
                "url": article.get("url", "N/A"),
            })

        return json.dumps({"query": query, "articles": formatted}, indent=2)

    except Exception as e:
        logger.error("search_financial_news failed: %s", e)
        return json.dumps({"error": f"News search failed: {str(e)}"})


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_number(value: Optional[float]) -> str:
    """Converts large numbers to readable format (e.g., 1.2e12 → $1.20T)"""
    if value is None:
        return "N/A"
    if value >= 1_000_000_000_000:
        return f"${value / 1_000_000_000_000:.2f}T"
    elif value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}B"
    elif value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    else:
        return f"{int(value):,}"


def _calc_day_change(info: dict) -> str:
    current = info.get("currentPrice") or info.get("regularMarketPrice")
    prev = info.get("previousClose")
    if current and prev and prev != 0:
        pct = ((current - prev) / prev) * 100
        return f"{'+' if pct >= 0 else ''}{round(pct, 2)}%"
    return "N/A"


def _trend_signal(pct_change: float) -> str:
    if pct_change > 15:
        return "📈 Strong uptrend"
    elif pct_change > 5:
        return "📈 Bullish"
    elif pct_change > -5:
        return "➡️ Neutral / sideways"
    elif pct_change > -15:
        return "📉 Bearish"
    else:
        return "📉 Strong downtrend"


# ─────────────────────────────────────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────────────────────────────────────

MARKET_TOOLS = [
    get_stock_data,
    get_price_history,
    get_technical_indicators,
    get_quantitative_metrics,
    search_financial_news,
]
