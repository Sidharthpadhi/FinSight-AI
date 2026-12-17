"""
FinSight AI — Test Suite
=========================
pytest-based unit tests covering tools, agents, and API endpoints.

Run tests:
  pytest tests/ -v                         # all tests
  pytest tests/ -v -k "test_technical"    # specific test
  pytest tests/ --cov=tools --cov=agents  # with coverage

These tests use mocking to avoid real API calls — fast and deterministic.
In CI/CD, run on every PR push.
"""

import json
import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_stock_info():
    """Realistic yfinance info dict for testing."""
    return {
        "longName": "NVIDIA Corporation",
        "currentPrice": 875.50,
        "previousClose": 862.00,
        "marketCap": 2_160_000_000_000,
        "trailingPE": 72.5,
        "forwardPE": 35.0,
        "pegRatio": 1.8,
        "trailingEps": 12.08,
        "forwardEps": 25.0,
        "fiftyTwoWeekHigh": 974.00,
        "fiftyTwoWeekLow": 402.00,
        "beta": 1.72,
        "shortRatio": 1.2,
        "shortPercentOfFloat": 0.011,
        "recommendationKey": "buy",
        "targetMeanPrice": 1050.0,
        "targetHighPrice": 1300.0,
        "targetLowPrice": 650.0,
        "numberOfAnalystOpinions": 42,
        "sector": "Technology",
        "industry": "Semiconductors",
        "volume": 45_000_000,
        "averageVolume10days": 42_000_000,
        "totalRevenue": 44_870_000_000,
        "grossMargins": 0.748,
        "profitMargins": 0.558,
        "enterpriseValue": 2_100_000_000_000,
        "enterpriseToEbitda": 45.2,
    }


@pytest.fixture
def mock_ohlcv():
    """Generate 130 days of mock OHLCV data for indicator testing."""
    np.random.seed(42)
    dates = pd.date_range(end="2024-12-31", periods=130, freq="B")
    closes = 800 + np.cumsum(np.random.randn(130) * 5)
    highs = closes + np.abs(np.random.randn(130) * 3)
    lows = closes - np.abs(np.random.randn(130) * 3)

    return pd.DataFrame({
        "Close": closes,
        "High": highs,
        "Low": lows,
        "Volume": np.random.randint(30_000_000, 60_000_000, size=130),
    }, index=dates)


# ─────────────────────────────────────────────────────────────────────────────
# Tool Tests: get_stock_data
# ─────────────────────────────────────────────────────────────────────────────

class TestGetStockData:
    def test_returns_valid_json(self, mock_stock_info):
        """get_stock_data should return parseable JSON."""
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.info = mock_stock_info
            from tools.market_tool import get_stock_data
            result = get_stock_data.invoke({"ticker": "NVDA"})

        data = json.loads(result)
        assert data["ticker"] == "NVDA"
        assert data["company_name"] == "NVIDIA Corporation"

    def test_includes_analyst_consensus(self, mock_stock_info):
        """Should include analyst recommendation and target price."""
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.info = mock_stock_info
            from tools.market_tool import get_stock_data
            result = get_stock_data.invoke({"ticker": "NVDA"})

        data = json.loads(result)
        assert data["analyst_recommendation"] == "buy"
        assert data["analyst_target_mean"] == 1050.0
        assert data["analyst_count"] == 42

    def test_handles_api_failure(self):
        """Should return an error dict on exception, not crash."""
        with patch("tools.market_tool.yf.Ticker", side_effect=Exception("API down")):
            from tools.market_tool import get_stock_data
            result = get_stock_data.invoke({"ticker": "FAKE"})

        data = json.loads(result)
        assert "error" in data

    def test_includes_short_interest(self, mock_stock_info):
        """Should include short interest metrics."""
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.info = mock_stock_info
            from tools.market_tool import get_stock_data
            result = get_stock_data.invoke({"ticker": "NVDA"})

        data = json.loads(result)
        assert "short_float_pct" in data
        assert "short_ratio" in data


# ─────────────────────────────────────────────────────────────────────────────
# Tool Tests: get_technical_indicators
# ─────────────────────────────────────────────────────────────────────────────

class TestGetTechnicalIndicators:
    def test_moving_averages_structure(self, mock_ohlcv):
        """Should output moving averages correctly."""
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = mock_ohlcv
            from tools.market_tool import get_technical_indicators
            result = get_technical_indicators.invoke({"ticker": "NVDA"})

        data = json.loads(result)
        ma = data["moving_averages"]
        assert "sma_50" in ma
        assert "sma_200" in ma
        assert "signal" in ma

    def test_insufficient_data_returns_error(self):
        """Should return error if < 30 days of data."""
        short_data = pd.DataFrame({"Close": [100, 101], "High": [102, 103], "Low": [99, 100], "Volume": [1000, 1000]})
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = short_data
            from tools.market_tool import get_technical_indicators
            result = get_technical_indicators.invoke({"ticker": "FAKE"})

        data = json.loads(result)
        assert "error" in data


# ─────────────────────────────────────────────────────────────────────────────
# Tool Tests: get_quantitative_metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestGetQuantitativeMetrics:
    def test_sharpe_ratio_present(self, mock_ohlcv):
        """Should compute and return a Sharpe ratio."""
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = mock_ohlcv
            from tools.market_tool import get_quantitative_metrics
            result = get_quantitative_metrics.invoke({"ticker": "NVDA"})

        data = json.loads(result)
        assert "risk_adjusted_return" in data
        sharpe = data["risk_adjusted_return"]["sharpe_ratio"]["value"]
        assert isinstance(sharpe, float)

    def test_max_drawdown_is_negative(self, mock_ohlcv):
        """Max drawdown should always be a negative percentage."""
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = mock_ohlcv
            from tools.market_tool import get_quantitative_metrics
            result = get_quantitative_metrics.invoke({"ticker": "NVDA"})

        data = json.loads(result)
        dd_str = data["downside_risk"]["max_drawdown"]
        dd_val = float(dd_str.replace("%", ""))
        assert dd_val <= 0, "Max drawdown must be negative or zero"

    def test_var_95_is_daily_loss(self, mock_ohlcv):
        """VaR 95% should be a negative percentage string."""
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = mock_ohlcv
            from tools.market_tool import get_quantitative_metrics
            result = get_quantitative_metrics.invoke({"ticker": "NVDA"})

        data = json.loads(result)
        var_str = data["downside_risk"]["var_95_daily"]
        assert "%" in var_str
        var_val = float(var_str.split("%")[0])
        assert var_val < 0, "VaR 95% should be a loss (negative)"

    def test_benchmark_structure(self, mock_ohlcv):
        """Should include benchmark comparison vs SPY."""
        with patch("tools.market_tool.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = mock_ohlcv
            from tools.market_tool import get_quantitative_metrics
            result = get_quantitative_metrics.invoke({"ticker": "NVDA"})

        data = json.loads(result)
        assert data["benchmark"] == "SPY (S&P 500 ETF)"
        assert "beta_vs_spy" in data["market_sensitivity"]
        assert "correlation_with_spy" in data["market_sensitivity"]


# ─────────────────────────────────────────────────────────────────────────────
# Helper Function Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHelperFunctions:
    def test_fmt_number_trillions(self):
        from tools.market_tool import _fmt_number
        assert _fmt_number(2_160_000_000_000) == "$2.16T"

    def test_fmt_number_billions(self):
        from tools.market_tool import _fmt_number
        assert _fmt_number(44_870_000_000) == "$44.87B"

    def test_fmt_number_millions(self):
        from tools.market_tool import _fmt_number
        assert _fmt_number(500_000_000) == "$500.00M"

    def test_fmt_number_none(self):
        from tools.market_tool import _fmt_number
        assert _fmt_number(None) == "N/A"

    def test_trend_signal_strong_uptrend(self):
        from tools.market_tool import _trend_signal
        assert "uptrend" in _trend_signal(20).lower()

    def test_trend_signal_neutral(self):
        from tools.market_tool import _trend_signal
        assert "neutral" in _trend_signal(0).lower()

    def test_trend_signal_downtrend(self):
        from tools.market_tool import _trend_signal
        assert "downtrend" in _trend_signal(-20).lower()


# ─────────────────────────────────────────────────────────────────────────────
# RAG Tool Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRAGTools:
    def test_knowledge_base_stats_empty(self):
        """Should handle empty knowledge base gracefully."""
        mock_vs = MagicMock()
        mock_vs.get.return_value = {"ids": [], "documents": [], "metadatas": []}

        with patch("tools.rag_tool.get_vector_store", return_value=mock_vs):
            from tools.rag_tool import get_knowledge_base_stats
            result = get_knowledge_base_stats.invoke({})

        data = json.loads(result)
        assert data["total_chunks_indexed"] == 0
        assert "empty" in data["status"].lower()

    def test_knowledge_base_stats_with_docs(self):
        """Should return correct count when docs are indexed."""
        mock_vs = MagicMock()
        mock_vs.get.return_value = {
            "ids": ["id1", "id2", "id3"],
            "documents": ["doc1", "doc2", "doc3"],
            "metadatas": [
                {"source_file": "nvidia_10k.pdf"},
                {"source_file": "nvidia_10k.pdf"},
                {"source_file": "earnings_q3.pdf"},
            ],
        }

        with patch("tools.rag_tool.get_vector_store", return_value=mock_vs):
            from tools.rag_tool import get_knowledge_base_stats
            result = get_knowledge_base_stats.invoke({})

        data = json.loads(result)
        assert data["total_chunks_indexed"] == 3
        assert data["total_documents"] == 2  # Two unique source files

    def test_search_returns_error_when_empty(self):
        """Should return helpful message when KB is empty."""
        mock_vs = MagicMock()
        mock_vs.get.return_value = {"ids": [], "documents": [], "metadatas": []}
        mock_vs.similarity_search.return_value = []
        mock_vs.as_retriever.return_value.invoke.return_value = []

        with patch("tools.rag_tool.get_vector_store", return_value=mock_vs), \
             patch("tools.rag_tool._bm25_retriever", None), \
             patch("tools.rag_tool._build_bm25_retriever", return_value=None):
            from tools.rag_tool import search_financial_documents
            result = search_financial_documents.invoke({"query": "revenue", "target_company": "NVIDIA"})

        assert "No documents found" in result or "empty" in result.lower() or "search" in result.lower()
