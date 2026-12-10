import os
import unittest
from src.data.data_ingestion import DataIngestionEngine
from src.evaluation.backtester import BacktestBenchmark, BacktestMetrics


class TestBacktestBenchmark(unittest.TestCase):
    def setUp(self):
        self.benchmark = BacktestBenchmark(initial_capital=1000000.0)
        self.ingestion = DataIngestionEngine(cache_dir="data/cache")

    def test_comparative_benchmark_execution(self):
        # Prefer real cached 2330.TW K-lines if available; otherwise synthetic
        cached = self.ingestion.load_from_cache("2330.TW", "1d")
        if cached is not None and len(cached) >= 200:
            df = cached.tail(350).reset_index(drop=True)
            symbol, tf = "2330.TW", "1d"
        else:
            df = self.ingestion.generate_synthetic_ohlcv(symbol="BTCUSDT", n_bars=300, seed=42)
            symbol, tf = "BTCUSDT", "1h"

        results = self.benchmark.run_comparative_benchmark(
            df, symbol=symbol, timeframe=tf, min_win_rate=0.58
        )

        self.assertIn("ma_crossover", results)
        self.assertIn("pure_ml", results)
        self.assertIn("hybrid_tpa", results)

        m_ma = results["ma_crossover"]
        m_ml = results["pure_ml"]
        m_tpa = results["hybrid_tpa"]

        # Check types & equity curves
        for m in [m_ma, m_ml, m_tpa]:
            self.assertIsInstance(m, BacktestMetrics)
            self.assertGreater(len(m.equity_curve), 1)
            self.assertGreaterEqual(m.max_drawdown_pct, 0.0)
            self.assertLess(m.max_drawdown_pct, 100.0)

        # Hybrid TPA-Agent enforces RR >= 2.0 whenever trades occur
        if m_tpa.total_trades > 0:
            self.assertGreaterEqual(m_tpa.avg_risk_reward, 2.0)


if __name__ == "__main__":
    unittest.main()
