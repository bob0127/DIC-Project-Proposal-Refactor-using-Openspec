import unittest
from src.pipeline import HybridTPAAgentPipeline
from src.report.report_interface import StructuredDecisionReport


class TestPipelineIntegration(unittest.TestCase):
    def setUp(self):
        self.pipeline = HybridTPAAgentPipeline(
            swing_window=4,
            impulse_threshold_mult=1.3,
            min_win_rate=0.65,
            min_rr_ratio=2.0,
            account_balance=10000.0,
        )

    def test_full_pipeline_end_to_end(self):
        # Run end-to-end pipeline
        report = self.pipeline.run(symbol="BTCUSDT", timeframe="1h", limit=200)

        # 1. Check Output Schema
        self.assertIsInstance(report, StructuredDecisionReport)
        self.assertIn(report.status, ["APPROVED", "WAIT/NO_TRADE"])
        self.assertIn(report.action, ["LONG", "SHORT", "NO_TRADE"])
        self.assertEqual(report.symbol, "BTCUSDT")
        self.assertEqual(report.timeframe, "1h")
        self.assertGreater(report.entry_price, 0.0)

        # 2. Risk checks
        self.assertLessEqual(report.risk_control.max_capital_risk_pct, 2.0)
        self.assertGreaterEqual(report.risk_control.risk_capital_usd, 0.0)

        # 3. Markdown report formatting
        self.assertIn("# Hybrid TPA-Agent Decision Brief", report.markdown_report)
        self.assertIn("Trade Execution Parameters", report.markdown_report)
        self.assertIn("Evidence Chain & Price Action Reasoning", report.markdown_report)

        # 4. If approved, verify all strict constraints
        if report.status == "APPROVED":
            self.assertIn(report.action, ["LONG", "SHORT"])
            self.assertGreaterEqual(report.risk_reward_ratio, 2.0)
            self.assertGreaterEqual(report.ml_win_probability, 0.65)
            if report.action == "LONG":
                self.assertGreater(report.take_profit, report.entry_price)
                self.assertLess(report.stop_loss, report.entry_price)
            else:
                self.assertLess(report.take_profit, report.entry_price)
                self.assertGreater(report.stop_loss, report.entry_price)
            self.assertGreater(len(report.reasoning_evidence), 0)
        else:
            self.assertEqual(report.action, "NO_TRADE")
            self.assertIsNotNone(report.rejection_reason)

    def test_taiwan_stock_pipeline_end_to_end(self):
        report = self.pipeline.run(symbol="2330.TW", timeframe="1d", limit=200)
        self.assertIsInstance(report, StructuredDecisionReport)
        self.assertEqual(report.symbol, "2330.TW")
        self.assertEqual(report.timeframe, "1d")
        self.assertIn(report.status, ["APPROVED", "WAIT/NO_TRADE"])


if __name__ == "__main__":
    unittest.main()
