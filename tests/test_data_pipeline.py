import unittest
import numpy as np
import pandas as pd
from src.data.data_ingestion import DataIngestionEngine
from src.data.volume_profile import VolumeProfileEngine


class TestDataPipeline(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestionEngine()
        self.vp_engine = VolumeProfileEngine(default_bins=30)

    def test_synthetic_data_generation(self):
        df = self.ingestion.generate_synthetic_ohlcv(symbol="BTCUSDT", n_bars=100)
        self.assertEqual(len(df), 100)
        for col in ["timestamp", "open", "high", "low", "close", "volume"]:
            self.assertIn(col, df.columns)

        # Integrity checks
        self.assertTrue((df["high"] >= df["low"]).all())
        self.assertTrue((df["high"] >= df["open"]).all())
        self.assertTrue((df["high"] >= df["close"]).all())
        self.assertTrue((df["low"] <= df["open"]).all())
        self.assertTrue((df["low"] <= df["close"]).all())
        self.assertTrue((df["volume"] >= 0).all())
        self.assertFalse(df.isnull().any().any())

    def test_validation_drops_corrupt_rows(self):
        corrupt_data = pd.DataFrame(
            {
                "timestamp": [
                    "2026-01-01 00:00:00",
                    "2026-01-01 01:00:00",
                    "2026-01-01 02:00:00",
                ],
                "open": [100.0, 105.0, 110.0],
                "high": [90.0, 110.0, 115.0],  # row 0 has high < open (invalid)
                "low": [95.0, 100.0, 105.0],
                "close": [98.0, 108.0, 112.0],
                "volume": [1000.0, -50.0, 2000.0],  # row 1 has negative volume (invalid)
            }
        )
        cleaned = self.ingestion.validate_and_clean(corrupt_data)
        # Only row 2 should remain valid
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["open"], 110.0)

    def test_volume_profile_computation(self):
        df = self.ingestion.generate_synthetic_ohlcv(symbol="BTCUSDT", n_bars=150, seed=123)
        summary = self.vp_engine.compute_volume_profile(df, n_bins=40)

        # Basic properties
        self.assertGreater(summary.total_volume, 0)
        self.assertGreater(summary.poc_volume, 0)
        self.assertGreaterEqual(summary.value_area_high, summary.value_area_low)

        min_price = df["low"].min()
        max_price = df["high"].max()
        self.assertTrue(min_price <= summary.point_of_control <= max_price)
        self.assertTrue(min_price <= summary.value_area_low <= summary.value_area_high <= max_price)

        # Nodes should have low <= price <= high
        for node in summary.high_volume_nodes:
            self.assertEqual(node["node_type"], "HVN")
            self.assertTrue(node["bin_low"] <= node["price"] <= node["bin_high"])

        for node in summary.low_volume_nodes:
            self.assertEqual(node["node_type"], "LVN")
            self.assertTrue(node["bin_low"] <= node["price"] <= node["bin_high"])

    def test_taiwan_stock_symbol_normalization(self):
        self.assertEqual(self.ingestion.normalize_symbol("2330"), "2330.TW")
        self.assertEqual(self.ingestion.normalize_symbol("0050"), "0050.TW")
        self.assertEqual(self.ingestion.normalize_symbol("6488.two"), "6488.TWO")
        self.assertTrue(self.ingestion.is_taiwan_stock("2330"))
        self.assertTrue(self.ingestion.is_taiwan_stock("2330.TW"))
        self.assertFalse(self.ingestion.is_taiwan_stock("BTCUSDT"))
        self.assertTrue(self.ingestion.is_crypto_pair("BTCUSDT"))


if __name__ == "__main__":
    unittest.main()
