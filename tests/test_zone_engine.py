import unittest
import pandas as pd
from src.data.data_ingestion import DataIngestionEngine
from src.engine.models import SwingType, ZoneStrength, ZoneType
from src.engine.zone_engine import ZoneEngine


class TestZoneEngine(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestionEngine()
        self.zone_engine = ZoneEngine(swing_window=3, impulse_threshold_mult=1.2)

    def test_swing_points_detection(self):
        # Create a V-shape and inverted-V shape to test pivots
        prices = [10, 12, 15, 20, 14, 11, 8, 5, 9, 13, 18, 12, 10]
        records = []
        for i, p in enumerate(prices):
            records.append(
                {
                    "timestamp": f"2026-01-01 {i:02d}:00:00",
                    "open": p - 1,
                    "high": p + 1,
                    "low": p - 2,
                    "close": p,
                    "volume": 1000.0,
                }
            )
        df = pd.DataFrame(records)
        swings = self.zone_engine.detect_swing_points(df)

        self.assertGreater(len(swings), 0)
        types = [s.swing_type for s in swings]
        self.assertIn(SwingType.HIGH, types)
        self.assertIn(SwingType.LOW, types)

    def test_zone_detection_on_synthetic_data(self):
        df = self.ingestion.generate_synthetic_ohlcv(symbol="BTCUSDT", n_bars=150, seed=42)
        result = self.zone_engine.detect_zones(df, symbol="BTCUSDT", timeframe="1h")

        self.assertEqual(result.symbol, "BTCUSDT")
        self.assertEqual(result.timeframe, "1h")
        self.assertGreater(result.current_price, 0)

        # Verify demand zones: price_low < price_high
        for dz in result.demand_zones:
            self.assertLess(dz.price_low, dz.price_high)
            self.assertEqual(dz.zone_type, ZoneType.DEMAND)

        # Verify supply zones: price_low < price_high
        for sz in result.supply_zones:
            self.assertLess(sz.price_low, sz.price_high)
            self.assertEqual(sz.zone_type, ZoneType.SUPPLY)

    def test_sr_flip_transition(self):
        # Simulate a demand zone being created then decisively broken downwards
        # Bar 0: base
        # Bar 1: huge bullish impulse (creates Demand Zone ~100-110)
        # Bar 2-4: pull back to 105 (retest)
        # Bar 5: massive crash closing at 80 (decisive breach downwards)
        bars = [
            {"open": 100, "high": 102, "low": 98, "close": 101, "volume": 100},  # Base
            {
                "open": 101,
                "high": 130,
                "low": 101,
                "close": 128,
                "volume": 500,
            },  # Huge bullish expansion
            {"open": 128, "high": 130, "low": 115, "close": 118, "volume": 150},
            {"open": 118, "high": 120, "low": 102, "close": 106, "volume": 120},  # Touch
            {"open": 106, "high": 110, "low": 95, "close": 80, "volume": 600},  # S/R Flip breach!
            {"open": 80, "high": 85, "low": 75, "close": 82, "volume": 100},
        ]
        records = []
        for i, b in enumerate(bars):
            records.append(
                {
                    "timestamp": f"2026-01-01 {i:02d}:00:00",
                    "open": float(b["open"]),
                    "high": float(b["high"]),
                    "low": float(b["low"]),
                    "close": float(b["close"]),
                    "volume": float(b["volume"]),
                }
            )
        # Add 10 more bars to satisfy min bars requirement
        for i in range(len(bars), len(bars) + 10):
            records.append(
                {
                    "timestamp": f"2026-01-01 {i:02d}:00:00",
                    "open": 82.0,
                    "high": 84.0,
                    "low": 80.0,
                    "close": 82.0,
                    "volume": 100.0,
                }
            )

        df = pd.DataFrame(records)
        result = self.zone_engine.detect_zones(df)

        # Check if flipped zone exists in supply zones
        flipped_zones = [
            z
            for z in result.supply_zones
            if z.flipped and z.original_type == ZoneType.DEMAND
        ]
        self.assertGreater(
            len(flipped_zones), 0, "Expected breached demand zone to flip to supply!"
        )
        self.assertEqual(flipped_zones[0].strength, ZoneStrength.FLIPPED)

    def test_sma_levels(self):
        # Construct an uptrend over 65 bars so SMA20 > SMA60
        records = []
        for i in range(65):
            wave = (i % 10 - 5) * 1.5
            base = 100.0 + i * 0.8 + wave
            records.append(
                {
                    "timestamp": f"2026-01-{(i // 24) + 1:02d} {i % 24:02d}:00:00",
                    "open": base - 0.5,
                    "high": base + 2.0,
                    "low": base - 2.0,
                    "close": base + 0.5,
                    "volume": 1000.0,
                }
            )
        df = pd.DataFrame(records)
        result = self.zone_engine.detect_zones(df, symbol="2330.TW", timeframe="1d")

        # SMA20 and SMA60 computed
        self.assertIn("SMA20", result.sma_levels)
        self.assertIn("SMA60", result.sma_levels)
        self.assertGreater(result.sma_levels["SMA20"], result.sma_levels["SMA60"])


if __name__ == "__main__":
    unittest.main()
