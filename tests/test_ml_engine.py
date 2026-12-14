import unittest
import numpy as np
import pandas as pd
from src.data.data_ingestion import DataIngestionEngine
from src.engine.zone_engine import ZoneEngine
from src.ml.feature_extractor import FeatureExtractor, MLFeatureVector
from src.ml.win_rate_model import WinRateClassifier


class TestMLEngine(unittest.TestCase):
    def setUp(self):
        self.ingestion = DataIngestionEngine()
        self.zone_engine = ZoneEngine(swing_window=4)
        self.extractor = FeatureExtractor()
        self.classifier = WinRateClassifier(threshold=0.65, auto_load_default=False)

    def test_feature_extraction_pipeline(self):
        df = self.ingestion.generate_synthetic_ohlcv(symbol="BTCUSDT", n_bars=100, seed=42)
        zone_result = self.zone_engine.detect_zones(df)
        features = self.extractor.extract_single(df, zone_result)

        self.assertIsInstance(features, MLFeatureVector)
        feat_dict = features.to_dict()

        # Check all expected feature keys are present
        for col in self.extractor.FEATURE_NAMES:
            self.assertIn(col, feat_dict)
            self.assertFalse(np.isnan(feat_dict[col]))
            self.assertFalse(np.isinf(feat_dict[col]))

        # Check bounds
        self.assertTrue(0 <= features.rsi_14 <= 100)
        self.assertGreater(features.atr_14, 0)
        self.assertTrue(0 <= features.candle_body_ratio <= 1.0)
        self.assertTrue(0 <= features.lower_wick_ratio <= 1.0)
        self.assertTrue(0 <= features.upper_wick_ratio <= 1.0)

    def test_model_training_and_metrics(self):
        metrics = self.classifier.train()

        self.assertIn("accuracy", metrics)
        self.assertIn("f1", metrics)
        self.assertIn("auc_roc", metrics)

        # Baseline check: model should achieve better than random guess (AUC > 0.70)
        self.assertGreater(metrics["auc_roc"], 0.70)
        self.assertGreater(metrics["f1"], 0.60)

    def test_inference_latency_and_thresholding(self):
        # Train model first
        self.classifier.train()

        # Create high-probability bullish bounce feature vector
        bullish_features = MLFeatureVector(
            rsi_14=32.0,  # oversold
            atr_14=250.0,
            volume_zscore_20=1.5,  # volume spike
            momentum_5=-0.005,
            candle_body_ratio=0.25,
            lower_wick_ratio=0.65,  # strong rejection pinbar!
            upper_wick_ratio=0.10,
            dist_to_demand_atr=0.05,  # right at demand zone
            dist_to_supply_atr=4.5,
            in_demand_zone=1,
            in_supply_zone=0,
            demand_retests=1,
            supply_retests=0,
        )

        pred = self.classifier.predict_win_rate(bullish_features)

        self.assertTrue(0.0 <= pred.bounce_probability <= 1.0)
        self.assertTrue(0.0 <= pred.breakout_probability <= 1.0)
        self.assertAlmostEqual(pred.bounce_probability + pred.breakout_probability, 1.0, places=2)

        # Verify sub-50ms latency requirement from spec
        self.assertLess(pred.latency_ms, 50.0)

        # Bullish pinbar at demand zone should have high probability
        self.assertGreater(pred.bounce_probability, 0.60)

    def test_walk_forward_dataset_training_on_ohlcv(self):
        df = self.ingestion.generate_synthetic_ohlcv(symbol="2330.TW", n_bars=180, timeframe="1d", seed=7)
        metrics = self.classifier.train_from_ohlcv(df, symbol="2330.TW", timeframe="1d", forward_horizon=8)
        self.assertGreater(metrics["train_samples"], 50)
        self.assertGreater(metrics["test_samples"], 15)
        self.assertTrue(0.0 <= metrics["auc_roc"] <= 1.0)
        self.assertTrue(self.classifier.is_real_trained)

    def test_next_day_exit_training_builder(self):
        from src.ml.dataset_builder import HistoricalDatasetBuilder
        df = self.ingestion.generate_synthetic_ohlcv(symbol="1303.TW", n_bars=120, timeframe="15m", seed=99)
        builder = HistoricalDatasetBuilder(forward_horizon=15, exit_next_day=True)
        X, y, meta = builder.build_from_dataframe(df, symbol="1303.TW", timeframe="15m")
        self.assertEqual(len(X), len(y))
        self.assertGreater(len(X), 20)


if __name__ == "__main__":
    unittest.main()
