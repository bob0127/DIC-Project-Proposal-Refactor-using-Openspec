from dataclasses import dataclass
import os
import time
from typing import Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
import xgboost as xgb
from src.ml.dataset_builder import HistoricalDatasetBuilder
from src.ml.feature_extractor import FeatureExtractor, MLFeatureVector


@dataclass
class WinRatePrediction:
    bounce_probability: float
    breakout_probability: float
    meets_threshold: bool  # True if bounce_probability >= threshold (default 0.65)
    threshold: float
    latency_ms: float
    features: Dict[str, float]


class WinRateClassifier:
    """
    XGBoost classifier that infers conditional win-rate probabilities for zone retests
    and breakouts based on spatial-momentum feature vectors.
    Supports training on real historical K-line universes via Triple-Barrier Labeling.
    """

    DEFAULT_MODEL_PATH = "models/tw_stock_xgb.json"

    def __init__(
        self,
        threshold: float = 0.65,
        model_path: Optional[str] = None,
        auto_load_default: bool = True,
    ):
        self.threshold = threshold
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_extractor = FeatureExtractor()
        self.is_real_trained: bool = False

        target_path = model_path or (
            self.DEFAULT_MODEL_PATH if auto_load_default and os.path.exists(self.DEFAULT_MODEL_PATH) else None
        )
        if target_path and os.path.exists(target_path):
            self.load(target_path)

    def _init_default_model(self) -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.75,
            min_child_weight=25,
            reg_lambda=20.0,
            eval_metric="logloss",
            random_state=42,
        )

    def generate_training_data(
        self, n_samples: int = 1200, seed: int = 42
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Fallback synthetic feature generator used when no real historical data is supplied.
        """
        rng = np.random.default_rng(seed)

        rsi = rng.uniform(20.0, 80.0, n_samples)
        atr_pct = rng.uniform(0.5, 4.0, n_samples)
        vol_z = rng.normal(0.0, 1.2, n_samples)
        mom = rng.normal(0.0, 0.02, n_samples)
        body_ratio = rng.uniform(0.1, 0.9, n_samples)
        lower_wick = rng.uniform(0.05, 0.7, n_samples)
        upper_wick = rng.uniform(0.05, 0.7, n_samples)

        dist_demand = rng.exponential(1.5, n_samples)
        dist_supply = rng.exponential(1.5, n_samples)
        in_demand = (dist_demand < 0.2).astype(int)
        in_supply = (dist_supply < 0.2).astype(int)
        demand_retests = rng.integers(0, 4, n_samples)
        supply_retests = rng.integers(0, 4, n_samples)

        data = {
            "rsi_14": rsi,
            "atr_pct": atr_pct,
            "volume_zscore_20": vol_z,
            "momentum_5": mom,
            "candle_body_ratio": body_ratio,
            "lower_wick_ratio": lower_wick,
            "upper_wick_ratio": upper_wick,
            "dist_to_demand_atr": dist_demand,
            "dist_to_supply_atr": dist_supply,
            "in_demand_zone": in_demand,
            "in_supply_zone": in_supply,
            "demand_retests": demand_retests,
            "supply_retests": supply_retests,
        }
        X = pd.DataFrame(data)[self.feature_extractor.MODEL_FEATURE_NAMES]

        score = (
            (dist_demand < 0.5).astype(float) * 2.5
            + (lower_wick > 0.35).astype(float) * 2.0
            + (rsi < 40).astype(float) * 1.5
            + (vol_z > 0.5).astype(float) * 1.0
            - (demand_retests >= 3).astype(float) * 2.0
            + rng.normal(0, 1.0, n_samples)
        )
        prob = 1.0 / (1.0 + np.exp(-score))
        y = (prob >= 0.5).astype(int)

        return X, y

    def train(
        self,
        X: Optional[pd.DataFrame] = None,
        y: Optional[np.ndarray] = None,
        chronological_split: bool = False,
        test_size: float = 0.25,
    ) -> Dict[str, float]:
        """
        Trains and validates the XGBoost win-rate classifier.
        """
        if X is None or y is None:
            X, y = self.generate_training_data()
            self.is_real_trained = False
        else:
            # Ensure expected column order
            X = X[self.feature_extractor.MODEL_FEATURE_NAMES]

        if chronological_split:
            split_idx = int(len(X) * (1.0 - test_size))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )

        self.model = self._init_default_model()
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else 0.5

        return {
            "accuracy": round(acc, 4),
            "f1": round(f1, 4),
            "auc_roc": round(auc, 4),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "positive_rate": round(float(np.mean(y)), 4),
        }

    def train_from_ohlcv(
        self,
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        symbol: str = "2330.TW",
        timeframe: str = "1d",
        forward_horizon: int = 10,
        save_path: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Builds a zero-lookahead Triple-Barrier labeled dataset from real historical
        OHLCV DataFrames and trains XGBoost using a chronological out-of-time split.
        """
        builder = HistoricalDatasetBuilder(forward_horizon=forward_horizon)
        if isinstance(data, dict):
            X, y, _ = builder.build_from_multiple(data, timeframe=timeframe)
        else:
            X, y, _ = builder.build_from_dataframe(data, symbol=symbol, timeframe=timeframe)

        self.is_real_trained = True
        metrics = self.train(X, y, chronological_split=True, test_size=0.25)

        if save_path:
            self.save(save_path)

        return metrics

    def predict_win_rate(
        self,
        features: MLFeatureVector,
    ) -> WinRatePrediction:
        """
        Infers bounce vs breakout win probability in sub-50ms latency.
        """
        if self.model is None:
            self.train()

        start_time = time.perf_counter()

        model_feats = features.to_model_dict()
        feat_df = pd.DataFrame([model_feats])[self.feature_extractor.MODEL_FEATURE_NAMES]
        probs = self.model.predict_proba(feat_df)[0]
        breakout_prob = float(probs[0])
        bounce_prob = float(probs[1])

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return WinRatePrediction(
            bounce_probability=round(bounce_prob, 4),
            breakout_probability=round(breakout_prob, 4),
            meets_threshold=bool(bounce_prob >= self.threshold),
            threshold=self.threshold,
            latency_ms=round(latency_ms, 2),
            features=features.to_dict(),
        )

    def predict_short_win_rate(
        self,
        features: MLFeatureVector,
    ) -> WinRatePrediction:
        """
        Infers conditional short-side rejection probability at a Supply Zone
        by symmetrically mapping supply/upper-wick/overbought features into
        the calibrated XGBoost classifier.
        """
        mirrored = MLFeatureVector(
            rsi_14=round(100.0 - features.rsi_14, 2),
            atr_14=features.atr_14,
            atr_pct=features.atr_pct,
            volume_zscore_20=features.volume_zscore_20,
            momentum_5=round(-features.momentum_5, 4),
            candle_body_ratio=features.candle_body_ratio,
            lower_wick_ratio=features.upper_wick_ratio,
            upper_wick_ratio=features.lower_wick_ratio,
            dist_to_demand_atr=features.dist_to_supply_atr,
            dist_to_supply_atr=features.dist_to_demand_atr,
            in_demand_zone=features.in_supply_zone,
            in_supply_zone=features.in_demand_zone,
            demand_retests=features.supply_retests,
            supply_retests=features.demand_retests,
        )
        return self.predict_win_rate(mirrored)

    def save(self, filepath: str) -> None:
        if self.model is None:
            raise ValueError("No trained model to save.")
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        self.model.save_model(filepath)

    def load(self, filepath: str) -> None:
        self.model = self._init_default_model()
        self.model.load_model(filepath)
        self.is_real_trained = True
