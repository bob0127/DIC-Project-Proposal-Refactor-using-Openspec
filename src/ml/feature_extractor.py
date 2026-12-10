from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd
from src.engine.models import ZoneDetectionResult


@dataclass
class MLFeatureVector:
    rsi_14: float
    atr_14: float
    volume_zscore_20: float
    momentum_5: float
    candle_body_ratio: float
    lower_wick_ratio: float
    upper_wick_ratio: float
    dist_to_demand_atr: float  # Normalized distance to nearest demand zone
    dist_to_supply_atr: float  # Normalized distance to nearest supply zone
    in_demand_zone: int  # 1 if price is inside demand zone, else 0
    in_supply_zone: int  # 1 if price is inside supply zone, else 0
    demand_retests: int  # Retests of nearest demand zone
    supply_retests: int  # Retests of nearest supply zone
    atr_pct: float = 0.0  # Scale-invariant ATR as % of close price

    def to_dict(self) -> Dict[str, float]:
        return {
            "rsi_14": self.rsi_14,
            "atr_14": self.atr_14,
            "atr_pct": self.atr_pct,
            "volume_zscore_20": self.volume_zscore_20,
            "momentum_5": self.momentum_5,
            "candle_body_ratio": self.candle_body_ratio,
            "lower_wick_ratio": self.lower_wick_ratio,
            "upper_wick_ratio": self.upper_wick_ratio,
            "dist_to_demand_atr": self.dist_to_demand_atr,
            "dist_to_supply_atr": self.dist_to_supply_atr,
            "in_demand_zone": float(self.in_demand_zone),
            "in_supply_zone": float(self.in_supply_zone),
            "demand_retests": float(self.demand_retests),
            "supply_retests": float(self.supply_retests),
        }

    def to_model_dict(self) -> Dict[str, float]:
        """
        Scale-invariant feature dictionary for multi-stock / multi-asset ML training
        and inference (replaces raw currency atr_14 with atr_pct).
        """
        d = self.to_dict()
        d.pop("atr_14", None)
        return d

    def to_array(self) -> np.ndarray:
        return np.array(list(self.to_dict().values()), dtype=np.float32).reshape(1, -1)


class FeatureExtractor:
    """
    Extracts multi-dimensional features combining traditional technical indicators,
    candle anatomy metrics, and spatial geometric distances to Supply & Demand zones.
    """

    FEATURE_NAMES = [
        "rsi_14",
        "atr_14",
        "atr_pct",
        "volume_zscore_20",
        "momentum_5",
        "candle_body_ratio",
        "lower_wick_ratio",
        "upper_wick_ratio",
        "dist_to_demand_atr",
        "dist_to_supply_atr",
        "in_demand_zone",
        "in_supply_zone",
        "demand_retests",
        "supply_retests",
    ]

    MODEL_FEATURE_NAMES = [name for name in FEATURE_NAMES if name != "atr_14"]

    @staticmethod
    def compute_rsi(prices: np.ndarray, period: int = 14) -> float:
        if len(prices) < period + 1:
            return 50.0
        deltas = np.diff(prices)
        gains = np.maximum(deltas, 0)
        losses = np.abs(np.minimum(deltas, 0))

        avg_gain = np.mean(gains[-period:])
        avg_loss = np.mean(losses[-period:])

        if avg_loss == 0:
            return 100.0 if avg_gain > 0 else 50.0

        rs = avg_gain / avg_loss
        return float(100.0 - (100.0 / (1.0 + rs)))

    @staticmethod
    def compute_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
        if len(closes) < period + 1:
            return float(np.mean(highs - lows)) if len(highs) > 0 else 1.0

        tr_list = []
        for i in range(1, len(closes)):
            h = highs[i]
            l = lows[i]
            prev_c = closes[i - 1]
            tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
            tr_list.append(tr)

        return float(np.mean(tr_list[-period:]))

    @staticmethod
    def compute_volume_zscore(volumes: np.ndarray, period: int = 20) -> float:
        if len(volumes) < period:
            return 0.0
        recent = volumes[-period:]
        mean_vol = np.mean(recent)
        std_vol = np.std(recent)
        if std_vol == 0:
            return 0.0
        return float((volumes[-1] - mean_vol) / std_vol)

    def extract_single(
        self,
        df: pd.DataFrame,
        zone_result: ZoneDetectionResult,
    ) -> MLFeatureVector:
        """
        Extracts feature vector from the latest bar of OHLCV and detected zones.
        """
        if len(df) < 20:
            raise ValueError("At least 20 bars required for feature extraction.")

        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        opens = df["open"].values
        volumes = df["volume"].values

        curr_close = float(closes[-1])
        curr_open = float(opens[-1])
        curr_high = float(highs[-1])
        curr_low = float(lows[-1])

        # 1. Technical indicators
        rsi_val = self.compute_rsi(closes, period=14)
        atr_val = self.compute_atr(highs, lows, closes, period=14)
        atr_pct = (atr_val / max(curr_close, 1e-6)) * 100.0
        vol_z = self.compute_volume_zscore(volumes, period=20)
        mom_5 = float((curr_close - closes[-5]) / closes[-5]) if len(closes) >= 5 else 0.0

        # 2. Candle anatomy
        total_range = max(curr_high - curr_low, 1e-6)
        body_size = abs(curr_close - curr_open)
        body_ratio = float(body_size / total_range)

        upper_wick = curr_high - max(curr_open, curr_close)
        lower_wick = min(curr_open, curr_close) - curr_low
        upper_wick_ratio = float(upper_wick / total_range)
        lower_wick_ratio = float(lower_wick / total_range)

        # 3. Spatial distances to nearest Demand & Supply zones
        atr_safe = max(atr_val, 1e-4)

        dist_demand_atr = 10.0
        in_demand = 0
        demand_retests = 0
        if zone_result.demand_zones:
            nearest_dz = min(
                zone_result.demand_zones,
                key=lambda z: abs(curr_close - z.price_high),
            )
            dist_demand_atr = (curr_close - nearest_dz.price_high) / atr_safe
            if nearest_dz.price_low <= curr_close <= nearest_dz.price_high:
                in_demand = 1
                dist_demand_atr = 0.0
            demand_retests = nearest_dz.retest_count

        dist_supply_atr = 10.0
        in_supply = 0
        supply_retests = 0
        if zone_result.supply_zones:
            nearest_sz = min(
                zone_result.supply_zones,
                key=lambda z: abs(curr_close - z.price_low),
            )
            dist_supply_atr = (nearest_sz.price_low - curr_close) / atr_safe
            if nearest_sz.price_low <= curr_close <= nearest_sz.price_high:
                in_supply = 1
                dist_supply_atr = 0.0
            supply_retests = nearest_sz.retest_count

        return MLFeatureVector(
            rsi_14=round(rsi_val, 2),
            atr_14=round(atr_val, 4),
            atr_pct=round(float(atr_pct), 4),
            volume_zscore_20=round(vol_z, 2),
            momentum_5=round(mom_5, 4),
            candle_body_ratio=round(body_ratio, 3),
            lower_wick_ratio=round(lower_wick_ratio, 3),
            upper_wick_ratio=round(upper_wick_ratio, 3),
            dist_to_demand_atr=round(float(dist_demand_atr), 2),
            dist_to_supply_atr=round(float(dist_supply_atr), 2),
            in_demand_zone=in_demand,
            in_supply_zone=in_supply,
            demand_retests=demand_retests,
            supply_retests=supply_retests,
        )
