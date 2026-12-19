from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from src.engine.zone_engine import ZoneEngine
from src.ml.feature_extractor import FeatureExtractor


class HistoricalDatasetBuilder:
    """
    Walk-forward, zero-lookahead historical dataset builder for training XGBoost
    on real OHLCV candlestick data (e.g., Taiwan stocks, ETFs, or crypto).

    Uses Triple-Barrier Labeling (Lopez de Prado, 2018):
    - Upper barrier (Take-Profit): entry + tp_atr_mult * ATR
    - Lower barrier (Stop-Loss): min(demand_low - 0.5*ATR, entry - sl_atr_mult * ATR)
    - Vertical barrier: forward_horizon bars
    """

    def __init__(
        self,
        zone_engine: Optional[ZoneEngine] = None,
        feature_extractor: Optional[FeatureExtractor] = None,
        lookback_window: int = 120,
        min_history: int = 40,
        forward_horizon: int = 10,
        sl_atr_mult: float = 1.0,
        tp_atr_mult: float = 1.5,
        step: int = 1,
        exit_next_day: bool = False,
        exit_same_day: bool = False,
        round_trip_cost_pct: float = 0.0032,  # 0.15% day-trade tax + ~0.17% brokerage
    ):
        self.zone_engine = zone_engine or ZoneEngine(swing_window=4, impulse_threshold_mult=1.3)
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.lookback_window = lookback_window
        self.min_history = min_history
        self.forward_horizon = forward_horizon
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.step = step
        self.exit_next_day = exit_next_day
        self.exit_same_day = exit_same_day
        self.round_trip_cost_pct = round_trip_cost_pct

    def build_from_dataframe(
        self,
        df: pd.DataFrame,
        symbol: str = "2330.TW",
        timeframe: str = "1d",
    ) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """
        Walks chronologically through a real OHLCV DataFrame, computing features
        strictly from past/current bars [0..t] and labels from future bars [t+1..t+H].
        """
        if len(df) < self.min_history + self.forward_horizon + 5:
            raise ValueError(
                f"Insufficient bars ({len(df)}) for {symbol}; need at least "
                f"{self.min_history + self.forward_horizon + 5}."
            )

        feature_rows: List[Dict[str, float]] = []
        labels: List[int] = []
        meta_rows: List[Dict] = []

        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        timestamps = df["timestamp"].values

        end_idx = len(df) - self.forward_horizon

        for t in range(self.min_history, end_idx, self.step):
            start_idx = max(0, t + 1 - self.lookback_window)
            window_df = df.iloc[start_idx : t + 1]

            # 1. Detect zones and extract features strictly using past/current data
            zone_result = self.zone_engine.detect_zones(
                window_df, symbol=symbol, timeframe=timeframe
            )
            feat_vec = self.feature_extractor.extract_single(window_df, zone_result)

            entry = float(closes[t])
            atr = max(float(feat_vec.atr_14), entry * 0.002)

            # 2. Triple-barrier thresholds
            sl = entry - self.sl_atr_mult * atr
            if zone_result.demand_zones and feat_vec.dist_to_demand_atr <= 1.5:
                dz_floor = zone_result.demand_zones[0].price_low
                if dz_floor < entry:
                    sl = max(dz_floor - 0.5 * atr, entry - 2.0 * atr)
                    sl = min(sl, entry - 0.5 * atr)

            tp = entry + self.tp_atr_mult * atr

            # 3. Walk forward over [t+1 .. t+horizon] (or forced same-day / T+1 exit)
            entry_ts = pd.Timestamp(timestamps[t])
            entry_date = entry_ts.date()
            if self.exit_same_day and (entry_ts.hour > 13 or (entry_ts.hour == 13 and entry_ts.minute >= 0)):
                # Skip entries right at/after 13:00 in day-trade mode (no time before 13:20 close)
                continue

            label: Optional[int] = None
            last_k = min(t + self.forward_horizon, len(df) - 1)
            for k in range(t + 1, last_k + 1):
                bar_low = float(lows[k])
                bar_high = float(highs[k])
                bar_ts = pd.Timestamp(timestamps[k])
                bar_date = bar_ts.date()

                if self.exit_same_day and bar_date > entry_date:
                    # Force-close at previous bar's close (last bar of entry day)
                    eod_close = float(closes[k - 1])
                    label = 1 if eod_close > entry * (1.0 + self.round_trip_cost_pct) else 0
                    break

                hit_sl = bar_low <= sl
                hit_tp = bar_high >= tp

                if hit_sl and not hit_tp:
                    label = 0
                    break
                elif hit_tp and not hit_sl:
                    label = 1
                    break
                elif hit_sl and hit_tp:
                    label = 0
                    break

                if self.exit_same_day and (bar_ts.hour > 13 or (bar_ts.hour == 13 and bar_ts.minute >= 15)):
                    eod_close = float(closes[k])
                    label = 1 if eod_close > entry * (1.0 + self.round_trip_cost_pct) else 0
                    break

                # Mandatory T+1 next-day exit during training if exit_next_day=True
                if self.exit_next_day:
                    if timeframe in ("1d", "1wk") or bar_date > entry_date:
                        next_day_close = float(closes[k])
                        label = 1 if next_day_close > entry * (1.0 + self.round_trip_cost_pct) else 0
                        break

            # Vertical barrier timeout: positive net return vs negative
            if label is None:
                horizon_close = float(closes[last_k])
                if self.exit_same_day:
                    label = 1 if horizon_close > entry * (1.0 + self.round_trip_cost_pct) else 0
                else:
                    label = 1 if horizon_close > entry else 0

            feature_rows.append(feat_vec.to_model_dict())
            labels.append(label)
            meta_rows.append(
                {
                    "symbol": symbol,
                    "timestamp": pd.Timestamp(timestamps[t]),
                    "close": entry,
                    "atr_14": atr,
                    "sl": round(sl, 2),
                    "tp": round(tp, 2),
                    "label": label,
                }
            )

        X = pd.DataFrame(feature_rows)[self.feature_extractor.MODEL_FEATURE_NAMES]
        y = np.array(labels, dtype=int)
        meta = pd.DataFrame(meta_rows)
        return X, y, meta

    def build_from_multiple(
        self,
        symbol_dfs: Dict[str, pd.DataFrame],
        timeframe: str = "1d",
    ) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """
        Builds a combined chronological multi-stock dataset sorted by timestamp
        so train/test splits remain strictly leak-free across the whole universe.
        """
        X_parts: List[pd.DataFrame] = []
        y_parts: List[np.ndarray] = []
        meta_parts: List[pd.DataFrame] = []

        for sym, df in symbol_dfs.items():
            X_s, y_s, meta_s = self.build_from_dataframe(df, symbol=sym, timeframe=timeframe)
            X_parts.append(X_s)
            y_parts.append(y_s)
            meta_parts.append(meta_s)

        X_all = pd.concat(X_parts, ignore_index=True)
        y_all = np.concatenate(y_parts)
        meta_all = pd.concat(meta_parts, ignore_index=True)

        # Sort chronologically across all stocks for true out-of-time splitting
        sort_idx = np.argsort(meta_all["timestamp"].values)
        X_all = X_all.iloc[sort_idx].reset_index(drop=True)
        y_all = y_all[sort_idx]
        meta_all = meta_all.iloc[sort_idx].reset_index(drop=True)

        return X_all, y_all, meta_all
