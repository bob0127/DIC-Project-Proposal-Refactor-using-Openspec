from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from src.engine.models import (
    SwingPoint,
    SwingType,
    Zone,
    ZoneDetectionResult,
    ZoneStrength,
    ZoneType,
)


class ZoneEngine:
    """
    100% Deterministic Price Action & Supply/Demand (S&D) Zone Engine.
    Implements rolling-window swing pivot detection, base-to-impulse zone identification,
    and Support/Resistance (S/R) Flip state tracking without lookahead bias.
    """

    def __init__(
        self,
        swing_window: int = 5,
        impulse_threshold_mult: float = 1.5,
        max_retests_before_exhaustion: int = 2,
    ):
        """
        :param swing_window: Number of bars on left and right for local extrema detection.
        :param impulse_threshold_mult: Multiplier of average ATR/body size required for an expansion candle.
        :param max_retests_before_exhaustion: Max retest count before marking zone as exhausted.
        """
        self.swing_window = swing_window
        self.impulse_threshold_mult = impulse_threshold_mult
        self.max_retests = max_retests_before_exhaustion

    def detect_swing_points(self, df: pd.DataFrame) -> List[SwingPoint]:
        """
        Identifies local swing highs and swing lows using rolling window.
        Only points with confirmed left and right boundaries are extracted.
        """
        if len(df) < 2 * self.swing_window + 1:
            return []

        w = self.swing_window
        highs = df["high"].values
        lows = df["low"].values
        timestamps = df["timestamp"].astype(str).values
        n = len(df)

        swing_points: List[SwingPoint] = []

        for i in range(w, n - w):
            curr_h = highs[i]
            curr_l = lows[i]

            # Swing High condition
            is_swing_high = True
            for left in range(i - w, i):
                if highs[left] >= curr_h:
                    is_swing_high = False
                    break
            if is_swing_high:
                for right in range(i + 1, i + w + 1):
                    if highs[right] >= curr_h:
                        is_swing_high = False
                        break
            if is_swing_high:
                swing_points.append(
                    SwingPoint(
                        index=i,
                        timestamp=timestamps[i],
                        price=round(float(curr_h), 2),
                        swing_type=SwingType.HIGH,
                    )
                )

            # Swing Low condition
            is_swing_low = True
            for left in range(i - w, i):
                if lows[left] <= curr_l:
                    is_swing_low = False
                    break
            if is_swing_low:
                for right in range(i + 1, i + w + 1):
                    if lows[right] <= curr_l:
                        is_swing_low = False
                        break
            if is_swing_low:
                swing_points.append(
                    SwingPoint(
                        index=i,
                        timestamp=timestamps[i],
                        price=round(float(curr_l), 2),
                        swing_type=SwingType.LOW,
                    )
                )

        return sorted(swing_points, key=lambda p: p.index)

    @staticmethod
    def compute_sma_levels(
        df: pd.DataFrame, periods: Tuple[int, ...] = (20, 60)
    ) -> Dict[str, float]:
        """
        Computes dynamic Simple Moving Average (SMA) support/resistance levels
        (e.g., SMA20 monthly line and SMA60 quarterly line for TWSE daily charts).
        """
        closes = df["close"].values
        levels: Dict[str, float] = {}
        for p in periods:
            if len(closes) >= p:
                levels[f"SMA{p}"] = round(float(np.mean(closes[-p:])), 2)
        return levels

    def detect_zones(
        self,
        df: pd.DataFrame,
        symbol: str = "BTCUSDT",
        timeframe: str = "1h",
    ) -> ZoneDetectionResult:
        """
        Scans OHLCV history to construct Demand and Supply zones,
        updates retest counts, and handles S/R Flip state transitions.
        """
        if len(df) < 15:
            raise ValueError("Insufficient candle bars to detect zones.")

        # Calculate candle body sizes and average range for expansion detection
        body_sizes = np.abs(df["close"].values - df["open"].values)
        avg_body = float(np.mean(body_sizes))
        impulse_cutoff = avg_body * self.impulse_threshold_mult

        opens = df["open"].values
        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        timestamps = df["timestamp"].astype(str).values
        n = len(df)

        raw_zones: List[Zone] = []
        zone_counter = 1

        # Scan for base-to-impulse origin candles
        for i in range(1, n - 1):
            curr_body = abs(closes[i] - opens[i])
            is_bullish_impulse = (closes[i] > opens[i]) and (curr_body >= impulse_cutoff)
            is_bearish_impulse = (closes[i] < opens[i]) and (curr_body >= impulse_cutoff)

            # Demand Zone creation: Bullish expansion originating from candle i-1 (base)
            if is_bullish_impulse:
                base_idx = i - 1
                zone_low = min(lows[base_idx], lows[i])
                zone_high = max(opens[base_idx], closes[base_idx], opens[i])

                if zone_high > zone_low:
                    raw_zones.append(
                        Zone(
                            zone_id=f"DZ-{zone_counter:02d}",
                            zone_type=ZoneType.DEMAND,
                            price_low=round(float(zone_low), 2),
                            price_high=round(float(zone_high), 2),
                            volume_poc=round(float((zone_low + zone_high) / 2.0), 2),
                            retest_count=0,
                            strength=ZoneStrength.FRESH,
                            creation_index=base_idx,
                            creation_time=timestamps[base_idx],
                            is_active=True,
                            flipped=False,
                            original_type=ZoneType.DEMAND,
                        )
                    )
                    zone_counter += 1

            # Supply Zone creation: Bearish expansion originating from candle i-1 (base)
            elif is_bearish_impulse:
                base_idx = i - 1
                zone_high = max(highs[base_idx], highs[i])
                zone_low = min(opens[base_idx], closes[base_idx], opens[i])

                if zone_high > zone_low:
                    raw_zones.append(
                        Zone(
                            zone_id=f"SZ-{zone_counter:02d}",
                            zone_type=ZoneType.SUPPLY,
                            price_low=round(float(zone_low), 2),
                            price_high=round(float(zone_high), 2),
                            volume_poc=round(float((zone_low + zone_high) / 2.0), 2),
                            retest_count=0,
                            strength=ZoneStrength.FRESH,
                            creation_index=base_idx,
                            creation_time=timestamps[base_idx],
                            is_active=True,
                            flipped=False,
                            original_type=ZoneType.SUPPLY,
                        )
                    )
                    zone_counter += 1

        # Simulate subsequent candle interaction: Retests and S/R Flips
        active_demand: List[Zone] = []
        active_supply: List[Zone] = []

        for zone in raw_zones:
            start_bar = zone.creation_index + 2
            retests = 0
            is_active = True
            flipped = False
            curr_type = zone.zone_type

            for k in range(start_bar, n):
                bar_low = lows[k]
                bar_high = highs[k]
                bar_close = closes[k]

                if curr_type == ZoneType.DEMAND:
                    # Check decisive breach downwards (candle close below price_low)
                    if bar_close < zone.price_low:
                        # S/R Flip: Demand breached -> becomes Resistance/Supply!
                        curr_type = ZoneType.SUPPLY
                        flipped = True
                        retests = 0
                        continue

                    # Check touch / retest without breaching
                    if bar_low <= zone.price_high and bar_high >= zone.price_low:
                        retests += 1

                elif curr_type == ZoneType.SUPPLY:
                    # Check decisive breach upwards (candle close above price_high)
                    if bar_close > zone.price_high:
                        # S/R Flip: Supply breached -> becomes Support/Demand!
                        curr_type = ZoneType.DEMAND
                        flipped = True
                        retests = 0
                        continue

                    # Check touch / retest without breaching
                    if bar_high >= zone.price_low and bar_low <= zone.price_high:
                        retests += 1

            zone.retest_count = retests
            zone.flipped = flipped
            zone.zone_type = curr_type

            # Determine strength tier (exhausted zones are deactivated even if previously flipped)
            if retests > self.max_retests:
                zone.strength = ZoneStrength.EXHAUSTED
                zone.is_active = False
            elif flipped:
                zone.strength = ZoneStrength.FLIPPED
            elif retests == 0:
                zone.strength = ZoneStrength.FRESH
            else:
                zone.strength = ZoneStrength.MODERATE

            if zone.is_active:
                if zone.zone_type == ZoneType.DEMAND:
                    active_demand.append(zone)
                else:
                    active_supply.append(zone)

        # Sort zones by proximity to current price
        current_price = float(closes[-1])
        active_demand = sorted(active_demand, key=lambda z: abs(current_price - z.price_high))
        active_supply = sorted(active_supply, key=lambda z: abs(current_price - z.price_low))

        swing_points = self.detect_swing_points(df)
        sma_levels = self.compute_sma_levels(df, periods=(20, 60))

        return ZoneDetectionResult(
            symbol=symbol,
            timeframe=timeframe,
            current_price=round(current_price, 2),
            timestamp=str(timestamps[-1]),
            demand_zones=active_demand,
            supply_zones=active_supply,
            swing_points=swing_points,
            sma_levels=sma_levels,
        )
