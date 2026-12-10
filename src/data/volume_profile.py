from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class VolumeNode:
    price: float
    volume: float
    bin_low: float
    bin_high: float
    node_type: str  # "HVN" or "LVN"


@dataclass
class VolumeProfileSummary:
    point_of_control: float  # POC price
    poc_volume: float
    value_area_high: float  # VAH
    value_area_low: float  # VAL
    total_volume: float
    high_volume_nodes: List[Dict]
    low_volume_nodes: List[Dict]
    bin_size: float


class VolumeProfileEngine:
    """
    Computes horizontal Volume Profile from OHLCV candlestick data,
    identifying Point of Control (POC), Value Area (VAH/VAL),
    High Volume Nodes (HVN), and Low Volume Nodes (LVN).
    """

    def __init__(self, default_bins: int = 50, value_area_pct: float = 0.70):
        self.default_bins = default_bins
        self.value_area_pct = value_area_pct

    def compute_volume_profile(
        self,
        df: pd.DataFrame,
        n_bins: Optional[int] = None,
        lookback_bars: Optional[int] = None,
    ) -> VolumeProfileSummary:
        """
        Computes the volume profile across the given OHLCV dataframe.
        """
        if df is None or df.empty:
            raise ValueError("Input OHLCV DataFrame is empty.")

        if lookback_bars is not None and lookback_bars > 0:
            df = df.tail(lookback_bars).copy()

        n_bins = n_bins or self.default_bins
        price_min = float(df["low"].min())
        price_max = float(df["high"].max())

        if np.isclose(price_min, price_max):
            raise ValueError("Price range is zero; cannot compute volume profile.")

        # Create uniform price bins
        bin_edges = np.linspace(price_min, price_max, n_bins + 1)
        bin_size = float(bin_edges[1] - bin_edges[0])
        bin_volumes = np.zeros(n_bins, dtype=np.float64)

        # Distribute bar volumes across price bins covered by [low, high]
        lows_arr = df["low"].values
        highs_arr = df["high"].values
        vols_arr = df["volume"].values
        for low, high, vol in zip(lows_arr, highs_arr, vols_arr):
            low = float(low)
            high = float(high)
            vol = float(vol)

            if np.isclose(high, low):
                idx = min(int((low - price_min) / bin_size), n_bins - 1)
                bin_volumes[idx] += vol
                continue

            # Find overlapping bins
            start_idx = max(0, int((low - price_min) / bin_size))
            end_idx = min(n_bins - 1, int((high - price_min) / bin_size))
            covered_bins = end_idx - start_idx + 1

            if covered_bins > 0:
                allocated_vol = vol / covered_bins
                bin_volumes[start_idx : end_idx + 1] += allocated_vol

        total_volume = float(np.sum(bin_volumes))
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        # 1. Point of Control (POC)
        poc_idx = int(np.argmax(bin_volumes))
        poc_price = float(bin_centers[poc_idx])
        poc_volume = float(bin_volumes[poc_idx])

        # 2. Value Area Calculation (70% around POC)
        target_volume = total_volume * self.value_area_pct
        accumulated_vol = poc_volume
        up_idx = poc_idx
        down_idx = poc_idx

        while accumulated_vol < target_volume and (up_idx < n_bins - 1 or down_idx > 0):
            vol_above = bin_volumes[up_idx + 1] if up_idx < n_bins - 1 else -1.0
            vol_below = bin_volumes[down_idx - 1] if down_idx > 0 else -1.0

            if vol_above >= vol_below and up_idx < n_bins - 1:
                up_idx += 1
                accumulated_vol += vol_above
            elif down_idx > 0:
                down_idx -= 1
                accumulated_vol += vol_below
            elif up_idx < n_bins - 1:
                up_idx += 1
                accumulated_vol += vol_above
            else:
                break

        val = float(bin_edges[down_idx])
        vah = float(bin_edges[up_idx + 1])

        # 3. Detect HVN (High Volume Nodes) and LVN (Low Volume Nodes)
        hvn_list: List[Dict] = []
        lvn_list: List[Dict] = []

        # Local extrema using window of size 3 (left, current, right)
        for i in range(1, n_bins - 1):
            curr_v = bin_volumes[i]
            prev_v = bin_volumes[i - 1]
            next_v = bin_volumes[i + 1]

            if curr_v > prev_v and curr_v > next_v:
                # HVN: local peak above mean volume
                if curr_v >= np.mean(bin_volumes):
                    hvn_list.append(
                        asdict(
                            VolumeNode(
                                price=round(float(bin_centers[i]), 2),
                                volume=round(float(curr_v), 2),
                                bin_low=round(float(bin_edges[i]), 2),
                                bin_high=round(float(bin_edges[i + 1]), 2),
                                node_type="HVN",
                            )
                        )
                    )
            elif curr_v < prev_v and curr_v < next_v:
                # LVN: local valley below mean volume
                if curr_v <= np.mean(bin_volumes):
                    lvn_list.append(
                        asdict(
                            VolumeNode(
                                price=round(float(bin_centers[i]), 2),
                                volume=round(float(curr_v), 2),
                                bin_low=round(float(bin_edges[i]), 2),
                                bin_high=round(float(bin_edges[i + 1]), 2),
                                node_type="LVN",
                            )
                        )
                    )

        return VolumeProfileSummary(
            point_of_control=round(poc_price, 2),
            poc_volume=round(poc_volume, 2),
            value_area_high=round(vah, 2),
            value_area_low=round(val, 2),
            total_volume=round(total_volume, 2),
            high_volume_nodes=hvn_list,
            low_volume_nodes=lvn_list,
            bin_size=round(bin_size, 2),
        )
