import logging
import os
import re
from typing import Optional
import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)


class DataIngestionEngine:
    """
    Data Ingestion Engine for acquiring, validating, and preprocessing
    historical and real-time OHLCV candlestick data across Taiwan stocks
    (TWSE/TPEX via Yahoo Finance), US equities, and cryptocurrencies.
    """

    REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

    def __init__(self, request_timeout: int = 10, cache_dir: str = "data/cache"):
        self.request_timeout = request_timeout
        self.cache_dir = cache_dir

    @staticmethod
    def normalize_symbol(symbol: str) -> str:
        """
        Normalizes ticker symbols. Purely numeric/alphanumeric Taiwan stock codes
        (e.g., '2330', '0050', '00878', '00631L') are formatted as '<symbol>.TW'
        unless already suffixed with '.TW' or '.TWO'.
        """
        s = symbol.strip().upper()
        if re.fullmatch(r"\d{4,6}[A-Z]?", s):
            return f"{s}.TW"
        return s

    @classmethod
    def is_taiwan_stock(cls, symbol: str) -> bool:
        norm = cls.normalize_symbol(symbol)
        return norm.endswith(".TW") or norm.endswith(".TWO")

    @classmethod
    def is_crypto_pair(cls, symbol: str) -> bool:
        s = symbol.strip().upper()
        return s.endswith(("USDT", "BUSD", "USDC"))

    def _get_cache_path(self, symbol: str, interval: str) -> str:
        safe_sym = re.sub(r"[^A-Za-z0-9._-]", "_", symbol.upper())
        safe_tf = re.sub(r"[^A-Za-z0-9._-]", "_", interval)
        return os.path.join(self.cache_dir, f"{safe_sym}_{safe_tf}.csv")

    def save_to_cache(self, df: pd.DataFrame, symbol: str, interval: str) -> str:
        os.makedirs(self.cache_dir, exist_ok=True)
        path = self._get_cache_path(symbol, interval)
        df.to_csv(path, index=False)
        return path

    def load_from_cache(self, symbol: str, interval: str) -> Optional[pd.DataFrame]:
        path = self._get_cache_path(symbol, interval)
        if os.path.exists(path):
            return self.load_csv(path)
        return None

    def validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validates OHLCV schema, ensures correct data types, drops corrupt rows,
        and verifies price sanity (e.g. high >= low).
        """
        if df is None or df.empty:
            raise ValueError("Provided OHLCV DataFrame is empty or None.")

        # Lowercase column names
        df = df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]

        missing_cols = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required OHLCV columns: {missing_cols}")

        # Ensure correct numeric types
        numeric_cols = ["open", "high", "low", "close", "volume"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Handle timestamps
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            if pd.api.types.is_numeric_dtype(df["timestamp"]):
                unit = "ms" if df["timestamp"].iloc[0] > 1e11 else "s"
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit=unit)
            else:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        # Drop timezone info for consistent downstream comparisons
        if getattr(df["timestamp"].dt, "tz", None) is not None:
            df["timestamp"] = df["timestamp"].dt.tz_localize(None)

        # Drop invalid rows
        initial_count = len(df)
        df = df.dropna(subset=self.REQUIRED_COLUMNS)

        # Sanity checks with tiny float tolerance for dividend-adjusted prices
        eps = 1e-6
        valid_mask = (
            (df["high"] + eps >= df["low"])
            & (df["high"] + eps >= df["open"])
            & (df["high"] + eps >= df["close"])
            & (df["low"] - eps <= df["open"])
            & (df["low"] - eps <= df["close"])
            & (df["volume"] >= 0)
        )
        df = df[valid_mask]

        dropped = initial_count - len(df)
        if dropped > 0:
            logger.warning(f"Dropped {dropped} invalid or corrupt OHLCV rows.")

        if df.empty:
            raise ValueError("All OHLCV rows failed data integrity validation.")

        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        return df

    def fetch_yfinance_klines(
        self,
        symbol: str = "2330.TW",
        interval: str = "1d",
        period: Optional[str] = None,
        limit: Optional[int] = None,
        save_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Fetches real historical candlestick data via Yahoo Finance (yfinance).
        Ideal for Taiwan stocks (e.g., '2330.TW', '0050.TW', '6488.TWO'),
        US stocks, and crypto ('BTC-USD').
        """
        try:
            import yfinance as yf
        except ImportError as e:
            raise ImportError("yfinance is required to fetch stock data. Run: pip install yfinance") from e

        norm_symbol = self.normalize_symbol(symbol)
        tf_map = {
            "1m": ("1m", "5d"),
            "5m": ("5m", "1mo"),
            "15m": ("15m", "1mo"),
            "30m": ("30m", "1mo"),
            "1h": ("1h", "60d"),
            "60m": ("60m", "60d"),
            "1d": ("1d", "3y"),
            "1wk": ("1wk", "5y"),
            "1w": ("1wk", "5y"),
        }
        yf_interval, default_period = tf_map.get(interval.lower(), (interval, "2y"))
        use_period = period or default_period

        try:
            raw = yf.download(
                tickers=norm_symbol,
                period=use_period,
                interval=yf_interval,
                auto_adjust=True,
                progress=False,
            )
            # If user entered bare numeric Taiwan stock code (e.g. '6488') and .TW is empty, try OTC (.TWO)
            if (raw is None or raw.empty) and norm_symbol.endswith(".TW") and not symbol.strip().upper().endswith(".TW"):
                otc_symbol = norm_symbol[:-3] + ".TWO"
                logger.info(f"{norm_symbol} returned empty; trying TPEx OTC symbol {otc_symbol}...")
                raw = yf.download(
                    tickers=otc_symbol,
                    period=use_period,
                    interval=yf_interval,
                    auto_adjust=True,
                    progress=False,
                )
                if raw is not None and not raw.empty:
                    norm_symbol = otc_symbol

            if raw is None or raw.empty:
                raise ValueError(f"Empty data returned by Yahoo Finance for {norm_symbol}")

            # Flatten MultiIndex columns returned by recent yfinance versions
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [col[0] for col in raw.columns]

            raw = raw.reset_index()
            # Index column is named 'Date' (daily) or 'Datetime' (intraday)
            ts_col = "Datetime" if "Datetime" in raw.columns else "Date"
            if ts_col not in raw.columns:
                ts_col = raw.columns[0]

            df = pd.DataFrame(
                {
                    "timestamp": raw[ts_col],
                    "open": raw["Open"],
                    "high": raw["High"],
                    "low": raw["Low"],
                    "close": raw["Close"],
                    "volume": raw["Volume"],
                }
            )
            cleaned = self.validate_and_clean(df)
            if limit is not None and limit > 0 and len(cleaned) > limit:
                cleaned = cleaned.tail(limit).reset_index(drop=True)

            if save_cache:
                self.save_to_cache(cleaned, norm_symbol, interval)

            return cleaned
        except Exception as e:
            logger.error(f"Yahoo Finance fetch failed for {norm_symbol} {interval}: {e}")
            raise ConnectionError(f"Failed to fetch market data from Yahoo Finance: {e}") from e

    def fetch_binance_klines(
        self,
        symbol: str = "BTCUSDT",
        interval: str = "1h",
        limit: int = 500,
        save_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Fetches public candlestick data from Binance API endpoints.
        """
        url = "https://api.binance.com/api/v3/klines"
        params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}

        try:
            resp = requests.get(url, params=params, timeout=self.request_timeout)
            resp.raise_for_status()
            data = resp.json()

            parsed = []
            for row in data:
                parsed.append(
                    {
                        "timestamp": int(row[0]),
                        "open": float(row[1]),
                        "high": float(row[2]),
                        "low": float(row[3]),
                        "close": float(row[4]),
                        "volume": float(row[5]),
                    }
                )
            df = pd.DataFrame(parsed)
            cleaned = self.validate_and_clean(df)
            if save_cache:
                self.save_to_cache(cleaned, symbol.upper(), interval)
            return cleaned
        except Exception as e:
            logger.error(f"Binance API fetch failed for {symbol} {interval}: {e}")
            raise ConnectionError(f"Failed to fetch market data from Binance: {e}") from e

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """
        Loads OHLCV data from a CSV file.
        """
        df = pd.read_csv(filepath)
        return self.validate_and_clean(df)

    def generate_synthetic_ohlcv(
        self,
        symbol: str = "BTCUSDT",
        n_bars: int = 300,
        base_price: Optional[float] = None,
        timeframe: str = "1h",
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Generates realistic synthetic OHLCV data with market regimes, swing pivots,
        and volume profiles for deterministic offline testing and backtesting.
        """
        if base_price is None:
            base_price = 1000.0 if self.is_taiwan_stock(symbol) else 62000.0

        rng = np.random.default_rng(seed)
        start_time = pd.Timestamp("2026-01-01 00:00:00")
        if "d" in timeframe.lower():
            freq = "1D"
        elif "h" in timeframe.lower():
            freq = "1h"
        else:
            freq = "15min"
        timestamps = pd.date_range(start=start_time, periods=n_bars, freq=freq)

        dt = 1.0 / 24.0
        sigma = 0.015
        regime = np.sin(np.linspace(0, 4 * np.pi, n_bars)) * 0.005
        returns = rng.normal(regime, sigma * np.sqrt(dt), n_bars)
        price_curve = base_price * np.exp(np.cumsum(returns))

        records = []
        for i in range(n_bars):
            center = price_curve[i]
            spread = center * rng.uniform(0.003, 0.015)
            open_p = center + rng.uniform(-0.3, 0.3) * spread
            close_p = center + rng.uniform(-0.3, 0.3) * spread
            high_p = max(open_p, close_p) + rng.uniform(0.1, 0.6) * spread
            low_p = min(open_p, close_p) - rng.uniform(0.1, 0.6) * spread

            vol_base = rng.lognormal(mean=4.5, sigma=0.5)
            if rng.uniform(0, 1) < 0.08:
                vol_base *= rng.uniform(2.5, 5.0)

            records.append(
                {
                    "timestamp": timestamps[i],
                    "open": round(float(open_p), 2),
                    "high": round(float(high_p), 2),
                    "low": round(float(low_p), 2),
                    "close": round(float(close_p), 2),
                    "volume": round(float(vol_base), 2),
                }
            )

        df = pd.DataFrame(records)
        return self.validate_and_clean(df)

    def fetch_ohlcv(
        self,
        symbol: str = "2330.TW",
        timeframe: str = "1d",
        limit: int = 500,
        source: str = "auto",
        period: Optional[str] = None,
        use_cache: bool = True,
        fallback_to_synthetic: bool = True,
    ) -> pd.DataFrame:
        """
        Unified fetching method:
        - Routes Taiwan stocks / equities / Yahoo tickers to Yahoo Finance.
        - Routes crypto pairs (*USDT/*BUSD) to Binance API.
        - Falls back to cached real CSVs first if offline, then synthetic if permitted.
        """
        norm_symbol = self.normalize_symbol(symbol)

        if source == "synthetic":
            return self.generate_synthetic_ohlcv(
                symbol=norm_symbol, n_bars=limit, timeframe=timeframe
            )

        if source == "cache":
            cached = self.load_from_cache(norm_symbol, timeframe)
            if cached is not None:
                return cached.tail(limit).reset_index(drop=True) if limit else cached
            raise FileNotFoundError(f"No cached data found for {norm_symbol} ({timeframe}).")

        use_binance = (source == "binance") or (
            source == "auto" and self.is_crypto_pair(norm_symbol)
        )

        try:
            if use_binance:
                return self.fetch_binance_klines(
                    symbol=norm_symbol, interval=timeframe, limit=limit
                )
            return self.fetch_yfinance_klines(
                symbol=symbol, interval=timeframe, period=period, limit=limit
            )
        except Exception as e:
            if use_cache:
                cached = self.load_from_cache(norm_symbol, timeframe)
                if cached is None and norm_symbol.endswith(".TW") and not symbol.strip().upper().endswith(".TW"):
                    cached = self.load_from_cache(norm_symbol[:-3] + ".TWO", timeframe)
                if cached is not None:
                    logger.info(f"Loaded cached real historical data for {norm_symbol} ({timeframe}).")
                    return cached.tail(limit).reset_index(drop=True) if limit else cached

            if fallback_to_synthetic:
                logger.warning(f"Falling back to synthetic data due to: {e}")
                return self.generate_synthetic_ohlcv(
                    symbol=norm_symbol, n_bars=limit, timeframe=timeframe
                )
            raise e
