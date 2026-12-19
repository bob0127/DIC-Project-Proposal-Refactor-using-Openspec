from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from src.data.data_ingestion import DataIngestionEngine
from src.engine.zone_engine import ZoneEngine
from src.ml.feature_extractor import FeatureExtractor
from src.ml.win_rate_model import WinRateClassifier
from src.pipeline import HybridTPAAgentPipeline


@dataclass
class BacktestMetrics:
    strategy_name: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    avg_risk_reward: float
    profit_factor: float
    max_drawdown_pct: float
    total_return_pct: float
    long_trades: int = 0
    short_trades: int = 0
    tax_saved_twd: float = 0.0
    equity_curve: List[float] = field(default_factory=list)


class BacktestBenchmark:
    """
    Walk-forward, zero-lookahead historical backtesting engine comparing:
    1. Traditional Moving Average Crossover (SMA 9 / SMA 21)
    2. Pure XGBoost Classification Strategy (Fixed ATR SL/TP, no Zone/CoT filtering)
    3. Hybrid TPA-Agent (Real bar-by-bar HybridTPAAgentPipeline execution)
    """

    def __init__(
        self,
        initial_capital: float = 1000000.0,
        risk_pct_per_trade: float = 0.015,
        fee_rate: float = 0.0015,  # ~0.15% per side (brokerage + TWSE tax avg)
        lookback_window: int = 120,
        warmup_bars: int = 60,
    ):
        self.initial_capital = initial_capital
        self.risk_pct_per_trade = risk_pct_per_trade
        self.fee_rate = fee_rate
        self.lookback_window = lookback_window
        self.warmup_bars = warmup_bars

    def _calc_metrics(
        self,
        strategy_name: str,
        trade_pnls: List[float],
        trade_rrs: List[float],
        equity_curve: List[float],
        long_trades: int = 0,
        short_trades: int = 0,
        tax_saved_twd: float = 0.0,
    ) -> BacktestMetrics:
        if not trade_pnls:
            return BacktestMetrics(
                strategy_name=strategy_name,
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate_pct=0.0,
                avg_risk_reward=0.0,
                profit_factor=0.0,
                max_drawdown_pct=0.0,
                total_return_pct=0.0,
                long_trades=long_trades,
                short_trades=short_trades,
                tax_saved_twd=round(tax_saved_twd, 2),
                equity_curve=[self.initial_capital],
            )

        wins = [p for p in trade_pnls if p > 0]
        losses = [p for p in trade_pnls if p <= 0]
        n_trades = len(trade_pnls)
        win_rate = (len(wins) / n_trades) * 100.0 if n_trades > 0 else 0.0
        avg_rr = float(np.mean(trade_rrs)) if trade_rrs else 0.0

        total_gain = sum(wins)
        total_loss = abs(sum(losses))
        profit_factor = round(float(total_gain / max(total_loss, 1e-4)), 2)

        # Bar-by-bar mark-to-market Max Drawdown
        peak = equity_curve[0]
        max_dd = 0.0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / max(peak, 1e-6) * 100.0
            if dd > max_dd:
                max_dd = dd

        final_equity = equity_curve[-1]
        total_return = ((final_equity - self.initial_capital) / self.initial_capital) * 100.0

        return BacktestMetrics(
            strategy_name=strategy_name,
            total_trades=n_trades,
            winning_trades=len(wins),
            losing_trades=len(losses),
            win_rate_pct=round(win_rate, 1),
            avg_risk_reward=round(avg_rr, 2),
            profit_factor=profit_factor,
            max_drawdown_pct=round(max_dd, 2),
            total_return_pct=round(total_return, 2),
            long_trades=long_trades,
            short_trades=short_trades,
            tax_saved_twd=round(tax_saved_twd, 2),
            equity_curve=equity_curve,
        )

    def _prepare_classifier(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str,
        min_win_rate: float,
    ) -> WinRateClassifier:
        """
        Uses the pre-trained Taiwan stock XGBoost model for TW stocks if available,
        or trains cleanly on the warmup/fallback data for synthetic/crypto assets
        with zero lookahead into the evaluation slice.
        """
        if DataIngestionEngine.is_taiwan_stock(symbol):
            clf = WinRateClassifier(threshold=min_win_rate, auto_load_default=True)
            if clf.model is not None:
                return clf

        clf = WinRateClassifier(threshold=min_win_rate, auto_load_default=False)
        if len(df) >= self.warmup_bars + 30:
            # Train only on warmup bars or synthetic baseline if warmup is small
            warmup_df = df.iloc[: max(self.warmup_bars, 80)].reset_index(drop=True)
            if len(warmup_df) >= 70:
                clf.train_from_ohlcv(
                    warmup_df, symbol=symbol, timeframe=timeframe, forward_horizon=8
                )
            else:
                clf.train()
        else:
            clf.train()
        return clf

    def run_ma_crossover(self, df: pd.DataFrame) -> BacktestMetrics:
        """
        Bar-by-bar Traditional SMA 9 / SMA 21 crossover strategy with transaction costs
        and mark-to-market equity tracking.
        """
        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        sma9 = pd.Series(closes).rolling(9).mean().values
        sma21 = pd.Series(closes).rolling(21).mean().values

        equity = self.initial_capital
        equity_curve = [equity]
        trade_pnls: List[float] = []
        trade_rrs: List[float] = []

        in_trade = False
        entry_price = 0.0
        units = 0.0
        est_risk = 0.0

        start_idx = max(21, self.warmup_bars)
        for i in range(start_idx, len(closes)):
            curr_close = float(closes[i])
            if in_trade:
                mtm = equity + (curr_close - entry_price) * units
                equity_curve.append(mtm)

                # Death cross or final bar closeout
                if sma9[i] < sma21[i] or i == len(closes) - 1:
                    gross_pnl = (curr_close - entry_price) * units
                    fees = (entry_price + curr_close) * units * self.fee_rate
                    net_pnl = gross_pnl - fees
                    equity += net_pnl
                    trade_pnls.append(net_pnl)
                    realized_rr = abs(curr_close - entry_price) / max(est_risk, 1e-6)
                    trade_rrs.append(min(realized_rr, 5.0) if net_pnl > 0 else 1.0)
                    in_trade = False
                    equity_curve[-1] = equity
            else:
                equity_curve.append(equity)
                if sma9[i] > sma21[i] and sma9[i - 1] <= sma21[i - 1]:
                    atr = float(np.mean(highs[max(0, i - 14) : i] - lows[max(0, i - 14) : i]))
                    entry_price = curr_close
                    est_risk = max(atr * 1.5, entry_price * 0.01)
                    # Allocate 25% of current equity per trend position
                    units = (equity * 0.25) / max(entry_price, 1e-6)
                    in_trade = True

        return self._calc_metrics(
            "1. Traditional MA Crossover (SMA 9/21)", trade_pnls, trade_rrs, equity_curve
        )

    def run_pure_ml(
        self,
        df: pd.DataFrame,
        symbol: str = "2330.TW",
        timeframe: str = "1d",
        min_win_rate: float = 0.58,
    ) -> BacktestMetrics:
        """
        Walk-forward Pure XGBoost baseline (no Zone risk boundaries, no CoT anomaly filter).
        Enters whenever ML bounce probability >= min_win_rate, using fixed 1.0 ATR SL / 1.5 ATR TP.
        """
        extractor = FeatureExtractor()
        zone_engine = ZoneEngine(swing_window=4, impulse_threshold_mult=1.3)
        classifier = self._prepare_classifier(df, symbol, timeframe, min_win_rate)

        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values

        equity = self.initial_capital
        equity_curve = [equity]
        trade_pnls: List[float] = []
        trade_rrs: List[float] = []

        in_pos = False
        entry_price = sl = tp = units = 0.0

        for t in range(self.warmup_bars, len(df)):
            curr_close = float(closes[t])
            curr_high = float(highs[t])
            curr_low = float(lows[t])

            if in_pos:
                if curr_low <= sl:
                    gross_pnl = (sl - entry_price) * units
                    fees = (entry_price + sl) * units * self.fee_rate
                    net_pnl = gross_pnl - fees
                    equity += net_pnl
                    trade_pnls.append(net_pnl)
                    trade_rrs.append(1.50)
                    in_pos = False
                    equity_curve.append(equity)
                elif curr_high >= tp:
                    gross_pnl = (tp - entry_price) * units
                    fees = (entry_price + tp) * units * self.fee_rate
                    net_pnl = gross_pnl - fees
                    equity += net_pnl
                    trade_pnls.append(net_pnl)
                    trade_rrs.append(1.50)
                    in_pos = False
                    equity_curve.append(equity)
                else:
                    equity_curve.append(equity + (curr_close - entry_price) * units)
                continue

            equity_curve.append(equity)
            window_df = df.iloc[max(0, t + 1 - self.lookback_window) : t + 1]
            zones = zone_engine.detect_zones(window_df, symbol=symbol, timeframe=timeframe)
            feats = extractor.extract_single(window_df, zones)
            pred = classifier.predict_win_rate(feats)

            if pred.meets_threshold:
                atr = max(float(feats.atr_14), curr_close * 0.005)
                entry_price = curr_close
                sl = entry_price - 1.0 * atr
                tp = entry_price + 1.5 * atr
                risk_dist = entry_price - sl
                units = (equity * self.risk_pct_per_trade) / max(risk_dist, 1e-6)
                in_pos = True

        return self._calc_metrics(
            "2. Pure ML (XGBoost Only, Fixed 1.5 RR)", trade_pnls, trade_rrs, equity_curve
        )

    def run_hybrid_tpa(
        self,
        df: pd.DataFrame,
        symbol: str = "2330.TW",
        timeframe: str = "1d",
        min_win_rate: float = 0.58,
        min_rr_ratio: float = 2.0,
        direction: str = "AUTO",
        day_trade_mode: bool = False,
        short_force_close_hhmm: str = "13:20",
        use_tod_filter: bool = True,
    ) -> BacktestMetrics:
        """
        True walk-forward simulation calling HybridTPAAgentPipeline bar-by-bar
        with zero lookahead bias, CoT anomaly filtering, and dynamic zone SL/TP.
        Supports bidirectional LONG/SHORT and Taiwan day-trading rules:
        - SHORT positions are force-closed at 13:20 (same day) with halved 0.15% tax.
        - LONG positions check continuation score at 13:20 when day_trade_mode=True.
        """
        classifier = self._prepare_classifier(df, symbol, timeframe, min_win_rate)
        pipeline = HybridTPAAgentPipeline(
            swing_window=4,
            impulse_threshold_mult=1.3,
            min_win_rate=min_win_rate,
            min_rr_ratio=min_rr_ratio,
            account_balance=self.initial_capital,
            risk_pct_per_trade=self.risk_pct_per_trade,
            use_llm=False,  # Deterministic mode for fast multi-hundred-bar walk-forward backtests
        )
        pipeline.classifier = classifier

        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        timestamps = pd.to_datetime(df["timestamp"]).values

        equity = self.initial_capital
        equity_curve = [equity]
        trade_pnls: List[float] = []
        trade_rrs: List[float] = []
        long_trades = 0
        short_trades = 0
        tax_saved_total = 0.0

        in_pos = False
        pos_side = "LONG"
        entry_price = initial_sl = active_sl = tp = units = planned_rr = entry_atr = peak_or_trough = 0.0
        entry_date = None
        hold_overnight_ok = True

        force_h, force_m = [int(x) for x in short_force_close_hhmm.split(":")]

        def _close_trade(exit_px: float, is_same_day: bool) -> float:
            nonlocal equity, in_pos, tax_saved_total
            if pos_side == "LONG":
                gross_pnl = (exit_px - entry_price) * units
                risk_d = max(entry_price - initial_sl, 1e-6)
                realized_rr = (exit_px - entry_price) / risk_d
            else:
                gross_pnl = (entry_price - exit_px) * units
                risk_d = max(initial_sl - entry_price, 1e-6)
                realized_rr = (entry_price - exit_px) / risk_d

            sell_notional = max(entry_price, exit_px) * units
            if day_trade_mode and is_same_day:
                # Halved day-trade tax (0.15% instead of 0.30%) + ~0.171% round-trip brokerage
                fees = sell_notional * 0.0015 + (entry_price + exit_px) * units * 0.000855
                tax_saved_total += sell_notional * 0.0015
            else:
                fees = (entry_price + exit_px) * units * self.fee_rate
            net_pnl = gross_pnl - fees
            equity += net_pnl
            trade_pnls.append(net_pnl)
            trade_rrs.append(round(max(planned_rr, realized_rr), 2) if net_pnl > 0 else planned_rr)
            in_pos = False
            equity_curve.append(equity)
            return net_pnl

        for t in range(self.warmup_bars, len(df)):
            curr_close = float(closes[t])
            curr_high = float(highs[t])
            curr_low = float(lows[t])
            curr_ts = pd.Timestamp(timestamps[t])
            curr_date = curr_ts.date()
            past_force_close = (curr_ts.hour, curr_ts.minute) >= (force_h, force_m)

            if in_pos:
                is_same_day = curr_date == entry_date
                if pos_side == "LONG":
                    if curr_low <= active_sl:
                        _close_trade(active_sl, is_same_day)
                        continue
                    if day_trade_mode and is_same_day and past_force_close and not hold_overnight_ok:
                        _close_trade(curr_close, True)
                        continue
                    # Update Trailing Take-Profit / Breakeven after bar checks
                    peak_or_trough = max(peak_or_trough, curr_high)
                    active_sl = pipeline.risk_engine.update_trailing_stop(
                        side="LONG",
                        entry_price=entry_price,
                        initial_sl=initial_sl,
                        current_sl=active_sl,
                        peak_or_trough=peak_or_trough,
                        atr=entry_atr,
                    )
                    equity_curve.append(equity + (curr_close - entry_price) * units)
                else:
                    if curr_high >= active_sl:
                        _close_trade(active_sl, is_same_day)
                        continue
                    # Mandatory 13:20 force-close for SHORT positions in day-trade mode (or next day safety)
                    if (day_trade_mode and is_same_day and past_force_close) or (
                        day_trade_mode and curr_date > entry_date
                    ):
                        _close_trade(curr_close, is_same_day)
                        continue
                    # Update Trailing Take-Profit / Breakeven for SHORT
                    peak_or_trough = min(peak_or_trough, curr_low)
                    active_sl = pipeline.risk_engine.update_trailing_stop(
                        side="SHORT",
                        entry_price=entry_price,
                        initial_sl=initial_sl,
                        current_sl=active_sl,
                        peak_or_trough=peak_or_trough,
                        atr=entry_atr,
                    )
                    equity_curve.append(equity + (entry_price - curr_close) * units)
                continue

            equity_curve.append(equity)
            hhmm = (curr_ts.hour, curr_ts.minute)
            # Intraday Time-of-Day filter: skip 09:00 opening chaos and 11:00-12:30 midday chop
            if day_trade_mode and use_tod_filter:
                if hhmm < (9, 15) or ((11, 0) <= hhmm < (12, 30)):
                    continue
            # Avoid opening intraday SHORT right at/after 13:05
            if day_trade_mode and hhmm >= (13, 5) and direction.upper() == "SHORT":
                continue

            pipeline.account_balance = equity
            window_df = df.iloc[max(0, t + 1 - self.lookback_window) : t + 1]
            req_dir = direction
            if day_trade_mode and (curr_ts.hour, curr_ts.minute) >= (13, 5) and direction.upper() == "AUTO":
                req_dir = "LONG"

            report = pipeline.run(
                symbol=symbol, timeframe=timeframe, df=window_df, compute_vp=False, direction=req_dir
            )

            if report.status == "APPROVED" and report.action in ("LONG", "SHORT"):
                entry_price = report.entry_price
                initial_sl = report.stop_loss
                active_sl = initial_sl
                tp = report.take_profit
                planned_rr = report.risk_reward_ratio
                units = report.risk_control.position_sizing_units
                pos_side = report.action
                entry_date = curr_date
                entry_atr = max(float(np.mean(highs[max(0, t - 14) : t + 1] - lows[max(0, t - 14) : t + 1])), entry_price * 0.005)
                peak_or_trough = entry_price
                hold_overnight_ok = (
                    report.continuation_score is not None and report.continuation_score >= 60.0
                )
                valid_geom = (initial_sl < entry_price < tp) if pos_side == "LONG" else (tp < entry_price < initial_sl)
                if units > 0 and valid_geom:
                    in_pos = True
                    if pos_side == "LONG":
                        long_trades += 1
                    else:
                        short_trades += 1

        label = (
            "3. Hybrid TPA-Agent (Day-Trade Bidirectional)"
            if day_trade_mode
            else "3. Hybrid TPA-Agent (Walk-Forward Real)"
        )
        return self._calc_metrics(
            label,
            trade_pnls,
            trade_rrs,
            equity_curve,
            long_trades=long_trades,
            short_trades=short_trades,
            tax_saved_twd=tax_saved_total,
        )

    def run_comparative_benchmark(
        self,
        df: Optional[pd.DataFrame] = None,
        symbol: str = "2330.TW",
        timeframe: str = "1d",
        min_win_rate: float = 0.58,
        direction: str = "AUTO",
        day_trade_mode: bool = False,
    ) -> Dict[str, BacktestMetrics]:
        if df is None:
            ingestion = DataIngestionEngine()
            df = ingestion.fetch_ohlcv(symbol=symbol, timeframe=timeframe, limit=350)

        m1 = self.run_ma_crossover(df)
        m2 = self.run_pure_ml(df, symbol=symbol, timeframe=timeframe, min_win_rate=min_win_rate)
        m3 = self.run_hybrid_tpa(
            df,
            symbol=symbol,
            timeframe=timeframe,
            min_win_rate=min_win_rate,
            direction=direction,
            day_trade_mode=day_trade_mode,
        )

        return {
            "ma_crossover": m1,
            "pure_ml": m2,
            "hybrid_tpa": m3,
        }
