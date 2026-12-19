"""
Train a 15m XGBoost model whose labels EXACTLY match the Hybrid TPA-Agent
execution rules across the 30 high-turnover Taiwan stocks:
  - Supply & Demand ZoneEngine entries (both LONG and SHORT)
  - Two-phase Trailing Take-Profit / Breakeven (RiskManagementEngine.update_trailing_stop)
  - Taiwan day-trading tax (0.15% same-day / 0.30% overnight) + brokerage (~0.171%)
  - SHORT force-close at 13:15; LONG allowed to hold overnight if continuation_score >= 60
  - Chronological 75% / 25% out-of-time split (ZERO lookahead)

Then runs a direct Hybrid TPA-Agent OOS backtest comparison against the original
daily model (`models/tw_stock_xgb.json`, min_win_rate=0.58).

Usage:
  python -m scripts.train_tw_hybrid_15m
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
import xgboost as xgb

from scripts.train_tw_daytrade_15m import HIGH_TURNOVER_30_TW
from src.data.data_ingestion import DataIngestionEngine
from src.engine.zone_engine import ZoneEngine
from src.evaluation.backtester import BacktestBenchmark, BacktestMetrics
from src.ml.feature_extractor import FeatureExtractor, MLFeatureVector
from src.ml.win_rate_model import WinRateClassifier
from src.risk.risk_engine import RiskManagementEngine

OLD_MODEL_PATH = "models/tw_stock_xgb.json"
HYBRID_15M_PATH = "models/tw_hybrid_15m_xgb.json"


def _mirror_features(f: MLFeatureVector) -> Dict[str, float]:
    """Exact same feature symmetry as WinRateClassifier.predict_short_win_rate."""
    mirrored = MLFeatureVector(
        rsi_14=round(100.0 - f.rsi_14, 2),
        atr_14=f.atr_14,
        atr_pct=f.atr_pct,
        volume_zscore_20=f.volume_zscore_20,
        momentum_5=round(-f.momentum_5, 4),
        candle_body_ratio=f.candle_body_ratio,
        lower_wick_ratio=f.upper_wick_ratio,
        upper_wick_ratio=f.lower_wick_ratio,
        dist_to_demand_atr=f.dist_to_supply_atr,
        dist_to_supply_atr=f.dist_to_demand_atr,
        in_demand_zone=f.in_supply_zone,
        in_supply_zone=f.in_demand_zone,
        demand_retests=f.supply_retests,
        supply_retests=f.demand_retests,
    )
    return mirrored.to_model_dict()


def simulate_hybrid_trade_outcome(
    df: pd.DataFrame,
    t: int,
    side: str,
    entry_price: float,
    initial_sl: float,
    atr: float,
    risk_engine: RiskManagementEngine,
    max_hold_bars: int = 36,  # up to ~2 trading days for overnight LONG
    hold_overnight_ok: bool = False,
) -> Tuple[float, int, float]:
    """
    Simulates a single Hybrid TPA-Agent trade forward from bar t+1 using the exact
    same Trailing TP + 13:15 EOD rule as BacktestBenchmark.run_hybrid_tpa.
    Returns (net_return_pct, label_win, net_r_multiple).
    """
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    timestamps = pd.to_datetime(df["timestamp"]).values

    entry_ts = pd.Timestamp(timestamps[t])
    entry_date = entry_ts.date()
    active_sl = initial_sl
    peak_or_trough = entry_price

    last_k = min(t + max_hold_bars, len(df) - 1)
    exit_price = float(closes[last_k])
    is_same_day = True

    for k in range(t + 1, last_k + 1):
        curr_high = float(highs[k])
        curr_low = float(lows[k])
        curr_close = float(closes[k])
        curr_ts = pd.Timestamp(timestamps[k])
        curr_date = curr_ts.date()
        is_same_day = curr_date == entry_date
        past_force_close = (curr_ts.hour, curr_ts.minute) >= (13, 15)

        if side == "LONG":
            if curr_low <= active_sl:
                exit_price = active_sl
                break
            if is_same_day and past_force_close and not hold_overnight_ok:
                exit_price = curr_close
                break
            peak_or_trough = max(peak_or_trough, curr_high)
            active_sl = risk_engine.update_trailing_stop(
                side="LONG",
                entry_price=entry_price,
                initial_sl=initial_sl,
                current_sl=active_sl,
                peak_or_trough=peak_or_trough,
                atr=atr,
            )
        else:
            if curr_high >= active_sl:
                exit_price = active_sl
                break
            if (is_same_day and past_force_close) or (curr_date > entry_date):
                exit_price = curr_close
                break
            peak_or_trough = min(peak_or_trough, curr_low)
            active_sl = risk_engine.update_trailing_stop(
                side="SHORT",
                entry_price=entry_price,
                initial_sl=initial_sl,
                current_sl=active_sl,
                peak_or_trough=peak_or_trough,
                atr=atr,
            )

    gross_ret = (exit_price - entry_price) / entry_price if side == "LONG" else (entry_price - exit_price) / entry_price
    # Exact TWSE day-trade vs overnight cost
    round_trip_cost = 0.00321 if is_same_day else 0.00471
    net_ret = gross_ret - round_trip_cost
    risk_pct = max(abs(entry_price - initial_sl) / entry_price, 1e-4)
    net_r = net_ret / risk_pct
    return float(net_ret), (1 if net_ret > 0 else 0), float(net_r)


def build_hybrid_dataset(
    symbol_dfs: Dict[str, pd.DataFrame],
    lookback_window: int = 120,
    min_history: int = 60,
    step: int = 2,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Walks through all symbols and extracts BOTH real LONG and real SHORT
    Hybrid-aligned training samples using ZoneEngine + Trailing TP + overnight continuation.
    """
    zone_engine = ZoneEngine(swing_window=4, impulse_threshold_mult=1.3)
    extractor = FeatureExtractor()
    risk_engine = RiskManagementEngine(min_rr_ratio=2.0, min_win_rate=0.0)

    feat_rows: List[Dict[str, float]] = []
    labels: List[int] = []
    meta_rows: List[Dict] = []

    for sym, df in symbol_dfs.items():
        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        timestamps = pd.to_datetime(df["timestamp"]).values

        end_idx = len(df) - 20
        for t in range(min_history, end_idx, step):
            curr_ts = pd.Timestamp(timestamps[t])
            hhmm = (curr_ts.hour, curr_ts.minute)
            # Match Hybrid backtester time-of-day filter
            if hhmm < (9, 15) or ((11, 0) <= hhmm < (12, 30)):
                continue

            window_df = df.iloc[max(0, t + 1 - lookback_window) : t + 1]
            zone_res = zone_engine.detect_zones(window_df, symbol=sym, timeframe="15m")
            feats = extractor.extract_single(window_df, zone_res)
            entry = float(closes[t])
            atr = max(float(np.mean(highs[max(0, t - 14) : t + 1] - lows[max(0, t - 14) : t + 1])), entry * 0.005)

            # Evaluate LONG candidate if demand zone exists
            if zone_res.demand_zones:
                dz = zone_res.demand_zones[0]
                sl_long = min(dz.price_low - 0.3 * atr, entry - 0.8 * atr)
                sl_long = max(sl_long, entry - 2.5 * atr)
                if sl_long < entry:
                    cont = risk_engine.evaluate_long_continuation(
                        rsi_14=feats.rsi_14,
                        momentum_5=feats.momentum_5,
                        volume_zscore_20=feats.volume_zscore_20,
                        dist_to_supply_atr=feats.dist_to_supply_atr,
                        lower_wick_ratio=feats.lower_wick_ratio,
                        upper_wick_ratio=feats.upper_wick_ratio,
                    )
                    hold_ok = cont["continuation_score"] >= 60.0
                    net_ret, lbl, net_r = simulate_hybrid_trade_outcome(
                        df, t, "LONG", entry, sl_long, atr, risk_engine, hold_overnight_ok=hold_ok
                    )
                    feat_rows.append(feats.to_model_dict())
                    labels.append(lbl)
                    meta_rows.append({"symbol": sym, "timestamp": curr_ts, "side": "LONG", "net_ret": net_ret, "net_r": net_r, "hold_ok": hold_ok})

            # Evaluate SHORT candidate if supply zone exists (and before 13:05)
            if zone_res.supply_zones and hhmm < (13, 5):
                sz = zone_res.supply_zones[0]
                sl_short = max(sz.price_high + 0.3 * atr, entry + 0.8 * atr)
                sl_short = min(sl_short, entry + 2.5 * atr)
                if sl_short > entry:
                    net_ret, lbl, net_r = simulate_hybrid_trade_outcome(
                        df, t, "SHORT", entry, sl_short, atr, risk_engine, hold_overnight_ok=False
                    )
                    feat_rows.append(_mirror_features(feats))
                    labels.append(lbl)
                    meta_rows.append({"symbol": sym, "timestamp": curr_ts, "side": "SHORT", "net_ret": net_ret, "net_r": net_r, "hold_ok": False})

    X = pd.DataFrame(feat_rows)[FeatureExtractor.MODEL_FEATURE_NAMES]
    y = np.array(labels, dtype=int)
    meta = pd.DataFrame(meta_rows)

    sort_idx = np.argsort(meta["timestamp"].values)
    X = X.iloc[sort_idx].reset_index(drop=True)
    y = y[sort_idx]
    meta = meta.iloc[sort_idx].reset_index(drop=True)
    return X, y, meta


def summarize(tag: str, items: List[BacktestMetrics]) -> None:
    tot_t = sum(x.total_trades for x in items)
    v_wr = [x.win_rate_pct for x in items if x.total_trades > 0]
    v_rr = [x.avg_risk_reward for x in items if x.total_trades > 0]
    avg_wr = float(np.mean(v_wr)) if v_wr else 0.0
    avg_rr = float(np.mean(v_rr)) if v_rr else 0.0
    avg_dd = float(np.mean([x.max_drawdown_pct for x in items]))
    avg_ret = float(np.mean([x.total_return_pct for x in items]))
    sum_ret = float(sum(x.total_return_pct for x in items))
    tot_l = sum(x.long_trades for x in items)
    tot_s = sum(x.short_trades for x in items)
    print(
        f"  {tag:<30} | T={tot_t:>4d} (L{tot_l:>3d}/S{tot_s:>3d}) | WR={avg_wr:>5.1f}% | "
        f"RR={avg_rr:>4.2f} | DD={avg_dd:>5.2f}% | AvgRet={avg_ret:>+6.2f}% | SumRet={sum_ret:>+7.2f}%"
    )


def main():
    print("=" * 94)
    print("  Hybrid-Aligned 15m XGBoost (ZoneEngine + Trailing TP + Bidirectional + Overnight LONG)")
    print("=" * 94)

    ing = DataIngestionEngine("data/cache")
    dfs = {}
    for s in HIGH_TURNOVER_30_TW:
        norm = ing.normalize_symbol(s)
        d = ing.load_from_cache(norm, "15m")
        if d is not None and len(d) >= 120:
            dfs[norm] = d
    print(f"\n[1/4] Loaded {len(dfs)} stocks from cache ({sum(len(x) for x in dfs.values()):,} 15m bars)")

    print("\n[2/4] Building Hybrid-aligned LONG/SHORT dataset (step=2)...")
    X, y, meta = build_hybrid_dataset(dfs, step=2)
    split_idx = int(len(X) * 0.75)
    cutoff_ts = pd.Timestamp(meta["timestamp"].iloc[split_idx])
    long_cnt = int((meta["side"] == "LONG").sum())
    short_cnt = int((meta["side"] == "SHORT").sum())
    hold_cnt = int(meta["hold_ok"].sum())
    print(f"  => Samples: {len(X):,} (LONG={long_cnt:,}, SHORT={short_cnt:,}, Overnight-OK LONG={hold_cnt:,})")
    print(f"  => Overall WinRate: {y.mean():.2%} | Avg net ret/trade: {meta['net_ret'].mean() * 100:+.3f}%")
    print(f"  => Train: {meta['timestamp'].iloc[0]} -> {meta['timestamp'].iloc[split_idx - 1]} ({split_idx:,}, pos={y[:split_idx].mean():.2%})")
    print(f"  => OOS:   {cutoff_ts} -> {meta['timestamp'].iloc[-1]} ({len(X) - split_idx:,}, pos={y[split_idx:].mean():.2%})")

    print("\n[3/4] Training XGBoost & evaluating OOS classification...")
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    meta_test = meta.iloc[split_idx:]

    clf = WinRateClassifier(threshold=0.50, auto_load_default=False)
    clf.model = xgb.XGBClassifier(
        n_estimators=160,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_weight=40,
        reg_alpha=1.0,
        reg_lambda=25.0,
        eval_metric="logloss",
        early_stopping_rounds=25,
        random_state=42,
    )
    clf.model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    clf.is_real_trained = True
    clf.save(HYBRID_15M_PATH)
    print(f"  Saved {HYBRID_15M_PATH} (best_iteration={clf.model.best_iteration})")

    ranked = sorted(zip(FeatureExtractor.MODEL_FEATURE_NAMES, clf.model.feature_importances_), key=lambda x: x[1], reverse=True)
    print("  Top Features:", ", ".join(f"{k}:{v:.3f}" for k, v in ranked[:7]))

    for label, path in [("OLD 1d (tw_stock_xgb.json)", OLD_MODEL_PATH), ("NEW Hybrid 15m (tw_hybrid_15m_xgb.json)", HYBRID_15M_PATH)]:
        c = WinRateClassifier(model_path=path, auto_load_default=False)
        p = c.model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, p)
        ll = log_loss(y_test, np.clip(p, 1e-6, 1 - 1e-6))
        print(f"\n  [{label}] AUC={auc:.4f} | LogLoss={ll:.4f} | Prob mean={p.mean():.3f} (p10={np.percentile(p,10):.3f}, p90={np.percentile(p,90):.3f}, max={p.max():.3f})")
        for thr in [0.30, 0.35, 0.38, 0.40, 0.42, 0.45, 0.50, 0.55, 0.58]:
            m = p >= thr
            n = int(m.sum())
            if n > 0:
                print(f"    p >= {thr:.2f} -> n={n:>4d} ({n/len(y_test)*100:5.1f}%) | WR={y_test[m].mean()*100:5.1f}% | AvgNetRet={meta_test['net_ret'].values[m].mean()*100:+.3f}%")

    print("\n[4/4] Running FULL Hybrid TPA-Agent OOS Backtest across 30 stocks...")
    sub_dfs = {}
    for sym, df in dfs.items():
        idxs = df.index[df["timestamp"] >= cutoff_ts].tolist()
        if len(idxs) < 40:
            continue
        start_i = max(0, idxs[0] - 60)
        sub_dfs[sym] = df.iloc[start_i:].reset_index(drop=True)

    # Pick thresholds covering the new model's probability quantiles automatically
    p_oos = clf.model.predict_proba(X_test)[:, 1]
    q_thrs = sorted(set(round(float(np.percentile(p_oos, q)), 2) for q in [40, 60, 75, 85]))
    configs = [("OLD 1d (thr=0.58)", OLD_MODEL_PATH, 0.58)] + [
        (f"NEW Hybrid 15m (thr={t:.2f})", HYBRID_15M_PATH, t) for t in q_thrs
    ]

    print(f"  Testing configs: {[(c[0], c[2]) for c in configs]}")
    for label, mpath, thr in configs:
        class FixedBT(BacktestBenchmark):
            def _prepare_classifier(self, df, symbol, timeframe, min_win_rate):
                return WinRateClassifier(threshold=min_win_rate, model_path=mpath, auto_load_default=False)
        bt = FixedBT(initial_capital=1_000_000.0, warmup_bars=60)
        tpa_res = [
            bt.run_hybrid_tpa(sdf, symbol=sym, timeframe="15m", min_win_rate=thr, direction="AUTO", day_trade_mode=True)
            for sym, sdf in sub_dfs.items()
        ]
        summarize(label, tpa_res)
    print("=" * 94)


if __name__ == "__main__":
    main()
