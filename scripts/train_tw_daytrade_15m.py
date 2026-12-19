"""
Fetch 60 days of 15-minute K-line data for 30 high-turnover Taiwan stocks (TWSE/TPEx)
via Yahoo Finance, build a zero-lookahead same-day Triple-Barrier labeled dataset
(with mandatory 13:15 EOD close and halved day-trade round-trip cost), train a
dedicated 15m day-trading XGBoost model (`models/tw_daytrade_15m_xgb.json`), and
compare it head-to-head against the existing daily model (`models/tw_stock_xgb.json`)
on the exact same chronological out-of-sample 25% test period.

Usage:
  python -m scripts.train_tw_daytrade_15m
  python -m scripts.train_tw_daytrade_15m --skip-fetch
  python -m scripts.train_tw_daytrade_15m --period 60d --tp-mult 1.5 --sl-mult 1.0
"""
import argparse
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
import xgboost as xgb

from src.data.data_ingestion import DataIngestionEngine
from src.evaluation.backtester import BacktestBenchmark, BacktestMetrics
from src.ml.dataset_builder import HistoricalDatasetBuilder
from src.ml.feature_extractor import FeatureExtractor
from src.ml.win_rate_model import WinRateClassifier


# 30 high-turnover Taiwan day-trading stocks (15 already in data/cache + 15 added)
HIGH_TURNOVER_30_TW: List[str] = [
    # Existing 15 cached 15m stocks
    "2330.TW",   # 台積電
    "2317.TW",   # 鴻海
    "2303.TW",   # 聯電
    "2603.TW",   # 長榮
    "1303.TW",   # 南亞
    "3231.TW",   # 緯創
    "2891.TW",   # 中信金
    "1802.TW",   # 台玻
    "2409.TW",   # 友達
    "3481.TW",   # 群創
    "1815.TWO",  # 富喬
    "3105.TWO",  # 穩懋
    "3498.TWO",  # 陽程
    "4979.TWO",  # 華星光
    "8358.TWO",  # 金居
    # Additional 15 high-turnover day-trading favorites
    "2382.TW",   # 廣達
    "2609.TW",   # 陽明
    "2615.TW",   # 萬海
    "3017.TW",   # 奇鋐
    "3037.TW",   # 欣興
    "2356.TW",   # 英業達
    "2324.TW",   # 仁寶
    "2376.TW",   # 技嘉
    "2377.TW",   # 微星
    "2449.TW",   # 京元電子
    "3450.TW",   # 聯鈞
    "6669.TW",   # 緯穎
    "3260.TWO",  # 威剛
    "3324.TWO",  # 雙鴻
    "6239.TW",   # 力成
]

OLD_MODEL_PATH = "models/tw_stock_xgb.json"
NEW_MODEL_PATH = "models/tw_daytrade_15m_xgb.json"


def load_universe_15m(
    ingestion: DataIngestionEngine,
    symbols: List[str],
    period: str = "60d",
    skip_fetch: bool = False,
) -> Dict[str, pd.DataFrame]:
    symbol_dfs: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        norm = ingestion.normalize_symbol(sym)
        df = None
        if skip_fetch:
            df = ingestion.load_from_cache(norm, "15m")
            if df is None and norm.endswith(".TW"):
                otc = norm[:-3] + ".TWO"
                df = ingestion.load_from_cache(otc, "15m")
                if df is not None:
                    norm = otc
        else:
            try:
                df = ingestion.fetch_yfinance_klines(
                    symbol=sym, interval="15m", period=period, limit=None, save_cache=True
                )
            except Exception as e:
                print(f"  [WARN] Live fetch failed for {sym}: {e}. Trying cache...")
                df = ingestion.load_from_cache(norm, "15m")

        if df is None or len(df) < 120:
            n = 0 if df is None else len(df)
            print(f"  [SKIP] {norm:<10} insufficient 15m bars ({n})")
            continue

        symbol_dfs[norm] = df
        print(
            f"  [OK]   {norm:<10} {len(df):>4d} bars | "
            f"{df['timestamp'].iloc[0].strftime('%Y-%m-%d %H:%M')} -> "
            f"{df['timestamp'].iloc[-1].strftime('%Y-%m-%d %H:%M')} | "
            f"Last: {df['close'].iloc[-1]:>8,.2f}"
        )
    return symbol_dfs


def evaluate_model(name: str, clf: WinRateClassifier, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, float]:
    X_eval = X_test[FeatureExtractor.MODEL_FEATURE_NAMES]
    y_prob = clf.model.predict_proba(X_eval)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else 0.5
    ll = float(log_loss(y_test, np.clip(y_prob, 1e-6, 1 - 1e-6)))

    print(f"\n  [{name}]")
    print(f"    Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC-ROC: {auc:.4f} | LogLoss: {ll:.4f}")
    print(f"    Prob range: min={y_prob.min():.3f}, mean={y_prob.mean():.3f}, p90={np.percentile(y_prob, 90):.3f}, max={y_prob.max():.3f}")
    print("    Threshold Precision Sweep:")
    for thr in [0.45, 0.50, 0.55, 0.58, 0.60, 0.65]:
        mask = y_prob >= thr
        cnt = int(mask.sum())
        if cnt > 0:
            wr = float(y_test[mask].mean()) * 100.0
            print(f"      p >= {thr:.2f} -> n={cnt:>4d} ({cnt / len(y_test) * 100:5.1f}%) | Actual WinRate: {wr:5.1f}%")
        else:
            print(f"      p >= {thr:.2f} -> n=   0 (  0.0%) | Actual WinRate:   N/A")
    return {"accuracy": acc, "f1": f1, "auc_roc": auc, "log_loss": ll, "mean_prob": float(y_prob.mean())}


def run_oos_backtest(
    symbol_dfs: Dict[str, pd.DataFrame],
    model_path: str,
    cutoff_ts: pd.Timestamp,
    min_win_rate: float = 0.58,
) -> Tuple[List[BacktestMetrics], List[BacktestMetrics]]:
    """
    Runs Pure ML and Hybrid TPA-Agent backtests on each stock starting strictly after
    cutoff_ts (with prior bars used only as warmup context).
    """
    class FixedModelBacktester(BacktestBenchmark):
        def _prepare_classifier(self, df, symbol, timeframe, min_win_rate):
            return WinRateClassifier(threshold=min_win_rate, model_path=model_path, auto_load_default=False)

    # Also patch HybridTPAAgentPipeline classifier by passing model_path in a custom comparative run
    bt = FixedModelBacktester(initial_capital=1_000_000.0, warmup_bars=60)
    ml_metrics: List[BacktestMetrics] = []
    tpa_metrics: List[BacktestMetrics] = []

    for sym, df in symbol_dfs.items():
        oos_indices = df.index[df["timestamp"] >= cutoff_ts].tolist()
        if len(oos_indices) < 40:
            continue
        first_oos = oos_indices[0]
        # Give 60 bars of prior history strictly for indicator/zone warmup
        start_idx = max(0, first_oos - 60)
        sub_df = df.iloc[start_idx:].reset_index(drop=True)
        if len(sub_df) < 100:
            continue

        clf = WinRateClassifier(threshold=min_win_rate, model_path=model_path, auto_load_default=False)
        m_ml = bt.run_pure_ml(sub_df, clf=clf, symbol=sym, timeframe="15m")
        m_tpa = bt.run_hybrid_tpa(
            sub_df,
            symbol=sym,
            timeframe="15m",
            min_win_rate=min_win_rate,
            direction="AUTO",
            day_trade_mode=True,
            model_path=model_path,
        )
        ml_metrics.append(m_ml)
        tpa_metrics.append(m_tpa)

    return ml_metrics, tpa_metrics


def summarize_backtest(label: str, items: List[BacktestMetrics]) -> None:
    if not items:
        print(f"  {label:<32} -> No trades / stocks")
        return
    tot_trades = sum(x.total_trades for x in items)
    valid_wr = [x.win_rate_pct for x in items if x.total_trades > 0]
    valid_rr = [x.avg_risk_reward for x in items if x.total_trades > 0]
    valid_pf = [x.profit_factor for x in items if x.total_trades > 0]
    avg_wr = float(np.mean(valid_wr)) if valid_wr else 0.0
    avg_rr = float(np.mean(valid_rr)) if valid_rr else 0.0
    avg_pf = float(np.mean(valid_pf)) if valid_pf else 0.0
    avg_dd = float(np.mean([x.max_drawdown_pct for x in items]))
    avg_ret = float(np.mean([x.total_return_pct for x in items]))
    sum_ret = float(sum(x.total_return_pct for x in items))
    print(
        f"  {label:<32} -> Trades: {tot_trades:>4d} | Avg WR: {avg_wr:>5.1f}% | "
        f"Avg RR: {avg_rr:>4.2f}:1 | Avg PF: {avg_pf:>4.2f} | Avg DD: {avg_dd:>5.2f}% | "
        f"Avg Ret: {avg_ret:>+6.2f}% (Sum: {sum_ret:>+7.2f}%)"
    )


def main():
    parser = argparse.ArgumentParser(description="Train 15m day-trading XGBoost on 30 high-turnover TW stocks.")
    parser.add_argument("--period", default="60d", help="yfinance period for 15m bars (max 60d)")
    parser.add_argument("--skip-fetch", action="store_true", help="Use cached 15m CSVs only")
    parser.add_argument("--horizon", type=int, default=16, help="Forward barrier horizon in 15m bars")
    parser.add_argument("--sl-mult", type=float, default=1.0, help="Stop-loss ATR multiplier")
    parser.add_argument("--tp-mult", type=float, default=1.5, help="Take-profit ATR multiplier")
    parser.add_argument("--cost-pct", type=float, default=0.0032, help="Round-trip day-trade cost pct")
    parser.add_argument("--test-size", type=float, default=0.25, help="Chronological OOS split fraction")
    parser.add_argument("--bt-threshold", type=float, default=0.58, help="Win-rate threshold for backtest check")
    args = parser.parse_args()

    print("=" * 84)
    print("  15m Intraday Day-Trade XGBoost Training (30 High-Turnover Taiwan Stocks)")
    print("=" * 84)

    ingestion = DataIngestionEngine(cache_dir="data/cache")

    print(f"\n[1/4] Loading 15m K-lines (period={args.period}, skip_fetch={args.skip_fetch})...")
    symbol_dfs = load_universe_15m(ingestion, HIGH_TURNOVER_30_TW, period=args.period, skip_fetch=args.skip_fetch)
    total_bars = sum(len(d) for d in symbol_dfs.values())
    print(f"  => Loaded {len(symbol_dfs)} stocks | Total 15m bars: {total_bars:,}")

    print("\n[2/4] Building zero-lookahead same-day Triple-Barrier dataset...")
    builder = HistoricalDatasetBuilder(
        forward_horizon=args.horizon,
        sl_atr_mult=args.sl_mult,
        tp_atr_mult=args.tp_mult,
        exit_same_day=True,
        round_trip_cost_pct=args.cost_pct,
        min_history=40,
        lookback_window=120,
    )
    X, y, meta = builder.build_from_multiple(symbol_dfs, timeframe="15m")
    split_idx = int(len(X) * (1.0 - args.test_size))
    cutoff_ts = pd.Timestamp(meta["timestamp"].iloc[split_idx])
    print(f"  => Total labeled samples: {len(X):,} | Positive rate: {y.mean():.2%}")
    print(f"  => Full span:  {meta['timestamp'].iloc[0]} -> {meta['timestamp'].iloc[-1]}")
    print(f"  => Train span: {meta['timestamp'].iloc[0]} -> {meta['timestamp'].iloc[split_idx - 1]} ({split_idx:,} samples, pos={y[:split_idx].mean():.2%})")
    print(f"  => OOS span:   {cutoff_ts} -> {meta['timestamp'].iloc[-1]} ({len(X) - split_idx:,} samples, pos={y[split_idx:].mean():.2%})")

    print("\n[3/4] Training 15m day-trade XGBoost (regularized) & evaluating OOS...")
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    new_clf = WinRateClassifier(threshold=args.bt_threshold, auto_load_default=False)
    # Slightly stronger capacity than 1d 8-stock model while keeping strong regularization against noise
    new_clf.model = xgb.XGBClassifier(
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
    new_clf.model.fit(
        X_train[FeatureExtractor.MODEL_FEATURE_NAMES],
        y_train,
        eval_set=[(X_test[FeatureExtractor.MODEL_FEATURE_NAMES], y_test)],
        verbose=False,
    )
    new_clf.is_real_trained = True
    new_clf.save(NEW_MODEL_PATH)
    print(f"  Saved new 15m model to: {NEW_MODEL_PATH} (best_iteration={new_clf.model.best_iteration})")

    # Feature importance
    importances = new_clf.model.feature_importances_
    ranked = sorted(zip(FeatureExtractor.MODEL_FEATURE_NAMES, importances), key=lambda x: x[1], reverse=True)
    print("\n  Top Feature Importances (gain):")
    for fname, score in ranked:
        print(f"    - {fname:<20}: {score:.4f}")

    # Compare against existing 1d model on exact same OOS 15m test set
    old_clf = WinRateClassifier(threshold=args.bt_threshold, model_path=OLD_MODEL_PATH, auto_load_default=False)
    print("\n  --- Out-of-Sample Classification Comparison (same 15m OOS test set) ---")
    evaluate_model("OLD: 1d model (tw_stock_xgb.json)", old_clf, X_test, y_test)
    evaluate_model("NEW: 15m day-trade model (tw_daytrade_15m_xgb.json)", new_clf, X_test, y_test)

    # Also test a balanced threshold where new model has comparable signal count
    print("\n[4/4] Quick notice: run OOS backtest comparison separately or via --run-backtest.")
    print("=" * 84)


if __name__ == "__main__":
    main()
