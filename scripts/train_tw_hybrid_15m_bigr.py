"""
Train two R-multiple-aligned Hybrid 15m XGBoost models on the EXACT same
Hybrid-aligned dataset (ZoneEngine + Trailing TP + Bidirectional + Overnight LONG):
  1. Big-R Classifier (`models/tw_hybrid_15m_bigr_xgb.json`):
     target y = 1 if realized net_r >= 1.0 else 0
  2. R-Weighted Classifier (`models/tw_hybrid_15m_rweighted_xgb.json`):
     target y = 1 if realized net_r > 0 else 0, sample_weight = clip(|net_r|, 0.2, 4.0)

Then runs a direct 30-stock Hybrid TPA-Agent OOS backtest comparison against
the original daily model (`models/tw_stock_xgb.json`, thr=0.58).

Usage:
  python -u -m scripts.train_tw_hybrid_15m_bigr
"""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
import xgboost as xgb

from scripts.train_tw_daytrade_15m import HIGH_TURNOVER_30_TW
from scripts.train_tw_hybrid_15m import (
    OLD_MODEL_PATH,
    build_hybrid_dataset,
    summarize,
)
from src.data.data_ingestion import DataIngestionEngine
from src.evaluation.backtester import BacktestBenchmark
from src.ml.feature_extractor import FeatureExtractor
from src.ml.win_rate_model import WinRateClassifier

BIGR_PATH = "models/tw_hybrid_15m_bigr_xgb.json"
RWEIGHT_PATH = "models/tw_hybrid_15m_rweighted_xgb.json"


def _train_model(X_train, y_train, X_test, y_test, sample_weight=None, save_path: str = ""):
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
    fit_kwargs = {"eval_set": [(X_test, y_test)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    clf.model.fit(X_train, y_train, **fit_kwargs)
    clf.is_real_trained = True
    clf.save(save_path)
    return clf


def _eval_oos(label: str, clf: WinRateClassifier, X_test, y_test, net_r_test, net_ret_test):
    p = clf.model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, p)
    ll = log_loss(y_test, np.clip(p, 1e-6, 1 - 1e-6))
    print(f"\n  [{label}] AUC={auc:.4f} | LogLoss={ll:.4f} | Prob mean={p.mean():.3f} (p50={np.percentile(p,50):.3f}, p75={np.percentile(p,75):.3f}, p90={np.percentile(p,90):.3f}, max={p.max():.3f})")
    for q in [0, 30, 50, 70, 85]:
        thr = float(np.percentile(p, q))
        m = p >= thr
        if m.sum() > 0:
            print(
                f"    p>={thr:.3f} (top {100-q:>3d}%, n={int(m.sum()):>4d}) | "
                f"WR={y_test[m].mean()*100:5.1f}% | AvgNetR={net_r_test[m].mean():+.3f}R | AvgRet={net_ret_test[m].mean()*100:+.3f}%"
            )
    return p


def main():
    print("=" * 96)
    print("  Hybrid 15m XGBoost: Big-R (>=+1.0R) & R-Weighted vs Original 1d (tw_stock_xgb.json)")
    print("=" * 96)

    ing = DataIngestionEngine("data/cache")
    dfs = {}
    for s in HIGH_TURNOVER_30_TW:
        norm = ing.normalize_symbol(s)
        d = ing.load_from_cache(norm, "15m")
        if d is not None and len(d) >= 120:
            dfs[norm] = d

    print(f"\n[1/4] Building Hybrid-aligned dataset ({len(dfs)} stocks, step=2)...")
    X, y_win, meta = build_hybrid_dataset(dfs, step=2)
    net_r = meta["net_r"].values
    net_ret = meta["net_ret"].values
    y_bigr = (net_r >= 1.0).astype(int)

    split_idx = int(len(X) * 0.75)
    cutoff_ts = pd.Timestamp(meta["timestamp"].iloc[split_idx])
    print(f"  => Samples: {len(X):,} | Win(>0) rate: {y_win.mean():.2%} | Big-R(>=+1.0R) rate: {y_bigr.mean():.2%} | Mean net R: {net_r.mean():+.3f}R")
    print(f"  => OOS cutoff: {cutoff_ts} (test={len(X) - split_idx:,})")

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_win_tr, y_win_te = y_win[:split_idx], y_win[split_idx:]
    y_bigr_tr, y_bigr_te = y_bigr[:split_idx], y_bigr[split_idx:]
    r_tr, r_te = net_r[:split_idx], net_r[split_idx:]
    ret_te = net_ret[split_idx:]

    print("\n[2/4] Training Big-R & R-Weighted XGBoost models...")
    bigr_clf = _train_model(X_train, y_bigr_tr, X_test, y_bigr_te, save_path=BIGR_PATH)
    print(f"  Saved {BIGR_PATH} (best_iter={bigr_clf.model.best_iteration})")

    w_tr = np.clip(np.abs(r_tr), 0.2, 4.0)
    rweight_clf = _train_model(X_train, y_win_tr, X_test, y_win_te, sample_weight=w_tr, save_path=RWEIGHT_PATH)
    print(f"  Saved {RWEIGHT_PATH} (best_iter={rweight_clf.model.best_iteration})")

    print("\n[3/4] OOS Ranking Quality (does higher score = higher AvgNetR?)...")
    p_bigr = _eval_oos("Big-R 15m (target >= +1.0R)", bigr_clf, X_test, y_bigr_te, r_te, ret_te)
    p_rw = _eval_oos("R-Weighted 15m (weighted by |R|)", rweight_clf, X_test, y_win_te, r_te, ret_te)

    print("\n[4/4] Running FULL 30-stock Hybrid TPA-Agent OOS Backtest...")
    sub_dfs = {}
    for sym, df in dfs.items():
        idxs = df.index[df["timestamp"] >= cutoff_ts].tolist()
        if len(idxs) < 40:
            continue
        start_i = max(0, idxs[0] - 60)
        sub_dfs[sym] = df.iloc[start_i:].reset_index(drop=True)

    # Test top-50% and top-25% quantile thresholds for both new models vs OLD 1d (0.58)
    configs = [("OLD 1d (thr=0.58)", OLD_MODEL_PATH, 0.58)]
    for q in [25, 50, 75]:
        t = round(float(np.percentile(p_bigr, q)), 2)
        configs.append((f"Big-R 15m q{q} (thr={t:.2f})", BIGR_PATH, t))
    for q in [25, 50, 75]:
        t = round(float(np.percentile(p_rw, q)), 2)
        configs.append((f"R-Wgt 15m q{q} (thr={t:.2f})", RWEIGHT_PATH, t))

    # Deduplicate identical (path, thr) pairs
    seen = set()
    uniq_configs = []
    for label, path, thr in configs:
        if (path, thr) not in seen:
            seen.add((path, thr))
            uniq_configs.append((label, path, thr))

    for label, mpath, thr in uniq_configs:
        class FixedBT(BacktestBenchmark):
            def _prepare_classifier(self, df, symbol, timeframe, min_win_rate):
                return WinRateClassifier(threshold=min_win_rate, model_path=mpath, auto_load_default=False)
        bt = FixedBT(initial_capital=1_000_000.0, warmup_bars=60)
        tpa_res = [
            bt.run_hybrid_tpa(sdf, symbol=sym, timeframe="15m", min_win_rate=thr, direction="AUTO", day_trade_mode=True)
            for sym, sdf in sub_dfs.items()
        ]
        summarize(label, tpa_res)
    print("=" * 96)


if __name__ == "__main__":
    main()
