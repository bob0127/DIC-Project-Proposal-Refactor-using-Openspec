"""
Train a 15m XGBoost model using the EXACT same HistoricalDatasetBuilder exit condition
and WinRateClassifier hyperparameters as scripts/train_tw_stocks.py (the original 1d model),
only swapping the data to the 30 high-turnover Taiwan stocks at 15m timeframe.

Usage:
  python -m scripts.train_tw_15m_matched
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from scripts.train_tw_daytrade_15m import HIGH_TURNOVER_30_TW
from src.data.data_ingestion import DataIngestionEngine
from src.ml.dataset_builder import HistoricalDatasetBuilder
from src.ml.feature_extractor import FeatureExtractor
from src.ml.win_rate_model import WinRateClassifier

OLD_MODEL_PATH = "models/tw_stock_xgb.json"
MATCHED_MODEL_PATH = "models/tw_15m_matched_xgb.json"


def main():
    print("=" * 84)
    print("  15m XGBoost Training (EXACT same structure & exit rule as 1d tw_stock_xgb)")
    print("=" * 84)

    ing = DataIngestionEngine("data/cache")
    dfs = {}
    for s in HIGH_TURNOVER_30_TW:
        norm = ing.normalize_symbol(s)
        d = ing.load_from_cache(norm, "15m")
        if d is not None and len(d) >= 120:
            dfs[norm] = d
    print(f"Loaded {len(dfs)} stocks from cache | total 15m bars: {sum(len(x) for x in dfs.values()):,}")

    # EXACT same builder & classifier settings as scripts/train_tw_stocks.py (1d)
    builder = HistoricalDatasetBuilder(
        forward_horizon=10,
        sl_atr_mult=1.0,
        tp_atr_mult=1.5,
        exit_same_day=False,
        exit_next_day=False,
    )
    X, y, meta = builder.build_from_multiple(dfs, timeframe="15m")
    split_idx = int(len(X) * 0.75)
    cutoff_ts = pd.Timestamp(meta["timestamp"].iloc[split_idx])

    print(f"Total samples: {len(X):,} | Positive rate: {y.mean():.2%}")
    print(f"Full span:  {meta['timestamp'].iloc[0]} -> {meta['timestamp'].iloc[-1]}")
    print(f"Train span: {meta['timestamp'].iloc[0]} -> {meta['timestamp'].iloc[split_idx - 1]} ({split_idx:,}, pos={y[:split_idx].mean():.2%})")
    print(f"OOS span:   {cutoff_ts} -> {meta['timestamp'].iloc[-1]} ({len(X) - split_idx:,}, pos={y[split_idx:].mean():.2%})")

    new_clf = WinRateClassifier(threshold=0.65, auto_load_default=False)
    metrics = new_clf.train(X, y, chronological_split=True, test_size=0.25)
    new_clf.save(MATCHED_MODEL_PATH)
    print(f"\nSaved {MATCHED_MODEL_PATH}")
    print("Train/Eval metrics (identical structure to 1d):", metrics)

    # Feature importance
    ranked = sorted(
        zip(FeatureExtractor.MODEL_FEATURE_NAMES, new_clf.model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    print("\nTop Feature Importances (gain):")
    for fname, score in ranked:
        print(f"  - {fname:<20}: {score:.4f}")

    # Compare against original 1d model on exact same OOS 15m test set
    X_test = X.iloc[split_idx:][FeatureExtractor.MODEL_FEATURE_NAMES]
    y_test = y[split_idx:]
    print("\n--- Out-of-Sample Classification Comparison (same 15m OOS test set) ---")
    for name, path in [
        ("OLD: 1d model (tw_stock_xgb.json)", OLD_MODEL_PATH),
        ("NEW: 15m matched (tw_15m_matched_xgb.json)", MATCHED_MODEL_PATH),
    ]:
        clf = WinRateClassifier(threshold=0.65, model_path=path, auto_load_default=False)
        p = clf.model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, (p >= 0.5).astype(int))
        f1 = f1_score(y_test, (p >= 0.5).astype(int), zero_division=0)
        auc = roc_auc_score(y_test, p)
        ll = log_loss(y_test, np.clip(p, 1e-6, 1 - 1e-6))
        print(f"\n  [{name}]")
        print(f"    Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC-ROC: {auc:.4f} | LogLoss: {ll:.4f}")
        print(f"    Prob range: min={p.min():.3f}, mean={p.mean():.3f}, p90={np.percentile(p, 90):.3f}, max={p.max():.3f}")
        for thr in [0.40, 0.45, 0.50, 0.55, 0.58, 0.60, 0.65]:
            m = p >= thr
            n = int(m.sum())
            if n > 0:
                print(f"      p >= {thr:.2f} -> n={n:>4d} ({n / len(y_test) * 100:5.1f}%) | Actual WR: {y_test[m].mean() * 100:5.1f}%")
            else:
                print(f"      p >= {thr:.2f} -> n=   0 (  0.0%) | Actual WR:   N/A")
    print("=" * 84)


if __name__ == "__main__":
    main()
