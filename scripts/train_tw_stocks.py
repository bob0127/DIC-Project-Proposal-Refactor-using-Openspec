"""
Fetch real historical K-line data for major Taiwan stocks (TWSE) via Yahoo Finance,
cache them to data/cache/, build a zero-lookahead Triple-Barrier labeled dataset,
and train + evaluate the XGBoost Win-Rate Classifier.
"""
from src.data.data_ingestion import DataIngestionEngine
from src.ml.dataset_builder import HistoricalDatasetBuilder
from src.ml.win_rate_model import WinRateClassifier

TW_UNIVERSE = {
    "2330.TW": "TSMC (台積電)",
    "2317.TW": "Hon Hai (鴻海)",
    "2454.TW": "MediaTek (聯發科)",
    "2303.TW": "UMC (聯電)",
    "0050.TW": "Yuanta Taiwan 50 (元大台灣50)",
    "2881.TW": "Fubon Financial (富邦金)",
    "2412.TW": "Chunghwa Telecom (中華電)",
    "3711.TW": "ASE Technology (日月光投控)",
}


def main():
    print("=" * 68)
    print("  Taiwan Stock Real Historical K-Line Ingestion & XGBoost Training")
    print("=" * 68)

    ingestion = DataIngestionEngine(cache_dir="data/cache")
    symbol_dfs = {}

    print("\n[1/3] Fetching 3-year daily K-lines for Taiwan Stock Universe...")
    for sym, name in TW_UNIVERSE.items():
        df = ingestion.fetch_ohlcv(
            symbol=sym, timeframe="1d", limit=1000, period="3y", use_cache=True, fallback_to_synthetic=False
        )
        symbol_dfs[sym] = df
        print(
            f"  - {sym:<8} ({name}): {len(df)} bars | "
            f"{df['timestamp'].iloc[0].strftime('%Y-%m-%d')} -> {df['timestamp'].iloc[-1].strftime('%Y-%m-%d')} | "
            f"Last Close: {df['close'].iloc[-1]:,.2f} TWD"
        )

    # Also cache 1h intraday data for 2330.TW and 0050.TW
    for sym in ["2330.TW", "0050.TW"]:
        df_1h = ingestion.fetch_ohlcv(
            symbol=sym, timeframe="1h", limit=500, period="60d", use_cache=True, fallback_to_synthetic=False
        )
        print(f"  - {sym:<8} (1h Intraday): {len(df_1h)} bars ready.")

    print("\n[2/3] Building zero-lookahead Triple-Barrier labeled dataset...")
    builder = HistoricalDatasetBuilder(forward_horizon=10, sl_atr_mult=1.0, tp_atr_mult=1.5)
    X, y, meta = builder.build_from_multiple(symbol_dfs, timeframe="1d")
    print(f"  Total labeled samples: {len(X)}")
    print(f"  Positive (Bounce/TP Hit) rate: {y.mean():.2%}")
    print(f"  Date span: {meta['timestamp'].iloc[0].strftime('%Y-%m-%d')} -> {meta['timestamp'].iloc[-1].strftime('%Y-%m-%d')}")

    print("\n[3/3] Training XGBoost on chronological split (75% past / 25% out-of-time)...")
    classifier = WinRateClassifier(threshold=0.65, auto_load_default=False)
    metrics = classifier.train(X, y, chronological_split=True, test_size=0.25)
    model_path = "models/tw_stock_xgb.json"
    classifier.save(model_path)

    print("  Out-of-Sample Evaluation Metrics:")
    print(f"    - Train Samples: {metrics['train_samples']} | Test Samples: {metrics['test_samples']}")
    print(f"    - Accuracy:      {metrics['accuracy']:.4f}")
    print(f"    - F1 Score:      {metrics['f1']:.4f}")
    print(f"    - AUC-ROC:       {metrics['auc_roc']:.4f}")
    print(f"  Saved trained model to: {model_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
