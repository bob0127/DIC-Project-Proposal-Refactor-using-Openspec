"""
Comprehensive End-to-End Demonstration and Benchmark Script for Hybrid TPA-Agent
1. Full 4-tier pipeline execution on real Taiwan Stock K-lines (2330.TW TSMC, 0050.TW)
2. Comparative Strategy Backtest Benchmark on real historical data
"""
from src.data.data_ingestion import DataIngestionEngine
from src.evaluation.backtester import BacktestBenchmark
from src.pipeline import HybridTPAAgentPipeline


def main():
    print("=" * 72)
    print("  HYBRID TECHNICAL & PRICE ACTION AGENT (HYBRID TPA-AGENT)")
    print("  Taiwan Stock Real K-Line Pipeline & Benchmark Report")
    print("=" * 72)

    ingestion = DataIngestionEngine(cache_dir="data/cache")

    # -------------------------------------------------------------
    # PART 1: Live Decision Pipeline on Real Taiwan Stocks
    # -------------------------------------------------------------
    pipeline = HybridTPAAgentPipeline(
        swing_window=4,
        impulse_threshold_mult=1.3,
        min_win_rate=0.65,
        min_rr_ratio=2.0,
        account_balance=1000000.0,  # 1,000,000 TWD
        risk_pct_per_trade=0.015,
    )

    model_status = "Real TW-Stock XGBoost (models/tw_stock_xgb.json)" if pipeline.classifier.is_real_trained else "Walk-forward Auto-Trained"
    llm_client = pipeline.agent.llm_client
    llm_status = (
        f"Real LLM API ({llm_client.provider} / {llm_client.model})"
        if llm_client.is_configured
        else "Rule-Based CoT Fallback (copy .env.example to .env and add API key for live LLM)"
    )
    print(f"\n>>> [Model Status]     {model_status}")
    print(f">>> [Reasoning Status] {llm_status}")

    for sym in ["2330.TW", "0050.TW"]:
        print(f"\n>>> [PART 1] Running Decision Pipeline for {sym} (1d)...")
        df = ingestion.fetch_ohlcv(symbol=sym, timeframe="1d", limit=300)
        report = pipeline.run(symbol=sym, timeframe="1d", df=df)
        print("\n" + report.markdown_report)

    # -------------------------------------------------------------
    # PART 2: Comparative Backtesting Evaluation on Real 2330.TW
    # -------------------------------------------------------------
    print("\n" + "=" * 72)
    print(">>> [PART 2] Real Historical Benchmark Evaluation: 2330.TW (3 Years Daily)")
    print("=" * 72)

    df_2330 = ingestion.fetch_ohlcv(symbol="2330.TW", timeframe="1d", limit=750)
    benchmark = BacktestBenchmark(initial_capital=1000000.0)
    results = benchmark.run_comparative_benchmark(
        df=df_2330, symbol="2330.TW", timeframe="1d", min_win_rate=0.58
    )

    header = f"{'Strategy Name':<44} | {'Trades':<6} | {'Win Rate':<8} | {'Avg RR':<8} | {'Profit Fac':<10} | {'Max DD':<8} | {'Return':<8}"
    print("\n" + header)
    print("-" * len(header))

    for key in ["ma_crossover", "pure_ml", "hybrid_tpa"]:
        m = results[key]
        print(
            f"{m.strategy_name:<44} | "
            f"{m.total_trades:>6d} | "
            f"{m.win_rate_pct:>6.1f}% | "
            f"{m.avg_risk_reward:>6.2f}:1 | "
            f"{m.profit_factor:>10.2f} | "
            f"{m.max_drawdown_pct:>6.2f}% | "
            f"{m.total_return_pct:>+6.2f}%"
        )

    print("-" * len(header))
    print("=" * 72)


if __name__ == "__main__":
    main()
