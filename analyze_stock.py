"""
Interactive & CLI Stock Analyzer for Hybrid TPA-Agent.

Examples:
  # Interactive mode (prompts you to type any stock code)
  python analyze_stock.py

  # Direct CLI mode
  python analyze_stock.py 2330
  python analyze_stock.py 2603 --timeframe 1d --backtest
  python analyze_stock.py 00878 --min-win-rate 0.58
  python analyze_stock.py NVDA --capital 10000
"""
import argparse
from src.data.data_ingestion import DataIngestionEngine
from src.evaluation.backtester import BacktestBenchmark
from src.pipeline import HybridTPAAgentPipeline


def run_analysis(
    symbol: str,
    timeframe: str = "1d",
    capital: float = 1_000_000.0,
    min_win_rate: float = 0.58,
    min_rr: float = 2.0,
    run_backtest: bool = False,
    no_llm: bool = False,
) -> None:
    ingestion = DataIngestionEngine(cache_dir="data/cache")
    norm_symbol = ingestion.normalize_symbol(symbol)

    print("=" * 72)
    print(f"  Hybrid TPA-Agent Analysis: {norm_symbol} ({timeframe})")
    print("=" * 72)

    df = ingestion.fetch_ohlcv(symbol=norm_symbol, timeframe=timeframe, limit=750)
    print(
        f"[Data] Loaded {len(df)} bars | Range: {df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]} | "
        f"Latest Close: {df['close'].iloc[-1]:,.2f}"
    )

    pipeline = HybridTPAAgentPipeline(
        swing_window=4,
        impulse_threshold_mult=1.3,
        min_win_rate=min_win_rate,
        min_rr_ratio=min_rr,
        account_balance=capital,
        risk_pct_per_trade=0.015,
        use_llm=not no_llm,
    )

    report = pipeline.run(symbol=norm_symbol, timeframe=timeframe, df=df)
    print("\n" + report.markdown_report)

    if run_backtest:
        print("\n" + "=" * 72)
        print(f"  Walk-Forward Historical Backtest: {norm_symbol} ({timeframe})")
        print("=" * 72)
        benchmark = BacktestBenchmark(initial_capital=capital)
        results = benchmark.run_comparative_benchmark(
            df=df, symbol=norm_symbol, timeframe=timeframe, min_win_rate=min_win_rate
        )
        header = f"{'Strategy Name':<44} | {'Trades':<6} | {'Win Rate':<8} | {'Avg RR':<8} | {'PF':<6} | {'Max DD':<7} | {'Return':<8}"
        print("\n" + header)
        print("-" * len(header))
        for key in ["ma_crossover", "pure_ml", "hybrid_tpa"]:
            m = results[key]
            print(
                f"{m.strategy_name:<44} | "
                f"{m.total_trades:>6d} | "
                f"{m.win_rate_pct:>6.1f}% | "
                f"{m.avg_risk_reward:>6.2f}:1 | "
                f"{m.profit_factor:>6.2f} | "
                f"{m.max_drawdown_pct:>5.2f}% | "
                f"{m.total_return_pct:>+6.2f}%"
            )
        print("-" * len(header))


def main():
    parser = argparse.ArgumentParser(description="Analyze any Taiwan stock, US stock, or crypto ticker.")
    parser.add_argument("symbol", nargs="?", help="Ticker symbol (e.g., 2330, 2603, 0050, 6488.TWO, NVDA, BTCUSDT)")
    parser.add_argument("--timeframe", "-t", default="1d", help="Candle timeframe: 1d, 1h, 15m, 1wk (default: 1d)")
    parser.add_argument("--capital", "-c", type=float, default=1_000_000.0, help="Account capital (default: 1000000)")
    parser.add_argument("--min-win-rate", "-w", type=float, default=0.58, help="Minimum win rate threshold (default: 0.58)")
    parser.add_argument("--min-rr", "-r", type=float, default=2.0, help="Minimum Risk-to-Reward ratio (default: 2.0)")
    parser.add_argument("--backtest", "-b", action="store_true", help="Also run walk-forward historical backtest")
    parser.add_argument("--no-llm", action="store_true", help="Disable live LLM API call (rule-based CoT only)")
    args = parser.parse_args()

    symbol = args.symbol
    if not symbol:
        symbol = input("請輸入股票代碼 (例如 2330、2603、0050、6488、NVDA、BTCUSDT): ").strip()
        if not symbol:
            print("未輸入代碼，預設使用 2330.TW。")
            symbol = "2330.TW"
        tf_in = input("請輸入週期 [1d / 1h / 15m] (直接按 Enter 預設 1d): ").strip()
        if tf_in:
            args.timeframe = tf_in
        bt_in = input("是否順便跑歷史回測對比？[y/N]: ").strip().lower()
        if bt_in == "y":
            args.backtest = True

    run_analysis(
        symbol=symbol,
        timeframe=args.timeframe,
        capital=args.capital,
        min_win_rate=args.min_win_rate,
        min_rr=args.min_rr,
        run_backtest=args.backtest,
        no_llm=args.no_llm,
    )


if __name__ == "__main__":
    main()
