"""
Interactive & CLI Stock Analyzer for Hybrid TPA-Agent (Long + Short + Day-Trade Support).

Examples:
  python analyze_stock.py
  python analyze_stock.py 1303 -t 15m --backtest --day-trade
  python analyze_stock.py 1303 -t 15m --direction short
  python analyze_stock.py 2330 --backtest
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
    direction: str = "AUTO",
    run_backtest: bool = False,
    day_trade: bool = False,
    no_llm: bool = False,
) -> None:
    ingestion = DataIngestionEngine(cache_dir="data/cache")
    norm_symbol = ingestion.normalize_symbol(symbol)

    # Auto-enable day-trade mode on intraday timeframes when backtesting
    is_intraday = timeframe.lower() in ("5m", "15m", "30m", "1h", "60m")
    use_day_trade = day_trade or (is_intraday and run_backtest)

    print("=" * 72)
    print(f"  Hybrid TPA-Agent Analysis: {norm_symbol} ({timeframe}) | Direction: {direction.upper()}")
    print("=" * 72)

    df = ingestion.fetch_ohlcv(symbol=symbol, timeframe=timeframe, limit=750, fallback_to_synthetic=False)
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

    report = pipeline.run(symbol=norm_symbol, timeframe=timeframe, df=df, direction=direction)
    print("\n" + report.markdown_report)

    if run_backtest:
        print("\n" + "=" * 72)
        mode_str = "Day-Trade (SHORT 13:20 Force-Close, Halved Tax 0.15%)" if use_day_trade else "Swing Walk-Forward"
        print(f"  Historical Backtest ({mode_str}): {norm_symbol} ({timeframe})")
        print("=" * 72)
        benchmark = BacktestBenchmark(initial_capital=capital)
        results = benchmark.run_comparative_benchmark(
            df=df,
            symbol=norm_symbol,
            timeframe=timeframe,
            min_win_rate=min_win_rate,
            direction=direction,
            day_trade_mode=use_day_trade,
        )
        header = f"{'Strategy Name':<46} | {'Trades':<6} | {'Win Rate':<8} | {'Avg RR':<8} | {'PF':<6} | {'Max DD':<7} | {'Return':<8}"
        print("\n" + header)
        print("-" * len(header))
        for key in ["ma_crossover", "pure_ml", "hybrid_tpa"]:
            m = results[key]
            print(
                f"{m.strategy_name:<46} | "
                f"{m.total_trades:>6d} | "
                f"{m.win_rate_pct:>6.1f}% | "
                f"{m.avg_risk_reward:>6.2f}:1 | "
                f"{m.profit_factor:>6.2f} | "
                f"{m.max_drawdown_pct:>5.2f}% | "
                f"{m.total_return_pct:>+6.2f}%"
            )
        print("-" * len(header))
        m_tpa = results["hybrid_tpa"]
        if use_day_trade or m_tpa.short_trades > 0 or m_tpa.tax_saved_twd > 0:
            print(
                f"[Hybrid Breakdown] LONG: {m_tpa.long_trades} 筆 | SHORT (13:20 強制平倉): {m_tpa.short_trades} 筆 | "
                f"當沖證交稅減半節省: ${m_tpa.tax_saved_twd:,.2f} TWD"
            )


def main():
    parser = argparse.ArgumentParser(description="Analyze any Taiwan stock, US stock, or crypto ticker.")
    parser.add_argument("symbol", nargs="?", help="Ticker symbol (e.g., 1303, 2330, 2603, 0050, NVDA, BTCUSDT)")
    parser.add_argument("--timeframe", "-t", default="1d", help="Candle timeframe: 1d, 1h, 15m, 5m (default: 1d)")
    parser.add_argument("--capital", "-c", type=float, default=1_000_000.0, help="Account capital (default: 1000000)")
    parser.add_argument("--min-win-rate", "-w", type=float, default=0.58, help="Minimum win rate threshold (default: 0.58)")
    parser.add_argument("--min-rr", "-r", type=float, default=2.0, help="Minimum Risk-to-Reward ratio (default: 2.0)")
    parser.add_argument("--direction", default="AUTO", choices=["AUTO", "LONG", "SHORT", "auto", "long", "short"], help="Trade direction: AUTO, LONG, or SHORT")
    parser.add_argument("--backtest", "-b", action="store_true", help="Also run walk-forward historical backtest")
    parser.add_argument("--day-trade", "-d", action="store_true", help="Enforce day-trade rules (SHORT 13:20 close, halved 0.15% tax)")
    parser.add_argument("--no-llm", action="store_true", help="Disable live LLM API call (rule-based CoT only)")
    args = parser.parse_args()

    symbol = args.symbol
    if not symbol:
        symbol = input("請輸入股票代碼 (例如 1303、2330、2603、0050、NVDA、BTCUSDT): ").strip() or "2330.TW"
        tf_in = input("請輸入週期 [1d / 1h / 15m / 5m] (直接按 Enter 預設 1d): ").strip()
        if tf_in:
            args.timeframe = tf_in
        dir_in = input("請選擇方向 [AUTO / LONG / SHORT] (直接按 Enter 預設 AUTO): ").strip().upper()
        if dir_in in ("AUTO", "LONG", "SHORT"):
            args.direction = dir_in
        bt_in = input("是否順便跑歷史回測對比？[y/N]: ").strip().lower()
        if bt_in == "y":
            args.backtest = True

    run_analysis(
        symbol=symbol,
        timeframe=args.timeframe,
        capital=args.capital,
        min_win_rate=args.min_win_rate,
        min_rr=args.min_rr,
        direction=args.direction.upper(),
        run_backtest=args.backtest,
        day_trade=args.day_trade,
        no_llm=args.no_llm,
    )


if __name__ == "__main__":
    main()
