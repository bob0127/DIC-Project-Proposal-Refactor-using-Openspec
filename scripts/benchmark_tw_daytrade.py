"""
Multi-Stock High-Volume / High-Turnover Taiwan Stock Benchmark
Compares SMA 9/21 Crossover, Pure ML, and Hybrid TPA-Agent (Bidirectional + 13:20 Short Close + Trailing TP + Halved Tax).

Examples:
  python -m scripts.benchmark_tw_daytrade
  python -m scripts.benchmark_tw_daytrade --symbols 1802 2409 3481 1815 3105
  python -m scripts.benchmark_tw_daytrade --symbols 1802 2409 3481 1815 3105 --timeframe 1d
"""
import argparse
from typing import Dict, List
import numpy as np
from src.data.data_ingestion import DataIngestionEngine
from src.evaluation.backtester import BacktestBenchmark
from src.pipeline import HybridTPAAgentPipeline

DEFAULT_HIGH_TURNOVER_TW = ["2330.TW", "2317.TW", "2303.TW", "2603.TW", "1303.TW", "3231.TW", "2891.TW"]


def run_multi_stock(symbols: List[str], timeframe: str = "15m", day_trade: bool = True):
    print("=" * 98)
    print(f"  Multi-Stock Taiwan Benchmark ({timeframe}) | Day-Trade Mode: {day_trade}")
    print("  Capital: 1,000,000 TWD | SHORT Force-Close: 13:20 | Trailing TP: 1.0R BE + 1.2x ATR")
    print("=" * 98)

    ingestion = DataIngestionEngine(cache_dir="data/cache")
    benchmark = BacktestBenchmark(initial_capital=1_000_000.0)
    pipeline = HybridTPAAgentPipeline(
        min_win_rate=0.58,
        min_rr_ratio=2.0,
        account_balance=1_000_000.0,
        use_llm=False,
    )

    agg: Dict[str, list] = {"ma": [], "ml": [], "tpa": []}
    latest_summaries = []

    header = (
        f"{'Ticker':<18} | {'Strategy':<22} | {'Trades':>6} | {'WR':>6} | "
        f"{'Avg RR':>7} | {'PF':>5} | {'Max DD':>7} | {'Return':>8} | {'L/S':>5} | {'TaxSaved':>9}"
    )
    print("\n" + header)
    print("-" * len(header))

    for raw_sym in symbols:
        try:
            df = ingestion.fetch_ohlcv(
                symbol=raw_sym, timeframe=timeframe, limit=500, use_cache=True, fallback_to_synthetic=False
            )
            # Determine actual resolved ticker (.TW vs .TWO) from cache or normalize
            norm_sym = ingestion.normalize_symbol(raw_sym)
            if not ingestion.load_from_cache(norm_sym, timeframe) is not None and norm_sym.endswith(".TW"):
                otc_sym = norm_sym[:-3] + ".TWO"
                if ingestion.load_from_cache(otc_sym, timeframe) is not None:
                    norm_sym = otc_sym

            if len(df) < 150:
                print(f"{norm_sym} skipped (only {len(df)} bars)")
                continue

            # Latest bar signal & ideal entry
            rep = pipeline.run(symbol=norm_sym, timeframe=timeframe, df=df, direction="AUTO")
            latest_summaries.append((norm_sym, rep))

            res = benchmark.run_comparative_benchmark(
                df=df,
                symbol=norm_sym,
                timeframe=timeframe,
                min_win_rate=0.58,
                direction="AUTO",
                day_trade_mode=day_trade,
            )

            m_ma, m_ml, m_tpa = res["ma_crossover"], res["pure_ml"], res["hybrid_tpa"]
            agg["ma"].append(m_ma)
            agg["ml"].append(m_ml)
            agg["tpa"].append(m_tpa)

            label = f"{norm_sym} ({len(df)})"
            for tag, m in [("SMA 9/21", m_ma), ("Pure ML", m_ml), ("Hybrid TPA-Agent", m_tpa)]:
                ls_str = f"{m.long_trades}/{m.short_trades}" if tag == "Hybrid TPA-Agent" else "-"
                tax_str = f"${m.tax_saved_twd:,.0f}" if tag == "Hybrid TPA-Agent" else "-"
                print(
                    f"{label if tag == 'SMA 9/21' else '':<18} | "
                    f"{tag:<22} | "
                    f"{m.total_trades:>6d} | "
                    f"{m.win_rate_pct:>5.1f}% | "
                    f"{m.avg_risk_reward:>5.2f}:1 | "
                    f"{m.profit_factor:>5.2f} | "
                    f"{m.max_drawdown_pct:>6.2f}% | "
                    f"{m.total_return_pct:>+7.2f}% | "
                    f"{ls_str:>5} | "
                    f"{tax_str:>9}"
                )
            print("-" * len(header))
        except Exception as e:
            print(f"{raw_sym} error: {e}")

    print("\n" + "=" * 98)
    print(f"  AGGREGATE SUMMARY ({len(agg['tpa'])} STOCKS, {timeframe})")
    print("=" * 98)
    for key, title in [("ma", "1. SMA 9/21 Crossover"), ("ml", "2. Pure ML (Fixed 1.5 RR)"), ("tpa", "3. Hybrid TPA-Agent (Trailing TP)")]:
        items = agg[key]
        if not items:
            continue
        tot_trades = sum(x.total_trades for x in items)
        valid_wr = [x.win_rate_pct for x in items if x.total_trades > 0]
        valid_rr = [x.avg_risk_reward for x in items if x.total_trades > 0]
        valid_pf = [x.profit_factor for x in items if x.total_trades > 0]
        avg_wr = float(np.mean(valid_wr)) if valid_wr else 0.0
        avg_rr = float(np.mean(valid_rr)) if valid_rr else 0.0
        avg_pf = float(np.mean(valid_pf)) if valid_pf else 0.0
        avg_dd = float(np.mean([x.max_drawdown_pct for x in items]))
        avg_ret = float(np.mean([x.total_return_pct for x in items]))
        tot_ret = float(sum(x.total_return_pct for x in items))
        extra = ""
        if key == "tpa":
            tot_l = sum(x.long_trades for x in items)
            tot_s = sum(x.short_trades for x in items)
            tot_tax = sum(x.tax_saved_twd for x in items)
            extra = f" | Total LONG: {tot_l}, SHORT: {tot_s} | Total Tax Saved: ${tot_tax:,.2f} TWD"
        print(
            f"{title:<35} -> Trades: {tot_trades:>3d} | Avg WR: {avg_wr:>5.1f}% | "
            f"Avg RR: {avg_rr:>4.2f}:1 | Avg PF: {avg_pf:>4.2f} | Avg DD: {avg_dd:>5.2f}% | "
            f"Avg Return: {avg_ret:>+6.2f}% (Sum: {tot_ret:>+6.2f}%){extra}"
        )

    print("\n" + "=" * 98)
    print("  LATEST BAR SIGNAL & IDEAL ENTRY PLAN")
    print("=" * 98)
    for sym, rep in latest_summaries:
        print(
            f"- {sym:<10} | Close: ${rep.entry_price:>8,.2f} | Status: {rep.status:<13} | "
            f"WinProb: {rep.ml_win_probability:>5.1%} | Ideal Entry: ${rep.ideal_entry_price:>8,.2f} "
            f"(SL: ${rep.ideal_stop_loss:,.2f}, TP: ${rep.ideal_take_profit:,.2f}, RR: {rep.ideal_risk_reward_ratio:.2f}:1)"
        )
    print("=" * 98)


def main():
    parser = argparse.ArgumentParser(description="Multi-stock Taiwan benchmark.")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_HIGH_TURNOVER_TW, help="Stock tickers")
    parser.add_argument("--timeframe", "-t", default="15m", help="Timeframe (15m, 1h, 1d)")
    parser.add_argument("--no-day-trade", action="store_true", help="Disable day-trade 13:20 close mode")
    args = parser.parse_args()
    is_intraday = args.timeframe.lower() in ("5m", "15m", "30m", "1h", "60m")
    run_multi_stock(args.symbols, timeframe=args.timeframe, day_trade=(not args.no_day_trade and is_intraday))


if __name__ == "__main__":
    main()
