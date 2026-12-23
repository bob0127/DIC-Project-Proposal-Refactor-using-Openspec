"""
CLI runner for Hybrid TPA-Agent Taiwan Stock Trading Bot.

Examples:
    # 1. Test Discord Webhook connection
    python run_bot.py --test-discord

    # 2. Run a single notify-only scan (no simulated orders)
    python run_bot.py --mode notify --symbols 2330,2317,2603 --once

    # 3. Run a single paper-trading scan (SQLite virtual account + Discord alerts)
    python run_bot.py --mode paper --symbols 2330,2317,2603,2891,2303 --once

    # 4. Run continuously during TWSE market hours (09:00-13:30 Asia/Taipei)
    python run_bot.py --mode paper --interval 900 --loop

    # 5. View current paper trading account & open positions
    python run_bot.py --status
"""

import argparse
import logging
import os
from typing import List

from src.agent.llm_client import load_dotenv_file
from src.execution import (
    DiscordNotifier,
    ExecutionMode,
    KillSwitchConfig,
    LiveBrokerNotConfiguredError,
    PaperBroker,
    ShioajiBrokerStub,
    TradingBotRunner,
)
from src.pipeline import HybridTPAAgentPipeline

DEFAULT_SYMBOLS = "2330,2317,2603,2891,2303"


def parse_symbols(raw: str) -> List[str]:
    return [s.strip() for s in raw.split(",") if s.strip()]


def print_status(broker: PaperBroker) -> None:
    summary = broker.get_account_summary()
    positions = broker.get_positions()
    print("=" * 60)
    print(f"Paper Trading Account ({broker.db_path})")
    print("-" * 60)
    print(f"Initial Capital : ${summary.initial_capital:,.2f} TWD")
    print(f"Cash Balance    : ${summary.cash_balance:,.2f} TWD")
    print(f"Total Equity    : ${summary.equity:,.2f} TWD")
    print(f"Unrealized PnL  : {summary.unrealized_pnl:+,.2f} TWD")
    print(f"Realized Today  : {summary.realized_pnl_today:+,.2f} TWD")
    print(f"Realized Total  : {summary.realized_pnl_total:+,.2f} TWD")
    print(
        f"Closed Trades   : {summary.closed_trade_count} "
        f"(Wins: {summary.win_count}, Win Rate: {summary.win_rate * 100:.1f}%)"
    )
    print("-" * 60)
    if not positions:
        print("Open Positions  : (none)")
    else:
        print(f"Open Positions  : {len(positions)}")
        for p in positions:
            print(
                f"  - {p.symbol} [{p.side.value}] {p.quantity:,} shares "
                f"@ {p.entry_price:.2f} | SL={p.current_sl:.2f} | TP={p.take_profit:.2f} "
                f"| U-PnL={p.unrealized_pnl:+,.0f}"
            )
    print("=" * 60)


def main() -> None:
    load_dotenv_file()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Hybrid TPA-Agent 台股自動通知與模擬下單機器人 (Discord Webhook)"
    )
    parser.add_argument(
        "--mode",
        choices=["notify", "paper", "live"],
        default=os.getenv("EXECUTION_MODE", "paper"),
        help="執行模式: notify (僅通知) | paper (模擬下單) | live (預留真實券商API)",
    )
    parser.add_argument(
        "--symbols",
        default=os.getenv("BOT_SYMBOLS", DEFAULT_SYMBOLS),
        help="監控台股代碼，以逗號分隔 (預設: 2330,2317,2603,2891,2303)",
    )
    parser.add_argument(
        "--timeframe",
        default=os.getenv("BOT_TIMEFRAME", "15m"),
        help="分析 K 線週期 (預設: 15m)",
    )
    parser.add_argument(
        "--direction",
        choices=["AUTO", "LONG", "SHORT"],
        default="AUTO",
        help="交易方向 (預設: AUTO)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=float(os.getenv("BOT_INITIAL_CAPITAL", "1000000")),
        help="模擬帳戶初始資金 TWD (預設: 1000000)",
    )
    parser.add_argument(
        "--db",
        default=os.getenv("PAPER_DB_PATH", "data/paper_trading.db"),
        help="模擬交易 SQLite 資料庫路徑",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=int(os.getenv("BOT_MAX_OPEN_POSITIONS", "3")),
        help="最大同時持倉數熔斷上限 (預設: 3)",
    )
    parser.add_argument(
        "--max-daily-loss-pct",
        type=float,
        default=float(os.getenv("BOT_MAX_DAILY_LOSS_PCT", "0.03")),
        help="單日最大虧損熔斷比例 (預設: 0.03 即 3%%)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=900,
        help="loop 模式掃描間隔秒數 (預設: 900 即 15 分鐘)",
    )
    parser.add_argument(
        "--min-win-rate",
        type=float,
        default=0.58,
        help="ML 勝率門檻 (預設: 0.58)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="停用 Live LLM 推理，僅使用確定性護欄與規則降級",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="只執行一次掃描後結束",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="在台股盤中時段持續排程掃描",
    )
    parser.add_argument(
        "--allow-outside-hours",
        action="store_true",
        help="loop 模式下允許在非台股盤中時段也執行掃描 (測試用)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="檢視目前模擬帳戶餘額與持倉",
    )
    parser.add_argument(
        "--test-discord",
        action="store_true",
        help="發送一則測試訊息確認 Discord Webhook 連線正常",
    )

    args = parser.parse_args()
    notifier = DiscordNotifier()

    if args.test_discord:
        if not notifier.enabled:
            print("[WARN] 尚未設定 DISCORD_WEBHOOK_URL，請先在 .env 中填入 Webhook 網址。")
            return
        ok = notifier.send_test()
        print("Discord Webhook 測試成功！" if ok else "Discord Webhook 測試失敗，請檢查網址。")
        return

    kill_switch = KillSwitchConfig(
        max_open_positions=args.max_positions,
        max_daily_loss_pct=args.max_daily_loss_pct,
    )

    if args.status:
        print_status(
            PaperBroker(
                db_path=args.db,
                initial_capital=args.capital,
                kill_switch=kill_switch,
            )
        )
        return

    mode = ExecutionMode(args.mode)
    if mode == ExecutionMode.LIVE:
        try:
            ShioajiBrokerStub().get_positions()
        except LiveBrokerNotConfiguredError as exc:
            print(f"[ERROR] {exc}")
            return

    pipeline = HybridTPAAgentPipeline(
        min_win_rate=args.min_win_rate,
        account_balance=args.capital,
        use_llm=not args.no_llm,
    )
    broker = (
        PaperBroker(
            db_path=args.db,
            initial_capital=args.capital,
            kill_switch=kill_switch,
        )
        if mode == ExecutionMode.PAPER
        else None
    )

    runner = TradingBotRunner(
        symbols=parse_symbols(args.symbols),
        mode=mode,
        timeframe=args.timeframe,
        direction=args.direction,
        pipeline=pipeline,
        broker=broker,
        notifier=notifier,
    )

    if args.loop:
        runner.run_loop(
            interval_seconds=args.interval,
            allow_outside_hours=args.allow_outside_hours,
        )
    else:
        result = runner.run_once()
        print("Scan Summary:", result)
        if isinstance(broker, PaperBroker):
            print_status(broker)


if __name__ == "__main__":
    main()
