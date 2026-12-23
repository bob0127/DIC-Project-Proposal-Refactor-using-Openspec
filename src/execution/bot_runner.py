import logging
import time
from datetime import datetime, time as dt_time
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from src.execution.broker_interface import BrokerInterface, ShioajiBrokerStub
from src.execution.discord_notifier import DiscordNotifier
from src.execution.models import ExecutionMode, OrderRequest, PositionSide
from src.execution.paper_broker import PaperBroker
from src.pipeline import HybridTPAAgentPipeline
from src.report.report_interface import StructuredDecisionReport

logger = logging.getLogger(__name__)
TAIPEI_TZ = ZoneInfo("Asia/Taipei")


def is_twse_trading_time(now: Optional[datetime] = None) -> bool:
    """Returns True if `now` falls within TWSE regular hours (Mon-Fri 09:00-13:30 Asia/Taipei)."""
    dt = now or datetime.now(TAIPEI_TZ)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TAIPEI_TZ)
    else:
        dt = dt.astimezone(TAIPEI_TZ)
    if dt.weekday() >= 5:
        return False
    current_t = dt.time()
    return dt_time(9, 0) <= current_t <= dt_time(13, 30)


def build_signal_key(report: StructuredDecisionReport) -> str:
    return f"{report.symbol}|{report.timeframe}|{report.timestamp}|{report.action}"


class TradingBotRunner:
    """
    Orchestrates periodic Taiwan stock scanning, Discord Webhook alerts,
    and simulated execution via PaperBroker (or future Shioaji live broker).
    """

    def __init__(
        self,
        symbols: List[str],
        mode: ExecutionMode = ExecutionMode.PAPER,
        timeframe: str = "15m",
        direction: str = "AUTO",
        pipeline: Optional[HybridTPAAgentPipeline] = None,
        broker: Optional[BrokerInterface] = None,
        notifier: Optional[DiscordNotifier] = None,
    ):
        self.symbols = [s.strip() for s in symbols if s.strip()]
        self.mode = mode
        self.timeframe = timeframe
        self.direction = direction
        self.pipeline = pipeline or HybridTPAAgentPipeline()
        self.notifier = notifier or DiscordNotifier()

        if broker is not None:
            self.broker: Optional[BrokerInterface] = broker
        elif mode == ExecutionMode.PAPER:
            self.broker = PaperBroker()
        elif mode == ExecutionMode.LIVE:
            self.broker = ShioajiBrokerStub()
        else:
            self.broker = None

        # In-memory dedup for notify mode (paper mode persists in SQLite)
        self._seen_signals: set[str] = set()

    def _is_duplicate(self, signal_key: str) -> bool:
        if isinstance(self.broker, PaperBroker):
            return self.broker.has_processed_signal(signal_key)
        return signal_key in self._seen_signals

    def _mark_processed(self, signal_key: str, symbol: str, action: str) -> None:
        if isinstance(self.broker, PaperBroker):
            self.broker.mark_signal_processed(signal_key, symbol, action)
        else:
            self._seen_signals.add(signal_key)

    def _update_open_position_from_market(self, symbol: str) -> None:
        if not isinstance(self.broker, PaperBroker):
            return
        norm_symbol = self.pipeline.ingestion.normalize_symbol(symbol)
        open_symbols = {p.symbol for p in self.broker.get_positions()}
        if norm_symbol not in open_symbols:
            return

        try:
            df = self.pipeline.ingestion.fetch_ohlcv(
                symbol=norm_symbol,
                timeframe=self.timeframe,
                limit=20,
                source="auto",
            )
            if df is None or df.empty:
                return
            last = df.iloc[-1]
            bar_high = float(last["high"])
            bar_low = float(last["low"])
            bar_close = float(last["close"])
            ts = str(last["timestamp"])

            closed, trail_update = self.broker.evaluate_position_bar(
                symbol=norm_symbol,
                bar_high=bar_high,
                bar_low=bar_low,
                bar_close=bar_close,
                timestamp=ts,
            )
            if closed is not None:
                logger.info(
                    "Closed paper position %s (%s) net_pnl=%.2f",
                    closed.symbol,
                    closed.exit_reason,
                    closed.net_pnl,
                )
                self.notifier.send_trade_closed(closed)
            elif trail_update is not None:
                self.notifier.send_trailing_update(
                    pos=trail_update["position"],
                    old_sl=float(trail_update["old_sl"]),
                    new_sl=float(trail_update["new_sl"]),
                    stage=str(trail_update["stage"]),
                )
        except Exception as exc:
            logger.warning("Failed updating open position %s: %s", norm_symbol, exc)

    def run_once(self) -> Dict[str, object]:
        """Executes a single scan pass across all watchlist symbols."""
        summary: Dict[str, object] = {
            "timestamp": datetime.now(TAIPEI_TZ).isoformat(timespec="seconds"),
            "mode": self.mode.value,
            "scanned": 0,
            "approved": 0,
            "notified": 0,
            "orders_filled": 0,
            "orders_rejected": 0,
            "errors": [],
        }

        for raw_symbol in self.symbols:
            try:
                summary["scanned"] = int(summary["scanned"]) + 1
                self._update_open_position_from_market(raw_symbol)

                report = self.pipeline.run(
                    symbol=raw_symbol,
                    timeframe=self.timeframe,
                    direction=self.direction,
                )

                if report.status != "APPROVED":
                    logger.info("[%s] %s -> %s", report.symbol, self.timeframe, report.status)
                    continue

                summary["approved"] = int(summary["approved"]) + 1
                signal_key = build_signal_key(report)
                if self._is_duplicate(signal_key):
                    logger.info("Duplicate signal skipped: %s", signal_key)
                    continue

                order_result = None
                if self.mode in (ExecutionMode.PAPER, ExecutionMode.LIVE) and self.broker is not None:
                    side = PositionSide.SHORT if report.action.upper() == "SHORT" else PositionSide.LONG
                    atr_est = (
                        report.trailing_stop_distance / 1.2
                        if report.trailing_stop_distance > 0
                        else abs(report.entry_price - report.stop_loss)
                    )
                    req = OrderRequest(
                        symbol=report.symbol,
                        side=side,
                        quantity=int(report.risk_control.position_sizing_units),
                        price=report.entry_price,
                        stop_loss=report.stop_loss,
                        take_profit=report.take_profit,
                        atr=atr_est,
                        timestamp=report.timestamp,
                        signal_key=signal_key,
                    )
                    order_result = self.broker.place_order(req)
                    if order_result.success:
                        summary["orders_filled"] = int(summary["orders_filled"]) + 1
                    else:
                        summary["orders_rejected"] = int(summary["orders_rejected"]) + 1

                self.notifier.send_signal(
                    report=report,
                    mode=self.mode.value,
                    order_result=order_result,
                )
                self._mark_processed(signal_key, report.symbol, report.action)
                summary["notified"] = int(summary["notified"]) + 1

            except Exception as exc:
                msg = f"{raw_symbol}: {exc}"
                logger.error("Scan error on %s", msg)
                errors = summary["errors"]
                assert isinstance(errors, list)
                errors.append(msg)

        return summary

    def send_daily_summary(self) -> None:
        if self.broker is None:
            return
        date_str = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d")
        acct = self.broker.get_account_summary(date_str=date_str)
        self.notifier.send_daily_summary(acct, date_str)

    def run_loop(
        self,
        interval_seconds: int = 900,
        allow_outside_hours: bool = False,
    ) -> None:
        """
        Continuously monitors the watchlist during TWSE trading hours.
        Sends a daily summary after market close (13:30 Asia/Taipei).
        """
        logger.info(
            "Starting TradingBotRunner mode=%s timeframe=%s symbols=%s interval=%ss",
            self.mode.value,
            self.timeframe,
            ",".join(self.symbols),
            interval_seconds,
        )
        summary_sent_date: Optional[str] = None

        while True:
            now = datetime.now(TAIPEI_TZ)
            today_str = now.strftime("%Y-%m-%d")

            if allow_outside_hours or is_twse_trading_time(now):
                result = self.run_once()
                logger.info("Scan cycle complete: %s", result)
                time.sleep(interval_seconds)
            else:
                # Send daily summary once after 13:30 on weekdays
                if now.weekday() < 5 and now.time() > dt_time(13, 30) and summary_sent_date != today_str:
                    self.send_daily_summary()
                    summary_sent_date = today_str
                logger.info("Outside TWSE trading hours (%s). Sleeping 60s...", now.strftime("%H:%M"))
                time.sleep(60)
