import os
import tempfile
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from src.execution import (
    DiscordNotifier,
    ExecutionMode,
    KillSwitchConfig,
    LiveBrokerNotConfiguredError,
    OrderRequest,
    PaperBroker,
    PositionSide,
    ShioajiBrokerStub,
    TradingBotRunner,
    is_twse_trading_time,
    round_tw_quantity,
)
from src.report.report_interface import RiskControlSummary, StructuredDecisionReport


def _make_approved_report(
    symbol: str = "2330.TW",
    action: str = "LONG",
    price: float = 100.0,
    sl: float = 95.0,
    tp: float = 112.0,
    timestamp: str = "2026-12-21T10:15:00+08:00",
    units: float = 2000.0,
) -> StructuredDecisionReport:
    return StructuredDecisionReport(
        status="APPROVED",
        timestamp=timestamp,
        symbol=symbol,
        timeframe="15m",
        action=action,
        entry_price=price,
        stop_loss=sl,
        take_profit=tp,
        risk_reward_ratio=2.4,
        ml_win_probability=0.68,
        reasoning_evidence=["需求區回測獲得支撐", "量價結構偏多"],
        risk_control=RiskControlSummary(
            max_capital_risk_pct=1.5,
            position_sizing_units=units,
            risk_capital_usd=15000.0,
        ),
        reasoning_mode="rule_fallback",
        breakeven_price=105.0,
        trailing_activation_price=107.5,
        trailing_stop_distance=3.0,
        markdown_report="# Report",
    )


class TestExecutionBot(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "paper_test.db")
        self.broker = PaperBroker(
            db_path=self.db_path,
            initial_capital=1_000_000.0,
            kill_switch=KillSwitchConfig(max_open_positions=2, max_daily_loss_pct=0.03),
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_round_tw_quantity(self) -> None:
        self.assertEqual(round_tw_quantity(2450), 2000)
        self.assertEqual(round_tw_quantity(1000), 1000)
        self.assertEqual(round_tw_quantity(350, allow_odd_lot=True), 350)
        self.assertEqual(round_tw_quantity(350, allow_odd_lot=False), 0)
        self.assertEqual(round_tw_quantity(0), 0)

    def test_paper_order_trailing_stop_and_day_trade_tax(self) -> None:
        req = OrderRequest(
            symbol="2330.TW",
            side=PositionSide.LONG,
            quantity=1500,  # rounded to 1000 shares
            price=100.0,
            stop_loss=95.0,
            take_profit=120.0,
            atr=2.0,
            timestamp="2026-12-21T09:30:00+08:00",
        )
        res = self.broker.place_order(req)
        self.assertTrue(res.success)
        self.assertEqual(res.filled_quantity, 1000)

        # Reload broker from disk to verify SQLite persistence
        reloaded = PaperBroker(db_path=self.db_path, initial_capital=1_000_000.0)
        positions = reloaded.get_positions()
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0].symbol, "2330.TW")

        # Hit +1.0R -> breakeven lock
        closed, upd = reloaded.evaluate_position_bar(
            "2330.TW", bar_high=106.0, bar_low=101.0, bar_close=105.0,
            timestamp="2026-12-21T10:00:00+08:00",
        )
        self.assertIsNone(closed)
        self.assertIsNotNone(upd)
        self.assertGreater(upd["new_sl"], 100.0)

        # Hit +1.5R (110.0) -> ATR trailing activation (110 - 1.2 * 2 = 107.6)
        closed, upd = reloaded.evaluate_position_bar(
            "2330.TW", bar_high=110.0, bar_low=106.0, bar_close=109.0,
            timestamp="2026-12-21T10:30:00+08:00",
        )
        self.assertIsNone(closed)
        self.assertIsNotNone(upd)
        self.assertAlmostEqual(upd["new_sl"], 107.6, places=2)

        # Pull back and hit trailing stop on same day -> day-trade tax 0.15%
        closed, _ = reloaded.evaluate_position_bar(
            "2330.TW", bar_high=109.0, bar_low=107.0, bar_close=107.2,
            timestamp="2026-12-21T11:00:00+08:00",
        )
        self.assertIsNotNone(closed)
        self.assertTrue(closed.is_day_trade)
        self.assertEqual(closed.exit_reason, "TRAILING_STOP")
        self.assertAlmostEqual(closed.securities_tax, round(107.6 * 1000 * 0.0015, 2), places=2)

    def test_short_force_close_1320(self) -> None:
        res = self.broker.place_order(
            OrderRequest(
                symbol="2891.TW",
                side=PositionSide.SHORT,
                quantity=2000,
                price=40.0,
                stop_loss=42.0,
                take_profit=35.0,
                atr=1.0,
                timestamp="2026-12-21T10:00:00+08:00",
            )
        )
        self.assertTrue(res.success)

        closed, _ = self.broker.evaluate_position_bar(
            "2891.TW", bar_high=39.5, bar_low=39.0, bar_close=39.2,
            timestamp="2026-12-21T13:20:00+08:00",
        )
        self.assertIsNotNone(closed)
        self.assertEqual(closed.exit_reason, "FORCE_CLOSE_1320")
        self.assertEqual(closed.exit_price, 39.2)

    def test_kill_switch_max_positions(self) -> None:
        for idx, sym in enumerate(["2330.TW", "2317.TW", "2603.TW"]):
            res = self.broker.place_order(
                OrderRequest(
                    symbol=sym,
                    side=PositionSide.LONG,
                    quantity=1000,
                    price=50.0,
                    stop_loss=47.0,
                    take_profit=58.0,
                    timestamp="2026-12-21T09:30:00+08:00",
                )
            )
            if idx < 2:
                self.assertTrue(res.success)
            else:
                self.assertFalse(res.success)
                self.assertIn("最大同時持倉", res.message)

    def test_shioaji_stub_raises_clear_error(self) -> None:
        with self.assertRaises(LiveBrokerNotConfiguredError):
            ShioajiBrokerStub().get_positions()

    def test_is_twse_trading_time(self) -> None:
        tz = ZoneInfo("Asia/Taipei")
        # Monday 10:00 -> open
        self.assertTrue(is_twse_trading_time(datetime(2026, 12, 21, 10, 0, tzinfo=tz)))
        # Monday 14:00 -> closed
        self.assertFalse(is_twse_trading_time(datetime(2026, 12, 21, 14, 0, tzinfo=tz)))
        # Saturday 10:00 -> closed
        self.assertFalse(is_twse_trading_time(datetime(2026, 12, 19, 10, 0, tzinfo=tz)))

    @patch("src.execution.discord_notifier.requests.post")
    def test_discord_notifier_sends_embed(self, mock_post: MagicMock) -> None:
        mock_post.return_value.status_code = 204
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test/token")
        report = _make_approved_report()
        ok = notifier.send_signal(report, mode="notify")
        self.assertTrue(ok)
        mock_post.assert_called_once()
        payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(len(payload["embeds"]), 1)
        self.assertIn("2330.TW", payload["embeds"][0]["title"])

    def test_discord_notifier_dry_run_without_url(self) -> None:
        notifier = DiscordNotifier(webhook_url="")
        self.assertFalse(notifier.enabled)
        self.assertFalse(notifier.send_test())

    def test_bot_runner_dedup_and_paper_execution(self) -> None:
        fake_pipeline = MagicMock()
        fake_pipeline.ingestion.normalize_symbol.side_effect = lambda s: s if "." in s else f"{s}.TW"
        fake_pipeline.run.return_value = _make_approved_report()

        fake_notifier = MagicMock()
        runner = TradingBotRunner(
            symbols=["2330"],
            mode=ExecutionMode.PAPER,
            timeframe="15m",
            pipeline=fake_pipeline,
            broker=self.broker,
            notifier=fake_notifier,
        )

        # First scan -> fills order & notifies
        s1 = runner.run_once()
        self.assertEqual(s1["orders_filled"], 1)
        self.assertEqual(s1["notified"], 1)
        fake_notifier.send_signal.assert_called_once()

        # Second scan with identical signal timestamp -> skipped by dedup
        s2 = runner.run_once()
        self.assertEqual(s2["orders_filled"], 0)
        self.assertEqual(s2["notified"], 0)
        fake_notifier.send_signal.assert_called_once()


if __name__ == "__main__":
    unittest.main()
