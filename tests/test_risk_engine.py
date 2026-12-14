import unittest
from src.engine.models import Zone, ZoneStrength, ZoneType
from src.risk.risk_engine import RiskManagementEngine, TradeAction


class TestRiskEngine(unittest.TestCase):
    def setUp(self):
        self.risk_engine = RiskManagementEngine(
            min_rr_ratio=2.0,
            min_win_rate=0.65,
            default_risk_pct=0.015,
            atr_buffer_mult=0.5,
        )
        self.demand_zone = Zone(
            zone_id="DZ-01",
            zone_type=ZoneType.DEMAND,
            price_low=60000.0,
            price_high=60500.0,
            volume_poc=60250.0,
            retest_count=1,
            strength=ZoneStrength.FRESH,
            creation_index=10,
            creation_time="2026-01-01 10:00:00",
            is_active=True,
            flipped=False,
        )
        self.supply_zone = Zone(
            zone_id="SZ-01",
            zone_type=ZoneType.SUPPLY,
            price_low=63000.0,
            price_high=63500.0,
            volume_poc=63250.0,
            retest_count=0,
            strength=ZoneStrength.FRESH,
            creation_index=5,
            creation_time="2026-01-01 05:00:00",
            is_active=True,
            flipped=False,
        )

    def test_approved_setup_calculation(self):
        # Entry at 60,500. ATR = 400. Buffer = 200.
        # SL = 60,000 - 200 = 59,800. Risk distance = 700.
        # TP = Opposing supply floor = 63,000. Reward distance = 2,500.
        # RR = 2500 / 700 = 3.57 >= 2.0.
        res = self.risk_engine.evaluate_long_setup(
            current_price=60500.0,
            demand_zone=self.demand_zone,
            opposing_supply_zone=self.supply_zone,
            atr=400.0,
            win_probability=0.70,
            account_balance=10000.0,
        )

        self.assertEqual(res.status, "APPROVED")
        self.assertEqual(res.action, TradeAction.BUY_LONG)
        self.assertEqual(res.stop_loss, 59800.0)
        self.assertEqual(res.take_profit, 63000.0)
        self.assertGreaterEqual(res.risk_reward_ratio, 2.0)
        self.assertGreater(res.expected_value, 0.0)

        # Check risk capital <= 2% of account balance
        self.assertLessEqual(res.risk_capital, 10000.0 * 0.02)
        self.assertGreater(res.position_size_units, 0.0)

    def test_rejection_on_low_rr(self):
        # Opposing supply zone is too close: price_low = 60900
        # Entry at 60500. SL = 59800 (risk = 700).
        # TP = 60900 (reward = 400). RR = 400 / 700 = 0.57 < 2.0.
        cramped_supply = Zone(
            zone_id="SZ-CLOSE",
            zone_type=ZoneType.SUPPLY,
            price_low=60900.0,
            price_high=61200.0,
            creation_index=1,
            creation_time="2026-01-01",
            is_active=True,
            flipped=False,
        )

        res = self.risk_engine.evaluate_long_setup(
            current_price=60500.0,
            demand_zone=self.demand_zone,
            opposing_supply_zone=cramped_supply,
            atr=400.0,
            win_probability=0.75,
            account_balance=10000.0,
        )

        self.assertEqual(res.status, "REJECTED_RR")
        self.assertEqual(res.action, TradeAction.WAIT_NO_TRADE)
        self.assertIn("Risk-to-Reward ratio", res.rejection_reason)

    def test_rejection_on_low_win_rate(self):
        # Win rate = 0.55 < 0.65 threshold
        res = self.risk_engine.evaluate_long_setup(
            current_price=60500.0,
            demand_zone=self.demand_zone,
            opposing_supply_zone=self.supply_zone,
            atr=400.0,
            win_probability=0.55,
            account_balance=10000.0,
        )

        self.assertEqual(res.status, "REJECTED_WINRATE")
        self.assertEqual(res.action, TradeAction.WAIT_NO_TRADE)
        self.assertIn("Win probability", res.rejection_reason)
        # Even when rejected, ideal entry price inside demand zone is still computed
        self.assertGreater(res.ideal_entry_price, 0.0)
        self.assertLessEqual(res.ideal_entry_price, self.demand_zone.price_high)
        self.assertGreaterEqual(res.ideal_risk_reward_ratio, 2.0)

    def test_ideal_entry_price_when_above_zone(self):
        # Current price 62000 is well above demand zone [60000, 60500]
        res = self.risk_engine.evaluate_long_setup(
            current_price=62000.0,
            demand_zone=self.demand_zone,
            opposing_supply_zone=self.supply_zone,
            atr=400.0,
            win_probability=0.55,
            account_balance=1000000.0,
        )
        self.assertEqual(res.ideal_entry_price, 60500.0)
        self.assertEqual(res.ideal_stop_loss, 59800.0)
        self.assertEqual(res.ideal_take_profit, 63000.0)
        self.assertGreaterEqual(res.ideal_risk_reward_ratio, 2.0)

    def test_short_setup_and_halved_tax(self):
        # Short entry at 62800 near supply zone [63000, 63500], ATR=400 -> SL=63700 (risk=900)
        # Opposing demand high = 60500 (reward=2300) -> RR = 2300/900 = 2.56 >= 2.0
        res = self.risk_engine.evaluate_short_setup(
            current_price=62800.0,
            supply_zone=self.supply_zone,
            opposing_demand_zone=self.demand_zone,
            atr=400.0,
            win_probability=0.72,
            account_balance=1000000.0,
        )
        self.assertEqual(res.status, "APPROVED")
        self.assertEqual(res.action, TradeAction.SELL_SHORT)
        self.assertEqual(res.stop_loss, 63700.0)
        self.assertEqual(res.take_profit, 60500.0)
        self.assertGreaterEqual(res.risk_reward_ratio, 2.0)
        self.assertIn("13:20", res.force_close_rule)
        self.assertGreater(res.day_trade_tax_saved_twd, 0.0)
        self.assertAlmostEqual(res.overnight_tax_twd, res.day_trade_tax_twd * 2.0, places=1)

    def test_long_continuation_advice(self):
        cont = self.risk_engine.evaluate_long_continuation(
            rsi_14=55.0,
            momentum_5=0.015,
            volume_zscore_20=1.2,
            dist_to_supply_atr=2.5,
            lower_wick_ratio=0.40,
            upper_wick_ratio=0.10,
        )
        self.assertGreaterEqual(cont["continuation_score"], 60.0)
        self.assertIn("HOLD_OVERNIGHT", cont["overnight_hold_advice"])

    def test_trailing_take_profit_progression(self):
        # Entry=1000, Initial SL=950 (risk=50), ATR=40 (trail=48)
        # 1. Before +1.0R (peak=1030): SL remains 950
        sl1 = self.risk_engine.update_trailing_stop("LONG", 1000.0, 950.0, 950.0, 1030.0, 40.0)
        self.assertEqual(sl1, 950.0)

        # 2. At +1.0R (peak=1050): Breakeven lock activates (~1003.0)
        sl2 = self.risk_engine.update_trailing_stop("LONG", 1000.0, 950.0, sl1, 1050.0, 40.0)
        self.assertGreaterEqual(sl2, 1000.0)

        # 3. At +3.0R (peak=1150): Trailing TP follows peak - 1.2*40 = 1102.0
        sl3 = self.risk_engine.update_trailing_stop("LONG", 1000.0, 950.0, sl2, 1150.0, 40.0)
        self.assertEqual(sl3, 1102.0)

        # 4. If price pulls back to 1120, trailing SL never loosens!
        sl4 = self.risk_engine.update_trailing_stop("LONG", 1000.0, 950.0, sl3, 1120.0, 40.0)
        self.assertEqual(sl4, 1102.0)


if __name__ == "__main__":
    unittest.main()
