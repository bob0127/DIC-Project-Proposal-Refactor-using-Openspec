import json
import unittest
from unittest.mock import MagicMock, patch
from src.agent.knowledge_base import PriceActionKnowledgeBase
from src.agent.llm_client import LLMClient
from src.agent.reasoning_agent import PlannerAgent
from src.engine.models import Zone, ZoneDetectionResult, ZoneStrength, ZoneType
from src.ml.feature_extractor import MLFeatureVector
from src.ml.win_rate_model import WinRatePrediction


class TestAgentEngine(unittest.TestCase):
    def setUp(self):
        self.agent = PlannerAgent(use_llm=False)
        self.kb = PriceActionKnowledgeBase()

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

        self.zone_result = ZoneDetectionResult(
            symbol="2330.TW",
            timeframe="1d",
            current_price=60350.0,
            timestamp="2026-01-01 12:00:00",
            demand_zones=[self.demand_zone],
            supply_zones=[self.supply_zone],
            swing_points=[],
        )

        self.valid_features = MLFeatureVector(
            rsi_14=35.0,
            atr_14=300.0,
            volume_zscore_20=1.8,
            momentum_5=-0.002,
            candle_body_ratio=0.20,
            lower_wick_ratio=0.60,
            upper_wick_ratio=0.10,
            dist_to_demand_atr=0.1,
            dist_to_supply_atr=8.0,
            in_demand_zone=1,
            in_supply_zone=0,
            demand_retests=1,
            supply_retests=0,
        )
        self.high_prob_prediction = WinRatePrediction(
            bounce_probability=0.75,
            breakout_probability=0.25,
            meets_threshold=True,
            threshold=0.65,
            latency_ms=12.5,
            features=self.valid_features.to_dict(),
        )

    def test_cot_reasoning_approval(self):
        eval_result = self.agent.reason(
            current_price=60350.0,
            latest_close=60350.0,
            zone_result=self.zone_result,
            features=self.valid_features,
            ml_prediction=self.high_prob_prediction,
        )

        self.assertTrue(eval_result.approved)
        self.assertFalse(eval_result.conflict_detected)
        self.assertGreater(len(eval_result.reasoning_steps), 3)
        self.assertGreater(len(eval_result.evidence), 0)
        self.assertEqual(eval_result.market_bias, "BULLISH")
        self.assertEqual(eval_result.mode_used, "rule_fallback")

    def test_conflict_detection_breach(self):
        features = MLFeatureVector(
            rsi_14=25.0,
            atr_14=300.0,
            volume_zscore_20=2.5,
            momentum_5=-0.02,
            candle_body_ratio=0.75,
            lower_wick_ratio=0.10,
            upper_wick_ratio=0.15,
            dist_to_demand_atr=-0.5,
            dist_to_supply_atr=10.0,
            in_demand_zone=0,
            in_supply_zone=0,
            demand_retests=1,
            supply_retests=0,
        )
        prediction = WinRatePrediction(
            bounce_probability=0.80,
            breakout_probability=0.20,
            meets_threshold=True,
            threshold=0.65,
            latency_ms=10.0,
            features=features.to_dict(),
        )

        eval_result = self.agent.reason(
            current_price=59800.0,
            latest_close=59800.0,
            zone_result=self.zone_result,
            features=features,
            ml_prediction=prediction,
        )

        self.assertFalse(eval_result.approved)
        self.assertTrue(eval_result.conflict_detected)
        self.assertIn("breach", eval_result.conflict_reason.lower())

    @patch("src.agent.llm_client.requests.post")
    def test_real_llm_api_gemini_mock(self, mock_post):
        llm_payload = {
            "approved": True,
            "market_bias": "BULLISH",
            "conflict_detected": False,
            "conflict_reason": None,
            "reasoning_steps": [
                "Step 1: Price sits cleanly inside Demand Zone DZ-01.",
                "Step 2: 60% lower wick Pinbar confirms institutional bid absorption.",
                "Step 3: XGBoost 75% bounce win rate exceeds 65% threshold.",
                "Step 4: No liquidity trap or supply conflict detected.",
                "Step 5: APPROVED for asymmetric long setup.",
            ],
            "evidence": [
                "Demand Zone DZ-01 respected with Pinbar absorption.",
                "XGBoost bounce probability 75.0% aligns with price action.",
            ],
        }
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": json.dumps(llm_payload)}]}}]
        }
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        client = LLMClient(provider="gemini", model="gemini-2.5-flash", api_key="test-key")
        llm_agent = PlannerAgent(llm_client=client, use_llm=True)

        eval_result = llm_agent.reason(
            current_price=60350.0,
            latest_close=60350.0,
            zone_result=self.zone_result,
            features=self.valid_features,
            ml_prediction=self.high_prob_prediction,
        )

        mock_post.assert_called_once()
        self.assertTrue(eval_result.approved)
        self.assertEqual(eval_result.mode_used, "llm:gemini")
        self.assertEqual(eval_result.llm_model, "gemini-2.5-flash")
        self.assertEqual(len(eval_result.reasoning_steps), 5)

    @patch("src.agent.llm_client.requests.post")
    def test_real_llm_api_openai_rejection_mock(self, mock_post):
        llm_payload = {
            "approved": False,
            "market_bias": "NEUTRAL",
            "conflict_detected": True,
            "conflict_reason": "Recent lower highs indicate weakening demand follow-through.",
            "reasoning_steps": [
                "Step 1: Near DZ-01.",
                "Step 2: Wick present but prior bars show distribution.",
                "Step 3: ML 75% noted.",
                "Step 4: Context conflict on momentum.",
                "Step 5: REJECT.",
            ],
            "evidence": [],
        }
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps(llm_payload)}}]
        }
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        client = LLMClient(provider="openai", model="gpt-4o-mini", api_key="sk-test")
        llm_agent = PlannerAgent(llm_client=client, use_llm=True)

        eval_result = llm_agent.reason(
            current_price=60350.0,
            latest_close=60350.0,
            zone_result=self.zone_result,
            features=self.valid_features,
            ml_prediction=self.high_prob_prediction,
        )

        mock_post.assert_called_once()
        self.assertFalse(eval_result.approved)
        self.assertTrue(eval_result.conflict_detected)
        self.assertEqual(eval_result.mode_used, "llm:openai")

    @patch("src.agent.llm_client.requests.post", side_effect=ConnectionError("Network down"))
    def test_llm_api_failure_graceful_fallback(self, mock_post):
        client = LLMClient(provider="gemini", model="gemini-2.5-flash", api_key="test-key")
        llm_agent = PlannerAgent(llm_client=client, use_llm=True)

        eval_result = llm_agent.reason(
            current_price=60350.0,
            latest_close=60350.0,
            zone_result=self.zone_result,
            features=self.valid_features,
            ml_prediction=self.high_prob_prediction,
        )

        mock_post.assert_called_once()
        self.assertTrue(eval_result.approved)
        self.assertEqual(eval_result.mode_used, "rule_fallback")

    @patch("src.agent.llm_client.requests.post")
    def test_guardrail_blocks_before_llm_call(self, mock_post):
        client = LLMClient(provider="gemini", model="gemini-2.5-flash", api_key="test-key")
        llm_agent = PlannerAgent(llm_client=client, use_llm=True)

        # Latest close 59800 breaches demand floor 60000 -> guardrail blocks without API call
        eval_result = llm_agent.reason(
            current_price=59800.0,
            latest_close=59800.0,
            zone_result=self.zone_result,
            features=self.valid_features,
            ml_prediction=self.high_prob_prediction,
        )

        mock_post.assert_not_called()
        self.assertFalse(eval_result.approved)
        self.assertEqual(eval_result.mode_used, "rule_guardrail")

    def test_short_cot_approval_and_breach_rejection(self):
        # Valid short near supply zone [63000, 63500]
        short_features = MLFeatureVector(
            rsi_14=72.0,
            atr_14=300.0,
            volume_zscore_20=1.5,
            momentum_5=0.01,
            candle_body_ratio=0.25,
            lower_wick_ratio=0.10,
            upper_wick_ratio=0.60,
            dist_to_demand_atr=8.0,
            dist_to_supply_atr=0.1,
            in_demand_zone=0,
            in_supply_zone=1,
            demand_retests=0,
            supply_retests=1,
        )
        ok_res = self.agent.reason(
            current_price=63200.0,
            latest_close=63200.0,
            zone_result=self.zone_result,
            features=short_features,
            ml_prediction=self.high_prob_prediction,
            direction="SHORT",
        )
        self.assertTrue(ok_res.approved)
        self.assertEqual(ok_res.market_bias, "BEARISH")

        # Breached above supply ceiling (63600 > 63500) -> rejected by guardrail
        breach_res = self.agent.reason(
            current_price=63600.0,
            latest_close=63600.0,
            zone_result=self.zone_result,
            features=short_features,
            ml_prediction=self.high_prob_prediction,
            direction="SHORT",
        )
        self.assertFalse(breach_res.approved)
        self.assertTrue(breach_res.conflict_detected)
        self.assertIn("breach", breach_res.conflict_reason.lower())


if __name__ == "__main__":
    unittest.main()
