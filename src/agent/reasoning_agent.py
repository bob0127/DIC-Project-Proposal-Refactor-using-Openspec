import logging
from typing import Dict, List, Optional, Tuple
import pandas as pd
from pydantic import BaseModel, Field
from src.agent.knowledge_base import PriceActionKnowledgeBase
from src.agent.llm_client import LLMClient
from src.engine.models import Zone, ZoneDetectionResult, ZoneType
from src.ml.feature_extractor import MLFeatureVector
from src.ml.win_rate_model import WinRatePrediction

logger = logging.getLogger(__name__)


class AgentEvaluationResult(BaseModel):
    approved: bool
    reasoning_steps: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    conflict_detected: bool = False
    conflict_reason: Optional[str] = None
    market_bias: str = "NEUTRAL"  # "BULLISH", "BEARISH", "NEUTRAL"
    mode_used: str = "rule_fallback"  # e.g., "llm:gemini", "llm:openai", "rule_fallback"
    llm_model: Optional[str] = None


class PlannerAgent:
    """
    LLM Planner & Reasoning Agent enforcing Price Action heuristics and Chain-of-Thought
    context evaluation to validate high-probability trading setups and reject false signals.
    Uses a hard deterministic anomaly guardrail first, then invokes a real LLM API
    (Gemini / OpenAI / Anthropic) when configured and enabled, with graceful fallback.
    """

    def __init__(
        self,
        knowledge_base: Optional[PriceActionKnowledgeBase] = None,
        llm_client: Optional[LLMClient] = None,
        use_llm: bool = True,
    ):
        self.kb = knowledge_base or PriceActionKnowledgeBase()
        self.llm_client = llm_client or LLMClient()
        self.use_llm = use_llm

    def check_anomaly_conflicts(
        self,
        current_price: float,
        latest_close: float,
        target_zone: Zone,
        features: MLFeatureVector,
        ml_prediction: WinRatePrediction,
    ) -> Tuple[bool, Optional[str]]:
        """
        Rule-based Anomaly Detector (Invariant Safety Guardrail):
        Identifies critical structural contradictions that invalidate the trade setup
        even if the ML classifier outputs a high win rate.
        """
        if target_zone.zone_type == ZoneType.DEMAND:
            if latest_close < target_zone.price_low:
                return (
                    True,
                    f"Decisive structural breach: Candle closed (${latest_close:,.2f}) below demand zone floor "
                    f"(${target_zone.price_low:,.2f}). Demand has failed and is vulnerable to S/R flip.",
                )

        if target_zone.zone_type == ZoneType.DEMAND and features.upper_wick_ratio > 0.45:
            return (
                True,
                f"Bearish overhead rejection: Upper wick ratio ({features.upper_wick_ratio:.1%}) indicates "
                "heavy supply absorption capping the bounce attempt.",
            )

        if target_zone.retest_count > 3:
            return (
                True,
                f"Zone exhaustion: Zone {target_zone.zone_id} has been tested {target_zone.retest_count} times; "
                "institutional resting limit orders are depleted.",
            )

        if not ml_prediction.meets_threshold:
            return (
                True,
                f"Statistical insufficiency: Predicted bounce win rate ({ml_prediction.bounce_probability:.1%}) "
                f"is below the required threshold of {ml_prediction.threshold:.1%}.",
            )

        return False, None

    def check_short_anomaly_conflicts(
        self,
        current_price: float,
        latest_close: float,
        target_zone: Zone,
        features: MLFeatureVector,
        ml_prediction: WinRatePrediction,
    ) -> Tuple[bool, Optional[str]]:
        """
        Rule-based Anomaly Detector for SHORT setups at Supply Zones.
        """
        if target_zone.zone_type == ZoneType.SUPPLY:
            if latest_close > target_zone.price_high:
                return (
                    True,
                    f"Decisive upward breach: Candle closed (${latest_close:,.2f}) above supply zone ceiling "
                    f"(${target_zone.price_high:,.2f}). Supply has failed and is vulnerable to S/R flip.",
                )

        if target_zone.zone_type == ZoneType.SUPPLY and features.lower_wick_ratio > 0.45:
            return (
                True,
                f"Bullish underneath absorption: Lower wick ratio ({features.lower_wick_ratio:.1%}) indicates "
                "strong passive bid support beneath the short setup.",
            )

        if target_zone.retest_count > 3:
            return (
                True,
                f"Zone exhaustion: Supply Zone {target_zone.zone_id} has been tested {target_zone.retest_count} times; "
                "resting sell orders are depleted.",
            )

        if not ml_prediction.meets_threshold:
            return (
                True,
                f"Statistical insufficiency: Predicted short rejection win rate ({ml_prediction.bounce_probability:.1%}) "
                f"is below the required threshold of {ml_prediction.threshold:.1%}.",
            )

        return False, None

    def _build_rule_based_steps(
        self,
        current_price: float,
        target_zone: Zone,
        opposing_zone: Optional[Zone],
        features: MLFeatureVector,
        ml_prediction: WinRatePrediction,
    ) -> List[str]:
        step_1 = (
            f"Step 1 [Spatial Placement]: Price is currently at ${current_price:,.2f}, positioned "
            f"{features.dist_to_demand_atr:.2f} ATR relative to Demand Zone {target_zone.zone_id} "
            f"(${target_zone.price_low:,.2f} - ${target_zone.price_high:,.2f}). "
            f"Opposing Supply Zone is at ${opposing_zone.price_low:,.2f}."
            if opposing_zone
            else f"Step 1 [Spatial Placement]: Price is at ${current_price:,.2f} near Demand Zone {target_zone.zone_id}."
        )
        has_pinbar = features.lower_wick_ratio >= 0.35
        step_2 = (
            f"Step 2 [Candle Anatomy]: Lower wick ratio is {features.lower_wick_ratio:.1%} "
            f"({'Confirmed Rejection Pinbar' if has_pinbar else 'Moderate wick'}). "
            f"Volume Z-score is {features.volume_zscore_20:+.2f} std, confirming order flow liquidity absorption."
        )
        step_3 = (
            f"Step 3 [ML Win-Rate Audit]: XGBoost classifies conditional bounce probability at "
            f"{ml_prediction.bounce_probability:.1%} (Threshold: {ml_prediction.threshold:.1%}). "
            f"Inference latency was {ml_prediction.latency_ms:.2f}ms."
        )
        return [step_1, step_2, step_3]

    def _call_llm_reasoner(
        self,
        symbol: str,
        current_price: float,
        target_zone: Zone,
        opposing_zone: Optional[Zone],
        features: MLFeatureVector,
        ml_prediction: WinRatePrediction,
        recent_bars: Optional[pd.DataFrame],
        dynamic_sr: Optional[Dict[str, object]] = None,
    ) -> AgentEvaluationResult:
        system_prompt = self.kb.get_cot_system_prompt()
        user_prompt = self.kb.format_market_context(
            symbol=symbol,
            current_price=current_price,
            nearest_demand_low=target_zone.price_low,
            nearest_demand_high=target_zone.price_high,
            nearest_supply_low=opposing_zone.price_low if opposing_zone else None,
            nearest_supply_high=opposing_zone.price_high if opposing_zone else None,
            ml_win_rate=ml_prediction.bounce_probability,
            ml_threshold=ml_prediction.threshold,
            rsi_14=features.rsi_14,
            atr_14=features.atr_14,
            lower_wick_ratio=features.lower_wick_ratio,
            upper_wick_ratio=features.upper_wick_ratio,
            volume_zscore=features.volume_zscore_20,
            demand_retests=target_zone.retest_count,
            recent_bars=recent_bars,
            dynamic_sr=dynamic_sr,
        )

        raw_json = self.llm_client.generate_json(system_prompt, user_prompt)
        approved = bool(raw_json.get("approved", False))
        conflict_detected = bool(raw_json.get("conflict_detected", not approved))
        conflict_reason = raw_json.get("conflict_reason")
        if not approved and not conflict_reason:
            conflict_reason = "LLM CoT analysis rejected setup based on market context."

        bias = str(raw_json.get("market_bias", "BULLISH" if approved else "NEUTRAL")).upper()
        if bias not in ("BULLISH", "BEARISH", "NEUTRAL"):
            bias = "NEUTRAL"

        steps = [str(s) for s in raw_json.get("reasoning_steps", []) if s]
        evidence = [str(e) for e in raw_json.get("evidence", []) if e]

        return AgentEvaluationResult(
            approved=approved,
            reasoning_steps=steps,
            evidence=evidence if approved else [],
            conflict_detected=conflict_detected,
            conflict_reason=conflict_reason if not approved else None,
            market_bias=bias,
            mode_used=f"llm:{self.llm_client.provider}",
            llm_model=self.llm_client.model,
        )

    def reason(
        self,
        current_price: float,
        latest_close: float,
        zone_result: ZoneDetectionResult,
        features: MLFeatureVector,
        ml_prediction: WinRatePrediction,
        recent_bars: Optional[pd.DataFrame] = None,
        direction: str = "LONG",
    ) -> AgentEvaluationResult:
        """
        Executes 5-step Chain-of-Thought (CoT) reasoning to validate LONG or SHORT setups.
        """
        direction = direction.upper()
        # Build dynamic SMA S/R summary (SMA20/SMA60) for alignment guardrail & LLM context
        atr_safe = max(float(features.atr_14), current_price * 0.002)
        dynamic_sr: Dict[str, object] = {}
        confluence_notes: List[str] = []
        sma20 = zone_result.sma_levels.get("SMA20") if zone_result.sma_levels else None
        sma60 = zone_result.sma_levels.get("SMA60") if zone_result.sma_levels else None
        if zone_result.sma_levels:
            dynamic_sr["sma_levels"] = zone_result.sma_levels
            for sma_name, sma_val in zone_result.sma_levels.items():
                if abs(current_price - sma_val) <= 0.6 * atr_safe:
                    confluence_notes.append(f"{sma_name} dynamic S/R confluence near ${sma_val:,.2f}")
            if sma20 is not None and sma60 is not None:
                dynamic_sr["sma_alignment"] = "bullish" if sma20 >= sma60 else "bearish"

        if direction == "SHORT":
            target_zone = zone_result.supply_zones[0] if zone_result.supply_zones else None
            opposing_zone = zone_result.demand_zones[0] if zone_result.demand_zones else None
            if not target_zone:
                return AgentEvaluationResult(
                    approved=False,
                    reasoning_steps=["Step 1: No active supply zone found within reasonable horizon."],
                    evidence=[],
                    conflict_detected=True,
                    conflict_reason="Absence of foundational supply zone structure for SHORT.",
                    market_bias="NEUTRAL",
                    mode_used="rule_guardrail",
                )
            has_conflict, conflict_reason = self.check_short_anomaly_conflicts(
                current_price=current_price,
                latest_close=latest_close,
                target_zone=target_zone,
                features=features,
                ml_prediction=ml_prediction,
            )
            if not has_conflict and sma20 is not None and sma60 is not None and sma20 > sma60:
                has_conflict = True
                conflict_reason = (
                    f"SMA20/SMA60 alignment filter: SMA20 (${sma20:,.2f}) > SMA60 (${sma60:,.2f}) "
                    "indicates bullish regime; SHORT counter-trend setup rejected."
                )
            reasoning_steps = [
                f"Step 1 [Spatial Placement - SHORT]: Price at ${current_price:,.2f} vs Supply Zone {target_zone.zone_id} (${target_zone.price_low:,.2f} - ${target_zone.price_high:,.2f}).",
                f"Step 2 [Candle Anatomy]: Upper wick ratio is {features.upper_wick_ratio:.1%}, Volume Z-score is {features.volume_zscore_20:+.2f} std.",
                f"Step 3 [ML Win-Rate Audit]: XGBoost short rejection probability is {ml_prediction.bounce_probability:.1%} (Threshold: {ml_prediction.threshold:.1%}).",
            ]
            if has_conflict:
                reasoning_steps.append(f"Step 4 [Conflict Check]: FAILED - {conflict_reason}")
                reasoning_steps.append("Step 5 [Final Recommendation]: REJECT - Short anomaly detected.")
                return AgentEvaluationResult(
                    approved=False,
                    reasoning_steps=reasoning_steps,
                    evidence=[],
                    conflict_detected=True,
                    conflict_reason=conflict_reason,
                    market_bias="BULLISH" if "breach" in conflict_reason else "NEUTRAL",
                    mode_used="rule_guardrail",
                )
            if self.use_llm and self.llm_client.is_configured:
                try:
                    return self._call_llm_reasoner(
                        symbol=f"{zone_result.symbol} (SHORT)",
                        current_price=current_price,
                        target_zone=target_zone,
                        opposing_zone=opposing_zone,
                        features=features,
                        ml_prediction=ml_prediction,
                        recent_bars=recent_bars,
                        dynamic_sr=dynamic_sr,
                    )
                except Exception as e:
                    logger.warning(f"LLM API call failed ({e}); falling back to deterministic CoT reasoner.")

            reasoning_steps.append("Step 4 [Conflict Check]: PASSED - Valid Supply Zone rejection setup.")
            reasoning_steps.append("Step 5 [Final Recommendation]: APPROVED - SHORT setup (mandatory 13:20 intraday close).")
            evidence = [
                f"Price respects Supply Zone {target_zone.zone_id} [${target_zone.price_low:,.2f} - ${target_zone.price_high:,.2f}]",
                f"XGBoost short rejection probability: {ml_prediction.bounce_probability:.1%}",
            ] + confluence_notes
            return AgentEvaluationResult(
                approved=True,
                reasoning_steps=reasoning_steps,
                evidence=evidence,
                conflict_detected=False,
                conflict_reason=None,
                market_bias="BEARISH",
                mode_used="rule_fallback",
            )

        target_zone = zone_result.demand_zones[0] if zone_result.demand_zones else None
        opposing_zone = zone_result.supply_zones[0] if zone_result.supply_zones else None

        if not target_zone:
            return AgentEvaluationResult(
                approved=False,
                reasoning_steps=["Step 1: No active demand zone found within reasonable horizon."],
                evidence=[],
                conflict_detected=True,
                conflict_reason="Absence of foundational demand zone structure.",
                market_bias="NEUTRAL",
                mode_used="rule_guardrail",
            )

        reasoning_steps = self._build_rule_based_steps(
            current_price, target_zone, opposing_zone, features, ml_prediction
        )

        # Invariant deterministic safety guardrail
        has_conflict, conflict_reason = self.check_anomaly_conflicts(
            current_price=current_price,
            latest_close=latest_close,
            target_zone=target_zone,
            features=features,
            ml_prediction=ml_prediction,
        )
        if not has_conflict and sma20 is not None and sma60 is not None and sma20 < sma60:
            has_conflict = True
            conflict_reason = (
                f"SMA20/SMA60 alignment filter: SMA20 (${sma20:,.2f}) < SMA60 (${sma60:,.2f}) "
                "indicates bearish regime; LONG counter-trend setup rejected."
            )

        if has_conflict:
            reasoning_steps.append(f"Step 4 [Conflict Check]: FAILED - {conflict_reason}")
            reasoning_steps.append("Step 5 [Final Recommendation]: REJECT - Conflicting structural anomalies detected.")
            return AgentEvaluationResult(
                approved=False,
                reasoning_steps=reasoning_steps,
                evidence=[],
                conflict_detected=True,
                conflict_reason=conflict_reason,
                market_bias="BEARISH" if "breach" in conflict_reason else "NEUTRAL",
                mode_used="rule_guardrail",
            )

        # Real LLM API CoT Reasoning (when enabled and configured)
        if self.use_llm and self.llm_client.is_configured:
            try:
                return self._call_llm_reasoner(
                    symbol=zone_result.symbol,
                    current_price=current_price,
                    target_zone=target_zone,
                    opposing_zone=opposing_zone,
                    features=features,
                    ml_prediction=ml_prediction,
                    recent_bars=recent_bars,
                    dynamic_sr=dynamic_sr,
                )
            except Exception as e:
                logger.warning(f"LLM API call failed ({e}); falling back to deterministic CoT reasoner.")

        # Deterministic CoT Fallback
        has_pinbar = features.lower_wick_ratio >= 0.35
        reasoning_steps.append("Step 4 [Conflict Check]: PASSED - No structural violations or indicator contradictions.")
        evidence: List[str] = [
            f"Price respects Demand Zone {target_zone.zone_id} [${target_zone.price_low:,.2f} - ${target_zone.price_high:,.2f}]"
        ]
        if has_pinbar:
            evidence.append(f"Bullish Pinbar rejection confirmed (lower wick: {features.lower_wick_ratio:.1%})")
        evidence.extend(confluence_notes)
        evidence.append(
            f"XGBoost win-rate model predicts high bounce probability of {ml_prediction.bounce_probability:.1%}"
        )
        if opposing_zone:
            evidence.append(
                f"Clear upside liquidity pathway toward opposing Supply Zone at ${opposing_zone.price_low:,.2f}"
            )
        reasoning_steps.append("Step 5 [Final Recommendation]: APPROVED - Valid Price Action setup confirmed by CoT reasoning.")

        return AgentEvaluationResult(
            approved=True,
            reasoning_steps=reasoning_steps,
            evidence=evidence,
            conflict_detected=False,
            conflict_reason=None,
            market_bias="BULLISH",
            mode_used="rule_fallback",
        )
