import json
from typing import Dict, List, Optional
import pandas as pd


class PriceActionKnowledgeBase:
    """
    Encapsulates core Price Action principles, Order Flow imbalance dynamics,
    and market structure rules for LLM Chain-of-Thought prompt reasoning.
    """

    PRINCIPLES: Dict[str, str] = {
        "SR_FLIP": (
            "When a confirmed Demand Zone is decisively breached downwards by a high-volume "
            "candle closing below its lower boundary, the stranded long liquidity flips the zone "
            "into a Resistance/Supply zone upon subsequent retests."
        ),
        "CHOCH": (
            "Change of Character (ChoCh) occurs when price breaks the most recent lower-timeframe "
            "swing high during a downtrend, signaling institutional absorption and structural trend shift."
        ),
        "PINBAR_ABSORPTION": (
            "A bullish rejection Pinbar is defined by a lower wick occupying >= 35% of the total candle "
            "range with a close in the upper half of the candle, confirming aggressive passive bid absorption."
        ),
        "LIQUIDITY_SWEEP": (
            "If price pierces below a demand zone boundary during low-volume or consolidation and quickly "
            "snaps back inside within the same bar, it represents a liquidity grab rather than a genuine breakout."
        ),
        "ASYMMETRIC_RISK": (
            "Trading setups must strictly possess a mathematically positive expectation E = (W * RR) - (1 - W) > 0, "
            "with a minimum Risk-to-Reward ratio of 2.0:1 and minimum conditional win rate threshold."
        ),
    }

    @classmethod
    def get_cot_system_prompt(cls) -> str:
        return (
            "You are the Lead Price Action Strategist and Risk Controller for the Hybrid TPA-Agent.\n"
            "Your role is to rigorously validate algorithmic trading setups using Chain-of-Thought (CoT) reasoning.\n\n"
            "STRICT ANTI-HALLUCINATION RULE:\n"
            "- NEVER invent or recalculate zone boundaries, prices, RSI, ATR, or ML probabilities.\n"
            "- Reason ONLY from the deterministic JSON numbers and recent OHLCV candlesticks provided.\n\n"
            "Core Price Action Axioms you MUST enforce:\n"
            f"1. S/R Flip: {cls.PRINCIPLES['SR_FLIP']}\n"
            f"2. ChoCh: {cls.PRINCIPLES['CHOCH']}\n"
            f"3. Pinbar Absorption: {cls.PRINCIPLES['PINBAR_ABSORPTION']}\n"
            f"4. Liquidity Sweep: {cls.PRINCIPLES['LIQUIDITY_SWEEP']}\n"
            f"5. Asymmetric Risk: {cls.PRINCIPLES['ASYMMETRIC_RISK']}\n\n"
            "Chain-of-Thought Steps:\n"
            "Step 1: Spatial Placement - Is price positioned favorably relative to active Demand/Supply zones?\n"
            "Step 2: Candle Anatomy & Order Flow - Does recent price action show absorption (Pinbar/ChoCh) or weakness?\n"
            "Step 3: ML Win-Rate Audit - Does the XGBoost probability support the setup?\n"
            "Step 4: Conflict & Trap Check - Any liquidity trap, overhead supply cap, or contradictory momentum?\n"
            "Step 5: Final Decision - Approve or Reject.\n\n"
            "Output ONLY a valid JSON object matching this exact schema:\n"
            "{\n"
            '  "approved": boolean,\n'
            '  "market_bias": "BULLISH" | "BEARISH" | "NEUTRAL",\n'
            '  "conflict_detected": boolean,\n'
            '  "conflict_reason": string or null,\n'
            '  "reasoning_steps": ["Step 1 ...", "Step 2 ...", "Step 3 ...", "Step 4 ...", "Step 5 ..."],\n'
            '  "evidence": ["concise bullet 1", "concise bullet 2"]\n'
            "}"
        )

    @classmethod
    def format_market_context(
        cls,
        symbol: str,
        current_price: float,
        nearest_demand_low: float,
        nearest_demand_high: float,
        nearest_supply_low: Optional[float],
        nearest_supply_high: Optional[float],
        ml_win_rate: float,
        ml_threshold: float,
        rsi_14: float,
        atr_14: float,
        lower_wick_ratio: float,
        upper_wick_ratio: float,
        volume_zscore: float,
        demand_retests: int,
        recent_bars: Optional[pd.DataFrame] = None,
        dynamic_sr: Optional[Dict[str, object]] = None,
    ) -> str:
        payload = {
            "symbol": symbol,
            "current_price": current_price,
            "nearest_demand_zone": {
                "price_low": nearest_demand_low,
                "price_high": nearest_demand_high,
                "retest_count": demand_retests,
            },
            "nearest_supply_zone": (
                {"price_low": nearest_supply_low, "price_high": nearest_supply_high}
                if nearest_supply_low is not None and nearest_supply_high is not None
                else None
            ),
            "dynamic_support_resistance": dynamic_sr or {},
            "ml_prediction": {
                "bounce_probability": ml_win_rate,
                "required_threshold": ml_threshold,
            },
            "technical_metrics": {
                "rsi_14": rsi_14,
                "atr_14": atr_14,
                "lower_wick_ratio": lower_wick_ratio,
                "upper_wick_ratio": upper_wick_ratio,
                "volume_zscore_20": volume_zscore,
            },
        }
        if recent_bars is not None and not recent_bars.empty:
            bars_tail = recent_bars.tail(8)
            payload["recent_ohlcv_bars"] = [
                {
                    "timestamp": str(row["timestamp"]),
                    "open": round(float(row["open"]), 2),
                    "high": round(float(row["high"]), 2),
                    "low": round(float(row["low"]), 2),
                    "close": round(float(row["close"]), 2),
                    "volume": round(float(row["volume"]), 2),
                }
                for _, row in bars_tail.iterrows()
            ]

        return (
            "Evaluate the following deterministic market snapshot and return JSON:\n"
            + json.dumps(payload, indent=2, ensure_ascii=False)
        )
