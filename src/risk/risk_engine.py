from enum import Enum
from typing import Dict, Optional
from pydantic import BaseModel, Field
from src.engine.models import Zone, ZoneType


class TradeAction(str, Enum):
    BUY_LONG = "BUY_LONG"
    SELL_SHORT = "SELL_SHORT"
    WAIT_NO_TRADE = "WAIT_NO_TRADE"


class RiskEvaluationResult(BaseModel):
    action: TradeAction
    status: str  # "APPROVED", "REJECTED_RR", "REJECTED_WINRATE", "REJECTED_CONFLICT"
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float
    win_probability: float
    expected_value: float
    position_size_units: float
    risk_capital: float
    account_balance: float
    rejection_reason: Optional[str] = None
    ideal_entry_price: float = 0.0
    ideal_stop_loss: float = 0.0
    ideal_take_profit: float = 0.0
    ideal_risk_reward_ratio: float = 0.0
    ideal_entry_note: str = ""


class RiskManagementEngine:
    """
    Dynamic Decision & Risk Management Engine.
    Enforces asymmetric risk filtering (RR >= 2.0, Win Rate >= 65%),
    calculates dynamic ATR-buffered Stop-Loss, opposing zone Take-Profit,
    and fixed fractional position sizing (capped at 2.0% max account risk).
    """

    def __init__(
        self,
        min_rr_ratio: float = 2.0,
        min_win_rate: float = 0.65,
        default_risk_pct: float = 0.015,  # 1.5% capital risk per trade
        max_risk_pct: float = 0.020,  # 2.0% absolute maximum cap
        atr_buffer_mult: float = 0.5,
    ):
        self.min_rr_ratio = min_rr_ratio
        self.min_win_rate = min_win_rate
        self.risk_pct = min(default_risk_pct, max_risk_pct)
        self.max_risk_pct = max_risk_pct
        self.atr_buffer_mult = atr_buffer_mult

    def compute_ideal_entry_plan(
        self,
        current_price: float,
        demand_zone: Optional[Zone],
        opposing_supply_zone: Optional[Zone],
        atr: float,
    ) -> Dict[str, object]:
        """
        Computes the optimal pullback / limit entry price, stop-loss, take-profit,
        and Risk-to-Reward ratio regardless of whether the current bar is tradeable.
        """
        atr_safe = max(float(atr), current_price * 0.002)
        atr_buffer = atr_safe * self.atr_buffer_mult

        if demand_zone is not None and current_price >= demand_zone.price_low:
            ideal_sl = round(float(demand_zone.price_low - atr_buffer), 2)
            zone_height = max(demand_zone.price_high - demand_zone.price_low, atr_safe * 0.1)
            zone_mid = round(float((demand_zone.price_low + demand_zone.price_high) / 2.0), 2)

            if opposing_supply_zone and opposing_supply_zone.price_low > demand_zone.price_high:
                ideal_tp = round(float(opposing_supply_zone.price_low), 2)
            else:
                ideal_tp = round(float(demand_zone.price_high + (demand_zone.price_high - ideal_sl) * 3.5), 2)

            if current_price > demand_zone.price_high:
                rr_at_top = (ideal_tp - demand_zone.price_high) / max(demand_zone.price_high - ideal_sl, 1e-6)
                if rr_at_top >= self.min_rr_ratio:
                    ideal_entry = round(float(demand_zone.price_high), 2)
                    note = f"Pullback limit entry at Demand Zone {demand_zone.zone_id} upper edge"
                else:
                    e_target_rr = (ideal_tp + self.min_rr_ratio * ideal_sl) / (1.0 + self.min_rr_ratio)
                    floor_entry = demand_zone.price_low + 0.15 * zone_height
                    ideal_entry = round(float(max(floor_entry, min(demand_zone.price_high, e_target_rr))), 2)
                    note = f"Deep pullback inside Demand Zone {demand_zone.zone_id} for optimal RR"
            else:
                rr_at_curr = (ideal_tp - current_price) / max(current_price - ideal_sl, 1e-6)
                if rr_at_curr >= self.min_rr_ratio:
                    ideal_entry = round(float(current_price), 2)
                    note = f"Current price is already at ideal entry in Demand Zone {demand_zone.zone_id}"
                else:
                    floor_entry = demand_zone.price_low + 0.15 * zone_height
                    ideal_entry = round(float(max(floor_entry, min(current_price, zone_mid))), 2)
                    note = f"Wait for deeper pullback inside Demand Zone {demand_zone.zone_id} to improve RR"

            ideal_rr = round(float((ideal_tp - ideal_entry) / max(ideal_entry - ideal_sl, 1e-6)), 2)
            return {
                "ideal_entry_price": ideal_entry,
                "ideal_stop_loss": ideal_sl,
                "ideal_take_profit": ideal_tp,
                "ideal_risk_reward_ratio": ideal_rr,
                "ideal_entry_note": note,
            }

        # Fallback when no active demand zone exists below current price
        ideal_entry = round(float(current_price - 1.5 * atr_safe), 2)
        ideal_sl = round(float(ideal_entry - 1.0 * atr_safe), 2)
        if opposing_supply_zone and opposing_supply_zone.price_low > ideal_entry:
            ideal_tp = round(float(opposing_supply_zone.price_low), 2)
        else:
            ideal_tp = round(float(ideal_entry + 3.0 * atr_safe), 2)
        ideal_rr = round(float((ideal_tp - ideal_entry) / max(ideal_entry - ideal_sl, 1e-6)), 2)
        return {
            "ideal_entry_price": ideal_entry,
            "ideal_stop_loss": ideal_sl,
            "ideal_take_profit": ideal_tp,
            "ideal_risk_reward_ratio": ideal_rr,
            "ideal_entry_note": "No active demand zone below; theoretical 1.5 ATR pullback reference",
        }

    def evaluate_long_setup(
        self,
        current_price: float,
        demand_zone: Zone,
        opposing_supply_zone: Optional[Zone],
        atr: float,
        win_probability: float,
        account_balance: float = 10000.0,
    ) -> RiskEvaluationResult:
        """
        Evaluates a potential Long entry at or near a Demand Zone.
        """
        ideal = self.compute_ideal_entry_plan(
            current_price=current_price,
            demand_zone=demand_zone,
            opposing_supply_zone=opposing_supply_zone,
            atr=atr,
        )
        entry_price = round(float(current_price), 2)
        atr_buffer = round(float(atr * self.atr_buffer_mult), 2)

        # 1. Dynamic Stop-Loss: Zone floor minus ATR buffer
        stop_loss = round(float(demand_zone.price_low - atr_buffer), 2)
        risk_distance = entry_price - stop_loss

        if risk_distance <= 0:
            return RiskEvaluationResult(
                action=TradeAction.WAIT_NO_TRADE,
                status="REJECTED_INVALID_SL",
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=0.0,
                risk_reward_ratio=0.0,
                win_probability=win_probability,
                expected_value=-1.0,
                position_size_units=0.0,
                risk_capital=0.0,
                account_balance=account_balance,
                rejection_reason=f"Calculated stop loss (${stop_loss:,.2f}) >= entry price (${entry_price:,.2f}).",
                **ideal,
            )

        # 2. Dynamic Take-Profit: Target opposing supply zone floor, or 3.5 * risk_distance
        if opposing_supply_zone and opposing_supply_zone.price_low > entry_price:
            take_profit = round(float(opposing_supply_zone.price_low), 2)
        else:
            take_profit = round(float(entry_price + (risk_distance * 3.5)), 2)

        reward_distance = take_profit - entry_price
        rr_ratio = round(float(reward_distance / risk_distance), 2)

        # 3. Mathematical Expectation: E = (W * RR) - ((1 - W) * 1)
        expected_value = round(float((win_probability * rr_ratio) - ((1.0 - win_probability) * 1.0)), 2)

        # 4. Position Sizing: Risk capital = balance * risk_pct (capped at 2%)
        risk_capital = round(float(account_balance * self.risk_pct), 2)
        position_units = round(float(risk_capital / risk_distance), 4)

        # 5. Gating Rules
        # Check Win Rate threshold
        if win_probability < self.min_win_rate:
            return RiskEvaluationResult(
                action=TradeAction.WAIT_NO_TRADE,
                status="REJECTED_WINRATE",
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                risk_reward_ratio=rr_ratio,
                win_probability=win_probability,
                expected_value=expected_value,
                position_size_units=0.0,
                risk_capital=0.0,
                account_balance=account_balance,
                rejection_reason=f"Win probability ({win_probability:.1%}) below threshold of {self.min_win_rate:.1%}.",
                **ideal,
            )

        # Check RR threshold
        if rr_ratio < self.min_rr_ratio:
            return RiskEvaluationResult(
                action=TradeAction.WAIT_NO_TRADE,
                status="REJECTED_RR",
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                risk_reward_ratio=rr_ratio,
                win_probability=win_probability,
                expected_value=expected_value,
                position_size_units=0.0,
                risk_capital=0.0,
                account_balance=account_balance,
                rejection_reason=f"Risk-to-Reward ratio ({rr_ratio}:1) below required threshold of {self.min_rr_ratio}:1.",
                **ideal,
            )

        # Approved Setup
        return RiskEvaluationResult(
            action=TradeAction.BUY_LONG,
            status="APPROVED",
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_reward_ratio=rr_ratio,
            win_probability=win_probability,
            expected_value=expected_value,
            position_size_units=position_units,
            risk_capital=risk_capital,
            account_balance=account_balance,
            rejection_reason=None,
            **ideal,
        )
