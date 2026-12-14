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
    day_trade_tax_twd: float = 0.0
    overnight_tax_twd: float = 0.0
    day_trade_tax_saved_twd: float = 0.0
    brokerage_fee_twd: float = 0.0
    overnight_hold_advice: Optional[str] = None
    continuation_score: Optional[float] = None
    force_close_rule: Optional[str] = None
    take_profit_mode: str = "TRAILING_ATR"
    breakeven_price: float = 0.0
    trailing_activation_price: float = 0.0
    trailing_stop_distance: float = 0.0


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
        trailing_atr_mult: float = 1.2,
        breakeven_activation_rr: float = 1.0,
        trailing_activation_rr: float = 1.5,
    ):
        self.min_rr_ratio = min_rr_ratio
        self.min_win_rate = min_win_rate
        self.risk_pct = min(default_risk_pct, max_risk_pct)
        self.max_risk_pct = max_risk_pct
        self.atr_buffer_mult = atr_buffer_mult
        self.trailing_atr_mult = trailing_atr_mult
        self.breakeven_activation_rr = breakeven_activation_rr
        self.trailing_activation_rr = trailing_activation_rr

    def update_trailing_stop(
        self,
        side: str,
        entry_price: float,
        initial_sl: float,
        current_sl: float,
        peak_or_trough: float,
        atr: float,
        fee_buffer_pct: float = 0.003,
    ) -> float:
        """
        Monotonic Two-Phase Trailing Take-Profit / Stop-Loss updater:
        - Phase 1 (Breakeven Lock): When unrealized profit >= 1.0R, lock stop at entry +/- fee buffer.
        - Phase 2 (ATR Trailing TP): When unrealized profit >= 1.5R, trail peak/trough by 1.2 * ATR.
        Never loosens the stop-loss.
        """
        atr_safe = max(float(atr), entry_price * 0.002)
        trail_dist = atr_safe * self.trailing_atr_mult

        if side.upper() == "LONG":
            risk_dist = max(entry_price - initial_sl, 1e-6)
            gain = peak_or_trough - entry_price
            new_sl = current_sl
            if gain >= risk_dist * self.breakeven_activation_rr:
                be_price = entry_price * (1.0 + fee_buffer_pct)
                new_sl = max(new_sl, be_price)
            if gain >= risk_dist * self.trailing_activation_rr:
                new_sl = max(new_sl, peak_or_trough - trail_dist)
            return round(float(new_sl), 2)

        # SHORT
        risk_dist = max(initial_sl - entry_price, 1e-6)
        gain = entry_price - peak_or_trough
        new_sl = current_sl
        if gain >= risk_dist * self.breakeven_activation_rr:
            be_price = entry_price * (1.0 - fee_buffer_pct)
            new_sl = min(new_sl, be_price)
        if gain >= risk_dist * self.trailing_activation_rr:
            new_sl = min(new_sl, peak_or_trough + trail_dist)
        return round(float(new_sl), 2)

    def calculate_tw_fees(self, notional_value: float) -> Dict[str, float]:
        """
        Calculates Taiwan Stock (TWSE) transaction costs comparing:
        - Day-trade halved securities transaction tax (0.15%)
        - Standard overnight securities transaction tax (0.30%)
        - Estimated round-trip brokerage fee (~0.1425% * 0.6 discount * 2 = 0.171%)
        """
        day_trade_tax = round(float(notional_value * 0.0015), 2)
        overnight_tax = round(float(notional_value * 0.0030), 2)
        brokerage = round(float(notional_value * 0.00171), 2)
        return {
            "day_trade_tax_twd": day_trade_tax,
            "overnight_tax_twd": overnight_tax,
            "day_trade_tax_saved_twd": round(overnight_tax - day_trade_tax, 2),
            "brokerage_fee_twd": brokerage,
        }

    def evaluate_long_continuation(
        self,
        rsi_14: float,
        momentum_5: float,
        volume_zscore_20: float,
        dist_to_supply_atr: float,
        lower_wick_ratio: float,
        upper_wick_ratio: float,
    ) -> Dict[str, object]:
        """
        Estimates whether a LONG position is likely to continue rising and whether
        holding overnight (T+1) is advisable vs. taking intraday profits.
        """
        score = 50.0
        reasons = []

        if momentum_5 > 0.005:
            score += 15.0
            reasons.append(f"正向 5 根動能 ({momentum_5:+.2%})")
        elif momentum_5 < -0.01:
            score -= 15.0
            reasons.append(f"短期動能轉弱 ({momentum_5:+.2%})")

        if volume_zscore_20 > 0.5:
            score += 12.0
            reasons.append(f"量能溫和放大 (Z={volume_zscore_20:+.2f})")
        elif volume_zscore_20 < -1.0:
            score -= 8.0
            reasons.append(f"量能萎縮 (Z={volume_zscore_20:+.2f})")

        if dist_to_supply_atr >= 1.5:
            score += 15.0
            reasons.append(f"距上方壓力區仍有空間 ({dist_to_supply_atr:.2f} ATR)")
        elif dist_to_supply_atr <= 0.6:
            score -= 20.0
            reasons.append(f"逼近上方供給壓力區 ({dist_to_supply_atr:.2f} ATR)")

        if 40.0 <= rsi_14 <= 68.0:
            score += 8.0
        elif rsi_14 >= 75.0:
            score -= 15.0
            reasons.append(f"RSI 過熱 ({rsi_14:.1f})")

        if upper_wick_ratio > 0.35:
            score -= 12.0
            reasons.append(f"上影線拋壓 ({upper_wick_ratio:.1%})")
        elif lower_wick_ratio >= 0.30:
            score += 8.0
            reasons.append(f"下影線買盤支撐 ({lower_wick_ratio:.1%})")

        score = max(0.0, min(100.0, round(score, 1)))
        detail = "；".join(reasons) if reasons else "動能中性"
        if score >= 60.0:
            advice = f"HOLD_OVERNIGHT (預估續漲機率高，建議可留倉至隔日) [{detail}]"
        else:
            advice = f"CLOSE_INTRADAY (續漲空間有限或遇壓，建議當日獲利了結不留倉，享證交稅減半 0.15%) [{detail}]"

        return {"overnight_hold_advice": advice, "continuation_score": score}

    def compute_ideal_short_entry_plan(
        self,
        current_price: float,
        supply_zone: Optional[Zone],
        opposing_demand_zone: Optional[Zone],
        atr: float,
    ) -> Dict[str, object]:
        """
        Computes the optimal rally / limit-short entry price, stop-loss, take-profit,
        and Risk-to-Reward ratio for a SHORT setup.
        """
        atr_safe = max(float(atr), current_price * 0.002)
        atr_buffer = atr_safe * self.atr_buffer_mult

        if supply_zone is not None and current_price <= supply_zone.price_high:
            ideal_sl = round(float(supply_zone.price_high + atr_buffer), 2)
            zone_height = max(supply_zone.price_high - supply_zone.price_low, atr_safe * 0.1)
            zone_mid = round(float((supply_zone.price_low + supply_zone.price_high) / 2.0), 2)

            if opposing_demand_zone and opposing_demand_zone.price_high < supply_zone.price_low:
                ideal_tp = round(float(opposing_demand_zone.price_high), 2)
            else:
                ideal_tp = round(float(supply_zone.price_low - (ideal_sl - supply_zone.price_low) * 3.5), 2)

            if current_price < supply_zone.price_low:
                rr_at_bottom = (supply_zone.price_low - ideal_tp) / max(ideal_sl - supply_zone.price_low, 1e-6)
                if rr_at_bottom >= self.min_rr_ratio:
                    ideal_entry = round(float(supply_zone.price_low), 2)
                    note = f"Rally limit-short entry at Supply Zone {supply_zone.zone_id} lower edge"
                else:
                    e_target_rr = (ideal_tp + self.min_rr_ratio * ideal_sl) / (1.0 + self.min_rr_ratio)
                    ceil_entry = supply_zone.price_high - 0.15 * zone_height
                    ideal_entry = round(float(min(ceil_entry, max(supply_zone.price_low, e_target_rr))), 2)
                    note = f"Deep rally inside Supply Zone {supply_zone.zone_id} for optimal short RR"
            else:
                rr_at_curr = (current_price - ideal_tp) / max(ideal_sl - current_price, 1e-6)
                if rr_at_curr >= self.min_rr_ratio:
                    ideal_entry = round(float(current_price), 2)
                    note = f"Current price is already at ideal short entry in Supply Zone {supply_zone.zone_id}"
                else:
                    ceil_entry = supply_zone.price_high - 0.15 * zone_height
                    ideal_entry = round(float(min(ceil_entry, max(current_price, zone_mid))), 2)
                    note = f"Wait for deeper bounce inside Supply Zone {supply_zone.zone_id} to improve short RR"

            ideal_rr = round(float((ideal_entry - ideal_tp) / max(ideal_sl - ideal_entry, 1e-6)), 2)
            return {
                "ideal_entry_price": ideal_entry,
                "ideal_stop_loss": ideal_sl,
                "ideal_take_profit": ideal_tp,
                "ideal_risk_reward_ratio": ideal_rr,
                "ideal_entry_note": note,
            }

        ideal_entry = round(float(current_price + 1.5 * atr_safe), 2)
        ideal_sl = round(float(ideal_entry + 1.0 * atr_safe), 2)
        if opposing_demand_zone and opposing_demand_zone.price_high < ideal_entry:
            ideal_tp = round(float(opposing_demand_zone.price_high), 2)
        else:
            ideal_tp = round(float(ideal_entry - 3.0 * atr_safe), 2)
        ideal_rr = round(float((ideal_entry - ideal_tp) / max(ideal_sl - ideal_entry, 1e-6)), 2)
        return {
            "ideal_entry_price": ideal_entry,
            "ideal_stop_loss": ideal_sl,
            "ideal_take_profit": ideal_tp,
            "ideal_risk_reward_ratio": ideal_rr,
            "ideal_entry_note": "No active supply zone above; theoretical 1.5 ATR rally short reference",
        }

    def evaluate_short_setup(
        self,
        current_price: float,
        supply_zone: Zone,
        opposing_demand_zone: Optional[Zone],
        atr: float,
        win_probability: float,
        account_balance: float = 1000000.0,
    ) -> RiskEvaluationResult:
        """
        Evaluates a potential SHORT entry at or near a Supply Zone (mandatory 13:20 intraday close).
        """
        ideal = self.compute_ideal_short_entry_plan(
            current_price=current_price,
            supply_zone=supply_zone,
            opposing_demand_zone=opposing_demand_zone,
            atr=atr,
        )
        entry_price = round(float(current_price), 2)
        atr_buffer = round(float(atr * self.atr_buffer_mult), 2)
        stop_loss = round(float(supply_zone.price_high + atr_buffer), 2)
        risk_distance = stop_loss - entry_price

        force_rule = "13:20 強制平倉 (台股當沖做空不留倉，享證交稅減半 0.15%)"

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
                rejection_reason=f"Calculated short stop loss (${stop_loss:,.2f}) <= entry price (${entry_price:,.2f}).",
                force_close_rule=force_rule,
                **ideal,
            )

        if opposing_demand_zone and opposing_demand_zone.price_high < entry_price:
            take_profit = round(float(opposing_demand_zone.price_high), 2)
        else:
            take_profit = round(float(entry_price - (risk_distance * 3.5)), 2)

        reward_distance = entry_price - take_profit
        rr_ratio = round(float(reward_distance / risk_distance), 2)
        expected_value = round(float((win_probability * rr_ratio) - ((1.0 - win_probability) * 1.0)), 2)

        risk_capital = round(float(account_balance * self.risk_pct), 2)
        position_units = round(float(risk_capital / risk_distance), 4)
        fees = self.calculate_tw_fees(position_units * entry_price)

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
                rejection_reason=f"Short win probability ({win_probability:.1%}) below threshold of {self.min_win_rate:.1%}.",
                force_close_rule=force_rule,
                **ideal,
            )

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
                rejection_reason=f"Short Risk-to-Reward ratio ({rr_ratio}:1) below required threshold of {self.min_rr_ratio}:1.",
                force_close_rule=force_rule,
                **ideal,
            )

        return RiskEvaluationResult(
            action=TradeAction.SELL_SHORT,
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
            force_close_rule=force_rule,
            take_profit_mode=f"TRAILING_ATR ({self.trailing_atr_mult}x ATR)",
            breakeven_price=round(entry_price - risk_distance * self.breakeven_activation_rr, 2),
            trailing_activation_price=round(entry_price - risk_distance * self.trailing_activation_rr, 2),
            trailing_stop_distance=round(max(float(atr), entry_price * 0.002) * self.trailing_atr_mult, 2),
            **fees,
            **ideal,
        )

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
        fees = self.calculate_tw_fees(position_units * entry_price)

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
            take_profit_mode=f"TRAILING_ATR ({self.trailing_atr_mult}x ATR)",
            breakeven_price=round(entry_price + risk_distance * self.breakeven_activation_rr, 2),
            trailing_activation_price=round(entry_price + risk_distance * self.trailing_activation_rr, 2),
            trailing_stop_distance=round(max(float(atr), entry_price * 0.002) * self.trailing_atr_mult, 2),
            **fees,
            **ideal,
        )
