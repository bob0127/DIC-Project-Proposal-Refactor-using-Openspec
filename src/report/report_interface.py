from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from src.agent.reasoning_agent import AgentEvaluationResult
from src.engine.models import ZoneDetectionResult
from src.risk.risk_engine import RiskEvaluationResult, TradeAction


class RiskControlSummary(BaseModel):
    max_capital_risk_pct: float
    position_sizing_units: float
    risk_capital_usd: float


class StructuredDecisionReport(BaseModel):
    status: str  # "APPROVED" or "WAIT/NO_TRADE"
    timestamp: str
    symbol: str
    timeframe: str
    action: str  # "LONG" or "NO_TRADE"
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float
    ml_win_probability: float
    reasoning_evidence: List[str] = Field(default_factory=list)
    risk_control: RiskControlSummary
    rejection_reason: Optional[str] = None
    reasoning_mode: str = "rule_fallback"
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
    dynamic_sr: Dict[str, Any] = Field(default_factory=dict)
    markdown_report: str


class ReportInterface:
    """
    Synthesizes numerical parameters, ML metrics, CoT reasoning traces,
    and risk parameters into standardized JSON contracts and readable Markdown briefs.
    """

    @staticmethod
    def generate_report(
        symbol: str,
        timeframe: str,
        current_price: float,
        agent_eval: AgentEvaluationResult,
        risk_eval: RiskEvaluationResult,
        timestamp: Optional[str] = None,
        min_rr_ratio: float = 2.0,
        min_win_rate: float = 0.65,
        dynamic_sr: Optional[Dict[str, Any]] = None,
    ) -> StructuredDecisionReport:
        ts = timestamp or datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

        if risk_eval.status == "APPROVED" and agent_eval.approved:
            status = "APPROVED"
            if risk_eval.action == TradeAction.SELL_SHORT:
                action = "SHORT"
            else:
                action = "LONG"
            rejection_reason = None
            evidence = agent_eval.evidence
        else:
            status = "WAIT/NO_TRADE"
            action = "NO_TRADE"
            rejection_reason = risk_eval.rejection_reason or agent_eval.conflict_reason or "Risk or structural criteria not met."
            evidence = []

        risk_control = RiskControlSummary(
            max_capital_risk_pct=round(float(risk_eval.risk_capital / max(risk_eval.account_balance, 1.0) * 100.0), 2),
            position_sizing_units=risk_eval.position_size_units,
            risk_capital_usd=risk_eval.risk_capital,
        )

        mode_label = (
            f"{agent_eval.mode_used} ({agent_eval.llm_model})"
            if agent_eval.llm_model
            else agent_eval.mode_used
        )

        diff_pct = (
            ((risk_eval.ideal_entry_price - current_price) / current_price * 100.0)
            if current_price > 0 and risk_eval.ideal_entry_price > 0
            else 0.0
        )

        # Build Markdown Trade Brief
        md_lines = [
            f"# Hybrid TPA-Agent Decision Brief: {symbol} ({timeframe})",
            f"**Decision Status**: `[{status}]` | **Action**: `{action}` | **Time**: `{ts}` | **Reasoner**: `{mode_label}`",
            "",
            "## 1. Trade Execution Parameters",
            f"- **Current Price**: ${current_price:,.2f}",
            f"- **Ideal Entry Price**: **${risk_eval.ideal_entry_price:,.2f}** ({diff_pct:+.2f}% vs. current) — *{risk_eval.ideal_entry_note}*",
            f"  - Ideal Plan -> SL: `${risk_eval.ideal_stop_loss:,.2f}` | TP: `${risk_eval.ideal_take_profit:,.2f}` | Ideal RR: `{risk_eval.ideal_risk_reward_ratio:.2f}:1`",
            f"- **Immediate Entry SL / TP**: SL `${risk_eval.stop_loss:,.2f}` | Target Zone `${risk_eval.take_profit:,.2f}` | Current RR: `{risk_eval.risk_reward_ratio:.2f}:1` (Threshold: >= {min_rr_ratio:.1f}:1)",
            f"- **Exit Strategy**: `{risk_eval.take_profit_mode}`"
            + (
                f" (Breakeven @ `${risk_eval.breakeven_price:,.2f}` | Trail Start @ `${risk_eval.trailing_activation_price:,.2f}` | Trail Offset: `${risk_eval.trailing_stop_distance:,.2f}`)"
                if risk_eval.trailing_stop_distance > 0
                else ""
            ),
            f"- **ML Win Probability**: `{risk_eval.win_probability:.1%}` (Threshold: >= {min_win_rate:.1%})",
            f"- **Position Size**: `{risk_control.position_sizing_units:,.4f}` units (Risk: ${risk_control.risk_capital_usd:,.2f} | {risk_control.max_capital_risk_pct:.1f}% balance)",
        ]

        if risk_eval.force_close_rule:
            md_lines.append(f"- **Intraday Short Rule**: `{risk_eval.force_close_rule}`")
        if risk_eval.overnight_hold_advice:
            md_lines.append(
                f"- **Continuation & Hold Advice (Score: {risk_eval.continuation_score:.0f}/100)**: {risk_eval.overnight_hold_advice}"
            )
        if risk_eval.day_trade_tax_twd > 0 or risk_eval.overnight_tax_twd > 0:
            md_lines.append(
                f"- **TWSE Fee & Halved Tax Estimate**: Day-Trade Tax `0.15%` (`${risk_eval.day_trade_tax_twd:,.2f}`) vs. Standard `0.30%` (`${risk_eval.overnight_tax_twd:,.2f}`) | **Tax Saved**: `${risk_eval.day_trade_tax_saved_twd:,.2f}` | Est. Brokerage: `${risk_eval.brokerage_fee_twd:,.2f}`"
            )

        if dynamic_sr:
            sr_parts = []
            for sma_k, sma_v in (dynamic_sr.get("sma_levels") or {}).items():
                sr_parts.append(f"{sma_k} `${sma_v:,.2f}`")
            sma_align = dynamic_sr.get("sma_alignment")
            if sma_align:
                sr_parts.append(f"Alignment: `{sma_align}`")
            if sr_parts:
                md_lines.append("- **Dynamic SMA Regime**: " + " | ".join(sr_parts))

        md_lines.extend(["", "## 2. Evidence Chain & Price Action Reasoning"])

        if status == "APPROVED":
            for ev in evidence:
                md_lines.append(f"- [CONFIRMED] {ev}")
        else:
            md_lines.append(f"- [REJECTED] {rejection_reason}")
            md_lines.append("- Action: Standing aside in cash. Waiting for clear market structure alignment.")

        md_lines.append("")
        md_lines.append("## 3. CoT Audit Trail")
        for step in agent_eval.reasoning_steps:
            md_lines.append(f"> {step}")

        markdown_report = "\n".join(md_lines)

        return StructuredDecisionReport(
            status=status,
            timestamp=ts,
            symbol=symbol,
            timeframe=timeframe,
            action=action,
            entry_price=current_price,
            stop_loss=risk_eval.stop_loss,
            take_profit=risk_eval.take_profit,
            risk_reward_ratio=risk_eval.risk_reward_ratio,
            ml_win_probability=risk_eval.win_probability,
            reasoning_evidence=evidence,
            risk_control=risk_control,
            rejection_reason=rejection_reason,
            reasoning_mode=mode_label,
            ideal_entry_price=risk_eval.ideal_entry_price,
            ideal_stop_loss=risk_eval.ideal_stop_loss,
            ideal_take_profit=risk_eval.ideal_take_profit,
            ideal_risk_reward_ratio=risk_eval.ideal_risk_reward_ratio,
            ideal_entry_note=risk_eval.ideal_entry_note,
            day_trade_tax_twd=risk_eval.day_trade_tax_twd,
            overnight_tax_twd=risk_eval.overnight_tax_twd,
            day_trade_tax_saved_twd=risk_eval.day_trade_tax_saved_twd,
            brokerage_fee_twd=risk_eval.brokerage_fee_twd,
            overnight_hold_advice=risk_eval.overnight_hold_advice,
            continuation_score=risk_eval.continuation_score,
            force_close_rule=risk_eval.force_close_rule,
            take_profit_mode=risk_eval.take_profit_mode,
            breakeven_price=risk_eval.breakeven_price,
            trailing_activation_price=risk_eval.trailing_activation_price,
            trailing_stop_distance=risk_eval.trailing_stop_distance,
            dynamic_sr=dynamic_sr or {},
            markdown_report=markdown_report,
        )
