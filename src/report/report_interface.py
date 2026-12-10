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
    ) -> StructuredDecisionReport:
        ts = timestamp or datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

        if risk_eval.status == "APPROVED" and agent_eval.approved:
            status = "APPROVED"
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
            f"- **Immediate Entry SL / TP**: SL `${risk_eval.stop_loss:,.2f}` | TP `${risk_eval.take_profit:,.2f}` | Current RR: `{risk_eval.risk_reward_ratio:.2f}:1` (Threshold: >= {min_rr_ratio:.1f}:1)",
            f"- **ML Win Probability**: `{risk_eval.win_probability:.1%}` (Threshold: >= {min_win_rate:.1%})",
            f"- **Position Size**: `{risk_control.position_sizing_units:,.4f}` units (Risk: ${risk_control.risk_capital_usd:,.2f} | {risk_control.max_capital_risk_pct:.1f}% balance)",
            "",
            "## 2. Evidence Chain & Price Action Reasoning",
        ]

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
            markdown_report=markdown_report,
        )
