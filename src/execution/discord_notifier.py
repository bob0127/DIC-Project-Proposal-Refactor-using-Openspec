import logging
import os
from typing import Any, Dict, List, Optional
import requests
from src.execution.models import (
    AccountSummary,
    ClosedTradeRecord,
    OrderResult,
    PositionRecord,
)
from src.report.report_interface import StructuredDecisionReport

logger = logging.getLogger(__name__)

# Discord embed decimal colors
COLOR_LONG = 0x2ECC71      # Green
COLOR_SHORT = 0xE74C3C     # Red
COLOR_INFO = 0x3498DB      # Blue
COLOR_WARNING = 0xF39C12   # Orange
COLOR_NEUTRAL = 0x95A5A6   # Grey


class DiscordNotifier:
    """
    Sends rich structured embed notifications to a Discord channel via Webhook.
    When DISCORD_WEBHOOK_URL is empty, operates in safe dry-run mode (logs only).
    """

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        timeout: int = 10,
        username: str = "Hybrid TPA-Agent",
    ):
        self.webhook_url = (
            webhook_url if webhook_url is not None else os.getenv("DISCORD_WEBHOOK_URL", "")
        ).strip()
        self.timeout = timeout
        self.username = username

    @property
    def enabled(self) -> bool:
        return bool(self.webhook_url)

    def _post_embed(self, embed: Dict[str, Any], content: str = "") -> bool:
        payload: Dict[str, Any] = {
            "username": self.username,
            "embeds": [embed],
        }
        if content:
            payload["content"] = content

        if not self.enabled:
            logger.info("[Discord Dry-Run] %s", embed.get("title", "Notification"))
            return False

        try:
            resp = requests.post(self.webhook_url, json=payload, timeout=self.timeout)
            if 200 <= resp.status_code < 300:
                return True
            logger.warning(
                "Discord webhook returned status %s: %s",
                resp.status_code,
                resp.text[:300],
            )
            return False
        except Exception as exc:
            logger.error("Failed to send Discord webhook: %s", exc)
            return False

    def send_test(self) -> bool:
        embed = {
            "title": "Discord Webhook 連線測試成功",
            "description": "Hybrid TPA-Agent 台股自動交易機器人已成功連線至這個頻道。",
            "color": COLOR_INFO,
        }
        return self._post_embed(embed)

    def send_signal(
        self,
        report: StructuredDecisionReport,
        mode: str = "notify",
        order_result: Optional[OrderResult] = None,
    ) -> bool:
        is_short = report.action.upper() == "SHORT"
        color = COLOR_SHORT if is_short else COLOR_LONG
        dir_label = "做空 SHORT" if is_short else "做多 LONG"
        mode_tag = "模擬下單 PAPER" if mode == "paper" else "通知模式 NOTIFY"

        fields: List[Dict[str, Any]] = [
            {"name": "方向", "value": dir_label, "inline": True},
            {"name": "週期", "value": report.timeframe, "inline": True},
            {"name": "勝率預估 (ML)", "value": f"{report.ml_win_probability * 100:.1f}%", "inline": True},
            {"name": "進場價", "value": f"{report.entry_price:.2f}", "inline": True},
            {"name": "停損 (SL)", "value": f"{report.stop_loss:.2f}", "inline": True},
            {"name": "停利 (TP)", "value": f"{report.take_profit:.2f} (RR {report.risk_reward_ratio:.2f})", "inline": True},
        ]

        if report.breakeven_price > 0:
            fields.append(
                {
                    "name": "兩段式移動停利",
                    "value": (
                        f"保本鎖定 (1.0R): `{report.breakeven_price:.2f}`\n"
                        f"啟動追蹤 (1.5R): `{report.trailing_activation_price:.2f}`\n"
                        f"追蹤距離 (1.2x ATR): `{report.trailing_stop_distance:.2f}`"
                    ),
                    "inline": False,
                }
            )

        if order_result is not None:
            if order_result.success:
                lots = order_result.filled_quantity / 1000
                fields.append(
                    {
                        "name": "模擬成交結果",
                        "value": (
                            f"已成交 `{order_result.filled_quantity:,}` 股 ({lots:.2f} 張) "
                            f"@ `{order_result.filled_price:.2f}`\n"
                            f"手續費: `${order_result.brokerage_fee:,.0f} TWD`"
                        ),
                        "inline": False,
                    }
                )
            else:
                fields.append(
                    {
                        "name": "模擬下單略過/攔截",
                        "value": f"[{order_result.status}] {order_result.message}",
                        "inline": False,
                    }
                )
        else:
            units = int(report.risk_control.position_sizing_units)
            fields.append(
                {
                    "name": "建議部位",
                    "value": f"`{units:,}` 股 ({units / 1000:.2f} 張)｜風險 `{report.risk_control.max_capital_risk_pct:.2f}%`",
                    "inline": False,
                }
            )

        if report.reasoning_evidence:
            evidence_text = "\n".join(f"• {e}" for e in report.reasoning_evidence[:5])
            fields.append(
                {"name": "推理依據", "value": evidence_text[:1020], "inline": False}
            )

        embed = {
            "title": f"[{mode_tag}] {report.symbol} 進場訊號",
            "description": f"時間: `{report.timestamp}`｜模式: `{report.reasoning_mode}`",
            "color": color,
            "fields": fields,
        }
        return self._post_embed(embed)

    def send_trailing_update(
        self,
        pos: PositionRecord,
        old_sl: float,
        new_sl: float,
        stage: str,
    ) -> bool:
        embed = {
            "title": f"[移動停利更新] {pos.symbol} ({pos.side.value})",
            "description": f"階段: **{stage}**",
            "color": COLOR_INFO,
            "fields": [
                {"name": "原停損", "value": f"{old_sl:.2f}", "inline": True},
                {"name": "新停損", "value": f"{new_sl:.2f}", "inline": True},
                {"name": "現價", "value": f"{pos.last_price:.2f}", "inline": True},
            ],
        }
        return self._post_embed(embed)

    def send_trade_closed(self, trade: ClosedTradeRecord) -> bool:
        is_win = trade.net_pnl > 0
        color = COLOR_LONG if is_win else COLOR_SHORT
        tax_label = "當沖 0.15%" if trade.is_day_trade else "留倉 0.30%"

        embed = {
            "title": f"[模擬平倉] {trade.symbol} ({trade.side.value}) — {trade.exit_reason}",
            "description": f"淨損益: **`{trade.net_pnl:+,.0f} TWD`**",
            "color": color,
            "fields": [
                {"name": "股數", "value": f"{trade.quantity:,}", "inline": True},
                {"name": "進場價", "value": f"{trade.entry_price:.2f}", "inline": True},
                {"name": "出場價", "value": f"{trade.exit_price:.2f}", "inline": True},
                {"name": "毛損益", "value": f"{trade.gross_pnl:+,.0f}", "inline": True},
                {"name": "手續費", "value": f"{trade.brokerage_fee:,.0f}", "inline": True},
                {"name": f"證交稅 ({tax_label})", "value": f"{trade.securities_tax:,.0f}", "inline": True},
            ],
        }
        return self._post_embed(embed)

    def send_alert(self, title: str, message: str, warning: bool = True) -> bool:
        embed = {
            "title": title,
            "description": message,
            "color": COLOR_WARNING if warning else COLOR_NEUTRAL,
        }
        return self._post_embed(embed)

    def send_daily_summary(self, summary: AccountSummary, date_str: str) -> bool:
        pnl_color = COLOR_LONG if summary.realized_pnl_today >= 0 else COLOR_SHORT
        embed = {
            "title": f"[每日摘要] 台股機器人 ({date_str})",
            "description": f"模式: `{summary.mode.upper()}`",
            "color": pnl_color,
            "fields": [
                {"name": "總權益", "value": f"${summary.equity:,.0f}", "inline": True},
                {"name": "可用現金", "value": f"${summary.cash_balance:,.0f}", "inline": True},
                {"name": "今日已實現", "value": f"{summary.realized_pnl_today:+,.0f}", "inline": True},
                {"name": "累計已實現", "value": f"{summary.realized_pnl_total:+,.0f}", "inline": True},
                {"name": "未實現損益", "value": f"{summary.unrealized_pnl:+,.0f}", "inline": True},
                {"name": "持倉數", "value": str(summary.open_position_count), "inline": True},
                {
                    "name": "累計績效",
                    "value": f"平倉 `{summary.closed_trade_count}` 筆｜勝率 `{summary.win_rate * 100:.1f}%`",
                    "inline": False,
                },
            ],
        }
        return self._post_embed(embed)
