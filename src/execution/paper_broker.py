import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, Iterator, List, Optional, Tuple
from src.execution.broker_interface import BrokerInterface
from src.execution.models import (
    AccountSummary,
    ClosedTradeRecord,
    KillSwitchConfig,
    OrderRequest,
    OrderResult,
    PositionRecord,
    PositionSide,
)
from src.risk.risk_engine import RiskManagementEngine


def round_tw_quantity(
    raw_units: float,
    allow_odd_lot: bool = True,
    lot_size: int = 1000,
) -> int:
    """
    Rounds target share count for Taiwan stocks:
    - Prefers whole lots (multiples of 1000 shares).
    - If raw_units < 1000 and allow_odd_lot=True, returns integer odd-lot shares (min 1).
    """
    if raw_units <= 0:
        return 0
    whole_lots = int(raw_units // lot_size)
    if whole_lots >= 1:
        return whole_lots * lot_size
    if allow_odd_lot:
        return max(1, int(raw_units))
    return 0


class PaperBroker(BrokerInterface):
    """
    SQLite-backed paper trading broker for Taiwan stocks (TWSE/TPEx).
    Reuses RiskManagementEngine for two-phase ATR trailing stops and TW fee/tax calculations.
    """

    def __init__(
        self,
        db_path: str = "data/paper_trading.db",
        initial_capital: float = 1_000_000.0,
        broker_discount: float = 0.6,
        allow_odd_lot: bool = True,
        kill_switch: Optional[KillSwitchConfig] = None,
        risk_engine: Optional[RiskManagementEngine] = None,
    ):
        self.db_path = db_path
        self.initial_capital = float(initial_capital)
        self.broker_discount = float(broker_discount)
        self.allow_odd_lot = allow_odd_lot
        self.kill_switch = kill_switch or KillSwitchConfig()
        self.risk_engine = risk_engine or RiskManagementEngine()

        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS account_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital REAL NOT NULL,
                    cash_balance REAL NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS positions (
                    position_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL UNIQUE,
                    side TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    initial_sl REAL NOT NULL,
                    current_sl REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    peak_or_trough REAL NOT NULL,
                    atr_at_entry REAL NOT NULL,
                    entry_time TEXT NOT NULL,
                    entry_date TEXT NOT NULL,
                    breakeven_locked INTEGER NOT NULL DEFAULT 0,
                    trailing_active INTEGER NOT NULL DEFAULT 0,
                    last_price REAL NOT NULL DEFAULT 0.0,
                    entry_fee REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS closed_trades (
                    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    entry_time TEXT NOT NULL,
                    exit_time TEXT NOT NULL,
                    exit_date TEXT NOT NULL,
                    gross_pnl REAL NOT NULL,
                    brokerage_fee REAL NOT NULL,
                    securities_tax REAL NOT NULL,
                    net_pnl REAL NOT NULL,
                    is_day_trade INTEGER NOT NULL,
                    exit_reason TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS processed_signals (
                    signal_key TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            cur = conn.execute("SELECT id FROM account_state WHERE id = 1")
            if cur.fetchone() is None:
                now = datetime.now().isoformat(timespec="seconds")
                conn.execute(
                    "INSERT INTO account_state (id, initial_capital, cash_balance, updated_at) VALUES (1, ?, ?, ?)",
                    (self.initial_capital, self.initial_capital, now),
                )

    def _one_side_fee(self, notional: float) -> float:
        fee = notional * 0.001425 * self.broker_discount
        return round(max(20.0, fee), 2) if notional > 0 else 0.0

    def _extract_date(self, timestamp: str) -> str:
        if timestamp and len(timestamp) >= 10:
            return timestamp[:10]
        return datetime.now().strftime("%Y-%m-%d")

    def has_processed_signal(self, signal_key: str) -> bool:
        if not signal_key:
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT 1 FROM processed_signals WHERE signal_key = ?",
                (signal_key,),
            )
            return cur.fetchone() is not None

    def mark_signal_processed(self, signal_key: str, symbol: str, action: str) -> None:
        if not signal_key:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO processed_signals (signal_key, symbol, action, created_at) VALUES (?, ?, ?, ?)",
                (signal_key, symbol, action, datetime.now().isoformat(timespec="seconds")),
            )

    def _check_kill_switch(self, symbol: str, date_str: str) -> Optional[str]:
        with self._connect() as conn:
            cur = conn.execute("SELECT COUNT(*) AS cnt FROM positions")
            open_cnt = int(cur.fetchone()["cnt"])
            if open_cnt >= self.kill_switch.max_open_positions:
                return f"已達最大同時持倉上限 ({open_cnt}/{self.kill_switch.max_open_positions})"

            cur = conn.execute(
                "SELECT 1 FROM positions WHERE symbol = ?",
                (symbol,),
            )
            if cur.fetchone() is not None:
                return f"{symbol} 已有未平倉部位"

            cur = conn.execute(
                "SELECT COALESCE(SUM(net_pnl), 0.0) AS pnl FROM closed_trades WHERE exit_date = ?",
                (date_str,),
            )
            daily_pnl = float(cur.fetchone()["pnl"])
            max_loss = -self.initial_capital * self.kill_switch.max_daily_loss_pct
            if daily_pnl <= max_loss:
                return f"觸發單日虧損熔斷 (今日 {daily_pnl:,.0f} <= {max_loss:,.0f} TWD)"

        return None

    def place_order(self, request: OrderRequest) -> OrderResult:
        order_id = f"PAPER-{uuid.uuid4().hex[:8].upper()}"
        ts = request.timestamp or datetime.now().isoformat(timespec="seconds")
        date_str = self._extract_date(ts)

        reason = self._check_kill_switch(request.symbol, date_str)
        if reason is not None:
            return OrderResult(
                success=False,
                order_id=order_id,
                symbol=request.symbol,
                side=request.side,
                filled_quantity=0,
                filled_price=0.0,
                status="REJECTED",
                message=reason,
            )

        qty = round_tw_quantity(request.quantity, allow_odd_lot=self.allow_odd_lot)
        if qty <= 0 or request.price <= 0:
            return OrderResult(
                success=False,
                order_id=order_id,
                symbol=request.symbol,
                side=request.side,
                filled_quantity=0,
                filled_price=0.0,
                status="REJECTED",
                message="計算後股數為 0 或價格無效",
            )

        notional = qty * request.price
        entry_fee = self._one_side_fee(notional)
        reserve = self.initial_capital * self.kill_switch.min_cash_reserve_pct

        with self._connect() as conn:
            row = conn.execute("SELECT cash_balance FROM account_state WHERE id = 1").fetchone()
            cash = float(row["cash_balance"])
            required_cash = notional + entry_fee
            if cash - required_cash < reserve:
                return OrderResult(
                    success=False,
                    order_id=order_id,
                    symbol=request.symbol,
                    side=request.side,
                    filled_quantity=0,
                    filled_price=0.0,
                    status="REJECTED",
                    message=f"可用現金不足 (現金 {cash:,.0f}, 需 {required_cash:,.0f}, 保留 {reserve:,.0f})",
                )

            new_cash = cash - required_cash
            conn.execute(
                "UPDATE account_state SET cash_balance = ?, updated_at = ? WHERE id = 1",
                (round(new_cash, 2), datetime.now().isoformat(timespec="seconds")),
            )
            atr_safe = request.atr if request.atr > 0 else abs(request.price - request.stop_loss)
            conn.execute(
                """
                INSERT INTO positions (
                    symbol, side, quantity, entry_price, initial_sl, current_sl,
                    take_profit, peak_or_trough, atr_at_entry, entry_time, entry_date,
                    breakeven_locked, trailing_active, last_price, entry_fee
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
                """,
                (
                    request.symbol,
                    request.side.value,
                    qty,
                    round(request.price, 2),
                    round(request.stop_loss, 2),
                    round(request.stop_loss, 2),
                    round(request.take_profit, 2),
                    round(request.price, 2),
                    round(atr_safe, 4),
                    ts,
                    date_str,
                    round(request.price, 2),
                    entry_fee,
                ),
            )

        return OrderResult(
            success=True,
            order_id=order_id,
            symbol=request.symbol,
            side=request.side,
            filled_quantity=qty,
            filled_price=round(request.price, 2),
            status="FILLED",
            message=f"模擬成交 {qty:,} 股 @ {request.price:.2f}",
            brokerage_fee=entry_fee,
        )

    def _row_to_position(self, row: sqlite3.Row) -> PositionRecord:
        side = PositionSide(row["side"])
        last_price = float(row["last_price"]) if row["last_price"] else float(row["entry_price"])
        entry_price = float(row["entry_price"])
        qty = int(row["quantity"])
        if side == PositionSide.LONG:
            unrealized = (last_price - entry_price) * qty
        else:
            unrealized = (entry_price - last_price) * qty
        return PositionRecord(
            position_id=int(row["position_id"]),
            symbol=row["symbol"],
            side=side,
            quantity=qty,
            entry_price=entry_price,
            initial_sl=float(row["initial_sl"]),
            current_sl=float(row["current_sl"]),
            take_profit=float(row["take_profit"]),
            peak_or_trough=float(row["peak_or_trough"]),
            atr_at_entry=float(row["atr_at_entry"]),
            entry_time=row["entry_time"],
            entry_date=row["entry_date"],
            breakeven_locked=bool(row["breakeven_locked"]),
            trailing_active=bool(row["trailing_active"]),
            last_price=last_price,
            unrealized_pnl=round(unrealized, 2),
        )

    def get_positions(self) -> List[PositionRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM positions ORDER BY position_id ASC").fetchall()
            return [self._row_to_position(r) for r in rows]

    def close_position(
        self,
        symbol: str,
        price: float,
        timestamp: str,
        reason: str = "MANUAL",
    ) -> Optional[ClosedTradeRecord]:
        exit_date = self._extract_date(timestamp)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM positions WHERE symbol = ?", (symbol,)).fetchone()
            if row is None:
                return None

            side = PositionSide(row["side"])
            qty = int(row["quantity"])
            entry_price = float(row["entry_price"])
            entry_date = row["entry_date"]
            entry_fee = float(row["entry_fee"])

            exit_notional = qty * float(price)
            exit_fee = self._one_side_fee(exit_notional)
            total_fee = round(entry_fee + exit_fee, 2)

            is_day_trade = entry_date == exit_date
            fee_info = self.risk_engine.calculate_tw_fees(exit_notional)
            tax = fee_info["day_trade_tax_twd"] if is_day_trade else fee_info["overnight_tax_twd"]

            if side == PositionSide.LONG:
                gross_pnl = (float(price) - entry_price) * qty
            else:
                gross_pnl = (entry_price - float(price)) * qty

            gross_pnl = round(gross_pnl, 2)
            net_pnl = round(gross_pnl - total_fee - tax, 2)

            # Return principal locked on entry + gross PnL - exit costs
            entry_notional = qty * entry_price
            cash_delta = entry_notional + gross_pnl - exit_fee - tax

            acct = conn.execute("SELECT cash_balance FROM account_state WHERE id = 1").fetchone()
            new_cash = round(float(acct["cash_balance"]) + cash_delta, 2)
            conn.execute(
                "UPDATE account_state SET cash_balance = ?, updated_at = ? WHERE id = 1",
                (new_cash, datetime.now().isoformat(timespec="seconds")),
            )

            cur = conn.execute(
                """
                INSERT INTO closed_trades (
                    symbol, side, quantity, entry_price, exit_price,
                    entry_time, exit_time, exit_date, gross_pnl,
                    brokerage_fee, securities_tax, net_pnl, is_day_trade, exit_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    side.value,
                    qty,
                    entry_price,
                    round(float(price), 2),
                    row["entry_time"],
                    timestamp,
                    exit_date,
                    gross_pnl,
                    total_fee,
                    tax,
                    net_pnl,
                    1 if is_day_trade else 0,
                    reason,
                ),
            )
            trade_id = int(cur.lastrowid)
            conn.execute("DELETE FROM positions WHERE position_id = ?", (row["position_id"],))

        return ClosedTradeRecord(
            trade_id=trade_id,
            symbol=symbol,
            side=side,
            quantity=qty,
            entry_price=entry_price,
            exit_price=round(float(price), 2),
            entry_time=row["entry_time"],
            exit_time=timestamp,
            gross_pnl=gross_pnl,
            brokerage_fee=total_fee,
            securities_tax=tax,
            net_pnl=net_pnl,
            is_day_trade=is_day_trade,
            exit_reason=reason,
        )

    def evaluate_position_bar(
        self,
        symbol: str,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        timestamp: str,
        force_close_short_hhmm: str = "13:20",
    ) -> Tuple[Optional[ClosedTradeRecord], Optional[Dict[str, object]]]:
        """
        Evaluates an open position against the latest market bar:
        1. Forced intraday close for SHORT positions at or after 13:20 (TW day-trade rule).
        2. Stop-loss / take-profit hit check.
        3. Two-phase ATR trailing stop update (breakeven @ 1.0R, trailing @ 1.5R).

        Returns:
            (closed_trade_or_None, trailing_update_info_or_None)
        """
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM positions WHERE symbol = ?", (symbol,)).fetchone()
            if row is None:
                return None, None
            pos = self._row_to_position(row)

        # 1. Forced close for TW day-trade short positions at/after 13:20
        if pos.side == PositionSide.SHORT and force_close_short_hhmm:
            hhmm = timestamp[11:16] if len(timestamp) >= 16 else ""
            if hhmm >= force_close_short_hhmm:
                closed = self.close_position(
                    symbol=symbol,
                    price=bar_close,
                    timestamp=timestamp,
                    reason="FORCE_CLOSE_1320",
                )
                return closed, None

        # 2. Check SL/TP hits
        if pos.side == PositionSide.LONG:
            if bar_low <= pos.current_sl:
                reason = "TRAILING_STOP" if pos.trailing_active else ("BREAKEVEN_STOP" if pos.breakeven_locked else "STOP_LOSS")
                return self.close_position(symbol, pos.current_sl, timestamp, reason), None
            if pos.take_profit > 0 and bar_high >= pos.take_profit:
                return self.close_position(symbol, pos.take_profit, timestamp, "TAKE_PROFIT"), None
            new_peak = max(pos.peak_or_trough, bar_high)
            risk_dist = max(pos.entry_price - pos.initial_sl, 1e-6)
            gain = new_peak - pos.entry_price
        else:
            if bar_high >= pos.current_sl:
                reason = "TRAILING_STOP" if pos.trailing_active else ("BREAKEVEN_STOP" if pos.breakeven_locked else "STOP_LOSS")
                return self.close_position(symbol, pos.current_sl, timestamp, reason), None
            if pos.take_profit > 0 and bar_low <= pos.take_profit:
                return self.close_position(symbol, pos.take_profit, timestamp, "TAKE_PROFIT"), None
            new_peak = min(pos.peak_or_trough, bar_low)
            risk_dist = max(pos.initial_sl - pos.entry_price, 1e-6)
            gain = pos.entry_price - new_peak

        # 3. Monotonic two-phase trailing stop update
        new_sl = self.risk_engine.update_trailing_stop(
            side=pos.side.value,
            entry_price=pos.entry_price,
            initial_sl=pos.initial_sl,
            current_sl=pos.current_sl,
            peak_or_trough=new_peak,
            atr=pos.atr_at_entry,
        )
        new_be = pos.breakeven_locked or (gain >= risk_dist * self.risk_engine.breakeven_activation_rr)
        new_trail = pos.trailing_active or (gain >= risk_dist * self.risk_engine.trailing_activation_rr)

        sl_improved = (
            (pos.side == PositionSide.LONG and new_sl > pos.current_sl)
            or (pos.side == PositionSide.SHORT and new_sl < pos.current_sl)
        )

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE positions
                SET peak_or_trough = ?, current_sl = ?, breakeven_locked = ?, trailing_active = ?, last_price = ?
                WHERE position_id = ?
                """,
                (
                    round(new_peak, 2),
                    round(new_sl, 2),
                    1 if new_be else 0,
                    1 if new_trail else 0,
                    round(bar_close, 2),
                    pos.position_id,
                ),
            )

        update_info = None
        if sl_improved:
            pos.last_price = round(bar_close, 2)
            stage = "ATR 移動追蹤 (1.5R)" if new_trail else "保本鎖定 (1.0R)"
            update_info = {
                "position": pos,
                "old_sl": pos.current_sl,
                "new_sl": new_sl,
                "stage": stage,
            }

        return None, update_info

    def get_account_summary(self, date_str: Optional[str] = None) -> AccountSummary:
        target_date = date_str or datetime.now().strftime("%Y-%m-%d")
        positions = self.get_positions()
        with self._connect() as conn:
            acct = conn.execute(
                "SELECT initial_capital, cash_balance FROM account_state WHERE id = 1"
            ).fetchone()
            initial_cap = float(acct["initial_capital"])
            cash = float(acct["cash_balance"])

            total_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(net_pnl), 0.0) AS pnl, "
                "COALESCE(SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END), 0) AS wins "
                "FROM closed_trades"
            ).fetchone()
            today_row = conn.execute(
                "SELECT COALESCE(SUM(net_pnl), 0.0) AS pnl FROM closed_trades WHERE exit_date = ?",
                (target_date,),
            ).fetchone()

        locked_principal = sum(p.entry_price * p.quantity for p in positions)
        unrealized = sum(p.unrealized_pnl for p in positions)
        closed_cnt = int(total_row["cnt"])
        wins = int(total_row["wins"])
        win_rate = (wins / closed_cnt) if closed_cnt > 0 else 0.0
        equity = round(cash + locked_principal + unrealized, 2)

        return AccountSummary(
            mode="paper",
            initial_capital=initial_cap,
            cash_balance=round(cash, 2),
            positions_market_value=round(locked_principal + unrealized, 2),
            unrealized_pnl=round(unrealized, 2),
            realized_pnl_total=round(float(total_row["pnl"]), 2),
            realized_pnl_today=round(float(today_row["pnl"]), 2),
            equity=equity,
            open_position_count=len(positions),
            closed_trade_count=closed_cnt,
            win_count=wins,
            win_rate=round(win_rate, 4),
        )
