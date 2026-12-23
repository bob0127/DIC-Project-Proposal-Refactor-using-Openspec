from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ExecutionMode(str, Enum):
    NOTIFY = "notify"
    PAPER = "paper"
    LIVE = "live"


class PositionSide(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class KillSwitchConfig:
    max_open_positions: int = 3
    max_daily_loss_pct: float = 0.03  # 3% of starting capital per day
    min_cash_reserve_pct: float = 0.10


@dataclass
class OrderRequest:
    symbol: str
    side: PositionSide
    quantity: int  # Shares (台股: 1 張 = 1000 股)
    price: float
    stop_loss: float
    take_profit: float
    atr: float = 0.0
    timestamp: str = ""
    signal_key: str = ""
    note: str = ""


@dataclass
class OrderResult:
    success: bool
    order_id: str
    symbol: str
    side: PositionSide
    filled_quantity: int
    filled_price: float
    status: str  # "FILLED", "REJECTED", "SKIPPED"
    message: str = ""
    brokerage_fee: float = 0.0


@dataclass
class PositionRecord:
    position_id: int
    symbol: str
    side: PositionSide
    quantity: int
    entry_price: float
    initial_sl: float
    current_sl: float
    take_profit: float
    peak_or_trough: float
    atr_at_entry: float
    entry_time: str
    entry_date: str
    breakeven_locked: bool = False
    trailing_active: bool = False
    last_price: float = 0.0
    unrealized_pnl: float = 0.0


@dataclass
class ClosedTradeRecord:
    trade_id: int
    symbol: str
    side: PositionSide
    quantity: int
    entry_price: float
    exit_price: float
    entry_time: str
    exit_time: str
    gross_pnl: float
    brokerage_fee: float
    securities_tax: float
    net_pnl: float
    is_day_trade: bool
    exit_reason: str


@dataclass
class AccountSummary:
    mode: str
    initial_capital: float
    cash_balance: float
    positions_market_value: float
    unrealized_pnl: float
    realized_pnl_total: float
    realized_pnl_today: float
    equity: float
    open_position_count: int
    closed_trade_count: int
    win_count: int = 0
    win_rate: float = 0.0
    extra: dict = field(default_factory=dict)
