from abc import ABC, abstractmethod
from typing import List, Optional
from src.execution.models import (
    AccountSummary,
    ClosedTradeRecord,
    OrderRequest,
    OrderResult,
    PositionRecord,
)


class BrokerInterface(ABC):
    """
    Unified execution adapter interface.
    Implement this interface to swap seamlessly between:
    - PaperBroker (local SQLite simulation)
    - ShioajiBroker (永豐金證券台股 API, future live integration)
    """

    @abstractmethod
    def place_order(self, request: OrderRequest) -> OrderResult:
        """Submit an opening order."""

    @abstractmethod
    def close_position(
        self,
        symbol: str,
        price: float,
        timestamp: str,
        reason: str = "MANUAL",
    ) -> Optional[ClosedTradeRecord]:
        """Close an open position for the given symbol."""

    @abstractmethod
    def get_positions(self) -> List[PositionRecord]:
        """Return all currently open positions."""

    @abstractmethod
    def get_account_summary(self, date_str: Optional[str] = None) -> AccountSummary:
        """Return current cash, equity, PnL, and position counts."""


class LiveBrokerNotConfiguredError(RuntimeError):
    """Raised when EXECUTION_MODE=live is selected before a real broker adapter is wired."""


class ShioajiBrokerStub(BrokerInterface):
    """
    Placeholder adapter for future Taiwan stock live API integration (永豐金 Shioaji).
    To enable live trading later:
      1. `pip install shioaji`
      2. Configure `SHIOAJI_API_KEY`, `SHIOAJI_SECRET_KEY`, `SHIOAJI_CA_PATH`, `SHIOAJI_CA_PASSWD`
      3. Implement login, contract lookup, order placement, and position sync here.
    """

    def _not_ready(self) -> None:
        raise LiveBrokerNotConfiguredError(
            "尚未串接真實券商 API (ShioajiBrokerStub)。"
            "請先使用 --mode notify 或 --mode paper，待申請完成後再實作 src/execution/broker_interface.py。"
        )

    def place_order(self, request: OrderRequest) -> OrderResult:
        self._not_ready()
        raise AssertionError("unreachable")

    def close_position(
        self,
        symbol: str,
        price: float,
        timestamp: str,
        reason: str = "MANUAL",
    ) -> Optional[ClosedTradeRecord]:
        self._not_ready()
        raise AssertionError("unreachable")

    def get_positions(self) -> List[PositionRecord]:
        self._not_ready()
        raise AssertionError("unreachable")

    def get_account_summary(self, date_str: Optional[str] = None) -> AccountSummary:
        self._not_ready()
        raise AssertionError("unreachable")
