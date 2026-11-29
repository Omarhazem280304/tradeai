from __future__ import annotations

from abc import ABC, abstractmethod


class Broker(ABC):
    kind = "paper"      # 'paper' | 'live'
    scope = "paper"

    @abstractmethod
    def account(self, prices: dict | None = None) -> dict:
        """-> {'equity': float, 'cash': float, 'positions': [{'symbol','side','qty','entry','stop','tp','strategy'}]}"""

    @abstractmethod
    def place(self, order, price: float, ts) -> dict: ...

    @abstractmethod
    def close(self, symbol: str, price: float, ts, reason: str = "manual") -> dict | None: ...

    def on_bars(self, symbol: str, df) -> list:
        return []   # live brokers: exits happen exchange-side
