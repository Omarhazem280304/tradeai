"""Wiring. One Context object owns every component; the AI only receives `ctx.tools`."""
from __future__ import annotations

from .alerts import AlertEngine
from .ai.llm import LLMClient, make_client
from .ai.tools import ToolBox
from .brokers.paper import PaperBroker
from .config import Settings, load_settings
from .data.hub import DataHub
from .execution import ExecutionService
from .memory.db import MemoryDB
from .modes import Mode, ModeController
from .learning.service import LearningService
from .risk import RiskManager


class Context:
    def __init__(self, settings: Settings, llm: LLMClient | None = None):
        self.settings = settings
        self.db = MemoryDB(settings.db_path)
        self.hub = DataHub(settings)
        self.risk = RiskManager(settings.risk, self.db, settings.allow_short)
        self.modes = ModeController(settings, self.db)
        self.paper = PaperBroker(self.db, settings, "paper")             # trades the LLM-approved signals
        self.paper_rules = PaperBroker(self.db, settings, "paper_rules")  # every rule signal (baseline)
        self.live = None
        self.llm = llm or make_client(settings.llm)
        self.learning = LearningService(self)
        self.alerts = AlertEngine(self)
        self.execution = ExecutionService(self)
        self.tools = ToolBox(self)
        for b in (self.paper, self.paper_rules):
            b.on_close = self.learning.on_trade_closed
        self.risk.on_kill = lambda scope, reason: self.modes.demote(Mode.PAPER, f"kill switch [{scope}]: {reason}") if scope == "live" else None

    def attach_live(self, broker):
        self.live = broker

    def price_of(self, symbol: str) -> float:
        return self.hub.latest_price(symbol, self.settings.timeframe)


def build_context(config_path: str | None = "config/settings.yaml", llm: LLMClient | None = None, **overrides) -> Context:
    return Context(load_settings(config_path, **overrides), llm)
