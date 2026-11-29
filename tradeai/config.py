"""Immutable settings. The AI layer only ever sees read-only copies of these."""
from __future__ import annotations

import hashlib
import json
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RiskLimits:
    max_risk_per_trade_pct: float = 0.5   # of equity, measured to the stop
    max_position_pct: float = 10.0        # notional per position, % of equity
    max_open_positions: int = 3
    max_daily_loss_pct: float = 2.0       # halts new trades for the day
    max_drawdown_pct: float = 10.0        # trips the kill switch
    max_trades_per_day: int = 10
    max_leverage: float = 1.0
    require_stop_loss: bool = True
    min_order_usd: float = 10.0           # ideas adapted from trader-skill (MIT), see NOTICE
    cash_buffer_pct: float = 10.0         # equity share that must stay un-invested after the order


@dataclass(frozen=True)
class CostModel:
    commission_pct: float = 0.10          # per side
    slippage_pct: float = 0.05            # per side
    latency_bars: int = 1                 # signal at close t -> fill at open t+1


@dataclass(frozen=True)
class ValidationRules:
    holdout_frac: float = 0.20
    n_folds: int = 5
    train_mult: int = 3                   # train window = train_mult * test window
    min_oos_trades: int = 30
    min_oos_sharpe: float = 0.5
    min_dsr: float = 0.90
    max_oos_drawdown_pct: float = 25.0
    min_profitable_folds: float = 0.6
    min_is_oos_ratio: float = 0.4
    min_holdout_trades: int = 8
    min_holdout_sharpe: float = 0.0
    max_grid: int = 200


@dataclass(frozen=True)
class PhaseGates:
    min_paper_days: int = 30
    min_paper_trades: int = 50
    min_paper_vs_backtest: float = 0.5
    min_live_days: int = 30
    min_live_trades: int = 30
    min_live_vs_paper: float = 0.7
    auth_ttl_hours: int = 24
    approval_ttl_min: int = 30


@dataclass(frozen=True)
class LearningConfig:
    """Evidence bars for acting on a mistake. One trade can NEVER trigger any of these."""
    normal_loss_r: float = 1.25           # losses up to this many R are normal variance, not a 'mistake'
    slippage_factor: float = 2.0          # realised slippage > factor * assumed -> process anomaly
    min_cases_for_check: int = 5          # failure cases (same cause/strategy/regime) before a check may go active
    min_case_days: int = 3                # ...spread over at least this many distinct days
    check_min_matches: int = 10           # closed trades matching the check needed to evaluate it
    check_min_holdout_matches: int = 5    # of those, trades NOT used to create the check (confirmation sample)
    min_cases_for_change: int = 5         # failure cases a strategy-change proposal must cite (if it cites any)
    min_change_improvement_sharpe: float = 0.1
    min_fold_win_frac: float = 0.6        # candidate must beat the base in this share of walk-forward folds
    max_dd_worsening: float = 1.25        # candidate OOS drawdown may be at most this multiple of the base
    rollback_min_trades: int = 20         # live-paper trades of a new version before auto-rollback is evaluated


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "mock"                # anthropic | openai (any OpenAI-compatible) | mock
    fast_model: str = "claude-haiku-5-5"  # routine trade decisions
    smart_model: str = "claude-sonnet-5-5"  # research
    base_url: str | None = None
    api_key_env: str = "LLM_API_KEY"
    daily_token_budget: int = 200_000
    max_tokens_decision: int = 300
    max_tokens_research: int = 1500
    max_steps_research: int = 12


@dataclass(frozen=True)
class ComputerConfig:
    """Desktop 'computer use'. OFF by default. It is an observation/assist tool, never an order path:
    orders only ever go through ExecutionService (risk gate + modes + approvals)."""
    enabled: bool = False
    allow_input: bool = False             # clicks/typing need this AND an allowed, non-blocked window
    max_actions_per_hour: int = 30
    max_px: int = 768                     # screenshots are downscaled (fewer tokens, less data)
    allowed_apps: tuple = ()              # window-title substrings input is permitted in; empty = no input anywhere
    blocked_titles: tuple = ("expert option", "expertoption", "binance", "bybit", "okx", "kraken", "coinbase", "metatrader", "mt5",
                             "interactive brokers", "alpaca", "robinhood", "wallet", "metamask", "bank", "password", "paypal",
                             "authenticator", "login", "sign in", "checkout", "payment")


@dataclass(frozen=True)
class Settings:
    data_dir: str = "var"
    initial_equity: float = 10_000.0
    initial_mode: str = "paper"
    allow_short: bool = False
    asset_class: str = "crypto"           # crypto | fx | stock
    live_enabled: bool = False
    data_source: str = "auto"             # auto | ccxt:binance | yfinance | synthetic | local
    symbols: tuple = ("BTC/USDT",)
    timeframe: str = "1h"
    risk: RiskLimits = field(default_factory=RiskLimits)
    costs: CostModel = field(default_factory=CostModel)
    validation: ValidationRules = field(default_factory=ValidationRules)
    gates: PhaseGates = field(default_factory=PhaseGates)
    learning: LearningConfig = field(default_factory=LearningConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    computer_use: ComputerConfig = field(default_factory=ComputerConfig)

    @property
    def db_path(self) -> str:
        return str(Path(self.data_dir) / "memory.sqlite")

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:12]


def _build(cls, data):
    data = dict(data or {})
    names = {f.name: f for f in fields(cls)}
    for k in data:
        if k not in names:
            raise ValueError(f"unknown config key '{k}' in {cls.__name__}")
    kwargs = {}
    for k, v in data.items():
        f = names[k]
        default = f.default if f.default is not MISSING else f.default_factory()
        if is_dataclass(default):
            kwargs[k] = _build(type(default), v)
        elif isinstance(default, tuple):
            kwargs[k] = tuple(v)
        elif default is None or v is None:
            kwargs[k] = v
        else:
            kwargs[k] = type(default)(v)
    return cls(**kwargs)


def load_settings(path: str | None = None, **overrides) -> Settings:
    data = {}
    if path and Path(path).exists():
        data = yaml.safe_load(Path(path).read_text()) or {}
    data.update(overrides)
    return _build(Settings, data)
