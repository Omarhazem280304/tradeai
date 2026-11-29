"""Hard risk limits + kill switch. Limits come from frozen config; the AI has NO tool that can change them,
reset a kill switch, or bypass `check()` (every order path goes through ExecutionService -> RiskManager)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import RiskLimits
from .util import now_iso


@dataclass
class OrderRequest:
    symbol: str
    side: str                  # 'buy' | 'sell'
    qty: float
    price: float               # reference price
    stop_loss: float | None
    take_profit: float | None = None
    strategy: str = ""
    rationale: str = ""
    regime: str = ""
    # learning-layer metadata (never used to size or loosen anything)
    timeframe: str = ""
    version: str = ""
    signal: str = ""
    evidence: str = "exploratory"          # 'validated' only for an active, validated strategy version
    context: dict = field(default_factory=dict)
    screen: list = field(default_factory=list)

    @property
    def dir(self) -> int:
        return 1 if self.side == "buy" else -1


@dataclass
class RiskDecision:
    allowed: bool
    qty: float = 0.0
    reasons: list = field(default_factory=list)


class RiskManager:
    def __init__(self, limits: RiskLimits, db, allow_short=False):
        self.limits, self.db, self.allow_short = limits, db, allow_short
        self.on_kill = None  # callback(scope, reason)

    # -- kill switch -----------------------------------------------------
    def is_killed(self, scope: str) -> bool:
        return bool(self.db.kv_get(f"kill:{scope}"))

    def trigger_kill(self, scope: str, reason: str):
        if not self.is_killed(scope):
            self.db.kv_set(f"kill:{scope}", {"ts": now_iso(), "reason": reason})
            self.db.add_note(f"KILL SWITCH [{scope}]: {reason}", "kill")
            if self.on_kill:
                self.on_kill(scope, reason)

    def reset_kill(self, scope: str):          # human-only: CLI / admin API
        self.db.kv_del(f"kill:{scope}")
        self.db.kv_del(f"peak:{scope}")

    # -- equity tracking -------------------------------------------------
    def observe(self, scope: str, equity: float, ts=None):
        day = str(ts or now_iso())[:10]
        peak = max(self.db.kv_get(f"peak:{scope}", equity), equity)
        self.db.kv_set(f"peak:{scope}", peak)
        ds = self.db.kv_get(f"daystart:{scope}")
        if not ds or ds["day"] != day:
            self.db.kv_set(f"daystart:{scope}", {"day": day, "equity": equity})
        dd = (peak - equity) / peak * 100 if peak > 0 else 0.0
        if dd >= self.limits.max_drawdown_pct:
            self.trigger_kill(scope, f"drawdown {dd:.1f}% >= limit {self.limits.max_drawdown_pct}%")

    def status(self, scope: str, equity: float | None = None) -> dict:
        peak = self.db.kv_get(f"peak:{scope}", equity)
        ds = self.db.kv_get(f"daystart:{scope}") or {}
        out = {"scope": scope, "killed": self.is_killed(scope), "limits": self.limits.__dict__.copy()}
        if equity and peak:
            out["drawdown_pct"] = round((peak - equity) / peak * 100, 2)
        if equity and ds.get("equity"):
            out["day_pnl_pct"] = round((equity - ds["equity"]) / ds["equity"] * 100, 2)
        return out

    # -- sizing ----------------------------------------------------------
    def max_qty(self, equity: float, price: float, stop: float, existing_notional: float = 0.0) -> float:
        L, dist = self.limits, abs(price - stop)
        if dist <= 0 or price <= 0 or equity <= 0:
            return 0.0
        by_risk = equity * L.max_risk_per_trade_pct / 100 / dist
        by_pos = max(0.0, equity * L.max_position_pct / 100 - existing_notional) / price
        by_lev = max(0.0, equity * L.max_leverage - existing_notional) / price
        return max(0.0, min(by_risk, by_pos, by_lev))

    # -- the gate --------------------------------------------------------
    def check(self, order: OrderRequest, account: dict, scope: str, ts=None) -> RiskDecision:
        L, why = self.limits, []
        eq = float(account["equity"])
        self.observe(scope, eq, ts)
        if self.is_killed(scope):
            return RiskDecision(False, 0.0, ["kill switch active"])
        if order.side not in ("buy", "sell") or order.qty <= 0 or order.price <= 0:
            return RiskDecision(False, 0.0, ["invalid order"])
        if order.dir == -1 and not self.allow_short:
            return RiskDecision(False, 0.0, ["shorting disabled"])
        sl = order.stop_loss
        if L.require_stop_loss:
            if sl is None or sl <= 0:
                return RiskDecision(False, 0.0, ["stop_loss required"])
            if (order.dir == 1 and sl >= order.price) or (order.dir == -1 and sl <= order.price):
                return RiskDecision(False, 0.0, ["stop_loss on wrong side of price"])
        ds = self.db.kv_get(f"daystart:{scope}") or {"equity": eq}
        day_pnl = (eq - ds["equity"]) / ds["equity"] * 100 if ds["equity"] else 0.0
        if day_pnl <= -L.max_daily_loss_pct:
            return RiskDecision(False, 0.0, [f"daily loss {day_pnl:.2f}% hit limit {L.max_daily_loss_pct}%"])
        day = str(ts or now_iso())[:10]
        if self.db.count_trades_opened_on(scope, day) >= L.max_trades_per_day:
            return RiskDecision(False, 0.0, ["max trades per day reached"])
        pos = account.get("positions", [])
        if any(p["symbol"] == order.symbol for p in pos):
            return RiskDecision(False, 0.0, ["position already open on symbol"])
        if len(pos) >= L.max_open_positions:
            return RiskDecision(False, 0.0, ["max open positions reached"])
        exposure = sum(abs(p["qty"]) * p["entry"] for p in pos)
        cap = self.max_qty(eq, order.price, sl if sl else order.price * (1 - 0.02 * order.dir), exposure)
        qty = min(order.qty, cap)
        if qty < order.qty:
            why.append(f"size reduced {order.qty:.6g} -> {qty:.6g} by risk limits")
        # cash buffer: part of equity must stay un-invested (idea adapted from trader-skill, MIT; see NOTICE)
        room = eq * (1 - L.cash_buffer_pct / 100) - exposure
        if qty * order.price > room:
            qty = max(0.0, room / order.price)
            why.append(f"size reduced to keep a {L.cash_buffer_pct}% cash buffer")
        if qty <= 0:
            return RiskDecision(False, 0.0, why + ["no size allowed by limits"])
        if qty * order.price < L.min_order_usd:
            return RiskDecision(False, 0.0, why + [f"order value {qty * order.price:.2f} below minimum {L.min_order_usd}"])
        return RiskDecision(True, qty, why)
