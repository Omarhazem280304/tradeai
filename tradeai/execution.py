"""The ONLY path from a trade idea to a broker. Mode routing + risk gate + audit log.

  paper      -> risk check -> paper broker (auto)
  semi_live  -> risk check -> approval queue; a human approves -> risk re-check -> live broker
  full_live  -> risk check -> live broker
In live modes the same signal is also executed on the paper broker (shadow) so live vs paper can be compared.
Closing/reducing exposure never needs approval."""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone

import hashlib
import json
import re

from .modes import Mode
from .risk import OrderRequest
from .util import now_iso


class ExecutionService:
    def __init__(self, ctx):
        self.c = ctx

    # -- helpers ---------------------------------------------------------
    @property
    def brokers(self):
        out = {"paper": self.c.paper, "paper_rules": self.c.paper_rules}
        if getattr(self.c, "testnet", None) is not None:
            out["testnet"] = self.c.testnet
        return out

    def _log(self, mode, order, action, why, bar_ts=""):
        self.c.db.add_decision(mode, order.symbol, order.strategy, action, why, {"order": asdict(order)}, bar_ts)

    @staticmethod
    def fingerprint(o: OrderRequest) -> str:
        """Identity of the exact risk-checked order (idea adapted from trader-skill, MIT; see NOTICE)."""
        core = {"symbol": o.symbol, "side": o.side, "qty": round(o.qty, 8), "stop": o.stop_loss, "tp": o.take_profit, "strategy": o.strategy}
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]

    @staticmethod
    def is_explicit_yes(reply: str, aid: int) -> bool:
        """Only 'yes <id>' (optionally '#id') counts. 'yes', 'yes to all', 'sure' do not."""
        return bool(re.fullmatch(rf"\s*yes\s+#?{int(aid)}\s*", reply or "", re.I))

    def _paper(self, broker, order: OrderRequest, ts, tag) -> dict:
        order = replace(order, evidence=self.c.learning.evidence_for(order))
        acct = broker.account({order.symbol: order.price})
        dec = self.c.risk.check(order, acct, broker.scope, ts)
        if not dec.allowed:
            return {"status": "rejected", "reasons": dec.reasons}
        sized = replace(order, qty=dec.qty)
        res = broker.place(sized, order.price, ts)
        res["notes"] = dec.reasons
        if res.get("status") == "filled":
            self.c.learning.on_trade_opened(broker.scope, sized, res, ts, acct["equity"])
        return res

    # -- submit ----------------------------------------------------------
    def submit(self, order: OrderRequest, source="ai", ts=None, bar_ts="") -> dict:
        ts = ts or now_iso()
        mode = self.c.modes.current()
        if mode == Mode.PAPER:
            testnet = getattr(self.c, "testnet", None)
            if getattr(self.c, "route_to_testnet", False) and testnet is not None:
                res = self._paper(testnet, order, ts, "binance_testnet")
                self._log("testnet", order, res["status"], f"{source}: {res.get('reasons') or res.get('notes')}", bar_ts)
            else:
                res = self._paper(self.c.paper, order, ts, "paper")
                self._log(mode.value, order, res["status"], f"{source}: {res.get('reasons') or res.get('notes')}", bar_ts)
            return res

        # live modes: strategy must be validated for this symbol
        if not any(d["strategy"] == order.strategy and d["symbol"] == order.symbol for d in self.c.db.list_deployments()):
            self._log(mode.value, order, "rejected", "unvalidated strategy for live", bar_ts)
            return {"status": "rejected", "reasons": ["live trading requires a validated, deployed strategy"]}
        if self.c.live is None:
            return {"status": "rejected", "reasons": ["no live broker configured"]}
        acct = self.c.live.account({order.symbol: order.price})
        dec = self.c.risk.check(order, acct, "live", ts)
        shadow = self._paper(self.c.paper, order, ts, "paper")   # keep paper comparison running
        if not dec.allowed:
            self._log(mode.value, order, "rejected", f"risk: {dec.reasons}", bar_ts)
            return {"status": "rejected", "reasons": dec.reasons, "paper_shadow": shadow.get("status")}
        sized = replace(order, qty=dec.qty)
        if mode == Mode.SEMI_LIVE:
            aid = self.c.db.add_approval(asdict(sized), order.rationale, self.fingerprint(sized))
            self._log(mode.value, sized, "pending_approval", f"approval #{aid}", bar_ts)
            return {"status": "pending_approval", "approval_id": aid, "qty": dec.qty, "paper_shadow": shadow.get("status")}
        res = self.c.live.place(sized, order.price, ts)
        self._log(mode.value, sized, res.get("status", "?"), "full_live", bar_ts)
        res["paper_shadow"] = shadow.get("status")
        return res

    def shadow_rules(self, order: OrderRequest, ts=None) -> dict:
        """Record EVERY rule signal on the rules-only paper book (baseline for the LLM-filter A/B)."""
        return self._paper(self.c.paper_rules, order, ts or now_iso(), "paper_rules")

    # -- human approval (semi-live) ----------------------------------------
    def approve(self, aid: int, reply: str = "") -> dict:
        ap = self.c.db.get_approval(aid)
        if not ap or ap["status"] != "pending":
            return {"status": "error", "reason": "not pending"}
        if not self.is_explicit_yes(reply, aid):
            return {"status": "error", "reason": f"not recorded: reply must be exactly 'yes {aid}' for this one order"}
        if self.fingerprint(OrderRequest(**ap["order"])) != ap["fingerprint"]:
            self.c.db.set_approval(aid, "blocked_modified", reply)
            return {"status": "rejected", "reasons": ["order was modified after it passed the risk check"]}
        if self.c.modes.current() == Mode.PAPER:
            return {"status": "error", "reason": "system is in paper mode"}
        age = datetime.now(timezone.utc) - datetime.fromisoformat(ap["ts"])
        if age > timedelta(minutes=self.c.settings.gates.approval_ttl_min):
            self.c.db.set_approval(aid, "expired")
            return {"status": "expired", "reason": "price context is stale; wait for a fresh signal"}
        o = OrderRequest(**ap["order"])
        px = self.c.price_of(o.symbol)
        o = replace(o, price=px)
        acct = self.c.live.account({o.symbol: px})
        dec = self.c.risk.check(o, acct, "live")
        if not dec.allowed:
            self.c.db.set_approval(aid, "blocked_by_risk")
            return {"status": "rejected", "reasons": dec.reasons}
        res = self.c.live.place(replace(o, qty=min(o.qty, dec.qty)), px, now_iso())
        self.c.db.set_approval(aid, "executed", reply)
        return res

    def reject(self, aid: int) -> dict:
        self.c.db.set_approval(aid, "rejected")
        return {"status": "rejected"}

    # -- exits / maintenance -----------------------------------------------
    def close(self, symbol: str, price: float, ts=None, reason="manual") -> dict:
        ts = ts or now_iso()
        out = {}
        for name, b in self.brokers.items():
            r_ = b.close(symbol, price, ts, reason)
            if r_:
                out[name] = {"pnl": round(r_["pnl"], 2)}
        if self.c.live is not None and self.c.modes.live_allowed():
            try:
                r_ = self.c.live.close(symbol, price, ts, reason)
                if r_:
                    out["live"] = r_
            except PermissionError:
                pass
        return out or {"status": "no position"}

    def process_bars(self, symbol: str, df) -> list:
        closed = []
        for b in self.brokers.values():
            closed += b.on_bars(symbol, df)
        px = {symbol: float(df.iloc[-1]["close"])}
        ts = df.index[-1]
        for name, b in self.brokers.items():
            eq = b.account(px)["equity"]
            self.c.risk.observe(b.scope, eq, ts)
            self.c.db.add_equity(b.scope, eq, ts)
        return closed

    def position(self, symbol: str, strategy: str | None = None):
        for p in self.c.paper_rules.account()["positions"]:     # rules-only book mirrors every signal
            if p["symbol"] == symbol and (strategy is None or p["strategy"] == strategy):
                return p
        return None
