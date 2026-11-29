"""Operating modes + promotion gates.

  paper -> semi_live -> full_live          (promotion needs: evidence gates AND a signed human authorization)
  any   -> lower mode                       (demotion is always allowed, including by the AI / kill switch)

The authorization is an HMAC signed with TRADEAI_AUTH_SECRET, issued only by the CLI/admin API after a typed
confirmation. The AI tool layer has no function that can issue, read or consume it."""
from __future__ import annotations

import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone
from enum import Enum

import pandas as pd

from .util import now_iso, r


class Mode(str, Enum):
    PAPER = "paper"
    SEMI_LIVE = "semi_live"
    FULL_LIVE = "full_live"


ORDER = [Mode.PAPER, Mode.SEMI_LIVE, Mode.FULL_LIVE]


def trade_stats(trades: list[dict], initial_equity: float = 10_000.0) -> dict:
    if not trades:
        return {"n": 0, "days": 0}
    pnl = pd.Series([t["pnl"] for t in trades], dtype=float)
    ret = pd.Series([t["ret_pct"] if t.get("ret_pct") is not None else 0.0 for t in trades], dtype=float)
    eq = initial_equity + pnl.cumsum()
    peak = pd.concat([pd.Series([initial_equity]), eq]).cummax().iloc[1:].reset_index(drop=True)
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    t0, t1 = pd.Timestamp(trades[0]["ts_open"]), pd.Timestamp(trades[-1]["ts_close"])
    return {"n": len(trades), "days": max(0.0, (t1 - t0).total_seconds() / 86400),
            "avg_ret_pct": r(ret.mean(), 4), "win_rate_pct": r((pnl > 0).mean() * 100, 1),
            "profit_factor": r(wins / losses) if losses > 0 else None, "total_pnl": r(pnl.sum(), 2),
            "max_dd_pct": r(((peak - eq) / peak * 100).max(), 2)}


class ModeController:
    def __init__(self, settings, db):
        self.s, self.db = settings, db

    # -- state -----------------------------------------------------------
    def current(self) -> Mode:
        return Mode(self.db.kv_get("mode", self.s.initial_mode))

    def live_allowed(self) -> bool:
        return bool(self.s.live_enabled and os.environ.get("TRADEAI_ALLOW_LIVE") == "1")

    def demote(self, target: Mode, reason: str):
        if ORDER.index(target) < ORDER.index(self.current()):
            self.db.kv_set("mode", target.value)
            self.db.add_note(f"mode demoted to {target.value}: {reason}", "mode")

    # -- authorization (human only) ---------------------------------------
    @staticmethod
    def _sig(target: str, ts: str, exp: str) -> str:
        secret = os.environ.get("TRADEAI_AUTH_SECRET", "")
        if len(secret) < 16:
            raise PermissionError("TRADEAI_AUTH_SECRET (>=16 chars) must be set in the environment")
        return hmac.new(secret.encode(), f"{target}|{ts}|{exp}".encode(), hashlib.sha256).hexdigest()

    def issue_authorization(self, target: Mode):
        ts = now_iso()
        exp = (datetime.now(timezone.utc) + timedelta(hours=self.s.gates.auth_ttl_hours)).isoformat(timespec="seconds")
        self.db.kv_set(f"auth:{target.value}", {"ts": ts, "exp": exp, "sig": self._sig(target.value, ts, exp)})

    def _consume_authorization(self, target: Mode) -> bool:
        a = self.db.kv_get(f"auth:{target.value}")
        if not a:
            return False
        try:
            ok = hmac.compare_digest(a["sig"], self._sig(target.value, a["ts"], a["exp"]))
        except PermissionError:
            return False
        ok = ok and datetime.fromisoformat(a["exp"]) > datetime.now(timezone.utc)
        self.db.kv_del(f"auth:{target.value}")   # single use
        return ok

    # -- gates -----------------------------------------------------------
    def gate_report(self, target: Mode) -> dict:
        g, checks = self.s.gates, []
        add = lambda name, ok, detail: checks.append({"check": name, "ok": bool(ok), "detail": detail})
        cur = self.current()
        add("adjacent step", ORDER.index(target) == ORDER.index(cur) + 1, f"{cur.value} -> {target.value}")
        add("live enabled (config + env)", self.live_allowed(), "live_enabled=true and TRADEAI_ALLOW_LIVE=1")
        deps = self.db.list_deployments()
        add("validated strategy deployed", len(deps) > 0, f"{len(deps)} active")
        if target == Mode.SEMI_LIVE:
            st = trade_stats(self.db.trades("paper", evidence="validated"), self.s.initial_equity)
            add(f"paper trades >= {g.min_paper_trades}", st["n"] >= g.min_paper_trades, st["n"])
            add(f"paper days >= {g.min_paper_days}", st["days"] >= g.min_paper_days, r(st["days"], 1))
            add("paper expectancy > 0 and PF >= 1.1", st["n"] > 0 and (st["avg_ret_pct"] or 0) > 0 and (st.get("profit_factor") or 0) >= 1.1,
                f"avg {st.get('avg_ret_pct')}%, PF {st.get('profit_factor')}")
            add("paper drawdown within limit", st["n"] > 0 and (st["max_dd_pct"] or 0) <= self.s.risk.max_drawdown_pct, st.get("max_dd_pct"))
            add("paper kill switch never tripped", not self.db.kv_get("kill:paper"), "")
            bt = [d["metrics"].get("oos_avg_trade_pct") for d in deps if d["metrics"].get("oos_avg_trade_pct")]
            if bt and st["n"]:
                ratio = (st["avg_ret_pct"] or 0) / (sum(bt) / len(bt))
                add(f"paper/backtest avg-trade ratio >= {g.min_paper_vs_backtest}", ratio >= g.min_paper_vs_backtest, r(ratio, 2))
        elif target == Mode.FULL_LIVE:
            lv, pp = trade_stats(self.db.trades("live", evidence="validated"), self.s.initial_equity), trade_stats(self.db.trades("paper", evidence="validated"), self.s.initial_equity)
            add(f"live trades >= {g.min_live_trades}", lv["n"] >= g.min_live_trades, lv["n"])
            add(f"live days >= {g.min_live_days}", lv["days"] >= g.min_live_days, r(lv["days"], 1))
            add("live expectancy > 0", lv["n"] > 0 and (lv["avg_ret_pct"] or 0) > 0, lv.get("avg_ret_pct"))
            add("live drawdown within limit", lv["n"] > 0 and (lv["max_dd_pct"] or 0) <= self.s.risk.max_drawdown_pct, lv.get("max_dd_pct"))
            if lv["n"] and pp["n"] and (pp["avg_ret_pct"] or 0) > 0:
                ratio = (lv["avg_ret_pct"] or 0) / pp["avg_ret_pct"]
                add(f"live/paper avg-trade ratio >= {g.min_live_vs_paper}", ratio >= g.min_live_vs_paper, r(ratio, 2))
            else:
                add("live vs paper comparable", False, "need positive paper and live history")
            add("live kill switch never tripped", not self.db.kv_get("kill:live"), "")
        else:
            add("target is a live mode", False, target.value)
        return {"target": target.value, "ok": all(c["ok"] for c in checks), "checks": checks}

    def promote(self, target: Mode) -> dict:
        rep = self.gate_report(target)
        if not rep["ok"]:
            return {"promoted": False, "reason": "gates not met", "report": rep}
        if not self._consume_authorization(target):
            return {"promoted": False, "reason": "no valid human authorization (issue one with the CLI: `authorize`)", "report": rep}
        self.db.kv_set("mode", target.value)
        self.db.add_note(f"mode promoted to {target.value}", "mode")
        return {"promoted": True, "mode": target.value}
