"""Alerts: information only - an alert never places, changes or cancels an order.
Each rule rings ONCE (re-arms only after the condition clears), so a long-running bot does not spam.
Idea adapted from trader-skill's price-alert design (MIT, Jake Schincariol; see NOTICE). Re-implemented for 24/7 crypto/FX
(no NYSE calendar) plus system-health alerts the bot needs: kill switch, drawdown/daily-loss warnings, stale data,
token budget, stuck approvals and piling-up failure cases."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from .util import now_iso, tf_minutes

TYPES = ("above", "below", "pct_move")


class AlertEngine:
    def __init__(self, ctx):
        self.c = ctx

    # -- user rules ----------------------------------------------------------
    def rules(self) -> list[dict]:
        return self.c.db.kv_get("alerts:rules", [])

    def add(self, type_, symbol, value, note="") -> dict:
        if type_ not in TYPES or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"type in {TYPES} and a positive number required")
        rules = self.rules()
        rid = f"{symbol}-{type_}-{value}".lower().replace("/", "")
        if any(r["id"] == rid for r in rules):
            raise ValueError("alert already exists")
        rules.append({"id": rid, "type": type_, "symbol": symbol, "value": float(value), "note": note})
        self.c.db.kv_set("alerts:rules", rules)
        return {"id": rid}

    def remove(self, rid):
        self.c.db.kv_set("alerts:rules", [r for r in self.rules() if r["id"] != rid])
        self._state({rid: None})

    def _state(self, upd=None) -> dict:
        st = self.c.db.kv_get("alerts:state", {})
        for k, v in (upd or {}).items():
            st.pop(k, None) if v is None else st.__setitem__(k, v)
        if upd:
            self.c.db.kv_set("alerts:state", st)
        return st

    def _ring(self, key, text) -> dict | None:
        if key in self._state():
            return None
        self._state({key: now_iso()})
        self.c.db.add_note(text, "alert")
        return {"key": key, "text": text}

    def _clear(self, key):
        if key in self._state():
            self._state({key: None})

    # -- evaluation ----------------------------------------------------------
    def check_prices(self, prices: dict[str, float], prev_close: dict[str, float] | None = None) -> list[dict]:
        out = []
        for r in self.rules():
            px = prices.get(r["symbol"])
            if px is None:
                continue
            if r["type"] == "above":
                hit = px >= r["value"]
            elif r["type"] == "below":
                hit = px <= r["value"]
            else:
                ref = (prev_close or {}).get(r["symbol"])
                hit = bool(ref) and abs(px / ref - 1) * 100 >= r["value"]
            if hit:
                a = self._ring(r["id"], f"ALERT {r['symbol']} {r['type']} {r['value']} (price {px:.6g}) {r['note']}".strip())
                out.append(a) if a else None
            else:
                self._clear(r["id"])                      # condition cleared -> may ring again later
        return out

    def check_system(self, tf: str | None = None, now: datetime | None = None) -> list[dict]:
        c, s, out = self.c, self.c.settings, []
        day = (now or datetime.now(timezone.utc)).date().isoformat()

        def ring(key, text, active):
            if active:
                a = self._ring(f"sys:{key}:{day}", f"ALERT {text}")
                out.append(a) if a else None
            else:
                self._clear(f"sys:{key}:{day}")

        for scope in ("paper", "paper_rules", "live"):
            ring(f"kill:{scope}", f"kill switch is ON for scope '{scope}' (human reset required)", c.risk.is_killed(scope))
        eq = c.paper.account({})["equity"]
        st = c.risk.status("paper", eq)
        ring("dd", f"paper drawdown {st.get('drawdown_pct')}% passed half of the {s.risk.max_drawdown_pct}% kill limit",
             st.get("drawdown_pct", 0) >= s.risk.max_drawdown_pct / 2)
        ring("daily", f"paper day PnL {st.get('day_pnl_pct')}% passed half of the {s.risk.max_daily_loss_pct}% daily limit",
             st.get("day_pnl_pct", 0) <= -s.risk.max_daily_loss_pct / 2)
        used = c.db.tokens_today()
        ring("tokens", f"LLM tokens {used} passed 80% of the daily budget", used >= 0.8 * s.llm.daily_token_budget)
        old = [a for a in c.db.list_approvals("pending")
               if datetime.now(timezone.utc) - datetime.fromisoformat(a["ts"]) > timedelta(minutes=s.gates.approval_ttl_min / 2)]
        ring("approvals", f"{len(old)} live approval(s) waiting and about to expire", bool(old))
        open_cases = len(c.db.q("SELECT 1 FROM failure_cases WHERE status='open'"))
        ring("cases", f"{open_cases} open failure cases awaiting review", open_cases >= 10)
        if tf and c.paper.account()["positions"]:
            for p in c.paper.account()["positions"]:
                try:
                    last = c.hub.get(p["symbol"], tf, days=3).index[-1]
                    stale = (now or datetime.now(timezone.utc)) - last.to_pydatetime() > timedelta(minutes=3 * tf_minutes(tf))
                    ring(f"stale:{p['symbol']}", f"market data for open position {p['symbol']} is stale (last bar {last})", stale)
                except Exception as e:
                    ring(f"stale:{p['symbol']}", f"no market data for open position {p['symbol']}: {type(e).__name__}", True)
        return out
