"""Function-calling tools exposed to the AI (and to your external assistant via the HTTP API).

DELIBERATELY ABSENT: anything that edits risk limits, issues/consumes authorizations, resets a kill switch,
approves a pending live order, switches to a higher mode, or talks to a broker directly."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from .. import features
from ..learning import changes, checks
from ..learning.journal import flat_context
from ..backtest.validate import quick_backtest, validate_strategy
from ..modes import Mode, ORDER, trade_stats
from ..review import find_weaknesses, llm_vs_rules
from ..risk import OrderRequest
from ..strategies import BUILTINS, SpecStrategy, get_strategy, validate_spec
from ..util import jsonable, now_iso

MAX_OUT = 3500   # chars of tool output returned to an LLM (token budget guard)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]


def _obj(props: dict, required=()):
    return {"type": "object", "properties": props, "required": list(required), "additionalProperties": False}


S, N, I = {"type": "string"}, {"type": "number"}, {"type": "integer"}


class ToolBox:
    def __init__(self, ctx):
        self.c = ctx
        self._t: dict[str, ToolSpec] = {}
        self.RESEARCH = list(ToolBox.RESEARCH)   # per-instance copy: optional tools extend it
        self._register()
        if ctx.settings.computer_use.enabled:
            from ..computer import register_computer_tools
            register_computer_tools(self, ctx)

    def add(self, name, desc, props, required, fn):
        self._t[name] = ToolSpec(name, desc, _obj(props, required), fn)

    def names(self): return list(self._t)

    def specs(self, names=None):
        return [t for n, t in self._t.items() if names is None or n in names]

    def schema(self, fmt="anthropic", names=None):
        sp = self.specs(names)
        if fmt == "openai":
            return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in sp]
        return [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in sp]

    def call(self, name, args=None, allowed=None):
        if name not in self._t or (allowed is not None and name not in allowed):
            return {"error": f"unknown or not permitted tool '{name}'"}
        try:
            out = jsonable(self._t[name].fn(**(args or {})))
        except Exception as e:   # tool errors go back to the model, they never crash the loop
            return {"error": f"{type(e).__name__}: {e}"[:300]}
        s = json.dumps(out, separators=(",", ":"))
        return out if len(s) <= MAX_OUT else {"truncated": True, "data": s[:MAX_OUT - 100]}

    # ------------------------------------------------------------------
    def _register(self):
        c, s = self.c, self.c.settings
        tf0 = s.timeframe
        SRC = {"source": {"type": "string", "description": "ccxt:binance | yfinance | local | synthetic (default auto)"}}

        def load_data(symbol, timeframe=tf0, days=365, source=None, refresh=False):
            df = c.hub.get(symbol, timeframe, days=days, source=source, refresh=refresh)
            return {"rows": len(df), "start": str(df.index[0]), "end": str(df.index[-1])}

        def market_snapshot(symbol, timeframe=tf0, source=None):
            df = c.hub.get(symbol, timeframe, days=120, source=source)
            snap = features.snapshot(df)
            sig = {}
            for d in c.db.list_deployments(symbol=symbol, timeframe=timeframe):
                st = get_strategy(c.db, d["strategy"])
                sig[d["strategy"]] = int(st.signal(df, st.full_params(d["params"])).iloc[-1])
            return {**snap, "signals": sig}

        def define_strategy(spec):
            if isinstance(spec, str):
                spec = json.loads(spec)
            validate_spec(spec)
            c.db.upsert_strategy(spec["name"], "spec", spec)
            return {"saved": spec["name"], "next": "call validate(strategy, symbol, timeframe)"}

        def list_strategies():
            return {"builtin": {k: {"grid": v.grid} for k, v in BUILTINS.items()}, "stored": c.db.list_strategies(),
                    "deployed": [{"strategy": d["strategy"], "symbol": d["symbol"], "tf": d["timeframe"]} for d in c.db.list_deployments()]}

        def backtest(strategy, symbol, timeframe=tf0, params=None, source=None):
            return quick_backtest(c, strategy, symbol, timeframe, params, source)

        def validate(strategy, symbol, timeframe=tf0, grid=None, source=None):
            return validate_strategy(c, strategy, symbol, timeframe, grid, source)

        def experiments(limit=10):
            return {"recent": c.db.recent_experiments(min(int(limit), 25)), "tokens_today": c.db.tokens_today()}

        def search_memory(query="", limit=5):
            rows = c.db.search_lessons(query, min(int(limit), 8))
            return [{"text": r_["text"][:200], "validated": bool(r_["validated"]), "strategy": r_["strategy"], "regime": r_["regime"]} for r_ in rows]

        def add_lesson(text, tags="", strategy="", regime=""):
            return {"id": c.db.add_lesson(text, tags, regime, strategy, validated=False), "note": "stored as UNVALIDATED"}

        def account_status():
            pa = c.paper.account({})
            return {"mode": c.modes.current().value, "paper_equity": round(pa["equity"], 2),
                    "positions": [{k: p[k] for k in ("symbol", "side", "qty", "entry", "stop", "strategy")} for p in pa["positions"]],
                    "risk": c.risk.status("paper", pa["equity"])}

        def risk_status():
            return {"limits": s.risk.__dict__, "paper": c.risk.status("paper", c.paper.account({})["equity"]),
                    "live_killed": c.risk.is_killed("live"), "config_hash": s.config_hash()}

        def mode_status(target=None):
            cur = c.modes.current()
            nxt = ORDER[min(ORDER.index(cur) + 1, 2)]
            return {"mode": cur.value, "next_gates": c.modes.gate_report(Mode(target) if target else nxt) if cur != Mode.FULL_LIVE else None}

        def request_mode_change(target, reason=""):
            tgt = Mode(target)
            if ORDER.index(tgt) < ORDER.index(c.modes.current()):
                c.modes.demote(tgt, f"AI request: {reason}")
                return {"mode": tgt.value}
            c.db.add_note(f"AI asks for promotion to {target}: {reason}", "mode_request")
            return {"status": "recorded", "note": "promotion requires gates + human authorization; the AI cannot grant it"}

        def propose_trade(symbol, side, stop_loss, take_profit=None, risk_scale=1.0, strategy="discretionary", rationale="",
                          timeframe=tf0, source=None):
            df = c.hub.get(symbol, timeframe, days=60, source=source)
            px = float(df.iloc[-1]["close"])
            scale = max(0.05, min(1.0, float(risk_scale)))
            acct = c.paper.account({symbol: px})
            qty = c.risk.max_qty(acct["equity"], px, float(stop_loss)) * scale
            snap = features.snapshot(df)
            o = OrderRequest(symbol, side, qty, px, float(stop_loss), take_profit, strategy, rationale, snap["regime"], timeframe=timeframe,
                             signal=f"{strategy} {side} (tool)", context=flat_context(snap, 1 if side == "buy" else -1, df.index[-1], strategy))
            return c.execution.submit(o, source="ai_tool", ts=str(df.index[-1]), bar_ts=str(df.index[-1]))

        def close_position(symbol, timeframe=tf0, source=None):
            px = c.hub.latest_price(symbol, timeframe, source)
            return c.execution.close(symbol, px, reason="ai_close")

        def weaknesses(min_trades=15):
            return {"weak_cells": find_weaknesses(c.db, "paper", int(min_trades)), "llm_vs_rules": llm_vs_rules(c.db)}

        def performance(mode="paper"):
            return {"validated": trade_stats(c.db.trades(mode, evidence="validated"), s.initial_equity),
                    "exploratory": trade_stats(c.db.trades(mode, evidence="exploratory"), s.initial_equity),
                    "note": "never merged; only 'validated' counts toward gates"}

        def journal_summary(scope="paper"):
            return c.learning.journal.summary(scope)

        def list_failures(status="open", limit=10):
            rows = c.db.q("SELECT id,day,strategy,version,regime,cause,cause_detail,confidence,loss_r,status,check_id FROM failure_cases "
                          "WHERE status=? ORDER BY id DESC LIMIT ?", (status, min(int(limit), 25)))
            return {"cases": rows, "note": "causes are SUSPECTED until confirmed; normal-variance losses are not listed"}

        def confirm_cause(case_id, note):
            if len((note or "").strip()) < 20:
                raise ValueError("confirming a cause needs documented evidence (>=20 chars)")
            c.db.update("failure_cases", int(case_id), {"confidence": "confirmed"})
            c.db.add_note(f"cause of case #{case_id} confirmed: {note}", "failure_review")
            return {"confirmed": int(case_id)}

        def propose_check(case_ids, name, spec, action="shrink", scale=0.5, reason=""):
            return checks.propose_check(c, case_ids, name, spec, action, scale, reason)

        def evaluate_check(check_id):
            return checks.evaluate_check(c, int(check_id), activate=True)

        def list_checks():
            return c.db.q("SELECT id,name,status,action,scale,strategy,human_approved FROM checks ORDER BY id DESC LIMIT 25")

        def propose_change(base, symbol, candidate, hypothesis, timeframe=tf0, case_ids=None, spec=None):
            return changes.propose_change(c, base, symbol, timeframe, candidate, hypothesis, case_ids or [], spec)

        def evaluate_change(proposal_id):
            return changes.evaluate_change(c, int(proposal_id))

        def rollback_strategy(strategy, symbol, reason, timeframe=tf0):
            return changes.rollback(c, strategy, symbol, timeframe, reason, by="ai")

        def run_review():
            return c.learning.review_cycle()

        a = self.add
        a("load_data", "Fetch+cache OHLCV; returns only a summary.", {"symbol": S, "timeframe": S, "days": I, **SRC, "refresh": {"type": "boolean"}}, ["symbol"], load_data)
        a("market_snapshot", "Compact current features/regime + signals of deployed strategies.", {"symbol": S, "timeframe": S, **SRC}, ["symbol"], market_snapshot)
        a("define_strategy", "Save a declarative strategy spec (whitelisted indicators; see docs). Then validate it.",
          {"spec": {"type": "object"}}, ["spec"], define_strategy)
        a("list_strategies", "Builtin, stored and deployed strategies.", {}, [], list_strategies)
        a("backtest", "Quick backtest on DEV data only (in-sample; not proof).",
          {"strategy": S, "symbol": S, "timeframe": S, "params": {"type": "object"}, **SRC}, ["strategy", "symbol"], backtest)
        a("validate", "Full walk-forward + one-shot holdout + deflated Sharpe. Verdict PASS deploys it. Each call spends statistical budget.",
          {"strategy": S, "symbol": S, "timeframe": S, "grid": {"type": "object"}, **SRC}, ["strategy", "symbol"], validate)
        a("experiments", "Recent experiments and verdicts (check before repeating work).", {"limit": I}, [], experiments)
        a("search_memory", "Relevant past lessons.", {"query": S, "limit": I}, [], search_memory)
        a("add_lesson", "Record an observation (stored UNVALIDATED until tested).", {"text": S, "tags": S, "strategy": S, "regime": S}, ["text"], add_lesson)
        a("account_status", "Mode, equity, open positions, risk state.", {}, [], account_status)
        a("risk_status", "Read-only view of the hard risk limits.", {}, [], risk_status)
        a("mode_status", "Current mode and the gates for the next one.", {"target": S}, [], mode_status)
        a("request_mode_change", "Demote immediately; promotion is only recorded as a request.", {"target": S, "reason": S}, ["target"], request_mode_change)
        a("propose_trade", "Open a trade through the risk gate. stop_loss mandatory. Size is set by risk limits; risk_scale only shrinks it.",
          {"symbol": S, "side": {"type": "string", "enum": ["buy", "sell"]}, "stop_loss": N, "take_profit": N, "risk_scale": N,
           "strategy": S, "rationale": S, "timeframe": S, **SRC}, ["symbol", "side", "stop_loss"], propose_trade)
        a("close_position", "Close a position (never needs approval).", {"symbol": S, "timeframe": S, **SRC}, ["symbol"], close_position)
        a("weaknesses", "Strategy/regime weak spots + LLM-vs-rules A/B. Output = hypotheses to validate.", {"min_trades": I}, [], weaknesses)
        a("performance", "Trade stats for a mode (paper|paper_rules|live|imported); validated vs exploratory kept separate.", {"mode": S}, [], performance)
        a("journal_summary", "Journal stats (R-multiples, slippage, fees) split validated vs exploratory.", {"scope": S}, [], journal_summary)
        a("list_failures", "Failure cases (SUSPECTED causes) awaiting review.", {"status": S, "limit": I}, [], list_failures)
        a("confirm_cause", "Mark a failure cause confirmed; needs documented evidence.", {"case_id": I, "note": S}, ["case_id", "note"], confirm_cause)
        a("propose_check", "Create a CANDIDATE pre-trade check from failure cases (shadow only until evidence bar met). "
          "spec={'all':[{'field','op','value'}]}. Checks can only warn/shrink/block, never enlarge.",
          {"case_ids": {"type": "array", "items": I}, "name": S, "spec": {"type": "object"}, "action": {"type": "string", "enum": ["warn", "shrink", "block"]},
           "scale": N, "reason": S}, ["case_ids", "name", "spec"], propose_check)
        a("evaluate_check", "Test a check on prospective data; warn/shrink checks auto-activate only if the evidence bar is met.", {"check_id": I}, ["check_id"], evaluate_check)
        a("list_checks", "Pre-trade checks and their status.", {}, [], list_checks)
        a("propose_change", "Propose a strategy change under a NEW name with a documented hypothesis (>=20 chars). Citing failure cases "
          "requires enough cases over several days; one trade is never enough.",
          {"base": S, "symbol": S, "timeframe": S, "candidate": S, "hypothesis": S, "case_ids": {"type": "array", "items": I}, "spec": {"type": "object"}},
          ["base", "symbol", "candidate", "hypothesis"], propose_change)
        a("evaluate_change", "Validate the candidate (walk-forward+holdout) and compare it head-to-head with the current version.", {"proposal_id": I}, ["proposal_id"], evaluate_change)
        a("rollback_strategy", "Restore the previous validated version of a strategy.", {"strategy": S, "symbol": S, "reason": S, "timeframe": S},
          ["strategy", "symbol", "reason"], rollback_strategy)
        a("run_review", "Zero-token learning pass: cluster failures, create candidate checks, re-evaluate checks, auto-rollback.", {}, [], run_review)

    # tool sets by role (least privilege)
    RESEARCH = ["load_data", "market_snapshot", "define_strategy", "list_strategies", "backtest", "validate", "experiments",
                "search_memory", "add_lesson", "weaknesses", "performance", "risk_status", "mode_status", "journal_summary", "list_failures",
                "confirm_cause", "propose_check", "evaluate_check", "list_checks", "propose_change", "evaluate_change", "rollback_strategy",
                "run_review"]
