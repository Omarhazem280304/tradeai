"""Facade used by the rest of the system. The periodic `review_cycle` costs zero LLM tokens."""
from __future__ import annotations

import json

from ..review import find_weaknesses, post_trade_review
from . import changes, checks, failures
from .journal import Journal
from .versions import version_of


def _auto_spec(cause, strategy, regime, side):
    conds = [{"field": "strategy", "op": "==", "value": strategy}]
    trend = regime.partition("|")[0]
    if cause == "stop_in_high_vol":
        conds.append({"field": "regime_vol", "op": "==", "value": "hv"})
    elif cause == "counter_trend_entry":
        conds += [{"field": "regime_trend", "op": "==", "value": trend}, {"field": "side", "op": "==", "value": side}]
    elif cause == "trend_strategy_in_range":
        conds.append({"field": "regime_trend", "op": "==", "value": "range"})
    elif cause == "reversion_in_trend":
        conds.append({"field": "regime_trend", "op": "in", "value": ["trend_up", "trend_down"]})
    elif cause in ("quick_stop_out", "gap_through_stop", "unclassified_large_loss"):
        conds.append({"field": "regime", "op": "==", "value": regime})
    else:
        return None                       # e.g. slippage_exceeded: needs a human/research hypothesis, no automatic check
    return {"all": conds}


class LearningService:
    def __init__(self, ctx):
        self.c = ctx
        self.journal = Journal(ctx)

    # -- evidence class ------------------------------------------------------
    def evidence_for(self, order) -> str:
        for d in self.c.db.list_deployments(symbol=order.symbol):
            if d["strategy"] == order.strategy and (not order.timeframe or d["timeframe"] == order.timeframe):
                return "validated"
        return "exploratory"

    def deployment_version(self, strategy, params) -> str:
        return version_of(__import__("tradeai.strategies", fromlist=["get_strategy"]).get_strategy(self.c.db, strategy), params)

    # -- hooks ---------------------------------------------------------------
    def on_trade_opened(self, scope, order, res, ts, equity):
        params = next((d["params"] for d in self.c.db.list_deployments(symbol=order.symbol) if d["strategy"] == order.strategy), {})
        return self.journal.open_trade(scope, order, res, ts, equity, params)

    def on_trade_closed(self, trade):
        post_trade_review(self.c.db, trade)                       # keeps the lessons feed
        j = self.journal.close_trade(trade)
        if j and j["scope"] == "paper_rules":                       # canonical record: one per rule signal
            failures.record_cases(self.c, j)

    def screen(self, context, strategy, symbol):
        return checks.screen(self.c, context, strategy, symbol)

    # -- periodic, deterministic ---------------------------------------------
    def review_cycle(self) -> dict:
        cfg, out = self.c.settings.learning, {"new_checks": [], "evaluated": [], "rollbacks": [], "weak_cells": []}
        for cl in failures.clusters(self.c):
            if cl["n"] < cfg.min_cases_for_check or cl["days"] < cfg.min_case_days:
                continue
            cases = [self.c.db.select("failure_cases", {"id": i})[0] for i in cl["case_ids"]]
            side = json.loads(cases[0]["context_json"] or "{}").get("side")
            spec = _auto_spec(cl["cause"], cl["strategy"], cl["regime"], side)
            if spec is None:
                continue
            try:
                r = checks.propose_check(self.c, cl["case_ids"], f"auto:{cl['cause']}:{cl['strategy']}:{cl['regime']}", spec, "shrink", 0.5,
                                         f"auto-derived from {cl['n']} failure cases (suspected cause)")
                out["new_checks"].append(r["check_id"])
            except ValueError:
                continue
        for chk in self.c.db.q("SELECT id FROM checks WHERE status IN ('candidate','active','eligible_pending_human')"):
            out["evaluated"].append({"check": chk["id"], **checks.evaluate_check(self.c, chk["id"])})
        out["rollbacks"] = changes.check_auto_rollback(self.c)
        out["weak_cells"] = find_weaknesses(self.c.db, "paper", cfg.check_min_matches)
        return out
