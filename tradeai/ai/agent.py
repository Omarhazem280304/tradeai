"""Agents. Token economy is a design goal:
  * trading cycle: pure code decides *whether* anything needs an LLM (usually nothing does -> 0 tokens)
  * when a validated rule fires: ONE forced-tool call to the cheap model with a ~300-token context
  * research: small tool set, truncated tool results, old tool results compacted, hard daily token budget
  * system prompts are short and prompt-cached (Anthropic)
The LLM can only skip or SHRINK a rule-generated trade. Stops, sizing and limits are code, not model output."""
from __future__ import annotations

import json
from dataclasses import replace

from .. import features
from .. import indicators as ind
from ..learning.journal import flat_context
from ..learning.versions import version_of
from ..risk import OrderRequest
from ..strategies import get_strategy
from ..util import r
from .tools import ToolSpec, _obj

DECIDE = ToolSpec("decide", "Approve, shrink or skip the candidate trade. You can never enlarge it or move its stop.",
                  _obj({"action": {"type": "string", "enum": ["enter", "skip"]},
                        "size_scale": {"type": "number", "description": "0.1-1.0 (1 = full rule size)"},
                        "reason": {"type": "string", "description": "<=25 words"}}, ["action", "reason"]), lambda **k: k)

SYS_TRADE = ("You are a risk-first trade filter. A rule-based strategy that passed walk-forward and holdout validation has "
             "fired. Use the context (regime, features, past lessons, risk state) to approve, shrink, or skip. Skip when the "
             "context suggests the strategy's edge is absent (e.g. a regime where it historically lost). Do not invent data. "
             "Answer only by calling decide().")

SYS_RESEARCH = ("You are a quantitative research agent for a trading system. Goal: find strategies with a real out-of-sample edge, "
                "not ones that merely fit history. Rules: (1) call experiments() first and never repeat a test; (2) load_data, then "
                "define_strategy (JSON spec, whitelisted indicators) or use builtins; (3) validate() is the only evidence that counts - "
                "it consumes statistical budget, so test few, well-motivated hypotheses; (4) never tune after seeing a FAIL on the same "
                "idea by re-submitting a slightly changed copy; (5) record what you learned with add_lesson. Be terse. "
                "End with a 3-line summary: tested / passed / next.")


def _compact(messages, keep_last=2, limit=240):
    """Shrink older tool results so the history we resend stays small."""
    idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    for i in idx[:-keep_last]:
        c = messages[i]["content"]
        if len(c) > limit:
            messages[i] = {**messages[i], "content": c[:limit] + "...[trimmed]"}
    return messages


def run_tool_loop(ctx, model, system, user, tool_names, max_steps, max_tokens):
    db, tb = ctx.db, ctx.tools
    specs = tb.specs(tool_names)
    messages = [{"role": "user", "content": user}]
    used, text = 0, ""
    for step in range(max_steps):
        if db.tokens_today() >= ctx.settings.llm.daily_token_budget:
            return {"answer": text or "stopped: daily token budget reached", "steps": step, "tokens": used}
        resp = ctx.llm.chat(model, system, _compact(messages), specs, max_tokens)
        db.add_tokens(model, resp.tokens_in, resp.tokens_out)
        used += resp.tokens_in + resp.tokens_out
        text = resp.text or text
        messages.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
        if not resp.tool_calls:
            return {"answer": resp.text, "steps": step + 1, "tokens": used}
        for tc in resp.tool_calls:
            out = tb.call(tc.name, tc.args, allowed=tool_names)
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": json.dumps(out, separators=(",", ":"))})
    return {"answer": text or "stopped: step limit", "steps": max_steps, "tokens": used}


class ResearchAgent:
    def __init__(self, ctx):
        self.c = ctx

    def run(self, goal: str, symbol: str | None = None):
        s = self.c.settings
        user = f"Goal: {goal}\nDefault symbol: {symbol or s.symbols[0]}, timeframe: {s.timeframe}. Mode: {self.c.modes.current().value}."
        return run_tool_loop(self.c, s.llm.smart_model, SYS_RESEARCH, user, self.c.tools.RESEARCH,
                             s.llm.max_steps_research, s.llm.max_tokens_research)


class TradingAgent:
    HIST_BARS = 1500

    def __init__(self, ctx):
        self.c = ctx

    # -- the (rare) LLM call ---------------------------------------------
    def _decide(self, order: OrderRequest, snap: dict, dep: dict, eq: float, warnings=()) -> tuple[str, float, str, str]:
        c, s = self.c, self.c.settings
        if c.db.tokens_today() >= s.llm.daily_token_budget:
            return "enter", 0.5, "token budget exhausted: rules-only at half size", "none"
        les = [l["text"][:160] for l in c.db.search_lessons(f"{order.strategy} {order.regime}", 3)]
        ctx = {"sym": order.symbol, "strat": order.strategy, "dir": "long" if order.dir == 1 else "short", "px": r(order.price, 6),
               "stop": r(order.stop_loss, 6), "tp": r(order.take_profit, 6) if order.take_profit else None,
               "feat": {k: v for k, v in snap.items() if k != "ts"},
               "validated": {k: dep["metrics"].get(k) for k in ("oos_sharpe", "oos_avg_trade_pct", "oos_win_rate_pct")},
               "risk": c.risk.status("paper", eq), "lessons": les, "known_failure_patterns": list(warnings)[:3]}
        user = json.dumps(ctx, separators=(",", ":"), default=str)
        model = s.llm.fast_model
        try:
            resp = c.llm.chat(model, SYS_TRADE, [{"role": "user", "content": user}], [DECIDE], s.llm.max_tokens_decision, force_tool="decide")
        except Exception as e:                                   # fail-safe: no LLM -> no new risk
            return "skip", 0.0, f"llm_error: {type(e).__name__}", model
        c.db.add_tokens(model, resp.tokens_in, resp.tokens_out)
        tc = next((t for t in resp.tool_calls if t.name == "decide"), None)
        if tc is None or tc.args.get("action") not in ("enter", "skip"):
            return "skip", 0.0, "no valid decision", model
        scale = max(0.1, min(1.0, float(tc.args.get("size_scale", 1.0) or 1.0)))
        return tc.args["action"], scale, str(tc.args.get("reason", ""))[:200], model

    # -- one scheduler tick ----------------------------------------------
    def cycle(self, symbols=None, timeframe=None, as_of=None, source=None) -> list[dict]:
        c, s = self.c, self.c.settings
        tf, report = timeframe or s.timeframe, []
        for sym in symbols or s.symbols:
            deps = c.db.list_deployments(symbol=sym, timeframe=tf)
            if not deps and not c.paper.account()["positions"] and not c.paper_rules.account()["positions"]:
                report.append({"symbol": sym, "action": "idle: no validated strategy deployed"})
                continue
            m = {"1h": 60, "4h": 240, "1d": 1440, "15m": 15, "5m": 5, "30m": 30, "1m": 1, "1w": 10080}[tf]
            df = c.hub.get(sym, tf, days=self.HIST_BARS * m / 1440 + 1, source=source, as_of=as_of)
            if len(df) < 250:
                report.append({"symbol": sym, "action": "idle: not enough history"})
                continue
            bar_ts = df.index[-1]
            for t in c.execution.process_bars(sym, df):
                report.append({"symbol": sym, "action": f"closed by {t['exit_reason']}", "pnl": r(t["pnl"], 2), "mode": t["mode"]})
            snap = features.snapshot(df)
            for dep in deps + c.db.list_deployments(symbol=sym, timeframe=tf, status="superseded") \
                    + c.db.list_deployments(symbol=sym, timeframe=tf, status="rolled_back"):
                strat, st = dep["strategy"], get_strategy(c.db, dep["strategy"])
                exit_only = dep["status"] != "active"
                tgt = st.signal(df, st.full_params(dep["params"])).to_numpy()
                if not s.allow_short:
                    tgt = tgt.clip(min=0)
                cur, prev = tgt[-1], tgt[-2]
                pos = c.execution.position(sym, strat)
                px = float(df.iloc[-1]["close"])
                if pos is not None:
                    if cur != pos["side"]:                       # exit by rule: no LLM involved
                        out = c.execution.close(sym, px, ts=bar_ts, reason="signal")
                        report.append({"symbol": sym, "strategy": strat, "action": "exit on signal", **out})
                    continue
                if exit_only or cur == 0 or cur == prev or c.db.has_decision(sym, strat, bar_ts):
                    continue                                      # nothing to decide -> zero tokens
                full = st.full_params(dep["params"])
                atr_v = float(ind.atr(df, 14).iloc[-1])
                d = int(cur)
                stop = px - d * float(full.get("stop_atr", 2.0)) * atr_v
                tp = px + d * float(full["tp_atr"]) * atr_v if float(full.get("tp_atr", 0)) > 0 else None
                eq = c.paper_rules.account({sym: px})["equity"]
                qty = c.risk.max_qty(eq, px, stop)
                fctx = flat_context(snap, d, bar_ts, strat)
                scr = c.learning.screen(fctx, strat, sym)          # candidate checks only log; active ones may warn/shrink/block
                order = OrderRequest(sym, "buy" if d > 0 else "sell", qty, px, stop, tp, strat, "rule signal", snap["regime"],
                                     timeframe=tf, version=version_of(st, dep["params"]), context=fctx, screen=scr["hits"],
                                     signal=f"{strat} {'long' if d > 0 else 'short'} (signal flipped {int(prev)}->{d})")
                c.execution.shadow_rules(order, ts=bar_ts)        # baseline book: never screened, never shrunk
                if scr["block"]:
                    action, scale, why, model = "skip", 0.0, f"blocked by human-approved check: {scr['warnings']}", "none"
                else:
                    action, scale, why, model = self._decide(order, snap, dep, eq, scr["warnings"])
                    scale = min(scale, scr["scale"])
                if action == "enter":
                    res = c.execution.submit(replace(order, qty=qty * scale, rationale=why), source="agent", ts=bar_ts, bar_ts=bar_ts)
                else:
                    c.db.add_decision(c.modes.current().value, sym, strat, "skip", why, {"snap": snap}, bar_ts, model)
                    res = {"status": "skipped"}
                report.append({"symbol": sym, "strategy": strat, "dir": d, "decision": action, "scale": scale, "why": why,
                               "result": res.get("status")})
        if any("closed by" in str(x.get("action", "")) or "exit on signal" in str(x.get("action", "")) for x in report):
            rv = c.learning.review_cycle()                           # zero-token learning pass, only when something closed
            report += [{"learning": {k: v for k, v in rv.items() if v}}] if any(rv.values()) else []
        report += [{"alert": a} for a in c.alerts.check_system(tf)]  # information only: alerts never trade
        return report
