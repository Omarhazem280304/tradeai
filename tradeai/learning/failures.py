"""Failure cases: classify a closed trade, SUSPECT a cause, store it.

Important distinction: a loss that stayed within the planned risk under a valid signal is normal variance, NOT a mistake
(every strategy loses trades). Only process anomalies and unusually large losses become failure cases. Every cause here is a
*suspicion* until a human/research step confirms it; nothing is changed because of a single case."""
from __future__ import annotations

import json

TREND_FAMILY = {"ema_cross", "donchian_breakout", "macd_trend"}
REVERSION_FAMILY = {"rsi_reversion", "bb_reversion"}


def classify(j: dict, cfg) -> list[tuple[str, str]]:
    """-> [(cause, detail)] anomalies for a closed journal row; empty list = normal outcome."""
    ctx = json.loads(j["context_json"] or "{}")
    rev = json.loads(j["review_json"] or "{}")
    R, loss, out = j["r_multiple"], (j["pnl"] or 0) < 0, []
    exp_slip = rev.get("assumed_slippage_pct", 0.0)
    if j["slippage_pct"] is not None and exp_slip and j["slippage_pct"] > cfg.slippage_factor * exp_slip:
        out.append(("slippage_exceeded", f"entry slippage {j['slippage_pct']:.3f}% vs assumed {exp_slip}%"))
    if loss:
        stop = j["exit_reason"] == "stop"
        if stop and R is not None and R < -cfg.normal_loss_r:
            out.append(("gap_through_stop", f"stop filled at {R:.2f}R, worse than the planned -1R"))
        if stop and (j["bars_held"] or 0) <= 2:
            out.append(("quick_stop_out", f"stopped out after {j['bars_held']} bar(s): whipsaw/noise entry"))
        if stop and ctx.get("regime_vol") == "hv":
            out.append(("stop_in_high_vol", "stopped out while volatility regime was high"))
        side, trend = j["side"], ctx.get("regime_trend")
        if (side == 1 and trend == "trend_down") or (side == -1 and trend == "trend_up"):
            out.append(("counter_trend_entry", f"{'long' if side == 1 else 'short'} entered against {trend}"))
        if j["strategy"] in TREND_FAMILY and trend == "range":
            out.append(("trend_strategy_in_range", "trend-following strategy lost in a range regime"))
        if j["strategy"] in REVERSION_FAMILY and (trend or "").startswith("trend_"):
            out.append(("reversion_in_trend", f"mean-reversion strategy lost in {trend}"))
        if not out and R is not None and R < -cfg.normal_loss_r:
            out.append(("unclassified_large_loss", f"loss of {R:.2f}R with no known pattern"))
    return out


def record_cases(ctx, j: dict) -> list[int]:
    """Store failure cases for a closed journal row (idempotent per journal row + cause)."""
    ids = []
    for cause, detail in classify(j, ctx.settings.learning):
        if ctx.db.q("SELECT 1 FROM failure_cases WHERE journal_id=? AND cause=?", (j["id"], cause)):
            continue
        c = json.loads(j["context_json"] or "{}")
        ids.append(ctx.db.insert("failure_cases", dict(
            ts=j["ts_close"], day=str(j["ts_close"])[:10], journal_id=j["id"], scope=j["scope"], symbol=j["symbol"],
            timeframe=j["timeframe"], strategy=j["strategy"], version=j["version"], regime=c.get("regime", "unknown"),
            cause=cause, cause_detail=detail, confidence="suspected", loss_r=j["r_multiple"],
            context_json=j["context_json"], status="open")))
    return ids


def clusters(ctx) -> list[dict]:
    """Open cases grouped by (cause, strategy, regime): the unit that evidence thresholds are applied to."""
    groups: dict = {}
    for c in ctx.db.q("SELECT * FROM failure_cases WHERE status='open'"):
        groups.setdefault((c["cause"], c["strategy"], c["regime"]), []).append(c)
    return [{"cause": k[0], "strategy": k[1], "regime": k[2], "n": len(v), "days": len({c["day"] for c in v}),
             "case_ids": [c["id"] for c in v]} for k, v in groups.items()]
