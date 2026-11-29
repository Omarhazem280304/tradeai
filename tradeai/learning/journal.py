"""Persistent journal. One row per research run or paper trade, written when it OPENS and completed when it CLOSES:
asset, timeframe, strategy version, market context, signal, planned entry/stop/risk, assumed costs, realised slippage and
fees, outcome (R-multiple), and an auto-review. `evidence` is 'validated' only for an active validated strategy version;
everything else - backtests, failed validations, discretionary AI trades, imported history - is 'exploratory' and is
reported separately, never merged, and never counts toward promotion gates."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..util import r, tf_minutes

CTX_KEYS = ("ret1", "ret5", "ret20", "rsi14", "atr_pct", "adx14", "z20", "ema20_over_50")


def flat_context(snap: dict, side: int, ts, strategy: str = "") -> dict:
    """Flat, JSON-safe market context used both for the journal and for pre-trade checks."""
    reg = snap.get("regime", "unknown")
    trend, _, vol = reg.partition("|")
    t = pd.Timestamp(ts)
    d = {"regime": reg, "regime_trend": trend, "regime_vol": vol or "unknown", "side": int(side),
         "hour": int(t.hour), "dow": int(t.dayofweek), "strategy": strategy}
    d.update({k: snap.get(k) for k in CTX_KEYS})
    return d


def _stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    pnl = np.array([x["pnl"] or 0.0 for x in rows])
    R = np.array([x["r_multiple"] for x in rows if x["r_multiple"] is not None])
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    sl = [x["slippage_pct"] for x in rows if x["slippage_pct"] is not None]
    return {"n": len(rows), "avg_R": r(R.mean()) if len(R) else None, "win_rate_pct": r((pnl > 0).mean() * 100, 1),
            "profit_factor": r(gains / losses) if losses > 0 else None,
            "avg_ret_pct": r(np.mean([x["ret_pct"] or 0.0 for x in rows]), 3),
            "avg_slippage_pct": r(np.mean(sl), 4) if sl else None, "fees": r(sum(x["fees"] or 0 for x in rows), 2)}


class Journal:
    def __init__(self, ctx):
        self.c = ctx

    # -- paper/live trades -------------------------------------------------
    def open_trade(self, scope, order, res, ts, equity, params=None) -> int:
        s = self.c.settings
        qty = res["qty"]
        risk_usd = qty * abs(order.price - order.stop_loss) if order.stop_loss else None
        return self.c.db.insert("journal", dict(
            kind="trade", evidence=order.evidence, scope=scope, status="open", ts_open=str(ts), symbol=order.symbol,
            timeframe=order.timeframe, strategy=order.strategy, version=order.version, params_json=json.dumps(params or {}, default=str),
            context_json=json.dumps(order.context, default=str), signal=order.signal or order.rationale, side=order.dir,
            planned_entry=order.price, planned_stop=order.stop_loss, planned_tp=order.take_profit, planned_qty=qty,
            planned_risk_usd=risk_usd, planned_risk_pct=(risk_usd / equity * 100) if risk_usd and equity else None,
            assumed_cost_pct=2 * (s.costs.commission_pct + s.costs.slippage_pct), fill_price=res.get("fill"),
            slippage_pct=res.get("slippage_pct"),
            review_json=json.dumps({"screen": order.screen, "rationale": order.rationale,
                                    "assumed_slippage_pct": s.costs.slippage_pct}, default=str)))

    def close_trade(self, trade: dict) -> dict | None:
        rows = self.c.db.q("SELECT * FROM journal WHERE kind='trade' AND scope=? AND symbol=? AND status='open' "
                           "ORDER BY id DESC LIMIT 1", (trade["mode"], trade["symbol"]))
        if not rows:
            return None
        j = rows[0]
        bars = int(round((pd.Timestamp(trade["ts_close"]) - pd.Timestamp(trade["ts_open"])).total_seconds() / 60
                         / tf_minutes(j["timeframe"] or "1h")))
        risk = j["planned_risk_usd"]
        upd = dict(status="closed", ts_close=str(trade["ts_close"]), exit_price=trade["exit"], pnl=trade["pnl"], fees=trade["fees"],
                   ret_pct=trade["pnl"] / (trade["qty"] * trade["entry"]) * 100, r_multiple=(trade["pnl"] / risk) if risk else None,
                   exit_reason=trade["exit_reason"], bars_held=bars, trade_id=trade.get("id"))
        self.c.db.update("journal", j["id"], upd)
        return {**j, **upd}

    # -- research ----------------------------------------------------------
    def record_research(self, kind, evidence, symbol, timeframe, strategy_name, version, params, context, signal, outcome,
                        experiment_id=None, review=None):
        s = self.c.settings
        return self.c.db.insert("journal", dict(
            kind=f"research:{kind}", evidence=evidence, scope="research", status="closed", ts_open=context.get("data_start", ""),
            ts_close=context.get("data_end", ""), symbol=symbol, timeframe=timeframe, strategy=strategy_name, version=version,
            params_json=json.dumps(params, default=str), context_json=json.dumps(context, default=str), signal=signal,
            planned_risk_pct=s.risk.max_risk_per_trade_pct, assumed_cost_pct=2 * (s.costs.commission_pct + s.costs.slippage_pct),
            experiment_id=experiment_id, outcome_json=json.dumps(outcome, default=str), review_json=json.dumps(review or {}, default=str)))

    # -- reporting ---------------------------------------------------------
    def rows(self, evidence=None, scope=None, strategy=None, version=None, status="closed", kind="trade"):
        sql, a = "SELECT * FROM journal WHERE kind=? AND status=?", [kind, status]
        for col, v in (("evidence", evidence), ("scope", scope), ("strategy", strategy), ("version", version)):
            if v:
                sql += f" AND {col}=?"; a.append(v)
        return self.c.db.q(sql + " ORDER BY id", a)

    def summary(self, scope="paper") -> dict:
        return {"validated": _stats(self.rows("validated", scope)), "exploratory": _stats(self.rows("exploratory", scope)),
                "note": "classes are reported separately and never merged; only 'validated' feeds promotion gates"}

    def by_version(self, strategy, scope="paper") -> dict:
        out = {}
        for v in {x["version"] for x in self.rows("validated", scope, strategy)}:
            out[v] = _stats(self.rows("validated", scope, strategy, v))
        return out
