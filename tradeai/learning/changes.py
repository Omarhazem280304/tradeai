"""Controlled strategy changes: documented hypothesis -> new NAME (fresh holdout, still pays the trial penalty) ->
full walk-forward + holdout -> head-to-head against the current version on identical folds -> activation -> rollback.

  * a change that cites failure cases needs >= min_cases_for_change of them over >= min_case_days days (never one trade)
  * paper mode: an accepted change activates automatically (the old version is kept as the rollback target)
  * live modes: an accepted change waits for a human (`approve_change`)
  * rollback is always allowed (it restores a previously validated version); auto-rollback triggers on live-paper degradation"""
from __future__ import annotations

import json

import numpy as np

from ..backtest.engine import BtConfig
from ..backtest.validate import dev_split, validate_strategy
from ..backtest.walkforward import walk_forward
from ..modes import Mode, trade_stats
from ..strategies import BUILTINS, get_strategy, validate_spec
from ..util import now_iso, periods_per_year, r
from .versions import version_of


def active_version(ctx, strategy, symbol, tf):
    rows = ctx.db.q("SELECT * FROM strategy_versions WHERE strategy=? AND symbol=? AND timeframe=? AND status='active' "
                    "ORDER BY id DESC LIMIT 1", (strategy, symbol, tf))
    return rows[0] if rows else None


def register_version(ctx, strategy_name, symbol, tf, params, evidence, parent_id=None, reason="initial validation") -> int:
    st = get_strategy(ctx.db, strategy_name)
    return ctx.db.insert("strategy_versions", dict(ts=now_iso(), strategy=strategy_name, symbol=symbol, timeframe=tf,
                         version=version_of(st, params), params_json=json.dumps(params, default=str), status="active",
                         parent_id=parent_id, evidence_json=json.dumps(evidence, default=str), reason=reason))


def propose_change(ctx, base, symbol, tf, candidate, hypothesis, case_ids=(), spec=None) -> dict:
    db, cfg = ctx.db, ctx.settings.learning
    cur = active_version(ctx, base, symbol, tf)
    if cur is None:
        raise ValueError(f"'{base}' has no active validated version for {symbol} {tf}")
    if len((hypothesis or "").strip()) < 20:
        raise ValueError("a documented hypothesis (>=20 chars) is required")
    if candidate == base:
        raise ValueError("candidate needs a NEW name: the base's holdout is already consumed")
    if spec is not None:
        spec = {**spec, "name": candidate}
        validate_spec(spec)
        db.upsert_strategy(candidate, "spec", spec)
    else:
        get_strategy(db, candidate)           # must already exist
    if db.get_holdout(candidate, symbol, tf) is not None:
        raise ValueError("candidate's holdout is already consumed; use a new name")
    status, why = "proposed", ""
    case_ids = list(case_ids)
    if case_ids:
        cases = [c for cid in case_ids for c in db.select("failure_cases", {"id": cid})]
        days = len({c["day"] for c in cases})
        if len(cases) != len(case_ids) or any(c["strategy"] != base for c in cases):
            raise ValueError("cited cases must exist and belong to the base strategy")
        if len(cases) < cfg.min_cases_for_change or days < cfg.min_case_days:
            status, why = "rejected", (f"insufficient evidence: {len(cases)} case(s) over {days} day(s); need "
                                       f">={cfg.min_cases_for_change} over >={cfg.min_case_days} days. One trade never justifies a change.")
    pid = db.insert("change_proposals", dict(ts=now_iso(), strategy=base, symbol=symbol, timeframe=tf, base_version=cur["version"],
                                             candidate=candidate, hypothesis=hypothesis, case_ids_json=json.dumps(case_ids),
                                             status=status, decision_reason=why, decided_by="auto" if why else None))
    return {"proposal_id": pid, "status": status, "reason": why}


def compare_versions(ctx, base, candidate, symbol, tf, days=1500) -> dict:
    """Both strategies through IDENTICAL walk-forward windows on the dev data (holdout untouched)."""
    s = ctx.settings
    df = ctx.hub.get(symbol, tf, days=days)
    dev, _ = dev_split(df, s.validation)
    ppy, cfg = periods_per_year(tf, s.asset_class), BtConfig.from_settings(s)
    a = walk_forward(get_strategy(ctx.db, base), dev, None, cfg, s.validation, ppy)
    b = walk_forward(get_strategy(ctx.db, candidate), dev, None, cfg, s.validation, ppy)
    fa, fb = [f["oos_ret_pct"] for f in a["folds"]], [f["oos_ret_pct"] for f in b["folds"]]
    out = {"base": {"oos_sharpe": a["oos"]["sharpe"], "max_dd_pct": a["oos"]["max_dd_pct"], "trades": a["oos"]["n_trades"]},
           "candidate": {"oos_sharpe": b["oos"]["sharpe"], "max_dd_pct": b["oos"]["max_dd_pct"], "trades": b["oos"]["n_trades"],
                         "dsr": b["dsr"]},
           "fold_win_frac": float(np.mean([y > x for x, y in zip(fa, fb)]))}
    ctx.db.add_experiment(f"{base}->{candidate}", symbol, tf, "compare", {}, out, "n/a", n_trials=0)
    return out


def _activate(ctx, p, params, metrics, by):
    db = ctx.db
    db.set_deployment_status(p["strategy"], p["symbol"], p["timeframe"], "superseded")
    db.set_deployment(p["candidate"], p["symbol"], p["timeframe"], params, metrics, "active")
    base_row = active_version(ctx, p["strategy"], p["symbol"], p["timeframe"])
    if base_row:
        db.update("strategy_versions", base_row["id"], {"status": "retired"})     # kept: it is the rollback target
    register_version(ctx, p["candidate"], p["symbol"], p["timeframe"], params, {"proposal": p["id"], "hypothesis": p["hypothesis"]},
                     parent_id=base_row["id"] if base_row else None, reason=f"accepted change #{p['id']} by {by}")
    db.add_lesson(f"CHANGE ACCEPTED: {p['strategy']} -> {p['candidate']} (#{p['id']}). Rollback target kept.", "change",
                  strategy=p["candidate"], validated=True)


def evaluate_change(ctx, pid) -> dict:
    db, cfg = ctx.db, ctx.settings.learning
    p = db.select("change_proposals", {"id": pid})[0]
    if p["status"] != "proposed":
        return {"status": p["status"], "reason": p["decision_reason"]}
    val = validate_strategy(ctx, p["candidate"], p["symbol"], p["timeframe"], deploy=False)
    if val.get("status") != "validated":
        db.update("change_proposals", pid, dict(status="rejected", decided_ts=now_iso(), decided_by="auto",
                  decision_reason=f"candidate failed validation: {val.get('reasons') or val.get('holdout', {}).get('reasons')}"))
        return {"status": "rejected", "validation": val.get("wf_verdict"), "reasons": val.get("reasons")}
    cmp_ = compare_versions(ctx, p["strategy"], p["candidate"], p["symbol"], p["timeframe"])
    why = []
    if cmp_["candidate"]["oos_sharpe"] < cmp_["base"]["oos_sharpe"] + cfg.min_change_improvement_sharpe:
        why.append(f"OOS Sharpe {cmp_['candidate']['oos_sharpe']} does not beat base {cmp_['base']['oos_sharpe']} by {cfg.min_change_improvement_sharpe}")
    bd = abs(cmp_["base"]["max_dd_pct"] or 0)
    if abs(cmp_["candidate"]["max_dd_pct"] or 0) > max(bd * cfg.max_dd_worsening, 2.0):
        why.append("candidate drawdown materially worse than base")
    if cmp_["fold_win_frac"] < cfg.min_fold_win_frac:
        why.append(f"candidate wins only {cmp_['fold_win_frac']:.0%} of folds < {cfg.min_fold_win_frac:.0%}")
    comp = {"comparison": cmp_, "deploy_params": val["deploy_params"], "deploy_metrics": val["deploy_metrics"]}
    if why:
        db.update("change_proposals", pid, dict(status="rejected", decided_ts=now_iso(), decided_by="auto",
                  decision_reason="; ".join(why), comparison_json=json.dumps(comp, default=str)))
        return {"status": "rejected", "reasons": why, "comparison": cmp_}
    if ctx.modes.current() == Mode.PAPER:
        _activate(ctx, {**p, "id": pid}, val["deploy_params"], val["deploy_metrics"], "auto:paper")
        status = "accepted"
    else:
        status = "accepted_pending_human"
    db.update("change_proposals", pid, dict(status=status, comparison_json=json.dumps(comp, default=str), decided_ts=now_iso(),
                                            decided_by="auto" if status == "accepted" else None,
                                            decision_reason="validated + beat base head-to-head"))
    return {"status": status, "comparison": cmp_}


def approve_change(ctx, pid, by="human") -> dict:            # CLI / admin API only
    p = ctx.db.select("change_proposals", {"id": pid})[0]
    if p["status"] != "accepted_pending_human":
        return {"status": "error", "reason": f"proposal is '{p['status']}'"}
    comp = json.loads(p["comparison_json"])
    _activate(ctx, p, comp["deploy_params"], comp["deploy_metrics"], by)
    ctx.db.update("change_proposals", pid, dict(status="accepted", decided_ts=now_iso(), decided_by=by))
    return {"status": "accepted"}


def rollback(ctx, strategy, symbol, tf, reason, by="ai") -> dict:
    db = ctx.db
    cur = active_version(ctx, strategy, symbol, tf)
    if cur is None or cur["parent_id"] is None:
        return {"status": "error", "reason": "no previous version to roll back to"}
    parent = db.select("strategy_versions", {"id": cur["parent_id"]})[0]
    db.update("strategy_versions", cur["id"], {"status": "rolled_back", "reason": reason[:300]})
    db.update("strategy_versions", parent["id"], {"status": "active"})
    db.set_deployment_status(strategy, symbol, tf, "rolled_back")
    db.set_deployment_status(parent["strategy"], symbol, tf, "active")
    db.add_note(f"ROLLBACK {strategy} -> {parent['strategy']} by {by}: {reason}", "rollback")
    db.add_lesson(f"ROLLBACK: {strategy} replaced by earlier version {parent['strategy']} ({reason})", "rollback", strategy=strategy)
    return {"status": "rolled_back", "restored": parent["strategy"], "version": parent["version"]}


def check_auto_rollback(ctx) -> list[dict]:
    """A new version that underperforms on validated paper trades is rolled back automatically (risk-reducing direction)."""
    cfg, out = ctx.settings.learning, []
    for v in ctx.db.q("SELECT * FROM strategy_versions WHERE status='active' AND parent_id IS NOT NULL"):
        st = trade_stats(ctx.db.trades("paper", strategy=v["strategy"], evidence="validated"), ctx.settings.initial_equity)
        if st["n"] >= cfg.rollback_min_trades and (st["avg_ret_pct"] or 0) < 0 and (st.get("profit_factor") or 0) < 1:
            out.append(rollback(ctx, v["strategy"], v["symbol"], v["timeframe"],
                                f"{st['n']} validated paper trades, avg {st['avg_ret_pct']}%, PF {st.get('profit_factor')}", by="auto"))
    return out
