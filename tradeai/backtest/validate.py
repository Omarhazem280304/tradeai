"""End-to-end validation of a strategy: walk-forward -> holdout (once) -> deploy as 'validated'."""
from __future__ import annotations

from .. import features
from ..learning.journal import flat_context
from ..learning.versions import version_of
from ..strategies import get_strategy
from ..util import periods_per_year
from .engine import BtConfig, run_backtest
from .metrics import metrics_from_returns
from .walkforward import holdout_test, run_one, walk_forward, wf_verdict


def dev_split(df, rules):
    s = int(len(df) * (1 - rules.holdout_frac))
    return df.iloc[:s], df.iloc[s:]


def quick_backtest(ctx, strategy_name, symbol, timeframe, params=None, source=None, days=1000) -> dict:
    """Backtest on the DEV portion only (the holdout is never visible here)."""
    s = ctx.settings
    st = get_strategy(ctx.db, strategy_name)
    df = ctx.hub.get(symbol, timeframe, days=days, source=source)
    dev, _ = dev_split(df, s.validation)
    base = BtConfig.from_settings(s)
    res, full = run_one(st, dev, params, base, min(300, len(dev) // 4))
    m = metrics_from_returns(res.returns, periods_per_year(timeframe, s.asset_class), res.trades, res.inpos)
    m.pop("sr_per_period", None)
    eid = ctx.db.add_experiment(strategy_name, symbol, timeframe, "backtest_dev", full, m, "n/a", n_trials=1)
    _journal(ctx, "backtest", "exploratory", symbol, timeframe, st, full, dev, m, eid)
    return {"strategy": strategy_name, "params": full, "dev_bars": len(dev), "metrics": m,
            "note": "dev-set only, in-sample for these params; use validate() for an honest verdict"}


def _journal(ctx, kind, evidence, symbol, timeframe, st, params, df, outcome, eid, review=None):
    """Every research run is journalled with its market context; only holdout-passed runs count as 'validated'."""
    snap = features.snapshot(df) if len(df) > 250 else {}
    context = {"data_start": str(df.index[0]), "data_end": str(df.index[-1]), "bars": len(df), **flat_context(snap, 0, df.index[-1], st.name)}
    ctx.learning.journal.record_research(kind, evidence, symbol, timeframe, st.name, version_of(st, params), params, context,
                                         f"{st.name} ({st.kind})", outcome, eid, review)


def validate_strategy(ctx, strategy_name, symbol, timeframe, grid=None, source=None, days=1500, deploy=True) -> dict:
    s = ctx.settings
    rules, db = s.validation, ctx.db
    st = get_strategy(db, strategy_name)
    df = ctx.hub.get(symbol, timeframe, days=days, source=source)
    ppy = periods_per_year(timeframe, s.asset_class)
    base = BtConfig.from_settings(s)

    prev = db.get_holdout(strategy_name, symbol, timeframe)
    if prev is not None:
        return {"strategy": strategy_name, "status": prev.get("status", "rejected"), "note":
                "holdout already consumed for this strategy/symbol/timeframe; its verdict is final. "
                "A modified strategy must get a NEW name (it still counts toward the trial penalty).", "previous": prev}

    dev, _ = dev_split(df, rules)
    wf = walk_forward(st, dev, grid, base, rules, ppy, prior_trials=db.count_trials(symbol, timeframe))
    ok, why = wf_verdict(wf, rules)
    summary = {"oos": {k: wf["oos"].get(k) for k in ("sharpe", "n_trades", "max_dd_pct", "win_rate_pct", "profit_factor", "avg_trade_pct")},
               "is_sharpe": wf["is_mean_sharpe"], "stress_sharpe": wf["stress_sharpe"], "dsr": wf["dsr"],
               "n_trials": wf["n_trials"], "folds_profitable": sum(f["oos_ret_pct"] > 0 for f in wf["folds"]),
               "n_folds": len(wf["folds"])}
    eid = db.add_experiment(strategy_name, symbol, timeframe, "walk_forward", grid or st.grid, summary,
                            "PASS" if ok else "FAIL", n_trials=wf["n_combos"], notes="; ".join(why))
    _journal(ctx, "walk_forward", "exploratory", symbol, timeframe, st, st.full_params(), dev, summary, eid,
             {"verdict": "PASS" if ok else "FAIL", "reasons": why})
    out = {"strategy": strategy_name, "symbol": symbol, "timeframe": timeframe, "walk_forward": summary,
           "wf_verdict": "PASS" if ok else "FAIL", "reasons": why}
    if not ok:
        db.upsert_strategy(strategy_name, st.kind, getattr(st, "spec", None)); db.set_strategy_status(strategy_name, "rejected")
        out["status"] = "rejected"
        return out

    ho = holdout_test(st, df, grid, base, rules, ppy, prior_looks=db.count_holdouts(symbol, timeframe))
    status = "validated" if ho["passed"] else "rejected"
    db.set_holdout(strategy_name, symbol, timeframe, {"status": status, **ho})
    eid2 = db.add_experiment(strategy_name, symbol, timeframe, "holdout", ho["params"], ho["metrics"],
                             "PASS" if ho["passed"] else "FAIL", n_trials=0, notes="; ".join(ho["reasons"]))
    _journal(ctx, "holdout", "validated" if ho["passed"] else "exploratory", symbol, timeframe, st, ho["params"], df, ho["metrics"], eid2,
             {"verdict": "PASS" if ho["passed"] else "FAIL", "reasons": ho["reasons"], "walk_forward_experiment": eid})
    db.upsert_strategy(strategy_name, st.kind, getattr(st, "spec", None))
    db.set_strategy_status(strategy_name, status)
    if ho["passed"]:
        dm = {"oos_sharpe": wf["oos"]["sharpe"], "oos_avg_trade_pct": wf["oos"].get("avg_trade_pct"),
              "oos_win_rate_pct": wf["oos"].get("win_rate_pct"), "holdout_sharpe": ho["metrics"]["sharpe"]}
        out.update(deploy_params=ho["params"], deploy_metrics=dm)
        if deploy:                                            # change candidates deploy only after head-to-head acceptance
            from ..learning.changes import register_version
            db.set_deployment(strategy_name, symbol, timeframe, ho["params"], dm)
            register_version(ctx, strategy_name, symbol, timeframe, ho["params"], {"walk_forward_experiment": eid, "holdout_experiment": eid2})
    out.update(status=status, holdout={"sharpe": ho["metrics"]["sharpe"], "trades": ho["metrics"]["n_trades"],
                                       "passed": ho["passed"], "reasons": ho["reasons"]})
    return out
