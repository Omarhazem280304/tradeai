"""Walk-forward optimisation + holdout + deflated Sharpe: the anti-overfitting machinery."""
from __future__ import annotations

import itertools
import math
from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pandas as pd

from ..util import periods_per_year, r
from .engine import BtConfig, run_backtest
from .metrics import metrics_from_returns

WARMUP = 300
_N = NormalDist()
_EULER = 0.5772156649


def expected_max_sr(var_sr: float, n_trials: int) -> float:
    """Expected maximum per-period Sharpe among n independent trials with zero true skill."""
    n = max(2, int(n_trials))
    return math.sqrt(max(var_sr, 0.0)) * ((1 - _EULER) * _N.inv_cdf(1 - 1 / n) + _EULER * _N.inv_cdf(1 - 1 / (n * math.e)))


def deflated_sharpe(sr: float, T: int, skew: float, kurt: float, sr0: float) -> float:
    """Bailey & Lopez de Prado (2014). sr, sr0 are per-period; kurt is non-excess."""
    if T < 3:
        return 0.0
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return _N.cdf((sr - sr0) * math.sqrt(T - 1) / denom)


def expand_grid(strategy, grid, max_n):
    grid = grid if grid is not None else strategy.grid
    if not grid:
        return [{}]
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]
    combos = [c for c in combos if strategy.valid(strategy.full_params(c))]
    if not combos:
        raise ValueError("grid has no valid combination")
    if len(combos) > max_n:
        raise ValueError(f"grid has {len(combos)} combos (max {max_n}); more combos = more overfitting")
    return combos


def run_one(strategy, df, params, base: BtConfig, eval_start):
    full = strategy.full_params(params)
    tgt = strategy.signal(df, full)
    cfg = replace(base, stop_atr=float(full.get("stop_atr", base.stop_atr)), tp_atr=float(full.get("tp_atr", base.tp_atr)))
    return run_backtest(df, tgt, cfg, eval_start), full


def _sr_pp(ret: pd.Series) -> float:
    sd = ret.std()
    return float(ret.mean() / sd) if sd and sd > 0 else 0.0


def optimize(strategy, df, combos, base, eval_start, ppy, min_trades):
    best, best_score, srs = None, -1e18, []
    for p in combos:
        res, _ = run_one(strategy, df, p, base, eval_start)
        sr = _sr_pp(res.returns)
        srs.append(sr)
        score = sr * math.sqrt(ppy) * min(1.0, len(res.trades) / max(1, min_trades))
        if score > best_score:
            best, best_score = p, score
    return best, best_score, srs


def _slice(df, a, b):
    """df rows [a:b) plus warm-up history before a; returns (slice, eval_start)."""
    w = min(WARMUP, a)
    return df.iloc[a - w:b], w


def geometry(n_dev: int, rules):
    T = n_dev // (rules.train_mult + rules.n_folds)
    return T, n_dev - (rules.train_mult + rules.n_folds) * T


def walk_forward(strategy, dev: pd.DataFrame, grid, base: BtConfig, rules, ppy: float, prior_trials: int = 0) -> dict:
    T, off = geometry(len(dev), rules)
    if T < 100:
        raise ValueError(f"not enough data: {len(dev)} dev bars gives {T}-bar test windows (need >=100). load more history")
    combos = expand_grid(strategy, grid, rules.max_grid)
    min_is_trades = max(5, rules.min_oos_trades // rules.n_folds)
    folds, oos_rets, stress_rets, oos_trades, fold_vars, is_sharpes = [], [], [], [], [], []
    for i in range(rules.n_folds):
        a = off + i * T
        b = a + rules.train_mult * T
        e = b + T
        tr_df, tr_ev = _slice(dev, a, b)
        best, score, srs = optimize(strategy, tr_df, combos, base, tr_ev, ppy, min_is_trades)
        if len(srs) > 1:
            fold_vars.append(float(np.var(srs)))   # selection happens inside each fold -> variance per fold
        is_sharpes.append(score)
        te_df, te_ev = _slice(dev, b, e)
        res, _ = run_one(strategy, te_df, best, base, te_ev)
        stress, _ = run_one(strategy, te_df, best, base.stressed(2.0), te_ev)
        m = metrics_from_returns(res.returns, ppy, res.trades)
        folds.append({"params": best, "is_score": r(score), "oos_sharpe": m["sharpe"], "oos_ret_pct": m["total_return_pct"],
                      "trades": m["n_trades"]})
        oos_rets.append(res.returns)
        stress_rets.append(stress.returns)
        oos_trades.append(res.trades)
    ret = pd.concat(oos_rets)
    ret.index = range(len(ret))  # folds are disjoint in time; index only used for stats
    trades = pd.concat(oos_trades, ignore_index=True) if oos_trades else pd.DataFrame()
    oos = metrics_from_returns(ret, ppy, trades)
    stress_sharpe = metrics_from_returns(pd.concat(stress_rets), ppy)["sharpe"]
    n_trials = len(combos) + prior_trials
    var_sr = float(np.mean(fold_vars)) if fold_vars else 1.0 / max(len(ret), 1)
    sr0 = expected_max_sr(var_sr, n_trials)
    dsr = deflated_sharpe(oos["sr_per_period"], len(ret), float(ret.skew()), float(ret.kurt()) + 3.0, sr0)
    is_mean = float(np.mean(is_sharpes))
    return {"folds": folds, "oos": oos, "stress_sharpe": stress_sharpe, "is_mean_sharpe": r(is_mean), "dsr": r(dsr, 4),
            "n_trials": n_trials, "n_combos": len(combos), "sr0_per_period": sr0}


def wf_verdict(wf: dict, rules) -> tuple[bool, list[str]]:
    oos, why = wf["oos"], []
    if oos["n_trades"] < rules.min_oos_trades:
        why.append(f"only {oos['n_trades']} OOS trades (<{rules.min_oos_trades})")
    if oos["sharpe"] < rules.min_oos_sharpe:
        why.append(f"OOS Sharpe {oos['sharpe']} < {rules.min_oos_sharpe}")
    if wf["dsr"] < rules.min_dsr:
        why.append(f"deflated Sharpe {wf['dsr']} < {rules.min_dsr} (after {wf['n_trials']} trials)")
    if abs(oos["max_dd_pct"]) > rules.max_oos_drawdown_pct:
        why.append(f"OOS drawdown {oos['max_dd_pct']}% too deep")
    prof = np.mean([f["oos_ret_pct"] > 0 for f in wf["folds"]])
    if prof < rules.min_profitable_folds:
        why.append(f"only {prof:.0%} of folds profitable")
    if wf["is_mean_sharpe"] > 0 and oos["sharpe"] < rules.min_is_oos_ratio * wf["is_mean_sharpe"]:
        why.append(f"OOS Sharpe {oos['sharpe']} collapses vs in-sample {wf['is_mean_sharpe']} (overfit)")
    if wf["stress_sharpe"] <= 0:
        why.append("not profitable when costs are doubled")
    return not why, why


def holdout_test(strategy, df, grid, base, rules, ppy, prior_looks: int) -> dict:
    """Optimise on the tail of the dev set, then evaluate ONCE on the untouched holdout."""
    split = int(len(df) * (1 - rules.holdout_frac))
    dev = df.iloc[:split]
    T, _ = geometry(len(dev), rules)
    combos = expand_grid(strategy, grid, rules.max_grid)
    a = split - rules.train_mult * T
    tr_df, tr_ev = _slice(df, a, split)
    best, _, _ = optimize(strategy, tr_df, combos, base, tr_ev, ppy, max(5, rules.min_oos_trades // rules.n_folds))
    ho_df, ho_ev = _slice(df, split, len(df))
    res, full = run_one(strategy, ho_df, best, base, ho_ev)
    stress, _ = run_one(strategy, ho_df, best, base.stressed(2.0), ho_ev)
    m = metrics_from_returns(res.returns, ppy, res.trades, res.inpos)
    need = rules.min_holdout_sharpe * (1 + 0.25 * math.log2(1 + prior_looks)) if rules.min_holdout_sharpe > 0 else 0.0
    why = []
    if m["n_trades"] < rules.min_holdout_trades:
        why.append(f"only {m['n_trades']} holdout trades (<{rules.min_holdout_trades})")
    if m["sharpe"] <= max(need, 0.0):
        why.append(f"holdout Sharpe {m['sharpe']} not > {r(max(need, 0.0))}")
    if metrics_from_returns(stress.returns, ppy)["sharpe"] <= 0:
        why.append("holdout not profitable with doubled costs")
    return {"params": full, "metrics": m, "passed": not why, "reasons": why, "prior_looks": prior_looks}
