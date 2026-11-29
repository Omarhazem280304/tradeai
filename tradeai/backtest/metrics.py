from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..util import r


def metrics_from_returns(ret: pd.Series, ppy: float, trades: pd.DataFrame | None = None, inpos=None) -> dict:
    ret = ret.fillna(0.0)
    n = len(ret)
    if n < 2:
        return {"sharpe": 0.0, "n_trades": 0, "bars": n}
    eq = (1 + ret).cumprod()
    sd = ret.std()
    sharpe = ret.mean() / sd * math.sqrt(ppy) if sd > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min() * 100
    dsd = ret[ret < 0].std()
    sortino = ret.mean() / dsd * math.sqrt(ppy) if dsd and dsd > 0 else 0.0
    total = (eq.iloc[-1] - 1) * 100
    years = n / ppy
    cagr = ((eq.iloc[-1] ** (1 / years)) - 1) * 100 if years > 0 and eq.iloc[-1] > 0 else -100.0
    m = {"sharpe": r(sharpe), "sortino": r(sortino), "total_return_pct": r(total, 2), "cagr_pct": r(cagr, 2),
         "max_dd_pct": r(dd, 2), "calmar": r(cagr / abs(dd)) if dd < 0 else None, "bars": n,
         "sr_per_period": float(ret.mean() / sd) if sd > 0 else 0.0}
    nt = 0 if trades is None else len(trades)
    m["n_trades"] = nt
    if nt:
        pnl = trades["pnl"]
        wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
        m.update(win_rate_pct=r((pnl > 0).mean() * 100, 1),
                 profit_factor=r(wins / losses) if losses > 0 else None,
                 avg_trade_pct=r(trades["ret_pct"].mean(), 3),
                 avg_bars=r(trades["bars"].mean(), 1))
    if inpos is not None and len(inpos):
        m["exposure_pct"] = r(float(np.mean(inpos)) * 100, 1)
    return m
