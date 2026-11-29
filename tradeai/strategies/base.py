from __future__ import annotations

import numpy as np
import pandas as pd


class Strategy:
    """signal(df, params) -> Series of target direction in {-1,0,1} at each bar CLOSE.
    Must be causal: value at t may only depend on bars <= t (tests enforce this)."""
    name = "base"
    kind = "builtin"
    defaults: dict = {}
    grid: dict = {}

    def full_params(self, p=None) -> dict:
        return {**self.defaults, **(p or {})}

    def valid(self, p: dict) -> bool:
        return True

    def signal(self, df: pd.DataFrame, p: dict) -> pd.Series:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name, "kind": self.kind, "defaults": self.defaults, "grid": self.grid}


def positions_from_signals(el, xl, es, xs, index) -> pd.Series:
    """Stateful position from entry/exit boolean arrays (exits only act on their own side)."""
    el, xl, es, xs = (np.asarray(a, bool) for a in (el, xl, es, xs))
    out = np.zeros(len(index))
    p = 0
    for i in range(len(index)):
        if p == 1 and xl[i]:
            p = 0
        elif p == -1 and xs[i]:
            p = 0
        if p == 1 and es[i] and not el[i]:
            p = -1
        elif p == -1 and el[i] and not es[i]:
            p = 1
        elif p == 0:
            if el[i] and not es[i]:
                p = 1
            elif es[i] and not el[i]:
                p = -1
        out[i] = p
    return pd.Series(out, index=index)
