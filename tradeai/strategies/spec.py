"""Declarative strategies: the AI can define ANY combination of whitelisted indicators and
conditions as JSON. There is no exec/eval - a spec is data, validated before it is ever run.

spec = {
  "name": "my_strat", "allow_short": false, "stop_atr": 2.0, "tp_atr": 0,
  "params": {"rsi_lo": 30}, "grid": {"rsi_lo": [20, 25, 30]},
  "entry_long":  {"all": [ {"left": {"ind":"rsi","params":{"n":14}}, "op":"<", "right": {"param":"rsi_lo"}},
                           {"left": {"price":"close"}, "op":">", "right": {"ind":"sma","params":{"n":200}}} ]},
  "exit_long":   {"all": [ {"left": {"ind":"rsi","params":{"n":14}}, "op":">", "right": {"const":50}} ]},
  "entry_short": null, "exit_short": null
}
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import indicators as ind
from .base import Strategy, positions_from_signals

OPS = (">", "<", ">=", "<=", "crosses_above", "crosses_below")
SIDES = ("entry_long", "exit_long", "entry_short", "exit_short")
MAX_CONDS, MAX_DEPTH = 12, 3


def _check_operand(o, params):
    if not isinstance(o, dict) or len(o) < 1:
        raise ValueError(f"bad operand {o!r}")
    if "const" in o:
        if not isinstance(o["const"], (int, float)) or isinstance(o["const"], bool):
            raise ValueError("const must be a number")
    elif "price" in o:
        if o["price"] not in ind.SOURCES:
            raise ValueError(f"price must be one of {ind.SOURCES}")
    elif "param" in o:
        if o["param"] not in params:
            raise ValueError(f"param '{o['param']}' not declared in spec.params")
    elif "ind" in o:
        if o["ind"] not in ind.INDICATORS:
            raise ValueError(f"unknown indicator '{o['ind']}'. allowed: {sorted(ind.INDICATORS)}")
        bounds = ind.INDICATORS[o["ind"]][0]
        if o.get("src", "close") not in ind.SOURCES:
            raise ValueError(f"unknown source '{o.get('src')}'")
        for k, v in (o.get("params") or {}).items():
            if k not in bounds:
                raise ValueError(f"indicator '{o['ind']}' has no param '{k}' (allowed: {list(bounds)})")
            if isinstance(v, dict) and "param" in v:
                if v["param"] not in params:
                    raise ValueError(f"param '{v['param']}' not declared")
            elif not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError("indicator params must be numbers or {'param': name}")
            elif not (bounds[k][0] <= v <= bounds[k][1]):
                raise ValueError(f"{o['ind']}.{k}={v} out of range [{bounds[k][0]},{bounds[k][1]}]")
    else:
        raise ValueError(f"operand needs one of const/price/param/ind: {o!r}")


def _walk(node, params, depth=0, counter=None):
    counter = counter if counter is not None else [0]
    if node is None:
        return
    if depth > MAX_DEPTH:
        raise ValueError("conditions nested too deep")
    if not isinstance(node, dict):
        raise ValueError("condition node must be an object")
    if "all" in node or "any" in node:
        key = "all" if "all" in node else "any"
        if not isinstance(node[key], list) or not node[key]:
            raise ValueError(f"'{key}' must be a non-empty list")
        for ch in node[key]:
            _walk(ch, params, depth + 1, counter)
        return
    counter[0] += 1
    if counter[0] > MAX_CONDS:
        raise ValueError(f"too many conditions (max {MAX_CONDS})")
    if node.get("op") not in OPS:
        raise ValueError(f"op must be one of {OPS}")
    _check_operand(node.get("left"), params)
    _check_operand(node.get("right"), params)


def validate_spec(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    name = spec.get("name", "")
    if not isinstance(name, str) or not name.replace("_", "").replace("-", "").isalnum() or len(name) > 48:
        raise ValueError("spec.name must be alphanumeric/underscore, <=48 chars")
    params = spec.get("params") or {}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in params.values()):
        raise ValueError("spec.params values must be numbers")
    grid = spec.get("grid") or {}
    for k, vals in grid.items():
        if not isinstance(vals, list) or not vals or not all(isinstance(v, (int, float)) for v in vals):
            raise ValueError(f"grid['{k}'] must be a list of numbers")
        if k not in params and k not in ("stop_atr", "tp_atr"):
            raise ValueError(f"grid key '{k}' is not a declared param")
    if not spec.get("entry_long") and not (spec.get("allow_short") and spec.get("entry_short")):
        raise ValueError("spec needs entry_long (or entry_short with allow_short)")
    for side in SIDES:
        _walk(spec.get(side), params)
    stop = spec.get("stop_atr", 2.0)
    if not isinstance(stop, (int, float)) or not (0.5 <= stop <= 10):
        raise ValueError("stop_atr must be in [0.5, 10] - a stop is mandatory")
    tp = spec.get("tp_atr", 0)
    if not isinstance(tp, (int, float)) or not (0 <= tp <= 30):
        raise ValueError("tp_atr must be in [0, 30]")
    return spec


class SpecStrategy(Strategy):
    kind = "spec"

    def __init__(self, spec: dict):
        self.spec = validate_spec(spec)
        self.name = spec["name"]
        self.defaults = {**(spec.get("params") or {}), "stop_atr": float(spec.get("stop_atr", 2.0)),
                         "tp_atr": float(spec.get("tp_atr", 0.0))}
        self.grid = spec.get("grid") or {}

    # -- evaluation ------------------------------------------------------
    def _operand(self, df, o, p, cache):
        if "const" in o:
            return float(o["const"])
        if "param" in o:
            return float(p[o["param"]])
        if "price" in o:
            return df[o["price"]]
        params = {k: (p[v["param"]] if isinstance(v, dict) else v) for k, v in (o.get("params") or {}).items()}
        key = (o["ind"], tuple(sorted(params.items())), o.get("src", "close"), o.get("field"))
        if key not in cache:
            cache[key] = ind.compute_indicator(df, o["ind"], params, o.get("src", "close"), o.get("field"))
        return cache[key]

    def _eval(self, df, node, p, cache):
        if node is None:
            return pd.Series(False, index=df.index)
        if "all" in node or "any" in node:
            key = "all" if "all" in node else "any"
            parts = [self._eval(df, ch, p, cache) for ch in node[key]]
            out = parts[0]
            for x in parts[1:]:
                out = (out & x) if key == "all" else (out | x)
            return out
        l, r_ = self._operand(df, node["left"], p, cache), self._operand(df, node["right"], p, cache)
        l = l if isinstance(l, pd.Series) else pd.Series(l, index=df.index)
        r_ = r_ if isinstance(r_, pd.Series) else pd.Series(r_, index=df.index)
        op = node["op"]
        if op == ">": res = l > r_
        elif op == "<": res = l < r_
        elif op == ">=": res = l >= r_
        elif op == "<=": res = l <= r_
        elif op == "crosses_above": res = (l > r_) & (l.shift(1) <= r_.shift(1))
        else: res = (l < r_) & (l.shift(1) >= r_.shift(1))
        return res.fillna(False)

    def signal(self, df, p):
        cache: dict = {}
        sig = {s: self._eval(df, self.spec.get(s), p, cache).to_numpy() for s in SIDES}
        if not self.spec.get("allow_short"):
            sig["entry_short"] = np.zeros(len(df), bool)
        return positions_from_signals(sig["entry_long"], sig["exit_long"], sig["entry_short"], sig["exit_short"], df.index)
