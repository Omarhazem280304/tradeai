"""Causal indicators (value at bar t uses only bars <= t) + a whitelist the AI can use in strategy specs."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s, n): return s.rolling(n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return out.mask((dn == 0) & (up > 0), 100.0)


def atr(df, n=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def macd(s, fast=12, slow=26, signal=9):
    m = ema(s, fast) - ema(s, slow)
    sg = m.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": m, "signal": sg, "hist": m - sg})


def bbands(s, n=20, k=2.0):
    mid, sd = s.rolling(n).mean(), s.rolling(n).std(ddof=0)
    return pd.DataFrame({"mid": mid, "upper": mid + k * sd, "lower": mid - k * sd})


def donchian(df, n=20):
    """Channel of the PREVIOUS n bars (excludes current bar, so a breakout is detectable)."""
    return pd.DataFrame({"upper": df["high"].rolling(n).max().shift(1), "lower": df["low"].rolling(n).min().shift(1)})


def stoch(df, n=14, d=3):
    lo, hi = df["low"].rolling(n).min(), df["high"].rolling(n).max()
    k = 100 * (df["close"] - lo) / (hi - lo).replace(0, np.nan)
    return pd.DataFrame({"k": k, "d": k.rolling(d).mean()})


def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def zscore(s, n=20): return (s - s.rolling(n).mean()) / s.rolling(n).std(ddof=0).replace(0, np.nan)
def roc(s, n=10): return s.pct_change(n) * 100
def stdev(s, n=20): return s.rolling(n).std(ddof=0)


# name -> (param bounds {name: (lo, hi, default)}, fields or None, fn(df, src, **params))
INDICATORS = {
    "sma": ({"n": (2, 1000, 20)}, None, lambda df, s, n: sma(s, n)),
    "ema": ({"n": (2, 1000, 20)}, None, lambda df, s, n: ema(s, n)),
    "rsi": ({"n": (2, 200, 14)}, None, lambda df, s, n: rsi(s, n)),
    "roc": ({"n": (1, 500, 10)}, None, lambda df, s, n: roc(s, n)),
    "zscore": ({"n": (5, 500, 20)}, None, lambda df, s, n: zscore(s, n)),
    "stdev": ({"n": (2, 500, 20)}, None, lambda df, s, n: stdev(s, n)),
    "atr": ({"n": (2, 200, 14)}, None, lambda df, s, n: atr(df, n)),
    "adx": ({"n": (5, 100, 14)}, None, lambda df, s, n: adx(df, n)),
    "volume_ratio": ({"n": (2, 500, 20)}, None, lambda df, s, n: df["volume"] / sma(df["volume"], n).replace(0, np.nan)),
    "macd": ({"fast": (2, 200, 12), "slow": (3, 400, 26), "signal": (2, 100, 9)}, ("macd", "signal", "hist"),
             lambda df, s, fast, slow, signal: macd(s, fast, slow, signal)),
    "bbands": ({"n": (5, 500, 20), "k": (0.5, 5.0, 2.0)}, ("mid", "upper", "lower"), lambda df, s, n, k: bbands(s, n, k)),
    "donchian": ({"n": (2, 500, 20)}, ("upper", "lower"), lambda df, s, n: donchian(df, n)),
    "stoch": ({"n": (2, 200, 14), "d": (1, 50, 3)}, ("k", "d"), lambda df, s, n, d: stoch(df, n, d)),
}
SOURCES = ("open", "high", "low", "close", "volume")


def compute_indicator(df, name, params=None, src="close", field=None):
    if name not in INDICATORS:
        raise ValueError(f"unknown indicator '{name}'. allowed: {sorted(INDICATORS)}")
    if src not in SOURCES:
        raise ValueError(f"unknown source '{src}'")
    bounds, fields_, fn = INDICATORS[name]
    params = dict(params or {})
    for k in params:
        if k not in bounds:
            raise ValueError(f"indicator '{name}' has no param '{k}' (allowed: {list(bounds)})")
    kw = {}
    for k, (lo, hi, dflt) in bounds.items():
        v = params.get(k, dflt)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not (lo <= v <= hi):
            raise ValueError(f"param {name}.{k}={v!r} out of range [{lo},{hi}]")
        kw[k] = int(v) if isinstance(dflt, int) else float(v)
    out = fn(df, df[src], **kw)
    if fields_:
        if field not in fields_:
            raise ValueError(f"indicator '{name}' needs field in {fields_}")
        return out[field]
    return out
