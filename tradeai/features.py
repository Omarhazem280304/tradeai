"""Compact market description (cheap to send to an LLM) and regime labelling."""
from __future__ import annotations

import numpy as np

from . import indicators as ind
from .util import r


def regime_label(df) -> str:
    if len(df) < 230:
        return "unknown"
    c = df["close"]
    e50, e200 = ind.ema(c, 50).iloc[-1], ind.ema(c, 200).iloc[-1]
    a = ind.adx(df, 14).iloc[-1]
    trend = "range"
    if a >= 22:
        trend = "trend_up" if e50 > e200 else "trend_down"
    atrp = (ind.atr(df, 14) / c).iloc[-200:]
    ratio = atrp.iloc[-1] / atrp.median() if atrp.median() > 0 else 1.0
    vol = "hv" if ratio > 1.3 else "lv" if ratio < 0.75 else "mv"
    return f"{trend}|{vol}"


def snapshot(df) -> dict:
    c = df["close"]
    n = len(df)
    pct = lambda k: r((c.iloc[-1] / c.iloc[-1 - k] - 1) * 100, 2) if n > k else None
    atr_v = ind.atr(df, 14).iloc[-1]
    return {
        "ts": str(df.index[-1]),
        "close": r(c.iloc[-1], 6),
        "ret1": pct(1), "ret5": pct(5), "ret20": pct(20),
        "rsi14": r(ind.rsi(c, 14).iloc[-1], 1),
        "atr_pct": r(atr_v / c.iloc[-1] * 100, 2) if not np.isnan(atr_v) else None,
        "adx14": r(ind.adx(df, 14).iloc[-1], 1),
        "z20": r(ind.zscore(c, 20).iloc[-1], 2),
        "ema20_over_50": bool(ind.ema(c, 20).iloc[-1] > ind.ema(c, 50).iloc[-1]) if n > 60 else None,
        "regime": regime_label(df),
    }
