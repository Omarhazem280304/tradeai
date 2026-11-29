from __future__ import annotations

import numpy as np
import pandas as pd

from .. import indicators as ind
from .base import Strategy, positions_from_signals


class EmaCross(Strategy):
    name = "ema_cross"
    defaults = {"fast": 20, "slow": 50, "stop_atr": 2.5, "tp_atr": 0.0}
    grid = {"fast": [10, 20, 30], "slow": [50, 100, 150], "stop_atr": [2.0, 3.0]}

    def valid(self, p): return p["fast"] < p["slow"]

    def signal(self, df, p):
        f, s = ind.ema(df["close"], p["fast"]), ind.ema(df["close"], p["slow"])
        out = pd.Series(np.where(f > s, 1.0, -1.0), index=df.index)
        return out.where(f.notna() & s.notna(), 0.0)


class RsiReversion(Strategy):
    name = "rsi_reversion"
    defaults = {"n": 14, "lo": 30, "hi": 70, "exit": 50, "stop_atr": 2.0, "tp_atr": 0.0}
    grid = {"n": [7, 14], "lo": [20, 30], "stop_atr": [2.0, 3.0]}

    def valid(self, p): return p["lo"] < p["exit"] < p["hi"]

    def signal(self, df, p):
        x = ind.rsi(df["close"], p["n"])
        return positions_from_signals(x < p["lo"], x > p["exit"], x > p["hi"], x < p["exit"], df.index)


class DonchianBreakout(Strategy):
    name = "donchian_breakout"
    defaults = {"n": 20, "m": 10, "stop_atr": 2.5, "tp_atr": 0.0}
    grid = {"n": [20, 40, 80], "m": [10, 20], "stop_atr": [2.0, 3.0]}

    def valid(self, p): return p["m"] < p["n"]

    def signal(self, df, p):
        c = df["close"]
        up, dn = ind.donchian(df, p["n"]), ind.donchian(df, p["m"])
        return positions_from_signals(c > up["upper"], c < dn["lower"], c < up["lower"], c > dn["upper"], df.index)


class BollingerReversion(Strategy):
    name = "bb_reversion"
    defaults = {"n": 20, "k": 2.0, "stop_atr": 2.0, "tp_atr": 0.0}
    grid = {"n": [20, 40], "k": [2.0, 2.5], "stop_atr": [2.0, 3.0]}

    def signal(self, df, p):
        c, b = df["close"], ind.bbands(df["close"], p["n"], p["k"])
        return positions_from_signals(c < b["lower"], c > b["mid"], c > b["upper"], c < b["mid"], df.index)


class MacdTrend(Strategy):
    name = "macd_trend"
    defaults = {"fast": 12, "slow": 26, "signal": 9, "filter": 100, "stop_atr": 2.5, "tp_atr": 0.0}
    grid = {"fast": [8, 12], "slow": [21, 26], "filter": [100, 200], "stop_atr": [2.0, 3.0]}

    def valid(self, p): return p["fast"] < p["slow"]

    def signal(self, df, p):
        c, m = df["close"], ind.macd(df["close"], p["fast"], p["slow"], p["signal"])
        trend = ind.sma(c, p["filter"])
        long_ = (m["macd"] > m["signal"]) & (c > trend)
        short = (m["macd"] < m["signal"]) & (c < trend)
        return pd.Series(np.where(long_, 1.0, np.where(short, -1.0, 0.0)), index=df.index)


BUILTINS = {cls.name: cls for cls in (EmaCross, RsiReversion, DonchianBreakout, BollingerReversion, MacdTrend)}
