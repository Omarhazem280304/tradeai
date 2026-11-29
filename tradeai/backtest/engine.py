"""Bar-by-bar backtester.

No look-ahead by construction:
  * a signal computed at the CLOSE of bar j is executed at the OPEN of bar j+latency (latency >= 1)
  * position size / stop use ATR of the signal bar j (known at that time)
  * stops/targets are checked on the high/low of bars AFTER entry; if stop and target are both inside one bar
    the stop is assumed to hit first (pessimistic); gaps through a stop fill at the open
  * commission + slippage are charged on every fill
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .. import indicators as ind


@dataclass(frozen=True)
class BtConfig:
    initial_equity: float = 10_000.0
    commission_pct: float = 0.10
    slippage_pct: float = 0.05
    latency_bars: int = 1
    risk_per_trade_pct: float = 0.5
    max_position_pct: float = 10.0
    max_leverage: float = 1.0
    allow_short: bool = False
    stop_atr: float = 2.0
    tp_atr: float = 0.0
    atr_n: int = 14

    @classmethod
    def from_settings(cls, s) -> "BtConfig":
        return cls(initial_equity=s.initial_equity, commission_pct=s.costs.commission_pct, slippage_pct=s.costs.slippage_pct,
                   latency_bars=s.costs.latency_bars, risk_per_trade_pct=s.risk.max_risk_per_trade_pct,
                   max_position_pct=s.risk.max_position_pct, max_leverage=s.risk.max_leverage, allow_short=s.allow_short)

    def stressed(self, mult=2.0) -> "BtConfig":
        return replace(self, commission_pct=self.commission_pct * mult, slippage_pct=self.slippage_pct * mult)


@dataclass
class BtResult:
    equity: pd.Series
    trades: pd.DataFrame
    inpos: np.ndarray
    initial: float

    @property
    def returns(self) -> pd.Series:
        return self.equity.div(self.equity.shift(1).fillna(self.initial)) - 1.0


def run_backtest(df: pd.DataFrame, target, cfg: BtConfig, eval_start: int = 0) -> BtResult:
    n = len(df)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = ind.atr(df, cfg.atr_n).to_numpy(float)
    tgt = np.sign(np.nan_to_num(np.asarray(target, float)))
    if not cfg.allow_short:
        tgt = np.maximum(tgt, 0.0)
    L = max(1, int(cfg.latency_bars))
    fee, slip = cfg.commission_pct / 100, cfg.slippage_pct / 100

    eq = cfg.initial_equity
    d, qty, entry, stop, tp, entry_i, entry_fee = 0, 0.0, 0.0, np.nan, np.nan, -1, 0.0
    blocked = 0
    curve = np.full(n, np.nan)
    inpos = np.zeros(n, bool)
    trades = []

    def close(k, px, reason):
        nonlocal eq, d
        gross = d * qty * (px - entry)
        xfee = qty * px * fee
        eq += gross - xfee
        net = gross - xfee - entry_fee
        trades.append({"entry_i": entry_i, "exit_i": k, "side": d, "entry": entry, "exit": px, "qty": qty, "pnl": net,
                       "ret_pct": net / (qty * entry) * 100, "bars": k - entry_i, "reason": reason})
        d = 0

    for k in range(eval_start, n):
        j = k - L
        desired = tgt[j] if j >= eval_start else 0.0
        if desired != blocked:
            blocked = 0
        if desired != d:
            if d != 0:
                close(k, o[k] * (1 - d * slip), "signal")
            if desired != 0 and blocked == 0 and not np.isnan(atr[j]) and atr[j] > 0:
                px = o[k] * (1 + desired * slip)
                dist = cfg.stop_atr * atr[j]
                frac = min(cfg.max_position_pct / 100, cfg.risk_per_trade_pct / 100 / (dist / px), cfg.max_leverage)
                notional = eq * frac
                if notional > 0:
                    d, qty, entry, entry_i = int(desired), notional / px, px, k
                    stop = px - d * dist
                    tp = px + d * cfg.tp_atr * atr[j] if cfg.tp_atr > 0 else np.nan
                    entry_fee = notional * fee
                    eq -= entry_fee
        if d != 0:
            if d == 1:
                if l[k] <= stop:
                    close(k, min(stop, o[k]) * (1 - slip), "stop"); blocked = 1
                elif tp == tp and h[k] >= tp:
                    close(k, max(tp, o[k]), "tp"); blocked = 1
            else:
                if h[k] >= stop:
                    close(k, max(stop, o[k]) * (1 + slip), "stop"); blocked = -1
                elif tp == tp and l[k] <= tp:
                    close(k, min(tp, o[k]), "tp"); blocked = -1
        m = eq + (d * qty * (c[k] - entry) if d != 0 else 0.0)
        curve[k], inpos[k] = m, d != 0
        if m <= 0:
            curve[k:] = 0.0
            break
    if d != 0:
        close(n - 1, c[n - 1], "end")

    idx = df.index[eval_start:]
    equity = pd.Series(curve[eval_start:], index=idx).ffill().fillna(cfg.initial_equity)
    tr = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["entry_i", "exit_i", "side", "entry", "exit", "qty", "pnl", "ret_pct", "bars", "reason"])
    return BtResult(equity, tr, inpos[eval_start:], cfg.initial_equity)
