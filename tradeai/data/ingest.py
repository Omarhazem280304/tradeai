"""Import the user's own history: OHLCV files and past trade logs (CSV / Excel)."""
from __future__ import annotations

import pandas as pd

from .hub import DataHub, normalize_ohlcv


def _read(path: str) -> pd.DataFrame:
    return pd.read_excel(path) if str(path).lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)


def import_ohlcv_file(hub: DataHub, path: str, symbol: str, timeframe: str) -> dict:
    df = normalize_ohlcv(_read(path))
    hub.save(df, symbol, timeframe, "local")
    return {"symbol": symbol, "timeframe": timeframe, "rows": len(df), "start": str(df.index[0]), "end": str(df.index[-1]),
            "use_with": "source='local'"}


_TRADE_ALIASES = {
    "symbol": ("symbol", "pair", "instrument", "asset", "ticker"),
    "side": ("side", "type", "direction", "action"),
    "qty": ("qty", "quantity", "size", "volume", "amount", "lots"),
    "entry": ("entry", "entry_price", "open_price", "price_open", "buy_price"),
    "exit": ("exit", "exit_price", "close_price", "price_close", "sell_price"),
    "ts_open": ("open_time", "ts_open", "entry_time", "time_open", "opened", "date"),
    "ts_close": ("close_time", "ts_close", "exit_time", "time_close", "closed"),
    "pnl": ("pnl", "profit", "net_profit", "p/l", "realized_pnl"),
    "fees": ("fees", "fee", "commission", "commissions"),
    "strategy": ("strategy", "setup", "tag", "comment", "notes"),
}


def import_trade_history(db, path: str, mode: str = "imported") -> dict:
    """Load past trades as lessons-in-waiting. They go to memory as mode='imported' (never used to
    validate a strategy - only to review habits/mistakes)."""
    df = _read(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    col = {}
    for std, names in _TRADE_ALIASES.items():
        for n in names:
            if n in df.columns:
                col[std] = n
                break
    if "symbol" not in col or ("pnl" not in col and not {"entry", "exit"} <= set(col)):
        raise ValueError(f"need a symbol column and either pnl or entry+exit. found: {list(df.columns)}")
    n = 0
    for _, row in df.iterrows():
        g = lambda k, d=None: row[col[k]] if k in col and pd.notna(row[col[k]]) else d
        side_raw = str(g("side", "buy")).lower()
        side = -1 if side_raw.startswith(("s", "short")) else 1
        qty, entry, exit_ = float(g("qty", 1) or 1), g("entry"), g("exit")
        fees = float(g("fees", 0) or 0)
        pnl = g("pnl")
        if pnl is None:
            pnl = side * qty * (float(exit_) - float(entry)) - fees
        db.add_trade(mode, str(g("symbol")), side, qty, float(entry) if entry is not None else None,
                     float(exit_) if exit_ is not None else None, g("ts_open", ""), g("ts_close", g("ts_open", "")),
                     float(pnl), fees, strategy=str(g("strategy", "")), source="import")
        n += 1
    db.add_note(f"imported {n} historical trades from {path}", "import")
    return {"imported": n}
