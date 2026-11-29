"""Market-data access: cached CSV per (source, symbol, timeframe); pluggable providers."""
from __future__ import annotations

import re
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..util import tf_minutes

_ALIASES = {
    "timestamp": ("timestamp", "time", "date", "datetime", "open time", "open_time", "opentime", "ts"),
    "open": ("open", "o"), "high": ("high", "h"), "low": ("low", "l"),
    "close": ("close", "c", "adj close", "adj_close"),
    "volume": ("volume", "vol", "v", "volume usdt", "tick_volume"),
}


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if isinstance(d.index, pd.DatetimeIndex) and not any(str(c).lower() in _ALIASES["timestamp"] for c in d.columns):
        d = d.reset_index()
    d.columns = [str(c).strip().lower() for c in d.columns]
    pick = {}
    for std, names in _ALIASES.items():
        for n in names:
            if n in d.columns:
                pick[std] = n
                break
    for need in ("timestamp", "open", "high", "low", "close"):
        if need not in pick:
            raise ValueError(f"missing column '{need}' (found: {list(d.columns)})")
    out = pd.DataFrame({k: d[v] for k, v in pick.items()})
    if "volume" not in out:
        out["volume"] = 0.0
    ts = out["timestamp"]
    if pd.api.types.is_numeric_dtype(ts):
        unit = "ms" if ts.dropna().median() > 1e11 else "s"
        out["timestamp"] = pd.to_datetime(ts, unit=unit, utc=True)
    else:
        out["timestamp"] = pd.to_datetime(ts, errors="coerce", utc=True)
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["timestamp", "open", "high", "low", "close"])
    out["volume"] = out["volume"].fillna(0.0)
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1) & (out["high"] >= out["low"])]
    out = out.set_index("timestamp").sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.index.name = "timestamp"
    return out[["open", "high", "low", "close", "volume"]]


def synth_ohlcv(n=8000, tf="1h", seed=0, kind="regime", start="2022-01-01") -> pd.DataFrame:
    """Synthetic data for tests/demos ONLY. 'regime' has persistent drift segments; 'random' has no edge."""
    rng = np.random.default_rng(seed)
    if kind == "random":
        ret = 0.004 * rng.standard_normal(n)
    else:
        ret = np.empty(n)
        i = 0
        while i < n:
            ln = int(rng.integers(150, 700))
            drift = rng.choice([0.0007, -0.0005, 0.0, 0.0004])
            vol = rng.choice([0.003, 0.006])
            seg = drift + vol * rng.standard_normal(min(ln, n - i))
            for j in range(1, len(seg)):
                seg[j] += 0.08 * seg[j - 1]
            ret[i:i + len(seg)] = seg
            i += ln
    close = 100 * np.exp(np.cumsum(ret))
    prev = np.concatenate([[100.0], close[:-1]])
    open_ = prev * (1 + 0.0004 * rng.standard_normal(n))
    wick = np.abs(rng.standard_normal(n)) * 0.0025
    high = np.maximum(open_, close) * (1 + wick)
    low = np.minimum(open_, close) * (1 - np.abs(rng.standard_normal(n)) * 0.0025)
    idx = pd.date_range(start, periods=n, freq=f"{tf_minutes(tf)}min", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.lognormal(8, 0.5, n)}, index=idx).rename_axis("timestamp")


class DataProvider:
    name = "base"
    static = False

    def fetch(self, symbol, timeframe, start=None, limit=None) -> pd.DataFrame:
        raise NotImplementedError


class SyntheticProvider(DataProvider):
    name, static = "synthetic", True

    def fetch(self, symbol, timeframe, start=None, limit=None):
        kind = "random" if "RND" in symbol.upper() else "regime"
        return synth_ohlcv(limit or 8000, timeframe, zlib.crc32(symbol.encode()) % 2**31, kind)


class CCXTProvider(DataProvider):
    """Crypto OHLCV via public endpoints (no API key needed)."""

    def __init__(self, exchange="binance"):
        self.name, self._ex = f"ccxt:{exchange}", None
        self.exchange = exchange

    def fetch(self, symbol, timeframe, start=None, limit=None):
        import ccxt  # lazy
        if self._ex is None:
            self._ex = getattr(ccxt, self.exchange)({"enableRateLimit": True})
        since = int(start.timestamp() * 1000) if start is not None else None
        rows = []
        for _ in range(300):
            batch = self._ex.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            if not batch:
                break
            rows += batch
            since = batch[-1][0] + 1
            if len(batch) < 2 or (limit and len(rows) >= limit):
                break
        return normalize_ohlcv(pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]))


class YFinanceProvider(DataProvider):
    """Stocks / FX (e.g. EURUSD=X) / indices via Yahoo (intraday history is limited by Yahoo)."""
    name = "yfinance"

    def fetch(self, symbol, timeframe, start=None, limit=None):
        import yfinance as yf  # lazy
        interval = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "4h": "60m", "1d": "1d", "1w": "1wk"}[timeframe]
        period = "max" if timeframe in ("1d", "1w") else ("730d" if timeframe in ("1h", "4h") else "59d")
        df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = normalize_ohlcv(df.reset_index())
        if timeframe == "4h":
            df = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        return df


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=\-]", "_", s)


class DataHub:
    def __init__(self, settings):
        self.s = settings
        self.root = Path(settings.data_dir) / "cache"
        self.root.mkdir(parents=True, exist_ok=True)
        self._providers: dict[str, DataProvider] = {"synthetic": SyntheticProvider()}

    def _default_source(self, symbol):
        if self.s.data_source != "auto":
            return self.s.data_source
        return "ccxt:binance" if "/" in symbol else "yfinance"

    def _provider(self, src):
        if src == "local":
            return None
        if src not in self._providers:
            if src.startswith("ccxt"):
                self._providers[src] = CCXTProvider(src.split(":", 1)[1] if ":" in src else "binance")
            elif src == "yfinance":
                self._providers[src] = YFinanceProvider()
            else:
                raise ValueError(f"unknown data source '{src}'")
        return self._providers[src]

    def path(self, symbol, timeframe, src):
        return self.root / f"{_safe(src)}__{_safe(symbol)}__{timeframe}.csv"

    def save(self, df, symbol, timeframe, src="local"):
        p = self.path(symbol, timeframe, src)
        df.to_csv(p)
        return p

    def get(self, symbol, timeframe, days=365, source=None, refresh=False, closed_only=True, as_of=None) -> pd.DataFrame:
        src = source or self._default_source(symbol)
        p = self.path(symbol, timeframe, src)
        m = tf_minutes(timeframe)
        need = int(days * 1440 / m) if days else None
        df = None
        if p.exists():
            df = pd.read_csv(p, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True)
        prov = self._provider(src)
        if prov is not None:
            now = datetime.now(timezone.utc)
            if prov.static:
                if df is None or (need and len(df) < need):
                    df = normalize_ohlcv(prov.fetch(symbol, timeframe, limit=need))
                    df.to_csv(p)
            elif refresh or df is None or (now - df.index[-1].to_pydatetime()) > timedelta(minutes=1.5 * m):
                start = (df.index[-1].to_pydatetime() if df is not None and not refresh
                         else now - timedelta(days=days or 365))
                new = prov.fetch(symbol, timeframe, start=start, limit=need)
                df = normalize_ohlcv(pd.concat([df, new])) if df is not None else new
                df.to_csv(p)
        if df is None:
            raise FileNotFoundError(f"no data for {symbol} {timeframe} from '{src}'. "
                                    f"Import a CSV/Excel with `import-ohlcv` or pick another source.")
        if as_of is not None:
            df = df[df.index <= pd.Timestamp(as_of)]
        elif closed_only and prov is not None and not prov.static and len(df):
            if df.index[-1].to_pydatetime() + timedelta(minutes=m) > datetime.now(timezone.utc):
                df = df.iloc[:-1]
        return df.tail(need) if need else df

    def latest_price(self, symbol, timeframe, source=None) -> float:
        return float(self.get(symbol, timeframe, days=5, source=source).iloc[-1]["close"])
