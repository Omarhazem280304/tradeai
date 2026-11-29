from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

TF_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080}


def tf_minutes(tf: str) -> int:
    if tf not in TF_MIN:
        raise ValueError(f"unsupported timeframe '{tf}', use one of {list(TF_MIN)}")
    return TF_MIN[tf]


def periods_per_year(tf: str, asset_class: str = "crypto") -> float:
    m = tf_minutes(tf)
    if tf == "1d":
        return {"crypto": 365.0, "fx": 260.0, "stock": 252.0}[asset_class]
    if tf == "1w":
        return 52.0
    per_year = {"crypto": 525600.0, "fx": 525600.0 * 5 / 7, "stock": 252 * 390.0}[asset_class]
    return per_year / m


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jsonable(o):
    """Recursively convert numpy/pandas values; NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, pd.Series):
        return jsonable(o.to_dict())
    if isinstance(o, pd.DataFrame):
        return jsonable(o.to_dict("records"))
    return o


def r(x, nd=3):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return None if (math.isnan(f) or math.isinf(f)) else round(f, nd)
