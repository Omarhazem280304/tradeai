import numpy as np
import pandas as pd
import pytest

from tradeai.backtest.engine import BtConfig, run_backtest
from tradeai.backtest.validate import validate_strategy
from tradeai.backtest.walkforward import deflated_sharpe, expected_max_sr
from tradeai.data.hub import normalize_ohlcv, synth_ohlcv
from tradeai.strategies import BUILTINS, SpecStrategy, validate_spec

DF = synth_ohlcv(3000, "1h", seed=5)


# ---------------------------------------------------------------- look-ahead
@pytest.mark.parametrize("name", list(BUILTINS))
def test_builtin_signals_are_causal(name):
    st = BUILTINS[name]()
    p = st.full_params()
    full = st.signal(DF, p)
    for t in (400, 1200, 2500):
        part = st.signal(DF.iloc[:t], p)
        assert np.array_equal(part.to_numpy(), full.iloc[:t].to_numpy()), f"{name} changes past signals when future data arrives"


SPEC = {"name": "rsi_trend", "params": {"lo": 30}, "grid": {"lo": [25, 30]}, "stop_atr": 2.0,
        "entry_long": {"all": [{"left": {"ind": "rsi", "params": {"n": 14}}, "op": "<", "right": {"param": "lo"}},
                               {"left": {"price": "close"}, "op": ">", "right": {"ind": "sma", "params": {"n": 100}}}]},
        "exit_long": {"all": [{"left": {"ind": "rsi", "params": {"n": 14}}, "op": ">", "right": {"const": 55}}]}}


def test_spec_strategy_causal_and_trades():
    st = SpecStrategy(SPEC)
    full = st.signal(DF, st.full_params())
    assert full.abs().sum() > 0
    part = st.signal(DF.iloc[:1500], st.full_params())
    assert np.array_equal(part.to_numpy(), full.iloc[:1500].to_numpy())


@pytest.mark.parametrize("bad", [
    {**SPEC, "name": "x; import os"},
    {**SPEC, "entry_long": {"all": [{"left": {"ind": "__import__('os')"}, "op": ">", "right": {"const": 1}}]}},
    {**SPEC, "entry_long": {"all": [{"left": {"ind": "rsi", "params": {"n": 10 ** 9}}, "op": ">", "right": {"const": 1}}]}},
    {**SPEC, "entry_long": {"all": [{"left": {"ind": "rsi"}, "op": "eval", "right": {"const": 1}}]}},
    {**SPEC, "stop_atr": 0},
    {**SPEC, "entry_long": {"all": [{"left": {"param": "nope"}, "op": ">", "right": {"const": 1}}]}},
    {**SPEC, "entry_long": None},
])
def test_spec_rejects_unsafe_or_invalid(bad):
    with pytest.raises(ValueError):
        validate_spec(bad)


# -------------------------------------------------------------------- engine
def test_entry_fills_at_next_open_with_slippage():
    df = synth_ohlcv(600, "1h", seed=1)
    tgt = pd.Series(0.0, index=df.index)
    tgt.iloc[400:420] = 1.0                       # signal known at close of bar 400
    cfg = BtConfig(slippage_pct=0.05, stop_atr=50.0)
    res = run_backtest(df, tgt, cfg, eval_start=300)
    t = res.trades.iloc[0]
    assert t["entry_i"] == 401
    assert t["entry"] == pytest.approx(df["open"].iloc[401] * 1.0005)


def test_costs_reduce_returns_and_stop_caps_loss():
    tgt = pd.Series(1.0, index=DF.index)
    cheap = run_backtest(DF, tgt, BtConfig(commission_pct=0, slippage_pct=0), 300)
    dear = run_backtest(DF, tgt, BtConfig(commission_pct=0.5, slippage_pct=0.5), 300)
    assert dear.equity.iloc[-1] <= cheap.equity.iloc[-1]
    losses = run_backtest(DF, pd.Series(1.0, index=DF.index), BtConfig(stop_atr=1.0, risk_per_trade_pct=0.5, max_position_pct=100, max_leverage=5), 300).trades
    stops = losses[losses["reason"] == "stop"]
    assert len(stops) > 0 and (stops["pnl"] / 10_000 > -0.02).all()     # a stop never loses wildly more than the risk budget


def test_no_trades_before_eval_start():
    res = run_backtest(DF, pd.Series(1.0, index=DF.index), BtConfig(), eval_start=2000)
    assert res.trades["entry_i"].min() >= 2000 and len(res.equity) == len(DF) - 2000


# --------------------------------------------------------------- statistics
def test_deflated_sharpe_penalises_many_trials():
    assert expected_max_sr(0.001, 100) > expected_max_sr(0.001, 5)
    a = deflated_sharpe(0.03, 3000, 0.0, 3.0, expected_max_sr(0.0004, 5))
    b = deflated_sharpe(0.03, 3000, 0.0, 3.0, expected_max_sr(0.0004, 5000))
    assert a > b


def test_pure_noise_never_validated(ctx):
    for name in BUILTINS:
        r = validate_strategy(ctx, name, "RND/USD", "1h", days=800)
        assert r["status"] == "rejected", (name, r)
    assert ctx.db.list_deployments() == []


def test_edge_can_pass_and_holdout_is_single_use(ctx):
    r = validate_strategy(ctx, "ema_cross", "SYN/USD", "1h", days=800)
    assert r["status"] == "validated" and ctx.db.list_deployments()
    again = validate_strategy(ctx, "ema_cross", "SYN/USD", "1h", days=800)
    assert "holdout already consumed" in again["note"]


def test_experiments_logged_and_trial_count_grows(ctx):
    validate_strategy(ctx, "ema_cross", "RND/USD", "1h", days=800)
    n1 = ctx.db.count_trials("RND/USD", "1h")
    validate_strategy(ctx, "macd_trend", "RND/USD", "1h", days=800)
    assert ctx.db.count_trials("RND/USD", "1h") > n1 > 0
    assert len(ctx.db.recent_experiments()) >= 2


# ----------------------------------------------------------------- ingestion
def test_ohlcv_import_csv_and_excel(ctx, tmp_path):
    from tradeai.data.ingest import import_ohlcv_file
    raw = DF.reset_index().rename(columns={"timestamp": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Vol"})
    raw["Date"] = raw["Date"].dt.tz_localize(None)
    raw.to_csv(tmp_path / "h.csv", index=False)
    raw.to_excel(tmp_path / "h.xlsx", index=False)
    for f in ("h.csv", "h.xlsx"):
        out = import_ohlcv_file(ctx.hub, str(tmp_path / f), "MY/PAIR", "1h")
        assert out["rows"] == len(DF)
    assert len(ctx.hub.get("MY/PAIR", "1h", days=1000, source="local")) == len(DF)


def test_bad_ohlcv_rows_dropped():
    bad = DF.head(10).copy()
    bad.iloc[3, bad.columns.get_loc("high")] = bad.iloc[3]["low"] * 0.5
    assert len(normalize_ohlcv(bad)) == 9


def test_trade_history_import(ctx, tmp_path):
    from tradeai.data.ingest import import_trade_history
    pd.DataFrame({"Pair": ["BTC/USDT", "ETH/USDT"], "Side": ["buy", "sell"], "Quantity": [1, 2], "Entry Price": [100, 50],
                  "Exit Price": [110, 55]}).rename(columns={"Entry Price": "entry_price", "Exit Price": "exit_price"}).to_csv(tmp_path / "t.csv", index=False)
    assert import_trade_history(ctx.db, str(tmp_path / "t.csv"))["imported"] == 2
    rows = ctx.db.trades("imported")
    assert rows[0]["pnl"] == pytest.approx(10) and rows[1]["pnl"] == pytest.approx(-10)   # short loses when price rises
