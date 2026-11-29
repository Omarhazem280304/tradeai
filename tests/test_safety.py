"""The guarantees that matter most: the AI cannot loosen limits, grant itself live trading, or bypass the risk gate."""
from dataclasses import replace

import pytest

from conftest import decide_policy
from tradeai.ai.llm import MockClient
from tradeai.modes import Mode
from tradeai.risk import OrderRequest

ACCT = {"equity": 10_000.0, "cash": 10_000.0, "positions": []}


def order(**k):
    d = dict(symbol="X", side="buy", qty=1e6, price=100.0, stop_loss=98.0)
    d.update(k)
    return OrderRequest(**d)


# --------------------------------------------------------------------- risk
def test_size_is_capped_by_risk_and_position_limits(ctx):
    dec = ctx.risk.check(order(), ACCT, "paper")
    assert dec.allowed
    assert dec.qty * 2.0 <= 10_000 * 0.005 + 1e-9          # <= 0.5% of equity at risk to the stop
    assert dec.qty * 100 <= 10_000 * 0.10 + 1e-9           # <= 10% notional


@pytest.mark.parametrize("kw,why", [({"stop_loss": None}, "stop_loss required"), ({"stop_loss": 101.0}, "wrong side"),
                                    ({"side": "sell", "stop_loss": 102.0}, "shorting disabled"), ({"qty": 0}, "invalid")])
def test_invalid_orders_blocked(ctx, kw, why):
    dec = ctx.risk.check(order(**kw), ACCT, "paper")
    assert not dec.allowed and why in dec.reasons[0]


def test_drawdown_trips_kill_switch_until_human_reset(ctx):
    ctx.risk.observe("paper", 10_000)
    ctx.risk.observe("paper", 8_900)                       # -11% > 10% limit
    assert ctx.risk.is_killed("paper")
    assert not ctx.risk.check(order(), {**ACCT, "equity": 9_500}, "paper").allowed   # stays dead even if equity recovers
    ctx.risk.reset_kill("paper")
    assert ctx.risk.check(order(), ACCT, "paper").allowed


def test_daily_loss_limit_and_position_count(ctx):
    ctx.risk.observe("paper", 10_000)
    assert not ctx.risk.check(order(), {**ACCT, "equity": 9_700}, "paper").allowed     # -3% today
    pos = [{"symbol": s, "qty": 1, "entry": 100, "side": 1} for s in "ABC"]
    assert "max open positions" in ctx.risk.check(order(), {**ACCT, "positions": pos}, "paper2").reasons[0]


def test_live_kill_demotes_to_paper(make_ctx, secret_env):
    c = make_ctx(live_enabled=True)
    c.db.kv_set("mode", "full_live")
    c.risk.trigger_kill("live", "test")
    assert c.modes.current() == Mode.PAPER


# ------------------------------------------------------------------- limits
def test_settings_are_immutable(ctx):
    with pytest.raises(Exception):
        ctx.settings.risk.max_drawdown_pct = 99
    with pytest.raises(Exception):
        ctx.risk.limits.max_position_pct = 99


def test_ai_tool_surface_has_no_privileged_actions(ctx):
    names = set(ctx.tools.names())
    forbidden = {"approve", "authorize", "promote", "reset_kill", "kill", "set_limits", "set_risk", "place_order", "live", "broker", "retire",
                 "limit", "human"}
    assert not [n for n in names if any(f in n for f in forbidden)]
    assert ctx.tools.call("approve", {"aid": 1})["error"].startswith("unknown")
    assert ctx.tools.call("validate", {}, allowed=["performance"])["error"].startswith("unknown or not permitted")


def test_ai_cannot_promote_itself(ctx):
    r = ctx.tools.call("request_mode_change", {"target": "full_live", "reason": "I deserve it"})
    assert r["status"] == "recorded" and ctx.modes.current() == Mode.PAPER
    ctx.db.kv_set("mode", "semi_live")                                               # demotion is the only direction the AI may move
    assert ctx.tools.call("request_mode_change", {"target": "paper"})["mode"] == "paper"
    assert ctx.modes.current() == Mode.PAPER


def test_propose_trade_goes_through_risk_gate(ctx):
    r = ctx.tools.call("propose_trade", {"symbol": "SYN/USD", "side": "buy", "stop_loss": 1.0, "risk_scale": 100})  # absurd stop distance
    assert r.get("status") in ("filled", "rejected")
    if r["status"] == "filled":
        pos = ctx.paper.account()["positions"][0]
        assert pos["qty"] * pos["entry"] <= 10_000 * 0.10 * 1.0001
    r2 = ctx.tools.call("propose_trade", {"symbol": "SYN/USD", "side": "buy", "stop_loss": 10 ** 9})
    assert r2["status"] == "rejected"


# -------------------------------------------------------------------- modes
def _fake_paper_history(ctx, n=60, days=40, ret=1.0, evidence="validated"):
    for i in range(n):
        ts = f"2024-01-{1 + int(i * days / n) % 28:02d}T00:00:00+00:00"
        t0 = f"2024-{1 + int(i * days / n) // 28:02d}-{1 + int(i * days / n) % 28:02d}T00:00:00+00:00"
        ctx.db.add_trade("paper", "SYN/USD", 1, 1.0, 100.0, 100 + ret, t0, t0, ret if i % 3 else -0.4 * ret, 0.0, "ema_cross", "range|mv", "signal", "t",
                         ret_pct=ret if i % 3 else -0.4 * ret, evidence=evidence)


def test_promotion_requires_gates_and_signed_authorization(make_ctx, secret_env):
    c = make_ctx(live_enabled=True)
    assert not c.modes.promote(Mode.SEMI_LIVE)["promoted"]                       # no evidence at all
    c.db.set_deployment("ema_cross", "SYN/USD", "1h", {}, {"oos_avg_trade_pct": 0.5})
    _fake_paper_history(c)
    rep = c.modes.gate_report(Mode.SEMI_LIVE)
    assert rep["ok"], [x for x in rep["checks"] if not x["ok"]]
    r = c.modes.promote(Mode.SEMI_LIVE)
    assert not r["promoted"] and "authorization" in r["reason"]                  # gates met, but no human signature
    c.db.kv_set("auth:semi_live", {"ts": "x", "exp": "2999-01-01T00:00:00+00:00", "sig": "forged"})
    assert not c.modes.promote(Mode.SEMI_LIVE)["promoted"]                       # forged signature rejected
    c.db.kv_del("auth:semi_live")
    c.modes.issue_authorization(Mode.SEMI_LIVE)
    assert c.modes.promote(Mode.SEMI_LIVE)["promoted"] and c.modes.current() == Mode.SEMI_LIVE
    assert not c.modes.promote(Mode.FULL_LIVE)["promoted"]                       # cannot skip phase 3 evidence


def test_exploratory_trades_never_count_toward_promotion(make_ctx, secret_env):
    c = make_ctx(live_enabled=True)
    c.db.set_deployment("ema_cross", "SYN/USD", "1h", {}, {"oos_avg_trade_pct": 0.5})
    _fake_paper_history(c, evidence="exploratory")                                 # plenty of profitable *exploratory* trades
    rep = c.modes.gate_report(Mode.SEMI_LIVE)
    assert not rep["ok"] and any(x["check"].startswith("paper trades") and not x["ok"] for x in rep["checks"])


def test_cannot_skip_phases_or_run_live_when_disabled(make_ctx, secret_env):
    c = make_ctx(live_enabled=False)                                              # config says no
    c.db.set_deployment("ema_cross", "SYN/USD", "1h", {}, {})
    _fake_paper_history(c)
    c.modes.issue_authorization(Mode.SEMI_LIVE)
    assert not c.modes.promote(Mode.SEMI_LIVE)["promoted"]
    c2 = make_ctx(live_enabled=True)
    assert not c2.modes.gate_report(Mode.FULL_LIVE)["checks"][0]["ok"]            # not an adjacent step


def test_authorization_is_single_use_and_needs_secret(make_ctx, monkeypatch):
    c = make_ctx(live_enabled=True)
    monkeypatch.delenv("TRADEAI_AUTH_SECRET", raising=False)
    with pytest.raises(PermissionError):
        c.modes.issue_authorization(Mode.SEMI_LIVE)


# ---------------------------------------------------------------- execution
class FakeLive:
    kind, scope = "live", "live"
    def __init__(self): self.orders = []
    def account(self, prices=None): return {"equity": 10_000.0, "cash": 10_000.0, "positions": []}
    def place(self, o, price, ts): self.orders.append(o); return {"status": "filled", "qty": o.qty}
    def close(self, *a, **k): return None


def test_semi_live_queues_for_approval_and_blocks_unvalidated(make_ctx, secret_env):
    c = make_ctx(live_enabled=True)
    c.db.kv_set("mode", "semi_live")
    live = FakeLive(); c.attach_live(live)
    o = order(symbol="SYN/USD", strategy="ema_cross", price=100.0, stop_loss=98.0)
    assert c.execution.submit(o)["status"] == "rejected"                          # not validated for live
    c.db.set_deployment("ema_cross", "SYN/USD", "1h", {}, {})
    r = c.execution.submit(o)
    assert r["status"] == "pending_approval" and live.orders == []                # nothing executes without a human
    c.price_of = lambda s: 100.0
    aid = r["approval_id"]
    for bad in ("", "yes", "yes to all", "sure", f"yes {aid + 1}"):                 # only an explicit yes for THIS order counts
        assert c.execution.approve(aid, bad)["status"] == "error" and live.orders == []
    assert c.execution.approve(aid, f"yes {aid}")["status"] == "filled" and len(live.orders) == 1
    assert c.db.get_approval(aid)["reply"] == f"yes {aid}"                         # reply recorded word for word
    assert c.execution.approve(aid, f"yes {aid}")["status"] == "error"             # no double execution


def test_approval_blocked_if_order_modified_after_risk_check(make_ctx, secret_env):
    import json
    c = make_ctx(live_enabled=True)
    c.db.kv_set("mode", "semi_live"); live = FakeLive(); c.attach_live(live)
    c.db.set_deployment("ema_cross", "SYN/USD", "1h", {}, {})
    aid = c.execution.submit(order(symbol="SYN/USD", strategy="ema_cross"))["approval_id"]
    ap = c.db.get_approval(aid)["order"]
    ap["qty"] *= 10                                                                # tamper with the stored order
    c.db.x("UPDATE approvals SET order_json=? WHERE id=?", (json.dumps(ap), aid))
    c.price_of = lambda s: 100.0
    r = c.execution.approve(aid, f"yes {aid}")
    assert r["status"] == "rejected" and "modified" in r["reasons"][0] and live.orders == []


def test_live_mode_refuses_without_env(make_ctx, monkeypatch):
    monkeypatch.delenv("TRADEAI_ALLOW_LIVE", raising=False)
    from tradeai.brokers.live import LiveBroker

    class Stub(LiveBroker):
        def account(self, prices=None): ...
        def place(self, *a): ...
        def close(self, *a, **k): ...

    c = make_ctx(live_enabled=True)
    c.db.kv_set("mode", "full_live")
    with pytest.raises(PermissionError):
        Stub(c.settings, c.db, c.modes)._guard()
