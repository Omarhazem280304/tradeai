"""Learning-from-mistakes layer: journal, failure cases, checks, regression fixtures, versions/rollback, alerts."""
import json
import sqlite3

import numpy as np
import pytest

from conftest import decide_policy
from tradeai.ai.agent import TradingAgent
from tradeai.ai.llm import MockClient
from tradeai.backtest.validate import quick_backtest, validate_strategy
from tradeai.learning import changes, checks, failures
from tradeai.memory.db import MemoryDB
from tradeai.modes import Mode
from tradeai.risk import OrderRequest
from tradeai.strategies import get_strategy


# ------------------------------------------------------------------ helpers
def jrow(c, *, scope="paper_rules", strategy="ema_cross", side=1, trend="trend_down", vol="mv", R=-1.0, day="2024-01-01",
         exit_reason="stop", bars=10, slip=0.05, evidence="validated", symbol="SYN/USD"):
    ctx = {"regime": f"{trend}|{vol}", "regime_trend": trend, "regime_vol": vol, "side": side, "strategy": strategy,
           "adx14": 25.0, "atr_pct": 1.0, "rsi14": 50.0, "hour": 3, "dow": 1}
    return c.db.insert("journal", dict(
        kind="trade", evidence=evidence, scope=scope, status="closed", ts_open=f"{day}T00:00:00+00:00", ts_close=f"{day}T06:00:00+00:00",
        symbol=symbol, timeframe="1h", strategy=strategy, version="v-x", context_json=json.dumps(ctx), side=side, pnl=R * 10.0,
        r_multiple=R, ret_pct=R * 0.5, fees=0.1, slippage_pct=slip, exit_reason=exit_reason, bars_held=bars, planned_risk_usd=10.0,
        review_json=json.dumps({"assumed_slippage_pct": 0.05})))


def get_j(c, jid):
    return c.db.select("journal", {"id": jid})[0]


def deploy(c, name="ema_cross"):
    c.db.set_deployment(name, "SYN/USD", "1h", {}, {"oos_sharpe": 3.0, "oos_avg_trade_pct": 1.0, "oos_win_rate_pct": 40})
    df = c.hub.get("SYN/USD", "1h", days=800)
    st = get_strategy(c.db, name)
    sig = np.maximum(st.signal(df, st.full_params()).to_numpy(), 0)
    return df, [i for i in range(400, len(sig)) if sig[i] == 1 and sig[i - 1] == 0]


def snapshot_of_world(c):
    return (c.settings.config_hash(), c.modes.current().value, json.dumps(c.db.list_deployments(), default=str),
            c.settings.risk.__dict__.copy())


# ============================================================ journal content
def test_every_paper_trade_is_journalled_with_full_record(make_ctx):
    c = make_ctx(llm=MockClient(decide_policy()))
    df, fresh = deploy(c)
    agent = TradingAgent(c)
    for ts in df.index[fresh[0]: fresh[0] + 600]:
        agent.cycle(as_of=ts)
    rows = c.learning.journal.rows(scope="paper_rules")
    assert rows, "no closed journalled trades"
    for j in rows:
        for f in ("symbol", "timeframe", "strategy", "version", "signal", "planned_entry", "planned_stop", "planned_risk_usd",
                  "planned_risk_pct", "assumed_cost_pct", "fill_price", "slippage_pct", "fees", "exit_price", "pnl", "r_multiple",
                  "exit_reason", "bars_held", "ts_open", "ts_close"):
            assert j[f] is not None, f"journal field {f} missing"
        assert j["version"].startswith("v-") and j["timeframe"] == "1h" and j["evidence"] == "validated"
        assert {"regime", "regime_trend", "regime_vol", "side", "adx14"} <= set(json.loads(j["context_json"]))
        assert j["planned_risk_pct"] <= c.settings.risk.max_risk_per_trade_pct + 1e-6
        assert j["slippage_pct"] == pytest.approx(0.05, abs=1e-6)               # realised slippage recorded vs assumed 0.05
    assert c.learning.journal.rows(scope="paper")                               # LLM-filtered book is journalled too


def test_research_runs_journalled_exploratory_until_holdout_passes(ctx):
    quick_backtest(ctx, "ema_cross", "SYN/USD", "1h", days=800)
    r = validate_strategy(ctx, "ema_cross", "SYN/USD", "1h", days=800)
    assert r["status"] == "validated"
    rows = ctx.db.q("SELECT kind,evidence,strategy,version,context_json FROM journal WHERE scope='research'")
    by = {x["kind"]: x["evidence"] for x in rows}
    assert by["research:backtest"] == "exploratory" and by["research:walk_forward"] == "exploratory"
    assert by["research:holdout"] == "validated"                                  # only the untouched-holdout pass counts
    assert all(x["version"].startswith("v-") and "data_start" in json.loads(x["context_json"]) for x in rows)
    assert ctx.db.q("SELECT 1 FROM strategy_versions WHERE strategy='ema_cross' AND status='active'")


def test_failed_validation_stays_exploratory(ctx):
    validate_strategy(ctx, "ema_cross", "RND/USD", "1h", days=800)
    assert not ctx.db.q("SELECT 1 FROM journal WHERE evidence='validated'")
    assert ctx.db.q("SELECT 1 FROM journal WHERE evidence='exploratory' AND scope='research'")


def test_discretionary_trades_are_exploratory_and_reported_separately(ctx):
    r = ctx.tools.call("propose_trade", {"symbol": "SYN/USD", "side": "buy", "stop_loss": 1.0})
    j = ctx.db.q("SELECT * FROM journal WHERE kind='trade'")
    assert r["status"] in ("filled", "rejected")
    if r["status"] == "filled":
        assert j and all(x["evidence"] == "exploratory" for x in j)
    perf = ctx.tools.call("performance", {"mode": "paper"})
    assert set(perf) >= {"validated", "exploratory"} and perf["validated"]["n"] == 0
    summ = ctx.tools.call("journal_summary")
    assert set(summ) >= {"validated", "exploratory", "note"}


def test_old_database_is_migrated_without_data_loss(tmp_path):
    p = str(tmp_path / "old.sqlite")
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE trades(id INTEGER PRIMARY KEY AUTOINCREMENT, mode TEXT, symbol TEXT, side INTEGER, qty REAL, entry REAL,"
                      "exit REAL, ts_open TEXT, ts_close TEXT, pnl REAL, fees REAL, ret_pct REAL, strategy TEXT, regime TEXT, exit_reason TEXT, source TEXT);"
                      "CREATE TABLE approvals(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, status TEXT, order_json TEXT, rationale TEXT, decided_ts TEXT);"
                      "INSERT INTO trades(mode,symbol,pnl) VALUES('paper','X',5.0);")
    con.commit(); con.close()
    db = MemoryDB(p)
    assert db.q("SELECT pnl,evidence FROM trades")[0] == {"pnl": 5.0, "evidence": "exploratory"}   # old rows can never count as validated
    db.q("SELECT reply, fingerprint FROM approvals")


# ================================================================ classification
def test_normal_loss_is_not_a_mistake(ctx):
    j = jrow(ctx, R=-1.0, trend="range", vol="mv", side=1, strategy="rsi_reversion", bars=12)
    assert failures.record_cases(ctx, get_j(ctx, j)) == []
    assert ctx.db.select("failure_cases") == []


@pytest.mark.parametrize("kw,cause", [
    (dict(R=-2.0), "gap_through_stop"),
    (dict(R=-1.0, bars=1, trend="range"), "quick_stop_out"),
    (dict(R=-1.0, vol="hv", trend="range"), "stop_in_high_vol"),
    (dict(R=-1.0, trend="trend_down", side=1), "counter_trend_entry"),
    (dict(R=-1.0, trend="range", strategy="ema_cross"), "trend_strategy_in_range"),
    (dict(R=-1.0, trend="trend_up", strategy="rsi_reversion", side=1), "reversion_in_trend"),
    (dict(R=1.0, slip=0.5, exit_reason="tp"), "slippage_exceeded"),                      # profitable but process anomaly
])
def test_failure_causes_are_classified_as_suspected(ctx, kw, cause):
    jid = jrow(ctx, **kw)
    failures.record_cases(ctx, get_j(ctx, jid))
    cases = ctx.db.select("failure_cases")
    assert cause in {c["cause"] for c in cases}
    assert all(c["confidence"] == "suspected" and c["status"] == "open" for c in cases)
    failures.record_cases(ctx, get_j(ctx, jid))                                       # idempotent
    assert len(ctx.db.select("failure_cases")) == len(cases)


def test_confirming_a_cause_requires_documented_evidence(ctx):
    failures.record_cases(ctx, get_j(ctx, jrow(ctx, R=-2.0)))
    cid = ctx.db.select("failure_cases")[0]["id"]
    assert "error" in ctx.tools.call("confirm_cause", {"case_id": cid, "note": "yes"})
    assert ctx.tools.call("confirm_cause", {"case_id": cid, "note": "gap confirmed in exchange candle data on 2024-01-01"})["confirmed"] == cid
    assert ctx.db.select("failure_cases")[0]["confidence"] == "confirmed"


# ======================================================== checks: spec + lifecycle
@pytest.mark.parametrize("bad", [
    {"all": []}, {"all": [{"field": "close", "op": "==", "value": 1}]}, {"all": [{"field": "adx14", "op": "eval", "value": 1}]},
    {"all": [{"field": "regime", "op": ">", "value": "x"}]}, {"all": [{"field": "adx14", "op": "in", "value": 5}]},
    {"all": [{"field": "adx14", "op": ">", "value": "high"}]}, {"x": []}, {"all": [{"field": "side", "op": "==", "value": 1}] * 7},
])
def test_check_spec_validation(bad):
    with pytest.raises(ValueError):
        checks.validate_check_spec(bad)


def test_check_must_match_its_source_cases_and_unknown_data_never_matches(ctx):
    failures.record_cases(ctx, get_j(ctx, jrow(ctx)))
    cid = ctx.db.select("failure_cases")[0]["id"]
    with pytest.raises(ValueError, match="does not match"):
        checks.propose_check(ctx, [cid], "wrong", {"all": [{"field": "regime_trend", "op": "==", "value": "range"}]})
    assert not checks.matches({"all": [{"field": "z20", "op": ">", "value": 0}]}, {})


def build_cluster(c, n=6):
    for i in range(n):
        failures.record_cases(c, get_j(c, jrow(c, day=f"2024-01-0{1 + i % 3}", R=-1.0, trend="trend_down", side=1)))


def test_one_trade_never_changes_anything(make_ctx):
    c = make_ctx()
    deploy(c)
    before = snapshot_of_world(c)
    failures.record_cases(c, get_j(c, jrow(c, R=-3.0)))                                # one catastrophic loss
    rv = c.learning.review_cycle()
    assert rv["new_checks"] == [] and rv["rollbacks"] == [] and c.db.select("checks") == []
    assert c.db.select("change_proposals") == []
    assert snapshot_of_world(c) == before                                              # limits, mode, deployments, config: untouched
    # even a hand-made check from that single case stays shadow-only
    cid = c.db.select("failure_cases")[0]["id"]
    chk = checks.propose_check(c, [cid], "single", {"all": [{"field": "strategy", "op": "==", "value": "ema_cross"}]}, "block")
    res = checks.evaluate_check(c, chk["check_id"])
    assert res["status"] == "candidate" and not res["eligible"]
    out = checks.screen(c, {"strategy": "ema_cross"}, "ema_cross", "SYN/USD")
    assert out["hits"][0]["shadow"] and out["scale"] == 1.0 and not out["block"]


def test_check_lifecycle_needs_cases_days_and_prospective_confirmation(make_ctx):
    c = make_ctx()
    build_cluster(c, 6)                                                                # 6 cases over 3 days, same cluster
    rv = c.learning.review_cycle()
    assert len(rv["new_checks"]) == 1
    chk = c.db.select("checks")[0]
    assert chk["status"] == "candidate" and chk["action"] == "shrink"
    assert not checks.evaluate_check(c, chk["id"])["eligible"]                          # no prospective evidence yet
    for i in range(5):                                                                  # AFTER creation: matching losses...
        jrow(c, day=f"2024-02-0{1 + i}", R=-1.0, trend="trend_down", side=1)
    for i in range(6):                                                                  # ...and healthy non-matching trades
        jrow(c, day=f"2024-02-1{i}", R=1.5, trend="trend_up", side=1, exit_reason="tp")
    res = checks.evaluate_check(c, chk["id"])
    assert res["eligible"] and res["status"] == "active", res
    scr = checks.screen(c, {"strategy": "ema_cross", "regime_trend": "trend_down", "side": 1}, "ema_cross", "SYN/USD")
    assert scr["scale"] == 0.5 and scr["warnings"] and not scr["block"]                 # shrink only; never enlarges
    assert checks.screen(c, {"strategy": "ema_cross", "regime_trend": "trend_up", "side": 1}, "ema_cross", "SYN/USD")["scale"] == 1.0
    for i in range(20):                                                                 # evidence weakens -> falls back to shadow
        jrow(c, day=f"2024-03-{1 + i:02d}", R=2.0, trend="trend_down", side=1, exit_reason="tp")
    assert checks.evaluate_check(c, chk["id"])["status"] == "candidate"


def test_block_checks_need_a_human(make_ctx):
    c = make_ctx()
    build_cluster(c, 6)
    cases = [x["id"] for x in c.db.select("failure_cases")]
    spec = {"all": [{"field": "strategy", "op": "==", "value": "ema_cross"}, {"field": "regime_trend", "op": "==", "value": "trend_down"}]}
    cid = checks.propose_check(c, cases, "blk", spec, "block")["check_id"]
    for i in range(5):
        jrow(c, day=f"2024-02-0{1 + i}", R=-1.0, trend="trend_down")
    for i in range(6):
        jrow(c, day=f"2024-02-1{i}", R=1.5, trend="trend_up")
    assert checks.evaluate_check(c, cid)["status"] == "eligible_pending_human"
    ctxd = {"strategy": "ema_cross", "regime_trend": "trend_down"}
    assert not checks.screen(c, ctxd, "ema_cross", "SYN/USD")["block"]
    checks.human_approve(c, cid)
    assert checks.screen(c, ctxd, "ema_cross", "SYN/USD")["block"]
    checks.retire(c, cid, "test")
    assert not checks.screen(c, ctxd, "ema_cross", "SYN/USD")["hits"]


# ============================================================ regression fixtures
def test_export_regression_roundtrip(make_ctx, tmp_path):
    c = make_ctx()
    build_cluster(c, 6)
    c.learning.review_cycle()
    path = tmp_path / "f.json"
    assert checks.export_regression(c, path) == 6
    for item in json.loads(path.read_text())["cases"]:
        assert item["expect_flag"] and checks.matches(item["spec"], item["context"]), item["case_id"]


# ================================================== screening inside the trading agent
def _agent_setup(c, **chk):
    df, fresh = deploy(c)
    c.db.insert("checks", dict(ts="t", name="t", status="active", action=chk.get("action", "shrink"), scale=chk.get("scale", 0.4),
                               strategy="ema_cross", spec_json=json.dumps({"all": [{"field": "strategy", "op": "==", "value": "ema_cross"}]}),
                               source_cases_json="[]", evidence_json="{}", human_approved=chk.get("human", 0)))
    return df, fresh


def test_active_shrink_check_reduces_filtered_book_but_not_baseline(make_ctx):
    llm = MockClient(decide_policy("enter", 1.0))
    c = make_ctx(llm=llm)
    df, fresh = _agent_setup(c)
    TradingAgent(c).cycle(as_of=df.index[fresh[0]])
    q_f, q_r = c.paper.account()["positions"][0]["qty"], c.paper_rules.account()["positions"][0]["qty"]
    assert q_f == pytest.approx(0.4 * q_r, rel=1e-6)                                    # screened book shrunk, baseline untouched
    j = c.learning.journal.rows(status="open", scope="paper_rules")[0]
    assert json.loads(j["review_json"])["screen"][0]["name"] == "t"                      # hit recorded in the journal


def test_human_approved_block_skips_without_spending_tokens(make_ctx):
    llm = MockClient(decide_policy())
    c = make_ctx(llm=llm)
    df, fresh = _agent_setup(c, action="block", human=1)
    TradingAgent(c).cycle(as_of=df.index[fresh[0]])
    assert llm.calls == 0 and c.paper.account()["positions"] == []
    assert len(c.paper_rules.account()["positions"]) == 1                                # baseline still records the signal


def test_llm_context_carries_known_failure_patterns(make_ctx):
    seen = []
    def pol(system, messages, tools, force_tool):
        seen.append(json.loads(messages[0]["content"]))
        return decide_policy()(system, messages, tools, force_tool)
    c = make_ctx(llm=MockClient(pol))
    df, fresh = _agent_setup(c)
    TradingAgent(c).cycle(as_of=df.index[fresh[0]])
    assert seen and seen[0]["known_failure_patterns"]


# ========================================================= versions / changes / rollback
def two_strategies(c):
    assert validate_strategy(c, "ema_cross", "SYN/USD", "1h", days=800)["status"] == "validated"
    return "ema_cross"


def test_change_proposal_documentation_and_evidence_rules(ctx):
    two_strategies(ctx)
    with pytest.raises(ValueError, match="hypothesis"):
        changes.propose_change(ctx, "ema_cross", "SYN/USD", "1h", "donchian_breakout", "better")
    with pytest.raises(ValueError, match="NEW name"):
        changes.propose_change(ctx, "ema_cross", "SYN/USD", "1h", "ema_cross", "a long enough documented hypothesis here")
    failures.record_cases(ctx, get_j(ctx, jrow(ctx, R=-2.0, strategy="ema_cross")))
    cid = [x["id"] for x in ctx.db.select("failure_cases")]
    r = changes.propose_change(ctx, "ema_cross", "SYN/USD", "1h", "donchian_breakout", "one bad trade suggests a breakout variant", cid)
    assert r["status"] == "rejected" and "One trade never justifies" in r["reason"]
    with pytest.raises(ValueError, match="no active validated version"):
        changes.propose_change(ctx, "macd_trend", "SYN/USD", "1h", "bb_reversion", "a long enough documented hypothesis here")


def test_change_rejected_when_not_better_than_current_version(ctx):
    two_strategies(ctx)
    p = changes.propose_change(ctx, "ema_cross", "SYN/USD", "1h", "donchian_breakout", "breakout variant may cut whipsaws in ranges")
    res = changes.evaluate_change(ctx, p["proposal_id"])
    assert res["status"] == "rejected"                                                    # validated or not, it must BEAT the base
    assert changes.active_version(ctx, "ema_cross", "SYN/USD", "1h")["status"] == "active"
    assert [d["strategy"] for d in ctx.db.list_deployments()] == ["ema_cross"]


def test_accepted_change_activates_keeps_rollback_target_and_rolls_back(ctx, monkeypatch):
    two_strategies(ctx)
    p = changes.propose_change(ctx, "ema_cross", "SYN/USD", "1h", "donchian_breakout", "breakout variant may cut whipsaws in ranges")
    good = {"base": {"oos_sharpe": 2.0, "max_dd_pct": -3.0, "trades": 40},
            "candidate": {"oos_sharpe": 3.0, "max_dd_pct": -3.0, "trades": 40, "dsr": 1.0}, "fold_win_frac": 0.8}
    monkeypatch.setattr(changes, "validate_strategy", lambda *a, **k: {"status": "validated", "deploy_params": {"n": 20}, "deploy_metrics": {"oos_sharpe": 3.0}})
    monkeypatch.setattr(changes, "compare_versions", lambda *a, **k: good)
    assert changes.evaluate_change(ctx, p["proposal_id"])["status"] == "accepted"          # paper mode: automatic
    deps = {d["strategy"]: d["status"] for d in ctx.db.select("deployments")}
    assert deps == {"ema_cross": "superseded", "donchian_breakout": "active"}
    vs = {v["strategy"]: v["status"] for v in ctx.db.select("strategy_versions")}
    assert vs == {"ema_cross": "retired", "donchian_breakout": "active"}                    # old version kept
    res = changes.rollback(ctx, "donchian_breakout", "SYN/USD", "1h", "degraded in paper")
    assert res["status"] == "rolled_back" and res["restored"] == "ema_cross"
    assert {d["strategy"]: d["status"] for d in ctx.db.select("deployments")} == {"ema_cross": "active", "donchian_breakout": "rolled_back"}
    assert changes.rollback(ctx, "ema_cross", "SYN/USD", "1h", "x")["status"] == "error"    # nothing older to restore


@pytest.mark.parametrize("cmp_,frag", [
    ({"base": {"oos_sharpe": 2.0, "max_dd_pct": -3.0}, "candidate": {"oos_sharpe": 2.05, "max_dd_pct": -3.0}, "fold_win_frac": 0.9}, "does not beat"),
    ({"base": {"oos_sharpe": 2.0, "max_dd_pct": -3.0}, "candidate": {"oos_sharpe": 4.0, "max_dd_pct": -9.0}, "fold_win_frac": 0.9}, "drawdown"),
    ({"base": {"oos_sharpe": 2.0, "max_dd_pct": -3.0}, "candidate": {"oos_sharpe": 4.0, "max_dd_pct": -3.0}, "fold_win_frac": 0.4}, "folds"),
])
def test_each_comparison_criterion_can_reject(ctx, monkeypatch, cmp_, frag):
    two_strategies(ctx)
    p = changes.propose_change(ctx, "ema_cross", "SYN/USD", "1h", "donchian_breakout", "breakout variant may cut whipsaws in ranges")
    monkeypatch.setattr(changes, "validate_strategy", lambda *a, **k: {"status": "validated", "deploy_params": {}, "deploy_metrics": {}})
    monkeypatch.setattr(changes, "compare_versions", lambda *a, **k: cmp_)
    res = changes.evaluate_change(ctx, p["proposal_id"])
    assert res["status"] == "rejected" and frag in " ".join(res["reasons"])
    assert [d["strategy"] for d in ctx.db.list_deployments()] == ["ema_cross"]


def test_live_modes_require_a_human_to_activate_a_change(make_ctx, monkeypatch, secret_env):
    c = make_ctx(live_enabled=True)
    two_strategies(c)
    c.db.kv_set("mode", "semi_live")
    p = changes.propose_change(c, "ema_cross", "SYN/USD", "1h", "donchian_breakout", "breakout variant may cut whipsaws in ranges")
    good = {"base": {"oos_sharpe": 2.0, "max_dd_pct": -3.0}, "candidate": {"oos_sharpe": 3.0, "max_dd_pct": -3.0}, "fold_win_frac": 0.8}
    monkeypatch.setattr(changes, "validate_strategy", lambda *a, **k: {"status": "validated", "deploy_params": {}, "deploy_metrics": {}})
    monkeypatch.setattr(changes, "compare_versions", lambda *a, **k: good)
    assert changes.evaluate_change(c, p["proposal_id"])["status"] == "accepted_pending_human"
    assert [d["strategy"] for d in c.db.list_deployments()] == ["ema_cross"]               # nothing changed yet
    assert changes.approve_change(c, p["proposal_id"])["status"] == "accepted"
    assert [d["strategy"] for d in c.db.list_deployments()] == ["donchian_breakout"]


def test_auto_rollback_after_enough_bad_validated_paper_trades(ctx, monkeypatch):
    two_strategies(ctx)
    p = changes.propose_change(ctx, "ema_cross", "SYN/USD", "1h", "donchian_breakout", "breakout variant may cut whipsaws in ranges")
    good = {"base": {"oos_sharpe": 2.0, "max_dd_pct": -3.0}, "candidate": {"oos_sharpe": 3.0, "max_dd_pct": -3.0}, "fold_win_frac": 0.8}
    monkeypatch.setattr(changes, "validate_strategy", lambda *a, **k: {"status": "validated", "deploy_params": {}, "deploy_metrics": {}})
    monkeypatch.setattr(changes, "compare_versions", lambda *a, **k: good)
    changes.evaluate_change(ctx, p["proposal_id"])
    add = lambda n, pnl: [ctx.db.add_trade("paper", "SYN/USD", 1, 1, 100, 100 + pnl, "2024-01-01T00:00:00+00:00", "2024-01-02T00:00:00+00:00",
                                           pnl, 0.0, "donchian_breakout", "x", "stop", "t", ret_pct=pnl, evidence="validated") for _ in range(n)]
    add(19, -1.0)
    assert changes.check_auto_rollback(ctx) == []                                          # 19 < 20: not enough evidence
    add(1, -1.0)
    out = changes.check_auto_rollback(ctx)
    assert out and out[0]["status"] == "rolled_back"
    assert {d["strategy"]: d["status"] for d in ctx.db.select("deployments")}["ema_cross"] == "active"


def test_superseded_version_still_gets_exit_management(make_ctx):
    c = make_ctx(llm=MockClient(decide_policy()))
    df, fresh = deploy(c)
    agent = TradingAgent(c)
    agent.cycle(as_of=df.index[fresh[0]])
    assert c.paper_rules.account()["positions"]
    c.db.set_deployment_status("ema_cross", "SYN/USD", "1h", "superseded")                  # replaced while a position is open
    closed = False
    for ts in df.index[fresh[0] + 1: fresh[0] + 400]:
        rep = agent.cycle(as_of=ts)
        closed |= any("exit on signal" in str(x.get("action", "")) or "closed by" in str(x.get("action", "")) for x in rep)
        if closed:
            break
    assert closed and not c.paper_rules.account()["positions"]


# ================================================================= risk extras
def test_min_order_and_cash_buffer(make_ctx):
    c = make_ctx(risk={"max_position_pct": 100.0, "max_risk_per_trade_pct": 50.0, "max_leverage": 1.0})
    big = c.risk.check(OrderRequest("X", "buy", 1e9, 100.0, 99.0), {"equity": 10_000.0, "cash": 10_000.0, "positions": []}, "t1")
    assert big.allowed and big.qty * 100.0 <= 9_000.0 + 1e-6 and any("cash buffer" in r for r in big.reasons)
    tiny = c.risk.check(OrderRequest("X", "buy", 1e9, 100.0, 99.0), {"equity": 5.0, "cash": 5.0, "positions": []}, "t2")
    assert not tiny.allowed and "minimum" in tiny.reasons[-1]


# ==================================================================== alerts
def test_price_alerts_ring_once_rearm_and_never_trade(ctx):
    ctx.alerts.add("above", "BTC/USDT", 100.0, "target")
    before = ctx.paper.account()
    assert ctx.alerts.check_prices({"BTC/USDT": 99.0}) == []
    assert len(ctx.alerts.check_prices({"BTC/USDT": 101.0})) == 1
    assert ctx.alerts.check_prices({"BTC/USDT": 102.0}) == []                              # rings once
    ctx.alerts.check_prices({"BTC/USDT": 90.0})                                            # condition cleared -> re-armed
    assert len(ctx.alerts.check_prices({"BTC/USDT": 105.0})) == 1
    assert ctx.paper.account() == before and ctx.db.select("trades") == []                 # information only
    with pytest.raises(ValueError):
        ctx.alerts.add("sell_everything", "X", 1.0)
    assert ctx.db.q("SELECT 1 FROM notes WHERE tags='alert'")


def test_system_alerts_kill_switch_and_budget_once_per_day(ctx):
    ctx.risk.trigger_kill("live", "test")
    ctx.db.add_tokens("m", int(0.9 * ctx.settings.llm.daily_token_budget), 0)
    first = ctx.alerts.check_system()
    texts = " ".join(a["text"] for a in first)
    assert "kill switch" in texts and "tokens" in texts
    assert ctx.alerts.check_system() == []                                                 # no spam
