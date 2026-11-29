import json
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import decide_policy
from tradeai.ai.agent import ResearchAgent, TradingAgent
from tradeai.ai.llm import AnthropicClient, LLMResponse, MockClient, OpenAIClient, ToolCall
from tradeai.strategies import get_strategy


def _deploy(c, name="ema_cross"):
    c.db.set_deployment(name, "SYN/USD", "1h", {}, {"oos_sharpe": 3.0, "oos_avg_trade_pct": 1.0, "oos_win_rate_pct": 40})
    df = c.hub.get("SYN/USD", "1h", days=800)
    sig = get_strategy(c.db, name).signal(df, get_strategy(c.db, name).full_params()).to_numpy()
    sig = np.maximum(sig, 0)
    fresh = [i for i in range(400, len(sig)) if sig[i] == 1 and sig[i - 1] == 0]
    return df, fresh


def test_no_llm_tokens_spent_when_nothing_to_decide(make_ctx):
    llm = MockClient(decide_policy())
    c = make_ctx(llm=llm)
    df, fresh = _deploy(c)
    quiet = [i for i in range(400, 600) if i not in fresh and i - 1 not in fresh][:60]
    for i in quiet:
        TradingAgent(c).cycle(as_of=df.index[i])
    assert llm.calls == 0 and c.db.tokens_today() == 0


def test_signal_triggers_exactly_one_cheap_call_and_is_idempotent(make_ctx):
    llm = MockClient(decide_policy("enter", 1.0))
    c = make_ctx(llm=llm)
    df, fresh = _deploy(c)
    i = fresh[0]
    TradingAgent(c).cycle(as_of=df.index[i])
    TradingAgent(c).cycle(as_of=df.index[i])                # same bar again (scheduler overlap)
    assert llm.calls == 1
    assert len(c.paper.account()["positions"]) == 1 and len(c.paper_rules.account()["positions"]) == 1
    assert c.db.tokens_today() == 140


def test_llm_veto_skips_paper_trade_but_baseline_still_records(make_ctx):
    c = make_ctx(llm=MockClient(decide_policy("skip")))
    df, fresh = _deploy(c)
    TradingAgent(c).cycle(as_of=df.index[fresh[0]])
    assert c.paper.account()["positions"] == [] and len(c.paper_rules.account()["positions"]) == 1


def test_llm_can_shrink_but_never_enlarge(make_ctx):
    q = {}
    for scale in (0.3, 50.0):
        c = make_ctx(llm=MockClient(decide_policy("enter", scale)))
        df, fresh = _deploy(c)
        TradingAgent(c).cycle(as_of=df.index[fresh[0]])
        q[scale] = (c.paper.account()["positions"][0]["qty"], c.paper_rules.account()["positions"][0]["qty"])
        import shutil; shutil.rmtree(c.settings.data_dir + "/memory.sqlite", ignore_errors=True)
        c.db.conn.close()
        import os; os.remove(c.settings.db_path)
    assert q[0.3][0] == pytest.approx(0.3 * q[0.3][1], rel=1e-6)
    assert q[50.0][0] == pytest.approx(q[50.0][1], rel=1e-6)               # clamped to 1.0


def test_llm_failure_is_fail_safe(make_ctx):
    def boom(*a): raise RuntimeError("network down")
    c = make_ctx(llm=MockClient(boom))
    df, fresh = _deploy(c)
    TradingAgent(c).cycle(as_of=df.index[fresh[0]])
    assert c.paper.account()["positions"] == []                               # no LLM -> no new risk
    assert c.db.q("SELECT rationale FROM decisions")[0]["rationale"].startswith("llm_error")


def test_token_budget_exhausted_falls_back_to_half_size_rules(make_ctx):
    llm = MockClient(decide_policy())
    c = make_ctx(llm=llm)
    c.db.add_tokens("m", 10 ** 9, 0)
    df, fresh = _deploy(c)
    TradingAgent(c).cycle(as_of=df.index[fresh[0]])
    assert llm.calls == 0
    assert c.paper.account()["positions"][0]["qty"] == pytest.approx(0.5 * c.paper_rules.account()["positions"][0]["qty"], rel=1e-6)


def test_stops_exits_and_lessons_flow(make_ctx):
    c = make_ctx(llm=MockClient(decide_policy()))
    df, fresh = _deploy(c)
    agent = TradingAgent(c)
    for ts in df.index[fresh[0]: fresh[0] + 600]:
        agent.cycle(as_of=ts)
    trades = c.db.trades("paper")
    assert trades and all(t["exit_reason"] in ("stop", "tp", "signal") for t in trades)
    assert all(t["strategy"] == "ema_cross" and t["fees"] > 0 for t in trades)
    assert c.db.q("SELECT 1 FROM lessons WHERE validated=0")                    # post-trade lessons recorded, unvalidated
    assert c.db.q("SELECT 1 FROM equity")


def test_research_agent_tool_loop_and_least_privilege(make_ctx):
    seen = []
    def policy(system, messages, tools, force_tool):
        seen.append({t.name for t in tools})
        n = sum(m["role"] == "tool" for m in messages)
        if n == 0:
            return LLMResponse("", [ToolCall("a", "experiments", {}), ToolCall("b", "propose_trade", {"symbol": "SYN/USD", "side": "buy", "stop_loss": 1})], 50, 10)
        return LLMResponse("done: tested 0 / passed 0 / next none", [], 60, 8)
    c = make_ctx(llm=MockClient(policy))
    out = ResearchAgent(c).run("find an edge")
    assert out["steps"] == 2 and out["answer"].startswith("done")
    assert "propose_trade" not in seen[0] and "validate" in seen[0]
    assert c.paper.account()["positions"] == []                                 # research role cannot trade even if it tries


def test_research_loop_respects_daily_budget(make_ctx):
    c = make_ctx(llm=MockClient(lambda *a: LLMResponse("", [ToolCall("a", "experiments", {})], 10, 10)))
    c.db.add_tokens("m", 10 ** 9, 0)
    assert "budget" in ResearchAgent(c).run("x")["answer"]


# ----------------------------------------------------------- provider adapters
def test_anthropic_adapter_message_format():
    cap = {}
    class Msgs:
        def create(self, **kw):
            cap.update(kw)
            blocks = [SimpleNamespace(type="tool_use", id="t9", name="decide", input={"action": "skip", "reason": "r"})]
            return SimpleNamespace(content=blocks, usage=SimpleNamespace(input_tokens=100, output_tokens=7, cache_read_input_tokens=0, cache_creation_input_tokens=0))
    cl = AnthropicClient.__new__(AnthropicClient); cl.c = SimpleNamespace(messages=Msgs())
    from tradeai.ai.agent import DECIDE
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [ToolCall("t1", "a", {"x": 1}), ToolCall("t2", "b", {})]},
            {"role": "tool", "tool_call_id": "t1", "name": "a", "content": "{}"}, {"role": "tool", "tool_call_id": "t2", "name": "b", "content": "{}"}]
    r = cl.chat("m", "sys", msgs, [DECIDE], 50, force_tool="decide")
    assert r.tool_calls[0].name == "decide" and (r.tokens_in, r.tokens_out) == (100, 7)
    assert cap["tool_choice"] == {"type": "tool", "name": "decide"} and cap["system"][0]["cache_control"]
    assert len(cap["messages"]) == 3 and len(cap["messages"][2]["content"]) == 2   # both tool_results merged in ONE user turn


def test_openai_adapter_message_format():
    cap = {}
    class Comp:
        def create(self, **kw):
            cap.update(kw)
            tc = SimpleNamespace(id="c1", function=SimpleNamespace(name="decide", arguments=json.dumps({"action": "enter", "reason": "x"})))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tc]))],
                                   usage=SimpleNamespace(prompt_tokens=80, completion_tokens=5))
    cl = OpenAIClient.__new__(OpenAIClient); cl.c = SimpleNamespace(chat=SimpleNamespace(completions=Comp())); cl.mtk = "max_tokens"
    from tradeai.ai.agent import DECIDE
    r = cl.chat("m", "sys", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [ToolCall("c0", "a", {"k": 1})]},
                             {"role": "tool", "tool_call_id": "c0", "name": "a", "content": "{}"}], [DECIDE], 50, force_tool="decide")
    assert r.tool_calls[0].args["action"] == "enter" and r.tokens_in == 80
    assert cap["messages"][0]["role"] == "system" and cap["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"k": 1}'
    assert cap["tool_choice"]["function"]["name"] == "decide" and cap["max_tokens"] == 50


# ----------------------------------------------------------------------- API
def test_api_auth_and_admin_separation(make_ctx, monkeypatch):
    from fastapi.testclient import TestClient
    from tradeai.api import create_app
    monkeypatch.setenv("TRADEAI_API_KEY", "a" * 20)
    monkeypatch.setenv("TRADEAI_ADMIN_KEY", "b" * 20)
    cl = TestClient(create_app(make_ctx()))
    H = lambda k: {"Authorization": f"Bearer {k}"}
    assert cl.get("/health").status_code == 200
    assert cl.get("/tools").status_code in (401, 422)
    assert cl.get("/tools", headers=H("wrong" * 5)).status_code == 401
    assert len(cl.get("/tools", headers=H("a" * 20)).json()) > 10
    assert len(cl.get("/tools?format=openai", headers=H("a" * 20)).json()[0]["function"]["parameters"]) > 0
    assert cl.get("/status", headers=H("a" * 20)).json()["mode"] == "paper"
    assert cl.post("/kill", headers=H("a" * 20), json={}).status_code == 403         # API key cannot hit admin routes
    assert cl.post("/approvals/1/approve", headers=H("a" * 20)).status_code == 403
    assert cl.post("/kill", headers=H("b" * 20), json={}).json() == {"killed": True}
    assert cl.post("/tools/approve", headers=H("a" * 20), json={}).json()["error"].startswith("unknown")


def test_api_refuses_to_start_without_keys(make_ctx, monkeypatch):
    from tradeai.api import create_app
    monkeypatch.delenv("TRADEAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        create_app(make_ctx())
