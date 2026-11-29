import dataclasses
import pytest
from tradeai.app import build_context
from tradeai.config import ComputerConfig
from tradeai.computer import ComputerUse


class FakeBackend:
    def __init__(self, title): self.title, self.acts = title, []
    def active_title(self): return self.title
    def capture(self, px, region, outdir): return "hello", outdir / "x.jpg"
    def act(self, *a): self.acts.append(a)


def mk(tmp_path, title, **cc):
    cfg = ComputerConfig(enabled=True, **cc)
    ctx = build_context(None, data_dir=str(tmp_path), computer_use=cfg.__dict__ | {"blocked_titles": list(cfg.blocked_titles), "allowed_apps": list(cfg.allowed_apps)})
    return ctx, ComputerUse(ctx, FakeBackend(title))


def test_disabled_by_default(tmp_path):
    ctx = build_context(None, data_dir=str(tmp_path))
    assert not ctx.settings.computer_use.enabled and "screen_read" not in ctx.tools.names()


def test_enabled_registers_tools_not_for_trading(tmp_path):
    ctx, _ = mk(tmp_path, "Notepad")
    assert "screen_read" in ctx.tools.names() and "screen_act" in ctx.tools.RESEARCH
    assert not any(n in ctx.tools.names() for n in ("place_order", "approve", "set_limits"))


def test_read_is_text_only_and_audited(tmp_path):
    ctx, cu = mk(tmp_path, "Chart")
    r = cu.screen_read()
    assert r["text"] == "hello" and r["ocr"]
    assert any("computer_use" in (n["tags"] or "") for n in ctx.db.select("notes"))


def test_input_refused_unless_explicitly_allowed(tmp_path):
    _, cu = mk(tmp_path, "Notepad")
    assert "disabled" in cu.screen_act("click", 1, 1)["refused"]


@pytest.mark.parametrize("title", ["Expert Option - Trade", "Binance", "MetaMask wallet", "Sign in", None, "", "Other app"])
def test_input_refused_in_blocked_unknown_or_unlisted_windows(tmp_path, title):
    _, cu = mk(tmp_path, title, allow_input=True, allowed_apps=("notepad", "binance", "other app"[:0] or "zzz"))
    res = cu.screen_act("click", 1, 1)
    assert res["ok"] is False and cu.b.acts == []


def test_input_allowed_in_listed_app_with_cap_and_key_whitelist(tmp_path):
    _, cu = mk(tmp_path, "Notepad", allow_input=True, allowed_apps=("notepad",), max_actions_per_hour=2)
    assert cu.screen_act("type", text="hi")["ok"]
    assert "not allowed" in cu.screen_act("key", key="ctrl")["refused"]
    assert cu.screen_act("click", 5, 5)["ok"]
    assert "cap" in cu.screen_act("click", 5, 5)["refused"]


def test_kill_switch_stops_input(tmp_path):
    ctx, cu = mk(tmp_path, "Notepad", allow_input=True, allowed_apps=("notepad",))
    ctx.risk.trigger_kill("paper", "t")
    assert "kill" in cu.screen_act("click", 1, 1)["refused"]


def test_app_requires_token_and_kill_button(tmp_path):
    from fastapi.testclient import TestClient
    from tradeai.ui import create_ui
    ctx = build_context(None, data_dir=str(tmp_path))
    c = TestClient(create_ui(ctx, "tok"))
    assert c.get("/api/state").status_code == 401
    assert c.get("/api/state", headers={"x-token": "tok"}).json()["mode"] == "paper"
    assert c.post("/api/kill", headers={"x-token": "tok"}).status_code == 200 and ctx.risk.is_killed("live")
