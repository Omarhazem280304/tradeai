import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tradeai.ai.llm import LLMResponse, MockClient, ToolCall  # noqa: E402
from tradeai.app import build_context  # noqa: E402


@pytest.fixture
def ctx(tmp_path):
    return build_context(None, data_dir=str(tmp_path), data_source="synthetic", symbols=("SYN/USD",))


@pytest.fixture
def make_ctx(tmp_path):
    def _mk(llm=None, **ov):
        return build_context(None, llm=llm, data_dir=str(tmp_path), data_source="synthetic", symbols=("SYN/USD",), **ov)
    return _mk


def decide_policy(action="enter", scale=1.0):
    def pol(system, messages, tools, force_tool):
        return LLMResponse("", [ToolCall("x", "decide", {"action": action, "size_scale": scale, "reason": "test"})], 120, 20)
    return pol


@pytest.fixture
def secret_env(monkeypatch):
    monkeypatch.setenv("TRADEAI_AUTH_SECRET", "x" * 32)
    monkeypatch.setenv("TRADEAI_ALLOW_LIVE", "1")
