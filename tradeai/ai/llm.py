"""Provider-agnostic LLM client with tool use. Neutral message format:
  {"role":"user","content":str}
  {"role":"assistant","content":str,"tool_calls":[ToolCall,...]}
  {"role":"tool","tool_call_id":str,"name":str,"content":str}
Providers: Anthropic, OpenAI-compatible (OpenAI, Gemini's OpenAI endpoint, DeepSeek, Groq, Ollama, vLLM... via base_url),
and a Mock/rule-based client that needs no network or key."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


class LLMClient:
    name = "base"

    def chat(self, model, system, messages, tools=(), max_tokens=400, force_tool=None) -> LLMResponse:
        raise NotImplementedError


class AnthropicClient(LLMClient):
    name = "anthropic"

    def __init__(self, api_key_env="ANTHROPIC_API_KEY", base_url=None):
        import anthropic  # lazy
        key = os.environ.get(api_key_env) or os.environ.get("ANTHROPIC_API_KEY")
        self.c = anthropic.Anthropic(api_key=key, base_url=base_url) if base_url else anthropic.Anthropic(api_key=key)

    def chat(self, model, system, messages, tools=(), max_tokens=400, force_tool=None):
        msgs = []
        for m in messages:
            if m["role"] == "tool":
                blk = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(blk)
                else:
                    msgs.append({"role": "user", "content": [blk]})
            elif m["role"] == "assistant":
                blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                    {"type": "tool_use", "id": t.id, "name": t.name, "input": t.args} for t in m.get("tool_calls", [])]
                msgs.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "..."}]})
            else:
                msgs.append({"role": "user", "content": m["content"]})
        kw = dict(model=model, max_tokens=max_tokens, messages=msgs,
                  system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}])  # prompt caching
        if tools:
            kw["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
            if force_tool:
                kw["tool_choice"] = {"type": "tool", "name": force_tool}
        resp = self.c.messages.create(**kw)
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        u = resp.usage
        tin = (u.input_tokens or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0)
        return LLMResponse(text, calls, tin, u.output_tokens or 0)


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, api_key_env="OPENAI_API_KEY", base_url=None, max_tokens_key="max_tokens"):
        import openai  # lazy
        self.c = openai.OpenAI(api_key=os.environ.get(api_key_env), base_url=base_url)
        self.mtk = max_tokens_key

    def chat(self, model, system, messages, tools=(), max_tokens=400, force_tool=None):
        msgs = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            elif m["role"] == "assistant":
                d = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    d["tool_calls"] = [{"id": t.id, "type": "function", "function": {"name": t.name, "arguments": json.dumps(t.args)}}
                                       for t in m["tool_calls"]]
                msgs.append(d)
            else:
                msgs.append({"role": "user", "content": m["content"]})
        kw = {"model": model, "messages": msgs, self.mtk: max_tokens}
        if tools:
            kw["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                           for t in tools]
            if force_tool:
                kw["tool_choice"] = {"type": "function", "function": {"name": force_tool}}
        resp = self.c.chat.completions.create(**kw)
        msg = resp.choices[0].message
        calls = []
        for t in (msg.tool_calls or []):
            try:
                args = json.loads(t.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(t.id, t.function.name, args))
        u = resp.usage
        return LLMResponse(msg.content or "", calls, getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0))


class MockClient(LLMClient):
    """Offline stand-in. `policy(system, messages, tools, force_tool) -> LLMResponse`. Default: take every rule
    signal at full (allowed) size and make no research moves - i.e. 'rules only', zero tokens spent."""
    name = "mock"

    def __init__(self, policy=None):
        self.policy = policy
        self.calls = 0

    def chat(self, model, system, messages, tools=(), max_tokens=400, force_tool=None):
        self.calls += 1
        if self.policy:
            return self.policy(system, messages, tools, force_tool)
        if force_tool == "decide":
            return LLMResponse("", [ToolCall("m1", "decide", {"action": "enter", "size_scale": 1.0, "reason": "mock: rules-only"})])
        return LLMResponse("mock LLM: no research performed (configure llm.provider).")


def make_client(cfg) -> LLMClient:
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg.api_key_env, cfg.base_url)
    if cfg.provider == "openai":
        return OpenAIClient(cfg.api_key_env, cfg.base_url)
    return MockClient()
