"""HTTP API for your external personal assistant.

  TRADEAI_API_KEY    -> tool access (research, propose trades through the risk gate, status)
  TRADEAI_ADMIN_KEY  -> human-only actions (approve live orders, kill switch, reset). Never give this to the AI.
The server refuses to start without keys: a trading API must not be open."""
from __future__ import annotations

import hmac
import os


def create_app(ctx):
    from fastapi import Body, Depends, FastAPI, Header, HTTPException

    api_key, admin_key = os.environ.get("TRADEAI_API_KEY", ""), os.environ.get("TRADEAI_ADMIN_KEY", "")
    if len(api_key) < 16 or len(admin_key) < 16 or api_key == admin_key:
        raise RuntimeError("set distinct TRADEAI_API_KEY and TRADEAI_ADMIN_KEY (>=16 chars each)")

    def _tok(h):
        return (h or "").removeprefix("Bearer ").strip()

    def need_key(authorization: str = Header(None)):
        t = _tok(authorization)
        if not (hmac.compare_digest(t, api_key) or hmac.compare_digest(t, admin_key)):
            raise HTTPException(401, "bad key")

    def need_admin(authorization: str = Header(None)):
        if not hmac.compare_digest(_tok(authorization), admin_key):
            raise HTTPException(403, "admin key required")

    app = FastAPI(title="TradeAI", version="0.1")

    @app.get("/health")
    def health():
        return {"ok": True, "mode": ctx.modes.current().value, "config": ctx.settings.config_hash()}

    @app.get("/tools", dependencies=[Depends(need_key)])
    def tools(format: str = "anthropic"):
        """Tool schemas to hand to ANY LLM: format=anthropic|openai."""
        return ctx.tools.schema(format)

    @app.post("/tools/{name}", dependencies=[Depends(need_key)])
    def call(name: str, args: dict = Body(default={})):
        return ctx.tools.call(name, args)

    @app.get("/status", dependencies=[Depends(need_key)])
    def status():
        return ctx.tools.call("account_status") | {"tokens_today": ctx.db.tokens_today()}

    @app.post("/agent/cycle", dependencies=[Depends(need_key)])
    def cycle():
        from .ai.agent import TradingAgent
        return TradingAgent(ctx).cycle()

    @app.post("/agent/research", dependencies=[Depends(need_key)])
    def research(goal: str = Body(..., embed=True)):
        from .ai.agent import ResearchAgent
        return ResearchAgent(ctx).run(goal)

    # ---- human-only ------------------------------------------------------
    @app.get("/approvals", dependencies=[Depends(need_admin)])
    def approvals():
        return ctx.db.list_approvals("pending")

    @app.post("/approvals/{aid}/approve", dependencies=[Depends(need_admin)])
    def approve(aid: int, reply: str = Body("", embed=True)):
        return ctx.execution.approve(aid, reply)       # reply must be exactly "yes <id>"

    @app.post("/approvals/{aid}/reject", dependencies=[Depends(need_admin)])
    def reject(aid: int):
        return ctx.execution.reject(aid)

    @app.post("/checks/{cid}/approve", dependencies=[Depends(need_admin)])
    def approve_check(cid: int):
        from .learning.checks import human_approve
        return human_approve(ctx, cid)

    @app.post("/checks/{cid}/retire", dependencies=[Depends(need_admin)])
    def retire_check(cid: int, reason: str = Body("manual", embed=True)):
        from .learning.checks import retire
        return retire(ctx, cid, reason)

    @app.post("/changes/{pid}/approve", dependencies=[Depends(need_admin)])
    def approve_change(pid: int):
        from .learning.changes import approve_change as ac
        return ac(ctx, pid, by="admin_api")

    @app.post("/kill", dependencies=[Depends(need_admin)])
    def kill(reason: str = Body("manual", embed=True)):
        for sc in ("paper", "paper_rules", "live"):
            ctx.risk.trigger_kill(sc, reason)
        return {"killed": True}

    @app.post("/kill/reset", dependencies=[Depends(need_admin)])
    def kill_reset(scope: str = Body(..., embed=True)):
        ctx.risk.reset_kill(scope)
        return {"reset": scope}

    return app
