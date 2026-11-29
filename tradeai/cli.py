from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from .app import build_context
from .modes import Mode, trade_stats
from .util import jsonable


def _p(x):
    print(json.dumps(jsonable(x), indent=2, ensure_ascii=False))


def demo(args):
    """End-to-end on SYNTHETIC data (no network, no keys). Proves the plumbing; proves nothing about markets."""
    from .ai.agent import TradingAgent
    from .backtest.validate import validate_strategy
    from .review import llm_vs_rules
    from .strategies import BUILTINS

    d = args.dir or tempfile.mkdtemp(prefix="tradeai_demo_")
    ctx = build_context(args.config, data_dir=d, data_source="synthetic", symbols=("SYN/USD",))
    print(f"demo dir: {d}\n== 1) validate every builtin on SYN/USD (has real drift) and RND/USD (pure noise) ==")
    for sym in ("SYN/USD", "RND/USD"):
        for name in BUILTINS:
            r = validate_strategy(ctx, name, sym, "1h", days=800)
            ho = r.get("holdout") or {}
            print(f"{sym:8} {name:18} wf={r['wf_verdict']:4} status={r['status']:9} oosSR={r['walk_forward']['oos']['sharpe']:>7} "
                  f"dsr={r['walk_forward']['dsr']} holdout={ho.get('sharpe')}  {('; '.join(r['reasons']))[:70]}")
    deps = ctx.db.list_deployments()
    print(f"\ndeployed: {[(x['strategy'], x['symbol']) for x in deps]}")
    print(f"\n== 2) replay last {args.bars} bars through the trading agent (paper mode, rules-only mock LLM) ==")
    df = ctx.hub.get("SYN/USD", "1h", days=800)
    agent, n_calls = TradingAgent(ctx), 0
    for ts in df.index[-args.bars:]:
        n_calls += len(agent.cycle(as_of=ts))
    _p({"paper": trade_stats(ctx.db.trades("paper")), "rules_only": llm_vs_rules(ctx.db)["rules_only"],
        "llm_calls": getattr(ctx.llm, "calls", None), "tokens_today": ctx.db.tokens_today(),
        "lessons_recorded": len(ctx.db.q("SELECT 1 FROM lessons")), "decisions_logged": len(ctx.db.q("SELECT 1 FROM decisions"))})
    print("\n== 3) learning layer after the replay (journal / failure cases / checks, zero LLM tokens) ==")
    rv = ctx.learning.review_cycle()
    _p({"journal_rules_book": ctx.learning.journal.summary("paper_rules"),
        "failure_cases_by_cause": {r["cause"]: r["n"] for r in ctx.db.q("SELECT cause, COUNT(*) n FROM failure_cases GROUP BY cause")},
        "checks": ctx.db.q("SELECT name,status,action FROM checks"), "review_cycle": rv,
        "research_journal_rows": ctx.db.q("SELECT evidence, COUNT(*) n FROM journal WHERE scope='research' GROUP BY evidence")})
    print("\nNOTE: replay covers bars used during development of these params -> plumbing check, NOT performance evidence.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tradeai")
    ap.add_argument("--config", default="config/settings.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, helptext in [("status", "mode, equity, risk"), ("approvals", "pending live approvals"), ("serve", "start HTTP API"), ("app", "open the local desktop app (dashboard)"),
                           ("cycle", "run one trading-agent tick"), ("weaknesses", "weak strategy/regime cells")]:
        sub.add_parser(name, help=helptext)
    s = sub.add_parser("demo"); s.add_argument("--dir"); s.add_argument("--bars", type=int, default=400)
    s = sub.add_parser("validate"); s.add_argument("strategy"); s.add_argument("symbol"); s.add_argument("--tf"); s.add_argument("--source")
    s = sub.add_parser("backtest"); s.add_argument("strategy"); s.add_argument("symbol"); s.add_argument("--tf"); s.add_argument("--source")
    s = sub.add_parser("fetch"); s.add_argument("symbol"); s.add_argument("--tf"); s.add_argument("--days", type=int, default=730); s.add_argument("--source")
    s = sub.add_parser("import-ohlcv"); s.add_argument("path"); s.add_argument("symbol"); s.add_argument("--tf", default="1h")
    s = sub.add_parser("import-trades"); s.add_argument("path")
    s = sub.add_parser("research"); s.add_argument("goal")
    s = sub.add_parser("approve", help="HUMAN: approve a pending live order; reply must be exactly 'yes <id>'")
    s.add_argument("id", type=int); s.add_argument("--reply", default="")
    s = sub.add_parser("reject"); s.add_argument("id", type=int)
    sub.add_parser("journal", help="journal summary: validated vs exploratory, kept separate")
    s = sub.add_parser("failures"); s.add_argument("--status", default="open")
    sub.add_parser("review", help="zero-token learning pass (clusters, checks, rollback)")
    s = sub.add_parser("checks"); s.add_argument("action", choices=["list", "approve", "retire"]); s.add_argument("id", type=int, nargs="?"); s.add_argument("--reason", default="manual")
    s = sub.add_parser("changes"); s.add_argument("action", choices=["list", "approve"]); s.add_argument("id", type=int, nargs="?")
    s = sub.add_parser("rollback"); s.add_argument("strategy"); s.add_argument("symbol"); s.add_argument("--tf"); s.add_argument("--reason", default="manual")
    s = sub.add_parser("regression-export"); s.add_argument("--path", default="tests/regression/failure_cases.json")
    s = sub.add_parser("alerts"); s.add_argument("action", choices=["list", "add", "check"]); s.add_argument("--symbol"); s.add_argument("--type", dest="atype"); s.add_argument("--value", type=float)
    s = sub.add_parser("authorize", help="HUMAN: sign a one-time promotion authorization"); s.add_argument("target", choices=["semi_live", "full_live"])
    s = sub.add_parser("promote"); s.add_argument("target", choices=["semi_live", "full_live"])
    s = sub.add_parser("gates"); s.add_argument("target", choices=["semi_live", "full_live"])
    s = sub.add_parser("kill"); s.add_argument("--reason", default="manual")
    s = sub.add_parser("reset-kill"); s.add_argument("scope", choices=["paper", "paper_rules", "live"])
    a = ap.parse_args(argv)

    if a.cmd == "demo":
        return demo(a)
    ctx = build_context(a.config)
    tf = getattr(a, "tf", None) or ctx.settings.timeframe
    if a.cmd == "status":
        _p(ctx.tools.call("account_status") | {"tokens_today": ctx.db.tokens_today(), "config_hash": ctx.settings.config_hash()})
    elif a.cmd == "validate":
        _p(ctx.tools.call("validate", {"strategy": a.strategy, "symbol": a.symbol, "timeframe": tf, "source": a.source}))
    elif a.cmd == "backtest":
        _p(ctx.tools.call("backtest", {"strategy": a.strategy, "symbol": a.symbol, "timeframe": tf, "source": a.source}))
    elif a.cmd == "fetch":
        _p(ctx.tools.call("load_data", {"symbol": a.symbol, "timeframe": tf, "days": a.days, "source": a.source, "refresh": True}))
    elif a.cmd == "import-ohlcv":
        from .data.ingest import import_ohlcv_file
        _p(import_ohlcv_file(ctx.hub, a.path, a.symbol, tf))
    elif a.cmd == "import-trades":
        from .data.ingest import import_trade_history
        _p(import_trade_history(ctx.db, a.path))
    elif a.cmd == "research":
        from .ai.agent import ResearchAgent
        _p(ResearchAgent(ctx).run(a.goal))
    elif a.cmd == "cycle":
        from .ai.agent import TradingAgent
        _p(TradingAgent(ctx).cycle())
    elif a.cmd == "weaknesses":
        _p(ctx.tools.call("weaknesses"))
    elif a.cmd == "approvals":
        _p(ctx.db.list_approvals("pending"))
    elif a.cmd == "approve":
        _p(ctx.execution.approve(a.id, a.reply))
    elif a.cmd == "journal":
        _p({"paper": ctx.learning.journal.summary("paper"), "paper_rules": ctx.learning.journal.summary("paper_rules")})
    elif a.cmd == "failures":
        _p(ctx.tools.call("list_failures", {"status": a.status, "limit": 25}))
    elif a.cmd == "review":
        _p(ctx.learning.review_cycle())
    elif a.cmd == "checks":
        from .learning import checks as ck
        _p(ctx.tools.call("list_checks") if a.action == "list" else ck.human_approve(ctx, a.id) if a.action == "approve" else ck.retire(ctx, a.id, a.reason))
    elif a.cmd == "changes":
        from .learning import changes as ch
        _p(ctx.db.select("change_proposals") if a.action == "list" else ch.approve_change(ctx, a.id))
    elif a.cmd == "rollback":
        from .learning import changes as ch
        _p(ch.rollback(ctx, a.strategy, a.symbol, tf, a.reason, by="human"))
    elif a.cmd == "regression-export":
        from .learning.checks import export_regression
        print("exported", export_regression(ctx, a.path), "case(s) to", a.path)
    elif a.cmd == "alerts":
        if a.action == "add":
            _p(ctx.alerts.add(a.atype, a.symbol, a.value))
        elif a.action == "list":
            _p(ctx.alerts.rules())
        else:
            _p(ctx.alerts.check_system(tf))
    elif a.cmd == "reject":
        _p(ctx.execution.reject(a.id))
    elif a.cmd == "gates":
        _p(ctx.modes.gate_report(Mode(a.target)))
    elif a.cmd == "authorize":
        rep = ctx.modes.gate_report(Mode(a.target))
        _p(rep)
        phrase = f"I AUTHORIZE {a.target.upper()} WITH REAL MONEY"
        if input(f"Type exactly: {phrase}\n> ").strip() != phrase:
            sys.exit("not confirmed")
        ctx.modes.issue_authorization(Mode(a.target))
        print("authorization stored (single use, expires). Now run: promote", a.target)
    elif a.cmd == "promote":
        _p(ctx.modes.promote(Mode(a.target)))
    elif a.cmd == "kill":
        for sc in ("paper", "paper_rules", "live"):
            ctx.risk.trigger_kill(sc, a.reason)
        print("kill switch ON for all scopes")
    elif a.cmd == "reset-kill":
        ctx.risk.reset_kill(a.scope)
        print("reset", a.scope)
    elif a.cmd == "app":
        from .ui import run_app
        return run_app(ctx)
    elif a.cmd == "serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(ctx), host=os.environ.get("TRADEAI_HOST", "127.0.0.1"), port=int(os.environ.get("TRADEAI_PORT", "8000")))


if __name__ == "__main__":
    main()
