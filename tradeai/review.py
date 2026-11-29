"""Deterministic (zero-token) learning loop.

Closed trades -> structured lessons (unvalidated). Weaknesses -> *hypotheses* only. A hypothesis changes
nothing until a new/modified strategy passes the full walk-forward + holdout validation again."""
from __future__ import annotations

from .modes import trade_stats


def post_trade_review(db, trade: dict):
    R = trade["pnl"] / max(1e-9, abs(trade["qty"]) * trade["entry"]) * 100
    kind = {"stop": "stopped out", "tp": "hit target", "signal": "exited on signal"}.get(trade["exit_reason"], trade["exit_reason"])
    side = "long" if trade["side"] == 1 else "short"
    text = f"{trade['strategy']} {side} {trade['symbol']} {kind}: {R:+.2f}% in regime {trade['regime'] or 'unknown'}"
    db.add_lesson(text, tags=f"{trade['mode']},{trade['exit_reason']}", regime=trade["regime"] or "", strategy=trade["strategy"],
                  validated=False, evidence=trade.get("id"))


def performance_by_regime(db, mode="paper", min_trades=1):
    rows = db.trades(mode, evidence="validated")
    groups: dict = {}
    for t in rows:
        groups.setdefault((t["strategy"], t["regime"] or "unknown"), []).append(t)
    out = []
    for (strat, reg), ts in groups.items():
        if len(ts) >= min_trades:
            st = trade_stats(ts)
            out.append({"strategy": strat, "regime": reg, "n": st["n"], "avg_ret_pct": st["avg_ret_pct"],
                        "win_rate_pct": st["win_rate_pct"], "pf": st["profit_factor"]})
    return sorted(out, key=lambda x: x["avg_ret_pct"] or 0)


def find_weaknesses(db, mode="paper", min_trades=15):
    """Strategy/regime cells with enough trades and negative expectancy -> hypotheses to TEST (not to apply)."""
    weak = [w for w in performance_by_regime(db, mode, min_trades) if (w["avg_ret_pct"] or 0) < 0]
    for w in weak:
        txt = (f"HYPOTHESIS (untested): {w['strategy']} loses in regime {w['regime']} "
               f"(n={w['n']}, avg {w['avg_ret_pct']}%). Test a regime filter via validate() before using it.")
        if not db.q("SELECT 1 FROM lessons WHERE text=? LIMIT 1", (txt,)):
            db.add_lesson(txt, tags="hypothesis", regime=w["regime"], strategy=w["strategy"], validated=False)
    return weak


def llm_vs_rules(db):
    """A/B: trades taken after the LLM filter ('paper') vs every rule signal ('paper_rules')."""
    return {"llm_filtered": trade_stats(db.trades("paper", evidence="validated")),
            "rules_only": trade_stats(db.trades("paper_rules", evidence="validated"))}
