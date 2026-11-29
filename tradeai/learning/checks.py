"""Pre-trade checks derived from failure cases.

A check is DATA (whitelisted fields, no exec): {"all":[{"field","op","value"}, ...]}. It can only make a trade SAFER
(warn / shrink / block), never larger, and it is never a risk limit. Lifecycle:

  candidate  -> shadow only: hits are recorded, trades are unaffected
  active     -> warn / shrink applied to the LLM-filtered book (the rules-only baseline book is never screened)
  eligible_pending_human -> a 'block' check that met the evidence bar; needs a human to approve it
  retired    -> human decision

Promotion candidate -> active requires (config.learning): enough cases, over enough distinct days, enough matching
trades, and a PROSPECTIVE confirmation sample (trades closed after the check was created, not used to create it) whose
mean R is negative and worse than the non-matching trades. One trade can never activate anything."""
from __future__ import annotations

import json

import numpy as np

from ..util import now_iso, r

FIELDS = {"regime": str, "regime_trend": str, "regime_vol": str, "adx14": float, "atr_pct": float, "rsi14": float, "z20": float,
          "ret1": float, "ret5": float, "ret20": float, "ema20_over_50": bool, "side": int, "hour": int, "dow": int, "strategy": str}
OPS = ("==", "!=", ">", "<", ">=", "<=", "in")
ACTIONS = ("warn", "shrink", "block")


def validate_check_spec(spec: dict) -> dict:
    if not isinstance(spec, dict) or len(spec) != 1 or next(iter(spec)) not in ("all", "any"):
        raise ValueError("spec must be {'all': [...]} or {'any': [...]}")
    conds = next(iter(spec.values()))
    if not isinstance(conds, list) or not 1 <= len(conds) <= 6:
        raise ValueError("1-6 conditions required")
    for c in conds:
        if not isinstance(c, dict) or c.get("field") not in FIELDS:
            raise ValueError(f"field must be one of {sorted(FIELDS)}")
        if c.get("op") not in OPS:
            raise ValueError(f"op must be one of {OPS}")
        vals = c.get("value")
        vals = vals if c["op"] == "in" else [vals]
        if c["op"] == "in" and not isinstance(c.get("value"), list):
            raise ValueError("'in' needs a list value")
        for v in vals:
            if isinstance(v, bool) != (FIELDS[c["field"]] is bool) or not isinstance(v, (str, int, float, bool)):
                raise ValueError(f"bad value {v!r} for field {c['field']}")
            if c["op"] in (">", "<", ">=", "<=") and (FIELDS[c["field"]] in (str, bool) or isinstance(v, str)):
                raise ValueError("ordering operators need a numeric field/value")
    return spec


def _cond(c, ctx) -> bool:
    v = ctx.get(c["field"])
    if v is None:
        return False                          # unknown data never matches
    op, t = c["op"], c["value"]
    return {"==": lambda: v == t, "!=": lambda: v != t, ">": lambda: v > t, "<": lambda: v < t,
            ">=": lambda: v >= t, "<=": lambda: v <= t, "in": lambda: v in t}[op]()


def matches(spec: dict, ctx: dict) -> bool:
    key = next(iter(spec))
    res = [_cond(c, ctx) for c in spec[key]]
    return all(res) if key == "all" else any(res)


def _jr(row):
    return {**row, "ctx": json.loads(row["context_json"] or "{}")}


def propose_check(ctx, case_ids, name, spec, action="shrink", scale=0.5, reason="") -> dict:
    db = ctx.db
    validate_check_spec(spec)
    if action not in ACTIONS or not (0.1 <= float(scale) <= 0.9):
        raise ValueError(f"action in {ACTIONS}; scale in [0.1, 0.9]")
    if db.select("checks", {"name": name}):
        raise ValueError(f"check '{name}' already exists")
    cases = [c for cid in case_ids for c in db.select("failure_cases", {"id": cid})]
    if not cases or len(cases) != len(set(case_ids)):
        raise ValueError("every case id must exist; at least one required")
    if len({c["strategy"] for c in cases}) != 1:
        raise ValueError("cases must belong to one strategy")
    for c in cases:                           # a check that would not even flag the failure it came from is meaningless
        if not matches(spec, json.loads(c["context_json"] or "{}")):
            raise ValueError(f"spec does not match source case #{c['id']}")
    last = db.q("SELECT COALESCE(MAX(id),0) m FROM journal")[0]["m"]
    cid = db.insert("checks", dict(ts=now_iso(), name=name, status="candidate", action=action, scale=float(scale),
                                   strategy=cases[0]["strategy"], symbol=None, spec_json=json.dumps(spec),
                                   source_cases_json=json.dumps(list(case_ids)), reason=reason,
                                   evidence_json=json.dumps({"created_after_journal_id": last})))
    for c in cases:
        db.update("failure_cases", c["id"], {"status": "check_created", "check_id": cid})
    return {"check_id": cid, "status": "candidate", "note": "shadow mode: logs hits, changes nothing until evidence bar is met"}


def evaluate_check(ctx, check_id, activate=True) -> dict:
    db, cfg = ctx.db, ctx.settings.learning
    chk = db.select("checks", {"id": check_id})[0]
    spec, ev = json.loads(chk["spec_json"]), json.loads(chk["evidence_json"] or "{}")
    cases = [c for cid in json.loads(chk["source_cases_json"]) for c in db.select("failure_cases", {"id": cid})]
    src_j = {c["journal_id"] for c in cases}
    rows = [_jr(x) for x in ctx.learning.journal.rows(scope="paper_rules") if x["r_multiple"] is not None]
    rows = [x for x in rows if not chk["strategy"] or x["strategy"] == chk["strategy"]]
    hit = [x for x in rows if matches(spec, x["ctx"])]
    miss = [x for x in rows if not matches(spec, x["ctx"])]
    conf = [x for x in hit if x["id"] not in src_j and x["id"] > ev.get("created_after_journal_id", 0)]
    mean = lambda xs: float(np.mean([x["r_multiple"] for x in xs])) if xs else None
    why = []
    if len(cases) < cfg.min_cases_for_check:
        why.append(f"{len(cases)} source cases < {cfg.min_cases_for_check}")
    if len({c["day"] for c in cases}) < cfg.min_case_days:
        why.append(f"cases span {len({c['day'] for c in cases})} day(s) < {cfg.min_case_days}")
    if len(hit) < cfg.check_min_matches:
        why.append(f"{len(hit)} matching trades < {cfg.check_min_matches}")
    if len(conf) < cfg.check_min_holdout_matches:
        why.append(f"{len(conf)} prospective confirmation trades < {cfg.check_min_holdout_matches}")
    elif mean(conf) >= 0:
        why.append(f"confirmation sample mean R {mean(conf):.2f} is not negative")
    if hit and miss and mean(hit) >= mean(miss):
        why.append("matching trades are not worse than the rest")
    res = {"matched": len(hit), "confirmation": len(conf), "mean_R_matched": r(mean(hit)), "mean_R_rest": r(mean(miss)),
           "mean_R_confirmation": r(mean(conf)), "source_cases": len(cases), "reasons": why, "eligible": not why}
    ev["last_eval"] = res
    upd = {"evidence_json": json.dumps(ev)}
    if not why and activate and chk["status"] in ("candidate", "eligible_pending_human"):
        if chk["action"] == "block" and not chk["human_approved"]:
            upd["status"] = "eligible_pending_human"
        else:
            upd.update(status="active", activated_ts=now_iso())
    elif why and chk["status"] == "active" and not chk["human_approved"]:
        upd.update(status="candidate", reason=f"evidence weakened: {'; '.join(why)}"[:300])   # fall back to shadow
    db.update("checks", check_id, upd)
    return {**res, "status": upd.get("status", chk["status"])}


def human_approve(ctx, check_id) -> dict:                      # CLI / admin API only
    chk = ctx.db.select("checks", {"id": check_id})[0]
    ctx.db.update("checks", check_id, {"human_approved": 1})
    if chk["status"] == "eligible_pending_human":
        ctx.db.update("checks", check_id, {"status": "active", "activated_ts": now_iso()})
        return {"status": "active"}
    return {"status": chk["status"], "note": "approval recorded; activates once the evidence bar is met"}


def retire(ctx, check_id, reason) -> dict:                     # CLI / admin API only (removes a protection)
    ctx.db.update("checks", check_id, {"status": "retired", "retired_ts": now_iso(), "reason": reason})
    return {"status": "retired"}


def screen(ctx, context: dict, strategy: str, symbol: str) -> dict:
    """Apply checks to a prospective trade. Candidates are shadow-logged; active ones may warn/shrink/block."""
    out = {"hits": [], "scale": 1.0, "block": False, "warnings": []}
    for chk in ctx.db.q("SELECT * FROM checks WHERE status IN ('candidate','active')"):
        if (chk["strategy"] and chk["strategy"] != strategy) or (chk["symbol"] and chk["symbol"] != symbol):
            continue
        if not matches(json.loads(chk["spec_json"]), context):
            continue
        shadow = chk["status"] != "active"
        out["hits"].append({"id": chk["id"], "name": chk["name"], "action": chk["action"], "shadow": shadow})
        if shadow:
            continue
        out["warnings"].append(f"known failure pattern '{chk['name']}'")
        if chk["action"] == "shrink":
            out["scale"] = min(out["scale"], chk["scale"])
        elif chk["action"] == "block" and chk["human_approved"]:
            out["block"] = True
    return out


def export_regression(ctx, path) -> int:
    """Write every failure case that has a check as a regression fixture (tests/regression/test_known_failures.py reads it)."""
    from pathlib import Path
    items = []
    for c in ctx.db.q("SELECT * FROM failure_cases WHERE check_id IS NOT NULL ORDER BY id"):
        chk = ctx.db.select("checks", {"id": c["check_id"]})[0]
        items.append({"case_id": c["id"], "cause": c["cause"], "detail": c["cause_detail"], "strategy": c["strategy"],
                      "check_name": chk["name"], "spec": json.loads(chk["spec_json"]), "context": json.loads(c["context_json"] or "{}"),
                      "expect_flag": True})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"generated": now_iso(), "cases": items}, indent=2))
    return len(items)
