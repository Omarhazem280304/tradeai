"""Regression guard: every recorded failure case must still be flagged by the pre-trade screen.
Fixtures come from `python -m tradeai.cli regression-export` (real cases) plus a synthetic seed.
This reduces the chance that a KNOWN pattern slips through unnoticed after code changes; it does not and cannot
guarantee that new kinds of mistakes will not happen."""
import json
from pathlib import Path

import pytest

from tradeai.learning import checks

FIX = json.loads((Path(__file__).parent / "failure_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", FIX, ids=lambda c: f"{c['check_name']}#{c['case_id']}")
def test_known_failure_is_still_flagged(case, make_ctx):
    assert checks.validate_check_spec(case["spec"])
    assert checks.matches(case["spec"], case["context"]) is case["expect_flag"]
    c = make_ctx()                                                       # also through the real screening path
    c.db.insert("checks", dict(ts="t", name=case["check_name"], status="active", action="shrink", scale=0.5, strategy=case["strategy"],
                               spec_json=json.dumps(case["spec"]), source_cases_json="[]", evidence_json="{}"))
    out = checks.screen(c, case["context"], case["strategy"], "SYN/USD")
    assert [h["name"] for h in out["hits"]] == [case["check_name"]] and out["scale"] == 0.5


def test_unrelated_context_is_not_flagged(make_ctx):
    c = make_ctx()
    for case in FIX:
        c.db.insert("checks", dict(ts="t", name=case["check_name"], status="active", action="shrink", scale=0.5, strategy=case["strategy"],
                                   spec_json=json.dumps(case["spec"]), source_cases_json="[]", evidence_json="{}"))
    calm = {"regime": "trend_up|mv", "regime_trend": "trend_up", "regime_vol": "mv", "side": 1, "strategy": "ema_cross"}
    assert checks.screen(c, calm, "ema_cross", "SYN/USD")["hits"] == []
