"""Strategy versioning: a version id changes whenever the strategy's code/spec or its parameters change."""
from __future__ import annotations

import hashlib
import inspect
import json


def code_fingerprint(strategy) -> str:
    payload = json.dumps(strategy.spec, sort_keys=True) if strategy.kind == "spec" else inspect.getsource(type(strategy))
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def version_of(strategy, params=None) -> str:
    blob = json.dumps({"code": code_fingerprint(strategy), "p": strategy.full_params(params)}, sort_keys=True, default=str)
    return "v-" + hashlib.sha256(blob.encode()).hexdigest()[:10]
