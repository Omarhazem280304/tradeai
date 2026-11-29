import json

from .base import Strategy
from .builtin import BUILTINS
from .spec import SpecStrategy, validate_spec


def get_strategy(db, name: str) -> Strategy:
    if name in BUILTINS:
        return BUILTINS[name]()
    row = db.get_strategy(name)
    if row and row["kind"] == "spec":
        return SpecStrategy(json.loads(row["spec_json"]))
    raise KeyError(f"unknown strategy '{name}'")


__all__ = ["Strategy", "BUILTINS", "SpecStrategy", "validate_spec", "get_strategy"]
