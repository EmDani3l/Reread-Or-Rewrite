"""Strict JSON primitives and resource bounds for schema 1."""

import json
from json.encoder import encode_basestring
from math import isfinite
from typing import Any

from .stored_results import DeserialisationError

MAX_BYTES = 128 * 1024 * 1024
MAX_DEPTH = 40
MAX_NODES = 12_000_000
MAX_INTEGER = 2**53 - 1


def require(condition: bool) -> None:
    if not condition:
        raise DeserialisationError("Invalid saved comparison.")


def record(value: Any, keys: str) -> dict:
    require(type(value) is dict and value.keys() == set(keys.split()))
    return value


def array(value: Any, length: int | None = None) -> list:
    require(type(value) is list and (length is None or len(value) == length))
    return value


def integer(value: Any, low: int = 0, high: int = MAX_INTEGER) -> int:
    require(type(value) is int and low <= value <= high)
    return value


def label(value: Any) -> str:
    require(type(value) is str and bool(value.strip()))
    return value


def _pairs(entries: list[tuple[str, Any]]) -> dict:
    result = dict(entries)
    require(len(result) == len(entries))
    return result


def _invalid(_: str) -> None:
    raise DeserialisationError("Invalid JSON number.")


def decode(text: str) -> Any:
    require(type(text) is str and len(text) <= MAX_BYTES and len(text.encode("utf-8")) <= MAX_BYTES)
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_invalid)


def encode(data: dict) -> str:
    value = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    require(len(value.encode("utf-8")) <= MAX_BYTES)
    return value


def check_tree(data: object) -> None:
    """Validate direct dictionary inputs too. Bound expanded size, including escaped strings."""
    budget = MAX_BYTES
    remaining = MAX_NODES
    active: set[int] = set()

    def visit(value: Any, depth: int) -> None:
        nonlocal budget, remaining
        remaining -= 1
        require(depth <= MAX_DEPTH and remaining >= 0)
        t = type(value)
        if t is dict or t is list:
            identity = id(value)
            require(identity not in active and len(value) <= remaining)
            active.add(identity)
            budget -= 2 + max(0, len(value) - 1)
            if t is dict:
                budget -= len(value)
                for key, child in value.items():
                    require(type(key) is str)
                    visit(key, depth + 1)
                    visit(child, depth + 1)
            else:
                for item in value:
                    visit(item, depth + 1)
            active.remove(identity)
        elif t is str:
            require(len(value) <= budget)
            budget -= len(encode_basestring(value).encode("utf-8"))
        elif t is int:
            integer(value, -1)
            budget -= len(str(value))
        elif t is float:
            require(isfinite(value))
            budget -= len(repr(value))
        elif t is bool or value is None:
            budget -= 5 if value is False else 4
        else:
            raise DeserialisationError("Expected JSON primitives.")
        require(budget >= 0)

    visit(data, 0)
