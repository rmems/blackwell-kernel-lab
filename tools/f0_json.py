"""Strict JSON decoding for F0 evidence objects and JSONL rows."""

import json
import math
from typing import Any


class EvidenceError(ValueError):
    """Syntactically decodable JSON that cannot serve as F0 evidence."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise EvidenceError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _finite_number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise EvidenceError(f"non-finite JSON number {token!r} is not allowed")
    return value


def decode_object(text: str) -> dict[str, Any]:
    obj = json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_finite_number, parse_float=_finite_number
    )
    if not isinstance(obj, dict):
        raise EvidenceError("expected a JSON object")
    return obj
