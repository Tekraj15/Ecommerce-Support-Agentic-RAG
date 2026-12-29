"""Entity normalisation done in code, after the router extracts values as written."""
from __future__ import annotations

import re

_ORD = re.compile(r"ORD[\s-]?(\d+)", re.I)
_ORDER_IN_TEXT = re.compile(r"#?\b(ORD[\s-]?\d{3,}|\d{4,})\b", re.I)


def normalize_order_id(raw: str) -> str:
    """'ord1001', '#ORD-1001', 'ORD 1001' -> 'ORD-1001'. Other values are upper-cased as-is."""
    value = raw.strip().lstrip("#").strip()
    match = _ORD.fullmatch(value)
    return f"ORD-{match.group(1)}" if match else value.upper()


def extract_order_id(text: str) -> str | None:
    match = _ORDER_IN_TEXT.search(text)
    return normalize_order_id(match.group(1)) if match else None
