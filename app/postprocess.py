"""Deterministic clean-up and checks applied to the model output."""
from __future__ import annotations

import re
from typing import Any

from app.prompt import KEYS, LIST_KEYS

_PINCODE_RE = re.compile(r"^7\d{5}$")
_SIKKIM_RE = re.compile(r"\bsikkim\b", re.IGNORECASE)

# Standard prefixes the prompt allows the model to add; stripped before grounding checks.
_NUMBER_PREFIX = {
    "house_number": "H No ",
    "flat": "Flat No ",
    "quarter": "Qtr No ",
    "shop": "Shop No ",
    "room": "Room No ",
    "plot": "Plot No ",
    "ward": "Ward No ",
}
# Keys whose value is fixed by code, not checked against the text.
_SKIP_GROUNDING = {"state"}


def _norm(s: str) -> str:
    """Lower-case and keep only letters/digits, so punctuation and spacing don't matter."""
    return "".join(ch for ch in s.casefold() if ch.isalnum())


def _clean_scalar(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, list):
        v = " ".join(str(x) for x in v if x is not None)
    s = str(v).strip()
    return s or None


def _clean_list(v: Any) -> list[str] | None:
    if v is None:
        return None
    items = v if isinstance(v, list) else [v]
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x is None:
            continue
        s = str(x).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out or None


def _grounded(key: str, value: str, address_norm: str) -> bool:
    prefix = _NUMBER_PREFIX.get(key)
    if prefix and value.startswith(prefix):
        value = value[len(prefix):]
    v = _norm(value)
    return not v or v in address_norm


def postprocess(raw: dict[str, Any], address: str, drop_ungrounded: bool = False) -> tuple[dict[str, Any], list[str]]:
    """Return (fields, warnings). Fields always contain every key in KEYS."""
    warnings: list[str] = []
    out: dict[str, Any] = {
        k: (_clean_list(raw.get(k)) if k in LIST_KEYS else _clean_scalar(raw.get(k))) for k in KEYS
    }

    # pincode: 6 digits starting with 7, spaces removed; otherwise move to unassigned.
    if out["pincode"]:
        digits = re.sub(r"\s+", "", out["pincode"])
        if _PINCODE_RE.match(digits):
            out["pincode"] = digits
        else:
            warnings.append("invalid_pincode_moved_to_unassigned")
            out["unassigned"] = (out["unassigned"] or []) + [out["pincode"]]
            out["pincode"] = None

    # state: rule is fully deterministic, so compute it instead of trusting the model.
    out["state"] = "Sikkim" if _SIKKIM_RE.search(address) else None

    # Grounding: every value must be traceable to the input text.
    address_norm = _norm(address)
    for k in KEYS:
        if k in _SKIP_GROUNDING or out[k] is None:
            continue
        if k in LIST_KEYS:
            kept = []
            for item in out[k]:
                if _grounded(k, item, address_norm):
                    kept.append(item)
                else:
                    warnings.append(f"ungrounded:{k}")
                    if not drop_ungrounded:
                        kept.append(item)
            out[k] = kept or None
        elif not _grounded(k, out[k], address_norm):
            warnings.append(f"ungrounded:{k}")
            if drop_ungrounded:
                out[k] = None

    return out, warnings
