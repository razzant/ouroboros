"""Carry words already recorded, even lone UTF-16 halves in an archive.

Keep the original for identity, lookup and offsets. A line for the mind
can resemble somebody else's literal text. Never parse it back as evidence.
New input stays under the narrower POSIX rule of utils.json_dumps_utf8.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from ouroboros.utils import json_dumps_utf8

_SURROGATE = re.compile(r"[\ud800-\udfff]")


def has_surrogate(text: str) -> bool:
    return not text.isascii() and _SURROGATE.search(text) is not None


def recorded_json(value: Any, *, ensure_ascii: bool = False, **kwargs: Any) -> str:
    """JSON for derived records, preserving ordinary Unicode and literal backslashes."""
    return json_dumps_utf8(value, ensure_ascii=ensure_ascii, _surrogates=_SURROGATE, **kwargs)


def sha256_recorded(text: str) -> str:
    """The digest of original words on both sides of a raw text comparison."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def display_text(text: str) -> str:
    """Quote only lines that cannot travel as UTF-8, after matching and snapshotting."""
    if not has_surrogate(text):
        return text
    return "\n".join("[JSON literal] " + recorded_json(line) if has_surrogate(line) else line
                     for line in text.split("\n"))


def display_content(content: Any) -> Any:
    """Project the text of a message, preserving native blocks and private file coordinates."""
    if isinstance(content, str):
        return display_text(content)
    if isinstance(content, list):
        return [{**part, "text": display_text(part["text"])}
                if isinstance(part, dict) and part.get("type") in ("text", "input_text")
                and isinstance(part.get("text"), str) else part for part in content]
    return content
