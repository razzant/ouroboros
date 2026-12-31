"""The two Project room rules and the stored identity of an opening message.

The historical lens accepts Python's integer spellings. A placement requires
an exact room and Project id. A partial source has its own four-part address.
It can never stand for a damaged five-part physical address.
"""
from __future__ import annotations

from typing import Any, Optional

from ouroboros.project_facts import sanitize_project_id


def lens_chat(value: Any) -> Optional[int]:
    """The integer the historical room lens reads, including 0 for a missing value."""
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return None


def room_address(value: Any) -> int:
    """Only an exact positive chat address fits the store's placement column."""
    return value if type(value) is int and 0 < value < 2 ** 63 else 0


def binding_address(row: Any) -> tuple[str, int]:
    """An exact Project id may still prove a move when its chat is damaged."""
    pid = row.get("project_id") if isinstance(row, dict) else None
    if not isinstance(pid, str) or not pid or sanitize_project_id(pid) != pid:
        return "", 0
    return pid, room_address(row.get("project_chat_id"))


def projectable_ref(binding: dict) -> Optional[dict]:
    """The binding's opening address when the Project may show it."""
    ref = binding.get("source_ref")
    return ref if isinstance(ref, dict) and binding.get("source_projectable", True) is True else None


def owner_message_ref_is_valid(ref: Any) -> bool:
    """Whether a source ref has the complete host-minted owner-row identity."""
    if not isinstance(ref, dict) or not {
        "chat_id", "client_message_id", "ts", "text_sha256",
    }.issubset(ref):
        return False
    digests = [ref["text_sha256"]] + ([ref["row_sha256"]] if "row_sha256" in ref else [])
    return bool(
        isinstance(ref.get("chat_id"), int)
        and not isinstance(ref.get("chat_id"), bool)
        and isinstance(ref.get("client_message_id"), str)
        and isinstance(ref.get("ts"), str) and ref.get("ts")
        and all(isinstance(digest, str) and len(digest) == 64 and
                all(char in "0123456789abcdef" for char in digest) for digest in digests)
    )


def source_ref_identity(ref: dict) -> Optional[tuple]:
    """Return exactly the key to compare with an owner row's source identities."""
    chat_id = lens_chat(ref.get("chat_id"))
    if chat_id is None:
        return None
    key = (chat_id, str(ref.get("client_message_id") or ""), str(ref.get("ts") or ""),
           str(ref.get("text_sha256") or ""))
    if "row_sha256" in ref:
        return (*key, ref["row_sha256"]) if owner_message_ref_is_valid(ref) else None
    return key
