"""Read a late quiz answer's carried facts without importing its lifecycle store."""
from __future__ import annotations

from typing import Any, Mapping

STATE_ANSWERED = "answered"
PUBLICATION_WITNESSES = frozenset({"pre_exposure", "history"})
_LATE_ANSWER_PREFIX = "quiz_late_answer:"
OWNER_CLOSE_REASON = "Closed by the owner without an answer."  # the host's own sentence where my human typed none


def closing_words(row: Any) -> str | None:
    """What my human typed when they closed a card, ``""`` for nothing; None for any other row."""
    quiz = row.get("quiz") if row.get("type") == "quiz_closed" else None
    if not isinstance(quiz, dict) or quiz.get("closed_actor") != "owner":
        return None
    reason = str(quiz.get("closed_reason") or "")
    return "" if quiz.get("secret_request") or reason.strip() == OWNER_CLOSE_REASON else reason


def proven_publication(block: Any) -> int | None:
    """The witnessed publication room; the ask-time room and today's placement prove neither."""
    chat = block.get("publication_chat_id") if isinstance(block, dict) else None
    witness = block.get("publication_evidence") if type(chat) is int else None
    return chat if isinstance(witness, str) and witness in PUBLICATION_WITNESSES else None


def late_answer_owner_text(block: dict[str, Any]) -> str:
    """The owner's verbatim comment, else the numbered label the bubble shows for a press, else empty.

    The label is display for an act, as every model reader types it (``answer_facts``). A secret form's
    result is host metadata and supplies no bubble text.
    """
    if block.get("secret_request"):
        return ""
    comment = str(block.get("comment") or "")
    if comment.strip():
        return comment
    options = block.get("options") if isinstance(block.get("options"), list) else []
    index = block.get("answered_index")
    return f"{index + 1}. {options[index]}" if type(index) is int and 0 <= index < len(options) else ""


def late_answer_ref(value: Any) -> dict[str, Any] | None:
    """Read the typed late-answer reference, keeping only a matching host-supplied accepted snapshot.

    Decision ingress supplies the snapshot from the canonical winner, not client answer fields. Carries
    can still read it after discharged question GC. Older references can name a quiz without its answer.
    """
    if not isinstance(value, dict):
        return None
    task_id = str(value.get("task_id") or "").strip()
    quiz_id = str(value.get("quiz_id") or "").strip()
    if not task_id or not quiz_id:
        return None
    ref: dict[str, Any] = {"task_id": task_id, "quiz_id": quiz_id}
    snapshot = value.get("answer_snapshot")
    block = snapshot.get("quiz") if isinstance(snapshot, dict) else None
    if (isinstance(block, dict) and snapshot.get("task_id") == task_id
            and block.get("quiz_id") == quiz_id and block.get("state") == STATE_ANSWERED):
        delivery = block.get("delivery")
        if (block.get("answered_after_terminal") is True or block.get("delivery_after_terminal") is True
                or isinstance(delivery, dict) and delivery.get("route") == "fresh_head"):
            ref["answer_snapshot"] = {"task_id": task_id, "quiz": dict(block)}
    return ref


def late_answer_message_id(task_id: str, quiz_id: str) -> str:
    return f"{_LATE_ANSWER_PREFIX}{task_id}:{quiz_id}"


def is_late_answer_row(row: Mapping[str, Any]) -> bool:
    """Candidate for display as a late quiz input. An older delivery key alone proves no words or choice."""
    client = row.get("client_message_id")
    return row.get("direction") == "in" and (row.get("late_answer") is not None or (
        isinstance(client, str) and client.startswith(_LATE_ANSWER_PREFIX)))


def bound_late_answer(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """The row's own carried answer, only if its delivery address and displayed text agree.

    Legacy receipts, placeholders and conflicting attribution stay unproved. This read neither consults the
    quiz store nor changes the row or its address.
    """
    if row.get("direction") != "in" or row.get("role") == "system" or any(
            row.get(key) for key in ("declared_author", "host_fact", "text_placeholder")):
        return None
    ref = late_answer_ref(row.get("late_answer")) or {}
    quiz = (ref.get("answer_snapshot") or {}).get("quiz")
    if (not quiz or quiz.get("secret_request") or quiz.get("secret_outcome")
            or row.get("client_message_id") != late_answer_message_id(ref["task_id"], ref["quiz_id"])
            or (room := proven_publication(quiz)) is None or room != row.get("chat_id")
            or not (shown := late_answer_owner_text(quiz)) or row.get("text") != shown):
        return None
    return ref
