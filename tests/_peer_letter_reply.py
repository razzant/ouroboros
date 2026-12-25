"""Synthetic sender-side card and selector shared by the letter Reply tests."""

from ouroboros import dialogue_store
from ouroboros.chat_chain import format_address, row_address


def _row(root, *, roles=None, direct=True, state="accepted_running", **fact):
    row = {"ts": "2026-12-21T10:11:12.001000+00:00", "chat_id": 1, "task_id": "task-letter-producer",
           "direction": "out", "type": "send_message", "is_progress": True, "role": "system",
           "text": "Letter status text must not be quoted.", "_is_direct_chat": direct,
           "peer_letter_card": {"letter_id": "sample-letter", "place_id": "sample-place", "to": "Ouroboros",
                                "state": state, "text": "**Exact literal**\nSecond line.", **fact}, **(roles or {})}
    dialogue_store.append(root, "progress", row)
    return row


def _selection(row, part):
    return {"reply_to": {"row_address": format_address(row_address(row)), "letter_part": part}}
