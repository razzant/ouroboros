"""Named model-step scripts for the keyless stub on each side of the qualification pair.

Both sides import this module; the coordinator selects a script by name with JSON arguments
(``side.py`` POST /script). Each factory returns ONE step callable; ``side.py`` repeats it.
A step reads the whole request body text (``tests.system_e2e.harness.body_text``) and returns
``{"tool": name, "arguments": {...}}`` or ``{"final": text}`` — the same contract as T4/S45.

Synthetic data only: every marker below is invented for the qualification.
"""
from __future__ import annotations

import re
from typing import Callable

_RUN_RE = re.compile(r'"run_id": "([0-9a-f]{32})"')
_IID_RE = re.compile(r'"interaction_id": "([^"]+)"')
_MSG_RE = re.compile(r'"status": "(?:received|queued)"[^}]*"letter_id": "(msg-[0-9a-f]{32})"')
_REFUSAL_RE = re.compile(r'"code": "(peer_[a-z_]+|link_[a-z_]+|channel_[a-z_]+)"')


def large_text(marker: str, size: int) -> str:
    """A deterministic synthetic result of exactly ``size`` characters starting with ``marker``."""
    head = f"{marker}\n"
    body = "".join(f"line {i:06d} synthetic qualification payload\n" for i in range(size // 40 + 2))
    return (head + body)[:size]


def assign(body_text: Callable[[dict], str], *, place_id: str, letter: str, answer: str, expect: str,
           final: str, title: str = "qual assignment") -> Callable[[dict], dict]:
    """Sender: delegate_to_ouroboros, answer one ask_sender with ``answer``, finish when ``expect`` arrives."""

    def step(body: dict) -> dict:
        text = body_text(body)
        runs = _RUN_RE.findall(text)
        if not runs:
            if refusal := _REFUSAL_RE.search(text):
                return {"final": f"{final}: refused {refusal[1]}"}
            return {"tool": "delegate_to_ouroboros", "arguments": {
                "place_id": place_id, "title": title, "text": letter, "cost_ceiling_usd": 1.0}}
        run_id = runs[-1]
        if expect in text:
            return {"final": f"{final}: {expect} run={run_id}"}
        interactions = _IID_RE.findall(text)
        if interactions and text.rfind('"status": "waiting_on_user"') > text.rfind('"status": "delivered"'):
            return {"tool": "delegate_answer", "arguments": {
                "run_id": run_id, "interaction_id": interactions[-1],
                "answers": [{"question_id": interactions[-1], "free_text": answer}]}}
        return {"tool": "delegate_wait", "arguments": {"run_id": run_id}}

    return step


def ask_then_result(body_text: Callable[[dict], str], *, question: str, answer: str, marker: str,
                    size: int = 100_000, read_path: str = "") -> Callable[[dict], dict]:
    """Receiver: optionally read a synthetic local file, ask once, then return a ``size``-character result."""

    def step(body: dict) -> dict:
        text = body_text(body)
        if read_path and read_path not in text:  # one attempt; its outcome is evidence, not a gate
            return {"tool": "read_file", "arguments": {"path": read_path}}
        if answer not in text:
            return {"tool": "ask_sender", "arguments": {"question": question}}
        return {"final": large_text(marker, size)}

    return step


def ask_and_hold(body_text: Callable[[dict], str], *, question: str) -> Callable[[dict], dict]:
    """Receiver: asks once and keeps the accepted work waiting (Pause/Stop scenarios)."""

    def step(body: dict) -> dict:
        return {"tool": "ask_sender", "arguments": {"question": question}}

    return step


def send_note(body_text: Callable[[dict], str], *, place_id: str, text: str, final: str) -> Callable[[dict], dict]:
    """Sender of a standalone message (message_ouroboros); finishes on the typed receipt or refusal."""

    def step(body: dict) -> dict:
        seen = body_text(body)
        if receipt := _MSG_RE.search(seen):
            return {"final": f"{final}: {receipt[1]}"}
        if refusal := _REFUSAL_RE.search(seen):
            return {"final": f"{final}: refused {refusal[1]}"}
        return {"tool": "message_ouroboros", "arguments": {"place_id": place_id, "text": text}}

    return step


def reply_on(body_text: Callable[[dict], str], *, trigger: str, reply: str) -> Callable[[dict], dict]:
    """A woken focus turn: reply to ``trigger``, otherwise finish silently."""

    def step(body: dict) -> dict:
        if trigger in body_text(body):
            return {"final": reply}
        return {"tool": "finish_task", "arguments": {"action": "finish", "silent": True, "answer": "quiet"}}

    return step


def plain_final(body_text: Callable[[dict], str], *, final: str) -> Callable[[dict], dict]:
    def step(body: dict) -> dict:
        return {"final": final}

    return step


FACTORIES = {
    "assign": assign,
    "ask_then_result": ask_then_result,
    "ask_and_hold": ask_and_hold,
    "send_note": send_note,
    "reply_on": reply_on,
    "plain_final": plain_final,
}
