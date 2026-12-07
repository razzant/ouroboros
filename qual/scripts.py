"""Named model-step scripts for the keyless stub on each side of the qualification pair.

Both sides import this module; the coordinator selects scripts by name with JSON arguments
(``side.py`` POST /script). Each factory returns ONE step callable; ``side.py`` repeats it, either alone or
behind a router that picks the step by a tag in the conversation's task text (``route``), so a script set for one
task never answers another task's turns on the same side (run 4: the S5 note script took over the S5 sender).
A step reads the request body and returns ``{"tool": name, "arguments": {...}}`` or ``{"final": text}`` — the same
contract as T4/S45.

Run 4 lessons this module encodes (review/FIX-REPORT-5.md):
- The product's refusals are ``delegate_shared._fail`` payloads: ``"status": "refused"`` with the code under
  ``"reason"`` and, for a receiver's refusal, ``"refusal_code"``. There is no ``"code"`` key.
- ``harness.body_text`` joins every message, the system prompt included, and never the tool-call arguments. So an
  expected word is looked for only in tool results, and "did I already call X" is read from the assistant's own
  tool calls, never from whether a path or word appears in the text.

Run 5 lesson (review/FIX-REPORT-7.md): a question that lands while the sender sleeps in ``delegate_wait`` wakes it
with a user notice (``Delegated question observation`` naming ``pending_interaction_ids``), and a later
``delegate_wait`` shows that already-shown question as ``"waiting_on_user": true`` beside ``pending_interactions``,
never again as ``"status": "waiting_on_user"``. ``asked`` reads all three forms.

Run 7 lesson (review/FIX-REPORT-8.md): a ``delegate_wait`` that sleeps answers its tool call with ``sleep_armed``
and delivers its output later in ONE user-role host notice (``native_task_wait.notice``: "The delegate_wait you
chose answers here", the output between ``[BEGIN_TASK_WAIT_OUTPUT]`` and ``[END_TASK_WAIT_OUTPUT]``). That output
carries a question (``"status": "waiting_on_user"``) or the run's result. The notice also marks the question as shown,
so a second ``delegate_wait`` parks on it: s2 and s6 slept an hour after the step missed this fourth form. ``asked``
and ``assign`` read it; nothing outside the markers counts.

Synthetic data only: every marker below is invented for the qualification.
"""
from __future__ import annotations

import json
import re
from typing import Callable

_RUN_RE = re.compile(r'"run_id": "([0-9a-f]{32})"')
_IID_RE = re.compile(r'"interaction_id": "([^"]+)"')
_NOTICE_IDS_RE = re.compile(r'"pending_interaction_ids": \[([^\]]*)\]')
_QUOTED_RE = re.compile(r'"([^"]+)"')
_WAITING = ('"status": "waiting_on_user"', '"waiting_on_user": true')
_MSG_RE = re.compile(r'"status": "(?:received|queued)"[^}]*"letter_id": "(msg-[0-9a-f]{32})"')
_REFUSED_RE = re.compile(r'"status": "refused"')
_CODE_RE = re.compile(r'"(refusal_code|reason)": "([a-z][a-z0-9_]*)"')
_TOTAL_RE = re.compile(r'"total_chars": (\d+)')
_COMPLETE_RE = re.compile(r'"complete": (true|false)')
_WAIT_OUTPUT_RE = re.compile(r"\[BEGIN_TASK_WAIT_OUTPUT\]\n?(.*?)\n?\[END_TASK_WAIT_OUTPUT\]", re.S)
_STEP_CAP = 60  # own tool calls per conversation before a step gives up with a final that says so


def large_text(marker: str, size: int) -> str:
    """A deterministic synthetic result of exactly ``size`` characters starting with ``marker``."""
    head = f"{marker}\n"
    body = "".join(f"line {i:06d} synthetic qualification payload\n" for i in range(size // 40 + 2))
    return (head + body)[:size]


def _content(message) -> str:
    """The text of one message, by the harness's own rule (``harness.message_text``)."""
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text") or "") for block in content if isinstance(block, dict))
    return ""


def tool_texts(body: dict) -> list:
    """Tool results of this conversation, oldest first."""
    return [_content(m) for m in (body.get("messages") or []) if isinstance(m, dict) and m.get("role") == "tool"]


def wait_outputs(body: dict) -> list:
    """Outputs of slept waits, oldest first: the text between ``[BEGIN_TASK_WAIT_OUTPUT]`` and
    ``[END_TASK_WAIT_OUTPUT]`` in user-role host notices (run 7)."""
    out: list = []
    for message in body.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "user":
            out += _WAIT_OUTPUT_RE.findall(_content(message))
    return out


def delivered_texts(body: dict) -> list:
    """Everything the product delivered to this conversation as a result: tool results, then slept-wait outputs."""
    return tool_texts(body) + wait_outputs(body)


def own_calls(body: dict) -> list:
    """``(name, arguments)`` of every tool call the assistant already made in this conversation, oldest first."""
    calls = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            fn = (call or {}).get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (TypeError, ValueError):
                args = {}
            calls.append((str(fn.get("name") or ""), args if isinstance(args, dict) else {}))
    return calls


def task_text(body: dict) -> str:
    """The conversation's user messages: the task description (or the letter on a receiving side) and its wakes.
    Never the system prompt or tool results, which may quote other tasks' tags."""
    return "\n".join(_content(m) for m in (body.get("messages") or [])
                     if isinstance(m, dict) and m.get("role") == "user")


def refusal(text: str) -> str:
    """The typed code of a product refusal in one tool result: a receiver's ``refusal_code``, else ``reason``."""
    if not _REFUSED_RE.search(text):
        return ""
    codes: dict = {}
    for key, code in _CODE_RE.findall(text):
        codes.setdefault(key, code)
    return codes.get("refusal_code") or codes.get("reason") or "unknown"


def asked(body: dict) -> list:
    """Interaction ids of the questions this conversation was shown, oldest first, each once: a tool result that waits
    on a question (``"status": "waiting_on_user"``, news, or ``"waiting_on_user": true`` beside
    ``pending_interactions``, a question already shown), a woken turn's ``Delegated question observation`` notice
    (``pending_interaction_ids``) and a slept wait's output in its host notice, between the markers, in either
    waiting form (run 7)."""
    ids: list = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        text = _content(message)
        if message.get("role") == "tool" and any(form in text for form in _WAITING):
            ids += _IID_RE.findall(text)
        elif message.get("role") == "user":
            if "Delegated question observation" in text:
                for group in _NOTICE_IDS_RE.findall(text):
                    ids += _QUOTED_RE.findall(group)
            for output in _WAIT_OUTPUT_RE.findall(text):
                if any(form in output for form in _WAITING):
                    ids += _IID_RE.findall(output)
    return list(dict.fromkeys(ids))


def recent_messages(body: dict, count: int = 4, chars: int = 4000) -> list:
    """The conversation's last ``count`` messages as ``[role, text cut to chars, tool calls made]`` (transcripts:
    a saved text keeps only its head and tail, and tool results and wake notices sit between them)."""
    out = []
    for message in (body.get("messages") or [])[-count:]:
        if isinstance(message, dict):
            names = [str(((call or {}).get("function") or {}).get("name") or "") for call in message.get("tool_calls") or []]
            out.append([str(message.get("role") or ""), _content(message)[:chars], names])
    return out


def _head(text: str, n: int = 240) -> str:
    return " ".join(str(text or "").split())[:n]


def _delivery(text: str) -> str:
    """What the product reported about the delivered result in the tool result that carried it."""
    total, complete = _TOTAL_RE.search(text), _COMPLETE_RE.search(text)
    return (f"total_chars={total[1] if total else '?'} complete={complete[1] if complete else '?'} "
            f"inline_chars={len(text)}")


def assign(body_text: Callable[[dict], str], *, place_id: str, letter: str, answer: str, expect: str,
           final: str, title: str = "qual assignment") -> Callable[[dict], dict]:
    """Sender: delegate_to_ouroboros once, answer each question it is shown (``asked``) with ``answer``, finish when
    ``expect`` arrives in a tool result or a slept wait's output (``delivered_texts``). An empty ``answer`` holds: the
    question stays unanswered and the step keeps waiting (S5 keeps accepted work waiting that way). A refusal before a
    run exists ends the turn with its code."""

    def step(body: dict) -> dict:
        results, calls = tool_texts(body), own_calls(body)
        joined = "\n".join(results)
        if len(calls) >= _STEP_CAP:
            return {"final": f"{final}: step cap after {len(calls)} calls ({_head(results[-1] if results else '')})"}
        runs = _RUN_RE.findall(joined)
        if not runs:
            for text in results:
                if code := refusal(text):
                    return {"final": f"{final}: refused {code}"}
            if any(name == "delegate_to_ouroboros" for name, _ in calls):
                return {"final": f"{final}: no run id ({_head(results[-1] if results else '')})"}
            return {"tool": "delegate_to_ouroboros", "arguments": {
                "place_id": place_id, "title": title, "text": letter, "cost_ceiling_usd": 1.0}}
        run_id = runs[-1]
        for text in delivered_texts(body):
            if expect in text:
                return {"final": f"{final}: {expect} run={run_id} {_delivery(text)}"}
        answered = {str(args.get("interaction_id") or "") for name, args in calls if name == "delegate_answer"}
        open_iids = [iid for iid in asked(body) if iid not in answered]
        if open_iids and answer:
            return {"tool": "delegate_answer", "arguments": {
                "run_id": run_id, "interaction_id": open_iids[-1],
                "answers": [{"question_id": open_iids[-1], "free_text": answer}]}}
        # delegate_wait answers at once while the run waits on a question this side answered (or whose answer was
        # refused, or that it holds): three such immediate returns in a row end the turn instead of spinning.
        tail = results[-3:]
        if len(tail) == 3 and all(any(form in t for form in _WAITING) for t in tail) and \
                all(name == "delegate_wait" for name, _ in calls[-3:]):
            why = "holding the question" if not answer else "after an answer"
            return {"final": f"{final}: still waiting_on_user {why} ({_head(tail[-1])})"}
        return {"tool": "delegate_wait", "arguments": {"run_id": run_id}}

    return step


def ask_then_result(body_text: Callable[[dict], str], *, question: str, answer: str, marker: str,
                    size: int = 100_000, read_path: str = "") -> Callable[[dict], dict]:
    """Receiver: optionally read a synthetic local file once, ask, then return a ``size``-character result."""

    def step(body: dict) -> dict:
        names = [name for name, _ in own_calls(body)]
        if read_path and "read_file" not in names:  # one attempt; its outcome is evidence, not a gate
            return {"tool": "read_file", "arguments": {"path": read_path}}
        if answer in body_text(body):
            return {"final": large_text(marker, size)}
        if names.count("ask_sender") < 3:
            return {"tool": "ask_sender", "arguments": {"question": question}}
        return {"final": f"{marker}-NO-ANSWER after {names.count('ask_sender')} questions"}

    return step


def ask_and_hold(body_text: Callable[[dict], str], *, question: str) -> Callable[[dict], dict]:
    """Receiver: asks and keeps the accepted work waiting (Pause/Stop scenarios). ``ask_sender`` makes the task
    wait after the call; a refused question does not wait, so three refusals in a row end the turn instead."""

    def step(body: dict) -> dict:
        results = tool_texts(body)
        if len(results) >= 3 and all("ASK_SENDER_NOT_SENT" in t for t in results[-3:]):
            return {"final": f"S5-HOLD-ENDED: question refused three times ({_head(results[-1])})"}
        return {"tool": "ask_sender", "arguments": {"question": question}}

    return step


def send_note(body_text: Callable[[dict], str], *, place_id: str, text: str, final: str) -> Callable[[dict], dict]:
    """Sender of a standalone message (message_ouroboros), sent once; finishes on the typed receipt or refusal."""

    def step(body: dict) -> dict:
        results = tool_texts(body)
        for seen in results:
            if receipt := _MSG_RE.search(seen):
                return {"final": f"{final}: {receipt[1]}"}
            if code := refusal(seen):
                return {"final": f"{final}: refused {code}"}
        if any(name == "message_ouroboros" for name, _ in own_calls(body)):
            return {"final": f"{final}: unclassified ({_head(results[-1] if results else '')})"}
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


def route(routes: list, fallback: Callable[[dict], dict] | None = None) -> Callable[[dict], dict]:
    """One step that hands each conversation to the step whose tag appears in its user messages (first match in
    ``routes`` order; tags are unique bracketed words such as ``[S5]`` and ``[S5-NOTE]``)."""

    def step(body: dict) -> dict:
        text = task_text(body)
        for tag, inner in routes:
            if tag in text:
                return inner(body)
        if fallback is not None:
            return fallback(body)
        return {"final": f"qual: no script route for this turn ({_head(text, 120)})"}

    return step


FACTORIES = {
    "assign": assign,
    "ask_then_result": ask_then_result,
    "ask_and_hold": ask_and_hold,
    "send_note": send_note,
    "reply_on": reply_on,
    "plain_final": plain_final,
}
