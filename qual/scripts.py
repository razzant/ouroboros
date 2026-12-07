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

Run 11 lesson (review/FIX-REPORT-9.md): a result larger than the tool-result budget arrives as a bounded preview
(``delegate_output._preview_payload``: ``output_delivery.complete`` false, ``inline_is_preview`` true) with the whole
payload staged on the sender (``output_delivery.artifact``: its ``chars`` and ``sha256``) and the documented way to read
it (``output_delivery.read_next``: ``read_file`` over that artifact, advancing within a long line by ``start_char``).
s2's sender stopped at the preview, so its judge could only read the product's counts. ``assign`` now reads the staged
payload whole through ``read_next`` (``full_result``), checks it against the artifact's own length and SHA-256, and
ends with the length and SHA-256 of the receiver's text it holds (``primary_output``), so the judge compares the
received text exactly with what the receiver produced.

Round 13 (s8): ``transient_refusal``, ``letters``, ``delivered_marked`` and ``run_ids`` serve ``side.py``'s gate and
``/calls``.

Round 14 (R12): the sender keeps the run id its delegation was accepted under (the receipt's, the first run id this
conversation is shown) and never takes a later one for it. Its final names that run (``run=``), the run id at the top
of the delivered result it read (``result_run=``) and the one inside the payload whose text it reports
(``payload_run=``), so the judge binds the received text to the accepted delegation: a result of another run, read
whole and consistent with its own artifact, no longer passes. ``delivery_ids`` and ``opening`` let ``/calls`` count
deliveries over every request of a conversation, not only its last one. ``assign(retry_transient=n)`` serves the fresh
exchange that proves a channel's return: a "channel down now" refusal (nothing sent) is retried up to n times.

Synthetic data only: every marker below is invented for the qualification.
"""
from __future__ import annotations

import hashlib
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

# read_file's view (core_file_tools._render_line_slice): one header line naming the window ("lines S–E of T") and,
# for a cursor or a cut, "(from char K of this window[, N chars; next start_char=M])"; then one row per source line,
# "{number:>6}\t" followed by that line with its own line end (the renderer's splitlines boundaries).
_VIEW_RE = re.compile("# [^\n]*? " + chr(0x2014) + r" lines (\d+)" + chr(0x2013) + r"(\d+) of (\d+)"
                      r"(?: \(from char (\d+) of this window(?:, (\d+) chars; next start_char=(\d+))?\))?\n")
_ROW_RE = re.compile(r" *(\d+)\t")
_LINE_END_RE = re.compile("[\n\r\x0b\x0c\x1c\x1d\x1e\x85" + chr(0x2028) + chr(0x2029) + "]")
_FULL_CHUNK = 12_000  # source characters per read of the staged payload (read_file max_chars)
_FULL_READS = 40  # reads of one staged payload before the step gives up with a final that says so
TRANSIENT_REFUSALS = ("channel_unavailable", "peer_unreachable")  # nothing sent: the channel is down now


def large_text(marker: str, size: int) -> str:
    """A deterministic synthetic result of exactly ``size`` characters starting with ``marker``."""
    head = f"{marker}\n"
    body = "".join(f"line {i:06d} synthetic qualification payload\n" for i in range(size // 40 + 2))
    return (head + body)[:size]


def text_facts(text) -> str:
    """``full_chars=<n> full_sha256=<hex>`` of a text (UTF-8), the words the s2 judge compares exactly."""
    if not isinstance(text, str):
        return "full_chars=-1 full_sha256=none"
    return f"full_chars={len(text)} full_sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}"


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


def _newest_delivered(body: dict) -> str:
    """The newest result delivered to this conversation in message order: a tool result or a slept wait's output."""
    for message in reversed(body.get("messages") or []):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            return _content(message)
        if message.get("role") == "user":
            outputs = _WAIT_OUTPUT_RE.findall(_content(message))
            if outputs:
                return outputs[-1]
    return ""


def transient_refusal(body: dict) -> str:
    """s8: the code when the newest result delivered to this conversation says the channel is down NOW and nothing
    was sent (``channel_unavailable``, ``peer_unreachable``), or that the run cannot be observed for now
    (``observation_pending``); else ``""``. ``side.py``'s gate then gives the stub a model's thinking time before
    its next call, so a scripted sender does not spend its step budget in seconds while the Linux side restarts."""
    newest = _newest_delivered(body)
    code = refusal(newest)
    if code in TRANSIENT_REFUSALS:
        return code
    return "observation_pending" if '"status": "observation_pending"' in newest else ""


def letters(body: dict) -> list:
    """s8: the heads of the letters this conversation sent (``delegate_to_ouroboros`` text): they name the sender's
    own conversation even when another conversation's host notice quotes its tag."""
    return [str(args.get("text") or "")[:200] for name, args in own_calls(body) if name == "delegate_to_ouroboros"]


def delivered_marked(body: dict, mark: str) -> int:
    """s8: how many results delivered to this conversation (``delivered_texts``) carry ``mark``, a result that
    arrived twice counting twice. The sender's own reads of a staged payload (``read_view``) are not deliveries."""
    return sum(1 for text in delivered_texts(body) if mark in text and not _VIEW_RE.search(text))


def delivery_ids(body: dict, mark: str) -> list:
    """s8: one id per result delivered to this request that carries ``mark`` (the same results ``delivered_marked``
    counts): a tool result by its ``tool_call_id`` (the stub numbers its calls per side, so the same result shown
    again in a later request keeps its id, and a second delivery has another), a slept wait's output by the SHA-256 of
    its text, numbered by occurrence within this request. The coordinator unites them over every request of one
    conversation, so a delivery that a later compaction dropped still counts."""
    ids: list = []
    seen: dict = {}

    def add(key: str) -> None:
        seen[key] = seen.get(key, 0) + 1
        ids.append(key if seen[key] == 1 else f"{key}#{seen[key]}")

    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            text = _content(message)
            if mark in text and not _VIEW_RE.search(text):
                call_id = str(message.get("tool_call_id") or "")
                add(f"tool:{call_id}" if call_id else
                    f"tool-sha:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")
        elif message.get("role") == "user":
            for output in _WAIT_OUTPUT_RE.findall(_content(message)):
                if mark in output and not _VIEW_RE.search(output):
                    add(f"wait-sha:{hashlib.sha256(output.encode('utf-8')).hexdigest()[:16]}")
    return ids


def opening(body: dict, chars: int = 400) -> str:
    """s8: the head of this conversation's user messages (its task first): it names the sender's conversation by its
    assignment tag even in a request whose own letter (``letters``) a compaction dropped."""
    return task_text(body)[:chars]


def run_ids(body: dict) -> list:
    """s8: the distinct delegated run ids this conversation was shown (tool results and slept-wait outputs), oldest
    first: one letter's work is one run, so a second id is a second run of the same work."""
    return list(dict.fromkeys(_RUN_RE.findall("\n".join(delivered_texts(body)))))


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


# -- the whole result behind a bounded preview (run 11) -----------------------------------------------------------
def json_after(text: str, key: str):
    """The JSON value right after the first ``"key":`` in ``text`` (``raw_decode``, so whatever surrounds the payload,
    a host notice or a settlement block, does not matter); ``None`` when absent or unparseable."""
    at = text.find(f'"{key}":')
    if at < 0:
        return None
    pos = at + len(key) + 3
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    try:
        return json.JSONDecoder().raw_decode(text, pos)[0]
    except ValueError:
        return None


def primary_text(value):
    """The receiver's text in a payload's ``primary_output``: a string, or a mapping's ``text``; else ``None``."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("text"), str):
        return value["text"]
    return None


def read_view(text: str, name: str = ""):
    """One ``read_file`` view in a delivered text: its header facts and the source characters of its rows (the row
    numbers stripped, each row's own line end kept), or ``None`` when the text holds no view of a file whose path ends
    in ``name``. Rows are parsed from the header on, one line end at a time, and must number consecutively; whatever
    follows the last row (a note the loop might add) is counted in ``trailing``, never taken as source."""
    m = _VIEW_RE.search(text)
    if not m or (name and name not in m.group(0)):
        return None
    cut = m.group(5) is not None
    rows, pos, number, first = [], m.end(), None, None
    while pos < len(text):
        row = _ROW_RE.match(text, pos)
        if not row or (number is not None and int(row.group(1)) != number + 1):
            break
        number = int(row.group(1))
        first = number if first is None else first
        pos = row.end()
        end = _LINE_END_RE.search(text, pos)
        if end is None:
            rows.append(text[pos:])
            pos = len(text)
            break
        stop = end.end() + (1 if end.group(0) == "\r" and text.startswith("\n", end.end()) else 0)
        rows.append(text[pos:stop])
        pos = stop
    return {"start": int(m.group(1)), "end": int(m.group(2)), "total": int(m.group(3)),
            "offset": int(m.group(4) or 0), "chars": int(m.group(5)) if cut else None,
            "next": int(m.group(6)) if cut else None, "first_row": first, "source": "".join(rows),
            "trailing": len(text) - pos}


def full_result(artifact: dict, views: dict) -> dict:
    """Walk the staged payload from its first character over the views read so far (``{(start_line, start_char):
    view}``): ``{"next": {...}}`` names the first piece not yet read; ``{"text", "artifact_sha_ok"}`` when every
    character is covered contiguously; ``{"error": why}`` when a view breaks the walk. A cut view contributes exactly
    the characters its header declares and must name the next cursor right after them; the last window's final view
    contributes the file's remaining characters (``artifact.chars`` minus those read)."""
    chars, sha = artifact.get("chars"), artifact.get("sha256")
    if type(chars) is not int or chars < 0 or not isinstance(sha, str) or not sha:
        return {"error": "artifact_facts_missing"}
    line, pos, pieces, covered = 1, 0, [], 0
    for _ in range(_FULL_READS + 2):
        view = views.get((line, pos))
        if view is None:
            return {"next": {"start_line": line, "start_char": pos}}
        source = view["source"]
        if view["chars"] is not None:
            if view["chars"] <= 0 or len(source) < view["chars"] or view["next"] != pos + view["chars"]:
                return {"error": f"view_short line={line} char={pos} rows={len(source)} declared={view['chars']} "
                                 f"next={view['next']}"}
            pieces.append(source[:view["chars"]])
            covered, pos = covered + view["chars"], view["next"]
            continue
        if view["end"] >= view["total"]:
            need = chars - covered
            if need < 0 or len(source) < need:
                return {"error": f"view_short line={line} char={pos} rows={len(source)} remaining={need}"}
            whole = "".join(pieces) + source[:need]
            ok = len(whole) == chars and hashlib.sha256(whole.encode("utf-8")).hexdigest() == sha
            return {"text": whole, "artifact_sha_ok": ok}
        pieces.append(source)
        covered, line, pos = covered + len(source), view["end"] + 1, 0
    return {"error": "too_many_pieces"}


def result_run(text: str) -> str:
    """The run id at the top of a delivered result (a terminal payload or its bounded preview: ``run_id`` is its second
    key): the first JSON object in the text, whatever host text trails it, else the first ``"run_id":`` in it;
    ``""`` when there is none."""
    decoder, at = json.JSONDecoder(), text.find("{")
    for _ in range(20):
        if at < 0:
            break
        try:
            value = decoder.raw_decode(text, at)[0]
        except ValueError:
            at = text.find("{", at + 1)
            continue
        if isinstance(value, dict) and isinstance(value.get("run_id"), str):
            return value["run_id"]
        break
    rid = json_after(text, "run_id")
    return rid if isinstance(rid, str) else ""


def _found(text: str) -> dict:
    """What one delivered text says about the result it carries: the product's counts, its ``output_delivery``, the
    run id it names and, when the delivery says the inline payload is whole (or there is none), the receiver's text
    inline."""
    delivery = json_after(text, "output_delivery")
    delivery = delivery if isinstance(delivery, dict) else None
    inline = None
    if delivery is None or delivery.get("complete") is True:
        inline = primary_text(json_after(text, "primary_output"))
    return {"summary": _delivery(text), "delivery": delivery, "inline": inline, "run": result_run(text)}


def assign(body_text: Callable[[dict], str], *, place_id: str, letter: str, answer: str, expect: str,
           final: str, title: str = "qual assignment", retry_transient: int = 0) -> Callable[[dict], dict]:
    """Sender: delegate_to_ouroboros once, answer each question it is shown (``asked``) with ``answer``, finish when
    ``expect`` arrives in a tool result or a slept wait's output (``delivered_texts``). An empty ``answer`` holds: the
    question stays unanswered and the step keeps waiting (S5 keeps accepted work waiting that way). A refusal before a
    run exists ends the turn with its code, the newest one; with ``retry_transient`` (a fresh exchange after a
    restart, round 14) a refusal that says the channel is down now and nothing was sent (``TRANSIENT_REFUSALS``) is
    answered by delegating again, at most that many times, as a model would after the stub's patience.

    When the result arrives (run 11): a whole inline payload ends the turn with its text's facts (``via=inline``); a
    bounded preview is read whole first through its ``read_next`` (``via=read_next``, ``full_result``), and the final
    says whether the staged bytes match the artifact's own SHA-256 and the facts of the receiver's text they hold. A
    preview without ``read_next`` ends with ``unrecoverable``. Views read, the result found and the accepted run id are
    kept in the step (one step serves one task's conversation), so a later request whose older messages were
    compacted, the delegation's own result among them, still finishes the walk and never delegates again.

    The accepted run (round 14) is the first run id this conversation is shown, its receipt's; a later id never
    replaces it, and it is the one waited on and answered. Of the delivered results carrying ``expect`` (never a
    ``read_file`` view) the one naming the accepted run is taken, else the first. The final names the accepted run
    (``run=``), the run id at the top of that result (``result_run=``) and the one inside the payload whose text it
    reports (``payload_run=``: the inline payload's, or the staged payload's own ``run_id``); ``none`` when absent."""
    views: dict = {}
    memo: dict = {"run": "", "found": None}

    def full(run_id: str, found: dict, body: dict, results: list, calls: list) -> dict:
        summary = f"{final}: {expect} run={run_id} result_run={found['run'] or 'none'} {found['summary']}"
        if found["inline"] is not None:
            return {"final": f"{summary} via=inline {text_facts(found['inline'])} payload_run={found['run'] or 'none'}"}
        delivery = found["delivery"] or {}
        read_next, artifact = delivery.get("read_next"), delivery.get("artifact")
        if not isinstance(read_next, dict) or not read_next.get("path") or not isinstance(artifact, dict):
            return {"final": f"{summary} via=none {text_facts(None)} payload_run=none unrecoverable "
                             f"({_head(delivery.get('note'), 160)})"}
        path = str(read_next["path"])
        name = re.split(r"[\\/]", path)[-1]
        for text in tool_texts(body):
            view = read_view(text, name)
            if view is not None:
                views.setdefault((path, view["start"], view["offset"]), view)
        state = full_result(artifact, {(line, pos): view for (owner, line, pos), view in views.items() if owner == path})
        reads = sum(1 for tool, _ in calls if tool == "read_file")
        if "error" in state:
            return {"final": f"{summary} via=read_next {text_facts(None)} payload_run=none {state['error']} "
                             f"read_calls={reads}"}
        if "next" in state:
            want = state["next"]
            last = calls[-1] if calls else ("", {})
            if last[0] == "read_file" and last[1].get("path") == path and \
                    last[1].get("start_line") == want["start_line"] and last[1].get("start_char") == want["start_char"]:
                return {"final": f"{summary} via=read_next {text_facts(None)} payload_run=none read_stuck "
                                 f"line={want['start_line']} char={want['start_char']} "
                                 f"({_head(results[-1] if results else '', 200)}) read_calls={reads}"}
            if reads >= _FULL_READS:
                return {"final": f"{summary} via=read_next {text_facts(None)} payload_run=none read_cap "
                                 f"read_calls={reads}"}
            return {"tool": "read_file", "arguments": {
                "root": str(read_next.get("root") or "artifact_store"), "path": path,
                "start_line": want["start_line"], "max_lines": int(read_next.get("max_lines") or 2000),
                "start_char": want["start_char"], "max_chars": _FULL_CHUNK}}
        try:
            payload = json.loads(state["text"])
        except ValueError:
            payload = None
        text = primary_text(payload.get("primary_output")) if isinstance(payload, dict) else None
        inner = payload.get("run_id") if isinstance(payload, dict) else None
        return {"final": f"{summary} via=read_next artifact_sha_ok={state['artifact_sha_ok']} "
                         f"artifact_chars={artifact.get('chars')} {text_facts(text)} "
                         f"payload_run={inner if isinstance(inner, str) and inner else 'none'} read_calls={reads}"}

    def step(body: dict) -> dict:
        results, calls = tool_texts(body), own_calls(body)
        if len(calls) >= _STEP_CAP:
            return {"final": f"{final}: step cap after {len(calls)} calls ({_head(results[-1] if results else '')})"}
        if not memo["run"]:
            shown = _RUN_RE.findall("\n".join(results))
            memo["run"] = shown[0] if shown else ""
        run_id = memo["run"]
        if not run_id:
            delegate = {"tool": "delegate_to_ouroboros", "arguments": {
                "place_id": place_id, "title": title, "text": letter, "cost_ceiling_usd": 1.0}}
            codes = [code for text in results if (code := refusal(text))]
            sent = sum(1 for name, _ in calls if name == "delegate_to_ouroboros")
            if codes:
                if codes[-1] in TRANSIENT_REFUSALS and sent <= int(retry_transient or 0):
                    return delegate
                return {"final": f"{final}: refused {codes[-1]}"}
            if sent:
                return {"final": f"{final}: no run id ({_head(results[-1] if results else '')})"}
            return delegate
        if memo["found"] is None:
            candidates = [text for text in delivered_texts(body) if expect in text and not _VIEW_RE.search(text)]
            if candidates:
                own = [text for text in candidates if result_run(text) == run_id]
                memo["found"] = _found((own or candidates)[0])
        if memo["found"] is not None:
            return full(run_id, memo["found"], body, results, calls)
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
