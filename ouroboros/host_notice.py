"""A host notice: one phrase, its next step and its details (DESIGN principle 7 and "Chat authorship and System rows").

A producer of an owner-facing System row whose facts are raw (an exception, a code, a path, a worker slot, a commit)
writes the row's ``text`` as one phrase in owner words, what happened, with no pictograph and nothing raw, and stamps
one typed ``notice`` beside it in the row's ``progress_meta`` (``fields``):

* ``code`` — the notice's stable code;
* ``step`` — the owner's next step, a key of ``STEPS``: a control or a place in the interface (a host that has scheduled the
  retry itself says so instead); absent when there is none;
* ``details`` — the raw facts, behind Details for the owner and beside the phrase for the mind;
* ``instruction`` — one line the owner acts on, as written: the exact command a step sends him to (a Git command);
* ``template`` and ``values`` — only for a phrase that carries variable or authored words (a count, a name, the
  mind's own note): the constant English with ``{name}`` slots, and the words that fill them (``phrase``). The
  template is what gets translated; the values are inserted as they were written, never translated.

The row keeps it through persistence, history and live delivery (``message_ingress``, ``gateway.history``); the window
draws it as it is, and a row without one (older history) keeps the display table ``web/modules/host_notice_text.js``.
Telegram and Copy take one line from ``notice_line``, which sends it and reads it alike (``view``); Telegram, which has
no Details, says a notice's ``instruction`` under that line, and never its details (``with_instruction``). The mind
reads the step and the details beside the phrase (``mind_text``). Words stay
the producer's: this module holds the steps, the one closed vocabulary every notice shares, and none of the phrases.
A phrase the translation memory lacks is offered to the generator only when its row is sent, in that install's data
root; a read never writes and never wakes it.
"""

from __future__ import annotations

import logging
import pathlib
import threading
from typing import Any, Dict, Mapping, Optional, Tuple

log = logging.getLogger(__name__)

# The owner's next steps, one sentence each, said after the phrase. The translation generator fills them by code
# (``ui_translation`` catalog ``notice.step``); a step uses the displayed name of a control or destination. A row
# whose host has scheduled its own retry gets a ``retry_self`` step with the first producer that schedules one.
STEPS: Dict[str, str] = {
    "restart": "Restart Ouroboros to recover.",
    "send_after_restart": "Send it again after Restart.",
    "raise_total_budget": "Raise Total budget in Dashboard → Costs.",
    "choose_reviewer": "Run /review with a row this install can pay: any enabled row in Settings → Agents, or the Main model.",
    "evolution_start": "/evolve start resumes it.",
    "press_again": "You can press it again.",
    "try_again": "You can try it again.",
    "review_again": "Start a fresh review of this skill before you enable it or grant it access.",
    "reply_to_revert": "Reply if you want it reverted.",
    "reopen_project": "A message from you in this room or a new task reopens it.",
    "inspect_task": "Open the task's details before you start another run.",
    "open_calls": ("Calls (beta) in Extensions › Skills shows the selected model's window and lets you choose another "
                   "voice engine."),
    "larger_window": ("Choose a model with a larger window and send the request again: in the app, the model button under "
                      "the message box sets it for this chat, and Settings › Models sets the default for chats that "
                      "follow Main."),
    "retry_main_window": ("If this chat follows Main and the model supports that size, set Context window in "
                          "Settings › Models › Main, then send the request again. If the model cannot support that size, "
                          "choose one with a larger window."),
    "retry_local_context": ("If the local model supports that size, set Context length in Settings › Models › Local model "
                            "and restart it, then send the request again. Otherwise, choose a model with a larger window."),
    "retry_ollama_window": ("If this chat follows Main and the model supports that size, set Context window in Settings › "
                            "Models › Main and send the request again; Ollama may reload the model and use more memory. "
                            "Otherwise, choose a model with a larger window."),
    "required_book": ("Choose a route with a larger window, change the Context mode, or start a new task without this "
                      "requirement."),
    "restore_kept_changes": "Put your local changes back with the Git command that comes with this message.",
    "inspect_then_restore_kept_changes": ("The automatic restore was interrupted: check the current files first, then put "
                                          "your local changes back with the Git command that comes with this message."),
    "update_ouroboros": ("Update Ouroboros to a newer version in Dashboard → Updates; where it runs from a container "
                         "image, deploy a newer image."),
    "deploy_newer_ouroboros": "Ask the administrator of this deployment for a newer version of Ouroboros.",
    "restore_saved_queue": ("With Ouroboros stopped, restore the task queue from a working backup and keep the current "
                            "file. Some work may not return."),
    "check_api_connection": ("Check this key's balance, permissions, or endpoint in Settings → Accounts and keys "
                             "(or your provider dashboard)."),
    "contact_org_admin_key": ("This key is managed by your organization; contact your administrator to check its "
                              "balance or permissions."),
}
_STEP_CODE = "code:notice.step."
_MISSES: Dict[str, set] = {}
_MISSES_CAP = 2_000  # one process's memory of offered phrases per language; the generator's own queue is bounded too
_MISSES_LOCK = threading.Lock()


class _Slots(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def notice(code: str, *, step: str = "", details: Any = "", instruction: Any = "", template: str = "",
           values: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """A row's ``notice``: the code, the step when there is one, the raw details when there are any, the owner's
    instruction on one line, and a variable phrase's template with its values. An unknown step is a producer defect,
    refused here rather than drawn as words nobody wrote."""
    if step and step not in STEPS:
        raise ValueError(f"unknown host notice step {step!r}")
    made: Dict[str, Any] = {"code": str(code)}
    if step:
        made["step"] = step
    if raw := str(details or "").strip():
        made["details"] = raw
    if line := " ".join(str(instruction or "").split()):
        made["instruction"] = line
    if template:
        made.update(template=str(template), values={str(k): str(v) for k, v in (values or {}).items()})
    return made


def fields(code: str, **kwargs: Any) -> Dict[str, Any]:
    """``{"notice": notice(...)}``, merged into a row's ``progress_meta``."""
    return {"notice": notice(code, **kwargs)}


def phrase(code: str, template: str, *, step: str = "", details: Any = "", **values: Any) -> Tuple[str, Dict[str, Any]]:
    """A phrase with variable or authored words: ``(text, fields)``, the row's English text with the values in place
    and its notice carrying the template (translated) and the values (never translated)."""
    text = str(template).format_map(_Slots({k: str(v) for k, v in values.items()}))
    return text, fields(code, step=step, details=details, template=template, values=values)


def notice_meta(meta: Optional[Mapping[str, Any]], code: str, **kwargs: Any) -> Dict[str, Any]:
    """A row's ``progress_meta`` with the notice merged in."""
    return {**(meta or {}), **fields(code, **kwargs)}


def with_notice(kwargs: Mapping[str, Any], code: str, **notice_kwargs: Any) -> Dict[str, Any]:
    """A send's keyword arguments (a correlation's ``progress_meta`` among them) with the notice merged in."""
    return {**kwargs, "progress_meta": notice_meta(kwargs.get("progress_meta"), code, **notice_kwargs)}


def carried(kwargs: Mapping[str, Any], said: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A send's keyword arguments with a ready notice (``said``, a refusal's or a phrase's fields) merged into their
    ``progress_meta``; unchanged when there is none."""
    if not (said and isinstance(said.get("notice"), Mapping)):
        return dict(kwargs)
    return {**kwargs, "progress_meta": {**(kwargs.get("progress_meta") or {}), "notice": dict(said["notice"])}}


def notice_of(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The row's typed notice, or ``{}`` for every row written without one."""
    notice = row.get("notice") if isinstance(row, Mapping) else None
    return dict(notice) if isinstance(notice, Mapping) and str(notice.get("code") or "") else {}


def stored(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The notice a row persists: its code, step, details, instruction and a variable phrase's template and values,
    never the line a reader was sent."""
    notice = notice_of(row)
    kept: Dict[str, Any] = {key: str(notice[key]) for key in ("code", "step", "details", "instruction", "template")
                            if notice.get(key)}
    if kept.get("template") and isinstance(notice.get("values"), Mapping):
        kept["values"] = {str(k): str(v) for k, v in notice["values"].items()}
    return kept


def mind_text(row: Mapping[str, Any]) -> str:
    """What the mind reads beside a notice row's phrase: its step, instruction and details, in English
    (BIBLE P1: the raw text an older row carried in its words stays in view)."""
    notice = notice_of(row)
    step = STEPS.get(str(notice.get("step") or ""), "")
    return (
        (f"\n[Step: {step}]" if step else "")
        + (f"\n[Instruction: {notice['instruction']}]" if notice.get("instruction") else "")
        + (f"\n[Details: {notice['details']}]" if notice.get("details") else "")
    )


def notice_line(row: Mapping[str, Any], lang: Optional[str] = None, *, drive_root: Optional[pathlib.Path] = None,
                record_misses: bool = False) -> str:
    """Telegram's and Copy's one line of a host row in the install's language (``line_parts`` joined)."""
    return " ".join(part for part in line_parts(row, lang, drive_root=drive_root, record_misses=record_misses) if part)


def line_parts(row: Mapping[str, Any], lang: Optional[str] = None, *, drive_root: Optional[pathlib.Path] = None,
               record_misses: bool = False) -> Tuple[str, str]:
    """``(phrase, step)`` of a host row's one line in the install's language: its phrase, then its step, each part
    translated before they are joined, on one language: while the phrase has no translation the step stays English.
    The phrase is a host sentence, translated by its exact text for a notice row and for the technical pause notice
    (the one row Telegram translated so before notices), or by its template with the values put back as written;
    every other row keeps its text. A string the memory lacks stays English; ``record_misses`` (a send, never a read)
    offers it to the generator in ``drive_root``."""
    from ouroboros import i18n_memory as memory
    from ouroboros.ui_language import is_english, normalize_language_tag

    tag = normalize_language_tag(memory.current_language() if lang is None else lang) or ""
    english = not tag or is_english(tag)
    text = str(row.get("text") if row.get("text") is not None else row.get("content") or "").strip()
    notice = notice_of(row)
    pause = (row.get("system_type") == "task_pause_notice" and row.get("role") == "system"
             and row.get("pause_reason") == "authority")
    said = english or not text  # the phrase is in the install's language (or there is none)
    if (notice or pause) and not said:
        template = str(notice.get("template") or "")
        values = notice.get("values") if isinstance(notice.get("values"), Mapping) else {}
        key = template or text
        found = memory.tr(key, tag, drive_root=drive_root)
        if found is None:
            if record_misses:
                _miss(key, tag, {"source": key, "role": "host-text"}, drive_root)
        else:
            text = memory.fmt(template, dict(values), tag, drive_root=drive_root) if template else found
            said = True
    step = str(notice.get("step") or "")
    if step not in STEPS:
        return text, ""
    words = STEPS[step] if english or not said else memory.tr(_STEP_CODE + step, tag, STEPS[step], drive_root=drive_root)
    return text, str(words)


def with_instruction(row: Mapping[str, Any], line: str) -> str:
    """The text a reader without Details (Telegram) sends for a host row: its one line, then the notice's typed
    ``instruction`` after one blank line, as written; the line alone for every other row (its details stay behind
    Details in the window)."""
    instruction = str(notice_of(row).get("instruction") or "").strip()
    return f"{line}\n\n{instruction}" if line and instruction else line


def view(row: Mapping[str, Any], *, drive_root: Optional[pathlib.Path] = None, record_misses: bool = False,
         lang: Optional[str] = None) -> Dict[str, Any]:
    """The notice a reader is sent with a row (its live frame, a history read): the stored fields plus ``line``, the
    assembled phrase and step in the install's language, and ``phrase``, that line's phrase alone (a reader that sets
    the step under the phrase). ``{}`` for a row without a notice. Only the send passes ``record_misses``; a read
    (history, search, an operation) neither writes nor wakes the generator."""
    notice = notice_of(row)
    if not notice:
        return {}
    try:
        parts = line_parts(row, lang, drive_root=drive_root, record_misses=record_misses)
    except Exception:  # a translation fault never holds the row: the English it was written in stays its line
        log.debug("host notice line not assembled; the stored words stand", exc_info=True)
        parts = line_parts(row, "")
    notice["line"], notice["phrase"] = " ".join(part for part in parts if part), parts[0]
    return {"notice": notice}


def step_catalog() -> Dict[str, str]:
    """The steps for the translation generator (``ui_translation._core_catalogs``)."""
    return dict(STEPS)


def _miss(key: str, tag: str, context: Dict[str, Any], drive_root: Optional[pathlib.Path]) -> None:
    """Offer a phrase the memory lacks, once per process and language while the generator's queue holds it; a refusal
    (a full queue, a failed write) clears the mark so a later send offers it again."""
    with _MISSES_LOCK:
        seen = _MISSES.setdefault(tag, set())
        if key in seen:
            return
        if len(seen) >= _MISSES_CAP:
            seen.clear()
        seen.add(key)
    accepted = False
    try:
        from ouroboros import i18n_memory as memory
        from ouroboros.config import DATA_DIR
        from ouroboros.ui_translation import on_language_event

        root = pathlib.Path(drive_root if drive_root is not None else DATA_DIR)
        accepted = bool(memory.record_missing(root, tag, [{"key": key, "context": context}])["accepted"])
        if accepted:
            on_language_event("missing", root, tag)
    except Exception:
        log.debug("host notice: translation miss not recorded", exc_info=True)
    if not accepted:
        with _MISSES_LOCK:
            _MISSES.get(tag, set()).discard(key)


# --- standalone System rows & lossless machine-repeat coalescing ------------------------------

# Signed/authored System rows whose words belong to their author/signer and never coalesce.
SIGNED_HOST_TYPES = frozenset({"reminder", "safety_notice", "skill_notice", "project_notice"})


def project_notice_skill(row: Mapping[str, Any]) -> str:
    """Issuer from the Project notice writer's row stamp, never the displayed words."""
    return (str(row.get("source") or "").strip() if row.get("direction") == "system" and row.get("type") == "project_notice"
            and str(row.get("client_message_id") or "").startswith("project-notice:") else "")


def project_notice_receipt(skill: str) -> str:
    return f"Notice · {skill}"


def project_notice_words(row: Mapping[str, Any]) -> str:
    """The program's exact words. Only the earlier draft stored them after its receipt in ``text``."""
    if "agent_note_text" in row:
        body = row["agent_note_text"]
        return body if isinstance(body, str) else ""
    receipt, separator, words = str(row.get("text") or "").partition("\n")
    return words if separator and receipt == project_notice_receipt(project_notice_skill(row)) else ""


def project_notice_display(row: Mapping[str, Any]) -> str:
    """The ordinary signed System bubble (not the canonical text old readers see); empty for other rows."""
    if not (skill := project_notice_skill(row)):
        return ""
    receipt = project_notice_receipt(skill)
    return f"{receipt}\n{body}" if (body := project_notice_words(row)) else receipt


# System/host row types that already have a dedicated task, card, portal, quiz or transport carrier.
_NON_STANDALONE_HOST_TYPES = frozenset({
    "task_summary", "project_completion_summary", "project_started", "project_handoff",
    "project_question_pointer", "relay_entry", "routing_options", "origin_omission",
    "quiz_answer", "quiz_closed", "presence_delivery", "cancel_receipt", "custody_notice",
    "acceptance_late_settlement", "call_open",
})


# Standalone conversation System rows whose ``task_id`` names their subject (never a task card).
_SUBJECT_TASK_HOST_TYPES = frozenset({
    "terminal_incident", "task_not_started", "task_start_unconfirmed", "steer_not_delivered",
})


def standalone_host_row(row: Mapping[str, Any], author: Mapping[str, Any]) -> bool:
    """Whether a chat row is a standalone host System notice shown in the conversation feed.

    Shared SSOT across ``dialogue_provenance.row_class`` (room/other-room memory views) and
    ``consciousness_wake._row_kind`` so unknown future standalone host types default to visible
    without hardcoding a per-type allowlist.
    """
    if author.get("kind") != "host":
        return False
    kind = str(row.get("type") or row.get("system_type") or "")
    if kind in _NON_STANDALONE_HOST_TYPES or author.get("type") == "call_open" or author.get("via") == "secret_request":
        return False
    from ouroboros.subagent_messages import is_conversation_card_content

    if is_conversation_card_content(row, kind) or row.get("card_row") is True:
        return False
    task = str(row.get("root_task_id") or row.get("task_id") or "").strip()
    if task and kind not in _SUBJECT_TASK_HOST_TYPES:
        return False
    if "text_chars" in row:
        return bool(int(row.get("text_chars") or 0) or row.get("notice") or kind in _SUBJECT_TASK_HOST_TYPES)
    return bool(str(row.get("text") or row.get("content") or "").strip() or notice_of(row) or kind in _SUBJECT_TASK_HOST_TYPES)


def is_coalescible_machine_notice(row: Mapping[str, Any], author: Mapping[str, Any]) -> bool:
    """Strict eligibility for lossless repeat coalescing: pure machine host notices only.

    Human/owner/Ouroboros/child/agent rows, signed words (reminder/safety/skill), untyped
    legacy prose, and templated phrases carrying authored values are never coalesced.
    """
    if not standalone_host_row(row, author):
        return False
    kind = str(row.get("type") or row.get("system_type") or "")
    if kind in SIGNED_HOST_TYPES:
        return False
    notice = notice_of(row)
    if not notice or notice.get("template") or notice.get("values"):
        return False
    return True


def machine_notice_payload_key(row: Mapping[str, Any]) -> str:
    """Canonical SHA-256 over the full stored row minus occurrence ``ts`` (type, text, Details, instruction, etc.)."""
    import hashlib
    import json

    canonical = {str(k): v for k, v in row.items() if k != "ts"}
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8", errors="surrogatepass")).hexdigest()


def coalesce_room_host_items(
    pairs: list[tuple[str, Dict[str, Any]]],
    texts: Mapping[str, Dict[str, Any]],
) -> list[Dict[str, Any]]:
    """Collapse non-adjacent identical machine host notices within one open room, anchored at newest.

    Preserves all non-coalescible rows verbatim in place. For any group with N > 1 occurrences,
    only the newest occurrence is emitted (keeping its own ``pos``/``address``/``ts`` so read
    accounting credits only the shown representative). ``positions`` keeps the occurrences' ordinals and
    ``stored_bounds`` encloses them by physical coordinate for a reader, irrespective of the display order.
    """
    groups: Dict[str, list[int]] = {}
    for idx, (row_sha, item) in enumerate(pairs):
        if item.get("kind") != "host" or item.get("again"):
            continue
        raw = texts.get(row_sha)
        if not isinstance(raw, Mapping) or not is_coalescible_machine_notice(raw, {"kind": "host"}):
            continue
        groups.setdefault(machine_notice_payload_key(raw), []).append(idx)

    skip: set[int] = set()
    anchor_meta: Dict[int, list[int]] = {}
    for indices in groups.values():
        if len(indices) > 1:
            skip.update(indices[:-1])
            anchor_meta[indices[-1]] = indices

    out: list[Dict[str, Any]] = []
    for idx, (_row_sha, item) in enumerate(pairs):
        if idx in skip:
            continue
        if idx in anchor_meta:
            members = [pairs[i][1] for i in anchor_meta[idx]]
            reordered = any("reader_rank" in member for member in members)

            def rank(member):
                return member.get("reader_rank", member["pos"])

            first, last = min(members, key=rank), max(members, key=rank)
            positions = tuple(member["pos"] for member in members)
            a, b = (first, last) if reordered else (members[0], members[-1])
            first_ts = str(a.get("ts") or "time not recorded")
            last_ts = str(b.get("ts") or "time not recorded")
            note = (
                f"\n  [Repeated ×{len(members)}, {first_ts} → {last_ts}; "
                f"first {a['address']} .. last {b['address']}; interleaved rows remain in place]"
            )
            item = {
                **item,
                "line": item["line"] + note,
                "first": first["address"],
                "first_ts": str(first.get("ts") or ""),
                "first_pos": min(positions),
                "last": last["address"],
                "last_ts": str(last.get("ts") or ""),
                "last_pos": max(positions),
                "stored_bounds": (first["address"], last["address"]),
                **({"stored_rank": [rank(first), rank(last)]} if reordered else {}),
                "positions": positions,
                "occurrences": len(members),
            }
        out.append(item)
    return out


def coalesce_wake_host_events(
    events: tuple[tuple[str, Optional[int], str], ...],
    host_rows: Mapping[int, Mapping[str, Any]],
) -> list[tuple[str, Optional[int], str]]:
    """Collapse identical machine ``host_notice`` occurrences in one wake's display, anchored at newest."""
    from ouroboros.chat_chain import format_address, row_address

    groups: Dict[Tuple[str, str], list[int]] = {}
    for idx, (kind, offset, _line) in enumerate(events):
        if kind != "host_notice" or offset is None:
            continue
        raw = host_rows.get(offset)
        if not isinstance(raw, Mapping) or not is_coalescible_machine_notice(raw, {"kind": "host"}):
            continue
        key = (str(raw.get("chat_id") or ""), machine_notice_payload_key(raw))
        groups.setdefault(key, []).append(idx)

    skip: set[int] = set()
    anchor_meta: Dict[int, list[int]] = {}
    for indices in groups.values():
        if len(indices) > 1:
            skip.update(indices[:-1])
            anchor_meta[indices[-1]] = indices

    out: list[tuple[str, Optional[int], str]] = []
    for idx, (kind, offset, line) in enumerate(events):
        if idx in skip:
            continue
        if idx in anchor_meta:
            first_row = host_rows[events[anchor_meta[idx][0]][1]]  # type: ignore[index]
            last_row = host_rows[events[anchor_meta[idx][-1]][1]]  # type: ignore[index]
            first_ts = str(first_row.get("ts") or "time not recorded")
            last_ts = str(last_row.get("ts") or "time not recorded")
            first_addr = format_address(row_address(first_row))
            last_addr = format_address(row_address(last_row))
            line = (
                f"{line}\n  [Repeated ×{len(anchor_meta[idx])} in this wake window, {first_ts} → {last_ts}; "
                f"first {first_addr} .. last {last_addr}]"
            )
        out.append((kind, offset, line))
    return out
