"""Project already observed Desktop agents facts into tool results and late-answer reports.

Service owns lookups, masking, room checks, wait and outbox transitions. This module takes their results:
it does not inspect a chat, read an outbox or deliver a report.
"""
from __future__ import annotations

import json

from . import common as c
from . import connect
from .store import ACTIVE, WAITING, unproved_reply

LATE_TEXT_MAX = 8000  # the host's report limit
REPLY_PAGE_CHARS = c.MAX_REPLY_CHARS  # one read's share of a kept answer; the answer itself is kept whole
CODEX_QUEUE_STATES = (c.QUEUED_NEXT_TURN, c.QUEUED_HELD, c.SENT_UNCONFIRMED)
STEERED_DETAIL = "Accepted into the ongoing turn; this does not establish that the model read it or owes a separate answer."


def result(status: str, detail: str = "", corr_id: str = "") -> dict:
    out = {"status": status}
    if detail:
        out["detail"] = detail
    if corr_id:
        out["correlation_id"] = corr_id
    return out


def _tool_call(name: str, args: str) -> str:
    """One of this skill's tools, with the callable name the host registered and its arguments."""
    return f"{connect.tool_name(name)}({args})"


def listed_result(result: dict, room: int, program: str, *, workspace_path: str, include_closed: bool,
                  limit: int) -> dict:
    """Fit one adapter's listing into its text budget. Put the continuation before rows that might be cut."""
    sessions, resume, scanned = list(result.pop("sessions", None) or []), result.pop("next", None), result.pop("scanned", 0)
    positions, kept, used = [s.pop("_pos", None) for s in sessions], [], 0
    for session in sessions:
        size = len(json.dumps(session, ensure_ascii=False, default=str))
        if kept and used + size > room:
            break
        kept.append(session)
        used += size
    if len(kept) < len(sessions):
        resume, scanned = positions[len(kept) - 1], 0
    if resume is not None:
        after = json.dumps([program, *resume], ensure_ascii=False, separators=(",", ":"))
        args = [f"program={program!r}", *([f"workspace_path={workspace_path!r}"] if workspace_path else []),
                *(["include_closed=True"] if include_closed else []), f"limit={limit}", f"after={after!r}"]
        result["next"] = {"after": after, "call": _tool_call("desktop_agents_list", ", ".join(args)),
                          **({"note": f"this call read {scanned} chats without finding more of this folder's; "
                                      "older ones may still match"} if scanned else {})}
    result["sessions"] = kept
    return result


def earlier_page(position: int, program: str, session_id: str, correlation_id: str = "") -> dict:
    """The chat's own position, never a kept answer's reply_offset."""
    address = f"correlation_id={correlation_id!r}" if correlation_id else f"program={program!r}, session_id={session_id!r}"
    return {"before": position, "next": _tool_call("desktop_agent_read", f"{address}, before={position}")}


def other_room_correlation(record: dict) -> dict:
    """The state of a letter whose answer belongs elsewhere; never include its text or transcript."""
    return {**{k: record.get(k) for k in ("corr_id", "state", "status", "created_at") if record.get(k)},
            "answer_kept_for": f"the room that sent it ({record.get('room') or 'unknown'})"}


def read_correlation(record: dict, offset: int) -> dict:
    """The kept correlation, already admitted for this room, before the chat's turns."""
    out = {k: record.get(k) for k in (
        "corr_id", "state", "status", "last_error", "at_expiry", "historical_status", "created_at",
        "reply_delivered_at", "delivered_by", "late_delivery", "pointer", "delivered_as", "interrupted",
        "model_default", "delivery") if record.get(k) not in (None, "")}
    if record.get("state") == WAITING or record.get("at_expiry"):  # until when the chat is looked at, or was
        out["watched_until"] = record.get("expires_at")
    if c.cursor_socket(record) and record.get("at_expiry") and (history := c.transport_history(record)):
        out["receipt"] = history
    if record.get("reply_text") not in (None, ""):
        out.update(_reply_page(str(record["reply_text"]), str(record["corr_id"]), offset))
    return out


def _reply_page(text: str, corr_id: str, offset: int) -> dict:
    """One read's share of a kept answer: ``reply_text`` from ``offset``, at most ``REPLY_PAGE_CHARS``; when that is
    not the whole answer, ``reply_part`` says which characters these are, how many the answer has and the call that
    reads on."""
    page = text[offset:offset + REPLY_PAGE_CHARS]
    if len(page) == len(text):
        return {"reply_text": page}
    return {"reply_part": _reply_part(corr_id, offset, offset + len(page), len(text)),
            "reply_text": page}  # the part first: a cut result still says how to read on


def _reply_part(corr_id: str, offset: int, end: int, size: int) -> dict:
    part = {"from": offset, "to": end, "of": size}
    if end < size:
        part["next"] = _tool_call("desktop_agent_read", f"correlation_id='{corr_id}', reply_offset={end}")
    return part


def _report_text(text: str, limit: int, read_call: str) -> tuple[str, int]:
    """The bounded report text and its kept length; any cut points to the complete masked answer."""
    if len(text) <= limit:
        return text, len(text)
    kept = limit
    for _ in range(4):  # how much is cut depends on the length of the disclosure
        tail = (f"\n[cut: {len(text) - kept} more characters of {len(text)}. A reply turn can only finish, so "
                "an ordinary task in the room that sent this letter reads the whole answer in parts with "
                + read_call + "]")
        if kept == limit - len(tail):
            break
        kept = limit - len(tail)
    return text[:kept] + tail, kept


def _missed_timing_wording(record: dict) -> str:
    """Distinguish a confirmed separate input from one not confirmed within the wait."""
    if c.claude_separate_state(record) in ("busy", "running"):
        return "missed requested timing"
    if c.peer_now(record):
        return "take not confirmed within the wait"
    return "deferred; missed requested timing"


def _send_timing_guidance(out: dict, record: dict) -> None:
    """The inline sender's next step. A timed-out observation is no proof of native deferral or non-delivery."""
    separate = c.claude_separate_state(record)
    if separate in ("busy", "running"):
        out["guidance"] = ("Claude Code took this letter as a separate input, not into the turn seen running before "
                           "the send. Report the missed correction; check this reference and do not resend.")
        return
    if out.get("missed_now"):
        if c.peer_now(record):
            out["guidance"] = ("Report that the chat did not confirm taking this letter within the wait. It may still "
                               "take it later; watch this reference and do not resend.")
            return
        out["guidance"] = ("The recipient deferred this letter. Report the missed timing now; observe this "
                           "reference, never resend it.")
    elif separate and separate != "idle":
        out["guidance"] = ("Claude Code took this letter as a separate input. Its state before the send was not "
                           "confirmed, so do not claim it reached an ongoing turn; check this reference and do not resend.")
    elif record.get("delivery") == c.SEND_NOW and (out["status"] == c.SENT_UNCONFIRMED or out["turn_effect"] == "unknown"):
        out["guidance"] = ("Report any time-sensitive correction as unconfirmed now; "
                           "check this reference and do not resend the letter.")


def late_report(record: dict, text: str) -> tuple[dict, int]:
    """The one report for the send result or ``POST /late_result``, and its inline read-on offset."""
    corr_id = str(record["corr_id"])
    label = (f"{c.DISPLAY.get(record.get('program', ''), 'Desktop agent')} chat "
             f"{c.short_id(record.get('session_id', ''))}, answering Ouroboros letter {corr_id}"
             + (f" ({_missed_timing_wording(record)})" if record.get("missed_now") else ""))
    body, kept = _report_text(text, LATE_TEXT_MAX, _tool_call("desktop_agent_read", f"correlation_id='{corr_id}'"))
    return {"report_id": corr_id, "label": label[:240], "text": body}, kept


def answered(record: dict) -> dict:
    """The result of a send whose answer came inside its wait, without the transport's acceptance-time
    detail (beside a proven reply it would still say the take and the answer are unconfirmed). Without
    the host's reference it is the answer's first part (``_reply_page``); with one it is the answer's one
    report, its text once: a longer answer is cut there and ``reply_part`` names the call that reads on
    from the kept one, and ``late_answer`` is never null for an answer that is here."""
    corr_id, reply = str(record["corr_id"]), str(record.get("reply_text") or "")
    if unproved := unproved_reply(record):
        return result(unproved["status"], unproved["last_error"], corr_id)
    out = c.show_placement({**result(c.DELIVERED_REPLIED, corr_id=corr_id), **c.turn_facts(record)},
                           c.missed_now(record))
    if out["turn_effect"] == "separate":
        _send_timing_guidance(out, record)
    if not (record.get("late_report") or record.get("call_ref")):
        return {**out, **_reply_page(reply, corr_id, 0)}
    report, kept = late_report(record, reply)
    if kept < len(reply):
        out["reply_part"] = _reply_part(corr_id, 0, kept, len(reply))
    return {**out, "late_answer": record.get("late_report") or report}


def changed_during_send(corr_id: str, current: dict, receipt: dict, mark: dict, *, missed: bool) -> dict:
    error = current.get("last_error") or ("the letter's record changed while it was being sent; "
                                          "its outcome is not confirmed and nothing was resent")
    out = {**result(str(current.get("status") or c.FAILED), str(error), corr_id), **receipt,
           **c.turn_facts({**current, **receipt}, mark)}
    return c.show_placement(out, missed or c.missed_now(current))


def send_status(corr_id: str, current: dict, program: str, status: str, detail: str, receipt: dict, *, looked: bool,
                has_call_ref: bool) -> dict:
    """Show the letter's observed status, original receipt and any later-answer address after the inline wait."""
    status = str(current.get("status") or status)
    error, took, who = current.get("last_error"), c.letter_taken(current), c.DISPLAY[program]
    if program == "codex" and took and current.get("state") == WAITING and status in CODEX_QUEUE_STATES:
        status = c.DELIVERED_WAITING
        if error == current.get("transport_detail"):
            error = None
    if took and status == c.REPLY_AMBIGUOUS and error:
        error = f"{who} took this letter. {error}"
    if c.cursor_socket(current) and (looked or status != current.get("transport_status")):
        receipt["receipt"] = c.transport_history(current)
        detail = {c.QUEUED_NEXT_TURN: "Cursor now shows the letter in its queue",
                  c.QUEUED_HELD: "Cursor now holds the letter while it waits",
                  c.DELIVERED_WAITING: "Cursor took the letter and no matching answer has arrived"}.get(status, "")
    elif took and program != "cursor" and status != c.DELIVERED_STEERED:
        detail = f"{who} took this letter."
    if status == c.DELIVERED_STEERED:
        detail = STEERED_DETAIL
    out = c.show_placement({**result(status, str(error or detail), corr_id), **receipt, **c.turn_facts(current)},
                           c.missed_now(current))
    _send_timing_guidance(out, current)
    if program == "cursor" and (reason := (current.get("pre_send_watermark") or {}).get("why")):
        out["observed_why"] = reason
    if current.get("state") in ACTIVE:
        out["note"] = ("A later answer comes back to this work through the host, if it still reads (else to a "
                       "local reply turn in this room)" if has_call_ref else "A later answer is kept for this room")
        out["note"] += "; " + _tool_call("desktop_agent_read", f"correlation_id='{corr_id}'") + " shows it."
        out["watched_until"] = current.get("expires_at")  # the last look at the chat happens then
    return out
