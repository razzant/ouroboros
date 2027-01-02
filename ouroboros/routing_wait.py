"""Durable routing receipts: the reads and the bounded waits (SSOT for the tool layer AND the gateway).

One reading of a routed act's recorded outcome serves everyone (#198): the task-result
``promotion_admission`` record of a start and the exact chat-annotation receipt of any
other act. The routing picker's HTTP dispatcher and a move wait on it for a short bound,
custody reads it with no wait, and the model's own queued notes and starts are read at
its next boundaries until each is told once (``append_sent_acts``). Root-parameterized:
the gateway process never imports the tool registry for it.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict

log = logging.getLogger(__name__)

PROMOTE_CONFIRM_POLL_SEC = 0.05


def routing_contract_for_turn(*, source_lane: str, source_chat_id: int | None = None,
                              live_roots_gap: str = "") -> dict:
    """The turn's stable routing vocabulary, independent of routing observations or receipts."""
    return {
        "llm_first": True,
        "source_lane": source_lane,
        **({"source_chat_id": source_chat_id} if source_chat_id is not None else {}),
        "valid_actions": ["answer_inline", "tell_task", "start_task", "move_to_project", "continue_task"],
        **({"live_roots_unavailable": live_roots_gap} if live_roots_gap else {}),
    }


def is_own_admission_stub(result: Any, routing_token: str) -> bool:
    """The admission gates' form: a stub is read around ONLY by the token that wrote
    it. No token is no claim, so a tokenless admission meets any stub as a row that
    owns the id (``is_emitted_admission_stub`` without a token is for readers)."""
    token = str(routing_token or "").strip()
    return bool(token) and is_emitted_admission_stub(result, token)

def _confirm_wait_sec(timeout_sec: float | None) -> float:
    """The one bound of both confirmation waits (``runtime_limits``), read at the
    wait itself so this routing leaf keeps no import-time edge into the limits."""
    if timeout_sec is not None:
        return max(0.0, float(timeout_sec))
    from ouroboros.runtime_limits import get_promote_confirm_wait_sec

    return get_promote_confirm_wait_sec()

# The promote's OWN pre-receipt, written at emit into the task-result record it
# reserves: the request exists and durably says so, while the supervisor alone
# still grants the positive `scheduled` authority. `emitted` is therefore never a
# settled admission for the waiter, and never an owner of the id for the three
# admission gates (`is_emitted_admission_stub`).
PROMOTION_ADMISSION_EMITTED = "emitted"


def is_emitted_admission_stub(result: Any, routing_token: str = "") -> bool:
    """Whether ``result`` is ONLY a promote's emitted stub - optionally of this
    exact routing token, which is how an admission recognises its own pre-receipt
    instead of reading it as another task already owning the id."""
    if not isinstance(result, dict):
        return False
    admission = result.get("promotion_admission")
    token = str(routing_token or "").strip()
    return bool(
        isinstance(admission, dict)
        and str(admission.get("status") or "") == PROMOTION_ADMISSION_EMITTED
        and str(result.get("status") or "") == "requested"
        and (not token or str(admission.get("routing_token") or "") == token)
    )


_FILE_ROW_FIELDS = ("ordinal", "status", "reason", "label")


def admitted_files(result: Dict[str, Any]) -> Dict[str, Any]:
    """The files an admitted start recorded, from the task result already read: the inline rows its admission wrote
    (a long list is cut to a preview), how many files it declared (its intent's own list counts, whether or not any
    outcome was recorded), and the descriptor of the complete list when it saved one. Only each row's outcome (ordinal, status, reason, label) is kept, never a path."""
    contract = result.get("task_contract") if isinstance(result.get("task_contract"), dict) else {}
    listed = result.get("attachment_manifest") or contract.get("attachment_manifest")
    rows = [{key: row[key] for key in _FILE_ROW_FIELDS if key in row}
            for row in (listed if isinstance(listed, list) else []) if isinstance(row, dict)]
    ref = contract.get("attachment_manifest_ref")
    ref = ref if isinstance(ref, dict) else {}
    count, asked = ref.get("count"), (result.get("promotion_intent") or {}).get("attachment_uploads")
    return {"attachment_manifest": rows, "attachment_declared": max(
                len(rows), count if type(count) is int else 0, len(asked) if isinstance(asked, list) else 0),
            **({"attachment_manifest_ref": ref} if ref else {})}


def complete_admitted_files(root: Path, task_id: str, receipt: Dict[str, Any]) -> list:
    """The rows of an admitted start that declared more files than its inline view holds, read once from the
    descriptor its admission saved (verified by size and digest; ``resolve_attachment_manifest`` reaches a forked
    drive's retained source from the canonical root); the inline rows when it cannot be read. Nothing is read for a
    start whose inline rows are all it declared."""
    inline = list(receipt.get("attachment_manifest") or [])
    ref, declared = receipt.get("attachment_manifest_ref"), receipt.get("attachment_declared")
    if not isinstance(ref, dict) or type(declared) is not int or declared <= len(inline):
        return inline
    from ouroboros.artifacts import resolve_attachment_manifest

    try:
        return [{key: row[key] for key in _FILE_ROW_FIELDS if key in row}
                for row in resolve_attachment_manifest(root, task_id, {"attachment_manifest_ref": ref})]
    except Exception:
        log.debug("complete attachment manifest of %s not readable", task_id, exc_info=True)
        return inline


def wait_for_promotion_admission(
    root: Path,
    task_id: str,
    routing_token: str,
    *,
    client_message_id: str = "",
    timeout_sec: float | None = None,
    poll_sec: float = PROMOTE_CONFIRM_POLL_SEC,
    after: Dict[str, Any] | None = None,
    source_chat_id: int | None = None,
    source_row_address: str = "",
    observe_stop: bool = False,
) -> Dict[str, Any]:
    """Wait for matching-token admission in the canonical task-result SSOT. A timeout carries
    the wait it measured (``waited_sec``, monotonic): reads can overrun the configured bound.
    A start that is queued, whatever its receipt line did, also carries the files admission recorded (``admitted_files``).

    ``after`` (a picker's claim fields, on the claim's source): the negative fallback reads only a
    receipt in order after that claim (``_receipt_after``), since a refusal of the same derived token
    written before it answered an earlier dispatch; ``{}`` once another act follows the claim. The
    task-result admission stays first: it is final for its token. Only the model's observers ask for a terminal
    Stop while admission is still open. It proves neither a queue publication nor a refusal."""
    from ouroboros.task_results import load_task_result

    act = {"client_message_id": str(client_message_id or ""), "routing_token": routing_token,
           "source_chat_id": source_chat_id, "source_row_address": source_row_address}
    started = time.monotonic()
    deadline = started + _confirm_wait_sec(timeout_sec)
    while True:
        result = load_task_result(root, task_id) or {}
        admission = result.get("promotion_admission")
        if (
            isinstance(admission, dict)
            and str(admission.get("routing_token") or "") == routing_token
        ):
            status = str(admission.get("status") or "")
            if (observe_stop and routing_token and status == PROMOTION_ADMISSION_EMITTED
                    and result.get("status") == "cancelled"):
                return {"status": "unconfirmed", "task_status": "cancelled"}
            if status in {"scheduled", "rejected", "unconfirmed", "not_started"}:
                # The EFFECTIVE destination rides back with the receipt. The
                # admission handler re-resolves an implicit promote's project
                # under the claim lock, so the project the caller ASKED for and
                # the one the task landed in can differ; a caller that reports
                # its own argument names a room the work is not in.
                return {
                    **admission,
                    "task_status": str(result.get("status") or ""),
                    "effective_project_id": str(admission.get("project_id", result.get("project_id")) or ""),
                    "asked_project_id": str((result.get("promotion_intent") or {}).get("project_id") or ""),
                    **(admitted_files(result) if status == "scheduled"
                       or admission.get("queue_snapshot_persisted") is True else {}),
                }
        # A duplicate id must never overwrite the existing task_result merely
        # to report the loser.  The exact-token chat annotation is therefore a
        # negative-only fallback; positive scheduling authority stays solely in
        # the task-result admission record.
        if str(client_message_id or "").strip():
            from ouroboros.project_dialogue import chat_annotation_receipt

            receipt = chat_annotation_receipt(
                root, str(client_message_id), routing_token
            ) if after is None else _receipt_after(root, act, after)
            if receipt is False:
                return {}
            if str(receipt.get("status") or "") in {
                "needs_manual_target",
                "rejected",
                "unconfirmed",
            }:
                return receipt
        if time.monotonic() >= deadline:
            return {"status": "unconfirmed", "reason": "confirmation_timeout",
                    "waited_sec": round(time.monotonic() - started, 1)}
        time.sleep(poll_sec)


def started_work(ctx: Any, handoff: Any) -> str:
    """The separate work a turn's saved start names; ``""`` for none, and for a queued one whose own record already
    shows its refusal, by one read (a record not read refuses nothing)."""
    handoff = handoff if isinstance(handoff, dict) else {}
    task_id, status = str(handoff.get("task_id") or ""), str(handoff.get("status") or "")
    if status != "queued":
        return task_id if status == "scheduled" else ""  # a turn saved before starts were answered at once
    from ouroboros.tool_access_paths import canonical_data_root

    try:
        seen = wait_for_promotion_admission(canonical_data_root(ctx), task_id, str(handoff.get("routing_token") or ""),
                                            timeout_sec=0)
    except Exception:
        log.debug("the queued start %s was not read", task_id, exc_info=True)
        return task_id
    return "" if seen.get("status") in {"rejected", "needs_manual_target", "not_started"} else task_id


def relay_receipt_scope(event: Dict[str, Any]) -> dict:
    """The primary quote's own room and physical address, to read the same act after a timeout or restart."""
    if (str(event.get("type") or "") != "steer_task" or not event.get("relay_id") or event.get("owner_source")
            or event.get("chat_id") is None):
        return {}
    room = int(event["chat_id"])
    scope = {"source_chat_id": room}
    from ouroboros.owner_relay import quote_receipt_address
    for quote in event.get("quotes") or []:
        source = quote.get("source") or {}
        if str(source.get("chat_id")) == str(room) and source.get("client_message_id") == event.get("client_message_id"):
            if address := quote_receipt_address(source, quote.get("owner_row") or {}):
                scope["source_row_address"] = address
            break
    return scope


def recorded_act_receipt(root: Path, act: Dict[str, Any]) -> Dict[str, Any]:
    """One recorded act's latest receipt row, read by its exact token: in the room its record names
    (``source_chat_id``: a note's relay, ``relay_receipt_scope``), else by its id alone, as a record made before
    records named a room reads it; between two rooms that read names neither."""
    from ouroboros.project_dialogue import chat_annotation_receipt

    room = act.get("source_chat_id")
    scope = {"source_chat_id": room} if type(room) is int else {}
    if scope and act.get("source_row_address"):
        scope["source_row_address"] = act["source_row_address"]
    return chat_annotation_receipt(root, str(act.get("client_message_id") or ""), str(act.get("routing_token") or ""),
                                   **scope)


def _receipt_after(root: Path, act: Dict[str, Any], claim: Dict[str, Any]) -> Any:
    """``act``'s receipt only once it follows ``claim``, the exact row that dispatched it (its one-time ``claim_id``
    included, ``""`` for a row written before claims had one), on the claim's source: a receipt of the same derived
    token written before the claim is an earlier dispatch's outcome. ``{}`` while the claim is still the newest act;
    False once another act follows it, so the caller reads back the card's state."""
    from ouroboros.chat_annotations import latest_picker_annotation

    room, newest, prior = latest_picker_annotation(root, act["client_message_id"], claim["routing_token"])

    def exact(row):
        return (room == act["source_chat_id"] and row.get("source_row_address") == act["source_row_address"]
                and all(row.get(key, "") == value for key, value in claim.items()))

    if exact(newest):
        return {}
    return newest if exact(prior) and newest.get("routing_token") == act["routing_token"] else False


def wait_for_routing_annotation(
    root: Path,
    client_message_id: str,
    routing_token: str,
    *,
    timeout_sec: float | None = None,
    poll_sec: float = PROMOTE_CONFIRM_POLL_SEC,
    source_chat_id: int | None = None,
    source_row_address: str = "",
    after: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Wait for an exact existing chat-annotation receipt (manual/steer). ``source_chat_id``: the room of the
    message the act keys its receipt on, when the waiter knows it (an act quoting two rooms' same-id messages).

    ``rejected`` is a SETTLED outcome exactly like ``needs_manual_target``, and is
    accepted as one — the cancel-pending refusal (``supervisor/steering.py``) is
    the producer that writes it. While the accept-set omitted it, a refusal the
    supervisor had already written durably was polled until the deadline and then
    reported as ``confirmation_timeout``: the caller was told delivery COULD NOT BE
    CONFIRMED when the host had confirmed the opposite, and the model was invited
    to retry a steer the host will refuse again. The timeout keeps its one
    meaning: no matching receipt exists yet.

    ``after`` (a picker's claim fields) reads the receipt in order after that claim (``_receipt_after``) and
    returns ``{}`` once another act follows the claim.
    """
    if not str(client_message_id or "").strip():
        return {"status": "unconfirmed", "reason": "client_message_id_missing"}
    act = {"client_message_id": client_message_id, "routing_token": routing_token,
           "source_chat_id": source_chat_id, "source_row_address": source_row_address}
    deadline = time.monotonic() + _confirm_wait_sec(timeout_sec)
    while True:
        receipt = recorded_act_receipt(root, act) if after is None else _receipt_after(root, act, after)
        if receipt is False:
            return {}
        status = str(receipt.get("status") or "")
        if status in {"delivered", "read", "needs_manual_target", "rejected", "unconfirmed"}:
            return receipt
        if time.monotonic() >= deadline:
            return {"status": "unconfirmed", "reason": "confirmation_timeout"}
        time.sleep(poll_sec)


# A promote and a route mint a root: their positive outcome is the canonical admission.
ADMISSION_ROUTING_ACTIONS = frozenset({"promote_chat_to_task", "route_to_project"})


def _settled_act(root: Path, client_message_id: str, row: Dict[str, Any]) -> Dict[str, Any]:
    """The recorded outcome behind one act's row: a promote or route reads ``scheduled`` only from its admission,
    read exactly as its own waiter reads it (one pass, no wait; the annotation is the negative-only fallback), so no
    reader states an admission the waiter cannot confirm. Any other act's receipt is its annotation."""
    return wait_for_promotion_admission(
        root, str(row.get("target") or ""), str(row.get("routing_token") or ""),
        client_message_id=client_message_id, timeout_sec=0, observe_stop=True,
    ) if str(row.get("action") or "") in ADMISSION_ROUTING_ACTIONS else row


def routing_act_fields(row: Dict[str, Any], settled: Dict[str, Any]) -> Dict[str, Any]:
    """One recorded routing act as every reader shows it: the decision turn's startup
    receipts and the live observer (``append_routing_receipts``). ``settled``: its outcome (``_settled_act``).
    The saved queue proves admission independently of the receipt under the message. A refusal keeps its code;
    a manifest says how many files were not attached.
    """
    status, reason = str(settled.get("status") or "unconfirmed"), str(settled.get("reason") or "")
    start = str(row.get("action") or "") in ADMISSION_ROUTING_ACTIONS
    queued = start and status == "unconfirmed" and settled.get("queue_snapshot_persisted") is True
    manifest = row.get("attachment_manifest") if isinstance(row.get("attachment_manifest"), list) else []
    rejected = sum(1 for item in manifest if isinstance(item, dict) and item.get("status") == "rejected")
    return {
        "action": str(row.get("action") or ""), "target": str(row.get("target") or ""),
        "target_label": str(row.get("target_label") or ""),
        "status": "scheduled" if queued else status, "ts": str(row.get("ts") or settled.get("confirmed_at") or ""),
        **({"routing_receipt_status": settled.get("routing_receipt_status") or "unconfirmed"} if queued else {}),
        **({"task_status": "cancelled"} if start and settled.get("task_status") == "cancelled" else {}),
        "project_id": str(row.get("project_id") or ""),
        **({"retry_available": True} if settled.get("retry_available") is True else {}),
        **({"reason": reason} if reason and status in {"rejected", "needs_manual_target"} else {}),
        **({"files_not_attached": rejected} if rejected else {}),
    }


def _landed_start_facts(root: Path, task_id: str, settled: Dict[str, Any]) -> Dict[str, Any]:
    """What the answer of a start could not know while it was queued: the Project it landed in when that is not the
    one it asked for, every file admission did not stage with its reason, how many have no outcome that could be read,
    and how its source was attached."""
    facts: Dict[str, Any] = {}
    project = str(settled.get("effective_project_id") or "")
    if project and project != settled.get("asked_project_id"):
        from ouroboros.projects_registry import get_project

        name = str((get_project(root, project) or {}).get("name") or "").strip()
        facts["landed_in"] = f"'{name}' ({project})" if name and name != project else f"'{project}'"
    rows = complete_admitted_files(root, task_id, settled)
    missing = [f"{row.get('label') or 'attachment'} ({row.get('reason') or 'staging_failed'})"
               for row in rows if row.get("status") != "staged"]
    unread = int(settled.get("attachment_declared") or 0) - len(rows)
    return {**facts, **({"files_not_staged": missing} if missing else {}), **({"files_unread": unread} if unread > 0 else {}),
            **({"source_note": settled["source_note"]} if settled.get("source_note") else {})}


def message_routing_acts(root: Path, sources: list, *, placement_gaps=None, skip=frozenset()) -> list:
    """Confirmed message identities -> their latest receipt per act, in journal order; ``skip``: tokens another row tells.
    A legacy delivery with no room can name a row only when the chat history identifies it uniquely.
    """
    from ouroboros.chat_annotations import message_receipts
    receipts = message_receipts(root, sources, placement_gaps=placement_gaps)
    return [routing_act_fields(row, _settled_act(root, message, row)) for message, row in receipts
            if str(row.get("routing_token") or "") not in skip]


def routing_act_lines(acts: Any) -> list:
    """One line per act (``routing_act_fields``), oldest first: the observer's row and the
    facts it compares against render the same way."""
    def where(act: Dict[str, Any]) -> str:
        label, target = str(act.get("target_label") or ""), str(act.get("target") or "")
        return f"{label} ({target})" if label and target and label != target else (label or target or "no target")

    def note(act: Dict[str, Any]) -> str:
        return "".join((f" ({act['reason']})" if act.get("reason") else "",
                        ", task cancelled" if act.get("task_status") == "cancelled" else "",
                        f" in project {act['landed_in']}" if act.get("landed_in") else "",
                        f" ({act['source_note']})" if act.get("source_note") else "",
                        ", get_task_result says how to ask again" if act.get("retry_available") else "",
                        f", files not staged: {'; '.join(act['files_not_staged'])}" if act.get("files_not_staged") else
                        f", {act['files_not_attached']} file(s) not attached" if act.get("files_not_attached") else "",
                        f", no outcome read for {act['files_unread']} file(s): see the new work's own input manifest"
                        if act.get("files_unread") else ""))

    return [f"- {act.get('action') or '?'} → {where(act)}: {act.get('status') or 'unknown'}{note(act)}, "
            f"recorded {act.get('ts') or '?'}"
            + (", owner receipt unconfirmed" if act.get("routing_receipt_status") in {"failed", "unconfirmed"} else "")
            for act in sorted(acts, key=lambda row: str(row.get("ts") or ""))]


SENT_ACTS_HEADER = "[SENT_ACTS]"


def append_sent_acts(root: Path, messages: list, ctx: Any) -> bool:
    """Tell this work once what became of each act it queued (``control_events.send_act``, read by its exact token even
    where no owner message carries it). A letter tells a refusal or a held outcome. Until a start settles, a later
    queue publication can still replace its unsent letter with a confirmed landing here."""
    told = []
    for ref in getattr(ctx, "unconfirmed_routing_acts", None) or []:
        if not isinstance(ref, dict) or ref.get("told"):
            continue
        message = str(ref.get("client_message_id") or "")
        try:
            row = {**ref, **(recorded_act_receipt(root, ref) if message else {})}  # a note's, in the room it named
            settled = _settled_act(root, message, row)
            if not settled.get("status") or settled.get("reason") == "confirmation_timeout":
                continue  # nothing recorded yet: it is still queued
            act = routing_act_fields(row, settled)
            if act["status"] == "scheduled":
                act.update(_landed_start_facts(root, act["target"], settled))
            elif act["action"] == "ensure_project_scope" and row.get("project_chat_id"):  # as its placement recorded it
                act["landed_in"] = f"room:{row['project_chat_id']}"
        except Exception:
            log.debug("a sent act's receipt was not read at this boundary", exc_info=True)
            continue
        stopped = act.get("task_status") == "cancelled"
        if (act["action"] in ADMISSION_ROUTING_ACTIONS and act["status"] == "unconfirmed"
                and not stopped and not settled.get("reconciled_at") and not settled.get("confirmed_at")):
            continue  # a provisional annotation alone cannot retire this start
        if (act["status"] in {"scheduled", "delivered", "read"} or stopped
                or not (ref.get("letter") or settled.get("letter"))):
            told.append(act)
        ref["told"] = True
    if told:
        messages.append({"role": "user", "content": "\n".join([
            f"{SENT_ACTS_HEADER} What became of acts this work queued, from the routing rail's receipts, each told once:",
            *routing_act_lines(told)])})
    return bool(told)


ROUTING_RECEIPTS_HEADER = "[ROUTING_RECEIPTS]"


def append_routing_receipts(ctx: Any) -> bool:
    """Show the model, at this boundary, what it has not read yet of the routing rail, in the projection every reader
    shares (``routing_act_fields``): the landings of its own acts, once each (``append_sent_acts``), and for a root the
    acts recorded for the owner message(s) it answers, one append-only host row only when it changed.
    """
    tool_ctx = ctx.tools._ctx
    meta = getattr(tool_ctx, "task_metadata", None)
    meta = meta if isinstance(meta, dict) else {}
    delivery = getattr(tool_ctx, "last_owner_delivery", None)
    message = meta.get("client_message_id")
    contract = meta.get("routing_contract") if isinstance(meta.get("routing_contract"), dict) else {}
    room, ref = contract.get("source_chat_id"), meta.get("origin_message_ref")
    if room is None and isinstance(ref, dict) and ref.get("client_message_id") == message:
        room = ref.get("chat_id")
    from ouroboros.chat_annotations import receipt_source_room, routing_source_address
    from ouroboros.chat_references import TURN_ADDRESS
    room = receipt_source_room(ref, message, room)
    address = routing_source_address(ref, room, message)
    sources = ([(room, message, address)] if message and not meta.get("origin_suppressed")
               and (address or not meta.get(TURN_ADDRESS)) else [])
    if isinstance(delivery, dict) and delivery.get("client_message_id") and not delivery.get("origin_suppressed"):
        sources.append((delivery.get("chat_id"), delivery["client_message_id"], delivery.get("source_row_address", "")))
    sent = [ref for ref in getattr(tool_ctx, "unconfirmed_routing_acts", None) or [] if isinstance(ref, dict)]
    root = (getattr(tool_ctx, "budget_drive_root", "") or meta.get("budget_drive_root") or ctx.drive_root
            or getattr(tool_ctx, "drive_root", None))
    if not root:
        return False
    root = Path(str(root))
    told = append_sent_acts(root, ctx.messages, tool_ctx)
    if not sources or str(meta.get("delegation_role") or "") == "subagent":
        return told  # a helper answers no owner message
    try:
        acts = message_routing_acts(root, sources, skip={str(ref.get("routing_token") or "") for ref in sent} - {""})
    except Exception:
        log.debug("routing receipts unreadable at the model boundary", exc_info=True)
        return told
    current = routing_act_lines(acts)
    shown = None
    for message in reversed(ctx.messages):
        text = message.get("content") if isinstance(message, dict) and message.get("role") == "user" else None
        if isinstance(text, str) and text.startswith(ROUTING_RECEIPTS_HEADER):
            shown = [line for line in text.splitlines() if line.startswith("- ")]
            break
    if shown is None:  # what the turn's own metadata already showed it at start
        startup = contract.get("message_routing_acts") or (
            [contract["message_routing_receipt"]] if isinstance(contract.get("message_routing_receipt"), dict) else [])
        shown = routing_act_lines([act for act in startup if isinstance(act, dict)])
    if not current or current == shown:
        return told
    ctx.messages.append({"role": "user", "content": "\n".join([
        f"{ROUTING_RECEIPTS_HEADER} Routing acts recorded so far for the owner message(s) this turn answers, oldest "
        "first — receipts from the routing rail; each row identifies the work and its recorded outcome.",
        *current,
        "Not listed: another turn's act under its own agent-steer id, or an act keyed only to a task id; "
        "neither links to this message."])})
    return True
