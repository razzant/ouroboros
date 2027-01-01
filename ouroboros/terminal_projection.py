"""Retryable Project/Main terminal publication, with no cognition or timer.

The first root terminal transition records provenance; readiness precedes all
effects and the Project receipt retains Main disposition after readiness retires.
A projection lock serializes callbacks without holding the result lock over reentrant IO.
The chat token heals append/receipt crashes. Readiness keeps Main's exact addressed event and retry
schedule until a strict ACK or an unconfirmed first send. Outbox eviction never discharges that debt.
External send/register crash gaps remain at-least-once.

The same rows are the source of a memory page's host stamp (``stamp_facts``,
``part_stamp``): read and copied, never written or interpreted here.
"""
from __future__ import annotations

import logging
import os
import pathlib
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable

from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
from ouroboros.recorded_text import display_text
from ouroboros.task_results import (
    _TRULY_TERMINAL_STATUSES,
    is_reconciled_presence_placeholder, load_task_result, resolve_task_lineage, task_result_path, write_task_result,
)
from ouroboros.terminal_outbox import (
    FIRST_SEND_UNCONFIRMED, InvalidAnswerSource, matches_recovered_receipt, read_emitted_answer, recovered_answer_identity,
)
from ouroboros.utils import utc_now_iso
from ouroboros.store import StoreError

log = logging.getLogger(__name__)
SETTLEMENT_NONE, SETTLEMENT_DEFERRED, SETTLEMENT_SETTLED = "none", "deferred", "settled"


def _settled(row: dict) -> bool:
    """Settled for publication: a host-reconciled presence placeholder is not a result (the event
    re-runs), so it owes no terminal projection even when an earlier release already recorded readiness."""
    return (row.get("status") in _TRULY_TERMINAL_STATUSES and not is_reconciled_presence_placeholder(row)
            and row.get("admission_outcome") != "never_admitted")


def _lineage(tid: str, row: dict) -> dict:
    return resolve_task_lineage(tid, metadata=row.get("metadata"), **{
        key: row.get(key) for key in (
            "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from",
        )
    })


# Shared with the executor occurrence fact and wake's publication witness.
from ouroboros.terminal_time import same_attempt_witness, task_attempt_witness as _attempt, terminal_time_fact


def _witness(row: dict) -> dict:
    return {"attempt": _attempt(row), "status": row.get("status"),
            "checkpoint": row.get("root_phase_checkpoint"),
            "artifact_status": row.get("artifact_status"),
            "artifact_bundle": row.get("artifact_bundle")}


def _files_ready(root: Any, tid: str, stored: dict, *, task: dict | None = None) -> bool:
    from ouroboros.headless import terminal_task_files_ready

    # Captured task context can locate a drive; it cannot supply result or capture evidence.
    return terminal_task_files_ready(pathlib.Path(root), {**(task or {}), **stored, "id": tid}, stored)


def _open(row: dict) -> bool:
    from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
    phase = row.get("root_phase_checkpoint")
    return isinstance(phase, dict) and post_task_synthesis_is_open(phase.get("post_task_synthesis"))


def _place_root(root, tid, task, stored):
    from ouroboros.obligations import settle_project_letters
    publication = stored.get("canonical_terminal_projection_ready") or stored.get("canonical_terminal_projection")
    if publication and _settled(stored) and not _open(stored) and _files_ready(root, tid, stored, task=task):
        return settle_project_letters(root, stored)
    return stored


def _placement(row):
    phase = row.get("root_phase_checkpoint")
    return phase.get("project_result") if isinstance(phase, dict) else None


@contextmanager
def _publication_lock(root: Any, tid: str):
    from ouroboros.install_identity import require_owned_root
    require_owned_root(root)
    path = task_result_path(root, tid, create=False).with_suffix(".projection.lock")
    fd = acquire_exclusive_file_lock(path, timeout_sec=0.01, poll_sec=0.005, recover_released=True)
    try:
        yield fd is not None
    finally:
        if fd is not None:
            release_exclusive_file_lock(path, fd)


def _delivery_disposition(root: Any, tid: str, *, unregistered_id: str = "") -> dict:
    """One outbox read for a publication decision. Its task-wide state gates
    publication while ANY terminal message is owed. Its individual receipts
    identify which answer a reader can describe. The send acknowledgement
    re-enters settlement, so a held card follows its answer without a sweep.
    """
    from supervisor import terminal_delivery

    if unregistered_id:
        from supervisor.progress_delivery import _disposition

        exact = ""

        def snapshot():
            nonlocal exact
            data = terminal_delivery._read_registry(root)
            exact, _ = _disposition(data, {"delivery_id": unregistered_id})
            return data

        receipts = terminal_delivery.terminal_answer_receipts(root, tid, registry=snapshot)
        receipts["_unregistered_closed"] = (receipts.get("registry") != "unreadable"
                                              and exact in {"delivered", "exhausted", "superseded"})
    else:
        receipts = terminal_delivery.terminal_answer_receipts(root, tid)
    if receipts.get("state") == "unknown" and receipts.get("registry") != "unreadable":
        return {**receipts, "state": ""}  # no terminal message known
    return receipts


def _unbound_identity(row: dict) -> tuple[str, str, str, int] | None:
    """The recovered answer a receipt may still bind: neither bound nor matched in the hidden partition yet."""
    recovery = row.get("finalization_recovery")
    if not isinstance(recovery, dict) or recovery.get("delivery_bound") is True or "chat_id" in recovery:
        return None
    return recovered_answer_identity(row, recovery)


def bind_recovered_answer_delivery(root: Any, row: dict, *, registry_root: Any = None,
                                   receipts: dict | None = None) -> dict:
    """Bind the actual send and its room in either order; the proof outlives the transport cache.

    ``receipts`` is the outbox snapshot the caller decides from (one read per decision), else this reads one.
    The hidden partition (chat 0) has no reader: a match there keeps its room as the send's technical proof
    and never binds a delivery to a person (``delivery_bound`` stays False).
    """
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
    from ouroboros.project_completion_facts import recorded_attempt
    from ouroboros.task_store import patch_document

    identity = _unbound_identity(row)
    if identity is None:
        return row
    recovery = row["finalization_recovery"]
    tid, _, _, attempt = identity
    registry_root = root if registry_root is None else registry_root
    if receipts is None:
        receipts = _delivery_disposition(registry_root, tid)
    receipt = next((item for item in receipts.get("delivered", ())
                    if matches_recovered_receipt(item, identity, row)), None)
    if receipt is None:
        return row
    record = read_emitted_answer(registry_root, tid, receipt)
    sent_chat = record["chat_id"]
    bound = sent_chat != HIDDEN_CHAT_ID
    changed = False

    def bind(current: dict) -> dict | None:
        nonlocal changed
        if recorded_attempt(current) != attempt or any(current.get(key) != row.get(key) for key in (
                "status", "result", "reason_code", "terminal_origin",
                "finalization_recovery", "_recovered_answer_source")):
            return None
        selected = dict(recovery, delivery_bound=bound, chat_id=sent_chat)
        changed = True
        if current.get("_recovered_answer_source") is not None:
            current = {**current, "result": record["text"], "terminal_origin": record["terminal_origin"]}
            current.pop("_recovered_answer_source")
            if isinstance(delivery := record.get("presence_delivery"), dict):
                current["metadata"] = {**(current.get("metadata") or {}), **delivery}
        return {**current, "updated_at": utc_now_iso(), "finalization_recovery": selected}

    stored = patch_document(root, tid, bind)
    if changed and bound:
        _refresh_card(root, stored, stored["finalization_recovery"]["attempt"])
    return stored


def _refresh_card(root: Any, row: dict, attempt: Any, *, rooms=None) -> None:
    """Repaint the task's card with its stored revision (``task_outcome_updated``), even if a delivery debt has delayed
    its history row: a recovered answer bound to its send, or an author's finish whose sending its card states
    (#3418). Addressed to the card's own room (its marker for this attempt), never the send's destination."""
    from ouroboros.late_review_marks import current_card_outcome
    from supervisor.log_addressing import address_handler_push
    from supervisor.message_bus import try_get_bridge

    try:
        if (bridge := try_get_bridge()) is not None:
            cards = (row.get("canonical_terminal_projection"), row.get("canonical_terminal_projection_ready"))
            audience = next((card.get("chat_id") for card in cards if isinstance(card, dict)
                             and same_attempt_witness(_attempt(row), card.get("attempt"))), row.get("chat_id"))
            # Keep the verified room. A live display lookup could replace it with the binding's old number.
            bound = (_placement(row) or {}).get("bound_chat")
            event = address_handler_push(root if bound is None else None, {"type": "task_outcome_updated", "ts": utc_now_iso(),
                     "chat_id": audience if bound is None else bound, "task_id": row["task_id"], "task_attempt": attempt,
                     **{key: row[key] for key in ("root_task_id", "parent_task_id") if row.get(key)}})
            if type(chat := event.get("chat_id")) is int and chat > 0:
                bridge.push_log({**event, "current_outcome": current_card_outcome(root, row, rooms=rooms)})
    except Exception:
        log.debug("Live delivery repaint unavailable; history reads the committed revision", exc_info=True)


STANDARD_RETRY_FIELD = "standard_retry_attempt"  # the work's one host fact of its answered Standard retry
_REPAINT_OWED = "_standard_retry_repaint"  # the attempt whose ending a frame's writer marked: its card's repaint, owed
# The one attested hand-on of a first direct or Presence launch (its stamp: physical 0) to its queue's own attempt 1,
# recorded by the write that made it (``keep_standard_retry``): a proof its first sender gives late belongs to 1.
CONTINUED_FIELD = "_continued_attempt"
INTERNAL_RETRY_FIELDS = (STANDARD_RETRY_FIELD, _REPAINT_OWED, CONTINUED_FIELD)


def standard_retry_for_attempt(row: Any, attempt: Any = None) -> bool:
    """Whether a canonical result ``row`` proves that ``attempt`` (default: the row's own) had its Standard retry
    answered: the row is of that attempt and names it. Strict and IO-free: a late proof of a continued first launch is
    already stored as its continuation's (``mark_standard_retry``), so no reader equates two attempts."""
    from ouroboros.project_completion_facts import recorded_attempt

    if not isinstance(row, dict):
        return False
    own, fact = recorded_attempt(row), row.get(STANDARD_RETRY_FIELD)
    attempt = own if attempt is None else attempt
    return type(attempt) is int and attempt >= 0 and type(fact) is int and fact == attempt and own == attempt


def _proven_attempt(current: dict, attempt: int) -> int | None:
    """The attempt of ``current`` a proof for ``attempt`` names: that attempt itself, or the attempt 1 a first launch
    0 was handed on to (``CONTINUED_FIELD``); else ``None``."""
    from ouroboros.project_completion_facts import recorded_attempt

    own = recorded_attempt(current)
    if own == attempt:
        return attempt
    link = current.get(CONTINUED_FIELD)
    return own if own == 1 and attempt == 0 and type(link) is int and link == 0 else None


def mark_standard_retry(root: Any, tid: str, attempt: int, *, repaint: bool = True, by_frame: bool = False) -> dict:
    """The attempt whose own Standard retry its provider answered, as the work's one host fact
    (``STANDARD_RETRY_FIELD``) on its canonical row, written at the first proof (``standard_retry_marker``, the host's
    handler of its frame, a Claudexor recovery) and kept by every write (``keep_standard_retry``). Only that exact
    attempt's row in the store its host stamped (``execution_owner.data_root``) takes it, or the attempt 1 its first
    launch was handed on to (``CONTINUED_FIELD``), the late answer of that launch's sender; another attempt's, a forked
    child's execution store or none stays as it is. An ended row also says it in its ``model_execution``, so a cold
    read has it whatever live frame is lost, and its card is repainted once, unless its terminal event is about to
    paint it (``repaint=False``). ``by_frame``: a writer that holds no owner's bridge (a pooled worker's marker) leaves
    that repaint owed (``_REPAINT_OWED``) to the host's handler of its frame, which takes it once: a repeated frame
    repaints nothing. Returns the current row."""
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.task_store import patch_document

    if type(attempt) is not int or attempt < 0:
        return {}
    changed, store, target = False, str(pathlib.Path(root).resolve()), None

    def mark(current: dict) -> dict | None:
        nonlocal changed, target
        owner = current.get("execution_owner") if isinstance(current.get("execution_owner"), dict) else {}
        execution = current.get("model_execution") if isinstance(current.get("model_execution"), dict) else {}
        ended = str(current.get("status") or "").lower() in SETTLED_STATUSES
        target = _proven_attempt(current, attempt)
        if target is None or owner.get("data_root", store) != store:
            return None
        fact, owed = current.get(STANDARD_RETRY_FIELD), current.get(_REPAINT_OWED)
        if type(fact) is int and fact == target and (not ended or execution.get("standard_retry") is True):
            if by_frame or type(owed) is not int or owed != target:
                return None
            changed = True  # the ending a frame's writer marked: its repaint, taken here once
            return {key: value for key, value in current.items() if key != _REPAINT_OWED}
        changed = ended and execution.get("standard_retry") is not True  # its ending already saying it: no repaint
        marked = {**current, STANDARD_RETRY_FIELD: target}
        return {**marked, "updated_at": utc_now_iso(), "model_execution": {**execution, "standard_retry": True},
                **({_REPAINT_OWED: target} if changed and repaint and by_frame else {})} if ended else marked

    try:
        stored = patch_document(root, tid, mark)
    except (OSError, StoreError):
        log.warning("Could not keep the Standard retry mark of task %s attempt %s", tid, attempt, exc_info=True)
        return {}
    if changed and repaint and not by_frame:
        _refresh_card(root, {**stored, "task_id": tid}, target)
    return stored


def keep_standard_retry(existing: dict, fields: dict, *, status: str, task_id: str) -> dict:
    """A result write's view of ``STANDARD_RETRY_FIELD``: only ``mark_standard_retry`` writes it (and the repaint it
    owes) and every other write keeps it. The write that hands an unsettled first direct or Presence launch on as
    attempt 1 (``terminal_time.first_launch_continued``: a Resume, its own return, an owner's answer) records that
    hand-on (``CONTINUED_FIELD``) and carries a fact already stored for 0; any other attempt drops the hand-on (a crash
    retry is 2, Continue another task). A write ending the attempt the fact names says so in its ``model_execution``."""
    from ouroboros.project_completion_facts import recorded_attempt
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.terminal_time import first_launch_continued

    for key in INTERNAL_RETRY_FIELDS:
        fields.pop(key, None)
    attempt = recorded_attempt({**existing, **fields, "task_id": task_id})
    link, fact = existing.get(CONTINUED_FIELD), existing.get(STANDARD_RETRY_FIELD)
    if link is not None and attempt != 1:
        fields[CONTINUED_FIELD] = None
    elif (recorded_attempt({**existing, "task_id": task_id}) == 0
          and str(existing.get("status") or "").lower() not in SETTLED_STATUSES
          and first_launch_continued(task_id, existing.get("execution_owner"), attempt)):
        fields[CONTINUED_FIELD] = 0
        if type(fact) is int and fact == 0:
            fields[STANDARD_RETRY_FIELD] = fact = 1
    if type(fact) is not int:
        return fields
    execution = fields.get("model_execution", existing.get("model_execution"))
    execution = execution if isinstance(execution, dict) else {}
    if fact == attempt and status.lower() in SETTLED_STATUSES and execution.get("standard_retry") is not True:
        fields["model_execution"] = {**execution, "standard_retry": True}
    return fields


def _pending_finish(row: dict) -> bool:
    """A published card beside an unsigned finish whose ordinary send was not confirmed yet (#3418)."""
    from ouroboros.project_completion_facts import finished_unsigned, publication_for_attempt, recorded_attempt

    return (not row.get("finalization_recovery") and row.get("terminal_origin") == "model_final"
            and row.get("wake_silent") is not True and finished_unsigned(row) and recorded_attempt(row) is not None
            and publication_for_attempt(row).get("answer_sent_to") == {})


def _bound_from_snapshot(root: Any, tid: str, row: dict) -> tuple[dict, dict | None]:
    """One outbox read for an unbound recovered answer or a card's unconfirmed ordinary send, bound from it; the
    caller decides from the same read."""
    recovering = _unbound_identity(row) is not None
    if not recovering and not _pending_finish(row):
        return row, None
    receipts = _delivery_disposition(root, tid)
    try:
        if recovering:
            return bind_recovered_answer_delivery(root, row, receipts=receipts), receipts
        return _confirm_published(root, tid, row, receipts), receipts
    except (InvalidAnswerSource, OSError, StoreError):
        return row, receipts  # history can show the fault while its exact answer source cannot bind


def _confirm_published(root: Any, tid: str, row: dict, receipts: dict, *, strict: bool = False) -> dict:
    """A late ordinary ACK joins the current card's marker (a history read states it; the registry is bounded),
    keeping a concurrent Main disposition, and repaints the open card with that revision. ``strict``: a reading that
    failed now raises ``OSError`` (``sent_room``), so its durable receipt is kept (``finish_receipt_owed``)."""
    from ouroboros.project_completion_facts import publication_for_attempt, recorded_attempt, sent_room

    sent = sent_room(root, {**row, "task_id": tid}, receipts, strict=strict)
    if not sent:
        return row  # the very object: ``finish_receipt_owed`` reads it as a checked mismatch
    token = row["canonical_terminal_projection"].get("token")

    def confirm(current: dict, _patch: dict):
        if (not _pending_finish(current) or _witness(current) != _witness(row)
                or recorded_attempt(current) != recorded_attempt(row) or current.get("result") != row.get("result")):
            return None
        marker = current["canonical_terminal_projection"]
        if marker.get("token") == token:
            return {"status": current["status"], "canonical_terminal_projection": {**marker, "answer_sent_to": sent}}

    stored = write_task_result(root, tid, row["status"], strict_existing_dict=True, _field_projector=confirm)
    if publication_for_attempt(stored).get("answer_sent_to") == sent and not _pending_finish(stored):
        _refresh_card(root, {**stored, "task_id": tid}, recorded_attempt(stored))
    return stored


def finish_receipt_owed(root: Any, tid: str, row: dict, receipt: dict) -> bool:
    """Whether a native model-final receipt (``answer_bindings``) is still owed to the card of an author's finish
    without sign-off (#3418), so a restart between the send and the card's marker keeps it: before this attempt's card
    is published, while ready or still behind its open post-task synthesis, when it is this stored answer's receipt in
    the room the rule names (``sent_room``; its publication reads it from the registry, whose bounded history may evict
    it meanwhile), or while that card states the sending unconfirmed and this receipt's reading failed now (``OSError``
    propagates: kept for the next pass) or matched it strictly while a concurrent write kept that same attempt's marker
    unconfirmed. A receipt of another attempt, room or answer, a checked mismatch, a confirmed sending, or a row whose
    card states none discharges it."""
    from ouroboros.project_completion_facts import (
        finished_unsigned, publication_for_attempt, recorded_attempt, sent_room,
    )
    from ouroboros.terminal_outbox import model_answer_receipt_identity

    identity = model_answer_receipt_identity(receipt)
    if (identity is None or identity[0] != tid or identity[3] != recorded_attempt(row) or not finished_unsigned(row)
            or row.get("terminal_origin") != "model_final" or row.get("finalization_recovery")
            or row.get("wake_silent") is True):
        return False
    if "answer_sent_to" not in publication_for_attempt(row):
        return _card_owed(tid, row) and bool(sent_room(root, {**row, "task_id": tid}, {"delivered": [receipt]},
                                                       strict=True))
    if not _pending_finish(row):
        return False
    stored = _confirm_published(root, tid, row, {"delivered": [receipt]}, strict=True)
    # ``row`` itself back: checked and different. A stored row of this attempt still unconfirmed: the CAS missed it.
    return stored is not row and _pending_finish(stored) and recorded_attempt(stored) == recorded_attempt(row)


def _answer_copy(root, tid, receipt, exhausted, text) -> str | None:
    """Return the recorded path, or None when a reused filename cannot be verified against this answer."""
    from ouroboros.confined_files import open_confined_file
    from ouroboros.observability import undelivered_copy_paths

    path = receipt.get("preserved_path")
    if not isinstance(path, str):
        return None
    if not path or (not path.endswith(".undelivered.txt") and not any(
            other is not receipt and other.get("preserved_path") == path for other in exhausted)):
        return path
    try:
        if root is None or not isinstance(text, str) or pathlib.Path(path) not in undelivered_copy_paths(root, tid):
            return None
        def forms(answer):  # the exact bytes, and the copy an earlier Windows text write made of them
            return answer.encode("utf-8"), answer.replace("\n", os.linesep).encode("utf-8")

        exact, legacy = forms(text)
        saved, stat = open_confined_file(root, pathlib.Path(path).relative_to(pathlib.Path(root).resolve()).parts)
        with saved:
            if stat.st_size not in {len(exact), len(legacy)}:
                return None
            got = saved.read(stat.st_size + 1)
        if got == exact:
            return path  # these bytes are this answer, whoever wrote them
        # The shared copy is written before its receipt gets a path. An unstamped answer can have left these
        # bytes too; accept the old Windows translation only if no other recorded answer explains it.
        rivals = (o.get("text") for o in exhausted
                  if o is not receipt and o.get("preserved_path") in (path, "", None))
        if got != legacy or any(isinstance(r, str) and r != text and got in forms(r) for r in rivals):
            return None
        return path
    except (OSError, ValueError):
        return None


def _matches_answer(receipt, answer_id, chat, attempt, exact=False):
    """False for a known different subject, None where the binding is incomplete. ``exact``: an explicitly given
    destination is bound only by the integer its senders write (``_capture_emitted_answer``), never a rounded value."""
    from ouroboros.project_completion_facts import recorded_attempt
    from ouroboros.store_hot_facts import admitted_chat

    other_attempt = recorded_attempt(receipt)
    if other_attempt is None and isinstance(receipt.get("progress_meta"), dict):
        other_attempt = recorded_attempt(receipt["progress_meta"])
    raw = receipt.get("chat_id")
    did = receipt.get("delivery_id")
    destination = "" if exact and type(raw) is not int else admitted_chat(raw)
    if ((answer_id and did and did != answer_id)
            or (destination and chat is not None and destination != str(chat))
            or (other_attempt is not None and attempt is not None and other_attempt != attempt)):
        return False
    if (not answer_id or not did or chat is None or not destination
            or (other_attempt is not None and attempt is None)):
        return None
    return True


def current_answer_delivery(root, row, recorded=None, *, receipts=None, bind_result=True, destination_chat_id=None,
                            rooms=None):
    """The current answer's delivery at an already bound destination, else its ordinary lineage chat. ``rooms``: a
    history page (``project_completion_facts.PageRooms``), which reads and hashes the pinned answer once."""
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
    from ouroboros.project_completion_facts import PageRooms, current_answer, exhausted_delivery, projected_delivery, recorded_attempt
    from ouroboros.store_hot_facts import admitted_chat
    from supervisor.terminal_delivery import lineage_chat_id

    tid = str(row.get("task_id") or "")
    reads = rooms.reads if isinstance(rooms, PageRooms) else None
    if destination_chat_id is None and (placed := _placement(row)) and placed.get("bound_chat") is not None:
        destination_chat_id = rooms(tid) if rooms is not None else placed["bound_chat"]
    recovery = row.get("finalization_recovery")
    recovery_binding = (bind_result and row.get("reason_code") == "finalization_incomplete"
                        and isinstance(recovery, dict) and "delivery_bound" in recovery)
    # A hidden-partition match is its room's send (a transport fact), never a delivery to a person.
    hidden = recovery_binding and type(recovery.get("chat_id")) is int and recovery["chat_id"] == HIDDEN_CHAT_ID
    if recovery_binding and (recovery["delivery_bound"] is True or hidden):
        recovered_chat = recovery.get("chat_id")
        if destination_chat_id is None or (type(recovered_chat) is int and str(recovered_chat) == str(destination_chat_id)):
            return {"state": "delivered"}  # durable proof outranks the short registry for this reading
    if receipts is None:
        receipts = _delivery_disposition(root, tid) if root is not None else {}
    retained = sorted((fact for fact in (recorded, row.get("terminal_delivery"), projected_delivery(row))
                       if isinstance(fact, dict) and fact), key=lambda fact: fact.get("state") != "delivered")
    attempt = recorded_attempt(row)
    cancel = row.get("cancel_receipt")
    sent = isinstance(cancel, dict) and cancel.get("delivered_chat_id") is not None
    if (row.get("reason_code") == "finalization_incomplete" and isinstance(recovery, dict)
            and (attempt is None or recovery.get("attempt") in (None, attempt))):
        if recovery.get("answer") == "exhausted" or not recovery_binding and recovery.get("answer") == "delivered":
            retained.append({"state": recovery["answer"], "delivery_id": recovery.get("delivery_id"),
                             "chat_id": recovery.get("chat_id"), "task_attempt": recovery.get("attempt")})
        elif recovery.get("answer") == "unreadable":
            retained.append({"state": "unknown"})
    unconfirmed = {"state": "unknown"}
    if receipts.get("registry") == "unreadable":
        unconfirmed["registry"] = "unreadable"
    unknown = ("registry" in unconfirmed or receipts.get("_unregistered_unconfirmed") is True
               or recovery_binding and recovery.get("answer") == "delivered")
    exhausted = receipts.get("exhausted", ())
    if not (exhausted or receipts.get("owed") or receipts.get("delivered") or retained or sent):
        return unconfirmed if unknown else {}
    try:
        if bind_result:
            answer_id, text = current_answer(root, row, attempt, rooms=rooms)
        else:  # a legacy Main pointer can identify its source only by its own retained receipt
            answer_id = recorded.get("delivery_id") if isinstance(recorded, dict) else None
            text = None
    except Exception:
        log.debug("Current answer identity unavailable for %s", tid, exc_info=True)
        answer_id, text = None, None
    chat, exact = destination_chat_id, destination_chat_id is not None
    if chat is None:
        bound = lineage_chat_id(root, row, tid) if root is not None else None
        source = admitted_chat(row.get("chat_id"))
        chat = bound or (int(source) if source else None)  # lineage_chat_id uses 0 for an absent address too
    if sent and _matches_answer({**cancel, "chat_id": cancel["delivered_chat_id"]}, answer_id, chat, attempt,
                                exact) is True:
        return {"state": "delivered"}  # the sender stamped this episode at this destination
    # Words a fork lent this page (``TaskReads.answer_pin``) are that fork's answer, not the canonical one: a debt for
    # other words in this room and attempt may be either revision's, so it stays the task's own. A debt that names
    # another room or attempt is a known different subject there too.
    pin = reads.answer_pin(tid, attempt) if reads is not None and isinstance(text, str) else None
    lent = pin is not None and pin[0] != str(reads.root)
    unbound = False
    different_ids = set()
    for state in ("owed", "exhausted", "delivered"):
        if recovery_binding and state == "delivered":
            # A room-specific read can still use an independent sender receipt; a loose projection cannot replace it.
            deliveries = receipts.get(state, ())
            identity = recovered_answer_identity(row, recovery) if exact and deliveries else None
            for receipt in deliveries if identity is not None and root is not None else ():
                if (matches_recovered_receipt(receipt, identity, row)
                        and _matches_answer(receipt, answer_id, chat, attempt, exact) is True):
                    try:
                        read_emitted_answer(root, tid, receipt)
                    except (InvalidAnswerSource, OSError, StoreError):
                        continue
                    return {"state": state}
            unknown |= bool(deliveries)
            continue
        for receipt in receipts.get(state, ()):
            match = _matches_answer(receipt, answer_id, chat, attempt, exact)
            if match is True:
                if state == "exhausted":
                    return exhausted_delivery(root, tid, receipt, exhausted, chat)
                return {"state": state}
            unbound |= state == "exhausted" and (match is None or (
                lent and _matches_answer(receipt, None, chat, attempt, exact) is None))
            if match is False and receipt.get("delivery_id"):
                different_ids.add(receipt["delivery_id"])

    for fact in retained:
        match = _matches_answer(fact, answer_id, chat, attempt, exact)
        did = fact.get("delivery_id")
        if match is False or (isinstance(did, str) and did in different_ids):
            continue
        state = fact.get("state")
        # An unaddressed fact speaks for the stored revision it names only where that is this row's own canonical
        # answer: the full words, or a page's canonical view that no replica lent (a fork's revision is another one).
        same_revision = (bind_result and not did and attempt is not None and chat is not None and fact.get("revision")
                         and fact["revision"] == row.get("updated_at")
                         and (isinstance(row.get("result"), str) or reads is not None
                              and tid not in reads.replica_results and reads.answer_pin(tid, attempt) is not None))
        if fact.get("scope") != "task" and (match is True or same_revision):
            if state == "exhausted":
                return {**{key: fact[key] for key in ("state", "delivery_id", "chat_id") if fact.get(key) is not None},
                        **({"reason": FIRST_SEND_UNCONFIRMED} if match is True and fact.get("reason") == FIRST_SEND_UNCONFIRMED else {}),
                        "preserved_path": _answer_copy(root, tid, fact, exhausted, text)}
            if (state == "delivered" and not recovery_binding and match is True) or (state == "owed" and not unknown):
                return {"state": state}
        unbound |= state == "exhausted"
        unknown |= state == "unknown"
    if unbound:
        return {"state": "exhausted", "scope": "task"}
    return unconfirmed if unknown else {}


def _prepare(root: Any, tid: str, task: dict, event: dict) -> tuple[dict, bool]:
    """Record readiness before IO. A newly minted token alone needs no duplicate check.
    A live recovery may still show Finalizing, so its readiness owes a repaint without an ACK."""
    from ouroboros.install_identity import require_owned_root, require_task_roots
    require_owned_root(root)
    minted = False

    def prepare(current: dict, _patch: dict):
        nonlocal minted
        if not _settled(current):
            return None
        effective = {**task, **current}
        if not _lineage(tid, effective)["is_root_task"]:
            return None
        ready, marker = current.get("canonical_terminal_projection_ready"), current.get("canonical_terminal_projection")
        attempt = _attempt(current)
        live_recovery = event.get("_live_task_done") is True and bool(current.get("finalization_recovery"))
        if isinstance(ready, dict) and ready.get("attempt") == attempt:
            if live_recovery and not ready.get("live_recovery") and (
                    not isinstance(marker, dict) or marker.get("token") != ready.get("token")):
                return {"status": current["status"], "canonical_terminal_projection_ready": {**ready, "live_recovery": True}}
            return None
        if not _recorded_card_debt(current):
            return None
        chat_id = effective.get("chat_id")
        if chat_id is None:
            chat_id = event.get("chat_id")
        minted = True
        return {"status": current["status"], "canonical_terminal_projection_ready": {
            "summary_id": f"task-terminal:{tid}", "token": uuid.uuid4().hex,
            "attempt": attempt, "task_done_ts": utc_now_iso(),
            "terminal_time": terminal_time_fact(current), "chat_id": None if chat_id is None else int(chat_id or 0),
            **({"live_recovery": True} if live_recovery else {}),
        }}

    # Absence is not a terminal authority, and must never create a completed row.
    stored = load_task_result(root, tid, strict=True)
    if not stored or not _settled(stored):
        return stored or {}, False
    require_task_roots({**task, **stored})
    return write_task_result(root, tid, stored["status"], strict_existing_dict=True,
                             _field_projector=prepare), minted


def completion_notice(record: dict) -> dict:
    """Compact transport view computed before projection loses custody/cancel facts.

    Neutral means a finished, execution-ok record has only technical caveats,
    never success or reviewer approval. Unknown/partial rows retain their causes.
    ``review_gate`` is the work's review-gate field (``review_overrides.card_line``) for its Telegram copy.
    """
    from ouroboros import project_dialogue as dialogue
    from ouroboros.review_overrides import WORK_KEY, card_line
    from ouroboros.task_finalization import provider_incident_line
    axes = record.get("outcome_axes") or {}
    execution, objective = axes.get("execution") or {}, axes.get("objective") or {}
    delivery = record.get("terminal_delivery") or {}
    detail = dialogue._join_cause_clauses([
        dialogue._completion_verdict(record, {}, include_review_details=False, leftover_files=False),
        dialogue.terminal_delivery_clause(delivery),
    ])
    full, phase = dialogue._completion_verdict(record, {}), dialogue.outcome_phase(record, {})
    neutral = (not detail and bool(full) and execution.get("status") == "ok"
               and objective.get("status") in {"pass", "not_evaluated"} and phase in {"done", "warn"})
    gate = card_line(record.get(WORK_KEY))
    incident = provider_incident_line(record)
    conn_ref = record.get("terminal_connection_refusal") if isinstance(record.get("terminal_connection_refusal"), dict) else None
    return {"neutral": neutral, "detail": detail or ("" if neutral else full or str(record.get("reason_detail") or "")), "phase": phase,
            **({"review_gate": gate} if gate else {}), **({"provider_incident": incident} if incident else {}),
            **({"connection_refusal": dict(conn_ref)} if conn_ref and conn_ref.get("connection_id") else {})}


def provider_completion_fields(record: dict) -> dict:
    """A card can recover this attempt's typed incident without replacing ordinary completion facts."""
    from ouroboros.task_finalization import provider_incident_line

    has_refusal = isinstance(record.get("terminal_connection_refusal"), dict) and bool(record["terminal_connection_refusal"].get("connection_id"))
    if (record.get("status") == "failed" and record.get("reason_code") in {"provider_unavailable", "context_capacity"}
            and (provider_incident_line(record) or has_refusal)):
        return {"completion_notice": completion_notice(record)}
    return {}


def _live_finish_delivery(root: Any, view: dict, row: dict, bound_project: str) -> dict:
    """task_done precedes placement. Read this attempt's room and unsigned finish from the same
    revision as its repaint (#3418). A later marker repaints a card not yet published."""
    from ouroboros.late_review_marks import current_card_outcome
    from ouroboros.project_completion_facts import finished_unsigned, recorded_attempt

    tid, attempt = row.get("task_id") or view.get("task_id"), recorded_attempt(row)
    unsigned = (attempt is not None and finished_unsigned(row) and row.get("terminal_origin") == "model_final"
                and row.get("wake_silent") is not True and isinstance(view.get("outcome_axes"), dict))
    if not tid or recorded_attempt(view) not in (None, attempt) or not (
            unsigned or bound_project and "project_result" in (row.get("root_phase_checkpoint") or {})):
        return view
    try:
        latest = load_task_result(root, tid, strict=True) or {}
    except (OSError, StoreError):
        log.debug("Stored finish revision unavailable at live push", exc_info=True)
        return view
    if recorded_attempt(latest) != attempt or any(latest.get(k) != row.get(k) for k in ("status", "result")):
        return view
    if (bound := (_placement(latest) or {}).get("bound_chat")) is not None:
        view = {**view, "chat_id": bound}
    if not unsigned or not finished_unsigned(latest):
        return view
    current = current_card_outcome(root, {**latest, "task_id": tid, "outcome_axes": view["outcome_axes"]})
    if not (delivery := current.get("terminal_delivery")) and current["outcome_axes"] == view["outcome_axes"]:
        return view
    return {**view, "outcome_axes": current["outcome_axes"], **({"terminal_delivery": delivery} if delivery else {}),
            "task_attempt": attempt, "revision": latest.get("updated_at") or ""}


def live_terminal_event(root: Any, event: dict, row: dict) -> dict:
    """Refresh a recovered ending, or an author's finish's stated sending, at the original push; compare stored
    revisions on the client."""
    from ouroboros.project_completion_facts import _card_role_facts, live_answer_held_ending, recorded_attempt
    from ouroboros.project_facts import _bound_project_id, unbound_project_id
    from ouroboros.project_placement import card_role_meta

    merged = {**event, **row}
    bound = _bound_project_id(str(row.get("id") or row.get("task_id") or "").strip())
    if bound or unbound_project_id(row) or event.get("project_id"):
        role_meta = card_role_meta(merged, bound=True, main_room=False, drive_root=root)
    else:
        role_meta = _card_role_facts(merged, None, root)
        role_meta = {k: v for k, v in role_meta.items() if k in {"convertible_to_project", "main_message_sent"}}
    view = {**provider_completion_fields(row), **event, **role_meta}
    if view.get("task_phase") == "finalizing" and view.get("outcome_final") is False:
        return live_answer_held_ending(root, view, row)
    recovery = row.get("finalization_recovery")
    if not isinstance(recovery, dict) or row.get("reason_code") != "finalization_incomplete":
        return _live_finish_delivery(root, view, row, bound)
    attempt, seen = recorded_attempt(row), recorded_attempt(view)
    if attempt is None or recovery.get("attempt") != attempt or seen not in (None, attempt):
        return view
    if recovery.get("delivery_bound") is False:
        # A receipt can bind while task_done finishes bookkeeping, before it reaches this push.
        try:
            latest = load_task_result(root, row["task_id"], strict=True) or {}
            bound = latest.get("finalization_recovery")
            if (latest.get("reason_code") == row["reason_code"] and recorded_attempt(latest) == attempt
                    and isinstance(bound, dict) and bound.get("attempt") == attempt
                    and bound.get("delivery_bound") is True and bound.get("delivery_id") == recovery.get("delivery_id")):
                row, recovery = latest, bound
        except (OSError, StoreError):
            log.debug("Recovered terminal revision unavailable at live push", exc_info=True)
    return {**view, "task_attempt": attempt, "revision": row.get("updated_at") or "",
            "finalization_recovery": recovery, "terminal_origin": row.get("terminal_origin") or "",
            "_result_text_present": bool(row.get("result"))}


def completion_event_view(root: Any, event: dict, record: dict, *, receipts=None) -> dict:
    """Add transport metadata to a pre-upgrade Main event, never rewrite its bytes.

    Both canonical readiness and the outbox can replay an old event. Its loaded
    result supplies the salvage distinction; missing source keeps the old view
    rather than guessing that the retained text contains only a status.
    """
    meta = event.get("progress_meta") if isinstance(event.get("progress_meta"), dict) else {}
    if (event.get("system_type") != "project_completion_summary"
            or isinstance(meta.get("completion_notice"), dict) or not record):
        return event
    from ouroboros.project_dialogue import _completion_excerpt
    from ouroboros.project_completion_facts import matches_result_attempt, recorded_attempt

    try:
        tid = event.get("task_id")
        if not tid or record.get("task_id", tid) != tid or not matches_result_attempt(meta, recorded_attempt(record)):
            return event
        answer = meta.get("completion_answer")
        if isinstance(answer, str) and (not isinstance(record.get("result"), str) or record["result"].strip() != answer):
            return event  # the retained Main answer and this result are different revisions
        salvage = _completion_excerpt(record, chat_id=event.get("chat_id"), salvage_only=True)
        if salvage and salvage not in str(event.get("text") or ""):
            return event  # an older Main copy cannot acquire a later result's excerpt
        source_delivery = current_answer_delivery(root, {**record, "task_id": tid}, meta.get("terminal_delivery"),
            receipts=receipts, bind_result=isinstance(answer, str) and record.get("result") == answer)
        return {**event, "progress_meta": {**meta, "completion_notice": {
            **completion_notice({**record, "terminal_delivery": source_delivery}), "salvage": salvage}}}
    except Exception:
        log.debug("legacy completion metadata unavailable; keeping retained text", exc_info=True)
        return event


def _project_row(tid: str, row: dict, event: dict, ready: dict, *, delivery: dict | None = None,
                 sent_to: dict | None = None) -> dict:
    from ouroboros import outcome_ending, project_dialogue as dialogue
    from ouroboros.delivery_facts import silence_facts, told_nobody
    from ouroboros.project_completion_facts import ANSWER_DELIVERY_UNCONFIRMED, ANSWER_SENT, completed_tool_metrics, recorded_task_name
    from ouroboros.project_facts import resolve_project_id
    from ouroboros.project_naming import summary_name_word
    from ouroboros.task_finalization import schedule_report_fields, work_label

    report = schedule_report_fields(row)
    silence = silence_facts(row)
    lineage = _lineage(tid, row)
    is_root = lineage["is_root_task"]
    role = str(row.get("role") or ("root" if is_root else "child"))
    parent = str(lineage["parent_task_id"] or "")
    placement = _placement(row)
    chat = ready.get("chat_id", row.get("chat_id", event.get("chat_id")))
    if is_root and placement:  # Recovery can lack the live event. Explicit zero remains hidden.
        chat = placement["bound_chat"] if placement["bound_chat"] is not None else placement["chat_id"] if chat is None else chat
    chat_id = int(chat or 0)
    from ouroboros.presence_recovery import call_start_failure, retained_turn_facts

    if failure := call_start_failure(row):
        from ouroboros.dialogue_provenance import presence_provenance_fields

        # This room needs a visible System line, not a task card or an authored answer.
        return {"ts": utc_now_iso(), "type": "terminal_incident", "direction": "system", "text": failure["detail"],
                "task_id": tid, "chat_id": chat_id, "status": row["status"],
                "summary_id": ready["summary_id"], "summary_kind": "terminal_root_projection",
                "terminal_projection_token": ready["token"], "terminal_time": ready["terminal_time"],
                "presence_recovery": retained_turn_facts(row, tid),
                **presence_provenance_fields(row)}
    delivery = terminal_delivery_card_fields(delivery)
    # Honest delivery state (owner 20:48): an exhausted or unknown delivery is a
    # ROW-LEVEL warning — the same objective.warning the browser reads for its
    # pill — never a durable change to the task's own axes (the registry may be
    # repaired, the copy delivered later), plus one plain sentence and the
    # saved-answer pointer when a copy exists. Beside an author's finish, ``sent_room`` is a row fact alike.
    code = None
    if delivery.get("state") in {"exhausted", "unknown"}:
        code = f"terminal_delivery_{delivery['state']}"
    else:
        delivery = {}
        if sent_to is not None:
            code = ANSWER_SENT if sent_to else ANSWER_DELIVERY_UNCONFIRMED
    if code:
        from ouroboros.outcomes import _merge_objective_warning

        axes = dict(row.get("outcome_axes") or {}) if isinstance(row.get("outcome_axes"), dict) else {}
        objective = dict(axes.get("objective") or {}) if isinstance(axes.get("objective"), dict) else {}
        _merge_objective_warning(objective, code)
        row = {**row, "outcome_axes": {**axes, "objective": objective}}
    phase = dialogue.outcome_phase(row, event)
    outcome = dialogue.OUTCOME_PHASE_HEADLINE[phase]
    text = (f"{outcome}. Root task {tid}." if is_root
            else f"{outcome}. {role} (child {tid} of {parent or 'unknown'}).")
    verdict = dialogue._join_cause_clauses([
        dialogue._completion_verdict(row, event),
        dialogue.terminal_delivery_clause(delivery),
    ])
    notice = completion_notice({**event, **row, "terminal_delivery": delivery})
    excerpt = "" if silence["quiet_effective"] else dialogue._completion_excerpt(row, chat_id=chat_id, salvage_only=True)
    text = dialogue.QUIET_RUN_HEADLINE if phase == "done" and told_nobody(row) else " ".join(filter(None, (text, verdict, excerpt)))
    from ouroboros.dialogue_provenance import presence_provenance_fields
    from ouroboros.project_placement import had_main_delivery
    from ouroboros.subagent_messages import initiator_meta

    pid = placement["project_id"] if isinstance(placement, dict) else resolve_project_id(row)
    result = {
        "ts": utc_now_iso(),
        "terminal_time": ready.get("terminal_time") or terminal_time_fact(row),
        "direction": "system", "type": "task_summary",
        **presence_provenance_fields(row),  # a presence room labels its terminal row like every other row
        **report,
        "summary_id": f"task-terminal:{tid}",
        "summary_kind": "terminal_root_projection" if is_root else "terminal_result_projection",
        "task_id": tid, "parent_task_id": parent, "root_task_id": lineage["root_task_id"],
        "project_id": pid, "chat_id": chat_id,
        **initiator_meta(row),
        **({"main_message_sent": True} if had_main_delivery(row) else {}),
        "delegation_role": str(row.get("delegation_role") or ""), "role": role,
        "status": row["status"], "outcome": outcome, "outcome_phase": phase, "outcome_final": True,
        "wake_silent": row.get("wake_silent") is True, **silence,
        **({} if is_root else completed_tool_metrics(row)),
        **recorded_task_name(row),
        **{key: row[key] for key in ("wake_summary", "wake_summary_own", "fold_read", "read_spans", "schedule_name")
           if row.get(key) and not (report and key.startswith("wake_summary"))},
        **({} if report else summary_name_word(row)),  # from the whole result, which this row does not keep
        "outcome_authority": "canonical_task_result_after_finalization",
        # Memory stamps copy the recorded objective; readers interpret it using answer provenance.
        "outcome_axes": row.get("outcome_axes") or {}, "reason_code": str(row.get("reason_code") or ""),
        **({"delegated_runs_unreconciled": row["delegated_runs_unreconciled"]}
           if isinstance(row.get("delegated_runs_unreconciled"), list) else {}),
        "_result_text_present": (isinstance(row.get("result"), str) and bool(row["result"]))
        if "result" in row else row.get("_result_text_present") is True,
        "terminal_origin": str(row.get("terminal_origin") or ""),
        **{key: dict(row[key]) for key in ("cancel_origin", "finalization_recovery", "review_overrides") if isinstance(row.get(key), dict) and row[key]},
        **outcome_ending.accepted_wrap_up(row),
        "result_ref": {"kind": "task_result", "task_id": tid, "reader": "get_task_result"}, "text": text, **work_label(row),
        **({"reason_detail": verdict} if verdict else {}),
        "completion_notice": notice,
        **({"terminal_projection_token": ready["token"]} if ready.get("token") else {}),
        # The typed delivery disposition the browser card renders (log_events.terminalDeliveryClause).
        **({"terminal_delivery": delivery} if delivery else {}),
    }
    if isinstance(row.get("model_execution"), dict):
        result["model_execution"] = dict(row["model_execution"])
    from ouroboros.history_retention import retention_summary

    retention = retention_summary(row)
    if retention:
        result["history_retention"] = retention
    return result


def terminal_delivery_card_fields(delivery) -> dict:
    """The saved card and a live repaint keep the same bounded delivery facts."""
    return {key: value for key, value in (delivery or {}).items()
            if key in ("state", "delivery_id", "chat_id", "preserved_path", "scope", "registry")
            or (key == "reason" and value == FIRST_SEND_UNCONFIRMED and delivery.get("state") == "exhausted"
                and delivery.get("scope") != "task")}


def _already_in_chat(root: Any, row: dict, *, since_ts: str = "") -> dict | None:
    """The task's earlier publication by summary id and readiness token.

    Row timestamps never limit this lookup: delayed worker rows can be backdated.
    The indexed task probe replaces archive-time bounds; ``since_ts`` remains a
    caller-compatible argument. A miss during import is unknown and keeps the debt.
    """
    from ouroboros import dialogue_store as ds

    task_id = str(row.get("task_id") or "")
    if not task_id:
        raise ValueError("a terminal projection must name its task")
    for entry in ds.iter_probes(root, "chat", [("task_id", task_id)], newest_first=True):
        if (entry.row.get("summary_id") == row["summary_id"]
                and entry.row.get("terminal_projection_token") == row.get("terminal_projection_token")
                and (row.get("summary_kind") != "terminal_result_projection" or same_attempt_witness(
                    row["terminal_time"]["attempt"], (entry.row.get("terminal_time") or {}).get("attempt")))):
            return entry.row
    ds.require_imported(root, "chat")
    return None


def _append_project(root: Any, tid: str, task: dict, event: dict, *,
                    stored: dict | None = None, minted_now: bool = False, receipts: dict | None = None,
                    may_save=None) -> bool:
    from ouroboros import project_dialogue as dialogue
    from ouroboros.project_completion_facts import recorded_attempt, sent_room

    if stored is None:
        stored, minted_now = _prepare(root, tid, task, event)
        stored = _place_root(root, tid, task, stored)
    if not stored or not _settled(stored):
        return False
    effective = {**task, **stored, "task_id": tid}
    is_root = _lineage(tid, effective)["is_root_task"]
    ready = stored.get("canonical_terminal_projection_ready") or {}
    marker = stored.get("canonical_terminal_projection")
    if isinstance(marker, dict) and (not ready or marker.get("token") == ready.get("token")):
        return False
    delivery = event.get("terminal_delivery") or {}
    placement = _placement(stored)
    if is_root:
        if not ready:
            return False
        if receipts is None:  # its own outbox read also binds the recovered answer this row then describes
            stored, receipts = _bound_from_snapshot(root, tid, stored)
            effective = {**task, **stored, "task_id": tid}
            cause, receipts = _publication_inputs(root, tid, task, stored, receipts=receipts)
            if cause:
                return False
        chat = placement and (placement["bound_chat"] or placement["chat_id"])
        delivery = current_answer_delivery(root, stored, receipts=receipts, destination_chat_id=chat)
    rooms = (lambda *_: placement["bound_chat"]) if placement else None
    sent_to = sent_room(root, {**stored, "task_id": tid}, receipts, rooms=rooms) if is_root else None
    clock = ready.get("terminal_time") or terminal_time_fact(stored)
    row = _project_row(tid, effective, {key: event[key] for key in ("ts", "chat_id") if key in event},
                       {**ready, "terminal_time": clock}, delivery=delivery, sent_to=sent_to)
    # A readiness minted in this very call has no row yet: nothing to scan for.
    retryable = is_root or event.get("_resume_child_projection") is True
    existing_row = None if minted_now or not retryable else _already_in_chat(root, row)
    if existing_row:
        row = existing_row  # append/receipt crash: retain actual publication time
    else:
        if may_save is not None and not may_save():
            return False
        # An ordinary child has no readiness; a Restart continuation is owned by its outbox receipt.
        if not dialogue.append_canonical_task_summary(root, row, **({} if retryable else {"retained": True})):
            return False

    def receipt(current: dict, _patch: dict):
        if (sent_to is not None and (current.get("result") != stored.get("result")
                                     or recorded_attempt(current) != recorded_attempt(stored))):
            return None
        if (_witness(current) != _witness(stored)
                or current.get("canonical_terminal_projection_ready") != stored.get("canonical_terminal_projection_ready")):
            return None
        return {"status": current["status"], "canonical_terminal_projection": {
            "summary_id": row["summary_id"], "summary_kind": row["summary_kind"],
            "written_at": row["ts"], "chat_id": row["chat_id"],
            "attempt": _attempt(stored), **({"token": ready["token"]} if ready.get("token") else {}),
            **({"terminal_delivery": row["terminal_delivery"]} if row.get("terminal_delivery") else {}),
            **({"answer_sent_to": sent_to, "task_attempt": recorded_attempt(stored)} if sent_to is not None else {}),
        }}

    if may_save is not None and not may_save():
        return not existing_row  # the chat source survived; do not start the receipt write past grace
    written = write_task_result(root, tid, stored["status"], strict_existing_dict=True, _field_projector=receipt)
    # ACK repaints a bound recovery; a live task_done's mint rides its frame, an unframed recovery pass repaints itself.
    if (is_root and row.get("type") == "task_summary" and row.get("quiet_effective") is not True
            and not (minted_now and event.get("_live_task_done")) and isinstance(written, dict)
            and (written.get("canonical_terminal_projection") or {}).get("summary_id") == row["summary_id"]
            and (not isinstance(recovery := written.get("finalization_recovery"), dict) or (
                ready.get("live_recovery") and recovery.get("delivery_bound") is not True and not event.get("_live_task_done")))):
        _refresh_card(root, {**written, "task_id": tid}, recorded_attempt(written), rooms=rooms)
    return not existing_row


def append_terminal_projection(root: Any, tid: str, task: dict, event: dict, *, result: dict | None = None,
                               may_save=None) -> bool:
    if may_save is not None and not may_save():
        return False
    with _publication_lock(root, tid) as acquired:
        if not acquired:
            return False
        if may_save is not None:  # a known child's view, never a new lifecycle
            from ouroboros.store import LOCK_NAME, StoreBusy, busy as sqlite_busy

            carried = result if isinstance(result, dict) and _settled(result) else None
            try:
                stored = load_task_result(root, tid, strict=True) or {}
            except StoreBusy as error:
                if (carried is None or error.reason != "contention" or not (error.lock_name == LOCK_NAME or
                        error.lock_name is None and getattr(error.__cause__, "store_phase", None) == "acquire"
                        and sqlite_busy(error.__cause__, exact=True))):
                    raise
                stored = carried  # task_done validated this attempt's result before the notice
            if (not _settled(stored) or _lineage(tid, {**task, **stored})["is_root_task"]
                    or carried is not None and (_witness(stored), stored.get("result")) != (_witness(carried), carried.get("result"))):
                return False
            return _append_project(root, tid, task, event, stored=stored, may_save=may_save)
        # Compatibility callers may hand over the first terminal observation.
        # Persist it before readiness/effects; never overwrite existing authority.
        if result and _settled(result) and load_task_result(root, tid, strict=True) is None:
            fields = {**(task or {}), **result}
            status = fields.pop("status")
            fields.pop("task_id", None)
            write_task_result(root, tid, status, create_only=True, strict_existing_dict=True,
                              _terminal_time_source=result, **fields)
        return _append_project(root, tid, task or {}, event or {})


def retain_main_delivery(root: Any, tid: str, event: dict, *, receipts=None) -> dict:
    """Keep the exact Main publication and its address in canonical readiness.

    The bounded transport outbox is a cache. This existing result obligation
    owns recovery until the sender confirms the durable chat append.
    """
    stored = load_task_result(root, tid, strict=True) or {}
    ready = stored.get("canonical_terminal_projection_ready")
    if not isinstance(ready, dict):
        return event  # legacy caller; normal terminal settlement has readiness
    saved = ready.get("main_delivery")
    if isinstance(saved, dict) and isinstance(saved.get("event"), dict):
        return completion_event_view(root, dict(saved["event"]), stored, receipts=receipts)
    retained = {**event, "ts": event.get("ts") or utc_now_iso(), "terminal_projection_token": ready["token"]}

    def retain(current, _patch):
        if current.get("canonical_terminal_projection_ready") != ready:
            return None
        return {"status": current["status"], "canonical_terminal_projection_ready": {
            **ready, "main_delivery": {"event": retained, "attempts": 0}}}

    updated = write_task_result(root, tid, stored["status"], strict_existing_dict=True,
                                _field_projector=retain)
    saved = (updated.get("canonical_terminal_projection_ready") or {}).get("main_delivery")
    if not isinstance(saved, dict) or not isinstance(saved.get("event"), dict):
        raise RuntimeError("Main publication readiness changed before retention")
    return dict(saved["event"])


def claim_main_delivery(root: Any, event: dict) -> bool:
    """Persist retry timing before queue exposure; caps delay, never erases debt.

    This schedule survives outbox eviction, restart and five failed transport
    attempts. A failed queue put also consumes its slot, preventing busy loops.
    """

    token = event.get("terminal_projection_token")
    if not token:
        return True
    tid = str(event.get("task_id") or "")
    stored = load_task_result(root, tid, strict=True) or {}
    ready = stored.get("canonical_terminal_projection_ready")
    delivery = ready.get("main_delivery") if isinstance(ready, dict) else None
    if (not isinstance(delivery, dict) or ready.get("token") != token
            or delivery.get("event", {}).get("delivery_id") != event.get("delivery_id")):
        return False
    attempts = int(delivery.get("attempts") or 0)
    if attempts:
        from ouroboros.terminal_outbox import _read_registry
        from supervisor.progress_delivery import _disposition, delivery_key, first_send_unconfirmed

        # A busy result writer or Restart can leave the exact first-send close in the transport registry alone.
        state, row = _disposition(_read_registry(root), event)
        if isinstance(row.get("emitted"), dict):
            return False  # the existing receipt repair owns a returned send
        if state == "exhausted" and row.get("reason") == FIRST_SEND_UNCONFIRMED:
            if row.get("task_id") == tid and type(row.get("chat_id")) is int and row["chat_id"] == 1:
                acknowledge_main_delivery(root, row["delivery_id"], task_id=tid, chat_id=1,
                                          publication_token=token, disposition=FIRST_SEND_UNCONFIRMED)
            return False
        if first_send_unconfirmed(delivery_key(root, event), event):
            return False  # the handler still owes the exact close to the outbox
    last = str(delivery.get("last_attempt_at") or "")
    if last:
        stamped = datetime.fromisoformat(last.replace("Z", "+00:00"))
        if stamped.tzinfo is None:
            stamped = stamped.replace(tzinfo=timezone.utc)
        delay = min(3600, 60 * 2 ** min(max(attempts - 1, 0), 6))
        if (datetime.now(timezone.utc) - stamped).total_seconds() < delay:
            return False
    claimed = False

    def claim(current, _patch):
        nonlocal claimed
        if current.get("canonical_terminal_projection_ready") != ready:
            return None
        claimed = True
        return {"status": current["status"], "canonical_terminal_projection_ready": {
            **ready, "main_delivery": {**delivery, "attempts": attempts + 1,
                                      "last_attempt_at": utc_now_iso()}}}

    write_task_result(root, tid, stored["status"], strict_existing_dict=True, _field_projector=claim)
    return claimed


def main_delivery_recorded(root: Any, delivery_id: str, *, task_id: Any, publication_token: Any = None,
                           include_unconfirmed: bool = False) -> bool:
    """Canonical receipt outlives the bounded delivered-id registry; the caller names the task
    (the event's typed ``task_id``), never the outbox parsing an id."""
    if not str(task_id or ""):
        return False
    row = load_task_result(root, str(task_id), strict=True) or {}
    marker = row.get("canonical_terminal_projection")
    return (isinstance(marker, dict) and (marker.get("main_disposition") == "delivered"
            or include_unconfirmed and marker.get("main_disposition") == FIRST_SEND_UNCONFIRMED)
            and marker.get("main_delivery_id") == delivery_id
            and (publication_token is None or marker.get("token") == publication_token))


def main_delivery_current(root: Any, task_id: str, publication_token: str) -> bool:
    """An obsolete queued attempt cannot publish into a newer logical outcome."""
    row = load_task_result(root, task_id, strict=True) or {}
    ready = row.get("canonical_terminal_projection_ready")
    current = ready if isinstance(ready, dict) else row.get("canonical_terminal_projection")
    return (isinstance(current, dict) and current.get("token") == publication_token
            and current.get("main_disposition") != FIRST_SEND_UNCONFIRMED)


def acknowledge_main_delivery(root: Any, delivery_id: str, *, task_id: Any, chat_id: Any = None,
                              publication_token: Any = None, disposition: str = "delivered") -> None:
    """Retire the exact debt after a strict send return or its recorded unconfirmed first attempt."""
    tid = str(task_id or "")
    if not tid or chat_id not in (None, 1) or not publication_token or (
            disposition != "delivered" and (disposition != FIRST_SEND_UNCONFIRMED or type(chat_id) is not int)):
        return
    stored = load_task_result(root, tid, strict=True) or {}
    if not stored:
        return

    def acknowledge(current, _patch):
        ready, marker = current.get("canonical_terminal_projection_ready"), current.get("canonical_terminal_projection")
        delivery = ready.get("main_delivery") if isinstance(ready, dict) else None
        if not isinstance(marker, dict) or marker.get("token") != publication_token:
            return None
        if isinstance(delivery, dict):
            if ready.get("token") != publication_token or delivery.get("event", {}).get("delivery_id") != delivery_id:
                return None
        elif (ready is not None or disposition != "delivered" or marker.get("main_disposition") != FIRST_SEND_UNCONFIRMED
              or marker.get("main_delivery_id") != delivery_id or not same_attempt_witness(_attempt(current), marker.get("attempt"))):
            return None
        return {"status": current["status"], "canonical_terminal_projection_ready": None,
                "canonical_terminal_projection": {**marker, "main_disposition": disposition,
                    "main_delivery_id": delivery_id, "main_chat_id": 1,
                    **({"main_delivered_at": utc_now_iso()} if disposition == "delivered" else {})}}

    write_task_result(root, tid, stored["status"], strict_existing_dict=True, _field_projector=acknowledge)


def clear_terminal_projection_obligation(root: Any, tid: str, expected: dict, disposition: str) -> bool:
    """CAS the complete readiness token and canonical attempt/checkpoint witness."""
    if disposition != "ineligible":
        return False
    cleared = False

    def retire(current: dict, _patch: dict):
        nonlocal cleared
        ready = expected.get("canonical_terminal_projection_ready")
        marker = current.get("canonical_terminal_projection")
        if (not isinstance(ready, dict) or not isinstance(marker, dict)
                or current.get("canonical_terminal_projection_ready") != ready
                or marker != expected.get("canonical_terminal_projection")
                or _witness(current) != _witness(expected) or _open(current)
                or not _files_ready(root, tid, current)
                or marker.get("token") != ready.get("token")):
            return None
        cleared = True
        return {"status": current["status"], "canonical_terminal_projection_ready": None,
                "canonical_terminal_projection": {**marker, "main_disposition": disposition}}

    write_task_result(root, tid, str(expected.get("status") or "completed"),
                      strict_existing_dict=True, _field_projector=retire)
    return cleared


def _unregistered_id(tid: str, stored: dict) -> str | None:
    """An exact unregistered ID, None while the exception's producer owes a decision, else ''."""
    from ouroboros.task_finalization import UNREGISTERED_FINAL_DELIVERY

    marker = stored.get(UNREGISTERED_FINAL_DELIVERY)
    if not isinstance(marker, dict):
        return ""
    from ouroboros.project_completion_facts import recorded_attempt

    attempt, did = marker.get("task_attempt"), marker.get("delivery_id", "")
    if type(attempt) is not int or attempt != recorded_attempt(stored):
        return ""
    if did is None:
        return None
    if isinstance(did, str) and did.startswith(f"final:{tid}:") and did.count(":") == 2:
        return did
    return ""


def _unregistered_answer_live(root: Any, tid: str, delivery_id: str | None) -> bool:
    """Only the serving supervisor can rule out live custody; each stage hands on to the next.

    A producer can still own an unqueued answer (selected publication, buffered
    nonblocking return). The bus keeps the id through dispatch, then a local
    fence can own it until its registry handoff. Read the registry AFTER these
    observations: an older empty snapshot plus a just-cleared fence proves nothing.
    """
    from ouroboros.store import acquisition_budget
    from ouroboros.unanswered_owner_mail import producer_may_send
    from supervisor import progress_delivery, queue, workers
    from supervisor.event_observation import delivery_outstanding

    if not queue.owns_live_queue(root):
        return True  # a worker or maintenance child cannot see the serving process's fences
    with acquisition_budget(0):
        if producer_may_send(tid):
            return True
    try:
        bus = workers.get_event_q(create=False)
    except RuntimeError:
        return True  # no current bus witness, including a lost generation
    # The producer may have sent F before the refused result write could record its exact id.
    family = delivery_id is None
    key = f"final:{tid}" if delivery_id is None else delivery_id
    return (delivery_outstanding(bus, key, family=family) is not False
            or progress_delivery.holds_answer(root, key, family=family))


def terminal_answer_publication_pending(root: Any, tid: str, row: dict) -> bool:
    """The foreground's local hold; settlement reads the durable disposition separately."""
    from supervisor import progress_delivery

    return (row.get("status") in ("completed", "failed") and progress_delivery.has_held()
            and progress_delivery.holds_task_terminal(root, tid))


def terminal_answer_page_view(root: Any, *, held=None, registry=None):
    """One live snapshot and one lazy outbox read for a page or detail: a root's open card or a child's exact answer."""
    from functools import cache
    from ouroboros.project_completion_facts import child_answer_debts, publication_for_attempt, recorded_attempt
    from ouroboros.task_finalization import quiet_finish
    from supervisor.progress_delivery import held_terminal_answers
    from supervisor.terminal_delivery import _read_registry, terminal_answer_receipts

    registry = registry or cache(lambda: _read_registry(root))
    custody = cache(lambda: held_terminal_answers(root)) if held is None else lambda: held
    kept = cache(lambda: child_answer_debts(registry))  # the child answers the outbox owes, one pass per page

    def pending(tid, row):
        if row.get("status") not in ("completed", "failed") or not _settled(row) or quiet_finish(row):
            return False
        ready = row.get("canonical_terminal_projection_ready")
        current = isinstance(ready, dict) and ready.get("attempt") == _attempt(row) and bool(ready.get("token"))
        if (published := publication_for_attempt(row)) and (not current or published.get("token") == ready["token"]):
            return False  # this attempt's canonical publication outranks an earlier live snapshot
        if (tid, recorded_attempt(row)) in custody():
            return True
        if not _lineage(tid, row)["is_root_task"]:  # a child owes its exact answer: held now, or kept over a Restart
            return (tid, recorded_attempt(row)) in kept()
        # The transition owes the card before readiness; its unregistered send may still be with the producer or bus.
        return _recorded_card_debt(row) and (_unregistered_id(tid, row) != "" or
            terminal_answer_receipts(root, tid, registry=registry).get("state") == "owed")

    return pending


def _publication_inputs(root: Any, tid: str, task: dict | None, stored: dict,
                        receipts: dict | None = None) -> tuple[str, dict]:
    """Check readiness, then obtain the delivery facts this Project or Main publication may state."""
    if _open(stored):
        return "synthesis_open", {}
    if not _settled(stored):
        return "not_settled", {}
    if not _files_ready(root, tid, stored, task=task):
        return "child_files", {}
    if terminal_answer_publication_pending(root, tid, stored):
        return "live_terminal_answer", {}
    did = _unregistered_id(tid, stored)
    if did != "":
        live = _unregistered_answer_live(root, tid, did)
        if did is None:
            if live:
                return "live_terminal_answer", {}
            # It may have chosen a final since `stored`. No absence from here can speak for a changed result.
            from ouroboros.store import acquisition_budget
            with acquisition_budget(0):
                current = load_task_result(root, tid, strict=True) or {}
            if current.get("updated_at") != stored.get("updated_at") or _unregistered_id(tid, current) is not None:
                return "live_terminal_answer", {}
        receipts = _delivery_disposition(root, tid, unregistered_id=did or "")
        if receipts.get("state") != "owed" and not receipts.get("_unregistered_closed"):
            if live:
                return "live_terminal_answer", receipts
            # For example: a successor supervisor has no producer, bus frame or fence after a crash.
            # The attempt's result may be shown, with no claim that its unregistered answer reached anyone.
            receipts["_unregistered_unconfirmed"] = True
    elif receipts is None:
        receipts = _delivery_disposition(root, tid)
    return ("terminal_delivery" if receipts.get("state") == "owed" else ""), receipts


def delivery_registry_stamp(root: Any) -> list | None:
    """The identity of ``supervisor.terminal_delivery``'s registry file, ``None`` when absent: every
    write replaces the file (``update_json_locked``), so an equal stamp is an unchanged registry."""
    try:
        info = (pathlib.Path(root) / "state" / "terminal_deliveries.json").stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return ["unreadable", exc.errno]
    return [info.st_ino, info.st_size, info.st_mtime_ns]


def rest_deferral(rest: Any, task_id: str, waits: dict) -> None:
    """Rest a projection member on the cause ``settle_terminal_projection`` recorded in WAITS
    (``obligations.DutyRest``); a deferral without one (a held lock, an owed Main delivery this
    call re-queued, a failure) is examined again by the next pass."""
    # An uninsured fence or bus owner can disappear without a result/registry write.
    if rest is not None and waits.get("on") not in (None, "", "live_terminal_answer"):
        rest.wait(task_id, waits["on"], inputs=("terminal_deliveries",) if waits["on"] == "terminal_delivery" else ())


def _main_mirror_already_delivered(stored: dict, done: dict, *, delivery: dict | None = None) -> bool:
    """True when a clean ``done`` root already sent its latest live message to Main and chose
    ``finish_task(silent=true)`` with no host notice, salvage, delivery warning, or review/outcome caveats."""
    from ouroboros import project_dialogue as dialogue
    from ouroboros.review_overrides import WORK_KEY, card_line
    from ouroboros.task_finalization import HOST_AUTHORED_TERMINAL_ORIGINS, terminal_host_notice_text

    if stored.get("wake_silent") is not True or stored.get("main_message_sent_latest") is not True:
        return False
    if stored.get("terminal_origin") in HOST_AUTHORED_TERMINAL_ORIGINS or terminal_host_notice_text(stored):
        return False
    if stored.get("finalization_recovery") or stored.get("delegated_runs_unreconciled"):
        return False
    if isinstance(delivery, dict) and delivery.get("state") in {"exhausted", "unknown"}:
        return False
    if card_line(stored.get(WORK_KEY) or done.get(WORK_KEY)):
        return False
    if dialogue.outcome_phase(stored, done) != "done":
        return False
    return not dialogue._completion_verdict(stored, done, include_review_details=False)


def settle_terminal_projection(drive_root: Any, task_id: str, *, task: dict | None = None,
                               event: dict | None = None, event_queue: Any = None,
                               prepare: bool = True, waits: dict | None = None) -> str:
    """Publish under one lock. Only task_done and recovery mint readiness, never a delivery ACK.
    A late ACK binds from its own snapshot. Uninsured answers recheck after custody. Only durable
    inputs may rest on the cause in waits, because live owners can disappear without a write."""
    from ouroboros import project_dialogue as dialogue
    from ouroboros.install_identity import StoreForeign, require_task_roots

    tid = str(task_id or "").strip()
    waits = {} if waits is None else waits
    if not tid:
        return SETTLEMENT_NONE
    try:
        with _publication_lock(drive_root, tid) as acquired:
            if not acquired:
                if not prepare:  # the holder decides from its own read; a receipt landed since binds now
                    current = load_task_result(drive_root, tid, strict=True) or {}
                    if _unbound_identity(current) is not None or _pending_finish(current):
                        require_task_roots({**(task or {}), **current})
                        _bound_from_snapshot(drive_root, tid, current)
                return SETTLEMENT_DEFERRED
            if prepare:
                stored, minted_now = _prepare(drive_root, tid, task or {}, event or {})
            else:
                stored, minted_now = load_task_result(drive_root, tid, strict=True) or {}, False
                require_task_roots({**(task or {}), **stored})
            # Includes the receipt-only re-entry after the answer ack, when nothing is owed.
            stored, receipts = _bound_from_snapshot(drive_root, tid, stored)
            stored = _place_root(drive_root, tid, task, stored)
            ready = (stored or {}).get("canonical_terminal_projection_ready")
            if not isinstance(ready, dict) or is_reconciled_presence_placeholder(stored):
                waits["on"] = "project_phase" if stored is None else "nothing_owed"
                return SETTLEMENT_DEFERRED if stored is None else SETTLEMENT_NONE
            marker = stored.get("canonical_terminal_projection")
            if not isinstance(marker, dict) or marker.get("token") != ready.get("token"):
                cause, receipts = _publication_inputs(drive_root, tid, task, stored, receipts=receipts)
                if cause:
                    waits["on"] = cause
                    return SETTLEMENT_DEFERRED
                _append_project(drive_root, tid, task or {}, event or {}, stored=stored,
                                minted_now=minted_now, receipts=receipts)
                # Project IO may have advanced the answer or introduced new debt: Main's decision reads afresh.
                stored = load_task_result(drive_root, tid, strict=True) or {}
                ready = stored.get("canonical_terminal_projection_ready")
                marker = stored.get("canonical_terminal_projection")
                if not isinstance(ready, dict) or not isinstance(marker, dict) or marker.get("token") != ready.get("token"):
                    return SETTLEMENT_DEFERRED
                stored, receipts = _bound_from_snapshot(drive_root, tid, stored)
            cause, receipts = _publication_inputs(drive_root, tid, task, stored, receipts=receipts)
            if cause:
                waits["on"] = cause
                return SETTLEMENT_DEFERRED
            effective = {**(task or {}), **stored, "id": tid}
            done = {**(event or {}), **stored, "ts": ready["task_done_ts"], "chat_id": ready["chat_id"]}
            from ouroboros.presence_recovery import call_start_failure
            from ouroboros.task_finalization import quiet_finish

            already_quiet = bool(call_start_failure(stored)) or quiet_finish(stored)
            if not already_quiet:
                placement = _placement(stored)
                source_delivery = current_answer_delivery(drive_root, stored, receipts=receipts,
                    destination_chat_id=placement and (placement["bound_chat"] or placement["chat_id"]))
                already_quiet = _main_mirror_already_delivered(stored, done, delivery=source_delivery)
            if already_quiet:
                disposition = dialogue.MAIN_MIRROR_INELIGIBLE
            else:
                disposition, _queued = dialogue.project_completion_delivery_outcome(
                    drive_root, done, tid, effective, stored, done, event_queue=event_queue,
                    receipts=receipts)
            if clear_terminal_projection_obligation(drive_root, tid, stored, disposition):
                return SETTLEMENT_SETTLED
            if main_delivery_recorded(drive_root, f"project-completion:{tid}", task_id=tid,
                                      publication_token=ready["token"], include_unconfirmed=True):
                return SETTLEMENT_SETTLED
            return SETTLEMENT_DEFERRED
    except StoreForeign:
        raise
    except Exception:
        log.warning("Terminal projection deferred for %s", tid, exc_info=True)
        return SETTLEMENT_DEFERRED


def terminal_projection_owed(task_id: str, row: dict) -> bool:
    """Both recovery passes check card debt before mailbox capture. Open synthesis owns its continuation."""
    return _card_owed(task_id, row) and not _open(row)


def _card_owed(task_id: str, row: dict) -> bool:
    """A root's card for this attempt is owed and not yet published: ready now, or once its open synthesis closes."""
    return bool(row) and _settled(row) and _recorded_card_debt(row) and _lineage(task_id, row)["is_root_task"]


def _recorded_card_debt(row: dict) -> bool:
    if isinstance(row.get("canonical_terminal_projection_ready"), dict):
        return True  # existing readiness remains eligible across protocol upgrades
    if row.get("canonical_terminal_projection_origin") != "terminal_transition":
        return False
    # Terminal status alone is historical, not proof of new debt. Pre-protocol Project receipts belong to the
    # legacy Main sender; do not replay those historical rows after delivered IDs age out.
    marker = row.get("canonical_terminal_projection")
    return not isinstance(marker, dict) or (attempt := _attempt(row)) != marker.get("attempt", attempt)


def reconcile_terminal_projections(drive_root: Any) -> int:
    """Retry addressed card and Project debts without synthesis. Strict reads isolate a damaged
    sibling. Rest on durable inputs only, never a live owner that could vanish without a write."""
    from ouroboros.obligations import DutyRest, result_rows
    from ouroboros.install_identity import StoreForeign, rest_foreign_member

    rest = DutyRest(drive_root, "terminal_projection", name="terminal_projection",
                    inputs={"terminal_deliveries": delivery_registry_stamp(drive_root)})
    settled = 0
    for row in result_rows(drive_root, "terminal_projection", ids=rest.examine):
        waits = {"on": "nothing_owed"}
        try:
            if row["task_id"] in rest.letters or terminal_projection_owed(row["task_id"], row):
                waits = {}
                settled += settle_terminal_projection(drive_root, row["task_id"], waits=waits) == SETTLEMENT_SETTLED
        except StoreForeign as exc:
            rest_foreign_member(rest, row["task_id"], row, exc)
            continue
        except Exception:
            waits = {}
            log.warning("Terminal projection reconciliation deferred for %s", row["task_id"], exc_info=True)
        rest_deferral(rest, row["task_id"], waits)
    rest.commit()
    return settled


# --- the host stamp of a memory page ------------------------------------------------------------

_TERMINAL_SUMMARIES = frozenset({"terminal_root_projection", "terminal_result_projection"})


def _source_address(address: Any) -> str | None:
    """The text address of the stamp's source row; an entry without a well-formed address has none."""
    from ouroboros.chat_chain import format_address

    try:
        return format_address(address)
    except (KeyError, TypeError, ValueError):
        return None


def _stamp_entry(task_id: str, row: dict, source: str, address: Any = None) -> dict:
    """One task's stamp: the keys every page carries, then optional facts copied from the same source.

    Copy finality, authority and reason from the record, escaping only the host's
    words for display. Keep references exact and the objective's source and reason
    beside its status (author acceptance is not reviewer approval). The full axes
    can hold kilobytes of policy denials and stay at the source.
    """
    entry = {"task_id": task_id, **{key: display_text(str(row.get(key) or ""))
                                   for key in ("status", "outcome", "outcome_phase")}, "source": source,
             "result_ref": row.get("result_ref") or {"kind": "task_result", "task_id": task_id,
                                                      "reader": "get_task_result"}}
    if row.get("reason_detail"):
        entry["review_verdict"] = display_text(str(row["reason_detail"]))
    if isinstance(row.get("outcome_final"), bool):
        entry["outcome_final"] = row["outcome_final"]
    if isinstance(row.get("outcome_authority"), str) and row["outcome_authority"].strip():
        entry["outcome_authority"] = display_text(row["outcome_authority"].strip())
    if row.get("reason_code"):
        entry["reason_code"] = display_text(str(row["reason_code"]))
    axes = row.get("outcome_axes")
    objective = axes.get("objective") if isinstance(axes, dict) else None
    if isinstance(objective, dict) and objective.get("status"):
        entry.update({f"objective_{key}": display_text(str(objective[key]))
                      for key in ("status", "source", "reason") if objective.get(key)})
    if address is not None and (where := _source_address(address)):
        entry["source_address"] = where
    return entry


def _result_entry(root: pathlib.Path, task_id: str) -> dict:
    from ouroboros.project_dialogue import OUTCOME_PHASE_HEADLINE, outcome_phase

    try:
        result = load_task_result(root, task_id, strict=True)  # strict: never moves the file
    except (OSError, ValueError, StoreError):
        result = None
    if not isinstance(result, dict) or not result:
        return {"task_id": task_id, "status": "not_recorded"}
    try:
        phase = outcome_phase(result, {})
    except (KeyError, TypeError, ValueError, AttributeError):
        phase = ""
    return _stamp_entry(task_id, {**result, "outcome_phase": phase,
                                  "outcome": OUTCOME_PHASE_HEADLINE.get(phase, "")}, "task_results")


def stamp_facts(root: Any, task_ids: Iterable[Any], *, rows: Iterable[Any] = ()) -> dict[str, dict]:
    """The host's facts about each task, keyed by task id in the order asked: a page's stamp.

    Prefer a terminal projection to a host facts row among the page's already-read
    ``(address, row[, pos])`` entries, then the strict task result (the file never moves),
    then ``not_recorded``. Within a class use the greatest stream position; if the
    positions tie or either is absent, take the later input. Never scan the chat chain.
    """
    terminal: dict[str, tuple[int | None, Any, dict]] = {}
    host_facts: dict[str, tuple[int | None, Any, dict]] = {}
    for entry in rows:
        address, row = entry[0], entry[1]
        task = str(row.get("task_id") or "")
        if row.get("type") != "task_summary" or not task:
            continue
        kind = row.get("summary_kind")
        if kind in _TERMINAL_SUMMARIES:
            bucket = terminal
        elif kind == "host_task_facts":
            bucket = host_facts
        else:
            continue
        pos = entry[2] if len(entry) >= 3 and isinstance(entry[2], int) else None
        previous = bucket.get(task)
        if previous is None or pos is None or previous[0] is None or pos >= previous[0]:
            bucket[task] = (pos, address, row)
    facts: dict[str, dict] = {}
    for task in dict.fromkeys(str(t) for t in task_ids if str(t or "")):
        latest = terminal.get(task) or host_facts.get(task)
        if latest is not None:
            _pos, address, row = latest
            facts[task] = _stamp_entry(task, row, str(row["summary_kind"]), address)
        else:
            facts[task] = _result_entry(pathlib.Path(root), task)
    return facts


def part_stamp(page_stamps: Iterable[Any]) -> dict:
    """A part's stamp from its member pages' stamps, losing no failure.

    ``counts`` holds how many tasks there are per ``(source, outcome_phase)``;
    ``tasks`` keeps in full every task whose phase is not ``done``, whose stored status is
    ``failed`` (an adopted delivered answer reads ``done``) or whose stamp did not come
    from a terminal projection. A task stamped on two pages counts once, by its later stamp.
    """
    latest: dict[str, dict] = {}
    for stamp in page_stamps:
        for entry in (stamp.get("tasks") if isinstance(stamp, dict) else None) or []:
            if isinstance(entry, dict) and str(entry.get("task_id") or ""):
                latest[str(entry["task_id"])] = entry
    counts = Counter((str(entry.get("source") or ""), str(entry.get("outcome_phase") or ""))
                     for entry in latest.values())
    kept = [entry for entry in latest.values()
            if entry.get("outcome_phase") != "done" or entry.get("status") == "failed"
            or entry.get("source") not in _TERMINAL_SUMMARIES]
    return {"tasks": kept,
            "counts": [{"source": source, "outcome_phase": phase, "tasks": n}
                       for (source, phase), n in sorted(counts.items())],
            "computed_at": utc_now_iso()}
