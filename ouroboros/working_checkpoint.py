"""One rolling working checkpoint per task attempt (#1563, consolidated #1543).

The loop saves the same cognition as an owner wait at five boundaries. ``ready`` repeats only
when the signature (including round) changes. If ``pre_effect`` cannot save, it visibly holds the tool batch
with a typed reason interruptible by Stop, Panic or deadline. ``post_batch`` records completed
results or a continuing no-tool round. ``candidate`` precedes review or delivery. An exact
Resume writes ``resumed`` with the budget tail before it consumes its grant.

The private rolling file under ``source_handles/working/`` has exactly one writer, its attempt's loop;
artifact/evidence scanners skip it. Atomic replacement (temp + ``os.replace``, no fsync) makes no power-loss
promise. Under Keep the old name stays readable until replacement, including on linkless volumes.
``working_checkpoint_encoding`` owns the ``working_shared_v1`` skeleton, the exact public-safe observability
CAS parts shared with request views, and the task-qualified ``working_parts`` manifest (PERSISTENCE).
Its ``{"$shared": <sha256>}`` tokens name exact JSON bytes; other elements stay inline, and a state carrying
a token-shaped dict is written whole. A matching legacy manifest only seeds the union.
Parts are listed before the checkpoint names them; a crash before listing leaves an orphan observability blob.
A frozen copy can be this file itself, as a later body is to write it (#4507): the queue checks its facts, the start its parts.
``read_working`` expands verified parts in bounded groups. ``SharedValueMissing`` means no copy holds the part;
a contended read is not loss. Frozen recovery and pauses completed from it hold the expanded whole.
One live file per attempt retires after a durable result, owed final or exact pause, or after the successor loads its frozen copy.
Freeze alone is not durable ownership. Keep pins the current rolling bytes, or the first publication if none exist.
The loop still rolls its canonical name without pinning each intermediate save.
Only recovery freezes exact bytes in the immutable continuation-source store; retry and restart verify that source.
A live owner wait, exact pause or sleep keeps its own newer source; recovery never prefers the rolling file over it.
The recovery locator carries clock facts to assignment and agent startup,
independently of fresh idle timestamps; legacy sources without an origin keep
fresh-start timing without old exclusions.

Recovery restores cognition only. A tool call of the interrupted batch with no
recorded result is closed as UNKNOWN and never re-executed; content mail
drained but not yet in a saved state (a ``ready`` save, a returned result's
final save, an exact pause's published source) was never acknowledged, so it
is delivered again; an answer the host already owes or delivered (the terminal
delivery registry) is not answered twice — that task is not recovered here.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import pathlib
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

from ouroboros import working_checkpoint_encoding

log = logging.getLogger(__name__)

FILE_PREFIX = "working_checkpoint-a"
WORKING_SHARED_FORMAT = working_checkpoint_encoding.WORKING_SHARED_FORMAT
WORKING_PARTS_CALL_TYPE = working_checkpoint_encoding.WORKING_PARTS_CALL_TYPE
# What a ``_working_recovery`` locator names: a rolling working state, or a parked
# question/review wait's own continuation source (each read by its own contract).
SOURCE_WORKING = "working"
SOURCE_OWNER_WAIT = "owner_wait"
BOUNDARIES = ("ready", "pre_effect", "post_batch", "candidate")
RESUMED = "resumed"
_MODEL_CALL = contextvars.ContextVar("working_model_call", default=None)
HOLD_UNWRITABLE = "working_checkpoint_unwritable"
_TRANSIENT_USAGE = ("_quota_round", "execution_status", "reason_code", "_best_effort_extracted", "budget_pause_hold",
                    "_llm_round_started", "working_checkpoint", "_round_refusals", "_rewrite_sends")  # ``ROUND_REFUSALS_KEY``; ``_SENDS_KEY``: the dead process may have sent more


def _working_dir(root: Any, task_id: str, *, create: bool = False) -> pathlib.Path:
    """Under ``source_handles``: task-private continuation material, never a deliverable
    (every artifact, evidence and patch-capture scanner already skips that subtree)."""
    from ouroboros.artifacts import task_artifact_dir_path

    directory = task_artifact_dir_path(pathlib.Path(root), str(task_id), create=create) / "source_handles" / "working"
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def checkpoint_path(root: Any, task_id: str, attempt: int, *, create: bool = False) -> pathlib.Path:
    return _working_dir(root, task_id, create=create) / f"{FILE_PREFIX}{int(attempt)}.json"


def _root(ctx: Any) -> pathlib.Path:
    return pathlib.Path(getattr(ctx, "budget_drive_root", None) or ctx.drive_root)


def _signature(limit_ctx: Any) -> tuple:
    from ouroboros.loop_output_exhaustion import RECORD_KEYS
    messages, ctx = limit_ctx.messages or [], getattr(getattr(limit_ctx, "tools", None), "_ctx", None)
    tail = hashlib.sha256(repr(messages[-1]).encode("utf-8", "replace")).hexdigest() if messages and messages[-1] is not None else ""
    usage = getattr(limit_ctx, "accumulated_usage", None)
    recovery = json.dumps([usage.get(key) for key in RECORD_KEYS], sort_keys=True, default=repr) if isinstance(usage, dict) else ""
    return (int(getattr(ctx, "task_attempt", 1) or 1), int(limit_ctx.round_idx), id(messages), len(messages), tail,
            getattr(ctx, "_received_owner_grant", None),  # receipt alone can advance a post-batch save
            len(limit_ctx.owner_msg_seen or ()), getattr(getattr(ctx, "_delivery_candidate", None), "revision", None), recovery)


def save_round(limit_ctx: Any, boundary: str) -> bool:
    """Replace this attempt's checkpoint; return False for an unchanged ``ready``
    state or no durable root. Write failures propagate to the caller."""
    if boundary not in BOUNDARIES:
        raise ValueError(f"unknown working checkpoint boundary: {boundary!r}")
    ctx = getattr(getattr(limit_ctx, "tools", None), "_ctx", None)
    if not getattr(ctx, "task_id", None) or not (getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)):
        return False
    if not (root := _root(ctx)).is_dir():
        if getattr(ctx, "_working_checkpoint_seq", 0):
            raise FileNotFoundError(f"Working checkpoint root unavailable: {root}")
        return False  # no durable root was available and this attempt has never saved
    if boundary == "ready" and getattr(ctx, "_working_checkpoint_signature", None) == _signature(limit_ctx):
        return False
    _write(ctx, limit_ctx, boundary)
    return True


def save_resumed(tools: Any, state: Dict[str, Any], messages: list, trace: dict, usage: dict, seen: set) -> None:
    """An exact Resume's restored continuation, before ``resume_paused_loop`` consumes the grant.

    It never skips: it returns once the replace landed and raises otherwise, so
    the caller holds the unconsumed grant. It acknowledges no mail. It runs before
    the route rebinds, so it keeps the source's model role, not the new worker's.
    """
    from types import SimpleNamespace

    resume_point = state.get("resume_point") or {}
    _write(tools._ctx, SimpleNamespace(
        tools=tools, messages=messages, llm_trace=trace, accumulated_usage=usage, owner_msg_seen=seen,
        round_idx=int(state["round_idx"]), tool_schemas=state["tool_schemas"],
        budget_tail=str(resume_point.get("budget_tail") or "tool")),
        "candidate" if resume_point.get("phase") == "candidate" else RESUMED, resumed_from=state)


def _write(ctx: Any, limit_ctx: Any, boundary: str, *, model_call: Any = None,
           resumed_from: Optional[Dict[str, Any]] = None) -> None:
    from ouroboros.budget_pause import pending_tool_call_ids
    from ouroboros.owner_wait import continuation_state
    from ouroboros.utils import utc_now_iso, write_bytes_atomic

    signature = _signature(limit_ctx)
    started = time.perf_counter()
    usage = limit_ctx.accumulated_usage
    seq = int(getattr(ctx, "_working_checkpoint_seq", 0) or 0) + 1
    state = continuation_state(
        ctx, limit_ctx.messages, limit_ctx.llm_trace if isinstance(limit_ctx.llm_trace, dict) else {},
        {key: value for key, value in usage.items() if key not in _TRANSIENT_USAGE},
        int(limit_ctx.round_idx), list(limit_ctx.tool_schemas or []), set(limit_ctx.owner_msg_seen or ()))
    if model_call is not None:  # a provisional alternative can checkpoint before route adoption
        from ouroboros.lead_fact import fallback_cause, fallback_trial_choice, primary_snapshot

        state["messages"] = list(model_call.messages)  # retain dated selection facts, not the mutable fit handle
        state["tool_schemas"] = list(model_call.tool_schemas or [])
        role = model_call.model_role or state["context_model_role"]
        state["route"].update(active_model=model_call.active_model, active_model_override=model_call.active_model,
                              active_use_local=model_call.active_use_local, active_use_local_override=model_call.active_use_local,
                              active_context_mode=model_call.active_context_mode, active_role_override=role)
        state["context_model_role"] = role
        if (primary := getattr(model_call, "fallback_is_primary", None)) is not None:
            state["route"].update(route_choice=fallback_trial_choice(ctx, model_call), _route_facts_pending="",
                                  _lead_role=role, _lead_cause=fallback_cause(model_call.fallback_entry_failure or {}),
                                  _lead_return_from=None, _lead_episode=None if primary else {"primary": primary_snapshot(ctx)})
            if not primary:
                state["route"]["route_wait_on_primary"] = False
    if resumed_from is not None:  # before rebind on either Resume boundary; the plan is still the new worker's
        from ouroboros.context_fit import carried_start

        state["context_model_role"] = str(resumed_from.get("context_model_role") or "")
        state["context_start"] = list(carried_start(resumed_from.get("context_start")))  # source's start, or unknown
    state["working"] = {"boundary": boundary, "seq": seq, "saved_at": utc_now_iso(),
                        "budget_tail": getattr(limit_ctx, "budget_tail", "tool"),
                        "pending_tool_call_ids": pending_tool_call_ids(state["messages"])}
    if boundary == "post_batch" and (batch := getattr(ctx, "_waiting_questions", None)):
        # The first park write may never land. The completed batch already knows its cards.
        state["working"].update(question_wait_id=uuid.uuid4().hex, quiz_ids=list(batch))
        if prior := getattr(ctx, "_last_returned_wait_id", None):
            state["working"]["previous_wait_id"] = prior
    degraded: List[str] = []

    def opaque(value: Any) -> Dict[str, str]:
        # A live-only handle (never cognition) cannot cross a process; it is named,
        # never invented, and recovery discloses that the state carried it.
        degraded.append(type(value).__name__)
        return {"__unserializable__": type(value).__name__}

    def encode(value: Any) -> bytes:  # half a surrogate pair in anything the state holds stays its JSON escape, not a hold
        return json.dumps(value, ensure_ascii=False, default=opaque).encode("utf-8", "backslashreplace")

    data, whole_bytes, parts_written = working_checkpoint_encoding.encode_working(ctx, _root(ctx), state, encode)
    if degraded:
        state["working"]["opaque_values"] = sorted(set(degraded))
        data, whole_bytes, more = working_checkpoint_encoding.encode_working(ctx, _root(ctx), state, encode)
        parts_written += more
    encoded = time.perf_counter()
    path = checkpoint_path(_root(ctx), ctx.task_id, int(getattr(ctx, "task_attempt", None) or 1), create=True)
    if seq == 1:
        from ouroboros.saved_state_retirement import write_first_rolling
        write_first_rolling(_root(ctx), ctx.task_id, path, data)
    else:
        write_bytes_atomic(path, data)
    written = time.perf_counter()
    ctx._working_checkpoint_seq, ctx._working_checkpoint_signature = seq, signature
    ctx._working_question_wait_id = state["working"].get("question_wait_id")
    ctx._working_checkpoint_trial = getattr(model_call, "fallback_is_primary", None) is not None  # a trial's claim
    stats = usage.setdefault("working_checkpoint", {"saves": 0, "max_bytes": 0, "encode_ms": 0.0, "write_ms": 0.0,
                                                    "parts_written": 0})
    stats.update(saves=stats["saves"] + 1, last_bytes=len(data), max_bytes=max(stats["max_bytes"], len(data)),
                 last_whole_bytes=whole_bytes, parts_written=stats.get("parts_written", 0) + parts_written,
                 last_boundary=boundary, encode_ms=round(stats["encode_ms"] + (encoded - started) * 1000, 3),
                 write_ms=round(stats["write_ms"] + (written - encoded) * 1000, 3))


def save_or_log(limit_ctx: Any, boundary: str) -> bool:
    """A non-gating boundary: a failed write is disclosed and retried at the next one."""
    try:
        return save_round(limit_ctx, boundary)
    except Exception:
        log.warning("Working checkpoint (%s) unwritten for %s", boundary,
                    getattr(getattr(getattr(limit_ctx, "tools", None), "_ctx", None), "task_id", ""), exc_info=True)
        return False


def save_before_effects(limit_ctx: Any, boundary: str = "pre_effect") -> None:
    """A gating boundary: what follows it (a tool of this batch; a cut batch's update and next request after its
    ``post_batch``) waits on the typed hold until its state is saved. A task with no durable root saves nothing."""
    from ouroboros.budget_pause import _hold_until

    ctx = limit_ctx.tools._ctx
    _hold_until(ctx, limit_ctx.accumulated_usage, HOLD_UNWRITABLE,
                lambda: save_round(limit_ctx, boundary), rail="working_checkpoint")


@contextlib.contextmanager
def model_call_scope(limit_ctx: Any):
    """Bind the loop's existing checkpoint writer for write-ahead call allowances, and the work's own note for a
    send of this call that waits in the install's model queue (``model_concurrency.slot_wait_notes``)."""
    from ouroboros.loop_transport import SLOT_WAITED_KEY, slot_wait_note
    from ouroboros.model_concurrency import slot_wait_notes

    emit = getattr(getattr(getattr(limit_ctx, "tools", None), "_ctx", None), "emit_progress_fn", None)
    usage = getattr(limit_ctx, "accumulated_usage", None)
    if isinstance(usage, dict):
        usage.setdefault(SLOT_WAITED_KEY, 0.0)  # the key exists before a send thread adds to it: no thread but this adds a key
    token = _MODEL_CALL.set(limit_ctx)
    try:
        with slot_wait_notes(slot_wait_note(emit, usage)):
            yield
    finally:
        _MODEL_CALL.reset(token)


def save_model_call(*, model_call: Any = None, trial_only: bool = False, require_scope: bool = False) -> None:
    """Persist usage regardless of ready's cognition signature; hold on write failure. Until an accepted-response checkpoint
    replaces it the dispatch is unconfirmed. ``trial_only`` writes only for a checkpoint trial; ``require_scope`` needs a loop writer."""
    from ouroboros.budget_pause import _hold_until

    limit = _MODEL_CALL.get()
    if require_scope and limit is None:
        raise RuntimeError("legacy Resume has no working checkpoint scope")
    if limit is not None and (not trial_only or getattr(limit.tools._ctx, "_working_checkpoint_trial", False)):
        _hold_until(limit.tools._ctx, limit.accumulated_usage, HOLD_UNWRITABLE,
                    lambda: _write(limit.tools._ctx, limit, "ready", model_call=model_call), rail="working_checkpoint")


def defer_content_ack(ctx: Any, ack: Any) -> None:
    """Keep a drained content entry's ACK until a saved state holds it."""
    pending = getattr(ctx, "_pending_content_acks", None)
    if not isinstance(pending, list):
        pending = []
        ctx._pending_content_acks = pending
    pending.append(ack)


def flush_content_acks(ctx: Any) -> None:
    """Acknowledge content only after its incorporated state was saved."""
    pending = list(getattr(ctx, "_pending_content_acks", None) or [])
    ctx._pending_content_acks = []
    for ack in pending:
        try:
            ack()
        except Exception:
            log.warning("Deferred content ACK failed for %s; what it left unsaved is delivered again",
                        getattr(ctx, "task_id", ""), exc_info=True)


def save_ready(limit_ctx: Any) -> None:
    """The ready boundary, then the content ACKs it makes safe."""
    ctx = limit_ctx.tools._ctx
    saved = save_or_log(limit_ctx, "ready")
    if saved or getattr(ctx, "_working_checkpoint_signature", None) == _signature(limit_ctx):
        flush_content_acks(ctx)


def save_terminal(limit_ctx: Any) -> None:
    """The loop's ``finally`` for a RETURNED result: content a finalization drain took
    after the last save is saved, then ACKed, before the caller's terminal write
    captures unread mail. A result the loop's own handlers return counts (their
    exception is no longer handled here). The exception that ``finally`` handles
    (a failure exit) saves and ACKs nothing, as would a caller's own handled one;
    a failed save leaves the mail unread."""
    ctx = getattr(getattr(limit_ctx, "tools", None), "_ctx", None)
    if ctx is None:
        return
    from ouroboros.owner_relay import flush_held_state

    flush_held_state(ctx)  # owner sources a busy store refused during the turn: carried on either exit
    if not getattr(ctx, "_pending_content_acks", None) or sys.exc_info()[0] is not None:
        return
    try:
        if not getattr(ctx, "_selected_answer_context", None):
            save_ready(limit_ctx)
        elif save_or_log(limit_ctx, "candidate"):  # a held answer keeps its own boundary; only this save ACKs
            flush_content_acks(ctx)
    except Exception:
        log.warning("Final working state of %s unsaved; its drained mail stays unread",
                    getattr(ctx, "task_id", ""), exc_info=True)


def discard(root: Any, task_id: str, attempt: int) -> None:
    """Retire this attempt's rolling file once its result, pause or recovery source is durable; an earlier attempt's
    file is the retirer's, under its holds (``saved_state_retirement.prune_worked_copies``)."""
    from ouroboros.saved_state_retirement import retire_rolling

    try:
        retire_rolling(root, task_id, checkpoint_path(root, task_id, attempt))
    except Exception:
        log.debug("Working checkpoint of %s not removed", task_id, exc_info=True)


# --- recovery: supervisor freezes, the next start restores ---------------------------

_ARCHIVE_ADMISSION = contextvars.ContextVar("working_archive_admission", default=None)


def _defer_xz(path):
    if path.suffix == ".xz":
        raise BlockingIOError("packed working checkpoint awaits archive recovery")


@contextlib.contextmanager
def defer_packed_parts():
    """The reaper can read SQLite groups; .xz parts wait for archive recovery after it returns the slot."""
    token = _ARCHIVE_ADMISSION.set(_defer_xz)
    try:
        yield
    finally:
        _ARCHIVE_ADMISSION.reset(token)


def expand_working(root: Any, wrapper: Dict[str, Any], task_id: Optional[str] = None) -> Dict[str, Any]:
    """Use the task hint (else the saved task) for batches of up to 256 positions in expansion order.
    Only the reaper's XZ-only refusal permits batches under admission. The ordinary reader handles arbitrary
    admission and misses at their positions. ``SharedValueMissing`` keeps the original-prompt or terminal path;
    ``EvidenceUnavailable`` retains the exact locator, never a partial state."""
    import gzip
    import itertools
    import sqlite3
    import zlib

    from ouroboros.evidence_packs import EvidenceUnavailable, SidecarCorrupt, blob_bytes
    from ouroboros.observability import container_parts
    from ouroboros.shared_values import SharedValueMissing, expand, expand_order
    from ouroboros.store import busy

    state = wrapper.get("state")
    task_id = task_id or (state.get("task_id") if isinstance(state, dict) else None)  # its parts' call container
    admit, order, ahead, window, left = _ARCHIVE_ADMISSION.get(), expand_order(state), [], {}, 0
    sqlite_admitted = admit is None or admit is _defer_xz

    def part(digest: str) -> Any:
        nonlocal window, left
        if not left and sqlite_admitted:
            window = {}  # the previous group is released before the next one is read
            ahead.extend(itertools.islice(order, 256 - len(ahead)))
            window, left = container_parts(root, task_id, ahead)
            del ahead[:left]
        left = max(0, left - 1)
        if (raw := window.get(digest)) is not None:
            return json.loads(raw)
        try:
            return json.loads(blob_bytes(root, {"sha256": digest, "kind": "json", "encoding": "gzip"},
                                         expected_kind="json", task_id=task_id, admit=admit))
        except sqlite3.OperationalError as exc:
            if sqlite_admitted and busy(exc, exact=True):  # an arbitrary callback can itself refuse with SQLite errors
                raise EvidenceUnavailable("evidence_unavailable: working checkpoint part is busy", reason="busy") from exc
            raise
        except FileNotFoundError:
            raise SharedValueMissing(digest, "working checkpoint") from None
        except SidecarCorrupt as exc:  # direct sidecar failure left after the placement search
            raise ValueError(f"invalid placement record for working checkpoint part {digest}") from exc
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise ValueError(f"damaged working checkpoint part {digest}") from exc

    return expand(state, part)


def read_working(root: Any, task_id: str, attempt: int, *, expected_sha256: str = "",
                 retain_unavailable: bool = False) -> tuple:
    """``(bytes, state)`` of one attempt's working checkpoint; ``(b"", {})`` when it has none.

    Freeze the expanded whole. With retain_unavailable the caller also gets the raw file's digest,
    including when a shared part cannot yet be read.
    """
    try:
        data = checkpoint_path(root, task_id, attempt).read_bytes()
    except FileNotFoundError:
        if expected_sha256:
            raise ValueError("held working checkpoint is missing") from None
        return b"", {}
    digest = hashlib.sha256(data).hexdigest() if expected_sha256 or retain_unavailable else ""
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("held working checkpoint changed")
    parsed = json.loads(data.decode("utf-8"))
    wrapped = isinstance(parsed, dict) and parsed.get("format") == WORKING_SHARED_FORMAT
    state = parsed.get("state") if wrapped else parsed
    if (not isinstance(state, dict) or state.get("task_id") != str(task_id)
            or int(state.get("task_attempt") or 0) != int(attempt) or not isinstance(state.get("working"), dict)):
        raise ValueError("working checkpoint identity mismatch")
    if wrapped:
        try:
            state = expand_working(root, parsed, str(task_id))
        except OSError:  # an unreadable copy can still hold the exact bytes
            if not retain_unavailable:
                raise
            return b"", {**state, "_pending_rolling_sha256": digest}
        data = json.dumps(state, ensure_ascii=False).encode("utf-8", "backslashreplace")
    return data, {**state, "_pending_rolling_sha256": digest} if retain_unavailable else state


def recorded_park(row: Dict[str, Any], attempt: Optional[int]) -> str:
    """The park in this result that names a source at least as new as the working attempt, or ``""``. A wait
    retained by a live pause belongs to that pause; after Resume the same attempt's newer working state wins."""
    from ouroboros.budget_pause import LIVE_PAUSE_STATES

    def current(park: Dict[str, Any]) -> bool:
        return attempt is None or int(park.get("task_attempt") or 0) >= int(attempt)

    wait = row.get("owner_wait") if isinstance(row.get("owner_wait"), dict) else {}
    pause = row.get("budget_pause") if isinstance(row.get("budget_pause"), dict) else {}
    live_pause = pause.get("state") in LIVE_PAUSE_STATES
    retained = (wait.get("state") == "retained" and live_pause and bool(wait.get("wait_id"))
                and pause.get("retained_owner_wait_id") == wait.get("wait_id"))
    return ("owner_wait" if (wait.get("state") == "waiting" or retained) and wait.get("source_ref") and current(wait)
            else "budget_pause" if live_pause and pause.get("source_ref") and current(pause) else "")


def live_park(root: Any, task_id: str, attempt: Optional[int] = None, *, verify_source: bool = False) -> str:
    """Read the recorded park; only a caller asking for verification opens its source."""
    from ouroboros.task_results import load_task_result

    row = load_task_result(pathlib.Path(root), str(task_id), strict=True) or {}
    kind = recorded_park(row, attempt)
    if kind and verify_source:
        from ouroboros.artifacts import read_actor_source_bytes

        park, key = row[kind], "wait_id" if kind == "owner_wait" else "pause_id"
        state = json.loads(read_actor_source_bytes(pathlib.Path(root), task_id, park["source_ref"]))
        if (state.get("task_id") != task_id or state.get("task_attempt") != park.get("task_attempt")
                or not park.get(key) or state.get(key) != park[key]):
            raise ValueError("park source identity mismatch")
    return kind


def registered_answer(root: Any, task_id: str, *, attempt: int | None = None, registry: Any = None) -> dict:
    from ouroboros.terminal_outbox import registered_answer as read_registered_answer

    return read_registered_answer(root, task_id, attempt=attempt, registry=registry)


def final_answer_registered(root: Any, task_id: str, *, strict: bool = False) -> bool:
    """An answer the host owes or recorded as sent must not be generated again.

    A legacy delivered id proves no exact answer bytes, but still prevents a
    second generation. An unreadable registry also cannot authorize a replay.
    """
    from ouroboros.terminal_outbox import answered_registry
    from ouroboros.utils import JsonDamaged
    from supervisor.terminal_delivery import terminal_answer_receipts

    document = answered_registry(root) if strict else None
    receipts = terminal_answer_receipts(root, task_id, registry=(lambda: document) if strict else None)
    if strict and receipts.get("registry") == "unreadable":
        raise JsonDamaged("the terminal delivery registry holds rows nobody can use")
    return (receipts.get("state") in {"delivered", "owed", "exhausted"}
            or bool(receipts.get("unverified_delivery_ids")) or receipts.get("registry") == "unreadable")


REASON_FINALIZATION_INCOMPLETE = "finalization_incomplete"


class RegisteredAnswerPending(RuntimeError):
    """The reaper must reconcile an already registered answer, even on the last attempt."""


def registered_result_after_error(root: Any, task: dict) -> dict:
    """A lost acknowledgement permits a read, never a second execution or a guessed task_done."""
    from ouroboros.task_carrier import INLINE_EXECUTORS, carrier_executor
    from ouroboros.task_results import load_task_result, task_result_ended
    from ouroboros.terminal_time import held_result, source_task_attempt, superseded_attempt

    tid, attempt = task["id"], source_task_attempt(task)
    try:
        row = load_task_result(root, tid, strict=True) or {}
        if task_result_ended(row) or held_result(row) or superseded_attempt(row, attempt):
            return row  # retained_end_events owns the winning end, park or displacement
        # A worker unwinds to the reaper. An inline turn has no reaper: after a confirmed
        # open row, settle its registered answer here under the same transaction checks.
        if carrier_executor(task) in INLINE_EXECUTORS and attempt is not None:
            adopted = adopt_registered_answer(root, task, tid, attempt=attempt, cause="result_store",
                                              registry_root=task.get("budget_drive_root") or root)
            if adopted:
                return adopted
    except Exception as exc:
        raise RegisteredAnswerPending(f"Could not verify the ending of {tid}") from exc
    raise RegisteredAnswerPending(f"The registered answer of {tid} still needs its ending")


def delivered_answer_cause(record: Dict[str, Any], reason: str = REASON_FINALIZATION_INCOMPLETE) -> str:
    """Display an adopted final's proven delivery, preserving the legacy display only for already stored records."""
    recovery = record.get("finalization_recovery")
    delivered = (reason == REASON_FINALIZATION_INCOMPLETE == str(record.get("reason_code") or "")
                 and str(record.get("terminal_origin") or "") == "model_final" and isinstance(recovery, dict)
                 and recovery.get("delivery_bound", recovery.get("answer") == "delivered") is True)
    return f"{REASON_FINALIZATION_INCOMPLETE}_delivered" if delivered else ""


def adopt_registered_answer(root: Any, task: Dict[str, Any], task_id: str, *, attempt: int, cause: str,
                            registry_root: Any = None, registry: Any = None) -> Optional[Dict[str, Any]]:
    """Finalize an interrupted attempt whose answer the host already holds, instead of running its prompt again.

    Reap and dead-worker recovery check this before retry, cancellation custody before a direct boot fence.
    Answer-first (owner 1A(1)) can leave owed, exhausted, delivered or unreadable outbox evidence before the store.
    Keep its text and the cause of the interrupted finalization (``failed``, ``infra_failed``,
    ``finalization_incomplete``); owed delivery still replays, exhaustion names the given-up send.
    Returns the stored ending (possibly already settled by the monotonic writer), or None only for no registered
    answer. An unresolved handoff or failed store write propagates. Settlement can retry binding the delivery
    without writing another ending. A registered answer cannot authorize a new model run.
    ``registry``: the caller's own read of the outbox, which then is the only one the ending rests on.
    """
    answer = registered_answer(registry_root if registry_root is not None else root, task_id, attempt=attempt,
                               registry=registry)
    if not answer:
        return None
    from ouroboros.outcomes import EXECUTION_INFRA_FAILED, terminal_outcome_axes
    from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_SALVAGE
    from ouroboros.task_results import STATUS_FAILED, write_task_result
    from ouroboros.terminal_projection import bind_recovered_answer_delivery

    # Only causes whose phrase claims no retry name themselves; the rest stay typed.
    ended = (_CAUSES[cause] if cause in {"worker_crash", "app_stop", "result_store"}
             else f"its attempt was stopped ({cause or 'unknown cause'})")
    copy = f"; its copy is kept at {answer['preserved_path']}" if answer.get("preserved_path") else ""
    held = {"owed": ("was authored and is owed to the chat (the outbox delivers it)" if answer["text"]
                     else "has an owed outbox entry, but its words could not be confirmed at recovery"),
            "exhausted": (f"was authored, but sending it to the chat was given up{copy}" if answer["text"]
                          else "has an exhausted outbox entry, but its words could not be confirmed at recovery"),
            "delivered": ("was already registered with a delivery receipt" if answer["text"]
                          else "had a recorded send but its words could not be confirmed at recovery"),
            "unreadable": "may already exist (the delivery registry could not be read)"}[answer["basis"]]
    notice = (f"Finalization did not complete: the final answer {held}, then {ended} before the "
              "result, review evidence, artifacts and cost accounting were stored. The prompt was "
              "not run again; those facts are incomplete.")
    origin = answer.get("terminal_origin") or ""
    fields: Dict[str, Any] = {
        "reason_code": REASON_FINALIZATION_INCOMPLETE, "terminal_host_notice": notice,
        "finalization_recovery": {"cause": str(cause or ""), "answer": answer["basis"],
                                  "delivery_id": answer["delivery_id"], "attempt": attempt,
                                  # This attempt's registered Stop, Wrap up or hold (``task_finalization.ended_by``).
                                  **({"ended_by": answer["ended_by"]} if answer.get("ended_by") else {}),
                                  **({"delivery_bound": False}
                                     if origin == "model_final" or (not origin and answer["basis"] != "unreadable")
                                     else {})},
        **({"_recovered_answer_source": answer["source_pending"]} if "source_pending" in answer else {}),
        "outcome_axes": terminal_outcome_axes(
            lifecycle=STATUS_FAILED, execution=EXECUTION_INFRA_FAILED,
            reason_code=REASON_FINALIZATION_INCOMPLETE, review_trigger="supervisor_terminal"),
        "result": answer["text"] or notice,
    }
    if origin == TERMINAL_ORIGIN_HOST_SALVAGE:
        # The registry's text is a short receipt. Only its delivery ID can bind a full draft.
        from ouroboros.observability import salvage_for_delivery

        salvage_root = pathlib.Path(registry_root if registry_root is not None else root)
        path, text = salvage_for_delivery(salvage_root, task_id, answer["delivery_id"])
        fields["terminal_salvage_path"] = path  # the merge must not keep an earlier answer's path
        if path:
            fields["result"] = text
    if answer["text"] and origin:  # the producer's stamp travels; an unstamped legacy row claims none
        fields["terminal_origin"] = origin
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.task_carrier import admitted_opening
    from ouroboros.terminal_time import (
        dispatched_attempt, displaced_handoff, ending_attempt, held_result, named_attempt,
        source_task_attempt, superseded_attempt, task_result_ended,
    )

    delivery, presence = answer.get("presence_delivery"), is_presence_task(task or {})

    def keep_delivery(existing: Dict[str, Any], projected: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # Even a failed winner is final: the generic writer allows same-status enrichment.
        if (task_result_ended(existing) or type(attempt) is not int or attempt < 0
                or (task.get("id") or task.get("task_id") or task_id) != task_id
                or held_result(existing) or superseded_attempt(existing, attempt)):
            return None
        # The outbox identifies the answer, not the dispatch. Only a captured handoff can
        # replace an older start. Unnumbered legacy recoveries keep their original witness.
        issued = dispatched_attempt(task, root)
        if issued is not None:
            claim = ending_attempt(task, existing, root)
            if issued != attempt or claim is None:
                return None
            projected.update(claim)
        elif (source_task_attempt(existing, recovered=True) not in (None, attempt)
              or named_attempt(existing) not in (None, attempt)):
            return None
        # My human's direct turn adopted before its worker placed it keeps its opening ref (``admitted_opening``).
        projected = admitted_opening(task or {}, existing, projected)
        # A RUNNING row may still carry an older terminal's origin. Unconfirmed
        # bytes never inherit that source; an unnumbered legacy row stays unstamped.
        if "terminal_origin" not in projected and "terminal_origin" in existing:
            projected["terminal_origin"] = ""
        # A Presence root's conversation hears what its result stamped before the death, explicit
        # emptiness included; the local final's text is never its speech, so without those facts it hears none.
        metadata = dict(existing.get("metadata") or {})
        if isinstance(delivery, dict):
            metadata.update(delivery)
        elif (presence or isinstance(metadata.get("presence"), dict)) and "presence_outcome" not in metadata:
            metadata.update(presence_outcome="silent", presence_result_text="")
        else:
            return projected
        return {**projected, "metadata": metadata}

    def still_owned(txn, current, document):
        return None if displaced_handoff(task, current, txn.root, txn=txn) else document

    log.warning("Task %s attempt %s: finalizing from its registered answer (%s) instead of a retry (%s)",
                task_id, attempt, answer["basis"], cause)
    stored = write_task_result(pathlib.Path(root), task_id, STATUS_FAILED,
                               _field_projector=keep_delivery, _last_word=still_owned, **fields)
    if not task_result_ended(stored):
        raise RegisteredAnswerPending(f"Attempt {attempt} cannot settle the current row of {task_id}")
    try:  # an unreadable room rule or a busy store leaves the stored answer unbound until its settlement
        return bind_recovered_answer_delivery(root, stored, registry_root=registry_root)
    except Exception:
        log.warning("Task %s: the adopted answer's delivery binding waits for its settlement", task_id, exc_info=True)
        return stored


class InvalidWorkingCheckpoint(ValueError):
    """The named rolling source was read and failed verification, or its expected bytes are gone."""


def _recovery_bytes(root, task_id, attempt, **options):
    from ouroboros.store import acquisition_budget
    try:  # the reaper (``defer_packed_parts``) never waits on a busy index: its read defers to the archive duty
        with acquisition_budget(0) if _ARCHIVE_ADMISSION.get() is not None else contextlib.nullcontext():
            return read_working(root, task_id, attempt, **options)
    except (ValueError, TypeError, KeyError) as exc:
        raise InvalidWorkingCheckpoint(str(exc)) from exc


def _read_once(operation, /, *args, **kwargs):
    return operation(*args, **kwargs)


def prepare_recovery(root: Any, task_id: str, *, from_attempt: int, cause: str, retain_unavailable: bool = False,
                     expected_sha256: str = "", read=_read_once) -> Dict[str, Any]:
    """Freeze the dead attempt's exact working state (expanded, whole); ``{}`` when there is nothing to continue.

    Raises when a checkpoint exists but cannot be read or frozen: the caller
    keeps its existing (original-prompt or terminal) path rather than guess.
    """
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.task_results import load_task_result

    data, state = read(_recovery_bytes, root, task_id, from_attempt, retain_unavailable=retain_unavailable,
                       expected_sha256=expected_sha256)
    if not state or read(final_answer_registered, root, task_id, strict=True):
        return {}
    current = read(load_task_result, pathlib.Path(root), task_id, strict=True) or {}
    if recorded_park(current, from_attempt):
        return {}
    working = state["working"]
    locator = {"pending_rolling_sha256": state.get("_pending_rolling_sha256")}
    if data:
        # The archive answered. A failure to publish these verified bytes is the caller's freeze failure,
        # not a request to wait for the archive. A duty already holding a digest keeps it on write failure.
        locator = {"source_ref": store_actor_source_bytes(pathlib.Path(root), str(task_id), category="context_checkpoints",
                   source_id=f"working-a{from_attempt}-s{int(working.get('seq') or 0)}", data=data, extension="json")}
    if working.get("question_wait_id") or (data and state.get("received_owner_grant")):
        from ouroboros.owner_wait_store import recover_question_grant

        locator.update(recover_question_grant(root, task_id, from_attempt, current, state, verified=bool(data)))
    return {"source_kind": SOURCE_WORKING, **locator, "source_task_id": str(task_id),
            "from_attempt": int(from_attempt), "boundary": str(working.get("boundary") or ""),
            "seq": int(working.get("seq") or 0), "saved_at": str(working.get("saved_at") or ""),
            # These cumulative facts belong to the original start, including
            # a new-ID retry. They do not date this worker's idle/progress clock.
            **({"started_at": state["started_at"],
                "model_wait_quota_clock": (state.get("model_wait") or {}).get("quota_clock", {}),
                "budget_paused_sec": (state.get("model_wait") or {}).get("budget_paused_sec", 0.0)}
               if state.get("started_at") else {}),
            "cause": str(cause)}


def attach_recovery(root: Any, task: Dict[str, Any], *, source_task_id: str, from_attempt: int,
                    cause: str, prior_task: Optional[Dict[str, Any]] = None,
                    defer_unavailable: bool = False, retain_unavailable: bool = False, read=_read_once) -> bool:
    """An EXISTING automatic retry continues the dead attempt's saved work (owner 2026-10-08,
    quiz 1b1a2d93): eligibility, count and cadence stay the caller's. On success the
    frozen source rides ``task["_working_recovery"]``. Without prior saved work the
    retry keeps its original-prompt start; a failed relay keeps its old locator
    held instead of silently abandoning the last saved cognition.

    The rolling file STAYS: this locator lives in memory until the caller's own
    queue/snapshot publication, so a crash or refused publication here must find
    the same file and freeze the same bytes again. A selected boot supplies ``read`` to retry
    only observations and receives exceptions instead of false absence. Only the consumer that loaded
    the frozen source removes it (``consume_recovery``); terminal cleanup removes
    its own attempt's file (``discard``), the retirer an earlier one's."""
    from ouroboros.store import StoreBusy

    prior = dict(prior_task or {})
    # A failed relay retains the old locator as a non-admissible carrier. Losing
    # the last source must not silently turn a continuation into a fresh prompt.
    if "_working_recovery" not in prior:
        task.pop("_working_recovery", None)
    try:
        handoff = prepare_recovery(root, source_task_id, from_attempt=from_attempt, cause=cause,
                                   retain_unavailable=retain_unavailable, read=read)
        if not handoff and prior.get("_working_recovery"):
            handoff = _carry_recovery(root, prior, str(task.get("id") or source_task_id),
                                      source_task_id, from_attempt, cause, read=read)
    except Exception as exc:
        if read is not _read_once or defer_unavailable and isinstance(exc, (OSError, StoreBusy)):
            raise
        log.warning("Working checkpoint of %s attempt %s could not be frozen for its retry",
                    source_task_id, from_attempt, exc_info=True)
        return False
    if not handoff:
        return False
    task["_working_recovery"] = handoff
    return True


def _carry_recovery(root: Any, prior: Dict[str, Any], target_id: str, task_id: str,
                    attempt: int, cause: str, *, read=_read_once) -> Dict[str, Any]:
    """A dead receiver with no newer checkpoint carries its exact source one step.

    Only the existing retry/restore producer calls this, after capturing its
    prior attempted task. The source's identity and bytes are never rewritten.
    """
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    if (prior.get("id") != task_id or prior.get("_attempt") != attempt
            or not read(recovery_source_for_task, root, prior)
            or read(checkpoint_path(root, task_id, attempt).exists)
            or read(final_answer_registered, root, task_id, strict=True)):
        return {}
    stored = read(load_task_result, pathlib.Path(root), task_id, strict=True) or {}
    mark = stored.get("admitted_dispatch_attempt")
    if (stored.get("task_id") != task_id or type(mark) is not int or mark != attempt
            or stored.get("status") in _TRULY_TERMINAL_STATUSES or recorded_park(stored, attempt)):
        return {}
    return {**prior["_working_recovery"], "target_task_id": target_id, "target_attempt": attempt + 1,
            "continued_from_task_id": task_id, "continued_from_attempt": attempt, "cause": cause}


def complete_pause_from_working(root: Any, task_id: str, row: Dict[str, Any], attempt: int, *,
                                current: Any = None, paused_at: Optional[float] = None,
                                stops: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """A ``pausing`` seed whose worker died before its exact source existed (#1543).

    The same attempt's working state becomes that pause's source: its exact cognition plus the pause's own
    program counter (the interrupted batch is UNKNOWN, never re-run) and a fresh custody observation under the
    pause's own stop policy, made before the archive is read: an archive that cannot answer yet delays no stop.
    Returns the completed durable row, ``{}`` when the read found no working state of this attempt (the caller keeps
    its fenced terminal path), else ``None``. ``stops``: the caller's carrier of that observation; one found there is
    only re-read. ``current``: a caller whose read may outlast its decision re-reads the pause before any observation
    or write; ``{}`` or another pause, attempt, state or source completes nothing. ``paused_at``: its death, else now.
    """
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.budget_pause import (
        RESUME_POLICY, STATE_PAUSING, STOP_POLICY_ALL, STOP_POLICY_OBSERVE, STOP_POLICY_TASK_OWNED,
        episode_fields, observe_task_runs, set_budget_pause, task_owned_runs_open,
    )
    from ouroboros.model_wait import budget_paused_seconds
    from ouroboros.owner_wait import working_resume_point

    def owns_pause():
        fresh = current() if current else row
        return fresh and all(fresh.get(key) == row.get(key) for key in ("pause_id", "task_attempt", "state", "source_ref"))

    if not owns_pause() or row.get("state") != STATE_PAUSING or row.get("source_ref"):
        return None
    reason = str(row.get("reason") or "budget")
    policy = {"owner": STOP_POLICY_TASK_OWNED, "budget": STOP_POLICY_ALL}.get(reason, STOP_POLICY_OBSERVE)
    stops = {} if stops is None else stops
    external = stops["external_runs"] = observe_task_runs(root, task_id, reason="budget_pause_uncovered_cost",
                                                          stop_policy=policy, prior=stops.get("external_runs"))
    if not (state := _recovery_bytes(root, task_id, attempt)[1]):
        return {}
    point = working_resume_point(state)
    local = {"dispatch_fence": "closed", "quiescent": True, "basis": "worker_process_dead"}
    started = state.get("started_at") or row.get("started_at")
    model_state = state.get("model_wait") or {}
    if not started:
        # Legacy sources with no original clock cannot deduct old exclusions
        # from a fresh start. Keep the source and Resume's row on the same clock.
        model_state = {**model_state, "quota_clock": {}, "budget_paused_sec": 0.0}
    source = {**state, "round_idx": point["round_idx"], "started_at": started, "model_wait": model_state,
              "pause_id": row.get("pause_id"), "reason": reason, "rail": row.get("rail"),
              "scope": row.get("scope"), "resume_point": point, "external_runs": external, "local_producers": local}
    if not owns_pause():
        return None
    ref = store_actor_source_bytes(pathlib.Path(root), str(task_id), category="context_checkpoints",
                                   source_id="budget-pause-" + str(row.get("pause_id") or ""),
                                   data=json.dumps(source, ensure_ascii=False).encode("utf-8", "backslashreplace"), extension="json")
    completed = {**row, "source_ref": ref, "resume_point": point, "external_runs": external,
                 "local_producers": local, "paused_at": paused_at or time.time(), "execution_drive_root": str(root),
                 "cost_ceiling": state.get("cost_ceiling"), "physical_calls": None, "exact_continuation": True,
                 "replay_safe": False, "auto_resume": row.get("auto_resume", False), "resume_policy": row.get("resume_policy") or RESUME_POLICY,
                 "started_at": started, "paused_duration_sec": budget_paused_seconds(model_state),
                 "model_wait_quota_clock": model_state.get("quota_clock", {}),
                 # The seed keeps no list: stops its dead worker issued may have settled unseen (partial).
                 **({"settlement": "external_writers_running" if task_owned_runs_open(external) else "settled",
                     **episode_fields(row, external)} if reason == "owner" else {})}
    if not owns_pause():
        return None
    set_budget_pause(pathlib.Path(root), str(task_id), completed, expected_pause_id=str(row.get("pause_id") or ""),
                     expected_state=STATE_PAUSING, expected_request=row)
    return completed


def load_recovery(ctx: Any, handoff: Optional[Dict[str, Any]] = None, *, whole: bool = True) -> Dict[str, Any]:
    """The loop side: the frozen source named by this start's ``_working_recovery``, made for this very attempt. ``whole``
    False leaves the parts of a copy that is the rolling file itself unread: the queue decides by the facts in it."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.runtime_limits import explicit_execution_timeout_sec

    own, handoff = handoff is None, handoff or getattr(ctx, "working_recovery", None)
    if not isinstance(handoff, dict) or not handoff.get("source_ref"):
        return {}
    if own and getattr(ctx, "task_attempt", None) not in (None, handoff.get("target_attempt") or int(handoff.get("from_attempt") or 0) + 1):
        raise ValueError("working recovery belongs to an earlier attempt")  # kept by a failed relay; a lane retry meets no queue
    source_task = str(handoff.get("source_task_id") or ctx.task_id)
    kind = str(handoff.get("source_kind") or SOURCE_WORKING)
    if own and kind == SOURCE_OWNER_WAIT:  # a live worker returning from Quit or a crash, never queue admission
        from ouroboros.owner_wait_store import wait_for_store

        raw = wait_for_store(ctx, lambda: read_actor_source_bytes(_root(ctx), source_task, handoff["source_ref"]))
    else:
        raw = read_actor_source_bytes(_root(ctx), source_task, handoff["source_ref"])
    state = json.loads(raw)
    if kind == SOURCE_WORKING and state.get("format") == WORKING_SHARED_FORMAT:  # the file itself, not its expansion
        state = expand_working(_root(ctx), state, source_task) if whole else state["state"]
    if (kind not in {SOURCE_WORKING, SOURCE_OWNER_WAIT} or state.get("task_id") != source_task
            or int(state.get("task_attempt") or 0) != int(handoff.get("from_attempt") or -1)):
        raise ValueError("working recovery identity mismatch")
    # Each source keeps its OWN reader contract: a rolling state carries its
    # ``working`` block; a parked question/review wait is the owner-wait
    # continuation source, bound to its ``wait_id`` (``owner_wait.load_owner_wait``).
    if kind == SOURCE_WORKING and not isinstance(state.get("working"), dict):
        raise ValueError("working recovery identity mismatch")
    if kind == SOURCE_OWNER_WAIT and (not handoff.get("wait_id") or state.get("wait_id") != handoff.get("wait_id")):
        raise ValueError("owner wait recovery identity mismatch")
    if not handoff.get("started_at"):
        # Legacy working sources lack the original clock origin. Keep their
        # existing fresh-start fallback, but never deduct OLD exclusions from
        # that new clock (including when the loop next saves/parks this state).
        state["model_wait"] = {**(state.get("model_wait") or {}),
                               "quota_clock": {}, "budget_paused_sec": 0.0}
    elif explicit_execution_timeout_sec(getattr(ctx, "task_metadata", {}) or {}) is not None:
        from ouroboros.model_wait import adopt_handoff_clock

        # The loop's next Pause must keep the same queue exclusion as agent start.
        state["model_wait"] = adopt_handoff_clock(state.get("model_wait") or {}, handoff)
    selected = dict(handoff)
    if interrupted := selected.get("interrupted_question"):
        working = state.get("working") or {}
        # A wait left by an older attempt is checked against its own row on entry.
        earlier = interrupted.get("earlier_attempt")
        older_park = type(earlier) is int and 0 < earlier < handoff["from_attempt"] and "previous_wait_id" not in working
        if (working.get("boundary") != "post_batch" or working.get("question_wait_id") != interrupted.get("wait_id")
                or working.get("seq") != handoff.get("seq") or interrupted.get("task_attempt") != handoff["from_attempt"]
                or ("quiz_ids" in working or "previous_wait_id" in interrupted)
                and working.get("quiz_ids") != interrupted.get("quiz_ids")
                or "previous_wait_id" in interrupted and not older_park
                and working.get("previous_wait_id") != interrupted["previous_wait_id"]):
            selected.pop("interrupted_question")
    return {**state, "_working_handoff": selected}


def recovery_predecessor(task: dict) -> tuple[str, int] | None:
    """Identify the immediate predecessor from the locator alone, without opening its source.

    A receiver that died before saving can relay an older source. A new-id
    idle retry must carry the retry owner's explicit predecessor relation.
    """
    handoff = task.get("_working_recovery")
    if not isinstance(handoff, dict) or not isinstance(handoff.get("source_ref"), dict):
        return None
    task_id, source_id = str(task.get("id") or ""), str(handoff.get("source_task_id") or "")
    attempt, previous = task.get("_attempt"), handoff.get("from_attempt")
    if (not task_id or not source_id or type(attempt) is not int or type(previous) is not int
            or previous < 1):
        return None
    predecessor, preceding = source_id, previous
    if any(key in handoff for key in ("target_task_id", "target_attempt", "continued_from_task_id", "continued_from_attempt")):
        preceding = handoff.get("continued_from_attempt")
        predecessor = handoff.get("continued_from_task_id")
        if (handoff.get("target_task_id") != task_id or type(handoff.get("target_attempt")) is not int
                or handoff["target_attempt"] != attempt or type(preceding) is not int
                or preceding < previous or not isinstance(predecessor, str)
                or not predecessor):
            return None
    if attempt != preceding + 1:
        return None
    if predecessor != task_id and not (task.get("original_task_id") == predecessor
                                       and task.get("timeout_retry_from") == predecessor):
        return None
    return predecessor, preceding


def recovery_source_for_task(root: Any, task: Dict[str, Any]) -> Dict[str, Any]:
    """Verify the frozen source and its exact successor. The queue owns dispatch permission."""
    from types import SimpleNamespace

    if recovery_predecessor(task) is None:
        return {}
    return load_recovery(SimpleNamespace(task_id=str(task["id"]), drive_root=root,
                                         budget_drive_root=task.get("budget_drive_root") or root),
                         task["_working_recovery"], whole=False)


def consume_recovery(ctx: Any, handoff: Dict[str, Any]) -> None:
    """The consumer entered its first round with the verified source.

    Retire a rolling file best effort. A recovered wait and its question
    must agree before this attempt can act or park again.
    """
    from ouroboros.owner_quiz import matches_quiz_grant, wait_questions
    from ouroboros.owner_wait_store import OwnerWaitSuperseded, notify_return, set_owner_wait, wait_at_attempt, wait_for_store
    from ouroboros.saved_state_retirement import retire_rolling

    source_task = str(handoff.get("source_task_id") or ctx.task_id)
    parked = handoff.get("source_kind") == SOURCE_OWNER_WAIT
    same = not parked and source_task == ctx.task_id
    interrupted = handoff.get("interrupted_question") if same else None
    pending = None
    if interrupted and "previous_wait_id" in interrupted:
        from ouroboros.owner_wait_store import end_unparked_questions

        pending = end_unparked_questions(ctx, _root(ctx), interrupted)
        interrupted = None
    receipt = (interrupted or getattr(ctx, "_received_owner_grant", None)) if same else None
    if parked or (isinstance(receipt, dict) and receipt.get("wait_id") and not receipt.get("paused")):
        from ouroboros.task_results import load_task_result

        wait_id = (handoff if parked else receipt)["wait_id"]
        if interrupted:
            from ouroboros.utils import utc_now_iso
            returned_at = utc_now_iso()

        def resume(wait):
            if parked and wait.get("source_ref") != handoff["source_ref"]:
                raise OwnerWaitSuperseded("the recovered source changed")
            if interrupted:
                return {**wait, "resume_reason": "recovered_after_stop", "wait_ended_at": returned_at}
            return {**wait, "state": "resumed", "resume_reason": "recovered_after_stop"} if parked else wait

        def settled():
            row = load_task_result(_root(ctx), source_task, strict=True) or {}
            wait = wait_at_attempt(row, source_task, handoff["from_attempt"], successor=ctx.task_attempt)
            matches = wait.get("source_ref") == handoff["source_ref"] if parked else matches_quiz_grant(wait, receipt)
            if wait.get("wait_id") != wait_id or not matches:
                raise OwnerWaitSuperseded("the recovered wait changed")
            if parked:
                return wait if wait.get("state") != "waiting" else None
            quizzes = row.get("owner_quiz") or {}
            if any((quizzes.get(qid) or {}).get("wait_ended_at") == wait.get("wait_ended_at") for qid in wait_questions(wait)):
                return wait

        with contextlib.suppress(OwnerWaitSuperseded):
            wait = wait_for_store(ctx, lambda: set_owner_wait(_root(ctx), source_task, resume,
                          expected_wait_id=wait_id, expected_state="waiting" if parked else "resumed",
                          received_grant=receipt, expected_attempt=handoff["from_attempt"],
                          successor_attempt=ctx.task_attempt), reconcile=settled)
            if stamp := wait.get("wait_ended_at"):
                notify_return(ctx, dict.fromkeys(wait_questions(wait), stamp), task_id=source_task)
        ctx._received_owner_grant = None
    if pending:  # The same save can also have carried the previous wait's receipt.
        ctx._received_owner_grant = pending
    if not parked:
        try:
            path = checkpoint_path(_root(ctx), source_task, int(handoff.get("from_attempt") or 0))
            retire_rolling(_root(ctx), source_task, path)
        except Exception:
            log.warning("Could not retire %s's earlier rolling checkpoint after recovery; maintenance can retire it once eligible",
                        source_task, exc_info=True)


def close_unanswered_calls(messages: List[Dict[str, Any]], kind: str) -> List[str]:
    """Close the last batch's calls that have no recorded result as UNKNOWN, never re-run."""
    from ouroboros.budget_pause import pending_tool_call_ids

    pending = pending_tool_call_ids(messages)
    for call_id in pending:
        # Transcript validity for the provider AND the honest fact: unknown, not
        # "did not run" and not "ran". The host never re-executes it.
        messages.append({"role": "tool", "tool_call_id": call_id, "content": (
            f"[HOST NOTICE] No result for this tool call was recorded before the {kind}. "
            "Its execution state is UNKNOWN: it may have run and produced effects, or not run at all. "
            "It was NOT re-executed. Files, git, services or custody may show what happened.")})
    return pending


_CAUSES = {"worker_crash": "its worker process ended unexpectedly",
           "result_store": "its result write failed",
           "idle_timeout": "its stalled attempt was stopped and retried",
           "restart": "its worker was stopped for a planned restart", "app_stop": "the application stopped",
           "update_aborted": "an update or a Restore was refused before its restart"}


def resume_from_working(tools: Any, state: Dict[str, Any], messages: list, trace: dict,
                        usage: dict, seen: set) -> tuple:
    """Restore a frozen working checkpoint; ``(model, effort, local, mode, round, plan, tool_tail)``.

    Same ID: the whole continuation (usage, delivery candidate, review and
    owner-source state) continues; a new attempt's usage drops only the Last call (``lead_fact.PROCESSING_LAST_KEY``)
    its predecessor's provider answered. A NEW execution ID (an idle retry) restores the
    transcript, route and cumulative execution clock: its own accounting starts
    here (spend stays on the ledger's tree), and it borrows no review or delivery authority
    from the attempt it continues. Nothing is re-executed; runs are disclosed.
    """
    from ouroboros.attachment_access import earlier_usage
    from ouroboros.budget_pause import observe_task_runs
    from ouroboros.owner_wait import rebind_restored_route, restore_continuation_state
    from ouroboros.transport_custody import LEGACY_RESUME_SEND_KEY, RESTORED_UNKNOWN_ROUND_KEY, legacy_resume_send

    ctx = tools._ctx
    handoff = state.get("_working_handoff") or {}
    source_task = str(handoff.get("source_task_id") or ctx.task_id)  # load_recovery verified the frozen source's identity
    same_id = source_task == str(ctx.task_id)
    saved = state.get("usage") or {}
    restore_continuation_state(tools, state if same_id else {
        **state, "usage": earlier_usage(saved, state.get("trace")),
        "delivery": {key: value for key, value in state.get("delivery", {}).items()
            if key in {"_delivery_candidate_revision", "_delivery_evidence_revision", "_delivery_evidence_fingerprint",
                       "_delivery_effective_criteria", "_delivery_repair",
                       "_display_checked"}},  # the kept version already checked: its selection checks nothing again
        "acceptance": {}}, messages, trace, usage, seen, context_source_task_id=source_task)
    # A new ID inherits an armed Resume fence, never a grant. A timeout repeat keeps its remaining allowance and failure owners, not old spend.
    if not same_id and legacy_resume_send(saved, state["round_idx"]) is not None:
        usage.update({key: saved[key] for key in (LEGACY_RESUME_SEND_KEY, RESTORED_UNKNOWN_ROUND_KEY) if key in saved})
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY
    if record := saved.get(TIMEOUT_REPEAT_KEY):
        usage[TIMEOUT_REPEAT_KEY] = {**record, "recovered": True, **({} if same_id else {
            row: {"task_id": source_task, **record[row]} for row in ("first", "repeat") if isinstance(record.get(row), dict)})}
    if not same_id:  # paid descriptions and unresolved sends survive; older generic failures do not
        usage.setdefault("_vision_caption_memo", {key: words for key, words in (
            saved.get("_vision_caption_memo") or {}).items() if not key.startswith("cut_failure|")})
    from ouroboros.loop_output_exhaustion import RECORD_KEYS as OUTPUT_RECOVERY_KEYS
    for key in OUTPUT_RECOVERY_KEYS:
        if record := saved.get(key):
            usage[key] = dict(record)
    # Saved prose is evidence, never permission to skip today's finalization:
    # a restored attempt holds no seal of the interrupted one.
    ctx._task_acceptance_sealed_fence_token = None
    ctx._task_acceptance_sealed_fence_generation = None
    if ctx._delivery_candidate is not None:
        # It holds no verdict and says so explicitly: an empty binding let a superseded PASS stay current.
        from ouroboros.loop_delivery import _unaccepted_delivery_binding

        ctx._delivery_candidate.acceptance_binding = _unaccepted_delivery_binding(
            tools, ctx._delivery_candidate.content_sha256)
    if not same_id:
        for run in trace.get("review_runs") or []:
            if isinstance(run, dict) and run.get("authority") == "host_root":
                run.update(superseded_by_revision=True, superseded_reason="working_recovery_new_execution")
        # ``acceptance_decision`` is written no more; a pre-fold checkpoint's own does not carry over.
        for key in ("acceptance_decision", "review_decision", "root_phase_checkpoint", "task_completion",
                    "authoring_handover_incomplete"):
            trace.pop(key, None)
    from ouroboros.task_pacing import restore_cost_ceiling

    # Every restore re-reads this start's authority, including a formerly
    # unreadable root. A saved number alone is never monetary authority.
    ctx._cost_ceiling = restore_cost_ceiling(ctx, state.get("cost_ceiling"))
    if saved.get("_task_attempt") != getattr(ctx, "task_attempt", None):  # a crash retry, a restart: a NEW attempt
        from ouroboros.lead_fact import PROCESSING_LAST_KEY

        usage.pop(PROCESSING_LAST_KEY, None)  # its ending names only a Last call its own provider answered
    usage["_task_attempt"] = getattr(ctx, "task_attempt", None)
    ctx.working_recovery = None
    plan, mode = rebind_restored_route(tools, state, messages)
    pending = close_unanswered_calls(messages, "interruption")
    from ouroboros.review_owner_custody import held_review_notice
    from ouroboros.tool_access_paths import canonical_data_root
    try:
        from ouroboros import delegate_custody as custody

        runs = observe_task_runs(custody.custody_root(ctx), source_task,
                                 reason="working_recovery_disclosure", request_stop=False)
    except Exception:
        runs = {"custody_read": "failed", "runs": []}
    from ouroboros.external_runs import held_run_lines
    from ouroboros.pause_notices import COUNTERS_STAND, EFFECTS_STAND, FILES_MAY_DIFFER, TOOLS_ENDED
    boundary = str(handoff.get("boundary") or "")
    opaque = (state.get("working") or {}).get("opaque_values") or []
    question = (" It was waiting for the owner's answer to its question; that question stays open, and an answer "
                "arrives here as a message." if handoff.get("source_kind") == SOURCE_OWNER_WAIT and boundary != "review_wait" else "")
    messages.append({"role": "user", "content": (
        f"[SYSTEM NOTICE]\nThis task continued from its working checkpoint ({boundary}, saved "
        f"{handoff.get('saved_at') or 'earlier'}) because {_CAUSES.get(str(handoff.get('cause') or ''), 'it was interrupted')}"
        + ("" if same_id else f"; this is a new execution of task {handoff.get('source_task_id')}: rounds and working time go "
           "on, its own spend counts from here while the tree's stays counted, and its earlier review state does not carry over")
        + f". Work after that point may be lost. {COUNTERS_STAND + ' ' if same_id else ''}{EFFECTS_STAND} {TOOLS_ENDED} {FILES_MAY_DIFFER}"
        + (f" {len(pending)} tool call(s) of the interrupted batch have no recorded result (host rows above)." if pending else "")
        + (f" Live-only objects ({', '.join(opaque)}) could not be saved with it." if opaque else "") + question
        + f"\nDelegated runs of {'this task' if same_id else f'task {source_task}'}:{held_run_lines(runs)}"
        + ("\nThe host continues none of them by itself." if runs.get("runs") else "")
        + held_review_notice((canonical_data_root(ctx), ctx.drive_root), str(getattr(ctx, "task_id", "") or "")))})
    # A batch rejoins its tool tail; a no-tool post_batch advances to the next
    # round's no-tool tail; ready state repeats its logical round. A candidate
    # rejoins finalization; a Resume handover rejoins its pause's tail under the
    # last-fit permission Resume already spent (riding a same-ID usage).
    resumed = boundary == RESUMED
    if resumed:
        ctx._budget_resume_last_fit_relaxed = bool((usage.get("budget_pause_resume") or {}).get("last_fit_relaxed"))
    tail = (state.get("working") or {}).get("budget_tail")
    return (ctx.active_model, ctx.active_effort, ctx.active_use_local, mode, int(state["round_idx"]), plan,
            boundary == "pre_effect" or (boundary == "post_batch" and tail != "no_tool") or (resumed and tail == "tool"))
