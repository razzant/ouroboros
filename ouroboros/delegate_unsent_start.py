"""Old local starts whose own answer shows that their create never arrived whole.

A first create that never connects, or times out before its request is fully written, closes itself
(``claudexor_observation.tag_unsent_create``). A start recorded before that kept only its pending request: the failure's
words went to its sender alone, and the start held its tree's Continue like a writer nobody can find. The periodic
orphan pass settles it here, when its folder was a temporary one, from the answer its ended sender was shown, as the
task's result retains that author input (``context_input_selection``). A missing run proves nothing and only opens this
reading. A missing, foreign or contradictory fact, and every other failure, leave the start pending.

That answer speaks for the first send alone, and an older build, put back since, may have sent the start again. So the
whole retained history is read for its rows first (``delegate_pending.replays_read``). Then the engine, which does not
know the start, is made to refuse it before anything is closed (``delegate_accepted.decide_unclaimed``). What such a
build left no legible row of, sent to another engine or into a store since replaced by another copy, stays out of sight.
That risk is accepted, never proven away: the cost stays unknown, and nothing says that the start never ran.
"""
from __future__ import annotations

import functools
import itertools
import json
import logging
import re
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

from ouroboros.gateways.claudexor_observation import UNSENT_CREATE_ERRORS
from ouroboros.tool_capabilities import load_tool_call_arguments, unique_tool_fields

log = logging.getLogger(__name__)

STARTUP, TOOL = "startup_receipt", "tool_result"
_RECEIPT_HEAD = "[CONFIGURED SESSION STARTUP / WAKE RECEIPT]\n"
# The answer to a create whose transport failed (``tools/delegate._settle_failed_start``), as those starts retained it.
_ANSWER = {"status": "refused", "ok": False, "tool": "delegate_start", "executor": "blocked",
           "reason": "daemon_unreachable", "host_code": "TOOL_REPORTED_FAILURE"}
_POST_FAILED = re.compile(
    r"Claudexor control POST /v2/runs failed after \d+\.\d{3}s: (" + "|".join(UNSENT_CREATE_ERRORS) + ")")
# Any handle or command named beside a pending start is work that may exist.
_WORK = ("run_id", "job_id", "run_dir", "start_admitted", "start_reported", "bound_elsewhere")
_OTHER_WORK = (*_WORK, "invocation_id", "pending_invocation_ids")


class _Answer(NamedTuple):
    """What the host told the sender of one fresh start."""

    basis: str
    attempt: Any  # the task attempt that asked: the one recorded with the call, else the one its input names
    ordered: bool  # its call gave no prompt: the host sent the task's own work order
    access: Any  # what its call asked that session's access to be lowered to
    start: str  # the pending start it names
    config: str
    session: str
    transport: str  # the error that ended its create before the request was whole, or ""


def _object(text: str, at: int = 0) -> Tuple[Dict[str, Any], int]:
    """The JSON object standing at ``at``, each name given once, and where it ends; host notes may follow it."""
    try:
        value, end = json.JSONDecoder(object_pairs_hook=unique_tool_fields).raw_decode(text, at)
    except ValueError:
        return {}, at
    return (value, end) if isinstance(value, dict) else ({}, at)


def _asked_afresh(function: Any) -> Optional[Dict[str, Any]]:
    """The arguments of a call that asked ``delegate_start`` for a new start, itself or through ``call_tool``, read as
    dispatch reads them. None for any other call: one naming an earlier start is answered about that start's lookup,
    never about its first send, and missing or unreadable arguments cannot tell which it was."""
    from ouroboros.tools.tool_discovery import unwrap_tool_call_function

    name, _inner, raw = unwrap_tool_call_function(function)
    try:
        arguments = load_tool_call_arguments(raw)
    except (TypeError, ValueError, RecursionError):
        return None
    earlier = arguments.get("retry_of") or arguments.get("continue_from")
    return arguments if name == "delegate_start" and raw and not earlier else None


def _refused_call(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The call the host's own record on this result row names ({} where it kept none), or None unless that record binds
    these very bytes to it and says that ``delegate_start`` reported a failure."""
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, read_tool_result_record

    if TOOL_RESULT_RECORD_KEY not in row:
        return {}
    record = read_tool_result_record(row)
    bound = (record["state"] == "recorded" and record.get("tool", _ANSWER["tool"]) == _ANSWER["tool"]
             and record["facts"]["is_error"] is not False and record["facts"]["code"] in (None, _ANSWER["host_code"]))
    return record["invocation"] if bound else None


def _results(messages: List[Dict[str, Any]]) -> Iterator[Tuple[Any, Dict[str, Any]]]:
    """Each model call beside the one row that answers it; an id naming two calls or two results pairs nothing."""
    turn: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for row in (*messages, {"role": "assistant"}):  # the last turn ends with the messages
        if row.get("role") == "assistant":
            ids = [call["id"] for call, _rows in turn]
            yield from ((call["function"], rows[0]) for call, rows in turn if len(rows) == ids.count(call["id"]) == 1)
            turn = [(call, []) for call in row.get("tool_calls") or ()]
        elif row.get("role") == "tool":
            for call, rows in turn:
                if call["id"] == row.get("tool_call_id"):
                    rows.append(row)


def _answers(messages: List[Dict[str, Any]]) -> Iterator[Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    """``(how it was shown, the arguments, the recorded call, the answer)`` of each fresh start answered here. The host
    alone writes both rows: its startup receipt, before the model's first turn, and a call's result."""
    from ouroboros.tool_result_record import logical_tool_result_text

    for row in itertools.takewhile(lambda row: row.get("role") != "assistant", messages):
        text = logical_tool_result_text(row.get("content")) or ""
        if row.get("role") == "user" and text.startswith(_RECEIPT_HEAD):
            receipt, end = _object(text, len(_RECEIPT_HEAD))
            fault = receipt.get("status") == "configured_session_startup_fault" and text[end:end + 1] == "\n"
            yield STARTUP, {}, {}, receipt["startup"] if fault else {}
    for function, row in _results(messages):
        if (asked := _asked_afresh(function)) is not None:
            text, call = logical_tool_result_text(row.get("content")) or "", _refused_call(row)
            yield TOOL, asked, call or {}, {} if call is None else _object(text)[0]


def _unsent_by(answer: Dict[str, Any]) -> str:
    """The error type that ended this answer's own create before its request was whole, or ''."""
    if any(answer.get(key) != value for key, value in _ANSWER.items()) or any(answer.get(key) for key in _OTHER_WORK):
        return ""
    told = _POST_FAILED.fullmatch(str(answer.get("detail") or ""))
    return told[1] if told else ""


@functools.lru_cache(maxsize=64)
def _shown(root: str, task_id: str, ref: str) -> Tuple[Any, Tuple[_Answer, ...]]:
    """One retained author input: the attempt it names and its answers. The input of a later attempt, which went on from
    restored messages, names that attempt alone: a call's own record, where one is kept, says which attempt made it.
    Those bytes never change, so a start they do not settle costs one read a process, not one a pass; a failed read is
    not remembered."""
    from ouroboros.artifacts import read_actor_source_bytes

    source = json.loads(read_actor_source_bytes(root, task_id, json.loads(ref)))
    if source["kind"] != "historical_author_input" or source["task_id"] != task_id:
        raise ValueError("the retained input is not this task's")
    attempt = source.get("task_attempt")
    return attempt, tuple(
        _Answer(basis, call.get("task_attempt", attempt), not asked.get("prompt"), asked.get("access"),
                *(str(answer.get(name) or "") for name in (
                    "pending_invocation_id", "config_fingerprint", "selected_subagent_id")), _unsent_by(answer))
        for basis, asked, call, answer in _answers(source["selected_messages"]))


def _temporary(scope: Any) -> bool:
    """Exactly the scope of a folder no project was registered for (``tools/delegate``). The engine keeps its commands in
    one place, whatever becomes of the folder's path. A registered folder's start is looked up in the project its path
    names today, which may not be the one that took it: such a start stays pending, whatever its row says of it."""
    root = scope.get("root") if isinstance(scope, dict) else None
    return (isinstance(root, str) and root != "" and scope.get("ephemeral") is True
            and scope == {"kind": "project", "root": root, "ephemeral": True})


def _original(txn: Any, key: str) -> Optional[Tuple[Dict[str, Any], int, bool]]:
    """``(request event, its ordinal, whether the retained history was read back for it)`` of an ordinary local start
    still open as its first sender left it, else None.

    Such a row names the store its handshake saw, no admitting store and no registered project. The builds that record
    the first, 7.11.0 and later, never send that start again, by a retry or a sweep
    (``delegate_pending.replay_store_unproven``). One that is on record as sent again, or as accepted by its engine
    (``delegate_invocation.REPLAYED``), is ruled out: its run may be at work whatever the first create met. Until that
    history was read, its record cannot show what only the journal tells of, such as a replay that an older build made
    (``delegate_pending.replays_read``)."""
    from ouroboros.delegate_continuation import open_pending_request
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.delegate_invocation import REPLAYED
    from ouroboros.delegate_pending import replays_read
    from ouroboros.delegate_resume import address
    from ouroboros.execution_domain import recorded_ref

    if (pair := open_pending_request(txn, key, check_free=True)) is None:
        return None
    record, request = pair
    facts, ordinal = txn.get_row("custody_open", f"invocation:{key}"), record.get("request_ordinal")
    if (record.get(REPLAYED) or opted_in(record) or opted_in(request) or not address(request) or recorded_ref(request)
            or any(request.get(name) for name in ("continuation_of", "capture_id", "thread_id", "daemon_store_id",
                                                  "project_id", "project_owned", "project_resolution"))
            or any(facts.get(name) for name in ("containment_fault", "remote_start_phase"))
            or request.get("store_identity_unproven") is not True
            or not all((ordinal, *(request.get(name) for name in ("event_id", "request_ref", "handshake_store_id"))))):
        return None
    return request, ordinal, replays_read(txn, ordinal)


def unsent_admits(txn: Any, event: Dict[str, Any]) -> bool:
    """Publication's own recheck, in its transaction, of a row that closes its start as unsent.

    A proof read from the ended sender's answer closes only the very open request it names. A sender speaks for its own
    create alone: once a replay of that start was requested (``delegate_invocation.REPLAYED``), its run may be at work
    whatever the first create met, so the start stays pending. A claim's slot and a continuation's recorded handoff
    speak for every send of theirs, and are read by their own rules."""
    from ouroboros.delegate_invocation import CLAIM, INVOCATIONS, REPLAYED

    key, proof = str(event.get("invocation_id") or ""), event.get("unsent_proof") or {}
    if proof.get("request_event_id"):
        found = _original(txn, key)
        return (found is not None and found[2] and event.get("definite") is True and not event.get("run_id")
                and found[0]["task_id"] == event.get("task_id")
                and (found[0]["event_id"], found[1]) == (proof["request_event_id"], proof.get("request_ordinal")))
    if event.get("definite") is not True or event.get("start_sent") or event.get("pre_admission_rejected"):
        return True
    record = txn.get_row(INVOCATIONS, key) or {}
    return not (record.get(REPLAYED) and record.get("state") == "pending" and not {CLAIM, "handoff"} & record.keys())


def _sender_ended(request: Dict[str, Any], row: Dict[str, Any], launched: bool) -> bool:
    """The request's own task ended itself, and so did what it launched: its scope's settled outcome says so, or it
    launched nothing.

    Two kinds of process may outlive a settled scope. One whose signal the system denied was never meant to go on, and
    no later pass changes that outcome: it is read anew on each pass, and holds the start while it lives or cannot be
    read. One the task was told to keep (``service_teardown=keep``) is accepted: the outcome names none, and an ordinary
    Continue starts beside it too. A kept service (``start_service``) is in no task's scope: while it runs, its tree's
    census itself holds the Continue."""
    from ouroboros.drive_use import denied_hold, denied_members
    from ouroboros.process_scope import task_scope_terminal_evidence
    from ouroboros.terminal_time import terminal_time_fact

    task_id, scope = request["task_id"], row.get("process_scope")
    return (row.get("task_id") == task_id
            and (row.get("root_task_id") or task_id) == (request.get("root_task_id") or task_id)
            and task_scope_terminal_evidence(row) and terminal_time_fact(row)["source"] == "executor_terminal"
            and (scope.get("settled") is True and not scope.get("survivors") and not denied_hold(denied_members(scope))
                 if isinstance(scope, dict) else scope is None and not launched))


def _proof(drive_root: Any, request: Dict[str, Any], ordinal: int) -> Optional[Dict[str, Any]]:
    """What its proof adds to this request's closing row, or None: the typed proof that its own create never arrived
    whole, when that was and, for a start of the work order, the effort of its frozen row. The work order's first start is
    answered by the startup receipt in the task's first retained input, any start its model made by the call's result in
    the last one. Exactly one answer may speak of it, given in the attempt that ended. A start of the work order must be
    the session frozen on the task's row, which its answer names at the access its call asked for; any other start must
    have brought its own prompt."""
    from ouroboros.delegate_bootstrap_identity import assigned, read_identity
    from ouroboros.process_scope import task_scope_path
    from ouroboros.subagent_history import execution_identity, snapshot_handle
    from ouroboros.subagent_runtime import validate_subagent_snapshot
    from ouroboros.task_results import load_task_result

    task_id, key = request["task_id"], request["invocation_id"]
    launched = task_scope_path(drive_root, task_id).exists()  # read first: the outcome is on the row before this goes
    row = load_task_result(drive_root, task_id, strict=True) or {}
    attempt = row.get("task_attempt")
    if type(attempt) is not int or not _sender_ended(request, row, launched):
        return None
    identity, frozen = read_identity(drive_root, task_id), None
    first = identity.get("invocation_id") == key
    if identity and assigned(identity, task_id, request):
        frozen = row["configured_subagent"]
        if any(frozen.get(name) != request.get(name) for name in ("selected_subagent_id", "config_fingerprint")):
            return None
    elif first:
        return None
    inputs = row["review_evidence"]["historical_author_inputs"]
    if inputs.get("task_id") != task_id:
        return None
    for position, basis in (("first", STARTUP), ("latest", TOOL))[0 if first else 1:]:
        kept = [anchor["source_ref"] for anchor in inputs["anchors"]
                if anchor.get("status") == "captured" and anchor.get("position") == position]
        if len(kept) != 1:
            continue
        sent, shown = _shown(str(drive_root), task_id, json.dumps(kept[0], sort_keys=True))
        shown = [answer for answer in shown if answer.basis == basis]
        if not (own := [answer for answer in shown if answer.start == key]):
            continue
        told = own[0]
        if (len(shown if basis == STARTUP else own) != 1
                or any(type(named) is not int or named != attempt for named in (sent, told.attempt))
                or not told.transport or not told.config or told.config != request.get("config_fingerprint")
                or (told.ordered if frozen is None else told.session != snapshot_handle(
                    validate_subagent_snapshot(frozen, access=told.access)))):
            return None
        return {"unsent_proof": {"transport": told.transport, "basis": basis, "source_ref": kept[0],
                                 "request_event_id": request["event_id"], "request_ordinal": ordinal},
                "occurred_at": request["ts"],
                **({"row_effort": execution_identity(frozen)["effort"]} if frozen is not None else {})}
    return None


def keep_acceptance(drive_root: Any, gateway: Any, entry: Any, lookup: str) -> None:
    """Keep on a start this module could have refused that its engine named the run of it, where that run's custody, ENTRY,
    could not be recorded now (``delegate_accepted.recover``). From then on it is never refused
    (``delegate_invocation.replay_outcome``), and a later LOOKUP binds the run with what this one knew: when the start was
    asked for and, where its row set one, the effort. If this cannot be recorded either, the engine is asked again."""
    from ouroboros import delegate_custody as custody, store

    try:
        with store.open_store(drive_root, write=False) as txn:
            found = _original(txn, entry.invocation_id)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return
    if found is not None:
        custody.emit(drive_root, custody.START_LOOKED_UP, {
            "run_id": "", "invocation_id": entry.invocation_id, "task_id": entry.task_id,
            "store_id": entry.daemon_store_id, "engine_version": getattr(gateway, "engine_version", ""),
            "reason": "accepted_start_unbound", "accepted_start_lookup": lookup, "requested_at": found[0]["ts"],
            **({"row_effort": entry.row_effort} if entry.row_effort is not None else {})})


def settle_answered_start(drive_root: Any, gateway: Any, record: Dict[str, Any], looked: Dict[str, Any],
                          admitted: Optional[Callable[[], bool]] = None) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Have the engine decide a pending start whose ended sender was told that its create never arrived whole:
    ``(custody, receipt)`` of ``delegate_accepted.decide_unclaimed``, or None without that proof.

    ``record`` carries the start's resolved body, ``looked`` this pass's read of the store its handshake saw: a found
    command, another store or no read is a veto, and a miss is no proof. The proof is read outside every custody
    lock. That very request must still be open, the pass ADMITTED and the history read, each time the engine is asked;
    its one closing row asks for the first and the last again (``unsent_admits``). The history is asked for only here,
    once the engine could refuse this start and no control holds it. Where the engine cannot decide, the start stays
    pending and nothing is sent. That it refuses this very request, while it still serves that store, is kept
    (``start_lookup``), and only another release is asked again, for each new asking would cost another read of the
    history; after any other answer the next pass asks. That it accepted the start is a veto for good, whatever a later
    release says, whether it named no run or no legible one (``claim_resolution``) or one that could not be bound
    (``keep_acceptance``). A run that a lookup finds later is still bound, with what the proof told of the start: that is
    kept beside each such answer and once where the engine's word on the claim was lost, as no answer (``asked`` empty)."""
    from ouroboros import delegate_custody as custody, store
    from ouroboros.delegate_accepted import decide_unclaimed
    from ouroboros.delegate_custody_reconcile import _engine_cannot_say
    from ouroboros.delegate_pending import ask_replays
    from ouroboros.subagent_history import session_request_facts

    key, body, unread = record["invocation_id"], record["request"], False
    serving = {"store_id": looked.get("store_id"), "engine_version": getattr(gateway, "engine_version", ""),
               "asked": "to_decide"}
    if (looked.get("lookup") != "not_found" or any(looked.get(name) for name in _WORK) or not looked.get("store_id")
            or looked["store_id"] != record.get("handshake_store_id") or not _temporary(body.get("scope"))
            or any(body.get(name) for name in ("_thread_id", "_use_thread", "continueFrom"))
            or serving.items() <= (record.get("start_lookup") or {}).items()):
        return None

    def original():
        with store.open_store(drive_root, write=False) as txn:
            return _original(txn, key)

    def still():
        nonlocal unread
        try:
            now = original() if admitted is None or admitted() else None
            if now is None or now[:2] != found[:2]:
                return False
            if unread := not now[2]:
                ask_replays(drive_root, found[1])
            return now[2]
        except (OSError, RuntimeError):
            return False

    try:
        found = original()
        if (found is None or found[0]["request_ref"] != record.get("request_ref")
                or (proven := _proof(drive_root, *found[:2])) is None):
            return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        log.debug("The pending start %s keeps its unknown outcome: its answer could not be read", key, exc_info=True)
        return None
    # A run it turns out to have keeps when the start was asked for and its row's effort, both of which the pending
    # row's reader drops; a closing row says whose start it was.
    asked = {**record, "requested_at": proven["occurred_at"], "row_effort": proven.get("row_effort")}
    held, read = decide_unclaimed(drive_root, gateway, asked, looked, still, **{
        **session_request_facts(body, selected_subagent_id=record.get("selected_subagent_id", ""), task_id=record["task_id"],
                                route=record.get("route", ""), processing=record.get("processing") or {},
                                row_processing=record.get("row_processing")), **proven})
    if unread:
        return None, {**read, "reason": "start_history_unread"}
    if held is not None:  # bound or adopted: such a receipt names no reason, and the run's own row keeps those facts
        return held, read
    facts = {"requested_at": proven["occurred_at"], **({"row_effort": proven["row_effort"]} if "row_effort" in proven else {})}
    answered = read["reason"] != looked["reason"] and _engine_cannot_say(gateway, serving, read)
    lost = read["reason"] == "engine_claim_unsettled" and not facts.items() <= (record.get("start_lookup") or {}).items()
    if answered or lost or read["reason"] == "engine_claim_malformed_handle":
        told = {name: read[kept] for name, kept in (("detail", "lookup_detail"), ("claim_resolution", "claim_resolution"))
                if read.get(kept)}
        custody.emit(drive_root, custody.START_LOOKED_UP, {
            "run_id": "", "invocation_id": key, "task_id": record["task_id"], **serving, **({} if answered else {"asked": ""}),
            "reason": read["reason"], **facts, **told})
    return held, read


__all__ = ["keep_acceptance", "settle_answered_start", "unsent_admits"]
