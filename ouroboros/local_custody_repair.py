"""Retire a positively ENDED local owner's capability: at exit doors, at startup and at addressed actions.

A task's local tool invocation (``launch_handoffs`` claim) and its model-answer
receiver (``local_answer_consumer_id``) are writers only while their exact local
owner can still act. One writer retires them, by PROCESS: every open claim and
receiver the ended process held, across tasks and attempts
(``retire_process_custody``; never a row this very image wrote). It runs only on
positive evidence:

- the supervisor's joined exit of a pool member: every exit door, replacement
  included, hands the exact process to ``retire_exited_process``, task or no
  task (#1554's missed doors); that write comes later, so it needs the next too;
- a platform-qualified ABSENCE of the recorded owner (``owner_ended``): its pid
  is positively gone (``platform_layer.pid_provably_gone``: POSIX ESRCH,
  Windows no such pid or a read exit code — never access denial, EPERM or an
  unexplained error), an exited zombie, the pid now belongs to a process whose
  validated birth differs (``process_identity``: kernel-derived, the recorded
  ``owner_proof`` first), or the pid is this very process but the row does not
  carry this image's custody session (an exec keeps pid and births; every row
  this image writes records its session, so another or none is an earlier
  image's).
  A ``ps`` wall-clock ``lstart`` string is rendered in its reader's timezone and
  locale, so two readings of one living process can differ: it never proves a
  different process. A mixed or unreadable identity, a live owner and a row
  without a recorded pid stay held;
- a legacy ``local_custody_witnesses`` row, which older releases kept when a
  retirement write failed: read and discharged, never written any more. A
  failed retirement write is now owed by the process that knows it
  (``custody_owed``).

The proof runs once per generation in the startup custody sweep, after the
process reaper (``reconcile_open_local_custody``, over the open set only), and
at each addressed action — Continue admission, Resume, the held-Continue
selection — for its own tree before it reads custody
(``repair_ended_local_custody``). Passive readers (census, GET) never write.
Generation change, queue absence, task terminality and age prove nothing.
Retirement changes local capability only: the effect stays ``unknown`` and is
never replayed, a known return stays ``returned``; delegated runs, processes,
merge and control receipts, patches and money keep their own custody.

An UNBOUND send (no consumer, birth or task attempt: no receiver) has no
consumer to retire. Its recorded sending pid's positive absence
(``unbound_owner_ended``: ESRCH or a zombie, a matching ``owner_proof``'s
different kernel birth, or on this pid an earlier custody session; never
EPERM, a live pid without proof or this session) is persisted once, only by
the startup sweep and the addressed actions (``_repair_absent_receivers``;
an exit door retires a process's claims and bound receivers, never these), in
``retired_model_consumers`` under ``UNBOUND_KEY`` + its exact attempt id, so
a reused pid revives nothing. The passive census reads that row and the
retained raised-failure fact (``ended_unbound_model_request``); neither
changes money, outcome or late-receipt rights, or lifts a Stop or Panic.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
from typing import Any, Dict, Iterable, List, Optional

from ouroboros.process_containment import pid_is_zombie

log = logging.getLogger(__name__)

WITNESS_SET = "local_custody_witnesses"  # legacy rows only: read and discharged, never written


def _this_session(proof: Dict[str, Any]) -> bool:
    """Every row this image writes records its custody session; another or none is an earlier
    image of this pid (an exec keeps pid and births), whose memory ended at exec."""
    from ouroboros.process_custody import current_custody_session_id

    return str(proof.get("session") or "") == current_custody_session_id()


def owner_ended(pid: Any, birth: Any, proof: Any = None) -> bool:
    """Positive evidence that the local owner ``(pid, birth)`` no longer runs.

    Custody rows pass their ``owner_proof`` (``{}`` when they carry none): on
    this very pid only the custody session decides. Other stamps (no proof:
    ``workspace_preparation``'s request owners) keep the birth comparison.
    """
    from ouroboros.platform_layer import pid_provably_gone, process_start_time
    from ouroboros.process_identity import birth_identity, different_birth, process_kernel_birth

    try:
        pid = int(pid or 0)
    except (TypeError, ValueError):
        return False
    custody = isinstance(proof, dict)
    proof = proof if custody else {}
    birth, kernel = str(birth or ""), str(proof.get("kernel_birth") or "")
    if pid <= 0 or not (birth or kernel):
        return False
    if pid == os.getpid() and custody:
        return not _this_session(proof)
    if pid != os.getpid() and (pid_provably_gone(pid) or pid_is_zombie(pid)):
        return True
    if kernel and different_birth(process_kernel_birth(pid) or "", kernel):
        return True
    # A ps lstart never validates: only a validated recorded birth is worth reading the live one.
    return bool(birth_identity(birth)) and different_birth(process_start_time(pid), birth)


def owner_live(pid: Any, birth: Any, proof: Any = None) -> bool:
    """Positive evidence a custody row's owner STILL runs: its pid carries the same validated birth.

    Used to word a hold honestly (``tool_custody.tool_handoff_reason``) and to
    refuse a decision to go on beside a live call; retirement never reads it.
    A ``ps`` string, a mixed kind or an unreadable birth is not evidence of
    either life or death; on this very pid the custody session decides.
    """
    from ouroboros.platform_layer import pid_provably_gone, process_start_time
    from ouroboros.process_identity import birth_identity, process_kernel_birth

    try:
        pid = int(pid or 0)
    except (TypeError, ValueError):
        return False
    proof = proof if isinstance(proof, dict) else {}
    if pid <= 0:
        return False
    if pid == os.getpid():
        return _this_session(proof)
    if pid_provably_gone(pid) or pid_is_zombie(pid):
        return False
    kernel = birth_identity(str(proof.get("kernel_birth") or ""))
    if kernel:
        return birth_identity(process_kernel_birth(pid) or "") == kernel
    recorded = birth_identity(str(birth or ""))
    return bool(recorded) and birth_identity(process_start_time(pid)) == recorded


def ended_unbound_model_request(attempt: Dict[str, Any]) -> bool:
    """An unbound attempt whose answer path already ended is not a live writer.

    The ``raised_exception`` failure is retained once the one path that could
    hand this attempt's answer to its caller ended without one: by
    ``usage_accounting._terminalize_failed_attempt`` after the send raised or
    could not start (an abandoned sender's late settlement included), or by
    the Responses search leg after its request or stream raised or closed
    incomplete. No receiver was bound, so nothing local can still take that
    answer; a detached I/O thread may only retain evidence. A missing HTTP
    status or a transport cause describes the remote exchange, whose outcome
    and money stay unresolved with their late-receipt right; nothing is
    retried. This check excludes bound or partially bound receivers, sends
    still dispatched and rows without the retained fact. The tree census
    also checks the ledger's separate ``local_response_ended`` proof. No writes.
    """
    if attempt.get("state") != "unresolved" or not _unbound(attempt):
        return False
    failure = attempt.get("physical_failure")
    return isinstance(failure, dict) and failure.get("stage") == "raised_exception"


UNBOUND_KEY = "unbound-attempt:"  # never a consumer id (uuid hex): one retired unbound send, by its attempt


def _unbound(attempt: Dict[str, Any]) -> bool:
    """No receiver at all; a partial binding is neither bound nor unbound and stays held."""
    return not (attempt.get("local_answer_consumer_id") or attempt.get("local_answer_owner_birth")
                or attempt.get("local_answer_task_attempt") is not None)


def retired_unbound_send(attempt: Dict[str, Any], retired: Any) -> bool:
    """The census's read: THIS unbound attempt's ended sender was recorded (``_repair_absent_receivers``)."""
    attempt_id = str(attempt.get("attempt_id") or "")
    row = retired.get(UNBOUND_KEY + attempt_id) if isinstance(retired, dict) and attempt_id else None
    return (_unbound(attempt) and isinstance(row, dict) and row.get("receiver") == "unbound"
            and row.get("attempt_id") == attempt_id and bool(row.get("retired_at")))


def unbound_owner_ended(pid: Any, proof: Any) -> bool:
    """Positive absence of an unbound send's recorded sender. ``proof`` counts only for its own pid; a
    live pid needs its validated different kernel birth, this pid an earlier non-empty custody session."""
    from ouroboros.platform_layer import pid_provably_gone
    from ouroboros.process_identity import different_birth, process_kernel_birth

    if type(pid) is not int or pid <= 0:
        return False
    proof = proof if isinstance(proof, dict) and proof.get("pid") == pid else {}
    if pid == os.getpid():
        return bool(proof.get("session")) and not _this_session(proof)
    kernel = str(proof.get("kernel_birth") or "")
    return (pid_provably_gone(pid) or pid_is_zombie(pid)
            or bool(kernel) and different_birth(process_kernel_birth(pid) or "", kernel))


def retire_process_custody(root: Any, *, pid: int, process_birth: str, kernel_birth: str = "",
                           confirm: Any = None) -> Dict[str, Any]:
    """The one retirement: every open claim and receiver one ended process held, across tasks and
    attempts (kernel birth first, else the exact pid and birth spelling); raises when unwritten.

    Rows this very image wrote are never selected (``tool_custody.written_by_this_image``), and only
    rows read here are written. ``confirm`` is called in between, if any is due, and raises to keep them.
    Returns what changed: the retired operation ids and the number of receivers.
    """
    from ouroboros.model_wait import retire_model_consumers
    from ouroboros.tool_custody import retire_process_invocations, written_by_this_image
    from ouroboros import _usage_open_sets, usage_store

    from ouroboros.store import StoreBusy

    refused = None
    try:
        claims = retire_process_invocations(root, pid=pid, process_birth=process_birth, kernel_birth=kernel_birth,
                                            confirm=confirm)
    except StoreBusy:
        raise  # the receivers would meet the same busy store
    except Exception as exc:  # the receivers below still retire; the fact stays owed for the refusing row
        claims, refused = [], exc
    with usage_store.read(pathlib.Path(root)) as txn:  # captured in one step, decoded after the read closed
        captured = txn.attempt_rows(f"{_usage_open_sets.RECEIVERS} AND {_usage_open_sets.BOUND_RECEIVER} "
                                    f"AND {_usage_open_sets.RECEIVER_PID_KEY} IN (?,0)",
                                    (pid,), index=_usage_open_sets.RECEIVER_PID_INDEX)
    by_task: Dict[str, Dict[str, int]] = {}
    for row in usage_store.decode_attempts(captured):
        if row.get("local_answer_owner_pid") != pid:  # NULL column can carry a legacy literal; never coerce it.
            continue
        proof = row.get("local_answer_owner_proof") if isinstance(row.get("local_answer_owner_proof"), dict) else {}
        same = (proof.get("kernel_birth") == kernel_birth if kernel_birth and proof.get("kernel_birth")
                else bool(process_birth) and row.get("local_answer_owner_birth") == process_birth)
        consumer, attempt = row.get("local_answer_consumer_id"), row.get("local_answer_task_attempt")
        if (same and not written_by_this_image(proof) and isinstance(consumer, str) and consumer
                and type(attempt) is int):
            by_task.setdefault(str(row.get("task_id") or ""), {})[consumer] = attempt
    receivers, due = 0, _unretired(root, by_task)
    if due and confirm:
        confirm()
    for task_id, consumers in due.items():
        try:
            retire_model_consumers(pathlib.Path(root), task_id, consumers)
            receivers += len(consumers)
        except ValueError as exc:
            if type(exc.__cause__) is not LookupError:
                raise
            log.warning("Receivers of ended process %s: task %s is gone, nothing left to retire", pid, task_id)
    if refused is not None:
        raise refused
    return {"claims": claims, "receivers": receivers}


def _exit_key(root: Any, pid: int, process_birth: str, kernel_birth: str) -> tuple:
    return ("exit", str(root), int(pid), str(process_birth), str(kernel_birth))


def _retire_ended(root: Any, pid: int, process_birth: str, kernel_birth: str) -> Dict[str, Any]:
    """Every door's retirement of an ended process, however its caller learnt of the end. By now the number can be a
    live process's, and one born in the same clock tick shares the birth too: its rows look like the ended one's. So
    the rows are read first, then ``owner_ended`` must hold for that number and birth, which covers whoever wrote what
    was read. Without it they all stay, and the fact stays owed."""
    def confirm():
        if not owner_ended(pid, process_birth, {"kernel_birth": kernel_birth}):
            raise RuntimeError(f"process {pid} runs and may itself have written these rows: they stay held")
    return retire_process_custody(root, pid=pid, process_birth=process_birth, kernel_birth=kernel_birth,
                                  confirm=confirm)


def retire_exited_process(root: Any, *, pid: int, process_birth: str, kernel_birth: str = "") -> None:
    """An exit door's positive fact, owed in memory: safe under the queue lock; written off it.

    The supervisor confirmed this exact process ended (a joined retained
    Process). Its delivery duty applies the retirement (``custody_owed``).
    """
    from ouroboros import custody_owed

    if not pid or not (process_birth or kernel_birth):
        return

    def write():
        from ouroboros.peer_channel_queue import wake_for_task_control
        from ouroboros.store import acquisition_budget
        from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

        # This exact worker may have exited after persisting a letter but before signalling the server.
        wake_for_task_control(root)
        with acquisition_budget(ACQUISITION_SLICE_SEC):  # a driver's attempt never waits a full store budget
            _retire_ended(root, int(pid), str(process_birth), str(kernel_birth))
    custody_owed.owe(_exit_key(root, pid, process_birth, kernel_birth), write, label=f"exit:{pid}")


def retire_ended_process(root: Any, *, pid: int, process_birth: str, kernel_birth: str = "") -> Dict[str, Any]:
    """A proven-ended owner found off the queue lock: retire now, or owe the same fact as its exit door."""
    try:
        return _retire_ended(root, pid, process_birth, kernel_birth)
    except Exception:
        log.warning("Ended owner %s: retirement owed; retried by this process", pid, exc_info=True)
        retire_exited_process(root, pid=pid, process_birth=process_birth, kernel_birth=kernel_birth)
        return {"claims": [], "receivers": 0, "owed": True}


def _unretired(root: Any, by_task: Dict[str, Dict[str, Any]], *,
               skip_taskless: bool = False) -> Dict[str, Dict[str, Any]]:
    """Drop rows whose retirement already landed: an idempotent pass writes nothing twice.
    ``skip_taskless``: also a task without a lifecycle row (``put_handoffs`` refuses it; a provider
    test's ``system:`` id), read in the same transaction and recorded nowhere: a later pass meets a row
    that appears. A failed read still raises; it is never taken for absence."""
    from ouroboros.store import open_store

    if not by_task:
        return {}
    with open_store(pathlib.Path(root), write=False) as txn:
        return {task_id: kept for task_id, consumers in by_task.items()
                if (not skip_taskless or txn.row(task_id, "status"))
                and (kept := {consumer: attempt for consumer, attempt in consumers.items()
                              if txn.handoff(task_id, consumer) is None})}


def _discharge(root: Any, witness_id: str, facts: Dict[str, Any]) -> bool:
    """A legacy witness row: apply its retirement once, then remove it."""
    from ouroboros import obligations
    from ouroboros.model_wait import retire_model_consumers

    task_id = str(facts.get("task_id") or "")
    consumers = facts.get("model_consumers")
    owner = facts.get("local_owner") if isinstance(facts.get("local_owner"), dict) else {}
    if isinstance(consumers, dict) and consumers:
        retire_model_consumers(pathlib.Path(root), task_id, {str(k): int(v) for k, v in consumers.items()})
    elif owner.get("pid") and owner.get("process_birth"):  # an older release's proof that its owner ended, kept until
        # it lands; that owner ended before this server started, so nobody of this one shares its birth
        retire_process_custody(root, pid=int(owner["pid"]), process_birth=str(owner["process_birth"]))
    # A witness naming nothing retirable is discharged as it is: there is nothing to apply.
    obligations.remove(root, WITNESS_SET, witness_id)
    return True


def _discharge_witnesses(root: Any, addressed) -> List[Dict[str, Any]]:
    from ouroboros import obligations

    repaired: List[Dict[str, Any]] = []
    try:
        witnesses = obligations.members(root, WITNESS_SET)
    except Exception:
        log.warning("Legacy local-custody witnesses unreadable; repair uses platform evidence only", exc_info=True)
        return repaired
    for witness_id, facts in witnesses.items():
        if not addressed(facts):
            continue
        try:
            if _discharge(root, witness_id, facts):
                repaired.append({"kind": "witness", "task_id": facts.get("task_id"),
                                 "producer": facts.get("producer"), "reason": facts.get("reason")})
        except Exception:
            log.warning("Local-custody witness %s not discharged", witness_id, exc_info=True)
    return repaired


def _repair_holder_claims(root: Any, holder: str, done: set) -> List[Dict[str, Any]]:
    """The claimed rows one task result holds: each recorded owner that positively ended has every
    open claim and receiver of its process retired (``retire_ended_process``), once per pass (``done``)."""
    from ouroboros.task_results import load_task_result

    try:
        row = load_task_result(pathlib.Path(root), holder, strict=True) or {}
    except Exception:
        return []  # unreadable authority: nothing is retired on a guess
    owners: Dict[tuple, Dict[str, Any]] = {}
    for claim in (row.get("launch_handoffs") or {}).values():
        if not isinstance(claim, dict) or claim.get("state") != "claimed":
            continue  # nothing local left to retire
        owner = claim.get("local_owner") if isinstance(claim.get("local_owner"), dict) else {}
        proof = claim.get("owner_proof") if isinstance(claim.get("owner_proof"), dict) else {}
        pid = owner.get("pid") or proof.get("pid")  # an unbound invocation's proof names its process
        owners[(pid, str(owner.get("process_birth") or ""), str(proof.get("kernel_birth") or ""),
                str(proof.get("session") or ""))] = proof if proof.get("pid") == pid else {}
    repaired: List[Dict[str, Any]] = []
    for (pid, birth, kernel, _session), proof in owners.items():
        if (pid, birth, kernel) in done or not owner_ended(pid, birth, proof):
            continue  # one image of a pid may be ended while this one runs: each is judged alone
        done.add((pid, birth, kernel))
        outcome = retire_ended_process(root, pid=int(pid), process_birth=birth, kernel_birth=kernel)
        if outcome["claims"] or outcome["receivers"] or outcome.get("owed"):
            repaired.append({"kind": "tool_owner_absent", "task_id": holder, "pid": pid, **outcome})
    return repaired


def repair_ended_local_custody(root: Any, task_ids: Iterable[str], *, root_task_id: str) -> List[Dict[str, Any]]:
    """The addressed action's repair of ITS tree members; returns what it retired.

    Legacy witnesses first, then recorded owners with platform-qualified
    positive absence. Every failure leaves the custody exactly as held.
    """
    members = {str(task_id) for task_id in task_ids if task_id}

    def addressed(facts):
        holder = str(facts.get("holder") or "")
        return (holder in members and str(facts.get("root_task_id") or "") == str(root_task_id)
                if holder else str(facts.get("task_id") or "") in members)
    repaired, done = _discharge_witnesses(root, addressed), set()
    try:  # stripped as the holder's own strict read (``validate_task_id``) would take each id
        holders = _claimed_holders(root, {member.strip() for member in members})
    except Exception:  # unreadable authority: nothing is retired on a guess
        log.warning("Claimed launch holders of %s unreadable; their claims stay held", root_task_id, exc_info=True)
        holders = []
    for holder in holders:
        repaired.extend(_repair_holder_claims(root, holder, done))
    repaired.extend(_repair_absent_receivers(root, members, str(root_task_id)))
    return repaired


def _claimed_holders(root: Any, members: Optional[set] = None) -> List[str]:
    """The tasks holding a ``claimed`` launch row, by the rows' typed ``state`` (``Txn.put_handoff``): the only
    rows ``_repair_holder_claims`` judges (it retires their owners' processes), so a member without one is never
    read. ``members`` narrows the open set to an addressed tree (a seek per member, no body decoded); ``None`` is
    every task."""
    from ouroboros.store import open_store

    if members is not None and not members:
        return []
    where, params = "kind='launch_handoffs' AND state='claimed'", ()
    if members is not None:
        where, params = f"task_id IN (SELECT value FROM json_each(?)) AND {where}", (json.dumps(sorted(members)),)
    with open_store(pathlib.Path(root), write=False) as txn:
        rows = txn.conn.execute(f"SELECT DISTINCT task_id FROM task_handoffs WHERE {where}", params).fetchall()
    return sorted({str(row[0]) for row in rows})


def reconcile_open_local_custody(root: Any) -> List[Dict[str, Any]]:
    """Once per generation, after the process reaper: retire open local custody whose owner positively ended.

    The open set only (claimed rows, open receivers, legacy witnesses), never
    task history; a live or unprovable owner stays held and is shown as such.
    """
    repaired = _discharge_witnesses(root, lambda _facts: True)
    holders = _claimed_holders(root)
    done: set = set()
    for holder in holders:
        repaired.extend(_repair_holder_claims(root, holder, done))
    repaired.extend(_repair_absent_receivers(root, None, None))
    return repaired


# ``merge_effect_unknown``: a settled merge request (``merge_receipts.UNKNOWN_EFFECT``), whose receipt stays.
ACCEPTABLE_UNKNOWN = frozenset({"local_completion_unknown", "owner_ended_effect_unknown",
                                "returned_effect_unconfirmed", "merge_effect_unknown"})


def receiver_reason(attempt: Dict[str, Any]) -> str:
    """An open model attempt's receiver, as ``tool_custody.tool_handoff_reason`` words a tool call.

    ``no_local_receiver``: no exact consumer and attempt are bound, so nothing local can be retired.
    """
    if not (isinstance(attempt.get("local_answer_consumer_id"), str) and attempt["local_answer_consumer_id"]
            and type(attempt.get("local_answer_task_attempt")) is int):
        return "no_local_receiver"
    proof = attempt.get("local_answer_owner_proof") if isinstance(attempt.get("local_answer_owner_proof"), dict) else {}
    try:
        live = owner_live(attempt.get("local_answer_owner_pid"), attempt.get("local_answer_owner_birth"),
                          proof if proof.get("pid") == attempt.get("local_answer_owner_pid") else {})
    except Exception:
        live = False  # an unreadable probe proves nothing either way
    return "local_call_live" if live else "local_completion_unknown"


def accept_unknown_custody(root: Any, members: Iterable[str], ids: Iterable[str], *, root_task_id: str,
                           by: Dict[str, Any]) -> Dict[str, List[Any]]:
    """The caller's decision to go on past NAMED held calls of one tree whose outcome is unknown.

    Only what the census words as unknown is accepted: a tool call
    (``tool_custody.tool_handoff_reason``) or a model answer receiver
    (``receiver_reason``) in a worker that cannot be proven live or ended, or a
    local call that is over while its outside effect is unconfirmed, or a settled
    merge request of unknown outcome (``merge_receipts.accept_unknown``, judged and
    recorded beside its unchanged receipt under the receipt lock). A call in a
    live worker is refused, so no second writer starts beside it. The accepted
    tool row leaves ``launch_handoffs`` and stays in ``retired_tool_invocations``
    as observed, with ``effect_outcome="unknown_accepted"``,
    ``replay_authorized=False`` and the decision ``accepted`` (``by``: who, when,
    why, and the reason it was unknown); an accepted receiver is retired with the
    same record. Nothing is re-run and the outside effect is declared neither
    done nor failed; a late return of an accepted call writes nothing.
    """
    from ouroboros import merge_receipts
    from ouroboros.model_wait import retire_model_consumers
    from ouroboros.owner_pause import tree_model_requests
    from ouroboros.task_results import load_task_result, require_writable_task_result_schema, stamp_task_result_schema
    from ouroboros.task_store import patch_document
    from ouroboros.tool_custody import tool_handoff_reason
    from ouroboros.utils import utc_now_iso

    wanted, at = {str(value) for value in ids if value}, utc_now_iso()
    accepted: List[str] = []
    refused: List[Dict[str, str]] = []

    def judged(op: str, task_id: str, reason: str) -> bool:
        if reason not in ACCEPTABLE_UNKNOWN:
            refused.append({"id": op, "task_id": task_id, "reason": reason or "unreadable"})
        return reason in ACCEPTABLE_UNKNOWN
    members = {str(task_id) for task_id in members if task_id}
    for holder in sorted(members):
        try:  # the reasons are probed before the write: no process probe holds the store
            record = load_task_result(pathlib.Path(root), holder, strict=True) or {}
        except Exception:
            continue  # unreadable authority: nothing is accepted on a guess
        claims = record.get("launch_handoffs") or {}
        reasons = {op: tool_handoff_reason(claim)["reason"] for op, claim in claims.items()
                   if op in wanted and isinstance(claim, dict)}
        decided = {op: (claims[op].get("state"), why) for op, why in reasons.items() if judged(op, holder, why)}
        landed: List[str] = []

        def accept(current, decided=decided, landed=landed):
            require_writable_task_result_schema(current)
            landed.clear()
            rows = dict(current.get("launch_handoffs") or {})
            retired = dict(current.get("retired_tool_invocations") or {})
            for op, (state, reason) in decided.items():
                if isinstance(rows.get(op), dict) and rows[op].get("state") == state:  # as judged, or left held
                    retired[op] = {**rows.pop(op), "retired_at": at, "effect_outcome": "unknown_accepted",
                                   "replay_authorized": False, "accepted": {**by, "reason": reason}}
                    landed.append(op)
            return stamp_task_result_schema({**current, "launch_handoffs": rows,
                                             "retired_tool_invocations": retired}) if landed else None
        if decided:
            try:  # one refusing row never takes the others' decisions with it
                patch_document(pathlib.Path(root), holder, accept)
                accepted.extend(landed)
            except Exception:
                log.warning("Named decision on %s not recorded; its calls stay held", holder, exc_info=True)
                refused.extend({"id": op, "task_id": holder, "reason": "unwritten"} for op in decided)
        receipts = wanted & {str(r.get("receipt_id") or "") for r in record.get("merge_receipts") or []
                             if isinstance(r, dict)}
        if receipts:  # after the calls above: a request whose call was just accepted is judged without it
            try:
                accepted.extend(receipt_id for receipt_id, why in merge_receipts.accept_unknown(
                    pathlib.Path(root), holder, receipts, by=by).items() if judged(receipt_id, holder, why))
            except Exception:
                log.warning("Named decision on %s's merge requests not recorded; they stay held", holder,
                            exc_info=True)
                refused.extend({"id": receipt_id, "task_id": holder, "reason": "unwritten"}
                               for receipt_id in sorted(receipts))
    try:
        attempts = [row for row in tree_model_requests(pathlib.Path(root), root_task_id, attempt_ids=wanted)
                    if str(row.get("task_id") or "") in members]
    except Exception:  # what already landed is still reported; the receivers stay held
        log.warning("Open model requests of %s unreadable; named receivers stay held", root_task_id, exc_info=True)
        attempts = []
        refused.extend({"id": op, "task_id": "", "reason": "unreadable"}
                       for op in sorted(wanted - set(accepted) - {row["id"] for row in refused}))
    for attempt in attempts:
        consumer, number = attempt.get("local_answer_consumer_id"), attempt.get("local_answer_task_attempt")
        attempt_id, task, why = str(attempt["attempt_id"]), str(attempt.get("task_id") or ""), receiver_reason(attempt)
        try:
            if why != "no_local_receiver" and not _unretired(root, {task: {consumer: number}}):
                continue  # already retired: nothing held, nothing to record twice
        except Exception:
            refused.append({"id": attempt_id, "task_id": task, "reason": "unreadable"})
            continue
        if judged(attempt_id, task, why):
            try:
                retire_model_consumers(pathlib.Path(root), task, {consumer: number},
                                       record={"accepted": {**by, "reason": why}})
                accepted.append(attempt_id)
            except Exception:
                log.warning("Named decision on receiver %s not recorded", attempt_id, exc_info=True)
                refused.append({"id": attempt_id, "task_id": task, "reason": "unwritten"})
    return {"accepted": accepted, "refused": refused,
            "unmatched": sorted(wanted - set(accepted) - {row["id"] for row in refused})}


def _repair_absent_receivers(root: Any, members: Optional[set], root_task_id: Optional[str]) -> List[Dict[str, Any]]:
    """Open attempts (of this tree, or all) whose recorded receiver's process, or unbound sender, positively
    ended. Rows are read first, then probed; each retirement is written once (``_unretired``)."""
    from ouroboros.model_wait import retire_model_consumers
    from ouroboros.task_store import put_handoffs
    from ouroboros.utils import utc_now_iso
    from ouroboros import _usage_open_sets, usage_store

    try:  # the tree's possible receivers, or all such receivers at startup
        with usage_store.read(pathlib.Path(root)) as txn:
            where, params = (("", ()) if root_task_id is None else (" AND root_task_id=?", (root_task_id,)))
            captured = txn.attempt_rows(_usage_open_sets.RECEIVERS + where, params,
                                        index=_usage_open_sets.RECEIVER_ROOT_INDEX)
        rows = [row for row in usage_store.decode_attempts(captured)
                if members is None or str(row.get("task_id") or "") in members]
    except Exception:
        log.warning("Open attempts unreadable; receivers stay held", exc_info=True)
        return []
    by_task: Dict[str, Dict[str, Any]] = {}  # task -> consumer -> task attempt, or UNBOUND_KEY+attempt -> its row
    pids: Dict[tuple, Any] = {}  # (task, receiver kind) -> a recorded owner pid, for the report
    for row in rows:
        consumer, attempt = row.get("local_answer_consumer_id"), row.get("local_answer_task_attempt")
        proof = row.get("local_answer_owner_proof") if isinstance(row.get("local_answer_owner_proof"), dict) else {}
        pid, task_id = row.get("local_answer_owner_pid"), str(row.get("task_id") or "")
        if type(attempt) is int and isinstance(consumer, str) and consumer:
            if owner_ended(pid, row.get("local_answer_owner_birth"), proof if proof.get("pid") == pid else {}):
                by_task.setdefault(task_id, {})[consumer], pids[(task_id, "bound")] = attempt, pid
            continue
        if row.get("state") not in {"dispatched", "unresolved"} or not _unbound(row) or not row.get("attempt_id"):
            continue
        try:
            ended = unbound_owner_ended(pid, proof)
        except Exception:  # an unreadable probe proves nothing
            ended = False
        if ended:
            by_task.setdefault(task_id, {})[UNBOUND_KEY + str(row["attempt_id"])], pids[(task_id, "unbound")] = row, pid
    repaired: List[Dict[str, Any]] = []
    try:
        for task_id, retiring in _unretired(root, by_task, skip_taskless=True).items():
            unbound = {key: {"receiver": "unbound", "attempt_id": row["attempt_id"],
                             "owner_pid": row.get("local_answer_owner_pid"), "retired_at": utc_now_iso()}
                       for key, row in retiring.items() if key.startswith(UNBOUND_KEY)}
            bound = {key: attempt for key, attempt in retiring.items() if key not in unbound}
            # Two independent writes: one refused leaves only its own rows held, and each reports itself.
            for receiver, rows_of, write in (
                    ("unbound", unbound, lambda: put_handoffs(  # the exact attempt names it, nothing invented
                        pathlib.Path(root), task_id, "retired_model_consumers", unbound, only_absent=True)),
                    ("bound", bound, lambda: retire_model_consumers(pathlib.Path(root), task_id, bound))):
                if not rows_of:
                    continue
                try:
                    write()
                    repaired.append({"kind": "receiver_owner_absent", "task_id": task_id, "receiver": receiver,
                                     "pid": pids[(task_id, receiver)]})
                except Exception:
                    log.warning("Ended %s receivers of %s not retired; they stay held", receiver, task_id,
                                exc_info=True)
    except Exception:
        log.warning("Retired receivers unreadable; receivers stay held", exc_info=True)
    return repaired
