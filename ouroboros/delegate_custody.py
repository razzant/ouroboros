"""Durable custody for delegated (Claudexor) runs: a run lives inside the Claudexor daemon
and survives our worker, so its custody is a row of the current-facts store
(``delegate_custody_current``: the event reduced and parked in one transaction, then appended
to the chain ``logs/events.jsonl`` — the forensic record — never a module dict). Three lookup
answers, never two: OWNED, FOREIGN (another task started it) and UNKNOWN (no durable record).
"""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import logging
import os
import pathlib
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, ContextManager, Dict, Iterator, List, Optional, Tuple  # noqa: F401

from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS  # noqa: F401 -- delegate_pending uses the facade
from ouroboros.delegate_custody_usage import (
    disclosed_spend,
    disclosed_tokens,  # noqa: F401 -- public custody vocabulary used by collection
    held_run_names,
    names_another_run,
    project_retirement_lock,
    summary_of,
)
from ouroboros.remote_stops import incident_after
from ouroboros.utils import utc_now_iso
log = logging.getLogger(__name__)
# The harness's own terminal vocabulary — one definition for the tool, the settler and
# the reconciler (a second copy is how a "cancelled" run stayed live on one branch).
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled", "interrupted"})
# The terminal states in which the run DID reach its contract write and DID act, so
# absent containment evidence is a missing proof rather than "too early to tell".
SUCCEEDED_STATES = frozenset({"succeeded"})
# Durable row kinds, each written to the event log the agent, the supervisor and the forensic tooling read.
START_REQUESTED = "delegate_run_start_requested"
START_RISK_ACCEPTED = "delegate_run_start_risk_accepted"
START_STATE_OBSERVED = "delegate_run_start_state_observed"
START_UNSENT = "delegate_run_start_handoff_refused"
STARTED = "delegate_run_started"
START_FAILED = "delegate_run_start_failed"
START_HANDOFF = "delegate_run_start_handoff_entered"  # a selected review Continue's START may have left (one way)
ENGINE_CLAIM = "delegate_run_engine_claim"  # the start claim a START saved before its create (delegate_engine_claims)
ENGINE_CLAIM_OBSERVED = "delegate_run_engine_claim_observed"  # accepted, without a readable original command
ENGINE_CLAIM_RETURNED = "delegate_run_engine_claim_returned"  # the exact claim writer left its send
TERMINAL_OBSERVED = "delegate_run_terminal_observed"
INTERACTIONS_OBSERVED = "delegate_run_interactions_observed"
LEDGER_RECORDED = "delegate_run_ledger_recorded"
SETTLED = "delegate_run_settled"
SETTLE_FAILED = "delegate_run_settle_failed"
# The daemon answered that it has no such run. Custody closes WITHOUT a settlement: there
# is no terminal detail to settle against, and inventing a $0 ledger row for a run nobody
# can describe is the one shape the ledger must never produce.
CLOSED_ABSENT = "delegate_run_closed_absent"
STORE_BOUND = "delegate_run_store_bound"
PROJECT_RETIRED = "delegate_run_project_retired"
PROJECT_RETIRE_FAILED = "delegate_run_project_retire_failed"
REGISTRATION_OWED = "delegate_run_registration_owed"  # a creation no run row owns (delegate_registration_policy)
REMOTE_COPY_RETIRED = "delegate_run_remote_copy_retired"  # a staged host copy removed (``remote_workspace``)
REMOTE_START_PHASE = "delegate_run_remote_start_phase"  # ``RemoteEngineGateway._record_phase``, ``remote_stops.unsent``
START_LOOKED_UP = "delegate_run_start_looked_up"  # what leaves an ended review's start unknown (``look_up_ended_review_starts``)
CANCEL_HANDOFF = "delegate_run_cancel_handoff"
CANCEL_OUTCOME = "delegate_run_cancel_outcome"
UNCONFINED = "delegate_run_unconfined"
CONTAINMENT_FAULT = "delegate_run_containment_fault"
CONTAINMENT_RESOLVED = "delegate_run_containment_resolved"
RECONCILED = "delegate_run_reconciled"
OUTPUT_SPILLED = "delegate_run_output_spilled"
# Owner doctrine D7: a result is OBTAINED only after the artifact is read to
# EOF - the ack covers the staged artifact CONTINUOUSLY start-to-EOF,
# hash-bound, over verified FULL content only (never the 256 KiB preview).
# Owner directive 2026-08-03: consumption is LOAD-BEARING before settlement;
# its ABSENCE is ``SETTLED_UNREAD``; it does not BLOCK settling (settle_run).
OUTPUT_CONSUMED = "delegate_run_output_consumed"
# A run whose VERIFIED FULL output was staged, paid for, and settled without ever being
# read to EOF: the "launched and never collected" class, named at the moment it becomes
# permanent instead of inferred later from a field nobody joined.
SETTLED_UNREAD = "delegate_run_settled_unread"
# #1573: the owner's ACCEPTED terminal wake for this run was appended to the transcript
# of ``attempt_key`` (written only after the supervision acknowledgement landed).
TERMINAL_ACKNOWLEDGED = "delegate_run_terminal_acknowledged"
# C1 (delegated-run isolation): a MUTATING run executes in a private snapshot; its
# diff is captured durably at terminal, then EXPLICITLY applied or rejected by the
# nanny. Capture is idempotent (the flag replays); the disposition row is what
# releases the snapshot for GC — until then conflict material persists on disk.
PATCH_CAPTURED = "delegate_run_patch_captured"
NAMED_EVIDENCE_RETAINED = "delegate_run_named_evidence_retained"
COLLECTION_ATTEMPTED = "delegate_run_collection_attempted"
CAPTURE_JOB_CHANGED = "delegate_run_capture_job_changed"
PATCH_DISPOSED = "delegate_run_patch_disposed"
# Not a row: the replayed disposition of a run whose snapshot a successor's STARTED
# row took over (``_supersede``); its work rides the successor's cumulative capture.
SUPERSEDED = "superseded"
EVIDENCE_RETAINED = "evidence_retained"  # investigation capture; never applied
NO_CHANGES = "no_changes"  # an empty writer result, closed on capture; nothing to apply
# CR1-3 (owed-before-sent, one row earlier than the disposition): APPLY-INTENT lands
# BEFORE the target tree is mutated; RESOLVED lands only when the attempt's outcome is
# KNOWN (tree unmutated, or exactly what its engine receipt in the row names). An intent
# with neither resolution nor disposition replays as AMBIGUOUS — the tree may carry the
# patch — and a later reject/apply must refuse typed, never "not applied" over a modified tree.
PATCH_APPLY_STARTED = "delegate_run_patch_apply_started"
PATCH_APPLY_RESOLVED = "delegate_run_patch_apply_resolved"
PATCH_DISCARD_REFUSED = "delegate_run_patch_discard_refused"  # a folder copy's discard key the engine answered for good
# Q31: a partial external work order earns authority only through exact, host-
# verified source ranges. These append-only receipts survive worker restart and
# are merged by the same custody replay that owns every other run fact.
SOURCE_RANGE_VERIFIED = "delegate_run_work_order_source_range_verified"
SOURCE_RANGE_DELIVERY_CONFIRMED = "delegate_run_work_order_source_delivery_confirmed"

# Cheap prefilter: every custody row's type starts with this, so a multi-hundred-MB
# event log is scanned without JSON-parsing the 99.9% of lines that are not ours.
_ROW_MARKER = "delegate_run"

# Lookup answers.
OWNED = "owned"
FOREIGN = "foreign"
UNKNOWN = "unknown"

# Cancel outcomes. This vocabulary is what the tool reports verbatim: nothing may say
# terminal or cancelled without a verified terminal receipt.
CANCEL_REQUESTED = "requested"
CANCEL_CONFIRMED = "confirmed"
CANCEL_FAILED = "failed"
CANCEL_CONTAINMENT_FAULT = "containment_fault_run_may_still_be_live"
CANCEL_REJECTED_RUN_STILL_LIVE = "cancel_rejected_run_still_live"

@dataclass
class RunCustody:
    """One delegated run's lifecycle facts, replayed from the durable rows."""

    run_id: str = ""
    task_id: str = ""
    route_id: str = ""
    model: str = ""
    # Requested pin (`credentialProfileId`); '' = automatic; applied half = final-attempt telemetry.
    profile_id: str = ""
    effort: Optional[str] = None
    processing_preference: Optional[str] = None
    prompt_cache_ttl: Optional[Dict[str, Any]] = None
    row_effort: Optional[str] = None  # the configured row's pin ('' = Auto); None on rows without one
    # The configured row's own tier; ``processing_preference`` is what the run asked (a work's, inherited).
    row_processing: Optional[str] = None
    project_id: str = ""
    project_owned: bool = False
    # #362: a stable user-target registration outlives any single run.
    project_persistent: bool = False
    root_task_id: str = ""
    parent_task_id: str = ""
    category: str = "subagent"
    source: str = "delegated_subagent"
    review_skill: str = ""
    review_wave_id: str = ""
    review_slot_id: str = ""
    ledger_root: str = ""
    idempotency_key: str = ""
    # Minted once per logical invocation and reused verbatim as the wire
    # Idempotency-Key only for an exact transport retry; deliberately new work
    # gets a fresh id. ``idempotency_key`` above only finds pending work.
    invocation_id: str = ""
    daemon_store_id: str = ""  # the engine store that admitted the run; "" = unbound (older engine or receipt)
    # The work-engine locator is bound before POST; it is not admission-store proof.
    engine_ref: Dict[str, Any] = field(default_factory=dict)
    remote_copy_retired: bool = False  # a remote run's staged host copy is removed; until then the row holds it
    # Configured-actor binding. Empty on historical/root-legacy delegate starts.
    selected_subagent_id: str = ""
    config_fingerprint: str = ""
    work_order_fingerprint: str = ""
    work_order_coverage: str = ""
    work_order_source_request: Dict[str, Any] = field(default_factory=dict)
    verified_source_ranges: List[Tuple[int, int]] = field(default_factory=list)
    authority_fingerprint: str = ""
    ledger_recorded: bool = False
    settled: bool = False
    closed_absent_store_id: str = ""  # Exact CLOSED_ABSENT, distinct from a terminal bill.
    terminal_state: str = ""  # Engine terminal observation; independent of monetary settlement.
    terminal_source: Dict[str, Any] = field(default_factory=dict)
    named_evidence: Dict[str, Any] = field(default_factory=dict)
    collection_attempt: Dict[str, Any] = field(default_factory=dict)
    capture_job: Dict[str, Any] = field(default_factory=dict)
    observation_seq: int = -1
    interaction_source: Dict[str, Any] = field(default_factory=dict)
    pending_interaction_ids: List[str] = field(default_factory=list)
    terminal_reason: str = ""  # #1196: engine ``outcomeFacts.reason`` replayed from SETTLED ("" = none)
    settled_at: str = ""  # the SETTLED row's own timestamp
    # #1573: SETTLED's engine locators (runDir, primary kind/path/bytes/truncated, no text); None = legacy.
    engine_locator: Optional[Dict[str, Any]] = None
    terminal_ack_attempt: str = ""  # the attempt whose transcript took the terminal wake
    execution_mode: str = ""
    effective_access: str = ""
    thread_id: str = ""
    authority_ceiling: Dict[str, Any] = field(default_factory=dict)
    promotion: Dict[str, Any] = field(default_factory=dict)
    continuation_of: str = ""  # the settled run this one explicitly continued (``continue_from``)
    # Same-tree continuation (``delegate_continuation``): a run that continues IN its
    # predecessor's undisposed snapshot records its own capture identity (``capture_id``,
    # its invocation id) and the task whose artifact directory keeps that snapshot's
    # baseline and ONE disposition lock (``snapshot_task_id``); "" = the run's own.
    capture_id: str = ""
    snapshot_task_id: str = ""
    superseded_by: str = ""  # replayed: the run that continued in this run's snapshot
    review_successor: str = ""  # bound Continue ended this review offer, not its unread evidence
    containment_disclosed: bool = False  # written once; a re-poll must not re-find
    unread_disclosed: bool = False  # settled-never-read omission named durably
    # D7: store-relative ``output_artifact`` (empty inline; see ``output_source``).
    # ``output_complete`` matches the run's OWN reported size or preview prefix (no engine hash:
    # equal length binds to the CLAIM); neither match means incomplete, never acknowledgeable.
    # ``output_sha`` hashes current staging; ``output_consumed`` means its canonical ack FOR THAT HASH, not path.
    output_artifact: str = ""
    output_complete: bool = False
    output_sha: str = ""
    output_terminal_sha: str = ""  # Exact terminal source this retained output materializes.
    output_run_dir: str = ""  # That observation's local fact folder, pinned by its own rows ("" = unknown).
    output_consumed: bool = False
    # #1573: canonical ``task_source`` ref + ACTUAL staging task (a retry reader's own); {} = legacy task drive.
    output_source: Dict[str, Any] = field(default_factory=dict)
    # Immutable pairs keep custody memo copies independent. Aggregate consumption
    # settles work debt; each reader still owes its own receipt for the current hash.
    output_reader_receipts: Tuple[Tuple[str, str], ...] = ()
    # C1 isolation binding for a MUTATING run: private execution root, diff
    # baseline commit, AUTHORITY target tree. ``snapshot_id`` keys the
    # worktree-service registry entry (= the provisioning invocation id). All
    # durable/replayed: retries reproduce the binding, terminal capture knows
    # where to diff; custody GC also requires proof that the owning task is over.
    snapshot_id: str = ""
    execution_root: str = ""
    execution_binding_fingerprint: str = ""
    baseline_sha: str = ""
    target_root: str = ""
    authority_source: str = ""
    # The GRANTED run shape, replayed off the STARTED row's `shape` dict:
    # delegate_wait replays this as the entitled authority - re-deriving from
    # live context read `readonly` and cancelled the run as widened (R1-2).
    access: str = ""
    mode: str = ""
    isolation: str = ""
    delegated: bool = False
    # Host-minted semantic resource reference for an exact-resource run (logical
    # root, source, skill name, recorded target, baseline payload hash). Consumed
    # only by retry rebind and owned apply rebind; recovery carries it opaquely.
    resource_ref: Dict[str, Any] = field(default_factory=dict)
    # Capture/disposition lifecycle (replayed): capture happens once at terminal;
    # ``patch_disposed`` is "" until the nanny explicitly applies ("applied") or
    # rejects ("rejected") the captured patch — only then may the snapshot be removed —
    # or a successor continues in the snapshot (``SUPERSEDED``: its capture is the one).
    patch_captured: bool = False
    patch_manifest_sha: str = ""  # the exact manifest the receipt named; empty on older rows
    patch_disposed: str = ""
    # #1651: the PATCH_DISPOSED row's own facts, so readers never replay the chain: the task that recorded
    # it ("" = not recorded, as on rows reduced before this field) and a reject over a result proven lost.
    patch_disposed_by: str = ""
    patch_result_lost: bool = False
    # CR1-3: an apply-intent row exists with no resolution and no disposition —
    # the target tree MAY carry the patch (crash between apply and the disposition
    # row), so any later disposition over this run is ambiguous until inspected.
    patch_apply_pending: bool = False
    patch_apply_key: str = ""  # Existing apply intent's engine idempotency key.
    patch_apply_by: str = ""  # The task that wrote that intent and its verdict ("" on older rows).
    patch_applied_paths: List[str] = field(default_factory=list)  # what resolved folder-copy applies delivered
    patch_apply_refusals: int = 0  # engine refusals recorded with their intent's key; each spends that key
    patch_apply_unknown: bool = False  # an older host applied this folder copy and kept no record of what that delivered
    patch_delivery: Dict[str, Any] = field(default_factory=dict)  # a folder copy's other apply facts (delegate_directory)
    # Facts the readers used to re-read from the chain, now reduced onto the row: the
    # STARTED row's clock (``run_timing``), the SETTLED receipt's disclosed spend, engine
    # model and applied access (``task_execution_evidence``), the open containment
    # incident (``open_containment_faults``), the START_REQUESTED row that minted the
    # run's invocation (``invocation_record``) and its admission bucket (``billing_group``).
    started_ts: str = ""
    resume_start_state: Optional[str] = None  # first engine state after a saved task accepted the start risk
    window_started_at: Optional[str] = None  # None: ordinary/legacy STARTED clock; "": recovered origin unknown
    max_seconds: int = 0
    cost_usd: Optional[float] = None
    spend_disclosed: bool = False
    spend_estimated: bool = False
    cost_partial: bool = False
    engine_model: str = ""
    access_profile: str = ""
    containment_fault: Dict[str, Any] = field(default_factory=dict)
    request_event: Dict[str, Any] = field(default_factory=dict)
    billing_group: Dict[str, Any] = field(default_factory=dict)
    _recovered_cancel = ""  # Serialized only on a lookup-only run that actually had a control handoff.
    registration_outcome: str = ""
    project_resolution: Dict[str, Any] = field(default_factory=dict)

    def restrict_registration_owner(self) -> None:
        from ouroboros.execution_domain import registration_engine
        if self.project_resolution and registration_engine(self.project_resolution) != registration_engine(self):
            self.project_owned = False

    def registration_settlement(self) -> Dict[str, Any]:
        """An adopter never owed a removal; only a recorded retirement can report one."""
        outcome = self.registration_outcome
        return {"project_retired": not self.project_owned and not self.project_persistent and outcome in
                ("retired", "removed", "absent"), "project_persistent": self.project_persistent,
                **({"removal_outcome": outcome} if outcome and outcome != "retired" else {})}

    @property
    def window_origin(self) -> str:
        """A recovered window keeps its original request time; STARTED publication stays a separate fact."""
        return self.started_ts if self.window_started_at is None else self.window_started_at

    @property
    def review_owned(self) -> bool:
        """A run a REVIEW surface registered is owned by its panel, not by this
        task's delegation lifecycle: the panel bounds it, and the task's own
        terminal is never a verdict about its reviewer (issue #1006)."""
        return review_owned_source(self.source)


# Process-local MEMOIZATION of the rows above — never the authority. A miss falls
# through to the durable scan, which is why a restart no longer loses custody.
_CUSTODY: Dict[str, RunCustody] = {}
# -- durable record ------------------------------------------------------------

def event_log_path(drive_root: Any) -> pathlib.Path:
    return pathlib.Path(drive_root) / "logs" / "events.jsonl"

def custody_root(ctx: Any) -> pathlib.Path:
    """Custody belongs to the canonical budget drive: the child's isolated drive can be pruned."""
    from ouroboros.tool_access import canonical_data_root

    return canonical_data_root(ctx)

def _event_row(kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"ts": utc_now_iso(), "type": kind, "event_id": uuid.uuid4().hex, **payload}

def emit(drive_root: Any, kind: str, payload: Dict[str, Any], *, propagate_contention: bool = False,
         on_unwritten: Callable[[], None] | None = None) -> bool:
    """Report whether custody and its outbox entry committed together. A run needs durable custody.

    The outbox survives until append is confirmed. Boot or the next write can flush it after a crash;
    the chain deduplicates by ``event_id``. ``on_unwritten`` reports proven nonpublication only.
    Propagating pre-COMMIT contention for retry is a separate opt-in.
    """
    entered_publish = False
    try:
        from ouroboros.delegate_custody_current import publish

        event = _event_row(kind, payload)
        options: dict[str, Any] = {"propagate_contention": True} if propagate_contention else {}
        if on_unwritten is not None:
            options["on_unwritten"] = on_unwritten
        entered_publish = True
        written = publish(drive_root, event, **options)
    except BaseException as exc:
        if not entered_publish and on_unwritten is not None:
            on_unwritten()  # The event producer failed before handing anything to the writer.
        if not isinstance(exc, Exception) or (propagate_contention and getattr(exc, "custody_not_committed", False)):
            raise
        log.warning("delegate custody row could not be written (%s)", kind, exc_info=True)
        return False
    if not written:
        log.warning("delegate custody row was rejected by the task store (%s)", kind)
    elif kind == START_FAILED:
        from ouroboros.subagent_history import record_session_start_failure
        try:
            record_session_start_failure(drive_root, event)
        except Exception:
            log.debug("Start history unavailable", exc_info=True)
    return written

def daemon_says_absent(exc: Any, *, gateway: Any = None, run: Optional[RunCustody] = None) -> bool:
    """A run's 404 proves absence in its owning store.

    A run bound to a store is absent only when the 404 itself names that store (the
    ``context.storeId`` of ``GET /v2/runs/:id``): another store, or none (a control, answer or
    event-stream 404 names none), leaves it unknown. An unbound run (an older engine or a
    receipt without identity) keeps the earlier contract: the one managed daemon's 404 closes
    it. Either way that store keeps no record of the run; no executor, effect or new start is
    proven or licensed by it.
    """
    return int(getattr(exc, "status_code", 0) or 0) == 404 and (run is None or _absence_provable(run, exc, gateway))


def _absence_provable(run: RunCustody, absence: Any, gateway: Any = None) -> bool:
    from ouroboros.execution_domain import is_peer_ref, recorded_ref, same_engine
    if is_peer_ref(recorded_ref(run)):  # the link's own server (``same_engine``: its place and link) names the letter
        return (not run.terminal_source and same_engine(gateway, run)
                and (getattr(absence, "refusal_code", "") or getattr(absence, "code", "")) == "letter_not_found")
    return not run.terminal_source and same_engine(gateway, run) and (
        not run.daemon_store_id or run.daemon_store_id == answering_store_id(absence))


def answering_store_id(exc: Any) -> str:
    problem = getattr(exc, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    named = context.get("storeId") if isinstance(context, dict) else None
    return named if isinstance(named, str) else ""


def admitted_store_id(receipt: Any) -> str:
    """The store that admitted a start, as its own receipt names it (the opt-in ``storeId``);
    "" when it names none, so the run stays unbound instead of bound to a cached identity."""
    named = receipt.get("storeId") if isinstance(receipt, dict) else None
    return named if isinstance(named, str) else ""


def bind_daemon_store(drive_root: Any, gateway: Any, entry: RunCustody) -> None:
    """Bind a row its admission left unbound after a successful exact read; never from a 404 or PID."""
    from ouroboros.execution_domain import same_engine

    identity = getattr(gateway, "store_identity", "")
    if isinstance(identity, str) and identity and not entry.daemon_store_id and same_engine(gateway, entry):
        if emit(drive_root, STORE_BOUND, {"run_id": entry.run_id, "task_id": entry.task_id,
                "invocation_id": entry.invocation_id, "daemon_store_id": identity}):
            entry.daemon_store_id = identity
            entry.restrict_registration_owner()

def custody_log_unreadable(drive_root: Any) -> bool:
    """Whether the custody event log EXISTS but cannot be opened (GR6-4).

    ``_iter_rows`` swallows its own ``OSError`` — the right behavior for the
    fail-soft readers — but the KILL/MISS/REAP AUDIT must not let an
    unreadable log audit as "cleanly reconciled": ABSENT is a positively
    established empty state (no custody row could exist), while
    existing-but-unreadable means the open-run answer is UNKNOWN. Same probe
    the evidence reader (``task_execution_evidence``) already uses; its own
    semantics are unchanged. The store holds the current custody rows, so the
    probe asks the store; the chain probe below is the importer's.
    """
    from ouroboros.delegate_custody_current import unreadable

    return unreadable(drive_root)


def custody_chain_unreadable(drive_root: Any) -> bool:
    """The chain-only probe of ``custody_log_unreadable``: what the importer asks while it
    folds the chain into the store (the store cannot be consulted about itself)."""
    from ouroboros.utils import JsonlChainUnreadable, jsonl_archive_segments

    path = event_log_path(drive_root)
    try:
        segments = jsonl_archive_segments(path, strict=True)
    except JsonlChainUnreadable:
        return True
    for candidate in (*segments, path):
        try:
            if not candidate.exists():
                continue
            with candidate.open("rb"):
                pass
        except OSError:
            return True
    return False


class ActorDecisionLockUnavailable(TimeoutError):
    """The actor decision lock was not taken. ``reason`` and ``errno`` are the platform
    acquisition's own outcome, kept verbatim: a full disk at the lock file's creation is no
    contention, and contention names no OS cause. The decision that needed the lock, and what
    its refusal leaves unchanged, are the caller's to say."""

    def __init__(self, outcome: Dict[str, Any], timeout_sec: float) -> None:
        reason, code = str(outcome.get("reason") or "unknown"), outcome.get("errno")
        if isinstance(code, int):
            detail = f", errno {code} {errno.errorcode.get(code, '')} ({os.strerror(code)})"
        else:
            detail = f" (still held when its {timeout_sec:g}s bound ended)" if reason == "contention" else ""
        super().__init__(f"actor decision lock is unavailable: platform outcome {reason}{detail}")
        self.reason, self.errno = reason, code if isinstance(code, int) else None


@contextmanager
def actor_decision_lock(drive_root: Any, task_id: str, *, wait: bool = True) -> Iterator[None]:
    """Serialize one actor's mutually exclusive zero-run/start decisions.

    The custody log and the verification-receipt store are separate append-only
    authorities.  This short critical section joins only their decision edge:
    re-read authority before a zero-run receipt, START_REQUESTED or absent-run
    closure. Network operations stay outside it. A lock that was not taken raises
    ``ActorDecisionLockUnavailable`` (a ``TimeoutError``) with the platform's cause.
    """

    from ouroboros.platform_layer import (
        acquire_exclusive_file_lock,
        release_exclusive_file_lock,
    )

    identity = str(task_id or "").strip()
    if not identity:
        raise ValueError("actor decision lock requires a task id")
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    lock_path = pathlib.Path(drive_root) / "state" / "delegate_actor_claims" / f"{digest}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    outcome: Dict[str, Any] = {}
    timeout = 20.0 if wait else 0.0
    fd = acquire_exclusive_file_lock(lock_path, timeout_sec=timeout, stale_sec=120.0, outcome=outcome)
    if fd is None:
        raise ActorDecisionLockUnavailable(outcome, timeout)
    try:
        yield
    finally:
        release_exclusive_file_lock(lock_path, fd)

def chain_length(path: pathlib.Path) -> int:
    """The chain's byte length across its segments (strict): the boundary a store records."""
    return chain_measure(path)[0]


def chain_measure(path: pathlib.Path) -> Tuple[int, Optional[Any]]:
    """``chain_length`` with the live segment's stat the length was read with (``None`` when the live
    file is absent): one listing, so the two describe the same instant of the chain."""
    from ouroboros.utils import jsonl_chain_handles

    snapshot: Dict[str, Any] = {}
    with jsonl_chain_handles(path, strict=True, snapshot=snapshot):
        pass
    live = next((stat for _segment, stat, was_live in snapshot.get("entries", ()) if was_live), None)
    return int(snapshot.get("total") or 0), live


def rows_after(path: pathlib.Path, offset: int) -> Tuple[List[Dict[str, Any]], int]:
    """The custody rows the chain holds after byte OFFSET (strict) and its length before the
    read: what P6' applies on top of a store whose boundary is OFFSET. A chain shorter than
    OFFSET (segments pruned since) is read whole; the fold's dedup and the reducer's idempotent
    replays make that safe."""
    total = chain_length(path)
    rows = list(_iter_rows(path, strict=True, start_offset=offset if offset <= total else 0))
    return rows, total


def _iter_rows(path: pathlib.Path, *, strict: bool = False, start_offset: Optional[int] = None) -> Iterator[Dict[str, Any]]:
    """Custody rows across the ROTATED CHAIN (archive segments + live file): the importer's
    fold, the explicit rebuild and the forensic replay (``strict``: an unreadable segment or a
    read error raises its ``OSError`` instead of amputating the chain; ``start_offset``: from
    that byte of the chain).

    Archives are read before the live file, so a rotation never amputates older runs' custody;
    ``jsonl_chain_handles`` keeps the walk rotation-race-safe (open-live-first + inode dedup) and
    sequential (the pinned live handle plus one archive), so a long chain under a low descriptor
    limit is read whole, never cut where the opens ran out.
    """
    from ouroboros.utils import jsonl_chain_handles

    with jsonl_chain_handles(path, strict=strict, start_offset=start_offset, sequential=True) as handles:
        for _, handle in handles:
            try:
                for raw in handle:
                    if _ROW_MARKER.encode("ascii") not in raw:
                        continue
                    try:
                        row = json.loads(raw.decode("utf-8", errors="replace"))
                    except ValueError:
                        continue
                    if isinstance(row, dict) and str(row.get("type") or "").startswith(_ROW_MARKER):
                        yield row
            except OSError:
                if strict:
                    raise


from ouroboros.delegate_registration_policy import (
    STARTED_OPTION_FIELDS as _STARTED_OPTION_FIELDS,
    STARTED_MAPPING_FIELDS as _STARTED_MAPPING_FIELDS,
    STARTED_FIRST_WINS_FACTS as _STARTED_FIRST_WINS_FACTS,
    STARTED_PROGRESS_FLAGS as _STARTED_PROGRESS_FLAGS,
    STARTED_SETTLEMENT_FACTS as _STARTED_SETTLEMENT_FACTS,
    STARTED_STR_FIELDS as _STARTED_STR_FIELDS,
    candidate_apply_possible,
    review_owned_source,
)

from ouroboros.delegate_source_coverage import (
    apply_source_delivery_confirmation,
    apply_source_range_receipt,
    _merge_verified_source_range,
    merge_source_delivery_confirmations,
    record_source_range_verified,
    work_order_source_verification,
)

def _merge_started_into(entry: RunCustody, previous: RunCustody) -> None:
    """Merge duplicate STARTED facts for durable replay and the in-process memo.
    Progress, the settlement's closing facts (cost, disclosure, model/profile,
    terminal state) and an unresolved containment fault always carry forward;
    binding facts are truthy-first-wins per field; the SHAPE GROUP (access/mode/isolation/delegated) plus the resource
    reference is first-wins as a UNIT, keyed on the first row that CARRIED a
    shape — so a recorded ``delegated=False`` survives a later ``True`` and an
    empty ``resource_ref`` is never "filled" by a later row.
    """
    for attr in (*_STARTED_PROGRESS_FLAGS, *_STARTED_SETTLEMENT_FACTS):
        setattr(entry, attr, getattr(previous, attr))
    if previous._recovered_cancel:
        entry._recovered_cancel = previous._recovered_cancel
        entry._cancel_action = getattr(previous, "_cancel_action", {})
    if previous.containment_fault:
        entry.containment_fault = dict(previous.containment_fault)
    for attr in ("terminal_source", "observation_seq", "interaction_source", "pending_interaction_ids",
                 "output_terminal_sha", "named_evidence", "collection_attempt", "capture_job", "patch_applied_paths",
                 "patch_apply_refusals", "patch_apply_unknown", "patch_delivery"):
        setattr(entry, attr, copy.deepcopy(getattr(previous, attr)))
    entry.output_reader_receipts = previous.output_reader_receipts
    entry.daemon_store_id = previous.daemon_store_id or entry.daemon_store_id
    entry.patch_apply_key, entry.patch_apply_by = previous.patch_apply_key, previous.patch_apply_by
    entry.project_owned = previous.project_owned and entry.project_owned
    entry.registration_outcome = previous.registration_outcome
    entry.project_persistent = previous.project_persistent or entry.project_persistent
    for attr in _STARTED_FIRST_WINS_FACTS:
        prior = getattr(previous, attr)
        if prior and (attr != "category" or not getattr(previous, "_pending_stop_binding", False)):
            # Older provisional Stop rows carried the default category without a STARTED fact.
            setattr(entry, attr, prior)
    for attr in _STARTED_OPTION_FIELDS:  # first non-None wins; only a recovered start's "unknown" yields to a later state
        prior = getattr(previous, attr)
        if prior is not None and (attr != "resume_start_state" or prior != "unknown" or entry.resume_start_state is None
                                  or previous.settled or previous.terminal_state):
            setattr(entry, attr, prior)
    for attr in ("work_order_source_request", "prompt_cache_ttl"):
        if getattr(previous, attr):
            setattr(entry, attr, copy.deepcopy(getattr(previous, attr)))
    for start, end in previous.verified_source_ranges:
        _merge_verified_source_range(entry, start, end)
    merge_source_delivery_confirmations(entry, previous)
    if previous.access:
        entry.access, entry.mode = previous.access, previous.mode
        entry.isolation, entry.delegated = previous.isolation, previous.delegated
        entry.resource_ref = previous.resource_ref
        for attr in ("execution_mode", "effective_access", "thread_id", "authority_ceiling", "promotion"):
            setattr(entry, attr, copy.deepcopy(getattr(previous, attr)))


def _supersede(state: Dict[str, RunCustody], entry: RunCustody) -> None:
    """A bound STARTED successor takes over its predecessor's shared, undisposed snapshot."""
    prior = state.get(entry.continuation_of) if entry.capture_id and entry.continuation_of else None
    if prior is not None and prior.mode == "plan" and prior.thread_id and prior.thread_id == entry.thread_id:
        prior.superseded_by = entry.run_id  # Thread heads advance even without a writable snapshot.
    if (prior is not None and prior is not entry and prior.snapshot_id
            and prior.snapshot_id == entry.snapshot_id and prior.patch_disposed in ("", SUPERSEDED)):
        prior.patch_disposed, prior.superseded_by = SUPERSEDED, entry.run_id


def _apply(state: Dict[str, RunCustody], row: Dict[str, Any]) -> None:
    run_id, kind = str(row.get("run_id") or ""), str(row.get("type") or "")
    if kind == PROJECT_RETIRED:
        # Recorded on SUCCESS too: without it a pre-ledger retirement replays as owned after a restart.
        # Ends ownership on its own engine only; a run-less row stays the policy's, that engine's own.
        from ouroboros.execution_domain import registration_engine

        owner = state.get(run_id) if run_id else row
        project_id = str(row.get("project_id") or getattr(owner, "project_id", "") or "")
        for sibling in state.values() if owner is not None else ():
            if sibling is owner or (project_id and sibling.project_id == project_id
                                    and registration_engine(sibling) == registration_engine(owner)):
                if sibling.project_owned or not sibling.registration_outcome:
                    sibling.registration_outcome = "kept" if row.get("project_kept") else str(row.get("removal_outcome") or "retired")
                sibling.project_owned = False
        return
    if not run_id:
        return
    if kind == STARTED:
        ref = row.get("resource_ref")
        source_request = row.get("work_order_source_request")
        entry = RunCustody(
            run_id=run_id,
            daemon_store_id=str(row.get("daemon_store_id") or ""),
            engine_ref=copy.deepcopy(row["engine_ref"]) if isinstance(row.get("engine_ref"), dict) else {},
            project_owned=bool(row.get("project_owned")),
            project_persistent=bool(row.get("project_persistent")),
            delegated=row.get("delegated") is True,
            resource_ref=dict(ref) if isinstance(ref, dict) else {},
            **{key: copy.deepcopy(row[key]) for key in _STARTED_MAPPING_FIELDS if isinstance(row.get(key), dict)},
            work_order_source_request=dict(source_request) if isinstance(source_request, dict) else {},
            prompt_cache_ttl=copy.deepcopy(row["prompt_cache_ttl"]) if isinstance(row.get("prompt_cache_ttl"), dict) else None,
            **{attr: str(row.get(key) or "") for attr, key in _STARTED_STR_FIELDS},
            **{key: row[key] for key in _STARTED_OPTION_FIELDS if isinstance(row.get(key), str)},
        )
        entry.category = entry.category or "subagent"
        entry.source = entry.source or "delegated_subagent"
        entry.started_ts = str(row.get("ts") or "")
        try:
            entry.max_seconds = int(row.get("max_seconds") or 0)
        except (TypeError, ValueError):
            entry.max_seconds = 0
        previous = state.get(run_id)
        setattr(entry, "_source_delivery_confirmations", [])
        if previous is not None:
            _merge_started_into(entry, previous)
            entry.request_event, entry.billing_group = previous.request_event, previous.billing_group
        entry.restrict_registration_owner()
        state[run_id] = entry
        _supersede(state, entry)
        return
    custody = state.get(run_id)
    # A terminal/incident row may outlive STARTED or follow a refused start: keep its identity, source and engine.
    if custody is None and kind in (SETTLED, CONTAINMENT_FAULT, TERMINAL_OBSERVED):
        custody = state[run_id] = RunCustody(
            run_id=run_id, task_id=str(row.get("task_id") or ""), route_id=str(row.get("route") or ""),
            root_task_id=str(row.get("root_task_id") or ""), parent_task_id=str(row.get("parent_task_id") or ""),
            invocation_id=str(row.get("invocation_id") or ""),
            project_id=str(row.get("project_id") or ""), source=str(row.get("source") or ""),
            category="" if row.get("_pending_stop_binding") is True else "subagent",
            engine_ref=copy.deepcopy(row["engine_ref"]) if isinstance(row.get("engine_ref"), dict) else {})
    if custody is None:
        return
    if kind in (CANCEL_HANDOFF, CANCEL_OUTCOME, START_STATE_OBSERVED):  # a recovered start's facts: its owner folds them
        from ouroboros.delegate_resume import fold_start_control
        fold_start_control(custody, row)
    if kind == STORE_BOUND and not custody.daemon_store_id:
        if row.get("task_id") == custody.task_id and row.get("invocation_id") == custody.invocation_id:
            custody.daemon_store_id = str(row.get("daemon_store_id") or "")
            custody.restrict_registration_owner()
    if kind in (TERMINAL_OBSERVED, INTERACTIONS_OBSERVED):
        seq = row.get("observation_seq")
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < custody.observation_seq:
            return
        source = row.get("source_ref")
        if not isinstance(source, dict) or not source.get("sha256"):
            return
        if kind == TERMINAL_OBSERVED:
            terminal = str(row.get("state") or "")
            if terminal not in TERMINAL_STATES or (custody.terminal_state and custody.terminal_state != terminal):
                return  # No arrival-order resurrection or undocumented correction.
            custody.terminal_state = terminal
            custody.terminal_reason = str(row.get("reason") or "")
            custody.terminal_source = dict(source)
            custody.pending_interaction_ids = []
        elif not custody.terminal_state:
            custody.interaction_source = dict(source)
            custody.pending_interaction_ids = [str(value) for value in row.get("interaction_ids", [])]
        custody.observation_seq = seq
    elif kind == LEDGER_RECORDED:
        custody.ledger_recorded = True
    elif kind == UNCONFINED:
        # The unconfined finding is written once per RUN, not once per process. Replaying
        # it means a restarted worker that polls an already-terminal run does not append a
        # second identical disclosure, which would read as a second finding.
        custody.containment_disclosed = True
    elif kind == SETTLED_UNREAD:
        custody.unread_disclosed = True
    elif kind == OUTPUT_SPILLED:
        from ouroboros.delegate_capture_attempt import apply_output_spilled  # beside ``output_owed``, which reads it back

        apply_output_spilled(custody, row)
    elif kind == OUTPUT_CONSUMED:
        ack_sha = str(row.get("sha256") or "")
        # The ack is HASH-BOUND: it marks consumed only the content it actually names.
        # A stale ack row (older than the current staging) must not bless new bytes.
        if not ack_sha or not custody.output_sha or ack_sha == custody.output_sha:
            custody.output_consumed = True
            reader = str(row.get("reader_task_id") or custody.task_id)
            custody.output_reader_receipts = tuple(
                pair for pair in custody.output_reader_receipts if pair[0] != reader
            ) + ((reader, ack_sha),)
    elif kind == PATCH_CAPTURED:
        custody.patch_captured, custody.patch_manifest_sha = True, str(row.get("manifest_sha256") or "")
    elif kind in (NAMED_EVIDENCE_RETAINED, COLLECTION_ATTEMPTED):
        if isinstance(row.get("outcome"), dict):
            setattr(custody, "named_evidence" if kind == NAMED_EVIDENCE_RETAINED else "collection_attempt",
                    copy.deepcopy(row["outcome"]))
            from ouroboros.delegate_capture_attempt import pin_answer_folder  # a late folder of the answer's own
            pin_answer_folder(custody)
    elif (kind == CAPTURE_JOB_CHANGED and isinstance(row.get("outcome"), dict)
          and row.get("expected_id") == custody.capture_job.get("id", "")):
        custody.capture_job = copy.deepcopy(row["outcome"])
    elif kind in (PATCH_APPLY_STARTED, PATCH_APPLY_RESOLVED, PATCH_DISCARD_REFUSED):  # an apply intent and its answers
        from ouroboros.delegate_directory import fold_apply_row
        fold_apply_row(custody, kind, row)
    elif kind == SOURCE_RANGE_VERIFIED:
        apply_source_range_receipt(custody, row)
    elif kind == SOURCE_RANGE_DELIVERY_CONFIRMED:
        apply_source_delivery_confirmation(custody, row)
    elif kind == PATCH_DISPOSED:
        disposition = str(row.get("disposition") or "")
        if disposition:
            custody.patch_disposed = disposition
            custody.patch_disposed_by = str(row.get("disposed_by_task_id") or "")
            custody.patch_result_lost = bool(row.get("result_lost"))
            custody.patch_apply_pending = False  # a recorded disposition completes the apply-intent story
    elif kind == SETTLED:
        # A RUN-level fact: it no longer clears the registration obligation -
        # PROJECT_RETIRED is the only discharging row (historical logs always
        # emitted it before SETTLED, so replay is unaffected).
        custody.ledger_recorded = custody.settled = True
        custody.terminal_state = str(row.get("state") or "") or custody.terminal_state
        custody.terminal_reason = str(row.get("outcome_reason") or "") or custody.terminal_reason
        custody.settled_at = str(row.get("ts") or "") or custody.settled_at
        if isinstance(row.get("engine_locator"), dict):
            custody.engine_locator = dict(row["engine_locator"])
        custody.engine_model = str(row.get("model") or "") or custody.engine_model
        custody.access_profile = str(row.get("access_profile") or "")[:32] or custody.access_profile
        custody.spend_disclosed = bool(row.get("spend_disclosed")) and row.get("cost_usd") is not None
        custody.spend_estimated = bool(row.get("spend_estimated"))
        custody.cost_partial = bool(row.get("cost_partial"))
        try:
            custody.cost_usd = float(row["cost_usd"]) if custody.spend_disclosed else None
        except (TypeError, ValueError):
            custody.cost_usd, custody.spend_disclosed = None, False
        if not row.get("preserve_containment"):
            custody.containment_fault = {}
    elif kind == TERMINAL_ACKNOWLEDGED:
        if str(row.get("task_id") or "") == custody.task_id:  # only the owner's own transcript
            custody.terminal_ack_attempt = str(row.get("attempt_key") or "")
    elif kind == CLOSED_ABSENT:
        # The run leaves open custody without a bill; registration release is separate.
        custody.settled = True
        if (row.get("task_id"), row.get("invocation_id"), row.get("daemon_store_id")) == (
                custody.task_id, custody.invocation_id, custody.daemon_store_id):
            custody.closed_absent_store_id = custody.daemon_store_id
        custody.containment_fault = {}
    elif kind == REMOTE_COPY_RETIRED:
        custody.remote_copy_retired = True
    elif kind == CONTAINMENT_FAULT and not (row.get("yields") is True and custody.containment_fault):
        # a yielding row never replaces a standing incident; an owed remote stop outlasts other incidents
        custody.containment_fault = incident_after(custody.containment_fault, row)
        if row.get("_pending_stop_binding") is True and not custody.started_ts:
            custody._pending_stop_binding = True  # survives cancellation, never merges into a STARTED row
            custody.daemon_store_id = str(row.get("daemon_store_id") or "")
    elif kind == CONTAINMENT_RESOLVED:
        if not row.get("expected_reason") or row["expected_reason"] == custody.containment_fault.get("reason"):
            custody.containment_fault = {}


def _unique_rows(rows: Any) -> Iterator[Dict[str, Any]]:
    """The chain's rows with an outbox replay dropped: an event appended twice (a death
    between its COMMIT and its first append, then the flush) carries one ``event_id``."""
    seen: set = set()
    for row in rows:
        event_id = str(row.get("event_id") or "")
        if event_id:
            if event_id in seen:
                continue
            seen.add(event_id)
        yield row


def custody_rows(drive_root: Any) -> Tuple[Dict[str, Any], ...]:
    """The forensic replay: every custody row of the retained chain, read whole or raising (strict).
    Never on a bookkeeping path (those read the store's rows); audits, repair and tests only."""
    return tuple(_unique_rows(_iter_rows(event_log_path(drive_root), strict=True)))


def replay(drive_root: Any,
           rows: Optional[List[Dict[str, Any]]] = None) -> Dict[str, RunCustody]:
    """Every known run's custody: the store's rows, decoded (one SELECT).

    ``rows`` folds a pre-read chain snapshot instead (the importer, the forensic
    replays, the tests that feed rows directly); the returned objects are always
    this caller's own copies."""
    from ouroboros.delegate_custody_current import _decode, fold, runs

    if rows is not None:  # the importer's fold: the chain folds to exactly the rows it would write
        return {rid: _decode(facts) for rid, (facts, _hold) in fold(rows)["runs"].items()}
    return runs(drive_root)

def lookup(drive_root: Any, task_id: str, run_id: str) -> Tuple[str, Optional[RunCustody]]:
    """Answer OWNED / FOREIGN / UNKNOWN for ``run_id`` as seen by ``task_id``."""
    rid = str(run_id or "").strip()
    from ouroboros.delegate_custody_current import run

    # Fresh durable facts outrank the process memo (the body can collect elsewhere).
    # A proven absent row may still name our own unrecorded physical start, whose
    # in-process custody must retain the ability to cancel; read failure never does.
    custody = (run(drive_root, rid) if rid else None) or _CUSTODY.get(rid)
    if custody is not None:
        _CUSTODY[rid] = custody
    if custody is None:
        return UNKNOWN, None
    custody.run_id = custody.run_id or rid
    owner, mine = str(custody.task_id or ""), str(task_id or "")
    # A custody guard that skips itself when either identity is missing is not a guard.
    if not owner or not mine or owner != mine:
        return FOREIGN, custody
    return OWNED, custody


from ouroboros.delegate_evidence import task_execution_evidence  # noqa: F401,E402 -- the completion seam, tests and patches name it here


def delegated_capture_dir(drive_root: Any, task_id: str, run_id: str) -> pathlib.Path:
    """The canonical artifact directory for ONE delegated run's captured patch.

    Named here (custody owns durable naming) so the terminal capture and the
    explicit apply/reject seam cannot disagree about where the patch lives. Under
    the task's artifact store on the CANONICAL drive, so the capture survives
    child-drive pruning exactly like the custody rows themselves.
    """
    from ouroboros.artifacts import DELEGATED_CAPTURE_PREFIX, task_artifact_dir_path

    safe_run = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(run_id or ""))[:64]
    return task_artifact_dir_path(drive_root, str(task_id or "")) / DELEGATED_CAPTURE_PREFIX / (safe_run or "run")


def capture_key(custody: RunCustody) -> str:
    """The capture directory name of ONE run: its snapshot (the provisioning
    invocation), or — for a run continuing in a predecessor's snapshot — its own
    ``capture_id``, so each capture keeps its own identity and none overwrites another."""
    return custody.capture_id or custody.snapshot_id or custody.run_id


def disposition_lock_path(drive_root: Any, custody: RunCustody) -> pathlib.Path:
    """The ONE disposition lock of an execution snapshot, shared by every run that
    continues in it and every task that may dispose it (and the hand-over claim)."""
    return delegated_capture_dir(drive_root, custody.snapshot_task_id or custody.task_id,
                                 custody.snapshot_id or custody.run_id) / "disposition.lock"


def _record(drive_root: Any, custody: RunCustody, kind: str, /, **payload: Any) -> bool:
    """Emit one patch row of CUSTODY's run; once it LANDED, fold it into this entry with the one reducer, as replay."""
    row = {"run_id": custody.run_id, "task_id": custody.task_id, "snapshot_id": custody.snapshot_id, **payload}
    if landed := emit(drive_root, kind, row):
        _apply({custody.run_id: custody}, {**row, "type": kind})
    return landed


def record_patch_captured(drive_root: Any, custody: RunCustody, **payload: Any) -> bool:
    """Durably mark a terminal mutating run's patch as captured (idempotent flag).
    The in-memory flag follows the durable row: a copy is released only after it."""
    return _record(drive_root, custody, PATCH_CAPTURED, **payload)


def record_patch_disposed(drive_root: Any, custody: RunCustody, *, disposition: str,
                          **payload: Any) -> bool:
    """Durably record the EXPLICIT apply/reject disposition of a captured patch.

    This is the row that releases the execution snapshot for cleanup: until it
    lands, the snapshot and the captured patch persist as conflict material.
    """
    return _record(drive_root, custody, PATCH_DISPOSED, **{
        "root_task_id": custody.root_task_id, "parent_task_id": custody.parent_task_id,
        "disposition": str(disposition or ""), **payload})


def record_patch_apply_started(drive_root: Any, custody: RunCustody, **payload: Any) -> bool:
    """Durably record the APPLY INTENT before the target tree is mutated (CR1-3).

    Returns whether the row LANDED, and the caller must not mutate when it did
    not: an apply whose intent row never reached the disk leaves a crash window
    where a modified tree replays as "never applied" — the false-rejection class
    this row exists to close. Same doctrine as ``record_start_requested``.
    """
    return _record(drive_root, custody, PATCH_APPLY_STARTED, **payload)


def record_patch_apply_resolved(drive_root: Any, custody: RunCustody, *, reason: str,
                                **payload: Any) -> bool:
    """Resolve an apply intent whose outcome is KNOWN: the tree unmutated (drift refusal,
    atomic apply failure, clean revert) or exactly what the engine receipt in PAYLOAD names.

    Pending clears in memory whatever the row's fate (the caller just observed the outcome), so an
    in-process retry stays open and a failed write leaves a post-restart replay ambiguous (fail-closed);
    an engine answer's key and ``applied_paths`` fold only once it landed, so a caller whose next attempt rests
    on them reopens the intent when it did not. A disposition row resolves the intent too (see ``_apply``).
    """
    custody.patch_apply_pending = False
    return _record(drive_root, custody, PATCH_APPLY_RESOLVED, reason=str(reason or ""), **payload)


def open_snapshot_ids(drive_root: Any) -> set:
    """Snapshot ids custody still holds OPEN — the custody GC's keep-set.

    A snapshot is open while its run is unsettled OR its captured patch has no
    explicit disposition, and while a PENDING invocation names it (the POST may
    have bound a live run the worker died before recording). On each copy-retirement
    pass, GC may remove other ids only once their owning task is proven over.
    """
    from ouroboros.delegate_custody_current import held_runs

    ids: set = set()
    for custody in held_runs(drive_root).values():  # a settled, disposed run is closed: never here
        # A terminal plan has no patch duty. GC still requires its owning task
        # to be proven over; active starters can keep answering or implement it.
        if custody.snapshot_id and not (custody.settled and (custody.patch_disposed or custody.mode == "plan")):
            ids.add(custody.snapshot_id)
    ids.update(str(record["snapshot_id"]) for record in pending_invocations(drive_root) if record.get("snapshot_id"))
    return ids


def run_timing(drive_root: Any, run_id: str, *, window: bool = False) -> Tuple[str, int]:
    """``(started_ts_iso, max_seconds)`` for a run, from its STARTED facts on the row.

    ``window=True`` reads the original window origin instead of a later recovery's publication time.
    Empty/0 when the run is unknown or the row predates the ``max_seconds``
    field — absent facts stay absent, never invented.
    """
    from ouroboros.delegate_custody_current import run

    custody = run(drive_root, str(run_id or "").strip()) if str(run_id or "").strip() else None
    if custody is None:
        return "", 0
    return (custody.window_origin if window else custody.started_ts), int(custody.max_seconds or 0)


def idempotency_key(*parts: Any) -> str:
    """A deterministic IDENTITY for one logical start — the lookup key, not the wire key.

    A random key per POST means an accepted start whose response was lost is retried as
    a SECOND live run nobody knows about. But a key derived from CONTENT alone has the
    opposite defect: a deliberate re-run of the same prompt presents the same key, and
    the engine hands back the finished old run instead of starting the intended new one.
    So this hash names the logical start for FINDING its pending invocation, and the
    invocation id (below) is what actually rides the wire as Idempotency-Key.
    """
    digest = hashlib.sha256("\0".join(str(part or "") for part in parts).encode("utf-8", errors="replace"))
    return digest.hexdigest()


def new_invocation_id() -> str:
    """A logical invocation id: minted ONCE per intended invocation, never per POST.

    The wire Idempotency-Key derives from it (verbatim — it is already opaque and
    unique). An ordinary ``delegate_start`` ALWAYS mints a fresh one — the owner's
    contract: an intended new start is a NEW id, even for an identical prompt. Reuse
    happens only when the caller EXPLICITLY names a pending invocation (the retry
    token from a start whose outcome was unknown), so Claudexor's replay check can
    return the run it already accepted; nothing is ever reused by content-matching,
    because two identical intentions are still two intentions.
    """
    return uuid.uuid4().hex


from ouroboros.delegate_invocation import (  # noqa: E402, F401 -- public custody readers
    invocation_record,
    _request_facts,
)
from ouroboros.delegate_pending import replay_store_unproven  # noqa: E402, F401 -- public custody reader
from ouroboros.delegate_accepted import bind_started  # noqa: E402, F401 -- every STARTED writer of an invocation


def record_start_requested(drive_root: Any, *, gateway: Any = None, registration_resolution=None,
                           request_write_scope: Callable[[], ContextManager[Callable[[], None]]] | None = None,
                           **payload: Any) -> bool:
    """Durably name the resources a start is about to bind, BEFORE the POST.

    Returns whether the row LANDED; without it the caller must not POST:
    a worker crash before ``record_started`` would leave the run unfindable.
    With the start's ``gateway`` the row lands while its registration is held; a refusal raises typed.

    The full replay envelope goes to raw CAS before its event reference. Use
    ``write_blob``, never a redacted ``persist_call`` projection: request values
    must retain the engine's canonical JSON digest on an idempotent retry. Held
    heads (``held_heads``) ride it by address and revision (``delegate_pending.stored_request``).
    """
    from ouroboros.delegate_registration_policy import checked_registration
    from ouroboros.owner_pause import admit_delegated_start

    with (checked_registration(drive_root, gateway, payload, registration_resolution) if gateway is not None
          else nullcontext()):
        body, heads = payload.get("request"), payload.pop("held_heads", None)
        if isinstance(body, dict) and body:
            from ouroboros.delegate_pending import request_shape, stored_request
            from ouroboros.delegate_workspace_hold import start_workspace
            from ouroboros.observability import write_blob

            try:
                stored, held = stored_request(drive_root, body, heads)
                ref = write_blob(pathlib.Path(drive_root), stored, kind="json")
            except Exception:
                log.warning("delegate custody request body could not be stored", exc_info=True)
                return False
            payload = {key: value for key, value in payload.items() if key != "request"}
            payload.update(request_ref=ref, request_shape=request_shape(body), prompt_chars=len(str(body.get("prompt") or "")),
                           registration_workspace=payload.get("registration_workspace") or start_workspace(
                               body, payload.get("execution_root")), **held)  # a thread's folder rides as given
        return admit_delegated_start(drive_root, payload, request_write_scope=request_write_scope)


def record_started(drive_root: Any, custody: RunCustody,
                   shape: Optional[Dict[str, Any]] = None, *, publish: bool = True, propagate_contention: bool = False) -> bool:
    """Memoize the run and write its authoritative row. Returns whether the row LANDED.

    A start whose row did not land is custodied by this process only: after this
    worker dies nothing can name, wait on, cancel or settle the live run. ``publish=False``
    keeps it so on purpose (``delegate_accepted.bind_started`` without its decision lock).
    ``shape`` (access/mode/isolation/delegated/root) rides the SAME row — a shape
    recorded separately can lose one half of itself to a crash between writes. Recovery with an admitting store or
    retriable contention memoizes only after commit, so a rejected observation cannot displace another handle.
    Duplicate starts use replay's first-wins merge so the memo cannot diverge from the durable facts.
    """
    # Mirror the STARTED shape in memory; persist it with the snapshot and resource bindings in one row.
    for attr in ("access", "mode", "isolation"):
        if shape and attr in shape:
            setattr(custody, attr, str(shape.get(attr) or ""))
    for attr in _STARTED_OPTION_FIELDS:
        if shape and isinstance(shape.get(attr), str):
            setattr(custody, attr, shape[attr])
    if shape and "delegated" in shape:
        custody.delegated = shape.get("delegated") is True
    previous = _CUSTODY.get(custody.run_id)
    if (previous and previous is not custody and (previous.task_id, previous.invocation_id) ==
            (custody.task_id, custody.invocation_id) and (not previous.daemon_store_id or not custody.daemon_store_id
                                                         or previous.daemon_store_id == custody.daemon_store_id)):
        _merge_started_into(custody, previous)
    custody.restrict_registration_owner()
    memo_on_commit = propagate_contention or (custody.window_started_at is not None and bool(custody.daemon_store_id))
    if not memo_on_commit:
        _CUSTODY[custody.run_id] = custody
    if not publish:
        return False
    landed = emit(drive_root, STARTED, {
        "run_id": custody.run_id,
        "daemon_store_id": custody.daemon_store_id,
        **({"engine_ref": copy.deepcopy(custody.engine_ref)} if custody.engine_ref else {}),
        "project_owned": custody.project_owned, "project_persistent": custody.project_persistent,
        "resource_ref": custody.resource_ref or {},
        **{key: copy.deepcopy(getattr(custody, key)) for key in _STARTED_MAPPING_FIELDS},
        "work_order_source_request": custody.work_order_source_request or {},
        **({"prompt_cache_ttl": copy.deepcopy(custody.prompt_cache_ttl)}
           if isinstance(custody.prompt_cache_ttl, dict) else {}),
        **{key: getattr(custody, attr) for attr, key in _STARTED_STR_FIELDS},
        **(shape or {}),
        **{key: getattr(custody, key) for key in _STARTED_OPTION_FIELDS if getattr(custody, key) is not None},
    }, **({"propagate_contention": True} if propagate_contention else {}))
    if landed and memo_on_commit:
        _CUSTODY[custody.run_id] = custody
    if landed and custody.capture_id and custody.continuation_of:
        _supersede(_CUSTODY, custody)
        try:
            from ouroboros.delegate_terminal import refresh_disposed_reconciliation

            refresh_disposed_reconciliation(drive_root, custody.continuation_of, reader_task_id=custody.task_id)
        except Exception:
            log.warning("Superseded custody disclosure refresh failed for run %s", custody.continuation_of,
                        exc_info=True)
    return landed


def record_output_consumed(drive_root: Any, custody: RunCustody, *,
                           artifact: str, byte_length: int, sha256: str,
                           chars: int, lines: int, reader_task_id: str = "") -> bool:
    from ouroboros.delegate_output import record_output_consumed as _record

    return _record(
        drive_root, custody, artifact=artifact, byte_length=byte_length,
        sha256=sha256, chars=chars, lines=lines, reader_task_id=reader_task_id,
    )


def output_disposition(custody: RunCustody) -> Dict[str, Any]:
    from ouroboros.delegate_output import output_disposition as _disposition

    return _disposition(custody)


def is_terminal(detail: Dict[str, Any]) -> bool:
    from ouroboros.delegate_custody_usage import is_terminal as _is_terminal

    return _is_terminal(detail, TERMINAL_STATES)


def retire_project(drive_root: Any, gateway: Any, custody: RunCustody, *, live_task_ids=None,
                   recoverable_handles=(), read_reviews=None) -> str:
    """Serialize the replay-to-retirement decision: ``removed``, ``kept``, or "" while the duty stays."""
    from ouroboros.delegate_registration_policy import KEPT, PROJECT_HAS_THREADS, RETIRED, observe_registration_reviews
    observed = observe_registration_reviews(drive_root, custody, read_reviews) if read_reviews else None
    with project_retirement_lock(drive_root, custody.project_id, engine=custody):
        retired, reason = retire_registration_locked(drive_root, gateway, custody, live_task_ids=live_task_ids,
                                                      recoverable_handles=recoverable_handles, observed=observed)
    if retired:
        return RETIRED
    return KEPT if reason in ("persistent_registration", "registration_unproven", PROJECT_HAS_THREADS) else ""


def _release_registration(drive_root: Any, custody: RunCustody, **facts: Any) -> bool:
    """Our custody over the registration ends: the memo (every sibling on its engine, exactly as
    the replay clears them) and the durable row, ``facts`` naming why it was kept."""
    from ouroboros.execution_domain import registration_engine

    project_id, engine = custody.project_id, registration_engine(custody)
    if not emit(drive_root, PROJECT_RETIRED, {"run_id": custody.run_id, "task_id": custody.task_id,
            "project_id": project_id, **({"daemon_store_id": custody.daemon_store_id} if custody.daemon_store_id else {}),
            **({"engine_ref": dict(custody.engine_ref)} if custody.engine_ref else {}), **facts}):
        return False
    for sibling in (custody, *_CUSTODY.values()):
        if sibling.project_id == project_id and registration_engine(sibling) == engine:
            if sibling.project_owned or not sibling.registration_outcome:
                sibling.registration_outcome = "kept" if facts.get("project_kept") else str(facts.get("removal_outcome") or "retired")
            sibling.project_owned = False
    return True


def retire_registration_locked(drive_root: Any, gateway: Any, custody: RunCustody, *,
                               live_task_ids=None, recoverable_handles=(), workspace_timeout_sec=None, observed=None) -> Tuple[bool, str]:
    """Decide once under the project lock, for a durable duty or the unsent start that just created it."""
    from ouroboros.delegate_custody_current import mark_removal, removal_status, run
    from ouroboros.delegate_registration_policy import PROJECT_HAS_THREADS, REGISTRATION_IN_USE, engine_facts, registration_use, remove_custody_registration, settled_thread_refusal
    from ouroboros.execution_domain import registration_engine

    engine = engine_facts(gateway)
    if not custody.project_id or registration_engine(engine) != registration_engine(custody):
        return False, "registration_store_changed"
    try:
        use = registration_use(drive_root, custody, live_task_ids=live_task_ids,
                               recoverable_handles=recoverable_handles, **({"observed": observed} if observed else {}))
    except Exception:
        log.warning("Retirement deferred: custody unread for project %s", custody.project_id, exc_info=True)
        use = None
    if use is None or not use.owned:
        return False, "retirement_owed"
    if use.in_use and not use.persistent:
        return False, REGISTRATION_IN_USE
    kept = "persistent_registration" if use.persistent else ""
    facts = {"project_kept": True} if kept else {}
    if kept and (pending := removal_status(drive_root, custody.project_id, engine)[0]):
        if pending != "custody_kept":
            return False, REGISTRATION_IN_USE
        facts["removal_lane"] = ""
    if not kept:
        try:
            outcome, detail = remove_custody_registration(drive_root, gateway, custody.project_id, engine, use,
                live_task_ids=live_task_ids, recoverable_handles=recoverable_handles, workspace_timeout_sec=workspace_timeout_sec)
            if outcome == "held":
                return False, detail
            if outcome == "kept":
                kept = detail
                facts = {"project_kept": True, "reason": kept}
            else:
                facts = {"removal_outcome": outcome, "removal_lane": ""}
        except Exception as exc:
            refusal = {"code": str(getattr(exc, "code", "") or ""), "status": int(getattr(exc, "status_code", 0) or 0)}
            if settled_thread_refusal(drive_root, custody, exc):
                kept = PROJECT_HAS_THREADS
                facts = {"project_kept": True, "reason": kept, "removal_lane": "", **refusal}
            else:
                log.warning("Retirement of project %s deferred: %s", custody.project_id, exc)
                if refusal["code"] != "registration_unconfirmed":
                    emit(drive_root, PROJECT_RETIRE_FAILED, {"run_id": custody.run_id, "task_id": custody.task_id,
                         "project_id": custody.project_id, "reason": str(exc)[:500], **refusal})
                return False, "retirement_owed"
    reason = kept or ("gone_after_unknown" if facts.get("removal_outcome") == "gone_after_unknown" else "")
    retired = not reason
    if not _release_registration(drive_root, custody, **facts):
        # A late store binding may move the duty: clear the verified old intent only with no exact owner left.
        fresh = run(drive_root, custody.run_id) if custody.run_id else None
        if (fresh and registration_engine(fresh) != registration_engine(custody)
                and "removal_lane" in facts):
            from ouroboros.delegate_custody_current import registration_snapshot
            rows, _, owed = registration_snapshot(drive_root, custody.project_id, custody)
            if not owed and not any(r.project_owned and registration_engine(r) == registration_engine(custody)
                                    for r in rows.values()):
                mark_removal(drive_root, custody.project_id, engine, "")
        return False, "retirement_owed"
    return retired, reason


def close_absent_run(drive_root: Any, gateway: Any, custody: RunCustody, reason: str, *, absence: Any) -> None:
    """Close one owning-store absence without fabricating terminal output or money.

    ``absence`` is the 404 that proved it: the locked recheck judges the current row by that
    same answer, never by a cached handshake identity."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    with actor_decision_lock(drive_root, custody.task_id):
        current = run(drive_root, custody.run_id) or custody
        if current.settled:
            custody.settled = True
            return
        if not _absence_provable(current, absence, gateway):
            raise ClaudexorUnavailable("daemon_store_identity_unproven", "Run absence is unproven in its owning store")
        custody.settled = emit(drive_root, CLOSED_ABSENT, {
            "run_id": custody.run_id, "task_id": custody.task_id, "route": custody.route_id,
            "project_id": custody.project_id, "reason": reason, "daemon_store_id": answering_store_id(absence),
            "invocation_id": current.invocation_id,
        })
    # Network retirement is independent of the closed fact, outside the actor lock.
    retire_project(drive_root, gateway, custody)
    if custody.settled:
        # The fault projection has its OWN writer pair: reconciliation never passes _cancel_result to clear it.
        resolve_containment_fault(drive_root, custody, "closed_absent")
        from ouroboros.delegate_capture_attempt import refresh_after_absence
        refresh_after_absence(drive_root, custody)


def settle_run(drive_root: Any, gateway: Any, custody: RunCustody, detail: Dict[str, Any]) -> Dict[str, Any]:
    """Compatibility settlement for the panel/control owners; collection separates cleanup."""
    from ouroboros.delegate_collection import observe_run, record_terminal_money

    try:
        observe_run(drive_root, custody, detail)
    except Exception:
        log.warning("Terminal observation was not retained for %s", custody.run_id, exc_info=True)

    already_settled = custody.settled
    result = record_terminal_money(drive_root, custody, detail)
    if result.get("deferred") == "custody_owner_mismatch":
        return result
    retire = not custody.invocation_id if custody.review_owned else custody.project_persistent
    if not already_settled and custody.project_id and retire:
        retire_project(drive_root, gateway, custody)
    if not already_settled and custody.settled:
        resolve_containment_fault(drive_root, custody, "settled_terminal")
    result.update(custody.registration_settlement())
    return result


# -- cancellation --------------------------------------------------------------


def open_containment_faults(drive_root: Any) -> List[Dict[str, Any]]:
    """Containment faults with no later resolution: runs that MAY still be live.

    Read on every context build, from the held runs' rows: the reducer keeps the
    incident row on the run until its resolution, settlement or closure clears it, so
    an open incident can never age out (it used to fall out of a tail-bounded chain
    scan, which is why a separate projection file once existed). Unavailable store:
    no answer, never an empty one — the caller treats the exception as unknown.
    """
    from ouroboros.delegate_custody_current import held_runs

    return [dict(custody.containment_fault) for custody in held_runs(drive_root).values()
            if custody.containment_fault]


def output_unread(custody: RunCustody) -> bool:
    """Staged in full and never read to EOF, whatever the money's state: continuation
    advice keys on the observed terminal, not on settlement (#1969)."""
    return bool(custody.output_artifact and custody.output_complete and not custody.output_consumed)


def settled_output_unread(custody: RunCustody) -> bool:
    """One predicate for "settled, staged in full, and never read to EOF".

    Shared by the settlement row, the parent-facing payload and the health invariant so
    the three cannot drift into disagreeing about the same run.
    """
    return bool(custody.settled and output_unread(custody))


def record_settled_unread(drive_root: Any, custody: RunCustody) -> bool:
    """Name a settled-but-never-read result durably, once per RUN. Returns the fact.

    Once per run and not once per poll: a re-wait on an already settled run must not
    append a second identical row, which would read as a second omission. The
    ``unread_disclosed`` flag replays like every other custody fact, so a restarted
    worker does not repeat it either.
    """
    if not settled_output_unread(custody):
        return False
    if not custody.unread_disclosed:
        custody.unread_disclosed = emit(drive_root, SETTLED_UNREAD, {
            "run_id": custody.run_id, "task_id": custody.task_id,
            "root_task_id": custody.root_task_id, "parent_task_id": custody.parent_task_id,
            "route": custody.route_id, "artifact": custody.output_artifact,
            **({"source": dict(custody.output_source)} if custody.output_source else {}),
        })
    return True


def settled_unread_outputs(drive_root: Any, state: Optional[Dict[str, RunCustody]] = None) -> List[RunCustody]:
    """Settled runs whose verified FULL output was never read to EOF.

    The counterpart of ``open_containment_faults`` for the D7 class, and self-clearing
    for the same reason: the acknowledgement row flips ``output_consumed`` in the very
    replay this reads, so the entry disappears the moment the nanny performs the read.
    Only VERIFIED FULL staged content qualifies — a preview was never acknowledgeable,
    and a run that staged nothing (inline result, cancelled, failed with no output) owes
    nothing and must never appear here.
    """
    return [custody for custody in (state if state is not None else replay(drive_root)).values()
            if settled_output_unread(custody)]


def undisposed_patches(drive_root: Any, state: Optional[Dict[str, RunCustody]] = None) -> List[RunCustody]:
    """Settled snapshot or directory-copy work awaiting explicit apply/reject.

    The C1 counterpart of ``settled_unread_outputs``: a run that executed in a
    private snapshot and settled — through the nanny OR through reconciliation —
    holds real work that reaches the shared tree only via
    ``integrate_delegated_patch``. Until that disposition lands, the snapshot and
    the captured patch persist (the GC keeps them), and this projection keeps the
    obligation VISIBLE instead of letting an orphaned run's work sit on disk
    forever, preserved but findable by nobody. Self-clearing: the
    ``PATCH_DISPOSED`` row flips ``patch_disposed`` in the very replay this reads.
    """
    return [custody for custody in (state if state is not None else replay(drive_root)).values()
            if (custody.snapshot_id or (custody.resource_ref.get("workspace_kind") == "directory"
                                       and custody.resource_ref.get("strategy") == "copy"))
            and custody.settled and not custody.patch_disposed and candidate_apply_possible(custody)]


def record_containment_fault(drive_root: Any, custody: RunCustody, reason: str,
                             detail: str = "", **facts: Any) -> bool:
    """A run we tried to stop and could not verify stopped is a LOUD, durable incident; returns whether it landed.

    It surfaces as a CRITICAL health invariant until a verified terminal receipt (or a
    settlement) resolves it — never as a reassuring string in a tool result.

    ``facts`` carries the typed evidence for the specific guarantee that was not
    delivered (which access profile was enforced, which harness HOME was applied). ONE
    author for this row: an unverified cancel and a breached containment produce the
    same incident shape, so a reader never has to know which path wrote it.

    The reducer keeps the incident on the run's row (the surface the health invariant reads) until a resolution
    clears it, and a row its writer marks ``yields`` never replaces one standing; the chain row is the forensic record.
    ``detail`` is the incident's EVIDENCE, and a durable incident whose evidence was
    silently cut is half an incident: the bound goes through the shared
    disclosed-truncation contract (marker + original length), never a bare slice
    (P34R.5, DEVELOPMENT.md "No silent truncation").
    """
    from ouroboros.utils import truncate_review_artifact

    return emit(drive_root, CONTAINMENT_FAULT, {
        "run_id": custody.run_id, "task_id": custody.task_id, "route": custody.route_id,
        "project_id": custody.project_id, "reason": reason,
        "detail": truncate_review_artifact(str(detail or ""), 2000),
        **facts,
    })


def resolve_containment_fault(drive_root: Any, custody: RunCustody, reason: str, *, expected_reason: str = "") -> None:
    emit(drive_root, CONTAINMENT_RESOLVED, {"run_id": custody.run_id, "task_id": custody.task_id, "reason": reason,
                                         **({"expected_reason": expected_reason} if expected_reason else {})})


def cancel_and_verify(drive_root: Any, gateway: Any, custody: RunCustody, reason: str, *, owner_stop=None) -> Dict[str, Any]:
    """Cancel once and verify terminality or absence in the owning store."""
    from ouroboros.delegate_resume import prepare_recovered_cancel, recovered_cancel_detail, stop_read_run
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.peer import peer_cancel_proven_unsent
    from ouroboros.peer_channel_queue import accept_verified_cancel
    from ouroboros.transport_custody import is_pre_dispatch_transport_failure

    recovered = getattr(custody, "resume_start_state", None) is not None
    if (recovered and not custody.settled
            and (observed := prepare_recovered_cancel(drive_root, gateway, custody, reason, owner_stop)) is not None):
        return observed
    accepted, control_status, control_error, unsent, intent = False, "", "", False, ""

    def outcome(kind: str, state: str = "", **extra: Any) -> Dict[str, Any]:
        return _cancel_result(drive_root, custody, kind, accepted=accepted, control_status=control_status,
                              state=state, stop_intent=intent, **extra)

    if custody.settled:
        return outcome(CANCEL_CONFIRMED, "settled")
    try:
        receipt = gateway.cancel_run(custody.run_id, reason=str(reason or ""))
        row = receipt if isinstance(receipt, dict) else {}
        accepted, control_error = accept_verified_cancel(drive_root, custody.engine_ref, row, require_verdict=recovered)
        control_status, intent = str(row.get("status") or ""), str(row.get("stopIntent") or "")
    except ClaudexorUnavailable as exc:
        # A refused control is no verdict on the run. Only the read-back decides whether it left the store.
        control_error, intent = f"{exc.code}: {exc}", str(getattr(exc, "stop_intent", "") or "")
        unsent = recovered and not exc.status_code and (
            is_pre_dispatch_transport_failure(exc) or peer_cancel_proven_unsent(custody.engine_ref, exc))
    try:
        detail = stop_read_run(gateway, custody.run_id)
    except ClaudexorUnavailable as exc:
        if daemon_says_absent(exc, gateway=gateway, run=custody):
            close_absent_run(drive_root, gateway, custody, "get_run_absent", absence=exc)
            return outcome(CANCEL_CONFIRMED, "absent")
        return outcome(CANCEL_CONTAINMENT_FAULT,
                       fault_reason="cancel_unreachable" if control_error else "cancel_unverified",
                       detail=control_error or f"{exc.code}: {exc}", control_owed=unsent)
    state = str(summary_of(detail).get("state") or "")
    if names_another_run(detail, custody.run_id) or recovered and not recovered_cancel_detail(gateway, custody, detail, for_stop=True):
        return outcome(CANCEL_CONTAINMENT_FAULT, fault_reason="cancel_unverified",
                       detail="read-back did not verify the same run and store", control_owed=unsent)
    if state in TERMINAL_STATES:
        settle_run(drive_root, gateway, custody, detail)
        # A caller collecting this terminal needs the detail even if its next fetch fails.
        return outcome(CANCEL_CONFIRMED, state, terminal_detail=detail)
    if control_error:
        return outcome(CANCEL_CONTAINMENT_FAULT, state, fault_reason="cancel_unreachable",
                       detail=control_error, control_owed=unsent)
    if accepted:
        return outcome(CANCEL_REQUESTED, state)
    if row.get("accepted") is False:
        return outcome(CANCEL_FAILED, state, fault_reason=CANCEL_REJECTED_RUN_STILL_LIVE,
                       detail=f"daemon refused the cancel; run state is {state or 'unknown'}")
    return outcome(CANCEL_FAILED, state, fault_reason="cancel_unverified",
                   detail=f"cancel was not confirmed; run state is {state or 'unknown'}")


def _cancel_result(drive_root: Any, custody: RunCustody, outcome: str, *, accepted: bool, control_status: str,
                   state: str, fault_reason: str = "", detail: str = "", control_owed: bool = False,
                   terminal_detail: Optional[Dict[str, Any]] = None, stop_intent: str = "") -> Dict[str, Any]:
    emit(drive_root, CANCEL_OUTCOME, {
        "run_id": custody.run_id, "task_id": custody.task_id, "outcome": outcome,
        "accepted": accepted, "control_status": control_status, "state": state, "control_owed": control_owed})
    if fault_reason:
        record_containment_fault(drive_root, custody, fault_reason, detail)
    elif outcome == CANCEL_CONFIRMED:
        resolve_containment_fault(drive_root, custody, "verified_terminal")
    result = {"outcome": outcome, "accepted": accepted, "control_status": control_status, "state": state,
              "fault_reason": fault_reason, "detail": detail}
    if control_owed:  # the owed control IS the new fact; without it the historical six-key shape stays untouched
        result["control_owed"] = True
    if stop_intent:  # a remote Stop: what this Mac kept of it (``stopIntent``), a local fact beside the verdict
        result["stop_intent"] = stop_intent
    if terminal_detail is not None:  # the read-back, for the caller; the custody event keeps the control facts alone
        result["terminal_detail"] = terminal_detail
    return result

# -- reconciliation ------------------------------------------------------------


def owned_project_registrations(drive_root: Any, state: Optional[Dict[str, RunCustody]] = None) -> List[RunCustody]:
    """Runs whose registration is still owned, settled or not (``open_runs`` cannot see one that outlives its run)."""
    if state is None:
        from ouroboros.delegate_custody_current import held_runs

        state = held_runs(drive_root)  # an owned registration is a held row
    return [custody for custody in state.values() if custody.project_owned and custody.project_id]


def retire_settled_registrations(drive_root: Any, gateway: Any, *, live_task_ids=None, recoverable_handles=(),
                                 projects=None, look=None, read_reviews=None) -> None:
    """Retire settled projects of this engine (only ``projects``, (engine, id) keys, when named), then owed registrations once unused.
    ``look()``: the current live ids and handles before each, None ends the pass. Idempotent, fail-soft."""
    from ouroboros.delegate_registration_policy import engine_facts, retire_owed
    from ouroboros.execution_domain import registration_engine

    serving = registration_engine(engine_facts(gateway))
    by_project = {}
    for row in sorted(owned_project_registrations(drive_root), key=lambda row: row.run_id):
        if row.settled and registration_engine(row) == serving and (projects is None or (serving, row.project_id) in projects):
            by_project.setdefault(row.project_id, row)
    look = look or (lambda: (live_task_ids, recoverable_handles))
    for project_id, owner in by_project.items():
        if (now := look()) is None:
            return
        try:
            retire_project(drive_root, gateway, owner, live_task_ids=now[0], recoverable_handles=now[1],
                           **({"read_reviews": read_reviews} if read_reviews else {}))
        except Exception:
            log.warning("Registration sweep failed for project %s", project_id, exc_info=True)
    retire_owed(drive_root, gateway, look=look, examined=by_project, projects=projects,
                **({"read_reviews": read_reviews} if read_reviews else {}))


__all__ = [
    "ActorDecisionLockUnavailable",
    "CANCEL_CONFIRMED",
    "CANCEL_CONTAINMENT_FAULT",
    "CANCEL_FAILED",
    "CANCEL_REQUESTED",
    "FOREIGN",
    "OWNED",
    "RunCustody",
    "SOURCE_RANGE_DELIVERY_CONFIRMED",
    "SUPERSEDED",
    "TERMINAL_STATES",
    "UNKNOWN",
    "actor_decision_lock",
    "admitted_store_id",
    "cancel_and_verify",
    "capture_key",
    "close_absent_run",
    "custody_log_unreadable",
    "custody_root",
    "bind_started",
    "daemon_says_absent",
    "delegated_capture_dir",
    "disclosed_spend",
    "disposition_lock_path",
    "emit",
    "held_run_names",
    "idempotency_key",
    "is_terminal",
    "invocation_record",
    "lookup",
    "names_another_run",
    "new_invocation_id",
    "open_containment_faults",
    "open_runs",
    "open_snapshot_ids",
    "output_disposition",
    "pending_invocations",
    "reconcile_orphaned_runs",
    "replay_store_unproven",
    "record_containment_fault",
    "record_output_consumed",
    "record_patch_apply_resolved",
    "record_patch_apply_started",
    "record_patch_captured",
    "record_patch_disposed",
    "record_start_requested",
    "record_settled_unread",
    "record_started",
    "release_task_runs",
    "reconcile_task_runs",
    "retire_project",
    "review_owned_source",
    "run_timing",
    "settle_run",
    "settled_output_unread",
    "settled_unread_outputs",
    "summary_of",
    "task_execution_evidence",
    "undisposed_patches",
    "work_order_source_verification",
    "record_source_range_verified",
]


from ouroboros.delegate_custody_reconcile import (  # noqa: E402, F401 -- this facade stays its leaves' one import surface
    _reconcile_each,
    _reconcile_one,
    _recover_pending_invocation,
    open_runs,
    pending_invocations,
    reconcile_orphaned_runs,
    reconcile_task_runs,
    release_task_runs,
)
