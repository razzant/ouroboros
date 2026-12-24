"""Relationship admission over the existing schedule/result/control owners.

Provenance is host-authored; relationship is an explicit model decision. A row
written before relationships were recorded (no ``followup_relation`` at all)
keeps its published launch and own-root expense rules, relationship still
``unknown``: only an actual Stop or owner Pause of its origin
holds it, and no shared wallet is inferred. A published owner-door row (no
source, origin or relationship) is independent. A recorded but unreadable
relationship never dispatches or acquires a wallet. A Stop's identity survives in
the original result; Restart's episode is history in the schedule document.
Neither enabled nor a timestamp releases a control. The lifecycle writer alone
records an audited release of the exact observed hold.

Final starts use queue -> schedule -> cancellation -> origin launch locks. Pause
waits outside queue, then rechecks launch authority without waiting under queue;
cancellation never acquires schedule. No new occurrence or receipt protocol lives here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import uuid
import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace

from supervisor.cancel_publication import PEER_CANCEL_SOURCE

STOP_SOURCES = frozenset({"http_single", "http_cascade", "http_graceful",
                          "owner", "owner_stop", "agent_tool", "owner_restart",
                          PEER_CANCEL_SOURCE})  # a linked Ouroboros's cancel of its letter (gateway/peer_letters_api)
# The legacy top-level origin can recover a resource, but it never proves a relationship.
HOST_FIELDS = ("followup_origin", "followup_relation", "followup_hold",
               "followup_released", "followup_wait", "origin_task_id", "retarget_recovered_resource")
_CONTROL_DEPTH = threading.local()


class StopActionConflict(RuntimeError):
    """A known action identity was reused with different control arguments."""


def new_stop_fields(source, *, previous=None, action_id="", action_binding=()):
    """Keep exact retries on the current control, even after a later Stop.

    Receipts travel in the existing cancel/result carrier, never a second store.
    Legacy calls without identity are distinct accepted actions, not deduplicated
    by arguments or time. A reused identity cannot change the action's meaning.
    """
    from ouroboros.utils import utc_now_iso
    if source not in STOP_SOURCES:
        return {}, False
    prior = previous or {}
    receipts = dict(prior.get("action_receipts") or {})
    if action_id:
        key = hashlib.sha256(action_id.encode()).hexdigest()
        binding = hashlib.sha256(json.dumps(action_binding).encode()).hexdigest()
        if key in receipts:
            if receipts[key] != binding:
                raise StopActionConflict("stop_action_id reused with a different action")
            return {"followup_stop": copy.deepcopy(prior)}, True
        receipts[key] = binding
    return {"followup_stop": {"control_id": uuid.uuid4().hex, "source": str(source),
            "requested_at": utc_now_iso(), **({"action_receipts": receipts} if receipts else {})}}, False


def legacy_stop_control(cause):
    """A Stop from before explicit schedule controls keeps its original release identity."""
    if cause.get("source") in STOP_SOURCES and cause.get("request_id"):
        return {"control_id": cause["request_id"]}
    return {}


def legacy_unrecorded(record):
    """No relationship decision was ever recorded: the published row shape."""
    return "followup_relation" not in record


def relation_kind(record):
    relation = record.get("followup_relation") or {}
    if isinstance(relation, dict) and relation.get("kind") in {"related", "independent"}:
        return relation["kind"]
    # Only the established skill producer or an explicit owner creation has
    # independent semantics. An arbitrary historical source is not proof. The
    # published owner door stamped no source, origin or relationship: that
    # structural shape is an owner schedule, never a task's continuation.
    if record.get("source") == "owner" or (record.get("source") == "skill_manifest" and record.get("skill")):
        return "independent"
    if not record.get("source") and not record.get("followup_origin") and legacy_unrecorded(record):
        return "independent"
    return "unknown"


def origin_of(record):
    origin = record.get("followup_origin")
    if isinstance(origin, dict) and origin.get("task_id"):
        return {key: str(origin.get(key) or "") for key in ("task_id", "root_task_id")}
    if record.get("source") == "task_followup":
        meta = (record.get("task") or {}).get("metadata") or {}
        task_id = str(meta.get("origin_task_id") or "")
        lifted_root = origin.get("root_task_id") if isinstance(origin, dict) else None
        return {"task_id": task_id, "root_task_id": str(meta.get("origin_root_task_id") or task_id or lifted_root or "")}
    return {}


def _lost_source_resource_origin(record):
    # The old Activity toggle stripped the producer stamp. Keep the resource lookup,
    # never a new grant or a guess from the schedule name.
    if (record.get("source") or not legacy_unrecorded(record)
            or any(record.get(key) for key in ("followup_origin", "skill", "continuation_of"))):
        return None
    return ((record.get("task") or {}).get("metadata") or {}).get("origin_task_id") or record.get("origin_task_id")


def followup_definition(record):
    """A follow-up template, including a legacy row whose source remains lookup-only."""
    return record.get("source") == "task_followup" or bool(_lost_source_resource_origin(record))


def preserve_followup_origin(current, incoming):
    """Lift stored lineage before template cleanup, without granting a lost source authority."""
    if current.get("source") == "task_followup":
        canonical = current.get("followup_origin")
        canonical = canonical if isinstance(canonical, dict) else {}
        if not canonical.get("task_id") and any((origin := origin_of(current)).values()):
            incoming["followup_origin"] = {**canonical, **{key: value for key, value in origin.items() if value}}
    elif origin := _lost_source_resource_origin(current):
        incoming["origin_task_id"] = origin


def _resource_origin_id(record):
    """The producer lookup. A chat address alone says nothing about a resource."""
    template = record.get("task") if isinstance(record.get("task"), dict) else {}
    origin = record.get("followup_origin")
    return str((origin.get("task_id") if isinstance(origin, dict) else None) or
               (template.get("metadata") or {}).get("origin_task_id") or record.get("origin_task_id") or "")


def recover_resource_intent(root, record, *, for_edit=False):
    """Read one addressed producer, off-lock, for its positive workspace facts."""
    from ouroboros.schedule_contract import recorded_resource_intent
    from ouroboros.task_results import load_task_result

    if not (origin := _resource_origin_id(record)):
        return None
    try:
        result = load_task_result(root, origin, strict=True)
    except Exception as exc:
        if for_edit:
            from supervisor.queue_schedules import ScheduleRefused

            raise ScheduleRefused("origin_unavailable", "Cannot verify the previous Project; retry the edit.") from exc
        return None  # firing records the existing resource_intent_unknown hold
    intent = recorded_resource_intent(result) if result else None
    return {**intent, "recovered_from": origin} if intent else None


def resolve_relation(root, origin, kind, *, declared_by):
    """Resolve money off the schedule lock from actual task/ledger authority."""
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.task_results import load_task_result
    from ouroboros.usage_admission import task_billing_fields
    from ouroboros.usage_ledger import BillingAuthorityUnavailable

    if kind not in {"related", "independent"}:
        raise ValueError("followup_relation_required")
    relation = {"kind": kind, "declared_by": declared_by, "revision": uuid.uuid4().hex}
    if kind == "independent":
        return relation
    task_id, root_id = str(origin.get("task_id") or ""), str(origin.get("root_task_id") or "")
    if not task_id or not root_id:
        raise ValueError("followup_origin_unavailable")
    rows = [load_task_result(pathlib.Path(root), tid, strict=True) for tid in dict.fromkeys((task_id, root_id))]
    if any(not row for row in rows):
        raise ValueError("followup_origin_unavailable")
    actual_root = str(rows[0].get("root_task_id") or (rows[0].get("metadata") or {}).get("root_task_id") or task_id)
    if actual_root != root_id:
        raise ValueError("followup_origin_unavailable")
    try:
        billing = task_billing_fields({"id": task_id}, root_id, None, root)
    except BillingAuthorityUnavailable as exc:
        raise ValueError("followup_billing_authority_unavailable") from exc
    if not billing.get("billing_group_limit_source") or not billing.get("billing_group_limit_revision"):
        raise ValueError("followup_billing_authority_unavailable")
    relation["billing_group"] = {k: v for k, v in billing.items() if k.startswith("billing_group_")}
    deadlines = []
    for row in rows:
        meta = row.get("metadata") or {}
        for source in (row, meta, row.get("task_contract") or {}, meta.get("task_contract") or {}):
            raw = source.get("deadline_at")
            if raw:
                parsed = parse_deadline_ts(str(raw))
                if parsed is None:
                    raise ValueError("followup_deadline_unavailable")
                deadlines.append(parsed)
    relation["deadline_at"] = min(deadlines).isoformat() if deadlines else ""
    return relation


def policy_view(root, data, record, *, read_result=None):
    """Pure current projection; callers that authorize starts hold control locks.

    A busy or changed prepared read is a deferral, not a restriction to persist.
    Only result bodies may be supplied by the caller; Stop, Pause and Restart
    are read here, under the same control guard as before when deciding effects."""
    from ouroboros.cancel_intents import active_intents, _validated_single_cancel_target
    from ouroboros.owner_pause import read_fence, fence_closed
    from ouroboros.task_results import load_task_result, _TRULY_TERMINAL_STATUSES
    from ouroboros.deadline_utils import parse_deadline_ts
    from supervisor.schedule_occurrence import ReceiptChanged, contention
    import datetime

    kind = relation_kind(record)
    if kind == "independent":
        return {"relation": kind, "controls": {}, "wait": ""}
    controls, wait, busy, generation = {}, "", False, None
    released = record.get("followup_released")
    released = released if isinstance(released, dict) else {}
    bodies, stale = {}, False

    def read(tid):
        nonlocal stale
        if tid not in bodies:
            try:
                bodies[tid] = (read_result(tid) if read_result else load_task_result(root, tid, strict=True)) or None
            except ReceiptChanged:
                stale = True  # the retry resolver may wrap the exception
                raise
        return bodies[tid]

    try:
        from ouroboros.delegate_recovery import owner_restart_in_progress, pending_owner_restart
        if owner_restart_in_progress(root) or pending_owner_restart(root):
            wait = "owner_restart_in_progress"
        origin = origin_of(record)
        origin_ids = set(origin.values()) - {""}
        reader = SimpleNamespace(load=read)
        retry_leaves = {tid: _validated_single_cancel_target(root, tid, txn=reader) for tid in origin_ids}
        control_ids = origin_ids | set(retry_leaves.values())
        intents = active_intents(root, strict=True) if control_ids else {}
        copies = {}
        for tid in sorted(control_ids):
            row = read(tid)
            # A published row outlives its collected origin (no recorded Stop
            # there); an unreadable origin still raises as unknown authority.
            if not row and not (kind == "unknown" and legacy_unrecorded(record)):
                raise ValueError("followup_origin_unavailable")
            row = row or {}
            intent = intents.get(str(tid).strip()) or {}
            cause = row.get("cancel_origin") or {}
            copied = row.get("cancel_origin_copy")
            if (row.get("status") in _TRULY_TERMINAL_STATUSES and cause.get("scope") == "cascade"
                    and isinstance(copied, dict)):
                owner = copied.get("task_id")
                if (isinstance(owner, str) and owner != tid and retry_leaves.get(owner) == tid
                        and copied.get("request_id") == cause.get("request_id")
                        and (legacy := legacy_stop_control(cause))):
                    copies["stop:" + owner] = legacy["control_id"]
                    cause = {}  # this provenance never owns the leaf's independent control
            stop = intent.get("followup_stop") or row.get("followup_stop") or legacy_stop_control(intent or cause)
            if stop:
                controls["stop:" + tid] = stop["control_id"]
        # A settled old copy can supply an otherwise missing logical control. A direct
        # control wins regardless of ID order, including when Restore already released it.
        controls = {**copies, **controls}
        root_id = str(origin.get("root_task_id") or "")
        fence = read_fence(root, root_id) if root_id else {}
        if fence_closed(fence):
            pause_key = "pause:" + root_id
            # Only a terminal origin leaves an exact hold for Restore; the old tree stays closed.
            if (read(root_id) or {}).get("status") in _TRULY_TERMINAL_STATUSES:
                controls[pause_key] = fence["fence_id"]
            if pause_key not in controls or released.get(pause_key) != controls[pause_key]:
                wait = "origin_owner_paused"
        if kind == "related":
            generation = fence.get("generation") or 0  # released fences still name the Pause that happened
            relation = record["followup_relation"]
            binding = relation.get("billing_group") or {}
            if (not binding.get("billing_group_limit_source") or not binding.get("billing_group_limit_revision")
                    or "billing_group_limit_usd" not in binding):
                raise ValueError("followup_billing_authority_unavailable")
            deadline = relation.get("deadline_at")
            if deadline and (parse_deadline_ts(deadline) is None or
                            parse_deadline_ts(deadline) <= datetime.datetime.now(datetime.timezone.utc)):
                wait = "work_deadline_passed"
            fired_id = record.get("last_task_id")
            if fired_id:
                fired = read(fired_id) or {}
                if fired.get("status") not in {"completed", "cancelled", "failed"} and not bound_task(fired, record):
                    wait = "pending_binding_unavailable"
    except Exception as exc:
        wait, busy = "followup_authority_unavailable", stale or contention(exc)
    controls = {key: value for key, value in controls.items() if released.get(key) != value}
    # An unrecorded (published) relationship is held only by an actual control;
    # its release then needs the relationship decision like any unknown one.
    unknown_hold = kind == "unknown" and (controls or not legacy_unrecorded(record))
    reason = ("relationship_unknown" if unknown_hold else "" if kind == "unknown" else
              "origin_stopped" if any(not key.startswith("pause:") for key in controls) else
              "origin_owner_paused" if controls else "")
    hold = {"hold_id": _hold_id(record, controls), "reason": reason, "controls": controls} if reason else None
    return {"relation": kind, "controls": controls, "wait": wait, "hold": hold,
            **({"pause_generation": generation} if generation is not None else {}), **({"busy": True} if busy else {})}


def _hold_id(record, controls):
    relation = record.get("followup_relation")
    identity = {"schedule_id": record.get("id"), "controls": controls, "relation": relation_kind(record),
                "revision": relation.get("revision") if isinstance(relation, dict) else None}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def current_hold(record):
    """Classify old Restart fan-out as history, retaining every other control.

    Occurrence claims and firing history are untouched. The scheduler includes
    legacy Restart holds even on disabled settled rows, then audits retirement.
    A mixed hold gets the identity of its remaining controls: a Restore naming
    the old combined hold cannot release the reclassified one.
    """
    hold = record.get("followup_hold")
    controls = hold.get("controls") if isinstance(hold, dict) else None
    if not isinstance(controls, dict) or "restart" not in controls:
        return hold
    controls = {k: v for k, v in controls.items() if k != "restart"}
    return {**hold, "controls": controls, "hold_id": _hold_id(record, controls)} if controls else None


def observed_store(root, data):
    """Project current controls and their wait independently of assignment authorship, without writing."""
    from ouroboros.consciousness_authority import schedule_requires_own_time
    from supervisor import schedule_watch
    from supervisor.consciousness_carriers import observe_own_time
    from supervisor.schedule_view import apply_own_time_observation, finished

    out = copy.deepcopy(data)
    own_time = None
    for row in out.get("tasks", []):
        view = policy_view(root, out, row)
        if schedule_watch.pause_generation_changed(row, view.get("pause_generation")):
            schedule_watch.restricted(row)  # the display's copy alone; preserve the previous observation timestamps
        durable = row.get("followup_hold")
        observed = view.get("hold") or current_hold(row)
        row.pop("followup_hold", None)
        if observed:
            row["followup_hold"] = observed
        row["hold_persisted"] = bool(durable and durable == observed)
        row["followup_wait"] = view["wait"]
        row["relation"] = view["relation"]
        row["requires_consciousness"] = schedule_requires_own_time(row)
        relevant = (row["requires_consciousness"] and row.get("enabled", True) is not False
                    and not row.get("delete_requested_at") and not finished(row))
        if relevant and own_time is None:
            own_time = observe_own_time(root)
        apply_own_time_observation(row, own_time if relevant else None)
    return out


def scan_policy(root, snapshot, *, read_result=None, now=None):
    """Off-Q observations of rows that can act or still bind an admitted task.

    Pre-occurrence one-shots can retain an unstarted last_task_id: that live
    binding still owes Stop/Restore convergence even though the row is disabled.
    Settled historical ids need only their typed status, never their origins,
    except rows with an unretired Restart control. Those already in this finite
    schedule snapshot join the ordinary audited refresh once, including disabled
    rows; no task-history scan or GET-side migration is needed. Return pending
    signed-read recoveries by row index, so a second duty sharing an id keeps
    its own binding.
    """
    from ouroboros.store import StoreError, acquisition_budget
    from ouroboros.task_store import task_versions
    from ouroboros.task_status import SETTLED_STATUSES
    from supervisor import schedule_watch
    from supervisor.schedule_lifecycle import needs_skill_adoption
    from supervisor.schedule_occurrence import contention
    from supervisor.schedule_time import firing_point, parse_schedule_time, timezone_for_schedule

    rows = snapshot["tasks"]
    legacy, previews = set(), {}
    for i, row in enumerate(rows):
        tid = str(row.get("last_task_id") or "")
        if not tid or isinstance(row.get("occurrence"), dict):
            continue
        if not row.get("enabled", True):
            legacy.add(tid)
        elif (now is not None and (row.get("next_run_at") or schedule_watch.is_watch(row)) and relation_kind(row) == "independent"
              and not (row.get("delete_requested_at") or row.get("followup_wait")
                       or row.get("followup_hold") or needs_skill_adoption(row))
              and firing_point(row, now) is None):
            previews[i] = tid
    versions, deferred, recover = {}, set(), set()
    unknown = False
    if legacy or previews:
        try:
            with acquisition_budget(0):  # optional observations must not stall active rows
                versions = task_versions(root, legacy | set(previews.values()))
        except StoreError as exc:
            # Contention defers these optional bindings. On other failures, a fresh
            # signed read can still distinguish a live binding from an outcome preview.
            future = deferred if contention(exc) else recover
            for i in previews:
                row = rows[i]
                trigger = row.get("trigger")
                kind = trigger.get("type") if isinstance(trigger, dict) else None
                if str(kind or "cron").strip().lower() == "cron":
                    due = parse_schedule_time(row["next_run_at"], timezone_for_schedule(row))
                    if due is not None and due.timestamp() > now.timestamp():
                        future.add(i)
            unknown = bool(legacy or future)
    settled = {tid for tid, (_seq, status, _owes) in versions.items() if status in SETTLED_STATUSES}
    live = legacy & (versions.keys() - settled)
    # Outcome previews are still signed and checked before publication, independent of
    # whether binding work is unnecessary (settled) or deferred (inventory busy).
    previews_only = deferred | {i for i, tid in previews.items() if tid in settled}
    with acquisition_budget(0):
        views = {i: policy_view(root, snapshot, row, read_result=read_result) for i, row in enumerate(rows)
                 if i not in previews_only and (row.get("enabled", True) or isinstance(row.get("occurrence"), dict)
                 or row.get("delete_requested_at") or str(row.get("last_task_id") or "") in live
                 or current_hold(row) != row.get("followup_hold"))}
    return views, unknown or bool(live), recover


def confirm_policy_result(reads, tid):
    """Reuse a signed body; defer an unanswered preparation, not a strict absence check.

    Absence/quarantine and a receipt just rewritten by binding repair still need
    the usual strict read; neither is a failed preparation."""
    from ouroboros.task_results import load_task_result
    from supervisor.schedule_occurrence import ReceiptChanged, _read_back
    from supervisor.task_ownership import without_stack

    if tid in reads.errors:
        raise without_stack(reads.errors[tid])
    if tid not in reads.rows:
        raise ReceiptChanged(tid)
    if reads.stamps.get(tid) is not None:
        return _read_back(tid, reads=reads)
    return load_task_result(reads.root, tid, strict=True)


def restriction_change(record, view):
    """The proposed effective hold and whether it would change the durable restriction."""
    from supervisor import schedule_watch

    hold = view.get("hold") or current_hold(record)
    changed = not view.get("busy") and (record.get("followup_hold") != hold
                                        or record.get("followup_wait", "") != view["wait"]
                                        or schedule_watch.pause_generation_changed(record, view.get("pause_generation")))
    return hold, changed


def refresh_policy(root, data, record, *, read_result=None):
    """Persist restrictions only through the table producer's audited write seam."""
    view = policy_view(root, data, record, read_result=read_result)
    hold, changed = restriction_change(record, view)
    if not changed:
        return view  # contention is not a restriction to persist: no write, no audit flap
    from supervisor import queue_schedules as store, schedule_watch
    from supervisor.schedule_lifecycle import _audit_intent_failure

    before, after = copy.deepcopy(record), {**record, "followup_wait": view["wait"], "followup_hold": hold}
    if not hold:
        after.pop("followup_hold")
    schedule_watch.restricted(after)  # invalidates earlier answers, even for reads still under way
    audit = dict(drive_root=pathlib.Path(root), operation_id=uuid.uuid4().hex, actor="host",
                 task_id="", action="hold", schedule_id=str(record["id"]),
                 reason=hold.get("reason", "") if isinstance(hold, dict) and hold else view["wait"] or (
                     "restart_history" if current_hold(before) != before.get("followup_hold") else ""))
    if refusal := _audit_intent_failure(before, audit):
        raise refusal
    record.clear()
    record.update(after)
    try:
        store._write_scheduled_tasks(data, root)
    except Exception:
        record.clear()
        record.update(before)
        raise
    result = "held" if hold else ("waiting" if view["wait"] else "eligibility_restored")
    if not store._audit_schedule_mutation(phase="outcome", result=result, before=before, after=after, **audit):
        raise store.ScheduleRefused(
            "changed_audit_incomplete", "The restriction refresh was saved; its audit outcome was not confirmed.",
            audit_receipt={"audit": "incomplete", "operation_id": audit["operation_id"]})
    return view


@contextmanager
def control_guard(root, record):
    """Share cancellation and actual owner Pause's final local start boundary.

    An automatic caller (``queue_schedules.automatic_acquisitions``) tries each
    lock once; contention raises its typed refusal and nothing is changed."""
    from ouroboros.cancel_intents import cancellation_projection_lock
    from ouroboros.owner_pause import launch_lock
    from supervisor.queue_schedules import automatic

    if relation_kind(record) == "independent":
        yield
        return
    key = (str(pathlib.Path(root).resolve()), origin_of(record).get("root_task_id", ""))
    depths = getattr(_CONTROL_DEPTH, "keys", set())
    if key in depths:
        yield
        return
    wait = not automatic()
    with ExitStack() as stack:
        stack.enter_context(cancellation_projection_lock(root, wait=wait))
        origin = origin_of(record)
        if relation_kind(record) != "independent" and origin.get("root_task_id"):
            stack.enter_context(launch_lock(root, origin["root_task_id"], wait=wait))
        _CONTROL_DEPTH.keys = depths | {key}
        try:
            yield
        finally:
            _CONTROL_DEPTH.keys = depths


@contextmanager
def scheduled_start(root, task):
    """Final published worker handoff; no occurrence identity is manufactured.

Every pending task keeps its ID and existing dispatch evidence. Missing rows or
unknown relationships wait; restoring the schedule does not release task holds.
The occurrence owner persists dispatch before the physical handoff inside this fence.
"""
    from supervisor import queue_schedules as store

    meta = task.get("metadata") or {}
    schedule_id = str(meta.get("schedule_id") or "")
    if not schedule_id:
        yield True
        return
    with store.schedule_transaction(root):
        data = store.load_schedule_store(root)
        row = next((r for r in data["tasks"] if r.get("id") == schedule_id), None)
        if row is None:
            from ouroboros.task_results import load_task_result
            actual = load_task_result(pathlib.Path(root), str(task.get("id") or ""), strict=True) or {}
            meta = actual.get("metadata") if isinstance(actual.get("metadata"), dict) else {}
            # Only related work needs its row; a published task recorded none.
            kind = (meta.get("followup_relation") or {}).get("kind") if "followup_relation" in meta else ""
            yield bool(actual) and kind in {"", "independent", "unknown"}
            return
        with control_guard(root, row):
            view = refresh_policy(root, data, row)
            if view.get("busy"):  # contention defers the start; it never reads as a held row
                from ouroboros.store import StoreBusy
                error = StoreBusy("follow-up authority busy", reason="contention")
                error.rollback_confirmed = True
                raise error
            yield not (view.get("hold") or view["wait"] or row.get("followup_hold")) and bound_task(task, row)


def launch_cancel_guard(root):
    """The launch also needs this projection: borrow a related schedule's hold in this thread, or try once."""
    from ouroboros.cancel_intents import cancellation_projection_lock

    return (nullcontext() if any(path == str(root) for path, _ in getattr(_CONTROL_DEPTH, "keys", ()))
            else cancellation_projection_lock(root, wait=False))


def bound_task(task, record):
    """Prepared work must carry the current host relationship and original money.

    Independent and unrecorded (published) rows carry neither money nor a
    deadline: a task frozen before relationships existed keeps its identity.
    """
    from ouroboros.deadline_utils import parse_deadline_ts
    carried = (task.get("metadata") or {}).get("followup_relation") or {}
    kind = relation_kind(record)
    if kind == "independent":
        return carried.get("kind") in {None, "unknown", "independent"}
    if kind != "related":
        return legacy_unrecorded(record) and carried.get("kind") in {None, "unknown"}
    if carried.get("kind") != kind:
        return False
    relation = record.get("followup_relation") or {}
    if (task.get("metadata") or {}).get("billing_group") != relation.get("billing_group"):
        return False
    deadline = parse_deadline_ts(relation.get("deadline_at"))
    if deadline:
        carried = parse_deadline_ts(task.get("deadline_at"))
        contract = parse_deadline_ts((task.get("task_contract") or {}).get("deadline_at"))
        if carried is None or carried > deadline or (contract is not None and contract > deadline):
            return False
    return True


def bind_task(root, task, record):
    """Bind creation or a proven unrun occurrence to the row's host-owned facts.

    This changes neither task identity nor execution/resource intent. The
    occurrence owner alone may apply it to already admitted work.
    """
    from ouroboros.deadline_utils import parse_deadline_ts

    meta = task.setdefault("metadata", {})
    origin = origin_of(record)
    if root_id := origin.get("root_task_id"):
        meta["origin_root_task_id"] = root_id  # room admission can use a known root without a known supplier
    if task_id := origin.get("task_id"):
        meta["origin_task_id"] = task_id
        # The task's own record of who supplied its text stands (a later Schedules API edit, an accepted
        # occurrence's frozen author); only a template that recorded none is the follow-up's task's.
        meta.setdefault("objective_author", {"kind": "task", "task_id": task_id})
    meta["followup_origin"] = origin
    meta["followup_relation"] = copy.deepcopy(record.get("followup_relation") or {"kind": relation_kind(record)})
    if relation_kind(record) != "related":
        return
    from ouroboros.usage_ledger import BillingAuthorityUnavailable
    try:
        meta["billing_group"] = task_binding(root, record)
    except BillingAuthorityUnavailable as exc:
        raise ValueError("followup_billing_authority_unavailable") from exc
    contracts = _contract_copies(task)
    dates = [parse_deadline_ts(raw) for source in (record["followup_relation"], task, meta, *contracts)
             if (raw := source.get("deadline_at"))]
    if any(date is None for date in dates):
        raise ValueError("followup_deadline_unavailable")
    if dates:
        task["deadline_at"] = meta["deadline_at"] = min(dates).isoformat()
        for contract in contracts:  # build_task_contract still owns merging the two carriers
            contract["deadline_at"] = task["deadline_at"]


def normalize_template(record):
    """Discard host-shaped template input, including historical poisoned rows."""
    from ouroboros.schedule_contract import RESERVED_TEMPLATE_FIELDS
    template = copy.deepcopy(record.get("task") or {})
    for key in RESERVED_TEMPLATE_FIELDS:
        template.pop(key, None)
    template["metadata"] = _template_metadata(template)
    return template


def _template_metadata(template):
    from ouroboros.schedule_contract import RESERVED_TEMPLATE_FIELDS

    return {k: v for k, v in (template.get("metadata") or {}).items()  # only the host writer's origin declares own work
            if k not in RESERVED_TEMPLATE_FIELDS and k != "own_declared"}


def _contract_copies(template):
    return [contract for part in (template, template.get("metadata") or {})
            if isinstance(contract := part.get("task_contract"), dict)]


def _acts_for_place(record):
    """Use the same admitted metadata carrier as the occurrence's workspace selection."""
    from ouroboros.dialogue_provenance import presence_metadata_binding
    from ouroboros.schedule_contract import without_place_carrier

    metadata = _template_metadata(record.get("task") or {})
    return presence_metadata_binding(without_place_carrier(record, metadata)) is not None


def _has_text(value):
    return isinstance(value, str) and bool(value.strip())


def schedule_opening_text(record, template, *, skip_blank=False):
    """Resolve the same fallback at save and admission; follow-ups disregard whitespace-only text."""
    values = (template.get("text"), template.get("description"), record.get("description"), record.get("name"))
    return next((str(value) for value in values if value and (not skip_blank or str(value).strip())), "Scheduled task")


def _contract_text(template, field):
    return next((contract[field] for contract in _contract_copies(template) if field in contract), None)


def refresh_assignment_text(record, *, replaced=None):
    """Reconcile public text with contract copies; report removal of legacy context held only as a fallback."""
    template = record["task"]
    previous = (replaced.get("task") or {}) if replaced is not None else None
    copies = _contract_copies(template)
    text = template.get("text")
    if previous is not None and not _has_text(text):
        fallback = schedule_opening_text(record, template, skip_blank=True)
        if _has_text(previous.get("text")) or fallback != schedule_opening_text(replaced, previous, skip_blank=True):
            template["text"] = text = fallback
        else:
            # The same fallback is a retime, even if the editor spells a blank differently.
            template.pop("text", None)
            if "text" in previous:
                template["text"] = previous["text"]
            old_objective = _contract_text(previous, "objective")
            if _contract_text(template, "objective") != old_objective:
                if old_objective is not None:
                    if not copies:
                        template["task_contract"] = {}
                        copies = [template["task_contract"]]
                    copies[0]["objective"] = old_objective
                else:
                    for contract in copies:
                        contract.pop("objective", None)
    if _has_text(text):
        for contract in copies:
            if "objective" in contract:
                contract["objective"] = text
        if template.get("description") and template["description"] != text and not any(
                "objective" in contract for contract in copies):
            # Admission defaults to description before text. Preserve the label beside the assignment.
            contract = copies[0] if copies else template.get("task_contract")
            if not isinstance(contract, dict):
                template["task_contract"] = contract = {}
            contract["objective"] = text
    context = template.get("context")
    if previous is not None and context is None and ("context" in template or previous.get("context") is not None
                                                     or (_has_text(text) and text != previous.get("text"))):
        # Empty is a real public value: it also masks the metadata fallback at admission.
        template["context"] = context = ""
    if context is not None:
        for contract in copies:
            if "context" in contract:
                contract["context"] = context
    if previous is not None and context == "" and previous.get("context") is None:
        # The earlier assignment may have had context without a public context field.
        old = _contract_text(previous, "context")
        return bool(old if old is not None else (previous.get("metadata") or {}).get("context"))
    return False


def retarget_room_intent(intent, project):
    """Apply a chosen Project to a proved room-relative resource."""
    from ouroboros.schedule_contract import owner_door_intent

    if not isinstance(project, str):
        return intent
    project = project.strip()
    kind = intent.get("kind")
    if kind == "room_default" and intent.get("project_id"):
        target = owner_door_intent(project)
    elif kind == "explicit_none":
        target = {"project_id": project} if project else {}
    else:
        return intent  # fixed resource (or an incomplete room intent)
    return {**{key: value for key, value in intent.items() if key != "project_id"}, **target}


def _replacement_prior_project(record, recovered=None):
    """Compare the saved selection or resource intent; firing reads dynamic lineage separately."""
    from ouroboros.project_admission import task_project_membership
    from ouroboros.schedule_contract import without_place_carrier

    saved = record.get("task") or {}
    project = str(saved.get("project_id") or "").strip()
    if project or record.get("retarget_recovered_resource") is True:
        return project  # an explicit selection after a recorded move, including Main
    metadata = without_place_carrier(record, _template_metadata(saved))
    if recovered is not None:
        metadata = {**metadata, "resource_intent": recovered}
    return task_project_membership(None, {"metadata": metadata}, bindings_snapshot={})[0]


@contextmanager
def replacement_transaction(root, schedule_id, template):
    """Read unresolved addressed follow-up origins off-lock; never apply them to a different row."""
    from supervisor.queue_schedules import ScheduleRefused, load_schedule_store, schedule_table_transaction

    observed = recovered = None
    while True:
        with schedule_table_transaction(root):
            data = load_schedule_store(root)
            tasks = list(data.get("tasks") or [])
            current = next((row for row in tasks if str(row.get("id") or "") == schedule_id), None)
            if observed is not None and current != observed:
                raise ScheduleRefused("schedule_changed", "Schedule changed during the edit; read it again.")
            if needs_origin := (observed is None and current and followup_definition(current)
                    and isinstance(template.get("project_id"), str) and current.get("retarget_recovered_resource") is not True
                    and not _acts_for_place(current) and current.get("kind") not in {"note", "notify"}):
                stored = ((current.get("task") or {}).get("metadata") or {}).get("resource_intent")
                needs_origin = (not (isinstance(stored, dict) and stored.get("kind"))
                                and not _replacement_prior_project(current) and bool(_resource_origin_id(current)))
            if not needs_origin:
                yield data, tasks, current, recovered
                return
        observed = current
        recovered = recover_resource_intent(root, observed, for_edit=True)


def _narrow_replaced_resources(saved, template):
    """Keep saved resource facts; a public edit can only add denials to them."""
    from ouroboros.contracts.task_contract import normalize_allowed_resources

    resources, denied = {}, set()
    for source in (saved, saved.get("metadata") or {}, *reversed(_contract_copies(saved))):
        values = normalize_allowed_resources(source.get("allowed_resources"))
        resources.update(values)
        denied.update(key for key, value in values.items() if value is False)
    for source in (template, template["metadata"]):
        values = normalize_allowed_resources(source.pop("allowed_resources", None))
        denied.update(key for key, value in values.items() if value is False)
    # The registry reads the canonical key before its aliases; no saved grant can shadow a denial.
    if denied.intersection(("allow_network", "internet", "external_network")):
        denied.add("network")
    if "allow_web" in denied:
        denied.add("web")
    resources.update(dict.fromkeys(sorted(denied), False))
    if resources:
        # The registry can prefer the nested contract before admission reconciles the copies.
        for carrier in _contract_copies(template) or [template["metadata"]]:
            carrier["allowed_resources"] = copy.deepcopy(resources)


def preserve_replaced_template_facts(current, incoming, *, recovered=None):
    """Keep host facts on full saves; report discarded copies and a cleared legacy context."""
    from ouroboros.peer_letters import letter_origin
    from ouroboros.schedule_contract import PLACE_CARRIER_FIELDS, task_followup_row

    saved = (current or {}).get("task") or {}
    kept = saved.get("metadata") or {}
    template = incoming["task"]
    metadata = template["metadata"]
    keys = ("owner_corpus", *(PLACE_CARRIER_FIELDS if task_followup_row(current) else ()))
    if current and relation_kind(current) == "related" and letter_origin(current.get("writer_origin")) is not None:
        keys += ("root_cost_ceiling_usd",)  # a letter's producer cap survives a replacement
    if current is not None and "writer_origin" not in current:
        # An older row can record its execution origin without an assignment author.
        keys += ("initiator", "usage_category", "consciousness_autonomy")
    ignored = []
    followup = current is not None and followup_definition(current)
    intent = kept.get("resource_intent")
    retain_contracts = False
    if followup:
        acts_for_place = _acts_for_place(current)
        project = template.get("project_id")  # null is omitted; an empty string is a choice
        project_changed = isinstance(project, str) and project.strip() != _replacement_prior_project(current, recovered)
        resource_keys = ("resource_intent",)
        if current.get("source") == "task_followup":
            resource_keys += ("source",)
        elif "source" in metadata:
            metadata.pop("source")  # a lookup alone does not prove the producer
            ignored.append("task.metadata.source")
        retain_contracts = acts_for_place or any(contract.get("capability_ceiling") is not None
                                                 for contract in _contract_copies(saved))
        if retain_contracts:
            # Admission reads both contract carriers; keep even the absence of either.
            if "task_contract" in template:
                ignored.append("task.task_contract")
            resource_keys += ("task_contract",)
        else:
            from ouroboros.presence_authority import presence_ceiling_from_payload
            from supervisor.queue_schedules import ScheduleRefused

            for contract in _contract_copies(template):
                if (ceiling := contract.get("capability_ceiling")) is not None:
                    try:
                        presence_ceiling_from_payload(ceiling)
                    except (ValueError, TypeError) as exc:
                        raise ScheduleRefused("invalid_template", f"Invalid schedule capability_ceiling: {exc}") from exc
        ignored.extend(f"task.metadata.{key}" for key in resource_keys if key in metadata)
        keys += resource_keys
        for key in ("project_id", "chat_id"):
            if template.get(key) is None:
                template.pop(key, None)
                if key in saved and (key == "project_id" or not project_changed):
                    template[key] = saved[key]
        if project_changed and not acts_for_place and current.get("kind") not in {"note", "notify"}:
            kind = intent.get("kind") if isinstance(intent, dict) else None
            if kind in ("room_default", "explicit_none") or (not kind and _resource_origin_id(current)):
                # Keep the producer intent across moves through Main; apply it to the chosen room at firing.
                incoming["retarget_recovered_resource"] = True
    for target, source, fields in ((template, saved, ("task_contract",) if retain_contracts else ()),
                                   (metadata, kept, keys)):
        for key in fields:
            if key in source:
                target[key] = copy.deepcopy(source[key])
            else:
                target.pop(key, None)
    if retain_contracts:
        _narrow_replaced_resources(saved, template)
    cleared_context = (followup and incoming.get("kind") not in {"note", "notify"}
                       and refresh_assignment_text(incoming, replaced=current))
    return ignored, cleared_context


def task_binding(root, record):
    """The host row is the only authority for scheduled whole-work money.

    ``None`` means the task's own root economics: independent work, and an
    unrecorded (published) relationship, which never borrows its origin's cap.
    """
    from ouroboros.usage_admission import authority_unavailable
    kind = relation_kind(record)
    if kind == "independent" or (kind == "unknown" and legacy_unrecorded(record)):
        return None
    binding = (record.get("followup_relation") or {}).get("billing_group") or {}
    if kind != "related" or not binding.get("billing_group_limit_source"):
        raise authority_unavailable("refused", str(record.get("id")), "related_followup_unbound")  # read cleanly
    return copy.deepcopy(binding)


def restore_followup(root, data, current, *, expected_hold_id, resolved, actor, task_id, reason,
                     writer_kind="consciousness", writer_metadata=None, agent=False):
    """Release precisely a durable, observed generation; never enable other holds."""
    from supervisor import queue_schedules as store, schedule_watch
    from supervisor.schedule_lifecycle import _audit_intent_failure, _declared_fact
    from supervisor.schedule_view import lifecycle_receipt_row

    with control_guard(root, current):
        original = dict(current)
        audit = dict(drive_root=pathlib.Path(root), operation_id=uuid.uuid4().hex, actor=actor,
                     task_id=task_id, action="restore", schedule_id=str(current["id"]), reason=reason)
        try:
            view = refresh_policy(root, data, current)
            if refusal := _audit_intent_failure(current, audit):
                raise refusal
        except store.ScheduleRefused as refusal:
            refreshed = current != original
            detail = refusal.message + (" The separate restriction refresh was saved."
                                        if refreshed and refusal.status == "audit_unavailable" else "")
            return {"ok": False, "changed": refreshed, "status": "audit_unavailable", "schedule_id": current["id"],
                    "detail": f"Exact hold release was not applied. {detail}", **refusal.audit_receipt,
                    "schedule": lifecycle_receipt_row(current, agent=agent), **_declared_fact(current, agent=agent)}
        hold = current.get("followup_hold") or {}
        status, detail = "hold_released", ""
        if not original.get("followup_hold"):
            status = "hold_not_observed"
        elif not expected_hold_id or expected_hold_id != hold.get("hold_id"):
            status = "stale_hold"
        elif relation_kind(current) == "unknown" and not resolved:
            status = "relationship_required"
        elif resolved and resolved[0] != origin_of(current):
            status = "origin_changed"
        elif view["wait"] in {"followup_authority_unavailable", "work_deadline_passed", "owner_restart_in_progress"}:
            status = view["wait"]
        elif resolved and relation_kind(current) != "unknown":
            status, detail = "relationship_immutable", "Only an unknown relationship can be resolved."
        released, before = status == "hold_released", dict(current)  # restore's intent is for the refreshed row
        if released:
            from ouroboros.consciousness_authority import stamp_schedule_writer
            after = copy.deepcopy(current)
            if resolved:
                after["followup_origin"], after["followup_relation"] = resolved
            stamp_schedule_writer(after, writer_kind, writer_metadata,  # a restore of the same work
                                  started_root=relation_kind(after) == "independent", same_work=True, agent=agent)
            after["followup_released"] = {**(after.get("followup_released") or {}), **hold.get("controls", {})}
            after.pop("followup_hold", None)
            after["followup_wait"] = policy_view(root, data, after)["wait"]
            schedule_watch.restricted(after)  # re-read a restored watch before firing
            current.clear()
            current.update(after)
            store._write_scheduled_tasks(data, root)
            detail = "Exact future hold released; enabled, fired task, money, deadline and other task holds preserved."
        recorded = store._audit_schedule_mutation(phase="outcome", result=status, before=before,
                                                  after=current if released else None, **audit)
        if not recorded:
            detail = f"{detail or status} The restore audit outcome was not confirmed."
        return {"ok": released and recorded, "changed": released or current != original,
                "status": "changed_audit_incomplete" if released and not recorded else status,
                "schedule_id": current["id"], "operation_id": audit["operation_id"],
                "schedule": lifecycle_receipt_row(current, agent=agent), **_declared_fact(current, agent=agent),
                "audit": "recorded" if recorded else "incomplete",
                **({"detail": detail} if detail else {})}


@contextmanager
def restart_schedule_transaction(root):
    """Acquire both locks in normal order; wait for an editor without Q."""
    from supervisor import queue_schedules as store

    deadline = time.monotonic() + store._SCHEDULE_LOCK_TIMEOUT_SEC
    while True:
        with ExitStack() as held:
            try:
                held.enter_context(store.schedule_transaction(root, timeout_sec=0.0))
            except store.ScheduleLockTimeout as exc:
                remaining = deadline - time.monotonic()
                if exc.reason != "contention" or remaining <= 0:
                    raise
            else:
                yield  # all restart state is read and committed under Q -> table
                return
        # Wait on only the table, then release it before trying Q again. An
        # intervening editor can win, so the attempts share a single deadline.
        with store.schedule_table_transaction(root, timeout_sec=remaining):
            pass


def record_restart(root, *, new=False):
    """Retain the manual Restart episode before consuming its existing marker.

    The marker closes admission during restart. Crossing this episode fences an
    off-lock preparation once; healthy future schedules acquire no durable hold.
    """
    from supervisor import queue_schedules as store

    with store.schedule_transaction(root):
        data = store.load_schedule_store(root)
        # Each boot retry while the marker exists may tighten the generation.
        control = {"control_id": uuid.uuid4().hex}
        audit = dict(drive_root=pathlib.Path(root), operation_id=control["control_id"], actor="owner:restart",
                     task_id="", action="record_restart", schedule_id="*", reason="manual_restart")
        if not store._audit_schedule_mutation(phase="intent", result="intended", **audit):
            raise store.ScheduleRefused("audit_unavailable", "Restart episode not recorded")
        data["followup_restart"] = control
        store._write_scheduled_tasks(data, root)
        if not store._audit_schedule_mutation(phase="outcome", result="recorded", **audit):
            raise store.ScheduleRefused("changed_audit_incomplete", "Restart episode recorded; outcome audit unavailable")
