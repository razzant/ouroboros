"""Read-side admission projections over the usage store.

Readers that decide whether money may be committed, kept beside each other
because each must see the same axes the reservation itself checks
(``usage_accounting.reserve_attempt``): the review wave's whole-wave fit, the
one question every door asks before it opens new work at a reached global limit
(``global_limit_refusals``) and the whole-work BILLING GROUP (owner Batch4 2A).

The group is the one piece of monetary continuity across an owner's Continue:
a new root admitted by Continue keeps its own genuine task/root/parent ids,
but its attempts are stamped with the ORIGINAL root's ``billing_group_id`` and
checked against that root's ORIGINAL effective cap (the configured cap it
started under, carried, never re-issued). A row belongs to group ``G`` when it
carries ``billing_group_id == G``, or — for rows written before the field
existed — when it has no group and its root is ``G``, so legacy history joins
by the original root without being rewritten. The check is symmetric: the
original root's own later work (its reviews, its post-work) is a member of the
same group and sees every successor's spend. Nothing here is a second ledger:
the group axis is the store's ``group`` summary (``billing_group_key``), kept
in the same transaction as every attempt row. Every axis admits while its
KNOWN spend (the settled bucket: confirmed prices and disclosed estimates) is
below its limit (owner Q4-A, #1487); reservations and unresolved bounds are
disclosed exposure, never counted as spending, and an unknown price is never a
zero. The projection never promises a bound on an eventual bill: concurrent,
in-flight and late charges can exceed the cap. Such a charge is recorded and
bars the next admission; it was not prevented. A started work's cap is raised only
through its WORK CAP (``set_work_cap``), read by every admission in its own store
transaction; the original binding and the rows stay as they were written.
"""

from __future__ import annotations

from ouroboros.store import StoreBusy, bounded_wait
from ouroboros._usage_money import billing_group_key, decimal_of, exact_money, known_room
from ouroboros._usage_rows import (
    ORDINARY_GROUP_CAP_SOURCES, ROOT_CAP_SCOPE, WORK_CAP_SCOPE, group_binds as _group_binds,
    prefer_group_tie as _prefer_group_tie, raised_cap, valid_work_cap, valid_work_cap_basis, work_cap_amount,
    work_cap_block, work_cap_change as _work_cap_change,
)
from ouroboros.usage_ledger import (
    USAGE_LOCK_TIMEOUT_SEC, BillingAuthorityBusy, BillingAuthorityUnavailable, UsageAccountingError,
    UsageLedgerCorrupt, UsageLockUnavailable,
)

import functools
import logging
import math
import pathlib
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple
from ouroboros.task_store import patch_document

log = logging.getLogger(__name__)

GROUP_KEY_PREFIX = "group:"


def scope_group(scope: Any) -> tuple:
    """``(group_id, limit_usd)`` of a usage scope; a root is its own group by default."""
    group = str(getattr(scope, "billing_group_id", "") or getattr(scope, "root_task_id", "") or "")
    limit = getattr(scope, "billing_group_limit_usd", None)
    if (limit is None and not getattr(scope, "billing_group_limit_source", "")
            and group == str(getattr(scope, "root_task_id", "") or "")):
        limit = getattr(scope, "root_limit_usd", None)
    return group, (None if limit is None else max(0.0, float(limit)))


# Older records may carry an ``unavailable:<id>`` stand-in group with a zero cap. Nothing
# produces one any more and it names no bucket: an authority that cannot be established
# raises ``BillingAuthorityUnavailable`` (kind and cause), never a group or a zero.
UNAVAILABLE_GROUP_PREFIX = "unavailable:"
_GROUP_FIELDS = ("billing_group_id", "billing_group_limit_usd", "billing_group_limit_source",
                 "billing_group_limit_revision")


def authority_unavailable(kind: str, root_task_id: str, cause: str) -> BillingAuthorityUnavailable:
    """The typed non-money refusal: ``unreadable`` (an operational fault) or ``refused`` (positive policy)."""
    return BillingAuthorityUnavailable(f"billing group authority unavailable for root {root_task_id} ({kind}: {cause})",
                                       kind=kind, cause=cause, root_task_id=root_task_id)


def _group_fields(binding: Any, root_id: str) -> Dict[str, Any]:
    if (not isinstance(binding, dict) or not isinstance(binding.get("billing_group_id"), str)
            or not binding["billing_group_id"] or "billing_group_limit_usd" not in binding):
        raise authority_unavailable("unreadable", root_id, "malformed_binding")
    if binding["billing_group_id"].startswith(UNAVAILABLE_GROUP_PREFIX):
        raise authority_unavailable("refused", root_id, "stand_in_binding")
    limit = binding["billing_group_limit_usd"]
    try:
        if limit is None or not isinstance(limit, bool) and math.isfinite(float(limit)) and float(limit) >= 0:
            return {key: binding.get(key) for key in _GROUP_FIELDS}
    except (TypeError, ValueError, OverflowError):
        pass
    raise authority_unavailable("unreadable", root_id, "malformed_binding")


def _ledger_group_fields(row: Dict[str, Any], identity: str) -> Dict[str, Any]:
    return _group_fields({
        **row, "billing_group_id": row.get("billing_group_id") or identity,
        "billing_group_limit_usd": row.get("billing_group_limit_usd", row.get("root_limit_usd")),
        "billing_group_limit_source": row.get("billing_group_limit_source") or "ledger_first_row",
    }, identity)


def _published_group(row: dict) -> Optional[dict]:
    """Direct starts and schedule receipts pin a top-level group; pooled host admissions freeze stamped metadata."""
    pinned = row.get("billing_group")
    receipt, metadata = row.get("host_admission"), row.get("metadata")
    if (pinned is None and isinstance(receipt, dict) and receipt.get("status") == "accepted"
            and receipt.get("token") and isinstance(metadata, dict)):
        pinned = metadata.get("billing_group")
    return pinned


def ledger_billing_binding(budget_root: Any, root_task_id: str, *, allow_stale: bool = False) -> Dict[str, Any]:
    """The group binding the root's own earliest recorded row carries, never current settings.

    The store's ``bindings`` row (the import carried a compacted block's
    binding, or an older block's own cap literal: ``legacy_live``). ``{}`` when
    nothing recorded one: the caller then binds the root as its own group under
    the configured cap and discloses it (``legacy_default``).
    """
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store

    root = ua._drive_root(budget_root)
    # The money read probes without waiting inside a caller's sliced acquisition (``_usage_wait``).
    ctx = (usage_store.read(root, allow_stale=True) if allow_stale
           else usage_store.hold(root, timeout_sec=bounded_wait(USAGE_LOCK_TIMEOUT_SEC), write=False))
    with ctx as txn:
        row = txn.binding("root", root_task_id)
    if row is None:
        return {}
    binding = _ledger_group_fields(row, root_task_id)
    return {**binding, "billing_group_limit_usd": ua._number(binding["billing_group_limit_usd"])}


def task_billing_fields(task: Dict[str, Any], root_task_id: str, root_limit: Optional[float],
                        budget_root: Any = None, *, pin_initial: bool = False,
                        persist_initial: bool = True, allow_stale: bool = False) -> Dict[str, Any]:
    """Resolve the root's durable whole-work binding; only initial admission may pin it.

    Root caps remain independent of the original group cap. Missing descendant or
    continuation authority raises ``BillingAuthorityUnavailable``, never an independent
    wallet: ``refused`` when a clean read positively shows missing or forbidden lineage
    (a quarantined identity raises on the strict read instead: ``unreadable``). This is
    also used outside an execution context for late custody settlement. Scheduled
    occurrences derive the initial binding here but persist it atomically with
    their canonical frozen receipt (persist_initial=False).
    """
    from ouroboros.task_results import load_task_result, stamp_task_result_schema
    from ouroboros.utils import utc_now_iso

    refused = lambda cause: authority_unavailable("refused", root_task_id, cause)  # noqa: E731
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    carried = metadata.get("continuation") or {}
    task_id = str(task.get("id") or task.get("task_id") or "")
    try:
        row = load_task_result(pathlib.Path(budget_root), root_task_id, strict=True) if budget_root else None
        # A root without a result row may still have spent (its live rows name its
        # group), so the ledger is consulted: a warm view off every other lock.
        historical = ledger_billing_binding(budget_root, root_task_id, allow_stale=allow_stale) if budget_root and not row else {}
        if not row and root_task_id != task_id and not historical:
            raise refused("root_lineage_missing")
        row = row or {}
        root_meta = row.get("metadata") or {}
        schedule_id = str(row.get("schedule_id") or root_meta.get("schedule_id") or metadata.get("schedule_id") or "")
        canonical = _published_group(row)
        # The scheduler's republish seam may repair an accepted occurrence it has not dispatched.
        # A worker, a late receipt and a money read take the occurrence that already actually ran.
        repairing = pin_initial and not persist_initial and _republishable_occurrence(row)
        if canonical is not None and not repairing:
            return {"root_limit_usd": root_limit, **_group_fields(canonical, root_task_id)}
        if schedule_id:
            if not repairing:
                historical = historical or (ledger_billing_binding(budget_root, root_task_id, allow_stale=allow_stale)
                                            if budget_root and row else {})
                if historical:
                    return {"root_limit_usd": root_limit, **historical}
            from supervisor.followup_policy import task_binding
            from supervisor.queue_schedules import load_schedule_store
            schedule = next((r for r in load_schedule_store(budget_root)["tasks"]
                             if r.get("id") == schedule_id), None)
            if schedule is None:
                # Absent both the frozen receipt and its template, never invent a related wallet.
                recorded = root_meta.get("followup_relation") if "followup_relation" in root_meta else {"kind": ""}
                if (recorded or {}).get("kind") not in {"", "independent", "unknown"}:
                    raise refused("related_followup_unbound")
            else:
                scheduled_binding = task_binding(budget_root, schedule)
                if scheduled_binding is not None:
                    return {"root_limit_usd": root_limit, **_group_fields(scheduled_binding, root_task_id)}
            # Historical templates cannot supply money or a continuation. The
            # independent root uses only its own canonical initial binding.
            own = row.get("billing_group") or {}
            if own and own.get("billing_group_id") != root_task_id:
                raise refused("foreign_initial_binding")
            metadata = {k: v for k, v in metadata.items() if k not in {"billing_group", "continuation"}}
            root_meta = {k: v for k, v in root_meta.items() if k not in {"billing_group", "continuation"}}
            carried = {}
        elif metadata.get("source") == "task_followup" or root_meta.get("source") == "task_followup":
            raise refused("followup_without_schedule")
        carried = root_meta.get("continuation") or carried
        binding = row.get("billing_group") or root_meta.get("billing_group") or metadata.get("billing_group") or carried or historical
        if not binding and row and budget_root:
            binding = ledger_billing_binding(budget_root, root_task_id, allow_stale=allow_stale)
        if pin_initial and task_id == root_task_id and budget_root:
            if not binding:
                # No pinned binding or usable ledger literal. A root that already ran
                # keeps its own group under a disclosed legacy default.
                legacy = bool(row.get("started_at")) or row.get("status") in {"completed", "cancelled", "failed"}
                binding = {"billing_group_id": root_task_id, "billing_group_limit_usd": root_limit,
                           "billing_group_limit_source": "legacy_default" if legacy else "initial_task_admission",
                           "billing_group_limit_revision": utc_now_iso()}
            if persist_initial:
                def pin(current):
                    nonlocal binding
                    if (prior := _published_group(current)) is not None:
                        binding = prior
                        return None
                    return stamp_task_result_schema({"task_id": root_task_id, "status": "requested", **current,
                                                     "billing_group": _group_fields(binding, root_task_id)})

                patch_document(pathlib.Path(budget_root), root_task_id, pin)
        if binding:
            return {"root_limit_usd": root_limit, **_group_fields(binding, root_task_id)}
        return {"root_limit_usd": root_limit, "billing_group_id": root_task_id,
                "billing_group_limit_usd": root_limit}
    except (StoreBusy, BillingAuthorityUnavailable):
        raise
    except Exception as exc:
        if isinstance(exc, UsageLockUnavailable) and exc.reason == "contention":
            # Positive money contention: still unreadable to every reader; a preparation's own wait retries it.
            raise BillingAuthorityBusy(root_task_id, rollback_confirmed=getattr(exc, "rollback_confirmed", False)) from exc
        log.warning("Billing authority unavailable for %s", root_task_id, exc_info=True)
        raise authority_unavailable("unreadable", root_task_id, f"read_failed:{type(exc).__name__}") from exc


def settlement_billing_fields(root: Any, task_id: str, root_task_id: str) -> Dict[str, Any]:
    """Late receipts keep the bucket their admission bound, even without an execution scope.

    Durable lineage, else the tree's delegated START custody. When neither can say,
    ``BillingAuthorityUnavailable`` leaves the receipt in its existing custody for a
    later pass: no row is written under a stand-in, missing or caller's own group.
    """
    if not root_task_id:  # no task identity at all: an unattributed receipt (global axis), no group to guess
        return {}
    failure = None
    try:
        binding = task_billing_fields({"id": task_id}, root_task_id, None, root)
    except BillingAuthorityUnavailable as exc:
        binding, failure = {}, exc
    if binding.get("billing_group_limit_source"):
        return binding
    from ouroboros.delegate_custody_current import tree_billing_group
    from ouroboros.store import StoreError

    try:
        carried = tree_billing_group(pathlib.Path(root), root_task_id)
    except StoreBusy:
        raise
    except StoreError as exc:
        raise authority_unavailable("unreadable", root_task_id, "start_custody_unreadable") from exc
    if carried:
        return carried
    if failure is not None:
        raise failure
    return binding


def _republishable_occurrence(row: dict) -> bool:
    return row.get("status") == "scheduled" and not row.get("started_at") and _schedule_dispatch(row) == "none"


def _schedule_dispatch(row: dict) -> Any:
    receipt = row.get("schedule_admission")
    return receipt.get("dispatch") if isinstance(receipt, dict) else None


def work_cap(view: Any, group_id: str) -> Optional[Dict[str, Any]]:
    """The cap raised for work ``group_id`` (``set_work_cap``), read in the caller's own store transaction; None when
    none was raised. A damaged record is an unreadable authority, never a wider cap."""
    record = view.binding(WORK_CAP_SCOPE, str(group_id)) if group_id else None
    if isinstance(record, dict) and "unverified_export" in record:
        retained = record["unverified_export"]
        if valid_work_cap(retained) and retained.get("billing_group_id") == str(group_id):
            bound = _ledger_group_fields(view.binding("group", str(group_id)) or {}, str(group_id))
            original = work_cap_amount(bound["billing_group_limit_usd"])
            if (bound["billing_group_id"] == str(group_id) and original is not None
                    and decimal_of(original) <= decimal_of(work_cap_amount(retained["original_limit_usd"]))):
                return {**record, "verified_original": bound}
            raise authority_unavailable("unreadable", str(group_id), "work_cap_original_unavailable")
    if record is not None and (not valid_work_cap(record) or record.get("billing_group_id") != str(group_id)):
        raise authority_unavailable("unreadable", str(group_id), "malformed_work_cap")
    return record


def _work_cap_of(view: Any, group: str) -> Optional[Dict[str, Any]]:
    return work_cap(view, group) if group and not group.startswith(UNAVAILABLE_GROUP_PREFIX) else None


def _attempt_root_cap(cap, limit, source, request_limit) -> Optional[float]:
    """Intersect the amended root cap and the attempt's independently supplied maximum."""
    limit = raised_cap(cap, limit, source, group=False)[0]
    if request_limit is None:
        return limit
    request_limit = max(0.0, float(request_limit))
    return request_limit if limit is None else min(limit, request_limit)


def _observed_root_limit(limit, source, revision, view, root, initial):
    """Keep a recorded independent root fence from addressed bindings only; never widen un-upgraded or ambiguous roots."""
    from ouroboros import usage_accounting as ua
    from ouroboros._usage_rows import root_cap_error
    from ouroboros.usage_origin import root_caps_backfill_pending

    if source:
        return limit, source, revision
    recorded = initial
    if recorded.get("root_limit_usd") is None and not recorded.get("root_limit_source"):
        try:
            pending = root_caps_backfill_pending(view.meta("import"))
        except UsageLedgerCorrupt as exc:
            raise authority_unavailable("unreadable", root, "root_cap_meta_invalid") from exc
        if pending:
            if view.bucket("root", root).min_cap() is not None:
                raise authority_unavailable("unreadable", root, "root_cap_backfill_pending")
        elif (materialized := view.binding(ROOT_CAP_SCOPE, root)) is not None:
            if (cause := root_cap_error(materialized)) is not None:
                raise authority_unavailable("unreadable", root, cause)
            recorded = materialized
    if (original := ua._number(recorded.get("root_limit_usd"))) is not None:
        stored_source = recorded.get("root_limit_source")
        if stored_source != "attempt_request" and (
            limit is None or (stored_source and decimal_of(original) <= decimal_of(limit))
        ):
            return original, stored_source, recorded.get("root_limit_revision")
    elif limit is None and recorded.get("root_limit_source") not in (None, "", "attempt_request"):
        return None, recorded.get("root_limit_source"), recorded.get("root_limit_revision")
    return limit, source, revision


def raise_work_refusal(view: Any, scope: Any, *, dispatch: bool = False, stash: bool = True,
                       request_root_limit: Optional[float] = None) -> tuple:
    """The root and whole-work axes of ONE reservation, dispatch or live check, inside the caller's store
    transaction; returns the ``(root, group)`` caps it applied (``raised_cap``). A reservation first refreshes the
    root's telemetry with the pre-append subtree sum, refused or not; a dispatch reads both axes again."""
    from ouroboros import usage_accounting as ua

    group, original_group_cap = scope_group(scope)
    root_id, cap = str(getattr(scope, "root_task_id", "") or ""), _work_cap_of(view, group)
    root_source, group_source = (getattr(scope, key, "") for key in ("root_limit_source", "billing_group_limit_source"))
    # scope_group mirrors a lone recorded root fence into the group axis when the root is its own
    # group; without a work cap that group limit is the same recorded fact, never an independent
    # group remedy, so on a tie it never carries the group message past the root fence it mirrors.
    mirrored_group_cap = group == root_id and cap is None and original_group_cap is not None and not group_source
    root_limit = _attempt_root_cap(cap, getattr(scope, "root_limit_usd", None), root_source, request_root_limit)
    group_limit = raised_cap(cap, original_group_cap, group_source, group=True)[0]
    if root_id and stash and not dispatch:
        ua._stash_root_accounting(root_id, view.summary(root_id), root_limit)
    if group.startswith(UNAVAILABLE_GROUP_PREFIX):  # an older record's stand-in is no bucket, never a zero cap
        raise authority_unavailable("refused", root_id or group, "stand_in_binding")
    root_spent = root_limit is not None and (root_id or dispatch) and view.exceeds_limit(root_limit, root_task_id=root_id)
    group_spent = group and group_limit is not None and view.exceeds_limit(group_limit, billing_group_id=group)
    if group_spent and (not root_spent or (not mirrored_group_cap and decimal_of(group_limit) <= decimal_of(root_limit)
            and _prefer_group_tie(root_limit, root_source, original_group_cap, group_source)
            and (request_root_limit is None or decimal_of(request_root_limit) > decimal_of(root_limit)))):
        raise ua.BudgetExceeded(
            ("whole-work budget changed before dispatch; " if dispatch else "")
            + f"whole-work budget exhausted for group {group}: "
            f"{ua._known_spend_text(view.summary(billing_group_id=group))}, limit=${group_limit:.6f}",
            limit_scope="root", root_task_id=root_id or group)
    if root_spent:
        raise ua.BudgetExceeded("root model budget changed before dispatch" if dispatch else (
            f"root model budget exhausted for {root_id}: {ua._known_spend_text(view.summary(root_id))}, "
            f"limit=${root_limit:.6f}"), limit_scope="root", root_task_id=root_id)
    return root_limit, group_limit


def refuse_spent_work(drive_root: Any, task_id: str) -> None:
    """Ask for a fresh delegated session what a reservation asks for every model call of the tree: ``BudgetExceeded``
    once the root or the whole work reached its limit. A subscription session reserves no money, so nothing asked it.
    Nothing is written. The installation's total budget pays for no subscription and is not read here. A ledger that
    cannot be read is an unreadable authority, never room."""
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store
    from ouroboros._usage_wait import retry_presend

    def ask() -> None:
        _request, scope = ua._merge_scope(ua.AttemptRequest(model="", provider="", task_id=task_id, drive_root=drive_root))
        with usage_store.read(ua._drive_root(scope.drive_root)) as view:
            raise_work_refusal(view, scope, stash=False)

    try:
        retry_presend(ask, check=False)
    except (ua.BudgetExceeded, BillingAuthorityUnavailable):
        raise
    except UsageAccountingError as exc:
        raise authority_unavailable("unreadable", task_id, f"read_failed:{type(exc).__name__}") from exc


@dataclass(frozen=True)
class CreditCostPolicy:
    """Two independently authored stops, neither a grant nor a spend observation."""

    verified: bool
    producer_limits_usd: tuple[float, ...] = ()
    explicit_limit_usd: Optional[float] = None


def _credit_payer_address(scope: Any) -> tuple:
    from ouroboros.usage_accounting import _drive_root

    return _drive_root(scope.drive_root), scope.root_task_id, scope.task_id


def _capture_credit_cost_policy(ctx: Any, scope: Any) -> Optional[CreditCostPolicy]:
    """Use the existing resolved pacing policy only on its exact payer and member."""
    from ouroboros import usage_accounting as ua
    from ouroboros.task_pacing import (
        COST_BASIS_POLICY_UNVERIFIED, COST_CEILING_ACTIVE, COST_CEILING_DISABLED,
        COST_STOP_EXPLICIT, COST_STOP_PRODUCER, COST_STOP_UNKNOWN, CostCeiling,
        cost_stop_policy, resolve_budget_profile,
    )

    metadata = getattr(ctx, "task_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    member = str(getattr(ctx, "task_id", "") or "")
    root_id = str(metadata.get("root_task_id") or getattr(ctx, "root_task_id", "") or member)
    payer = metadata.get("budget_drive_root") or getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    if not payer or (ua._drive_root(payer), root_id, member) != _credit_payer_address(scope):
        return None
    ceiling = getattr(ctx, "_cost_ceiling", None)
    if not isinstance(ceiling, CostCeiling):
        # A positive percentage has no dispatch authority until the task's start resolves it.
        return CreditCostPolicy(False) if resolve_budget_profile(ctx)["cost_hard_stop_pct"] else None
    if (ceiling.state not in (COST_CEILING_ACTIVE, COST_CEILING_DISABLED)
            or str(ceiling.basis or "").startswith(COST_BASIS_POLICY_UNVERIFIED)):
        return CreditCostPolicy(False)

    policy = cost_stop_policy(ctx)
    authority = policy["authority"]
    if authority == COST_STOP_UNKNOWN or policy.get("producer_ceiling_unverified"):
        return CreditCostPolicy(False)
    # Graceful Resume refreshes the loop's stop, not the separate producer's authority. The
    # member's scope keeps its start-time number; only the pacing policy knows its provenance.
    active = (ceiling.ceiling_usd,) if ceiling.state == COST_CEILING_ACTIVE else ()
    explicit = active if authority == COST_STOP_EXPLICIT else ()
    producer = () if authority == COST_STOP_EXPLICIT else active
    if authority == COST_STOP_PRODUCER:
        producer += (policy["root_ceiling_usd"],)
    elif authority == COST_STOP_EXPLICIT and (limit := policy.get("separate_producer_ceiling_usd")) is not None:
        producer = (limit,)
    return CreditCostPolicy(True, producer, explicit[0] if explicit else None) if all(
        type(limit) in (int, float) and math.isfinite(limit) and limit > 0 for limit in (*producer, *explicit)
    ) else CreditCostPolicy(False)


def review_credit_cost_authority(ctx: Any, task_id: str) -> Optional[tuple[tuple, CreditCostPolicy]]:
    """An isolated wait carries the exact member's resolved stops, not the author's ToolContext."""
    from ouroboros.usage_accounting import current_usage_scope
    from ouroboros.store import StoreError

    scope = current_usage_scope()
    if scope is None or scope.non_task_operation or task_id != scope.task_id:
        return None
    try:
        address = _credit_payer_address(scope)
    except UsageAccountingError:
        return None  # the send's budget-root read cannot authorize credits either
    try:
        policy = _capture_credit_cost_policy(ctx, scope)
    except (UsageAccountingError, StoreError, OSError, ValueError, TypeError):
        policy = CreditCostPolicy(False)
    return (address, policy) if policy is not None else None


def optional_paid_dispatch_allowed(ctx: Any = None) -> bool:
    """A fresh known-spend check for a paid option on an otherwise subscription send, by the loop's own
    planning decision.

    No tariff or reservation is fabricated. A closed/unreadable axis withholds
    the option; the existing gates still govern the subscription send itself.
    """
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store
    from ouroboros.loop_budget import _ceiling_reached
    from ouroboros.model_wait import current_model_wait
    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    from ouroboros.settings_setup_contract import resolve_total_budget_usd
    from ouroboros.store import StoreError
    from ouroboros.task_pacing import COST_STOP_EXPLICIT, COST_STOP_PRODUCER
    scope = ua.current_usage_scope()
    if scope is None or not scope.task_id or not scope.root_task_id or scope.non_task_operation:
        return False
    try:
        reviewer_policy = getattr(current_model_wait(), "credit_cost_policy", None)
        policy = (reviewer_policy[1] if reviewer_policy and reviewer_policy[0] == _credit_payer_address(scope)
                  else _capture_credit_cost_policy(ctx, scope))
        request, scope = ua._merge_scope(ua.AttemptRequest(model="", provider="claudexor"))
        root = ua._drive_root(scope.drive_root)
        ua._check_dispatch_fences(scope, root)
        if usage_store.integrity_degraded(root):
            return False
        background = bool(scope.consciousness_cause or scope.category in {"consciousness", "consciousness_task"})
        if policy is None:
            facts = _optional_paid_payer_policy(root, scope)
            if facts is None:
                return False
            origin, policy = facts
            background = background or origin
        if not policy.verified:
            return False
        installed_limit = resolve_total_budget_usd()
        from ouroboros.consciousness_allowance import capture_dispatch_allowance, has_dispatch_allowance

        captured = None
        with usage_store.hold(root, timeout_sec=USAGE_DISPLAY_LOCK_TIMEOUT_SEC,
                              write=False, migrate=False, inspect_only=True) as view:
            if view.exceeds_limit(ua._global_limit(request)) or (
                    installed_limit is not None and view.exceeds_limit(installed_limit)):
                return False
            raise_work_refusal(view, scope, dispatch=True, stash=False)
            # In-task stops pace on the whole work even after a Continue changes the root ID.
            group, _ = scope_group(scope)
            known = view.summary(billing_group_id=group)["settled_usd"]
            if _ceiling_reached(known, policy.explicit_limit_usd, COST_STOP_EXPLICIT) or any(
                    _ceiling_reached(known, limit, COST_STOP_PRODUCER) for limit in policy.producer_limits_usd):
                return False
            if background or view.binding("consciousness", scope.root_task_id):
                captured = capture_dispatch_allowance(view, scope.root_task_id)
        return captured is None or has_dispatch_allowance(captured)
    except (UsageAccountingError, StoreError, OSError, ValueError, TypeError):
        return False


def _optional_paid_payer_policy(root: pathlib.Path, scope: Any) -> Optional[tuple[bool, CreditCostPolicy]]:
    """Without a live resolution, check the addressed member and root, never the decider's policy."""
    from ouroboros import usage_accounting as ua
    from ouroboros.consciousness_allowance import resumed_allowance
    from ouroboros.contracts.task_contract import normalize_budget_profile
    from ouroboros.task_pacing import recorded_producer_ceiling
    from ouroboros.task_results import load_task_result
    from ouroboros.usage_origin import payer_root, task_usage_scope

    payer = scope.root_task_id
    row = load_task_result(root, payer, strict=True)
    if row is None or ua._drive_root(payer_root(row, root)) != root:
        return None
    member = row if scope.task_id == payer else load_task_result(root, scope.task_id, strict=True)
    if (member is None or ua._drive_root(payer_root(member, root)) != root
            or scope.task_id != payer and str(member.get("root_task_id") or "") != payer):
        return None
    for task in (row, member):
        contract = task.get("task_contract") or {}
        if not isinstance(contract, dict) or normalize_budget_profile(contract.get("budget_profile"))["cost_hard_stop_pct"]:
            return None  # never reconstruct a positive start-fixed percentage from today's wallet
    origin = task_usage_scope({**row, "id": payer}, drive_root=root, root_task_id=payer, parent_task_id="", billing={})
    background = bool(origin.consciousness_cause or origin.category in {"consciousness", "consciousness_task"})
    if isinstance((row.get("metadata") or {}).get("producer_allowance_lifted"), dict):
        return background, CreditCostPolicy(True)
    renewal, limit = resumed_allowance(row), recorded_producer_ceiling(row)
    if limit is None and (renewal or origin.root_cost_ceiling_usd is not None):
        return None  # a recorded but invalid allowance is not a disabled stop
    carried = scope.root_cost_ceiling_usd if not renewal else None
    limits = tuple(cap for cap in (carried, limit) if cap is not None)
    return background, CreditCostPolicy(all(type(cap) in (int, float) and math.isfinite(cap) and cap > 0
                                           for cap in limits), limits)


def row_accounting_stash(view: Any, row: Dict[str, Any]) -> Callable[[], None]:
    """Read ``row``'s work cap in the writer's open transaction; the returned call refreshes the process-local root and
    group snapshots from the buckets the write cached, with no statement, so it may follow a zero-wait COMMIT."""
    from ouroboros import usage_accounting as ua

    group, root_id = billing_group_key(row), str(row.get("root_task_id") or "")
    cap = view.binding(WORK_CAP_SCOPE, group) if group and not group.startswith(UNAVAILABLE_GROUP_PREFIX) else None
    cap = cap if valid_work_cap(cap) else None  # damaged: the recorded inputs, never a raise after a write
    def stash() -> None:
        if group:
            ua._stash_root_accounting(f"{GROUP_KEY_PREFIX}{group}", view.summary(billing_group_id=group), raised_cap(
                cap, ua._number(row.get("billing_group_limit_usd", row.get("root_limit_usd"))),
                row.get("billing_group_limit_source"), group=True)[0])
        if root_id:
            ua._stash_root_accounting(root_id, view.summary(root_id), _attempt_root_cap(cap, ua._number(
                row.get("root_limit_usd")), row.get("root_limit_source"), row.get("request_root_limit_usd")))
    return stash


def accounting_key(scope: Any) -> str:
    """The tree-accounting cache key a money reader of this scope uses."""
    group, limit = scope_group(scope)
    root = str(getattr(scope, "root_task_id", "") or "")
    return f"{GROUP_KEY_PREFIX}{group}" if group and group != root and limit is not None else root


def original_group_limit(drive_root: Any, group_id: str) -> Dict[str, Any]:
    """The cap group ``group_id`` started under, from its earliest recorded binding.

    ``{"limit_usd": float|None, "source": str}``; ``source`` is
    ``ledger_first_row``, ``legacy_live`` (an older block's own cap literal) or
    ``no_attempt_recorded`` (nothing recorded one: the caller then decides, and
    discloses, what applies — the configured cap, ``legacy_default``).
    """
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store
    from ouroboros._usage_rows import LEGACY_LIVE_SOURCE

    root = ua._drive_root(drive_root)
    with usage_store.read(root) as txn:
        row = txn.binding("group", group_id)
    if row is None:
        return {"limit_usd": None, "source": "no_attempt_recorded"}
    carried = row.get("billing_group_limit_usd", row.get("root_limit_usd"))
    source = LEGACY_LIVE_SOURCE if row.get("billing_group_limit_source") == LEGACY_LIVE_SOURCE else "ledger_first_row"
    return {"limit_usd": None if carried is None else ua._number(carried), "source": source}


def _reconcile_pending(txn: Any, root_task_id: str, group: str, raised: Any = None) -> Optional[str]:
    from ouroboros import usage_store

    try:
        pending = usage_store.work_caps_reconcile_pending(txn.meta("import"))
    except UsageLedgerCorrupt as exc:
        raise authority_unavailable("unreadable", root_task_id, "work_cap_export_invalid") from exc
    return pending if pending and raised is None and (not group or txn.binding(WORK_CAP_SCOPE, group) is None) else None


def _work_cap_target(txn, recorded: dict, root_task_id: str) -> dict:
    """The same finite, ordinary group is eligible before the check and under the write transaction."""
    pinned = _published_group(recorded)
    pinned = _group_fields(pinned, root_task_id) if pinned is not None else None
    ledger = txn.binding("root", root_task_id)
    indexed = _ledger_group_fields(ledger, root_task_id) if ledger is not None else None
    # An undispatched occurrence can still be republished under another relation.
    scheduled = (recorded.get("schedule_id") or "schedule_admission" in recorded
                 or (recorded.get("metadata") or {}).get("schedule_id"))
    if (_republishable_occurrence(recorded) or (scheduled and indexed is None
            and not recorded.get("started_at") and _schedule_dispatch(recorded) != "possible")):
        return {"error": "work_cap_unbound", "billing_group_id": root_task_id}
    if pinned and indexed and pinned["billing_group_id"] != indexed["billing_group_id"]:
        raise authority_unavailable("unreadable", root_task_id, "billing_group_mismatch")
    target = indexed or pinned
    if not target:
        return {"error": "work_cap_unbound", "billing_group_id": root_task_id}
    group = target["billing_group_id"]
    ledger_group = txn.binding("group", group)
    if ledger_group is not None:
        bound = _ledger_group_fields(ledger_group, group)
        if bound["billing_group_id"] != group:
            raise authority_unavailable("unreadable", root_task_id, "billing_group_mismatch")
    elif pinned and pinned.get("billing_group_limit_source") and pinned.get("billing_group_limit_revision"):
        bound = pinned  # exact admission before the first usage row
    else:
        return {"error": "work_cap_unbound", "billing_group_id": group}
    original = bound["billing_group_limit_usd"]
    if original is None:
        return {"error": "work_cap_unlimited", "billing_group_id": group}
    if (original := work_cap_amount(original)) is None:
        return {"error": "work_cap_unbound", "billing_group_id": group}
    if bound["billing_group_limit_source"] not in ORDINARY_GROUP_CAP_SOURCES:
        return {"error": "independent_cap_binds", "billing_group_id": group}
    if pending := _reconcile_pending(txn, root_task_id, group):
        return {"error": "work_cap_reconcile_pending", "billing_group_id": group, "reason": pending}
    return {**bound, "billing_group_limit_usd": original}


def work_cap_target(drive_root: Any, recorded: dict, root_task_id: str) -> dict:
    """Bind a checked cost-cap call without pinning an admission or consulting a schedule template."""
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store

    with usage_store.hold(ua._drive_root(drive_root), timeout_sec=bounded_wait(USAGE_LOCK_TIMEOUT_SEC), write=False) as txn:
        return _work_cap_target(txn, recorded, root_task_id)


def set_work_cap(drive_root: Any, task: Dict[str, Any], root_task_id: str, *, limit_usd: Any,
                 by: Dict[str, Any], basis: Dict[str, Any], expected_group: Optional[str] = None) -> Dict[str, Any]:
    """Raise the whole cap of ONE started work: its billing group's work cap, in one store transaction.

    The owner's cited amount supersedes older decisions. Ouroboros's own attributed Cyber Pro judgment can raise
    an ordinary work cap, not an explicit owner maximum. Choosing a number entrusted to Ouroboros is its judgment,
    not a number fixed by the owner. Nothing resets spending or resumes work."""
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store
    from ouroboros.store import StoreError
    from ouroboros.task_results import load_task_result
    from ouroboros.utils import utc_now_iso

    limit = work_cap_amount(limit_usd)
    if limit is None:
        return {"ok": False, "error": "invalid_limit"}
    if not valid_work_cap_basis(basis, limit):
        return {"ok": False, "error": "cost_cap_basis_unverified"}
    store_root = ua._drive_root(drive_root)
    try:
        # Read the task store off the money lock. This field is pinned by admission, never a live schedule lookup.
        recorded = load_task_result(store_root, root_task_id, strict=True) or {}
        with usage_store.hold(store_root, timeout_sec=bounded_wait(USAGE_LOCK_TIMEOUT_SEC)) as txn:
            bound = _work_cap_target(txn, recorded, root_task_id)
            if bound.get("error"):
                return {"ok": False, **bound}
            group = bound["billing_group_id"]
            if expected_group is not None and group != expected_group:
                return {"ok": False, "error": "cost_cap_target_changed"}
            current = work_cap(txn, group)
            if current and (fallback := current.get("verified_original")):
                return {"ok": False, "error": "work_cap_export_unverified", "billing_group_id": group,
                        "basis": fallback["billing_group_limit_source"], "limit_usd": fallback["billing_group_limit_usd"],
                        "revision": fallback["billing_group_limit_revision"]}
            original = bound["billing_group_limit_usd"]
            original_source = bound["billing_group_limit_source"]
            if current and work_cap_amount(current["original_limit_usd"]) != original:
                raise authority_unavailable("unreadable", root_task_id, "work_cap_original_limit_mismatch")
            before = work_cap_amount(current["limit_usd"]) if current else original
            error, changed, owner = _work_cap_change(current, before, limit, basis)
            if error:
                return {"ok": False, "error": error, "billing_group_id": group, "limit_usd": before}
            if changed:
                current = {"billing_group_id": group, "task_id": root_task_id, "limit_usd": limit,
                           "original_limit_usd": original, "previous_limit_usd": before,
                           "revision": utc_now_iso(), "by": dict(by),
                           "basis": {"kind": "own_judgement"} if basis.get("choose_limit") else dict(basis),
                           **({"owner_decision": owner} if owner else {})}
                txn.set_work_cap(group, current)
            spending = txn.bucket("group", group).render_summary()
            known = ua._number(spending["settled_usd"])
    except BillingAuthorityUnavailable as exc:
        return {"ok": False, "error": "billing_authority_unavailable", "billing_authority": exc.kind,
                "cause": getattr(exc, "cause", "")}
    except (StoreError, UsageAccountingError, OSError, ValueError) as exc:
        return {"ok": False, "error": "cost_cap_unwritten", "detail": type(exc).__name__}
    return {"ok": True, "task_id": root_task_id, "billing_group_id": group, "limit_usd": limit,
            "previous_limit_usd": before, "basis": current["basis"]["kind"] if current else original_source or "original_binding",
            "revision": current["revision"] if current else bound.get("billing_group_limit_revision"), "known_usd": known,
            "unknown_unmetered": spending["unknown_unmetered"],
            "remaining_known_usd": None if known is None else max(0.0, float(known_room(limit, known))),
            **(({"confirmed": True} if changed else {"unchanged": True}) if before == limit else {}),
            "note": "The work's whole cap, not money added: its spend stays as recorded, and a paused work stays "
                    "paused until its Resume."}


def group_money_spent(drive_root: Any, binding: Dict[str, Any]) -> bool:
    """Continue's decision: compare the amended group ceiling and known spend from ONE read."""
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store

    binding = _group_fields(binding, str(binding.get("billing_group_id") or ""))
    group = binding["billing_group_id"]
    with usage_store.read(ua._drive_root(drive_root)) as view:
        limit, _ = raised_cap(work_cap(view, group), binding.get("billing_group_limit_usd"),
                              binding.get("billing_group_limit_source"), group=True)
        return limit is not None and view.exceeds_limit(limit, billing_group_id=group)


def _per_slot(value: Any, count: int) -> list:
    """Broadcast one scalar, or align one per-slot sequence, over ``count`` slots."""
    if isinstance(value, (list, tuple)):
        values = list(value)
        return values[:count] + [values[-1] if values else 0] * max(0, count - len(values))
    return [value] * count


def projected_pricing_request(model, preference, resolve_target_for_model, *, review=False, use_local=None,
                              server_web=False, **sizes):
    """Price the adapter's projected carrier on its resolved connection, before a physical request exists.

    ``use_local`` is the seat's own locality: True prices the local lane's own request (``llm_local``), False the
    remote route; None (no seat fact) leaves a review route the resolver reads as local unpriced. The projected
    carrier bounds the adapter's routing without a transcript; a review projection reads only cached tariffs, and prices
    a tier a known transport cannot carry as the ordinary request that transport sends, as the update door does
    (#5202); a transport with unknown tier carriers, or a word the send refuses, leaves the seat unpriced.
    ``server_web``: a loop round whose task allows the network, which an OpenRouter sender gives its configured
    server web search (``llm_openai_compatible._openrouter_main_web_search_tool``), an add-on no tariff bounds."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import (
        _resolver_route, apply_processing_preference, attempt_pricing_fields, openrouter_chat_routing,
        processing_transport_modes, submitted_processing_mode,
    )
    from ouroboros.model_slots import CALL_TIERS
    from ouroboros.provider_models import provider_for_model, review_model_uses_local
    from ouroboros.usage_accounting import AttemptRequest

    if use_local:
        return AttemptRequest(model="local-model", provider="local", processing_preference=preference,
                              allow_live_fetch=not review, **sizes)
    unbound_local = review and use_local is None and review_model_uses_local(model)
    provider = provider_for_model(model) if unbound_local else _resolver_route(model).kind
    request = AttemptRequest(model=model, provider=provider, processing_preference=preference,
                             allow_live_fetch=not review, **sizes)
    try:
        target = resolve_target_for_model(model) if callable(resolve_target_for_model) and not unbound_local else None
    except ConnectionUnavailable:
        target = None
    if not target or target.get("provider") != provider or not target.get("base_url") or not target.get("usage_model"):
        return replace(request, force_unknown_reservation=True)
    tier = preference.strip().lower()
    target = {**target, "processing_preference": tier}
    payload = {"model": target.get("resolved_model")}
    if provider == "openrouter":
        from ouroboros.llm_openai_compatible import _OpenAICompatibleLaneMixin

        routing = openrouter_chat_routing(target, messages=None)
        if routing:
            payload["extra_body"] = {"provider": routing}
        if server_web and (tool := _OpenAICompatibleLaneMixin._openrouter_main_web_search_tool()):
            payload["tools"] = [tool]
    apply_processing_preference(target, payload)
    submitted = submitted_processing_mode(target, payload)
    if review and tier and not submitted and (tier not in CALL_TIERS or processing_transport_modes(target) is None):
        return replace(request, model=target["usage_model"], force_unknown_reservation=True)  # never as another tier
    return replace(request, model=target["usage_model"], submitted_processing_mode=submitted,
                   **attempt_pricing_fields(target, payload))


def review_seat_envelope(slot_id: str, model: str, *, use_local: Optional[bool],
                         processing_preference: Optional[str]) -> Dict[str, Any]:
    """The locality and tier ONE api review seat's send carries, for its wave admission.

    The same reads its send makes: an unbound locality follows ``review_model_uses_local``
    (``review_multi_model._query_model``) and the tier resolves its ``reviewer:<slot>`` role as every send does
    (``model_wait.model_waitable``), an explicit empty value kept. A tier the send would refuse stays as written:
    the projection then prices it unknown, never as another tier."""
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.provider_models import review_model_uses_local

    try:
        tier = resolve_processing_preference(f"reviewer:{slot_id}", override=processing_preference)
    except ValueError:
        tier = str(processing_preference or "")
    return {"use_local": review_model_uses_local(model) if use_local is None else bool(use_local),
            "processing_preference": tier}


def review_slot_wave_fields(slots: Sequence) -> dict:
    """Aligned API send choices and the separate subscription count from one review panel."""
    from ouroboros.review_execution import ReviewRouteKind

    api = [slot for slot in slots if slot.route != ReviewRouteKind.AGENT_SESSION]
    sends = [review_seat_envelope(slot.slot_id, slot.model, use_local=slot.use_local,
                                  processing_preference=slot.processing_preference) for slot in api]
    return {"models": [slot.model for slot in api], "slot_ids": [slot.slot_id for slot in api],
            "use_local": [send["use_local"] for send in sends],
            "processing_preferences": [send["processing_preference"] for send in sends],
            "session_slots": len(slots) - len(api)}


def _review_wave_money(drive_root, scope, *, root_limit, root_source, global_limit, needs_paid, cash_seats):
    """One bounded money observation of every wave fence; pricing and lineage lookup run before it."""
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store
    from ouroboros.settings_setup_contract import resolve_total_budget_usd

    def observed(cash, limit, source, prefix=""):
        known = cash["settled_usd"]
        return ({f"{prefix}limit_usd": limit, f"{prefix}known_usd": known,
                 **{f"{prefix}{key}": cash[key]
                    for key in ("accounted_usd", "reserved_usd", "unresolved_upper_bound_usd")},
                 **({"binding_source": source} if not prefix else {})},
                None if limit is None else known_room(limit, known))

    root = scope.root_task_id
    group, group_limit = scope_group(scope)
    group_source = scope.billing_group_limit_source
    if global_limit is None:
        global_limit = resolve_total_budget_usd()
    global_limit = None if global_limit is None else max(0.0, float(global_limit))
    with usage_store.read(ua._drive_root(drive_root)) as view:
        initial = view.binding("root", root) or {}
        # An addressed wave outside its original worker can still have an indexed group binding.
        if not scope.billing_group_id and initial and (
            initial.get("billing_group_id") not in {None, "", root}
            or initial.get("billing_group_limit_source") or root_limit is None
        ):
            carried = _ledger_group_fields(initial, root)
            group, group_limit, group_source, _ = (carried[key] for key in _GROUP_FIELDS)
        cap = work_cap(view, group)
        pending = _reconcile_pending(view, root, group, cap)
        root_limit, root_source, _ = _observed_root_limit(root_limit, root_source, None, view, root, initial)
        prefer_group = _prefer_group_tie(root_limit, root_source, group_limit, group_source)
        original_group_limit = (cap or {}).get("original_limit_usd", group_limit)
        original = work_cap_amount(original_group_limit)
        ordinary_group = original is not None and str(group_source or "") in ORDINARY_GROUP_CAP_SOURCES
        group_can_move = group_limit is not None and ordinary_group and decimal_of(group_limit) >= decimal_of(original)
        root_can_move = group_can_move and _prefer_group_tie(root_limit, root_source, original, group_source)
        root_limit, root_lifted = raised_cap(cap, root_limit, root_source, group=False)
        group_limit, group_lifted = raised_cap(cap, group_limit, group_source, group=True)
        fallback = (cap or {}).get("verified_original")
        if fallback and group_limit is not None and decimal_of(group_limit) == decimal_of(fallback["billing_group_limit_usd"]):
            group_source = fallback["billing_group_limit_source"]
        caps = {"root": (root_limit, WORK_CAP_SCOPE if root_lifted else root_source),
                "group": (group_limit, WORK_CAP_SCOPE if group_lifted else group_source)}
        choices = {"root": observed(view.summary(root), *caps["root"])}
        if group_limit is not None:
            choices["group"] = observed(view.summary(billing_group_id=group), *caps["group"])
        rooms = {axis: choice[1] for axis, choice in choices.items()}
        work_axis = "group" if _group_binds(rooms["root"], rooms.get("group"), prefer_tie=prefer_group) else "root"
        pending_group = bool(pending and ordinary_group)
        block = work_cap_block(caps, rooms, work_axis, original_group_limit,
                               unverified=bool(fallback), reconcile_pending=pending_group)
        if block:
            work_axis = block[1]
        detail, work_room = choices[work_axis]
        work_source = detail.get("binding_source")
        work_reached = (root_limit is not None and view.exceeds_limit(root_limit, root_task_id=root)
                        or group_limit is not None and view.exceeds_limit(group_limit, billing_group_id=group))
        global_detail, global_room = observed(view.summary(), global_limit, None, "global_")

        # Whether THIS wave can draw the global wallet — evaluated once and only when the wallet is reached. A $0 or
        # unknown seat's own settled model cash decides as it does at its reservation (``_paid_at_limit``).
        paid_wave: Optional[bool] = None

        def wave_needs_paid_admission() -> bool:
            nonlocal paid_wave
            if paid_wave is None:
                paid_wave = bool(needs_paid or any(ua._paid_at_limit(view, provider, bound, model)
                                                    for provider, model, bound in cash_seats))
            return paid_wave

        global_reached = global_limit is not None and view.exceeds_limit(global_limit)
        global_binds = bool(global_reached and wave_needs_paid_admission())
        fits = not work_reached and not global_binds
        binding_axes = []
        if not fits:
            if global_binds and work_reached:
                binding_axes = ["global", work_axis] if global_room < work_room else [work_axis, "global"]
            else:
                binding_axes = ["global"] if global_binds else [work_axis]
            binding_axis = binding_axes[0]
            room = global_room if binding_axis == "global" else work_room
        elif (global_room is not None and (work_room is None or global_room < work_room)
              and (not global_reached or work_room is None)):
            binding_axis, room = "global", global_room
        else:
            binding_axis, room = (work_axis if work_room is not None else None), work_room
        if binding_axis == "global":
            detail = {**detail, "binding_source": "settings_budget_resolver"}
        work_moves = group_can_move if work_axis == "group" else root_can_move
        work_state = (None if block and block[0] == "independent_cap_exhausted"
                      else "unverified_export" if fallback
                      else "reconcile_pending" if pending_group and work_moves else None)
        work_in_scope = work_axis in binding_axes or (fits and binding_axis in {"root", "group"})
    return {**detail, **global_detail, "global_remaining_usd": None if global_room is None else max(0., float(global_room)),
            "remaining_usd": None if room is None else max(0., float(room)),
            "binding_axis": binding_axis, "binding_axes": binding_axes, "billing_group_id": group, "fits": fits,
            "binding_can_use_work_cap": bool(work_in_scope and work_moves and not (fallback or pending_group or block)),
            **({"work_binding_axis": work_axis, "work_binding_source": work_source} if work_room is not None else {}),
            **({"amendment_state": work_state} if work_state else {})}


def review_wave_admission(
    drive_root: pathlib.Path | str | None = None,
    *,
    root_task_id: str,
    models: Sequence[str],
    prompt_chars: int | Sequence[int],
    max_completion_tokens: int | Sequence[int] = 65536,
    remaining_usd_override: float | None = None,
    task_id: str = "",
    root_limit_usd: float | None = None,
    root_limit_source: str = "",
    global_limit_usd: float | None = None,
    categories: str | Sequence[str] = "",
    slot_ids: str | Sequence[str] = "",
    processing_preferences: str | Sequence[str] = "",
    allow_live_fetch: bool = False,
    resolve_target_for_model: Optional[Callable[[str], Optional[dict]]] = None,
    use_local: Optional[bool] | Sequence[Optional[bool]] = None,
    session_slots: int = 0,
    fetch_tariffs: bool = False,
) -> Dict[str, Any]:
    """Read-only wave admission on the reservation's own known-spend rule.

    The wave is admitted while KNOWN spend is below every applicable limit
    (global, root, whole-work group), exactly what each seat's reservation will
    check (#1487). The summed seat bounds are information, never an earlier
    refusal: a wave that crosses the limit mid-dispatch is refused per seat by
    the reservation and dispatch fences, with truthful custody of what was sent.
    Standalone callers may supply remaining_usd_override (known room). An
    explicit root_limit_usd is the caller's current fence, otherwise the
    ledger's historical minimum governs. Global None resolves settings; a
    non-positive configured limit is unbounded. Open holds are disclosed beside
    the known spend; unknown prices stay unknown.

    Input sizes, outputs, categories, slots, processing and locality (``use_local``:
    None leaves the legacy model-only read) can be scalar or aligned per-slot
    values. Price each seat under its own sending scope, so the
    caller's warm cache split cannot stand in for a reviewer's cold prefix.
    Returned per-slot bounds and both remainders disclose the binding axis.
    ``session_slots`` counts additional session seats separately from the API price vectors. A session-only wave
    has no API estimate but still checks the root and original-group limits; an empty wave checks nothing.
    Review API seats use the default LLMClient's resolver. A caller using a different client
    supplies its bound resolver. A passive caller reads only cached tariffs; the older
    ``allow_live_fetch`` argument remains accepted for existing callers. ``fetch_tariffs``: a binding wave (the commit
    gate's, a plan ask's), on its own thread, prices fresh rows only (a catalog past its TTL is unknown, never its old
    price; a passive caller keeps the cached estimate) and, refused by the reached global limit on an unknown seat
    price, reads each such seat's tariff once, as that seat's reservation would, and decides again (#5062); a funded
    wave reads none.
    """
    from ouroboros import usage_accounting as ua

    result: Dict[str, Any] = {
        "fits": True,
        "estimated_wave_usd": None,
        "remaining_usd": None,
        "limit_usd": None,
        "slots": len(list(models or [])),
        **({"session_slots": session_slots} if session_slots else {}),
        "unpriced_slots": 0,
        "known_usd": None,
        "accounted_usd": None,
        "reserved_usd": None,
        "unresolved_upper_bound_usd": None,
        "slot_bounds": [],
        **{key: None for key in ("global_limit_usd", "global_known_usd", "global_accounted_usd", "global_remaining_usd",
                                 "global_reserved_usd", "global_unresolved_upper_bound_usd", "binding_axis",
                                 "binding_source", "billing_group_id")},
    }
    root_task_id = str(root_task_id or "").strip()
    if not root_task_id or not (models or session_slots):
        return result
    try:
        from ouroboros.llm_routing import resolve_target

        if remaining_usd_override is None:
            _, bound_scope = ua._merge_scope(ua.AttemptRequest(
                model="", provider="", drive_root=drive_root,
                task_id=task_id, root_task_id=root_task_id,
            ))
        chars = _per_slot(prompt_chars, len(models))
        outputs = _per_slot(max_completion_tokens, len(models))
        seat_categories = _per_slot(categories, len(models))
        seat_slot_ids = _per_slot(slot_ids, len(models))
        seat_processing = _per_slot(processing_preferences, len(models))
        seat_local = _per_slot(use_local, len(models))
        base_scope = ua.current_usage_scope() or ua.UsageScope()

        # Disclosed values only (the decision reads the unrounded bound): six decimals as before, except that a
        # positive estimate under 1e-6 stays exact, so the formatter can show it as `<$0.000001` instead of 0.
        def disclosed_usd(amount: float) -> float:
            return amount if 0.0 < amount < 1e-6 else round(amount, 6)

        def seat(index: int, model: Any, fetch: bool = False) -> tuple:
            """``(request, bound)`` of one seat, priced under its own sending scope; ``fetch`` reads its tariff here."""
            seat_scope = base_scope
            if str(seat_categories[index] or ""):
                seat_scope = replace(
                    base_scope, category=str(seat_categories[index]),
                    review_slot_id=str(seat_slot_ids[index] or ""),
                )
            with ua.usage_scope(seat_scope):
                request = projected_pricing_request(
                    str(model or ""), str(seat_processing[index] or ""), resolve_target_for_model or resolve_target,
                    review=True, use_local=seat_local[index], require_fresh_pricing=fetch_tariffs,
                    prompt_tokens_estimate=max(0, int(chars[index] or 0)) // 4,
                    max_completion_tokens=max(0, int(outputs[index] or 0)), task_id=str(task_id or ""),
                )
                if not fetch_tariffs and request.cloudru_catalog is not None:
                    return request, ua._reservation_cost(request, allow_stale_cloudru=True)
                if not fetch:
                    return request, ua._reservation_cost(request)
                request = replace(request, allow_live_fetch=True)
                return request, ua._reservation_cost(request, allow_ordinary_lookup=True)

        def money() -> Dict[str, Any]:
            return _review_wave_money(
                drive_root, bound_scope, root_limit=root_limit_usd, root_source=root_limit_source,
                global_limit=global_limit_usd,
                needs_paid=any(ua.paid_admission(request.provider, bound) for request, bound in seats),
                cash_seats=[(request.provider, request.model, bound) for request, bound in seats
                            if bound is None or float(bound) <= 0])

        seats = [seat(index, model) for index, model in enumerate(models)]
        if remaining_usd_override is not None:
            remaining = float(remaining_usd_override)
            result.update(remaining_usd=remaining, fits=remaining > 1e-9)
        else:
            result.update(money())
            bounds = [bound for _request, bound in seats]
            if (fetch_tariffs and result["binding_axes"] == ["global"] and None in bounds
                    and not any(bound is not None and float(bound) > 0 for bound in bounds)):
                # Refused at the reached limit on an unknown seat price only: each such seat's tariff, read once on
                # this thread as its reservation's second look would, then decided again.
                seats = [seat(index, model, fetch=True) if bound is None else (request, bound)
                         for index, (model, (request, bound)) in enumerate(zip(models, seats))]
                result.update(money())
            if result["binding_axis"] is None:
                return result
        # Unknown contributes no invented price and remains explicitly counted.
        bounds = [bound for _request, bound in seats]
        result.update(slot_bounds=[None if bound is None else disclosed_usd(float(bound)) for bound in bounds],
                      unpriced_slots=bounds.count(None))
        if bounds.count(None) < len(models):
            result["estimated_wave_usd"] = disclosed_usd(sum(float(bound) for bound in bounds if bound is not None))
        return result
    except BillingAuthorityUnavailable as exc:
        from ouroboros._usage_rows import ROOT_CAP_AUTHORITY_CAUSES
        # Not money: no seat could reserve. The kind says whether rereading can help.
        axis = "root" if exc.cause in ROOT_CAP_AUTHORITY_CAUSES else "group"
        return {**result, "fits": False, "binding_axis": axis, "reason": "billing_authority_unavailable",
                "billing_authority": exc.kind, **({"cause": exc.cause} if exc.cause else {})}
    except Exception as exc:
        # Advisory: every seat's own reservation still decides. A failed read is
        # disclosed as unknown, never shown as room and never a new refusal.
        log.debug("review_wave_admission failed open", exc_info=True)
        return {**result, "fits": None, "admission_unknown": type(exc).__name__}


def task_accounting_key(result_root: Any, task: Dict[str, Any], root_task_id: str) -> str:
    """The strict money reader's key for a queued task: its group, or its own root.

    An unestablished authority yields no key: ``refresh_root_accounting`` then reads
    nothing it could call room.
    """
    try:
        fields = task_billing_fields(task, root_task_id, None, result_root)
    except BillingAuthorityUnavailable:
        return ""  # no key: the grant refuses ``root_accounting_unavailable``
    group = str(fields["billing_group_id"])
    return f"{GROUP_KEY_PREFIX}{group}" if group and group != root_task_id else root_task_id


def current_usage_projection(
    drive_root: pathlib.Path | str | None = None,
    *,
    root_task_id: str = "",
    global_limit_usd: Optional[float] = None,
    include_roots: bool = False, allow_stale: bool = False, billing_group_id: str = "",
) -> Dict[str, Any]:
    """The global projection, or one root's or one whole-work group's, from the
    store's summary rows. ``include_roots`` adds the per-root map (every root
    summary: an explicit request, never the default). ``allow_stale``: DISPLAY
    readers only (the short wait, then unavailable), never money."""
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store
    from ouroboros._usage_rows import projection_view

    root = ua._drive_root(drive_root)
    if billing_group_id or root_task_id:
        with usage_store.read(root, allow_stale=allow_stale) as txn:
            projection = projection_view(txn, root_task_id=root_task_id, billing_group_id=billing_group_id,
                                         degraded=usage_store.integrity_degraded(root))
        return projection
    if global_limit_usd is None:
        from ouroboros.settings_setup_contract import resolve_total_budget_usd
        global_limit_usd = resolve_total_budget_usd()  # None: no limit; an unreadable run cap is 0.0
    limit = None if global_limit_usd is None else max(0.0, float(global_limit_usd))
    with usage_store.read(root, allow_stale=allow_stale) as txn:
        return projection_view(txn, limit=limit, include_roots=include_roots,
                               degraded=usage_store.integrity_degraded(root))


def global_limit_reached(drive_root: pathlib.Path | str | None = None) -> bool:
    """Whether KNOWN spend on this root's ledger has reached the live GLOBAL limit (none set: never). It is the
    reservation's own predicate (``exceeds_limit`` under ``resolve_total_budget_usd``) in any process, never a
    supervisor global: a quick display read may only admit, then the deciding read (``_deciding_read``) decides.
    An unreadable ledger raises: unknown is neither room nor a spent budget, and the caller says so."""
    from ouroboros import usage_accounting as ua

    root = ua._drive_root(drive_root)
    return _limit_may_be_reached(root) is not False and _deciding_read(root, lambda _txn, reached: reached)


def _ledger_read(read: Callable[..., Any]) -> Callable[..., Any]:
    """One of the one question's money reads in the store's error vocabulary. The store's file identity
    (``store.file_identity``, an ``os.stat``) raises a native ``OSError`` for anything but a missing file, as on a data
    directory this process can no longer enter; met while the read opens or reads the store, it is an unreadable
    ledger: the ``UsageAccountingError`` that ``usage_store._typed`` makes of a failure that is neither contention nor
    damage. So each door keeps its own typed outcome for it, no wait retries it as a lock (``_usage_wait``) and it is
    never a spent budget."""

    @functools.wraps(read)
    def typed(*args: Any, **kwargs: Any) -> Any:
        try:
            return read(*args, **kwargs)
        except OSError as exc:
            raise UsageAccountingError(f"usage store unavailable: {exc}") from exc
    return typed


@_ledger_read
def _limit_may_be_reached(root: pathlib.Path) -> Optional[bool]:
    """The quick display read of the live GLOBAL limit. It may only admit: False is known spend below the limit, or no
    limit; True a reached limit, left to the deciding read; None no answer within the display wait, which is no reached
    limit: the caller decides the money with the exact read (``_deciding_read``) before it reads any tariff."""
    from ouroboros import usage_store
    from ouroboros.settings_setup_contract import resolve_total_budget_usd

    configured = resolve_total_budget_usd()
    if configured is None:
        return False
    try:
        with usage_store.read(root, allow_stale=True) as txn:
            return txn.exceeds_limit(max(0.0, configured))
    except UsageLockUnavailable:
        return None


@_ledger_read
def _deciding_read(root: pathlib.Path, decide: Callable[[Any, bool], Any], wait: Optional[float] = None) -> Any:
    """One exact snapshot decides with the live limit, as the reservation does: ``decide(txn, reached)``. The limit is
    read before the snapshot is pinned and again inside it; a change (an owner's save between the two) pins again
    within this read's one deadline (``wait`` seconds when its caller narrows it, else the store's), so a limit is
    never paired with spend from another moment. A limit that keeps moving past that deadline is
    ``UsageLockUnavailable``, each door's typed retry (#5062, D2)."""
    from ouroboros import usage_store
    from ouroboros.settings_setup_contract import resolve_total_budget_usd

    deadline = time.monotonic() + (USAGE_LOCK_TIMEOUT_SEC if wait is None else wait)
    while time.monotonic() < deadline:
        before = resolve_total_budget_usd()
        with usage_store.hold(root, write=False, remaining_sec=lambda: max(0.0, deadline - time.monotonic())) as txn:
            configured = resolve_total_budget_usd()
            if configured == before:
                return decide(txn, configured is not None and txn.exceeds_limit(max(0.0, configured)))
    raise UsageLockUnavailable("the total budget changed while the deciding read was pinned", reason="contention")


@_ledger_read
def _display_read(root: pathlib.Path, decide: Callable[[Any, bool], Any]) -> Any:
    """A display's one read of the same facts (the short display wait, then ``UsageLockUnavailable``)."""
    from ouroboros import usage_store
    from ouroboros.settings_setup_contract import resolve_total_budget_usd

    configured = resolve_total_budget_usd()
    with usage_store.read(root, allow_stale=True) as txn:
        return decide(txn, configured is not None and txn.exceeds_limit(max(0.0, configured)))


# ---- the one paid-at-limit question every door asks (owner 2A, 04.11; #5062) ------------------------------------

READS = ("fetch", "warm", "cache")  # what a caller may do for a tariff its process does not hold fresh
_READING = object()  # a ``warm`` read of the tariff is in flight
TARIFF_READING = "tariff_reading"  # a loop door's typed answer while that read is in flight: asked again next tick
# The (work, error) pairs whose unresolved route this process logged with a traceback (``global_limit_refusals``):
# one entry per distinct failing work and error text it met, never evicted, gone at exit.
_UNRESOLVED_LOGGED: set = set()


def task_route(task: Mapping[str, Any]) -> Tuple[str, bool, str, bool]:
    """The route a task's next call opens on, as its worker resolves it: ``(model, use_local, processing preference,
    server web search)``. A delegated child's frozen row selects it (``subagent_runtime.configured_actor_route``),
    never Main; a late report's author names its own (``route_choice.bind_task_route``); the tier is the work's
    own for that destination; server web search is what its contract allows a loop round (an OpenRouter send then
    carries the add-on). A continuation saved on another route is answered by its first reservation."""
    from types import SimpleNamespace
    from ouroboros import route_choice
    from ouroboros.extension_late_result import return_processing_preference
    from ouroboros.loop_budget import _server_web_allowed_by_task
    from ouroboros.model_slots import route_binding, task_model_binding, task_processing_preference
    from ouroboros.provider_models import provider_for_model

    metadata = dict(task.get("metadata") or {}) if isinstance(task.get("metadata"), Mapping) else {}
    actor = task.get("configured_subagent")
    if str(task.get("delegation_role") or "").lower() == "subagent" and isinstance(actor, dict):
        from ouroboros.subagent_runtime import configured_actor_route, validate_subagent_snapshot
        from ouroboros.supervisor_route import validate_cognitive_route

        model, local = configured_actor_route(validate_subagent_snapshot(actor),
                                              validate_cognitive_route(task.get("parent_cognitive_route")))
        metadata = {**metadata, "model": model, "use_local_model": local}
    ctx = SimpleNamespace(task_metadata=metadata, primary_route=None)
    route_choice.bind_task_route(ctx, metadata, presence=bool(task.get("_presence_turn")),
                                 admission_author=task.get("admission_author"))
    model, local, _choice = route_choice.open_route(ctx, None)
    local = provider_for_model(model, use_local=local) == "local"
    work = {**task, "task_metadata": metadata}
    role = task_model_binding(work)[0]
    late = return_processing_preference(SimpleNamespace(tools=SimpleNamespace(_ctx=ctx)))
    tier = late if late is not None else task_processing_preference(
        work, model_role=role, route=lambda: route_binding(model, local, role))
    contract = task.get("task_contract") or metadata.get("task_contract") or {}
    return model, local, tier, _server_web_allowed_by_task(SimpleNamespace(task_contract=contract))


def _route_evidence(route: Tuple[str, bool, str, bool], read: str) -> tuple:
    """``(request, bound)`` of the route's projected first call on its resolved connection: the bound is the
    reservation's for every size at once (``pricing.zero_tariff`` over its own rows and the request's own non-text
    fact), 0.0 for a zero tariff, ``inf`` for a known paid one, None unknown, ``_READING`` while a ``warm`` read is in
    flight (a read that completes between its two looks at the cache leaves rows that answer). The projection carries
    no message content: a task row holds its opening input's images as a field or file references that become pixels
    or captions only when its context is built and projected for the route, so a door prices the call's text tariff
    and a call that then carries non-text input meets its reservation's media gate. A route that does not bind its
    connection raises: it pays, never passing as an unbilled subscription."""
    from ouroboros import pricing
    from ouroboros._usage_cache_splits import reservation_cache_write
    from ouroboros.llm_routing import resolve_target

    model, local, tier, server_web = route
    target = None if local else resolve_target(model)
    request = projected_pricing_request(model, tier, lambda _route: target, use_local=local, server_web=server_web)
    if not local and request.model != target.get("usage_model"):
        raise ValueError(f"the route {model!r} does not bind its connection")
    from ouroboros.manual_pricing import pinned_zero

    if request.force_unknown_reservation or request.provider_reported_cost_only:  # ``_reservation_cost``'s unknowns
        zero = None if request.force_unknown_reservation else pinned_zero(request.cost_evidence)
        return request, None if zero is None else 0.0 if zero else math.inf
    if request.provider == "cloudru" and request.cloudru_catalog is None:
        return request, None
    shape = {"provider": request.provider,
             "processing_mode": "ordinary" if request.estimate_ordinary_pool else request.submitted_processing_mode}
    if request.cloudru_catalog is not None:
        shape["cloudru"] = request.cloudru_catalog
    price = functools.partial(pricing.zero_tariff, request.model, routing_pinned=request.provider_routing_pinned,
                              cache_ttl=reservation_cache_write(request), has_nontext_input=request.has_nontext_input,
                              **shape)
    zero = price(allow_live_fetch=read == "fetch")
    if zero is None and read == "warm":
        if pricing.tariff_read_pending(request.model, warm=True, **shape):
            return request, _READING
        zero = price()  # no read pending: one that completed after the first look left its rows settled (no fetch)
    zero = pinned_zero(request.cost_evidence) if zero is None else zero  # no catalog row: the tariff it pins
    return request, None if zero is None else 0.0 if zero else math.inf


def global_limit_refusals(works: Mapping[Any, Any], *, root: Any = None, read: str = "cache",
                          wait: Optional[float] = None) -> Dict[Any, Optional[bool]]:
    """Owner 2A at a door, for each work (a task row, or a ``task_route`` tuple) by its key: True when the reached
    GLOBAL limit refuses its next call (the call needs paid admission, ``usage_accounting._paid_at_limit``), False
    when it runs (room left, or the call is free by the reservation's own evidence), None when its tariff is still
    being read (``read="warm"``: a supervisor-loop door skips that work this tick).

    One deciding view, the money first: a quick display read, or the exact read when the quick one cannot answer within
    its wait (room either way: no tariff is read at all); only a reached limit goes on to the tariffs, outside the
    ledger, then one exact read (``_deciding_read``) decides the limit and each route's settled model cash together.
    ``read`` is what the caller may do for a tariff this process does not hold fresh: ``fetch`` reads it on this
    thread (joining a read in flight), ``warm`` starts one background read, ``cache`` (a display) reads nothing and
    decides on one display read. ``wait`` narrows the exact read's deadline: the queue's pass reads another payer's
    ledger within the display wait, so one that cannot answer raises in time instead of holding the supervisor loop.
    An unreadable ledger raises; each door keeps its own typed outcome for it. A route that does not resolve pays, its
    traceback logged once per work and error in this process (``_UNRESOLVED_LOGGED``) and its repeats at debug: a
    loop door asks again every pass while the limit stays reached."""
    from ouroboros import usage_accounting as ua

    if read not in READS:
        raise ValueError(f"unknown tariff read: {read!r}")
    root = ua._drive_root(root)
    deciding = _deciding_read if wait is None else functools.partial(_deciding_read, wait=wait)
    if read != "cache":
        reached = _limit_may_be_reached(root)
        if reached is None:  # the quick read could not answer: the exact read decides the money before any tariff
            reached = deciding(root, lambda _txn, exact: exact)
        if not reached:
            return dict.fromkeys(works, False)
    from ouroboros.route_rules import door_paths, door_refuses

    evidence: Dict[Any, Any] = {}
    routes: Dict[tuple, tuple] = {}  # each distinct route is priced once
    for key, work in works.items():
        try:
            route = work if isinstance(work, tuple) else task_route(work)
            evidence[key] = routes[route] = routes.get(route) or _route_evidence(route, read)
        except Exception as exc:
            seen = (work if isinstance(work, tuple) else str(work.get("id") or key), f"{type(exc).__name__}: {exc}")
            if seen in _UNRESOLVED_LOGGED:
                log.debug("The route of %s is still unresolved (%s); at the reached limit it pays", key, seen[1])
            else:
                _UNRESOLVED_LOGGED.add(seen)
                log.warning("The route of %s is unresolved; at the reached limit it pays", key, exc_info=True)
            evidence[key] = None
        if paths := door_paths(work, read):  # undecided routing rules: the router's model, then each option
            evidence[key] = [[evidence[key]], *([_priced(routes, route, read) for route in path] for path in paths)]

    def decide(txn: Any, reached: bool) -> Dict[Any, Optional[bool]]:
        def paid(found: Any) -> Optional[bool]:
            return True if found is None else None if found[1] is _READING else ua._paid_at_limit(
                txn, found[0].provider, found[1], found[0].model)

        return {key: reached and (door_refuses(evidence[key], paid) if isinstance(evidence[key], list)
                                  else paid(evidence[key])) for key in works}

    return (_display_read if read == "cache" else deciding)(root, decide)


def _priced(routes: Dict[tuple, tuple], route: tuple, read: str) -> Any:
    """A door path's route evidence, priced once per pass; one that does not resolve pays."""
    try:
        routes[route] = routes.get(route) or _route_evidence(route, read)
        return routes[route]
    except Exception:
        log.debug("A routing-rules door path does not resolve; it pays", exc_info=True)
        return None


def global_limit_refuses(work: Any, *, root: Any = None, read: str = "cache") -> Optional[bool]:
    """``global_limit_refusals`` for one work: a task row (its route resolved here) or a ``task_route`` tuple."""
    return global_limit_refusals({"": work}, root=root, read=read)[""]


def needs_paid_admission(work: Any, *, root: Any = None) -> bool:
    """The one question for one work (a task row, on its payer root, or a ``task_route`` tuple) on a thread that may
    read its tariff: the worker's start gate (``start_gate_refuses``, inside its before-start retry owner), the loop's
    next round, the assisted update. An unreadable ledger raises typed (``UsageAccountingError``), never a spent budget:
    each caller keeps its own outcome for it (the start gate waits out contention or ends on the error, the loop leaves
    it to the reservation every send meets, the update door says its budget authority is unavailable). The supervisor
    loop's own doors never call it: they answer off the queue lock and read no network."""
    if root is None and isinstance(work, Mapping):
        from ouroboros.usage_origin import payer_root

        root = payer_root(work)  # its payer as every door reads it: the row's, else its metadata's
    return global_limit_refuses(work, root=root, read="fetch") is not False


def start_gate_refuses(task: Mapping[str, Any], root: Any, settings: Any) -> bool:
    """The worker's start gate, which ``agent._prepare_task_start`` asks for a direct turn's fresh input only: whether
    the spent total budget refuses the turn's opening call on its payer ``root``. It is the one question alone, its
    route resolved under ``settings`` (the snapshot the turn starts with): its own first step is the funded read
    (room: no tariff is read), and only at a reached limit its tariff is read on this thread. It runs in one wait of
    the unstarted preparation (``retry_presend``): the store's typed contention waits and the turn starts once, so only
    a route that needs paid admission reads as a spent budget."""
    from ouroboros._usage_wait import retry_presend
    from ouroboros.config import task_settings_scope

    def refuses() -> bool:
        with task_settings_scope(settings):
            return needs_paid_admission(task, root=root)

    return retry_presend(refuses, check=False, before_task_start=True)


def start_gate_owns(task: Mapping[str, Any]) -> bool:
    """Whether the queue leaves a row's money at a reached limit to its worker's start gate (``start_gate_refuses``),
    neither pausing it nor holding it back: the owner's own fresh direct input (``owner_wait.fresh_input``: a message
    saved for after Restart, a turn the owner paused before its body and then resumed), which that gate ends with the
    spent-budget notice when its route pays (owner answer 1A). A place turn and every continuation keep the queue's."""
    from ouroboros.owner_wait import fresh_input

    return bool(task.get("_is_direct_chat")) and not task.get("_presence_turn") and fresh_input(task)


def _task_money_snapshot_in_txn(txn: Any, fields: Dict[str, Any], root_id: str) -> Dict[str, Any]:
    """Project both independent ceilings from ``fields`` inside an open ``usage_store.read``; an axis its work's cap
    raised (``raised_cap``) names that cap as its source and revision."""
    group = str(fields.get("billing_group_id") or root_id)
    own, shared, initial = txn.summary(root_id), txn.summary(billing_group_id=group), txn.binding("root", root_id) or {}
    cap, root_source, root_revision = (fields.get(key) for key in ("root_limit_usd", "root_limit_source", "root_limit_revision"))
    cap, root_source, root_revision = _observed_root_limit(cap, root_source, root_revision, txn, root_id, initial)
    raised = work_cap(txn, group)
    pending = _reconcile_pending(txn, root_id, group, raised)
    sources = {"root": (root_source, root_revision),
               "group": (fields.get("billing_group_limit_source"), fields.get("billing_group_limit_revision"))}
    applied = {"root": raised_cap(raised, cap, root_source, group=False),
               "group": raised_cap(raised, fields.get("billing_group_limit_usd"), sources["group"][0], group=True)}
    limits = {axis: value for axis, (value, _) in applied.items()}
    sources.update({axis: (WORK_CAP_SCOPE, raised["revision"]) for axis, (_, lifted) in applied.items() if lifted})
    fallback = (raised or {}).get("verified_original")
    if fallback and limits["group"] is not None and decimal_of(limits["group"]) == decimal_of(fallback["billing_group_limit_usd"]):
        sources["group"] = fallback["billing_group_limit_source"], fallback["billing_group_limit_revision"]
    original_group_limit = (raised or {}).get("original_limit_usd", fields.get("billing_group_limit_usd"))
    pending_group = bool(pending and work_cap_amount(original_group_limit) is not None
                         and str(sources["group"][0] or "") in ORDINARY_GROUP_CAP_SOURCES)
    group_state = "unverified_export" if fallback else ("reconcile_pending" if pending_group else "")
    axes = {name: {"settled_usd": spent["settled_usd"], "accounted_usd": spent["accounted_usd"],
                   "limit_usd": limits[name], "source": sources[name][0], "revision": sources[name][1],
                   **({"basis_kind": raised["basis"]["kind"], "original_limit_usd": raised["original_limit_usd"]}
                      if applied[name][1] else {}),
                   **({"amendment_state": group_state} if group_state and name == "group" else {})}
            for name, spent in (("root", own), ("group", shared))}
    rooms = {key: known_room(axis["limit_usd"], axis["settled_usd"])
             for key, axis in axes.items() if axis["limit_usd"] is not None}
    prefer_group = _prefer_group_tie(cap, root_source, fields.get("billing_group_limit_usd"),
                                     fields.get("billing_group_limit_source"))
    binding = ("group" if _group_binds(rooms.get("root"), rooms.get("group"), prefer_tie=prefer_group)
               else "root" if "root" in rooms else None)
    room = rooms.get(binding)
    block = work_cap_block({name: (axis["limit_usd"], axis["source"]) for name, axis in axes.items()},
                           rooms, binding, original_group_limit, unverified=bool(fallback), reconcile_pending=pending_group)
    # A root ceiling is expressed on the outgoing group spend basis, without display rounding.
    with exact_money():
        effective = float(decimal_of(shared["settled_usd"]) + room) if room is not None else None
    return {"settled_usd": shared["settled_usd"], "accounted_usd": shared["accounted_usd"],
            "root_limit_usd": effective,
            "remaining_known_usd": None if room is None else float(room), "root_axis": axes["root"], "group_axis": axes["group"],
            "accounting_basis": "billing_group", "binding_axis": binding,
            **({"work_cap_block": {"error": block[0], "axis": block[1]}} if block else {}),
            "integrity_degraded": False, "age_sec": 0.0}


def task_money_snapshot(root, task, root_id, *, root_limit=None, strict_authority: bool = False):
    """One ledger observation of both independent ceilings, on group spend basis.

    Rooms are limit minus KNOWN (settled) spend, the reservation's own rule;
    ``accounted_usd`` is the group's exposure including open holds, disclosed.
    root_limit_usd is the effective allowance on the known basis; actual authored
    caps and attribution are exposed in root_axis/group_axis. Never cached
    under a shared group key, and never an amendment to a saved cost ceiling.
    """
    from ouroboros import usage_accounting as ua
    from ouroboros import usage_store

    try:
        fields = task_billing_fields(task, root_id, root_limit, root)
    except BillingAuthorityUnavailable:
        if strict_authority:
            raise
        return None
    store_root = ua._drive_root(root)
    with usage_store.read(store_root) as txn:
        snapshot = _task_money_snapshot_in_txn(txn, fields, root_id)
    snapshot["integrity_degraded"] = usage_store.integrity_degraded(store_root)
    return snapshot
