"""Durable cancel-intent projection — the ONE ingress for task cancellation.

The Poltergeist incident class (2026-08-11): cancel intent used to travel as a
``cancel_requested`` value of the canonical task ``status``, which made one field
carry both INTENT and OUTCOME. A lost control event left four children latched
forever, the post-kill re-check read the latch back as a terminal result, and a
nonterminal ``task_done`` wedged the parent. This module separates the two:

- ``state/cancel_intents.json`` (per canonical data root) is a COMPACT, locked
  projection of ACTIVE intents only — ``requested`` → ``claimed`` → settled rows
  LEAVE the projection — so consulting it on queue restore, worker assignment,
  and effective-status reads is one small locked read, never a scan of a growing
  ledger.
- Every state change also appends a typed ``cancel_intent`` row to
  ``logs/supervisor.jsonl`` as a forensic trail (reusing the existing supervisor
  ledger; the trail is never read back for state).

Ownership: every cancel ingress (agent ``cancel_task`` tool, HTTP single, HTTP
cascade, boot migration of legacy latch files) writes an intent through
``request_cancel``. ``cancel_task_custody`` claims before teardown and settles
cancellations with their terminal outcome. Custody and boot restore may instead
withdraw an obsolete helper-closure intent without cancelling. The tick watchdog
re-feeds unclaimed/stale intents; canonical ``status`` never carries intent.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import pathlib
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros.utils import append_jsonl, update_json_locked, utc_now_iso

log = logging.getLogger(__name__)


class CancelIntentProjectionCorrupt(RuntimeError):
    """The intent projection file exists but is malformed/non-object JSON.

    Raised (GR3-9) instead of silently collapsing the projection to ``{}`` and
    overwriting it — which would lose EVERY active intent in one write. The
    append-only forensic trail in ``logs/supervisor.jsonl`` keeps the evidence;
    the caller fails closed (the cancel ingress reports the intent write as
    failed rather than pretending the intent is durable).
    """


class CancelIntentLineageIndeterminate(RuntimeError):
    """A historical id points through an invalid timeout-retry chain."""


_SCHEMA_VERSION = 1
# A claim older than this is presumed abandoned (custody crashed mid-teardown)
# and the watchdog may re-feed the intent into custody.
CLAIM_STALE_SEC = 180.0

INTENT_REQUESTED = "requested"
INTENT_CLAIMED = "claimed"

# Cancel SCOPE: a cascade intent must be re-fed as a cascade, not as a single
# cancel — a watchdog replay of the root alone would leave descendants live.
SCOPE_SINGLE = "single"
SCOPE_CASCADE = "cascade"

# Terminalization POLICY (S3, Q1 2026-08-15) — an INDEPENDENT axis from scope
# (§13.1): absence/empty means today's immediate hard cancellation, byte-
# identical for every existing caller; the explicit graceful value buys the
# owner-stop finalization episode (one bounded tool-less model turn inside the
# shared finalization grace) before custody kills. MONOTONIC: an immediate
# request over a graceful intent HARDENS it in place (same durable stop
# request, single kill-owner); graceful can never soften an accepted immediate.
STOP_POLICY_IMMEDIATE = "immediate"
STOP_POLICY_FINALIZE = "finalize_then_cancel"

# Integrity bound only: the queue currently permits far fewer physical retry
# hops, but a corrupted on-disk chain must never make one cancel ingress scan
# without limit.
_RETRY_LINEAGE_MAX_HOPS = 32


def stop_policy(intent: Any) -> str:
    """The intent's terminalization policy; absent/unknown reads IMMEDIATE."""
    value = str((intent or {}).get("stop_policy") or "") if isinstance(intent, dict) else ""
    return STOP_POLICY_FINALIZE if value == STOP_POLICY_FINALIZE else STOP_POLICY_IMMEDIATE

# Settle outcomes (forensic vocabulary; the projection row is removed on settle).
SETTLED_CANCELLED = "cancelled"
SETTLED_ALREADY_SETTLED = "already_settled"
SETTLED_NOT_FOUND = "not_found"


def _intents_path(drive_root: Any) -> pathlib.Path:
    root = pathlib.Path(drive_root) / "state"
    root.mkdir(parents=True, exist_ok=True)
    return root / "cancel_intents.json"


@contextmanager
def cancellation_projection_lock(drive_root: Any, *, wait: bool = True) -> Iterator[None]:
    """Hold the same short lock used by cancel-intent mutators.

    Cross-store decisions such as a paid acceptance claim use this only while
    committing their own atomic row.  If cancellation linearizes first they see
    it; if this lock wins first, the claim linearizes before cancellation.
    ``wait=False`` tries once (an automatic caller under Q); the refusal's
    ``reason`` keeps the acquisition outcome, so contention stays distinct.
    """
    from ouroboros.platform_layer import (
        acquire_exclusive_file_lock,
        release_exclusive_file_lock,
    )

    path = _intents_path(drive_root)
    lock_path = path.with_name(path.name + ".lock")
    outcome: Dict[str, Any] = {}
    lock_fd = acquire_exclusive_file_lock(lock_path, owner_aware_stale=True, outcome=outcome,
                                          **({} if wait else {"timeout_sec": 0.0}))
    if lock_fd is None:
        error = TimeoutError("cancel-intent projection lock unavailable")
        error.reason = outcome.get("reason", "unknown")
        raise error
    try:
        yield
    finally:
        release_exclusive_file_lock(lock_path, lock_fd)


def _forensic(drive_root: Any, row: Dict[str, Any]) -> None:
    """Append one typed forensic row; the trail is evidence, never state."""
    try:
        append_jsonl(
            pathlib.Path(drive_root) / "logs" / "supervisor.jsonl",
            {"ts": utc_now_iso(), "type": "cancel_intent", "cancel_record_id": uuid.uuid4().hex, **row},
        )
    except Exception:
        log.debug("cancel-intent forensic append failed", exc_info=True)


def _episode(intent: Dict[str, Any]) -> Dict[str, Any]:
    """The press a Stop's row belongs to: its request, and the control a press minted (one request, several presses)."""
    stop = intent.get("followup_stop")
    control = str(stop.get("control_id") or "") if isinstance(stop, dict) else ""
    return {"request_id": intent.get("request_id"), **({"control_id": control} if control else {})}


def _record_press(drive_root: Any, event: str, task_id: str, intent: Dict[str, Any], **fields: Any) -> None:
    """Bind evidence to the observed intent snapshot, without rereading a possibly newer press."""
    _forensic(drive_root, {"event": event, "task_id": task_id, **_episode(intent), **fields})


def _valid_task_id(task_id: Any) -> str:
    from ouroboros.task_results import validate_task_id

    return validate_task_id(task_id)


def _refuse_corrupt(
    drive_root: Any, task_id: str, op: str, exc: Exception,
) -> CancelIntentProjectionCorrupt:
    """Disclose a corrupt projection and build the typed refusal for ``op``.

    Every mutation of the projection AUTHORS a durable record, so all of them
    fail closed on a file they could not read — the mint refuses to record an
    intent, and the four lifecycle mutators refuse to claim, release, settle or
    re-scope one. Reading the file for BEHAVIOUR is the separate, deliberately
    fail-soft path (``active_intents``): the split is what keeps one unreadable
    file from wedging the supervisor tick while still never letting corruption
    masquerade as "no cancel was requested".
    """
    _forensic(drive_root, {
        "event": "projection_corrupt_refused", "task_id": task_id,
        "op": op, "error": str(exc)[:200],
    })
    log.error(
        "cancel-intent projection is corrupt; refusing %s for %s", op, task_id,
    )
    return CancelIntentProjectionCorrupt(str(exc))


def _load_intents(data: Dict[str, Any], *, strict: bool = False) -> Dict[str, Any]:
    """The active-intent rows; ``strict`` refuses a malformed nested value.

    GR5-6 (v7 delta D08 re-derived on the hardened custody bytes): every
    MUTATOR passes ``strict=True`` — a present-but-non-dict ``intents`` under
    a valid top-level dict used to be coerced to ``{}``, so the next mint
    rewrote the file and silently dropped every other active intent (the
    exact loss the top-level ``strict_existing_dict`` check refuses), and the
    non-minting mutators read that same ``{}`` as "nobody requested a cancel"
    — an answer indistinguishable from a lost claim-first fence. The raise is
    the typed ``ValueError`` each mutator turns into
    ``CancelIntentProjectionCorrupt``. Read paths disclose separately and
    stay fail-soft (``active_intents``)."""
    intents = data.get("intents")
    if isinstance(intents, dict):
        return _physical_intents(intents)
    if strict and intents is not None:
        raise ValueError(
            "cancel-intent projection 'intents' is malformed (not an object)"
        )
    return {}


PARKED_CLOSE_SOURCE = "deadline_close"
_CLOSE_KEY = "park-close:"


def conditional_park_close(row: Any) -> bool:
    return isinstance(row, dict) and row.get("source") == PARKED_CLOSE_SOURCE and not row.get("followup_stop")


def _physical_intents(intents: dict) -> dict:
    """Old bodies reject reserved keys as invalid task ids; they cannot replay Close as Stop.

    An older body may mint an ordinary Stop beside a reserved Close: the explicitly authorized Stop
    supersedes that Close, and the next write drops the Close row."""
    decoded, reserved = {}, set()
    for key, row in intents.items():
        physical = key.removeprefix(_CLOSE_KEY)
        if physical != key and (not conditional_park_close(row) or row.get("task_id") != physical):
            raise ValueError("parked Close is not bound to its own physical task")
        if physical in decoded:
            if (physical in reserved) == (physical != key):
                raise ValueError("more than one cancel intent for a physical task")
            if physical != key:
                continue  # the ordinary Stop already read wins
        decoded[physical] = row
        if physical != key:
            reserved.add(physical)
        else:
            reserved.discard(physical)
    return decoded


def _encode_intents(intents: dict) -> dict:
    return {"schema_version": _SCHEMA_VERSION, "intents": {
        _CLOSE_KEY + key if conditional_park_close(row) else key: row for key, row in intents.items()}}


def _close_replaced(close: dict, stop_fields: dict, *, source: str, reason: str, requested_by: str, scope: str,
                    observed: Optional[Dict[str, Any]], policy: str) -> dict:
    """Any ordinary Stop is its own authority: it replaces a pending Close whole (its source, scope and policy),
    keeping only the claim, so the Close driver's last word refuses and the Stop drives."""
    row = {key: value for key, value in close.items() if key not in {"parked_close", "observation", "stop_policy"}}
    row.update(stop_fields, source=source, reason=reason, requested_by=requested_by, scope=scope or SCOPE_SINGLE,
               **({"observation": observed} if observed is not None else {}),
               **({"stop_policy": STOP_POLICY_FINALIZE} if policy == STOP_POLICY_FINALIZE else {}))
    return row


def settled_status(drive_root: Any, task_id: str) -> str:
    """The task's own already-settled durable status, or "" — fail-soft."""
    try:
        from ouroboros.task_results import load_task_result
        from ouroboros.task_status import SETTLED_STATUSES

        status = str((load_task_result(drive_root, task_id) or {}).get("status") or "")
        return status if status in SETTLED_STATUSES else ""
    except Exception:
        log.debug("cancel-intent settled-status read failed for %s", task_id, exc_info=True)
        return ""


def _validated_retry_chain(drive_root: Any, task_id: str, *, txn=None) -> tuple[str, set[str]]:
    """Follow reciprocal stored retry links and return the leaf and checked IDs. Same-id retries stay exact."""
    from ouroboros.task_results import _admit_stored, load_task_result, resolve_task_lineage

    def read(tid):
        if txn is None:
            return load_task_result(drive_root, tid, strict=True)
        row = txn.load(tid)
        if row is not None:
            _admit_stored(row, tid, strict=True, noun="task result authority")
        return row

    current_id = _valid_task_id(task_id)
    seen = {current_id}
    logical_root = current_id
    for _hop in range(_RETRY_LINEAGE_MAX_HOPS + 1):
        try:
            current = read(current_id) or {}
        except Exception as exc:
            raise CancelIntentLineageIndeterminate(
                f"task-result authority is unreadable for {current_id}"
            ) from exc
        if _hop == 0:
            logical_root = str(current.get("root_task_id") or current_id)
        superseded_by = str(current.get("superseded_by") or "").strip()
        retry_task_id = str(current.get("retry_task_id") or "").strip()
        if not superseded_by and retry_task_id in ("", current_id):
            return current_id, seen
        if not superseded_by or superseded_by != retry_task_id:
            raise CancelIntentLineageIndeterminate(
                f"timeout retry lineage from {current_id} is not reciprocal"
            )
        successor_id = _valid_task_id(superseded_by)
        if successor_id in seen:
            raise CancelIntentLineageIndeterminate(
                f"timeout retry lineage from {task_id} contains a cycle"
            )
        if _hop >= _RETRY_LINEAGE_MAX_HOPS:
            raise CancelIntentLineageIndeterminate(
                f"timeout retry lineage from {task_id} exceeds the integrity bound"
            )
        try:
            successor = read(successor_id)
        except Exception as exc:
            raise CancelIntentLineageIndeterminate(
                f"task-result authority is unreadable for {successor_id}"
            ) from exc
        if not isinstance(successor, dict):
            raise CancelIntentLineageIndeterminate(
                f"timeout retry successor {successor_id} has no durable result"
            )
        lineage = resolve_task_lineage(
            successor_id,
            metadata=successor.get("metadata"),
            root_task_id=successor.get("root_task_id"),
            parent_task_id=successor.get("parent_task_id"),
            delegation_role=successor.get("delegation_role"),
            original_task_id=successor.get("original_task_id"),
            timeout_retry_from=successor.get("timeout_retry_from"),
        )
        if (
            str(successor.get("supersedes_task_id") or "") != current_id
            or str(successor.get("original_task_id") or "") != current_id
            or str(successor.get("timeout_retry_from") or "") != current_id
            or not lineage.get("is_retry_root_attempt")
            or str(lineage.get("root_task_id") or "") != logical_root
        ):
            raise CancelIntentLineageIndeterminate(
                f"timeout retry lineage {current_id} -> {successor_id} is incomplete"
            )
        seen.add(successor_id)
        current_id = successor_id
    raise CancelIntentLineageIndeterminate(
        f"timeout retry lineage from {task_id} exceeds the integrity bound"
    )


def _validated_single_cancel_target(drive_root: Any, task_id: str, *, txn=None) -> str:
    """The physical target of a single-task control, after the bounded retry walk."""
    return _validated_retry_chain(drive_root, task_id, txn=txn)[0]


def _validated_retry_root(
    drive_root: Any, task_id: str, *, task_hint: Any = None,
) -> tuple[str, set[str] | None]:
    """Return the logical root key and checked IDs for a proven physical root retry leaf.

    Ordinary tasks and same-id retries return ``("", None)``.  A new-id retry is an
    alias of its logical root only when its durable row has the typed root
    attempt shape *and* the reciprocal forward chain from that root ends at
    this exact physical id.  Retry admission uses this while checking cancel
    authority so a cascade/finalize intent that deliberately remains keyed by
    the logical root cannot be escaped by a second timeout retry.
    """
    from ouroboros.task_results import load_task_result, resolve_task_lineage

    tid = _valid_task_id(task_id)
    try:
        current = load_task_result(drive_root, tid, strict=True)
    except Exception as exc:
        raise CancelIntentLineageIndeterminate(
            f"task-result authority is unreadable for {tid}"
        ) from exc
    if not isinstance(current, dict):
        # A first physical attempt (or a same-id descendant retry) can reach
        # timeout during the narrow spawn->first-result window.  It has no
        # logical alias to escape, so the live host-owned task row is enough to
        # classify it as exact.  A new-id root retry is different: its missing
        # durable reciprocal row destroys the only proof that a logical-root
        # intent covers this physical id, so admission must fail closed.
        hint = task_hint if isinstance(task_hint, dict) else {}
        hinted = resolve_task_lineage(
            tid,
            metadata=hint.get("metadata"),
            root_task_id=hint.get("root_task_id"),
            parent_task_id=hint.get("parent_task_id"),
            delegation_role=hint.get("delegation_role"),
            original_task_id=hint.get("original_task_id"),
            timeout_retry_from=hint.get("timeout_retry_from"),
        )
        if hinted.get("is_retry_root_attempt"):
            raise CancelIntentLineageIndeterminate(
                f"task-result authority has no durable row for retry leaf {tid}"
            )
        return "", None
    lineage = resolve_task_lineage(
        tid,
        metadata=current.get("metadata"),
        root_task_id=current.get("root_task_id"),
        parent_task_id=current.get("parent_task_id"),
        delegation_role=current.get("delegation_role"),
        original_task_id=current.get("original_task_id"),
        timeout_retry_from=current.get("timeout_retry_from"),
    )
    if not lineage.get("is_retry_root_attempt"):
        return "", None
    logical_root = _valid_task_id(str(lineage.get("root_task_id") or ""))
    leaf, attempts = _validated_retry_chain(drive_root, logical_root)
    if leaf != tid:
        raise CancelIntentLineageIndeterminate(
            f"logical retry root {logical_root} does not resolve to {tid}"
        )
    return logical_root, attempts


def _validated_retry_root_cancel_key(drive_root: Any, task_id: str, *, task_hint: Any = None) -> str:
    """Only the logical cancellation alias; an ordinary or same-id attempt has none."""
    return _validated_retry_root(drive_root, task_id, task_hint=task_hint)[0]


def request_cancel(
    drive_root: Any,
    task_id: str,
    *,
    reason: str = "",
    source: str = "",
    requested_by: str = "",
    scope: str = "",
    allow_settled_target: bool = False,
    requested_stop_policy: str = "",
    observation: Optional[Dict[str, Any]] = None,
    stop_action_id: str = "",
    parked_close: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Record cancel custody, keeping action identity separate from request_id.

    Return the active intent plus already_requested. Exact stop_action_id retries
    preserve the current future-control identity. Custody alone writes terminal
    status. Settled targets without live ownership mint nothing (completion wins),
    avoiding a false Cancelling badge. allow_settled_target is the ingress's live
    ownership proof: a saved terminal result may precede post-task cognition, or a
    settled root may still coordinate live descendants. In-process ingress checks
    task_has_live_ownership; workers read the snapshot. This owner reads no queue.
    Custody can stop that spending without replacing the stored completion; only
    non-settled results project cancel_state. Cascade scope persists so watchdog
    replay cannot settle a root while leaving its descendants running.
    """
    tid = _valid_task_id(task_id)
    if not isinstance(stop_action_id, str) or len(stop_action_id) > 200:
        raise ValueError("stop_action_id must be a string of at most 200 characters")
    # The whole stated cause is the durable record (``cancel_origin.reason``
    # carries it on); a surface that shows less labels its preview as one.
    reason_text = " ".join(str(reason or "").split())
    policy_text = str(requested_stop_policy or "").strip()
    minted: Dict[str, Any] = {}
    scope_text = str(scope or "").strip()
    resolved = {"task_id": tid, "status": ""}
    # Whether THIS mutation recorded a new hardening — a duplicate immediate
    # request over an already-hardened intent must not re-emit the forensic row.
    newly_hardened = {"value": False}
    observed = copy.deepcopy(observation) if isinstance(observation, dict) else None
    from supervisor.followup_policy import new_stop_fields

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        newly_hardened["value"] = False
        intents = _load_intents(current, strict=True)
        # A pre-existing logical-root intent remains its own authority.  New
        # SINGLE requests canonicalize to the physical retry leaf; cascades
        # deliberately stay on the logical root because their subtree owner
        # uses that id for fences, descendant capture, and the one summary.
        requested_existing = intents.get(tid)
        if requested_existing is not None and not isinstance(requested_existing, dict):
            raise ValueError(
                f"cancel-intent row for {tid} is malformed (not an object)"
            )
        target_id = tid
        rekeyed = False
        # A physical timeout-retry leaf may already be governed by a cascade
        # intent that deliberately remains keyed by the stable logical root.
        # Reuse that proven authority instead of minting a second SINGLE intent
        # on the leaf (Stop-now must harden the same owner request).  Do not
        # infer a new logical cascade: only an already-present, validated
        # cascade row is eligible for this reverse alias.
        if parked_close is not None:
            if requested_existing:  # the same offer joins its open Close; anything else is another request (no write)
                return minted.update(requested_existing, already_requested=True, close_conflict=not conditional_park_close(
                    requested_existing) or requested_existing["parked_close"].get("token") != parked_close.get("token"))
        elif not (
            isinstance(requested_existing, dict)
            and requested_existing.get("request_id")
        ):
            retry_root_id = _validated_retry_root_cancel_key(
                drive_root, tid,
            )
            retry_root_existing = (
                intents.get(retry_root_id) if retry_root_id else None
            )
            if retry_root_existing is not None and not isinstance(
                retry_root_existing, dict,
            ):
                raise ValueError(
                    f"cancel-intent row for {retry_root_id} is malformed "
                    "(not an object)"
                )
            if (
                isinstance(retry_root_existing, dict)
                and retry_root_existing.get("request_id")
                and str(retry_root_existing.get("scope") or "")
                == SCOPE_CASCADE
            ):
                target_id = retry_root_id
                requested_existing = retry_root_existing
        if parked_close is not None:  # this variant names one physical record and is never redirected
            pass
        elif (
            not (
                isinstance(requested_existing, dict)
                and requested_existing.get("request_id")
            )
            and scope_text == SCOPE_CASCADE
        ):
            leaf_id = _validated_single_cancel_target(drive_root, tid)
            leaf_existing = intents.get(leaf_id) if leaf_id != tid else None
            if leaf_existing is not None and not isinstance(leaf_existing, dict):
                raise ValueError(
                    f"cancel-intent row for {leaf_id} is malformed (not an object)"
                )
            if isinstance(leaf_existing, dict) and leaf_existing.get("request_id"):
                if leaf_existing.get("state") == INTENT_CLAIMED:
                    raise CancelIntentLineageIndeterminate(
                        f"cannot re-key a claimed retry intent from {leaf_id} to {tid}"
                    )
                requested_existing = {
                    **leaf_existing,
                    "task_id": tid,
                    "scope": SCOPE_CASCADE,
                }
                intents.pop(leaf_id, None)
                intents[tid] = requested_existing
                rekeyed = True
        elif not (
            isinstance(requested_existing, dict)
            and requested_existing.get("request_id")
        ):
            target_id = _validated_single_cancel_target(drive_root, tid)
        resolved["task_id"] = target_id
        if observed is not None:
            observed["matches_cancel_target"] = observed.get("observed_task_id") == target_id
        existing = intents.get(target_id)
        if existing is not None and not isinstance(existing, dict):
            # GR6-3 row strictness: a present-but-malformed ROW is corruption,
            # not an absent intent — silently overwriting it would destroy the
            # forensic bytes exactly like the {}-collapse the container check
            # refuses. Same typed ValueError → CancelIntentProjectionCorrupt.
            raise ValueError(
                f"cancel-intent row for {target_id} is malformed (not an object)"
            )
        from ouroboros.task_results import load_task_result
        from ouroboros.task_status import SETTLED_STATUSES

        try:
            target_result = load_task_result(drive_root, target_id, strict=True) or {}
        except Exception as exc:
            raise CancelIntentLineageIndeterminate(
                f"task-result authority is unreadable for {target_id}"
            ) from exc
        target_status = str(target_result.get("status") or "")
        if parked_close is not None and not target_result:
            minted.update(task_id=target_id, close_conflict=True)
            return None
        resolved["status"] = target_status if target_status in SETTLED_STATUSES else ""
        stop_fields, replayed = new_stop_fields(source,
            previous=(existing or {}).get("followup_stop") or target_result.get("followup_stop"),
            action_id=stop_action_id,
            action_binding=(str(source), str(requested_by), scope_text, policy_text))
        if replayed:
            minted.update(existing or {"task_id": target_id, "status": target_status,
                                       "already_settled": bool(resolved["status"]), **stop_fields})
            minted.update(already_requested=True, stop_action_replayed=True)
            return None
        if (
            resolved["status"]
            and not allow_settled_target
            and not (
                isinstance(existing, dict)
                and existing.get("request_id")
            )
        ):
            # An existing intent can still own unfinished coordination (most
            # importantly a settled logical root with live descendants).  The
            # already-settled fast path applies only when there is no durable
            # owner request left to harden or settle.
            minted.update({
                "task_id": target_id,
                "already_requested": False,
                "already_settled": True,
                "status": resolved["status"],
                **({"observation": observed} if observed is not None else {}),
            })
            return None
        if isinstance(existing, dict) and existing.get("request_id"):
            minted.update(existing)
            minted["already_requested"] = True
            updated_row = dict(existing)
            changed = rekeyed or bool(stop_fields)
            updated_row.update(stop_fields)
            if conditional_park_close(existing):  # any ordinary Stop replaces a pending Close (``_close_replaced``)
                updated_row = existing = _close_replaced(existing, stop_fields, source=source, reason=reason_text,
                    requested_by=requested_by, scope=scope_text, observed=observed, policy=policy_text)
                minted.pop("parked_close", None)
                minted["already_requested"], changed = False, True
            if rekeyed and isinstance(updated_row.get("observation"), dict):
                updated_row["observation"] = {**updated_row["observation"],
                    "matches_cancel_target": updated_row["observation"].get("observed_task_id") == target_id}
            if scope_text == SCOPE_CASCADE and str(existing.get("scope") or "") != SCOPE_CASCADE:
                # A single-cancel intent later re-entered through the cascade
                # ingress must be replayed as a cascade. WIDEN-ONLY (GR2-1d):
                # cascade → single is never written back — narrowing a recorded
                # cascade would let a watchdog replay settle the root and leave
                # its descendants running.
                updated_row["scope"] = scope_text
                changed = True
            if (
                policy_text == STOP_POLICY_IMMEDIATE
                and stop_policy(existing) == STOP_POLICY_FINALIZE
            ):
                # MONOTONIC hardening (§12.2 item 10): Stop-now during the
                # graceful wait tightens the SAME durable stop request — single
                # kill-owner, no second intent. Graceful over immediate is the
                # forbidden softening direction and falls through unchanged.
                updated_row["stop_policy"] = STOP_POLICY_IMMEDIATE
                updated_row["hardened_at"] = utc_now_iso()
                newly_hardened["value"] = True
                changed = True
            if changed:
                intents[target_id] = updated_row
                minted.update(updated_row)
                return _encode_intents(intents)
            return None
        row = {
            "request_id": f"ci_{uuid.uuid4().hex[:12]}",
            "task_id": target_id,
            "state": INTENT_REQUESTED,
            "reason": reason_text,
            "source": str(source or ""),
            "requested_by": str(requested_by or ""),
            "requested_at": utc_now_iso(),
            "generation": 0,
            "scope": scope_text or SCOPE_SINGLE,
            **stop_fields,
            **({"observation": observed} if observed is not None else {}),
            **({"parked_close": copy.deepcopy(parked_close)} if parked_close is not None else {}),
        }
        if policy_text == STOP_POLICY_FINALIZE:
            row["stop_policy"] = STOP_POLICY_FINALIZE
        intents[target_id] = row
        minted.update(row)
        minted["already_requested"] = False
        return _encode_intents(intents)

    try:
        # GR3-9 strict read: a malformed projection file must REFUSE the mutation
        # loudly instead of collapsing to {} and being overwritten — that write
        # would silently drop every other active intent. Absent file (first
        # write) is unaffected.
        update_json_locked(_intents_path(drive_root), _mutate, strict_existing_dict=True)
    except CancelIntentLineageIndeterminate as exc:
        _forensic(drive_root, {
            "event": "retry_lineage_refused", "task_id": tid,
            "op": "request_cancel", "error": str(exc)[:200],
        })
        log.error(
            "cancel-intent retry lineage is indeterminate for %s; refusing intent",
            tid,
        )
        raise
    except ValueError as exc:
        raise _refuse_corrupt(drive_root, tid, "request_cancel", exc) from exc
    if minted.get("already_settled"):
        _forensic(drive_root, {
            "event": "already_settled",
            "task_id": str(resolved.get("task_id") or tid),
            "requested_task_id": tid,
            "status": str(minted.get("status") or ""),
            "source": str(source or ""),
            "reason": reason_text,
            **({"observation": observed} if observed is not None else {}),
        })
    elif not minted.get("already_requested"):
        _forensic(drive_root, {
            "event": "requested", "task_id": str(resolved.get("task_id") or tid),
            **(
                {"requested_task_id": tid}
                if str(resolved.get("task_id") or tid) != tid else {}
            ),
            **_episode(minted),
            "source": minted.get("source"), "requested_by": minted.get("requested_by"),
            "scope": minted.get("scope"), "reason": reason_text,
            **({"observation": minted["observation"]} if "observation" in minted else {}),
            **({"stop_policy": minted.get("stop_policy")} if minted.get("stop_policy") else {}),
            **(
                {"settled_target_status": resolved.get("status")}
                if resolved.get("status") else {}
            ),
        })
    elif newly_hardened["value"]:
        _forensic(drive_root, {
            "event": "stop_policy_hardened",
            "task_id": str(resolved.get("task_id") or tid),
            **({"requested_task_id": tid} if str(resolved.get("task_id") or tid) != tid else {}),
            **_episode(minted), "stop_policy": STOP_POLICY_IMMEDIATE,
        })
    minted.setdefault("already_settled", False)
    result = dict(minted)
    if str(resolved.get("task_id") or tid) != tid:
        result["requested_task_id"] = tid
    from ouroboros.peer_channel_queue import wake_for_task_control
    wake_for_task_control(drive_root, task_id=str(resolved.get("task_id") or tid))
    return result


def mark_finalize_control_drained(
    drive_root: Any, task_id: str, *, drained_at: str = "",
) -> bool:
    """Record when the loop actually DELIVERED the finalize control to the model.

    S3 owner decision (2026-08-15, 1=A): the finalization-episode budget starts
    at DELIVERY (the round-boundary mailbox drain), not at the stop request —
    a task inside a long blocking tool call still gets its bounded final turn.
    The worker calls this from the production drain; the custody sweep reads
    ``control_drained_at`` back to compute the effective episode deadline
    (``supervisor/owner_stop.py``). FIRST DRAIN WINS: a restart re-drain (the
    control is replayable until terminal cleanup) never moves the stamp, so a
    worker crash cannot resurrect an unlimited episode. No-op for absent
    intents and for non-finalize policies. Fail-soft for ordinary write
    failures (a projection error never breaks the round loop) but fail-CLOSED
    for a corrupt projection: ``CancelIntentProjectionCorrupt`` is raised
    rather than answering "no intent" over a file nobody could read. Returns
    whether THIS call recorded the stamp.
    """
    try:
        requested_tid = _valid_task_id(task_id)
    except ValueError:
        return False
    tid, _resolved_intent = resolve_owner_stop_intent(drive_root, requested_tid)
    stamp = str(drained_at or "") or utc_now_iso()
    recorded: Dict[str, Any] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        recorded.clear()
        intents = _load_intents(current, strict=True)
        row = intents.get(tid)
        if not isinstance(row, dict) or stop_policy(row) != STOP_POLICY_FINALIZE:
            return None
        if str(row.get("control_drained_at") or ""):
            return None  # first drain wins: the stamp is immutable
        intents[tid] = {**row, "control_drained_at": stamp}
        recorded.update(intents[tid])
        return _encode_intents(intents)

    try:
        update_json_locked(_intents_path(drive_root), _mutate, strict_existing_dict=True)
    except ValueError as exc:
        raise _refuse_corrupt(
            drive_root, tid, "mark_finalize_control_drained", exc,
        ) from exc
    except Exception:
        log.debug(
            "finalize-control drain stamp failed for %s", task_id, exc_info=True,
        )
        return False
    if recorded:
        _record_press(drive_root, "finalize_control_drained", tid, recorded, control_drained_at=stamp)
    return bool(recorded)


def mark_intent_scope(drive_root: Any, task_id: str, scope: str) -> bool:
    """Widen an EXISTING intent's scope; never mints one. Returns whether it changed.

    The ingress owns minting (owner batch-4 1=A); the cascade only records the
    SHAPE it is running, so a watchdog replay re-runs a cascade as a cascade
    instead of a single cancel that would settle the root and leave descendants
    running.

    WIDEN-ONLY (GR2-1d): ``single`` → ``cascade`` is the one legal transition.
    ``cascade`` → ``single`` is refused as a no-op plus a forensic row — a
    narrowed record would make the watchdog replay the root alone while its
    descendants kept running, exactly the shape the scope exists to prevent.

    A CORRUPT projection raises ``CancelIntentProjectionCorrupt``: the caller
    (the cascade's scope stamp) already treats a failure here as loud, and
    "no intent to widen" is not an answer this file can honestly give.
    """
    try:
        tid = _valid_task_id(task_id)
    except ValueError:
        return False
    scope_text = str(scope or "").strip()
    if not scope_text:
        return False
    changed: Dict[str, Any] = {}
    narrowed: Dict[str, Any] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        changed.clear()
        narrowed.clear()
        intents = _load_intents(current, strict=True)
        row = intents.get(tid)
        if not isinstance(row, dict) or str(row.get("scope") or "") == scope_text:
            return None
        if str(row.get("scope") or "") == SCOPE_CASCADE:
            narrowed.update(row)
            return None
        intents[tid] = {**row, "scope": scope_text}
        changed.update(intents[tid])
        return _encode_intents(intents)

    try:
        update_json_locked(_intents_path(drive_root), _mutate, strict_existing_dict=True)
    except ValueError as exc:
        raise _refuse_corrupt(drive_root, tid, "mark_intent_scope", exc) from exc
    except Exception:
        log.debug("cancel-intent scope update failed for %s", task_id, exc_info=True)
        return False
    if narrowed:
        _record_press(drive_root, "scope_narrow_refused", tid, narrowed,
                      scope=SCOPE_CASCADE, requested_scope=scope_text)
        return False
    if changed:
        _record_press(drive_root, "scope_recorded", tid, changed, scope=scope_text)
    return bool(changed)


def active_intents(
    drive_root: Any, *, disclose_corruption: bool = False, strict: bool = False, include_close: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """All active intents keyed by task id (a private copy; read-only callers).

    GR5-6 read semantics: an ABSENT projection is an ordinary empty read; an
    UNREADABLE/MALFORMED one (file or nested ``intents``) is a real gap — the
    enforcement readers would otherwise collapse corruption to "no intent".
    It is disclosed with a typed ``log.error`` (and, for the supervisor
    watchdog's enforcement read via ``disclose_corruption=True``, the existing
    typed ``projection_corrupt_refused`` forensic row so the owner can see
    enforcement is degraded) before the read still returns ``{}`` — fail-soft
    read, fail-closed write.
    """
    return read_active_intents(drive_root, disclose_corruption=disclose_corruption, strict=strict,
                               include_close=include_close)[0]


def read_active_intents(
    drive_root: Any, *, disclose_corruption: bool = False, strict: bool = False, include_close: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[List[str]]]:
    """``active_intents`` and, from the same one read, the task ids it could not see: the quarantined
    malformed rows, or ``None`` when the projection itself is unreadable (every row unseen).

    A pending parked Close (``conditional_park_close``) is no Stop: it is read only with ``include_close``
    (its own driver, the watchdog sweep and the deadline reaper), never by a live Stop reader."""
    path = _intents_path_read(drive_root)
    if not path.is_file():
        return {}, []
    try:
        from ouroboros.utils import read_json_dict

        data = read_json_dict(path)
        if data is None:
            raise ValueError("projection file is malformed or is not an object")
        intents = _load_intents(data, strict=True)
    except Exception as exc:
        log.error(
            "cancel-intent projection is unreadable/malformed (%s); enforcement "
            "reads see NO active intents until the file is repaired", exc,
        )
        if disclose_corruption:
            _forensic(drive_root, {
                "event": "projection_corrupt_refused",
                "op": "active_intents", "error": str(exc)[:200],
            })
        if strict:
            raise CancelIntentProjectionCorrupt(str(exc)) from exc
        return {}, None
    malformed = [str(tid) for tid, row in intents.items() if not isinstance(row, dict)]
    if malformed:
        # GR6-3 row strictness on the enforcement read: a malformed per-task
        # row used to be silently filtered — the watchdog then saw "no intent"
        # over bytes that still claim one. Disclose loudly once per read and
        # QUARANTINE the row (skipped here, never dropped from the durable
        # file — only the strict mutators rewrite it, and they refuse).
        log.error(
            "cancel-intent projection holds %d malformed row(s) (%s); "
            "quarantined — skipped by reads, bytes kept on disk",
            len(malformed), ", ".join(malformed[:5]),
        )
        # GR7-5: the log.error above stays per sweep, but the typed EVENT is
        # emitted once per distinct row content (in-process memo keyed by
        # row hash) — the watchdog re-reads every ~20s, so a lingering
        # quarantined row used to append the same forensic row forever. A
        # restart re-announcing once is honest.
        fresh = [
            tid for tid in malformed
            if _malformed_row_memo_key(drive_root, tid, intents.get(tid))
            not in _DISCLOSED_MALFORMED_ROWS
        ]
        if disclose_corruption and fresh:
            for tid in fresh:
                if len(_DISCLOSED_MALFORMED_ROWS) < _DISCLOSED_MALFORMED_ROWS_CAP:
                    _DISCLOSED_MALFORMED_ROWS.add(
                        _malformed_row_memo_key(drive_root, tid, intents.get(tid)),
                    )
            _forensic(drive_root, {
                "event": "projection_corrupt_refused",
                "op": "active_intents_row",
                "error": f"malformed intent row(s): {', '.join(fresh[:5])}"[:200],
            })
        if strict:
            raise CancelIntentProjectionCorrupt(
                f"malformed intent row(s): {', '.join(malformed[:5])}"
            )
    return {
        str(tid): dict(row)
        for tid, row in intents.items()
        if isinstance(row, dict) and (include_close or not conditional_park_close(row))
    }, malformed


def _intents_path_read(drive_root: Any) -> pathlib.Path:
    # Read path without the mkdir side effect: a scan of a never-provisioned
    # root must not materialise its state directory.
    return pathlib.Path(drive_root) / "state" / "cancel_intents.json"


# GR7-5: in-process memo of already-disclosed quarantined rows (typed EVENT
# once per row content; the per-sweep log.error stays). Bounded; a restart
# re-announces each row once, which is honest.
_DISCLOSED_MALFORMED_ROWS: set[str] = set()
_DISCLOSED_MALFORMED_ROWS_CAP = 1024


def _malformed_row_memo_key(drive_root: Any, task_id: str, row: Any) -> str:
    # Keyed per data root too: one process can serve several roots (tests,
    # child drives) and a memo hit on one must not mute another's disclosure.
    return hashlib.sha256(
        f"{pathlib.Path(drive_root)}:{task_id}:{row!r}".encode("utf-8", "replace")
    ).hexdigest()[:16]


def active_intent(
    drive_root: Any, task_id: str, *, strict: bool = False, include_close: bool = False,
) -> Optional[Dict[str, Any]]:
    try:
        tid = _valid_task_id(task_id)
    except ValueError:
        if strict:
            raise
        return None
    row = active_intents(drive_root, strict=strict, include_close=include_close).get(tid)
    return dict(row) if isinstance(row, dict) else None


def resolve_owner_stop_intent(
    drive_root: Any, task_id: str, *, propagate_busy: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Return the durable owner-stop key/row for a physical retry task.

    SINGLE intents are already canonicalized to the physical leaf.  Graceful
    cascades deliberately remain keyed by their logical root, so a worker on a
    new-id retry needs this validated reverse lookup for its drain stamp and
    deadline check.  No alias state is persisted; reciprocal result lineage is
    the authority.
    """
    try:
        tid = _valid_task_id(task_id)
    except ValueError:
        return "", {}
    exact = active_intent(drive_root, tid)
    if isinstance(exact, dict) and stop_policy(exact) == STOP_POLICY_FINALIZE:
        return tid, exact
    if exact is not None:
        return tid, {}  # A known immediate intent needs no lineage read.
    from ouroboros.store import StoreBusy
    try:
        from ouroboros.task_results import load_task_result

        result = load_task_result(drive_root, tid, strict=True) or {}
        logical_root = str(result.get("root_task_id") or "").strip()
        if not logical_root or logical_root == tid:
            return tid, {}
        logical = active_intent(drive_root, logical_root)
        if not (
            isinstance(logical, dict)
            and str(logical.get("scope") or "") == SCOPE_CASCADE
            and stop_policy(logical) == STOP_POLICY_FINALIZE
            and _validated_single_cancel_target(drive_root, logical_root) == tid
        ):
            return tid, {}
        return logical_root, logical
    except StoreBusy:
        if propagate_busy:
            raise
        return tid, {}
    except Exception:
        log.debug(
            "owner-stop intent resolution failed for physical task %s",
            tid,
            exc_info=True,
        )
        return tid, {}


def has_active_intent(drive_root: Any, task_id: str, *, strict: bool = False) -> bool:
    return active_intent(drive_root, task_id, strict=strict) is not None


def claim_intent(drive_root: Any, task_id: str, *, owner: str,
                 only_if: Optional[Callable[[Dict[str, Any]], bool]] = None) -> Optional[Dict[str, Any]]:
    """Mark the intent claimed by one custody attempt; bumps the generation.

    EXCLUSIVE while the holder is alive: a LIVE claim is never stolen, because a
    second custody attempt that took the claim from a live one would let both
    write the terminal result and both emit ``task_done`` for the same task (the
    concurrent-ingress double-settle a reviewer probe reproduced on a pending
    task). A refused claim comes back as the existing row plus
    ``claim_refused: True`` so the caller can restore custody and let the real
    owner — or the watchdog, once the claim is ABANDONED — finish.

    An ABANDONED claim (its process is gone, or it aged past ``CLAIM_STALE_SEC``)
    is taken over and the generation is bumped, which is exactly what makes the
    old holder's late ``settle``/``release`` a no-op (see ``expected_generation``).
    Returns None when no active intent exists, or when ``only_if`` rejects the
    current row in this same write: an exact parked Close takes no claim of an
    ordinary Stop that replaced it (``_close_replaced`` keeps its request id).
    """
    try:
        tid = _valid_task_id(task_id)
    except ValueError:
        return None
    claimed: Dict[str, Any] = {}
    refused: Dict[str, Any] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        intents = _load_intents(current, strict=True)
        malformed = [
            str(intent_id)
            for intent_id, intent_row in intents.items()
            if not isinstance(intent_row, dict)
        ]
        if malformed:
            raise ValueError(
                f"malformed intent row(s): {', '.join(malformed[:5])}"
            )
        row = intents.get(tid)
        if not isinstance(row, dict) or only_if is not None and not only_if(dict(row)):
            return None
        if row.get("state") == INTENT_CLAIMED and not claim_is_abandoned(row):
            refused.update(row)
            return None
        row = dict(row)
        row["state"] = INTENT_CLAIMED
        row["claim_owner"] = str(owner or "")
        row["claim_pid"] = int(os.getpid())
        row["claimed_at"] = utc_now_iso()
        row["generation"] = int(row.get("generation") or 0) + 1
        intents[tid] = row
        claimed.update(row)
        return _encode_intents(intents)

    # Claiming is an enforcement write: an existing malformed projection must
    # raise instead of being treated as an empty store and returning ``None``.
    # The latter would look like a harmless claim race to the pending-drop
    # caller and could let a cancelled row cross the dispatch boundary.  An
    # absent file still initializes normally, so first-use behavior is intact.
    try:
        update_json_locked(
            _intents_path(drive_root), _mutate, strict_existing_dict=True,
        )
    except ValueError as exc:
        _forensic(drive_root, {
            "event": "projection_corrupt_refused", "task_id": tid,
            "op": "claim_intent", "error": str(exc)[:200],
        })
        log.error(
            "cancel-intent projection is corrupt; refusing claim for %s", tid,
        )
        raise CancelIntentProjectionCorrupt(str(exc)) from exc
    if claimed:
        _record_press(drive_root, "claimed", tid, claimed,
                      claim_owner=claimed.get("claim_owner"), generation=claimed.get("generation"))
        return dict(claimed)
    if refused:
        _record_press(drive_root, "claim_refused", tid, refused, claim_owner=refused.get("claim_owner"),
                      generation=refused.get("generation"), owner=str(owner or ""))
        return {**refused, "claim_refused": True}
    return None


def _generation_mismatch(
    row: Dict[str, Any], expected_generation: Optional[int], request_id: str,
) -> str:
    """"" when this row is the caller's own claim, else why it is not.

    ``generation`` used to be forensic decoration. It is a FENCE now: a custody
    attempt whose claim was taken over (crash, stale takeover) must not mutate
    the projection afterwards — its late ``release`` would revert a newer claim
    and its late ``settle`` would delete an intent the new owner is still
    working. A mismatch records a forensic row and changes nothing.
    """
    if request_id and str(row.get("request_id") or "") != str(request_id):
        return f"request_id {row.get('request_id')!r} != {request_id!r}"
    if expected_generation is None:
        return ""
    try:
        current = int(row.get("generation") or 0)
    except (TypeError, ValueError):
        current = 0
    return "" if current == int(expected_generation) else (
        f"generation {current} != {int(expected_generation)}"
    )


def release_claim(
    drive_root: Any, task_id: str, *, error: str = "",
    expected_generation: Optional[int] = None, request_id: str = "", waiting_for: str = "",
    observed_intent: Optional[Dict[str, Any]] = None,
) -> bool:
    """Return a claimed intent to ``requested`` after a failed custody attempt.

    Fenced by ``expected_generation``/``request_id``: a stale claimant's release
    must never revert the claim of the custody attempt that took over from it.
    Returns ``True`` only when this exact claim was durably reopened; ``False``
    means the row was absent, already changed, or did not match the fence.
    ``waiting_for`` and ``observed_intent`` describe the wait and the releasing attempt's press in Logs only.

    A corrupt projection raises ``CancelIntentProjectionCorrupt``; the caller
    logs it and the intent stays CLAIMED for the watchdog, which is the same
    conservative outcome an unwritable projection already produces.
    """
    try:
        tid = _valid_task_id(task_id)
    except ValueError:
        return False
    released: Dict[str, Any] = {}
    mismatch: Dict[str, Any] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        intents = _load_intents(current, strict=True)
        row = intents.get(tid)
        if not isinstance(row, dict) or row.get("state") != INTENT_CLAIMED:
            return None
        reason = _generation_mismatch(row, expected_generation, request_id)
        if reason:
            mismatch.update({**row, "_reason": reason})
            return None
        row = dict(row)
        row["state"] = INTENT_REQUESTED
        row["last_error"] = str(error or "")[:500]
        row.pop("claim_owner", None)
        row.pop("claim_pid", None)
        row.pop("claimed_at", None)
        intents[tid] = row
        released.update(row)
        return _encode_intents(intents)

    try:
        update_json_locked(_intents_path(drive_root), _mutate, strict_existing_dict=True)
    except ValueError as exc:
        raise _refuse_corrupt(drive_root, tid, "release_claim", exc) from exc
    if released:
        observed = observed_intent if observed_intent and observed_intent.get("request_id") == released.get("request_id") else released
        _record_press(drive_root, "claim_released", tid, observed, error=str(error or "")[:500],
                      **({"waiting_for": waiting_for} if waiting_for else {}))
    elif mismatch:
        _record_press(drive_root, "claim_release_refused", tid, mismatch,
                      reason=mismatch.get("_reason"), expected_generation=expected_generation)
    return bool(released)


def settle_intent(
    drive_root: Any, task_id: str, *, outcome: str, detail: str = "",
    expected_generation: Optional[int] = None, request_id: str = "",
    allow_cascade_scope: bool = False,
) -> Optional[Dict[str, Any]]:
    """Remove the active intent with its terminal ``outcome`` (forensic row kept).

    Called only by the supervisor settle paths (custody, pending drop, budget
    drain) — the ONE settle ownership the redesign establishes. Fenced by
    ``expected_generation``/``request_id``: a settle from a claim that was taken
    over is a NO-OP plus a forensic row, never a mutation.

    CASCADE OWNERSHIP (GR3-1): a ``scope=cascade`` intent is settled EXCLUSIVELY
    by the cascade postcondition (``allow_cascade_scope=True``). Every other
    settle site is refused ATOMICALLY inside the locked mutate — the scope is
    re-read from the CURRENT durable row, so a claim snapshot that went stale
    when the intent was widened mid-flight cannot settle the tree's replay
    trigger. When the refused caller holds the matching fenced claim, that
    claim is RELEASED in the same write (state back to ``requested``) so the
    watchdog can re-feed the cascade instead of waiting out a dead claim.

    A corrupt projection raises ``CancelIntentProjectionCorrupt`` instead of
    reporting the no-op every settle caller reads as "nothing left to settle":
    the intent must stay OPEN for the watchdog when nobody could read the file.
    """
    try:
        tid = _valid_task_id(task_id)
    except ValueError:
        return None
    settled: Dict[str, Any] = {}
    mismatch: Dict[str, Any] = {}
    cascade_deferred: Dict[str, Any] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        settled.clear()
        mismatch.clear()
        cascade_deferred.clear()
        intents = _load_intents(current, strict=True)
        row = intents.get(tid)
        if not isinstance(row, dict):
            return None
        if not allow_cascade_scope and str(row.get("scope") or "") == SCOPE_CASCADE:
            cascade_deferred.update(row)
            fence_ok = not _generation_mismatch(row, expected_generation, request_id)
            # GR4-7: the auto-release requires a GENERATION proof. ``request_id``
            # alone is durable on the intent row (identical for every claimant),
            # so a fence-less ``settle_intent(..., request_id=X)`` from a caller
            # that holds NO claim would otherwise release a DIFFERENT owner's
            # live claim. Only a caller that captured the claimed generation may
            # have its refused claim returned to ``requested``.
            if row.get("state") == INTENT_CLAIMED and fence_ok and (
                expected_generation is not None
            ):
                released = dict(row)
                released["state"] = INTENT_REQUESTED
                released["last_error"] = "cascade settle deferred to postcondition"
                released.pop("claim_owner", None)
                released.pop("claim_pid", None)
                released.pop("claimed_at", None)
                intents[tid] = released
                cascade_deferred["_claim_released"] = True
                return _encode_intents(intents)
            return None
        reason = _generation_mismatch(row, expected_generation, request_id)
        if reason:
            mismatch.update({**row, "_reason": reason})
            return None
        if row.get("followup_stop"):
            # Transfer before retiring the active intent, under this same cancel
            # lock. Natural completion keeps its status, answer, cost and custody.
            # A failed transfer leaves the intent active for watchdog recovery.
            from ouroboros.task_results import require_writable_task_result_schema
            from ouroboros.task_store import patch_document
            def retain_stop(result):
                if not result:
                    if outcome == SETTLED_NOT_FOUND:
                        return None
                    raise ValueError("followup_stop_result_missing")
                require_writable_task_result_schema(result)
                return {**result, "followup_stop": copy.deepcopy(row["followup_stop"])}
            patch_document(pathlib.Path(drive_root), tid, retain_stop)
        intents.pop(tid, None)
        settled.update(row)
        return _encode_intents(intents)

    try:
        update_json_locked(_intents_path(drive_root), _mutate, strict_existing_dict=True)
    except ValueError as exc:
        raise _refuse_corrupt(drive_root, tid, "settle_intent", exc) from exc
    if settled:
        _record_press(drive_root, "settled", tid, settled, outcome=str(outcome or ""),
                      detail=str(detail or "")[:500], generation=settled.get("generation"))
        return dict(settled)
    if cascade_deferred:
        _record_press(drive_root, "cascade_settle_deferred", tid, cascade_deferred, outcome=str(outcome or ""),
                      detail=str(detail or "")[:500], claim_released=bool(cascade_deferred.get("_claim_released")))
        return None
    if mismatch:
        _record_press(drive_root, "settle_refused", tid, mismatch, outcome=str(outcome or ""),
                      reason=mismatch.get("_reason"), expected_generation=expected_generation)
    return None


def record_cascade_wait(drive_root: Any, task_id: str, intent: Dict[str, Any], waiting_for: str, *, reason: str = "") -> None:
    """A changed pending reason from the cascade's existing reads. Evidence, never state."""
    _record_press(drive_root, "cascade_waiting", str(task_id), intent,
                  waiting_for=waiting_for, **({"reason": reason} if reason else {}))


def withdraw_intent(
    drive_root: Any, task_id: str, *, withdrawable: Callable[[Dict[str, Any]], bool], detail: str = "",
    expected_generation: Optional[int] = None, request_id: str = "",
) -> Optional[Dict[str, Any]]:
    """Retire the caller's own intent WITHOUT a cancellation while its CURRENT row, read under the intent lock, is still
    ``withdrawable``: ``None`` once withdrawn or already gone; else that row, unchanged and still owed (a Stop or
    cascade joined it). Unlike ``settle_intent`` nothing is transferred, deferred or released. A row that is no longer
    the caller's claim (the generation/request fence) raises, so the caller gives its custody back."""
    tid = _valid_task_id(task_id)
    seen: Dict[str, Any] = {}

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        seen.clear()
        intents = _load_intents(current, strict=True)
        row = intents.get(tid)
        if not isinstance(row, dict):
            return None
        seen.update(row, _reason=_generation_mismatch(row, expected_generation, request_id))
        if seen["_reason"] or not withdrawable(row):
            return None
        intents.pop(tid)
        seen["_withdrawn"] = True
        return _encode_intents(intents)

    try:
        update_json_locked(_intents_path(drive_root), _mutate, strict_existing_dict=True)
    except ValueError as exc:
        raise _refuse_corrupt(drive_root, tid, "withdraw_intent", exc) from exc
    reason, withdrawn = seen.pop("_reason", ""), seen.pop("_withdrawn", False)
    if reason:
        raise RuntimeError(f"the intent of {tid} is no longer this claim's ({reason})")
    if withdrawn:
        _record_press(drive_root, "settled", tid, seen, outcome="withdrawn",
                      detail=str(detail or "")[:500], generation=seen.get("generation"))
    return dict(seen) if seen and not withdrawn else None


def claim_is_stale(intent: Dict[str, Any], *, now: Optional[float] = None) -> bool:
    """Whether a claimed intent's custody attempt is presumed dead by AGE."""
    if not isinstance(intent, dict) or intent.get("state") != INTENT_CLAIMED:
        return False
    raw = str(intent.get("claimed_at") or "").replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(raw)
        claimed_ts = (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()
    except (TypeError, ValueError):
        return True  # unreadable claim provenance: let the watchdog retry
    current = now if now is not None else datetime.now(timezone.utc).timestamp()
    return (current - claimed_ts) > CLAIM_STALE_SEC


def claim_is_abandoned(intent: Dict[str, Any], *, now: Optional[float] = None) -> bool:
    """Whether a claimed intent has no live owner left.

    ABANDONED (GR3-2) means the claimant pid is provably DEAD, or the claim is
    age-stale while liveness is UNKNOWN (pid missing/unparseable, or the probe
    raised). A claimant the probe just proved ALIVE is NEVER abandoned — age
    alone must not let a second custody steal a live claim and double-settle;
    the live owner settles or releases, and a genuinely wedged live claimant is
    the fenced write's problem, not the watchdog's. A demonstrably dead
    claimant is taken over immediately (waiting out ``CLAIM_STALE_SEC`` would
    keep a worker slot marked ``reaping`` — skipped by assignment and by the
    crash detector — for three minutes).
    """
    if not isinstance(intent, dict) or intent.get("state") != INTENT_CLAIMED:
        return False
    try:
        pid = int(intent.get("claim_pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    if pid > 0:
        try:
            from ouroboros.platform_layer import pid_is_alive

            alive = bool(pid_is_alive(pid))
        except Exception:
            log.debug("claim owner liveness probe failed", exc_info=True)
        else:
            if not alive:
                return True
            return False  # probed alive: never abandoned, regardless of age
    return claim_is_stale(intent, now=now)


def claim_still_owned(drive_root: Any, task_id: str, claim: Dict[str, Any]) -> bool:
    """Whether OUR fenced claim (pid + request_id + generation) still owns the intent.

    The minimal write-fence (GR3-2): cancellation custody re-checks this
    immediately BEFORE the durable terminal write — after the kill/join window,
    where a stale-takeover could have re-claimed. A lost claim aborts the
    publication (the caller restores custody and returns ``failed``); this is
    deliberately NOT a renewable-lease subsystem. Fail-CLOSED: an unreadable
    projection cannot prove ownership. A claim-less custody (legacy/no-intent
    path) passes trivially — capture under the queue lock is its exclusion.
    """
    if not isinstance(claim, dict) or not claim.get("request_id"):
        return True
    try:
        row = active_intent(drive_root, task_id, include_close=True)
        if not isinstance(row, dict):
            return False
        return (
            row.get("state") == INTENT_CLAIMED
            and str(row.get("request_id") or "") == str(claim.get("request_id") or "")
            and int(row.get("generation") or 0) == int(claim.get("generation") or 0)
            and int(row.get("claim_pid") or 0) == int(os.getpid())
        )
    except Exception:
        log.debug("claim ownership re-check failed for %s", task_id, exc_info=True)
        return False


def migrate_legacy_cancel_latches(drive_root: Any, *, records=None) -> List[str]:
    """Boot migration: legacy ``cancel_requested`` status files → synthetic intents.

    Pre-redesign task results may still sit in the ``cancel_requested`` latch (the
    incident's wedged shape). Each becomes an ordinary active intent so the
    supervisor watchdog drives it through custody to a settled outcome. The file
    itself is left untouched here (legacy read-path; custody writes the terminal).

    ABI-2 CARVE-OUT (owner 4A) — the ONE exception to the Q8=B wholesale
    quarantine, and the reason this function opens with a scan of its own. A
    pre-redesign latch file is by definition UNSTAMPED, so under ABI-2 the first
    ordinary read moves it byte-unchanged into ``task_results/quarantine/``:
    the scan below stopped finding wedged tasks, and custody's own fail-soft
    read then saw no durable result and settled ``not_found`` — the task
    disappeared without ever reaching a terminal. Boot therefore performs, for
    the LATCHED rows and nothing else, the same stamp-on-write that a live
    pre-upgrade task performs on its next lifecycle write (the transition
    ``require_writable_task_result_schema`` already admits as lawful, and a
    wedged task has no worker left to make it): same status, same fields, no
    conversion — not a converter, and deliberately not a general one. The row
    is then an ordinary latch, this scan adopts it, and custody drives it to
    the ``cancelled`` terminal. Every other unstamped row still quarantines on
    the very next read, including the one below. Applying the carve-out is ONE
    typed durable events row per boot (never one per file), the same log-only
    visibility owner decision 6.3=B gives the quarantine itself.
    """
    from ouroboros.task_result_schema import task_result_schema_refusal
    from ouroboros.task_results import STATUS_CANCEL_REQUESTED, write_task_result
    if records is None:
        from ouroboros.task_store import list_documents
        records = [(str(row.get("task_id") or ""), row, "") for row in list_documents(drive_root)]
    admitted, migrated, failed = [], [], []
    for tid, row, error in records:
        if error or not isinstance(row, dict) or row.get("status") != STATUS_CANCEL_REQUESTED:
            continue
        refusal = task_result_schema_refusal(row)
        if str(row.get("task_id") or "") != tid or refusal not in {"", "unstamped_pre_7_0"}:
            failed.append(tid)
            continue
        try:
            if refusal:
                write_task_result(drive_root, tid, STATUS_CANCEL_REQUESTED)
                admitted.append(tid)
            intent = request_cancel(pathlib.Path(drive_root), tid,
                reason="legacy cancel_requested latch migrated at boot", source="boot_migration")
            if not intent.get("already_requested") and not intent.get("already_settled"):
                migrated.append(tid)
        except Exception:
            failed.append(tid)
            log.warning("legacy cancel-latch migration failed for %s", tid, exc_info=True)
    if admitted:
        append_jsonl(pathlib.Path(drive_root) / "logs/events.jsonl", {
            "ts": utc_now_iso(), "type": "task_result_cancel_latch_admitted",
            "count": len(admitted), "task_ids": admitted, "reason": "unstamped_pre_7_0"})
    from ouroboros.obligations import add, members, remove
    for tid in failed:
        add(drive_root, "unknowns", f"task:{tid}",
            {"task_id": tid, "reason": "cancel_latch_migration_failed"})
    if migrated:  # a rerun (the explicit rebuild) that succeeds retires the gap it recorded
        gaps = members(drive_root, "unknowns")
        for tid in migrated:
            if gaps.get(f"task:{tid}", {}).get("reason") == "cancel_latch_migration_failed":
                remove(drive_root, "unknowns", f"task:{tid}")
    return migrated


def cancel_state_fields(drive_root: Any, task_id: str, *, intents: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Typed public projection: ``{"cancel_state": "pending", ...}`` or ``{}``; ``intents`` is a
    batch reader's one ``active_intents`` read (``task_reads``) instead of a read per task."""
    if intents is None:
        intent = active_intent(drive_root, task_id)
    else:
        row = intents.get(str(task_id))
        intent = dict(row) if isinstance(row, dict) else None
    if intent is None:
        return {}
    fields: Dict[str, Any] = {"cancel_state": "pending"}
    if intent.get("reason"):
        fields["cancel_reason"] = str(intent.get("reason") or "")
    if stop_policy(intent) == STOP_POLICY_FINALIZE:
        # The minimal reload-visible stop-policy projection (§12.2 item 2): the
        # card can honestly show "finalizing before stop" instead of the
        # immediate "Cancelling…" while the graceful episode runs.
        fields["stop_policy"] = STOP_POLICY_FINALIZE
    return fields


def cancel_pending(drive_root: Any, task_id: str, *, strict: bool = False, propagate_busy: bool = False,
                   also_intent_for: str = "") -> bool:
    """Both cancel-pending carriers in ONE predicate — fail-soft.

    The durable intent projection is the live authority; the legacy
    ``cancel_requested`` STATUS latch covers pre-redesign result files that boot
    migration has not converted yet. Steering-refusal call sites must consult
    both, or a task wedged in the old shape still accepts new owner messages
    while the supervisor is tearing it down. ``also_intent_for`` adds a running retry's intent
    from the same projection read (boot migration gives any legacy latch its intent).
    """
    return _pending_cancel(drive_root, task_id, strict=strict, propagate_busy=propagate_busy,
                           also_intent_for=also_intent_for) is not None


def _pending_cancel(drive_root: Any, task_id: str, *, strict: bool, propagate_busy: bool,
                    also_intent_for: str = "") -> Optional[Dict[str, Any]]:
    """``cancel_pending``'s one read: the active intent row, ``{}`` for the legacy latch alone, None for neither."""
    from ouroboros.store import StoreBusy

    try:
        if also_intent_for:
            intents = active_intents(drive_root, strict=strict)
            row = intents.get(_valid_task_id(task_id), intents.get(_valid_task_id(also_intent_for)))
        else:
            row = active_intent(drive_root, task_id, strict=strict)
        if row is not None:
            return row
    except Exception:
        if strict:
            raise
        log.debug("cancel-pending intent read failed for %s", task_id, exc_info=True)
    try:
        from ouroboros.task_results import STATUS_CANCEL_REQUESTED, load_task_result, validate_task_id

        if strict:
            result = load_task_result(drive_root, task_id, strict=True) or {}
        else:
            from ouroboros.task_store import task_facts
            tid = validate_task_id(task_id)
            result = task_facts(drive_root, where="task_id=?", params=(tid,)).get(tid, {})
        return {} if str(result.get("status") or "") == STATUS_CANCEL_REQUESTED else None
    except StoreBusy:
        if strict or propagate_busy:
            raise
        return None
    except Exception:
        if strict:
            raise
        log.debug("cancel-pending legacy latch read failed for %s", task_id, exc_info=True)
        return None


def immediate_stop(drive_root: Any, task_id: str) -> Optional[Dict[str, str]]:
    """The own immediate Stop ``immediate_stop_pending`` finds, None for none: from that one read, its intent's
    recorded ``source`` and ``stop_policy`` (``{}`` for the legacy latch alone), which a turn it ends before its body
    records as its origin (``worker_chat_lane.conversation_exception_terminal``): a Restart's is the host's. The exact
    row read decides its own policy, as ``resolve_owner_stop_intent`` would from it; only the legacy latch, which has
    no row, asks that lineage lookup for a graceful cascade keyed by its logical root."""
    row = _pending_cancel(pathlib.Path(drive_root), task_id, strict=False, propagate_busy=True)
    if row is None or (stop_policy(row) == STOP_POLICY_FINALIZE if row else
                       resolve_owner_stop_intent(drive_root, task_id, propagate_busy=True)[1]):
        return None
    return {"source": str(row["source"]), "stop_policy": stop_policy(row)} if row.get("source") else {}


def immediate_stop_pending(drive_root: Any, task_id: str, *, tree_root_id: str = "") -> bool:
    """An owner Stop with no wrap-up governs ``task_id`` now: its own pending cancel (``cancel_pending``) that
    ``resolve_owner_stop_intent`` finds no graceful intent for. With ``tree_root_id`` also an immediate cascade over
    an ancestor (a graceful cascade or a single Stop does not govern a member): the tree root first, then the
    host-written parent chain, one strict row read per hop, read only while such a cascade is open for another
    task. Unknown authority is never "no Stop": an unreadable projection or intent row, an absent, unbindable or
    cyclic lineage link, or a contended store raises."""
    if immediate_stop(drive_root, task_id) is not None:
        return True
    if not tree_root_id:
        return False
    intents, unseen = read_active_intents(drive_root)
    if unseen is None or task_id in unseen:
        raise CancelIntentProjectionCorrupt(f"the cancel intent of {task_id} is unreadable")
    governing = {tid for tid, row in intents.items()
                 if str(row.get("scope") or "") == SCOPE_CASCADE and stop_policy(row) != STOP_POLICY_FINALIZE}
    if not (governing | set(unseen)) - {task_id}:
        return False
    from ouroboros.task_results import load_task_result

    ancestor, current, seen = tree_root_id if tree_root_id != task_id else "", task_id, {task_id}
    while True:
        if ancestor in unseen:
            raise CancelIntentProjectionCorrupt(f"the cancel intent of {ancestor}, above {task_id}, is unreadable")
        if ancestor in governing:
            return True
        row = load_task_result(drive_root, current, strict=True)
        if row is None:
            raise CancelIntentLineageIndeterminate(f"the lineage row of {current} is absent")
        ancestor = current = str(row.get("parent_task_id") or "").strip()
        if not ancestor or ancestor == tree_root_id:
            return False
        if ancestor in seen:
            raise CancelIntentLineageIndeterminate(f"the parent chain of {task_id} returns to {ancestor}")
        seen.add(ancestor)
