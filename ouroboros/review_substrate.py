"""Runs the reviewers of one request side by side: sends, retries, reads the answers and counts the quorum.

This module is the common cognitive primitive for migrated review surfaces and
the contract target for remaining legacy immune-system reviews. Slot identity is
separate from model identity, so duplicate model IDs are valid independent
reviewer slots.
"""

from __future__ import annotations

from ouroboros.config import runtime_setting
from ouroboros.model_wait import monotonic_now

from dataclasses import asdict, replace
import copy
import logging
import pathlib
import time
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("review_substrate")

from ouroboros.llm import LLMClient
from ouroboros.observability import new_call_id, persist_call, read_call_payload, redact_projection  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
from ouroboros.provider_models import provider_for_model  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
from ouroboros.review_execution_projection import (
    MAX_PROJECTED_ACTOR_FINDINGS, projected_finding_row,  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
    review_executions_from_actor_usage,  # noqa: F401 -- facade import surface; leaves read it through the call-time handle
)
# Everything below the seam. Re-exported here because the substrate is the
# historical import site for the api_chat prompt renderers; `review_execution`
# owns them now and must never import this module back.
from ouroboros.review_execution import (  # noqa: F401  (compat re-exports)
    AgentSessionReviewExecutor,
    ApiChatReviewExecutor,
    ReviewAssignment,
    ReviewAttemptResult,
    ReviewRouteKind,
    ReviewRouteUnavailable,
    ReviewSlotExecutor,
    delivery_retrieves,
    _execute_slot_attempt,
    _messages_char_count,
    _review_route_executor,
    assert_cache_breakpoint_cap,
)
from ouroboros.review_custody import (
    _ReviewAttemptHistory, _review_exception_projection,
    review_retry_cancelled, finalize_review_actor,
)
from ouroboros.triad_review import emit_review_run_errors
from ouroboros.usage_accounting import (
    PhysicalAttemptLimitExceeded,
    UsageAccountingError,
    UsageScope,
    current_usage_scope,
    last_physical_attempt_capture,
    usage_scope,
)
from ouroboros.utils import sanitize_tool_result_for_log
from ouroboros.utils import truncate_review_artifact  # noqa: F401 -- facade: review_verdict reads this at call time
from ouroboros._outcome_receipts import disclosed_list_projection  # noqa: F401 -- facade import surface; leaves read it through the call-time handle


class _CustodyUsageContext:
    """Forward custody state; the route owns the physical paid stamp.

    Refusals stay $0, sessions stamp at START_REQUESTED and API calls at
    durable dispatch. Exposing that stamp again would invoke it twice.
    """

    def __init__(self, target: Any) -> None:
        object.__setattr__(self, "_target", target)

    @property
    def _review_paid_stamp(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_target"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_target"), name, value)


def review_repo_dirs_for(ctx: Any, *, task_folder_first: bool = False) -> tuple[pathlib.Path, pathlib.Path]:
    """Return validated ``(governance, subject)`` roots for plan/scope review. ``task_folder_first``
    (``plan_ask.planning_roots``) puts a task's explicit workspace or room folder ahead of a bound candidate;
    an unavailable room is then refused, never replaced."""
    from ouroboros.tool_access import project_room_lens_dir
    from ouroboros.tools.registry import active_repo_dir_for

    workspace_raw = getattr(ctx, "workspace_root", None)
    workspace = pathlib.Path(workspace_raw) if isinstance(workspace_raw, (str, pathlib.Path)) else None
    if workspace is not None and not str(getattr(ctx, "workspace_mode", "") or "").strip():
        raise ValueError("workspace_root is set without workspace_mode")
    # A bound body candidate is the SUBJECT; the adopted (serving) body stays the governance.
    system_raw = getattr(ctx, "serving_repo_dir", None) or getattr(ctx, "system_repo_dir", None)
    system = pathlib.Path(system_raw) if isinstance(system_raw, (str, pathlib.Path)) else None
    governance = (system or pathlib.Path(getattr(ctx, "repo_dir"))).resolve(strict=False)
    from ouroboros import body_candidate

    # The bound candidate is what the context authors and commits, so it is the subject here
    # unless the caller keeps the task's own folder first (its checkout is then not required).
    own_folder = task_folder_first and (workspace is not None or project_room_lens_dir(ctx) is not None)
    subject_raw = body_candidate.descriptor(ctx).get("path") if body_candidate.is_bound(ctx) and not own_folder else None
    subject = pathlib.Path(subject_raw or active_repo_dir_for(ctx)).resolve(strict=False)
    if not governance.is_dir() or not subject.is_dir():
        raise ValueError(f"unavailable governance/subject root: {governance} / {subject}")
    return governance, subject


# Shared tier vocabulary for the facade and its projection leaves.
from ouroboros.outcomes import OUTCOME_TIER_BEST_EFFORT, OUTCOME_TIER_BLOCKED, OUTCOME_TIER_SOLVED  # noqa: F401 -- facade import surface; leaves read it through the call-time handle


# Historical dispatch names remain re-exported for existing consumers.
from ouroboros.review_dispatch import (  # noqa: E402,F401 — re-exports
    PLAN_SLOT_ID_PREFIX,
    ReviewPaidStamp,
    SCOPE_SLOT_ID_PREFIX,
    SLOT_ID_PREFIX,
    slot_id_for_row,
    stamp_review_paid_on_dispatch,
)


# triad_delivery_slots() (the pool under its historical name) lives in reviewer_slot_config (altitude, P7);
# re-exported for its historical callers and their tests here.
from ouroboros.reviewer_slot_config import triad_delivery_slots  # noqa: F401,E402


def review_usage_category(surface: str) -> str:
    """The usage-scope category every send of a review surface is attributed
    under — the key the ledger's cache split and the root telemetry's
    reservation identities carry, so the commit gate's admission names the
    same scope the substrate sends under."""
    return f"{surface}_review"


def build_review_usage_scope(
    usage_ctx: Any,
    *,
    drive_root: Any,
    task_id: str = "",
    root_task_id: str = "",
    parent_task_id: str = "",
    surface: str = "",
    source: str = "review_substrate",
    continuing: bool = False,
    review_meta: Optional[Dict[str, Any]] = None,
    review_wave_id: str = "",
) -> UsageScope:
    """Resolve the usage scope a review wave or explicit continuation charges under.

    The caps and producer origin travel with their root (``usage_accounting._merge_scope``), not with the new
    review category. A selected continuation is charged to its recorded payer, never the deciding root's
    caps or group or today's default cap.
    """
    base_scope = current_usage_scope() or UsageScope()
    usage_meta = getattr(usage_ctx, "task_metadata", {}) if usage_ctx is not None else {}
    if not isinstance(usage_meta, dict):
        usage_meta = {}
    meta = review_meta if isinstance(review_meta, dict) else {}
    task_id = str(task_id or base_scope.task_id or "")
    explicit_payer = bool(root_task_id)
    root_task_id = str(root_task_id or usage_meta.get("root_task_id") or base_scope.root_task_id or task_id)
    bound_root = str(base_scope.root_task_id or base_scope.task_id or "")
    own_caps = bound_root == root_task_id or not (bound_root or continuing)
    parent = (str(parent_task_id or "") if explicit_payer
              else str(parent_task_id or usage_meta.get("parent_task_id") or base_scope.parent_task_id or ""))
    budget_root = drive_root if explicit_payer and not own_caps else (
        usage_meta.get("budget_drive_root")
        or getattr(usage_ctx, "budget_drive_root", "")
        or base_scope.drive_root
        or drive_root
    )
    # A caller's own cap passes through with its source and revision; none is copied from the settings, so a wave's
    # every reservation resolves the live total budget (``usage_accounting._global_limit``), a raise included.
    if own_caps and (base_scope.root_limit_source or base_scope.root_limit_usd is not None):
        root_limit = base_scope.root_limit_usd
    elif not own_caps or continuing:
        root_limit = None
    else:
        try:
            configured_root_limit = float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0)
            root_limit = configured_root_limit if configured_root_limit > 0 else None
        except (TypeError, ValueError):
            root_limit = None
    return UsageScope(
        drive_root=budget_root,
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=parent,
        category=review_usage_category(surface),
        source=source,
        non_task_operation=not bool(
            (base_scope.task_id and not base_scope.non_task_operation)
            or ((getattr(usage_ctx, "task_id", "") or (continuing and task_id))
                and getattr(usage_ctx, "task_lifecycle_bound", None) is not False)
        ),
        review_skill=str(meta.get("review_skill") or base_scope.review_skill or ""),
        review_wave_id=review_wave_id,
        cache_wave=str(meta.get("review_wave_id") or base_scope.cache_wave or ""),
        global_limit_usd=base_scope.global_limit_usd,
        global_limit_source=base_scope.global_limit_source,
        global_limit_revision=base_scope.global_limit_revision,
        root_limit_usd=root_limit,
        consciousness_cause=base_scope.consciousness_cause if own_caps else "",
        root_cost_ceiling_usd=base_scope.root_cost_ceiling_usd if own_caps else None,
        # A reviewer spends from its task's whole-work group, the original root's included.
        **({key: getattr(base_scope, key) for key in ("billing_group_id", "billing_group_limit_usd",
            "billing_group_limit_source", "billing_group_limit_revision", "root_limit_source",
            "root_limit_revision")} if own_caps else {}),
    )


def continuation_payer_scope(
    usage_ctx: Any,
    custody: Any,
    *,
    task_id: str,
    root_task_id: str = "",
    decision: Optional[Dict[str, Any]] = None,
    surface: str = "",
) -> UsageScope:
    """Resolve the original payer's usage scope for one explicit continuation choice or START."""
    from ouroboros.delegate_invocation import invocation_record

    entry = decision or {}
    source = (invocation_record(custody, str(entry.get("predecessor_invocation_id") or ""))
              or invocation_record(custody, str(entry.get("origin_invocation_id") or "")) or {})
    payer_task = str(source.get("task_id") or task_id or "")
    payer_root = str(source.get("root_task_id") or root_task_id or payer_task)
    return build_review_usage_scope(
        usage_ctx,
        drive_root=custody,
        task_id=payer_task,
        root_task_id=payer_root,
        parent_task_id=str(source.get("parent_task_id") or ""),
        surface=surface,
        source="review_continuation",
        continuing=True,
    )


def admit_continuation_starts(
    ctx: Any,
    custody: Any,
    *,
    task_id: str,
    root_task_id: str = "",
    starts: List[tuple],
) -> Optional[Dict[str, Any]]:
    """Run ``review_wave_budget_gate`` for each original payer AND (when active) the deciding author's own ambient
    scope before choice or START projection, without cross-comparing one task's spend against another's limit."""
    from ouroboros.tools.review_helpers import review_wave_budget_gate

    if not starts:
        return None

    def _gate(group: List[tuple]) -> Optional[Dict[str, Any]]:
        # Only a session seat continues (``review_continuation``): it rides the subscription, counted as a session seat
        # as every review wave counts one (``usage_admission.review_slot_wave_fields``), never priced as an API model.
        return review_wave_budget_gate(
            ctx, surface=str(group[0][1]["surface"]), models=[], prompt_chars=[], session_slots=len(group),
            extra={"continuation": True, "seats": [seat for seat, *_rest in group]},
        )

    by_payer: Dict[tuple, tuple] = {}
    for item in starts:
        decision = item[1]
        scope = continuation_payer_scope(
            ctx, custody, task_id=task_id, root_task_id=root_task_id,
            decision=decision, surface=str(decision.get("surface") or ""),
        )
        key = (scope.task_id, scope.root_task_id, scope.parent_task_id)
        by_payer.setdefault(key, (scope, []))[1].append(item)
    ambient = current_usage_scope()
    if ambient is not None and ambient.root_task_id:
        ambient_root = str(ambient.root_task_id)
        if any(scope.root_task_id != ambient_root for scope, _group in by_payer.values()):
            admission = _gate(starts)
            if admission is not None:
                return admission
    for scope, group in by_payer.values():
        with usage_scope(scope):
            admission = _gate(group)
        if admission is not None:
            return admission
    return None


class ReviewCoordinator:
    def __init__(
        self,
        *,
        llm: LLMClient | None = None,
        drive_root: pathlib.Path | None = None,
        usage_ctx: Any = None,
    ):
        self.llm = llm or LLMClient()
        if drive_root is not None:
            self.drive_root = pathlib.Path(drive_root)
        else:
            # ISO-DRIP: the default is the ABSOLUTE config SSOT, never the old
            # cwd-relative "../data" — with any cwd under a repo/ that spelling
            # names the LIVE data root's sibling, so default-constructed
            # coordinators dripped synthetic review records into live
            # observability (and on trees with the absolute-root guard they
            # silently LOST the records instead: persist_call refuses relative
            # roots and the coordinator swallows it into empty refs). Same
            # resolution order the review surfaces already use
            # (review_drive_root: ctx → DATA_DIR); read late off the module so
            # test isolation and runtime rebinding are honored.
            from ouroboros import config

            self.drive_root = pathlib.Path(config.DATA_DIR)
        self.usage_ctx = usage_ctx
        # This call's own ledger (``review_price.note_send``), held now with its stamp: a worker admitted later, after
        # mail released its author or an identical reissue installed another, still notes into this call's.
        self._continuation_sends = getattr(self.usage_ctx, "_review_continuation_sends", None)
        stamp = getattr(usage_ctx, "_review_paid_stamp", None)
        self._review_paid_stamp = (stamp if isinstance(stamp, ReviewPaidStamp) or not callable(stamp)
                                   else ReviewPaidStamp(stamp, fail_closed=bool(getattr(stamp, "fail_closed", False))))

    def run(self, request: ReviewRequest, slots: List[ReviewSlot], *,
            bind_pending_invocation: Callable[[str, str, str, bool], None] | None = None,
            reserved_operations: Dict[str, str] | None = None) -> ReviewRunResult:
        from ouroboros.review_wave import return_review_call, review_call

        # A panel is prepared once for all its seats. A direct caller has no outer panel.
        inputs = dict(bind_pending_invocation=bind_pending_invocation, reserved_operations=reserved_operations)
        if self.usage_ctx is None or hasattr(self.usage_ctx, "_review_author"):
            return self._run_impl(request, slots, **inputs)
        producer = copy.copy(self)
        producer.usage_ctx = review_call(self.usage_ctx)
        result = None
        try:
            result = producer._run_impl(request, slots, **inputs)
            return result
        finally:
            return_review_call(self.usage_ctx, producer.usage_ctx, result.actors if result else ())

    def _run_impl(self, request: ReviewRequest, slots: List[ReviewSlot], *,
                  bind_pending_invocation=None, reserved_operations=None) -> ReviewRunResult:
        from ouroboros.review_records import apply_review_model_override
        from ouroboros.model_wait import current_model_wait

        waiter = current_model_wait()
        if waiter and not request.reconcile_only:
            slots = [apply_review_model_override(slot, waiter.overrides) for slot in slots]
        if not slots:
            return ReviewRunResult(
                request=asdict(request),
                actors=[],
                parsed_findings=[],
                aggregate_signal="DEGRADED",
                degraded=True,
                degraded_reasons=["no_review_slots"],
                panel_id=_review_panel_id(request, []),
            )

        if not request.reconcile_only and not request.checking_source:
            from ouroboros.review_checking import wave_checking_source
            request.checking_source = wave_checking_source(
                request.session_root, slots, data_root=self._custody_drive_root(),
                plan_reading=request.surface == "plan_review")
            if request.surface == "plan_review" and request.checking_source and request.policy.get("plan_attachment_sources"):
                request.checking_source["plan_attachment_sources"] = request.policy["plan_attachment_sources"]

        base_scope = current_usage_scope() or UsageScope()
        usage_meta = (
            getattr(self.usage_ctx, "task_metadata", {})
            if self.usage_ctx is not None
            else {}
        )
        if not isinstance(usage_meta, dict):
            usage_meta = {}
        if not str(getattr(request, "deadline_at", "") or "").strip():
            inherited_deadline = str(usage_meta.get("deadline_at") or "").strip()
            if inherited_deadline:
                request.deadline_at = inherited_deadline
        if getattr(request, "task_attempt", None) in (None, ""):
            request.task_attempt = getattr(self.usage_ctx, "task_attempt", None)
        task_id = str(request.task_id or base_scope.task_id or "")
        review_meta = request.usage_attribution if isinstance(request.usage_attribution, dict) else {}
        review_usage_scope = build_review_usage_scope(
            self.usage_ctx,
            drive_root=self.drive_root,
            task_id=task_id,
            surface=request.reporting_surface,
            continuing=bool(getattr(self.usage_ctx, "_review_receptive_continuation", False)),
            review_meta=review_meta,
            review_wave_id=resolve_review_wave(request, review_meta, base_scope.review_wave_id),
        )
        root_task_id = review_usage_scope.root_task_id

        from ouroboros.delegate_registration_policy import current_operator_review_root, operator_review_scope
        from ouroboros.review_custody import run_custodied_review_slots
        from ouroboros.review_dispatch import review_reconciliation_identity

        operator_root = current_operator_review_root()
        request.reconciliation_identity = review_reconciliation_identity(
            request, slots, root_task_id=root_task_id,
            contract=getattr(self.usage_ctx, "_current_review_contract_fingerprint", ""))

        def _run_slot_with_usage(
            slot: ReviewSlot,
            operation_id: str,
            retry_state: Dict[str, Any],
            deadline: float,
            checkpoint: Any,
        ) -> ReviewActorRecord:
            # Timing and worker lifetime belong to review_custody. This inner
            # scope preserves the landed per-row Skill Review attribution on
            # delegated start, recovery and settlement rows.
            if bind_pending_invocation is not None:
                # The caller's callback belongs to this wave, not to the shared ToolContext.
                def checkpoint(token: str) -> None:
                    # The physical worker holds the exact prepared start. Carry the page with the
                    # token into the same checkpoint, without a second, fallible custody read.
                    bind_pending_invocation(slot.slot_id, operation_id, token, retry_state.pop("paged_invocation", None) == token)
            with usage_scope(replace(review_usage_scope, review_slot_id=slot.slot_id)), operator_review_scope(operator_root):
                return self._run_slot(
                    request,
                    slot,
                    operation_id=operation_id,
                    retry_state=retry_state,
                    logical_deadline_monotonic=deadline,
                    **(
                        {"pending_invocation_checkpoint": checkpoint}
                        if checkpoint is not None
                        else {}
                    ),
                )

        route_owned_stamp_surface = request.surface in {
            "multi_model_review",
            "scope_review",
            "plan_review",
            "skill_review",
        }
        route_owned_executor = (
            str(getattr(getattr(self._run_slot, "__func__", None), "__module__", ""))
            == __name__
        )
        custody_usage_ctx = (
            _CustodyUsageContext(self.usage_ctx)
            if (
                self.usage_ctx is not None
                and callable(self._review_paid_stamp)
                and route_owned_stamp_surface
                and route_owned_executor
            )
            else self.usage_ctx
        )
        # Only a rejoin has a prior START. Plan carries its own record on the request.
        record_id = self._rejoined_record_id(request)
        if (not request.reconcile_only and request.retry_key
                and request.retry_key == getattr(self.usage_ctx, "_current_review_retry_key", "")):
            record_id = getattr(self.usage_ctx, "_current_review_record_id", "")
        actors = run_custodied_review_slots(
            request=request, slots=slots,
            usage_ctx=custody_usage_ctx, reserved_operations=reserved_operations,
            task_id=task_id,
            usage_meta=usage_meta,
            review_usage_scope=review_usage_scope,
            run_slot=_run_slot_with_usage,
            settle_actor=lambda slot, actor: self._settle_actor(request, slot, actor, record_id=record_id),
            error_actor=lambda slot, error, operation_id="", operation_state="settled": self._error_actor(
                request, slot, error, operation_id=operation_id,
                operation_state=operation_state,
            ),
        )
        slot_order = {slot.slot_id: idx for idx, slot in enumerate(slots)}
        slots_by_id = {slot.slot_id: slot for slot in slots}
        actors.sort(key=lambda actor: slot_order.get(actor.slot_id, len(slot_order)))
        from ouroboros.review_seat_outcome import aggregate_outcomes

        for actor in actors:
            self._settle_actor(request, slots_by_id[actor.slot_id], actor, producer=False, record_id=record_id)
        aggregate = aggregate_outcomes(request, slots, actors)
        return ReviewRunResult(
            request=asdict(request),
            actors=[asdict(actor) for actor in actors],
            **aggregate,
            panel_id=_review_panel_id(request, actors),
            slot_roster=[asdict(slot) for slot in slots],
        )

    def _custody_drive_root(self) -> pathlib.Path:
        """Return the delegated slot's canonical custody root."""
        ctx = self.usage_ctx
        if ctx is not None and getattr(ctx, "drive_root", None):
            try:
                from ouroboros.delegate_custody import custody_root

                return custody_root(ctx)
            except Exception:
                log.debug("custody root resolution failed; using coordinator drive", exc_info=True)
        return self.drive_root

    def _error_actor(
        self,
        request: ReviewRequest,
        slot: ReviewSlot,
        error: str,
        *,
        operation_id: str = "",
        operation_state: str = "settled",
        prompt_ref: Dict[str, Any] | None = None,
    ) -> ReviewActorRecord:
        actor_status = "not_dispatched" if operation_state == "not_dispatched" else "error"
        call_id = new_call_id(f"review_{request.surface}_{slot.slot_id}_error")
        base_call_type = request.call_type or f"{request.surface}_review"
        from ouroboros.review_dispatch import review_operation_binding
        binding = review_operation_binding(request, slot, str(operation_id or call_id))
        assignment = ReviewAssignment(
            request=request, slot=slot, call_id=call_id, call_type=base_call_type,
            custody_root=self._custody_drive_root(),
        )
        # Best-effort failure evidence uses the route's own projection; a
        # refusal here must degrade the record, never re-raise.
        try:
            prompt_projection = _review_route_executor(assignment, llm=self.llm).prompt_payload()
        except Exception:
            prompt_projection = {}
        response_ref: Dict[str, Any] = {}
        if prompt_ref is None and operation_id:
            from ouroboros.observability import read_call_payload
            try:
                prompt_ref = read_call_payload(self._custody_drive_root(), task_id=request.task_id or "review",
                                               call_id=f"{operation_id}_prompt")[2]
            except (OSError, ValueError):
                pass  # No retained assignment: disclose only the synthetic failure prompt.
        if prompt_ref is None:
            prompt_ref = {}
            try:
                prompt_ref = persist_call(
                    self.drive_root,
                    task_id=request.task_id or "review",
                    call_id=f"{call_id}_prompt",
                    call_type=f"{base_call_type}_prompt",
                    payload={"request": asdict(request), "slot": asdict(slot), **prompt_projection},
                    manifest={"surface": request.surface, "slot_id": slot.slot_id, "model": slot.model, "synthetic": True},
                )
            except Exception:
                prompt_ref = {}
        try:
            response_ref = persist_call(
                self.drive_root,
                task_id=request.task_id or "review",
                call_id=f"{call_id}_error",
                call_type=f"{base_call_type}_error",
                payload={"error": sanitize_tool_result_for_log(error)},
                manifest={"surface": request.surface, "slot_id": slot.slot_id, "model": slot.model, "status": actor_status, "synthetic": True},
            )
        except Exception:
            response_ref = {}
        return ReviewActorRecord(
            slot_id=slot.slot_id,
            model=slot.model,
            status=actor_status,
            error=sanitize_tool_result_for_log(error),
            prompt_ref=prompt_ref,
            response_ref=response_ref,
            operation_id=str(operation_id or ""),
            operation_state=str(operation_state or "settled"),
            late_result_pending=str(operation_state or "") in {"in_flight", "custody_lost"},
            recovery_binding=binding,
        )

    def _rejoined_record_id(self, request: ReviewRequest) -> str:
        attempt = getattr(self.usage_ctx, "_pending_review_attempt", None)
        return getattr(attempt, "review_record_id", "") if request.reconcile_only and (
            getattr(attempt, "task_id", None), getattr(attempt, "review_retry_key", None)
        ) == (request.task_id, request.retry_key) else ""

    def _run_slot(
        self,
        request: ReviewRequest,
        slot: ReviewSlot,
        *,
        operation_id: str = "",
        retry_state: Optional[Dict[str, Any]] = None,
        logical_deadline_monotonic: Optional[float] = None,
        pending_invocation_checkpoint: Any = None,
    ) -> ReviewActorRecord:
        call_id = str(operation_id or new_call_id(f"review_{request.surface}_{slot.slot_id}"))
        base_call_type = request.call_type or f"{request.surface}_review"
        from ouroboros.review_dispatch import review_operation_binding
        binding = review_operation_binding(request, slot, str(operation_id or call_id))
        assignment = ReviewAssignment(
            request=request, slot=slot, call_id=call_id, call_type=base_call_type,
            custody_root=self._custody_drive_root(),
            dispatch_stamp=self._review_paid_stamp,
            review_record_id=self._rejoined_record_id(request),
        )
        executor = _review_route_executor(assignment, llm=self.llm)
        from ouroboros.review_seat_outcome import answer_received

        executor.answer_observer = lambda: answer_received(self.usage_ctx, request, slot)
        executor.progress_observer = getattr(self.usage_ctx, "emit_progress_fn", None)
        executor.usage_observer = lambda usage: self._emit_usage(request, slot, usage, prompt_chars=executor.prompt_chars())
        executor._logical_deadline_monotonic = logical_deadline_monotonic
        executor._first_send_only = bool(getattr(self.usage_ctx, "_review_continuation_first_send_only", False))
        executor._continuation_sends = self._continuation_sends  # this call's, held since its coordinator began
        executor._retry_cancelled = lambda: review_retry_cancelled(self.usage_ctx)  # the stop fence of any resend it makes itself
        # The physical session and the logical waiter must share this exact
        # mutable cell.  A fresh cell is normally empty, so ``state or {}``
        # would silently replace it and hide a just-started invocation from a
        # timeout actor.
        executor.restore_custody(
            retry_state if retry_state is not None else {}
        )
        invocation = {"id": str((retry_state or {}).get("pending_invocation_id") or "")}
        def checkpoint(invocation_id):
            invocation["id"] = str(invocation_id)
            if callable(pending_invocation_checkpoint):
                pending_invocation_checkpoint(invocation_id)
        executor.set_pending_invocation_checkpoint(checkpoint)
        from ouroboros.review_session_custody import exact_recovery_join
        exact_recovery = exact_recovery_join(executor, self._custody_drive_root(), retry_state, operation_id, slot,
                                             replay=request.reconcile_only)
        prompt_projection = executor.prompt_payload()
        prompt_ref: Dict[str, Any] = {}
        response_ref: Dict[str, Any] = {}
        start = time.time()
        attempt_history = _ReviewAttemptHistory(incoming_capture=last_physical_attempt_capture())
        prompt_write: Optional[Dict[str, Any]] = None
        try:
            # A collector must not replace the original immutable prompt with
            # today's reconstruction or a redacted projection of the raw request.
            if exact_recovery:
                prompt_ref = read_call_payload(self._custody_drive_root(), task_id=request.task_id or "review",
                                               call_id=f"{call_id}_prompt")[2]
            else:
                prompt_write = {
                    "call_type": f"{base_call_type}_prompt",
                    "payload": {"request": asdict(request), "slot": asdict(slot), **prompt_projection},
                    "manifest": {"surface": request.surface, "slot_id": slot.slot_id, "model": slot.model,
                                 "review_operation_binding": binding},
                }
                prompt_ref = persist_call(self._custody_drive_root(), task_id=request.task_id or "review",
                                          call_id=f"{call_id}_prompt", **prompt_write)
                prompt_write = None
        except Exception:
            prompt_ref = {}
            # Its first write failed: these exact pre-send words are saved before the outcome counts as saved.
            prompt_write = copy.deepcopy(prompt_write) if prompt_write else None
        owner_deadline = str(getattr(request, "deadline_at", "") or "")
        from ouroboros.config import get_finalization_grace_sec
        from ouroboros.deadline_utils import owner_deadline_exhausted
        # An exact delegated recovery has already crossed the paid boundary and
        # carries both the durable invocation token and its operation id.  It is
        # a settlement join, not a fresh dispatch, so the small custody window
        # selected by ``run_custodied_review_slots`` must remain usable after the
        # owner deadline.  The executor still validates the token and refuses a
        # missing/mismatched durable record before any new POST.
        if not exact_recovery and owner_deadline_exhausted(
            deadline_at=owner_deadline, reserve_sec=get_finalization_grace_sec(),
        ):
            return self._error_actor(
                request,
                slot,
                "Owner deadline exhausted before physical review dispatch",
                operation_id=call_id,
                operation_state="not_dispatched",
                prompt_ref=prompt_ref,
            )
        try:
            p3_actor = request.surface in {"multi_model_review", "scope_review"}
            actor_attempts = 2 if p3_actor else 1
            # P3 PACKET rows share one two-send rail: one transport/empty retry;
            # a retrieving row (native episode, agent session) carries no send
            # count — its executor canonicalizes its own answer.
            from ouroboros.review_native_episode import native_or_packet_attempt_rail

            attempt_rail = native_or_packet_attempt_rail(slot, p3_actor)
            with attempt_rail:
                _last_msg, _last_usage, _last_text, _has_prior = None, None, "", False
                for actor_attempt in range(actor_attempts):
                    if actor_attempt and review_retry_cancelled(self.usage_ctx):
                        # Every retry shape (transport and empty output)
                        # shares this durable stop fence. The
                        # first response remains the forensic answer; no new
                        # paid physical attempt is authorized after cancel.
                        if _has_prior:
                            msg, usage, raw_text = _last_msg, _last_usage, _last_text
                            break
                        raise UsageAccountingError(
                            "review retry cancelled before physical dispatch"
                        )
                    if (
                        actor_attempt and logical_deadline_monotonic is not None
                        and monotonic_now() >= logical_deadline_monotonic
                    ):
                        if _has_prior:
                            msg, usage, raw_text = _last_msg, _last_usage, _last_text
                            break
                        raise TimeoutError("Review logical deadline expired before retry dispatch")
                    try:
                        # One seam; a null provider message is an empty actor.
                        attempt = _execute_slot_attempt(
                            assignment, llm=self.llm, executor=executor,
                        )
                        msg, usage, raw_text = attempt.message, attempt.usage, attempt.raw_text
                        attempt_history.observe()
                    except UsageAccountingError as exc:
                        attempt_history.observe(exc)
                        if isinstance(exc, PhysicalAttemptLimitExceeded):
                            # The rail raises only after its maximum claims have
                            # already succeeded; the current reservation is the
                            # released, unpaid one and must not erase those sends.
                            attempt_history.dispatched = True
                        # Budget/ledger/rail failures never trigger another send;
                        # retain a prior response, including an empty response,
                        # as forensic evidence.
                        if _has_prior:
                            msg, usage, raw_text = _last_msg, _last_usage, _last_text
                            break
                        raise
                    except Exception as exc:
                        attempt_history.observe(exc)
                        from ouroboros.review_custody import retryable_review_exception
                        if not retryable_review_exception(exc, self.usage_ctx, attempt_history):
                            raise
                        if actor_attempt + 1 < actor_attempts:
                            if (
                                logical_deadline_monotonic is not None
                                and monotonic_now() >= logical_deadline_monotonic
                            ):
                                raise
                            continue
                        if _has_prior:
                            # The empty-answer RESEND failed (transport, timeout): keep
                            # the first answer, including an empty response, as forensics.
                            msg, usage, raw_text = _last_msg, _last_usage, _last_text
                            break
                        raise
                    _last_msg, _last_usage, _last_text, _has_prior = msg, usage, raw_text, True
                    if raw_text.strip() or (usage or {}).get("earlier_answer_read_pending"):
                        break
                    if actor_attempt + 1 >= actor_attempts:
                        break
            if raw_text.strip() and not slot.retrieves:
                executor.answer_observer()
            if isinstance(executor, ReviewSlotExecutor):
                usage = executor.attempt_costs.project(usage or {})
            actor = ReviewActorRecord(
                slot_id=slot.slot_id, model=slot.model,
                status="ok" if raw_text.strip() else "empty", raw_text=raw_text,
                usage=usage, prompt_ref=prompt_ref,
                duration_sec=round(time.time() - start, 3),
                recovery_binding={**binding, "pending_invocation_id": invocation["id"]},
            )
            finalize_review_actor(actor, operation_id=call_id)
            self._finalize_outcome(request, slot, actor)
            self._save_held_prompt(request, slot, actor, prompt_write)
            actor.response_ref = self._persist_producer_outcome(
                request, actor, call_id, base_call_type, {"message": msg, "usage": usage})
            self._try_release_session(actor)
            return self._unvoted(actor, msg)
        except Exception as exc:
            from ouroboros.review_session_usage import claim_failure_details
            # Preserve the complete safe cause before any presentation bound.
            # A measurement after a long engine sentence must remain recoverable.
            error_msg = sanitize_tool_result_for_log(str(exc))
            (
                failure_custody, _capture_state, http_status,
                operation_state, failure_code,
            ) = _review_exception_projection(
                exc, executor.failure_custody(), attempt_history, retry_state,
            )
            if isinstance(executor, ReviewSlotExecutor):
                failure_custody = executor.attempt_costs.project(failure_custody, failed=True)
            if request.surface == "plan_review":
                from ouroboros.delegate_invocation import QUEUED_WITHOUT_RUN_ID
                from ouroboros.review_continuation import PREFIX
                from ouroboros.review_session_usage import START_UNBOUND

                claim_fate = failure_custody.get("engine_claim")
                unbound_return = (operation_state == "settled" and not claim_fate) or (
                    operation_state == "in_flight" and claim_fate in {"unknown", "accepted"}) or (
                    operation_state == "custody_lost" and failure_code == QUEUED_WITHOUT_RUN_ID)
                if (unbound_return and call_id.startswith(PREFIX)
                        and getattr(exc, "delegated_start_attempted", False)
                        and invocation["id"] and invocation["id"] == failure_custody.get("pending_invocation_id")
                        and not failure_custody.get("delegated_run_id")):
                    # The sender returned without a run binding. Plan can reconcile this same start.
                    failure_custody.update(custody_state=START_UNBOUND, delegated_start_attempted=True)
                elif (operation_state == "in_flight" and isinstance(exc, ReviewRouteUnavailable) and exc.held_before_send
                        and not (getattr(exc, "delegated_start_attempted", False) or failure_custody.get("engine_claim"))):
                    failure_custody["held_before_send"] = True
            actor = ReviewActorRecord(
                slot_id=slot.slot_id,
                model=slot.model,
                status="error",
                error=sanitize_tool_result_for_log(error_msg),
                transport_status=_transport_error_status(
                    exc, failure_phase=str(failure_custody.get("review_failure_phase") or "")),
                failure_code=failure_code,
                reset_at=str(getattr(exc, "reset_at", "") or ""),
                reported_cause=str(getattr(exc, "reported_cause", "") or ""),
                failure_details={**redact_projection(getattr(exc, "failure_details", {}) or {}).value,
                                 **claim_failure_details(failure_custody)},
                http_status=http_status if isinstance(http_status, int) and http_status else None,
                usage=failure_custody,
                prompt_ref=prompt_ref,
                response_ref=response_ref,
                duration_sec=round(time.time() - start, 3),
                operation_state=operation_state,
                recovery_binding={**binding, "pending_invocation_id": invocation["id"]},
            )
            finalize_review_actor(actor, operation_id=call_id)
            self._finalize_outcome(request, slot, actor)
            # A stopped session's whole output is retained evidence (``session_transcript``), never a verdict; so is
            # a final read whole before its verdict failed (``unjudged_answer``: no other place keeps those words).
            # A gap a later read may still fill keeps that read owed (``retry``); the seat stays failed, voting nothing.
            partial = {key: value for key, value in (("session_transcript", getattr(exc, "review_partial_output", "")),
                       ("session_transcript_gap", getattr(exc, "review_partial_output_gap", "")),
                       ("session_transcript_retry", getattr(exc, "review_partial_output_retry", "")),
                       ("unjudged_answer", getattr(executor, "_raw_transcript", ""))) if value}
            self._save_held_prompt(request, slot, actor, prompt_write)
            actor.response_ref = self._persist_producer_outcome(
                request, actor, call_id, base_call_type,
                {"error_type": type(exc).__name__, "error": actor.error, **({"message": {"content": "", **partial}} if partial else {})})
            self._try_release_session(actor)
            return self._unvoted(actor, {"content": "", **partial})

    def _try_release_session(self, actor):
        if actor.response_ref and (run_id := actor.usage.get("delegated_run_id")):
            from ouroboros.delegate_registration_policy import retire_after_review_producer

            retire_after_review_producer(self._custody_drive_root(), run_id, actor.usage.get("settlement"))

    @staticmethod
    def _unvoted(actor, message):
        """Once a seat's outcome is durable, the masked words it kept without voting ride its actor to its room, as cold
        collection and recovery project them (``review_seat_outcome.unvoted_output``); an outcome still to be written
        again (``_settle_actor``) carries none, so they never enter its receipt."""
        if not (actor.outcome and actor.response_ref):
            return actor
        from ouroboros.review_seat_outcome import unvoted_output

        message = getattr(actor, "_producer_payload", {}).get("message", message)
        return unvoted_output(actor, message if isinstance(message, dict) else {})

    def _finalize_outcome(self, request, slot, actor):
        from ouroboros.review_seat_outcome import finalize_seat_outcome

        finalize_seat_outcome(request, slot, actor)
        emit_review_run_errors(self.usage_ctx, request, [actor], drive_root=self.drive_root)

    def _settle_actor(self, request, slot, actor, *, producer=True, record_id=""):
        """Outer worker failures take the same durable path before custody advertises readiness."""
        from ouroboros.review_seat_outcome import ensure_producer_prompt, publish_seat_execution

        complete = bool(actor.outcome and actor.response_ref)
        held_prompt = getattr(actor, "_unsaved_prompt", None)
        self._finalize_outcome(request, slot, actor)
        if producer and (not complete or held_prompt):
            # A saved answer whose prompt is still unsaved is not settled: only the prompt is written
            # (from its pre-send words); a failure here keeps the answer held, never sent again.
            actor.prompt_ref = ensure_producer_prompt(self._custody_drive_root(), request, slot, actor,
                                                      original=held_prompt, write=persist_call)
            actor._unsaved_prompt = None
        if producer and not complete:
            actor.response_ref = self._persist_producer_outcome(
                request, actor, actor.operation_id, request.call_type or f"{request.surface}_review",
                getattr(actor, "_producer_payload", {"message": {"content": actor.raw_text}, "error": actor.error}))
            if not actor.response_ref:
                raise OSError(f"Review producer outcome is not durable: {actor.operation_id}")
            self._try_release_session(actor)
            self._unvoted(actor, actor._producer_payload.get("message"))
        if producer or not actor.late_result_pending:
            publish_seat_execution(request, slot, actor, self.usage_ctx,
                                   fallback_root=self._custody_drive_root(), record_id=record_id)
        else:
            from ouroboros.review_wave import observe_review_execution
            from ouroboros.subagent_metric_events import review_execution
            try:  # a measurement never decides a pending drain
                observe_review_execution(self.usage_ctx, request.surface, slot, actor, record_id)
                review_execution(request, slot, actor, self.usage_ctx, fallback_root=self._custody_drive_root())
            except Exception:
                log.debug("review measurement unavailable", exc_info=True)

    def _save_held_prompt(self, request, slot, actor, prompt_write):
        """Retry a prompt whose first write failed, with its own pre-send words, before its outcome is written."""
        if not prompt_write:
            return
        from ouroboros.review_seat_outcome import ensure_producer_prompt

        actor._unsaved_prompt = prompt_write
        try:
            actor.prompt_ref = ensure_producer_prompt(self._custody_drive_root(), request, slot, actor,
                                                      original=prompt_write, write=persist_call)
            actor._unsaved_prompt = None
        except Exception:
            log.warning("Review %s prompt is still unsaved; its answer waits for it", actor.operation_id, exc_info=True)

    def _persist_producer_outcome(self, request, actor, call_id, call_type, payload):
        """Stamp the completed producer beside its existing full response body."""
        from ouroboros.review_seat_outcome import publish_review_producer

        suffix = "error" if actor.status == "error" else "response"
        try:
            return publish_review_producer(
                persist_call, self._custody_drive_root(), request, actor, call_id, call_type=f"{call_type}_{suffix}", payload=payload,
                manifest={"surface": request.surface, "slot_id": actor.slot_id,
                          "model": actor.model, "producer_complete": True,
                          **({"status": "error"} if actor.status == "error" else {}),
                          "review_operation_binding": actor.recovery_binding},
            )
        except Exception:
            log.warning("Review producer outcome could not be retained: %s", call_id, exc_info=True)
            return {}

    def _emit_usage(
        self,
        request: ReviewRequest,
        slot: ReviewSlot,
        usage: Dict[str, Any],
        *,
        prompt_chars: int = 0,
    ) -> None:
        if self.usage_ctx is None:
            return
        try:
            from ouroboros.tools.review_helpers import emit_review_usage

            session = bool(usage.get("delegated_run_started") or usage.get("delegated_run_id"))
            # One attempt's own fact states a model it does not know as an explicit ``None``
            # (``delegate_custody_usage._receipt_route``) and stays unlabelled; a missing key or
            # empty text is an ordinary reply's, which keeps its seat's label.
            unknown = "resolved_model" in usage and usage["resolved_model"] is None
            emit_review_usage(
                self.usage_ctx,
                # A session row names its OBSERVED model or none: the seat's requested route
                # label rides the ``claudexor`` receipt, never this field (#1578).
                model=str(usage.get("resolved_model") or ("" if session or unknown else slot.model)),
                provider=str(usage.get("provider") or ""), usage=usage,
                source=f"review_substrate:{request.surface}",
                prompt_chars=prompt_chars,
                extra={"surface": request.surface, "slot_id": slot.slot_id},
            )
        except Exception:
            pass


def run_review_request(
    request: ReviewRequest,
    *,
    slots: List[ReviewSlot],
    drive_root: pathlib.Path | None = None,
    llm: LLMClient | None = None,
    usage_ctx: Any = None,
    bind_pending_invocation: Callable[[str, str, str, bool], None] | None = None,
    reserved_operations: Dict[str, str] | None = None,
) -> ReviewRunResult:
    """Run ONE review wave on ``slots`` — the rows the caller took from the pool
    (``review_pool_slots`` / ``triad_delivery_slots``) or composed for its wave;
    the substrate never picks reviewers itself."""
    coordinator = ReviewCoordinator(llm=llm, drive_root=drive_root, usage_ctx=usage_ctx)
    return coordinator.run(request, slots, bind_pending_invocation=bind_pending_invocation,
                           reserved_operations=reserved_operations)


# v7next F2.3a (D06): moved spans live in their owner leaves; re-exported
# here so this facade stays the single import surface for callers and tests.
from ouroboros.review_records import (  # noqa: E402, F401 -- intentional public re-exports
    HARDNESS_ADVISORY_VISIBLE,
    HARDNESS_HARD_GATE,
    HARDNESS_LABEL_ONLY,
    ReviewActorRecord,
    ReviewRequest,
    ReviewRunResult,
    ReviewSlot,
    TYPED_FAILURE_FACT_KEYS,
    resolve_review_wave,
)

from ouroboros.review_verdict import (  # noqa: E402, F401 -- intentional public re-exports
    DIALOGUE_STATUS_VALUES,
    _TIER_ORDER,
    _contributing_actors,
    aggregate_outcome_tier,
    panel_reason,
)

from ouroboros.review_projection import (  # noqa: E402, F401 -- intentional public re-exports
    _public_review_reason,
    _response_ref_projection,
    _review_actor_projection,
    _review_enforcement_impact,
    _review_panel_id,
    _transport_error_status,
    compact_review_projection,
)
