"""Pre-first-model bootstrap for configured session nannies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from ouroboros.subagent_history import snapshot_handle
from ouroboros.subagent_work_order import work_order_versions


def _with_coordination_context(ctx: Any, raw: str) -> str:
    """Attach one fresh planning snapshot to a startup/recovery receipt."""

    if not raw:
        return raw
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return raw
        from ouroboros.delegate_supervision import coordination_live_context

        payload["coordination_context"] = coordination_live_context(ctx)
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except Exception:
        return raw


# Definite no-start refusal reasons: the leaf provably did not start and no
# custody/run handle can exist, so the child may end unrun and typed at $0
# (charter D2, owner 2026-08-28). Anything OUTSIDE this closed set — custody
# uncertainty, fence states, unknown future codes — stays a model episode:
# a false "spent nothing" terminal over a possibly-live run is the one
# direction this classification must never fail toward (f9356572 B4 in
# spirit; the set errs toward the episode, never toward the terminal).
# LOAD-BEARING COUPLING: "malformed_response"/"daemon_unreachable" can also be
# raised post-POST (a run may be live) — they are safe here ONLY because the
# ClaudexorUnavailable handler in tools/delegate attaches the pending
# invocation handle to every fault after its POST was entered (a 4xx too) that
# does not prove the start unrun (``remote_deadline.start_proven_unrun``),
# and the custody-handle guard below then forces the wake. Refactors of that
# error path must keep every other post-POST refusal carrying a handle.
_DEFINITE_UNRUN_REASONS = frozenset({
    "route_not_in_capability_catalog",
    "route_disabled",
    "engine_rejects_delegated_marker",
    "subscription_window_exhausted",
    "credential_pool_exhausted",
    "daemon_unreachable",
    "protocol_incompatible",
    "engine_too_old",
    "malformed_response",
    "work_order_source_channel_unavailable",
    "work_order_source_channel_unverified",
    "configured_work_order_unavailable",
})

_CUSTODY_HANDLE_KEYS = (
    "run_id", "pending_invocation_id", "pending_invocation_ids",
    "invocation_id", "job_id", "run_dir",
)


def _startup_refusal_definite(payload: Mapping[str, Any]) -> bool:
    """True only for a refusal that provably left no run behind.

    The custody-handle guard always wins: a handle means a run may exist,
    whatever the producer claims. Past it, the PRODUCER's own
    ``definitely_unrun`` verdict (stamped where a start is refused before its
    POST, and where an entered POST is settled as proven to have begun no run:
    ``tools/delegate._settle_failed_start``) is authoritative — the frozenset
    covers the engine-originated reason codes that arrive without the marker."""

    if str(payload.get("status") or "") != "refused":
        return False
    if any(str(payload.get(key) or "").strip() for key in _CUSTODY_HANDLE_KEYS):
        return False
    if payload.get("definitely_unrun") is True:
        return True
    reason = str(payload.get("reason") or "")
    return (
        reason in _DEFINITE_UNRUN_REASONS
        or reason.startswith("access_profile_unsupported")
    )


def _document_retry_wake(payload: Mapping[str, Any]) -> bool:
    """A definitely unrun start whose document import this child's next start settles without a
    second key: it wakes the child instead of ending it, and its route stays available."""
    from ouroboros.delegate_documents import RECOVERABLE_REFUSALS

    return _startup_refusal_definite(payload) and str(payload.get("reason") or "") in RECOVERABLE_REFUSALS


def refusal_facts(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """The producer's typed refusal facts present on ``payload`` (never a handle)."""
    from ouroboros.delegate_shared import REFUSAL_FACT_KEYS

    return {key: payload[key] for key in REFUSAL_FACT_KEYS if key in payload}


def _record_startup_refusal(
    ctx: Any, task: Mapping[str, Any], *, reason: str, reset_at: str = "",
    detail: str = "", facts: Optional[Mapping[str, Any]] = None,
) -> None:
    """Stash the typed unrun refusal and any cost gap for the caller's terminal — with
    the producer's detail and facts (a busy lock's holder), so the parent-facing
    outcome says WHY instead of a bare reason code."""

    from ouroboros.subagent_runtime import current_subagent_alternatives
    from ouroboros.utils import utc_now_iso

    snapshot = task.get("configured_subagent") if isinstance(task.get("configured_subagent"), dict) else {}
    alternatives = current_subagent_alternatives(
        str(snapshot.get("selected_subagent_id") or "")
    )
    ctx._configured_startup_refusal = {
        "reason": str(reason or "configured_session_unavailable"),
        "reset_at": str(reset_at or ""),
        "requested": "harness",
        "detail": str(detail or ""),
        **dict(facts or {}),
    }
    availability = dict(task.get("subagent_availability") or {}) if isinstance(
        task.get("subagent_availability"), dict) else {}
    availability.update({
        "observed_at": utc_now_iso(),
        "status": "unavailable",
        "reason": str(reason or "configured_session_unavailable"),
        "reset_at": str(reset_at or ""),
        "detail": str(detail or ""),
        **dict(facts or {}),
        "alternatives": alternatives,
        "host_fallback": False,
        "route_kind": "agent_session",
    })
    if isinstance(task, dict):
        task["subagent_availability"] = availability


def is_configured_api_child(ctx: Any) -> bool:
    """The exact API-model actor a parent chose (bound below), never Main, Presence or a session nanny:
    the one actor whose round and forced calls take the stream-timeout repeat (#1886)."""
    from ouroboros.route_spec import ROUTE_KIND_API_MODEL

    return bool(getattr(ctx, "exact_model_route", False)) and getattr(
        ctx, "_configured_subagent_route_kind", "") == ROUTE_KIND_API_MODEL


def bootstrap_before_context(ctx: Any, task: Mapping[str, Any], dispatch: Any) -> str:
    """Start a fresh leaf, or retain saved supervision for restoration before admission.

    An ``agent_session`` child means "this work executes on the harness": the
    substrate choice was the PARENT's, made by selecting the row, so the host
    executes it — freeze the route, start the exact leaf, enter supervision —
    before any metered round for fresh work. Saved cognition chooses its next operation. The nanny's
    model rounds exist for judgment on meaningful wakes. Blocked routes and definite start
    refusals normally end the child unrun; $0 needs separate no-dispatch evidence. Custody
    uncertainty, a claim refusal with unpriced diagnostics, and an unrun start with a document
    import to resolve wake the model instead. Proven recovery handoffs are
    still adopted first, and durable zero-run/unknown-evidence fences outrank
    every other branch — a fence may hide a live prior run, so no unrun
    terminal may be claimed over one.
    """

    configured = isinstance(task.get("configured_subagent"), dict)
    ctx.exact_model_route = configured or bool(getattr(ctx, "_late_report_ref", ""))
    if not configured or dispatch is None:
        return _adopt_recovery_handoff(ctx, task)
    snapshot = task.get("configured_subagent") if isinstance(task.get("configured_subagent"), dict) else {}
    route = snapshot.get("route") if isinstance(snapshot.get("route"), dict) else {}
    ctx._configured_subagent_route_kind = str(route.get("kind") or "")
    if str(route.get("kind") or "") != "agent_session":
        return _adopt_recovery_handoff(ctx, task)
    # Hydrate immutable route/work-order authority before every recovery
    # branch. A recovered or already-settled physical run must never fall
    # back to the generic selector/prompt path on the resumed nanny.
    from ouroboros.owner_wait import governing_continuation

    continuation = governing_continuation(task)
    actor_ready = _prepare_actor_first_bootstrap(ctx, task, dispatch)
    if continuation and bool(getattr(dispatch, "blocked", False)) and str(
            getattr(getattr(dispatch, "executor_resolution", None), "reason", "")) in {
                "configured_session_route_invalid", "parent_cognitive_route_missing"}:
        _record_startup_refusal(ctx, task, reason=dispatch.executor_resolution.reason)
        return ""
    recovery = _adopt_recovery_handoff(ctx, task)
    if recovery:
        # Every restored path, recovery_required included, reads its physical history locally.
        _ground_restored_activity(ctx, task)
        return _with_coordination_context(ctx, recovery)
    actor_bootstrap = getattr(ctx, "_configured_actor_bootstrap", {})
    actor_bootstrap = actor_bootstrap if isinstance(actor_bootstrap, dict) else {}
    if continuation:
        # Even an unreadable locator or a zero-run episode restores cognition
        # before choosing a start. Local invalid-route/cognitive faults stay real.
        from ouroboros import delegate_custody as custody

        try:
            from ouroboros.delegate_accepted import saved_start
            from ouroboros.delegate_custody_current import task_snapshot
            from ouroboros.helper_receipt import recorded_start_metadata

            known = task_snapshot(custody.custody_root(ctx), str(getattr(ctx, "task_id", "") or task.get("id") or ""))
            facts = {  # an uncollected run with what is saved of its end and of its start's own answer beside it
                "runs": [{"run_id": run.run_id, "settled": run.settled, "terminal_state": run.terminal_state,
                          "liveness": "unobserved", **(recorded_start_metadata(run.request_event) if run.settled else saved_start(
                              custody.custody_root(ctx), run.invocation_id, run.run_id))}
                         for run in known["runs"].values() if not run.review_owned],
                "pending_invocations": [{"pending_invocation_id": item["invocation_id"],
                                         "retry_of": item["invocation_id"], **recorded_start_metadata(item)}
                                        for item in known["pending"] if not custody.review_owned_source(item.get("source"))],
            }
        except Exception:
            facts = {"custody_read": "failed"}
        evidence = _ground_restored_activity(ctx, task, unreadable="custody_read" in facts)
        started = int(evidence.get("delegated_runs_started") or 0)
        try:
            payload = json.loads(actor_ready)
        except (TypeError, ValueError):
            payload = {}
        actor_bootstrap["exact_start_pending"] = False
        payload["startup"]["exact_start_pending"] = False
        payload["status"] = ("configured_session_budget_continuation" if continuation == "exact_pause"
                             else "configured_session_continuation")
        payload["availability"] = dict(getattr(dispatch, "availability", None) or {})
        payload["continuation"] = {
            "delegated_runs_started": None if evidence.get("evidence_read_failed") else started,
            "physical_start": "not_repeated",
            "custody_read": "failed" if evidence.get("evidence_read_failed") else "ok",
            "liveness": "unobserved", **facts,
        }
        return _with_coordination_context(ctx, json.dumps(payload, ensure_ascii=False, indent=2))
    fenced = (
        bool(actor_bootstrap.get("zero_run_receipt_recorded"))
        or str(actor_bootstrap.get("zero_run_evidence_status") or "") == "unknown"
    )
    if bool(getattr(dispatch, "blocked", False)):
        resolution = getattr(dispatch, "executor_resolution", None)
        availability = task.get("subagent_availability") if isinstance(
            task.get("subagent_availability"), dict) else {}
        reason = str(
            getattr(resolution, "reason", "") or availability.get("reason") or ""
        ) or "configured_session_unavailable"
        reset_at = str(
            getattr(resolution, "reset_at", "") or availability.get("reset_at") or ""
        )
        from ouroboros import delegate_custody as custody
        from ouroboros.delegate_evidence import STARTUP_FAULT

        custody.emit(custody.custody_root(ctx), STARTUP_FAULT, {
            "task_id": str(getattr(ctx, "task_id", "") or ""),
            "status": "temporarily_unavailable",
            "reason": reason,
            "reset_at": reset_at,
            "selected_subagent_id": str(snapshot.get("selected_subagent_id") or ""),
            "route": str(actor_bootstrap.get("route_id") or route.get("target_id") or ""),
            "work_order_fingerprint": str(actor_bootstrap.get("work_order_fingerprint") or ""),
            "host_fallback": False,
        })
        pool = str(availability.get("engine_pool") or "")
        if not pool:
            from ouroboros.engine_facts import engine_pool_line
            pool = engine_pool_line(getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None))
        if fenced:
            # A fence may hide a prior run, so this blocked fact rides the episode
            # visibly as route_blocked, never as an unrun terminal.
            try:
                payload = json.loads(actor_ready)
                payload["route_blocked"] = {
                    "reason": reason,
                    **({"reset_at": reset_at} if reset_at else {}),
                    "engine_pool": pool,
                }
                actor_ready = json.dumps(payload, ensure_ascii=False, indent=2)
            except (TypeError, ValueError):
                pass
            return _with_coordination_context(ctx, actor_ready)
        _record_startup_refusal(ctx, task, reason=reason, reset_at=reset_at)
        recorded = task.get("subagent_availability") if isinstance(task, dict) else None
        if isinstance(recorded, dict):
            recorded.setdefault("engine_pool", pool)
        return ""
    if fenced:
        return _with_coordination_context(ctx, actor_ready)
    return _with_coordination_context(ctx, _pre_start_leaf(ctx, task, actor_bootstrap))


def _pre_start_leaf(
    ctx: Any, task: Mapping[str, Any], actor_bootstrap: dict[str, Any],
) -> str:
    """Private initial start from the complete saved assignment and actor row.
    The host never WAITS here (owner 2026-08-29, 1=A):
    the nanny's first round arrives immediately with the live run's receipt —
    waiting is the model's own ``delegate_wait`` decision, so owner messages,
    hurry controls and parallel children stay live for the whole run."""

    from ouroboros.delegate_shared import delegate_payload
    from ouroboros.subagent_runtime import exact_start

    # The start wrapper answers with the family's NATIVE result; the receipt below
    # carries the producer's own payload, never a stringified result object. An
    # UNREADABLE payload proves nothing about the run's absence, so it wakes the
    # model with the fault rather than claiming a $0 unrun terminal.
    from ouroboros.delegate_bootstrap_identity import assignment_inputs, initial_receipt
    from ouroboros.store import StoreError
    from ouroboros.usage_accounting import BudgetExceeded

    try:
        prior = initial_receipt(ctx, actor_bootstrap)
    except (OSError, ValueError, StoreError) as exc:  # the cause stays (an actor lock keeps its platform errno)
        return json.dumps({"status": "configured_session_recovery_wake", "recovery": {
            "status": "recovery_required", "reason": "initial_invocation_unknown", "cause": f"{type(exc).__name__}: {exc}"}})
    if prior:
        _ground_restored_activity(ctx, task)
        return json.dumps({"status": "configured_session_continuation", "startup": prior})
    try:
        started = exact_start(ctx, str(actor_bootstrap.get("canonical_work_order") or ""), {
            "snapshot": dict(actor_bootstrap.get("snapshot") or {}), "compiled_work_order": True,
            "work_order_fingerprint": str(actor_bootstrap.get("work_order_fingerprint") or ""),
            "effort_fact": dict(actor_bootstrap.get("effort_fact") or {}), "_initial_bootstrap": True,
            **({"mode": actor_bootstrap["delegated_mode"]} if "delegated_mode" in actor_bootstrap else {}),
            **{key: actor_bootstrap[key] for key in ("directory_strategy", "scope_paths", "workspace") if key in actor_bootstrap},
            **assignment_inputs(actor_bootstrap, {}),  # the parent's documents and schedule-time input copies
        })
    except BudgetExceeded as spent:  # no session went out: the helper's own first call meets that limit and its loop pauses it
        return json.dumps({"status": "configured_session_startup_fault",
                           "startup": {"status": "not_started", "detail": str(spent)}}, ensure_ascii=False, indent=2)
    try:
        payload = delegate_payload(started)
    except (AttributeError, TypeError, ValueError):
        payload = {}
    status = str(payload.get("status") or "")
    if status in {"started", "started_uncustodied"}:
        # Idempotent beside the start wrapper's own marker: the host episode
        # must never treat a started (possibly uncustodied) run as a zero-run.
        _mark_physical_activity(ctx)
    if status == "started":
        run_id = str(payload.get("run_id") or "")
        if run_id:
            return json.dumps({
                "status": "configured_session_started", "startup": payload,
            }, ensure_ascii=False, indent=2)
        # A started run the host cannot address is a custody fault, not quiet
        # supervision material: wake the model with the raw facts.
        return json.dumps({
            "status": "configured_session_startup_fault", "startup": payload,
        }, ensure_ascii=False, indent=2)
    # A sealed command did not run, but the engine may have billed preflight diagnostics.
    if _startup_refusal_definite(payload) and not payload.get("claim_resolution") and not _document_retry_wake(payload):
        _record_startup_refusal(
            ctx, task,
            reason=str(payload.get("reason") or ""),
            reset_at=str(payload.get("reset_at") or ""),
            detail=str(payload.get("detail") or ""),
            facts=refusal_facts(payload),
        )
        return ""
    # Everything else — started_uncustodied, fence refusals raced in by the
    # start path itself, unknown codes, unparseable output, a document retry
    # wake — is judgment material for the model episode.
    return json.dumps({
        "status": "configured_session_startup_fault", "startup": payload,
    }, ensure_ascii=False, indent=2)


def _adopt_recovery_handoff(ctx: Any, task: Mapping[str, Any]) -> str:
    """Adopt a proven successor before considering a fresh actor episode."""
    from ouroboros.delegate_recovery import adopt_handoff

    adoption = adopt_handoff(ctx, task)
    status = str(adoption.get("status") or "")
    if status == "none":
        return ""
    if isinstance(adoption.get("holders"), list) and len(adoption["holders"]) > 1:
        receipts = adoption["holders"]
        if any(item.get("run_id") and item.get("status") == "adopted" for item in receipts):
            _mark_physical_activity(ctx)
        bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
        if isinstance(bootstrap, dict):
            bootstrap["exact_start_pending"] = False
        return json.dumps({"status": "configured_session_continuation", "recovery": adoption},
                          ensure_ascii=False, indent=2)
    if status == "recovery_required":
        return json.dumps({
            "status": "configured_session_recovery_wake", "recovery": adoption,
        }, ensure_ascii=False, indent=2)
    if status == "adopted" and adoption.get("liveness") == "unobserved":
        if adoption.get("run_id"):
            _mark_physical_activity(ctx)
        else:
            bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
            if isinstance(bootstrap, dict):
                bootstrap["exact_start_pending"] = False
        return json.dumps({
            "status": "configured_session_continuation", "recovery": adoption,
            "wake": adoption.get("wake") or {},
        }, ensure_ascii=False, indent=2)
    if status == "settled_recovered":
        _mark_physical_activity(ctx)
        return json.dumps({
            "status": "configured_session_recovered_wake",
            "recovery": adoption,
            "wake": adoption.get("wake") if isinstance(adoption.get("wake"), dict) else {},
        }, ensure_ascii=False, indent=2)
    if status != "adopted":
        return json.dumps({
            "status": "configured_session_recovery_wake", "recovery": adoption,
        }, ensure_ascii=False, indent=2)
    pending_wake = adoption.get("wake") if isinstance(adoption.get("wake"), dict) else {}
    _mark_physical_activity(ctx)
    if pending_wake:
        return json.dumps({
            "status": "configured_session_recovered_wake",
            "recovery": adoption, "wake": pending_wake,
        }, ensure_ascii=False, indent=2)
    run_id = str(adoption.get("run_id") or "")
    if not run_id:
        return json.dumps({
            "status": "configured_session_recovery_wake",
            "recovery": {
                **adoption, "status": "recovery_required",
                "reason": "adopted_without_run_id",
            },
        }, ensure_ascii=False, indent=2)
    # An adopted, unsettled run or accepted command with no pending wake: its id is known, and an end its replay's read
    # saw (recovery.lookup) or that is recorded (terminal_state, accepted_start_state) is named by the receipt, like a
    # command its start's own answer named that it is not shown to be (delegate_accepted.APART). The host does not wait
    # inside bootstrap (owner 2026-08-29, 1=A): the model supervises it with delegate_wait on its own first round.
    return json.dumps({
        "status": "configured_session_started",
        "recovery": adoption, "run_id": run_id,
    }, ensure_ascii=False, indent=2)


def _mark_physical_activity(ctx: Any) -> None:
    """Tell nanny economics that an existing physical run was adopted."""
    ctx._nanny_physical_activity_seed = True
    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    if isinstance(bootstrap, dict):
        bootstrap["physical_started"] = True
        bootstrap["exact_start_pending"] = False


def _ground_restored_activity(ctx: Any, task: Mapping[str, Any], *, unreadable: bool = False) -> dict[str, Any]:
    """Ground a restored episode's physical history in local custody, never a probe.

    Any started non-review run is activity. Unreadable custody may hide one, so
    it fences a new start as UNKNOWN instead of reading as zero.
    """
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_evidence import task_execution_evidence

    try:
        evidence = task_execution_evidence(
            custody.custody_root(ctx), str(getattr(ctx, "task_id", "") or task.get("id") or ""))
    except Exception:
        evidence = None
    evidence = evidence if isinstance(evidence, dict) else {"evidence_read_failed": True}
    if unreadable:
        evidence["evidence_read_failed"] = True
    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    if int(evidence.get("delegated_runs_started") or 0):
        _mark_physical_activity(ctx)
    elif evidence.get("evidence_read_failed") and isinstance(bootstrap, dict) and not bootstrap.get("physical_started"):
        bootstrap.update({
            "zero_run_evidence_status": "unknown",
            "zero_run_evidence_gaps": ["custody_evidence_unreadable"],
            "exact_start_pending": False,
        })
    return evidence


def actor_first_unresolved_fact(
    ctx: Any, *, task_id: str = "", drive_root: Any = None,
) -> dict[str, Any] | None:
    """Return a typed terminal fact when a session actor has no completion path.

    Under the charter (owner 2026-08-28, plan D3) an ``agent_session`` child is
    clean only through a SUCCEEDED delegated run (or adoption) on its own
    physical leaf, or a durable typed zero-run receipt (whose
    incomplete/unknown decisions the terminal projection separately degrades).
    A start that was merely ACCEPTED is not clean: all-failed runs project an
    incomplete execution axis, unsettled/uncustodied runs project unknown —
    facts, never gates. Host children are auxiliary evidence and
    can no longer substitute for the leaf — a substrate swap onto host API
    children is disclosed as an incomplete execution, never a clean one
    (children remain visible in the fact's evidence fields). Unreadable
    receipt evidence stays ``unknown`` rather than permission to finalize
    cleanly. A bound first interruption — or a first success whose work-order
    coverage stayed unverified — beside a settled success is an informational
    witness, not an unresolved execution.
    """
    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    if not isinstance(bootstrap, dict):
        return None
    if bool(bootstrap.get("zero_run_receipt_recorded")):
        return None
    if bool(bootstrap.get("physical_started")):
        # A start ACCEPTED is not yet a clean execution axis (plan D3: clean
        # needs a SUCCEEDED delegated run or an adoption). Judge the durable
        # custody evidence; an unreadable log never accuses a started actor.
        try:
            from ouroboros.delegate_custody import custody_root
            from ouroboros.delegate_evidence import task_execution_evidence

            evidence = task_execution_evidence(
                custody_root(ctx), str(task_id or getattr(ctx, "task_id", "") or ""),
            )
        except Exception:
            evidence = None
        if not isinstance(evidence, dict) or evidence.get("evidence_read_failed"):
            # Unreadable custody is UNKNOWN, never permission to finalize
            # cleanly (docstring contract; plan D3): no counts are invented —
            # the log may hold a settled run this reader simply could not see.
            return {
                "status": "unknown",
                "reason": "evidence_read_failed",
                "route_available": bootstrap.get("route_available"),
            }
        obligations = evidence.get("delegated_obligations") or {}
        initial = evidence.get("initial_execution") or {}
        if obligations.get("open_run_ids") or obligations.get("pending_invocation_ids"):
            reason = ("delegated_runs_failed_without_success" if not obligations.get("open_run_ids")
                      and evidence.get("delegated_runs_failed") and not evidence.get("delegated_runs_succeeded")
                      else "delegated_run_unsettled")
            return {"status": "unknown", "reason": reason,
                    "initial_execution": initial, "delegated_obligations": obligations,
                    "delegated_runs_started": evidence.get("delegated_runs_started"),
                    "delegated_runs_settled": evidence.get("delegated_runs_settled")}
        if initial.get("state") in {"failed", "cancelled", "failed_definite", "unknown"}:
            return {"status": "unknown" if initial["state"] == "unknown" else "incomplete",
                    "reason": "initial_execution_unresolved", "initial_execution": initial,
                    "delegated_obligations": obligations}
        succeeded = int(evidence.get("delegated_runs_succeeded") or 0)
        if succeeded:
            run_id = initial.get("run_id")
            if (initial.get("state") in {"interrupted", "succeeded_source_unverified"}
                    and isinstance(run_id, str) and run_id.strip()):
                return {"status": "unknown", "reason": "initial_execution_display_only",
                        "initial_execution": initial, "delegated_runs_succeeded": succeeded}
            return None
        started = int(evidence.get("delegated_runs_started") or 0)
        settled = int(evidence.get("delegated_runs_settled") or 0)
        if started > settled or not started:
            # In-flight or uncustodied: a run may still succeed — UNKNOWN,
            # never an accusation and never clean.
            return {
                "status": "unknown",
                "reason": "delegated_run_unsettled" if started else "physical_start_uncustodied",
                "delegated_runs_started": started,
                "delegated_runs_settled": settled,
                "route_available": bootstrap.get("route_available"),
            }
        failure_states = [
            str(s) for s in (evidence.get("delegated_run_failure_states") or [])
        ]
        fact = {
            "status": "incomplete",
            "reason": "delegated_runs_failed_without_success",
            "delegated_runs_started": started,
            "delegated_runs_failed": int(evidence.get("delegated_runs_failed") or 0),
            "delegated_run_failure_states": failure_states[:12],
            "route_available": bootstrap.get("route_available"),
            # The FIRST attempt's own typed fact, already read above; the readers state it beside the aggregate.
            **({"initial_execution": initial} if initial else {}),
        }
        if len(failure_states) > 12:
            # Bounded but DISCLOSED (P1): never a silent truncation.
            fact["failure_states_omitted"] = len(failure_states) - 12
        return fact
    if str(bootstrap.get("zero_run_evidence_status") or "") == "unknown":
        return {
            "status": "unknown",
            "reason": "zero_run_evidence_unavailable",
            "zero_run": True,
            "zero_run_evidence_status": "unknown",
            "zero_run_evidence_gaps": list(
                bootstrap.get("zero_run_evidence_gaps") or []
            ),
            "route_available": bootstrap.get("route_available"),
        }
    root = Path(
        str(
            drive_root
            or getattr(ctx, "budget_drive_root", "")
            or getattr(ctx, "drive_root", "")
            or "."
        )
    )
    child_id = str(task_id or getattr(ctx, "task_id", "") or "")
    direct_child_statuses: list[str] = []
    child_evidence = ""
    try:
        from ouroboros.task_status import find_child_tasks

        children = find_child_tasks(
            root,
            parent_task_id=child_id,
            exclude_task_id=child_id,
            scope="direct",
            materialize_artifacts=False,
        )
        direct_child_statuses = sorted({
            str(child.get("status") or "unknown") for child in children
        })
    except Exception as exc:  # noqa: BLE001 - evidence detail only, never a verdict
        child_evidence = type(exc).__name__
    route_available = bootstrap.get("route_available")
    return {
        "status": "incomplete" if route_available is not False else "unknown",
        "reason": "physical_leaf_not_started",
        "route_available": route_available,
        "selected_subagent_id": str(bootstrap.get("selected_subagent_id") or ""),
        "work_order_fingerprint": str(bootstrap.get("work_order_fingerprint") or ""),
        **({"direct_child_statuses": direct_child_statuses}
           if direct_child_statuses else {}),
        **({"child_evidence_error": child_evidence} if child_evidence else {}),
    }


def _durable_zero_run_receipt(
    ctx: Any, *, gap_reasons: set[str] | None = None,
) -> dict[str, Any] | None:
    """Recover a previously written terminal zero-run fact for this task.

    The in-memory bootstrap marker is intentionally process-local, while the
    receipt is the continuity authority.  A resumed actor therefore has to
    hydrate the marker before it can expose ``delegate_start`` again. A
    gap-aware read distinguishes clean absence from malformed or unreadable
    authority. A valid terminal row still wins, while a store with gaps and no
    valid terminal row leaves the actor in typed UNKNOWN and fences a new start.
    """
    task_id = str(getattr(ctx, "task_id", "") or "")
    if not task_id:
        return None
    try:
        from ouroboros.tool_access import canonical_data_root

        canonical_root = canonical_data_root(ctx)
    except Exception:
        canonical_root = Path(
            str(
                getattr(ctx, "budget_drive_root", None)
                or getattr(ctx, "drive_root", None)
                or "."
            )
        )
    roots = []
    local_root = getattr(ctx, "drive_root", None)
    if local_root:
        roots.append(Path(str(local_root)).resolve(strict=False))
    roots.append(canonical_root)
    try:
        from ouroboros.outcomes import read_verification_receipts_from_roots

        receipts = read_verification_receipts_from_roots(
            roots, task_id, gap_reasons=gap_reasons,
        )
    except Exception:
        if gap_reasons is not None:
            gap_reasons.add("verification_receipts_unavailable")
        return None
    from ouroboros.outcome_receipt_store import terminal_zero_run_receipt

    for receipt in reversed(receipts or []):
        if terminal_zero_run_receipt(receipt, gap_reasons=gap_reasons):
            return dict(receipt)
    return None


def actor_first_terminal_projection(
    ctx: Any, task: Mapping[str, Any], usage: Mapping[str, Any],
    llm_trace: Mapping[str, Any], drive_root: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    """Attach the unresolved actor fact to the existing terminal projections."""
    # ``emit_task_results`` and the terminal-delivery projection share these
    # mappings with the caller.  Keep that identity for ordinary dict inputs so
    # fields added during finalization (for example the preserved host-salvage
    # path) remain visible to the durable-result path as well as the live event.
    # Non-dict mappings still receive the defensive copy promised by this
    # boundary.
    usage_out = usage if isinstance(usage, dict) else dict(usage or {})
    trace_out = llm_trace if isinstance(llm_trace, dict) else dict(llm_trace or {})
    if ctx is None:
        return None, usage_out, trace_out
    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    if isinstance(bootstrap, dict) and bool(bootstrap.get("zero_run_receipt_recorded")):
        decision = str(bootstrap.get("zero_run_decision") or "unknown").strip().lower()
        if decision in {"incomplete", "unknown"}:
            fact = {
                "status": decision,
                "reason": f"configured_actor_zero_run_{decision}",
                "zero_run": True,
                "zero_run_decision": decision,
                "zero_run_basis": str(bootstrap.get("zero_run_basis") or ""),
                "route_available": bootstrap.get("route_available"),
            }
        else:
            # A historical "complete" receipt (pre-charter write enum) still
            # fences a second physical start on read, but a self-reported
            # completion with zero runs is unverifiable authority: project it
            # as UNKNOWN with disclosure (owner 2026-08-28), never as clean.
            # The validated receipt's no-physical-start fact is still proof:
            # the first-attempt twin (tool_error_words.first_attempt_cause_key)
            # reads exactly this typed spelling as "did not start".
            fact = {
                "status": "unknown",
                "reason": "historical_zero_run_complete",
                "zero_run": True,
                "zero_run_decision": decision,
                "zero_run_basis": str(bootstrap.get("zero_run_basis") or ""),
                "route_available": bootstrap.get("route_available"),
            }
    else:
        fact = None
    try:
        if fact is None:
            fact = actor_first_unresolved_fact(
                ctx, task_id=str(task.get("id") or ""), drive_root=drive_root,
            )
    except Exception:
        if not isinstance(bootstrap, dict):
            return None, usage_out, trace_out
        fact = {
            "status": "unknown",
            "reason": "actor_terminal_projection_unavailable",
            "route_available": bootstrap.get("route_available"),
        }
    if not fact:
        return None, usage_out, trace_out
    usage_out["actor_first_terminal"] = dict(fact)
    trace_out["actor_first_terminal"] = dict(fact)
    return fact, usage_out, trace_out


def _prepare_actor_first_bootstrap(
    ctx: Any, task: Mapping[str, Any], dispatch: Any,
) -> str:
    """Freeze exact actor authority while keeping a new physical start pending."""
    from ouroboros.persistent_reasoning import dispatched_fact

    snapshot = task.get("configured_subagent") if isinstance(task.get("configured_subagent"), dict) else {}
    route = snapshot.get("route") if isinstance(snapshot.get("route"), dict) else {}
    versions = dict(work_order_versions(task))
    work_order_fingerprint = next(iter(versions))
    work_order = versions.pop(work_order_fingerprint)
    work_order_chars = len(work_order)

    route_id = str(route.get("target_id") or "")
    ctx._configured_actor_bootstrap = {
        "snapshot": dict(snapshot),
        "route": dict(route),
        "route_id": route_id,
        "selected_subagent_id": str(snapshot.get("selected_subagent_id") or ""),
        "config_fingerprint": str(snapshot.get("config_fingerprint") or ""),
        "canonical_work_order": work_order,
        "work_order_fingerprint": work_order_fingerprint,
        "queued_task": task,  # the physical request reads its legacy Reply sources before the immutable send is recorded
        # A read-only alternate fingerprint for an older model-issued start, never the next request body.
        "legacy_work_order_fingerprint": next(iter(versions), ""),
        "work_order_chars": work_order_chars,
        "route_available": (None if (getattr(dispatch, "availability", None) or {}).get("status") == "unobserved"
                            else not bool(getattr(dispatch, "blocked", False))),
        "exact_start_pending": True,
        "physical_started": False,
        # The dispatch's effort decision for the LEAF ({requested, applied, source}): the
        # first physical start body carries exactly this level (``exact_start``); a Persistent
        # one keeps its origin and basis, read again from the task's scheduled intent.
        "effort_fact": ((task.get("effort_source") == "persistent" and dispatched_fact(task))
                        or ({"requested": str(task.get("effort_requested") or ""),
                             "applied": str(task.get("effort_level") or ""),
                             "source": str(task.get("effort_source") or "")}
                            if task.get("effort_source") else {})),
        **({"delegated_mode": task["delegated_mode"]} if "delegated_mode" in task else {}),
        **{key: list(task[key]) if key in ("scope_paths", "attachment_paths") else task[key]
           for key in ("directory_strategy", "scope_paths", "workspace", "attachment_paths", "attachment_import",
                       "document_import_intent", "prepared_input_files") if key in task},
    }
    zero_run_evidence_gaps: set[str] = set()
    durable_zero_run = _durable_zero_run_receipt(
        ctx, gap_reasons=zero_run_evidence_gaps,
    )
    if durable_zero_run:
        ctx._configured_actor_bootstrap.update({
            "zero_run_receipt_recorded": True,
            "zero_run_decision": str(durable_zero_run.get("zero_run_decision") or ""),
            "zero_run_basis": str(durable_zero_run.get("zero_run_basis") or ""),
            "exact_start_pending": False,
        })
    elif zero_run_evidence_gaps:
        # Clean absence leaves the exact start available. Malformed/unreadable
        # lifecycle evidence is different: it may be a torn terminal zero-run
        # row, so UNKNOWN must not mint a second physical invocation. The actor
        # may still repair this state by recording a new durable zero-run fact.
        ctx._configured_actor_bootstrap.update({
            "zero_run_evidence_status": "unknown",
            "zero_run_evidence_gaps": sorted(zero_run_evidence_gaps),
            "exact_start_pending": False,
        })
    return json.dumps({
        "status": "configured_session_actor_ready",
        "startup": {
            "status": (
                "zero_run_evidence_unknown"
                if zero_run_evidence_gaps and not durable_zero_run else "pending"
            ),
            # Model-facing name: the snapshot's own handle, never the stored key.
            "selected_subagent_id": snapshot_handle(snapshot),
            "route": route_id,
            "work_order_fingerprint": work_order_fingerprint,
            "work_order_chars": work_order_chars,
            "work_order_complete": bool(work_order),
            "actor_first": True,
            "exact_start_pending": not bool(
                durable_zero_run or zero_run_evidence_gaps
            ),
            "host_fallback": False,
            **({
                "zero_run_receipt_recorded": True,
                "zero_run_decision": str(durable_zero_run.get("zero_run_decision") or ""),
                "zero_run_basis": str(durable_zero_run.get("zero_run_basis") or ""),
            } if durable_zero_run else {}),
            **({
                "zero_run_evidence_status": "unknown",
                "zero_run_evidence_gaps": sorted(zero_run_evidence_gaps),
            } if zero_run_evidence_gaps and not durable_zero_run else {}),
        },
    }, ensure_ascii=False, indent=2)


def _custody_guidance(receipt: dict, ctx: Any) -> str:
    startup = receipt.get("startup") if isinstance(receipt.get("startup"), dict) else {}
    blocked = receipt.get("route_blocked") if isinstance(receipt.get("route_blocked"), dict) else {}
    refused = startup.get("status") == "refused" or startup.get("definitely_unrun") is True
    held = any(
        str(blob.get("pending_invocation_id") or "").strip() or str(blob.get("run_id") or "").strip()
        for blob in (receipt, startup, blocked))
    if refused and not held:
        from ouroboros.engine_facts import engine_pool_line
        root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
        return (
            "This refusal carries no custody handle, so no run exists. A fresh delegate_start is safe. "
            "Waiting first, or a typed delegation_zero_run decision, stays yours; this receipt never "
            "authorizes native/API fallback.\n" + engine_pool_line(root))
    return (
        "Physical custody is unresolved: this receipt reports a durable "
        "zero-run fence, unreadable receipt evidence, unfinished recovery, or "
        "a start fault. Do not call delegate_start over it — a prior run or a "
        "terminal delegation_zero_run decision may already exist. Reconcile "
        "the typed facts first; then supervise the run you find, retry the "
        "exact route once absence is proven, or record a typed "
        "delegation_zero_run decision (incomplete|unknown). This receipt "
        "never authorizes native/API fallback.")


def _named_works(receipt: Any, facts: dict) -> list:
    """The works one receipt names, each with its own facts: a budget continuation's runs, a crash successor's holders,
    else its one startup or recovery."""
    continuation = receipt.get("continuation") if isinstance(receipt, dict) else None
    continuation = continuation if isinstance(continuation, dict) else {}
    listed = next((rows for rows in (continuation.get("runs"), facts.get("holders")) if isinstance(rows, list)), [facts])
    return [work for work in listed if isinstance(work, dict)]


def _known_ends(works: list) -> str:
    """``known_end`` of each uncollected work told by one id (a work told apart says its own end), by that id; "" when
    none is known."""
    from ouroboros.delegate_accepted import apart_note, known_end

    return " ".join(f"For run_id {json.dumps(str(work['run_id']))}: {said}" for work in works
                    if work.get("run_id") and not work.get("settled") and not apart_note(work)
                    and (said := known_end(work.get("lookup"), work)))


def append_startup_receipt(
    ctx: Any, messages: list[dict[str, Any]], startup_wake: str, seen: Optional[set] = None,
) -> None:
    from ouroboros.delegate_accepted import apart_note, known_end, wait_words

    if not startup_wake:
        return
    try:
        receipt = json.loads(startup_wake) if isinstance(startup_wake, str) else {}
    except (TypeError, ValueError):
        receipt = {}
    receipt_status = str(receipt.get("status") or "") if isinstance(receipt, dict) else ""
    # What the receipt established of the accepted work, from the start's own answer (startup) or a crash successor's
    # adoption (recovery): the state its engine read observed (lookup), else the end already recorded on that store
    # and invocation (custody's terminal_state, or the accepted_start_state the read that bound it validated).
    where = "startup" if isinstance(receipt, dict) and isinstance(receipt.get("startup"), dict) else "recovery"
    facts = receipt.get(where) if isinstance(receipt, dict) and isinstance(receipt.get(where), dict) else {}
    works = _named_works(receipt, facts)
    # A work whose engine answer named a command its binding is not shown to be is told apart, each by its own id,
    # whatever else this receipt says; an end is said under one id only where no such answer stands beside it.
    apart = " ".join(filter(None, map(apart_note, works)))
    ended = "" if apart else known_end(facts.get("lookup"), facts, f"The receipt's {where}.")
    if receipt_status == "configured_session_started" and (apart or ended):
        # An end already known before collection: a run that began shares its command's state; none is claimed.
        guidance = (apart or f"The engine had accepted this start. {ended} {wait_words(facts.get('run_id'))} What it "
                    "reports is evidence to check.") + (
            " Never rebuild its work; an explicit selector and new prompt create an independent run. "
            "Every captured result still needs your disposition."
        )
    elif receipt_status == "configured_session_started":
        # A fresh start, an accepted start read queued, running or with no state, or an adopted run: the acceptance
        # and its id are established here, never that a run is going.
        # Facts, no wait plan: the leaf reads for itself, the nanny chooses when to wait (owner 2026-12-08).
        guidance = (
            "The engine accepted this start of the exact configured leaf; the receipt carries the id to supervise "
            "it by, and delegate_wait reads its state. The leaf has its assignment and its workspace to read for "
            "itself. What it reports is evidence to check. Waiting is your decision: call delegate_wait when you "
            "want its facts; a round you take while it works re-reads your whole view, at the size your round facts "
            "state where measured, and auxiliary children stay yours to schedule. Never rebuild its work. "
            "Replay an unresolved start with retry_of; an explicit selector and new "
            "prompt create an independent run. Every captured result still needs your disposition."
        )
    elif receipt_status == "configured_session_recovered_wake":
        # A crash successor adopted what custody holds: a run or a command the engine accepted, possibly already
        # collected (a job that failed before any run has none); the words claim no run beyond that record.
        guidance = (
            (f"{ended} " if ended else "")
            + "The host adopted the work this task's custody already holds: its recovery facts name the id to "
            "supervise (recovery.run_id: a run or a command the engine accepted) and what custody recorded of it "
            "(settled, terminal_state), with its wake facts if any. Check what it reported before integrating it, "
            "and supervise with the existing wait/answer/cancel controls. Independent new prompts may start "
            "additional runs; retry_of replays only the recorded invocation."
        )
    elif receipt_status in {"configured_session_continuation", "configured_session_budget_continuation"}:
        ends = _known_ends(works)  # a saved work whose end is already known is never offered as live
        guidance = (
            "This saved episode is continuing; the host did not start another leaf. "
            + (f"{ends} delegate_wait collects such an outcome; if collection is still pending, the call may wait. "
               "Otherwise liveness" if ends else "Liveness")
            + " is unobserved. Use delegate_wait for a known run, delegate_answer for a shown question, or retry_of "
            "with the exact pending_invocation_id to resolve a pending start. What the restored conversation shows as "
            "done has happened; an unresolved invocation may already be running, and resending it under a new identity "
            "starts a second one. A further delegate_start remains your decision under the existing custody checks."
        )
    elif receipt_status == "configured_session_startup_fault" and isinstance(receipt.get("startup"), dict) \
            and _document_retry_wake(receipt["startup"]):
        guidance = (
            "The host's first start was refused before any run began (definitely_unrun), so no run of this "
            "work order exists. Its detail says how a later start settles it: delegate_start without "
            "subagent_id or attachment_paths repeats that first start with the parent's selected documents, "
            "keeping their saved import identity unless you ask for attachment_import='new'. Waiting first, "
            "or a typed delegation_zero_run decision, stays yours; this receipt never authorizes native/API "
            "fallback."
        )
    else:  # what is already known of how a held work ended comes before custody's words (``_known_ends``)
        guidance = " ".join(filter(None, (_known_ends(works), _custody_guidance(receipt, ctx))))
    if apart and receipt_status != "configured_session_started":
        guidance = f"{apart} {guidance}"
    delivered = _startup_view(
        startup_wake, receipt, getattr(ctx, "_loop_mailbox_seen_ids", None) if seen is None else seen, ctx, messages)
    messages.append({
        "role": "user",
        "content": (
            "[CONFIGURED SESSION STARTUP / WAKE RECEIPT]\n" + delivered
            + "\n" + guidance
        ),
    })
    from ouroboros.delegate_supervision import acknowledge_pending_wake, stage_pending_wake_exposure
    from ouroboros.working_checkpoint import defer_content_ack

    if seen is not None:
        ctx._loop_mailbox_seen_ids = seen
    stage_pending_wake_exposure(ctx, delivered, mail=False)  # its old wake's mail stays the first drain's
    # The canonical receipt, not its narrowed view, names every id the ACK covers.
    defer_content_ack(ctx, lambda: acknowledge_pending_wake(ctx, startup_wake))
    ctx._configured_startup_wake = ""


def _startup_view(raw: str, receipt: Any, seen: Any, ctx: Any = None, messages: Any = None) -> str:
    """The receipt as delivered: one wake copy, without mail the restored transcript holds."""
    recovery = receipt.get("recovery") if isinstance(receipt, dict) else None
    if isinstance(recovery, dict) and len(recovery.get("holders") or []) > 1:
        from ouroboros.delegate_supervision import unseen_wake_view

        views = [{**item, "wake": unseen_wake_view(item["wake"], seen, ctx, messages)} if isinstance(item.get("wake"), dict)
                 else item for item in recovery["holders"]]
        return json.dumps({**receipt, "recovery": {**recovery, "holders": views}}, ensure_ascii=False, indent=2)
    if not isinstance(receipt, dict) or not isinstance(receipt.get("wake"), dict):
        return raw
    from ouroboros.delegate_supervision import unseen_wake_view

    view = {**receipt, "wake": unseen_wake_view(receipt["wake"], seen, ctx, messages)}
    recovery = view.get("recovery")
    if isinstance(recovery, dict) and recovery.get("wake") == receipt["wake"]:
        view["recovery"] = {key: value for key, value in recovery.items() if key != "wake"}
    return raw if view == receipt else json.dumps(view, ensure_ascii=False, indent=2)


__all__ = [
    "actor_first_terminal_projection",
    "actor_first_unresolved_fact",
    "append_startup_receipt",
    "bootstrap_before_context",
]
