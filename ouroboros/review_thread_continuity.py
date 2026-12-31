"""Shared Claudexor thread operations and reviewer continuity receipts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict


DELEGATED_REVIEW_THREAD_MIN_VERSION = "3.23.0"
log = logging.getLogger(__name__)


def require_delegated_review_threads(gateway: Any) -> None:
    """Require the negotiated release that supports host-owned thread roots.

    The handshake's engine version is the feature floor. There is no separate
    delegated-thread capability flag and an older engine cannot substitute a
    fresh conversation for the requested persistent review.
    """
    from ouroboros.gateways.claudexor import engine_at_least
    from ouroboros.review_execution import ReviewRouteUnavailable

    version = str(getattr(gateway, "engine_version", "") or "")
    if not engine_at_least(version, DELEGATED_REVIEW_THREAD_MIN_VERSION, release=True):
        raise ReviewRouteUnavailable(
            "Persistent writable review requires Claudexor "
            f"{DELEGATED_REVIEW_THREAD_MIN_VERSION} or newer; "
            f"the negotiated engine is {version or 'unknown'}",
            code="review_checking_thread_unsupported",
        )


def ensure_review_thread(
    gateway: Any, custody: Any, thread_id: str, *, route: Any, root: str,
    surface: str, slot_id: str, task_id: str, access: str = "readonly",
    workspace_root: str = "", ephemeral: bool = False,
) -> str:
    """Keep author identity separate from a persistent delegated checking copy.

    The host owns the writable copy and its evidence. The thread binds that
    copy at creation; subsequent turns never retarget it or recreate the thread.
    Read-only seats retain the in-place Ask path. ``ephemeral``: the root is
    host-minted and registers nothing (``delegate_registration_policy.resolve_registration``).
    """
    writable = access != "readonly"
    if writable:
        require_delegated_review_threads(gateway)
        if (not workspace_root or not Path(workspace_root).is_absolute()
                or Path(workspace_root).resolve() == Path(root).resolve()):
            from ouroboros.review_execution import ReviewRouteUnavailable

            raise ReviewRouteUnavailable(
                "Persistent writable review requires its separate checking copy",
                code="review_thread_workspace_invalid",
            )
    if thread_id:
        return thread_id
    key = custody.idempotency_key(
        "review_thread", surface, slot_id, task_id, route.route_id,
        str(getattr(route, "profile_id", "") or ""), root,
        *((access, workspace_root) if writable else ()),
    )
    try:
        return ensure_execution_thread(
            gateway, route=route, root=root, mode="agent" if writable else "ask",
            access=access, workspace_root=workspace_root if writable else "",
            title=f"Ouroboros {surface} · {slot_id}", idempotency_key=key, ephemeral=ephemeral)
    except ValueError as exc:
        from ouroboros.review_execution import ReviewRouteUnavailable

        raise ReviewRouteUnavailable(str(exc), code="review_thread_id_missing") from exc


def ensure_execution_thread(gateway: Any, *, route: Any, root: str, mode: str, access: str,
                            workspace_root: str, title: str, idempotency_key: str, ephemeral: bool = False) -> str:
    """Create a thread binding one stable project and, when supplied, its private copy; on a
    host-minted root (``ephemeral``) the engine registers nothing and keeps it in its global partition."""
    request: Dict[str, Any] = {
        "title": title,
        "scope": {"kind": "project", "root": root, **({"ephemeral": True} if ephemeral else {})},
        "mode": mode,
        "workspace": "delegated" if workspace_root else "in_place",
        "authPreference": "subscription",
        "primaryHarness": route.route_id, "eligibleHarnesses": [route.route_id],
        "access": access,
    }
    if workspace_root:
        request["workspaceRoot"] = workspace_root
    profile_id = str(getattr(route, "profile_id", "") or "")
    if profile_id:
        request["credentialProfileId"] = profile_id
    created = gateway.create_thread(request, idempotency_key=idempotency_key)
    created_id = str(created.get("id") or "").strip() if isinstance(created, dict) else ""
    if not created_id:
        raise ValueError("Claudexor thread creation returned no thread identity")
    return created_id


def thread_turn_request(run_request: Dict[str, Any]) -> Dict[str, Any]:
    """The turn body a recorded thread start sends: its geometry kept, the thread owning its project and
    execution address. The append and its noncreating lookup (``delegate_accepted.locate``) send the same."""
    request = {
        key: value for key, value in run_request.items()
        if key not in {"_use_thread", "_thread_id", "scope", "execution"}
    }
    execution = run_request.get("execution") or {}
    geometry = {key: execution[key] for key in ("workspaceKind", "scopePaths", "isolation") if key in execution}
    if geometry:
        request["execution"] = geometry
    return request


def start_review_thread_turn(
    gateway: Any, thread_id: str, run_request: Dict[str, Any], *, idempotency_key: str,
) -> Dict[str, Any]:
    """Append the recorded start's turn (``thread_turn_request``) under its invocation key."""
    return gateway.start_thread_turn(thread_id, thread_turn_request(run_request), idempotency_key=idempotency_key)


def profile_rotation_receipts(gateway: Any, run_id: str) -> list[dict]:
    """Read the engine's typed profile-rotation events for one settled run."""
    try:
        raw = gateway.get_run_artifact(run_id, "events.jsonl").decode("utf-8")
    except (OSError, UnicodeError, ValueError, RuntimeError):
        return []
    receipts = []
    for line in raw.splitlines():
        try:
            row = json.loads(line)
        except (TypeError, ValueError):
            continue
        if not isinstance(row, dict) or row.get("type") != "route.profile.rotated":
            continue
        payload = (
            row.get("payload") if isinstance(row.get("payload"), dict)
            else row.get("data") if isinstance(row.get("data"), dict)
            else row
        )
        receipts.append({
            "seq": row.get("seq"),
            "type": "route.profile.rotated",
            "from_profile_id": payload.get("from_profile_id"),
            "to_profile_id": payload.get("to_profile_id"),
            "reason": str(payload.get("reason") or ""),
            "attempt_id": str(payload.get("attempt_id") or ""),
            "resets_at": str(payload.get("resets_at") or ""),
        })
    return receipts


def profile_continuity_receipt(
    expected_profile: str, applied_profile: str, rotations: list[dict],
) -> dict:
    """Bind profiles through one complete ordered engine-owned rotation chain."""
    expected, applied = str(expected_profile or ""), str(applied_profile or "")
    chain = [dict(row) for row in rotations if isinstance(row, dict)]

    def result(status: str, reason: str, receipt: dict | None = None) -> dict:
        return {
            "expected_profile": expected,
            "applied_profile": applied,
            "status": status,
            "verification_reason": reason,
            "rotation_receipt": dict(receipt or {}),
            "rotation_receipts": chain,
        }

    if not rotations:
        if not expected:
            # An expectation that was never recorded is not drift: unpinned slots
            # legitimately let the engine choose the account. The receipt stays
            # telemetry either way — it never gates parsing, counting, or PASS.
            return result("matched", "no_expectation_recorded")
        if expected == applied:
            return result("matched", "profile_matched")
        return result("cannot_verify", "unexplained_profile_drift")
    if len(chain) != len(rotations):
        return result("cannot_verify", "rotation_event_malformed")
    # No pinned expectation: a typed engine rotation on an unpinned slot walks
    # from the chain's own first hop instead of comparing against "".
    current, previous_seq = expected or str(chain[0].get("from_profile_id") or ""), None
    for row in chain:
        seq = row.get("seq")
        source = str(row.get("from_profile_id") or "")
        target = str(row.get("to_profile_id") or "")
        if (row.get("type") != "route.profile.rotated"
                or not isinstance(seq, int) or isinstance(seq, bool)
                or not target or target == source or not str(row.get("reason") or "")):
            return result("cannot_verify", "rotation_event_malformed")
        if previous_seq is not None and seq <= previous_seq:
            return result("cannot_verify", "rotation_event_order_invalid")
        if source != current:
            return result("cannot_verify", "rotation_chain_gap")
        current, previous_seq = target, seq
    if current != applied:
        return result("cannot_verify", "rotation_terminal_mismatch")
    return result("typed_rotation", "typed_rotation_chain", chain[-1])


def review_thread_receipt(
    gateway: Any, thread_id: str, run_id: str, turn_id: str, *,
    expected_profile: str = "", applied_profile: str = "", run_names: Any = (),
) -> dict:
    """Require the completed run's exact turn/session/continuity binding.

    ``run_names`` are the run's names from its detail (``custody.held_run_names``): a turn
    answered before its run bound hands back only the job id, and the turn records the run id.
    """
    detail = gateway.get_thread(thread_id)
    turns = [row for row in (detail.get("turns") or []) if isinstance(row, dict)]
    names = {run_id, *run_names}
    turn = next(
        (row for row in reversed(turns)
         if (
             str(row.get("runId") or "") in names
             and (not turn_id or str(row.get("id") or "") == turn_id)
         )),
        None,
    )
    if turn is None:
        from ouroboros.review_execution import ReviewRouteUnavailable

        raise ReviewRouteUnavailable(
            f"Claudexor thread {thread_id} does not bind completed run {run_id}",
            code="review_thread_receipt_missing",
        )
    turn_id = str(turn.get("id") or turn_id)
    return {
        "thread_id": thread_id, "turn_id": turn_id, "run_id": run_id,
        "head_run_id": str((detail.get("thread") or {}).get("headRunId") or ""),
        "continuity": turn.get("continuity") or {},
        "profile_continuity": profile_continuity_receipt(
            expected_profile, applied_profile, profile_rotation_receipts(gateway, run_id),
        ),
        "sessions": [
            {
                "id": str(row.get("id") or ""),
                "harness_id": str(row.get("harnessId") or ""),
                "profile_id": str(row.get("profileId") or ""),
                "state": str(row.get("state") or ""),
            }
            for row in (detail.get("sessions") or []) if isinstance(row, dict)
        ],
    }


def collected_plan_thread_facts(gateway, invocation, detail, run_id, observed, summary):
    """Read continuity only for the collected run's recorded thread. A gap (``no_transport`` without a ``gateway``) never
    discards its reply and names the thread only as the prior one: an address is no receipt of its continuation."""
    from ouroboros.delegate_custody_usage import held_run_names

    body = invocation.get("request") or {}
    thread_id = str(body.get("_thread_id") or "")
    auth = summary.get("authRoute")
    facts = {"auth_route_receipt": auth} if isinstance(auth, dict) else {}
    if not thread_id:
        return facts  # an unthreaded invocation has no conversation to continue
    gap = {"prior_thread_id": thread_id, "run_id": run_id, "status": "unavailable"}
    if gateway is None:
        return {**facts, "review_thread_receipt": {**gap, "reason": "no_transport"}}
    try:
        receipt = review_thread_receipt(gateway, thread_id, run_id, "", run_names=held_run_names(detail, run_id),
                                        expected_profile=str(body.get("credentialProfileId") or ""),
                                        applied_profile=observed.get("profile_id", ""))
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        log.debug("Plan thread receipt unavailable for %s", run_id, exc_info=True)
        return {**facts, "review_thread_receipt": {
            **gap, "reason": getattr(exc, "code", "") or "review_thread_unreadable"}}
    return {**facts, "review_thread_id": receipt["thread_id"], "review_turn_id": receipt["turn_id"],
            "review_thread_receipt": receipt, "profile_continuity_receipt": receipt["profile_continuity"]}
