"""Exact single-use grants bind one task, source, pause and generation.
An explicit Resume checks custody, controls, money and clocks under the queue's control seam.
Grant and revocation mutate the queued carrier under the queue lock; the exact grant's
custody observation and the readability of its saved source run off-lock, as do the tree
observations of warm and answered roots.
Automatic wakes stage a blocked handoff and publish outside Q. The durable row CAS opens it.
An interrupted unconsumed grant returns to the same pause. A failed revocation keeps a typed hold.
"""
from __future__ import annotations

import contextlib
import logging
import pathlib
import time
import uuid
from functools import partial
from typing import Any, Dict, List, Optional

from ouroboros.control_actor import observed_control_stop, owner_door_bound, resume_author
from ouroboros.delegate_recovery import owner_restart_in_progress
from ouroboros.usage_origin import payer_root
from ouroboros.work_stop import (
    SELECTION_KEY, app_stop_child_hold, clear_refusal, continuation_refusal, hold_fact, release_refusal,
    retain_consumed_selection, retained_warm_sleep, saved_warm_sleep,
)
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)
# Facts of one ``observe_exact_resume`` read: the grant decides on them and records none of them.
_OBSERVATION_ONLY = ("resume_fence_id", "local_resume_blockers", "start_money_refusal", "wake_allowance",
                     "verified_source_ref", "app_stop_basis", "app_stop_refusal", "author_contract")


def _source_readable(result_root: pathlib.Path, task_id: str, ref: Any) -> Optional[bool]:
    """The saved work read whole and verified: ``False`` damaged or gone, ``None`` it cannot be read now."""
    from ouroboros.artifacts import read_actor_source_bytes

    try:
        read_actor_source_bytes(result_root, task_id, ref)
        return True
    except Exception as exc:
        return False if isinstance(exc, (FileNotFoundError, ValueError)) else None  # EvidenceCorrupt is a ValueError


def observe_exact_resume(q, task, task_id, result_root, *, gaps, fence=None):
    """Off-lock custody for this saved task. Return its observation or an immediate refusal.

    Every saved reason is observed, a known sleep included: a money pause also asks its unconfirmed runs
    to stop (``request_stop``); an owner Pause or a retained sleep/authority park observes without cancelling.
    Money, Stop and the explicit choice about an unconfirmed start are decided on this observation by the grant.
    ``fence`` is the tree's owner Pause as this Resume read it when it picked the row; else it is read here.
    """
    from ouroboros.budget_pause import saved_budget_pause
    from ouroboros.control_actor import child_request_dispatch
    from ouroboros.owner_pause import fence_closed, read_fence
    from ouroboros.sleep_custody import RETAINED_REASONS
    from ouroboros.task_results import load_task_result
    from ouroboros.usage_admission import global_limit_refusals
    from supervisor.continuation_admission import action_writers
    from supervisor.budget_resume_unstarted import observe_app_stop_resume
    from supervisor.owner_pause_resume import observe_resume_task_runs
    from supervisor.events_budget import _root_resume_grants, _root_resume_state

    if task.get("_prior_terminal_unchecked"):  # its worker may have ended on its own drive, which has yet to answer
        return None, {"ok": False, "error": "saved_work_unverified"}
    tree = str(task.get("root_task_id") or task_id)
    try:
        fence = read_fence(result_root, tree) if fence is None else fence
        requester, phase = child_request_dispatch(task_id)
        source = _root_resume_state(q, tree, result_root) if phase and app_stop_child_hold(task, tree) else None
        lent = _root_resume_grants(source)[0] if source is not None else {}
        app_stop = source is not None and (not lent or requester not in (tree, task.get("parent_task_id")))
    except Exception:
        return None, {"ok": False, "error": "owner_pause_custody_unreadable"}
    if not app_stop:  # ordinary exact grants decide on the tariff warmed at their payer's reached limit
        with contextlib.suppress(Exception):
            global_limit_refusals({"": task}, root=result_root, read="fetch" if owner_door_bound() else "warm")
    reason = str(task["_budget_pause"].get("reason") or "")
    closed = fence_closed(fence)
    owner_paused = closed or reason == "owner"  # the owner's fence can overlay a budget/sleep checkpoint
    external = observe_resume_task_runs(result_root, task_id, task=task, tree=tree, fence=fence,
        reason="budget_resume_uncovered_cost", request_stop=not (owner_paused or reason in RETAINED_REASONS))
    external["resume_fence_id"] = fence_id = str(fence.get("fence_id") or "")
    if source is not None:
        external["app_stop_basis"] = (source["basis"], lent)  # a held root's own Resume lends under the same basis
    if app_stop:
        external["app_stop_refusal"] = observe_app_stop_resume(q, task, tree, exact=True)
    cp = task["_budget_pause"].get("checkpoint")
    cands = ([(str(cp.get("pause_id") or task["_budget_pause"].get("pause_id") or ""), cp["source_ref"])]
             if isinstance(cp, dict) and cp.get("source_ref") else [])
    try:
        durable_row = saved_budget_pause(load_task_result(result_root, task_id, strict=True) or {})
    except Exception:
        durable_row = {}
    if isinstance(durable_row, dict) and durable_row.get("source_ref"):
        pair = (str(durable_row.get("pause_id") or ""), durable_row["source_ref"])
        if not any(p == pair[0] and r == pair[1] for p, r in cands):
            cands.append(pair)
    if cands:
        external["verified_source_ref"] = [(pid, sref, _source_readable(result_root, task_id, sref))
                                           for pid, sref in cands]
    # A saved loop is not proof that its handed tools/processes ended.
    try:
        blockers = action_writers(q, tree, drive_root=result_root, gaps=gaps if owner_paused else None,
                                  owner_pause_fence_id=fence_id if closed else "")
    except Exception as exc:
        return None, {"ok": False, "error": "owner_pause_custody_unreadable", "detail": type(exc).__name__}
    # Deciding an ordinary start held by a global checkpoint spends tree authority as in a root-scoped Resume.
    if (any(isinstance(run, dict) and run.get("ordinary_start") for run in external.get("runs") or ())
            or (closed and any(b.get("ordinary_start") for b in blockers))):
        external["start_money_refusal"] = _root_money_refusal(result_root, task, tree)
    if owner_paused:
        external["owner_pause_tree"] = {"fence": fence, "blockers": blockers}
    if closed:
        return external, None  # the grant revalidates the fence before using the observation
    # After the fence reopens, a selected child's own local sender still owns its call.
    observed_separately = {"running_member", "dispatchable_member", "delegated_run"}
    local = [b for b in blockers if not b.get("task_id") or
             (b["task_id"] == task_id and b.get("kind") not in observed_separately and not b.get("review_owned"))]
    if local:
        external["local_resume_blockers"] = local
    if allowance := _observe_wake_allowance(q, task, result_root):
        external["wake_allowance"] = allowance
    return external, None


def _observe_wake_allowance(q, task, root):
    """What a wake stopped at its daily allowance may be given, observed off Q for the grant to rebind. Only a PROVEN stop
    is observed: any other pause is an ordinary Resume no forecast refuses, and an older locator of a proven stop answers
    ``selection_authority_changed`` (read again). A live grant is observed as the pause it returns to: whether a queue
    row carries it is decided once, under Q (``_retire_orphaned_grant``), and ``_wake_allowance_at_grant`` binds the
    observation to that pause and grant."""
    from ouroboros.budget_pause import (
        RAIL_DISPATCH_REFUSED, RAIL_GRACEFUL_CEILING, STATE_PAUSED, STATE_RESUME_GRANTED, saved_budget_pause,
    )
    from ouroboros.consciousness_allowance import (allowance_resume_decision, allowance_stopped,
                                                  fenced_allowance_members, wake_ceiling_metadata)
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.contracts.task_contract import normalize_budget_profile
    from ouroboros.control_actor import owner_door_bound
    from ouroboros.task_results import load_task_result

    tid, point = task["id"], task["_budget_pause"]
    if (not owner_door_bound() or not is_own_clock_wake(task.get("metadata")) or task.get("parent_task_id")
            or (task.get("root_task_id") or tid) != tid or hold_fact(task) is not None
            or point.get("rail") not in {RAIL_GRACEFUL_CEILING, RAIL_DISPATCH_REFUSED}):
        return {}
    locator = point.get("checkpoint") or {}
    identity = {key: locator.get(key) for key in ("pause_id", "pause_generation", "source_ref")}
    try:
        result = load_task_result(root, tid, strict=True) or {}
        pause = saved_budget_pause(result)
        metadata = wake_ceiling_metadata(result)
        if not metadata:  # a queue carrier before results included the start stamp
            metadata = task.get("metadata") or {}
        contract = result.get("task_contract") or task.get("task_contract") or {}
        if normalize_budget_profile(contract.get("budget_profile")).get("cost_hard_stop_pct") is not None:
            return {}  # explicit profiles retain their own Resume rules
        with q._queue_lock:
            fence = (q.BUDGET_ROOT_FENCES.get(tid) or {}).copy()
        grant = pause.get("grant") if isinstance(pause.get("grant"), dict) else {}
        live = pause.get("state") == STATE_RESUME_GRANTED and not grant.get("revoked_at")
        orphan = str(grant.get("grant_id") or "") if live else ""
        standing = {**pause, "state": STATE_PAUSED} if orphan else pause
        fence_id = point.get("fence_id") if (fence.get("fence_id") == point.get("fence_id")
                                            and fence.get("cause") != "owner_pause") else ""
        members = fenced_allowance_members(root, tid, fence_id) if fence_id else ()
        if not allowance_stopped(metadata, standing, members):
            return {}
        if any(pause.get(k) != v for k, v in identity.items()):
            return {**identity, "error": "selection_authority_changed"}
        return {**identity, "root_fence_id": fence_id, **({"orphan_grant_id": orphan} if orphan else {}),
                **allowance_resume_decision(root, task, standing)}
    except Exception:
        log.debug("Exact wake allowance could not be read for %s", tid, exc_info=True)
        return {**identity, "error": "consciousness_allowance_unknown"}


def _wake_allowance_at_grant(q, root, task, row, external, *, explicit):
    """Rebind the strict, off-lock money observation to the pause (and the uncarried grant) granting it under Q; its
    ``available_now_usd`` travels beside the cumulative ceiling and never replaces it."""
    renewal = (external or {}).get("wake_allowance") if explicit else None
    if not renewal:
        return {}, None
    from ouroboros.consciousness_allowance import RESUMED_ALLOWANCE_KEY
    from ouroboros.consciousness import panic_blocks_wake
    from ouroboros.runtime_limits import get_consciousness_daily_usd
    from ouroboros.work_stop import owner_fence_state
    from supervisor.state import control_value

    refusal = lambda error: ({}, {"ok": False, "error": error})  # noqa: E731
    if any(row.get(key) != renewal[key] for key in ("pause_id", "pause_generation", "source_ref")):
        return refusal("selection_authority_changed")
    if (orphan := renewal.get("orphan_grant_id")) and str((row.get("grant") or {}).get("grant_id") or "") != orphan:
        return refusal("selection_authority_changed")
    if (fence_id := renewal.get("root_fence_id")) and (q.BUDGET_ROOT_FENCES.get(task["id"]) or {}).get("fence_id") != fence_id:
        return refusal("selection_authority_changed")
    if stopped := owner_fence_state(root, task, task["id"]):
        return refusal("owner_pause_custody_unreadable" if stopped == "unknown" else "selection_authority_changed")
    known, enabled = control_value(q.load_state(), "bg_consciousness_enabled")
    if not known:
        return refusal("consciousness_allowance_unknown")
    if enabled is not True or panic_blocks_wake(root):
        return refusal("consciousness_disabled")
    if renewal.get("error"):
        return refusal(renewal["error"])
    if renewal["window_limit_usd"] != get_consciousness_daily_usd():
        return refusal("consciousness_allowance_unknown")
    return {RESUMED_ALLOWANCE_KEY: {key: renewal[key] for key in (
        "additional_usd", "ceiling_usd", "source", "available_now_usd") if key in renewal}}, None


def grant_exact_budget_resume(task: Dict[str, Any], pause: Dict[str, Any],
                              *, selected_by: str = "",
                              external: Optional[Dict[str, Any]] = None, panic_only: bool = False,
                              panic_money=None, after_grant: Optional[contextlib.ExitStack] = None) -> Dict[str, Any]:
    if selected_by in {"sleep_wake", "authority_readable"}:
        return {"ok": False, "error": "sleep_policy_required"}
    return _grant_exact_resume(task, pause, selected_by=selected_by, external=external,
                               panic_only=panic_only, panic_money=panic_money, after_grant=after_grant)


def grant_exact_sleep_resume(task: Dict[str, Any], pause: Dict[str, Any],
                             *, external: Dict[str, Any], batch=None) -> Dict[str, Any]:
    """Readiness acts through the host regardless of which caller observed it."""
    from ouroboros.control_actor import host_control
    with host_control():
        return _grant_exact_resume(task, pause, external=external, sleep_wake=True, batch=batch)


def _sleep_policy_allows(task, row, result_root):
    from supervisor import queue as q
    from supervisor.sleep_wake import _vetoed, authority_readable
    from ouroboros.installation_stop import installation_panic
    if saved_warm_sleep(row) or _vetoed(q, task) or installation_panic(result_root):
        return False
    if row.get("reason") == "authority":
        return authority_readable(task, row, result_root)
    return row.get("reason") == "sleep" and isinstance(row.get("sleep"), dict) and bool(row.get("sleep_ready"))


def _resume_custody_refusal(result_root, task_id, row, external, owner_paused=False):
    """Exact source and off-lock custody observation must both authorize Resume."""
    from ouroboros.budget_pause import EXTERNAL_STOP_CONFIRMED, set_budget_pause
    from ouroboros.consciousness_controls import panic_blocks_wake
    from ouroboros.sleep_custody import RETAINED_REASONS, return_allowed

    vsrc = external.pop("verified_source_ref", None) if isinstance(external, dict) else None
    if isinstance(vsrc, list):
        pid = str(row.get("pause_id") or "")
        matched = next((e for e in vsrc if isinstance(e, tuple) and len(e) == 3
                        and e[0] == pid and e[1] == row["source_ref"]), None)
        if matched is None:
            return {"ok": False, "error": "selection_authority_changed"}
        readable = matched[2]
    else:
        readable = _source_readable(result_root, task_id, row["source_ref"])
    if not readable:
        return {"ok": False, "error": "pause_source_unreadable", "action": "retry_or_cancel" if readable is None else "cancel_or_new_run"}
    # Custody observed outside the queue lock by the caller, else read now.
    if not isinstance(external, dict):
        return {"ok": False, "error": "custody_observation_required"}
    if external.get("custody_read") != "ok":
        return {"ok": False, "error": "external_custody_unreadable",
                "detail": str(external.get("error") or ""), "action": "retry_or_cancel"}
    # ``stop_confirmed`` is the only terminal fact; every other run stays under custody.
    # An owner Pause's started critic is not the member's own writer: it finishes separately, its result collected
    # later (owner 2026-10-08, full variant), whatever saved row the Pause's closed fence overlays; an authority park
    # leaves a started panel's run to its controller. A review that cannot apply to the work is never a writer.
    reason = str(row.get("reason") or "")
    panel_owned = owner_paused or reason in {"owner", "authority"}
    unsettled = [run for run in (external.get("runs") or [])
                 if isinstance(run, dict) and str(run.get("state") or "") != EXTERNAL_STOP_CONFIRMED
                 and not (panel_owned and run.get("review_owned")) and run.get("independent_review") is not True]
    if unsettled and reason in RETAINED_REASONS:
        if panic_blocks_wake(result_root):  # it ends every delegated run: none is given back live
            return {"ok": False, "error": "installation_panic_pending"}
        cold_sleep = reason == "sleep" and row.get("external_custody")  # its receipt answers for every open run
        if return_allowed(task_id, row, external if cold_sleep else {**external, "runs": unsettled}):
            unsettled = []  # same author's retained dependency, not a stop receipt
    if unsettled:
        try:
            seen = {key: value for key, value in external.items() if key not in _OBSERVATION_ONLY}
            set_budget_pause(result_root, task_id, {**row, "external_runs": seen},
                             expected_pause_id=str(row.get("pause_id") or ""), expected_state=str(row.get("state") or ""))
        except Exception:
            log.debug("Fresh custody observation could not be recorded on %s", task_id, exc_info=True)
        return {"ok": False, "error": "external_runs_unsettled",
                "runs": [{key: run[key] for key in ("run_id", "state", "stop_outcome", "task_id", "invocation_id",
                                                    "ordinary_start", "resume_decisions") if key in run} for run in unsettled],
                "action": ("wait_for_delegated_runs_to_settle" if reason in RETAINED_REASONS
                           else "wait_for_delegated_runs_to_settle_or_cancel_them")}
    return None


def _owner_resume_fence(result_root, task_id, external, *, actor, root_task_id="", selected_by=""):
    """Bind the fresh whole-tree observation to the still-closed owner fence."""
    from ouroboros.owner_pause import fence_closed, read_fence, same_pause
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    root_task_id = root_task_id or task_id
    observed = (external or {}).get("owner_pause_tree") or {}  # none for a fence observed open: a Pause since is newer
    if observed.get("error") or "resume_fence_id" not in (external or {}):
        return "", {"ok": False, "error": "owner_pause_custody_unreadable"}
    try:
        if not actor:
            origin = load_task_result(result_root, root_task_id, strict=True) or {}
            if selected_by or origin.get("status") not in _TRULY_TERMINAL_STATUSES:
                return "", {"ok": False, "error": "root_still_paused", "root_task_id": root_task_id}
        current_fence = read_fence(result_root, root_task_id)
    except Exception:
        return "", {"ok": False, "error": "owner_pause_custody_unreadable"}
    if not (fence_closed(current_fence) and same_pause(observed.get("fence") or {}, current_fence)):
        return "", {"ok": False, "error": "selection_authority_changed"}
    if blockers := _owner_pause_blockers(observed.get("blockers")):
        return str(current_fence["fence_id"]), {"ok": False, "error": "owner_pause_effects_unsettled",
                    "blockers": blockers, "action": "wait_for_effect_settlement"}
    return str(current_fence.get("fence_id") or ""), None


def _owner_pause_blockers(blockers: Any) -> List[Dict[str, Any]]:
    """The tree custody an owner Pause's Resume waits for: everything except the
    reviewers the Pause lets finish (their delegated runs and model sends)."""
    from supervisor.owner_pause_control import review_finishing

    return [b for b in (blockers or []) if isinstance(b, dict) and not review_finishing(b)]


def _resume_actor(root, tree, task_id):
    """Cascade Stop belongs to the logical root and single Stop to the selected physical attempt."""
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.owner_pause import root_actor

    try:
        if any(cancel_pending(root, tid, strict=True) for tid in {tree, task_id}):
            return False, {"ok": False, "error": "cancel_intent_active"}
    except Exception:
        return False, {"ok": False, "error": "cancellation_authority_unavailable"}
    try:
        return root_actor(root, tree, task_id, strict=True), None
    except Exception:
        return False, {"ok": False, "error": "owner_pause_custody_unreadable"}


def _exact_custody_refusal(root, tree, task_id, row, external, fence_id, tree_refusal, actor):
    from ouroboros.delegate_resume import decide
    from ouroboros.owner_pause import read_fence

    if not isinstance(external, dict):
        return {"ok": False, "error": "custody_observation_required"}
    observed_id, local = external.get("resume_fence_id"), external.get("local_resume_blockers", [])
    external = {k: v for k, v in external.items()
                if k not in _OBSERVATION_ONLY or k == "verified_source_ref" and v is not None}
    own = _resume_custody_refusal(root, task_id, row, external, bool(fence_id))
    if own and own["error"] != "external_runs_unsettled":
        return own
    blockers = list((tree_refusal or {}).get("blockers") or local)
    for run in (own or {}).get("runs", ()):
        if not any(b.get("kind") == "delegated_run" and all(b.get(k) == v for k, v in run.items()) for b in blockers):
            blockers.append({"kind": "delegated_run", **run})
    if observed_id is not None and not fence_id:  # observed open: a Pause since then, lifted or not, has its own id
        try:
            current_id = str(read_fence(root, tree).get("fence_id") or "")
        except Exception:
            return {"ok": False, "error": "owner_pause_custody_unreadable"}
        if current_id != observed_id:
            return {"ok": False, "error": "selection_authority_changed"}
    cause = tree_refusal or ({} if local else own) or {}
    refusal = decide(root, tree, task_id, blockers, fence_id=observed_id or fence_id,
                     pause_id=row["pause_id"], tree_actor=actor, error=cause.get("error", "owner_pause_effects_unsettled"),
                     action=cause.get("action", "wait_for_effect_settlement"))
    if refusal and refusal["error"] == "external_runs_unsettled":
        refusal["runs"] = [{k: v for k, v in block.items() if k != "kind"} for block in refusal["blockers"]]
    return refusal


def _restart_or_update_refusal(q: Any, task: Any) -> Optional[Dict[str, Any]]:
    """No Resume while an owner Restart runs, or while an update holds repo-writer admission closed (#2191).

    It answers and tells no chat: the door that was pressed says the words (``work_stop.resume_outcome``), and a
    sleeper the host wakes by itself is asked again on a later pass, which is no news to a person."""
    from supervisor import workers
    if owner_restart_in_progress(q.DRIVE_ROOT):
        return {"ok": False, "error": "restart_no_resume", "action": "wait_or_cancel"}
    reason = str(getattr(q, "repo_writer_admission_closed", workers.repo_writer_admission_closed)() or "")
    if (not reason and not (isinstance(task, dict) and isinstance(meta := task.get("metadata"), dict)
                            and "managed_update" in meta)) or (isinstance(task, dict) and getattr(
            q, "repo_writer_task_allowed", workers.repo_writer_task_allowed)(task)):
        return None
    return {"ok": False, "error": "update_in_progress", "reason": reason, "action": "resume_after_restart"} if reason else {"ok": False, "error": "selection_authority_unavailable"}


def panic_resume_refusal(q, task, expected, selected_by):
    """A group press can select this occurrence, not the fence or pause underneath it."""
    from ouroboros.control_actor import accepted_unknown, owner_door_bound, panic_release_bound
    from ouroboros.installation_stop import installation_panic
    from ouroboros.work_stop import panic_hold_id, provisional_warm_hold, record_policy
    from supervisor.exact_resume_publication import recover_unpublished_hold
    from supervisor.restart_retention import panic_recorded

    if provisional_warm_hold(task) or (expected and expected == panic_hold_id(task) and continuation_refusal(task)
                                       and saved_warm_sleep(task.get("_budget_pause") or {})):
        if panic_recorded(q.DRIVE_ROOT):
            return {"ok": False, "error": "installation_panic_pending"}
        changed = recover_unpublished_hold(task, None, pathlib.Path(payer_root(task, q.DRIVE_ROOT)))
        if changed is None:
            return {"ok": False, "error": "selection_authority_unavailable"}
        if changed and not expected and owner_door_bound():
            return {"ok": False, "error": "selection_authority_changed"}
    if not expected and record_policy(hold_fact(task))["cause"] != "panic":
        return None
    if selected_by or not (owner_door_bound() or panic_release_bound()):
        return {"ok": False, "error": "panic_requires_owner_resume"}
    if not owner_door_bound():  # a wake's release on my human's Turn on: asked again here, where the grant is made
        from supervisor.panic_choice import choice_stands, parent_refusal
        if not choice_stands(q, task):
            return {"ok": False, "error": "panic_selection_changed"}
        if refusal := parent_refusal(q, task):
            return refusal
    if expected and accepted_unknown():
        return {"ok": False, "error": "invalid_panic_selection"}
    try:
        if panic_recorded(q.DRIVE_ROOT) or installation_panic(q.DRIVE_ROOT, strict=True):
            return {"ok": False, "error": "installation_panic_pending"}
    except (OSError, UnicodeError):
        return {"ok": False, "error": "selection_authority_unavailable"}
    if expected and panic_hold_id(task) != expected:
        return {"ok": False, "error": "panic_selection_changed"}
    return _panic_member_refusal(q, task) if expected else None


def _panic_member_refusal(q, task):
    from ouroboros.owner_pause import read_fence
    from ouroboros.work_stop import interrupted_owner_resume, owner_fence_state, pause_marker

    root = str(task.get("root_task_id") or task["id"])
    drive = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    latch = q.BUDGET_ROOT_FENCES.get(root) or {}
    latched = latch.get("status") in {"active", "paused"}
    refused = {"ok": False, "error": "selection_owner_held"}
    unknown = {"ok": False, "error": "selection_authority_unavailable"}
    if (marker := pause_marker(task)) and marker.get("reason") not in {"sleep", "authority"}:
        return refused
    if latched and latch.get("cause") != "owner_pause":
        return refused
    owner = owner_fence_state(drive, task, task["id"])
    if owner == "unknown":
        return unknown
    from ouroboros.control_actor import panic_release_bound
    if panic_release_bound():  # a wake's choice never passes the owner's own Pause on the tree, interrupted or not
        return refused if (owner or latched) else None
    interrupted = interrupted_owner_resume(drive, task, task["id"])
    if interrupted is None:
        return unknown
    if not (owner or latched):
        return None
    if not interrupted:
        return refused
    # Queue control recognizes the same interrupted member choice. A queue
    # latch is redundant only if it describes that very owner fence.
    if latched:
        try:
            if not latch.get("fence_id") or latch["fence_id"] != read_fence(drive, root).get("fence_id"):
                return refused
        except Exception:
            return unknown
    return None


def panic_selection_lock(q, task, expected, selected_by, *, wake=False):
    """The Panic selection's and an own wake's allowance grant's recheck under Q and the tree's Pause lock."""
    from contextlib import contextmanager, ExitStack
    from ouroboros.control_actor import panic_release_bound
    from ouroboros.owner_pause import LaunchBusy, launch_lock

    @contextmanager
    def locked():
        with ExitStack() as held:
            locked_tree = None
            # A Pause can close its durable fence off Q. Share its launch lock, never wait for it under Q.
            if (expected or wake) and task:
                tree = (pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT),
                        str(task.get("root_task_id") or task["id"]))
                try:
                    held.enter_context(launch_lock(*tree, wait=False))
                    locked_tree = tree
                except LaunchBusy:
                    yield {"ok": False, "error": "selection_authority_unavailable"}, None
                    return
            if expected and panic_release_bound():  # a wake's choice: an Off waits for this grant, or refuses it
                from supervisor.panic_choice import grant_lock
                held.enter_context(grant_lock())
            yield panic_resume_refusal(q, task, expected, selected_by), locked_tree

    return locked()


def panic_working_resume_refusal(q, task, result_root, task_id, money):
    """A held working/unsent row uses the same clock and fresh money rules as exact Resume."""
    executed = max(float(task.get(key) or 0) for key in ("_execution_handoff_sec", "_execution_consumed_sec"))
    return (_restart_or_update_refusal(q, task)
            or resume_clock_refusal(task, executed, time.time())
            or _panic_money_refusal(money, check_tree=True))


def resume_warm_owner_pause_root(task_id: str, *, selected_by: str = "", gaps: Optional[List[Dict[str, str]]] = None,
                                 asked: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """The owner's Resume of a tree whose ROOT parked WARM under its Pause; None when not one.

    Nothing was re-queued for such a root: its worker keeps the stack while a
    started critic finishes (owner 2026-10-08, full variant), so there is no
    exact grant to mint on a pause row. The same refusals apply as for a cold
    root (Restart/Panic hold, a live Stop, unsettled task-owned custody, global
    money and the root tree's own cap); then ONE single-use ``resume_grant`` is
    recorded on the fence as it is released, the queue latch is lifted, cold
    descendants become eligible exactly as after a cold root's Resume (owner
    Q9), and the parked worker wakes itself on the open fence. A warm CHILD
    under a terminal root is selected into ``selected_members`` the same way;
    under a live root it answers ``root_still_paused``. ``gaps`` receives the
    damaged rows its tree census ties to no tree; ``asked``: see ``later_pause``.
    """
    from ouroboros.owner_pause import (
        FENCE_RELEASED, fence_closed, later_pause, launch_lock, read_fence, same_pause, set_fence_state,
    )
    from ouroboros.model_wait import execution_elapsed_seconds
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
    from supervisor import queue as q
    from supervisor.owner_pause_resume import resume_writers
    from supervisor.events_budget import (
        _root_resume_state, hold_root_resume_descendants,
    )
    from supervisor.owner_pause_control import (
        _warm_paused_direct_turn, complete_owner_pause_latch, warm_paused_member,
    )
    from supervisor.state import budget_remaining
    from supervisor.workers import direct_chat_turn

    task_id = str(task_id or "").strip()
    with q._queue_lock:
        meta = q.RUNNING.get(task_id)
        task = dict(meta.get("task") or {}) if isinstance(meta, dict) else {}
    direct = None if task else direct_chat_turn(task_id)
    task = task or dict(direct or {})
    if not task:
        return None
    result_root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    if refusal := release_refusal(observed_control_stop(
            result_root, task, budget=q.BUDGET_ROOT_FENCES), resume_author()):
        return refusal
    root_task_id = str(task.get("root_task_id") or task_id)
    try:
        fence = read_fence(result_root, root_task_id)
    except Exception:
        return {"ok": False, "error": "owner_pause_custody_unreadable"}
    # A pooled member's parked row rides RUNNING; a direct actor's only its durable row.
    warm = warm_paused_member(meta) if direct is None else _warm_paused_direct_turn(result_root, task_id)
    tree_selection = bool(fence.get("state") == FENCE_RELEASED and (fence.get("resume_grant") or {}).get("tree_only"))
    if not (fence_closed(fence) or tree_selection) or not warm:
        return None
    fence_id = str(fence.get("fence_id") or "")
    if refusal := (later_pause(asked, result_root, root_task_id, fence)
                   or _restart_or_update_refusal(q, task)):
        return refusal
    actor, refusal = _resume_actor(result_root, root_task_id, task_id)
    if refusal:
        return refusal
    if not actor:
        try:
            origin = load_task_result(result_root, root_task_id, strict=True) or {}
        except Exception:
            return {"ok": False, "error": "owner_pause_custody_unreadable"}
        if (selected_by and not tree_selection) or origin.get("status") not in _TRULY_TERMINAL_STATUSES:
            return {"ok": False, "error": "root_still_paused", "root_task_id": root_task_id,
                    "action": "resume_root_first"}
    try:
        blockers = _owner_pause_blockers(resume_writers(
            q, root_task_id, drive_root=result_root, owner_pause_fence_id=fence_id, gaps=gaps, selected=task_id))
    except Exception as exc:
        return {"ok": False, "error": "owner_pause_custody_unreadable", "detail": str(exc)[:200]}
    refusal = (_global_money_refusal(q, budget_remaining, [task], result_root)
               or _root_money_refusal(result_root, task, root_task_id))
    if refusal:
        return refusal
    try:
        with q._queue_lock:
            root_state = _root_resume_state(q, root_task_id, result_root, actor_id=task_id if actor else None)
            clock = {key: meta[key] for key in ("started_at", "budget_paused_sec", "model_wait_quota_clock",
                                              "sleep_parked_at") if isinstance(meta, dict) and key in meta}
    except Exception:
        return {'ok': False, 'error': 'owner_pause_custody_unreadable'}
    from ouroboros.delegate_resume import decide, decisions_in_use
    record = load_task_result(result_root, task_id) or {}
    wait = record.get("owner_wait") or {}
    wait_id = str(wait.get("wait_id") or "")
    blocked_at = _warm_pause_clock_at(clock, wait)
    if direct is not None and "_execution_owner" not in task and record.get("execution_owner"):
        task["_execution_owner"] = record["execution_owner"]
    # Check at confirmation, not at the offer or before custody observation. Execution
    # stops at the park boundary; the calendar deadline does not. Neither a choice nor
    # a warm grant may acquire authority from an already ended clock.
    now = time.time()
    if refusal := resume_clock_refusal(task, execution_elapsed_seconds(
            {**wait, **clock, "task": task}, min(now, blocked_at) if blocked_at is not None else now), now):
        return refusal
    if refusal := decide(result_root, root_task_id, task_id, blockers, fence_id=fence_id,
                         wait_id=wait_id, tree_actor=actor):
        return refusal
    from ouroboros.presence_carrier import kept_allowance_lift, lift_allowance, lifted_record, owner_allowance_lift
    # A warm stack's record is its durable row (its queue row may be a lane seed). The owner's decision lands there and on
    # its queue row with this release; every warm grant carries it to the stack, which a newer Pause may have parked
    # before it took an earlier grant up (#2566).
    lift = {} if selected_by or not actor else owner_allowance_lift(record, result_root)
    decision = lift or kept_allowance_lift(record)
    grant = {"by": resume_author(), "grant_id": uuid.uuid4().hex, "granted_at": utc_now_iso(),
             **({"accepted_start_risks": risks} if (risks := decisions_in_use(task_id)) else {}),
             "granted_at_ts": time.time(), "single_use": True, "selected_by": str(selected_by or "owner"),
             "authority": "explicit_resume",
             'root_resume_basis': root_state['basis'], "generation": int(fence.get("generation") or 0), "warm": True,
             **({"producer_allowance_lifted": decision} if decision else {})}
    projected = None
    if actor:
        # The census above passed never-started members on the durable fence alone when the
        # Pause was ``latch_pending``. Complete its latch BEFORE the release: the lift below
        # then holds them for explicit selection (Q9) exactly as after a projected latch.
        with q._queue_lock:
            projected = complete_owner_pause_latch(root_task_id, fence)
    try:
        with launch_lock(result_root, root_task_id):
            current = read_fence(result_root, root_task_id)
            if wait_id and decisions_in_use(task_id):
                parked = (load_task_result(result_root, task_id, strict=True) or {}).get("owner_wait") or {}
                if parked.get("wait_id") != wait_id or not warm_paused_member({"owner_wait": parked}):
                    return {"ok": False, "error": "selection_authority_changed"}
            selected, state = dict(current.get("selected_members") or {}), str(current.get("state") or "")
            kept = same_pause(fence, current) and selected.get(task_id) == (fence.get("selected_members") or {}).get(task_id)
            if kept and actor:
                set_fence_state(result_root, root_task_id, fence_id=fence_id, state=FENCE_RELEASED, expected_state=state,
                                release_reason="owner_resume", resume_grant=grant,
                                row_update=(lambda row: lifted_record(row, lift)) if lift else None)
            elif kept:
                selected[task_id] = {"grant_id": grant["grant_id"], "selected_at": grant["granted_at"], "warm": True}
                set_fence_state(result_root, root_task_id, fence_id=fence_id, state=state, expected_state=state,
                                selected_members=selected)
    except Exception as exc:
        return {"ok": False, "error": "grant_not_recorded", "detail": str(exc)[:200]}
    if not kept:
        if projected and not (fence_closed(current) and str(current.get("fence_id") or "") == fence_id):
            with q._queue_lock:  # its generation ended meanwhile: withdraw the latch completed for it
                if (q.BUDGET_ROOT_FENCES.get(root_task_id) or {}).get("fence_id") == fence_id:
                    q.BUDGET_ROOT_FENCES.pop(root_task_id, None)
        return {"ok": False, "error": "selection_authority_changed"}
    held_siblings: List[str] = []
    if actor:
        with q._queue_lock:
            if lift and isinstance((q.RUNNING.get(task_id) or {}).get("task"), dict):
                lift_allowance(q.RUNNING[task_id]["task"], lift)  # the row a later park keeps, published below
            latch = q.BUDGET_ROOT_FENCES.get(root_task_id)
            if isinstance(latch, dict) and latch.get("cause") == "owner_pause" and str(latch.get("fence_id") or "") == fence_id:
                # This newer warm grant supersedes the root's queue carriers,
                # not its consumed durable history. Mutate the LIVE row, not
                # the observation copy above; a newer latch keeps its fields.
                live = (q.RUNNING.get(task_id) or {}).get("task")
                if isinstance(live, dict):
                    live.pop('_budget_pause_resume', None)
                    # The released durable fence now holds this warm grant: it is the row's queue selection.
                    basis = {**root_state['basis'], 'owner': {
                        **root_state['basis']['owner'],
                        'grant_id': grant['grant_id'],
                        'grant_generation': int(grant['generation']),
                        'revoked': False,
                    }}
                    live[SELECTION_KEY] = {
                        'by': grant['by'], 'selected_by': 'owner',
                        'selected_at': grant['granted_at'],
                        'root_task_id': root_task_id,
                        'root_grant_id': grant['grant_id'],
                        'root_resume_generation': int(grant['generation']),
                        'root_resume_basis': basis,
                    }
                q.BUDGET_ROOT_FENCES.pop(root_task_id, None)
                held_siblings, _markers, _rebound = hold_root_resume_descendants(
                    q, root_task_id, latch, grant, actor_id=task_id)
            persisted = q.publish_queue_snapshot(reason="owner_pause_warm_resumed")  # durable before release
    else:
        persisted = True
    q.append_jsonl(q.DRIVE_ROOT / "logs" / "events.jsonl",
                   {"ts": utc_now_iso(), "type": "owner_pause_resumed", "task_id": task_id,
                    "root_task_id": root_task_id, "fence_id": fence_id, "grant_id": grant["grant_id"],
                    "warm": True, "selected_by": grant["selected_by"], "held_siblings": held_siblings,
                    "owner_visible": True, "toast_once": f"{task_id}:owner-resume:{grant['grant_id']}"})
    return {"ok": True, "task_id": task_id, "root_task_id": root_task_id, "warm": True,
            "grant_id": grant["grant_id"], "held_siblings": held_siblings, "snapshot_persisted": bool(persisted)}


def resume_clock_refusal(task, executed_sec, now):
    from ouroboros.config import resolve_task_execution_timeout_sec
    from supervisor.queue_timeouts import _task_deadline_ts

    if _task_deadline_ts(task, missing=float("inf")) <= now:
        return {"ok": False, "error": "deadline_passed"}
    ceiling = resolve_task_execution_timeout_sec(task)
    if ceiling is not None and executed_sec >= ceiling:
        return {"ok": False, "error": "lifetime_exhausted", "executed_sec": round(executed_sec, 1)}
    return None


def _warm_pause_clock_at(clock, wait):
    from ouroboros.deadline_utils import parse_deadline_ts

    started = clock.get("sleep_parked_at") or wait.get("sleep_started_at")
    if isinstance(started, (int, float)) and started > 0:
        return started
    parked = parse_deadline_ts((wait.get("owner_pause") or {}).get("parked_at") or wait.get("parked_at"))
    return parked.timestamp() if parked else None


def _global_money_refusal(q: Any, budget_remaining: Any, starts: List[Dict[str, Any]], root: pathlib.Path, *,
                          read: str = "") -> Optional[Dict[str, Any]]:
    """A reached global limit refuses paid admission only: a Resume proceeds when nothing it ``starts`` needs it (owner
    2A's one question, ``usage_admission.global_limit_refusals``; a money pause asks it too), and their every send
    still meets the reservation. ``root`` is the payer's (the grant's ``result_root``): its ledger decides, never the
    supervisor's default root. The owner's own door (``owner_door_bound``) reads a tariff on its request's thread;
    any other caller (the supervisor loop, a grant under Q) reads the cache, warms a cold tariff in the background and
    answers ``tariff_reading`` meanwhile."""
    from ouroboros.usage_admission import TARIFF_READING, global_limit_refusals

    try:
        # Authoritative, never the admit-only stale snapshot: a grant is money.
        remaining = budget_remaining({}, strict=True, allow_stale=False, drive_root=root)
        refused = list(global_limit_refusals(dict(enumerate(starts)), root=root, read=read or (
            "fetch" if owner_door_bound() else "warm")).values()) if remaining <= 0 else []
    except Exception:
        return {"ok": False, "error": "monetary_authority_unavailable"}
    if any(refused):
        return {"ok": False, "error": "budget_still_exhausted", "action": "increase_budget_then_resume"}
    return {"ok": False, "error": TARIFF_READING, "action": "resume_again"} if None in refused else None


def _exact_tree_money_required(pause, reason, external):
    from ouroboros.control_actor import panic_release_bound

    # A wake's choice after Panic is no owner press: the tree's cap holds for it.
    return (str(pause.get("scope") or "") == "root" or reason == "authority" or bool(panic_release_bound())
            or isinstance(external, dict) and "start_money_refusal" in external)


def observe_panic_resume_money(q, task, result_root, task_id, *, exact, external):
    """Strict reads for one press, off Q and the owner launch lock. Not an admission reservation."""
    from ouroboros.settings_setup_contract import limit_identity
    from supervisor import state

    pause = task.get("_budget_pause") or {}
    check_tree = not exact or _exact_tree_money_required(pause, pause.get("reason"), external)
    limit = limit_identity()
    tree = str(task.get("root_task_id") or task_id)
    tree_refusal = _root_money_refusal(result_root, task, tree) if check_tree else None
    global_refusal = _global_money_refusal(q, state.budget_remaining, [task], result_root)
    return limit, check_tree, global_refusal or tree_refusal


def _panic_money_refusal(observation, *, check_tree):
    from ouroboros.settings_setup_contract import limit_identity

    # The caller also revalidates the queue row and its saved control/carrier.
    # A setting change or a new month cannot reuse an observation of the old limit.
    if (observation is None or observation[0] != limit_identity()
            or check_tree and not observation[1]):
        return {"ok": False, "error": "monetary_authority_unavailable"}
    return observation[2]


def _cap_exhausted_refusal(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Name the limit that actually binds and its remedy. The work's own cap — amended or not —
    carries the conversational raise (``set_task_cost_cap``); an independent fence does not:
    that tool refuses it (``independent_cap_binds``), and one global-budget remedy never
    covers either. ``binding_axis``/``binding_source`` say which axis and provenance bound."""
    from ouroboros.pause_notices import cap_exhausted_error

    axis = snapshot.get("binding_axis") or "root"
    error = cap_exhausted_error(snapshot, axis)
    if block := snapshot.get("work_cap_block"):
        axis = block["axis"]
    action = {"root_hard_cap_exhausted": "raise_work_cap_then_resume",
              "work_cap_export_unverified": "verify_work_cap_export_then_resume",
              "work_cap_reconcile_pending": "reconcile_work_caps_then_resume"}.get(error, "resolve_limit_source_or_cancel")
    refusal = {"ok": False, "error": error, "binding_axis": axis, "action": action}
    cap = snapshot.get(f"{axis}_axis")
    if isinstance(cap, dict) and cap.get("source"):
        refusal["binding_source"] = str(cap["source"])
    return refusal


def _root_money_refusal(result_root: Any, task: Dict[str, Any], root_task_id: str) -> Optional[Dict[str, Any]]:
    from decimal import Decimal
    from ouroboros._usage_money import decimal_of, known_room
    from ouroboros.usage_admission import task_money_snapshot
    from ouroboros.usage_ledger import BillingAuthorityUnavailable

    try:
        # One fresh authoritative read of the actor's actual applicable root and group caps.
        snapshot = task_money_snapshot(result_root, task, root_task_id, strict_authority=True)
    except BillingAuthorityUnavailable as exc:
        return {"ok": False, "error": "billing_authority_unavailable", "billing_authority": exc.kind, "cause": exc.cause,
                "action": "fix_billing_authority_then_resume" if exc.kind == "unreadable" else "cancel_or_new_run"}
    except Exception:
        log.warning("Resume could not read accounting for %s", root_task_id, exc_info=True)
        return {"ok": False, "error": "root_accounting_unavailable", "action": "retry_or_cancel"}
    if not isinstance(snapshot, dict):
        return {"ok": False, "error": "root_accounting_unavailable", "action": "retry_or_cancel"}
    if (snapshot.get("integrity_degraded")
            or (snapshot.get("root_limit_usd") is not None and snapshot.get("settled_usd") is None)):
        return {"ok": False, "error": "root_accounting_degraded", "action": "retry_or_cancel"}
    if snapshot.get("work_cap_block"):
        return _cap_exhausted_refusal(snapshot)
    # Known spend decides against the actor's actual applicable root and group limits (#1487);
    # holds and another request's narrower row minimum in the reporting projection do not.
    room = snapshot.get("remaining_known_usd")
    if room is None and (limit := snapshot.get("root_limit_usd")) is not None:
        room = known_room(limit, snapshot["settled_usd"])
    if room is not None and decimal_of(room) <= Decimal("1e-9"):
        return _cap_exhausted_refusal(snapshot)
    return None


def _unlifted_record(row: Dict[str, Any], lift: Dict[str, Any]) -> Dict[str, Any]:
    """``presence_carrier.lifted_record`` undone in the write withdrawing its grant: number back, decision gone."""
    record = dict(row)
    metadata = record["metadata"] = dict(record.get("metadata") or {})
    metadata.pop("producer_allowance_lifted", None)
    metadata["root_cost_ceiling_usd"] = lift["ceiling_usd"]
    return record


def take_back_owner_resume_lift(task: Dict[str, Any], before: Dict[str, Any], result_root: Any) -> None:
    """A grantless release that did not land decided nothing (``presence_carrier.owner_resume_lift``): the durable row
    takes its number back; the queue row is its caller's to restore. ``before`` is that row as the lift found it: a
    decision it already kept stays. A store that refuses keeps the owner's decision on that record, nothing released,
    until the row's next release reads it; the door still refuses, and the failure is logged."""
    from ouroboros.presence_carrier import kept_allowance_lift
    from ouroboros.task_results import require_writable_task_result_schema, stamp_task_result_schema
    from ouroboros.task_store import patch_document

    lift = kept_allowance_lift(task)
    if not lift or kept_allowance_lift(before):
        return

    def undo(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        require_writable_task_result_schema(row)
        return stamp_task_result_schema(_unlifted_record(row, lift)) if row else None

    try:
        patch_document(pathlib.Path(result_root), str(task.get("id") or ""), undo)
    except Exception:
        log.warning("The owner's decision on %s stays on its record: its release did not land", task.get("id"),
                    exc_info=True)


def _revoke_uncarried_grant(root, task_id, row, hold):
    """CAS away the disproven handoff, leaving this exact pause available to grant."""
    from ouroboros.budget_pause import STATE_PAUSED, STATE_RESUME_GRANTED, set_budget_pause
    from supervisor.events_budget import HOLD_REVOCATION_UNWRITTEN

    live_grant = row.get("grant") if isinstance(row.get("grant"), dict) else {}
    grant_id = str(live_grant.get("grant_id") or "")
    revoked = {**live_grant, "revoked_at": utc_now_iso(), "revoke_reason": (
        f"deferred:{hold.get('reason')}:{str(hold.get('detail') or '')[:120]}" if hold else "orphaned_grant_without_carrier")}
    restored = {**row, "state": STATE_PAUSED, "grant": revoked}
    try:
        set_budget_pause(root, task_id, restored, expected_pause_id=row["pause_id"],
                         expected_state=STATE_RESUME_GRANTED, expected_grant_id=grant_id)
    except Exception as exc:
        return row, {"ok": False, "error": HOLD_REVOCATION_UNWRITTEN, "detail": str(exc)[:200],
                     "grant_id": grant_id, "action": "retry_or_cancel"}
    return restored, None


def _retire_orphaned_grant(q, task_id, result_root, row, hold, *, defer_revoke=False):
    from ouroboros.budget_pause import STATE_RESUME_GRANTED
    from supervisor.sleep_wake import grant_has_carrier

    grant = row.get("grant") if isinstance(row.get("grant"), dict) else {}
    grant_id = str(grant.get("grant_id") or "")
    if "grant" in row and not grant_id.strip():
        return row, {"ok": False, "error": "malformed_grant_identity"}
    if row.get("state") != STATE_RESUME_GRANTED or grant.get("revoked_at"):
        return row, None
    if grant_has_carrier(q, grant_id):
        return row, {"ok": False, "error": "resume_already_granted", "grant_id": grant_id}
    if defer_revoke:
        # A named start decision is in flight: the caller re-checks this orphan
        # against fresh custody before the handoff is CAS'd away.
        return row, None
    return _revoke_uncarried_grant(result_root, task_id, row, hold)


def _refresh_exact_pause_marker(q, task, pause, row, task_id, stale_pause_id):
    """Rebind the queued locator to its newer durable pause while retaining the queue's fence."""
    from supervisor.exact_resume_publication import refreshed_marker

    task["_budget_pause"] = refreshed = refreshed_marker(task, pause, row)
    q.append_jsonl(q.DRIVE_ROOT / "logs" / "events.jsonl",
                   {"ts": utc_now_iso(), "type": "budget_pause_marker_refreshed", "task_id": task_id,
                    "stale_pause_id": stale_pause_id, "pause_id": str(row.get("pause_id") or ""),
                    "pause_generation": int(row.get("pause_generation") or 0)})
    return refreshed


def _rollback_exact_resume_record(task, result_root, task_id, root_task_id, row, grant, lift):
    """After queue rollback, restore the durable pause or retain the orphan grant under a typed hold."""
    from ouroboros.budget_pause import STATE_RESUME_GRANTED, set_budget_pause
    from supervisor.events_budget import HOLD_REVOCATION_UNWRITTEN, hold_budget_row

    pause_id, grant_id = grant["pause_id"], str(grant["grant_id"])
    try:
        set_budget_pause(result_root, task_id, row, expected_pause_id=pause_id,
                         expected_state=STATE_RESUME_GRANTED, expected_grant_id=grant_id,
                         row_update=(lambda current: _unlifted_record(current, lift)) if lift else None)
        return {"ok": False, "error": "snapshot_not_persisted"}
    except Exception as rollback_error:
        detail = str(rollback_error)[:120]
        log.warning("Exact resume grant rollback remains unpersisted for %s", task_id, exc_info=True)
    # Rollback failed: the hold keeps this orphaned grant's identity so the
    # next Resume writes its deferred revocation before minting.
    hold_budget_row(
        task, reason=HOLD_REVOCATION_UNWRITTEN,
        detail=f"snapshot_not_persisted:{detail}",
        extra={"pause_id": pause_id, "grant_id": grant_id, "root_task_id": root_task_id},
        result_root=result_root)
    return {"ok": False, "error": "snapshot_not_persisted",
            "held": HOLD_REVOCATION_UNWRITTEN, "grant_id": grant_id}


def _app_stop_exact_refusal(q, task, row, checkpoint, selected_by, root_state, retained_wait, external):
    """One addressed dispatch can lift only the ordinary stop of this exact, verified warm sleep."""
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.control_actor import child_request_dispatch
    from supervisor.events_budget import _current_app_stop_requester, _root_resume_grants, missing_root_resume_grant
    from supervisor.worker_owner_wait import child_resume_dispatch_matches

    task_id = task["id"]
    root_id = task.get("root_task_id")
    requester, phase = child_request_dispatch(task_id)
    if not (requester == selected_by and phase and app_stop_child_hold(task, root_id)
            and retained_warm_sleep(row, retained_wait)):
        return missing_root_resume_grant(q, task, root_id, root_state["basis"]["actor_id"])
    meta = q.RUNNING.get(requester) or {}
    if not child_resume_dispatch_matches(meta, phase):
        return {"ok": False, "error": "child_resume_request_stale"}
    if ((external or {}).get("app_stop_basis") != (root_state["basis"], _root_resume_grants(root_state)[0])
            or not _current_app_stop_requester(q, root_state, requester, root_id)
            or task["_budget_pause"].get("sleep") != row["sleep"]
            or any(checkpoint.get(key) != row.get(key) for key in ("pause_id", "pause_generation", "source_ref"))):
        return {"ok": False, "error": "selection_authority_changed"}
    try:
        actor_root = pathlib.Path(payer_root(meta["task"], q.DRIVE_ROOT))
        if cancel_pending(actor_root, requester, strict=True):
            return {"ok": False, "error": "cancel_intent_active"}
    except Exception:
        return {"ok": False, "error": "cancellation_authority_unavailable"}
    return external.get("app_stop_refusal", {"ok": False, "error": "selection_authority_changed"})


def _grant_exact_resume(task: Dict[str, Any], pause: Dict[str, Any], *, selected_by: str = "",
                        external: Optional[Dict[str, Any]] = None,
                        sleep_wake: bool = False, batch=None, panic_only: bool = False,
                        panic_money=None, after_grant: Optional[contextlib.ExitStack] = None) -> Dict[str, Any]:
    """Grant from the durable pause, fresh custody, money, Stop and clock checks."""
    from ouroboros.budget_pause import (
        LIVE_PAUSE_STATES, STATE_PAUSED, STATE_RESUME_GRANTED,
        exact_pause_marker, saved_budget_pause, set_budget_pause,
    )
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.config import explicit_execution_timeout_sec
    from ouroboros.consciousness_allowance import RESUMED_ALLOWANCE_KEY
    from ouroboros.control_actor import owner_door_bound
    from ouroboros.deadline_utils import parse_deadline_ts, utc_now
    from ouroboros.model_wait import execution_elapsed_seconds
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
    from supervisor.events_budget import _root_resume_state, _root_resume_grants
    from supervisor import queue as q
    from supervisor.state import budget_remaining

    task_id = str(task.get("id") or "")
    checkpoint = pause.get("checkpoint") if isinstance(pause.get("checkpoint"), dict) else {}
    pause_id = str(checkpoint.get("pause_id") or "")
    if not pause_id.strip():
        return {"ok": False, "error": "malformed_pause_identity"}
    previous = task.get("_budget_pause_resume")
    if previous and task.get("_budget_pause") is pause and (
            not isinstance(previous, dict) or not previous.get("pause_id") or previous["pause_id"] == pause_id):
        return {"ok": False, "error": "selection_authority_changed"}  # a staged wake still owns this point
    result_root = pathlib.Path(payer_root(task, q.DRIVE_ROOT))  # its payer: its saved pause and its money
    if refusal := release_refusal(observed_control_stop(
            result_root, task, budget=q.BUDGET_ROOT_FENCES), resume_author()):
        return refusal
    if refusal := _restart_or_update_refusal(q, task):
        return refusal
    try:
        result_row = load_task_result(result_root, task_id, strict=True) or {}
    except Exception:
        return {"ok": False, "error": "pause_record_unreadable", "action": "cancel_or_new_run"}
    row = saved_budget_pause(result_row)
    if panic_only and (row.get("reason") not in {"sleep", "authority"} or row.get("pause_id") != pause_id):
        return {"ok": False, "error": "panic_selection_changed"}
    if task.get("_owner_hold") or result_row.get("_owner_hold"):
        return {"ok": False, "error": "owner_held"}
    if result_row.get("status") in _TRULY_TERMINAL_STATUSES:
        return {"ok": False, "error": "task_terminal"}
    if (not sleep_wake and row.get("reason") == "authority"
            and row.get("cause") in {"dispatch_fence_invalid", "dispatch_fence_unreadable", "start_custody_unreadable"}):
        from supervisor.sleep_wake import authority_readable
        if not authority_readable(task, row, result_root):
            return {"ok": False, "error": row.get("rail") or "control_authority_unreadable", "cause": row["cause"]}
    if sleep_wake and (row.get("state") != STATE_PAUSED or row.get("pause_id") != pause_id):
        return {"ok": False, "error": "sleep_wake_vetoed"}
    if not row.get("pause_id") or row.get("state") not in LIVE_PAUSE_STATES or not row.get("source_ref"):
        return {"ok": False, "error": "pause_record_missing", "action": "cancel_or_new_run"}
    if row["pause_id"] != pause_id and (external or {}).get("app_stop_basis") is not None:
        return {"ok": False, "error": "selection_authority_changed"}
    from ouroboros.owner_pause import fence_closed, pause_identity

    owner_fence_id = ""
    root_task_id = str(task.get("root_task_id") or task_id)
    actor, refusal = _resume_actor(result_root, root_task_id, task_id)
    if refusal:
        return refusal
    observed_fence = ((external or {}).get("owner_pause_tree") or {}).get("fence") or {}
    tree_refusal = None
    if panic_only and fence_closed(observed_fence):
        return {"ok": False, "error": "selection_owner_held"}
    if (fence_closed(observed_fence) or actor
            and (row.get("reason") == "owner" or fence_closed(result_row.get("owner_pause")))):
        owner_fence_id, tree_refusal = _owner_resume_fence(result_root, task_id, external,
                                                     actor=actor, root_task_id=root_task_id, selected_by=selected_by)
        if tree_refusal and tree_refusal["error"] != "owner_pause_effects_unsettled":
            return tree_refusal
    from ouroboros.delegate_resume import decisions_in_use, names_start
    if int(row.get("task_attempt") or 0) != int(task.get("_attempt") or 1):
        # Another attempt than the checkpoint's: the loop would refuse the grant on arrival.
        return {"ok": False, "error": "pause_attempt_mismatch", "action": "cancel_or_new_run",
                "row_attempt": int(row.get("task_attempt") or 0), "queue_attempt": int(task.get("_attempt") or 1)}
    if sleep_wake and not _sleep_policy_allows(task, row, result_root):
        return {"ok": False, "error": "sleep_wake_vetoed"}
    from supervisor.exact_resume_publication import recover_unpublished_hold, report_resume
    changed = not previous and recover_unpublished_hold(task, row, result_root)
    if changed is None:
        return {"ok": False, "error": "selection_authority_unavailable"}
    if changed:
        return release_refusal(observed_control_stop(result_root, task), resume_author()) or {
            "ok": False, "error": "selection_authority_changed"}
    if row["pause_id"] != pause_id:
        pause = _refresh_exact_pause_marker(q, task, pause, row, task_id, pause_id)
        checkpoint = pause["checkpoint"]
        pause_id = row["pause_id"]
    hold = continuation_refusal(task)
    row, refusal = _retire_orphaned_grant(q, task_id, result_root, row, hold, defer_revoke=names_start())
    if refusal:
        return refusal
    named_orphan = row.get("state") == STATE_RESUME_GRANTED and not (row.get("grant") or {}).get("revoked_at")
    deadline = parse_deadline_ts(task.get("deadline_at") or (task.get("task_contract") or {}).get("deadline_at"))
    now = time.time()
    started = float(row.get("started_at") or checkpoint.get("started_at") or 0.0)
    paused_at = float(row.get("paused_at") or checkpoint.get("paused_at") or now)
    prior_paused = float(row.get("paused_duration_sec") or 0.0)
    # ONE shared clock: wall time minus the quota union minus the paused carrier.
    executed_sec = execution_elapsed_seconds(
        {"task": task, "started_at": started, "budget_paused_sec": prior_paused,
         "model_wait_quota_clock": row.get("model_wait_quota_clock") or {}}, paused_at)
    if refusal := resume_clock_refusal(task, executed_sec, now):
        return refusal
    # Dispatch revalidates the queue row's lineage, including for older pause records.
    try:
        root_state = _root_resume_state(q, root_task_id, result_root,
                                       actor_id=task_id if actor else None)
        lent = _root_resume_grants(root_state)[0]
        root_grant = lent if not actor else {}
    except Exception:
        return {'ok': False, 'error': 'owner_pause_custody_unreadable'}
    if panic_only and fence_closed(root_state["owner_fence"]):
        return {"ok": False, "error": "selection_owner_held"}
    check_tree = _exact_tree_money_required(pause, row.get("reason"), external)
    app_stop = selected_by and not actor and not sleep_wake and (not root_grant or selected_by not in (
        root_task_id, task.get("parent_task_id")))
    if app_stop:
        if refusal := _app_stop_exact_refusal(q, task, row, checkpoint, selected_by, root_state,
                                              result_row.get("owner_wait"), external):
            return refusal
    elif (external or {}).get("app_stop_basis", (root_state["basis"], lent)) != (root_state["basis"], lent):
        return {"ok": False, "error": "selection_authority_changed"}  # observed under another basis or lent grant
    elif money := (_panic_money_refusal(panic_money, check_tree=check_tree) if panic_only else
                   _global_money_refusal(q, budget_remaining, [task], result_root, read="warm")):
        return money
    if not (panic_only or app_stop) and (check_tree or (external or {}).get("wake_allowance")):
        # A technical pause on an unreadable billing authority rereads it strictly here too.
        if refusal := (external["start_money_refusal"] if isinstance(external, dict) and "start_money_refusal" in external
                       else _root_money_refusal(result_root, task, root_task_id)):
            return refusal
    if not actor and any(str(item.get("id") or "") == root_task_id and isinstance(item.get("_budget_pause"), dict)
                         and item["_budget_pause"].get("reason") != "sleep" for item in q.PENDING):
        return {"ok": False, "error": "root_still_paused", "root_task_id": root_task_id,
                "action": "resume_root_first"}
    if refusal := _exact_custody_refusal(result_root, root_task_id, task_id, row, external, owner_fence_id, tree_refusal, actor):
        return refusal
    renewed, refusal = _wake_allowance_at_grant(q, result_root, task, row, external, explicit=(
        actor and not (selected_by or sleep_wake or panic_only) and bool(owner_door_bound())))
    if refusal:
        return refusal
    if named_orphan:
        # Check a named repeat against current custody before revoking: a new
        # start decision cannot be written in STATE_RESUME_GRANTED.
        row, refusal = _revoke_uncarried_grant(result_root, task_id, row, hold)
        if refusal:
            return refusal
    risks = decisions_in_use(task_id)
    contract = external.get("author_contract")
    external = {k: v for k, v in external.items() if k not in _OBSERVATION_ONLY}
    prior_record = row
    from supervisor.park_confirmation import settle_rolled_back_notice, unconfirmed_park_grants
    settle_rolled_back_notice(task, pause, prior_record)
    row = {**row, "external_runs": external,
           **({"settlement": "start_outcome_unknown" if risks else "settled"} if row.get("settlement") else {})}
    technical = sleep_wake and row.get("reason") == "authority"
    automatic = "authority_readable" if technical else "sleep_wake"
    author = {} if sleep_wake else resume_author()
    direct = row.get("reason") == "authority" and not sleep_wake and not selected_by
    generation = int(row.get("resume_generation") or 0) + 1
    pause_generation = int(row.get("pause_generation") or 0)
    from ouroboros.presence_carrier import lifted_record, owner_allowance_lift
    lift = {} if selected_by or sleep_wake else owner_allowance_lift(task, result_root)  # decided once (#2566)
    grant = {
        "by": author, **({"selection_door": "direct"} if direct else {}),
        **({"released_hold": stop} if saved_warm_sleep(pause) and (stop := hold_fact(task)) else {}),
        **({"accepted_start_risks": risks} if risks else {}),
        **({"owner_pause_fence_id": owner_fence_id, "owner_pause_presses": pause_identity(observed_fence)}
           if owner_fence_id else {}),  # a press that joins this Pause after them is not lifted with it
        "grant_id": uuid.uuid4().hex, "granted_at": utc_now_iso(), "granted_at_ts": now,
        "single_use": True, "paused_duration_sec": prior_paused + max(0.0, now - paused_at),
        "executed_sec_before_pause": round(executed_sec, 3),
        "pause_id": pause_id, "pause_generation": pause_generation, "generation": generation,
        "selected_by": automatic if sleep_wake else str((author.get("actor") or "host") if direct else selected_by or "owner"),
        "authority": ("authority_readable" if technical else "sleep_readiness") if sleep_wake else "explicit_resume",
        "sleep_id": str((row.get("sleep") or {}).get("sleep_id") or "") if sleep_wake else "",
        'root_resume_basis': root_state['basis'], "root_grant_id": str(root_grant.get("grant_id") or ""),
        "root_resume_generation": int(root_grant.get("generation") or 0),
        "root_fence_id": (str((q.BUDGET_ROOT_FENCES.get(root_task_id) or {}).get("fence_id") or "")
                          if not actor else ""),
        "refresh_planning_threshold": str(row.get("rail") or "") in {
            "graceful_ceiling", "wrapup_last_fit", "soft_land"},
        **({"producer_allowance_lifted": lift} if lift else {}),
        **renewed,
    }
    prior_pause = {key: value for key, value in pause.items()
                   if key not in {"refusal", "provisional_hold_id", "provisional_grant"}}
    if prior_pause.get("cause") and prior_pause["cause"] in ("saved_work_unverified", hold.get("reason")):
        # A new grant leaves a failed return or withdrawal behind. Undo keeps the original queue marker.
        prior_pause.pop("cause")  # a sleep may have no cause of its own
        prior_pause.update(exact_pause_marker({**prior_record, "grant": grant}, default_root=root_task_id))
    handoff = {
        **checkpoint, "grant_id": grant["grant_id"], "granted_at": grant["granted_at"],
        "grant_generation": generation, "pause_id": pause_id, "pause_generation": pause_generation,
        "paused_duration_sec": grant["paused_duration_sec"], "pause": prior_pause,
        "external_runs": external,
        # A sleep, and an explicitly bounded task's every exact Resume, stays excluded until
        # the worker consumes the grant: a capacity-delayed start is still that Pause (#939,
        # owner A). A task without an execution budget keeps its legacy clock.
        **({"sleep_exclusion_since": now}
           if row.get("reason") == "sleep" or explicit_execution_timeout_sec(task) is not None else {}),
        **{key: grant[key] for key in (
            'selected_by', 'by', 'authority', 'sleep_id', 'root_grant_id', 'selection_door',
            'root_resume_generation', 'root_fence_id', 'root_resume_basis') if key in grant},
    }

    def record_grant():
        if sleep_wake:
            if deadline is not None and deadline <= utc_now():
                return {"ok": False, "error": "deadline_passed"}
            if any(cancel_pending(result_root, tid, strict=True) for tid in {root_task_id, task_id}):
                return {"ok": False, "error": "cancel_intent_active"}
            if refusal := _global_money_refusal(q, budget_remaining, [task], result_root, read="warm"):
                return refusal
            if technical and (refusal := _root_money_refusal(result_root, task, root_task_id)):
                return refusal
        set_budget_pause(result_root, task_id,
                         {**row, "state": STATE_RESUME_GRANTED, "grant": grant, "resume_generation": generation,
                          **unconfirmed_park_grants(task, row, grant["grant_id"])},
                         expected_pause_id=pause_id, expected_state=row["state"],
                         expected_grant_id=str((row.get("grant") or {}).get("grant_id") or ""),
                         row_update=(lambda current: lifted_record(current, lift)) if lift else None)

    held_siblings, rebound_holds, released_hold = [], {}, None
    prior_owner = task.get("_execution_owner")

    def granted():
        with q._queue_lock:
            eligible = [str(r.get("id") or "") for r in q.PENDING
                        if isinstance(r.get("_budget_pause"), dict) and r["_budget_pause"].get("exact_continuation")
                        and str(r.get("root_task_id") or "") == root_task_id and str(r.get("id") or "") != task_id] if actor else []
        report_resume(
            q, result_root, task, prior_owner, handoff, grant, sleep_wake, after_grant,
            {"ts": utc_now_iso(), "type": "budget_task_woken" if sleep_wake else "budget_task_explicitly_resumed", "task_id": task_id,
             "root_task_id": root_task_id, "same_generation": True, "exact_continuation": True,
             "grant_id": grant["grant_id"], "grant_generation": generation,
             "selected_by": grant["selected_by"], "by": grant["by"],
             "paused_duration_sec": grant["paused_duration_sec"],
             "eligible_descendants": eligible,
             "held_siblings": held_siblings, "rebound_held_siblings": sorted(rebound_holds),
             "released_hold": str((released_hold or {}).get("reason") or ""),
             "cleared_refusal": str(hold.get("reason") or "")},
        )
        return {"ok": True, "task_id": task_id, "root_task_id": root_task_id, "exact_continuation": True,
                "grant_id": grant["grant_id"], "grant_generation": generation,
                "paused_duration_sec": round(grant["paused_duration_sec"], 1),
                **({"consciousness_resume": {key: renewed[RESUMED_ALLOWANCE_KEY][key] for key in (
                    "additional_usd", "available_now_usd") if key in renewed[RESUMED_ALLOWANCE_KEY]}} if renewed else {}),
                "eligible_descendants": eligible,
                "held_siblings": held_siblings, "rebound_held_siblings": sorted(rebound_holds),
                **({"released_hold": str(released_hold.get("reason") or "")} if released_hold else {})}

    if task.get("admission_author"):
        # An aborted update can park the seed without a boot restore. A wake observes it off Q.
        from supervisor.program_turn import recover_note_binding
        with q._queue_lock:
            if task.get("_budget_pause") is pause and not task.get("_budget_pause_resume"):
                recover_note_binding(task, result_row, task.get("_attempt", 1))
    if sleep_wake:
        from supervisor.sleep_wake import publish_wake_grant
        return publish_wake_grant(q, task, pause, row, handoff, record_grant, granted, batch, park_row=prior_record)
    from supervisor.exact_resume_publication import apply_handoff

    try:
        if (task.get("_budget_pause") is pause and task.get("_park_confirmation")
                and owner_door_bound() and not (panic_only or selected_by or names_start())):
            from supervisor.park_confirmation import record_resume_after_confirmation
            record_resume_after_confirmation(result_root, task_id, prior_record, row, record_grant)
        else:
            record_grant()
    except Exception as exc:
        return {"ok": False, "error": "grant_not_recorded", "detail": str(exc)[:200]}
    held_siblings, rebound_holds, released_hold, undo = apply_handoff(  # a confirmed park's receipt rides the grant
        q, task, handoff, grant, pause, lift, actor=actor, observed_fence=observed_fence, park_rows=(prior_record, row),
        contract=contract)
    if not q.publish_queue_snapshot(reason="budget_exact_resume_granted"):  # durable before the grant stands
        undo()
        return _rollback_exact_resume_record(task, result_root, task_id, root_task_id, row, grant, lift)
    return granted()


def newer_continuation_basis(task: Dict[str, Any], drive_root: Any) -> bool:
    """Custody after a spent Resume, never permission to dispatch that custody.

    Each carrier's existing admission validates its source/transaction. An
    unreadable authority raises: neither a continuation nor absence is proven.
    """
    from ouroboros.budget_pause import LIVE_PAUSE_STATES, budget_pause_row
    from ouroboros.delegate_recovery import _read, planned_handoff_matches

    if any(isinstance(task.get(key), dict) for key in ("_owner_wait_resume", "_working_recovery")):
        return True
    root = pathlib.Path(task.get("budget_drive_root") or drive_root)
    pause = task.get("_budget_pause") or {}
    if pause.get("exact_continuation"):
        row = budget_pause_row(root, str(task.get("id") or ""))
        if (row.get("state") in LIVE_PAUSE_STATES and row.get("source_ref")
                and row.get("pause_id") == (pause.get("checkpoint") or {}).get("pause_id")):
            return True
    return int(task.get("_attempt") or 1) > 1 and planned_handoff_matches(
        _read(root, str(task.get("id") or ""), strict=True), task)


def resume_hold_requires_fence(task: Dict[str, Any], drive_root: Any) -> bool:
    """Re-decide spent, marker-less custody using its durable hold after restore."""
    task.pop("_budget_pause_consumed", None)  # obsolete local copy, never a grant
    refusal = continuation_refusal(task)
    if refusal.get("grant_state") not in {"consumed", "superseded"}:
        return False
    pause = task.get("_budget_pause") or {}
    if refusal.get("grant_state") == "superseded" and pause.get("exact_continuation"):
        return False  # the live exact locator owns its revalidation
    if not newer_continuation_basis(task, drive_root):
        return True
    clear_refusal(task)
    return False


def revalidate_consumed_resume_holds() -> None:
    """Call first in ``supervisor.task_admission.revalidate_project_holds()`` under Q,
    before its empty-project-holds early return and before normal admission.

    Safe every tick: without consumed or marker-less superseded holds, the queue
    scan is in-memory only, with no store reads/writes or snapshot publication;
    with them its store reads are zero-wait, contention retrying next tick.
    """
    from supervisor import queue as q
    from supervisor.queue_snapshot import _fence_snapshot_running_rows

    from ouroboros.store import StoreError, admission_acquisition

    changed = False
    for task in q.PENDING:
        before = continuation_refusal(task)
        try:
            with admission_acquisition():  # under Q nothing waits: a busy read keeps the hold for the next tick
                # A live attempt of the same id owns the task: its stale row waits, never fences it.
                if resume_hold_requires_fence(task, q.DRIVE_ROOT) and task.get("id") not in q.RUNNING:
                    _fence_snapshot_running_rows([{"id": task["id"]}], restored_ids=set())
            changed |= before != continuation_refusal(task)
        except (StoreError, OSError, ValueError, TypeError, RuntimeError):
            log.warning("Continuation basis unreadable for %s; hold retained", task.get("id"), exc_info=True)
    if changed:
        q.persist_queue_snapshot(reason="consumed_resume_hold_revalidated")


def repark_after_active_start(q, task):
    """An unconsumed, queued grant predating a recovered writer returns to its exact pause. Q held."""
    from ouroboros.budget_pause import budget_pause_row
    from ouroboros.owner_pause import read_fence, fence_closed
    from ouroboros.store import acquisition_budget

    root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    task_id = task["id"]
    try:
        with acquisition_budget(0):
            fence = read_fence(root, task.get("root_task_id") or task_id)
            if not fence_closed(fence) or not fence.get("active_delegated_start"):
                return None
            grant = (budget_pause_row(root, task_id) or {}).get("grant") or {}
            if grant.get("owner_pause_fence_id") == fence["fence_id"]:
                return None
            if not revoke_exact_budget_resume(task, "active_delegated_start"):
                return {"ok": False, "error": "selection_authority_changed"}
    except Exception:
        return {"ok": False, "error": "owner_pause_custody_unreadable"}
    if not q.publish_queue_snapshot(reason="active_delegated_start_reparked"):
        return {"ok": False, "error": "snapshot_not_persisted"}
    return None


def revoke_exact_budget_resume(task: Dict[str, Any], reason: str, *, door: str = "") -> bool:
    """Return a granted-but-undispatched task to its exact pause.

    A sibling may spend the money or a restart intervene. Revoke by CAS on pause, state and grant.
    A consumed grant retires without re-arming the pause. Absent newer continuation custody, hold the stale
    row. A superseded handoff yields to the current pause. Only restart revokes a newer undispatched grant
    under its own identity. A failed write holds the row off dispatch.
    A caller may run it on a copy outside Q under ``_parking_lock``; ``door`` names the stop taking it back.
    """
    from ouroboros.budget_pause import (
        LIVE_PAUSE_STATES, STATE_PAUSED, STATE_RESUME_GRANTED, STATE_RESUMED, budget_pause_row,
        exact_pause_marker, set_budget_pause,
    )
    from supervisor.events_budget import (
        HOLD_GRANT_CONSUMED_STALE_ROW, HOLD_RECORD_UNREADABLE_AT_REVOKE, HOLD_RESTART_REVOCATION_UNWRITTEN,
        HOLD_REVOCATION_UNWRITTEN, HOLD_STALE_GRANT_SUPERSEDED, HOLD_MALFORMED_RESUME_IDENTITY, hold_budget_row,
    )
    from supervisor import queue as q
    from supervisor.exact_resume_publication import restore_failed_wake_return, restore_released_hold

    if not isinstance(handoff := task.get("_budget_pause_resume"), dict):
        return False
    append_journal = partial(q.append_jsonl, lock_timeout_sec=0) if door else q.append_jsonl
    task_id = str(task.get("id") or "")
    result_root = pathlib.Path(payer_root(task, q.DRIVE_ROOT))  # where its grant was written: its payer's record
    prior_pause = dict(handoff["pause"]) if isinstance(handoff.get("pause"), dict) else {}
    expected_pause_id = str(handoff.get("pause_id") or "").strip()
    handoff_grant_id = str(handoff.get("grant_id") or "")

    def refuse_handoff(cause, detail, grant=None):
        # A consumed grant stays beside a later park. Its own locator is only a fallback.
        if not isinstance(task.get("_budget_pause"), dict) or not task["_budget_pause"].get("checkpoint"):
            task["_budget_pause"] = prior_pause
        hold_budget_row(task, reason=cause, detail=detail,
                        extra={"pause_id": expected_pause_id, "grant_id": handoff_grant_id})
        restore_released_hold(task, handoff, grant, result_root, door)
        return False

    if not expected_pause_id or not handoff_grant_id.strip() or not prior_pause:
        return refuse_handoff(HOLD_MALFORMED_RESUME_IDENTITY, "malformed_resume_identity")
    try:
        row = budget_pause_row(result_root, task_id)
    except Exception:
        log.warning("Exact resume grant revocation could not read the pause row for %s", task_id, exc_info=True)
        row = None
    if not isinstance(row, dict):
        return refuse_handoff(HOLD_RECORD_UNREADABLE_AT_REVOKE, str(reason or ""))
    current_pause_id = str(row.get("pause_id") or "")
    row_state = str(row.get("state") or "")
    grant = dict(row["grant"]) if isinstance(row.get("grant"), dict) else {}
    if restore_failed_wake_return(task, handoff, row):
        restore_released_hold(task, handoff, grant, result_root, door)
        return True  # the revocation survived, but its queue publication did not
    if (row_state == STATE_PAUSED and current_pause_id == expected_pause_id
            and ((task.get("_budget_pause") or {}).get("checkpoint") or {}).get("pause_id") == expected_pause_id
            and handoff.get("authority") in {"sleep_readiness", "authority_readable"}):
        task.pop("_budget_pause_resume", None)  # saved proposal, never confirmed
        return True
    if (not current_pause_id.strip() or (current_pause_id == expected_pause_id or row_state == STATE_RESUME_GRANTED)
            and not str(grant.get("grant_id") or "").strip()):
        return refuse_handoff(HOLD_MALFORMED_RESUME_IDENTITY, "malformed_durable_resume_identity")
    same_pause = current_pause_id == expected_pause_id
    same_grant = str(grant.get("grant_id") or "") == handoff_grant_id
    consumed = bool(grant.get("consumed_at")) or row_state == STATE_RESUMED
    if same_pause and same_grant and consumed:
        try:
            continuing = newer_continuation_basis(task, result_root)
        except (OSError, ValueError, TypeError, RuntimeError):
            continuing = False  # retained hold; restore/tick re-reads before deciding absence
        if continuing:
            retain_consumed_selection(task, row)
            task.pop("_budget_pause_resume", None)
            append_journal(q.DRIVE_ROOT / "logs" / "events.jsonl",
                           {"ts": utc_now_iso(), "type": "budget_resume_carrier_retired",
                            "task_id": task_id, "reason": str(reason or ""),
                            "grant_id": str(grant.get("grant_id") or ""),
                            "pause_id": current_pause_id,
                            "consumed_at": grant.get("consumed_at"),
                            "retained": "newer_continuation_basis"})
            return False
        task.pop("_budget_pause_resume", None)
        hold_budget_row(task, reason=HOLD_GRANT_CONSUMED_STALE_ROW, detail=str(reason or ""),
                         extra={"pause_id": current_pause_id, "grant_id": str(grant.get("grant_id") or "")},
                         result_root=None)  # the task's own status is not ours to rewrite
        append_journal(q.DRIVE_ROOT / "logs" / "events.jsonl",
                       {"ts": utc_now_iso(), "type": "budget_resume_grant_revoke_refused_consumed",
                        "task_id": task_id, "reason": str(reason or ""),
                        "grant_id": str(grant.get("grant_id") or ""), "pause_id": current_pause_id,
                        "consumed_at": grant.get("consumed_at")})
        return False
    if not same_pause or not same_grant:
        log.warning("Stale exact-resume handoff for %s (grant %s, pause %s) is NOT written over the "
                    "current pause %s", task_id, handoff_grant_id, expected_pause_id,
                    current_pause_id or "<none>")
        task.pop("_budget_pause_resume", None)
        newer_undispatched = (
            str(reason or "") == "restart_before_dispatch"
            and row_state == STATE_RESUME_GRANTED
            and str(grant.get("grant_id") or "")
            and not grant.get("revoked_at") and not grant.get("consumed_at")
        )
        if newer_undispatched:
            # The snapshot lagged a NEWER grant; no worker survives a restart, so
            # that grant never reached one either. Revoked under its OWN
            # identity, or the row is held naming it (the next Resume writes
            # the deferred revocation before minting again).
            revoked = {**grant, "revoked_at": utc_now_iso(),
                       "revoke_reason": "restart_before_dispatch:superseding_grant_undispatched"}
            try:
                set_budget_pause(result_root, task_id, {**row, "state": STATE_PAUSED, "grant": revoked},
                                 expected_pause_id=current_pause_id, expected_state=STATE_RESUME_GRANTED,
                                 expected_grant_id=str(grant.get("grant_id") or ""))
                row = {**row, "state": STATE_PAUSED, "grant": revoked}
                row_state = STATE_PAUSED
            except Exception:
                log.warning("Superseding grant of %s could not be revoked at restore; held", task_id, exc_info=True)
                task["_budget_pause"] = exact_pause_marker(row, default_root=str(task.get("root_task_id") or task_id))
                hold_budget_row(task, reason=HOLD_RESTART_REVOCATION_UNWRITTEN,
                                 detail=str(reason or ""),
                                 extra={"pause_id": current_pause_id, "grant_id": str(grant.get("grant_id") or "")},
                                 result_root=result_root)
                restore_released_hold(task, handoff, grant, result_root, door)
                return False
        if row_state in LIVE_PAUSE_STATES and row.get("source_ref"):
            task["_budget_pause"] = exact_pause_marker(row, default_root=str(task.get("root_task_id") or task_id))
            restore_released_hold(task, handoff, grant, result_root, door)
        else:
            hold_budget_row(task, reason=HOLD_STALE_GRANT_SUPERSEDED,
                             detail=str(reason or ""),
                             extra={"handoff_pause_id": expected_pause_id,
                                    "current_pause_id": current_pause_id},
                             result_root=result_root)
        append_journal(q.DRIVE_ROOT / "logs" / "events.jsonl",
                       {"ts": utc_now_iso(), "type": "budget_resume_grant_revoke_superseded",
                        "task_id": task_id, "reason": str(reason or ""),
                        "handoff_grant_id": handoff_grant_id,
                        "handoff_pause_id": expected_pause_id, "current_pause_id": current_pause_id,
                        "current_grant_id": grant.get("grant_id"),
                        "superseding_grant_revoked": bool(newer_undispatched)})
        return False
    try:
        grant.update(revoked_at=utc_now_iso(), revoke_reason=str(reason or ""))
        revoked = set_budget_pause(result_root, task_id, {**row, "state": STATE_PAUSED, "grant": grant},
                                   expected_pause_id=current_pause_id, expected_state=row_state,
                                   expected_grant_id=handoff_grant_id)
    except Exception:
        log.warning("Exact resume grant revocation not recorded for %s", task_id, exc_info=True)
        # Without its carrier the unused grant cannot dispatch. The next Resume records its deferred revocation.
        cause = HOLD_RESTART_REVOCATION_UNWRITTEN if reason == "restart_before_dispatch" else HOLD_REVOCATION_UNWRITTEN
        return refuse_handoff(cause, str(reason or ""), grant)
    if not restore_failed_wake_return(task, handoff, revoked):
        task["_budget_pause"] = prior_pause
        task.pop("_budget_pause_resume", None)
    restore_released_hold(task, handoff, grant, result_root, door)
    append_journal(q.DRIVE_ROOT / "logs" / "events.jsonl",
                   {"ts": utc_now_iso(), "type": "budget_resume_grant_revoked", "task_id": task_id,
                    "reason": str(reason or ""), "grant_id": grant.get("grant_id"), "pause_id": current_pause_id})
    return True


def _late_phase_refusal(q: Any, root: pathlib.Path, task_id: str, row: Dict[str, Any], fence: Dict[str, Any],
                        *, gaps: Optional[List[Dict[str, str]]] = None) -> Optional[Dict[str, Any]]:
    """The exact Resume's own refusals for an answered root's late work; nothing is consumed."""
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.deadline_utils import task_deadline, utc_now
    from supervisor.owner_pause_resume import resume_writers
    from supervisor.events_budget import budget_hold_fact
    from supervisor.state import budget_remaining

    if refusal := _restart_or_update_refusal(q, row):
        return refusal
    try:
        if has_active_intent(root, task_id, strict=True):
            return {"ok": False, "error": "cancel_intent_active"}
    except Exception:
        return {"ok": False, "error": "cancellation_authority_unavailable"}
    with q._queue_lock:
        rows = [t for t in [*q.PENDING, *(m.get("task") or {} for m in q.RUNNING.values())] if isinstance(t, dict)]
        # A Continue of this answered root that may already write would overlap the late work.
        successors = [str(t.get("id") or "") for t in rows
                      if ((t.get("metadata") or {}).get("continuation") or {}).get(
                          "predecessor_task_id") == task_id and (t.get("id") in q.RUNNING or not budget_hold_fact(t))]
        # All this Resume can start: the tree's queued and warm members. The answered root runs nothing again and
        # its unsent late review is never sent again (``review_pause``), so review-only work starts no actor.
        members = [dict(t) for t in rows if str(t.get("root_task_id") or "") == task_id and t.get("id") != task_id]
    # The whole tree's sent work must have settled, exactly as for a paused loop's Resume.
    # Reviewers already launched finish separately; Resume does not wait for them.
    blockers = [{"kind": "continuation_successor", "task_id": tid} for tid in successors] + _owner_pause_blockers(
        resume_writers(q, task_id, drive_root=root, owner_pause_fence_id=str(fence.get("fence_id") or ""), gaps=gaps))
    deadline = task_deadline(row, late_phase=True)
    if deadline is not None and deadline <= utc_now():
        return {"ok": False, "error": "deadline_passed"}
    refusal = _global_money_refusal(q, budget_remaining, members, root) or _root_money_refusal(
        root, {**row, "id": task_id}, str(row.get("root_task_id") or task_id))
    if refusal:
        return refusal
    from ouroboros.delegate_resume import decide, names_start
    if not members and names_start():
        return {"ok": False, "error": "selection_authority_changed"}
    return decide(root, task_id, task_id, blockers, fence_id=str(fence["fence_id"]),
                  tree_actor=True, allow_starts=bool(members))


def resume_late_phase(task_id: str, *, gaps: list | None = None, asked: dict | None = None) -> Optional[Dict[str, Any]]:
    """The owner's Resume of an answered root's Pause; None when not one.

    The Pause already ended that root's post-answer upkeep, so nothing of it is
    resumed. Nothing left at all: the tree census already releases the fence.
    Only deferred, unsent late work left (a review operation not yet sent): this
    explicit Resume reopens the fence once nothing sent remains in flight. The
    exact Resume's refusals apply unchanged (Restart/Panic hold, a live Stop,
    unsettled tree custody, the calendar deadline, global money and the root
    tree's own cap): a refusal leaves the fence as it was. ``gaps`` receives the
    damaged rows its own censuses tie to no tree; ``asked``: see ``later_pause``.
    """
    from ouroboros.owner_pause import (
        FENCE_RELEASED, fence_closed, later_pause, launch_lock, read_fence, same_pause, set_fence_state)
    from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight
    from ouroboros.review_operation import task_has_live_review_operation
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
    from supervisor.continuation_admission import conflicting_writers, release_settled_continuations
    from supervisor.owner_pause_control import refresh_owner_pause_tree
    from supervisor import queue as q

    root = pathlib.Path(q.DRIVE_ROOT)
    try:
        row = load_task_result(root, task_id, strict=True) or {}
        fence = read_fence(root, task_id) if row else {}
    except Exception:
        return {"ok": False, "error": "pause_record_unreadable"}
    if row.get("status") not in _TRULY_TERMINAL_STATUSES or not fence_closed(fence):
        return None
    if refusal := later_pause(asked, root, task_id, fence) or release_refusal(observed_control_stop(
            root, row, budget=q.BUDGET_ROOT_FENCES, owner=fence), resume_author()):
        return refusal
    remainder = refresh_owner_pause_tree(task_id, gaps=gaps) != FENCE_RELEASED
    if remainder:
        if refusal := _late_phase_refusal(q, root, task_id, row, fence, gaps=gaps):
            return refusal
        try:
            blocked = (post_task_synthesis_in_flight(root, task_id)
                       or task_has_live_review_operation(root, task_id, sent_only=True)
                       or conflicting_writers(q, task_id, drive_root=root,
                                              owner_pause_fence_id=str(fence.get("fence_id") or ""), gaps=gaps))
        except Exception:
            blocked = True
        if blocked:
            return {"ok": False, "error": "owner_pause_effects_unsettled", "action": "wait_for_effect_settlement"}
        try:
            with launch_lock(root, task_id):
                if not same_pause(fence, current := read_fence(root, task_id)):
                    return {"ok": False, "error": "selection_authority_changed"}
                set_fence_state(root, task_id, fence_id=str(fence.get("fence_id") or ""), state=FENCE_RELEASED,
                                expected_state=str(current.get("state") or ""), release_reason="owner_resume_late")
        except Exception as exc:
            return {"ok": False, "error": "selection_authority_unavailable", "detail": str(exc)[:200]}
        with q._queue_lock:
            if (q.BUDGET_ROOT_FENCES.get(task_id) or {}).get("cause") == "owner_pause":
                q.BUDGET_ROOT_FENCES.pop(task_id, None)
            q.persist_queue_snapshot(reason="owner_pause_late_released")
    release_settled_continuations(task_id)
    return {"ok": True, "task_id": task_id, "root_task_id": task_id, "late_phase": "resumed" if remainder else "settled",
            "owner_pause_released": True}
