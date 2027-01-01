"""Control, update, and evolution HTTP endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Dict

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.background import BackgroundTask

from ouroboros import deployment_policy as _deployment_policy, get_version
from ouroboros.gateway._helpers import (UTF8JSONResponse, boot_precondition, json_error, json_exception,
                                        request_drive_root, request_json_or, request_repo_dir, run_sync_to_completion,
                                        take_panic, unopened_error)
from ouroboros.gateway.ws import broadcast_ws_sync
from ouroboros.gateway import update_progress
from ouroboros.git_observation import TargetReadError, local_git_objects
from ouroboros.owner_commands import read_command
from ouroboros.server_control import request_owner_restart, restart_consumer_is_live
from ouroboros.utils import utc_now_iso
from supervisor.git_ops_updates import boot_checkout_refusal, fetching_update_check

if TYPE_CHECKING:
    from ouroboros.store_switch import _TargetReaders
    from ouroboros.update_letter import CheckedReplacement

log = logging.getLogger(__name__)

_RECENT_VISIBLE_COMMANDS: Dict[str, float] = {}
_VISIBLE_COMMAND_DEDUPE_SEC = 5.0


def _request_restart(request: Request, *, require_consumer: bool = False) -> bool:
    return request_owner_restart(getattr(request.app, "state", None), require_consumer=require_consumer)


def _runtime_branch_defaults(request: Request) -> tuple[str, str]:
    callback = getattr(getattr(request.app, "state", None), "runtime_branch_defaults", None)
    if callable(callback):
        return callback()
    return "ouroboros", "ouroboros-stable"


def _managed_update_payload(*, fetch: bool, include_tags: bool,
                            on_replacement: Callable[[CheckedReplacement], None] | None = None) -> dict[str, Any]:
    from ouroboros.contracts.schema_versions import read_schema_version
    from ouroboros.update_channels import get_managed_update_fetch_timeout_sec
    from supervisor import update_source as _update_source
    from supervisor.git_ops import compute_managed_update_status, list_official_update_tags
    from supervisor.update_merge import UPDATE_TX_SCHEMA_VERSION, active_update_tx, assisted_recovery_held

    deadline = time.monotonic() + get_managed_update_fetch_timeout_sec() if fetch else None
    with local_git_objects():  # Pins/status stay local; the explicit fetch controls its own transport.
        status = {"running_sha": "", **compute_managed_update_status(fetch=fetch, git_deadline=deadline)}
    try:
        from ouroboros import update_letter as _letter

        status = _letter.runtime_status(status)
        if fetch:
            _letter.refresh_after_check(status, on_replacement=on_replacement, git_deadline=deadline)
        letter = _letter.project_letter_for_panel(status)
    except Exception:
        letter = None
        status["letter_unavailable"] = True
        log.debug("update letter projection failed", exc_info=True)
    try:
        tx = active_update_tx()
    except Exception:
        tx = None  # Unread is not absent for the retained attempt.
    update_tx = (
        {
            "active": True,
            "phase": str(tx.get("phase") or ""),
            "task_id": str(tx.get("task_id") or ""),
            "restart_required": bool(tx.get("restart_required")),
            **({"attempt_id": str(tx["attempt_id"])} if tx.get("attempt_id") else {}),
            **({"assisted_recovery_held": True} if read_schema_version(tx) <= UPDATE_TX_SCHEMA_VERSION and assisted_recovery_held(tx) else {}),
            **({"local_work_recovery": True} if tx.get("stash_restore")
               or tx.get("gate_blocked_reason") == "rollback_restart_pending" else {}),
            # Its own check before the restart as the lanes write it; a newer release's marker proves nothing here.
            **({"pre_restart_smoke": tx["pre_restart_smoke"]} if tx.get("pre_restart_smoke") in ("pending", "passed")
               and read_schema_version(tx) <= UPDATE_TX_SCHEMA_VERSION else {}),
        }
        if tx
        else {"active": False}
    )
    with local_git_objects():
        rc, version, _ = (_update_source.read_serving_git(["git", "show", f"{latest_sha}:VERSION"],
            no_fetch=not fetch, extra_objects=None if fetch else _update_source.probe_objects_dir())
            if (latest_sha := status.get("latest_sha")) else (1, "", ""))
        official_tags = list_official_update_tags() if include_tags and status.get("check_ok") is True else None
    progress = update_progress.snapshot(tx)
    return {
        "current_version": get_version(),
        "latest_version": version.strip() if rc == 0 else "",
        **({"official_tags": official_tags} if official_tags is not None else {}),
        "update_tx": update_tx,
        "update_progress": progress,
        "letter": letter,
        **status,
        **update_progress.boot_status(tx, progress),
        **({owner: _deployment_policy.body_status()} if (owner := _deployment_policy.body_owner()) else {}),
    }


def _acquire_repo_mutation_lock() -> tuple[Any, JSONResponse | None]:
    """Serialize owner-triggered repo/reset mutations with managed updates."""
    from supervisor.update_merge import acquire_update_lock, active_update_tx

    try:
        lock_fh = acquire_update_lock()
    except RuntimeError:
        return None, json_error(
            "Another update or recovery operation is already changing the checkout.",
            409,
        )
    try:
        if active_update_tx():
            return None, json_error("A managed update transaction is still active; finish or recover it first.", 409)
        acquired, lock_fh = lock_fh, None
        return acquired, None
    finally:
        _release_repo_mutation_lock(lock_fh)


def _release_repo_mutation_lock(lock_fh: Any) -> None:
    from supervisor.update_merge import release_update_lock

    if lock_fh is not None:
        release_update_lock(lock_fh)


async def api_reset(request: Request) -> JSONResponse:
    """Read the durable outcome or admit a versioned Reset to its restart owner."""
    from supervisor.state_initialization import (RESET_CONFIRMATION, ResetProtectionUnavailable, ResetStillConnected,
        confirmation_refusal, hand_off_runtime_reset, request_runtime_reset, reset_status)
    data_dir = request_drive_root(request)
    if request.method in {"GET", "HEAD"}:
        return JSONResponse(reset_status(data_dir))
    body = await request_json_or(request, {})
    # Version both the door and confirmation so old clients cannot mistake acceptance for refusal.
    if (request.url.path.rstrip("/") != "/api/reset/v1"
            or not isinstance(body, dict) or body.get("confirm") != f"{RESET_CONFIRMATION}:v1"):
        return json_error(confirmation_refusal({}), 400, reason="reset_confirmation_required")
    state = request.app.state
    if not callable(getattr(state, "request_restart", None)) or not restart_consumer_is_live(state):
        return json_error("This server cannot hand Reset to a new process.", 409)

    def request_and_restart() -> JSONResponse:
        from ouroboros.store_switch import read_switch_intent
        proof = getattr(state, "reset_launch_protection", None)
        if not restart_consumer_is_live(state):
            return json_error("This server cannot hand Reset to a new process.", 409)
        if not callable(proof) or not proof(data_dir):
            return json_error(str(ResetProtectionUnavailable()), 409, reason="reset_protection_unproved")
        lock_fh, lock_error = _acquire_repo_mutation_lock()
        if lock_error is not None:
            return lock_error
        try:
            if read_switch_intent(data_dir) is not None:
                return json_error("A version switch is pending.", 409)
            reset_id = request_runtime_reset(data_dir, launch_protection=lambda: proof(data_dir))
            try:  # old credentials and the old generation's Panic door remain valid until exit
                if not _request_restart(request, require_consumer=True):
                    raise RuntimeError("No restart callback accepted Reset")
            except Exception as exc:
                hand_off_runtime_reset(data_dir, [str(exc)])
                raise
            state.reset_update_lock, lock_fh = lock_fh, None  # held until exit
            return JSONResponse({"status": "requested", "restarting": True, "reset_id": reset_id})
        except (ResetProtectionUnavailable, ResetStillConnected) as exc:  # nothing was recorded
            return json_error(str(exc), 409, reason=exc.reason)
        except Exception as exc:
            return json_exception(exc)
        finally:
            _release_repo_mutation_lock(lock_fh)
    return await run_sync_to_completion(request_and_restart)


async def api_command(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        cmd = body.get("cmd", "")
        # A real emergency stop outranks the note door and every load: a body carrying an actual `/panic` command is handled
        # as the command whatever else it names, while a note's own words (a `/panic` inside `text`) stay literal data.
        if read_command(cmd).name == "/panic":
            from ouroboros.server_control import PANIC_UNCONFIRMED
            surface = body.get("client_surface")
            saved = await take_panic(request, cmd, "web_ui_http" if isinstance(surface, dict) else "other_http", surface)
            if saved:
                return JSONResponse({"status": "ok", "persisted": True})
            return (json_error("Panic emergency owner is unavailable.", 503) if saved is None
                    else json_error(PANIC_UNCONFIRMED, 503, code="panic_unconfirmed"))  # it runs either way
        if "author" in body:  # an agent's note: literal text, never a command (§15)
            from ouroboros.gateway.agent_note import api_agent_note
            return await api_agent_note(request, body)
        from ouroboros.peer_letter_reply import is_selection as selects_letter_part

        target = body.get("reply_to", "")
        if selects_letter_part(target):
            return json_error("Commands cannot reply to a letter part.", 400, code="peer_letter_reply_command", accepted=False)
        if not isinstance(target, str):
            return json_error("reply_to must be an address string", 400, accepted=False)
        if "cmd" not in body:  # neither a command nor a note (the author branch above took a note); an explicitly present empty cmd stays the old 200 no-op
            return json_error("cmd is required (an agent's note sends text and author)", 400, accepted=False)
        if cmd:
            from supervisor.message_bus import get_bridge, log_chat

            try:
                bridge = get_bridge()
            except AssertionError:
                bridge = None
            if (refused := boot_precondition(body)) is not None:
                return refused
            from supervisor.message_ingress import ui_control_fact

            try:  # the producer that composed this command from a control names it; typed text never does
                control = ui_control_fact(body.get("ui_control"), pressed_at=utc_now_iso(), command=str(cmd))
            except ValueError as exc:
                return json_error(str(exc), 400, accepted=False)
            visible_text = str(body.get("visible_text") or "").strip()
            task_constraint = body.get("task_constraint") if isinstance(body.get("task_constraint"), dict) else None
            visible_task_id = str(body.get("visible_task_id") or "").strip()
            deduped = {"ok": True, "deduped": True, "task_id": visible_task_id}
            if visible_task_id:  # a repeat of a queued command is answered before any source is read
                now = time.monotonic()
                expired = [
                    key for key, ts in _RECENT_VISIBLE_COMMANDS.items()
                    if now - ts > _VISIBLE_COMMAND_DEDUPE_SEC
                ]
                for key in expired:
                    _RECENT_VISIBLE_COMMANDS.pop(key, None)
                if visible_task_id in _RECENT_VISIBLE_COMMANDS:
                    return JSONResponse(deduped)
            reply: dict[str, Any] = {}
            if "reply_excerpt" in body:
                from ouroboros.chat_references import ingress_reply
                try:  # a refused command reserves no id, and no lock is held while its source is read
                    reply = await asyncio.to_thread(ingress_reply, request_drive_root(request), body)
                except ValueError as exc:
                    return json_error(str(exc), 400, accepted=False)
                if visible_task_id in _RECENT_VISIBLE_COMMANDS:  # a twin was queued while this one waited; no await follows
                    return JSONResponse(deduped)
            send_kwargs: dict[str, Any] = {"broadcast": False, "suppress_chat_log": bool(visible_text)}
            if task_constraint:
                send_kwargs["task_constraint"] = task_constraint
            # Owner Surface Fact: messages through this endpoint (CLI `chat send`,
            # SPA heal/repair posts) would otherwise masquerade as ordinary web
            # frames. The honest stamp names the ENDPOINT — the host cannot know
            # the true caller here (disclosed non-goal).
            send_kwargs["task_metadata"] = {"client_surface": {"channel": "api_command"}, "reply_to": body.get("reply_to", ""),
                                            **({"ui_control": control} if control else {})}
            if reply:
                send_kwargs["accepted_reply"] = reply
                send_kwargs["task_metadata"].update(reply_excerpt=reply["excerpt"], reply_reference=reply)
            # Publication precedes readiness. Bind the independent owner, keeping
            # this transport's metadata if the supervisor becomes ready meanwhile.
            if bridge is None or read_command(cmd).name == "/restart":
                callback = getattr(request.app.state, "startup_owner_command", None)
                action = callback(cmd, send_kwargs=send_kwargs) if callable(callback) else None
                if action is not None:
                    return JSONResponse({"status": "ok"}, background=BackgroundTask(action))
            if bridge is None:
                return unopened_error(request.app.state, "Complete provider setup before sending this command.")
            bridge.ui_send(cmd, **send_kwargs)
            if visible_task_id:
                _RECENT_VISIBLE_COMMANDS[visible_task_id] = time.monotonic()
            if visible_text:
                # The live and saved receipts share the caller's correlation id.
                # Without one, the id stays empty until the router promotes the task.
                receipt = {"ts": utc_now_iso(), "source": "skill_repair", "task_id": visible_task_id}
                payload = {
                    "type": "chat",
                    "role": "system",
                    "content": visible_text,
                    "system_type": "skill_repair",
                    **receipt,
                }
                if not visible_task_id:
                    payload["task_id_pending"] = True
                broadcast_ws_sync(payload)
                log_chat("system", 0, 0, visible_text, **receipt)
        return JSONResponse({"status": "ok"})
    except Exception as exc:
        return json_exception(exc, 400)


async def api_git_log(_request: Request) -> JSONResponse:
    """Return recent commits, tags, and current branch/sha."""
    try:
        from supervisor.update_recovery import recovery_git_log

        status, payload = await asyncio.to_thread(recovery_git_log)
        return JSONResponse(payload, status_code=status)
    except Exception as exc:
        return json_exception(exc)


def _body_refusal() -> dict:
    """The typed refusal of a door that would replace a serving program another owner replaces, before any lock,
    fetch, writer fence or restart (``deployment_policy.body_replacement_refusal``); ``{}`` for Ouroboros's own checkout."""
    refusal = _deployment_policy.body_replacement_refusal()
    return {"error": refusal, "code": _deployment_policy.body_owner()} if refusal else {}


def _unreadable_target(reason: str, detail: str, status: dict | None = None) -> dict:
    """Keep Git diagnostics in the preparation facts, outside the owner's message."""
    log.warning("Cannot read the selected version: %s", detail)
    return {"error": "Ouroboros could not read the selected version. Try again when it is available locally.",
            "status": {**(status or {}), "details": detail}, "reason": reason, "outcome": "not_applied"}


def _switch_precondition(root: Any, repo: Any, sha: str, *, restore: bool) -> tuple[_TargetReaders | None, dict | None]:
    """Restore and Replace qualify the pinned commit before stopping work."""
    from ouroboros.store_switch import ResetRecordError, target_readers
    from supervisor.git_ops_rescue import ignored_transition_refusal

    try:
        readers = target_readers(root, repo, sha, restore=restore, replace=not restore)
    except ResetRecordError as exc:
        return None, {"error": str(exc), "reason": "reset_record_unreadable", "outcome": "not_applied"}
    except TargetReadError as exc:
        return None, _unreadable_target("restore_not_applied" if restore else "target_unreadable", str(exc))
    if readers.constitution is False:
        return None, {"error": "Choose a version with a nonempty BIBLE.md.", "reason": "replace_checkout_refused", "outcome": "not_applied"}
    if readers.reset_refusal:
        return None, {"error": readers.reset_refusal, "reason": "reset_profile_unavailable_in_target",
                      "outcome": "not_applied"}
    if risk := ignored_transition_refusal(sha, via_head=not restore):
        error = (f"Restore was not applied because Git-ignored files could not be kept safe: {risk}. No work was stopped."
                 if restore else risk)
        return None, {"error": error, "reason": _IGNORED_UPDATE_RISK, "outcome": "not_applied"}
    return readers, None


def rollback_through_door(target: str, *, door: str, request_restart: Callable[[], bool],
                          label: str = "") -> tuple[int, dict]:
    """UI and ``vcs_rollback`` (P4-S): lock, resolve, interrupt writers; restore now or defer the store switch until
    restart exit, named by ``label`` (what the person or the mind chose; ``target`` is the commit it previewed). Index
    lock refusal (409 ``restore_not_applied``) does not restart; the aborted-update path decides task readmission."""
    from supervisor.restart_returns import RestoreRestartReceiptUnavailable, interrupt_restart_return
    from supervisor.git_ops import DRIVE_ROOT, REPO_DIR, git_capture, rollback_to_version
    from supervisor.git_ops_reset import IndexLockRefusal, refusal_parts
    from ouroboros.store_switch import HistoryHandoff, UnreadableSwitch, no_switch_intent, switch_or_reset

    reason = {"ui_rollback": "ui_rollback", "vcs_rollback": "agent_rollback_tool"}[door]
    if managed := _body_refusal():
        return 403, managed
    if (refusal := _index_lock_precondition()) is not None:
        return refusal.status_code, json.loads(refusal.body)
    if detail := boot_checkout_refusal(REPO_DIR):
        return 409, {"error": f"Restore was not applied: {detail}. No work was stopped.",
                     "reason": "git_checkout_unverified", "outcome": "not_applied"}
    lock_fh, lock_error = _acquire_repo_mutation_lock()
    if lock_error is not None:
        return lock_error.status_code, json.loads(lock_error.body)
    try:
        with local_git_objects():
            rc, target_sha, error = git_capture(["git", "rev-parse", "--verify", f"{target}^{{commit}}"])
        if rc != 0:
            return 400, {"error": error or f"cannot resolve {target}"}
        target_sha = target_sha.strip()
        readers, refusal = _switch_precondition(DRIVE_ROOT, REPO_DIR, target_sha, restore=True)
        if refusal is not None:
            return 409, refusal
        if (fence := _refused_stop("manual_rollback")) is not None:
            return fence.status_code, json.loads(fence.body)
        handoff = HistoryHandoff()
        try:
            with interrupt_restart_return(DRIVE_ROOT, legacy_reader=readers.legacy_reader) as settle:
                outcome = switch_or_reset(DRIVE_ROOT, REPO_DIR, target_sha=target_sha, target_ref=label or target, readers=readers,
                    reason=reason, door=door, reset=lambda: rollback_to_version(target_sha, reason=reason), handoff=handoff)
                settle(outcome)
        except Exception as exc:
            if getattr(exc, "before_tree_effects", False) and no_switch_intent(DRIVE_ROOT):
                _respawn_workers_after_failed_update()
            if isinstance(exc, RestoreRestartReceiptUnavailable):
                return 409, {"error": f"Restore could not verify the saved restart records: {exc}",
                             "reason": "restore_restart_receipt_unavailable", "outcome": "not_applied"}
            if not isinstance(exc, IndexLockRefusal) or not exc.before_tree_effects:
                raise
            return 409, {"error": f"the restore was not applied: Git refused its reset: {refusal_parts(exc)[1]}",
                         "reason": "restore_not_applied"}
        ok, msg, deferred = outcome
        if not ok:
            if getattr(outcome, "before_tree_effects", False) and no_switch_intent(DRIVE_ROOT):
                _respawn_workers_after_failed_update()
                if isinstance(outcome, UnreadableSwitch):
                    return 409, _unreadable_target("restore_not_applied", msg)
                return 409, {"error": msg, "reason": "restore_not_applied", "outcome": "not_applied"}
            return 500, {"error": msg, "restart_required": True}
        try:
            restarting = request_restart()
        except Exception:
            log.warning("rollback restart request failed", exc_info=True)
            restarting = False
        if restarting:
            from supervisor.worker_health import record_update_restart
            record_update_restart()
        else:
            handoff.resume_inline()
        return 200, {"status": "ok" if restarting else "restart_required", "message": msg,
                     "restarting": restarting, "switch_deferred": deferred}
    finally:
        _release_repo_mutation_lock(lock_fh)


async def api_git_rollback(request: Request) -> JSONResponse:
    """Roll back to a commit or tag, then restart: the complete restore transaction runs off the gateway event loop
    on ``target``, named by ``label`` (what the person chose, the release a row shows)."""
    try:
        body = await request.json()
        target, label = body.get("target", "").strip(), str(body.get("label") or "").strip()
        if not target:
            return json_error("missing target", 400)
        status, payload = await asyncio.to_thread(rollback_through_door, target, door="ui_rollback", label=label,
                                                  request_restart=lambda: _request_restart(request))
        return JSONResponse(payload, status_code=status)
    except Exception as exc:
        return json_exception(exc)


async def api_git_promote(request: Request) -> JSONResponse:
    """Promote the current dev branch to the runtime's stable branch off the event loop."""
    if managed := _body_refusal():
        return JSONResponse(managed, status_code=403)
    branch_dev, branch_stable = _runtime_branch_defaults(request)

    def _promote() -> JSONResponse:
        lock_fh, lock_error = _acquire_repo_mutation_lock()
        if lock_error is not None:
            return lock_error
        try:
            from supervisor.git_ops import promote_branch_exact

            ok, result = promote_branch_exact(branch_dev, branch_stable, push_remote=False)
            if not ok:
                return json_error(str(result.get("error") or "promotion failed"), 400,
                                  **({"reason": result["reason"]} if result.get("reason") else {}))
            return JSONResponse({"status": "ok", "sha": result["sha"],
                                 "message": f"{branch_stable} updated to {result['sha'][:8]}"})
        finally:
            _release_repo_mutation_lock(lock_fh)

    try:
        return await asyncio.to_thread(_promote)
    except Exception as exc:
        return json_exception(exc)


async def api_update_status(_request: Request) -> JSONResponse:
    """Return passive managed-update status without fetching."""
    try:
        return JSONResponse(await asyncio.to_thread(
            _managed_update_payload, fetch=False, include_tags=False,
        ))
    except Exception as exc:
        return json_exception(exc)


def _checked_payload(on_replacement: Callable[[CheckedReplacement], None] | None = None) -> dict[str, Any]:
    """One fetching check; a completed one changes availability for every client, never the retained attempt (#1818)."""
    with fetching_update_check():
        payload = _managed_update_payload(fetch=True, include_tags=True, on_replacement=on_replacement)
    if payload.get("check_ok") is True:
        update_progress.notify_changed()
    return payload


async def api_update_check(_request: Request) -> JSONResponse:
    """Fetch the managed remote and return fresh update status."""
    try:
        return JSONResponse(await asyncio.to_thread(_checked_payload))
    except Exception as exc:
        return json_exception(exc)


def _respawn_workers_after_failed_update(expected_reason: str = "") -> bool:
    """Revive workers when an update aborts after they were stopped (no restart follows), once this generation's boot
    started its pool after restoring its saved queue, its first tick or not; before that, that boot starts them (#5136).
    True when this server can take work again: admission reopened, and the pool started or is that boot's to start."""
    try:
        from supervisor import workers

        if not workers.open_repo_writer_admission_after_update_abort(expected_reason):
            return False
        return not workers.BOOT_POOL_STARTED or workers.ensure_worker_pool_started(allow_disabled_restart=True)
    except Exception:
        log.warning("update_apply: failed to respawn workers after aborted update", exc_info=True)
        return False


def _restart_extra_if_workers_lost(returned: bool | None) -> dict:
    """The extra a refused Replace answer owes beside its respawn result (#6668): when the workers did not come
    back this server cannot take work again, so the answer must carry ``restart_required`` for the Updates
    panel to offer Restart."""
    return {"restart_required": True} if returned is False else {}


async def api_update_preflight(_request: Request) -> JSONResponse:
    """Plan the managed update as a REAL 3-way merge (P2). Does NOT touch the live
    worktree/branch/index (it fetches + merges in an isolated temp worktree), so the UI
    can present the right staged choice (auto / assisted / manual)."""
    try:
        from supervisor.update_merge import detect_duplicate_local_commits, plan_managed_update_merge
        from ouroboros.update_impact import update_effects

        plan = await asyncio.to_thread(plan_managed_update_merge, fetch=True)
        if plan.get("kind") == "conflicting":  # leads for the choice a conflict leaves; no other plan needs them
            plan["duplicate_local_commits"] = await asyncio.to_thread(
                detect_duplicate_local_commits, plan["base_sha"], plan["target_sha"])
        effects = await asyncio.to_thread(update_effects, plan)
        return UTF8JSONResponse({"merge_plan": _public_merge_plan(plan), "effects": effects,
                                 **await _preflight_description(plan)})
    except Exception as exc:
        return json_exception(exc)


async def _preflight_description(plan: dict) -> dict:
    """Prose and qualification of exactly this plan's range; unavailable means unknown, never a refusal."""
    from ouroboros.update_qualification import preflight_description

    try:
        return await asyncio.to_thread(preflight_description, plan)
    except Exception:
        log.warning("update preflight: range description unavailable", exc_info=True)
        return {"letter": None, "qualification": None}


async def api_update_description(request: Request) -> JSONResponse:
    """Admit one Main writer for a named range, a fresh check, or the offer already shown."""
    from ouroboros.update_letter import (
        AdmissionUnconfirmed, RecordBusy, RecordUnreadable, description_offer_key, request_description)
    body = await request_json_or(request, {})
    body = body if isinstance(body, dict) else {}
    mode = str(body.get("mode") or "")
    base_sha, target_sha = (str(body.get(name) or "").strip().lower() for name in ("base_sha", "target_sha"))
    named = mode in ("write", "rewrite") and base_sha and target_sha
    offer = description_offer_key(body) if mode == "offer" else None
    if not named and not offer and (mode != "latest" or base_sha or target_sha):
        return json_error("Use write/rewrite with base_sha and target_sha, offer with base_sha, target_sha, "
                          "update_channel and target_ref, or latest alone.", 400)
    unsaved: dict[str, Any] = {}  # facts of this press's check, independent of the description outcome
    try:
        if named:
            payload, outcome = None, await asyncio.to_thread(request_description, mode, base_sha, target_sha,
                                                             admit=_admit_description_task)
        else:
            payload, outcome = await asyncio.to_thread(_describe_latest, offer, unsaved)
        if outcome["outcome"] == "in_flight":
            return json_error("A description is already being written.", 409,
                              task_id=outcome["task_id"], task_status=outcome["status"])
        if outcome["outcome"] == "range_not_offered":
            return json_error("This range has no checked update, retained material or saved description; "
                              "check for updates first.", 409, legal_ranges=outcome["legal_ranges"])
        if outcome["outcome"] == "offer_changed":
            return json_error("The update shown is no longer the one last checked; nothing was requested. Check for "
                              "updates first.", 409, reason="offer_changed")
        if outcome["outcome"] == "offer_unavailable":
            return json_error("Could not confirm the update to describe; nothing was requested. Check again.",
                              503, reason="offer_unavailable")
        if outcome["outcome"] == "range_unavailable":
            return json_error("The check found an update, but could not identify two distinct revisions to describe.",
                              409, reason="range_unavailable", **unsaved)
        if outcome["outcome"] == "refused":
            if outcome["reason"] == "task_status_unknown":
                return json_error(f"The existing writing task ({outcome['task_id']}) has unknown status; no new task was requested. "
                                  "Check its status before asking again.", 503, reason="task_status_unknown",
                                  task_id=outcome["task_id"], task_status="unknown", **unsaved)
            if outcome["reason"] == "request_not_recorded":
                return json_error("The description record is missing or changed; nothing was requested. "
                                  "Check and describe again.", 503, reason="request_not_recorded", **unsaved)
            return json_error(f"The writing task was not accepted ({outcome['reason']}).", 503,
                              reason=outcome["reason"], **unsaved)
        if named and outcome["outcome"] == "queued":
            update_progress.notify_changed()
        answer = {"status": outcome["outcome"], **{name: outcome[name]
                  for name in ("task_id", "key", "replaces_revision") if name in outcome}}
        return JSONResponse(answer if named else {**answer, "update": payload, "checked_key": outcome["checked_key"]})
    except RecordBusy:
        return json_error("The update description record is busy; nothing was requested.", 503,
                          reason="record_busy", **unsaved)
    except RecordUnreadable as exc:
        return json_error(f"{exc}; nothing was requested.", 503, reason="request_not_recorded", **unsaved)
    except AdmissionUnconfirmed as exc:  # the request keeps this task id: the page keeps it and shows these words
        return json_error(str(exc), 503, reason="task_status_unknown", task_id=exc.task_id, task_status="unknown",
                          admission_outcome="unconfirmed", **unsaved)  # this press's writer, not a refused second one
    except Exception as exc:
        return json_exception(exc, **unsaved)


def _describe_latest(offer: dict[str, str] | None = None, unsaved: dict[str, Any] | None = None) -> tuple[dict, dict]:
    """Check then request its range; for an exact offer, read only. A closed page drops only its wait."""
    from ouroboros.update_letter import request_latest, request_offer

    found: list[CheckedReplacement] = []  # this press's own check's witness; a passive read has none
    payload = _checked_payload(found.append) if offer is None else _managed_update_payload(fetch=False, include_tags=False)
    if unsaved is not None and payload.get("check_saved") is False:  # a refusal then still names what was found
        unsaved.update((n, payload[n]) for n in ("check_saved", "update_channel", "available", "latest_version", "latest_short_sha") if n in payload)
    outcome = request_offer(payload, offer, admit=_admit_description_task) if offer is not None else request_latest(
        payload, admit=_admit_description_task, replacement=found[0] if found else None)
    if outcome["outcome"] == "queued":
        update_progress.notify_changed()
    return payload, outcome


def _admit_description_task(task_id: str, text: str, metadata: Dict[str, Any]) -> str:
    """Admit the owner's description request as an ordinary root task in the owner chat; return ``""`` or the refusal
    reason, or raise ``AdmissionUnconfirmed`` when neither is known. Nothing else is started or stopped. Typed as a
    root like every host-started one, so a host retry stays this request's own attempt. The press is the web panel's:
    while the binding is known empty (no owner message yet) the task is Main's, where the panel's door opens it; a
    bound or unreadable binding is used as read."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.update_letter import AdmissionUnconfirmed
    from supervisor.queue import enqueue_with_admission_receipt
    from supervisor.state import control_value, load_state

    st = load_state()
    unbound = control_value(st, "owner_chat_id") == (True, None)
    admitted = enqueue_with_admission_receipt({  # its mark covers a row kept unconfirmed; a durable one is saved
        "id": task_id, "type": "task", "chat_id": WEB_UI_CHAT_ID if unbound else int(st.get("owner_chat_id") or 0),
        "root_task_id": task_id, "delegation_role": "root", "text": text, "metadata": metadata,
        "_require_worker_pool": True, "_require_unique_task_id": True}, mark="update_description_requested")
    answer = admitted if isinstance(admitted, dict) else {"_admission_blocked": "refused"}
    if answer.get("_admission_uncertain"):  # neither queued nor refused: the request keeps this task id
        raise AdmissionUnconfirmed(task_id)
    blocked = answer.get("_admission_blocked")
    return str(answer.get("_worker_pool_disabled_reason") or blocked) if blocked else ""


_KNOWN_UPDATE_PLAN_KINDS = frozenset({"clean", "conflicting"})
_IGNORED_UPDATE_RISK = "ignored_files_at_risk"


def _public_merge_plan(plan: dict) -> dict:
    return {k: v for k, v in plan.items() if not k.startswith("_")}  # private planner evidence stays server-side


def _plan_is_clean(plan: dict) -> bool:
    """True for a complete deterministic Git plan with no semantic conflict."""
    return (
        str(plan.get("kind") or "") == "clean"
        and type(plan.get("local_dirty_count")) is int
        and plan.get("local_dirty_count") >= 0
        and bool(str(plan.get("merge_commit") or ""))
        and not plan.get("code_conflict_paths")
        and not plan.get("doc_conflict_paths")
    )


def _update_plan_refusal(plan: dict, base_sha: str, target_sha: str, *, strategy: str,
                         previous: dict | None = None) -> dict | None:
    expected = {"base_sha": base_sha, "target_sha": target_sha}
    if previous is not None:
        expected.update({key: previous.get(key) or "" for key in ("target_ref", "update_channel")})
    if any(plan.get(key) and plan[key] != value for key, value in expected.items()):
        detail, reason = "The update changed after preflight; check again.", "release_moved"
    elif (plan.get("base_sha") and plan.get("target_sha") and
          all((plan.get(key) or "") == value for key, value in expected.items()) and
          (plan.get("available") and plan.get("kind") in _KNOWN_UPDATE_PLAN_KINDS
           or strategy == "replace" and plan.get("kind") == "current")):
        if plan["kind"] == "clean" or strategy in ("assisted", "replace"):
            return None
        detail = "Git found conflicts. Check the update again and choose how to resolve them."
        reason = "assisted_confirmation_required"
    else:
        detail = plan.get("error") or "No actionable managed update could be verified."
        reason = plan.get("reason") or "update_plan_unavailable"
    return {"error": detail, "reason": reason, "outcome": "not_applied", "merge_plan": _public_merge_plan(plan)}


def _index_lock_precondition() -> JSONResponse | None:
    from supervisor.git_ops_reset import observe_index_lock

    try:
        fact = observe_index_lock()
    except (OSError, RuntimeError) as exc:
        return JSONResponse({
            "error": f"Not applied: could not check Git's index lock: {exc}. No work was stopped.",
            "reason": "index_lock_check_failed", "outcome": "not_applied",
        }, status_code=409)
    if fact["exists"]:
        return JSONResponse({
            "error": f"Not applied: Git index lock exists at {fact['path']}. No work was stopped.",
            "reason": "index_lock_present", "outcome": "not_applied", "index_lock": fact,
        }, status_code=409)
    return None


def _quiesce_repo_writers(reason: str) -> list[str]:
    """Pause launches while existing launch and Resume writes hand over to the still-running pool."""
    from supervisor.conversation_lane import retry_after_update_refusal
    from supervisor.workspace_preparation import pause_admission, resume_admission

    pause_admission()
    try:
        blockers = _stop_repo_writers(reason)
    finally:
        resume_admission()
    if blockers:
        retry_after_update_refusal()
    return blockers


def _stop_repo_writers(reason: str) -> list[str]:
    """Close new writers, drain in-process turns, settle the server's own maintenance, then prove the pool stopped."""
    from ouroboros.server_maintenance import check_stopped_update_returns
    from supervisor.git_ops import DRIVE_ROOT
    from supervisor import conversation_lane, restart_retention as returns, worker_owner_wait, workers as worker_state
    from supervisor.worker_health import observe_stopping_calls

    restart_transaction_id = uuid.uuid4().hex if reason != "manual_rollback" else ""
    undo_gate = worker_state.begin_repo_writer_drain(f"managed_update:{reason}", restart_transaction_id)
    update_progress.advance("draining_writers")
    blocked = worker_state.drain_repo_writers()
    if blocked:
        blocked[:] = [f"active:{label}" for label in blocked]  # keep the drain's matching writer facts
    else:  # the server's own maintenance yields before any author is interrupted; its lanes read this gate
        from ouroboros.config import REPO_WRITER_DRAIN_SEC

        lanes = getattr(sys.modules.get("ouroboros.maintenance"), "child", None)  # never loaded: no lane, no child
        blocked = [f"maintenance:{lane}" for lane in (lanes.settle(REPO_WRITER_DRAIN_SEC) if lanes else ())]
    if blocked:
        undo_gate()
        return blocked
    try:
        with worker_state._queue_lock:
            # An admitted turn can still be publishing. Teardown cannot return it on proof of a worker's exit.
            if waiting := conversation_lane.awaiting_turns(include_reserved=True):
                undo_gate()
                return [f"conversation_handoff:{meta['task']['id']}" for meta in waiting]
            update_returns = returns.capture_update_returns(DRIVE_ROOT, worker_state.RUNNING, worker_state.WORKERS,
                                                            return_ids=())
    except Exception as exc:
        undo_gate(keep_closed=True)  # an unverified return batch must still hold admission
        return [f"saved_work_handoff:{type(exc).__name__}: {exc}"]
    preserve_running_task_ids: set[str] = set()
    if restart_transaction_id:
        try:
            from ouroboros.delegate_recovery import prepare_planned_restart_handoffs
            from ouroboros.owner_wait import prepare_owner_wait_handoffs

            owner_wait_ids = prepare_owner_wait_handoffs(
                DRIVE_ROOT, worker_state.RUNNING, restart_transaction_id,
            )
            preserve_running_task_ids = prepare_planned_restart_handoffs(
                DRIVE_ROOT,
                worker_state.RUNNING,
                restart_transaction_id=restart_transaction_id,
                additional_task_ids=owner_wait_ids,
                reserve_only=True,
            )
            from supervisor.queue import name_queue_returns

            # The update's restart returns active work and the runnable queue (#1563), its list taken once the
            # durable admissions already writing settled; it names no RETURNS_NAMED (#2799).
            return_ids = returns.prepare_restart_returns(
                DRIVE_ROOT, worker_state.RUNNING,
                name_queue_returns(worker_state.PENDING, update_return_id=restart_transaction_id),
                transaction_id=restart_transaction_id, direct=worker_state.direct_chat_turns(),
                owner_wait_ids=owner_wait_ids, delegate_ids=preserve_running_task_ids, quiz_reader=False)
        except Exception as exc:
            undo_gate()
            log.warning("Managed update owner-wait handoff preparation failed", exc_info=True)
            return [f"owner_wait_handoff:{type(exc).__name__}: {exc}"]
        with worker_state._queue_lock:
            for task_id, captured in update_returns["rows"].items():
                captured["returning"] = task_id in return_ids
    update_progress.advance("stopping_workers")
    with observe_stopping_calls(DRIVE_ROOT, worker_state.RUNNING) as interrupted:
        survivors = worker_owner_wait.after_park_writes(lambda: worker_state.kill_workers_for_update(
            result_reason="Task interrupted by an owner-requested managed update.", terminal_status="interrupted",
            preserve_running_task_ids=preserve_running_task_ids, update_return_id=restart_transaction_id))
    if survivors:
        if survivors[0].startswith(("services: ", "owner_wait_handoff: ")):
            undo_gate()  # refused before any work was asked to end
        return survivors
    check_stopped_update_returns(DRIVE_ROOT, update_returns)
    update_returns["quiesced"] = True  # every author ended: its saved work may go back, whatever service does not end
    try:
        from ouroboros.tools.services import kill_all_services

        update_progress.advance("stopping_services")
        stopped = kill_all_services(DRIVE_ROOT, wait=True, include_keep_alive=True)
    except Exception as exc:
        return [f"services:{type(exc).__name__}: {exc}"]
    failed = [
        str(item.get("service_id") or item.get("name") or "unknown")
        for item in stopped
        if isinstance(item, dict)
        and (item.get("stop_failed") or item.get("cleanup_dispatched") is False
             or item.get("state") in {"running", "cleanup_pending"}
             or item.get("lifecycle") in {"running", "cleanup_pending"})
    ]
    try:
        from ouroboros.process_custody import quiesce_custodied_services

        _custody_ok, custody_blockers = quiesce_custodied_services(DRIVE_ROOT)
    except Exception as exc:
        custody_blockers = [f"custody_ledger:{type(exc).__name__}: {exc}"]
    blockers = [f"service:{label}" for label in failed] + custody_blockers
    if not blockers:
        if restart_transaction_id:  # a helper started after the returns were named (#3192)
            returns.name_late_returns(DRIVE_ROOT, restart_transaction_id)
        update_returns["interrupted_calls"] = (restart_transaction_id, interrupted)
    return blockers


def _refused_stop(reason: str) -> JSONResponse | None:
    """Update, Replace and both Restore doors can return work despite a surviving service, but only with
    this attempt's saved batch and proof its pool stopped. An earlier batch or an empty pool cannot prove that."""
    from supervisor import restart_retention as returns
    from supervisor.workers import repo_writer_gate_held

    earlier, held = returns._update_returns, repo_writer_gate_held()
    blockers = _quiesce_repo_writers(reason)
    if not blockers:
        return None
    log.warning("The repository writers did not all stop (%s): %s", reason, "; ".join(blockers))
    batch = returns._update_returns
    ended = not held and batch is not earlier and batch["quiesced"]
    update_progress.refuse("update_writer_fence_blocked", blockers)  # the returned work may read it at once
    return _fence_failure(blockers, returned=_respawn_workers_after_failed_update() if ended else None)


def _fence_failure(blockers: list[str], stash_note: str = "", *, returned: bool | None = None) -> JSONResponse:
    """A held gate or a failed return needs Restart. A stash note alone speaks for local files."""
    from supervisor.workers import RUNNING, repo_writer_gate_held

    held = repo_writer_gate_held()
    restart_required = held or returned is False
    writers = getattr(blockers, "writers", {})
    files = "" if stash_note else " The repository was not changed."
    handoff = all(item.startswith("conversation_handoff:") for item in blockers)
    if returned is None and blockers and (handoff or all(item.startswith("active:") for item in blockers)):
        # Only the lane row's own folder fact: a placement retry alone can have other causes.
        folder = handoff and any(RUNNING.get(item.partition(":")[2], {}).get("_placement_folder_wait") for item in blockers)
        turns = {row["kind"] for row in writers.values() if row.get("executor") != "inline_call"}
        advice = ("New work is held. Restart Ouroboros to continue." if held
                  else "A conversation is waiting for its Project folder. Restore the folder or choose a usable one, then try again." if folder
                  else "A conversation was waiting to start. Please try again shortly." if handoff
                  else "Answer any open question, then try again when the work finishes." if turns
                  else "Try again when it finishes.")
        if not held and "direct_chat" in turns:
            advice = "If you paused the chat, resume it. " + advice
        error = f"No work was stopped by this request.{files} {advice}"
    elif restart_required:
        left = ("Work is held: it could not be proven stopped or brought back." if held
                else "Work was interrupted and the workers did not start again.")
        error = f"Nothing was applied.{files} {left} Restart Ouroboros to continue. The blockers name what did not settle."
    elif returned:
        error = (f"Nothing was applied.{files} Work goes on: saved tasks are back in the queue or wait for Resume. A "
                 "task with nothing saved may have been interrupted, and services that were stopped stay stopped. The blockers "
                 "name what may still be running.")
    else:
        error = ("Nothing was applied: background maintenance, a handoff or a service's record had not settled. This attempt stopped "
                 f"no work.{files} Try again later.")
    summary = " " + update_progress.writer_summary(writers) if writers else ""
    return JSONResponse({
        "error": error + summary, "reason": "update_writer_fence_blocked", "blockers": blockers,
        **({"active_writers": writers} if writers else {}),
        "restart_required": restart_required, **({"stash_note": stash_note} if stash_note else {}),
    }, status_code=409)


def _rollback_fenced_update(reason: str, error: str, *, handoff=None, **extra: Any) -> JSONResponse:
    from supervisor.update_merge import (
        active_update_tx, mark_update_tx_gate_blocked, rollback_managed_update, write_update_tx, _rollback_target_unmet,
    )

    tx = active_update_tx()
    failure = tx.get("git_failure") or {}
    unapplied = bool(failure.get("before_tree_effects")) and not _rollback_target_unmet(
        str(tx.get("pre_update_sha") or ""), str(tx.get("pre_update_branch") or ""))
    if tx:
        tx["rollback_error"] = error
        write_update_tx(tx)
    update_progress.advance("rolling_back")
    ok, message = rollback_managed_update(reason)
    if ok:
        if handoff is not None:
            handoff.resume_inline(restored=True)
        _respawn_workers_after_failed_update()
        return JSONResponse(
            {"error": error, "rolled_back": not unapplied, "outcome": "not_applied" if unapplied else "rolled_back",
             "rollback": message, "stash_note": message, **extra},
            status_code=409,
        )
    if not active_update_tx().get("stash_restore"):
        mark_update_tx_gate_blocked(reason, message)
    return JSONResponse(
        {
            "error": error,
            "rolled_back": False,
            "rollback": message,
            "stash_note": message,
            "restart_required": True,
            **extra,
        },
        status_code=500,
    )


def _replace_refusal_response(tx: dict, failure: tuple[bool, str, bool] | Exception, payload: dict) -> JSONResponse | None:
    """Only a producer's no-tree-effect proof can disarm this Replace without rollback."""
    import subprocess
    from ouroboros.store_switch import SwitchIntentPending, UnappliedSwitch, UnreadableSwitch
    from supervisor.git_ops_reset import IndexLockRefusal, refusal_parts
    from supervisor.update_merge import settle_replace_refusal

    git_failure = None
    if isinstance(failure, UnappliedSwitch):
        before, cause, detail = True, "pre_checkout_refused", failure.message
    elif isinstance(failure, SwitchIntentPending):  # refused before its write; the earlier intent stays its door's
        before, cause, detail = True, "pre_checkout_refused", f"switch refused: {failure}"
    elif isinstance(failure, subprocess.CalledProcessError):
        cmd, detail = refusal_parts(failure)
        before = isinstance(failure, IndexLockRefusal) and failure.before_tree_effects
        cause = "index_lock_refused"
        git_failure = {"cmd": cmd, "stderr": detail, "returncode": failure.returncode, "before_tree_effects": before}
    else:
        return None
    try:
        result = settle_replace_refusal(tx, before_tree_effects=before, cause=cause, detail=detail, git_failure=git_failure)
        if result is None:
            return None
        if not result.get("abandoned"):
            raise RuntimeError(result.get("reason") or "could not disarm the replacement")
    except Exception as exc:
        if not before:
            raise
        # Even failed custody cleanup cannot justify a destructive rollback of untouched local files.
        return JSONResponse({**payload, "error": str(exc), "rolled_back": False, "restart_required": True}, status_code=500)
    returned = _respawn_workers_after_failed_update("managed_update:replace_recovery")
    reason = "replace_not_applied" if git_failure else "replace_checkout_refused"
    if isinstance(failure, UnreadableSwitch):
        refusal = _unreadable_target(reason, detail, payload.get("status"))
    else:
        if git_failure:
            detail = f"Git refused its first checkout step: {detail}"
        refusal = {"error": f"the update was not applied: {detail}", "reason": reason, "outcome": "not_applied"}
    return JSONResponse({**payload, **refusal, "abandoned": True, "rolled_back": False,
                         **_restart_extra_if_workers_lost(returned)}, status_code=409)


def _restart_response(request: Request, *, strategy: str, plan: dict, keep_branch: str = "", handoff=None) -> JSONResponse:
    details = {"strategy": strategy, "merge_plan": _public_merge_plan(plan),
               **({"keep_branch": keep_branch} if keep_branch else {})}
    restart_error = "restart callback is unavailable"
    try:
        restarting = _request_restart(request)
    except Exception as exc:
        log.warning("managed update restart request failed", exc_info=True)
        restarting = False
        restart_error = f"{type(exc).__name__}: {exc}"
    if restarting:
        from supervisor.worker_health import record_update_restart
        record_update_restart()
        update_progress.advance("restart_requested")
        return UTF8JSONResponse({"status": "ok", "restarting": True, **details})
    if handoff is not None:
        handoff.resume_inline()
    try:
        import os
        from ouroboros.delegate_recovery import PLANNED_RESTART_TRANSACTION_ENV

        os.environ.pop(PLANNED_RESTART_TRANSACTION_ENV, None)
    except Exception:
        log.warning("failed to disarm managed update restart transaction", exc_info=True)
    return UTF8JSONResponse({"status": "restart_required", "error": restart_error, **details})


def _partial_rescue_details(path: str | None) -> dict[str, str]:
    return {"rescue_path": path, "stash_note": f"Partial rescue snapshot: {path}"} if path else {}


def _stash_local_work_fenced(
    *, branch: str, base_sha: str, target_sha: str, plan: dict
) -> tuple[dict | None, JSONResponse | None]:
    """Archive raw files, then stash before planning the exact clean tree (Q1=C, Q9).

    The writer fence is already closed. The pre-stash marker binds this archive
    and this stash attempt so a crash can return the work without guessing."""
    from ouroboros.git_observation import git_directory_scan_warning
    from supervisor.git_ops import git_capture
    from supervisor.git_ops_rescue import checked_update_rescue, ignored_transition_refusal
    from supervisor.update_merge import (
        clear_update_tx,
        create_rescue_local_ref,
        stash_local_changes_for_update,
        write_update_tx,
    )
    from supervisor.update_recovery import stash_recovery_details

    attempt_id = uuid.uuid4().hex[:12]
    tx = {
        "phase": "stashing_local_work",
        "pre_update_sha": base_sha,
        "pre_update_branch": branch,
        "base_sha": base_sha,
        "target_sha": target_sha,
        "target_ref": str(plan.get("target_ref") or ""),
        "update_channel": str(plan.get("update_channel") or ""),
        "attempt_id": attempt_id,
        "stash_sha": "",
        "local_work_carrier": "none",
        "requested_at": utc_now_iso(),
    }
    update_progress.link(tx)  # bound before this transaction can be written
    rc_ds, dirty_now, dirty_error = git_capture(["git", "status", "--porcelain"])
    if rc_ds != 0:
        _respawn_workers_after_failed_update()
        reason = _IGNORED_UPDATE_RISK if git_directory_scan_warning(dirty_error) else "update_plan_unavailable"
        return None, json_error(f"Could not inspect local changes before the update: {dirty_error}", 409,
                                reason=reason, outcome="not_applied")
    if dirty_now.strip():
        if at_risk := ignored_transition_refusal(before_stash=True):
            _respawn_workers_after_failed_update()
            return None, json_error(at_risk, 409, reason=_IGNORED_UPDATE_RISK, outcome="not_applied")
        path, rescue_error = checked_update_rescue(branch, f"managed_update_pre_stash:{attempt_id}")
        if rescue_error:
            _respawn_workers_after_failed_update()
            return None, json_error(f"Could not preserve local changes before the update: {rescue_error}", 409,
                                    **_partial_rescue_details(path),
                                    reason="update_rescue_incomplete", outcome="not_applied")
        tx["stash_rescue_path"] = path
        write_update_tx(tx)
        stash_status, stash_sha, stash_error = stash_local_changes_for_update(attempt_id)
        if stash_status == "ok" and not stash_sha:
            rc_rs, still_dirty, _rse = git_capture(["git", "status", "--porcelain"])
            if rc_rs != 0 or still_dirty.strip():
                stash_status, stash_error = "push_failed", (
                    "the worktree still reports local changes after an empty stash"
                )
        pin = ""
        if stash_sha:
            # Git can save a stash before failing to remove files. Keep that exact object as well.
            tx.update(stash_sha=stash_sha, local_work_carrier="stash")
            write_update_tx(tx)
            pin = create_rescue_local_ref(stash_sha)
        if stash_status != "ok":
            unknown = stash_status == "lookup_unknown"
            note = f"Git saved update stash {stash_sha}; some files may have moved." if stash_sha else ""
            if pin:
                note += f" Recovery ref: {pin}."
            if unknown or (stash_sha and not pin) or not clear_update_tx():
                note += "\nThe update recovery marker remains. Reopen Ouroboros to retry recovery."
            _respawn_workers_after_failed_update()
            problem = "could not verify the update stash" if unknown else "could not preserve local changes before the update"
            return None, json_error(f"{problem}: {stash_error}", 409, rescue_path=path, outcome="not_applied",
                                    stash_note=stash_recovery_details(tx, note),
                                    **({"reason": "stash_lookup_unknown"} if unknown else {}))
        if stash_sha and not pin:
            return None, _refuse_unapplied_update(tx, "stash_pin_failed", "could not durably pin the local update stash")
    return tx, None


def _unwind_stashed_update(tx: dict, context: str) -> str:
    """Undo the stash prologue when the update aborts before any repo mutation:
    restore the exact stash and clear only a confirmed restoration/preservation
    outcome. An incomplete result retains its write-ahead marker for boot."""
    from supervisor.update_merge import clear_update_tx, restore_stash_with_marker
    from supervisor.update_recovery import stash_recovery_details

    result = restore_stash_with_marker(tx, context)
    cleared = clear_update_tx() if result.complete else False
    note = result.note if cleared is True else result.as_recorded(str(tx.get("stash_sha") or "")).note
    if result.complete and cleared is not True:
        reason = ("the update transaction marker remains while another transition is active" if cleared is None
                  else "the update transaction marker could not be cleared")
        note = "; ".join(filter(None, (note, reason)))
    return stash_recovery_details(tx, note)


def _refuse_unapplied_update(tx: dict, context: str, error: str, **extra: Any) -> JSONResponse:
    """409 before the update's first tree command: the stashed work goes back and the workers return."""
    note = "\n".join(filter(None, (_unwind_stashed_update(tx, context), extra.pop("stash_note", ""))))
    _respawn_workers_after_failed_update()
    if path := tx.get("stash_rescue_path"):
        extra.setdefault("rescue_path", path)
    return json_error(error, 409, **extra, **({"stash_note": note} if note else {}))


def _late_refusal(tx: dict, before: str, branch: str, base_sha: str, target: str, *,
                  assisted: bool = False, conflict_trees: tuple[str, ...] = (),
                  conflict_paths: tuple[bytes, ...] = ()) -> JSONResponse | None:
    """Check live files after any resolver wait, before rescue writes or the first tree step."""
    from supervisor.git_ops_rescue import checked_update_rescue, ignored_transition_refusal
    from supervisor.update_merge import destructive_apply_guard

    incoming = str(tx.get("target_sha") or "")
    merge_heads = (base_sha, incoming) if assisted and incoming and tx.get("local_snapshot") == base_sha else None
    at_risk = (ignored_transition_refusal(target, stash_sha=tx.get("stash_sha") or "",
                                          assisted=assisted, conflict_trees=conflict_trees, conflict_paths=conflict_paths,
                                          merge_heads=merge_heads)
               if target else "The proposed merge tree could not be verified.")
    if at_risk:
        return _refuse_unapplied_update(tx, _IGNORED_UPDATE_RISK, at_risk,
                                        reason=_IGNORED_UPDATE_RISK, outcome="not_applied")
    if not tx.get("stash_rescue_path"):
        reason = "ui_update_assisted_merge" if tx.get("local_snapshot") else "ui_update_apply_merge"
        path, rescue_error = checked_update_rescue(branch, reason)
        if rescue_error:
            return _refuse_unapplied_update(tx, "update_rescue_incomplete",
                                            f"Could not complete the rescue before the update: {rescue_error}",
                                            reason="update_rescue_incomplete", outcome="not_applied",
                                            **_partial_rescue_details(path))
    # If already archived before stash, late dirt must stay put; the final guard refuses it instead of re-archiving it.
    if changed := destructive_apply_guard(branch, base_sha):  # last: IMMEDIATELY before the destructive command
        return _refuse_unapplied_update(
            tx, "late_local_changes", f"the repository changed before {before} ({changed}); "
            "nothing was applied — retry the update", reason="late_local_changes")
    return None


def _assisted_update_pays() -> bool | None:
    """Whether the reached global limit refuses an assisted update: True when an actor it starts pays, None when its
    ledger cannot be read (no spent budget). Each asks the one question (``usage_admission``) on this request's thread:
    the resolver (a root task opening on Main), then each API seat of its commit-review wave, which has no packet yet:
    its route's size-free zero tariff and its model's cash decide (the wave's numeric estimate only discloses); session
    rows ride subscriptions. An unknown price pays; a roster that cannot be read is no money answer: it raises."""
    from ouroboros.tools.review_admission import managed_update_wave_inputs
    from ouroboros.usage_accounting import UsageAccountingError
    from ouroboros.usage_admission import global_limit_refusals, needs_paid_admission
    from supervisor import state

    try:
        if needs_paid_admission({"metadata": {}}, root=state.DRIVE_ROOT):
            return True
        wave = managed_update_wave_inputs()
        seats = {slot: (model, local, tier, False) for slot, model, local, tier in zip(
            wave["slot_ids"], wave["models"], wave["use_local"], wave["processing_preferences"])}
        return bool(seats) and any(global_limit_refusals(seats, root=state.DRIVE_ROOT, read="fetch").values())
    except UsageAccountingError:
        return None


def _start_assisted_merge_fenced(plan: dict, tx: dict) -> JSONResponse:
    """Stage the post-stash merge and enqueue its one reviewed resolver; local_snapshot is the clean base."""
    from supervisor.git_ops import BRANCH_DEV
    from supervisor.queue_snapshot import saved_queue_ready
    from supervisor.state import budget_remaining, load_state
    from supervisor.update_merge import (
        assisted_writer_gate_reason,
        detect_duplicate_local_commits,
        enqueue_assisted_resolution_task,
        ensure_assisted_resolver_ready,
        existing_failed_update_ref,
        materialize_assisted_merge_live,
        write_update_tx,
    )
    from supervisor.update_recovery import assisted_dispatch_refusal
    from supervisor.workers import handoff_repo_writer_admission, kill_workers_for_update

    branch = BRANCH_DEV
    base_sha = str(plan.get("base_sha") or "")
    target_sha = str(plan.get("target_sha") or "")
    local_snapshot = str(plan.get("local_snapshot") or "")
    if (waits := not saved_queue_ready()) or not local_snapshot or not target_sha:  # its resolver needs the loop
        return _refuse_unapplied_update(tx, "assisted_admission_failed", assisted_dispatch_refusal() if waits
                                        else "could not build local snapshot / target")
    try:  # Main's money read; one that fails, as an actor's unreadable ledger (None), is no spent budget
        remaining = budget_remaining(load_state() or {}, strict=True)
    except Exception:
        remaining = None
    pays = None if remaining is None else remaining <= 0 and _assisted_update_pays()  # a roster error raises
    if pays is not False:  # True: an actor pays at the reached limit; None: the budget authority is unavailable
        return _refuse_unapplied_update(
            tx, "assisted_admission_failed",
            "Assisted update needs model budget to review local changes; nothing was changed." if pays
            else "Assisted update cannot start because model budget authority is unavailable.")
    # For disclosure; the wave enforces its cap. A failed estimate is logged, never zero; a broken import propagates.
    from ouroboros.tools.review_admission import managed_update_wave_estimate

    estimate_event = managed_update_wave_estimate(float(remaining))
    try:
        from supervisor.git_ops import DRIVE_ROOT as _dr
        from ouroboros.utils import append_jsonl as _aj, utc_now_iso as _n

        # One durable disclosure of the wave estimate beside the known room;
        # unknowable parts are counted, never filled in (P1).
        _aj(_dr / "logs" / "supervisor.jsonl", {"ts": _n(), **estimate_event})
    except Exception:
        log.debug("wave estimate event write failed", exc_info=True)

    st = load_state() or {}
    try:
        owner_chat_id = int(st.get("owner_chat_id") or 0)
    except (TypeError, ValueError):
        owner_chat_id = 0
    task_id = "update_assisted_merge_" + uuid.uuid4().hex[:8]
    prior_attempt_ref = existing_failed_update_ref(target_sha, not_at=base_sha)
    tx.update({
        "phase": "materializing_assisted",
        "local_snapshot": local_snapshot,
        "conflict_paths": (
            list(plan.get("code_conflict_paths") or [])
            + list(plan.get("doc_conflict_paths") or [])
        ),
        "task_id": task_id,
        # No resolver submitted yet: the first admission of this fresh id is provable.
        "resolver_submitted_id": "",
        "owner_chat_id": owner_chat_id,
        "resolution_attempts": 0,
        **({"failed_update_ref": prior_attempt_ref} if prior_attempt_ref else {}),
    })
    handoff_repo_writer_admission(assisted_writer_gate_reason(tx), replacing="managed_update:smart")
    if not ensure_assisted_resolver_ready(base_sha):
        blockers = kill_workers_for_update(
            result_reason="Assisted update resolver did not become ready.",
            terminal_status="interrupted", goes_on=True,
        )
        if blockers:
            # Even with hung writers the tree itself was never touched: bring the
            # stashed work back and drop the prologue tx, or the owner is left
            # with invisible work and a commit-blocking marker until a restart.
            note = _unwind_stashed_update(tx, "assisted_resolver_fence_blocked")
            return _fence_failure([f"resolver:{item}" for item in blockers], stash_note=note)
        # Nothing touched the tree yet: bring the stashed work back and drop the
        # prologue tx so the owner simply retries.
        return _refuse_unapplied_update(tx, "assisted_resolver_not_ready",
                                        "Assisted update could not boot its resolver before staging conflicts.")
    # The server's own owner-control path must be resident BEFORE conflict
    # markers reach the live tree: a first function-local import after that
    # point raises SyntaxError on a conflicted module (#283). Best effort.
    from supervisor.worker_chat_lane import preload_owner_control_path

    preload_owner_control_path()
    # Compared once, by the server; the transaction keeps it for the resolver and for a boot that continues one.
    tx["duplicate_local_commits"] = detect_duplicate_local_commits(base_sha, target_sha)
    if refusal := _late_refusal(tx, "the merge could be staged", branch, base_sha, plan.get("_ignored_merge_tree", ""),
                                assisted=True, conflict_trees=plan.get("_ignored_conflict_trees", ()),
                                conflict_paths=plan.get("_ignored_displaced_paths", ())):
        return refusal
    write_update_tx(tx)
    update_progress.advance("applying")
    ok, msg, m0_tree = materialize_assisted_merge_live(branch, local_snapshot, target_sha, base_sha)
    if not ok:
        return _rollback_fenced_update(
            "assisted_materialize_failed", f"could not stage the merge: {msg}"
        )
    tx["phase"] = "assisted_resolution"
    tx["m0_tree"] = m0_tree
    # Truthful work list: mechanical projection (VERSION) may have resolved a
    # path the plan still counted — the resolver's objective and the review
    # anchors read the ACTUAL live conflict inventory.
    try:
        from supervisor.update_merge import live_unmerged_paths

        actual_conflicts = live_unmerged_paths()
        # None = Git error: keep the plan's list, never claim "no conflicts".
        if actual_conflicts is not None:
            tx["conflict_paths"] = actual_conflicts
    except Exception:
        log.debug("live conflict inventory refresh failed; keeping the plan's list", exc_info=True)
    write_update_tx(tx)
    # This is a new, owner-applied merge, proved under the lock above; an earlier unbound boot refusal held only old work.
    from supervisor.update_merge import _clear_assisted_hold

    _clear_assisted_hold({})
    if not enqueue_assisted_resolution_task(tx):
        return _rollback_fenced_update(
            "assisted_worker_start_failed",
            "the merge was staged but its resolver could not be started or admitted",
        )
    return UTF8JSONResponse({"status": "assisted_started", "task_id": task_id, "merge_plan": _public_merge_plan(plan)})


def _apply_clean_merge_fenced(request: Request, plan: dict, tx: dict) -> JSONResponse:
    """Land one exact clean plan transactionally, then request restart.

    ``tx`` is the shared stash-first prologue transaction (owner decision Q1=C:
    dirty local work rides the stash, never committed history; Q9 unified both
    lanes behind one prologue). The tree is already clean and ``plan`` was
    computed from it."""
    from supervisor.git_ops import BRANCH_DEV
    from supervisor.update_merge import (
        apply_managed_merge_update,
        update_restart_smoke,
        write_update_tx,
    )

    branch = BRANCH_DEV
    merge_commit = str(plan.get("merge_commit") or "")
    if not _plan_is_clean(plan):
        return _refuse_unapplied_update(
            tx, "clean_apply_admission_failed", "Git could not verify a clean merge. Check the update again.",
            outcome="not_applied", reason="update_plan_unavailable")
    if refusal := _late_refusal(tx, "the update could be applied", branch, str(tx.get("pre_update_sha") or ""), merge_commit):
        return refusal
    tx.update({
        "merge_commit": merge_commit,
        "phase": "pending_boot_smoke",
        "pre_restart_smoke": "pending",
        "rollback_attempted": False,
    })
    write_update_tx(tx)
    update_progress.advance("applying")
    ok, msg = apply_managed_merge_update(branch, merge_commit)
    if not ok:
        return _rollback_fenced_update(
            "merge_apply_failed", f"merge apply failed: {msg}"
        )
    update_progress.advance("checking")
    smoke = update_restart_smoke()
    if not smoke.get("ok"):
        return _rollback_fenced_update(
            "pre_restart_smoke_failed",
            "pre-restart smoke failed",
            smoke=smoke,
        )
    tx["pre_restart_smoke"] = "passed"
    write_update_tx(tx)
    from supervisor.update_quiz_turn import bind_apply_quiz_reader

    bind_apply_quiz_reader(merge_commit)
    return _restart_response(request, strategy="auto_merge", plan=plan)


@update_progress.observe_result
def _apply_smart_update_fenced(
    request: Request,
    *,
    expected_base_sha: str,
    expected_target_sha: str,
    strategy: str = "auto_merge",
) -> JSONResponse:
    from supervisor.update_merge import active_update_tx, plan_managed_update_merge

    if (refusal := _index_lock_precondition()) is not None:
        return refusal
    plan = plan_managed_update_merge(fetch=True, build=False)
    if invalid := _update_plan_refusal(plan, expected_base_sha, expected_target_sha, strategy=strategy):
        return UTF8JSONResponse(invalid, status_code=409)
    lock_fh, lock_error = _acquire_repo_mutation_lock()
    if lock_error is not None:
        return lock_error
    try:
        from supervisor.queue_snapshot import saved_queue_ready
        if plan.get("kind") == "conflicting" and not saved_queue_ready():
            from supervisor.update_recovery import assisted_dispatch_refusal

            return JSONResponse({"error": assisted_dispatch_refusal()}, status_code=409)  # refused before any stop
        update_progress.begin(base_sha=expected_base_sha, target_sha=expected_target_sha)
        if (fence := _refused_stop("smart")) is not None:
            return fence
        from ouroboros.gateway.history_reader import reader
        from supervisor.git_ops import BRANCH_DEV, DRIVE_ROOT

        if blocked := reader.retire_for_checkout(DRIVE_ROOT):  # the pool stopped; no checkout ran
            return _fence_failure([blocked], returned=_respawn_workers_after_failed_update())
        # Stash before the authoritative build, then verify both pins and the clean checkout.
        update_progress.advance("preparing")
        tx, stash_failure = _stash_local_work_fenced(
            branch=BRANCH_DEV,
            base_sha=expected_base_sha,
            target_sha=expected_target_sha,
            plan=plan,
        )
        if stash_failure is not None:
            return stash_failure
        plan2 = plan_managed_update_merge(fetch=False, build=True)
        if invalid := _update_plan_refusal(plan2, expected_base_sha, expected_target_sha, strategy=strategy, previous=plan):
            return _refuse_unapplied_update(tx, "plan_changed_after_stash", **invalid)
        # Writers are fenced, but a late human edit could still be lost at checkout.
        if (
            int(plan2.get("local_dirty_count") or 0) != 0
            or str(plan2.get("local_snapshot") or "") != expected_base_sha
        ):
            return _refuse_unapplied_update(
                tx, "late_local_changes", "local changes appeared after the update stash; nothing was applied — "
                "retry the update", reason="late_local_changes")
        if plan2["kind"] == "conflicting":
            return _start_assisted_merge_fenced(plan2, tx)
        return _apply_clean_merge_fenced(request, plan2, tx)
    except Exception as exc:
        log.error("managed smart update failed after writer fence", exc_info=True)
        pending = active_update_tx()
        restore = pending.get("stash_restore")
        if restore or pending.get("phase") == "stashing_local_work":
            # Stash push/restore may already have moved files. Keep its recovery marker; rolling back
            # before any update checkout or over a partly restored worktree would touch live edits.
            from supervisor.update_recovery import recorded_stash_note, stash_recovery_details, stash_recovery_note

            stash_sha = str(pending.get("stash_sha") or "")
            note = recorded_stash_note(stash_sha, (restore or {}).get("note") or "")
            if not note and stash_sha:
                note = stash_recovery_note(stash_sha)
            return JSONResponse(
                {"error": f"managed update failed: {type(exc).__name__}: {exc}",
                 "reason": "stash_recovery_incomplete", "restart_required": True,
                 "stash_note": stash_recovery_details(pending, note or "Local work recovery is pending. Inspect current files.")},
                status_code=500,
            )
        if pending:
            return _rollback_fenced_update(
                "smart_update_exception",
                f"managed update failed: {type(exc).__name__}: {exc}",
            )
        _respawn_workers_after_failed_update()
        return json_exception(exc, 500)  # recorded once above, with its stack
    finally:
        _release_repo_mutation_lock(lock_fh)


@update_progress.observe_result
def _apply_replace_recovery_fenced(
    request: Request,
    *,
    expected_base_sha: str,
    expected_target_sha: str,
) -> JSONResponse:
    from ouroboros.store_switch import HistoryHandoff, switch_or_reset
    from supervisor.git_ops import (
        BRANCH_DEV,
        DRIVE_ROOT,
        REPO_DIR,
        _write_update_intent,
        checkout_and_reset,
        prepare_managed_update,
    )
    from supervisor.update_merge import (
        active_update_tx,
        plan_managed_update_merge,
        update_restart_smoke,
        write_update_tx,
    )

    if (refusal := _index_lock_precondition()) is not None:
        return refusal
    plan = plan_managed_update_merge(fetch=True, build=False)
    if invalid := _update_plan_refusal(plan, expected_base_sha, expected_target_sha, strategy="replace"):
        return UTF8JSONResponse(invalid, status_code=409)
    lock_fh, lock_error = _acquire_repo_mutation_lock()
    if lock_error is not None:
        return lock_error
    handoff = HistoryHandoff()
    deferred = False
    try:
        readers, refusal = _switch_precondition(DRIVE_ROOT, REPO_DIR, expected_target_sha, restore=False)
        if refusal is not None:
            return UTF8JSONResponse(refusal, status_code=409)
        update_progress.begin(base_sha=expected_base_sha, target_sha=expected_target_sha)
        if (fence := _refused_stop("replace_recovery")) is not None:
            return fence
        update_progress.advance("preparing")
        plan2 = plan_managed_update_merge(fetch=False, build=False)
        if invalid := _update_plan_refusal(plan2, expected_base_sha, expected_target_sha, strategy="replace", previous=plan):
            returned = _respawn_workers_after_failed_update()
            return UTF8JSONResponse({**invalid, **_restart_extra_if_workers_lost(returned)}, status_code=409)
        ok, payload = prepare_managed_update(
            "replace",
            expected_base_sha=expected_base_sha,
            expected_target_sha=expected_target_sha,
            arm_intent=False,
        )
        if not ok:
            returned = _respawn_workers_after_failed_update()
            if payload.get("reason") == "update_rescue_incomplete":
                payload = {**payload, **_partial_rescue_details(payload.get("rescue_path"))}
            return JSONResponse({**payload, **_restart_extra_if_workers_lost(returned)}, status_code=409)
        tx = {
            "pre_update_sha": expected_base_sha,
            "pre_update_branch": BRANCH_DEV,
            "target_sha": expected_target_sha,
            "target_ref": str(plan2.get("target_ref") or ""),
            "update_channel": str(plan2.get("update_channel") or ""),
            "merge_commit": expected_target_sha,
            "phase": "applying_replace",
            "pre_restart_smoke": "pending",
            "pre_update_dirty_count": int(plan2.get("local_dirty_count") or 0),
            "attempt_id": uuid.uuid4().hex[:12],
            "strategy": "replace",
        }
        update_progress.link(tx, keep_branch=str(payload.get("keep_branch") or ""))
        write_update_tx(tx)
        _write_update_intent(dict(payload["update_intent"]))
        try:
            update_progress.advance("applying")
            # A deferred checkout gets its smoke at boot. Only refusal of this attempt disarms it.
            checkout = switch_or_reset(
                DRIVE_ROOT, REPO_DIR, target_sha=expected_target_sha, target_ref=str(tx["target_ref"]),
                reason="ui_update_apply", door="update_replace", readers=readers,
                reset=lambda: checkout_and_reset(BRANCH_DEV, reason="ui_update_apply", unsynced_policy="rescue_and_reset", verified_replace_sha=readers.sha),
                handoff=handoff, attempt_id=tx["attempt_id"])
        except Exception as exc:
            from supervisor.git_ops_reset import refusal_text

            return _replace_refusal_response(tx, exc, payload) or _rollback_fenced_update(
                "replace_checkout_exception", f"recovery checkout failed: {refusal_text(exc)}", handoff=handoff, **payload
            )
        checkout_ok, checkout_msg, deferred = checkout
        if not checkout_ok:
            return _replace_refusal_response(tx, checkout, payload) or _rollback_fenced_update(
                "replace_checkout_failed", f"recovery checkout failed: {checkout_msg}", handoff=handoff, **payload
            )
        tx["phase"] = "pending_boot_smoke"
        write_update_tx(tx)
        if not deferred:
            update_progress.advance("checking")
            smoke = update_restart_smoke()
            if not smoke.get("ok"):
                return _rollback_fenced_update(
                    "replace_pre_restart_smoke_failed", "pre-restart smoke failed", handoff=handoff, smoke=smoke
                )
            tx["pre_restart_smoke"] = "passed"
            write_update_tx(tx)
        from supervisor.update_quiz_turn import bind_apply_quiz_reader

        bind_apply_quiz_reader(expected_target_sha)
        return _restart_response(request, strategy="replace", plan=plan2,
                                 keep_branch=str(payload.get("keep_branch") or ""), handoff=handoff)
    except Exception as exc:
        log.error("managed replace recovery failed after writer fence", exc_info=True)
        if deferred:  # The recorded switch still needs both Git markers, even in applying_replace.
            return json_error("Replace is pending. Quit and reopen the app or restart the server process to recover.",
                              rolled_back=False, restart_required=True)
        if active_update_tx():
            return _rollback_fenced_update(
                "replace_update_exception", f"managed recovery failed: {type(exc).__name__}: {exc}", handoff=handoff,
            )
        returned = _respawn_workers_after_failed_update()
        return json_exception(exc, 500, **_restart_extra_if_workers_lost(returned))  # recorded once above, with its stack
    finally:
        _release_repo_mutation_lock(lock_fh)


async def api_update_apply(request: Request) -> JSONResponse:
    """Apply an exact managed plan; replacement is an explicit recovery only."""
    if managed := _body_refusal():
        return JSONResponse(managed, status_code=403)
    body = await request_json_or(request, {})
    if not isinstance(body, dict):
        return json_error("JSON body must be an object.", 400)
    # Executable gateway ABI (ABI-3, Q7=A): UpdateApplyRequest declares
    # `strategy` REQUIRED with a closed vocabulary — the derived schema now
    # enforces the contract as written (no silent auto_merge default).
    from ouroboros.gateway.contracts import UpdateApplyRequest
    from ouroboros.gateway.schema import validate_ingress

    schema_errors = validate_ingress(body, UpdateApplyRequest)
    if schema_errors:
        return json_error(
            f"invalid request body: {schema_errors[0]}", 400,
            schema_errors=schema_errors[:8],
        )
    strategy = body["strategy"]
    expected_base_sha = str(body.get("expected_base_sha") or "").strip()
    expected_target_sha = str(body.get("expected_target_sha") or "").strip()
    if strategy == "manual":
        from supervisor.update_merge import plan_managed_update_merge

        plan = await asyncio.to_thread(plan_managed_update_merge, fetch=True)
        return UTF8JSONResponse({"status": "manual", "merge_plan": _public_merge_plan(plan)})
    from supervisor.update_merge import active_update_tx

    if active_update_tx():
        return JSONResponse({"error": "a managed update is already in progress"}, status_code=409)
    if not expected_base_sha or not expected_target_sha:
        return json_error("fresh preflight base and target SHA are required", 400)
    if strategy == "replace":
        if body.get("confirm_recovery") is not True:
            return json_error("replace is a recovery action and requires confirm_recovery=true", 400)
        return await asyncio.to_thread(_apply_replace_recovery_fenced, request, expected_base_sha=expected_base_sha,
                                       expected_target_sha=expected_target_sha)
    # Both plans must respect the owner's choice. Only assisted permits a resolver.
    return await asyncio.to_thread(
        _apply_smart_update_fenced,
        request,
        strategy=strategy,
        expected_base_sha=expected_base_sha,
        expected_target_sha=expected_target_sha,
    )


async def api_evolution_data(request: Request) -> JSONResponse:
    """The saved version history at once (``evolution_history``), never waiting for a measurement;
    ``force`` re-measures in the background. The refresh status says whether a newer copy is coming."""
    from ouroboros.evolution_history import history

    force_refresh = str(request.query_params.get("force") or "").strip().lower() in {"1", "true", "yes"}
    drive_root = request_drive_root(request)
    payload = await asyncio.to_thread(
        history.projection, str(request_repo_dir(request)), str(drive_root), force=force_refresh)
    # Older clients' newest absorb checkpoints: one stat while the journal is unchanged (evolution_history).
    payload["checkpoints"] = await asyncio.to_thread(history.checkpoints, str(drive_root))
    payload["generated_at"] = utc_now_iso()
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


__all__ = [
    "api_command",
    "api_evolution_data",
    "api_git_log",
    "api_git_promote",
    "api_git_rollback",
    "api_reset",
    "api_update_apply",
    "api_update_check",
    "api_update_preflight",
    "api_update_status",
]
