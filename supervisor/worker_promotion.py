"""Turning a chat turn — or a project scope — into a queued task.

Resolves where the work came from, binds it to a Project when one is named,
refuses a duplicate of something already live, admits an external workspace only
after proving the tree is a real checkout, and fails the promoted task LOUDLY
rather than leaving a half-admitted row in the queue.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Optional
from supervisor.state import append_jsonl
from ouroboros.utils import utc_now_iso
from supervisor.queue import _queue_lock, capture_admitted_closure


log = logging.getLogger(__name__)


def _pool():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time (the owner-approved D18/D33 mechanical exception).
    """
    from supervisor import workers

    return workers


def _origin_from_mapping(mapping: Any, *, absent: str) -> dict:
    """Typed binding origin from an event/metadata mapping (ref passed BY VALUE
    from chat ingress; ``absent`` is the closed-enum reason when none rode along)."""
    source = mapping if isinstance(mapping, dict) else {}
    metadata = source.get("metadata") or {}
    ref = source.get("origin_message_ref") or source.get("source_ref") or metadata.get("origin_message_ref")
    if isinstance(ref, dict) and ref:
        snapshot = source.get("origin_message_snapshot") or metadata.get("origin_message_snapshot") or {}
        text = (snapshot.get("placeholder_text") or source.get("origin_message_text")
                or source.get("source_text") or metadata.get("origin_message_text"))
        origin = {"ref": dict(ref), **({"snapshot": snapshot} if snapshot else {})}
        if isinstance(text, str) and text:
            origin["text"] = text
        return origin
    return {"absent": absent}


def _origin_from_task_record(task_id: str) -> Optional[dict]:
    """Ingress-captured origin from the persisted task record.

    A QUEUED task's ctx.task_metadata does not carry the origin (only the task
    dict/record does), so the mid-run ensure_project_scope bind falls back to
    the durable record — mirroring the UI convert path's _owner_task_origin."""
    try:
        # Child-merging reader: a forked/workspace root persists its RUNNING
        # record on its CHILD drive; the effective-status SSOT merges it (same
        # reason gateway/projects.py::_owner_task_origin uses it).
        from ouroboros.task_status import load_effective_task_result

        record = load_effective_task_result(_pool().DRIVE_ROOT, task_id) or {}
        origin = _origin_from_mapping(record, absent="mid_task_no_origin")
        if origin.get("text"):
            return origin
    except Exception:
        log.debug("origin task-record lookup failed for %s", task_id, exc_info=True)
    return None


def _report_binding_failure(
    task_id: str, project_id: str, exc: Exception, *, path: str, reason: str = "",
    drive_root: Any = None,
) -> None:
    """A failed durable bind is LOUD (BIBLE P1: silent linkage loss is memory
    loss): warning log + typed events.jsonl row; the task itself keeps running.

    ``reason`` names a REFUSAL that never reached the bind (today
    ``project_scope_conflict``: the task is already bound elsewhere, so no second
    project is created; ``project_binding_unreadable``: the store could not be
    read at all); the row is otherwise the same shape a raising bind writes.
    ``drive_root`` names the store the failure belongs to for a caller that does
    not own the pool root — the reaper passes the queue's drive.
    """
    # A refusal carries no live traceback, so only a real bind failure logs one.
    log.warning("%s for %s/%s (%s)", reason or "bind_task_to_project failed",
                task_id, project_id, path, exc_info=not reason)
    try:
        root = _pool().DRIVE_ROOT if drive_root is None else drive_root
        append_jsonl(root / "logs" / "events.jsonl", {
            "ts": utc_now_iso(),
            "type": "project_binding_failed",
            "task_id": str(task_id or ""),
            "project_id": str(project_id or ""),
            "bind_path": path,
            "error": f"{type(exc).__name__}: {exc}",
            **({"reason": reason} if reason else {}),
        })
    except Exception:
        log.debug("project_binding_failed event write failed", exc_info=True)


def _canonical_promoted_repair_constraint(value: Any) -> tuple[Optional[dict], str]:
    """Pin and validate the authority envelope for a promoted skill repair."""
    from ouroboros.contracts.skill_payload_policy import resolve_constrained_payload_path
    from ouroboros.contracts.task_constraint import TaskConstraint, normalize_task_constraint

    constraint = normalize_task_constraint(value)
    if constraint is None or not (
        constraint.mode == "skill_repair"
        or (constraint.mode == "normal" and (constraint.skill_name or constraint.payload_root))
    ):
        return None, ""
    canonical = TaskConstraint(
        mode="normal",
        skill_name=constraint.skill_name,
        payload_root=constraint.payload_root,
        # Selection is not enable authority. The task resolves its real owner
        # source when it chooses to enable the repaired installation.
        allow_enable=False,
        allow_review=True,
    )
    try:
        payload_dir = resolve_constrained_payload_path(_pool().DRIVE_ROOT, canonical, ".")
    except (TypeError, ValueError):
        return None, "invalid_skill_repair_constraint"
    if not payload_dir.is_dir():
        return None, "skill_repair_payload_missing"
    from ouroboros.deployment_extensions import change_refusal, payload_write_refusal

    if change_refusal(canonical.skill_name, "repair") or payload_write_refusal(payload_dir, data_root=_pool().DRIVE_ROOT):
        return None, "managed_by_deployment"  # a required package is its administrator's: no repair task starts
    # X3 (owner 11=B): the repair is admitted against ONE exact payload state.
    # An unreadable payload cannot anchor a hash chain — fail closed here, not
    # after the task has already spent rounds.
    try:
        from ouroboros.skill_loader import compute_content_hash

        base_content_hash = compute_content_hash(payload_dir)
    except Exception:
        return None, "skill_repair_payload_unreadable"
    return {
        "mode": canonical.mode,
        "skill_name": canonical.skill_name,
        "payload_root": canonical.payload_root,
        "allow_enable": canonical.allow_enable,
        "allow_review": True,
        "_base_content_hash": base_content_hash,
    }, ""


def _promote_duplicate_reason(task_id: str, ctx: Any, *, admission_token: str) -> str:
    """Fail closed if a promoted id is already live, durable, or uncheckable.

    A row that is only THIS admission's emitted stub (#1160) is its own
    pre-receipt, not a second owner of the id, so it is read around here.
    """
    pending = getattr(ctx, "PENDING", _pool().PENDING)
    running = getattr(ctx, "RUNNING", _pool().RUNNING)
    with _queue_lock:
        if task_id in (running or {}) or any(isinstance(row, dict) and row.get("id") == task_id for row in pending or ()):
            return "duplicate_task_id"
    try:
        from ouroboros.routing_wait import is_own_admission_stub
        from ouroboros.task_results import load_task_result

        stored = load_task_result(
            getattr(ctx, "DRIVE_ROOT", _pool().DRIVE_ROOT), task_id, strict=True,
        )
        return "duplicate_task_id" if stored and not is_own_admission_stub(stored, admission_token) else ""
    except Exception:
        log.warning("promote: duplicate-id lookup failed for %s", task_id, exc_info=True)
        return "task_id_lookup_failed"


def _presence_promotion(evt: dict) -> bool:
    """A promote carrying Presence authority: a speaker's, or a delegated descendant's binding."""
    from ouroboros.dialogue_provenance import presence_root_carrier

    return bool(presence_root_carrier(evt, task_contract=evt.get("task_contract")))


def _bound_promoted_room(task_id: str) -> dict:
    """An addressed, no-wait read for a start whose binding may already have committed. A gap names no room."""
    from ouroboros.projects_registry import project_binding_for_task

    try:
        if bound := (project_binding_for_task(_pool().DRIVE_ROOT, task_id) or {}).get("project_id"):
            return {"project_id": bound}
    except Exception:
        log.debug("Promotion binding readback unavailable for %s", task_id, exc_info=True)
    return {}


def _admit_project_scope(
    evt: dict, task: dict, tid: str, pid: str, attachment_manifest: list,
) -> Optional[dict]:
    """Admit the promoted task into project ``pid``: lifecycle fence, scope on the
    task record, project row, durable bind and project-thread routing; the project
    to announce is stored on the task record; its notice is owed only once the saved
    queue holds the row. Returns the caller's rejection dict, or
    ``None`` when the task is admitted (and when there is no project to admit it into).
    Shared origin is provenance only; this new work never adopts another root."""
    if not pid:
        return None
    from ouroboros.promotion_source import folder_is_explicit

    frozen = folder_is_explicit(evt)  # through the create/bind window too, before workspace validation below

    def refuse(reason: str, **facts: Any) -> dict:
        return _pool()._reject_promoted_after_attachment_stage(
            {"status": "needs_manual_target", "reason": reason, **facts, "task_id": tid}, attachment_manifest)

    # Deletion closes admission before cancellation/quiescence begins. Check
    # the durable lifecycle before creating projects or child drives;
    # enqueue_task repeats this check atomically under the queue lock.
    try:
        from ouroboros.projects_registry import ProjectAdmissionError, project_admission_view, validate_project_admission

        basis = (validate_project_admission(evt["_project_admission"]) if "_project_admission" in evt
                 else project_admission_view(_pool().DRIVE_ROOT, pid, allow_unregistered=True, frozen=frozen))
        existing_project = basis["project"]
        existing_lifecycle = str((existing_project or {}).get("lifecycle") or "active")
        if existing_project is not None and existing_lifecycle != "active":
            return refuse("project_routing_fence", project_lifecycle=existing_lifecycle,
                          detail=f"project lifecycle: {existing_lifecycle}")
    except Exception as exc:
        log.warning("promote: project admission lookup failed for %s", pid, exc_info=True)
        return refuse("project_routing_fence_lookup_failed", detail=f"{type(exc).__name__}: {exc}")
    task["project_id"] = pid
    # When the model is CREATING a named project (project_name set), pass the
    # human display name so the project isn't named after its bare id (v6.33.0).
    project_display_name = str(evt.get("project_name") or "").strip()
    # Even a room chosen while preparing a source may have been renamed before this binding.
    chosen_from = project_display_name if evt.get("project_by_name") else ""
    try:
        from ouroboros.projects_registry import (
            bind_task_to_project, create_project, project_admission_basis)

        project = create_project(
            _pool().DRIVE_ROOT, pid, name=project_display_name, origin="promote_chat_to_task",
            admission_basis=basis, initial_choice=(evt.get("metadata") or {}).get("room_choice"),
            chosen_from=chosen_from,
        )  # what it registered never binds an uncited start; a choice there binds it at enqueue (``start_refusal``)
        task["_project_admission"] = (basis if "_project_admission" in evt else project_admission_basis(pid, project, frozen=frozen))
        # Bind the task to its project (durable task->project map). Without this
        # the task is project-scoped only in its own metadata; the frontend (via
        # all_task_bindings in /api/state) and the mailbox follow-up router
        # (project_chat_for_task) can't recognise it as a project task, so it
        # surfaces in the main chat with a stray "turn into project" button (P2).
        try:
            # Absence semantics by PROVENANCE (structural, never keyword):
            # a chat-born event carries client_message_id, so a missing ref
            # there is a producer BUG (grep-able producer_missing_ref); an
            # event from a context with no owner message (headless/scheduled/
            # consciousness promote) is a DESIGNED absence.
            absent_reason = (
                "producer_missing_ref"
                if str(evt.get("client_message_id") or "").strip()
                and not evt.get("origin_suppressed")
                else "mid_task_no_origin"
            )
            bind_task_to_project(
                _pool().DRIVE_ROOT,
                tid,
                pid,
                (project or {}).get("chat_id"),
                origin=_origin_from_mapping(evt, absent=absent_reason),
                admission_basis=task["_project_admission"],
                chosen_from=chosen_from,
            )
        except ProjectAdmissionError:
            raise  # the locked check refused, before writing a binding
        except Exception as exc:
            _report_binding_failure(tid, pid, exc, path="promote_chat_to_task")
            return refuse("project_binding_failed",
                          detail=f"{type(exc).__name__}: {exc}",  # #6795: the first cause rides the refusal, not the log alone
                          **_bound_promoted_room(tid))  # the bind may have failed after committing
        # The promoted task runs in the PROJECT thread: route its live card +
        # owner mailbox to the project's chat_id (not the main chat it was
        # promoted from) so follow-ups steer to it via
        # _route_project_chat_to_running_task and its progress is visible in
        # the project panel.
        try:
            proj_chat = int((project or {}).get("chat_id") or 0)
        except (TypeError, ValueError):
            proj_chat = 0
        if proj_chat:
            task["chat_id"] = proj_chat
            # The agent just created/bound this project server-side (no client
            # round-trip, unlike the UI "Turn into project" flow). Tell the
            # frontend so it refreshes projectChatIds NOW — otherwise this new
            # project's live frames render in the main chat until the periodic
            # /api/state poll catches up (≤20s) and isMyThread misclassifies them.
            try:
                from supervisor.message_bus import get_bridge

                get_bridge().broadcast({"type": "projects_changed", "project_id": pid, "chat_id": proj_chat})
            except Exception:
                log.debug("promote: projects_changed broadcast failed for %s", pid, exc_info=True)
        if evt.get("_source_created") and not (project or {}).get("created"):
            # The source-resolution half of THIS promote registered the
            # project off-loop (_prepare_promote_source_off_loop) — same
            # agent-initiated creation, so the announce gate honors it.
            project = {**(project or {}), "created": True}
        # The "Project · Started" row is owed only once the task is REALLY in the
        # queue: announced when the saved queue proves it, at once or by the late
        # receipt, so a workspace refusal after project creation announces nothing.
        task["_announce_project"] = project
    except ProjectAdmissionError as exc:  # the room changed, or no longer has the name it was chosen by
        return refuse(exc.reason, detail=str(exc))
    except Exception as exc:
        log.warning("promote: project registration failed for %s", pid, exc_info=True)
        return refuse("project_registration_failed", detail=f"{type(exc).__name__}: {exc}")
    return None


def _promotion_origin_error(evt: dict) -> str:
    """A present by-value source must pass the binder's identity and integrity checks before preparing a Project."""
    from ouroboros.projects_registry import _validated_origin, get_reserved_project, project_chat_id
    if evt.get("source_ref") is not None:
        try:
            ref = evt["source_ref"]
            room = ref.get("chat_id") if isinstance(ref, dict) else 0
            if evt.get("source_text") is None and (pid := evt.get("project_id")):
                project = get_reserved_project(_pool().DRIVE_ROOT, pid) or {}
                room = project.get("chat_id", project_chat_id(pid))
            _validated_origin({"ref": ref, "text": evt.get("source_text")}, room)
        except ValueError as exc:
            return str(exc)
    return ""


def _start_files(evt: dict, tid: str, inherited: Any) -> tuple[list[dict], Optional[dict], bool]:
    """A start's staged files, the refusal they bring, and whether all of them are inherited: staged once, here or
    before its preparation (``stage_ahead``)."""
    if ahead := evt.get("_staged_files"):
        return ahead["manifest"], ahead["refusal"] and dict(ahead["refusal"]), ahead["historical"]
    facts: dict = {}
    manifest, refusal = _pool()._stage_promoted_initial_attachments(evt, facts, tid, inherited_manifest=inherited)
    return manifest, refusal, bool(facts.get("_historical_attachments"))


def stage_ahead(evt: dict) -> dict:
    """The event of a start whose source or chosen note is prepared off the loop, its files staged before the first of
    those effects: a start its files refuse clones nothing, registers no room and writes no claim. The staged list
    crosses the event queue as it is, with the ownership its cleanup needs; a start without files keeps its event."""
    inherited = _pool()._apply_presence_promotion_authority(evt, {}, objective="", expected_output="")
    manifest, refusal, historical = _start_files(evt, str(evt.get("task_id") or ""), inherited)
    if not manifest and refusal is None:
        return evt
    return {**evt, "_staged_files": {"manifest": manifest, "refusal": refusal, "historical": historical}}


def promote_chat_to_task(evt: dict, ctx: Any) -> dict:
    """Enqueue a first-class pooled owner task from a conversation-lane promote.
    The task carries the originating ``chat_id`` (its live card and replies
    land in that thread) and the optional ``project_id`` scope; it takes the lane
    of the folder it works in like any other top-level work (``project_lease``).
    """
    from ouroboros.consciousness_authority import apply_consciousness_authority, consciousness_origin_metadata
    from ouroboros.contracts.task_contract import attach_task_contract
    from ouroboros.project_naming import admission_names

    from ouroboros.task_results import new_task_id

    tid = str(evt.get("task_id") or new_task_id())
    admission_token = str(evt.get("routing_token") or "").strip()
    objective = str(evt.get("objective") or "")
    if not objective.strip():
        return {"status": "needs_manual_target", "reason": "empty_objective", "task_id": tid}
    from ouroboros.peer_letters import separate_work_refusal

    if refusal := separate_work_refusal(evt, "a promoted root"):  # the record seam: no root, project or workspace yet
        return {"status": "rejected", "reason": "letter_work_starts_no_separate_root", "detail": refusal, "task_id": tid}
    if detail := _promotion_origin_error(evt):
        return {"status": "needs_manual_target", "reason": "project_binding_failed", "detail": detail, "task_id": tid}
    # Refuse before preparation. enqueue_task repeats this check atomically at insertion.
    duplicate_reason = _promote_duplicate_reason(tid, ctx, admission_token=admission_token)
    if duplicate_reason:
        return {"status": "needs_manual_target", "reason": duplicate_reason, "task_id": tid}

    evt = dict(evt)
    source_note = str(evt.get("_source_note") or "")
    repair_constraint, constraint_error = _canonical_promoted_repair_constraint(evt.get("task_constraint"))
    if constraint_error:
        return {"status": "needs_manual_target", "reason": constraint_error, "task_id": tid}
    try:
        chat_id = int(evt.get("chat_id") or 0)
    except (TypeError, ValueError):
        chat_id = 0
    if not chat_id:
        st = ctx.load_state()
        try:
            chat_id = int(st.get("owner_chat_id") or 0)
        except (TypeError, ValueError):
            chat_id = 0
    expected_output = str(evt.get("expected_output") or "").strip()
    text = objective if not expected_output else f"{objective}\n\nExpected output: {expected_output}"
    title, suggested_name = admission_names(evt, objective)
    task = {
        "id": tid,
        "root_task_id": tid,
        "delegation_role": "root",
        "type": "task",
        "chat_id": chat_id,
        "text": text,
        "description": objective,
        "objective": objective,
        "expected_output": expected_output,
        "title": title,
        "suggested_name": suggested_name,
        "source": "promote_chat_to_task",
        "context_requires_self_body_docs": evt.get("context_requires_self_body_docs", False),
        **({"context_requires_development": evt["context_requires_development"]}
           if isinstance(evt.get("context_requires_development"), bool) else {}),
        **({"review_answer": True} if evt.get("review_answer") is True else {}),  # task_contract.review_answer
        **({"reasoning_effort": evt["reasoning_effort"]} if evt.get("reasoning_effort") else {}),  # explicit start only
        "objective_author": dict(evt.get("objective_author") or {}),
        "owner_corpus": list(evt.get("owner_corpus") or []),
        "_require_unique_task_id": True,
        "_require_worker_pool": True,
        "_admission_token": admission_token,
        "promotion_admission_token": admission_token,
    }
    model_metadata = evt.get("metadata") or {}
    from ouroboros.route_rules import INTENT_KEY  # a ruled starter's intent, for this work alone (``start_intent``)

    task["metadata"] = {key: model_metadata[key] for key in ("lead", INTENT_KEY) if key in model_metadata}
    origin = consciousness_origin_metadata({"origin_message_ref": evt.get("source_ref"), **evt})
    if origin:
        # A root consciousness started keeps its origin/category/level by value (В9':
        # ordinary Main flow, no presence-style project/workspace/source stripping).
        if origin.get("initiator") == "consciousness":
            task["actor_id"] = "consciousness"
        task["metadata"].update(origin)
        apply_consciousness_authority(task)
    inherited_attachment_manifest = _pool()._apply_presence_promotion_authority(
        evt, task, objective=objective, expected_output=expected_output,
    )
    attachment_manifest, attachment_rejection, historical_files = _start_files(evt, tid, inherited_attachment_manifest)
    if attachment_rejection is not None:
        return _pool()._reject_promoted_after_attachment_stage(attachment_rejection, attachment_manifest)
    if repair_constraint is not None:
        # X3: bind the admission hash to the REAL task id, durably, before the
        # task exists anywhere else — every payload write CAS-checks this chain.
        # FAIL CLOSED, like the unreadable-payload branch above: a repair admitted
        # without its binding CAS-checks nothing (every later check no-ops), which
        # is precisely the drift-blind repair this mechanism replaces.
        _base_content_hash = str(repair_constraint.pop("_base_content_hash", "") or "")
        try:
            from ouroboros.skill_repair_admission import record_repair_admission

            record_repair_admission(
                _pool().DRIVE_ROOT, str(repair_constraint.get("skill_name") or ""),
                task_id=tid, base_content_hash=_base_content_hash,
                # The owner door's stamp permits recording this Repair's direct file edits,
                # not issuing grants or accepting opaque observations.
                owner_request=bool((isinstance(evt.get("source_ref"), dict) and evt.get("source_ref"))
                                   or evt.get("origin_suppressed") is True))
        except Exception:
            log.warning("Failed to record skill repair admission for %s", tid, exc_info=True)
            return _pool()._reject_promoted_after_attachment_stage({
                "status": "needs_manual_target",
                "reason": "skill_repair_admission_unwritable",
                "task_id": tid,
            }, attachment_manifest)
        # Bind the selected resource before attach_task_contract. This remains
        # an ordinary managed task; the selection is not a reduced tool profile.
        task["task_constraint"] = repair_constraint
    # Ingress-captured origin identity rides the task record (post-hoc UI convert
    # reads it from the persisted result — never re-derived from content).
    if isinstance(evt.get("source_ref"), dict) and evt.get("source_ref"):
        task["origin_message_ref"] = dict(evt["source_ref"])
        snapshot = evt.get("origin_message_snapshot") or {}
        if snapshot:
            task["metadata"]["origin_message_snapshot"] = snapshot
        if isinstance(evt.get("source_text"), str) and evt.get("source_text"):
            task["origin_message_text"] = "" if snapshot.get("placeholder_text") else evt["source_text"]
    elif evt.get("origin_suppressed") is True:
        # The door's other stamp (an owner message it never logged) rides the root
        # in METADATA, where run_origin reads it, the way a ref rides by value.
        task.setdefault("metadata", {})["origin_suppressed"] = True
    elif evt.get("origin_message_absent") is True and task["objective_author"].get("kind") == "task":
        # The producer's third fact: no owner message opened this drafted start (never a stamp).
        task.setdefault("metadata", {})["origin_message_absent"] = True
    if task.get("objective_author"):
        # The start's sources ride METADATA, which the scheduled receipt, the queue snapshot,
        # the running record and a control seed already persist.
        task.setdefault("metadata", {}).update(objective_author=dict(task["objective_author"]),
                                               owner_corpus=[dict(row) for row in task["owner_corpus"]])
    if isinstance(evt.get("predecessor_authority_source"), dict):
        task["predecessor_authority_source"] = dict(evt["predecessor_authority_source"])
    # Owner Surface Fact: the start's source message's sending-surface fact (the
    # promoting turn's, or the row its owner_source selected; none when that row
    # recorded none, as a card answer does) lands in METADATA (the renderer reads
    # task["metadata"]["client_surface"]), never a top-level key — and metadata may not exist yet.
    if isinstance(evt.get("client_surface"), dict) and evt.get("client_surface"):
        task.setdefault("metadata", {})["client_surface"] = dict(evt["client_surface"])
    if isinstance(evt.get("ui_control"), dict) and evt.get("ui_control"):
        task.setdefault("metadata", {})["ui_control"] = dict(evt["ui_control"])  # the press that started it
    pid = str(evt.get("project_id") or "").strip()
    rejection = _admit_project_scope(evt, task, tid, pid, attachment_manifest)
    if rejection is not None:
        return rejection
    # Bound now: every later answer names that room. A folder's scope, on the task row alone, is no room of the work.
    room = {"project_id": pid} if pid else {}
    owner_order = origin.get("work_kind") == "owner" and not _presence_promotion(evt)
    if pid and owner_order:
        from ouroboros.chat_references import TURN_ADDRESS, reply_transport_from_metadata

        if evt.get(TURN_ADDRESS) and (surface := reply_transport_from_metadata(_pool().DRIVE_ROOT, evt)):
            task["metadata"][TURN_ADDRESS] = surface
    # Workspace admission (v6.58.0 SSOT + the Q10=A auto-provision) lives in one
    # helper so this entry point stays readable and under the method gate.
    workspace_outcome = _admit_promoted_workspace(evt, ctx, task, pid=pid, tid=tid)
    if workspace_outcome is not None:
        return _pool()._reject_promoted_after_attachment_stage(
            {**workspace_outcome, **room}, attachment_manifest,
        )
    # The receipt's one note (routing detail, durable promotion_admission) also names an unrecorded folder.
    source_note = "; ".join(note for note in (source_note, task.pop("_room_folder_note", "")) if note)
    if not _pool()._relocate_promoted_attachments(task, tid, attachment_manifest):
        unstaged = [
            dict(row) if row.get("status") != "staged" else {
                "ordinal": row.get("ordinal", index),
                "status": "rejected",
                "reason": "staging_unavailable",
                "label": str(row.get("label") or f"attachment {index + 1}"),
            }
            for index, row in enumerate(attachment_manifest)
        ]
        if not historical_files:
            return _pool()._reject_promoted_after_attachment_stage({
                "status": "needs_manual_target",
                "reason": "attachment_admission_rejected",
                "detail": "Attachment staging could not be finalized (reason=staging_unavailable).",
                "attachment_manifest": unstaged,
                "task_id": tid, **room,
            }, attachment_manifest)
        from ouroboros.artifacts import remove_staged_attachments

        remove_staged_attachments(attachment_manifest)  # inherited files never refuse a start: named, not staged
        attachment_manifest = unstaged
    if attachment_manifest:
        from ouroboros.gateway.tasks import _render_attachment_lines

        from ouroboros.artifacts import attachment_manifest_projection
        authority = attachment_manifest_projection(task.get("drive_root") or _pool().DRIVE_ROOT, tid, attachment_manifest)
        task.update(authority)
        task["text"] = f"{task['text']}\n\n[ATTACHMENTS]\n{_render_attachment_lines(authority)}\n[END_ATTACHMENTS]"
        task["attachments"] = authority["attachment_manifest"]
        task["attachment_images"] = [row for row in attachment_manifest if row.get("is_image") and not row.get("path_only")]
        if isinstance(task.get("task_contract"), dict):
            task["task_contract"].update(authority)
    # Popped BEFORE the row is built/queued: the full project record never rides it.
    announce_project = task.pop("_announce_project", None)
    if owner_order and (announce_project or {}).get("created") is True:  # my human had it opened (``held_notes.room_opening``)
        task["_room_made"] = {key: announce_project.get(key) for key in ("chat_id", "routing_incarnation")}
    if evt.get("_opening_claim"):  # its preparation confirmed it for this very room (``held_notes.chosen_note_unheld``)
        task["_opening_claim"] = dict(evt["_opening_claim"])
    # The direct handbook answer is this start's own, on its contract, after any Presence authority: a copied one,
    # true or false, stays with the work that started this. The row's top-level copy preloads nothing.
    if isinstance(task.get("task_contract"), dict):
        task["task_contract"].pop("context_requires_development", None)
    if isinstance(evt.get("context_requires_development"), bool):
        task.setdefault("task_contract", {})["context_requires_development"] = evt["context_requires_development"]
    attach_task_contract(task)
    task["_promotion_receipt"] = {key: evt[key] for key in ("client_message_id", "chat_id", "routed_from_main")
                                  if key in evt}
    task["_promotion_receipt"]["bound_room"] = pid  # a folder's scope on the task is not a room binding
    if (announce_project or {}).get("created") is True:  # a late receipt still owes the notice
        task["_promotion_receipt"]["opened_project"] = announce_project.get("id")
    if source_note:
        task["_promotion_receipt"]["source_note"] = source_note
    with capture_admitted_closure(task) as closures:
        admitted = ctx.enqueue_task(task)
    observed = next((stamp for room_id, stamp in closures if room_id == pid), None)
    if isinstance(admitted, dict) and admitted.get("_admission_blocked"):
        return _pool()._reject_promoted_after_attachment_stage({
            "status": "needs_manual_target",
            "reason": str(admitted.get("_admission_blocked") or "admission_fence"),
            "detail": str(admitted.get("_admission_detail") or ""),
            "worker_pool_disabled_reason": str(admitted.get("_worker_pool_disabled_reason") or ""),
            "project_lifecycle": str(admitted.get("_project_lifecycle") or ""),
            "never_admitted": bool(admitted.get("_admission_never_admitted")),
            "task_id": tid, **room,
            # A restart withdrew this row, but a copy the queue had saved may still start: nobody can tell.
            **({"admission_started": True} if admitted["_admission_blocked"] == "restart_admission_unconfirmed" else {}),
        }, attachment_manifest)
    # A positive promote confirmation is allowed only after the durable queue
    # projection exists: the BARRIER, never the mark (a mark answers None while the tick
    # publishes). The event handler writes the scheduled task result after the routing
    # receipt; keeping that last step outside this function makes the result itself the
    # cross-process admission receipt.
    from supervisor.queue_publication import barrier_of

    persist_snapshot = barrier_of(ctx)
    try:
        persisted = callable(persist_snapshot) and persist_snapshot(reason="promote_chat_to_task") is True
    except Exception:
        log.warning("promote: queue snapshot persist failed for %s", tid, exc_info=True)
        persisted = False
    # Stop may have taken this row before capture, or its newer capture may have won the write.
    # Once this exact put landed, even a Stop that has since published its removal leaves the proof.
    with _queue_lock:
        if isinstance(admitted, dict) and "_promotion_witness" in admitted:
            persisted = admitted["_promotion_witness"].after_barrier(ctx.DRIVE_ROOT, admitted, observed)
            if persisted:
                del admitted["_promotion_witness"]
    if not persisted:
        return {"status": "needs_manual_target", "task_id": tid, **room, "admission_started": True,
                "reason": "queue_snapshot_persist_failed" if callable(persist_snapshot) else "queue_snapshot_persist_unavailable"}
    if observed:
        from supervisor.events_project_routing import reopen_start
        reopen_start(ctx.DRIVE_ROOT, tid, pid, observed)
    if announce_project is not None:
        _pool()._announce_created_project(announce_project, tid, task=task)
    # The Dashboard can cancel a pending promotion. Its card gains `cancelable` from the first RUNNING relay;
    # the put emits no progress frame of its own (tests/test_heartbeat_presentation.py).
    from ouroboros.route_choice import OWNER_LEAD_SOURCES, lead_snapshot

    chosen = lead_snapshot(model_metadata.get("lead"))
    # A room's model its owner never chose there (``copied``) is no owner model act: it stays out of their recents.
    if chosen and chosen["source"] in OWNER_LEAD_SOURCES and not chosen.get("copied"):
        from ouroboros.gateway.ui_preferences import record_model_recent

        try:
            record_model_recent(_pool().DRIVE_ROOT, chosen["model"], chosen["use_local"])
        except Exception:
            log.warning("Promoted model saved; recent suggestion could not be recorded for %s", tid, exc_info=True)
    # A project root may execute from a forked child drive. Its budget-root
    # result therefore receives this admitted contract before worker startup.
    outcome = _pool()._promoted_scheduled_outcome(task, admitted, tid)
    outcome["_admitted_row"] = admitted if isinstance(admitted, dict) else task  # the queue may let it go first
    outcome["_admitted_suggested_name"] = task["suggested_name"]
    # The receipt keeps the admitted metadata, so a root interrupted before its first
    # running write still names its author, owner corpus and origin facts.
    admitted_metadata = (admitted if isinstance(admitted, dict) else task).get("metadata")
    if isinstance(admitted_metadata, dict) and admitted_metadata:
        outcome["_admitted_metadata"] = copy.deepcopy(admitted_metadata)
    if attachment_manifest:
        outcome.update(authority)
    # /api/projects/from-task may have placed a Main start before enqueue. A lease scope alone is no room.
    outcome.update(room or _bound_promoted_room(tid))
    if source_note:
        outcome["source_note"] = source_note
    return outcome


def receipt_open(record: dict, token: str) -> bool:
    """A published start can fill only a missing receipt of its own, whatever its sender was told before that proof. Never
    overwrite another act or repeat an ACK."""
    admission = record.get("promotion_admission") or {}
    intent = record.get("promotion_intent") or {}
    return bool(token and not record.keys() & {"_refused", "api_admission", "continuation_admission", "host_admission"}
                and record.get("admission_outcome") != "never_admitted"
                and record.get("_admission_owner_token", token) == intent.get("routing_token", token) == token
                and (not admission or admission.get("routing_token") == token and admission.get("status") == "emitted"))


def receipt_row(row: dict) -> dict:
    """What this start's record needs of its queue row, for when the queue has let that row go."""
    keys = ("id", "_admission_owner_token", "_promotion_receipt", "placement_applied_at", "objective", "expected_output",
            "reasoning_effort", "suggested_name", "metadata", "task_contract", "origin_message_ref", "origin_message_text",
            "_project_admission", "attachment_manifest", "source")
    return {**_pool()._promoted_scheduled_outcome(row, row, row["id"])["_admitted_record"],
            **{key: row[key] for key in keys if key in row}}


def _admitted_start(root: Any, tid: str, token: str, record: dict, row: dict) -> tuple[dict, dict]:
    """Restore the opening and its receipt address from this start's saved row. Host buttons may have no intent
    or origin. The chat a button was in can differ from the room the work landed in."""
    from ouroboros.projects_registry import project_binding_for_task

    metadata, source, address = row.get("metadata") or {}, row.get("origin_message_ref") or {}, row.get("_promotion_receipt") or {}
    room = address.get("bound_room")
    if not room or row.get("placement_applied_at"):  # a Main start too may have been placed before the queue took it
        room = (project_binding_for_task(root, tid, strict=True) or {}).get("project_id")
    event = {**(record.get("promotion_intent") or {
        **metadata, **{key: row.get(key) for key in ("objective", "expected_output", "reasoning_effort", "task_contract")},
        "source_ref": source, "source_text": row.get("origin_message_text"), "host_initiated": True,
        "chat_id": source.get("chat_id", row.get("chat_id")), "client_message_id": source.get("client_message_id"),
        **address}), "task_id": tid, "routing_token": token}
    return event, {**_pool()._promoted_scheduled_outcome(row, row, tid),
                   "_admitted_suggested_name": row.get("suggested_name"), "_admitted_metadata": metadata,
                   "attachment_manifest": row.get("attachment_manifest"), "source_note": address.get("source_note"),
                   "project_id": room}


def _confirm_start(ctx: Any, tid: str, token: str, record: dict, row: dict) -> None:
    """Write the receipt that this start's own queue row proves. What a busy store refuses raises, to be tried again whole."""
    from ouroboros.chat_annotations import ROUTING_RECEIPT_FIELDS
    from ouroboros.project_dialogue import chat_annotation_receipt
    from supervisor.events_project_routing import _save_start, _start_landed, reopen_start

    root = ctx.DRIVE_ROOT
    event, facts = _admitted_start(root, tid, token, record, row)
    message = str(event.get("client_message_id") or "")
    line = chat_annotation_receipt(root, message, token) if message else {}
    action = "route_to_project" if event.get("routed_from_main") else "promote_chat_to_task"
    landed = (line.get("target") == tid and line.get("status") == "scheduled" and line.get("action") == action
              and line.get("routing_token") == token)
    state = "not_applicable" if not message else "persisted" if landed else "failed"
    event["chat_id"] = line.get("source_chat_id", event.get("chat_id"))
    note = facts.get("source_note") or (line.get("detail") if landed else "")  # an unlanded line's warning is obsolete
    stored = _save_start(ctx, event, {**facts, "source_note": note}, state)
    address = row.get("_promotion_receipt") or {}
    if stored and (observed := address.get("observed_close")) and facts.get("project_id") == address.get("bound_room"):
        reopen_start(root, tid, facts["project_id"], observed)
    if stored and (opened := address.get("opened_project")):
        _pool()._announce_created_project({"id": opened, "created": True}, tid, task=row)  # delivery id keeps one
    if state != "failed":  # a later act on that message keeps its own line there
        _start_landed(ctx, event, stored, {key: line[key] for key in ROUTING_RECEIPT_FIELDS if key in line}, late=True)


def _is_start_row(row: Any) -> bool:
    """Whether a start's receipt can be written from this queue row: a start's own, with its token."""
    return bool(row.get("id") and row.get("_admission_owner_token")
                and row.get("source") in {"promote_chat_to_task", "presence_promote"})


def keep_dropped_starts(q: Any, prior: dict) -> None:
    """The boot publication drops rows that finished or were fenced: keep their starts, for receipt repair only."""
    with q._queue_lock:
        retained = {task.get("id") for task in q.PENDING if isinstance(task, dict)}
    q.PRIOR_DIRECT_ROOTS["promotion_rows"] = [row for tid, row in prior.items()
                                              if tid not in retained and _is_start_row(row)]


def restore_start_receipts(root: Any, saved: Any = None, *, owed: Any = None) -> set[str]:
    """Write the records of accepted starts that a busy store has not taken. A boot takes up every start of its ``saved``
    queue, of the rows that queue has let go and of the receipts kept beside the store, and returns their ids: nothing else
    judges them. A later attempt takes only the ``owed`` ones ({token: id}) until none is left, from the ``saved`` rows that
    no file took. An attempt is one addressed read, and one write of what it leaves owed or settles, if there is any."""
    from types import SimpleNamespace
    from supervisor.steering import defer_receipts
    from ouroboros.promotion_intent import keep_receipts, owed_receipts
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import load_task_results
    from supervisor import message_bus, queue

    kept = {token: entry for token, entry in owed_receipts(root).items() if "refused" not in entry}
    prior = queue.PRIOR_DIRECT_ROOTS.get("promotion_rows") if queue.owns_live_queue(root) else None
    if saved is None and (owed is None or owed.keys() - kept.keys()):  # a late write with its evidence walks no queue
        with _queue_lock:
            saved = [*queue.PENDING, *(meta.get("task") or {} for meta in queue.RUNNING.values())]
    rows = {**kept, **{row["_admission_owner_token"]: row for row in (*(prior or ()), *(saved or ()))
                       if _is_start_row(row)}}
    starts = dict(owed) if owed is not None else {token: row["id"] for token, row in rows.items()}
    if not starts:
        return set()
    records = load_task_results(root, list(starts.values()))
    failed, settled = set(starts) if "_unavailable" in records else set(), set()
    ctx = SimpleNamespace(DRIVE_ROOT=root, append_jsonl=append_jsonl, bridge=message_bus.try_get_bridge())
    for token, tid in () if failed else starts.items():
        record, row = records.get(tid) or {}, rows.get(token)
        if "_refused" in record:  # damaged: nothing can be written there, and a receipt kept for it stays
            log.warning("The record of queued start %s is unreadable: %s", tid, record["_refused"])
            continue
        try:
            if receipt_open(record, token):
                if row is None or row.get("id") != tid:
                    log.warning("Start %s was queued, but neither the queue nor a kept receipt has it now", tid)
                else:
                    with acquisition_budget(0):
                        _confirm_start(ctx, tid, token, record, row)
            settled.add(token)
        except Exception:
            log.warning("The record of queued start %s is still owed", tid, exc_info=True)
            failed.add(token)
    entries = {token: receipt_row(rows[token]) for token in failed & rows.keys()}
    unkept = (entries or settled & kept.keys()) and not keep_receipts(root, entries, settled=settled)
    if owed is None:
        if prior and not unkept:  # otherwise memory alone still has the rows the queue let go
            queue.PRIOR_DIRECT_ROOTS.pop("promotion_rows", None)
        if failed:  # and this debt has what that file did not take: the queue may let go of those rows too
            defer_receipts(root, {token: starts[token] for token in failed}, unkept=entries if unkept else None)
        return set(starts.values())
    for token in owed.keys() - failed:
        del owed[token]
    if failed:
        raise RuntimeError("Start receipts still owed")  # keep the remaining ones without another wake
    return set()


def _admit_promoted_workspace(evt: dict, ctx: Any, task: dict, *, pid: str, tid: str) -> Optional[dict]:
    """Bind the promoted task's active workspace, or return a failure outcome.

    Update ``task`` in place for a validated folder or a legitimate absence. A refusal returns ``needs_manual_target``.
    """
    # A broken room folder must fail here. Falling back to no folder could grant self-modification on the system repo.
    from ouroboros.workspace_admission import (
        WORKSPACE_NONE,
        bounded_workspace_preflight,
        compose_workspace_block,
        resolve_room_workspace,
        workspace_repair_hint,
    )

    if _presence_promotion(evt) and "capability_ceiling" in (task.get("task_contract") or {}):
        # Keep the admitted folder from the inherited contract, never a public
        # event's replacement. Presence retains its canonical shared memory.
        workspace = task["task_contract"].get("workspace") or {}
        resolved_ws, ws_error = resolve_room_workspace(
            drive_root=_pool().DRIVE_ROOT, system_repo_dir=_pool().REPO_DIR,
            project_id="", explicit_workspace=str(workspace.get("root") or ""),
        )
        if ws_error:
            return {
                "status": "needs_manual_target", "reason": "workspace_unusable", "task_id": tid,
                "detail": workspace_repair_hint(ws_error=ws_error, presence=True),
            }
        if resolved_ws:
            task.update(workspace_root=resolved_ws, workspace_mode="external", memory_mode="shared")
        return None

    # Only an undecided room gets a permanent folder by default. The owner's recorded No folder and the
    # start's own opt-out both give this work scratch, and an existing folder always follows ordinary validation.
    if (
        pid
        and not str(evt.get("workspace_root") or "").strip()
        and str(evt.get("workspace") or "").strip().lower() != WORKSPACE_NONE
    ):
        provisioned_now = ""
        basis = task.get("_project_admission") or {}
        if not str((basis.get("project") or {}).get("working_dir") or "").strip():
            chosen = None
            from ouroboros.launch_roots import WorkRootUnavailable

            failure = (f"project {pid!r} has no working folder and auto-provisioning one failed; "
                       "see the supervisor log (ensure_project_workspace)")
            try:
                from ouroboros.projects_registry import ensure_project_workspace, project_admission_basis

                chosen = ensure_project_workspace(_pool().DRIVE_ROOT, pid, _pool().REPO_DIR,
                                                  return_project=True, admission_basis=basis)
                provisioned_now = str((chosen or {}).get("working_dir") or "")
                if chosen:
                    task["_project_admission"] = project_admission_basis(pid, chosen)
            except WorkRootUnavailable as exc:
                failure = str(exc)
            except Exception:
                log.warning("promote: workspace auto-provisioning raised for %s", pid, exc_info=True)
            if not provisioned_now and not (chosen or {}).get("no_folder"):  # a recorded No folder is no failure
                # Bind-or-fail (v6.58.0): falling through to a workspace-less
                # self_modification-profile task over the system repo is exactly
                # the silent degradation the admission SSOT exists to kill.
                return {
                    "status": "needs_manual_target",
                    "reason": "workspace_provisioning_failed",
                    "task_id": tid,
                    "detail": workspace_repair_hint(ws_error=failure),
                }
            if provisioned_now:
                task.setdefault("metadata", {})["workspace_autoprovisioned"] = True

    resolved_ws, ws_error = resolve_room_workspace(
        drive_root=_pool().DRIVE_ROOT,
        system_repo_dir=_pool().REPO_DIR,
        project_id=pid,
        explicit_workspace=str(evt.get("workspace_root") or "").strip(),
        workspace_sentinel=str(evt.get("workspace") or ""),
        project_admission=task.get("_project_admission"),
    )
    # The resource CHOICE (#1315), stamped where it is known so a follow-up carries it by
    # value: the room's default folder, an explicit folder, an explicit "no folder", or
    # ordinary self-work over the system repository.
    opted_out = str(evt.get("workspace") or "").strip().lower() == WORKSPACE_NONE
    explicit_root = not opted_out and bool(str(evt.get("workspace_root") or "").strip())  # the resolver's precedence
    if task.get("_project_admission") and (explicit_root or opted_out):
        task["_project_admission"]["frozen"] = True
    stamped = evt.get("resource_intent") if isinstance(evt.get("resource_intent"), dict) else {}
    task.setdefault("metadata", {})["resource_intent"] = (
        {"kind": "system_repo"} if stamped.get("kind") == "system_repo" or not (pid or explicit_root)
        else {"kind": "explicit_resource", "root": resolved_ws} if explicit_root
        else {"kind": "explicit_none", "project_id": pid} if opted_out
        else {"kind": "room_default", "project_id": pid})
    if ws_error:
        return {
            "status": "needs_manual_target", "reason": "workspace_unusable", "task_id": tid,
            "detail": workspace_repair_hint(
                ws_error=ws_error, explicit_workspace=str(evt.get("workspace_root") or "").strip(),
                project_id=pid, drive_root=_pool().DRIVE_ROOT, system_repo_dir=_pool().REPO_DIR,
            ),
        }
    if resolved_ws:
        task["workspace_root"] = resolved_ws
        task["workspace_mode"] = "external"
        task["memory_mode"] = "forked"
        if pid and str(evt.get("workspace_root") or "").strip():
            # An explicit folder for a room that has none yet becomes the room's
            # folder: the same validated canonical path this task runs in, written
            # only while `working_dir` is still empty (compare-and-set under the
            # registry lock), so a set value is never overwritten and the room's
            # later direct turns are not blind to where the work went.
            from ouroboros.project_sources import TemporaryCopyRefused

            try:
                from ouroboros.projects_registry import update_project, project_admission_basis

                # Only our confirmed CAS may advance the original identity used
                # by hold recovery. Frozen resource choice cannot bless a foreign
                # rebind (including away-and-back) at this preparation write.
                chosen = update_project(_pool().DRIVE_ROOT, pid, working_dir=resolved_ws,
                    only_if_empty=("working_dir",), admission_basis={**task["_project_admission"], "frozen": False})
                if chosen:
                    task["_project_admission"] = project_admission_basis(pid, chosen, frozen=True)
                    if chosen.get("no_folder"):  # a task's own folder never ends the room's recorded choice
                        task["_room_folder_note"] = ("the Project keeps No folder by its recorded choice: "
                                                     "this folder serves this task only")
            except TemporaryCopyRefused as exc:
                # Only the lasting binding is refused (a copy, or a status unknown): the receipt says so.
                task["_room_folder_note"] = f"the task's workspace stays; the Project's folder stays unset: {exc}"
            except Exception:
                log.warning("promote: could not record working_dir for project %s", pid, exc_info=True)
        # A bare workspace promote takes its folder's Project (registry-first → derived hash)
        # for its memory and drive; the folder itself is its lane (``project_lease``).
        if not str(task.get("project_id") or "").strip():
            try:
                from ouroboros.projects_registry import project_scope_admission

                task["_project_admission"] = project_scope_admission(
                    _pool().DRIVE_ROOT, workspace_root=resolved_ws)
                derived_pid = task["_project_admission"]["project_id"]
                if derived_pid:
                    task["project_id"] = derived_pid
            except Exception as exc:
                return {"status": "needs_manual_target", "task_id": tid,
                        "reason": getattr(exc, "reason", "project_routing_fence_lookup_failed"),
                        "detail": str(exc), "never_admitted": True}
        # Memory-fork parity with /api/tasks: the room task runs on an ISOLATED child
        # drive (forked seed), with the canonical root kept for budget/status.
        try:
            from ouroboros.headless import prepare_task_drive

            child_drive = prepare_task_drive(
                _pool().DRIVE_ROOT, tid, "forked", project_id=str(task.get("project_id") or "")
            )
            if child_drive is not None:
                task["drive_root"] = str(child_drive)
                task["budget_drive_root"] = str(_pool().DRIVE_ROOT)
        except Exception:
            log.warning("promote: child drive fork failed for %s", tid, exc_info=True)
        # Preflight parity, HARD-CAPPED: this runs on the supervisor event-drain
        # thread, so the git/toolchain snapshot gets a bounded window and degrades
        # to a disclosed skip note instead of stalling event delivery.
        preflight_summary = bounded_workspace_preflight(resolved_ws)
        metadata = task.setdefault("metadata", {})
        metadata["workspace_root"] = resolved_ws
        metadata["workspace_preflight"] = preflight_summary
        task["text"] = (
            f"{task['text']}\n\n[HEADLESS_WORKSPACE]\n"
            + compose_workspace_block(
                workspace_root=resolved_ws,
                workspace_mode="external",
                memory_mode="forked",
                workspace_preflight=preflight_summary,
            )
            + "[END_HEADLESS_WORKSPACE]"
        )
    if _presence_promotion(evt):
        # Ordinary admission owns this root's folder, including no folder.
        # Do not let the promoter's retained workspace override it on attachment.
        task["task_contract"] = {key: value for key, value in task["task_contract"].items()
                                 if key not in {"workspace", "workspace_root", "workspace_mode"}}
    return None


def ensure_project_scope(evt: dict, ctx: Any) -> dict:
    """Frozen event adapter for the shared move operation."""
    from ouroboros.project_placement import move_task_to_project, placement_basis

    tid, pid = (str(evt.get(key) or "").strip() for key in ("task_id", "project_id"))
    if not tid or not pid:
        return {"status": "rejected", "reason": "missing_task_or_project"}
    origin = _origin_from_mapping(evt, absent="mid_task_no_origin")
    if "absent" in origin:
        row = (getattr(ctx, "RUNNING", {}) or {}).get(tid) or {}
        origin = _origin_from_mapping(row.get("task"), absent="mid_task_no_origin")
    if "absent" in origin:
        origin = _origin_from_task_record(tid) or origin
    name = str(evt.get("project_name") or "")
    try:
        return move_task_to_project(
            _pool().DRIVE_ROOT, tid, pid, name=name, origin=origin,
            basis=evt.get("_project_admission") or placement_basis(_pool().DRIVE_ROOT, tid, pid),
            running=getattr(ctx, "RUNNING", {}), pending=getattr(ctx, "PENDING", []),
            chosen_from=name if evt.get("project_by_name") else "",
        )
    except Exception as exc:
        _report_binding_failure(tid, pid, exc, path="ensure_project_scope")
        from ouroboros.projects_registry import ProjectAdmissionError  # a store's own reason is no refusal code

        return {"status": "rejected", "reason": exc.reason if isinstance(exc, ProjectAdmissionError) else "project_binding_failed",
                "project_id": pid, "detail": f"{type(exc).__name__}: {exc}"}
