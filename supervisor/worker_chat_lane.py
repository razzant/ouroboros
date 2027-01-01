"""Conversation admission, carrier preparation and return after restart.

``handle_chat_direct`` and ``handle_wake_direct`` admit room turns, wakes and auto-resume
under Q and the repo-writer gate lock. They write RUNNING (origin ``direct``, lane
``conversation``), publish the start receipt and return. The carrier runs the body.
Before ``handle_task``, ``worker_process.run_worker_task`` calls ``prepare_conversation_task``
to bind late answers, presses, images, attachments, Project and consciousness authority,
the task contract, frozen tool profile and wake title.

``inline_carrier`` runs that same body over in-memory queues on a server thread for a live
call (process-local transport, ``inline_call``, owner 3A) or when spawn fails or the writer
gate blocks it during assisted update (``inline_degraded``, owner 2A). Only these registered
actors use ``stop_direct_chat_turn`` and ``workers.arm_direct_chat_turn``. Pool custody stops
every RUNNING row. An inline slot disappears with its thread, so only its frames can
release the row after an exception.

While the repo-writer gate is closed for a DESTRUCTIVE update window (apply/replace
prologue, materialization, rollback) written words wait in the durable queue and a live
call is refused, so a managed update never races a turn that could touch the checkout. While the ONE
authorized assisted resolver holds the repository (``assisted_resolution`` /
``committing_assisted``) the lanes stay open: conversation admission is not
repo-writing permission — the registry's managed-update guard refuses every
repo-mutating tool to any task but that resolver — and an owner line reaches the
resolver through the ordinary ``steer_task`` mailbox path (#283). The server's own
owner-control path is imported BEFORE conflict markers land in the live tree
(``preload_owner_control_path``).
"""

from __future__ import annotations

import functools
import logging
import os
import pathlib
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union

from supervisor.program_turn import interrupted, program_issue, run_step, verify_late_turn as _verify_late_turn
from supervisor.state import append_jsonl
from ouroboros.host_notice import budget_spent, carried, fixed_source, phrase, with_notice
from ouroboros.consciousness_authority import wake_cause
from ouroboros.task_carrier import EXECUTOR_INLINE_CALL
from ouroboros.task_finalization import (TERMINAL_ORIGIN_HOST_NOTICE, exception_notice, host_operation_reply_kwargs,
                                         register_final_answer_owed, unregistered_exception_answer)
from ouroboros.utils import error_fields, utc_now_iso

log = logging.getLogger(__name__)



def _pool():
    """Read rebindable state and test seams on the parent at call time (owner exception D18/D33)."""
    from supervisor import workers

    return workers


# Update phases during which the repository is held by the ONE authorized
# assisted resolver and nothing else moves the tree: conversation stays open.
_CONVERSATION_ADMITTED_PHASES = frozenset({"assisted_resolution", "committing_assisted"})


def conversation_admitted_during_update(gate_reason: str, marker: tuple[str, dict] | None = None) -> bool:
    """Whether a chat turn may run while ``gate_reason`` closes the repo-writer gate.

    True only while the durable update transaction is VALID and held by the
    authorized assisted resolver — phase ``assisted_resolution`` or
    ``committing_assisted`` — and the process-local latch is either absent (a
    post-restart resume: only the durable marker closes the gate) or the assisted
    latch of that same transaction. Every other closure is a destructive window
    (the apply/replace/rollback prologue, materialization, a corrupt or future
    marker) and keeps refusing. Conversation admission is not repo-writing
    permission: the registry guard still refuses repo tools to a non-resolver.
    """
    from supervisor.update_merge import assisted_writer_gate_reason, read_update_tx_strict

    reason = str(gate_reason or "")
    if not reason:
        return True
    try:
        status, tx = marker or read_update_tx_strict()
    except Exception:
        return False
    if status != "valid" or str(tx.get("phase") or "") not in _CONVERSATION_ADMITTED_PHASES:
        return False
    if reason.startswith("managed_update_tx:"):
        return True
    return reason == assisted_writer_gate_reason(tx)


def wake_gate_refusal() -> str:
    """Why the owner-conversation gate refuses a consciousness wake-up ("" while open), WITHOUT
    the owner's lock notice: a refused wake is the alarm's typed reason, retried quietly, never a
    "🔒" line in Main at every attempt."""
    from ouroboros.server_restart import agent_restart_pending
    if agent_restart_pending():
        return "restart_pending"
    return "" if owner_conversation_gate_open() else "repo_writer_gate_closed"


def owner_conversation_gate_open(gate: tuple[str, str, dict] | None = None) -> bool:
    """Admit a turn in a free or resolver-held checkout; boot's staging proof can only queue an answer."""
    from supervisor import update_merge
    reason = _pool().repo_writer_admission_closed() if gate is None else gate[0]
    if not reason or _pool()._repo_writer_boot_quiz_proof or getattr(update_merge._server_assisted_authority, "quiz_wait", None):
        return not reason
    return conversation_admitted_during_update(reason) if gate is None else conversation_admitted_during_update(reason, gate[1:])


def owner_conversation_admitted(chat_id: int, client_message_id: str = "") -> bool:
    """Admit one live call's turn (``owner_conversation_gate_open``): it cannot wait out an update, so a refused one
    gets the pool's existing lock notice (``_repo_writer_turn_allowed``), naming the submission it answers. Written
    words are saved instead (``admit_owner_turn``)."""
    return owner_conversation_gate_open() or bool(_pool()._repo_writer_turn_allowed(chat_id, client_message_id))


def _in_app(admission_author: Optional[dict]) -> dict:
    """The send of a notice about a turn an agent's note asked for: the app alone, as all that turn says
    (``chat_references.program_turn``), but by value, for a refused or deferred turn has no live row to read."""
    return {"local_only": True} if admission_author else {}


# The update whose readiness proof closed the window (#2988), by its process-local gate reason.
_PROOF_HOLD = [""]


def hold_marker_window() -> bool:
    """Publish the proof under the worker lifecycle serializer, without reading the tx from disk.

    Apply and boot rematerialization already own the Update lock and set the local writer gate before
    proving the pool. Until it changes, the proof holds even if the durable marker cannot be read.
    """
    _PROOF_HOLD[0] = reason = _pool()._repo_writer_gate_reason
    return bool(reason)


def marker_window_closed() -> bool:
    """A closure that forbids a fresh carrier: a resolver-held update (its conflict markers may be in
    the tree a spawned child would import), which admits the conversation, or the readiness proof's
    hold from just before it (``hold_marker_window``). A physical fact for the degraded executor (owner
    decision 2A), never a judgment about load."""
    held = _PROOF_HOLD[0]
    if held and held == _pool()._repo_writer_gate_reason:
        return True
    reason = _pool().repo_writer_admission_closed()
    return bool(reason) and conversation_admitted_during_update(reason)


def preload_first_party_code() -> list[str]:
    """Import the first-party modules its walk discovers (``ouroboros``, ``supervisor`` and their regular
    subpackages) from the tree this process imports from; return the names whose import failed (each logged, never
    raised). An empty list does not prove every later import resident. Discovery keeps new function-local imports
    from escaping a hand-kept list. The server runs it on a still-clean tree (``preload_owner_control_path``), as
    does each child of an assisted update's own start (``worker_process._warm_own_code``, #2988)."""
    import importlib
    import pkgutil

    failed: list[str] = []
    pending = ["ouroboros", "supervisor"]
    while pending:
        name = pending.pop()
        try:
            module = importlib.import_module(name)
            # Discover from the imported package's own path, including nested
            # packages. The packaged server runs embedded Python against the
            # materialized repo; this never depends on the process cwd or a
            # hand-maintained frozen module list.
            if hasattr(module, "__path__"):
                pending.extend(info.name for info in pkgutil.iter_modules(
                    module.__path__, module.__name__ + ".",
                ))
        except Exception:
            log.warning("first-party code preload: %s failed", name, exc_info=True)
            failed.append(name)
    return failed


def preload_owner_control_path() -> list[str]:
    """Import the server's owner-control path while the live tree is still clean.

    The assisted merge is about to write conflict markers into the checkout this
    process imports from. A module already in ``sys.modules`` keeps working; a
    function-local import that first runs AFTER the markers land raises
    SyntaxError on a conflicted file — the late receipt-wait import that broke
    the update conversation (#283). Called right after the resolver readiness
    proof and before a boot re-materialization. Best effort: a failure is logged
    and returned, never a reason to refuse the update (it would degrade the
    conversation, not the update). The first-party code loads through
    ``preload_first_party_code``; the tool catalog still loads through the chat
    agent's registry, preserving its admission rules and module-failure diagnostics.
    """
    failed = preload_first_party_code()
    try:
        from ouroboros.tools.registry import ToolRegistry

        ToolRegistry(pathlib.Path(_pool().REPO_DIR), pathlib.Path(_pool().DRIVE_ROOT))
    except Exception:
        log.warning("owner control path preload: tool catalog failed", exc_info=True)
        failed.append("ouroboros.tools.*")
    return failed


# ---------------------------------------------------------------------------
# the worker-side bus (a carrier's broadcasts travel as frames)
# ---------------------------------------------------------------------------

_WORKER_BUS: Any = None


def bind_worker_bus(out_q: Any) -> None:
    """A worker process names its event bus once: a carrier's ``task_named`` goes out as a frame."""
    global _WORKER_BUS
    _WORKER_BUS = out_q


def forward_worker_event(event: dict) -> bool:
    """Hand a server-delivered event to this pooled worker's supervisor."""
    if _WORKER_BUS is None:
        return False
    _WORKER_BUS.put(event)
    return True


def _broadcast_task_named(msg: dict) -> None:
    """Bridge broadcast callback for admission naming (kept tiny + fail-soft); in a worker, a frame."""
    try:
        if forward_worker_event(dict(msg)):
            return
        from supervisor.message_bus import try_get_bridge

        bridge = try_get_bridge()
        if bridge is not None:
            bridge.broadcast(msg)
    except Exception:
        log.debug("task_named broadcast failed", exc_info=True)


def name_wake_on_admission(drive_root: Any, task: dict, broadcast: Optional[Callable[[dict], None]] = None) -> None:
    """Publish the wake's cause before its first frame, using the namer's enrichment seam."""
    from ouroboros.consciousness_authority import WAKE_CAUSE_OWN_CLOCK, wake_cause
    from ouroboros.task_finalization import wake_cause_title
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result

    metadata = task.get("metadata") or {}
    name = wake_cause_title(metadata)
    if not name:
        return
    try:
        task_id = str(task["id"])
        current = load_task_result(drive_root, task_id) or {}
        if wake_cause(metadata) == WAKE_CAUSE_OWN_CLOCK:
            def mint_if_unnamed(row, fields):
                # Re-admission does not prove the origin of an existing title, even "Own time".
                return None if row.get("title") or row.get("suggested_name") else fields

            stored = write_task_result(drive_root, task_id, current.get("status") or STATUS_RUNNING,
                                       _field_projector=mint_if_unnamed, suggested_name=name, own_time_title=True)
            current = stored or load_task_result(drive_root, task_id) or {}
            name = current.get("title") or current.get("suggested_name")
            if not name:
                return
            provenance = {"own_time_title": True} if current.get("own_time_title") is True and not current.get("title") else {}
        else:
            write_task_result(drive_root, task_id, current.get("status") or STATUS_RUNNING, suggested_name=name)
            provenance = {}
        (broadcast or _broadcast_task_named)({"type": "task_named", "task_id": task_id, "suggested_name": name, **provenance})
    except Exception:
        log.debug("wake admission title failed for %s", task.get("id"), exc_info=True)


# ---------------------------------------------------------------------------
# the lane's doors
# ---------------------------------------------------------------------------

def handle_chat_direct(
    chat_id: int,
    text: str,
    image_data: Optional[Union[Tuple[str, str], Tuple[str, str, str]]] = None,
    task_constraint: Optional[dict] = None,
    task_metadata: Optional[dict] = None,
    realtime_turn: Any = None,
    admission_author: Optional[dict] = None,
) -> Optional[Dict[str, Any]]:
    """Admit one owner turn: to the conversation lane, or inline for a live call.

    Returns once the turn is admitted (its RUNNING row published, its start
    receipt sent) or refused; the body runs in the carrier. A live call keeps
    this thread (``executor=inline_call``): its host port is process-local.
    The lane's admitted RUNNING meta (its ``task.id``), None when refused, deferred or inline.
    ``admission_author``: the routing's host-only record of an agent's note this turn answers (``_seed_task``).
    """
    # The admission is a short execution of its own: a door that stalls before
    # deciding still says where it stands (server_liveness reads the registry's
    # executions); the carrier's own receipt covers the turn from its dispatch.
    from supervisor.active_activity import get_direct_activity_registry

    client_msg_id = _client_message_id(task_metadata)
    registry = get_direct_activity_registry()
    execution = registry.begin_execution(chat_id, client_message_id=client_msg_id)
    try:
        if realtime_turn is not None:
            from supervisor.inline_carrier import run_inline_turn

            run_inline_turn(chat_id, text, image_data, task_constraint, task_metadata,
                            realtime_turn=realtime_turn, executor=EXECUTOR_INLINE_CALL, execution=execution)
            return
        return admit_owner_turn(chat_id, text, image_data, task_constraint=task_constraint, task_metadata=task_metadata,
                                admission_author=admission_author)
    finally:
        registry.end_execution(execution)


def _client_message_id(task_metadata: Optional[dict]) -> str:
    ref = (task_metadata or {}).get("origin_message_ref")
    if isinstance(ref, dict) and ref.get("client_message_id"):
        return str(ref.get("client_message_id") or "")
    return str((task_metadata or {}).get("client_message_id") or "")


def _deferred_quiz_source(metadata: Optional[dict]) -> bool:
    """Only the quiz door's late answer with a captured input and accepted source can use Apply's queue."""
    if not metadata or not metadata.get("late_answer") or not metadata.get("origin_message_ref"):
        return False
    from ouroboros.owner_quiz import late_answer_ref

    return bool((late_answer_ref(metadata["late_answer"]) or {}).get("answer_snapshot"))


def _recovered_assisted_quiz_window(gate: tuple[str, str, dict], restart: dict) -> bool:
    """Use this generation's verified update proof with the gate read; no Git or minted return ID."""
    from supervisor import update_merge as update

    reason, status, tx = gate
    resolver, state = tx.get("task_id"), restart.get("status")
    if (status != "valid" or not resolver or not tx.get("attempt_id")
            or state == "ready" or state in ("awaiting", "accepted") and restart.get("task_id") != resolver):
        return False  # a ready cut has its exact-id door; a different task's request is not Apply
    authority = update._server_assisted_authority
    if (authority is None or authority.pid != os.getpid()
            or (authority.body_stop is not None and authority.body_stop.is_set())):
        return False
    identity = update._assisted_hold_identity(tx)
    proof = _pool()._repo_writer_boot_quiz_proof  # acquired with this gate, not with the resolver's dispatch grant
    if tx.get("phase") in update._ASSISTED_PHASES:
        matches = ((proof[0] is authority and proof[1] == identity and reason == update.assisted_writer_gate_reason(tx))
                   if proof else authority.quiz_wait == (identity, tx["phase"]) and reason in (
                       f"managed_update_tx:{tx['phase']}", update.assisted_writer_gate_reason(tx)))
    else:
        matches = (tx.get("phase") == "pending_boot_smoke" and tx.get("merge_commit")
                   and tx.get("pre_restart_smoke") in ("pending", "passed") and not update.assisted_recovery_held(tx)
                   and authority.proof == identity
                   and reason in ("managed_update_tx:pending_boot_smoke", update.assisted_writer_gate_reason(tx)))
    return bool(matches and authority is update._server_assisted_authority)


def _seed_task(
    chat_id: int, text: str, image_data: Any, task_constraint: Optional[dict], task_metadata: Optional[dict],
    admission_author: Optional[dict] = None,
) -> Dict[str, Any]:
    """The admitted seed: identity, address, the owner's words and origin facts, the inline image as a durable source,
    the name of a late input's head. Everything else is the carrier's first step (``prepare_conversation_task``).
    ``admission_author``: an agent's note this turn answers, its row's recorded author and address, kept at the
    task's top level, where no request body or caller metadata can write (``dialogue_provenance.recorded_author``)."""
    from ouroboros.task_results import new_task_id

    task: Dict[str, Any] = {
        "id": new_task_id(),
        "type": "task",
        "chat_id": chat_id,
        "text": str(text or ""),
        "_is_direct_chat": True,
        "_fresh_identity": True,  # host-only, set at this mint; no task row or client metadata carries it
        **({"admission_author": dict(admission_author)} if admission_author else {}),
    }
    if task_constraint:
        task["task_constraint"] = dict(task_constraint)
    if task_metadata:
        task["metadata"] = dict(task_metadata)
        # Words accepted as new work start on what that acceptance assigned (``route_choice.new_work_carriers``).
        from ouroboros.route_choice import new_work_carriers

        task["metadata"].update(new_work_carriers(task["metadata"].pop("new_work", None)))
        # The ingress-captured origin identity rides on the TASK RECORD so a
        # later post-hoc "Turn into project" reads it from the persisted
        # result instead of re-deriving identity from content.
        origin_ref = task_metadata.get("origin_message_ref")
        if isinstance(origin_ref, dict) and origin_ref:
            task["origin_message_ref"] = dict(origin_ref)
            origin_text = task_metadata.get("origin_message_text")
            if isinstance(origin_text, str) and origin_text:
                task["origin_message_text"] = origin_text
        if (admission_author or {}).get("late_report_ref"):
            task.update({key: task_metadata[key] for key in ("deadline_at", "execution_timeout_sec") if key in task_metadata})
            task["constraints"] = str(task_metadata.get("_late_result_constraints") or "")
            task["allowed_resources"] = {"network": False}
            task["metadata"].update(constraints=task["constraints"], allowed_resources=task["allowed_resources"])
            task["_skip_post_task_synthesis"] = True
        # Project-thread conversations scope the direct lane to the
        # project's memory (knowledge/journal/workpad sections).
        pid = str(task_metadata.get("project_id") or "").strip()
        if pid:
            task["project_id"] = pid
    from ouroboros.project_admission import fresh_seed_unscoped

    if fresh_seed_unscoped(task):  # this mint is the turn's admission: no enqueue will attest it (#2555)
        task["_project_scope_none"] = True
    if image_data:
        # image_data is (base64, mime) or (base64, mime, caption). The bytes become an
        # actor source the carrier reads back (the row stays small); the caption still
        # seeds task['text'] so a caption-only message keeps working even when nothing stages.
        _store_inline_image(task, image_data)
        if len(image_data) > 2 and image_data[2]:
            task["image_caption"] = image_data[2]
            if not task["text"]:
                task["text"] = image_data[2]
    naming = _late_input_naming(_pool().DRIVE_ROOT, task)  # a late input's head is admitted named by what it answers
    if naming and naming[0]:
        task["suggested_name"] = naming[0]
        if not naming[1]:  # Late-input admission accepted an authored title, so its namer never runs.
            task["title"] = naming[0]
    return task


def _store_inline_image(task: Dict[str, Any], image_data: Any) -> None:
    import base64

    from ouroboros.artifacts import store_actor_source_bytes

    task["image_source_ref"] = store_actor_source_bytes(
        _pool().DRIVE_ROOT, str(task["id"]), category="context_checkpoints", source_id="inline-image",
        extension="image", data=base64.b64decode(str(image_data[0] or ""), validate=True))
    task["image_mime"] = str(image_data[1] or "image/jpeg")
    task["drive_root"] = str(_pool().DRIVE_ROOT)


def _late_input_naming(root: Any, task: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """``project_naming.late_input_names`` of a late answer's or a press's head: what it answers (the accepted
    question, the card's title as the stored press recorded it) and the owner's words (its text before the
    first step); None without that provenance. Read at admission and by the carrier's namer, never the frame."""
    from ouroboros.project_naming import late_input_names

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return late_input_names(root, metadata, str(task.get("text") or ""))


def admit_owner_turn(
    chat_id: int, text: str, image_data: Any = None, *, task_constraint: Optional[dict] = None,
    task_metadata: Optional[dict] = None, admission_author: Optional[dict] = None,
) -> Optional[Dict[str, Any]]:
    """Admit one owner turn to the lane; the RUNNING meta, or None when refused or deferred.

    One transaction with the update owner (Q + the repo-writer gate lock): the gate,
    the restart intake, the row. A Restart accepted meanwhile finds started work; while
    another task's restart is only requested the turn starts and joins that request's
    started work; only the physical drain saves it on the ordinary durable queue. The row's
    barrier and its carrier follow outside that transaction (``dispatch_admitted_turn``).
    """
    from ouroboros.extension_late_result import LateResultWaiting
    from ouroboros.server_restart import agent_restart_draining, agent_restart_pending, agent_restart_snapshot, note_started_restart_work
    from ouroboros.store import StoreBusy, StoreMigrating, acquisition_budget
    from supervisor import queue
    from supervisor.active_activity import reply_expected
    from supervisor.conversation_lane import (
        ConversationAdmissionUnconfirmed, admit_turn, dispatch_admitted_turn, replenish_after_claim,
    )
    from supervisor.inline_carrier import InlineExecutorUnavailable

    client_msg_id = _client_message_id(task_metadata)
    task = _seed_task(chat_id, text, image_data, task_constraint, task_metadata, admission_author)
    root = pathlib.Path(str(task.get("drive_root") or "") or _pool().DRIVE_ROOT)
    opening_project = _stamp_admitted_choice(task, root)
    report_ref = (admission_author or {}).get("late_report_ref")
    quiz = not admission_author and _deferred_quiz_source(task_metadata)
    intake = open_owner_intake(task, root)  # before its row exists: a carrier only ever replaces the fact
    meta, update_return = None, ""
    closed_quiz_intake = False
    try:
        # One marker observation before Q. A new local gate invalidates it and
        # physical handoff independently checks the phase after publication.
        local = _pool()._repo_writer_return_id
        latch = _pool()._repo_writer_gate_reason
        gate = None
        opened = False
        if not report_ref and not (quiz and (queue.RETURNS_NAMED or local and agent_restart_draining())):
            if quiz and not local:
                gate = _pool().repo_writer_admission_fact(quiz=True)
            opened = owner_conversation_gate_open(gate)
            if quiz and opened and (local or gate[0]):
                from supervisor.update_quiz_turn import prepare_quiz_intake

                # The resolver can finish during publication. A rollback can hand this same row to a worker.
                if not prepare_quiz_intake(root, task, live=True):
                    return None
        with queue._queue_lock, _pool()._repo_writer_gate_lock:
            if report_ref:
                if wake_gate_refusal():  # unlike owner input, a program's note cannot use the owner's Restart deferral door
                    raise LateResultWaiting("conversation admission is temporarily closed")
                try:
                    with acquisition_budget(0):
                        _verify_late_turn(root, task, report_ref, admit=True, settling=queue.RUNNING)
                except (StoreBusy, StoreMigrating) as exc:
                    raise LateResultWaiting("source admission proof is temporarily unavailable") from exc
                deferred = False
            elif (task_metadata or {}).get("act_refused") and wake_gate_refusal():
                return None  # the program's own turn (``promotion_intent.ACT_REFUSED``): no notice about words nobody sent
            else:
                closed_quiz_intake = bool(quiz and queue.RETURNS_NAMED)
                current = _pool()._repo_writer_return_id
                if (local, latch) != (current, _pool()._repo_writer_gate_reason):
                    opened, gate = False, None
                draining = agent_restart_draining()
                waits_for = None if opened else current  # ordinary words, "" for a closure without a return
                if quiz and not closed_quiz_intake:
                    if (current or local) and (not opened or draining):
                        update_return = current or None  # a released Apply cannot lend its receipt
                    elif gate is not None:
                        from supervisor.update_quiz_turn import assisted_quiz_return, landed_quiz_boot

                        restart = agent_restart_snapshot()
                        if (gate[0] == "managed_update_tx:pending_boot_smoke" and landed_quiz_boot(*gate[1:])
                                or _recovered_assisted_quiz_window(gate, restart)):
                            update_return = None  # this boot's queue, without borrowing another return ID
                        else:
                            update_return = assisted_quiz_return(*gate[1:], restart)
                deferred = update_return != "" or not opened or draining
                if not closed_quiz_intake and agent_restart_pending() and queue.RETURNS_NAMED:
                    text, kwargs = _restart_intake_refusal(task_metadata)
                    _pool().send_with_budget(chat_id, text, **kwargs, **_in_app(admission_author),
                        role="system", system_type="task_not_started")
                    return None
            meta = None if closed_quiz_intake or deferred else admit_turn(
                task, chat_id=chat_id, client_message_id=client_msg_id, quiet=False, opening_project=opening_project,
                reply_expected=reply_expected({"metadata": task_metadata or {}}),
            )
            if meta is not None:
                note_started_restart_work(task)
        if closed_quiz_intake:
            from supervisor.update_quiz_turn import _notice

            if intake:
                close_owner_intake(task, root)
                intake = ""
            _notice(root, task)  # the answer stands, but this cut has accepted no new work for it
            return None
        if deferred:
            if opening_project is not None:  # the queue still has to admit this default
                task["_project_admission"] = opening_project
            if update_return != "":
                from supervisor.update_quiz_turn import defer_quiz_turn

                defer_quiz_turn(root, task, update_return)
            else:
                _defer_chat_for_restart(task, chat_id, task_metadata, waits_for)
            return None
        if meta is not None:
            try:
                dispatch_admitted_turn(meta)  # publish the barrier, then try a carrier
            except InlineExecutorUnavailable:
                # The published row still belongs to the conversation lane, not a failed turn.
                log.warning("Turn %s still awaits a carrier after inline start failed", task["id"], exc_info=True)
            replenish_after_claim()  # the spare the turn took is replaced now, or its own carrier started now (4A)
            _announce_turn_start({"task": task, "chat_id": chat_id, "client_msg_id": client_msg_id, "kind": "direct_chat"},
                                 phase="preparing" if meta.get("worker_id") is None else "thinking")
        return meta
    except Exception as e:
        if isinstance(e, ConversationAdmissionUnconfirmed):
            meta = None  # the lane retired the row; its intake belongs to no carrier
            if report_ref:
                raise LateResultWaiting(str(e)) from e
        if report_ref:
            raise  # only failures proved before admission may be retried as an owed handoff
        _report_direct_chat_error({"task": task, "chat_id": chat_id, "client_msg_id": client_msg_id,
                                   "task_metadata": task_metadata}, e)
        return None
    finally:
        if intake and meta is None:  # no admitted row names the fact
            close_owner_intake(task, root)


def _stamp_admitted_choice(task: Dict[str, Any], root: Any) -> Optional[dict]:
    """Before Q, stamp the model and tier (including Default) and return the owner's Project choice from
    that same read. Later edits reach new work only. Keep choices already assigned by Send as new work.
    The carrier still binds after staging and captures anything unreadable here."""
    basis = None
    try:
        from ouroboros.composer_cognition import read_room
        from ouroboros.project_admission import project_admission_basis
        from ouroboros.route_choice import capture_lead
        from ouroboros.workspace_admission import room_lens_applies

        room = None
        if (pid := task.get("project_id")) and not task.get("admission_author"):
            room = read_room(root, pid)
            if room["id"] == pid and room["chat_id"] == task["chat_id"]:
                basis = project_admission_basis(pid, room, frozen=not room_lens_applies(task))
        capture_lead(task, root, project=room)
    except Exception:
        log.warning("turn %s: its model and tier were not captured at admission; its carrier captures them",
                    task.get("id"), exc_info=True)
    return basis


def open_owner_intake(task: Dict[str, Any], root: Any) -> str:
    """My human's next words in this chat reach this owner turn from here on
    (``conversation_lease.owner_conversation_key``): the host's fact at admission, its carrier's from the moment it
    takes the turn. The key; else "" with no fact of this attempt left standing (a failed take retires the host's,
    ``conversation_lease.retire_author_intake``), so the words start their own turn."""
    from ouroboros.conversation_lease import (open_author_intake, owner_conversation_key, retire_author_intake,
                                              task_attempt, task_handoff)

    key, attempt = owner_conversation_key(task), task_attempt(task)
    if not key:
        return ""
    try:  # a carrier's copy names its handoff; the host's row before any put names none
        if open_author_intake(root, str(task["id"]), key, attempt=attempt, handoff=task_handoff(task)):
            return key
    except Exception:
        log.warning("Owner turn %s reads no follow-up: its intake fact was not written", task.get("id"), exc_info=True)
    try:
        retire_author_intake(root, str(task["id"]), key, attempt=attempt)
    except Exception:
        log.warning("Owner turn %s: an intake fact it could not take may still stand", task.get("id"), exc_info=True)
    return ""


def close_owner_intake(task: Dict[str, Any], root: Any) -> None:
    """The writer's own fact for this attempt goes (``close_author_intake(own=True)``): an arrival starts its own
    turn."""
    from ouroboros.conversation_lease import close_author_intake, task_attempt

    try:
        close_author_intake(root, str(task["id"]), own=True, attempt=task_attempt(task))
    except Exception:
        log.debug("owner intake of %s not closed", task.get("id"), exc_info=True)


def handle_wake_direct(
    chat_id: int,
    text: str,
    task_metadata: Optional[dict],
    on_finished: Optional[Callable[[str, bool], None]] = None,
    bind_input: Optional[Callable[[Dict[str, Any]], None]] = None,
    *, admit_if_current: Optional[Callable[[Callable[[], dict]], dict | None]] = None,
) -> Dict[str, Any]:
    """Admit a consciousness wake through the same lane gates as ``handle_chat_direct``.

    Returns ``{"admitted": True, "task_id": id, "reason": ""}`` for a wake that owns its RUNNING row
    before this returns (even while Preparing; it may already have finished), or ``{"admitted": False,
    "task_id": "", "reason": <typed>}`` without a chat notice. The carrier reports its end via
    ``finish_pooled_wake``; legacy ``on_finished`` is unused. ``bind_input`` prepares the seed before
    admission; on failure the complete text remains its input. Under Q, ``admit_if_current`` may call
    the supplied memory-only admission once or return None. It must do no I/O and never wait for a lock.
    """
    from supervisor import queue
    from supervisor.conversation_lane import (
        ConversationAdmissionUnconfirmed, admit_turn, dispatch_admitted_turn, replenish_after_claim,
    )

    closed = wake_gate_refusal()
    if closed:
        return {"admitted": False, "task_id": "", "reason": closed}
    from supervisor.state import budget_remaining, control_is, load_state
    from ouroboros.consciousness import PASS_CHANGED, panic_blocks_wake

    current = load_state()
    if panic_blocks_wake(_pool().DRIVE_ROOT) or not control_is(current, "bg_consciousness_enabled", True):
        return {"admitted": False, "task_id": "", "reason": "consciousness_disabled_or_unknown"}
    from ouroboros.usage_admission import TARIFF_READING, global_limit_refuses

    try:
        remaining = budget_remaining(current, strict=True)
        # Owner 2A's one question, on the supervisor loop: cached tariffs only, a cold one read in the background.
        refused = remaining <= 0 and global_limit_refuses(
            {"metadata": dict(task_metadata or {})}, root=_pool().DRIVE_ROOT, read="warm")
    except Exception:
        return {"admitted": False, "task_id": "", "reason": "cost_accounting_unavailable"}
    if refused is not False:  # refused, or its tariff is still being read (due again at the next tick)
        return {"admitted": False, "task_id": "", "reason": "budget_exhausted" if refused else TARIFF_READING}
    task = _seed_task(int(chat_id), str(text or ""), None, None, dict(task_metadata or {}))
    task_id = str(task["id"])
    if bind_input is not None:
        try:
            bind_input(task)
        except Exception:
            log.warning("wake %s input binding failed; the complete text stays its input", task_id, exc_info=True)
    try:
        with queue._queue_lock, _pool()._repo_writer_gate_lock:
            closed = wake_gate_refusal()  # the gate may have closed since the check above: silent and typed
            if closed:
                return {"admitted": False, "task_id": "", "reason": closed}
            meta = admit_turn(task, chat_id=int(chat_id), quiet=True, reply_expected=False, claim=admit_if_current)
            if meta is None:
                return {"admitted": False, "task_id": "", "reason": PASS_CHANGED}
    except Exception:
        log.warning("wake %s could not be admitted to the conversation lane", task_id, exc_info=True)
        return {"admitted": False, "task_id": "", "reason": "admission_failed"}
    try:
        dispatch_admitted_turn(meta)  # the barrier outside Q, then the carrier (or the degraded executor)
        replenish_after_claim()  # a wake gets its own carrier, never the owner's spare (4A)
    except ConversationAdmissionUnconfirmed:
        return {"admitted": False, "task_id": "", "reason": "admission_failed"}
    except Exception:
        log.warning("wake %s admitted; its carrier could not start now (the lane's next pass retries)", task_id,
                    exc_info=True)
    _announce_turn_start({"task": task, "chat_id": int(chat_id), "client_msg_id": "", "kind": "direct_chat"},
                         phase="preparing" if meta.get("worker_id") is None else "thinking")
    return {"admitted": True, "task_id": task_id, "reason": ""}


def _degrade_if_no_carrier_can_start(meta: Dict[str, Any], *, gate: tuple | None = None) -> None:
    """After the row's barrier, outside Q: a row no carrier holds takes
    the degraded executor only on a physical fact (2A).

    A spare still booting is a carrier that will come: the row waits for it. A
    marker window, a parked carrier or a refused spawn means none will: the same
    worker body runs on a thread of this process, disclosed in the chat and the vitals.
    """
    from supervisor import queue
    from supervisor.conversation_lane import lane_carriers
    from supervisor.inline_carrier import EXECUTOR_INLINE_DEGRADED, refused_carrier_reason, start_inline_turn

    with queue._queue_lock:
        if meta.get("worker_id") is not None or meta.get("_unpublished"):
            return
        if any(w.booting and w.busy_task_id is None for w in lane_carriers()):
            return
        reason = refused_carrier_reason(gate)
    if reason:
        start_inline_turn(meta, executor=EXECUTOR_INLINE_DEGRADED, reason=reason, gate=gate)


class ConversationRefusal(Exception):
    """The carrier refuses an admitted turn before model work; only its fixed host wording is translated."""

    def __init__(self, code: str, template: str, *, quiet: bool = False, **values: Any) -> None:
        super().__init__(code)
        self.code = str(code)
        self.owner_text, meta = phrase(self.code, template, **values)
        self.usage = {"terminal_origin": "host_notice", "execution_status": "ok" if quiet else "infra_failed", "reason_code": self.code,
                      **({"wake_silent": True} if quiet else {}), "host_notice_row": {"text": self.owner_text, "record": self.owner_text, **meta}}


def _program_refusal(task: dict, stage: str) -> ConversationRefusal:
    if (task.get("admission_author") or {}).get("late_report_ref"):
        code = "late_result_source_unavailable" if stage == "late_result_source" else "late_result_room_unavailable"
        return ConversationRefusal(code, "The letter was kept without starting a turn.")
    if (task.get("metadata") or {}).get("act_refused"):
        return ConversationRefusal("act_refused_room_closed", "This Project closed before the turn could start.", quiet=True)
    return ConversationRefusal("agent_note_room_unavailable",
                               "This Project could not take the agent's note. It was kept without starting a turn.")


def prepare_conversation_task(agent: Any, task: Dict[str, Any], drive_root: Any, *,
                              broadcast: Optional[Callable[[dict], None]] = None) -> Dict[str, Any]:
    """Layer the owner's input onto the admitted seed, in the process that runs the turn.

    Everything that once happened in the server between the registration and the
    model: the late-answer / card-press text, the inline image, the staged
    attachments (a fully rejected set refuses the turn: ``ConversationRefusal``; a late answer's starts, naming why),
    the Project binding under the room basis the turn then carries like queued
    work (#2547), consciousness authority, the task contract, the frozen tool
    profile and a wake's cause (a late input's head: its admission name) as its title.
    Mutates and returns ``task``; the first-step facts leave it (``PREPARE_KEY``).
    """
    from ouroboros.consciousness_authority import apply_consciousness_authority
    from ouroboros.contracts.task_contract import attach_task_contract
    from supervisor.conversation_lane import PREPARE_KEY

    root = pathlib.Path(drive_root)
    report_ref = (task.get("admission_author") or {}).get("late_report_ref")
    if report_ref:
        task["_skip_post_task_synthesis"] = True  # recover the restriction even from an older saved seed
        run_step(root, task, "late_result_source", lambda: _verify_late_turn(root, task, report_ref), _program_refusal)
    if task.get("_wake_prepare") is not None:
        from ouroboros.consciousness_wake import prepare_wake

        try:
            prepare_wake(task, root)  # observe the window, render, bind the source: the carrier's work
        except Exception:
            task.pop("_wake_prepare", None)
            log.warning("wake %s preparation failed; the admitted text stays its input", task.get("id"), exc_info=True)
    task_metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    text = str(task.get("text") or "")
    if task_metadata.get("late_answer") is not None:
        # A LATE quiz answer: the owner's row holds only their words; the
        # model reads the card they answered, rebuilt from the stored
        # block (disclosed when unreadable) -- the one shared builder.
        from ouroboros.owner_quiz import late_answer_model_text

        task["text"] = late_answer_model_text(root, task_metadata.get("late_answer"), text)
    elif task_metadata.get("card_press") is not None:
        # A press on a finished author's card: the same, with the card frame rebuilt from the stored press.
        from ouroboros.gateway.card_decision import card_press_model_text

        task["text"] = card_press_model_text(root, task_metadata.get("card_press"), text)
    # Stage the whole desktop upload set as for CLI/API: native images plus the artifact_store manifest.
    # Only a non-empty manifest replaces the legacy inline image, so older clients keep their single image.
    # A resumed copy can already hold the manifest a previous attempt bound to its row (#6926): the refill below
    # reads it as the proof that this turn's document identity predates the attempt.
    retained = task.get("attachments")
    staged_manifest = None
    uploads = task_metadata.get("chat_attachment_uploads")
    if uploads:
        from ouroboros.artifacts import (
            attachment_manifest_all_rejected,
            attachment_manifest_has_rejections,
            remove_staged_attachments,
            stage_task_attachments,
        )
        from ouroboros.chat_uploads import delivery_manifest_rows
        from ouroboros.gateway.tasks import _render_attachment_lines

        manifest = stage_task_attachments(root, str(task["id"]), uploads)
        # Partial staging is the default (В25c, capinv-447); a FULLY-rejected
        # set stays atomic — the task would start with none of its material. A recorded
        # late quiz answer is the one exception: its words or choice are already the
        # owner's accepted answer, so it starts and reads why a file is missing beside it.
        from ouroboros.owner_quiz import late_answer_ref

        if attachment_manifest_all_rejected(manifest) and late_answer_ref(task_metadata.get("late_answer")) is None:
            remove_staged_attachments(manifest)
            _record_attachment_rejections(task, int(task.get("chat_id") or 0), task_metadata, manifest, started=False)
            # No mind will read this message: one short typed mark in owner words
            # (closed class), never the model's block; the files are on the owner's
            # bubble and the per-file causes in the diagnostic row.
            count = len(_rejected_rows(manifest))
            raise ConversationRefusal(
                "attachment_admission_rejected", "Not started: the attachments could not be staged" if not count else
                "Not started: the attachments could not be staged ({n} file)" if count == 1 else
                "Not started: the attachments could not be staged ({n} files)", n=count)
        from ouroboros.artifacts import attachment_manifest_projection
        authority = attachment_manifest_projection(root, str(task["id"]), manifest)
        rows = authority["attachment_manifest"]
        if failures := delivery_manifest_rows(rows):
            rendered = _render_attachment_lines({**authority, "attachment_manifest": [row for row in rows if row not in failures]})
        else:
            rendered = _render_attachment_lines(authority)
        if attachment_manifest_has_rejections(manifest):
            # The turn starts with the rejected rows in its own block and
            # tells the owner itself; the host keeps only the diagnostic.
            _record_attachment_rejections(task, int(task.get("chat_id") or 0), task_metadata, manifest, started=True)
        if manifest:
            manifest = [dict(row) for row in manifest]
            task["drive_root"] = str(root)
            task.update(authority)
            task["attachments"] = authority["attachment_manifest"]
            staged_manifest = task["attachments"]  # the row learns this verified set through its bound frame
            task["attachment_images"] = [
                m for m in manifest
                if str(m.get("status") or "staged") == "staged" and m.get("is_image")
            ]
            if rendered:
                task["text"] = f"{task.get('text') or ''}\n\n[ATTACHMENTS]\n{rendered}\n[END_ATTACHMENTS]"
            for key in ("image_base64", "image_mime", "image_source_ref"):
                task.pop(key, None)
    # A rejected initial UI task must leave no partial project assignment.
    # Bind only after all declared attachments have passed admission, under the
    # room basis the turn then carries like queued work, so restore and Resume
    # readmit it on that basis (#2547).
    pid = str(task.get("project_id") or "").strip()
    from ouroboros.answer_facts import WAITING_ANSWER_SEQ
    from ouroboros.project_admission import admitted_folder

    program = bool(task.get("admission_author") or task_metadata.get("act_refused"))
    basis = task.get("_project_admission")
    queued = not program and "admitted_dispatch" in task
    deferred_quiz = not program and WAITING_ANSWER_SEQ in task_metadata and (queued or not task.get("_fresh_identity"))
    needs_basis = admitted_folder(basis, pid) is None

    def publish(facts):
        if broadcast is None:
            return
        try:
            broadcast({"type": "direct_turn_bound", "task_id": str(task["id"]),
                       "task_attempt": int(task.get("_attempt") or 1), "facts": facts})
        except Exception as exc:
            if interrupted(exc):
                raise
            if program:
                program_issue(root, task, "broadcast", exc, "bound" if "_project_admission" in facts
                             else "manifest_bound" if "attachments" in facts else "choice_captured")
            elif "_project_admission" in facts:
                log.warning("Failed to publish the committed Project binding of turn %s", task["id"])
            elif "attachments" in facts:  # the turn's work is already staged here: losing the row's retention
                log.warning("Failed to publish the staged manifest of turn %s to its row", task["id"])  # degrades a later wake, never the turn
            else:
                raise

    if staged_manifest:  # The park, the restore and the re-dispatch all rebuild from the row: it learns the
        publish({"attachments": staged_manifest})  # verified manifest of this staging step, not only its draft (#6926).

    # A queued opening can have a frozen basis (even folderless) before it has a binding. A completed
    # move already bound it. A fresh turn beside a resolver still binds in this carrier as usual.
    if pid and (deferred_quiz or needs_basis or queued and not task.get("placement_applied_at")):
        from ouroboros.project_admission import direct_turn_basis, project_admission_view
        from ouroboros.projects_registry import bind_task_to_project

        def bind():
            bind_task_to_project(
                root, task["id"], pid, int(task.get("chat_id") or 0),
                origin=_pool()._origin_from_mapping(task_metadata, absent="mid_task_no_origin"),
                admission_basis=basis, reopen_closed="after_admission" if deferred_quiz else not program,
            )

        if program:
            basis = run_step(root, task, "project_read", lambda: project_admission_view(root, pid, frozen=True),
                             _program_refusal)
            run_step(root, task, "project_bind", bind, _program_refusal)
        else:
            try:
                if needs_basis and not deferred_quiz:
                    basis = (task.get(PREPARE_KEY) or {}).get("project") or direct_turn_basis(root, pid)
                elif (needs_basis or basis.get("frozen") is not True
                      or basis["project"].get("chat_id") != task.get("chat_id")):
                    raise ValueError("No verified Project basis for the saved answer")
                bind()
            except Exception as exc:
                if deferred_quiz:
                    raise ConversationRefusal("update_quiz_project_unavailable",
                        "The saved answer could not start in its original Project. Check its folder, then write your "
                        "current instructions in the chat.") from exc
                _pool()._report_binding_failure(task["id"], pid, exc, path="direct_project_turn")
                basis = None
        if basis is not None:
            task["_project_admission"] = basis
            task.pop("_project_scope_none", None)
            if not deferred_quiz:
                publish({"_project_admission": basis, "project_id": pid})
    if not task.get("text") and not (uploads and failures):
        from ouroboros.chat_uploads import attachment_placeholder
        task["text"] = attachment_placeholder(task.get("image_source_ref") or task.get("image_base64"), task_metadata)
    # The contract must see the wake's disabled tools and mode cap.
    apply_consciousness_authority(task)
    from ouroboros.settings_integrity import record_subagents_admission
    record_subagents_admission(task, root)
    from ouroboros.remote_recipients import STARTED_KEY
    from ouroboros.route_choice import LEAD_KEY, PROCESSING_KEY, capture_lead
    carried = set(task.get("metadata") if isinstance(task.get("metadata"), dict) else ())
    capture_lead(task, root)
    stamped = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    admitted = {key: stamped[key] for key in (LEAD_KEY, PROCESSING_KEY, STARTED_KEY)
                if key not in carried and isinstance(stamped.get(key), dict)}
    if admitted:  # Only choices missing on the seed need a frame for the card and restore, including Default.
        publish(admitted)
    from ouroboros.owner_wait import governing_continuation
    # A cold pause can return the server's pre-staging draft of an answer even after the worker filled its copy.
    # A resumed copy whose row still holds the manifest a previous attempt bound refills the same draft from the
    # re-staged files, so the wake keeps the selection (#6926); a continuation with nothing bound keeps its contract.
    if (isinstance(draft := task.get("task_contract"), dict) and draft.get("source") == "host_draft"
            and not draft.get("attachment_manifest") and not task_metadata.get("continuation")
            and (deferred_quiz and not task.get("_working_recovery")
                 or queued and uploads and not governing_continuation(task)
                 or governing_continuation(task) and retained)):
        task["task_contract"] = task["metadata"]["task_contract"] = {
            **draft, "objective": task.get("objective") or task.get("description") or task["text"],
            "attachment_manifest": task.get("attachments", ()),
        }
    attach_task_contract(task)
    from ouroboros.tool_access_roots import freeze_tool_profile
    freeze_tool_profile(task)
    if wake_cause(task.get("metadata")):
        name_wake_on_admission(root, task, broadcast)
    elif task.get("suggested_name") and broadcast is not None:  # admitted named (a late input's head): born named
        broadcast({"type": "task_named", "task_id": str(task["id"]), "suggested_name": task["suggested_name"]})
    task.pop(PREPARE_KEY, None)
    return task


def attempt_lost(task: Dict[str, Any], error: BaseException) -> bool:
    """Leave a lost memory read to crash recovery until the last attempt, which records its own failure.
    Neither Emergency Stop nor an answer awaiting reconciliation can produce a new exception answer."""
    from ouroboros.working_checkpoint import RegisteredAnswerPending
    from supervisor import workers  # the retry bound recovery itself reads (``worker_health``)

    if isinstance(error, RegisteredAnswerPending) or getattr(error, "stopped", False):
        return True
    return bool(getattr(error, "attempt_lost", False)) and int(task.get("_worker_crashes") or 0) < workers.QUEUE_MAX_RETRIES


def conversation_exception_terminal(agent: Any, task: Dict[str, Any], exc: BaseException, event_queue: Any,
                                    pool_drive_root: Any, *, quiet: bool = False) -> Optional[list]:
    """Record the turn's own failure (owner decision 1A). Leave exact or unreadable pauses to recovery.
    Only the winning deployment hold or exception sends a keyed final. A wake (``quiet``) sends none.
    Return ``task_done`` for an already recorded ending of this attempt, a spent budget or an inline
    failure with no worker to reap. None unwinds the original exception to recovery."""
    from ouroboros.agent_task_pipeline import retained_end_events
    from ouroboros.budget_pause import budget_pause_row, death_returns_to_pause
    from ouroboros.task_carrier import INLINE_EXECUTORS, carrier_executor
    from ouroboros.task_results import load_task_result, task_result_ended
    from ouroboros.terminal_time import (displaced_handoff, ending_attempt, held_result, same_attempt_witness,
                                         source_task_attempt, terminal_time_fact)
    from supervisor.progress_delivery import claim_early_exception_delivery

    task_id = str(task.get("id") or "")
    root = task.get("budget_drive_root") or pool_drive_root
    try:
        pause = budget_pause_row(root, task_id)
        if death_returns_to_pause(pause, int(task.get("_attempt") or 1)):
            return
    except Exception:
        log.warning("Pause evidence of turn %s is unreadable; recovery decides its exception", task_id, exc_info=True)
        return
    if attempt_lost(task, exc):  # its view's job died mid-read: an unrecorded death, the lane readmits it
        return
    before_start = bool(getattr(exc, "before_task_start", False))
    control = str(getattr(exc, "control_reason", "") or "")
    stopped = before_start and control in {"cancelled", "finalize_requested"}
    exhausted = before_start and control == "budget_exhausted"
    from ouroboros.deployment_extensions import HOLD_REASON, hold_text, record_held_task, record_prestart_result

    held = before_start and control == HOLD_REASON  # a required extension this carrier does not run
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    correlation = _host_operation_failure(metadata).get("progress_meta", {})
    origin = {"origin_message_ref": correlation["origin_message_ref"]} if "origin_message_ref" in correlation else {}
    notice: Dict[str, Any] = {}
    attempt = source_task_attempt(task)
    attempt_field = {"task_attempt": attempt} if attempt is not None else {}
    delivery_fields = functools.partial(unregistered_exception_answer, task, will_enqueue=not quiet and event_queue is not None)
    try:
        if stopped or exhausted:
            from ouroboros.consciousness_authority import is_own_clock_wake
            from ouroboros.outcomes import infra_failed_axes
            from ouroboros.owner_continue import TECHNICAL_CANCEL_SOURCES
            from ouroboros.subagents import effort_result_fields
            from ouroboros.task_results import STATUS_CANCELLED, STATUS_FAILED
            from supervisor.queue_timeouts import REASON_ABSOLUTE_CEILING, REASON_DEADLINE
            from supervisor.task_reaper import _stop_detail

            # The selected control's origin as the probe read it, never read again here: an immediate Stop's intent
            # (``cancel_intents.immediate_stop``) or a teardown's control (``owner_stop.host_stop_source``). A
            # Restart's or shutdown's is the host's, never my human's (``task_finalization.ended_by``).
            cancel = getattr(exc, "control_origin", None) if stopped else None
            cancel = dict(cancel) if isinstance(cancel, dict) and cancel.get("source") else {}
            technical = cancel.get("source") in TECHNICAL_CANCEL_SOURCES
            owner_stopped = stopped
            own_stop = exhausted and is_own_clock_wake(metadata)
            stopped = owner_stopped or own_stop
            notice = {} if owner_stopped else budget_spent()
            # A selected finalization's typed cause (``model_wait``): the host's ceiling or deadline is never my human's.
            typed = getattr(exc, "control_cause", "") if control == "finalize_requested" else ""
            typed = typed if typed in (REASON_ABSOLUTE_CEILING, REASON_DEADLINE) else ""
            if typed:
                text, notice = phrase("turn_stopped_before_start", _stop_detail(typed == REASON_ABSOLUTE_CEILING,
                                                                               typed == REASON_DEADLINE))
            elif owner_stopped:  # stopped holds: the owner's own or my clock's
                text, notice = _prestart_stop_notice(technical)
            else:
                text = notice["text"]
            axes = infra_failed_axes(typed or control, lifecycle="cancelled" if stopped else "failed",
                                     review_trigger="before_task_start")
            if own_stop:
                axes = {**axes, "execution": {**axes["execution"], "status": "cancelled"}}
            accepted, stored = record_prestart_result(
                agent.env, task, STATUS_CANCELLED if stopped else STATUS_FAILED, notice.get("record") or text,
                opening=bool(exhausted or typed or technical), reason_code=control, metadata=metadata,
                outcome_axes=axes, **({"terminal_origin": TERMINAL_ORIGIN_HOST_NOTICE} if own_stop else {}),
                **({"cancel_origin": cancel} if cancel else {}),
                **({"admission_author": task["admission_author"]} if task.get("admission_author") else {}),
                **origin, **effort_result_fields(task), **attempt_field, **delivery_fields(text))
        elif held:
            text = hold_text()
            accepted, stored = record_held_task(agent.env.drive_root, task, text, **origin, **delivery_fields(text))
        else:
            from ouroboros.agent import _task_exception_terminal

            notice = exception_notice(exc, "turn")
            text = notice["text"]
            stored = {}
            _, usage, _ = _task_exception_terminal(agent.env, task, exc, agent.env.drive_path("logs"),
                keep_terminal=True, answer_delivery=delivery_fields(text), winner=stored)
            accepted = usage.get("_exception_end")
            if accepted is None:  # A busy writer can still leave a readable, committed answer.
                stored = load_task_result(root, task_id, strict=True, body_only=True) or {}
        # Synthesis can fail after the answer left. Return only the saved end to the slot.
        if not accepted:
            if not (task_result_ended(stored) and not held_result(stored)
                    and attempt is not None and attempt == source_task_attempt(stored, recovered=True)
                    and ending_attempt(task, stored, root) is not None and not displaced_handoff(task, stored, root)
                    and same_attempt_witness(task.get("_execution_owner") or {}, stored.get("execution_owner") or {})
                    and terminal_time_fact(stored)["source"] == "executor_terminal"):
                return
            ended = retained_end_events(agent.env, task, stored) or None
            if before_start or not claim_early_exception_delivery(
                    root, agent.env.drive_root, task, stored, event_queue, delivery_fields(text), quiet=quiet):
                return ended
        else:
            ended = (retained_end_events(agent.env, task, stored)
                     if exhausted or carrier_executor(task) in INLINE_EXECUTORS else None)
    except Exception:
        log.warning("Terminal of turn %s was not recorded", task_id, exc_info=True)
        return
    if quiet:  # a wake's failure is the clock's and the supervisor's to report, never a chat final
        return ended
    try:  # the owner reads the failure once, keyed to the turn: the carrier's frame, the supervisor's send
        final = {"type": "send_message", "task_id": task_id, "chat_id": int(task.get("chat_id") or 0),
                 "text": text, "role": "system", "ts": utc_now_iso(),
                 "system_type": "task_not_started" if stopped or exhausted or held else "task_error",
                 "progress_meta": _exception_reply_meta(correlation, metadata, notice, stopped),
                 **_in_app(task.get("admission_author"))}
        if task_id and final["chat_id"]:  # one named owner reply: owe before put, even if registration is refused
            final["terminal_origin"] = TERMINAL_ORIGIN_HOST_NOTICE
            final.update(attempt_field)
            register_final_answer_owed(task, final, env_drive_root=pool_drive_root)
        event_queue.put(final)
    except Exception:
        log.debug("keyed final of turn %s failed", task_id, exc_info=True)
    return ended


def refusal_terminal(agent: Any, task: Dict[str, Any], refusal: ConversationRefusal, event_queue: Any) -> list:
    """Deliver the carrier's own terminal notice without starting model work."""
    from ouroboros.agent_task_pipeline import emit_task_results

    events: list = []
    emit_task_results(
        agent.env, agent.memory, agent.llm, events, task, refusal.owner_text, dict(refusal.usage),
        {"reasoning_notes": [], "tool_calls": []},
        getattr(agent, "_task_started_ts", None) or time.time(), agent.env.drive_path("logs"),
        ctx=getattr(agent.tools, "_ctx", None), event_queue=event_queue)
    return events


class TurnPhaseFrames:
    """The one producer of a task's start phases for the census: its execution (``TurnExecution``) observes the
    task's own frames, and each phase it newly passes leaves as a ``direct_turn_phase`` frame naming its attempt and
    execution, and the worker slot carrying it, which ``conversation_lane.handle_direct_turn_phase`` lands on the
    RUNNING row that slot holds. A conversation turn's carrier (``CarrierTurn``) and a pooled task's endpoint
    (``pooled_turn_phases``) both publish through it. On macOS its first frame from ``requested`` on (a Main call or a
    review lease) carries this process's size, measured after that phase (``conversation_lane.loaded_rss``)."""

    def __init__(self, task_id: str, attempt: int, execution: Any, out_q: Any, worker_id: Any = None,
                 phase_generation: str = "") -> None:
        self.task_id, self.attempt, self.execution, self._out_q = task_id, attempt, execution, out_q
        self.worker_id = worker_id
        self.phase_generation = str(phase_generation or "")
        self.sized = False  # whether this execution's loaded size (``publish``) was sent

    def observe(self, kind: str, data: Dict[str, Any]) -> None:
        before = self.execution.phase
        self.execution.observe(kind, data)
        if self.execution.phase != before:
            self.publish()

    def publish(self) -> None:
        """The execution's current phase as one frame (each new phase, and a pooled task's first fact)."""
        frame = {"type": "direct_turn_phase", "task_id": self.task_id, "task_attempt": self.attempt,
                 "execution_id": self.execution.execution_id, "phase": self.execution.phase}
        if self.worker_id is not None:
            frame["worker_id"] = self.worker_id
        if self.phase_generation:
            frame["phase_generation"] = self.phase_generation
        from supervisor.conversation_lane import loaded_rss

        if not self.sized and (sample := loaded_rss(self.execution.phase)):  # once, at its first phase that qualifies
            self.sized, frame["_carrier_rss"] = True, sample
        try:
            self._out_q.put(frame)
        except Exception:
            log.debug("direct_turn_phase frame failed for %s", self.task_id, exc_info=True)


def pooled_turn_phases(task: Dict[str, Any], out_q: Any, worker_id: Any = None) -> TurnPhaseFrames:
    """A pooled task's start phases (#2862), so its Project card says Preparing with its step until its first Main
    call starts, as a carried turn's does. An inline executor's entry keeps its one execution (as ``CarrierTurn``);
    any other gets one that only observes, never a direct turn's receipt, liveness entry or dispatch fact. Its
    first frame (``started``) leaves at once: the slot's row says Preparing from its start, and this execution,
    not a late frame of an earlier one, owns the row before any other frame of its own. A body the Presence carrier
    runs (``worker_process._run_task_body``) has no such frame: it re-admits from durable facts before any agent
    exists, so a refused or unreadable turn claims no phase and its first frame is its own first context or model
    fact (its phase generation, not that frame, fences an earlier execution)."""
    from supervisor.active_activity import TurnExecution, get_direct_activity_registry

    task_id = str(task.get("id") or "")
    entry = get_direct_activity_registry().get(task_id)
    execution = entry.execution if entry is not None and entry.execution is not None else None
    if execution is None:
        execution = TurnExecution(int(task.get("chat_id") or 0), task_id=task_id)
        execution.advance("started")
    frames = TurnPhaseFrames(task_id, int(task.get("_attempt") or 1), execution, out_q, worker_id,
                             task.get("_phase_generation", ""))
    if not (task.get("_presence_run") or task.get("_presence_turn")):
        frames.publish()
    return frames


class CarrierTurn:
    """A conversation turn's execution facts inside its carrier: the receipt (``TurnExecution``)
    seeded from the admission's wall clock, the endpoint hooks (the Stop marker, the namer, the
    frame observer whose start phases ``TurnPhaseFrames`` publishes), the thread's store meter and
    an owner turn's intake fact, held from the take to the end."""

    def __init__(self, task: Dict[str, Any], drive_root: Any, out_q: Any, worker_id: Any = None) -> None:
        from ouroboros.owner_wait import governing_continuation
        from supervisor.active_activity import TurnExecution, get_direct_activity_registry
        from supervisor.conversation_lane import PREPARE_KEY

        facts = task.get(PREPARE_KEY) if isinstance(task.get(PREPARE_KEY), dict) else {}
        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        self.task_id, self.drive_root, self._out_q = str(task.get("id") or ""), drive_root, out_q
        self.attempt = int(task.get("_attempt") or 1)
        self.execution = TurnExecution(int(task.get("chat_id") or 0), str(facts.get("client_message_id") or ""),
                                       task_id=self.task_id, owner_turn=bool(facts.get("reply_expected")))
        entry = get_direct_activity_registry().get(self.task_id)  # an inline executor: this process's own entry
        if entry is not None and entry.execution is not None:
            self.execution = entry.execution  # one execution per turn; the liveness read sees the body's phases
        self.execution.accepted_at = str((task.get("origin_message_ref") or {}).get("ts") or "")
        self.execution.resumed = governing_continuation(task)  # its wait starts where this carrier takes it
        self.execution.census = dict(facts.get("census") or {})
        self.execution.worker_id = worker_id
        admitted_at = 0.0 if self.execution.resumed else float(facts.get("admitted_at") or 0.0)
        if admitted_at:
            # The owner's wait is measured from the admission's wall clock: the dispatch wait
            # the carrier never saw is part of it, so the first marks are placed back there.
            offset = max(0.0, time.time() - admitted_at)
            then = time.monotonic() - offset
            self.execution.entered_at = admitted_at
            self.execution.marks = [("accepted", then), ("admitted", then)]
        self.execution.advance("started")
        from supervisor.active_activity import carry_turn_execution

        carry_turn_execution(self.task_id, self.execution)  # the turn's own wait fact reads it in this carrier
        self._phases = TurnPhaseFrames(self.task_id, self.attempt, self.execution, out_q, worker_id,
                                       task.get("_phase_generation", ""))
        self.quiet = bool(facts.get("quiet"))
        self.initiator = str(metadata.get("initiator") or "")
        self.intake = open_owner_intake(task, drive_root)  # the host's fact becomes this carrier's, whatever follows
        self._namer = None
        if (not task.get("project_id") and not wake_cause(metadata) and not task.get("_presence_turn")
                and not (task.get("admission_author") or {}).get("late_report_ref")):
            from ouroboros.project_naming import spawn_turn_namer
            from ouroboros.route_choice import task_lead

            naming = _late_input_naming(drive_root, task)  # a late input's head: what it answers, never its frame
            if naming is None or naming[1]:  # an authored title needs no namer; Light's failure keeps a standing name
                self._namer = lambda: spawn_turn_namer(  # noqa: E731
                    drive_root, self.task_id, naming[1] if naming else str(task.get("text") or ""),
                    broadcast=lambda msg: out_q.put(dict(msg)), fallback_candidates=(task.get("suggested_name") or "",),
                    turn_lead=task_lead(task.get("metadata")),  # at first work: the carrier's first step may stamp it
                )

    def observe(self, kind: str, data: Dict[str, Any]) -> None:
        self._phases.observe(kind, data)

    def hooks(self) -> Dict[str, Any]:
        return {"initiator": self.initiator, "on_first_work": self._namer, "on_frame": self.observe}

    def ended(self) -> None:
        """The turn left this carrier: an owner turn that never dispatched records its receipt here."""
        from supervisor.active_activity import carry_turn_execution, record_direct_turn

        carry_turn_execution(self.task_id, None)
        if self.intake:  # however the body ended, no later arrival is accepted for it
            close_owner_intake({"id": self.task_id, "_attempt": self.attempt}, self.drive_root)
        self._namer = None  # the namer's closure holds the whole task: nothing of the turn's input stays reachable
        self.execution.ended_at = time.monotonic()
        if self.execution.owner_turn and self.execution.phase != "dispatched":
            try:
                record_direct_turn(self.execution.receipt(), drive_root=self.drive_root)
            except Exception:
                log.debug("direct_turn receipt failed for %s", self.task_id, exc_info=True)


def _host_operation_failure(metadata: Optional[dict], *, status: str = "failed") -> dict:
    """A refusal's correlation: the owner submission it answers (only that ``Sending...`` settles) and, for the
    host's preaccepted skill messages, their correlation with the reply's ``status`` (empty: an acknowledgement)."""
    meta = metadata or {}
    source = meta.get("origin_message_ref") if meta.get("_host_operation") else None
    return host_operation_reply_kwargs(source, status, str(meta.get("client_message_id") or ""),
                                       meta.get("exact_reply_transport"))  # chat_references.TURN_ADDRESS


def _restart_intake_refusal(metadata: Optional[dict]) -> tuple[str, dict]:
    text, said = phrase("restart_intake_closed", "Restart intake is closed. This turn was not accepted; send it after Restart.")
    return text, carried(_host_operation_failure(metadata), said)


def _prestart_stop_notice(technical: bool) -> tuple[str, dict]:
    text, said = phrase("turn_stopped_before_start",
                        "A restart or shutdown stopped this chat turn before it started; no work was done." if technical else
                        "The owner stopped this chat turn before it started; no work was done.")
    return f"⏹ {text}", said


def _exception_reply_meta(correlation, metadata, notice, stopped):
    progress_meta = {"task_terminal_status": "cancelled" if stopped else "failed"}
    if "origin_message_ref" in correlation:  # an explicit key: the outbound contract scan vouches for the set
        progress_meta["origin_message_ref"] = correlation["origin_message_ref"]
    if "transport" in correlation:
        progress_meta["transport"] = correlation["transport"]
    if metadata.get("initiator"):
        progress_meta["initiator"] = str(metadata["initiator"])
    if notice.get("notice"):  # its step and raw error beside the phrase (DESIGN principle 7)
        progress_meta["notice"] = notice["notice"]
    return progress_meta


def _rejected_rows(manifest: Any) -> list:
    """The rejected declarations of one staging manifest."""
    return [row for row in (manifest or []) if isinstance(row, dict) and row.get("status") == "rejected"]


def _record_attachment_rejections(
    task: Dict[str, Any], chat_id: int, metadata: Optional[dict], manifest: Any, *, started: bool,
) -> None:
    """One failure-only diagnostic row: the per-file reasons the owner's chat no longer carries."""
    rows = [{key: row.get(key) for key in ("ordinal", "label", "status", "reason", "rule") if row.get(key) is not None}
            for row in _rejected_rows(manifest)]
    try:
        append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(), "type": "attachments_rejected", "task_id": str(task.get("id") or ""),
            "chat_id": int(chat_id or 0), "started": started,
            "origin_message_ref": (metadata or {}).get("origin_message_ref"), "rejected": rows,
        })
    except Exception:
        log.debug("attachments_rejected row failed", exc_info=True)


def _announce_turn_start(admitted: Dict[str, Any], *, phase: str = "thinking") -> None:
    """Hand Sending to the addressed census (2A); an unassigned turn is preparing."""
    try:
        from supervisor.message_bus import get_bridge

        get_bridge().send_chat_action(
            int(admitted["chat_id"] or 0), "typing", activity_id=str(admitted["task"]["id"]),
            client_message_id=admitted["client_msg_id"], phase=phase, kind=admitted["kind"],
        )
    except Exception:
        log.debug("Direct-turn start typing announce failed", exc_info=True)


def _defer_chat_for_restart(task: dict, chat_id: int, metadata: Optional[dict], update: Optional[str] = None) -> None:
    """Use the ordinary durable queue, carrying the same input and attachment sources. ``update``: the managed update
    these words wait for, by its return id (its receipt then names this row too), or "" when it returns nothing.

    The seed carries the turn's preparation obligation (``PREPARE_KEY``, kept by the saved queue across the
    Restart): the worker that runs it after Restart takes the conversation's first step (attachments, Project
    binding, contract) as a carrier would, never the server."""
    from supervisor import queue
    from supervisor.active_activity import reply_expected
    from supervisor.conversation_lane import stamp_conversation_seed

    task["drive_root"] = str(_pool().DRIVE_ROOT)
    stamp_conversation_seed(task, str((metadata or {}).get("client_message_id") or ""), quiet=False, census={},
                            reply_expected=reply_expected({"metadata": metadata or {}}))
    admitted = queue.enqueue_with_admission_receipt(task, durable=True, **({"update_return_id": update} if update else {}))
    blocked = (admitted or {}).get("_admission_blocked") or ""
    unknown = str((admitted or {}).get("_admission_uncertain") or "")
    in_app = _in_app(task.get("admission_author"))
    if blocked and not unknown:
        _pool().send_with_budget(chat_id, fixed_source("turn_not_accepted"), role="system", system_type="task_not_started",
                                 **in_app, **with_notice(_host_operation_failure(metadata), "turn_not_accepted",
                                                         step="send_after_restart", details=blocked))
        return
    ack = _host_operation_failure(metadata, status="")
    if unknown:  # neither saved nor refused as far as the host can tell: its id in words (Telegram has no Details)
        said = "Could not confirm that this turn was saved for after Restart (task {task_id})."
        values = {"task_id": task["id"]}
        notice = with_notice(ack, "restart_turn_save_unconfirmed", details=unknown, template=said, values=values)
        _pool().send_with_budget(chat_id, said.format(**values), task_id=str(task["id"]), role="system",
                                 system_type="task_start_unconfirmed", **in_app, **notice)
        return
    if update:  # the update's own list may already be taken: the same receipt gets this one row more
        from supervisor.restart_retention import prepare_restart_returns

        try:
            prepare_restart_returns(_pool().DRIVE_ROOT, {}, [admitted], transaction_id=update, extension_only=True)
        except Exception:  # the row is accepted all the same: a boot its update did not name it to holds it for Resume
            log.warning("Turn %s is saved, but its update's return did not name it", task["id"], exc_info=True)
    text, said = (phrase("turn_saved_for_restart", "Saved for execution after Restart.") if update is None else
                  phrase("turn_saved_for_update", "Your message is saved. It starts by itself when the update ends or "
                         "after a Restart. If its card shows Resume, press it."))
    _pool().send_with_budget(chat_id, text, **in_app, **carried(ack, said), role="system", system_type="restart_notice")


def _report_direct_chat_error(admitted: Dict[str, Any], e: BaseException, *, inline_start_withdrawn: bool = False) -> None:
    """Record a direct-turn failure and conclude the turn in the chat."""
    import traceback
    from supervisor.conversation_lane import ConversationAdmissionUnconfirmed
    task, chat_id = admitted["task"], admitted["chat_id"]
    client_msg_id, task_metadata = admitted["client_msg_id"], admitted.get("task_metadata")
    if admitted.get("realtime_turn") is not None:
        from supervisor.inline_carrier import _close_failed_call, _report_call_context_refusal

        refusal = _close_failed_call(admitted, e)
        if refusal is not None:
            _report_call_context_refusal(admitted, e, refusal)
            return
    stopped = (getattr(e, "before_task_start", False)
               and getattr(e, "control_reason", "") in {"cancelled", "finalize_requested"})
    exhausted = getattr(e, "before_task_start", False) and getattr(e, "control_reason", "") == "budget_exhausted"
    refused = isinstance(e, ConversationAdmissionUnconfirmed)
    before_start_reply = refused or inline_start_withdrawn
    if stopped:
        err_msg, notice = _prestart_stop_notice(False)
    elif inline_start_withdrawn:
        err_msg, notice = phrase("conversation_executor_not_started", "The conversation executor could not start. Please try again.")
    elif refused:
        err_msg, notice = str(e), e.notice
    else:
        notice = budget_spent() if exhausted else exception_notice(e, "turn")
        err_msg = notice["text"]
    append_jsonl(
        _pool().DRIVE_ROOT / "logs" / "supervisor.jsonl",
        {
            "ts": utc_now_iso(),
            "type": "direct_chat_stopped" if stopped else "direct_chat_error",
            "task_id": str(task.get("id") or ""),
            "chat_id": int(chat_id or 0),
            **error_fields(e, traceback.format_exc()),
        },
    )
    if admitted.get("activity") is not None:
        admitted["activity"].reply_handed_off = True  # this failure IS the turn's reply
    try:
        # Key the error final with the turn's activity id so the client
        # concludes exactly this turn (active set, 4A) instead of leaving
        # its `Sending.../Thinking...` state to an unkeyed sweep. If the
        # failure happened before the start announce was broadcast, announce
        # it first: the receipt's census read settles the linked `Sending...`
        # and the keyed final right after concludes the turn's census row.
        failed_task_id = str(task.get("id") or "") if isinstance(task, dict) else ""
        in_app = _in_app(task.get("admission_author")) if failed_task_id else {}
        if failed_task_id and client_msg_id and not in_app:  # an agent's note left no `Sending...` to settle
            _announce_turn_start({**admitted, "kind": admitted.get("kind") or "direct_chat"},
                                 phase="preparing" if before_start_reply else "thinking")
        # The keyed final concludes its own turn and linked Sending; it keeps only the host-operation source.
        correlation = _host_operation_failure(task_metadata).get("progress_meta", {})
        _pool().send_with_budget(
            chat_id,
            err_msg,
            task_id=failed_task_id,
            progress_meta=_exception_reply_meta(correlation, task_metadata or {}, notice, stopped),
            role="system",
            system_type="task_not_started" if stopped or exhausted or before_start_reply else "task_error", **in_app)
    except Exception:
        log.debug("Suppressed exception", exc_info=True)


# ---------------------------------------------------------------------------
# resume after a planned restart
# ---------------------------------------------------------------------------

def conversation_turn_live() -> bool:
    """Whether any owner conversation is live (``live_turn_count``): a correspondent's Presence turn is not one."""
    from supervisor import queue
    from supervisor.conversation_lane import live_turn_count

    with queue._queue_lock:
        return live_turn_count() > 0


def _remote_after_panic(root, identity) -> None:
    """Send best-effort model-operation cancels after the receipt, off the boot path. No local forward cleanup."""
    import threading

    def run() -> None:
        try:
            from ouroboros.remote_stops import cancel_open_model_operations

            cancel_open_model_operations(root, panic_identity=identity)
        except Exception:
            log.warning("Remote model cancels after Panic did not complete", exc_info=True)

    threading.Thread(target=run, name="remote-after-panic", daemon=True).start()


def _unemptied_input(root, received: dict, *, receiving: bool = False):
    """What the input's name holds when ``extinguish_input`` did not leave it empty of the received input
    ``received`` (#5015): ``{}`` when it is still that very file (another link, no file identity, not writable: one
    error names it to remove) or no input at all, so this start goes on; a different input, a new Panic, to hold by;
    ``None`` when it cannot be read, so nothing resumes. ``receiving``: the start that took the receipt, which holds
    its work whatever the name holds."""
    from ouroboros.installation_stop import panic_input, panic_input_path

    try:
        named = panic_input(root)
    except OSError:
        log.error("Panic input unreadable after its receipt; it is kept and nothing resumes.", exc_info=True)
        return None
    if named == received:
        log.error("Received Panic input %s cannot be emptied, so it stays: remove it.%s", panic_input_path(root),
                  "" if receiving else " This start goes on.")
    elif named:
        log.error("Panic input %s changed after its receipt: a new Panic stands.", panic_input_path(root))
    return {} if named == received else named


def auto_resume_after_restart() -> None:
    """Once controls and holds are durable, consume only the owner restart this queue restore applied, including a
    legacy input translated here. An unapplied owner restart still holds every resume (#5136)."""
    try:
        from ouroboros.delegate_recovery import (consume_owner_restart, import_legacy_restart, owner_restart_held,
                                                 pending_owner_restart)
        from ouroboros.installation_stop import PANIC_RECEIPT, extinguish_input, held_input, panic_input, panic_received
        from supervisor.evolution_lifecycle import take_package_restart
        from supervisor.queue import publish_queue_snapshot
        root = _pool().DRIVE_ROOT
        planned = take_package_restart(root)
        try:
            identity = panic_input(root)
        except OSError:  # never a receipt, an emptying or an automatic resume over an input it cannot read (#5015)
            log.error("Panic input unreadable at this start; it is kept and nothing resumes.", exc_info=True)
            return
        if identity and panic_received(root, identity):  # the start that took the receipt made its holds durable
            # Received: this start goes on as with none, its restart and recovery steps included; an input that took
            # the name since, or one it cannot read, still holds it (#5015).
            identity = {} if extinguish_input(root, identity) else _unemptied_input(root, identity)
            if identity is None:
                return
        if identity:
            from ouroboros.server_control import panic_termination_requested

            if panic_termination_requested():  # this process's own Panic: its stop saves its controls (#5015)
                log.warning("Panic arrived during this start; the next start receives it.")
                return
            if publish_queue_snapshot(reason="panic_holds") is not True:  # barrier (LB)
                log.error("Panic holds are not durable; its input is kept.")
                return
            from ouroboros.server_control import PANIC_CONTROL_KEYS, _panic_controls
            from supervisor.state import update_state

            update_state(_panic_controls, confirm=PANIC_CONTROL_KEYS)
            from ouroboros import remote_stops

            remote = remote_stops.remote_configured(root)  # no connection and no recorded remote work: nothing remote waited on
            if remote:
                try:  # a launcher's Panic never ran the server's remote step: the owed stops are durable first
                    from ouroboros.remote_stops import record_owed_stops

                    record_owed_stops(root)
                except Exception:
                    log.error("Panic's owed remote stops are not durable; its input is kept.", exc_info=True)
                    return
            if (held := held_input(root)) != identity:
                # The receipt names only the input this start's queue restore held work by. One written after
                # that restore, or met by none that held work (it failed, its snapshot was unreadable, or work was
                # already pending), waits for the next start's restore (#5015). Both identities: a network or FUSE
                # mount that changes a file's times shows here.
                log.warning("Panic input %s was not held by this start's restore (held: %s); the next start "
                            "receives it.", identity, held)
                return
            update_state(lambda state: state.update({PANIC_RECEIPT: identity}), confirm=(PANIC_RECEIPT,))
            if remote:
                _remote_after_panic(root, identity)
            if not extinguish_input(root, identity):
                _unemptied_input(root, identity, receiving=True)  # named once; a newer input holds the next start
            return
        # A restart receipt, including a failed read or write, cannot stand before Panic's independent receipt.
        unread, restart = import_legacy_restart(root), owner_restart_held(root)
        if restart.get("old_input") and not unread:
            translated = pending_owner_restart(root)
            if translated.get("generation") == "legacy":
                restart = owner_restart_held(root, translated)
        if restart.get("transaction_id"):
            if publish_queue_snapshot(reason="owner_restart_holds") is not True:  # barrier (LB)
                log.error("Owner restart holds are not durable; its door is kept.")
                return
            from supervisor.followup_policy import record_restart, restart_schedule_transaction
            with restart_schedule_transaction(root):
                record_restart(root)
                consume_owner_restart(root, restart)
        if unread:  # it may hold an owner's restart without resuming (#5015)
            log.error("An old %s input was unreadable at this start; nothing resumes.", unread)
        if restart or unread or pending_owner_restart(root):
            return

        from supervisor.state import control_value

        chat_known, chat_id = control_value(_pool().load_state(), "owner_chat_id")
        if not chat_known or chat_id in (None, "", 0):
            return  # an autonomous resume turn needs a KNOWN owner chat (#1307)
        from ouroboros.server_process import core_loss_recovery_turn

        if core_loss_recovery_turn(root, int(chat_id), _pool().PENDING, admit=handle_chat_direct,
                                   live=conversation_turn_live, gate=owner_conversation_gate_open):
            return  # a Fault boot: its one recovery turn, or the previous one still open, is the resume (owner 2A)

        if planned is None:  # only a checkout verifies a change of its code
            planned = (root / "state" / "pending_restart_verify.json").exists()
        if not planned:
            return

        if not conversation_turn_live() and owner_conversation_gate_open():  # no one typed it: never saved as my human's
            from ouroboros.places import paused_places_sentence

            # The admission is short (the body runs in a carrier): no thread of its own.
            meta = handle_chat_direct(
                int(chat_id),
                "\n".join(filter(None, (
                    "[auto-resume after restart] Continue your work. Read scratchpad and identity — they contain context of what you were doing.",
                    paused_places_sentence(_pool().DRIVE_ROOT)))),
                None,
            )
            append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {
                "ts": utc_now_iso(),
                "type": "auto_resume_triggered",
                "trigger": "planned_restart",
                "task_id": str(((meta or {}).get("task") or {}).get("id") or ""),
            })
    except Exception as e:
        append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(),
            "type": "auto_resume_error",
            **error_fields(e),
        })


# The inline executors' Stop (``inline_carrier``) stays importable here for its custody callers.
from supervisor.inline_carrier import (  # noqa: E402, F401 -- intentional public re-exports
    DIRECT_TURN_STOP_ENDED, DIRECT_TURN_STOP_GONE, DIRECT_TURN_STOP_LIVE, stop_direct_chat_turn,
)
