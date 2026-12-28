"""What a running worker reports about itself, and what the host does with it.

Heartbeats and dispatch resolution keep the liveness rails honest, metrics and
forwarded log lines reach the owner's panel, the acceptance fence is
acknowledged back to the worker, a bounded external-wait lease spares the
idle rail alone, and a translation-memory write reaches the open windows.
"""

from __future__ import annotations

import logging
import pathlib
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict
from ouroboros.cost_projection import LIVE_ROOT_COSTS
from ouroboros.deadline_utils import activity_now
from ouroboros.terminal_time import captured_task_attempt
from ouroboros.utils import atomic_write_json, utc_now_iso
from ouroboros.outcomes import normalize_outcome_axes
from supervisor.event_observation import HOST_NARRATION, source_epoch as _source_epoch
from supervisor.log_addressing import bound_project_chat_id as _bound_project_chat_id

log = logging.getLogger(__name__)


from supervisor.log_addressing import address_ctx_event as _address_ctx

# The loop, telemetry and warm-return lane publish to the same RUNNING rows. Only the in-memory stamps share this lock.
_ACTIVITY_LOCK = threading.Lock()


def _matches_activity_attempt(evt: Dict[str, Any], meta: Dict[str, Any]) -> bool:
    supplied = evt.get("task_attempt")
    if supplied in (None, ""):
        return True  # legacy frame: the source clock still bounds it
    task = meta.get("task")
    current = captured_task_attempt(task if isinstance(task, dict) else {}, meta.get("attempt"))
    return current is not None and str(supplied) == str(current)


def _activity_source_time(evt: Dict[str, Any], meta: Dict[str, Any], now: float) -> float | None:
    """Source-clock bounds for a beat or pending progress whose attempt already matched."""
    spoken = _source_epoch(evt.get("ts"))
    started = _source_epoch(meta.get("started_at")) or 0.0
    if started > now and evt.get("task_attempt") not in (None, ""):
        started = 0.0  # after rollback, the explicit physical attempt still identifies its producer
    return spoken if spoken is not None and 0 < spoken <= now and started <= spoken else None


def note_progress(evt: Dict[str, Any], meta: Dict[str, Any], *, now: float | None = None,
                  clock: Callable[[], float] | None = None) -> float | None:
    """Date a RUNNING row by its source time, bounded by its usable start and current clock.

    Missing or future time, or a mismatched attempt, leaves the row untouched. The update is in-place so a cancelled row
    cannot be reinserted. Sample the clock with the read/write: a concurrent valid stamp must not look like
    a future one just because its producer acquired the lock first. After a rollback, only valid source time
    displaces the now-future watermark.
    """
    if not isinstance(meta, dict) or not _matches_activity_attempt(evt, meta):
        return None
    source = _source_epoch(evt.get("ts"))
    if source is None or source <= 0:
        return None
    with _ACTIVITY_LOCK:
        now = activity_now(clock or time.time) if now is None else now
        if source > now:
            return None  # a delayed frame from before a wall-clock rollback must not become fresh work
        started = _source_epoch(meta.get("started_at")) or 0.0
        previous = _source_epoch(meta.get("last_progress_at"))
        stamp = max(source, started if started <= now else 0.0)
        if previous is not None and stamp <= previous <= now:
            return previous
        meta["last_progress_at"] = stamp
        return stamp


def _stamp_root_progress(evt: dict, meta: dict, *, direct: bool) -> None:
    """Keep a proved root's controls and, on its own direct narration only, its authorship."""
    meta["cancelable"] = True
    if (direct and meta.get("narration") is True and evt.get("role") != "system" and not evt.get(HOST_NARRATION)
            and not any(meta.get(key) for key in ("delegation_role", "subagent_task_id", "parent_task_id"))):
        meta["delegation_role"] = "root"


def message_sender_facts(evt: dict, running: Any) -> tuple[dict, dict | None]:
    """The producer's lineage, source clock and card action facts before routing a send."""
    from ouroboros.subagent_messages import subagent_message_meta

    task_id = str(evt.get("task_id") or "")
    fields = evt.get("progress_meta")
    fields = fields if isinstance(fields, dict) else None
    active = running.get(task_id) if task_id and isinstance(running, dict) else None
    task = active.get("task") if isinstance(active, dict) else None
    task = task if isinstance(task, dict) else {}
    if child := subagent_message_meta(task, task_id=task_id):
        fields = {**child, **(fields or {})}
    if not evt.get("is_progress"):
        return task, fields

    fields = dict(fields or {})
    if type(attempt := evt.get("task_attempt")) is int and attempt >= 0:
        fields["task_attempt"] = attempt  # the physical producer's stamp, not the current RUNNING attempt
    if evt.get("_is_direct_chat") is True:
        fields["_is_direct_chat"] = True
    for key in ("root_task_id", "parent_task_id", "subagent_task_id", "delegation_role"):
        if not fields.get(key) and (value := evt.get(key) or task.get(key)):
            fields[key] = str(value)
    if isinstance(active, dict):
        if not evt.get(HOST_NARRATION):
            note_progress(evt, active)  # #5612's single attempt/source-clock rule; never date liveness from receipt time
        try:
            from ouroboros.task_results import resolve_task_lineage

            lineage = resolve_task_lineage(task_id, **{key: task.get(key) for key in (
                "metadata", "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")})
            if lineage["is_root_task"]:
                _stamp_root_progress(evt, fields, direct=fields.get("_is_direct_chat") is True or task.get("_is_direct_chat") is True)
        except Exception:
            log.debug("cancelable lineage resolution failed for %s", task_id, exc_info=True)
    elif task_id and isinstance(running, dict):
        from supervisor import workers

        if workers.direct_chat_turn(task_id) is not None:
            _stamp_root_progress(evt, fields, direct=True)
    return task, fields


def pending_heartbeat_rows(ctx: Any) -> list | tuple:
    """Observe the existing bus outside Q. An unavailable bus or index yields no liveness evidence."""
    from supervisor import workers

    try:
        bus = getattr(ctx, "EVENT_Q", None) or workers.get_event_q(create=False)
        rows = bus.pending_heartbeats()
    except Exception:
        log.debug("Queued heartbeats are unobservable; restart reads RUNNING alone", exc_info=True)
        return []
    return rows if isinstance(rows, (list, tuple)) else []


def fresh_pending_activity(rows: list | tuple, now: float, max_age: float, running: Dict[str, Any]) -> set[str]:
    """Select fresh observations of the current RUNNING attempts, without dating the rows."""
    fresh: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        task_id = str(row.get("task_id") or "")
        meta = running.get(task_id) if task_id else None
        if not isinstance(meta, dict) or not _matches_activity_attempt(row, meta):
            continue
        spoken = _activity_source_time(row, meta, now)
        if spoken is not None and now - spoken < max_age:
            fresh.add(task_id)
    return fresh


pending_fresh_heartbeats = fresh_pending_activity  # Restart's existing reader name


def _handle_task_heartbeat(evt: Dict[str, Any], ctx: Any) -> None:
    """Liveness stamp and live frame for one running task; a no-op once it left RUNNING.

    Reads no store but its room rule's bindings revision, once (cost law L4, ``store_bindings.one_read``):
    ``last_heartbeat_at`` advances to the beat's own source time, except that a clock rollback
    makes a now-future stamp unusable. Draining an older beat cannot move a valid stamp back. A root's cost
    figure is the one ``LIVE_ROOT_COSTS`` holds, read again only when the root's money moved.
    Mutates the RUNNING entry IN PLACE (the ``_handle_llm_usage`` rule): a write-back would
    resurrect a task a cross-thread cancel popped between the get and the write.
    """
    from ouroboros.store_bindings import one_read

    with one_read():
        _beat(evt, ctx)


def _beat(evt: Dict[str, Any], ctx: Any) -> None:
    task_id = str(evt.get("task_id") or "")
    if task_id and task_id in ctx.RUNNING:
        meta = ctx.RUNNING.get(task_id)
        if not isinstance(meta, dict) or not _matches_activity_attempt(evt, meta):
            return
        phase = str(evt.get("phase") or "")
        with _ACTIVITY_LOCK:
            now = activity_now(time.time)
            spoken = _activity_source_time(evt, meta, now)
            prior = _source_epoch(meta.get("last_heartbeat_at")) or 0.0
            newest = spoken is not None and (prior > now or spoken > prior)
            if newest:
                meta["last_heartbeat_at"] = spoken
                if phase:
                    meta["heartbeat_phase"] = phase
        size = evt.get("_carrier_rss")  # the worker's own size: the lane's vitals and memory admission's sizes
        if size:
            from supervisor.conversation_lane import note_carrier_rss

            if isinstance(size, dict) and "pid" in size:  # macOS sizes also arrive behind liveness
                from supervisor.queue import _queue_lock

                with _queue_lock:  # resolve the physical handoff and record the reading together
                    current = ctx.RUNNING.get(task_id)
                    if current is meta:
                        slot = getattr(ctx, "WORKERS", {}).get(current.get("worker_id"))
                        note_carrier_rss(slot, size, task_id, spoken, current.get("phase_generation"))
            elif newest:
                note_carrier_rss(getattr(ctx, "WORKERS", {}).get(meta.get("worker_id")), size, task_id, spoken)
        # A PID/handoff-bound macOS sample has its own monotonic clock; it can size the worker without dating its life.
        if spoken is None:
            return
        task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
        started_at = float(meta.get("started_at") or 0.0)
        runtime_sec = round(max(0.0, time.time() - started_at), 1) if started_at > 0 else None
        from supervisor.task_model_wait import quota_waited_seconds

        quota_wait_sec = quota_waited_seconds(meta, time.time())
        # Stamp the project thread so the live heartbeat routes to the project
        # panel (and not default-to-main); post-hoc bound tasks fall back to the
        # binding. Heartbeats themselves carry no chat_id from the worker. A
        # post-hoc bound task keeps its original (main) chat_id, so the binding
        # must take PRECEDENCE (same order as _handle_send_message/_handle_log_event).
        try:
            _hb_chat_id = _bound_project_chat_id(ctx, task_id, task.get("parent_task_id"), task.get("root_task_id")) or int(task.get("chat_id") or 0)
        except (TypeError, ValueError):
            _hb_chat_id = 0
        cost_fields = LIVE_ROOT_COSTS.fields(ctx.DRIVE_ROOT, task_id, task, evt)
        try:
            ctx.bridge.push_log({
                "ts": (evt["ts"] if isinstance(evt["ts"], str)  # live log readers parse ISO, never epoch seconds
                       else datetime.fromtimestamp(spoken, timezone.utc).isoformat()),
                "type": "task_heartbeat",
                "task_id": task_id,
                "task_type": task.get("type"),
                "chat_id": _hb_chat_id,
                "phase": phase or meta.get("heartbeat_phase") or "running",
                "runtime_sec": runtime_sec,
                "execution_sec": max(0.0, runtime_sec - quota_wait_sec) if runtime_sec is not None else None,
                "quota_wait_sec": quota_wait_sec,
                **({"model_waits": task["model_waits"]} if task.get("model_waits") else {}),
                "subagent_event": evt.get("subagent_event", ""),
                "subagent_task_id": evt.get("subagent_task_id", ""),
                "root_task_id": evt.get("root_task_id", ""),
                "parent_task_id": evt.get("parent_task_id", ""),
                "delegation_role": evt.get("delegation_role", ""),
                "subagent_role": evt.get("subagent_role", ""),
                **cost_fields,
            })
        except Exception:
            log.debug("Failed to forward task heartbeat to live logs", exc_info=True)


def _handle_task_dispatch_resolved(evt: Dict[str, Any], ctx: Any) -> None:
    """Merge a worker's dispatch-time resolution into the supervisor's RUNNING copy.

    ``agent.resolve_dispatch_axes`` runs INSIDE the worker process and stamps the
    worker's own clone of the task; ``assign_tasks`` stored a separate ``dict(task)``
    in RUNNING before dispatch, and ``persist_queue_snapshot`` serializes THAT copy.
    Without this merge a restart while a child was running restored the unresolved
    intent — `effective_model_lane`, `reasoning_effort`, the executor fields and
    `capability_delta` were lost, and a restore could re-derive different live facts
    (XG-2R.1, three reviewers converged). The merge is scoped to exactly
    ``SUBAGENT_RESOLUTION_FIELDS`` — a worker report can never overwrite scheduling
    intent or supervisor bookkeeping — runs under the queue lock, and persists the
    snapshot so the resolution is durable before anything else happens to the queue.
    """
    from ouroboros.subagents import SUBAGENT_RESOLUTION_FIELDS
    from supervisor.queue import _queue_lock

    task_id = str(evt.get("task_id") or "")
    resolution = evt.get("resolution") if isinstance(evt.get("resolution"), dict) else {}
    if not task_id or not resolution:
        return
    with _queue_lock:
        meta = ctx.RUNNING.get(task_id)
        task = meta.get("task") if isinstance(meta, dict) else None
        if not isinstance(task, dict):
            return
        for key in SUBAGENT_RESOLUTION_FIELDS:
            if key in resolution:
                task[key] = resolution[key]
    ctx.persist_queue_snapshot(reason="dispatch_resolved")


def _handle_task_focus_updated(evt: Dict[str, Any], ctx: Any) -> None:
    """Project a root-authored focus into the existing RUNNING snapshot."""
    from ouroboros.focus import compact_focus
    from supervisor.queue import _queue_lock

    task_id = str(evt.get("task_id") or "").strip()
    focus = compact_focus(evt.get("focus"))
    if not task_id or focus is None or str(focus.get("author_task_id") or "") != task_id:
        return
    changed = False
    with _queue_lock:
        meta = ctx.RUNNING.get(task_id)
        task = meta.get("task") if isinstance(meta, dict) else None
        if not isinstance(task, dict):
            return
        if str(task.get("parent_task_id") or "").strip() or str(task.get("delegation_role") or "") == "subagent":
            return
        # The event is advisory transport.  The canonical result remains the
        # lifecycle authority, so a focus queued just before completion cannot
        # resurrect a terminal task in the queue projection.
        drive_root = meta.get("budget_drive_root") if isinstance(meta, dict) else None
        drive_root = drive_root or task.get("budget_drive_root") or getattr(ctx, "DRIVE_ROOT", None)
        if drive_root:
            try:
                from ouroboros.task_results import STATUS_RUNNING, load_task_result

                durable = load_task_result(drive_root, task_id)
                if not isinstance(durable, dict) or str(durable.get("status") or "") != STATUS_RUNNING:
                    return
                durable_focus = compact_focus(durable.get("focus"))
                if durable_focus != focus:
                    return
            except Exception:
                return
        prior_task = compact_focus(task.get("focus"))
        if prior_task and str(prior_task.get("authored_at") or "") >= str(focus.get("authored_at") or ""):
            return
        task["focus"] = focus
        changed = True
    if changed:
        ctx.persist_queue_snapshot(reason="task_focus_updated")


def _handle_ui_i18n_updated(evt: Dict[str, Any], ctx: Any) -> None:
    """A turn wrote the translation memory (``pin_ui_translation``); this process holds the
    windows, so it tells them to read the memory again. The file is the truth: the frame
    carries only which revision now exists. It goes through ``ui_translation.announce`` with the
    bridge as its seam, so only a frame the bridge's loop took settles a quiet panel write, and a
    pin that waited in the queue behind a newer taken frame is not sent again."""
    language, revision = evt.get("language"), evt.get("revision")
    if not isinstance(language, str) or not language.strip() or type(revision) is not int or revision < 0:
        return
    frame = {"type": "ui_i18n_updated", "language": language.strip(), "revision": revision}
    try:
        from ouroboros.ui_translation import announce
    except Exception:
        log.debug("ui translation generator unavailable; frame relayed alone", exc_info=True)
        ctx.bridge.broadcast(frame)
        return
    announce(getattr(ctx, "DRIVE_ROOT", None), frame["language"], revision, send=ctx.bridge.broadcast)


def _handle_mcp_signed_in(evt: Dict[str, Any], ctx: Any) -> None:
    """A turn finished a remote MCP server's sign-in (``remote_mcp_sign_in``); this process owns the tool
    catalog, so it lists the signed-in configuration again, on its own thread."""
    server_id, expected, consent = (evt.get(key) for key in ("server_id", "expected_identity", "expected_consent"))
    if not all(isinstance(value, str) and value.strip() for value in (server_id, expected, consent)):
        return

    def _list() -> None:
        try:
            from ouroboros.mcp_client import get_manager

            # Refresh reads the saved configuration under the listing lock before contacting this server.
            get_manager().refresh_server(server_id.strip(), expected_identity=expected, expected_consent=consent)
        except Exception:
            log.warning("MCP listing after worker sign-in could not finish")

    threading.Thread(target=_list, name="mcp-signed-in", daemon=True).start()


def _handle_mcp_call_answered(evt: Dict[str, Any], ctx: Any) -> None:
    """A worker's call was answered by an MCP server whose latest listing failed: this process owns the tool catalog, so
    it asks that server for its tools again, on the lister's thread and only while that listing still stands failed."""
    from ouroboros.mcp_client import get_manager

    get_manager().discovery.relist("call_answered", [str(evt.get("server_id") or "")], failed=True)


def _handle_update_progress_changed(evt: Dict[str, Any], ctx: Any) -> None:
    """A turn saved the update description (``record_update_description``); this process
    holds the windows, so it asks them to read the update status again. The record is the
    truth: the frame carries nothing else."""
    ctx.bridge.broadcast({"type": "update_progress_changed"})


def _handle_chat_row_saved(evt: Dict[str, Any], ctx: Any) -> None:
    """A worker's committed dialogue row was already shown; relay only its address to the windows."""
    from ouroboros.gateway.chat_receipts import broadcast_saved

    broadcast_saved(ctx.DRIVE_ROOT, evt, ctx.bridge.broadcast)


def _handle_ui_preferences_changed(evt: Dict[str, Any], ctx: Any) -> None:
    """A worker saved or cleared a standing preference; broadcast ``ui_preferences_changed`` to open windows."""
    raw_keys = evt.get("keys")
    keys = [str(k) for k in raw_keys if isinstance(k, str) and k] if isinstance(raw_keys, list) else ["route_preferences"]
    ctx.bridge.broadcast({"type": "ui_preferences_changed", "keys": keys})


def _handle_task_metrics(evt: Dict[str, Any], ctx: Any) -> None:
    payload = {
        "ts": str(evt.get("ts") or utc_now_iso()),
        "type": "task_metrics_event",
        "task_id": str(evt.get("task_id") or ""),
        "task_type": str(evt.get("task_type") or ""),
        "duration_sec": round(float(evt.get("duration_sec") or 0.0), 3),
        "tool_calls": None if evt.get("tool_calls") is None else int(evt["tool_calls"]),
        "tool_errors": None if evt.get("tool_errors") is None else int(evt["tool_errors"]),
        "outcome_axes": normalize_outcome_axes(evt),
        "reason_code": str(evt.get("reason_code") or ""),
    }
    for key in ("routing_tool_calls", "completion_tool_calls", "rounds"):
        if key in evt:
            payload[key] = None if evt[key] is None else int(evt[key])
    attempt = evt.get("task_attempt")
    if type(attempt) is int and attempt >= 0:
        payload["task_attempt"] = attempt
    if "tool_call_counts" in evt:
        counts = evt["tool_call_counts"]
        payload["tool_call_counts"] = dict(counts) if isinstance(counts, dict) else None
    if isinstance(evt.get("wait_ended_invocation_ids"), list):  # which counted errors were waits (task_tool_metrics)
        payload["wait_ended_invocation_ids"] = [str(item) for item in evt["wait_ended_invocation_ids"]]
    if evt.get("chat_id") is not None:
        payload["chat_id"] = evt["chat_id"]
    _address_ctx(ctx, payload)
    ctx.append_jsonl(ctx.DRIVE_ROOT / "logs" / "supervisor.jsonl", payload)
    try:
        ctx.bridge.push_log(payload)
    except Exception:
        log.debug("Failed to forward task_metrics to live logs", exc_info=True)


def _handle_log_event(evt: Dict[str, Any], ctx: Any) -> None:
    """Address and forward one live frame; persist the one nested kind whose producer owns no row.

    A ``task_checkpoint`` arrives already durable: its producer appended the
    events.jsonl row (and the progress.jsonl row of a System checkpoint) before
    queueing the frame (``loop_messages._emit_checkpoint_event``, owner 1A(3)),
    with lineage and chat stamped by value. Independent telemetry may run before
    or after the task leaves RUNNING, so this handler only addresses and pushes.
    """
    data = evt.get("data")
    if not isinstance(data, dict):
        return
    payload = {
        "ts": data.get("ts", utc_now_iso()),
        **data,
    }
    _address_ctx(ctx, payload)
    try:
        ctx.bridge.push_log(payload)
    except Exception:
        log.debug("Failed to forward live log event", exc_info=True)
    # task_start_settings_reload_failed is a durable owner disclosure (#285):
    # without persistence the fact evaporates on the next page load.
    if data.get("type") == "task_start_settings_reload_failed":
        try:
            ctx.append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", payload)
        except Exception:
            log.debug("Failed to persist %s event to events.jsonl", data.get("type"), exc_info=True)


def _handle_skill_lifecycle(evt: Dict[str, Any], ctx: Any) -> None:
    payload = dict(evt)
    payload.setdefault("ts", utc_now_iso())
    _address_ctx(ctx, payload)
    try:
        ctx.append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", payload)
    except Exception:
        log.debug("Failed to persist skill lifecycle event", exc_info=True)
    try:
        ctx.bridge.push_log(payload)
    except Exception:
        log.debug("Failed to forward skill lifecycle event to live logs", exc_info=True)
    try:
        from ouroboros.event_bus import SKILL_LIFECYCLE, publish_event

        publish_event(SKILL_LIFECYCLE, payload)
    except Exception:
        log.debug("Failed to publish skill lifecycle event", exc_info=True)


def _handle_mcp_configuration_changed(evt: Dict[str, Any], ctx: Any) -> None:
    """A worker changed MCP settings or the skill behind a bound MCP server: the server's lister answers."""
    from ouroboros.skill_mcp import lifecycle_settled

    lifecycle_settled(str(evt.get("skill") or "")[:128], reason=str(evt.get("reason") or "worker")[:64])


def _handle_acceptance_fence(evt: Dict[str, Any], ctx: Any) -> None:
    """Apply a worker's acceptance fence under the supervisor queue lock, then ack.

    The ack belongs to ONE request: ``<token>.<req>.json``. begin/inspect/end share
    the fence token, so a late answer must never be readable as another request's.
    """
    token, req = (str(evt.get(key) or "").strip().lower() for key in ("token", "req"))
    if any(not part or len(part) > 64 or any(ch not in "0123456789abcdef" for ch in part) for part in (token, req)):
        log.warning("Rejected malformed acceptance-fence token or request id")
        return
    try:
        from supervisor.queue import transition_acceptance_fence

        result = transition_acceptance_fence(
            action=str(evt.get("action") or ""),
            token=token,
            root_task_id=str(evt.get("root_task_id") or ""),
            task_id=str(evt.get("task_id") or ""),
            # A legacy event without it keeps the unattributed (pre-#1183) begin.
            pooled_owner=evt.get("pooled_owner") if isinstance(evt.get("pooled_owner"), dict) else None,
            outcome=str(evt.get("outcome") or ""),
            expected_generation=(
                int(evt["expected_generation"])
                if evt.get("expected_generation") is not None else None
            ),
        )
    except Exception as exc:
        log.warning("Acceptance-fence transition failed", exc_info=True)
        result = {"ok": False, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    ack_dir = pathlib.Path(ctx.DRIVE_ROOT) / "state" / "acceptance_fence_acks"
    ack_path = ack_dir / f"{token}.{req}.json"
    try:
        now = time.time()
        prior = sorted(ack_dir.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        for index, path in enumerate(prior):
            if index >= 255 or now - path.stat().st_mtime > 3600.0:
                path.unlink(missing_ok=True)
    except Exception:
        log.warning("Could not compact stale acceptance-fence acknowledgements", exc_info=True)
    try:
        atomic_write_json(ack_path, {**result, "ts": utc_now_iso()}, trailing_newline=True)
    except Exception:
        # Loud: the worker that asked hears nothing and delivers over that gap, which its own row keeps.
        log.error("Could not acknowledge acceptance-fence transition", exc_info=True)
