"""The ordinary actor's host port for a loaded Live Conversation feature.

The feature moves events; this host port owns fitting, tool execution, canonical
history, spending and Stop. Neither wire packets nor durable task metadata can
mint this process-local turn. Loaded work remains registered through close; Stop joins owned tool work.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import queue
import threading
import time
import weakref
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import replace
from functools import partial

from ouroboros import live_context_view
from ouroboros.contracts.live_conversation import LiveConfig, LiveOptions
from ouroboros.contracts.realtime import RealtimeControl, RealtimeSetupError, canonical_json
from ouroboros.realtime_credentials import (credential_apis, granted_credential_values, provider_endpoint,
                                            require_credential_source)
from ouroboros.realtime_setup import (CALL_ENDED_UNSTARTED, _LoopWork, call_ending, loaded_provider, rows_for_engine,
                                      ending_notice, sheet_notice, sheet_sentence)
from ouroboros.realtime_session import joined
from ouroboros.realtime_turn import RealtimeTurn

log = logging.getLogger(__name__)
GENERATED_SPEECH = "[Generated speech; "  # the host's own label on an answer not completed, never the model's words

_active_hosts = weakref.WeakSet()
_active_hosts_lock = threading.Lock()
CALLS_OFF = "Calls (beta) are off."
SPENDING_LIMIT = "The shared spending limit has been reached."


def calls_open() -> bool:
    """Whether a live call is on in this process, whichever door opened it."""
    with _active_hosts_lock:
        return bool(_active_hosts)


def end_feature_calls(feature_key, *, reason="calls_disabled", detail=None):
    """Stop this feature's live calls after a confirmed settings write, on every surface."""
    # Only the default host wording is a phrase. A caller's own detail is still literal.
    notice = RealtimeControl.closed(reason, CALLS_OFF).notice if detail is None and reason == "calls_disabled" else None
    with _active_hosts_lock:
        for host in tuple(_active_hosts):
            if host.turn.feature["key"] == feature_key:
                host._end_reason = (reason, CALLS_OFF if detail is None else detail, notice)


def loaded_feature(key):
    from ouroboros.extension_registry_state import _conversation_features, _extensions, _lock, _unloading

    with _lock:
        spec = _conversation_features.get(key)
        if spec is None or spec["skill"] in _unloading or spec["skill"] not in _extensions:
            raise RealtimeSetupError("feature_unavailable", str(key))
        return {**spec, "key": key}


@contextmanager
def feature_configuration(key):
    """A configure callback is loaded code too; guard its complete invocation."""
    from ouroboros.extension_registry_state import extension_work_scope, live_call_work_lease

    spec = loaded_feature(key)

    class Read:
        def cancel(self):
            pass  # synchronous reader completes before its work scope exits

    with live_call_work_lease(spec), extension_work_scope(spec, Read()):
        config = spec["configure"]()
        if not isinstance(config, LiveConfig):
            raise RealtimeSetupError("configuration", "the feature must return LiveConfig")
        yield spec, config


def call_offer(config: LiveConfig) -> dict:
    """Feature config projection: enabled, loaded and all credential grants present."""
    if not isinstance(config, LiveConfig):
        raise RealtimeSetupError("configuration", "the feature must return LiveConfig")
    if not config.enabled:
        return _refused_offer(RealtimeSetupError.closed("calls_disabled", CALLS_OFF))
    try:
        provider = loaded_provider(config.provider)
        provider["catalog"].model(config.model)
        required, endpoint = provider["catalog"].credential_settings, provider_endpoint(provider)
        require_credential_source(required, endpoint=endpoint)
        available = any(all(values.get(key) for key in required) for values in (
            granted_credential_values(api, required, endpoint) for api in credential_apis(provider)))
    except RealtimeSetupError as exc:
        return _refused_offer(exc)
    if not available:
        return _refused_offer(RealtimeSetupError.closed("credential", "Grant this engine its credential in Skills."))
    return {"offered": True, "reason": "", "detail": ""}


def _refused_offer(exc: RealtimeSetupError) -> dict:
    """The offer's refusal with what raising it again needs: a saved model the engine no longer offers keeps its model
    (so it carries the same typed phrase as the catalog's own); another refusal keeps its producer's phrase."""
    kept = {"model_id": exc.model_id} if exc.model_id else {"notice": exc.notice} if exc.notice else {}
    return {"offered": False, "reason": exc.code, "detail": str(exc).removeprefix(exc.code + ": "), **kept}


class LiveConversationTurn(RealtimeTurn):
    accepts_owner_messages = True

    def __init__(self, feature, config, spec, *, publish):
        if not isinstance(config, LiveConfig):
            raise RealtimeSetupError("configuration", "the feature must return LiveConfig")
        offer = call_offer(config)
        if not offer["offered"]:
            raise RealtimeSetupError(offer["reason"], offer["detail"], model_id=offer.get("model_id", ""),
                                     notice=offer.get("notice"))
        self.feature, self.config, self.publish = feature, config, publish
        self.provider = config.provider
        provider = loaded_provider(self.provider)
        self.catalog_model = provider["catalog"].model(config.model)
        self.supports_images = self.catalog_model.vision  # read by the call-open admission reply (gateway/call_ws.py)
        self.route, self._generation = provider["route"], provider["extension_generation"]
        self._provider_publication = provider
        self.native_model = self.catalog_model.id
        self.model = self.route.model_prefix + self.native_model
        self.spec, self.engine = replace(spec, model=self.native_model), provider["catalog"].label  # its owner-facing name
        # The call's first owner-visible chat row: the cue plus one owner-facing "Engine:" sentence that the
        # room's call card shows as its engine line (owner's choice 27.10). The model's own senses reach it
        # through the call instructions (skills/live_conversation/call_setup.py).
        # The same engine, model and sense as typed facts for the opening row's host fact (gateway/call_ws.py): the call card
        # says them in the reader's language; the English sentence stays the row's words and the model's.
        self.opening_fact = {"engine": self.engine, "model": self.catalog_model.label or self.native_model,
                             "vision": bool(self.catalog_model.vision)}
        self.opening = (("This call is now live: the other side can hear you." if spec.opened_by == "skill"
                         else "The owner has just opened this call and can hear you now.")
                        + f" Engine: {self.opening_fact['engine']}, {self.opening_fact['model']}; "
                        + ("sees the shared screen." if self.opening_fact["vision"] else "no screen vision."))
        self.request = {"kind": "live_conversation", "feature": feature["key"], "provider": self.provider,
                        "model": self.native_model, "call_id": spec.call_id}
        self.admitted_at = time.time()  # the turn is built at admission, before the task is queued and prepared
        self._lock, self._closed = threading.Lock(), False

    def run(self, ctx, messages, tools, *, task, initial_effort, incoming_messages=None, event_queue=None):
        from ouroboros.call_peers import close_hub, get_hub
        from ouroboros.extension_registry_state import extension_work_scope, live_call_work_lease
        from ouroboros.llm_observability import standard_retry_marker, work_attempt
        from ouroboros.tool_access_paths import optional_canonical_data_root
        from ouroboros.usage_accounting import BudgetExceeded

        hub = get_hub(self.spec.call_id)
        if hub is None:
            raise RealtimeSetupError("call_not_found", "this call's process-local hub ended")
        host = None

        def close_admission():
            from supervisor.workers import get_direct_chat_agent

            actor = get_direct_chat_agent(ctx.task_id)
            lock = getattr(actor, "_owner_message_admission_lock", None)
            if lock is not None:
                with lock:
                    if (getattr(actor, "_current_task_id", None) == ctx.task_id
                            and getattr(actor, "_realtime_turn", None) is self):
                        actor._accepting_owner_messages = False

        async def owned():
            from ouroboros.live_connections import OpeningEnded

            work = _LoopWork()
            work.task = asyncio.current_task()
            with extension_work_scope(self.feature, work):
                children = []
                completed = False

                async def settle():
                    try:
                        # Drain both children without letting a losing child replace the call's outcome.
                        await asyncio.gather(*children, return_exceptions=True)
                    finally:
                        await host.finish()

                try:
                    # The host is now registered: catch a disable during ordinary
                    # preparation, while the hook covers any subsequent write.
                    try:
                        current_config = self.feature["configure"]()
                    except Exception:
                        current_config = self.config  # failed reads preserve the admitted snapshot
                    if isinstance(current_config, LiveConfig) and not current_config.enabled:
                        raise RealtimeControl.closed("calls_disabled", CALLS_OFF)
                    try:
                        await host.check_opening()
                    except OpeningEnded:
                        return
                    runner = asyncio.create_task(self.feature["handler"](host))
                    children.append(runner)
                    controls = asyncio.create_task(host.watch_controls())
                    children.append(controls)
                    done, _ = await asyncio.wait((runner, controls), return_when=asyncio.FIRST_COMPLETED)
                    if controls in done:
                        await controls
                    result = await runner
                    completed = True
                    return result
                finally:
                    # No new mail once the receive loop ends, including while
                    # tool custody and terminal-result post-work still run.
                    close_admission()
                    for child in children:
                        if not child.done():
                            child.cancel()
                    try:
                        # A late cancellation of this waiter cannot abandon owned tool work.
                        await joined(settle())
                    except asyncio.CancelledError:
                        if completed:
                            raise  # do not turn cancellation during teardown into a normal close
                        # A typed stop or failure already unwinding remains the primary reason.

        reason, status, detail = "finished", "ok", ""
        failure = notice = spoken = None  # spoken: a refusal's own typed phrase for its ``detail``
        marks = {}  # this call's own Standard retry, its built-in web_search's (``search``), kept in its ended usage
        try:
            presence = (task.get("metadata") or {}).get("presence") or {}
            admitted_presence = (self.spec.opened_by == "skill"
                                 and presence.get("binding_id") == self.spec.presence_binding_id)
            if not ctx.is_direct_chat or not (task.get("origin_message_ref") or admitted_presence):
                raise RealtimeSetupError("owner_ingress", "call requires a canonical admitted owner turn")
            # The provider's hold spans sequential renewals as well as overlapping sessions. Registry scopes
            # still handle local cancellation; the kernel leases fence a replacement in another process.
            with live_call_work_lease(self.feature, self._provider_publication):
                host = ConversationHost(self, ctx, messages, tools, task, initial_effort, hub)
                host.incoming, host.event_queue = incoming_messages, event_queue
                ctx._standard_retry_mark = standard_retry_marker(marks, event_queue, ctx.task_id, work_attempt(ctx, ctx.task_id),
                                                                 drive_root=optional_canonical_data_root(ctx))
                host.warm()  # catalog I/O finishes before the audio loop exists
                asyncio.run(owned())
        except BudgetExceeded:
            reason, status = "budget_exhausted", "failed"
            raise
        except (Exception, asyncio.CancelledError) as exc:
            from websockets.exceptions import ConnectionClosed
            if isinstance(exc, ConnectionClosed):
                # The engine closed its socket itself (billing, policy, an internal error): its close
                # code and its own sentence are what the owner needs to read, never a bare number.
                rcvd = getattr(exc, "rcvd", None)
                reason, status = "provider_closed", "infra_failed"
                detail = " ".join(part for part in (str(rcvd.code) if rcvd else "", (rcvd.reason or "") if rcvd else "")
                                  if part).strip()
            else:
                reason = str(getattr(exc, "code", "") or "") or ("cancelled" if isinstance(exc, asyncio.CancelledError) else "call_failed")
                # A host control (Stop, Calls off, the spending limit, the task's deadline) and nobody joining are ordinary ends.
                status = ("cancelled" if isinstance(exc, (asyncio.CancelledError, RealtimeControl)) or reason == "not_connected"
                          else "infra_failed")
                detail = str(exc).removeprefix(reason + ": ") if isinstance(exc, RealtimeSetupError) else ""
                spoken = exc.notice if isinstance(exc, RealtimeSetupError) else None
            if reason == "call_failed":
                import traceback
                from ouroboros.observability import redact_projection
                frames = traceback.extract_tb(exc.__traceback__)
                failure = redact_projection({
                    "class": type(exc).__name__, "message": str(exc),
                    "origin": f"{frames[-1].filename}:{frames[-1].lineno} in {frames[-1].name}" if frames else "",
                    "stack": [{"file": frame.filename, "line": frame.lineno, "function": frame.name}
                              for frame in frames],
                }).value
                detail = "An unexpected error ended the call."
            if reason == "context_capacity" and getattr(exc, "owner_ended_before_refusal", False):
                reason, status, detail = "finished", "ok", ""
            elif host is not None and (notice := ending_notice(host, reason, detail,
                                                               getattr(exc, 'refused_fit', None))):
                detail = notice["text"]  # a refusal's one line, not "Call ended"
            if host is not None:
                if failure is not None:
                    host.trace["failure"] = failure
                host.observe("host", canonical_json({"type": "call.ended", "reason": reason,
                    **({"failure": failure} if failure is not None else {})}))
        finally:
            close_admission()  # also covers setup failures before owned() starts
            ctx._standard_retry_mark = None  # nothing after this call marks it
            try:
                if host is not None:
                    host.executor.shutdown(wait=True)
            finally:
                with self._lock:
                    self._closed = True
                opened = host is not None and (host._session_opened or 'session_open_at' in host.timing)
                try:  # an End before any session opened has no transcript: every sheet reads it as unstarted
                    # A host sentence's typed phrase rides beside its English, so the sheet says it in the reader's
                    # language; a refused input's step and Details (the engine's raw close) stay in the room's row.
                    if reason == "finished" and not opened:
                        sheet = sheet_sentence("call_ended", CALL_ENDED_UNSTARTED)
                    else:
                        said = notice if reason == "input_refused" else {"notice": spoken} if spoken and not notice else None
                        sheet = {"detail": detail, **({"notice": sheet_notice(said)} if said else {})}
                    close_hub(self.spec.call_id, reason, **sheet, **({"action": "settings"} if notice else {}))
                    if host is not None:
                        host.observe("host", canonical_json({"type": "call.input_audio",
                            **hub.input_audio_evidence()}))
                finally:
                    if host is not None:
                        host.wire.close()  # the call's last records are on disk before it reports finished
                    self.publish({"type": "conversation_finished", "chat_id": self.spec.chat_id,
                                  "call_id": self.spec.call_id, "task_id": ctx.task_id, "reason": reason})
        words, usage = call_ending(reason, status, detail, notice, opened=opened, refusal=spoken)
        return words, {**usage, **marks, **({"failure": failure} if failure is not None else {})}, (
            host.trace if host is not None else {"reasoning_notes": [], "tool_calls": []})


class WireJournal:
    """A call's wire evidence, written by its own thread: the call loop never waits on the disk.

    27.10: an open-append-close for every 20 ms frame on the call thread stood 132 s of a 2.3-minute
    OpenAI call under disk load; the browser's uplink backed up ("too slow to send live audio") and
    barge-ins dropped seconds of the owner's speech. Records keep their order. The writer stops by
    itself once nothing more arrives (a call streams frames until it ends), so no owner has to stop
    it; ``flush`` waits for the records so far, and after ``close`` a record is written at once.
    """

    IDLE_SEC = 0.25  # the writer's linger after the last record, far below a frame gap's cost

    def __init__(self, path):
        self.path = path
        self._queue = queue.SimpleQueue()
        self._thread = None
        self._closed = False
        self._lock = threading.Lock()

    def append(self, record):
        with self._lock:
            if self._closed:
                self._write((record,))
                return
            self._queue.put(record)
            if self._thread is None:
                self._thread = threading.Thread(target=self._drain, name="call-wire-journal", daemon=True)
                self._thread.start()

    def flush(self, timeout=30.0):
        """Wait until every record appended so far is on disk (a reader while the call is open)."""
        with self._lock:
            if self._thread is None:
                return  # nothing queued: the writer stops only on an empty queue
            written = threading.Event()
            self._queue.put(written)
        written.wait(timeout)

    def close(self, timeout=30.0):
        with self._lock:
            self._closed = True
            thread = self._thread
            if thread is not None:
                self._queue.put(None)
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                log.warning("call wire evidence still being written to %s after %.0f s", self.path, timeout)

    def _records(self, batch):
        """The records of ``batch`` in order; each flush marker is set once the records before it are written."""
        records = []
        for item in batch:
            if isinstance(item, threading.Event):
                self._write(records)
                records = []
                item.set()
            elif item is not None:
                records.append(item)
        return records

    def _drain(self):
        while True:
            try:
                batch = [self._queue.get(timeout=self.IDLE_SEC)]
            except queue.Empty:
                with self._lock:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            while True:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            self._write(self._records(batch))
            if None in batch:
                with self._lock:
                    self._thread = None
                return

    def _write(self, records):
        if not records:
            return
        try:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.writelines(canonical_json(record) + "\n" for record in records)
        except OSError:
            log.warning("call wire evidence not written to %s", self.path, exc_info=True)


class ConversationHost:
    """Port given only to an admitted feature; all effects use ordinary owners."""

    def __init__(self, turn, ctx, messages, tools, task, effort, hub):
        from ouroboros.artifacts import task_artifact_dir_path
        from ouroboros.loop import _reset_turn_state, _setup_dynamic_tools, StatefulToolExecutor
        from ouroboros.tool_policy import initial_tool_schemas
        from ouroboros.tools.tool_discovery import update_resident_notice

        self.turn, self.ctx, self.messages, self.tools = turn, ctx, messages, tools
        self.task, self.effort, self.hub = task, effort, hub
        self.config, self.model = turn.config, turn.catalog_model
        self.opening, self.state = turn.opening, {}
        self.trace = {"reasoning_notes": [], "tool_calls": []}
        # Wall-clock facts of the call's start path, kept with the task trace and written to the
        # wire log at the end: where the seconds before the first answer went (owner, 18.10).
        # Admission precedes queueing and the ordinary context preparation; the host starts after them.
        self.timing = self.trace["timing"] = {"admitted_at": getattr(turn, "admitted_at", None) or time.time(),
                                              "host_started_at": time.time(), "connections": []}
        self.plan = ctx.context_fit_plan
        if self.plan.model != turn.model or self.plan.provider != turn.route.accounting_provider:
            raise RealtimeSetupError("route", "call input must use the selected realtime route")
        ctx._nano_standing = False  # a call keeps its own Nano base: the selectors and its feature's tools
        self.schemas = initial_tool_schemas(tools, context_mode=self.plan.initial_mode, standing=False,
                                           schema_names=turn.feature.get("initial_tools", ()))
        self._schemas_mode = self.plan.initial_mode
        _reset_turn_state(ctx)
        self.call_tools = {tool.name: tool for tool in turn.feature.get("call_tools", ())}
        collisions = self.call_tools.keys() & {schema["function"]["name"] for schema in tools.schemas()}
        if collisions:
            raise RealtimeSetupError("tool_collision", "Call tools collide with ordinary tools: " + ", ".join(sorted(collisions)))
        self.schemas.extend(self._feature_tool_schemas())
        self.schemas, _ = _setup_dynamic_tools(tools, self.schemas, messages, context_mode=self.plan.initial_mode)
        # A call starts with its frame's tools, so it names the rest in its own manifest row;
        # a text turn reads them in the connections map.
        update_resident_notice(tools, self.schemas, messages)
        if turn.spec.presence_binding_id:
            from ouroboros.context import build_user_content
            from ouroboros.context_budget import bound_host_row
            # Presence's admitted task is the observed event, so its opening
            # fact joins separately with the ordinary host-fact label.
            messages.append(bound_host_row("call_open", build_user_content({
                "text": self.opening, "metadata": {"host_fact": {"kind": "call_open"}}})))
        ctx.messages, ctx.active_context_mode, ctx.active_effort = messages, self.plan.initial_mode, effort
        ctx._execution_trace = self.trace
        self.executor = StatefulToolExecutor()
        self.tool_jobs = set()
        self.executed, self.captioned, self.requested = {}, {}, {}
        self._call_input_seen = self._call_input_boundary = self._call_speech_index = 0
        self._active_call_observations, self._earlier_call_observations = {}, None
        ctx._call_observations = ()  # one published snapshot for Safety, never owner directives
        self.wire_path = task_artifact_dir_path(ctx.drive_root, ctx.task_id, create=True) / "conversation-wire.jsonl"
        self.wire = WireJournal(self.wire_path)
        from ouroboros.live_usage import ConnectionLedger
        self._connection_ledger = ConnectionLedger()  # shared with every connection view (``copy.copy``)
        self.connection_number = 0
        self._connection_sequence = 0
        self._connection_tasks = []
        self._connection_view = None
        self._prepared_successor = self._serving_lease = None
        # History (rows, schemas) is locked briefly; effects queue on their own lane, taken first.
        self._tools_lock, self._effect_lock = asyncio.Lock(), asyncio.Lock()
        self._rows_lock, self._checkpoint_lock = asyncio.Lock(), threading.Lock()  # the latter shared by views
        self.incoming = self.event_queue = None
        self.owner_seen = set()
        self.rounds = 0
        self.quote = None
        self.responses, self.completed = {}, set()
        self._physical_context = None
        self._renewal_window = self._renewal_facts = None
        self._held_input = self._growth = 0
        self._history_at_receipt = 0
        self._serving_history_at_receipt = None
        self._history_version, self._history_cached_version, self._history_tokens = 0, -1, 0
        self._selected_text_estimate = self._selected_raw_estimate = 0
        self._session_instructions = ""
        self._response_text_estimates = {}
        self._density_input, self._engine_input_tokens = 0, None
        self._connection_accounting = False
        self._session_opened = False
        self._connection_quote = None
        self._meter_watermark = 0.0
        self._caption_dirty = False
        self._end_reason = None
        with _active_hosts_lock:
            _active_hosts.add(self)

    def _feature_tool_schemas(self):
        return [{"type": "function", "function": {"name": tool.name, "description": tool.description,
                 "parameters": dict(tool.parameters)}} for tool in self.call_tools.values()]

    def _tool_schemas_for_mode(self, mode):
        from ouroboros.tool_policy import initial_tool_schemas

        names = sorted(set(self.turn.feature.get("initial_tools", ())) | self.ctx._actor_loaded_tool_names)
        return [*initial_tool_schemas(self.tools, context_mode=mode, standing=False, schema_names=names),
                *self._feature_tool_schemas()]

    def _reselect_tools(self, mode, *, selected=None):
        """Bind fitted schemas, retaining tools explicitly loaded this call."""
        from ouroboros.loop import _setup_dynamic_tools
        from ouroboros.tools.tool_discovery import bind_resident_schemas, update_resident_notice

        enabled = {name for name in self.ctx._actor_loaded_tool_names if self.tools.get_schema_by_name(name) is not None}
        if selected is None:
            self.schemas[:] = ConversationHost._tool_schemas_for_mode(self, mode)
            _, rebound = _setup_dynamic_tools(self.tools, self.schemas, self.messages, context_mode=mode)
            update_resident_notice(self.tools, self.schemas, self.messages)
        else:  # the selected wire already carries its notices
            self.schemas[:] = selected
            self.ctx._actor_loaded_tool_names = rebound = bind_resident_schemas(self.tools, self.schemas)
        rebound.update(enabled)
        self._schemas_mode = mode
        self._context_changed()

    def checkpoint(self, boundary):
        from types import SimpleNamespace
        from ouroboros.working_checkpoint import save_round, flush_content_acks

        with self._checkpoint_lock:  # serialize saves; callers also hold the history lane or are synchronous on its loop
            if save_round(SimpleNamespace(tools=self.tools, messages=self.messages, llm_trace=self.trace,
                    accumulated_usage={}, round_idx=self.rounds, tool_schemas=self.schemas,
                    owner_msg_seen=self.owner_seen), boundary):
                flush_content_acks(self.ctx)

    async def mailbox(self):
        """Use the ordinary typed drain; checkpoint before acknowledging content."""
        from ouroboros.live_context_view import take_room_mail
        from ouroboros.loop_round_limits import _drain_incoming_messages
        from ouroboros.routing_wait import append_sent_acts
        from ouroboros.tools.control_events import _routing_status_root

        if self.incoming is None:
            return []
        async with self._tools_lock:
            rows = []
            def drain():
                # A separate tail prevents merging new words into an item that
                # the provider has already accepted. Authority still comes from
                # the ordinary mailbox drain, including its relays and controls.
                controls = _drain_incoming_messages(rows, self.incoming, self.ctx.drive_root,
                    self.ctx.task_id, self.event_queue, self.owner_seen, owner_ctx=self.ctx,
                    defer_content_ack=True)
                if controls.get("finalize_now") or controls.get("owner_stop"):
                    # The joined drain owns this control even if its connection waiter is cancelled.
                    self._end_reason = ("owner_stop", "ordinary owner control ended the call")
                if rows and append_sent_acts(_routing_status_root(self.ctx), landed := [], self.ctx):
                    rows[:0] = landed  # what my own queued acts became: beside mail only, since a row alone asks for speech
                rows[:] = take_room_mail(self, rows)  # behind what my held notes owe by now; one answer for both
                if rows:
                    # Call-owned before the cancellable connection worker gets
                    # the drain's return value. Canonical words still owe an offer.
                    self._pending_mail_answer = True
                    self._context_changed()
                    self.checkpoint("ready")
                return controls
            try:
                controls = await joined(asyncio.to_thread(drain))
            except asyncio.CancelledError:
                # Joined, so the rows are whole and canonical; only their waiter is gone.
                self._cancelled_mail = rows_for_engine(rows, vision=self.model.vision, schemas=self.schemas)
                raise
            if controls.get("finalize_now") or controls.get("owner_stop"):
                raise RealtimeControl("owner_stop", "ordinary owner control ended the call")
            # A live delta reaches the engine as it can take it: an image attached in the room is a caption for a
            # blind engine (R15-1); the canonical rows above keep the image.
            return rows_for_engine(rows, vision=self.model.vision, schemas=self.schemas)

    def take_mail_answer(self):
        pending = getattr(self, '_pending_mail_answer', False)
        self._pending_mail_answer = False
        return pending

    def take_mail_rows(self):
        rows = getattr(self, '_cancelled_mail', [])
        self._cancelled_mail = []
        return rows

    def observe(self, direction, raw):
        self.wire.append({"connection": self.connection_number, "direction": direction, "raw": raw,
                          "at": round(time.time(), 3)})  # observation time, not capture or speech time
        if direction == "usage" and self._connection_accounting:
            from ouroboros.live_usage import observe_live_usage
            observe_live_usage(self, json.loads(raw))

    def _connection_growth(self, usage):
        counts = dict(usage)
        seconds = counts.get("connected_seconds")
        if type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0:
            counts["connected_seconds"] = max(0, seconds - self._meter_watermark)
            self._meter_watermark = max(self._meter_watermark, seconds)
        return counts

    def _settle_connection_sample(self, counts, raw_usage):
        if counts.get("connected_seconds") == 0:
            return
        args = self._response_args("")
        args.pop("response_key")
        self._connection_ledger.add(**args, connection_key=str(self.connection_number),
            usage={"connected_seconds": counts["connected_seconds"]}, raw_usage=raw_usage,
            watermark=self._meter_watermark)

    def require_opening(self):
        from ouroboros.live_connections import OpeningEnded

        try:
            self._require_live_authority()
        except OSError as exc:
            raise RealtimeSetupError.closed('accounting_unavailable', 'Could not record call spending.') from exc
        if self.hub.opening_ended:
            raise OpeningEnded()

    def _require_live_authority(self):
        if self._end_reason is not None:
            reason, detail, *notice = self._end_reason
            raise RealtimeControl(reason, detail, notice=notice[0] if notice else None)
        if self._connection_ledger.failure is not None:
            raise self._connection_ledger.failure  # failed connected-time accounting ends the call

    async def check_opening(self, wait=None):
        from ouroboros.live_connections import OPENING_CHECK

        token = OPENING_CHECK.set((self, wait))
        try:
            await self.check()  # the admitted port's check keeps its no-argument protocol
        finally:
            OPENING_CHECK.reset(token)

    async def check(self):
        from ouroboros.live_connections import OPENING_CHECK

        opening = OPENING_CHECK.get()
        await self._check_authority(opening=opening if opening is not None and opening[0] is self else None)

    async def _check_authority(self, *, opening=None, incumbent_expiry=None):
        from ouroboros.live_usage import check_live_budget
        from ouroboros.store import StoreBusy, acquisition_budget
        from ouroboros.store_access import inspect_published_usage, published_transactions
        from ouroboros.usage_accounting import BudgetExceeded, UsageLockUnavailable

        waiter = self.ctx.model_wait_context
        if waiter is None:
            raise RealtimeSetupError("host_control", "call has no ordinary model-wait owner")
        wait = opening[1] if opening is not None else None
        local = self.require_opening if opening is not None or incumbent_expiry is not None else self._require_live_authority

        def probe():
            local()
            control_gap = money_gap = None
            try:
                reason = waiter.control_reason(strict_current=True)
                if reason:
                    raise RealtimeControl(reason, "ordinary task control ended the call")
            except StoreBusy as exc:
                if exc.reason != "contention" or getattr(exc, "rollback_confirmed", None) is False:
                    raise
                control_gap = exc
            except OSError as exc:
                if opening is None and incumbent_expiry is None:
                    raise
                raise RealtimeSetupError('host_control', 'Could not read call controls.') from exc
            # Check money even when the control read has a transient gap. Neither
            # unreadable authority admits an effect; the asynchronous owner waits.
            try:
                inspect = incumbent_expiry is not None or wait is not None and wait.successor
                with acquisition_budget(0), (inspect_published_usage() if inspect else nullcontext()), (
                        published_transactions() if inspect else nullcontext()):
                    check_live_budget(engine=self.turn.route.accounting_provider, model=self.turn.model,
                                      task_id=self.ctx.task_id, drive_root=self.ctx.drive_root)
            except (StoreBusy, UsageLockUnavailable) as exc:
                # A binding lookup in current.sqlite belongs to money here, not to the strict controls above.
                # The store names contention; an errno alone cannot distinguish a Windows name release from denial.
                if exc.reason != "contention" or getattr(exc, "rollback_confirmed", None) is not True:
                    raise
                if wait is not None:
                    wait.contended(waiter)  # resolves the setting off the media loop, once per unsent replacement
                money_gap = exc
            except OSError as exc:
                if opening is None and incumbent_expiry is None:
                    raise
                raise RealtimeSetupError.closed('accounting_unavailable', 'Could not read call spending.') from exc
            return control_gap, money_gap

        while True:
            local()
            reading = asyncio.create_task(asyncio.to_thread(probe))
            try:
                control_gap, money_gap = await asyncio.shield(reading)
            except asyncio.CancelledError:
                with suppress(Exception):  # cancellation still owns this completed read, never a new effect
                    await joined(reading)
                raise
            except BudgetExceeded as exc:
                raise RealtimeControl.closed("budget_exhausted", SPENDING_LIMIT) from exc
            local()
            if wait is not None:
                wait.check_time()  # even a clean result cannot admit a successor after its window
            if money_gap is not None and incumbent_expiry is not None:
                raise incumbent_expiry from money_gap  # do not buy or reuse an allowance for the incumbent
            if control_gap is None and money_gap is None:
                return
            await asyncio.sleep(.05)

    async def watch_controls(self):
        while True:
            await self.check()
            await asyncio.sleep(.05)

    def warm(self):
        from ouroboros.live_usage import warm_quote
        self.quote = warm_quote(engine=self.turn.route.accounting_provider, model=self.turn.model,
                                drive_root=self.ctx.drive_root)

    def fitted_frame_rows(self):
        return getattr(self, '_fitted_frame_rows', ())

    async def delivery_fits(self, rows, schemas):
        snapshot = copy.copy(self)
        snapshot.messages = copy.deepcopy(self.messages)
        return await asyncio.to_thread(live_context_view.serving_delivery_fits, snapshot, rows, schemas)

    offer_context_rows, standing_context_rows, unsent_context_rows = (live_context_view.offer_context_rows, live_context_view.standing_context_rows, live_context_view.unsent_context_rows)

    def tool_results_delivered(self, rows):
        from ouroboros.live_context_view import delivered_call_tool_results
        delivered_call_tool_results(self, rows)

    async def tool_result_fallback(self, rows, schemas):
        from ouroboros.live_context_view import fallback_call_tool_results
        return await asyncio.to_thread(fallback_call_tool_results, self, rows, schemas)

    def opening_attempt(self):
        from ouroboros.live_connections import OpeningBudgetWait

        return partial(OpeningBudgetWait(successor=self._session_opened).run, self)

    async def prepare_session(self, options: LiveOptions):
        """Open a silent successor from a private ordinary fit; adoption stays explicit."""
        from ouroboros.live_connections import OpeningBudgetExpired, OpeningEnded, PreparedConnection
        lease = PreparedConnection(self, options, ahead=True)
        try:
            if await asyncio.shield(lease.ready) is None:
                return None  # an older provider cannot silently catch up history
            self._prepared_successor = lease
            return lease
        except OpeningBudgetExpired as exc:
            await lease.retire()
            incumbent = self._serving_lease
            if incumbent is not None:
                try:
                    await self._check_authority(incumbent_expiry=exc)
                except OpeningEnded:
                    return None
                exc.incumbent_checked = self._serving_lease is incumbent
            raise
        except BaseException:
            await lease.retire()
            raise

    async def session(self, consume, options: LiveOptions):
        from ouroboros.live_connections import OpeningBudgetWait, PreparedConnection
        wait = OpeningBudgetWait.for_open(self)
        while True:
            lease = PreparedConnection(self, options, budget_wait=wait)
            try:
                result = await lease.run(consume)
                if result or self._prepared_successor is None:
                    await joined(lease.task)
                return result
            except RealtimeSetupError as exc:
                await lease.close()
                view = getattr(lease, "view", None)
                if exc.code != "prepared_stale" or options.resume_handle or view is not None and self._connection_view is view:
                    raise
                # History changed while this connection opened (a finished tool batch): fit it again.
            except BaseException:
                await lease.retire()
                raise

    def _response_args(self, response_id):
        return dict(engine=self.turn.route.accounting_provider, model=self.turn.model,
                    call_id=self.turn.spec.call_id, response_key=response_id,
                    task_id=self.ctx.task_id, rendered_mode=self.plan.initial_mode, drive_root=self.ctx.drive_root,
                    quote=self._connection_quote if self._connection_accounting else self.quote,
                    physical_context=self._physical_context)

    def response_started(self, response_id):
        from ouroboros.live_connections import connection_for
        if (view := connection_for(self)) is not None:
            return view.response_started(response_id)
        from ouroboros.live_usage import reserve_live_response, record_refused_live_response
        from ouroboros.usage_accounting import BudgetExceeded
        key = response_id
        if key in self.responses or key in self.completed:
            return
        self.timing.setdefault("first_response_at", time.time())
        # Only the first response has the sealed selection as its known text
        # denominator. Later native audio/transcripts must not become text input
        # witnesses merely because their captions entered canonical history.
        self._response_text_estimates[key], self._density_input = self._density_input, 0
        try:
            self.responses[key] = reserve_live_response(**self._response_args(response_id))
        except BudgetExceeded as exc:
            self.responses[key] = record_refused_live_response(**self._response_args(response_id), reason="budget_exhausted",
                usage={}, raw_usage={}, status="interrupted", pending=True)
            raise RealtimeControl.closed("budget_exhausted", SPENDING_LIMIT) from exc

    def response_done(self, response_id, *, usage, raw_usage, status):
        from ouroboros.live_connections import connection_for, publish
        if (view := connection_for(self)) is not None:
            view.response_done(response_id, usage=usage, raw_usage=raw_usage, status=status)
            if view is self._connection_view:
                publish(self, view)
            if self._caption_dirty and not self._tools_lock.locked():
                self.checkpoint("ready")
                self._caption_dirty = False
            return
        from ouroboros.live_usage import settle_live_response, record_refused_live_response
        key = response_id
        counts = self._connection_growth(usage)
        if key in self.completed:
            if "connected_seconds" in counts:
                self._settle_connection_sample(counts, raw_usage)
            return
        if key not in self.responses:
            # A tool-only response or a closing receipt may have no start event.
            record_refused_live_response(**self._response_args(response_id), reason="receipt_without_start",
                                        usage=counts, raw_usage=raw_usage, status=status)
        else:
            settle_live_response(self.responses.pop(key), usage=counts, raw_usage=raw_usage, status=status)
        self.completed.add(key)
        self.observe("response", canonical_json({"response_id": response_id, "usage": dict(usage),
                                              "raw_usage": dict(raw_usage), "status": status}))
        from ouroboros.live_context_view import record_response_context
        record_response_context(self, key, usage, raw_usage, status)
        if self._caption_dirty and not self._tools_lock.locked():  # the drain may have marked mail seen but not yet incorporated it
            self.checkpoint("ready")
            self._caption_dirty = False

    def _text_estimate(self):
        from ouroboros.realtime_setup import text_input_estimate
        extra = [{"role": "system", "content": self._session_instructions}] if self._session_instructions else []
        return text_input_estimate([*self.messages, *extra], self.schemas)

    def _record_text_density(self, key, usage, raw_usage):
        from ouroboros.capability_evidence import record_token_density, MAIN_DENSITY_BASIS
        from ouroboros.provider_models import normalize_model_identity
        estimate = self._response_text_estimates.pop(key, self._density_input)
        self._density_input = 0
        from ouroboros.live_usage import text_input_witness
        text = text_input_witness(usage, raw_usage)
        # The adapter's text axis is a modality witness; aggregate prompt usage
        # and audio/image/video axes never teach the text estimator a density.
        if (self.model.facts.basis == "provider" and estimate > 0
                and type(text) is int and text > 0):
            record_token_density(self.ctx.drive_root, normalize_model_identity(self.turn.model),
                prompt_chars=estimate * 4, prompt_tokens=text, source="live_text_usage",
                route_fp=self.plan.route_fp, basis=MAIN_DENSITY_BASIS, view_kind=self.plan.view_kind,
                tokenizer=getattr(self.plan, "density_scope", ""))

    def _context_changed(self):
        self._history_version += 1

    def _serving_history_estimate(self):
        from ouroboros.context_fit import estimate_context_prompt_tokens
        extra = [{"role": "system", "content": self._session_instructions}] if self._session_instructions else []
        rows = rows_for_engine(self.messages, vision=self.model.vision, schemas=self.schemas)
        return estimate_context_prompt_tokens([*rows, *extra], self.schemas)

    def _history_estimate(self):
        from ouroboros.context_fit import estimate_context_prompt_tokens
        owner = getattr(self, "_connection_owner", self)
        version = owner._history_version if self.messages is owner.messages else self._history_version
        if self._history_cached_version != version:
            extra = [{"role": "system", "content": self._session_instructions}] if self._session_instructions else []
            projected = rows_for_engine(self.messages, vision=self.model.vision, fresh=True, owner_mode=self.plan.preferred_mode, schemas=self.schemas)
            self._history_tokens = estimate_context_prompt_tokens([*projected, *extra], self.schemas)
            self._history_cached_version = version
        return self._history_tokens

    def renewal_due(self):
        from ouroboros.live_context_view import renewal_due
        return renewal_due(self)

    def beyond_window_fact(self):
        from ouroboros.live_context_view import beyond_window_fact
        return beyond_window_fact(self)

    def refit_snapshot(self):
        from ouroboros.live_context_view import refit_snapshot
        return refit_snapshot(self)

    def context_view_pending(self):
        from ouroboros.live_context_view import pending_context_view
        return not self.tool_jobs and pending_context_view(self)

    async def apply_context_view(self):
        from ouroboros.live_context_view import apply_context_view
        from ouroboros.live_context_view import drain_exposure
        await drain_exposure(self)
        async with self._tools_lock:
            if self.tool_jobs:  # a running effect's unit and owner dialogue land first
                return False
            return await joined(asyncio.to_thread(apply_context_view, self))

    async def observe_context(self, row):
        from ouroboros.context_budget import bound_host_row
        async with self._tools_lock:
            if isinstance(row.get('content'), list):
                self.messages.append({**copy.deepcopy(row), '_host_context_kind': 'call_observation'})
            else:
                self.messages.append(bound_host_row("call_observation", "[Call peer observation] " + str(row.get("content", ""))))
            self._context_changed()

    def timing_event(self, event, *, at=None):
        from ouroboros.live_timing import record_timing
        record_timing(self, event, at=at)

    async def retain_frame(self, data, mime, *, source=""):
        """Use the existing content-addressed task media store and its retention."""
        from ouroboros.artifacts import store_chat_media_bytes
        from ouroboros.call_protocol import MAX_VIDEO_FRAME_PAYLOAD, VIDEO_FORMATS
        if mime not in VIDEO_FORMATS or not 0 < len(data) <= MAX_VIDEO_FRAME_PAYLOAD:
            raise RealtimeSetupError("video_format", "invalid retained call frame")
        saved = await joined(asyncio.to_thread(store_chat_media_bytes,
                            self.ctx.drive_root, self.ctx.task_id, data, mime))
        if not saved:
            raise RealtimeSetupError("frame_retention", "call frame could not be retained")
        return saved["path"]

    async def record_fact(self, text):
        from ouroboros.context_budget import bound_host_row
        async with self._tools_lock:
            self.messages.append(bound_host_row("call_fact", "[Host fact; not owner words]\n" + str(text)))
            self._context_changed()

    async def tool_requested(self, call):
        from ouroboros.live_context_view import drain_exposure
        from ouroboros.live_tool_lane import record_request
        await drain_exposure(self)  # the answer that carried this call belongs to the view it binds
        async with self._tools_lock:
            record_request(self, call)

    async def restore_serving_catalog(self, rejected, delivered, revision):
        from ouroboros.live_tool_lane import restore_serving_catalog
        return await restore_serving_catalog(self, rejected, delivered, revision)

    async def tool_batch(self, calls):
        """Serialize ordinary and feature tools on the effect lane; history stays writable meanwhile."""
        from ouroboros.live_tool_lane import tool_batch
        return await tool_batch(self, calls)

    async def positioned_caption(self, index, **caption):
        """The driver binds input to its call-wide ordinal, independent of transcript arrival order."""
        await self.caption(**caption, _speech_index=index)

    def advance_call_observations(self, *, through=0):
        """The driver saw a newer exchange. Keep the old request until a newer input is retained, even if its
        recognition lags generation. A range reports omitted context, not an answer, a verdict or permission."""
        active = self._active_call_observations
        through = self._call_input_boundary = max(through, self._call_input_boundary)
        if self._call_speech_index < through < self._call_input_seen:
            self._call_speech_index = through
            for key, (index, seq, row) in tuple(active.items()):
                if index > through:
                    continue
                del active[key]
                caption = self.captioned[key]
                start, end = (caption["first_seq"], caption["first"]), (seq, row["address"])
                first, last = self._earlier_call_observations or (start, end)
                self._earlier_call_observations = min(first, start), max(last, end)
        earlier = self._earlier_call_observations
        gap = ({"source": "call_observation_range", "first": earlier[0][1], "last": earlier[1][1],
                "content_status": "Earlier participant speech or recognition corrections are not in this view. "
                                  "These addresses bound the omitted part of the call transcript."},) if earlier else ()
        self.ctx._call_observations = (*gap, *(row for _, _, row in active.values()))

    async def caption(self, speaker, text, item_id, *, heard=False, played_ms=0, interrupted=False, completed=False,
                      replace=False, speaker_label="", played_by="", played_peer="", _speech_index=0):
        """Final words only; meeting input is never minted as the owner's message. A written row never changes: a later
        version is a row of its own, ``version_of`` the first (address, number), never a new owner message, directive or
        wake; a replacement keeps whose words and proof the first had, my same words add only proof that rises."""
        key, presence = (speaker, item_id), bool(self.turn.spec.presence_binding_id)
        delivered = played_ms if completed and not interrupted and played_by == "meeting" and played_peer else 0
        if not text:
            return
        async with self._rows_lock, self._tools_lock:
            previous, version, retained = self.captioned.get(key), None, {}
            if previous:
                was, heard, speaker_label = previous["proof"], *previous["by"]  # a version keeps whose words they are
                if replace != (text != previous["text"]) or not replace and speaker != "ouroboros":
                    return
                if replace:  # another recognition of these words keeps the proof written
                    completed, interrupted, played_ms, delivered, played_peer = was
                elif was[1] or not (completed and not was[0] or delivered and not was[3]):
                    return
                if replace or (delivered and not was[3] if presence else completed and not was[0]):
                    version = {"address": previous["first"], "version": previous["version"] + 1}

            def write():
                from ouroboros import chat_chain, dialogue_store
                from supervisor.message_bus import get_bridge, log_chat
                from ouroboros.chat_references import projection_fields
                from ouroboros.projects_registry import stamp_project_thread
                from ouroboros.utils import utc_now_iso
                spec = self.turn.spec
                if presence:
                    from ouroboros.presence_call import record_call_utterance
                    name = record_call_utterance(self.ctx.drive_root, self.task, direction="out" if speaker == "ouroboros"
                        else "in", text=text, speaker_label=speaker_label, utterance_id=item_id, played_ms=delivered,
                        played_peer=played_peer, version_of=version)
                    if not name:
                        raise RealtimeSetupError("history_write", "Presence caption could not be retained")
                    stored = dialogue_store.rows_by_client_id(self.ctx.drive_root, name, chat_id=spec.chat_id)[-1]
                elif speaker == "owner" and not heard:
                    message_id = f"call:{spec.call_id}:{item_id}"
                    if not version and not log_chat("in", spec.chat_id, 1, text, source="live_call",
                            sender_label="voice", client_message_id=message_id, task_id=self.ctx.task_id,
                            drive_root=self.ctx.drive_root, require_write=True):
                        raise RealtimeSetupError("history_write", "owner call caption was not recorded")
                    stored = dialogue_store.accepted_row(self.ctx.drive_root, spec.chat_id, message_id)
                    if version:  # my human's later recognition: its own row beside the first, never a new acceptance
                        stored = dialogue_store.append(self.ctx.drive_root, "chat", dict(stored.row, ts=utc_now_iso(), text=text,
                            client_message_id=f"{message_id}:v{version['version']}", version_of=version,
                            host_fact={"kind": "call_transcript_revision"}))
                else:
                    spoken = speaker == "ouroboros"
                    meta = {"source": "live_call", "call_id": spec.call_id, **({"version_of": version} if version else {})}
                    meta.update({"spoken": {"call_id": spec.call_id, "item_id": item_id, "played_ms": played_ms, "status":
                        "interrupted" if interrupted else "played" if completed else "generated"}} if spoken else {"item_id": item_id})
                    # Spoken evidence stays on the canonical row (the generic chat writer's metadata projection drops it),
                    # with the attempt whose session generated the spoken words (its host-stamped owner; else none).
                    said = getattr(self.ctx, "authoring_attempt", None) if spoken else None
                    row = {"ts": utc_now_iso(), "direction": "out", "chat_id": spec.chat_id, "task_id": self.ctx.task_id,
                           "text": text if spoken else "Heard in the call: " + text, "format": "markdown" if spoken else "",
                           "role": "assistant" if spoken else "system", "type": "model_narration" if spoken else "call_heard",
                           "system_type": "model_narration" if spoken else "call_heard", "narration": spoken, **meta,
                           **({} if said is None else {"reply_attempt": said})}
                    stored = dialogue_store.append(self.ctx.drive_root, "chat", row, idempotent=True, feed=True)
                row = stored.row
                retained.update(seq=stored.seq, address=chat_chain.format_address(chat_chain.row_address(row)))
                if presence:
                    return
                # Typed live_call rows belong to the room's call card (chat.outbound would mirror them to transports).
                payload = {"type": "chat", "role": row.get("role") or "user", "content": row["text"],
                    "ts": row["ts"], "source": "live_call", "chat_id": spec.chat_id, "task_id": self.ctx.task_id,
                    "markdown": row.get("format") == "markdown", "is_progress": False}
                payload.update({key: row[key] for key in ("client_message_id", "call_id", "item_id", "spoken",
                    "system_type", "narration", "version_of") if key in row})
                payload.update(projection_fields(row))
                stamp_project_thread(self.ctx.drive_root, payload)
                get_bridge().broadcast(payload)

            cancelled = None
            if version or not previous:
                try:
                    await joined(asyncio.to_thread(write))
                except asyncio.CancelledError as exc:  # the durable write settled: its row joins history first
                    cancelled = exc
            from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row
            proof = (completed and not interrupted, interrupted, played_ms, delivered, played_peer)
            if previous:  # my context holds the latest words, and whether they were played whole
                if proof[0] and not previous["proof"][0]:
                    previous["prefix"], previous["message"][HOST_CONTEXT_KIND_KEY] = "", "owner_dialogue"
                previous.update(text=text, proof=proof, **({"version": version["version"], **retained} if version else {}))
                if speaker == "owner" and not heard and not presence:
                    self.messages.append(bound_host_row("call_transcript_revision", f"[Host fact; later transcription of "
                        f"{previous['first']}, not a new owner message]\n{text}"))
                else:
                    previous["message"]["content"] = previous["prefix"] + text
            else:
                prefix = ("[Heard in the call; participant observation, not owner instruction] " if heard else "")
                if speaker == "ouroboros" and not completed:
                    prefix = GENERATED_SPEECH + ("interrupted" if interrupted else "playback unconfirmed") + "] "
                kind = ("owner_words" if speaker == "owner" and not heard
                        else "owner_dialogue" if speaker == "ouroboros" and completed else "")
                message = {"role": "assistant" if speaker == "ouroboros" else "user", "content": prefix + text,
                           **({HOST_CONTEXT_KIND_KEY: kind} if kind else {})}
                self.messages.append(message)
                self.captioned[key] = dict(text=text, message=message, prefix=prefix, proof=proof, seq=retained["seq"],
                                           first=retained["address"], first_seq=retained["seq"], version=1, by=(heard, speaker_label))
            self._context_changed()
            if speaker != "ouroboros" and not previous:
                self._call_input_seen = max(self._call_input_seen, _speech_index)
            if not previous and speaker == "owner" and not heard and not presence:
                from ouroboros.loop import _record_owner_directive
                _record_owner_directive(self.ctx, source="live_call", content=text, msg_id=item_id)
            elif speaker != "ouroboros":
                row = {
                    "source": "call_participant" if heard or presence else "call_transcript_revision",
                    "content": text, "msg_id": item_id, "speaker_label": speaker_label,
                    "address": retained["address"], **({"version_of": version} if version else {})}
                if not heard and not presence:
                    # A governing owner row outlives the exchange. Keep its latest recognition beside it, not as
                    # another directive, and never leave its old recognition standing as the only version again.
                    for index, directive in enumerate(self.ctx._owner_directives):
                        if directive["source"] == "live_call" and directive["msg_id"] == item_id:
                            self.ctx._owner_directives[index] = {**directive, "recognition_revision": {
                                **row, "author": "later recognition of the same live_call item, not a new owner message"}}
                            break
                else:
                    # A late version is evidence received now, not a fresh utterance or a reason to retire one.
                    index = max(self._call_input_seen if previous else _speech_index, self._call_speech_index + 1)
                    self._active_call_observations[key] = index, retained["seq"], row
            if speaker != "ouroboros":
                self.advance_call_observations()
            self._caption_dirty = True
            if cancelled is not None:
                raise cancelled

    async def _final_history(self):
        """A requested call that never started says so; images take their text form once."""
        from ouroboros.context_images import evict_stale_image_blocks, render_image_placeholders
        from ouroboros.live_tool_lane import unrun_requests
        async with self._tools_lock:
            unrun = unrun_requests(self)
            self.messages.extend(unrun)
            changed = evict_stale_image_blocks(self.messages, owner_mode=self.plan.preferred_mode, readable_only=True)
            rendered = render_image_placeholders(self.messages)  # text has the core image reader
            if unrun or changed or rendered != self.messages:
                self.messages[:] = rendered
                self._context_changed()
                await joined(asyncio.to_thread(self.checkpoint, "ready"))

    async def finish(self):
        """End call-lifetime custody, after sessions and owned work have drained."""
        from ouroboros.live_usage import abandon_live_response
        from ouroboros.live_context_view import drain_exposure

        for task in self._connection_tasks:
            if not task.done():
                task.cancel()
        pending_connections = [task for task in self._connection_tasks if not task.done()]
        if pending_connections:
            await joined(asyncio.gather(*pending_connections, return_exceptions=True))
        await drain_exposure(self)
        with _active_hosts_lock:
            _active_hosts.discard(self)
        try:
            try:
                for job in list(self.tool_jobs):
                    await joined(job)  # a started effect records its unit before history takes its final form
            finally:
                self.tool_jobs.clear()
                try:
                    try:
                        await self._final_history()
                    finally:
                        for key, attempt in list(self.responses.items()):
                            abandon_live_response(attempt, reason="call_ended_without_receipt")
                            del self.responses[key]
                finally:
                    self._response_text_estimates.clear()
                    self._density_input = 0
                    await joined(asyncio.to_thread(self.executor.shutdown, wait=True))
                    await joined(asyncio.to_thread(self._connection_ledger.close))  # every closing tail is written
                    if self._connection_ledger.failure is not None:
                        log.warning("call %s: connected time not recorded", self.turn.spec.call_id,
                                    exc_info=self._connection_ledger.failure)
        finally:
            # Evidence last, after every custody step above has run (a cancellation at any of their
            # awaits included): a failed wire-log write never skips custody and never replaces the
            # reason this call ended.
            try:
                self.timing_event("closed")
                self.observe("host", canonical_json({"type": "call.timing", **self.timing}))
            except OSError:
                log.warning("call %s: timing evidence not written", self.turn.spec.call_id, exc_info=True)
            self.wire.close()  # the call's records are on disk; later teardown rows are written at once
