"""Fair physical-call admission shared by the processes of one installation.

The owner's limit (``settings_scales.MODEL_CAP_KEY``: blank uses one for a local engine and no limit
elsewhere; <=0 disables) belongs to one wire model on a resolved provider, account and endpoint,
across roles and every process of the installation. A local engine is the built-in model or the person's
own server that stated itself one (``stated_local_engine``): its queue is its server's,
every model, role and surface it serves, since they share its one computation; an unstated private
address (a gateway to a cloud model, an unknown proxy) keeps the per-model queue of any other route.
Routes the managed Claudexor engine serves are not queued here: that one daemon is
already the shared admission point for its accounts (quota-aware routing and
rotation), and a host cap would only shrink an install's parallel work to the cap
across all its models. Callers bind their deadline with
``model_call_scope``; adapters take ``model_call_slot(route=target)`` INSIDE the
physical sender, so retries, tools, backoff and abandoned logical waits own no slot.
The built-in server's own count of a request (``/extras/measure_chat``) waits on the same inference
lock as a generation, so while it computes one request at a time (no number chosen, or the owner's one)
no count opens its connection outside this queue (``measurement_slot``), holding the slot for the count
alone: the sender takes its own, and a count whose answer is only advice declines a busy slot instead of
standing behind the generation that holds it.
A waiter has no clock of its own: it keeps its place until a slot frees, its caller's
deadline passes, or Stop, Pause or the dispatch fence it already polls ends it. The work
is never sent elsewhere for waiting (``loop_transport.fallback_chain_allowed``); while it
waits it says so through the note its loop bound (``slot_wait_notes``).

``state/model_concurrency/<route digest>/`` contains zero-byte ``*.ticket`` and
``*.slot`` files (``*.held``: a background holder of a local engine that cannot give way, one strict send):
their names carry enqueue ordinal, PID and a random identity.
Under a short portable ``queue.lock``, the first live ticket may become a slot
only below the current cap. A call of a turn the owner awaits sorts ahead of every
background ticket that has not started (a background ordinal carries an offset);
each kind keeps its arrival order, and a started call keeps its slot.
A process-local counter avoids contending on that lock
while this process already fills the cap. Lowering the cap drains existing calls;
it never replaces the pool or evicts a live holder. A passed deadline refuses, never bypasses.

On a local engine a background call that holds a slot gives it up when a call of a turn the owner
awaits waits for one (``_Waiter.must_yield``): its connection is shut (``net_transport.SendCut``), the
engine stops at its next batch, and the send raises ``YieldedToOwnerTurn``; its attempt is recorded
settled and the same prepared request goes again behind that turn (``llm_attempt._execute_candidate``), read again
as after a wait in line (``limit_physical_send``).
The event is the owner's call arriving, never a clock or a count. One strict send
(``transport_custody.single_physical_send``) is never cut, and an answer the server gave is never replaced.

Release/cancellation removes its file; admission sweeps files whose PID is dead.
No age expires a live call. Empty route directories remain (one per used route),
with no history/counter file. One host/PID namespace is required; remote work that
outlives its dead host and conservative PID-reuse retention are outside this cap.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from ouroboros.config import runtime_setting
from ouroboros import platform_layer
from ouroboros.transport_custody import ProviderNotDispatched, YieldedToOwnerTurn, single_physical_send_active

_POLL_SEC = 0.05
_BACKGROUND = 10 ** 18  # a background ticket's ordinal offset: an awaited turn's ticket sorts ahead of it
_LOCK = threading.Lock()
_LOCAL: dict[tuple[int, str], _LocalRoute] = {}
_DEADLINE = contextvars.ContextVar("model_slot_deadline", default=None)
_TEST_UNTIL = contextvars.ContextVar("provider_test_admission_until", default=None)
_NOTE = contextvars.ContextVar("model_slot_note", default=None)
_AWAITED = contextvars.ContextVar("model_slot_owner_action", default=False)


class ModelSlotUnavailable(ProviderNotDispatched):
    """Capacity admission did not complete; no provider request was sent."""

    code = "model_capacity_unavailable"
    retryable = False


class ModelSlotTimeout(ModelSlotUnavailable, TimeoutError):
    """The caller's deadline passed before dispatch, possibly after acquiring a slot."""

    def __init__(self, message: str, *, slot_acquired: bool = False, queued: bool = True):
        super().__init__(message)
        self.slot_acquired = slot_acquired
        self.queued = queued


class ModelSlotCancelled(ModelSlotUnavailable):
    """The waiter was cancelled before dispatch."""


def capacity_refusal(usage: object) -> bool:
    """Whether a turn's latest attempt is this limiter's refusal (no slot, nothing sent) or a slot it gave to a turn
    the owner awaits (``YieldedToOwnerTurn``), from the per-failure code ``loop_llm_call`` stamps. It words the
    outcome and keeps the work on its route: the install's own queue is no failure of the model, so it never opens
    the fallback list (``loop_transport.fallback_chain_allowed``). Silent about the episode's earlier attempts."""
    return isinstance(usage, dict) and str(usage.get("_last_llm_provider_code") or "") in (
        ModelSlotUnavailable.code, YieldedToOwnerTurn.code)


@contextlib.contextmanager
def owner_action_calls():
    """Rank the calls made in this context as a turn the owner awaits: an action the owner took and waits for the
    answer of outside a turn (the Settings Test, of the built-in model ``local_model_probe`` and of a provider or the
    owner's own server ``llm_probe.probe_provider_readiness``), or a call of such a turn or action carried to another
    process (``owner_awaits``). It queues with the owner's turns in arrival order, a background holder gives it the
    slot, and it is never cut for another."""
    token = _AWAITED.set(True)
    try:
        yield
    finally:
        _AWAITED.reset(token)


def _owner_awaits() -> bool:
    """This call belongs to a turn the owner awaits or to an action of theirs (``owner_action_calls``); an unreadable
    binding queues it as background."""
    if _AWAITED.get():
        return True
    try:
        from ouroboros.model_wait import owner_awaits_current_call

        return owner_awaits_current_call()
    except Exception:
        return False


def owner_awaits() -> bool:
    """The rank of this context, for a call carried to another process: that process holds none of this one's turn,
    so the call takes this rank with it and is made there under ``owner_action_calls`` when it is true
    (``tools.vision_process``)."""
    return _owner_awaits()


class _LocalRoute:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0


def _chosen_cap() -> int | None:
    """The owner's number of requests at once per model, ``None`` while none is chosen."""
    from ouroboros.config import SETTINGS_PATH
    from ouroboros.settings_integrity import (
        SettingsDocumentUnknown, entry_setting, process_launch_value, read_settings_json_strict,
    )
    from ouroboros.settings_scales import MODEL_CAP_KEY, model_cap_value, unchosen_saved_document

    # Capacity belongs to the install. A missing file or key exposes the launch choice; an unreadable file proves
    # no removal, so keep the process's last applied value. The strict snapshot pin still applies.
    try:
        saved = unchosen_saved_document(read_settings_json_strict(SETTINGS_PATH) or {})
    except (SettingsDocumentUnknown, OSError, ValueError):
        return model_cap_value(runtime_setting(MODEL_CAP_KEY, ""))
    if MODEL_CAP_KEY in saved:
        return model_cap_value(saved[MODEL_CAP_KEY])
    return model_cap_value(entry_setting(MODEL_CAP_KEY, "", environ={MODEL_CAP_KEY: process_launch_value(MODEL_CAP_KEY, "")}))


def _cap(engine: bool = False) -> int:
    from ouroboros.settings_scales import MODEL_CAP_LOCAL

    cap = _chosen_cap()
    return (MODEL_CAP_LOCAL if engine else 0) if cap is None else cap


def enabled(engine: bool = False) -> bool:
    return _cap(engine) > 0


def _server_queue_window(target):
    """Use only the server's own statement. Never lend an alias the size or a permission."""
    from ouroboros import capability_evidence as ce
    from ouroboros.server_window import SOURCE_SERVER_METADATA

    root = ce.canonical_evidence_root()
    identity = target.get("capability_route") or target
    evidence = ce.probe(root, provider=target.get("provider", ""),
                        model=str(identity.get("model") or target.get("usage_model") or ""),
                        base_url=identity.get("base_url", ""), allow_fetch=False, target=target,
                        api_key=target.get("api_key", ""), include_response_limit=False)
    aliases = target.get("_queue_aliases", ())
    if not aliases:
        return SOURCE_SERVER_METADATA in (evidence.source, (evidence.server_window or {}).get("source"))
    # Compare the same set in either direction. The newest actual statement decides, never an owner's override.
    probes = ce._read(root).get("probes") or {}
    rows = (probes.get(key) for key in (evidence.route_fp, *aliases))
    confirmed = (row for row in rows if row and row.get("status") == ce.STATUS_CONFIRMED
                 and row.get("window_tokens", 0) > 0 and not str(row.get("detail", "")).startswith("Ollama /api/"))
    latest = max(confirmed, key=lambda row: (row.get("ts", ""), row.get("route_fp", "")), default={})
    return latest.get("source") == SOURCE_SERVER_METADATA


def stated_local_engine(target, *, include_capacity: bool = True) -> bool:
    """Read saved engine evidence without a network probe. The built-in model qualifies. For a private or tailnet
    compatible route, use the identified program (``llm_ollama_guard.checked_program``) or, for native Ollama,
    the ``local_model`` fact from its model-specific ``/api/show`` record. The current send's observation wins.
    A native model can be unloaded or hosted in the cloud, so its serving window never decides locality.

    Queue policy also accepts another compatible server's stated window (including the statement beneath an owner
    acknowledgement): calls sharing a computation should yield to a waiting human, including over project naming.
    An executor label must pass ``include_capacity=False`` because a relay can report a hosted model's window too.
    An unreadable record or a private address alone establishes neither."""
    if not isinstance(target, dict):
        return False
    if str(target.get("provider") or "").strip().lower() == "local":
        return True
    from ouroboros.llm_openai_compatible import local_server_route

    if not local_server_route(target):
        return False
    try:
        from ouroboros import capability_evidence as ce
        from ouroboros.llm_ollama_guard import checked_program
        from ouroboros.llm_ollama_policy import native_target_key
        from ouroboros.server_window import PROGRAM_DOCUMENTS

        observed = target.get("_test_observed_program")
        if observed in (None, "ollama"):
            record = target.get("ollama_record")
            if not isinstance(record, dict) and observed is None:
                record = (ce._read(ce.canonical_evidence_root()).get("native_protocols") or {}).get(native_target_key(target))
            record = record if isinstance(record, dict) else {}
            if observed == "ollama" or record.get("protocol") == "ollama":
                return target.get("ollama_local_model", record.get("local_model")) is True
        # A Test's own read replaces the saved program, not the server's separate capacity evidence.
        program = checked_program(target) if observed is None else observed
        if any(program == name for name, _path, _shaped in PROGRAM_DOCUMENTS):
            return True
        return include_capacity and _server_queue_window(target)
    except Exception:
        return False


def model_has_stated_local_engine(model: str, settings: dict, *, use_local: bool | None = None) -> bool:
    """Project an executor's saved locality evidence, excluding capacity-only observations, without probing."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_models import provider_for_model

    provider = provider_for_model(model, use_local=use_local)
    if provider != "openai-compatible":
        return provider == "local"
    try:
        return stated_local_engine(resolve_target(model, settings, require_configured=True), include_capacity=False)
    except ConnectionUnavailable:
        return False  # no known locality for a missing or disabled connection


def _local_engine(use_local: bool, route: dict | None) -> bool:
    """The built-in model, or a route to a server that stated itself a local engine and that this process reaches
    directly (``net_transport.reaches_directly``, by the send's own no-proxy setting where its check recorded one,
    ``llm_ollama._gate``, else this process's): only such a send can be cut. Read once per slot."""
    if use_local or not stated_local_engine(route):
        return use_local
    if str(route.get("provider") or "").strip().lower() == "local":
        return True  # the built-in model, wherever its route is spelled
    from ouroboros.net_transport import reaches_directly
    from ouroboros.utils import transport_no_proxy

    return reaches_directly(route, route.get("ollama_probe_no_proxy", transport_no_proxy()))


@contextlib.contextmanager
def slot_wait_notes(note: Callable[[float, bool], None] | None):
    """Bind a work's note for a queued send: ``note(waited_sec, False)`` when the send first finds its queue full and
    at ``NETWORK_WAIT_NOTE_INTERVAL_SEC`` while it waits, ``note(waited_sec, True)`` once when it gets its slot. A send
    that never queued notes nothing. A note is a record only: it never ends or shortens the wait."""
    token = _NOTE.set(note)
    try:
        yield
    finally:
        _NOTE.reset(token)


def note_wait(started: float, noted: float | None, *said: Any, patient: bool = False) -> float | None:
    """Give the bound work its note of a wait before a send, unless the last one (``noted``) is younger than the note
    interval; ``patient``: the first one waits an interval too. Returns when it was last given."""
    from ouroboros.config import NETWORK_WAIT_NOTE_INTERVAL_SEC

    note, now, since = _NOTE.get(), time.monotonic(), started if patient and noted is None else noted
    if note is None or (since is not None and now - since < NETWORK_WAIT_NOTE_INTERVAL_SEC):
        return noted
    with contextlib.suppress(Exception):  # a note never ends a wait or a send
        note(now - started, *said)
    return now


def _end_wait_under_pause() -> None:
    """A send that still waits has started nothing at its provider, so Pause ends its wait, whoever holds it already;
    an unreadable fence is no Pause and names its gap."""
    from ouroboros.llm_attempt import _PhysicalSendNotStarted
    from ouroboros.owner_pause import RAIL_OWNER_PAUSE, scope_fence

    if fence := scope_fence():
        raise _PhysicalSendNotStarted(fence["reason"] if fence.get("state") == "unknown" else RAIL_OWNER_PAUSE)


def engine_wait_turn(started: float, noted: float | None, code: str, server_engine: str = "") -> float | None:
    """One more turn of a call's wait for its Claudexor engine, nothing of it sent: Pause ends the wait, and the work
    is told of a live process at work on that engine after the first turn, of any other silence after a note interval."""
    _end_wait_under_pause()
    engine = f"Claudexor engine on {server_engine}" if server_engine else "local Claudexor engine"
    work = {"runtime_install_in_progress": "being installed", "daemon_starting": "still starting",
            "daemon_recovery_only": "still starting"}.get(code)
    return note_wait(started, noted, False, f"The {engine} is {work or 'not answering'}; this request waits for it",
                     patient=not work)


@contextlib.contextmanager
def model_call_scope(model: str, use_local: bool = False, deadline_ts: float | None = None, *,
                     test_timeout: float | None = None):
    """Carry a caller's wait bound. Test also bounds preparation when there is no queue."""
    deadlines = [value for value in (_DEADLINE.get(), deadline_ts) if value is not None]
    if test_timeout is not None:
        until = time.monotonic() + test_timeout
        prior = _TEST_UNTIL.get()
        test = _TEST_UNTIL.set(until if prior is None else min(until, prior))
    token = _DEADLINE.set(min(deadlines) if deadlines else None)
    try:
        yield
    finally:
        _DEADLINE.reset(token)
        if test_timeout is not None:
            _TEST_UNTIL.reset(test)


def _managed(route: dict | None) -> bool:
    """A route the managed Claudexor engine serves (its daemon arbitrates accounts itself)."""
    return isinstance(route, dict) and str(route.get("provider") or "") == "claudexor"


def _local_port(port: int | None = None) -> int:
    """The port the built-in server this caller's own client reaches listens on (``local_dispatch_port``);
    another port is another server, named explicitly by the caller that starts one there."""
    from ouroboros.local_model import local_dispatch_port

    return int(local_dispatch_port() if port is None else port)


def _route_digest(model: str, use_local: bool, route: dict | None, engine: bool | None = None) -> str:
    if route is None:
        if use_local:
            route = {"provider": "local"}
        else:
            # Compatibility for standalone callers. Physical adapters always pass
            # their actual target, including client-specific endpoint/key overrides.
            from ouroboros.llm import LLMClient
            route = LLMClient().resolve_remote_target(model)
    provider = str(route.get("provider") or "unknown")
    endpoint = str((route.get("local_dispatch_base_url") if provider == "local" else None)
                   or route.get("base_url") or "").strip()
    if provider == "local" and not endpoint:
        # The lane's target spells no endpoint: its own client reaches the port the environment names
        # (``local_model.local_dispatch_port``, the launcher's), so that server is the one this queue belongs
        # to — never a settings projection or a deployment policy the send itself does not follow.
        endpoint = f"http://127.0.0.1:{_local_port()}/v1"
    if _local_engine(use_local, route) if engine is None else engine:
        identity = ["local_engine", engine_address(endpoint)]  # every model, role and surface the engine serves
    elif wire_model := route.get("resolved_model"):
        from ouroboros.credential_refusal import capacity_account
        from ouroboros.llm_ollama import ollama_chat_url
        from ouroboros.llm_ollama_guard import endpoint_id
        from ouroboros.net_transport import slot_base_url

        # Only stable account and dispatch facts: a display name or a per-request preference cannot create a pool.
        if (route.get("ollama_record") or {}).get("protocol") == "ollama" and endpoint:
            endpoint = ollama_chat_url(route)
        endpoint = slot_base_url(route, endpoint)
        identity = [provider, endpoint_id(endpoint) or endpoint.rstrip("/"), capacity_account(route), str(wire_model)]
    else:
        # Compatibility for targets that do not carry a resolved wire model.
        account = {key: str(route.get(key) or "") for key in ("api_key", "user", "password", "credential_profile_id")}
        identity = [provider, str(route.get("source") or ""), endpoint.rstrip("/"), account, str(model or "")]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def engine_address(endpoint: str) -> str:
    """A local engine's queue key: its server's address alone (``/v1`` and the native path one, its loopback names one),
    never the model or a credential. The naming check reads the same key (``project_naming``)."""
    import httpx

    from ouroboros.server_window import one_loopback_name, server_root

    try:
        url = httpx.URL(str(endpoint or "").strip())
        # Strip the API suffix from the path only. A trailing slash in a tenant query is data.
        base = str(url.copy_with(query=None, fragment=None))
        return one_loopback_name(server_root(base)) + ("?" + url.query.decode("ascii") if url.query else "")
    except (httpx.InvalidURL, ValueError):
        return one_loopback_name(server_root(str(endpoint or "").strip()))


def _queue_root() -> Path:
    from ouroboros.config import resolve_data_dir
    return resolve_data_dir() / "state" / "model_concurrency"


class _Waiter:
    def __init__(self, model, use_local, deadline_ts, route, cancel_event, check, engine=None):
        self.check = check
        self.cancel_event = cancel_event
        deadlines = [float(deadline) for deadline in (_DEADLINE.get(), deadline_ts) if deadline is not None]
        self.model, self.use_local = str(model or ""), bool(use_local)
        self.engine = _local_engine(use_local, route) if engine is None else bool(engine)
        self.started = time.monotonic()
        # No clock of its own: only the caller's deadline bounds the wait (None: until a slot, Stop or Pause).
        self.until = self.started + max(0.0, min(deadlines) - time.time()) if deadlines else None
        if (until := _TEST_UNTIL.get()) is not None:
            self.until = until if self.until is None else min(self.until, until)
        self.queued, self.noted = False, None
        self.directory = _queue_root() / _route_digest(model, use_local, route, self.engine)
        self.path: Path | None = None
        self.ordinal: int | None = None
        self.acquired = False
        self.awaited = _owner_awaits()
        # A background holder of a local engine under one strict send is never cut: it holds ``.held``, a holder
        # admission counts and no call of the owner's turn picks to give way (``must_yield``).
        self.held = self.engine and not self.awaited and single_physical_send_active()
        key = (os.getpid(), str(self.directory))
        with _LOCK:
            self.local = _LOCAL.setdefault(key, _LocalRoute())

    def remaining(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise ModelSlotCancelled(f"Model slot wait cancelled before dispatch{self._subject()}; the request was not sent")
        if self.check is not None:
            self.check()
            if self.path is not None:  # accounting's executor handoff precedes this queue
                _end_wait_under_pause()
        return self.time_left()

    def time_left(self):
        if self.until is None:
            return math.inf
        remaining = self.until - time.monotonic()
        if remaining <= 0:
            elapsed = time.monotonic() - self.started
            reason = ("Model admission expired after a slot was acquired" if self.acquired
                      else "Model slot wait expired before dispatch")
            outcome = "" if self.acquired else "; no slot was acquired"
            raise ModelSlotTimeout(f"{reason}{self._subject()}{outcome} within {elapsed:.0f} s "
                                   "(the caller's deadline); the request was not sent", slot_acquired=self.acquired)
        return remaining

    def note(self, admitted=False):
        """Tell the bound work that this send waits in line (at once, then at the note interval), and how long it
        waited when it gets its slot."""
        if self.queued:
            self.noted = note_wait(self.started, None if admitted else self.noted, admitted)

    def _subject(self):
        return f": model {self.model}" if self.model else ""

    def _live_files(self):
        files = []
        alive = {}
        for path in self.directory.iterdir():
            if path.suffix not in {".ticket", ".slot", ".held"}:
                continue
            try:
                ordinal, pid, _identity = path.stem.split("-")
                pid = int(pid)
                ordinal = int(ordinal)
            except ValueError as error:
                raise ModelSlotUnavailable("Invalid model slot record") from error
            if pid not in alive:
                alive[pid] = platform_layer.pid_is_alive(pid)
            if alive[pid]:
                files.append((ordinal, path))
            else:
                path.unlink(missing_ok=True)
        return files

    def step(self):
        self.remaining()
        cap = _cap(self.engine)
        if cap <= 0:
            return True
        with self.local.lock:
            # Register EVERY waiter before taking the local fast path; otherwise
            # a new process could repeatedly jump ahead of local waiting threads.
            if self.path is not None and self.local.active >= cap:
                self.queued = True
                return False
            lock_path = self.directory / "queue.lock"
            outcome = {}
            fd = platform_layer.acquire_exclusive_file_lock(
                lock_path, timeout_sec=0, owner_aware_stale=True, outcome=outcome)
            if fd is None:
                if outcome.get("reason") == "contention":
                    return False
                raise ModelSlotUnavailable("Model slot queue could not be locked (platform outcome "
                                           f"{outcome.get('reason', 'unknown')}, errno {outcome.get('errno')})")
            try:
                self.remaining()
                files = self._live_files()
                if self.path is None:
                    sequence = max((number % _BACKGROUND for number, _ in files), default=0) + 1
                    ordinal = sequence if self.awaited else _BACKGROUND + sequence
                    self.ordinal = ordinal
                    self.path = self.directory / f"{ordinal:020d}-{os.getpid()}-{uuid.uuid4().hex}.ticket"
                    # All facts live in the filename: O_EXCL publishes a complete
                    # record even if the process dies immediately after creation.
                    self.path.touch(exist_ok=False)
                    files.append((ordinal, self.path))
                tickets = sorted(path.name for _, path in files if path.suffix == ".ticket")
                holders = sum(path.suffix in (".slot", ".held") for _, path in files)
                if holders >= cap or tickets[0] != self.path.name:
                    self.queued = True  # a full queue, not a busy lock: the work may say it waits
                    return False
                slot = self.path.with_suffix(".held" if self.held else ".slot")
                self.path.rename(slot)
                self.path = slot
                self.local.active += 1
                self.acquired = True
                return True
            finally:
                platform_layer.release_exclusive_file_lock(lock_path, fd)

    def close(self):
        with self.local.lock:
            if self.path is not None:
                self.path.unlink(missing_ok=True)
                self.path = None
            if self.acquired:
                self.local.active -= 1
                self.acquired = False

    def must_yield(self) -> bool:
        """Whether this background holder of a local engine's slot gives it up now: a call of a turn the owner awaits
        waits on this queue while every slot is held, and this holder is among the latest-started background holders
        that can give way (``.slot``; a ``.held`` one holds a slot and is never picked), as many as the slots that call
        needs (``live holders + waiting awaited calls - cap``, the cap read now, so a lowered one counts too). A read
        of the names alone (no lock, nothing removed: a dead PID's file is the next admission's to sweep, and it is no
        holder or waiter here); an awaited holder never yields."""
        if self.awaited or not self.acquired or self.ordinal is None or not self.engine:
            return False
        waiting, background, holders, alive = 0, [], 0, {}
        try:
            names = [path.name for path in self.directory.iterdir()]
        except OSError:
            return False
        for name in names:
            stem, _, suffix = name.rpartition(".")
            try:
                ordinal, pid, _identity = stem.split("-")
                ordinal, pid = int(ordinal), int(pid)
            except ValueError:
                continue
            if suffix not in ("ticket", "slot", "held"):
                continue
            if pid not in alive:
                alive[pid] = platform_layer.pid_is_alive(pid)
            if not alive[pid]:
                continue
            if suffix != "ticket":
                holders += 1
                if suffix == "slot" and ordinal >= _BACKGROUND:
                    background.append(ordinal)
            elif ordinal < _BACKGROUND:
                waiting += 1
        if not waiting:
            return False  # no owner's call waits: the settings document is not read
        cap = _cap(self.engine)
        need = holders + waiting - cap
        return cap > 0 and need > 0 and self.ordinal in sorted(background, reverse=True)[:need]


class _YieldWatch:
    """While a background call holds a slot of a local engine, a thread of its sender reads the queue (``_POLL_SEC``,
    the step every waiter already polls at) and, when ``must_yield``, cuts the send: its connection closes, the engine
    stops at its next batch, the waiting call of the owner's turn takes the slot. The event is the owner's call
    arriving, not a clock: no wait, count or "almost done" decides it."""

    def __init__(self, waiter: _Waiter, cut):
        self.waiter, self.cut, self.stopped = waiter, cut, threading.Event()
        self.thread = threading.Thread(target=self._run, name="model-slot-yield", daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stopped.wait(_POLL_SEC):
            try:
                if self.waiter.must_yield():
                    self.cut.cut()
                    return
            except Exception:  # an unreadable queue cuts nothing; the call keeps its slot
                pass

    def stop(self):
        self.stopped.set()


@contextlib.contextmanager
def model_call_slot(model: str, use_local: bool = False, deadline_ts: float | None = None,
                    *, route: dict | None = None, cancel_event=None, check: Callable | None = None, cut=None,
                    waited: bool = False):
    """Hold capacity for ONE physical send; cancel/check is polled while waiting.

    ``route`` is the adapter's resolved target, never a requested model alias.
    The owning sender must exit this context, even if its caller stops waiting. Yields ``(waited, check)``;
    ``check`` validates the held admission after preparation, including one that acquired a slot at once.
    ``cut`` (``net_transport.SendCut``): a background holder's send to a local engine is cut when a call of a turn the
    owner awaits needs the slot (``_YieldWatch``). ``waited``: the request already waited behind a turn it gave its slot
    to (``limit_physical_send``), so its send takes the checks of one that waited here even when its slot is free at
    once. Without a queue the held admission check is absent.
    """
    engine = not _managed(route) and _local_engine(use_local, route)
    if _managed(route) or not enabled(engine):
        yield waited, None
        return
    waiter = _Waiter(model, use_local, deadline_ts, route, cancel_event, check, engine)
    watch = None
    try:
        try:
            while not waiter.step():
                waited = True
                waiter.note()
                delay = min(_POLL_SEC, waiter.remaining())
                if cancel_event is not None:
                    cancel_event.wait(delay)
                else:
                    time.sleep(delay)
        except ModelSlotUnavailable:
            raise
        except OSError as error:
            raise ModelSlotUnavailable("Model slot storage unavailable") from error
        waiter.time_left()
        waiter.note(admitted=True)
        if cut is not None and engine and not waiter.awaited:
            watch = _YieldWatch(waiter, cut)
        yield waited, waiter.remaining
    finally:
        if watch is not None:
            watch.stop()
        waiter.close()


@contextlib.asynccontextmanager
async def model_call_slot_async(model: str, use_local: bool = False, deadline_ts: float | None = None,
                                *, route: dict | None = None, check: Callable | None = None, cut=None,
                                waited: bool = False, unsent: bool = False):
    """Same queue with cancellable async waits, with no orphan acquiring thread. ``unsent``: the caller is the accounted
    sender of the attempt its context dispatched, whose send has not begun (``limit_physical_send``), so a cancellation
    in line ends that attempt unsent (``_usage_wait.presend_gate``). Any other caller's stays the plain cancellation:
    the attempt its context last dispatched can be one whose bytes already left. In the sync sender only a repeat's wait
    watches its caller (``cancel_event``) and ends unsent (``ModelSlotCancelled``) once that caller left; a first send's
    sync wait does not watch its caller."""
    from ouroboros._usage_wait import presend_gate

    engine = not _managed(route) and _local_engine(use_local, route)
    if _managed(route) or not enabled(engine):
        yield waited, None
        return
    waiter = _Waiter(model, use_local, deadline_ts, route, None, check, engine)
    watch = None
    try:
        try:
            with presend_gate() if unsent else contextlib.nullcontext():
                while not waiter.step():
                    waited = True
                    waiter.note()
                    await asyncio.sleep(min(_POLL_SEC, waiter.remaining()))
        except ModelSlotUnavailable:
            raise
        except OSError as error:
            raise ModelSlotUnavailable("Model slot storage unavailable") from error
        waiter.time_left()
        waiter.note(admitted=True)
        if cut is not None and engine and not waiter.awaited:
            watch = _YieldWatch(waiter, cut)
        yield waited, waiter.remaining
    finally:
        if watch is not None:
            watch.stop()
        waiter.close()


def reset_for_tests() -> None:
    """Reset only process-local counters; never delete another process's claims."""
    with _LOCK:
        _LOCAL.clear()


def _after_queue(after_wait: Callable | None, admission: Callable | None) -> None:
    """After a wait: the sender's own re-read, when its slot was the wait, then its caller's admission of the prepared
    request (``physical_attempt_context.with_queue_wait_admission``); either raises a typed not-dispatched error."""
    if after_wait:
        after_wait()
    if admission:
        admission()


def _answered(error: Exception) -> bool:
    """``error`` carries an answer the server gave: a status it sent back (``httpx.HTTPStatusError``,
    ``openai.APIStatusError``, a stream's error frame, a refusal typed from one, ``llm_ollama._http_error``) or
    complete wire judged unusable (``stream_rejected``). A broken connection carries neither."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return type(status) is int or getattr(error, "stream_rejected", False) is True


def _yielded(cut, error: Exception, started: float | None = None) -> Exception:
    """The error of a send the cut reached as what it is (``YieldedToOwnerTurn``, raised ``from None``: the cut
    stream's own facts, a stream cut after its first token among them, would read through ``__cause__`` as an unknown
    outcome); any other error stays its own, and so does an answer the server gave, whenever the cut came
    (``_answered``). The cut send's error type stays on it for diagnostics, and the time its dispatch measured
    (``_usage_response.stamp_physical_timing``) for its record: its sender's own, else the time since ``started``, the
    moment its send began (a sender that measures none: the built-in model's, native Ollama's)."""
    if cut is None or not cut.severed or isinstance(error, YieldedToOwnerTurn) or _answered(error):
        return error
    yielded = YieldedToOwnerTurn("Gave the model on this computer to a turn the owner awaits; this request goes again "
                                 "after it (sent, no answer)", cut_error=type(error).__name__)
    if (timing := getattr(error, "_physical_timing", None)) is not None:
        yielded._physical_timing = timing
    elif started is not None:
        from ouroboros._usage_response import stamp_physical_timing

        stamp_physical_timing(yielded, started)
    return yielded


def limit_physical_send(route: dict, send: Callable, *, after_wait: Callable | None = None,
                        prepare_send: Callable | None = None) -> Callable:
    """Wrap the actual sender, preserving accounting's late-sender ownership. A send carries a cut
    (``net_transport.SendCut``) unless it is one strict send (``single_physical_send``): on a local engine a
    background one gives its slot up when a call of a turn the owner awaits needs it (``_YieldWatch``), and the
    error its shut connection raises becomes ``YieldedToOwnerTurn``; an answer the server gave stays as it is, and
    only an ``Exception`` is read (a cancellation or an exit stays its own). The wrapper is the one the executor calls
    again for the same prepared request after such a yield (``llm_attempt._execute_candidate``): that request predates
    the turn it gave way to, so each later send of it passes what a send that waited in line passes, its caller's
    admission on both sides of the sender's own re-read (``after_wait``), before its cut, even when its slot is free at
    once; in a worker thread whose caller stopped awaiting it (``_usage_wait.caller_left``) it ends in line, not sent
    (``ModelSlotCancelled``). A send whose accounting waited since this wrapper was made
    (``_usage_wait.presend_wait_generation``), or whose call waited before it (``physical_attempt_context
    .waited_admission``), passes that admission alone, with its slot free or without a queue.
    ``prepare_send(waited)`` may prepare a per-invocation sender under the held slot, between two such admissions too;
    an async sender takes an async preparer. The deadline is rechecked before that sender can observe a dispatch.
    The cut reaches a send only while its route, as that re-read leaves it, is still a local engine's."""
    from ouroboros._usage_wait import _CANCEL, presend_read_off_loop, presend_wait_generation
    from ouroboros.llm_attempt import require_physical_dispatch_window
    from ouroboros.net_transport import SendCut, send_cut_scope
    from ouroboros.physical_attempt_context import note_admission_wait, waited_admission
    from ouroboros.transport_custody import single_physical_send_active

    model = str(route.get("usage_model") or route.get("resolved_model") or "")
    local = str(route.get("provider") or "") == "local"
    gave_way = []  # an attempt of this prepared request gave its slot to a turn the owner awaits
    prepared_generation = presend_wait_generation()

    def admission(waited):  # its caller's, once this call waited: in line here, on accounting or before this sender
        if waited or presend_wait_generation() != prepared_generation:
            note_admission_wait()
        return waited_admission()

    def own_cut(cut):  # the send's own facts, read again at its slot: a route that is no local engine's now (a tag
        return cut if cut is not None and _local_engine(local, route) else None  # gone to a cloud model) is never cut

    def yielded_or_own(cut, error, started):
        yielded = _yielded(cut, error, started)
        if isinstance(yielded, YieldedToOwnerTurn):
            gave_way.append(True)
        return yielded

    def check_send(admission_check):
        (admission_check or require_physical_dispatch_window)()
        if admission_check is None and (until := _TEST_UNTIL.get()) is not None and time.monotonic() >= until:
            raise ModelSlotTimeout("Test expired before dispatch; the request was not sent", queued=False)

    def dispatch():
        cut = None if single_physical_send_active() else SendCut()
        caller = _CANCEL.get() if gave_way else None  # a repeat's worker: set once its caller stopped awaiting
        with model_call_slot(model, local, route=route, check=require_physical_dispatch_window, cut=cut,
                             waited=bool(gave_way), cancel_event=caller) as (waited, admission_check):
            if (prepare_send or waited and after_wait) and (admit := admission(waited)):
                admit()  # before the sender reads the network, as well as after
            sender = prepare_send(waited) if prepare_send else send
            _after_queue(after_wait if waited else None, admission(waited))
            with send_cut_scope(own_cut(cut)):
                check_send(admission_check)
                started = time.monotonic()
                try:
                    return sender()
                except Exception as error:
                    yielded = yielded_or_own(cut, error, started)
                    if yielded is error:
                        raise
                    raise yielded from None

    async def dispatch_async():
        cut = None if single_physical_send_active() else SendCut()
        async with model_call_slot_async(model, local, route=route, check=require_physical_dispatch_window,
                                         cut=cut, waited=bool(gave_way), unsent=True) as (waited, admission_check):
            if (prepare_send or waited and after_wait) and (admit := admission(waited)):
                await presend_read_off_loop(admit)
            sender = await prepare_send(waited) if prepare_send else send
            reread, admit = after_wait if waited else None, admission(waited)
            if reread or admit:
                await presend_read_off_loop(lambda: _after_queue(reread, admit))
            with send_cut_scope(own_cut(cut)):
                check_send(admission_check)
                started = time.monotonic()
                try:
                    return await sender()
                except Exception as error:
                    yielded = yielded_or_own(cut, error, started)
                    if yielded is error:
                        raise
                    raise yielded from None

    return dispatch_async if inspect.iscoroutinefunction(send) else dispatch


def built_in_route(port: int | None = None) -> dict:
    """The queue identity of the built-in server's one model, shared by its generations and its own count.

    The shape a local send's target has (``llm_local._build_local_candidate``) for the model that server
    serves, so a generation — the lane's, or the Settings Test's probe — and a count of that server name one
    queue: any other spelling would stand beside the request holding the inference lock. ``port`` is the
    address the caller's own client reaches: the lane's configured one here, the running manager's actual one
    for a probe (``local_model.start_server`` accepts a port, and a server started elsewhere can differ from
    it). Another port is another server, therefore another queue."""
    return {"provider": "local", "usage_model": "local-model", "base_url": f"http://127.0.0.1:{_local_port(port)}/v1"}


def _attempt_measurement_slot(model: str, route: dict) -> _Waiter | None:
    """One attempt at the built-in server's slot: the held waiter, or ``None`` while this process holds nothing.

    Anything short of holding it — a generation on the one slot, a ticket ahead, a control fence, an unreadable
    queue or a passed deadline — is ``None`` with no record left behind: the count this serves is advice, so its
    answer is the caller's own estimate or unavailable fact, never a refusal."""
    from ouroboros.llm_attempt import require_physical_dispatch_window

    try:
        waiter = _Waiter(model, True, None, route, None, require_physical_dispatch_window)
    except Exception:
        return None
    try:
        if waiter.step() and waiter.acquired:  # a limit saved as zero or less meanwhile admits without a slot: none held
            waiter.time_left()
            return waiter
    except Exception:  # a passed deadline, a Stop/Pause fence or an unreadable queue drops the count; the work's own
        pass          # send still checks every one of those controls before it dispatches
    waiter.close()  # a registered ticket leaves with the declined attempt
    return None


@contextlib.contextmanager
def measurement_slot(route: dict | None = None, *, wait: bool = True):
    """Hold the built-in server's slot while a request that only measures on it is open; yields whether this
    count may open its connection.

    With one request at a time (no number chosen, ``MODEL_CAP_LOCAL``, or the owner's one) the server's count
    waits on the inference lock a generation holds: a measurement that opened its connection before the
    send had a slot spent its short HTTP timeout behind another call and lost the exact count, unseen by a
    background generation that gives way to a waiting call of the owner's turn. Here it waits
    before the connection opens, under the caller's deadline and the Stop, Pause and dispatch checks of a
    send, and after a wait under its caller's queue-wait admission as the send's slot is. The slot ends with
    the count and is never held across accounting: the physical sender owns its own for the generation (it
    outlives a caller that stops waiting), so nothing nests. Any other number of the owner's, zero or less
    included, and every route but the built-in server's keep their request outside the queue.

    ``wait=True`` keeps its place in line and admits every count. ``wait=False`` is a count whose answer is
    advice — the budget lookahead's price, a route observation — and it tries once: while a generation holds
    the slot it yields False at once, so its caller opens no connection and keeps its own estimate or
    unavailable fact instead of standing behind that generation."""
    from ouroboros.llm_attempt import require_physical_dispatch_window

    route = built_in_route() if route is None else route
    if str(route.get("provider") or "") != "local" or _cap(True) != 1:
        yield True
        return
    model = str(route.get("usage_model") or route.get("resolved_model") or "")
    if wait:
        from ouroboros.physical_attempt_context import note_admission_wait, waited_admission

        with model_call_slot(model, True, route=route, check=require_physical_dispatch_window) as (waited, admission_check):
            if waited:  # a count that waited: its request is admitted again before the final check, as a send's
                note_admission_wait()
                _after_queue(None, waited_admission())
            (admission_check or require_physical_dispatch_window)()  # the measuring sender has no check of its own
            yield True
        return
    waiter = _attempt_measurement_slot(model, route)
    try:
        yield waiter is not None
    finally:
        if waiter is not None:
            waiter.close()
