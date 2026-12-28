"""The alarm clock of Background Consciousness: when Ouroboros wakes up on its own.

A wake-up is an ORDINARY Main direct turn nobody typed (owner decisions В13/В15, PLAN 5.1–5.3):
Main's prompt, memory, tools and loop, started through ``supervisor.workers.handle_wake_direct``
with the wake's envelope, the Main lane's own routing facts and rendered message. This module owns only
the clock — WHEN such a turn starts and what to say about it afterwards. The supervisor calls
``tick_background(now, stopping=...)``: only a due check starts a single daemon pass, which reads
the live gates off-loop. ``DirectActivityRegistry`` and the ordinary pool census supply liveness.
Only its own wake (``wake_cause=own_clock``, known by id) blocks this clock: a wake runs beside
the owner's work in Main or any room and beside the focuses, which never hold it.
Tick order, each step a typed outcome: disabled → its own live wake → not yet due → the
rolling-24h allowance (an unreadable ledger is the disclosed skip
``allowance_unknown``, never a silent block; known spend at the daily limit is
``allowance_exhausted``) → where it speaks, read once and passed to the launch: the bound owner
chat, or Main while that slot is KNOWN empty (the person's first message binds it, the wake binds
nothing); a binding that cannot be read is the disclosed skip ``owner_chat_unknown``, never a
guessed chat or chat 0 → launch. A skip keeps the window it met
(``allowance_fact``, the projection a wake's preparation carries) in its event and in the one
overwritten ``consciousness_last_skip`` state key, which the mind's status read shows. An exhausted
allowance waits for its window to free, a time chosen under the limit it met: a changed daily limit
is checked at the next tick, MIN after boot at the earliest (``_due_at``; appointment untouched).
What is left of that allowance is the launched tree's producer ceiling
(``metadata.root_cost_ceiling_usd``, В26=A): the in-task stop pauses the wake when its known
spend reaches it — no extra planning margin is subtracted or skipped (owner 2026-10-07) — while the
ledger fence stays at the owner's per-task cap, so a wake never dies before its first call on a
nearly spent day. The next
wake is ``last finish + interval``: the MODEL's choice (``set_next_wakeup(seconds)`` persists
``consciousness_next_interval_sec``) or ``WAKE_DEFAULT_SEC``, never below the owner's min nor above
their max when they gave one (blank by default: how long to sleep is the mind's); a max given or
lowered later, and a sooner choice of the mind's own (``bring_nearer``, owner 23 Dec), reach the sleep
under way: it only ever comes nearer. A runner failure — or a wake the lane
could not admit — doubles it until a wake succeeds, and no wake that did not happen waits longer
than ``WAKE_RETRY_MAX_SEC``. A time the mind named (``set_next_wakeup(at)``, ``consciousness_clock``) makes it
sooner while it lies strictly ahead, within the same bounds after that finish (and turning
consciousness on comes first at one still ahead); the settlement of a wake appointed after it was
stored consumes it once that wake ends at or after it, deciding on the state its own write holds
(``_next_delay``). The persisted own actor id and cause fence completion; a carrier handoff
does not finish the logical wake, and repeated terminal callbacks do not advance it twice.
A wake a pending Restart refuses before its start stays a refusal, like every closed door:
no failure, no row, no owner and no observation (``handle_wake_direct``). A pooled terminal
no dispatcher reported settles only at the tick that would start over it.
Nothing else moves the alarm (owner 12 Oct, #1603: no accelerated wake, only the
scheduled time): a task finishing, a project digest or an orphan-heal sweep never pulls the next
wake earlier — they wait as observed facts for the scheduled wake (``observe_wake``), so every
wake's reason is the heartbeat. Neither does an owner message, nor a health event (``build_health_invariants``
is read-side; health is visible in the next wake's context).
Panic and ``/bg stop`` arrive through ``stop()``, which arms ordinary graceful cascade
cancellation for own wakes (pooled ones too), live/lent focuses and autonomous work, off-thread. Who stopped it is
saved beside the switch (``STOP_SOURCE_KEY``): the mind's tool never lifts the owner's, Panic's or an
unknown stop, after a restart or from a queued request alike.
The legacy observation inbox, if present, is moved once to the archive unread.
What a wake OBSERVES is not this clock's business: it starts after the chat-chain position and
the task-result transition state the last admitted wake observed
(``consciousness_observation_boundary``, persisted only once the lane admits the wake;
``consciousness_wake.observe_wake``), never at a finish time.
"""

from __future__ import annotations

import logging
import math
import pathlib
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

from ouroboros import own_time_seed
from ouroboros.config import (
    WAKE_DEFAULT_SEC,
    WAKE_RETRY_MAX_SEC,
    get_bg_wakeup_max_sec,
    get_bg_wakeup_min_sec,
    get_consciousness_autonomy,
    get_consciousness_daily_usd,
    get_consciousness_max_tasks,
    runtime_setting,
)
from ouroboros.consciousness_allowance import STATUS_AVAILABLE, STATUS_EXHAUSTED, STATUS_UNKNOWN, allowance_window
from ouroboros.consciousness_authority import is_consciousness_origin, is_own_clock_wake
from ouroboros.consciousness_clock import OWNER_ZONE_STATE_KEY, WAKE_TARGET_STATE_KEY, consumed_by, target_ts
from ouroboros.consciousness_controls import (
    AGENT_STOP as AGENT_STOP,
    OWNER_STOP as OWNER_STOP,
    PANIC_STOP as PANIC_STOP,
    STOP_SOURCE_KEY as STOP_SOURCE_KEY,
    TickFlight,
    WakeBinding,
    _BACKUP_UNSAVED as _BACKUP_UNSAVED,
    _PassChanged,
    _iso as _iso,
    _money_skip_basis,
    refused_limit,
    _persist_start,
    _persist_stop,
    _save_clock,
    held_stop_text as held_stop_text,
    owner_chat_of as owner_chat_of,
    panic_blocks_wake as panic_blocks_wake,
)
from ouroboros.consciousness_wake import WAKE_OBSERVATION_KEY, wake_continuity, wake_continuity_after, wake_task_metadata
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.settings_setup_contract import limit_identity
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

NEXT_WAKE_STATE_KEY = "consciousness_next_wake_at"
INTERVAL_STATE_KEY = "consciousness_next_interval_sec"
LAST_WAKE_STATE_KEY = "consciousness_last_wake_at"
APPOINTMENT_STATE_KEY = "consciousness_appointment_at"  # the scheduled time; skips and refusals move only the next attempt
LAST_SKIP_STATE_KEY = "consciousness_last_skip"  # the newest skipped wake with the allowance window it met, or the refused one with the limit; overwritten
OWN_WAKE_STATE_KEY = "consciousness_own_wake"  # the admitted clock actor, retained across carrier changes/restart
OBSERVATION_STATE_KEY = "consciousness_observation_boundary"  # chat position + transition state the last ACCEPTED wake observed
OBSERVATION_BOOTSTRAP_STATE_KEY = "consciousness_observation_bootstrap_since"
CONTINUITY_STATE_KEY = "consciousness_wake_continuity"  # notes the next wake carries when its predecessor's row cannot say
LEGACY_INBOX_REL = pathlib.Path("state") / "consciousness_observations.jsonl"
ARCHIVED_INBOX_REL = pathlib.Path("archive") / "consciousness_observations.jsonl"
HEARTBEAT = "heartbeat"
PASS_CHANGED = "wake_preparation_changed"
_TICK_FLIGHT, _VIEW_FLIGHT = TickFlight(), TickFlight()  # the due check; a polled display's read behind its answer
ALLOWANCE_VIEW_TTL_SEC = 60.0
SNAPSHOT_KEYS = ("enabled", "level", "next_wake_at", "last_wake_at", "last_wake_task_id",
                 "last_wake_outcome", "last_error", "spent_24h_usd", "daily_usd", "allowance_resets_at",
                 "tasks_running", "max_tasks", "live_wake_task_id", "unknown_unmetered", "integrity_degraded")


def model_route() -> Optional[Dict[str, Any]]:
    """The model the next wake thinks with, read from the settings as they are now (no network, no store), with
    the route's local flag: ``layer`` ``consciousness`` when its own slot decides the route (a model of its own, or
    Main's run locally when its box is checked under a cloud Main: ``route_choice.model_role_slot_override``), else
    ``main``, the route a wake follows (``following_route``). ``None`` when it cannot be read."""
    from ouroboros.route_choice import following_route, model_role_slot_override

    try:
        slot = model_role_slot_override({"model_role": "consciousness"})
        model, local = slot or following_route("consciousness")
    except Exception:  # every status read asks again; the unknown is the null itself, so the log stays quiet
        log.debug("The consciousness model route could not be read from the settings", exc_info=True)
        return None
    model, layer = str(model or "").strip(), "main" if slot is None else "consciousness"
    return {"value": model, "layer": layer, "local": bool(local)} if model else None


def allowance_fact(window: Dict[str, Any]) -> Dict[str, Any]:
    """The one projection of the allowance window a wake decision met: a wake's preparation and a skip's
    record carry the same keys (known spend, unmetered calls, the limit, spend by cause, the reset time);
    null is unknown, never 0."""
    return {**{key: window.get(key) for key in ("settled_usd", "unknown_unmetered", "limit_usd", "spend_by_cause")},
            "resets_at": window.get("resets_at") or None}


def tick_in_flight(finish_by: float | None = None) -> bool:
    """The clock pass or the display's read still owns its store I/O, even if its generation retired. That read writes
    nothing: only the census before a store switch waits for it (``finish_by``), once every pass that writes had its time."""
    return _TICK_FLIGHT.active() or (_VIEW_FLIGHT.active() if finish_by is None else not _VIEW_FLIGHT.finish(finish_by))


def finish_tick(deadline: float | None) -> bool:
    """Return whether the in-flight pass released its I/O within this ordinary stop's grace."""
    return _TICK_FLIGHT.finish(deadline)


class BackgroundConsciousness:
    """The alarm clock; one instance per supervisor, ticked from its loop."""

    def __init__(self, drive_root: Any, repo_dir: Any, owner_chat_id_fn: Callable[[], Optional[int]],
                 *, routing_metadata_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
                 now: Optional[float] = None) -> None:
        self._drive_root, self._repo_dir = pathlib.Path(drive_root), pathlib.Path(repo_dir)
        self._owner_chat_id_fn, self._lock, self._allowance_lock = owner_chat_id_fn, threading.RLock(), threading.Lock()
        self._routing_metadata_fn = routing_metadata_fn
        self._switch_epoch = self._settlement_epoch = 0
        self._settling: dict | None = None  # a matched terminal owns the clock even after its row left RUNNING
        self._booted_at = time.time() if now is None else float(now)
        state = self._read_state()
        from supervisor.panic_choice import reset_session
        from supervisor.state import control_value
        reset_session()  # every new server/controller run starts with zero Panic choice
        self._stopped = panic_blocks_wake(self._drive_root)  # unknown is suspension, Panic is a stop
        self._stop_source = PANIC_STOP if self._stopped else ""  # who stopped this process, whatever its write did
        known, on = control_value(state, "bg_consciousness_enabled")
        self._enabled = (not self._stopped and on is True) if known else None  # unknown cannot admit (#1307)
        try:
            persisted = float(state.get(NEXT_WAKE_STATE_KEY) or 0.0)
        except (TypeError, ValueError):
            persisted = 0.0
        # Boot floor (PLAN 5.13 п.8): an overdue persisted value never wakes in the first second.
        self._next_wake_at = max(persisted, self._booted_at + self.floor)
        try:
            appointment = float(state.get(APPOINTMENT_STATE_KEY) or 0.0)
        except (TypeError, ValueError):
            appointment = 0.0
        self._appointment_at = appointment if math.isfinite(appointment) else 0.0
        raw_last_wake = state.get(LAST_WAKE_STATE_KEY)
        try:
            persisted_last_wake = float(raw_last_wake or 0.0)
            if not math.isfinite(persisted_last_wake):
                raise ValueError("non-finite timestamp")
        except (TypeError, ValueError):
            persisted_last_wake = 0.0
            log.warning(
                "consciousness: invalid persisted last wake boundary; using process-start boundary",
            )
        if persisted_last_wake < 0 or persisted_last_wake > self._booted_at:
            log.warning(
                "consciousness: persisted last wake boundary is outside the current boot window; "
                "using process-start boundary",
            )
            persisted_last_wake = 0.0
        self._last_wake_at, self._last_wake_task_id, self._last_wake_outcome, self._last_error = (
            persisted_last_wake, "", "", ""
        )
        admitted = state.get(OWN_WAKE_STATE_KEY)
        self._own_wake = dict(admitted) if isinstance(admitted, dict) else {}
        self._last_wake_task_id = str(self._own_wake.get("task_id") or "")
        self._continuity = wake_continuity(state.get(CONTINUITY_STATE_KEY))
        try:
            bootstrap = float(state.get(OBSERVATION_BOOTSTRAP_STATE_KEY, persisted_last_wake or self._booted_at))
            if not math.isfinite(bootstrap) or not 0 <= bootstrap <= self._booted_at:
                raise ValueError("invalid observation bootstrap")
        except (TypeError, ValueError):
            bootstrap = persisted_last_wake or self._booted_at
        self._observation_bootstrap_since = bootstrap
        self._backoff, self._allowance = 1, ((0, 0.0), 0.0, {})  # its read began (wakes settled, instant), ended; what it shows
        self._last_skip = None  # a skip decided by this clock; an inherited record already lives in the state
        self._skip_basis = _money_skip_basis(state.get(LAST_SKIP_STATE_KEY), persisted)
        self._limit_met = refused_limit(state.get(LAST_SKIP_STATE_KEY), persisted)  # the limit of all works that refused the last wake
        if self._limit_met:
            self._last_wake_outcome = "rejected:budget_exhausted"
        self._in_flight = ""  # the id this process is binding, until its admission answers
        self._binding: WakeBinding | None = None
        self._archive_legacy_inbox()
        # A seed an accepted Start owes, even while off (no wake starts); still owed, the next wake's launch retries it.
        self._seed_owed = own_time_seed.settle(self._drive_root)

    floor = property(lambda self: int(get_bg_wakeup_min_sec()))
    ceiling = property(lambda self: get_bg_wakeup_max_sec())  # the owner's longest wait; None: they gave none
    enabled = property(lambda self: self._enabled is True)
    next_wake_at = property(lambda self: self._next_wake_at)

    def polled_allowance(self, drive_root) -> Optional[Dict[str, Any]]:
        """The window a polled status of this clock's installation shows now; a look that finds it due starts its read."""
        return self._allowance_view(time.time(), behind=True) if self._drive_root == pathlib.Path(drive_root) else None

    def stopped_here(self, drive_root) -> bool:
        """Veto only for this clock's installation; admission may already hold the queue lock."""
        return self._stopped and self._drive_root == pathlib.Path(drive_root)

    def running_here(self, drive_root) -> bool:
        """An enabled clock for this installation; the server binding owns readiness."""
        return self.enabled and self._drive_root == pathlib.Path(drive_root)

    @staticmethod
    def _read_state() -> Dict[str, Any]:
        from supervisor import state

        try:
            return dict(state.load_state() or {})
        except Exception:  # an unreadable state is a fresh clock, not a crash
            log.debug("consciousness: runtime state unreadable", exc_info=True)
            return {}

    def _interval(self, state: Optional[Dict[str, Any]] = None, bounds: Optional[Tuple[int, Optional[int]]] = None) -> int:
        """The model's chosen interval (``set_next_wakeup(seconds)``) or the default, clamped into ``bounds`` (MIN,
        MAX or ``None``; read from the settings when not given)."""
        floor, ceiling = bounds or (self.floor, self.ceiling)
        try:
            chosen = int((self._read_state() if state is None else state).get(INTERVAL_STATE_KEY) or WAKE_DEFAULT_SEC)
        except (TypeError, ValueError):
            chosen = WAKE_DEFAULT_SEC
        return max(floor, chosen if ceiling is None else min(ceiling, chosen))

    def _next_delay(self, now: float, state: Dict[str, Any], bounds: Optional[Tuple[int, Optional[int]]] = None,
                    *, backoff: Optional[int] = None, missed: bool = False) -> float:
        """The one next-delay rule of a settlement and a refused admission: the rhythm (the chosen interval times
        the failure backoff), or sooner while a named time (``set_next_wakeup(at)``) lies strictly ahead of ``now``;
        never below MIN, nor above my human's MAX, nor above WAKE_RETRY_MAX_SEC after a wake I did not end myself
        (``missed``: it failed, a budget stopped it, the door refused it). A passed named time changes nothing here."""
        floor, ceiling = bounds or (self.floor, self.ceiling)
        delay = self._interval(state, (floor, ceiling)) * (self._backoff if backoff is None else backoff)
        target = target_ts(state.get(WAKE_TARGET_STATE_KEY))
        if target is not None and target > now:
            delay = min(delay, target - now)
        if ceiling is not None:
            delay = min(delay, ceiling)
        if missed:
            delay = min(delay, WAKE_RETRY_MAX_SEC)
        return max(floor, delay)

    def _archive_legacy_inbox(self) -> None:
        """One-time move of the retired observation inbox into the archive (never read)."""
        source, target = self._drive_root / LEGACY_INBOX_REL, self._drive_root / ARCHIVED_INBOX_REL
        try:
            if source.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    target = target.with_name(f"consciousness_observations_{int(self._booted_at)}.jsonl")
                source.replace(target)
        except OSError:
            log.warning("consciousness: legacy observation inbox could not be archived", exc_info=True)

    def live_wake(self) -> str:
        """Its own live wake by identity, or "": this process's custody from binding until the direct
        callback returns, the admitted actor while the lane holds it, an own-clock turn (a revived
        clock's), else an own wake the pool carries. Owner work and focuses are never its wake."""
        from supervisor.active_activity import get_direct_activity_registry
        from supervisor.consciousness_carriers import queued_wakes
        from supervisor.workers import direct_chat_turn

        if self._in_flight:
            return self._in_flight
        registry = get_direct_activity_registry()
        admitted = "" if self._own_wake.get("finished") else str(self._own_wake.get("task_id") or "")
        if admitted and registry.get(admitted) is not None:
            return admitted
        pooled = queued_wakes()
        if admitted in pooled:
            return admitted
        for entry in registry.actors():
            if is_own_clock_wake((direct_chat_turn(str(entry.activity_id)) or {}).get("metadata") or {}):
                return str(entry.activity_id)
        return pooled[0] if pooled else ""

    def tick_background(self, now: float, *, stopping: Callable[[], bool]) -> None:
        """Offer one due check; ``stopping`` must be cheap and stay true after this generation ends."""
        from supervisor.queue import _queue_lock

        if (stopping() or self._stopped or self._enabled is False or self._settling
                or now < self._due_at() and self._shortened(now) is None):
            return
        switch, settled = self._switch_epoch, self._settlement_epoch
        if not _TICK_FLIGHT.take():
            return
        started = False
        try:
            # A known live wake (including a parked return) needs no new checker. Q's
            # census is memory-only, but another admission can be holding that lock.
            if not _queue_lock.acquire(blocking=False):
                return
            try:
                if self.live_wake():
                    return
            finally:
                _queue_lock.release()

            def current() -> bool:
                return (switch == self._switch_epoch and settled == self._settlement_epoch
                        and not self._stopped and not stopping())

            if not current():
                return

            def run():
                try:
                    self._tick(now, current=current)
                except Exception:
                    log.warning("Consciousness alarm tick failed", exc_info=True)
                finally:
                    _TICK_FLIGHT.done()

            threading.Thread(target=run, name="consciousness-tick", daemon=True).start()
            started = True
        finally:
            if not started:
                _TICK_FLIGHT.done()

    def tick(self, now: Optional[float] = None) -> str:
        """Synchronous check with the same decision path, for callers outside the supervisor loop."""
        if not _TICK_FLIGHT.take():
            return "wake_check_pending"
        try:
            return self._tick(time.time() if now is None else float(now))
        finally:
            _TICK_FLIGHT.done()

    def _tick(self, now: float, *, current=None) -> str:
        from supervisor.state import control_value

        if current is not None and not current():
            return PASS_CHANGED
        wake = self.live_wake()  # never wait for Q while holding the clock lock
        panic = panic_blocks_wake(self._drive_root)
        known, on = control_value(self._read_state(), "bg_consciousness_enabled") if not panic else (False, None)
        with self._lock:
            if current is not None and not current():
                return PASS_CHANGED
            if panic:
                self._stopped, self._enabled, self._stop_source = True, False, PANIC_STOP
                return "panic_stop"
            self._enabled = False if self._stopped else (on is True if known else None)
            if not self._enabled:
                return "disabled"
            if wake or self._settling:
                return "wake_live"
            waiting = now < self._due_at()
            due = self._shortened(now) if waiting else None  # a wake already due comes, whatever its stored time
            if due is not None:
                self._next_wake_at = self._appointment_at = due
            elif waiting:
                return "not_due"
            settled = self._settlement_epoch
        if due is not None:
            self._save_sooner(due, current)
            return "not_due"
        if now >= self._next_wake_at and self._settle_unreported_terminal(current=current):
            return "wake_live"
        if now < self._due_at():
            return "not_due"  # recovery settled the prior wake and moved the clock
        serving = current
        limit = get_consciousness_daily_usd() if serving is not None else None

        def current():
            return (not self._settling and settled == self._settlement_epoch
                    and (serving is None or serving() and get_consciousness_daily_usd() == limit))

        if not current():
            return PASS_CHANGED
        window = self._read_allowance(now, admits=True)
        if not current() or (serving is not None and window.get("limit_usd", limit) != limit):
            return PASS_CHANGED  # do not carry an old allowance or defer the new limit's check
        if window.get("status") == STATUS_UNKNOWN:
            return self._skip("allowance_unknown", now + self.floor, window, now=now,
                              error=str(window.get("error") or ""), current=current)
        # Unknown exposure is not settled spend. No extra early margin skips a wake.
        if window.get("status") == STATUS_EXHAUSTED or float(window.get("remaining_usd") or 0.0) <= 0.0:
            resets = parse_deadline_ts(str(window.get("resets_at") or ""))
            return self._skip("allowance_exhausted", max(resets.timestamp() if resets else 0.0, now + self.floor),
                              window, now=now, current=current)
        chat_id, unread = self._destination()
        if chat_id is None:
            return self._skip("owner_chat_unknown", now + self.floor, window, now=now, error=unread, current=current)
        if not current():
            return PASS_CHANGED
        if self._seed_owed:  # a failure left the seed owed: retry before this wake reads its notes
            self._seed_owed = own_time_seed.settle(self._drive_root)
        return self._launch(now, chat_id, window, current=current, synchronous=serving is None)

    def _settle_unreported_terminal(self, *, current=None) -> bool:
        """Settle its own known wake from a pooled terminal no dispatcher reported (an orphan sweep, a
        boot restore, a lost event): one addressed row and one ownership probe, only when this tick
        would otherwise start over it. True while that wake's effects may still live: the next one
        waits. An unreadable, absent, unsettled or legacy in-process row (one that predates the carrier facts)
        settles nothing and blocks nothing; a lane carrier's row settles whichever carrier ran it, the
        disclosed degraded executor included; a cancelled one is no runner failure, and its stop door's next
        start stands."""
        from ouroboros.task_results import load_task_result
        from supervisor.consciousness_carriers import pooled_terminal_ok
        from supervisor.queue import task_settlement_liveness

        task_id = "" if self._own_wake.get("finished") else str(self._own_wake.get("task_id") or "")
        if not task_id:
            return False
        try:
            row = load_task_result(self._drive_root, task_id, strict=True) or {}
        except Exception:
            log.debug("Own wake %s is unreadable; its terminal stays unknown", task_id, exc_info=True)
            self._note_continuity(task_id, None, current=current)
            return False
        from ouroboros.consciousness_hold import is_budget_stopped_wake
        ok = pooled_terminal_ok(row)
        if ok is None or (row.get("status") == "cancelled" and not is_budget_stopped_wake(row)):
            self._note_continuity(task_id, row, current=current)
            return False
        if task_settlement_liveness(task_id) is not False:
            return True
        self._wake_finished(task_id, ok, pooled=True, **({"current": current} if current is not None else {}))
        return False

    def _note_continuity(self, task_id: str, row: Any, *, current=None) -> None:
        """The notes past an own wake the next start replaces, from the row this clock already read (``None``:
        unreadable); a wake that settles writes them with its settlement (``_settle_wake``)."""
        with self._lock:
            if (self._settling or self._own_wake.get("task_id") != task_id or self._own_wake.get("finished")
                    or (current is not None and not current())):
                return
            carried = self._continuity = wake_continuity_after(row, task_id, self._continuity)
        _save_clock(lambda st: st.__setitem__(CONTINUITY_STATE_KEY, dict(carried)),
                    current=lambda: not self._settling and self._continuity is carried and (current is None or current()))

    def _skip(self, reason: str, next_at: float, window: Dict[str, Any], *, now: float, error: str = "", current=None) -> str:
        """A skipped wake keeps the allowance window it met (``allowance_fact``) in its event and in the one
        overwritten ``consciousness_last_skip`` key, written with the next wake time: a status read answers
        whether it stopped for money with no second reader or writer."""
        skip = {"reason": reason, "next_wake_at": _iso(next_at), "error": error, "allowance": allowance_fact(window)}
        record = {"at": _iso(now), **skip}

        def install(st):
            # Start takes clock -> state; a mutator holding state never waits for clock.
            if not self._lock.acquire(blocking=False):
                raise _PassChanged
            try:
                if current is not None and not current():
                    raise _PassChanged
                self._last_wake_outcome, self._last_error = f"skipped:{reason}", error
                self._next_wake_at, self._last_skip = next_at, record
                self._skip_basis = _money_skip_basis(record, next_at)
                st.update({NEXT_WAKE_STATE_KEY: next_at, LAST_SKIP_STATE_KEY: record})
            finally:
                self._lock.release()

        saved = _save_clock(install, current=current)
        if saved is False:
            return PASS_CHANGED
        if saved is None and self._last_skip is not record:  # store failed before installing; still pace this process
            try:
                install({})
            except _PassChanged:
                return PASS_CHANGED
        self._record("consciousness_wake_skipped", **skip)
        return f"skipped:{reason}"

    def _money_skip(self) -> Optional[Tuple[float, float, float]]:
        """The money skip whose wait is still ahead (``_money_skip_basis``), else None: a wake since then ended it, also
        one that chose for the next wake the very time that skip had named."""
        basis = self._skip_basis
        return basis if basis and basis[0] == self._next_wake_at and basis[2] >= self._last_wake_at else None

    def _due_at(self) -> float:
        """When the next check can come: the stored time, or, after a changed limit turned a money skip's wait into
        a check at the next tick, MIN after boot at the earliest (#2654). The same for a wake the limit of all works
        refused, once that limit is another one: raised, or the first of the month. No ledger or state read."""
        if self._last_wake_outcome == "rejected:budget_exhausted" and self._limit_met != limit_identity():
            return min(self._next_wake_at, self._booted_at + self.floor)
        skip = self._money_skip()
        if skip is None or skip[1] == float(get_consciousness_daily_usd()):
            return self._next_wake_at
        return min(self._next_wake_at, max(skip[2], self._booted_at + self.floor))

    def _sleeps_past(self, due: float) -> bool:
        """Whether a sleep is under way that lies further ahead than ``due``. A wait a skip or a refused admission chose
        is none and keeps its own time: its attempt stands apart from the appointment, or, once Start carried both on
        together, is the one a money skip named (``_money_skip``)."""
        return self._next_wake_at == self._appointment_at > due and self._money_skip() is None

    def _shortened(self, now: float) -> Optional[float]:
        """The new appointment of a sleep that lies further ahead than the longest wait my human gives, else None: a
        MAX set or lowered since reaches the sleep under way, counted from now."""
        ceiling = self.ceiling
        return now + ceiling if ceiling is not None and self._sleeps_past(now + ceiling) else None

    def _not_before(self) -> float:
        """MIN after the last wake, boot or skip: no wake starts sooner. A skip this clock inherited is older than its boot."""
        skipped = parse_deadline_ts(self._last_skip.get("at")) if isinstance(self._last_skip, dict) else None
        return max(self._last_wake_at, self._booted_at, skipped.timestamp() if skipped is not None else 0.0) + self.floor

    def bring_nearer(self, at: float, after: float) -> None:
        """A newer choice of the mind's own (``set_next_wakeup``) reaches the sleep under way if it comes sooner (owner
        23 Dec); no choice moves one later. ``after``: the last wake's end the choice was stored beside; a wake that
        ended since has read it. An appointment already come is no sleep: that wake's end appoints the next."""
        with self._lock:
            due = max(float(at), time.time(), self._not_before())
            if not self.enabled or self._last_wake_at > after or not self._sleeps_past(due):
                return
            self._next_wake_at = self._appointment_at = due
        self._save_sooner(due)

    def _save_sooner(self, due: float, current=None) -> None:
        _save_clock(lambda st: st.update({NEXT_WAKE_STATE_KEY: due, APPOINTMENT_STATE_KEY: due}),
                    current=lambda: self._next_wake_at == self._appointment_at == due and (current is None or current()))

    @staticmethod
    def _per_task_cap() -> float:
        try:
            return max(0.0, float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0))
        except (TypeError, ValueError):
            return 0.0

    def _launch(self, now: float, chat_id: int, window: Dict[str, Any], *, current, synchronous: bool) -> str:
        from ouroboros import display_projections
        from ouroboros.usage_admission import TARIFF_READING
        from supervisor import workers

        reason = HEARTBEAT  # the schedule is the only cause of a wake
        level, remaining = get_consciousness_autonomy(), float(window.get("remaining_usd") or 0.0)
        per_task_cap = self._per_task_cap()
        if not synchronous:
            eligible = current

            def current():
                return eligible() and level == get_consciousness_autonomy() and per_task_cap == self._per_task_cap()

        if not current():
            return PASS_CHANGED
        # В26=A: a wake's whole tree may spend at most what is left of the rolling-24h
        # allowance, and never more than the owner's per-task cap (a cap of 0 disables
        # that half). It travels as the tree's producer ceiling (`root_cost_ceiling_usd`,
        # honored for the root itself by `task_pacing.resolve_cost_ceiling` and by the
        # members): the in-task stop pauses the tree when its known spend reaches it, with
        # no planning margin subtracted (owner 2026-10-07), while the ledger fence keeps the
        # owner's per-task cap — one Main attempt reserves several dollars up front, and a
        # fence narrowed below that refused every wake of a nearly spent day before its
        # first call.
        ceiling = min(per_task_cap, remaining) if per_task_cap > 0 else remaining
        # Which limit set it; one part of the evidence for an allowance stop, never authority by itself.
        source = ("allowance" if per_task_cap <= 0 or remaining < per_task_cap
                  else "per_task_cap" if per_task_cap < remaining else "both")
        metadata = {**self._routing_facts(chat_id),
                    **wake_task_metadata(level, reason, root_cost_ceiling_usd=ceiling, root_cost_ceiling_source=source)}
        if not current():
            return PASS_CHANGED
        # Everything since the last ACCEPTED observation — chain positions and transition
        # identities, not this alarm's finish time. Before a verified boundary,
        # the bootstrap survives source failure, completion and restart.
        _save_clock(lambda st: st.__setitem__(OBSERVATION_BOOTSTRAP_STATE_KEY, self._observation_bootstrap_since),
                    current=current)
        if not current():
            return PASS_CHANGED
        # The clock decides WHEN and admits; the wake's preparation — observing the window,
        # the context facts, the render, the bound source — is the carrier's first step
        # (``consciousness_wake.prepare_wake``), never this thread's (owner decision 1A, L7).
        # Only the facts that live in this process travel with the admission.
        from supervisor.queue import live_consciousness_roots

        persisted = display_projections.owner_clock_state(self._drive_root, self._read_state)
        preparation = {
            "boundary": persisted.get(OBSERVATION_STATE_KEY), "since": self._observation_bootstrap_since,
            "now": now, "reason": reason, "level": level, "repo_dir": str(self._repo_dir),
            "last_wake_at": self._last_wake_at, "last_wake_task_id": self._last_wake_task_id,
            "continuity": dict(self._continuity),
            "disabled_tools": list(metadata.get("disabled_tools") or []),
            "window": allowance_fact(window),
            "counted_roots": live_consciousness_roots(), "max_tasks": get_consciousness_max_tasks(),
            "interval": self._interval(), "appointment_at": self._appointment_at,
            # The "Own clock" section's facts (``consciousness_standing._clock_section``), in the state's shape.
            "clock": {**{key: persisted[key] for key in (WAKE_TARGET_STATE_KEY, OWNER_ZONE_STATE_KEY)
                         if key in persisted},
                      APPOINTMENT_STATE_KEY: self._appointment_at, "floor": self.floor, "ceiling": self.ceiling},
        }
        bound_over, stopped_before_binding, prepared = None, False, False

        def admit_if_current(admit):
            # Q must not wait behind Stop or a state write holding the clock lock.
            if self._lock.acquire(blocking=False):
                try:
                    if prepared and current():
                        return admit()
                finally:
                    self._lock.release()
            return None

        def bind_input(task):
            nonlocal bound_over, stopped_before_binding, prepared
            if not is_own_clock_wake(task.get("metadata")):
                return
            with self._lock:
                if not current():
                    return
                bound_over = self._own_wake
                if synchronous:
                    self._in_flight = str(task["id"])  # synchronous callers keep the old binding window
                bound = {"task_id": str(task["id"]), "wake_cause": metadata["wake_cause"],
                         "initiator": metadata["initiator"], "finished": False}
                self._binding = WakeBinding(bound)
                stopped_before_binding = self._stopped  # a Stop that found no wake to address yet
            # Keep the crash/restore witness before a possible dispatch. In memory the actual predecessor
            # remains eligible to settle until the lane answers. Its settlement supersedes this witness.
            saved = _save_clock(lambda st: st.__setitem__(OWN_WAKE_STATE_KEY, bound),
                                current=lambda: self._own_wake is bound_over and current())
            if saved is False:  # a superseded bind cannot be revived by restoring the limit before admission
                return
            try:
                from ouroboros.remote_recipients import STARTED_KEY, started_recipient
                from ouroboros.route_choice import following_route
                if stamped := started_recipient(*following_route("consciousness"), scope="consciousness", task_id=str(task["id"])):
                    task.setdefault("metadata", {})[STARTED_KEY] = stamped
            except Exception:
                log.warning("Remote start stamp unreadable for consciousness wake %s", task.get("id"), exc_info=True)
            task["_wake_prepare"] = dict(preparation)
            from supervisor.panic_choice import worker_view
            if chosen_view := worker_view():
                task["_panic_choice_view"] = chosen_view
            prepared = True

        if not current():
            return PASS_CHANGED
        receipt: Dict[str, Any] = {}
        try:
            receipt = workers.handle_wake_direct(chat_id, f"[Wake-up · {reason}]", metadata, bind_input=bind_input,
                                                 admit_if_current=admit_if_current)
        finally:
            with self._lock:
                binding, self._binding = self._binding, None
                self._in_flight = ""
                if binding and receipt.get("admitted"):
                    bound = binding.wake
                    save_admitted = self._own_wake is not bound_over
                    self._own_wake = bound
                    self._last_wake_task_id, self._last_wake_outcome, self._last_error = bound["task_id"], "running", ""
            if binding:
                if receipt.get("admitted"):
                    if save_admitted:  # the previous wake settled after RUNNING admitted its successor
                        _save_clock(lambda st: st.__setitem__(OWN_WAKE_STATE_KEY, bound),
                                    current=lambda: self._own_wake is bound)
                    if binding.terminal is not None:
                        ok, terminal_meta = binding.terminal
                        self._settle_wake(bound["task_id"], ok, metadata=terminal_meta, pooled=True)
                else:
                    def undo(st):
                        if st.get(OWN_WAKE_STATE_KEY) != binding.wake:
                            raise _PassChanged
                        st[OWN_WAKE_STATE_KEY] = self._own_wake
                    _save_clock(undo)  # revoke this witness only; the predecessor may already have finished
        if not receipt.get("admitted"):
            why = str(receipt.get("reason") or "refused")
            if why == PASS_CHANGED or not current():
                return PASS_CHANGED  # generation/switch/limit changes move no appointment or retry
            if why == TARIFF_READING:  # its tariff is being read off the loop: due again at the next tick, no back-off
                return f"rejected:{why}"
            # A wake the lane could not admit (its admission raised; the lane logged it) backs off
            # like a failed wake. A closed door is retried quietly — the repo-writer gate at
            # the floor, the owner's budget at the interval, both within WAKE_RETRY_MAX_SEC.
            state = self._read_state()
            with self._lock:
                if not current():
                    return PASS_CHANGED
                self._last_wake_outcome, self._limit_met = f"rejected:{why}", limit_identity()
                if why == "admission_failed":
                    self._backoff = min(self._backoff * 2, 1024)
                delay = self.floor if why == "repo_writer_gate_closed" else self._next_delay(now, state, missed=True)
                self._next_wake_at = next_at = now + delay
                # Kept as a money skip is, so that after a restart another limit is still looked at at once.
                skip = {LAST_SKIP_STATE_KEY: {"at": _iso(now), "reason": why, "next_wake_at": _iso(next_at),
                                              "limit": self._limit_met}} if why == "budget_exhausted" else {}
            _save_clock(lambda st: st.update({NEXT_WAKE_STATE_KEY: next_at, **skip}), current=current)
            self._record("consciousness_wake_rejected", reason=why, wake_reason=reason)
            return f"rejected:{why}"
        if stopped_before_binding:
            # That Stop found nothing to address; the admitted row exists now. The durable intent is
            # enough: the ordinary sweep routes it to whichever carrier owns the id (a later Stop
            # addressed the live id itself).
            from supervisor.consciousness_carriers import stop_pooled_wake

            stop_pooled_wake(str(receipt["task_id"]))
        # The accepted observation boundary is the carrier's to bind (its first step); it reaches
        # this clock with the wake's terminal (``_settle_wake``), so the next wake starts after it.
        # A wake that dies before its terminal replays the same window (at-least-once, never a silent skip).
        self._record("consciousness_wake_started", task_id=receipt["task_id"], wake_reason=reason,
                     level=level, root_cost_ceiling_usd=ceiling, root_cost_ceiling_source=source)
        return "launched"

    def _wake_finished(self, task_id: str, ok: bool, *, metadata=None, pooled: bool = False, current=None) -> None:
        """Only the admitted own-clock actor's terminal advances the clock, once.

        A direct stack handing the same id to the pool has not finished the wake.
        A pooled terminal carries its stored cause and the persisted admission still
        names its actor after restart; descendants and stale callbacks own neither.
        The custody this process took at binding ends only here, after the next wake
        is written: the lane unregisters a direct turn before it calls back.
        """
        try:
            self._settle_wake(task_id, ok, metadata=metadata, pooled=pooled, current=current)
        finally:
            if not pooled and self._in_flight == task_id:
                self._in_flight = ""

    def _settle_wake(self, task_id: str, ok: bool, *, metadata=None, pooled: bool = False, current=None) -> None:
        if metadata is not None and not is_own_clock_wake(metadata):
            return
        from supervisor.consciousness_carriers import queued_wakes

        if not pooled and task_id in queued_wakes():
            return
        with self._lock:
            if pooled and self._binding and self._binding.wake["task_id"] == task_id:
                if self._binding.terminal is None:
                    self._binding.terminal = (ok, metadata)
                return
            wake = self._own_wake
            if (self._settling is wake or task_id != wake.get("task_id") or wake.get("finished")
                    or not is_own_clock_wake(wake) or (current is not None and not current())):
                return
            self._settling = wake
        try:
            self._commit_wake_settlement(task_id, ok, wake, pooled=pooled, current=current)
        finally:
            with self._lock:
                if self._settling is wake:  # a successor already admitted before this claim may report its own end
                    self._settling = None

    def _commit_wake_settlement(self, task_id: str, ok: bool, wake: dict, *, pooled: bool, current) -> None:
        """Read and write the claimed terminal off the clock lock, keeping admission fenced until its save."""
        outcome, row, budget_stopped, observation = "unknown", None, False, {}
        try:
            from ouroboros.consciousness_hold import is_budget_stopped_wake
            from ouroboros.task_results import load_task_result
            row = load_task_result(self._drive_root, task_id, strict=True)
            owner = (row or {}).get("execution_owner") or {}
            if not pooled and owner.get("kind") == "pooled":
                return  # durable handoff can precede queue restoration / follow the pool's terminal
            budget_stopped = is_budget_stopped_wake(row)
            # The carrier bound the observation this wake accepted (``prepare_wake``): the next wake starts after it,
            # except on a spending-limit stop, where the unseen window stays open for the next wake (Q3=A).
            bound = ((row or {}).get("metadata") or {}).get(WAKE_OBSERVATION_KEY)
            accepted = bound.get("accepted_boundary") if isinstance(bound, dict) else None
            chat_read = isinstance(bound, dict) and (bound.get("window") or {}).get("upper") is not None
            if not budget_stopped and isinstance(accepted, dict) and accepted.get("task_id") == task_id:
                observation = {OBSERVATION_STATE_KEY: accepted}
            if budget_stopped:
                outcome = "stopped:budget"
            elif ok:
                pause = (row or {}).get("budget_pause") or {}
                owner_pause = (row or {}).get("owner_pause") or {}
                if owner_pause.get("state") == "requested" or pause.get("state") == "pausing":
                    outcome = "pausing"
                elif (owner_pause.get("state") == "paused" or pause.get("state") == "paused"
                      or row and row.get("status") == "scheduled"
                      and row.get("reason_code") in {"budget_paused", "budget_exhausted", "owner_paused",
                                                     "authority_paused"}):
                    outcome = "paused"
                elif row:
                    outcome = "done"  # the ordinary successful-turn contract is unchanged
        except Exception:
            log.debug("Wake outcome is unreadable for %s", task_id, exc_info=True)
        stored = self._read_state()
        with self._lock:
            if self._own_wake is not wake or (current is not None and not current()):
                return
            now = time.time()
            self._settlement_epoch += 1  # invalidate old preparation, and the spend shown, even after the claim is released
            self._last_wake_at, self._last_wake_task_id = now, str(task_id)
            finished = self._own_wake = {**wake, "finished": True}
            if observation and chat_read and (captured := parse_deadline_ts(observation[OBSERVATION_STATE_KEY].get("captured_at"))) is not None:
                self._observation_bootstrap_since = captured.timestamp()
            # Like the predecessor id, retain this computation when the state write fails.
            self._continuity = wake_continuity_after(row, task_id, self._continuity)
            if ok or budget_stopped:
                self._backoff, self._last_wake_outcome, self._last_error = 1, outcome, ""
            else:
                self._backoff, self._last_wake_outcome = min(self._backoff * 2, 1024), "failed"
                self._last_error = f"wake-up {task_id} failed in its runner (see the chat and events.jsonl)"
            # Only a wake appointed after the named time was stored consumes it: judged by this wake's appointment.
            prior, bounds = self._appointment_at, (self.floor, self.ceiling)
            switch, backoff = self._switch_epoch, self._backoff
            # Held when the settlement cannot be written; a written one decides on the state it holds.
            due = self._next_wake_at = self._appointment_at = now + self._next_delay(now, stored, bounds, missed=not ok)
            settled = {**observation, OWN_WAKE_STATE_KEY: finished, LAST_WAKE_STATE_KEY: now,
                       OBSERVATION_BOOTSTRAP_STATE_KEY: self._observation_bootstrap_since,
                       CONTINUITY_STATE_KEY: dict(self._continuity)}

        deferred_due = None

        def owns_appointment():
            return (self._own_wake is finished and self._next_wake_at == self._appointment_at == due
                    and (switch == self._switch_epoch or not self.enabled))

        def settle(st: Dict[str, Any]) -> None:
            nonlocal deferred_due
            # The terminal already owns its evidence. A newer Start/attempt keeps its own appointment.
            if consumed_by(st.get(WAKE_TARGET_STATE_KEY), appointment_at=prior, now=now):
                st.pop(WAKE_TARGET_STATE_KEY, None)
            if self._lock.acquire(blocking=False):  # Start takes clock -> state; never wait in reverse
                try:
                    if owns_appointment():
                        resolved = self._next_wake_at = self._appointment_at = now + self._next_delay(now, st, bounds, missed=not ok)
                        st.update({NEXT_WAKE_STATE_KEY: resolved, APPOINTMENT_STATE_KEY: resolved})
                finally:
                    self._lock.release()
            elif all(st.get(key) == stored.get(key) for key in (NEXT_WAKE_STATE_KEY, APPOINTMENT_STATE_KEY)) and not (
                st.get("bg_consciousness_enabled") is True and stored.get("bg_consciousness_enabled") is not True
            ):
                # Even when the clock is busy, resolve the delay from this writer's inputs.
                deferred_due = now + self._next_delay(now, st, bounds, backoff=backoff, missed=not ok)
                st.update({NEXT_WAKE_STATE_KEY: deferred_due, APPOINTMENT_STATE_KEY: deferred_due})
            st.update(settled)

        _save_clock(settle, current=lambda: self._own_wake is finished)
        if deferred_due is not None:
            with self._lock:  # state is released; a later Start may already have installed its appointment
                if owns_appointment():
                    self._next_wake_at = self._appointment_at = deferred_due
        if (row or {}).get("wake_summary") and not row.get("title"):
            from supervisor.worker_chat_lane import _broadcast_task_named
            from ouroboros.text_sentences import first_sentence
            _broadcast_task_named({"type": "task_named", "task_id": task_id,
                                   "suggested_name": first_sentence(row["wake_summary"])})

    def start(self, source: str = OWNER_STOP, *, basis: str = "", epoch: Optional[int] = None) -> str:
        """Start under the clock lock: respect local and saved stops plus the owner's exact native Panic confirmation."""
        with self._lock:
            if panic_blocks_wake(self._drive_root):
                return "Background consciousness stays disabled while Panic controls await persistence."
            shown: Optional[dict] = None
            if basis:
                from supervisor.panic_choice import NOT_AS_SHOWN, confirm_start
                shown = confirm_start(self._drive_root, basis, epoch=epoch) if source == OWNER_STOP else None
                if not shown:
                    return NOT_AS_SHOWN
            if source != OWNER_STOP and self._stopped and self._stop_source != AGENT_STOP:
                return held_stop_text(self._stop_source)  # held here even when its own write failed
            after_panic = source == OWNER_STOP and self._saved_stop_source() == PANIC_STOP  # my human's own return
            due = self._next_wake_at

            def schedule(st):
                nonlocal due
                # Start keeps the attempt Off left, or comes sooner: a sleep by the rhythm counted from now (one chosen
                # while off, a MAX lowered, a failure's back-off) or by a named time, bounded by the last wake/boot/skip.
                now = time.time()
                rhythm, named = now + self._interval(st), target_ts(st.get(WAKE_TARGET_STATE_KEY))
                due = rhythm if self._sleeps_past(rhythm) else max(self._next_wake_at, now)
                if isinstance(self._last_skip, dict):
                    st[LAST_SKIP_STATE_KEY] = self._last_skip  # also recover the basis when a skip's own save failed
                if named is not None and named > now:
                    due = min(due, max(named, self._not_before()))
                st.update({NEXT_WAKE_STATE_KEY: due, APPOINTMENT_STATE_KEY: due})

            refusal, note = _persist_start(source, shown, stopped_here=self._stopped, already_on=self.enabled,
                                           schedule=None if self.enabled else schedule)
            if refusal:
                return refusal
            from ouroboros.consciousness_view import clock_at, on_sentence, panic_start_sentence
            self._seed_owed = own_time_seed.settle(self._drive_root)  # a fresh install's seed, before any wake can start
            if self._enabled:
                return ("Consciousness is on." + note + panic_start_sentence(shown)
                        if shown and shown.get("why") == "held" else "Consciousness is already on." + note)
            self._switch_epoch += 1
            self._next_wake_at = self._appointment_at = due
            self._stopped, self._enabled, self._stop_source = False, True, ""
            at = clock_at(self._due_at())
        if after_panic:  # resume owed replies and SSH holders only on a return from Panic
            from ouroboros.peer_ssh_manager import resume_peers_after_consciousness_return
            resume_peers_after_consciousness_return(self._drive_root)
        try:  # where it may speak now: one read that never holds the start (the words 15.11, 5A)
            from ouroboros.places import load_places
            places = load_places(self._drive_root)
        except Exception:
            log.debug("consciousness: places unreadable for the start sentence", exc_info=True)
            places = None
        try:  # read now with the display's short wait so a spent/unreadable window names no wake without holding commands
            from ouroboros.consciousness_allowance import allowance_window
            allowance = str(allowance_window(self._drive_root, allow_stale=True).get("status") or "")
        except Exception:
            allowance = "allowance_unknown"
        return on_sentence(at, places, get_consciousness_autonomy(), get_consciousness_daily_usd(), allowance) + note + panic_start_sentence(shown)

    def _later_control_notice(self) -> str:
        status = "on" if self.enabled else "off"
        return f"A later command superseded this Stop. Consciousness is now {status}."

    def stop(self, source: str = "") -> str:
        """Stop this process first, then save the stop with ``source`` (``OWNER_STOP`` or ``AGENT_STOP``); Panic names
        none, its own bounded writer saves its controls. The mind's stop never relabels one this process holds."""
        from ouroboros.server_control import panic_termination_requested
        from supervisor.panic_choice import settle_grants, withdraw
        ordinary = not panic_termination_requested()  # read before the lock: Panic's stop holds it no longer
        with self._lock:
            self._switch_epoch += 1
            switch = self._switch_epoch
            if source != AGENT_STOP or not self._stopped or self._stop_source == AGENT_STOP:
                self._stop_source = source or OWNER_STOP
            self._stopped, held_by = True, self._stop_source
            was_enabled, self._enabled = self._enabled, False
            if ordinary:  # under the lock a Start decides in: the offer and the choice end, saved or not
                withdraw(wait=False)
        settle_grants()  # a wake's grant already being written lands first, none is admitted after; not under Panic
        saved = ""
        if source and not panic_termination_requested():
            with self._lock:  # an overlapping Start may have superseded this Stop while grants drained
                if switch != self._switch_epoch:
                    return self._later_control_notice()
                if not panic_termination_requested():
                    saved = _persist_stop(held_by)
        wake = self.live_wake()
        from supervisor.consciousness_carriers import autonomous_tasks, live_task_rows
        from ouroboros.conversation_lease import live_authors
        from supervisor.active_activity import get_direct_activity_registry
        from supervisor.workers import direct_chat_turn
        direct, turns = [], {}
        for entry in get_direct_activity_registry().actors():
            task_id = str(entry.activity_id)
            turn = direct_chat_turn(task_id) or {}
            metadata = turn.get("metadata") or {}
            if turn:  # its title and metadata name it if the switch ends it
                turns[task_id] = {"title": str(turn.get("title") or turn.get("suggested_name") or ""), "metadata": metadata}
            if is_consciousness_origin(metadata) and metadata.get("work_kind") != "owner":
                direct.append(task_id)
        # Its own wake by identity too: bound before delivery, a direct turn is no chat turn yet.
        authors = live_authors(drive_root=self._drive_root)
        wakes = list(dict.fromkeys(([wake] if wake else []) + direct + autonomous_tasks() + authors))
        # Work started on my human's cited words is theirs: the switch leaves it running and says so, quote and all,
        # in the same Main row every surface shows (owner 06.11, 3A); they cancel it from its card if the cite was wrong.
        from supervisor.consciousness_carriers import cited_owner_roots, cited_owner_schedules
        kept = "".join(f"\nKept running on your words (task {task_id}): «{quote}»" for task_id, quote in cited_owner_roots())
        kept += "".join(f"\nKept firing on your words (schedule {sid}): «{quote}»"
                        for sid, quote in cited_owner_schedules(self._drive_root))
        if switch != self._switch_epoch:  # the live census may now include work admitted after a newer Start
            return self._later_control_notice()
        if not wakes and not was_enabled:
            return "Consciousness is already off." + saved + kept
        for task_id in wakes:
            threading.Thread(target=self._stop_live_wake, args=(task_id,), name="wake-stop", daemon=True).start()
        # What Off leaves and what it ends, in the same row (owner 09.11, variant A). The stops are already on their
        # way: the place count is one read that never holds or fails them; what it ends is named from memory.
        from ouroboros.consciousness_view import off_sentence, stopping_words
        from ouroboros.place_projection import letters_can_start_work
        try:
            from ouroboros.places import load_places
            places = load_places(self._drive_root)
        except Exception:
            log.debug("consciousness: places unreadable for the stop sentence", exc_info=True)
            places = None
        ending = stopping_words(wakes, wake=wake, rows={**live_task_rows(wakes), **turns}, authors=set(authors),
                                places=places) if wakes else ""
        said = off_sentence(places, letters=letters_can_start_work(self._drive_root))
        return " ".join(part for part in (said, ending) if part) + saved + kept

    @staticmethod
    def _stop_live_wake(task_id: str) -> None:
        from supervisor import worker_chat_lane, workers

        try:
            turn = workers.direct_chat_turn(task_id)
            from supervisor.consciousness_carriers import stop_pooled_wake
            if turn is not None:
                worker_chat_lane.stop_direct_chat_turn(task_id, turn)
            # A handoff can race this read. An intent survives it and the ordinary
            # sweep routes the stop to whichever carrier owns the id now.
            stop_pooled_wake(task_id)
        except Exception:
            log.debug("consciousness: graceful stop of wake %s failed", task_id, exc_info=True)

    def _saved_stop_source(self) -> str:
        """Read active Panic first, then the confirmed saved source. A saved Panic keeps its name across restart and
        a later Off of a stopped clock does not rename it. Without a confirmed source use this process's own stop."""
        try:
            if panic_blocks_wake(self._drive_root):  # a Panic waiting to be saved outranks an older saved stop (review r4)
                return PANIC_STOP
            from supervisor.state import control_value, read_state
            known, source = control_value(read_state(self._drive_root).projection(), STOP_SOURCE_KEY)
            if known and source:
                return str(source)
        except Exception:
            pass
        return self._stop_source

    def status_snapshot(self, *, behind: bool = False) -> Dict[str, Any]:
        from supervisor.consciousness_carriers import queued_wakes

        wake = self.live_wake()
        window = self._allowance_view(time.time(), behind=behind)
        context = self._context_facts(window)
        values = (self.enabled, get_consciousness_autonomy(), _iso(self._due_at()),
                  _iso(self._last_wake_at), self._last_wake_task_id, self._last_wake_outcome, self._last_error,
                  window.get("settled_usd"), window.get("limit_usd"), str(window.get("resets_at") or ""),
                  len(context["counted_roots"]), int(get_consciousness_max_tasks()), wake,
                  int(window.get("unknown_unmetered") or 0), bool(window.get("integrity_degraded")))
        places = context.pop("places")
        # Held: its own wake waits in the pool (paused, held or not yet dispatched), not running.
        held = bool(wake) and wake in queued_wakes(held_only=True)
        from ouroboros.consciousness_hold import held_wake_cause
        from ouroboros.place_projection import starts_work_here
        from supervisor.panic_choice import handover_available
        return {**dict(zip(SNAPSHOT_KEYS, values)), **context, "appointment_at": _iso(self._appointment_at),
                "live_wake_held": held, "stop_held_here": self._stopped,
                # What holds it, proven from its records; the current window's own verdict stays beside it.
                "live_wake_hold": held_wake_cause(self._drive_root, wake, window=window if self._enabled else None) if held else None,
                "allowance_status": str(window.get("status") or ""),
                # Who turned it off (owner, panic, agent_tool): the switch's state line names a Panic (5A).
                **({"stop_source": source} if not self._enabled and (source := self._saved_stop_source()) else {}),
                **({"panic_choice_available": True} if self._enabled and handover_available(self._drive_root) else {}),
                "allowance_open_rows": window.get("accounting_open_rows"),
                "allowance_room_after": str(window.get("room_after") or ""),
                "model_route": model_route(),
                # A linked Ouroboros's row says whether its letters start work here: the switch's words name it.
                "places_brief": [{**{key: place.get(key) for key in ("place_id", "label", "state")},
                                  **({"connector": "ouroboros", "letters_start_work": starts_work_here(place)}
                                     if place.get("connector") == "ouroboros" else {})}
                                 for place in places] if places is not None else None}

    def details_snapshot(self, requested_enabled: bool | None) -> Dict[str, Any]:
        """The full read-only panel; the state endpoint keeps its small snapshot."""
        from ouroboros.consciousness_view import detailed_consciousness_state

        return detailed_consciousness_state(self._drive_root, self.status_snapshot(), requested_enabled)

    def _context_facts(self, window) -> dict:
        from ouroboros.consciousness_view import cause_views, place_views, root_views
        from supervisor.queue import live_consciousness_roots
        try:
            places = place_views(self._drive_root, window, rooms=False)
        except Exception:
            places = None
        return {"spend_by_cause": cause_views(window.get("spend_by_cause"), places),
                "counted_roots": root_views(live_consciousness_roots(), places), "places": places}

    def _allowance_view(self, now: float, *, behind: bool = False) -> Dict[str, Any]:
        """The window a status shows, until its ``room_after`` (the instant at which rows that leave turn its verdict) or
        a new limit. It is due a TTL from the end of its read, whichever way the clock was set, and once a wake settled
        since that read began: a reader that polls (``behind``) takes it at once while the process's one read brings the next."""
        began, read_at, window = self._allowance
        room = parse_deadline_ts(window.get("room_after"))
        stands = window.get("limit_usd") == float(get_consciousness_daily_usd()) and (room is None or now <= room.timestamp())
        if stands and began[0] == self._settlement_epoch and abs(now - read_at) < ALLOWANCE_VIEW_TTL_SEC:
            return window
        if not (behind and stands and (window.get("status") == STATUS_AVAILABLE or window.get("integrity_degraded") is False)):
            return self._read_allowance(now)  # also for an unread ledger, and a spent day whose degraded one names no room
        if _VIEW_FLIGHT.take():
            try:
                threading.Thread(target=self._read_behind, args=(now,), name="consciousness-allowance", daemon=True).start()
            except Exception:  # no thread to start (a PID-limited container): this answer reads for itself
                return self._read_behind(now)
        return window

    def _read_behind(self, now: float) -> Dict[str, Any]:
        """The display read that holds ``_VIEW_FLIGHT``: none once a stop has begun, and a later stop's census counts it."""
        try:
            from ouroboros.owned_shutdown import stop_begun

            return self._allowance[2] if stop_begun() else self._read_allowance(now)
        finally:
            _VIEW_FLIGHT.done()

    def _read_allowance(self, now: float, *, admits: bool = False) -> Dict[str, Any]:
        """One read of the window, dated from the moment it ENDED, so a long read is reused like a short one. Of two
        reads the status keeps the one that BEGAN later, whoever asked and whichever lands last. A wake's (``admits``)
        is exact and carries no display forecast, which only a spent day has: such a day leaves nothing to show."""
        began = (self._settlement_epoch, time.monotonic())
        try:
            window = allowance_window(self._drive_root, now=now, allow_stale=not admits, **({} if admits else {"forecast": True}))
        except Exception as exc:  # the reader types every failure; this is the last net
            window = {"status": STATUS_UNKNOWN, "error": f"{type(exc).__name__}: {exc}", "limit_usd": float(get_consciousness_daily_usd())}
        shown = window if not admits or window.get("status") == STATUS_AVAILABLE else {}
        with self._allowance_lock:
            self._allowance = max((began, now + time.monotonic() - began[1], shown), self._allowance, key=lambda read: read[0])
        return window

    def _routing_facts(self, chat_id: int) -> Dict[str, Any]:
        """The Main-lane host facts an owner turn in this chat gets (the routing manifest,
        the addressable roots). A wake is an ordinary Main turn, so the results it may
        continue must be addressable the same way; a failed seam is disclosed and the wake
        still starts fresh work."""
        try:
            facts = self._routing_metadata_fn(int(chat_id)) if self._routing_metadata_fn else {}
        except Exception:
            log.warning("consciousness: Main routing facts unavailable for this wake", exc_info=True)
            return {}
        return dict(facts) if isinstance(facts, dict) else {}

    def _destination(self) -> Tuple[Optional[int], str]:
        """Where a wake speaks, observed once per tick (``owner_chat_id_fn``, ``owner_chat_of`` on the server): the bound
        owner chat, or Main while the callback answers that slot is KNOWN empty (``None``); a callback that raises, or a
        slot that holds no chat, is ``(None, why)``. Before this rule the wake waited for a bound chat as its only
        destination (``8212eebed``); Main is a destination every surface shows."""
        try:
            bound = self._owner_chat_id_fn()
            if bound is None:
                return WEB_UI_CHAT_ID, ""
            chat_id = int(bound)
        except Exception as exc:
            return None, str(exc) or type(exc).__name__
        return (chat_id, "") if chat_id else (None, "the owner chat slot holds no chat")

    def _record(self, event_type: str, **fields: Any) -> None:
        try:
            append_jsonl(self._drive_root / "logs" / "events.jsonl", {"ts": utc_now_iso(), "type": event_type, **fields})
        except Exception:
            log.debug("consciousness: %s not recorded", event_type, exc_info=True)
