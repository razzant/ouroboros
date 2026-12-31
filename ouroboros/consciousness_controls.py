"""Wake controls: their persisted owner provenance and custody of the single clock pass at shutdown."""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from functools import wraps
import logging
import threading
import time
from typing import Any, Dict, Optional, Tuple

from ouroboros import own_time_seed
from ouroboros.deadline_utils import parse_deadline_ts

log = logging.getLogger(__name__)


@dataclass
class WakeBinding:
    """An ID prepared by the clock and its terminal, if the lane publishes it before answering admission."""

    wake: dict
    terminal: tuple[bool, dict | None] | None = None


class TickFlight:
    """One process-wide clock pass (a check, a display's read) owns its I/O across generations, one finish bound a pass."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._active: object | None = None
        self._finish_by: float | None = None

    def take(self) -> bool:
        if not self._changed.acquire(blocking=False):
            return False
        try:
            if self._active is not None:
                return False
            self._active = object()
            self._finish_by = None
            return True
        finally:
            self._changed.release()

    def done(self) -> None:
        with self._changed:
            self._active = None
            self._changed.notify_all()

    def active(self) -> bool:
        return self._active is not None

    def finish(self, deadline: float | None) -> bool:
        """Ordinary doors may wait on the same pass, never past the first offer. Panic takes no lock."""
        from ouroboros.server_control import panic_termination_requested

        if panic_termination_requested():
            return not self.active()
        with self._changed:
            active = self._active
            if active is None or panic_termination_requested():
                return active is None
            now = time.monotonic()
            bound = deadline if deadline is not None else now
            self._finish_by = bound if self._finish_by is None else min(self._finish_by, bound)
            if self._finish_by <= now:
                return False
            return self._changed.wait_for(lambda: self._active is not active,
                                          timeout=self._finish_by - now)


def _iso(ts: float) -> str:
    return _dt.datetime.fromtimestamp(float(ts), tz=_dt.timezone.utc).isoformat() if ts else ""


def _money_skip_basis(skip: Any, next_wake_at: float) -> Optional[Tuple[float, float, float]]:
    """(Time chosen, limit met, time skipped) for an exhausted allowance skip that set this attempt."""
    if not isinstance(skip, dict) or skip.get("reason") != "allowance_exhausted":
        return None
    allowance = skip.get("allowance") if isinstance(skip.get("allowance"), dict) else {}
    limit, skipped = allowance.get("limit_usd"), parse_deadline_ts(skip.get("at"))
    try:
        chose_this_wake = skip.get("next_wake_at") == _iso(next_wake_at)
    except (OverflowError, OSError, ValueError):
        return None
    if not chose_this_wake or type(limit) not in (int, float) or skipped is None:
        return None
    return float(next_wake_at), float(limit), skipped.timestamp()


def refused_limit(skip: Any, next_wake_at: float) -> Optional[tuple]:
    """The limit of all works (``limit_identity``) whose refusal set this attempt, None for any other."""
    if (isinstance(skip, dict) and skip.get("reason") == "budget_exhausted" and isinstance(skip.get("limit"), (list, tuple))
            and next_wake_at > 0 and skip.get("next_wake_at") == _iso(next_wake_at)):
        return tuple(skip["limit"])
    return None


class _PassChanged(Exception):
    """The guarded clock write lost its basis before deciding under the state lock."""


def _save_clock(mutator, *, current=None) -> bool | None:
    """True on return from storage, False if superseded, None on a storage error."""
    from supervisor import state

    if current is not None and not current():
        return False

    @wraps(mutator)
    def update(st):
        if current is not None and not current():
            raise _PassChanged
        mutator(st)

    try:
        state.update_state(update)
    except _PassChanged:
        return False
    except Exception:
        log.debug("consciousness: clock state not persisted", exc_info=True)
        return None
    return True


def panic_blocks_wake(drive_root: Any, *, strict: bool = False) -> bool:
    """An active or unreceived Panic bars wakes; strict observers distinguish an unreadable input."""
    from ouroboros.installation_stop import installation_panic
    from ouroboros.server_control import panic_termination_requested

    return panic_termination_requested() or installation_panic(drive_root, strict_receipt=strict)


# Who turned consciousness off, saved in the same state write as ``bg_consciousness_enabled`` (owner 11.11, 5A; the
# twin of /evolve off's provenance): the owner's doors (/bg from the app, Telegram or a setup page) and Panic leave a stop
# only the owner's start lifts, in every mode (P0: the owner's decision binds in Cyber Pro too); toggle_consciousness lifts only
# a stop it placed. A stop with no saved source (placed before this key, a recovered state) is unknown: owner's.
STOP_SOURCE_KEY = "bg_consciousness_stop_source"
OWNER_STOP, PANIC_STOP, AGENT_STOP = "owner", "panic", "agent_tool"
UNKNOWN_STOP = "unknown"  # a later Off found it stopped in a way the state could not say: that stays the reason
_STOPPED_BY = {OWNER_STOP: "the owner turned it off", PANIC_STOP: "Panic turned it off"}


class _StopHolds(Exception):
    """Raised inside the state write: the standing stop is not the mind's to lift, and nothing is written."""


def held_stop_text(source: Any) -> str:
    who = _STOPPED_BY.get(str(source or ""), "who turned it off is not recorded")
    return (f"Background consciousness stayed off: {who}, and that stop holds against toggle_consciousness. "
            "Only the owner's /bg start (Start in the app or in Telegram) turns it back on.")


# Only the switch decision's primary counts. Recovery can write a primary before its mutator runs.
_BACKUP_UNSAVED = " Saved, but the state's backup copy was not written ({})."


def _persist_start(source: str, shown: Optional[dict] = None, *, stopped_here: bool = False,
                   already_on: bool = False, schedule=None) -> Tuple[str, str]:
    """Check authority and save Start in the same lock. Owners can turn the clock on from any door after Panic or an
    unreadable stop (27.11, as in 7.12.1). Only still-valid desktop ``shown`` proof (``panic_choice.confirm_start``)
    also records a choice of Panic-stopped work in this process (``note_start``). Return ``(refusal, note)``."""
    from supervisor.panic_choice import NOT_AS_SHOWN, note_start, still_valid_at_write
    from supervisor.state import StateUnavailable, control_value, update_state

    mutated = False
    def enable(live: Dict[str, Any]) -> None:
        nonlocal mutated
        known, enabled = control_value(live, "bg_consciousness_enabled")
        source_known, stopped_by = control_value(live, STOP_SOURCE_KEY)
        if source != OWNER_STOP and not (known and (enabled is True or (source_known and stopped_by == AGENT_STOP))):
            raise _StopHolds(stopped_by if known and source_known else "")  # Panic's, the owner's or an unknown stop
        if shown is not None and ((stopped_here and shown.get("why") == "held") or not still_valid_at_write(live, shown)):
            raise _StopHolds(NOT_AS_SHOWN)
        live["bg_consciousness_enabled"] = True
        live.pop(STOP_SOURCE_KEY, None)
        own_time_seed.accept(live)  # a fresh install's first accepted Start owes its seed in this same write
        if schedule is not None:
            schedule(live)
        mutated = True

    try:
        update_state(enable, confirm=("bg_consciousness_enabled", STOP_SOURCE_KEY))
        note_start(shown)
    except _StopHolds as held:
        return (NOT_AS_SHOWN if held.args[0] == NOT_AS_SHOWN else held_stop_text(held.args[0])), ""
    except StateUnavailable as exc:
        if mutated and exc.primary_written:
            note_start(shown)
            return "", _BACKUP_UNSAVED.format(exc.reason)
        if already_on or shown:
            before = "already on" if already_on else "off"
            choice_note = " No choice over Panic-stopped tasks was handed over." if shown else ""
            return f"The clock was {before}. This Start was not saved ({exc.reason}); nothing new was started.{choice_note}", ""
        return f"Background consciousness stayed off: runtime state is unavailable ({exc.reason}); nothing was started.", ""
    return "", ""


def _persist_stop(source: str) -> str:
    """Save a stop with who placed it: "" or the disclosure that it holds only in this process. The mind's stop never
    relabels a standing stop that is not its own (the owner's, Panic's or an unknown one)."""
    from supervisor.state import StateUnavailable, control_value, update_state

    mutated = False
    def disable(live: Dict[str, Any]) -> None:
        nonlocal mutated
        known, enabled = control_value(live, "bg_consciousness_enabled")
        source_known, stopped_by = control_value(live, STOP_SOURCE_KEY)
        if source == AGENT_STOP and not (known and enabled is True) and not (source_known and stopped_by == AGENT_STOP):
            kept = stopped_by if source_known and stopped_by in _STOPPED_BY else ""  # "" stays unknown
        else:
            kept = source
        from supervisor.panic_choice import start_needs_proof
        if why := start_needs_proof(live):  # an Off of a clock already stopped so never makes that stop an ordinary one
            kept = PANIC_STOP if why == "panic" else UNKNOWN_STOP
        live["bg_consciousness_enabled"] = False
        if kept:
            live[STOP_SOURCE_KEY] = kept
        else:
            live.pop(STOP_SOURCE_KEY, None)
        mutated = True

    try:
        update_state(disable, confirm=("bg_consciousness_enabled", STOP_SOURCE_KEY))
    except StateUnavailable as exc:
        if mutated and exc.primary_written:
            return _BACKUP_UNSAVED.format(exc.reason)
        return f" Not saved (runtime state unavailable, {exc.reason}): the stop holds in this process only."
    return ""


def owner_chat_of(st: Dict[str, Any]) -> Optional[int]:
    """The owner chat a state read names, the clock's ``owner_chat_id_fn`` on the server: the bound chat, or ``None``
    while the slot is KNOWN empty: no owner message has bound one (``gateway.control._admit_description_task``
    places a press by the same rule). A binding that cannot be read now, or a slot that holds no chat, raises
    ``LookupError`` saying why: a failed read never reads as an empty slot, and a missing value never as chat 0."""
    from supervisor.state import STATE_READ_KEY, control_value

    known, chat_id = control_value(st, "owner_chat_id")
    if known and chat_id is None:
        return None
    if known:
        try:
            if type(chat_id) is not bool and int(chat_id):
                return int(chat_id)
        except (TypeError, ValueError):
            pass
        raise LookupError(f"the owner chat slot holds {chat_id!r}")
    read = st.get(STATE_READ_KEY) if isinstance(st, dict) else None
    if isinstance(read, dict) and read.get("quality") not in ("current", "recovered", "recovered_transient"):
        reason = f": {read['reason']}" if read.get("reason") else ""
        raise LookupError(f"runtime state {read.get('quality')}{reason}")
    raise LookupError("the owner chat binding is not confirmed")  # a recovery holds it unconfirmed
