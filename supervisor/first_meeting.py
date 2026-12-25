"""My human's press of Start opens the first meeting: one host-started root, at most once per state.

Setup's Finish (the wizard's Start, ``POST /api/onboarding/complete``) records ``OUROBOROS_ONBOARDING_COMPLETED_AT``,
and the first state minted after it is born owing the meeting (``state_initialization.first_state`` stores ``owed``
under ``FIRST_MEETING_KEY``). Only such a state owes one: a state minted before a setup, an install without one (Colab,
headless, env-only) and every state an earlier release minted do not. ``admit_first_meeting`` runs at each supervisor
start (``server._run_supervisor``) and, whatever the consciousness switch says, admits ONE ordinary root the way
``gateway.control._admit_description_task`` admits a press's work: in Main, where the press was made (owner item 1),
never in an owner chat bound since (a Telegram chat whose first message arrived before this start). Its objective is the
host's prompt for my human's press of ``setup_start`` (``objective_author`` ``ui_control``): when the press happened,
nothing else. What to say or do is the mind's, from its context (the Runtime ``setup`` facts, ``context_first_hour``).

Order: the key moves ``owed`` -> ``admitting`` with the root's id BEFORE the admission, then -> ``admitted``. A start
that finds ``admitting`` admits the same id again, and the queue refuses an id it holds or has a result for
(``_require_unique_task_id``; the durable admission saves the queue row, then writes its scheduled receipt), so the
meeting is admitted at most once, and a crash between the write and the admission leaves the record that retries it.
A refused admission stays ``admitting`` with its reason for the next start, as when a Restart door already took its
list (``restart_intake_closed``: admitted then, it would only wait held after that Restart), unless an earlier start's
admission of that id is proven (that cutoff refuses before the id's lookup: ``admitted``); an ``unconfirmed`` one
keeps its id there too, never ``admitted``: its saved outcome unknown, a duplicate its own row and card do not prove
(``_earlier_admission_unproven``), or an earlier start's id the queue could not look up. Its saved row that a restart
holds while its card cannot be read stays under that hold for Resume, never failed, as every never-started row a stop
holds (``restart_retention.conserve_unreadable_pending``): failed, the meeting would never run, and no later start
admits its id again. No receipt is written for it afterwards.
While setup's chosen access level waits
for a restart (this process still runs its boot level: ``restart_required``), nothing is admitted: the meeting stays
owed for the restarted process, so it never runs under a level my human did not choose and a desktop restart never
consumes it. A message of mine to my human that already
exists (``dialogue_store.owner_exchange``) settles it as ``not_needed``; a dialogue or state that cannot be read leaves
it as it was. Every attempt writes one ``first_meeting`` row to ``logs/events.jsonl``.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict, Tuple

from ouroboros.task_results import new_task_id
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

FIRST_MEETING_KEY = "first_meeting"
CONTROL = "setup_start"  # the press: setup's Start, the end of the wizard
_OPEN = frozenset({"owed", "admitting"})


class _Settled(Exception):
    """The meeting was settled or claimed with another id meanwhile: nothing to write."""


def owed(pressed_at: str, surface: Any = None) -> Dict[str, Any]:
    """What a first state minted after setup is born with: the meeting its press of Start opens, and the page it was
    pressed on (``settings_setup_contract.ONBOARDING_SURFACE_KEY``), when that page said."""
    return {"state": "owed", "pressed_at": str(pressed_at), **({"client_surface": surface} if surface else {})}


def objective(pressed_at: str) -> str:
    """The host's words for the press: when it happened, never what to do (BIBLE P5). The first line is the name the
    work's card shows until one is coined (``project_naming.admission_names``)."""
    return f"Setup finished\n\nMy human pressed Start at the end of setup at {pressed_at or 'an unrecorded time'}."


def admit_first_meeting(drive_root: Any) -> str:
    """At a supervisor start: admit the meeting this state owes, once. Returns the outcome word, recorded as one row:
    ``none`` (nothing owed), ``not_needed``, ``deferred``, ``refused``, ``unconfirmed`` or ``admitted``."""
    from supervisor.state import load_state

    try:  # a start never fails on this, its state read included; the key stays as it was and the next start repeats it
        meeting = load_state().get(FIRST_MEETING_KEY)
        if not isinstance(meeting, dict) or meeting.get("state") not in _OPEN:
            return "none"
        outcome, detail = _admit(drive_root, meeting)
    except Exception as exc:
        log.warning("first meeting not admitted", exc_info=True)
        outcome, detail = "deferred", {"reason": f"{type(exc).__name__}: {exc}"}
    try:
        append_jsonl(pathlib.Path(drive_root) / "logs" / "events.jsonl",
                     {"ts": utc_now_iso(), "type": "first_meeting", "outcome": outcome, **detail})
    except Exception:
        log.debug("first meeting row not recorded", exc_info=True)
    return outcome


def _admit(drive_root: Any, meeting: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    from ouroboros import dialogue_store
    from ouroboros.config import get_runtime_mode, load_settings, normalize_runtime_mode
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.store import StoreError
    from supervisor.queue import enqueue_with_admission_receipt
    from supervisor.state import StateUnavailable, update_state

    chosen = normalize_runtime_mode(load_settings().get("OUROBOROS_RUNTIME_MODE"))  # what Finish saved (policy applied)
    if chosen != get_runtime_mode():
        return "deferred", {"reason": f"a restart into the chosen access level ({chosen}) comes first"}
    try:
        _theirs, mine = dialogue_store.owner_exchange(drive_root)
    except StoreError as exc:
        return "deferred", {"reason": f"the dialogue could not be read ({type(exc).__name__})"}
    held = str(meeting.get("task_id") or "")  # an earlier start's id: its admission may already be saved
    if mine:
        update_state(lambda live: _settle(live, "not_needed", held))
        return "not_needed", {"reason": "a message of mine to my human exists", **({"task_id": held} if held else {})}
    chat_id = WEB_UI_CHAT_ID  # the press's own room, whatever owner chat is bound or unread
    task_id = held or new_task_id()
    try:
        update_state(lambda live: _claim(live, task_id, chat_id))
    except _Settled:
        return "none", {}
    except StateUnavailable as exc:
        return "deferred", {"reason": f"state not written: {exc.reason}"}
    pressed_at, surface = str(meeting.get("pressed_at") or ""), meeting.get("client_surface")
    admitted = enqueue_with_admission_receipt({
        "id": task_id, "type": "task", "chat_id": chat_id, "root_task_id": task_id, "delegation_role": "root",
        "text": objective(pressed_at),
        "metadata": {"ui_control": {"name": CONTROL, **({"pressed_at": pressed_at} if pressed_at else {})},
                     "objective_author": {"kind": "ui_control", "control": CONTROL},
                     **({"client_surface": surface} if isinstance(surface, dict) else {})},  # as a message's turn carries it
        "_require_worker_pool": True, "_require_unique_task_id": True,
    }, durable=True)  # its queue row is saved before its receipt and before ``admitted``
    answer = admitted if isinstance(admitted, dict) else {"_admission_blocked": "refused"}
    blocked = str(answer.get("_admission_blocked") or "")
    unknown = str(answer.get("_admission_uncertain") or "")
    if not unknown and (blocked == "duplicate_task_id" or (held and blocked == "restart_intake_closed")):
        # The cutoff decides this attempt before looking up the id. It cannot settle a prior, unreadable attempt.
        earlier = _earlier_admission_unproven(drive_root, task_id, pressed_at)
        if earlier is not None:
            blocked, unknown = "", earlier  # an empty reason proves the earlier admission
        elif blocked == "duplicate_task_id":
            unknown = "neither its queue row nor its card was found"
    elif not unknown and held and blocked == "task_id_lookup_failed":  # nothing added now; the earlier start is unread
        unknown = "the earlier start's id could not be looked up"
    if unknown:  # neither admitted nor refused: the id stays ``admitting`` for the next start
        return "unconfirmed", {"task_id": task_id, "reason": unknown}
    if blocked:
        reason = str(answer.get("_worker_pool_disabled_reason") or blocked)
        update_state(lambda live: _settle(live, "admitting", task_id, last_refusal=reason))
        return "refused", {"task_id": task_id, "reason": reason}
    update_state(lambda live: _settle(live, "admitted", task_id))
    return "admitted", {"task_id": task_id, "chat_id": chat_id}


def _earlier_admission_unproven(drive_root: Any, task_id: str, pressed_at: str) -> str | None:
    """None if neither row nor card exists, an empty reason if this meeting was admitted, else why it is unconfirmed.
    Its queue row and its card, each that exists, must both be this press's work (``_press``: the control and, as
    written, the press's time), and the card must confirm it: its host receipt accepted (with its row, or ended), or
    its work started (its running row, or a card that records the start). A saved row without its card (the window
    between the queue's save and the receipt), a card without its row (an older release's reverse), a control's
    ``pending`` seed, a hold's card or an end with neither proves nothing: nothing is retried, written or minted."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
    from supervisor import queue

    with queue._queue_lock:
        running = queue.RUNNING.get(task_id)
        row = (running.get("task") if isinstance(running, dict) else None) or next(
            (row for row in queue.PENDING if isinstance(row, dict) and str(row.get("id") or "") == task_id), None)
    try:
        card = load_task_result(drive_root, task_id, strict=True) or {}
    except Exception as exc:
        return f"its card could not be read ({type(exc).__name__})"
    if any(item and not _press(item, pressed_at) for item in (row, card)):
        return "its id names other work"
    if running is not None or card.get("started_at"):
        return ""  # its work started: only an admitted row is ever handed to a worker
    if not card:
        return "its saved queue row has no card" if row is not None else None
    receipt = card.get("host_admission") if isinstance(card.get("host_admission"), dict) else {}
    if not (receipt.get("status") == "accepted" and receipt.get("token")):
        return "its card does not confirm the admission"
    return "" if row is not None or card.get("status") in _TRULY_TERMINAL_STATUSES else "its card has no queue row"


def meeting_row(item: Any) -> bool:
    """A queue row or a card of the first meeting's work, from memory alone: its metadata names the control."""
    metadata = item.get("metadata") if isinstance(item, dict) else None
    control = metadata.get("ui_control") if isinstance(metadata, dict) else None
    return isinstance(control, dict) and control.get("name") == CONTROL


def _press(item: Any, pressed_at: str) -> bool:
    """A queue row or a card of this press's work (``meeting_row``) with the press's time as written (none when it was
    not recorded)."""
    return meeting_row(item) and str(item["metadata"]["ui_control"].get("pressed_at") or "") == str(pressed_at or "")


def _claim(live: Dict[str, Any], task_id: str, chat_id: int) -> None:
    """Under the state lock, before the admission: the meeting is this id's, ``admitting``."""
    current = live.get(FIRST_MEETING_KEY)
    if not isinstance(current, dict) or current.get("state") not in _OPEN or current.get("task_id", task_id) != task_id:
        raise _Settled()
    live[FIRST_MEETING_KEY] = {**current, "state": "admitting", "task_id": task_id, "chat_id": chat_id,
                               "admitting_at": utc_now_iso()}


def _settle(live: Dict[str, Any], state: str, task_id: str, **fields: Any) -> None:
    """The meeting's next state, written only over the id this start holds (or an unclaimed one)."""
    current = live.get(FIRST_MEETING_KEY)
    if not isinstance(current, dict) or current.get("state") not in _OPEN or current.get("task_id", task_id) != task_id:
        return
    live[FIRST_MEETING_KEY] = {**current, "state": state, f"{state}_at": utc_now_iso(), **fields}
