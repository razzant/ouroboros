"""Incremental card display facts of a task (the narration line, the tool count) in the task's own
card row (``store_task_cards``), never in the body and never activity authority.

The delivery seam records visible model narration and, for a helper, the newest message of the
delegated run it watches (its executor's words, still no narration of the helper's own: a root's
line and the meaning of ``narration`` stay as they are); the loop publishes its existing tool-result
counter. Each is one row-only merge (count never down, newest line wins) that reads and writes no
body and moves no document signature; it waits at most the acquisition slice, so a worker loop or
the supervisor's delivery consumer never queues behind a long store hold for a display fact, and
a busy or refusing store keeps the previous card (a narration line stays owed). The census reads
the card from the hot row it already reads. Old tasks without these facts keep an empty narration
line. The display join uses recorded titles and revisioned waits from the same captured result and
queue actor.

Narration lines of a task are ordered in this process by stamp, then position: the row's dialogue
``seq`` when its writer passes it (including ordered slot retries), then a line without one (by arrival),
then a legacy retry (``owe_late_narration``: its later ``seq`` does not establish order against rows
written meanwhile, so at the held stamp it replaces only a late line this process installed there). A line not
newer than the task's newest is dropped; the newest one not yet written is owed, one per task, never
appended or shown again. Lines are written one write at a time: a narration writes its own store's
owed lines, waiting the slice; the delivery duty's pass (``dialogue_retry.drain``, ``write_owed``)
tries every store's without waiting and requests no wake. A process exit loses owed lines.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict

from ouroboros.dialogue_retry import dialogue_root

log = logging.getLogger(__name__)
MAX_TASKS = 4096  # tasks whose newest line key is kept; evicting one drops its owed line
_LATE = -2  # the rank of a late-saved row: below an unsequenced line (-1) and every seq (>= 0)
_lock = threading.Lock()  # the maps and the arrival counter
_writing = threading.RLock()  # one line write at a time: a write takes the owed lines it finds
_newest: OrderedDict = OrderedDict()  # (root, task_id) -> (stamp, rank, arrival) of its newest line
_owed: OrderedDict = OrderedDict()  # (root, task_id) -> (write root, line, stamp, rank): its newest, unwritten
_late: dict = {}  # (root, task_id) -> (line, stamp) of the late line this process installed and still sees held
_arrivals = 0


def _record(root, task_id, facts):
    if not root or not task_id or not facts:
        return
    from ouroboros import store, store_task_cards
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

    try:
        with store.acquisition_budget(ACQUISITION_SLICE_SEC), store.open_store(root, write=True) as txn:
            store_task_cards.merge(txn, str(task_id), facts)  # nothing for a task without a lifecycle row
    except store.StoreError:
        log.debug("Task card display facts of %s kept as they were: the store is busy or unavailable", task_id,
                  exc_info=True)
    except Exception:
        log.warning("Task card display facts of %s not recorded", task_id, exc_info=True)


def _owe(root, row, rank):
    """Owe the line ``row`` gives its task's card when it is newer than the task's newest: its owner, else None. A
    narration row gives its words; a helper's row that tells what its delegated run said gives that run's newest message.

    A message the engine keys is taken once its text is complete, never by a piece: a draft can be withdrawn, and a piece
    read after other words is the middle of a sentence. A stream without keys has no complete text to wait for."""
    global _arrivals
    told = row.get("narration") is True and row.get("reasoning") is not True
    activity = row.get("delegated_activity") if row.get("delegation_role") == "subagent" else None
    if not root or not row.get("task_id") or not (told or isinstance(activity, dict)):
        return None
    owner, stamp = (dialogue_root(root), str(row["task_id"])), str(row.get("ts") or "")
    text = str(row.get("content", row.get("text", "")) or "")
    if not told:
        from ouroboros.subagent_messages import last_words

        text = next((said for part in reversed(activity.get("parts") or []) if part.get("kind") == "message"
                     and (part.get("speech") or {}).get("op") != "fragment"
                     and (said := last_words({"last_line": part.get("text")}).get("last_line"))), "")
    # The worker's presentation prefix is removed by the room card as well.
    elif text.startswith("💬"):
        text = text[1:].lstrip()
    if not text.strip():
        return None
    with _lock:
        _arrivals += 1
        key = (stamp, rank, _arrivals)
        if owner in _newest and key < _newest[owner]:
            return None
        _newest[owner] = key
        _newest.move_to_end(owner)
        _owed[owner] = (root, text, stamp, rank)
        _owed.move_to_end(owner)
        while len(_newest) > MAX_TASKS:
            gone = _newest.popitem(last=False)[0]
            _owed.pop(gone, None)
            _late.pop(gone, None)
    return owner


def record_narration(root, row, *, seq=None, defer: bool = False):
    """Only an appended, explicitly model-authored progress row of visible speech supplies this line, or a
    helper's row with its delegated run's words (``_owe``); the model's display reasoning (``reasoning``)
    stays in the card's details. ``seq`` is the row's dialogue position (its receipt's), which orders two
    lines of one stamp. A drain sets ``defer`` to owe the line at that position and write the batch with
    ``write_owed``."""
    owner = _owe(root, row, seq if type(seq) is int and seq >= 0 else -1)
    if owner is not None and not defer:
        from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

        _write(owner[0], ACQUISITION_SLICE_SEC)


def owe_late_narration(root, row) -> None:
    """Owe the line of a narration row the dialogue retry buffer saved late; its caller writes it (``write_owed``)."""
    _owe(root, row, _LATE)


def write_owed(*, deadline=None, may_continue=None) -> None:
    """Every store's owed lines, once, without waiting for the store or a running write; never raises or wakes."""
    if _owed:  # read without the lock: a line owed meanwhile is written by its own narration or the next pass
        _write(None, 0, deadline=deadline, may_continue=may_continue)


def _write(name, wait_sec, *, deadline=None, may_continue=None) -> None:
    """The owed lines of the store at bound root ``name`` (every store for None), grouped in one pass: one
    transaction per store; a running write and each store are waited for at most ``wait_sec``."""
    if not _writing.acquire(timeout=wait_sec):  # left owed for the next narration or pass
        return
    try:
        stores: dict = {}
        with _lock:
            for owner, entry in _owed.items():
                if name is None or owner[0] == name:
                    stores.setdefault(owner[0], []).append((owner, entry, _late.get(owner)))
        for root, lines in stores.items():
            if deadline is not None and not os.path.isdir(root):
                continue  # shutdown does not create vanished drives to update a display fact
            if (deadline is not None and time.monotonic() >= deadline) or (may_continue is not None and not may_continue()):
                break
            _write_store(lines, wait_sec)
    finally:
        _writing.release()


def _write_store(lines, wait_sec) -> None:
    from ouroboros import store, store_task_cards

    def held(txn, task_id):
        row = store_task_cards.read(txn, task_id)
        return None if row is None else (row["last_line"], row["last_line_at"])

    mine = {}
    try:
        with store.acquisition_budget(wait_sec), store.open_store(lines[0][1][0], write=True) as txn:
            for owner, (_root, text, stamp, rank), late in lines:  # none for a task without its row
                if rank != _LATE:
                    store_task_cards.merge(txn, owner[1], {"last_line": text, "last_line_at": stamp},
                                           equal_replaces=True)
                    continue
                before = held(txn, owner[1])
                store_task_cards.merge(txn, owner[1], {"last_line": text, "last_line_at": stamp},
                                       over=late[0] if late and late[1] == stamp else None)
                after = held(txn, owner[1])  # a witness only of a line installed here: an equal held one may be another's
                mine[owner] = after if after == (text, stamp) != before or after == late else None
    except store.StoreError:
        log.debug("Owed task card lines kept: the store is busy or unavailable", exc_info=True)
        return
    except Exception:  # not a passing refusal: these lines are not owed again
        log.warning("Owed task card lines not recorded", exc_info=True)
    else:
        with _lock:
            for owner, *_rest in lines:
                if mine.get(owner) is None:
                    _late.pop(owner, None)
                else:
                    _late[owner] = mine[owner]
    with _lock:
        for owner, entry, _held in lines:
            if _owed.get(owner) is entry:
                del _owed[owner]


def record_tool_count(ctx, activity):
    """Publish the counter already accumulated by task_pacing, including restored usage."""
    _record(getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None),
            getattr(ctx, "task_id", ""), {"tool_calls": sum(row["calls"] for row in activity.values())})


def card_facts(task):
    """The census card's facts; ``place_origin`` (``subagent_messages.place_origin``) too, the one present a Main portal
    of a place-born Project work has (no frame of it reaches Main)."""
    from ouroboros.subagent_messages import place_origin

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    calls, origin = task.get("tool_calls"), place_origin(metadata)
    return {"last_line": str(task.get("last_line") or ""),
            "last_line_at": str(task.get("last_line_at") or ""),
            "tool_calls": calls if type(calls) is int and calls >= 0 else 0,
            "detached": bool(task.get("detached_at") or metadata.get("detached_at")),
            **({"place_origin": origin} if origin else {})}


def enrich_activity(activity, facts, projects):
    """Apply cached task facts after exact-work room binding has been resolved."""
    card = facts.get("card") or card_facts({})
    detached = bool(activity.get("detached") or card["detached"])
    activity.update(card, detached=detached)
    project = projects.get(str(activity.get("project_id") or "")) or {}
    activity["project_name"] = str(project.get("name") or activity.get("project_name") or "")


def recorded_wake_title(data: dict, task_id: str) -> dict | None:
    """One wake's own title and its provenance, not a name derived from its prompt."""
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.project_naming import has_model_coined_name

    attempt = data.get("task_attempt")
    if data.get("task_id") != task_id or type(attempt) is not int or attempt < 0 or is_presence_task(data):
        return None
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    continuation = metadata.get("continuation")
    if isinstance(continuation, dict) and continuation.get("work_id"):
        return None  # a Continue names its work, not the wake whose record preceded it
    stamped = data.get("own_time_title") is True
    if not stamped and not is_own_clock_wake(metadata):
        return None  # ordinary runs keep their existing title path
    title, name = data.get("title"), data.get("suggested_name")
    if isinstance(title, str) and title.strip():
        return {"text": title.strip(), "task_attempt": attempt}
    if not isinstance(name, str) or not name.strip():
        return None
    # A coined name is proved by its own recorded value, even if it spells the host's title.
    return {"text": name.strip(), "task_attempt": attempt,
            **({"own_time_title": True} if stamped and not has_model_coined_name(data) else {})}


def merge_activity_display(activity: dict, facts: dict, queue_actor) -> None:
    """An older result cannot erase a current review wait or restore a settled one; the Main projector retains a gap."""
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.terminal_time import captured_task_attempt

    display = dict(facts.get("display") or {})
    recorded_waits = display.pop("model_waits", {})
    attempt = int(activity.get("task_attempt") or 1)
    waits = {key: row for key, row in (activity.pop("model_waits", None) or {}).items()
             if isinstance(row, dict) and row.get("task_attempt") == attempt}
    for wait_id, row in recorded_waits.items():
        if not isinstance(row, dict) or row.get("task_attempt") != attempt:
            continue
        # The decision writer can claim and save without a worker publication. At a tie, use the entire
        # canonical row of that owner; never lend its controls to someone else's or an unreadable live revision.
        live = waits.get(wait_id)
        if live is None or ((row.get("model_wait_owner_id") or "") == (live.get("model_wait_owner_id") or "")
                            and type(row.get("revision")) is type(live.get("revision")) is int
                            and row["revision"] >= live["revision"]):
            waits[wait_id] = row
    activity.update(display)
    if waits:
        activity["model_waits"] = waits
    if (title := facts.get("recorded_wake_title")) and queue_actor and not display.get("late_work"):
        task, ordinal = queue_actor
        if (type(ordinal) is int and ordinal >= 0 and activity.get("task_attempt") == ordinal
                and task.get("id") == activity.get("activity_id")
                and activity.get("kind") != "presence" and not is_presence_task(task)
                and title["task_attempt"] == captured_task_attempt(task, ordinal)):
            # The first direct executor uses 0; the queue and census both show 1.
            activity["run_title"] = {**title, "task_attempt": ordinal}
