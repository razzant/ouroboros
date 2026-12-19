"""A schedule's watch trigger: one ordinary read the host repeats, and the row's work when it sees a change.

ARCHITECTURE §5 "Schedules and follow-ups". A watch row keeps three parts:

- ``trigger`` (public, every projection): ``{"type": "watch", "tool", "mode", "interval_minutes", "max_runs",
  "label", "path"?}``;
- ``watch`` (private, never projected or audited): ``{"arguments", "binding", "equals"?, "bound_at", "bound_by"}``.
  The binding is ``ouroboros.watch_reader.bind_watch``'s answer for that exact tool and arguments, written only by
  ``tools.followup`` under the owner's cited words; no template, HTTP body or timing edit mints, changes or widens it;
- ``watch_state`` (host, private): what the reader observed, as fingerprints, counts and times only, never a raw
  value or id. ``pending`` holds what no admitted run has carried yet (changes and new items counted, windows by
  key), ``runs`` counts confirmed admissions (the receipt's row effect, ``advance``) and ``admitted`` remembers the
  window slots already started, by key and never by time, so a slot that moves keeps its identity.

The reader (``run_duty``, an off-loop host duty) calls ``read_watch`` with no lock held, on a thread of its own
that it waits for at most ``_READ_SEC``; the adapter asks ``still_allowed`` just before it sends the call. Each
answer is folded under the table's own lock only, never Q, after checking the row was not edited, withdrawn,
switched off, held or restarted meanwhile. The admission pass fires a row whose pending items are due (``due_at``) through the
ordinary occurrence protocol, which asks ``claim_live`` again before it admits or recovers a claim; nothing here
starts work. A baseline, a failed, stale or unavailable read and an expired window never wake, and after an
edit, pause, restore or restart only a new answer, observed no earlier than the last, lets pending items fire. A run
carries labelled data (counts, times, window keys) to its work, never instructions."""

from __future__ import annotations

import contextvars
import copy
import datetime
import hashlib
import logging
import re
import threading
import uuid
from typing import Any, Dict, List, Optional

from ouroboros.schedule_contract import watch_definition_error, watch_json_key

log = logging.getLogger(__name__)

STATES = ("pending", "ready", "unavailable", "ended", "limit-reached")  # watch_status.state, exactly
MAX_WINDOWS, MAX_VALID_SEC, READS_PER_PASS = 128, 600, 8
# Bounds of the private state. ``seen`` (mode "key") keeps every item of the latest answer and, up to _MAX_SEEN in all,
# those gone most recently: an item gone for longer counts as new again when it returns. ``pending`` merges its two
# oldest counts past _MAX_BATCHES, so none is lost. ``admitted`` forgets nothing: at _MAX_ADMITTED started windows the
# watch ends with a visible reason rather than risk starting one of them twice.
_MAX_LIST = 1024
_MAX_SEEN, _MAX_BATCHES, _MAX_ADMITTED = 2048, 16, 1024
_MIN_GAP, _FAIL_CAP, _HELD = datetime.timedelta(seconds=30), datetime.timedelta(hours=6), 60.0
_HISTORY = ("runs", "last_triggered_at", "admitted", "advanced_token", "seq", "used_presses")
_KEY = re.compile(r"[0-9a-f]{32}")
_CODE = re.compile(r"[a-z][a-z_]{2,39}")
_UTC = datetime.timezone.utc
_BOOT = uuid.uuid4().hex[:12]  # this process: pending items observed before a restart fire only after a new read
_LOOK: Dict[str, Dict[str, Any]] = {}  # memory only, per data root: a table identity and its earliest check
_LOOK_LOCK = threading.Lock()  # the admission pass and the reader both write it
_DEFER: Dict[str, Dict[str, float]] = {}  # memory only, per data root: rows the reader looks at again later
_OWED: Dict[str, Dict[str, Optional[tuple]]] = {}  # per root in memory: (revision, first due); None while held
_IN_FLIGHT: Dict[str, Dict[str, threading.Thread]] = {}  # memory only, per data root: a read still under way
_IN_FLIGHT_LOCK = threading.Lock()
_READ_SEC = 75.0  # one read's longest hold on the reader: above the adapter's own MCP bound (60 s, joined at 63)
LATCH = threading.Lock()


class _Stale(Exception):
    """An answer observed before the one already folded: the newer one stands."""


class _Unusable(ValueError):
    """An answer this watch cannot use, said in our own words: text the source sent is never copied."""


def _digest(value: Any) -> str:
    """The 128-bit fingerprint a record keeps instead of a value, an item or a window key; 1 and "1" differ."""
    return hashlib.sha256(watch_json_key(value).encode("utf-8")).hexdigest()[:32]


def source_revision(record: Dict[str, Any]) -> str:
    """What is read and what counts: a change starts a new baseline (runs and admitted slots are kept)."""
    trigger, private = record.get("trigger") or {}, record.get("watch") or {}
    return _digest([trigger.get("tool"), trigger.get("mode"), trigger.get("path") or [], private.get("arguments"),
                    private.get("binding"), private.get("equals")])


def revision(record: Dict[str, Any]) -> str:
    """The stale guard: any edit, pause, restore, withdrawal or end since a read began discards its answer, and
    since the state was observed holds its pending items until a new read (``updated_at``: also undone edits;
    ``control``: each time its origin's Stop, Pause or Restart held or released it, also both within one read)."""
    marks = [record.get(key) for key in ("trigger", "watch", "enabled", "delete_requested_at", "completed_at",
                                         "updated_at")]
    control = _stored(record).get("control")
    return _digest(marks + [control] if control else marks)  # a row never held keeps the revision it had


def restricted(record: Dict[str, Any]) -> None:
    """A watch's restriction was just set or released (``followup_policy``, in the same write): an answer read
    before it, folded or still under way, starts nothing after it. The next read is owed at once."""
    if is_watch(record):
        state, mark = _stored(record), _stored(record).get("control")
        record["watch_state"] = {**state, "control": (mark if type(mark) is int and mark > 0 else 0) + 1}


def _stored(record: Dict[str, Any]) -> Dict[str, Any]:
    state = record.get("watch_state")
    return state if isinstance(state, dict) else {}


def _admitted(state: Dict[str, Any]) -> List[str]:
    return [mark for mark in state.get("admitted") or [] if isinstance(mark, str)]


def _full(record: Dict[str, Any]) -> bool:
    return (record.get("trigger") or {}).get("mode") == "windows" and len(_admitted(_stored(record))) >= _MAX_ADMITTED


def exhausted(record: Dict[str, Any]) -> bool:
    """No further run may start: ``max_runs`` is used, or the memory of started windows is full."""
    limit = int((record.get("trigger") or {}).get("max_runs") or 0)
    return (limit > 0 and int(_stored(record).get("runs") or 0) >= limit) or _full(record)


# --- the private half of a definition write (``schedule_lifecycle``, under the table lock) --------------------

def is_watch(record: Any) -> bool:
    trigger = record.get("trigger") if isinstance(record, dict) else None
    return isinstance(trigger, dict) and trigger.get("type") == "watch"


def edit_basis(record: Any) -> str:
    """What an edit of this watch was computed from; "" for a row that is not a watch."""
    return _digest([record["trigger"], record.get("watch")]) if is_watch(record) else ""


def _forget_observations(record: Dict[str, Any]) -> None:
    """A new baseline; runs and started slots stay history whatever an edit does."""
    if isinstance(state := record.get("watch_state"), dict):
        record["watch_state"] = {key: state[key] for key in _HISTORY if key in state}


def _newly_asked(current: Any, incoming: Dict[str, Any]) -> bool:
    """A new citation attests a request; citing the same press again never renews it."""
    from ouroboros.answer_facts import OWNER_PRESS

    old, new = (current or {}).get("watch") or {}, incoming["watch"]
    before, after = old.get("bound_by") or {}, new.get("bound_by") or {}
    if not new.get("bound_at") or not after.get("source"):
        return False
    if after.get("source") != OWNER_PRESS:
        return (new["bound_at"], after) != (old.get("bound_at"), before)
    press = after.get("press")
    if not press or press == before.get("press") or _digest(press) in spent_presses(current or {}):
        return False
    # Older private bindings retained only a delivery address and the label. Equal labels cannot distinguish a
    # new press from another delivery of that old press without its accepted identity.
    return not (before.get("source") == OWNER_PRESS and not before.get("press")
                and before.get("cited") == after.get("cited"))


def press_digest(value: Any) -> Optional[str]:
    """The fingerprint of one recorded choice, or ``None`` when the cite is not an identifiable press."""
    from ouroboros.schedule_contract import recorded_press

    press = recorded_press(value)
    return _digest(press) if press is not None else None


def spent_presses(record: Dict[str, Any]) -> frozenset:
    """Choices spent by this watch or cited by its current or prior assignments, from the row alone.
    A direct request is not a press; another choice with the same label has a different identity."""
    from ouroboros.owner_words import CITED

    spent = {mark for mark in _stored(record).get("used_presses", ()) if isinstance(mark, str)}
    task = record.get("task") if isinstance(record.get("task"), dict) else {}
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    for group in (metadata.get("owner_corpus"), record.get("prior_owner_corpus")):
        for row in group if isinstance(group, list) else ():
            if isinstance(row, dict) and row.get("basis") == CITED and (mark := press_digest(row)) is not None:
                spent.add(mark)
    return frozenset(spent)


def _asks_more(current: Dict[str, Any], incoming: Dict[str, Any]) -> bool:
    """Whether an edit reads or looks for something else, looks more often or may start more runs."""
    old, new = current["trigger"], incoming["trigger"]
    had, runs = int(old.get("max_runs") or 0), new["max_runs"]  # 0: until stopped
    return (source_revision(current) != source_revision(incoming)
            or new["interval_minutes"] < int(old.get("interval_minutes") or 0) or (had > 0 and not 0 < runs <= had))


def settle(current: Any, incoming: Dict[str, Any], private: Any = None, basis: Optional[str] = None) -> None:
    """Give ``incoming`` the private read its trigger runs, judged on the CURRENT row.

    A watch takes ``private``, what ``tools.followup_trigger`` made of the owner's cited words, or keeps the current
    row's: without a new request an edit changes only the label or asks for less. A template, the HTTP door or a stale
    copy never mints or widens one. ``basis`` is the ``edit_basis`` that edit was computed from. Any other trigger
    drops the read."""
    from supervisor.queue_schedules import ScheduleRefused

    if not is_watch(incoming):
        incoming.pop("watch", None)
        _forget_observations(incoming)
        return
    if incoming.get("kind") == "notify":
        raise ScheduleRefused("invalid_template", "a note is shown at a time; a watch starts a task")
    if basis is not None and basis != edit_basis(current):
        raise ScheduleRefused("watch_changed", "this schedule's watch changed while the edit was prepared; read it "
                                               "again and repeat the edit")
    if private is None and is_watch(current):
        private = current.get("watch")
    if not isinstance(private, dict):
        raise ScheduleRefused("watch_unbound", "a watch is set only with schedule_followup or manage_schedules(update), "
                                               "citing the owner's words for that read")
    incoming["watch"] = copy.deepcopy(private)
    if error := watch_definition_error(incoming):
        raise ScheduleRefused("invalid_template", error)
    old_watch = (current or {}).get("watch") or {}
    renewed = (private.get("bound_at"), private.get("bound_by")) != (old_watch.get("bound_at"), old_watch.get("bound_by"))
    if current is not None and (renewed or not is_watch(current) or _asks_more(current, incoming)):
        if not _newly_asked(current, incoming):
            raise ScheduleRefused("watch_unbound", "this watch change needs the owner's request in owner_words; "
                                  "a recorded choice already used for this schedule cannot authorize it again")
    if is_watch(current) and source_revision(current) != source_revision(incoming):
        _forget_observations(incoming)
    if renewed and (press := (private.get("bound_by") or {}).get("press")):
        used = _stored(incoming).get("used_presses", ())
        max_presses = 1024
        if len(used) >= max_presses:
            raise ScheduleRefused("watch_press_limit", f"this schedule retains {max_presses} recorded choices; "
                                  "cite a direct request or create a separate schedule")
        incoming["watch_state"] = {**_stored(incoming), "used_presses": [*used, _digest(press)]}


def revive(current: Dict[str, Any], incoming: Dict[str, Any]) -> bool:
    """Reopen a consumed row on a distinct authorization, only with runs left under the new cap."""
    if exhausted(incoming) or not _newly_asked(current, incoming):
        return False
    _forget_observations(incoming)
    return True


def over(record: Dict[str, Any]) -> str:
    """Why a consumed watch looks no more, and the edit that lets it look again; "" for other rows."""
    if not is_watch(record):
        return ""
    if _full(record):
        return "Ask Ouroboros to start a new watch. It won’t remember which windows already triggered a task."
    if exhausted(record):
        return "Ask Ouroboros to raise the task limit to keep watching."
    return "this watch's source reported its end; set it again at the owner's request to keep looking"


def finish_exhausted(record: Dict[str, Any], now: Optional[datetime.datetime] = None) -> None:
    """Record the same end on admission or a limit edit; a replay keeps the recorded completion time."""
    if not is_watch(record) or not exhausted(record):
        return
    record["watch_state"] = {**_stored(record), "state": "limit-reached", "pending": [], "next_check_at": ""}
    record.update(enabled=False, completed_at=record.get("completed_at") or (now or _now()).isoformat(), next_run_at="")
    if _full(record):
        record["last_error"] = over(record)


# --- observation (the reader, under the table's own lock) ---------------------------------------------------

def _now() -> datetime.datetime:
    return datetime.datetime.now(_UTC)


def _instant(value: Any) -> Optional[datetime.datetime]:
    """An aware ISO instant, else None (a naive time has no meaning across machines)."""
    try:
        parsed = datetime.datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(_UTC) if parsed.tzinfo is not None else None


def _state(record: Dict[str, Any]) -> Dict[str, Any]:
    state, source = _stored(record), source_revision(record)
    if state.get("source") != source:
        state = {**{key: state[key] for key in _HISTORY if key in state}, "source": source, "state": "pending"}
    record["watch_state"] = state
    return state


def _next_seq(state: Dict[str, Any]) -> int:
    state["seq"] = int(state.get("seq") or 0) + 1
    return state["seq"]


def select(value: Any, path: List[Any]) -> Any:
    for depth, step in enumerate(path or []):
        if type(step) is int and isinstance(value, list) and step < len(value):
            value = value[step]
        elif isinstance(step, str) and isinstance(value, dict) and step in value:
            value = value[step]
        else:
            raise _Unusable(f"the answer has nothing at path {list(path[:depth + 1])}")
    return value


def _same(value: Any, target: Any) -> bool:
    numbers = all(type(side) in (int, float) for side in (value, target))  # 1 equals 1.0, never true
    return value == target if numbers else type(value) is type(target) and value == target


def _identity(item: Any) -> Any:
    """What makes an item itself: its ``id``, else its ``key`` (a string or an integer), else the whole item."""
    if isinstance(item, dict):
        return next((item[name] for name in ("id", "key") if type(item.get(name)) is int
                     or (isinstance(item.get(name), str) and item[name])), item)
    return item


def _carried(record: Dict[str, Any]) -> int:
    """The last ``seq`` an unfinished claim of this row carries (``claim_payload``); 0 without one."""
    occ = record.get("occurrence") if isinstance(record.get("occurrence"), dict) else {}
    seq = (occ.get("watch") if isinstance(occ.get("watch"), dict) else {}).get("seq")
    return seq if type(seq) is int and seq > 0 else 0


def _arrived(state: Dict[str, Any], count: int, at: str, carried: int = 0) -> None:
    """Keep ``count`` observed changes until an admitted run carries them; a full list merges its two oldest on
    one side of ``carried``, so a claim's recovery takes away exactly what it carried, never a later count."""
    items = state.setdefault("pending", [])
    items.append({"seq": _next_seq(state), "at": at, "last": at, "count": count})
    if len(items) > _MAX_BATCHES:
        first = int(sum(int(item.get("seq") or 0) <= carried for item in items) == 1)  # one alone stays itself
        oldest, following = items[first:first + 2]
        items[first:first + 2] = [{**following, "at": oldest["at"], "count": oldest["count"] + following["count"]}]


def _observe(record, state, value, now) -> None:
    """change / equals / key: a transition or new items go to ``pending``; the first answer is the baseline."""
    mode = record["trigger"]["mode"]
    base = state.get("baseline") if isinstance(state.get("baseline"), dict) else None
    if mode == "change":
        digest = _digest(value)
        count, state["baseline"] = int(base is not None and base.get("digest") != digest), {"digest": digest}
    elif mode == "equals":
        matched = _same(value, (record.get("watch") or {}).get("equals"))  # entering it, also after A -> B -> A
        count, state["baseline"] = int(base is not None and matched and not base.get("matched")), {"matched": matched}
    else:
        if not isinstance(value, list):
            raise _Unusable("the selected field is not a list; mode 'key' needs a list of items or ids")
        if len(value) > _MAX_LIST:
            raise _Unusable(f"the selected list has {len(value)} items, more than {_MAX_LIST}; read a smaller page")
        marks = list(dict.fromkeys(_digest(_identity(item)) for item in value))
        seen = state.get("seen") if isinstance(state.get("seen"), list) else None
        known, here = set(marks if seen is None else seen), set(marks)  # an empty first list is a baseline too
        count = sum(mark not in known for mark in marks)
        gone = [mark for mark in seen or [] if mark not in here]  # in the order they were last seen
        state["seen"] = gone[max(len(gone) + len(marks) - _MAX_SEEN, 0):] + marks
    if count:
        _arrived(state, count, now.isoformat(), _carried(record))


def _windows(record, state, answer, now, owed_since) -> Optional[Dict[str, Any]]:
    """A prepared answer: fresh windows or a typed unavailability; returns the notice owed, if any."""
    word = answer.get("state") if isinstance(answer, dict) else None
    if word == "unavailable":
        if answer.get("rebind") is True:
            return _trouble(record, state, now, "the source could not identify the selected item", kind="rebind")
        if answer.get("access_lost") is True:
            return _trouble(record, state, now, _REASONS["access_lost"], kind="access_lost")
        return _trouble(record, state, now, "the source reported it is unavailable", owed_since=owed_since)
    if word not in ("ready", "ended"):
        raise _Unusable("mode 'windows' needs a prepared answer: {state: ready, unavailable or ended, observed_at, "
                        "valid_until, windows}")
    observed, valid = _instant(answer.get("observed_at")), _instant(answer.get("valid_until"))
    if observed is None or valid is None or not observed < valid <= observed + datetime.timedelta(seconds=MAX_VALID_SEC):
        raise _Unusable("the answer needs aware times observed_at < valid_until, at most 10 minutes apart")
    if not observed <= now < valid:
        raise _Unusable("the answer was not current when it arrived (its observed_at or valid_until)")
    last = _instant(state.get("observed_at"))
    if last is not None and observed < last:
        raise _Stale()
    if word == "ended":  # also withdraws a due window no run has started: the source cancelled it
        state.update(state="ended", reason="the source reported no further windows", pending=[], windows=[],
                     next_check_at="", last_success_at=now.isoformat(), failures=0,
                     observed_at=observed.isoformat(), valid_until=valid.isoformat())
        state.pop("notice", None)
        record.update(enabled=False, completed_at=now.isoformat(), next_run_at="")
        return None
    windows, parsed, keys = answer.get("windows"), [], set()
    if not isinstance(windows, list) or len(windows) > MAX_WINDOWS:
        raise _Unusable(f"a ready answer needs windows: a list of at most {MAX_WINDOWS}")
    for window in windows:
        key = window.get("key") if isinstance(window, dict) else None
        due, end = (_instant(window.get("due_at")), _instant(window.get("not_after"))) if key else (None, None)
        if not isinstance(key, str) or not _KEY.fullmatch(key) or key in keys or due is None or end is None or end <= due:
            raise _Unusable("each window needs a unique lowercase 32-hex key and aware due_at < not_after")
        keys.add(key)
        parsed.append({"key": key, "due_at": due.isoformat(), "not_after": end.isoformat()})
    parsed.sort(key=lambda item: (_instant(item["due_at"]), item["key"]))
    admitted = set(_admitted(state))
    earlier = {item.get("key"): item for item in state.get("pending") or [] if isinstance(item, dict)}
    pending = []
    for window in parsed:
        if _digest(window["key"]) in admitted or not (
                _instant(window["due_at"]) <= observed < _instant(window["not_after"])):
            continue  # not yet due in this answer, already over, or its slot already started (also after a move)
        old = earlier.get(window["key"])
        pending.append({"seq": old["seq"], "at": old["at"], **window} if old else
                       {"seq": _next_seq(state), "at": observed.isoformat(), **window})
    state.update(pending=pending, observed_at=observed.isoformat(), valid_until=valid.isoformat(),
                 windows=[{"mark": _digest(w["key"]), "due_at": w["due_at"], "not_after": w["not_after"]}
                          for w in parsed])
    _ready(record, state, now)
    return None


def _check_after(record, state, now, *, failures=0) -> datetime.datetime:
    """Check at a known opening even during backoff. While open, keep the requested cadence, with one last
    look before expiry if needed. Only the first answer crossing an opening merits a prompt recheck."""
    trigger = record["trigger"]
    interval = datetime.timedelta(minutes=int(trigger["interval_minutes"]))
    backoff = min(interval * 2 ** min(max(failures - 1, 0), 5), max(interval, _FAIL_CAP))
    times = [now + backoff]
    if trigger["mode"] == "windows":
        admitted, observed = set(_admitted(state)), _instant(state.get("observed_at"))
        previous = _instant(state.get("last_success_at"))
        for window in state.get("windows") or []:
            due, end = _instant(window.get("due_at")), _instant(window.get("not_after"))
            if window.get("mark") in admitted or due is None or end is None or end <= now:
                continue
            if due > now:
                times.append(due)
                continue
            times.append(now + interval)
            if end - now > _MIN_GAP:
                times.append(end - _MIN_GAP)
            if not failures and observed and observed < due and (previous is None or previous < due):
                times.append(now + _MIN_GAP)
        if not failures and state.get("pending") and (valid := _instant(state.get("valid_until"))) and valid > now:
            times.append(valid)
    return max(min(times), now + _MIN_GAP)


def _ready(record, state, now) -> None:
    state.update(state="ready", last_success_at=now.isoformat(), failures=0, reason="",
                 next_check_at=_check_after(record, state, now).isoformat())
    state.pop("notice", None)  # an outage episode ends with a good answer


def _due_window(state: Dict[str, Any], after: datetime.datetime) -> Optional[Dict[str, Any]]:
    """The first known, unstarted window extending past this instant."""
    admitted = set(_admitted(state))
    for window in state.get("windows") or []:
        end = _instant(window.get("not_after"))
        if window.get("mark") not in admitted and end is not None and after < end:
            return window
    return None


def _trouble(record, state, now, reason: str, *, kind="outage", owed_since=None, detail="") -> Optional[Dict[str, Any]]:
    """A look that gave no usable answer: a visible reason and a later retry; returns the notice owed, if any."""
    trigger, failures = record["trigger"], int(state.get("failures") or 0) + 1
    nxt = _check_after(record, state, now, failures=failures)
    state.update(state="unavailable", reason=reason, detail=detail, failures=failures, next_check_at=nxt.isoformat())
    # Suppress repeats until recovery, but a request to wait cannot stand in for an action the owner now needs.
    prior = state.get("notice") or {}
    if prior and (kind == "outage" or kind in prior):
        return None
    facts = {"schedule_id": str(record.get("id") or ""), "label": trigger["label"], "kind": kind,
             "reason": detail or reason}  # a notice keeps the field diagnostics in its Details
    if kind == "outage":
        # The failure may have outlasted a whole window. Its overlap is evidence for a notice only.
        window = _due_window(state, min(owed_since or now, now)) if trigger["mode"] == "windows" else None
        due = _instant(window["due_at"]) if window else None
        if due is None or due > now:
            return None
        facts.update(due_at=window["due_at"], not_after=window["not_after"])
    state["notice"] = {**prior, kind: now.isoformat()}
    return facts


def _checked(record: Dict[str, Any], state: Dict[str, Any], pause_generation: int) -> None:
    state["checked"] = {"revision": revision(record), "boot": _BOOT, "pause_generation": pause_generation}


def observe(record: Dict[str, Any], answer: Any, now: Optional[datetime.datetime] = None, *,
            owed_since=None, pause_generation=0) -> Optional[Dict[str, Any]]:
    """Fold one answer into the row; returns the notice owed, if any. A baseline never wakes, and an answer older
    than the one already folded changes nothing it holds: what is pending keeps waiting for a fresh one."""
    now = now or _now()
    state, notice = _state(record), None
    state["last_checked_at"] = now.isoformat()
    try:
        value = select(answer, record["trigger"].get("path") or [])
        if record["trigger"]["mode"] == "windows":
            notice = _windows(record, state, value, now, owed_since)
        else:
            _observe(record, state, value, now)
            _ready(record, state, now)
    except _Stale:
        state["next_check_at"] = _check_after(record, state, now).isoformat()
        return None  # not ``_checked``: after a restart, pause or edit it frees nothing
    except _Unusable as exc:
        notice = _trouble(record, state, now, "the answer could not be used", detail=str(exc), owed_since=owed_since)
    except (ValueError, TypeError, OverflowError, RecursionError):
        notice = _trouble(record, state, now, "the answer is not plain JSON", owed_since=owed_since)
    _checked(record, state, pause_generation)
    return notice


LOST_ACCESS = {"binding_changed": "rebind", "access_lost": "access_lost"}  # also used at bind time
_REASONS = {  # the adapter's typed ``code`` (``ouroboros.watch_reader``) and the reader's own, in owner words
    "access_lost": "access to this read was lost", "read_refused": "the source refused this read",
    "binding_changed": "the approved read no longer matches the connection or tool",
    "incomplete_answer": "the source sent an incomplete answer", "not_json": "the source's answer is not plain JSON",
    "reader_unavailable": "the source could not be reached", "read_timeout": "the read did not finish in time"}


def fail(record: Dict[str, Any], exc: BaseException, now: Optional[datetime.datetime] = None, *,
         owed_since=None, pause_generation=0) -> Optional[Dict[str, Any]]:
    """A read that gave no answer: its typed code in our words, never the exception's own text or class."""
    now = now or _now()
    state = _state(record)
    state["last_checked_at"] = now.isoformat()
    code = getattr(exc, "code", "")
    code = code if isinstance(code, str) and _CODE.fullmatch(code) else ""
    missing = isinstance(exc, ImportError) and not code
    reason = "this installation has no watch reader" if missing else _REASONS.get(code, "the read failed")
    notice = _trouble(record, state, now, reason, kind=LOST_ACCESS.get(code, "outage"), owed_since=owed_since)
    _checked(record, state, pause_generation)
    return notice


# --- firing (the admission pass) ----------------------------------------------------------------------------

def _live(record: Dict[str, Any], state: Dict[str, Any], now: datetime.datetime) -> List[Dict[str, Any]]:
    """Pending items that may start now: the state is a successful read of this row as it stands, made in this
    process; for windows that answer is still valid, each window not over and its slot remembered once started."""
    if state.get("state") != "ready" or not _fresh(record, state):
        return []
    items = [item for item in state.get("pending") or [] if isinstance(item, dict) and _instant(item.get("at"))]
    if record["trigger"].get("mode") != "windows":
        return items
    observed, valid = _instant(state.get("observed_at")), _instant(state.get("valid_until"))
    if observed is None or valid is None or not observed <= now < valid:
        return []  # a future or expired answer never starts anything; the reader looks again first
    admitted = set(_admitted(state))
    live = [item for item in items if _digest(str(item.get("key"))) not in admitted
            and (end := _instant(item.get("not_after"))) is not None and now < end]
    return live[:max(_MAX_ADMITTED - len(admitted), 0)]  # a full memory starts nothing rather than risk a repeat


def due_at(record: Dict[str, Any], now: Optional[datetime.datetime] = None) -> str:
    """When the earliest item no admitted run carried yet became due, or "" (``schedule_time.firing_point``)."""
    if not is_watch(record) or exhausted(record):
        return ""
    items = _live(record, _stored(record), now or _now())
    field = "due_at" if record["trigger"].get("mode") == "windows" else "at"
    return min((item[field] for item in items), key=_instant) if items else ""


def claim_live(record: Dict[str, Any], occ: Dict[str, Any], now: Optional[datetime.datetime] = None) -> bool:
    """Whether an unstarted claim still carries only what is owed now: asked again under the locks before an
    admission and at recovery (``schedule_occurrence.reconcile``); False discards the claim, nothing is lost."""
    if not is_watch(record):
        return True
    carried = occ.get("watch") if isinstance(occ.get("watch"), dict) else {}
    items = [] if exhausted(record) else _live(record, _stored(record), now or _now())
    if record["trigger"].get("mode") == "windows":
        live = {(item.get("key"), item.get("due_at"), item.get("not_after")) for item in items}
        windows = [(w.get("key"), w.get("due_at"), w.get("not_after")) for w in carried.get("windows") or []
                   if isinstance(w, dict)]
        return bool(windows) and set(windows) <= live  # a moved, ended or started slot is not this claim's any more
    seq = int(carried.get("seq") or 0)
    return any(int(item.get("seq") or 0) <= seq for item in items)


def claim_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    """What a claimed occurrence carries to its work: labelled data (no read result), frozen with the claim."""
    trigger, state = record["trigger"], _stored(record)
    items = _live(record, state, _now())
    out = {"label": trigger["label"], "tool": trigger["tool"], "mode": trigger["mode"],
           "seq": max((int(item.get("seq") or 0) for item in items), default=0)}
    if trigger["mode"] == "windows":
        return {**out, "windows": [{key: item[key] for key in ("key", "due_at", "not_after")} for item in items],
                "observed_at": str(state.get("observed_at") or "")}
    return {**out, "count": sum(int(item.get("count") or 1) for item in items),
            "first_seen_at": min((item["at"] for item in items), key=_instant, default=""),
            "last_seen_at": max((str(item.get("last") or item["at"]) for item in items), key=_instant, default="")}


def advance(record: Dict[str, Any], occ: Dict[str, Any]) -> None:
    """Admission's row effect for a watch (``schedule_occurrence._advance``): one counted run per admitted
    occurrence, even if the row changed since its receipt. What it carried leaves ``pending`` (later arrivals stay),
    its slots are remembered for good, and only a still-current watch can end at its limit."""
    state = record["watch_state"] = _stored(record)
    token = str(occ.get("token") or "")
    if token and state.get("advanced_token") == token:
        return
    now = _now()
    carried = occ.get("watch") if isinstance(occ.get("watch"), dict) else {}
    record.update(last_run_at=now.isoformat(), last_task_id=str(occ.get("task_id") or ""))
    state.update(advanced_token=token, runs=int(state.get("runs") or 0) + 1, last_triggered_at=now.isoformat())
    seq, windows = int(carried.get("seq") or 0), carried.get("windows")
    keys = {w.get("key") for w in windows or [] if isinstance(w, dict) and w.get("key")}
    if keys:
        admitted = _admitted(state)
        state["admitted"] = admitted + sorted({_digest(key) for key in keys} - set(admitted))
    if is_watch(record):
        record["last_error"] = ""
        record.pop("hold", None)
        # Sequence is monotonic across baselines; a rebound read may already have observed even the same key.
        state["pending"] = [item for item in state.get("pending") or [] if isinstance(item, dict)
                            and (int(item.get("seq") or 0) > seq or (windows is not None and item.get("key") not in keys))]
        finish_exhausted(record, now)


# --- projection -----------------------------------------------------------------------------------------------

def status(raw: Dict[str, Any], now: Optional[datetime.datetime] = None) -> Optional[Dict[str, Any]]:
    """``watch_status`` for API, UI and the model: the reader's facts as times and counts, never the private read,
    a read value, an id or a window key."""
    if not is_watch(raw):
        return None
    now, trigger, state = now or _now(), raw["trigger"], _stored(raw)
    current = state.get("source") == source_revision(raw)
    current_read = current and _current_revision(raw, state)  # the reader's process epoch does not travel with a CLI or worker
    last = state.get("state")
    word = last if (current_read or (current and last == "ended" and raw.get("completed_at"))) and last in STATES else "pending"
    if exhausted(raw):
        word = "limit-reached"
    out: Dict[str, Any] = {"state": word, "runs": int(state.get("runs") or 0)}
    if trigger.get("mode") == "windows":
        out.update(windows_used=len(_admitted(state)), window_limit=_MAX_ADMITTED)
    for key in ("last_checked_at", "last_success_at", "last_triggered_at"):
        if state.get(key) and (current or key == "last_triggered_at"):
            out[key] = str(state[key])
    if current_read and _readable(raw):
        if state.get("next_check_at"):
            out["next_check_at"] = str(state["next_check_at"])
        if trigger.get("mode") == "windows":  # the next known window, also while the source is unavailable
            due = (_due_window(state, now) or {}).get("due_at")
        else:
            due = min((item["at"] for item in state.get("pending") or [] if isinstance(item, dict)
                       and _instant(item.get("at"))), key=_instant, default="")
        if due:
            out["due_at"] = str(due)
    private = raw.get("watch") if isinstance(raw.get("watch"), dict) else {}
    if word == "limit-reached":
        out["reason"] = over(raw)
    elif not isinstance(private.get("binding"), dict) or not private["binding"]:
        out["reason"] = "no approved source is saved for this watch; ask Ouroboros to set it again"
    elif suspended(raw):
        out["reason"] = ("the project its work goes to was deleted, so it is not read; edit where its work goes "
                         "to watch again")
    elif word in ("ended", "unavailable") and state.get("reason"):
        out["reason"] = str(state["reason"])[:200]
        if word == "unavailable" and state.get("detail"):  # field diagnostics: for the mind, never the reason
            out["detail"] = str(state["detail"])[:200]
    return out


def public(row: Dict[str, Any], now: Optional[datetime.datetime] = None) -> Dict[str, Any]:
    """A row without its private read, reader state or claimed payload; a watch row gains ``watch_status``. A row
    already made public keeps the one computed from the parts it no longer carries."""
    out = {key: value for key, value in row.items() if key not in ("watch", "watch_state", "watch_status")}
    if isinstance(out.get("occurrence"), dict) and "watch" in out["occurrence"]:
        out["occurrence"] = {key: value for key, value in out["occurrence"].items() if key != "watch"}
    if is_watch(row):
        kept = None if row.keys() & {"watch", "watch_state"} else row.get("watch_status")
        out["watch_status"] = kept or status(row, now)
    return out


def unread_since_boot(record: Dict[str, Any]) -> None:
    """A display copy in the reader's process (HTTP) owes an answer from an earlier boot; workers cannot know it."""
    if is_watch(record) and not _fresh(record, _stored(record)):
        restricted(record)


# --- the reader duty (off the loop; the table's own lock only) ---------------------------------------------

def suspended(row: Any) -> bool:
    """Its work's project was deleted (``schedule_occurrence._refused``): not read until an edit lifts that hold."""
    hold = row.get("hold") if isinstance(row, dict) else None
    return isinstance(hold, dict) and hold.get("lifecycle") == "tombstoned"


def _readable(row: Any) -> bool:
    private = row.get("watch") if is_watch(row) and isinstance(row.get("watch"), dict) else {}
    return bool(private and isinstance(private.get("binding"), dict) and private["binding"]
                and isinstance(private.get("arguments"), dict) and row.get("enabled", True)
                and not row.get("delete_requested_at") and not row.get("completed_at") and not exhausted(row)
                and not row.get("followup_hold") and not row.get("followup_wait") and not suspended(row))


def _fresh(row: Dict[str, Any], state: Dict[str, Any]) -> bool:
    """Whether the row's last read is of it as it stands (source, revision), made by this process."""
    return (state.get("source") == source_revision(row) and _current_revision(row, state)
            and state["checked"].get("boot") == _BOOT)


def _current_revision(row: Dict[str, Any], state: Dict[str, Any]) -> bool:
    checked = state.get("checked") if isinstance(state.get("checked"), dict) else {}
    return checked.get("revision") == revision(row)


def pause_generation_changed(row, generation, *, current_only=True) -> bool:
    """An origin Pause needs no table write. Even a stale read's generation matters to the missed-window clock."""
    state = _stored(row)
    return (generation is not None and is_watch(row) and isinstance(checked := state.get("checked"), dict)
            and checked.get("pause_generation") != generation and (not current_only or _current_revision(row, state)))


def _check_timing(row: Dict[str, Any], now: datetime.datetime) -> tuple[datetime.datetime, bool]:
    """Next check and freshness; a new, edited, paused or restarted watch is due for a new read now."""
    state = _stored(row)
    fresh = _fresh(row, state)
    at = _instant(state.get("next_check_at")) if fresh else None
    return at or now, fresh


def _check_times(data: Dict[str, Any], now: datetime.datetime, defer: Dict[str, float],
                 owed: Optional[Dict[str, Optional[tuple]]] = None) -> List[tuple]:
    """Return (due time, id) for ordering. Only the start of a reader pass records when a read was first owed; an
    edit or a hold restarts that clock at the first pass back, not at the last sighting of the hold."""
    out = []
    for row in data.get("tasks") or []:
        if _readable(row):
            at, fresh = _check_timing(row, now)
            rid, epoch = str(row.get("id") or ""), at.timestamp()
            if owed is not None and epoch <= now.timestamp():
                mark = revision(row)
                kept = owed.get(rid, (mark, epoch))  # a hold (None) or another revision: owed only from this pass
                owed[rid] = kept if kept and kept[0] == mark else (mark, now.timestamp())
                epoch = max(epoch, owed[rid][1]) if fresh else owed[rid][1]
            out.append((max(epoch, defer.get(rid, 0.0)), rid))
    for rid in set(owed or ()) - {rid for _, rid in out}:
        owed.pop(rid, None)
    return out


def note(root: Any, data: Dict[str, Any], identity: Any, now: datetime.datetime) -> None:
    """The admission pass's view of the table, as the reader's wake (``schedule_time.note_pass``)."""
    wake = min((at for at, _ in _check_times(data, now, _DEFER.get(str(root), {}))), default=None)
    with _LOOK_LOCK:
        _LOOK[str(root)] = {"identity": identity, "due_at": wake}


def _settle(key: str, seen: Optional[Dict[str, Any]], identity: Any, wake: Optional[float]) -> None:
    """The reader's own view after its pass, stamped with the table it was computed from. A view the admission
    pass noted meanwhile is never overwritten by it: the earlier wake of the two stands and the next pass opens
    the table, so a watch set or edited while a read was blocked is still looked at."""
    with _LOOK_LOCK:
        noted = _LOOK.get(key)
        if noted is not None and noted is not seen:
            wake = min((at for at in (wake, noted["due_at"]) if at is not None), default=None)
            identity = object()  # equal to no table
        _LOOK[key] = {"identity": identity, "due_at": wake}


def reads_due(root: Any, now: float) -> bool:
    """O(1) and no IO, for the tick: whether a watch's check is due in the table the last admission pass saw. Every
    table write and a process's start wake that pass, whose ``note`` sets this; with no watch rows it never is."""
    look = _LOOK.get(str(root))
    return look is not None and look["due_at"] is not None and now >= look["due_at"]


def _blocked(root: Any, stop) -> bool:
    """Stop, Panic or the owner's Restart under way in this process: asked from memory before every read."""
    from ouroboros.consciousness import panic_blocks_wake
    from ouroboros.delegate_recovery import owner_restart_in_progress

    return bool(stop()) or panic_blocks_wake(root) or owner_restart_in_progress(root)


def _episode(data: Dict[str, Any]) -> str:
    """The table's Restart episode: a read begun in one is folded in no other."""
    marker = data.get("followup_restart")
    return str(marker.get("control_id") or "") if isinstance(marker, dict) else str(marker or "")


def _read(key: str, root: Any, row: Dict[str, Any], allowed) -> tuple:
    """``(answer, error)`` of one bound read, waited for at most ``_READ_SEC``. It runs on a thread of its own, which
    keeps the row's slot until ``read_watch`` returns; once the wait is over ``still_allowed`` says no and whatever
    it still brings is dropped, so a hung read holds neither the other rows nor their notices back."""
    rid, late, out = str(row.get("id") or ""), threading.Event(), {}
    binding, arguments = copy.deepcopy(row["watch"]["binding"]), copy.deepcopy(row["watch"]["arguments"])
    tool = row["trigger"]["tool"]

    def work() -> None:
        try:
            from ouroboros.watch_reader import read_watch  # the bound adapter: access and binding checked again there

            out["answer"] = read_watch(root, binding, tool, arguments,  # late again: allowed() may outlast the wait
                                       still_allowed=lambda: not late.is_set() and allowed() and not late.is_set())
        except Exception as exc:  # an unavailable adapter, a refused binding or a failed read: a visible reason
            out["error"] = exc
        finally:
            with _IN_FLIGHT_LOCK:
                if (_IN_FLIGHT.get(key) or {}).get(rid) is thread:
                    del _IN_FLIGHT[key][rid]

    thread = threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True,
                              name=f"schedule-watch-read-{rid[:40]}")
    with _IN_FLIGHT_LOCK:
        _IN_FLIGHT.setdefault(key, {})[rid] = thread
    try:
        thread.start()
    except RuntimeError as exc:  # no thread to read on: an ordinary failed read
        with _IN_FLIGHT_LOCK:
            _IN_FLIGHT[key].pop(rid, None)
        return None, exc
    thread.join(_READ_SEC)
    if thread.is_alive():
        late.set()
        error = TimeoutError()
        error.code = "read_timeout"  # the reader's own code (``_REASONS``); what the read still brings is dropped
        return None, error
    return (out["answer"], None) if "answer" in out else (None, out.get("error") or RuntimeError())


def _allowed(root: Any, stop, path: Any, identity: Any, data: Dict[str, Any],
             selected: Dict[str, Any], before: str, episode: str, pause_generation: int):
    """``still_allowed`` for one read: whether the row may still be read as it was when the read began. The table
    is opened again only after a write; the origin's controls are asked under ``control_guard``, tried once and
    left before the call; Stop, Panic, Restart and the table's identity are asked again after these reads."""
    def still() -> bool:
        from supervisor.followup_policy import control_guard
        from supervisor.queue_schedules import automatic_acquisitions, load_schedule_store
        from supervisor.schedule_time import table_identity

        try:
            if _blocked(root, stop):
                return False
            seen = table_identity(path)
            current, row = data, selected
            if seen != identity:
                current = load_schedule_store(root)
                row = _rows(current).get(str(selected.get("id") or ""))
            if not _same_read(current, row, before, episode):
                return False
            with automatic_acquisitions(), control_guard(root, row):  # contention says no, as any unknown does
                if _available_generation(root, current, row) != pause_generation:
                    return False
            return not _blocked(root, stop) and table_identity(path) == seen
        except Exception:  # a check that cannot answer never lets the call go out
            return False

    return still


def _available_generation(root: Any, data: Dict[str, Any], row: Dict[str, Any], reading=None) -> Optional[int]:
    """The origin's observed Pause generation, or None while the controls deny a read."""
    from supervisor.followup_policy import policy_view
    from supervisor.queue_schedules import own_time_waits

    view = policy_view(root, data, row)
    if view.get("hold") or view["wait"] or view.get("busy") or own_time_waits(row, root, reading):
        return None
    return view.get("pause_generation", 0)


def _rows(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """A table's rows by ID, indexed once per table read; for duplicate IDs the first row wins."""
    return {str(row.get("id") or ""): row for row in reversed(data.get("tasks") or []) if isinstance(row, dict)}


def _same_read(data: Dict[str, Any], row: Optional[Dict[str, Any]], before: str, episode: str) -> bool:
    """The read still has a live row with the same definition and Restart episode."""
    return row is not None and revision(row) == before and _episode(data) == episode and _readable(row)


def read_pass(root: Any, stop=lambda: False) -> None:
    """Read due watches, the longest owed first and at most ``READS_PER_PASS``; each read starts from the table as
    it stands, its call goes out only while that row may still be read, and its answer is folded only into the
    unchanged row. The table is opened again only after a write changed it."""
    from ouroboros.delegate_recovery import pending_owner_restart
    from ouroboros.store import acquisition_budget
    from supervisor.followup_policy import control_guard
    from supervisor.queue_schedules import (_SCHEDULE_LOCK_TIMEOUT_SEC, ScheduleStoreUnreadable, _scheduled_tasks_path,
                                            _write_scheduled_tasks, automatic_acquisitions, load_schedule_store,
                                            schedule_table_transaction)
    from supervisor.schedule_time import table_identity

    path, now, key = _scheduled_tasks_path(root), _now(), str(root)
    look, defer, owed = _LOOK.get(key), _DEFER.setdefault(key, {}), _OWED.setdefault(key, {})
    identity = table_identity(path)
    if look is not None and look["identity"] == identity and (look["due_at"] is None or now.timestamp() < look["due_at"]):
        return  # nothing due in the table this process last decided on: it is not even opened
    try:
        data = load_schedule_store(root)
    except ScheduleStoreUnreadable:
        return
    rows = _rows(data)
    for rid in set(defer) - set(rows):
        defer.pop(rid, None)
    cutoff = now.timestamp()
    due = sorted((at, rid) for at, rid in _check_times(data, now, defer, owed) if at <= cutoff)
    # Stop, Panic or a Restart not yet through (one look a pass); a finished one's episode in the table holds nothing
    held = bool(due) and (_blocked(root, stop) or bool(pending_owner_restart(root)))
    reads, reading = 0, {}
    for _, rid in [] if held else due:
        if reads >= READS_PER_PASS:
            break
        if _blocked(root, stop):
            held = True
            break
        try:  # each read decides on the row as it stands now; a write after this stat only makes the view older
            if (seen := table_identity(path)) != identity:
                identity, data = seen, load_schedule_store(root)
                rows, reading = _rows(data), {}
        except ScheduleStoreUnreadable:
            break
        row, at = rows.get(rid), _now()
        if row is None or not _readable(row) or _check_timing(row, at)[0] > at:
            continue
        with _IN_FLIGHT_LOCK:  # a read that outlived its wait and is still under way
            busy = rid in (_IN_FLIGHT.get(key) or {})
        if busy or (generation := _available_generation(root, data, row, reading)) is None:
            if not busy:
                owed[rid] = None  # held, not late: a window passing under a hold is no missed check
            defer[rid] = at.timestamp() + _HELD  # looked at again behind the rows due after it, never twice at once
            continue
        before, episode, reads = revision(row), _episode(data), reads + 1
        unchanged = owed[rid][0] == before and not pause_generation_changed(row, generation, current_only=False)
        owed_since = datetime.datetime.fromtimestamp(owed[rid][1], _UTC) if unchanged else at
        answer, error = _read(key, root, row, _allowed(root, stop, path, identity, data, row, before, episode, generation))
        reading = {}  # the mind's own time is looked at anew once a read took its time
        if getattr(error, "code", "") == "read_cancelled":  # held back before its call went out: a stale attempt
            defer[rid] = _now().timestamp() + _HELD
            continue
        notice, settled = None, None
        try:
            with schedule_table_transaction(root, timeout_sec=_SCHEDULE_LOCK_TIMEOUT_SEC):
                current = load_schedule_store(root)
                current_rows = _rows(current)
                record = current_rows.get(rid)
                if _same_read(current, record, before, episode) and not _blocked(root, stop):
                    with automatic_acquisitions(), control_guard(root, record):
                        # A Stop or Pause of the origin's running work writes no table row: ask again, without waiting.
                        with acquisition_budget(0):
                            available = _available_generation(root, current, record, reading)
                        if available != generation:  # dropped unfolded, and no miss of the reader's; a held row waits
                            owed[rid], settled = None, False if available is None else None
                        elif not _blocked(root, stop):
                            when = _now()
                            fold, value = (observe, answer) if error is None else (fail, error)
                            notice = fold(record, value, when, owed_since=owed_since, pause_generation=generation)
                            _write_scheduled_tasks(current, root)
                            settled = _check_timing(record, when)[0] > when  # older answers leave the recheck owed
                identity, data = table_identity(path), current  # this lock's view, our own write included
                rows = current_rows
        except Exception:
            log.warning("watch %s: its answer was not recorded; it is read again later", rid, exc_info=True)
            defer[rid] = _now().timestamp() + _HELD
            continue
        if settled:
            defer.pop(rid, None)
            owed.pop(rid, None)
        elif settled is False:
            defer[rid] = _now().timestamp() + _HELD  # the fresh answer is asked for in a minute, not on every tick
        if notice:
            deliver(root, notice)  # at once: a later read that hangs holds back nothing already owed
    wake = min((at for at, _ in _check_times(data, _now(), defer)), default=None)
    if held:  # a held pass looks again in a minute, not on every tick, and its hold is no missed check
        owed.update(dict.fromkeys(rid for _, rid in due))
        wake = wake and max(wake, _now().timestamp() + _HELD)
    _settle(key, look, identity, wake)


def run_duty(stop_event: Any, latch: Any) -> None:
    """The ``schedule-watch`` host duty (``server_maintenance.HOST_DUTIES``): one reader pass, latch released."""
    from ouroboros import server_maintenance as sm
    from supervisor import queue

    try:
        read_pass(queue.DRIVE_ROOT, lambda: sm._stop_requested(stop_event))
        sm._step_recovered("schedule_watch")
    except Exception:
        sm._step_failed("schedule_watch")
    finally:
        latch.release()


ACCESS_TEMPLATE = "Ouroboros lost the access it needs to check \"{label}\"."
OUTAGE_TEMPLATE = "Ouroboros could not check \"{label}\" when it came due."
REBIND_TEMPLATE = "Ouroboros can no longer use the saved read for \"{label}\"."


def deliver(root: Any, notice: Dict[str, Any]) -> None:
    """Send a System row in Main, marked on the schedule before send and never retried."""
    from ouroboros.host_notice import phrase
    from supervisor.message_bus import send_with_budget
    from supervisor.schedule_notes import owner_chat_id

    details = "\n".join(f"{name}: {notice[key]}" for name, key in (
        ("Schedule", "schedule_id"), ("Reason", "reason"), ("Due", "due_at"), ("Until", "not_after")) if notice.get(key))
    template, step = {"access_lost": (ACCESS_TEMPLATE, "restore_access"), "rebind": (REBIND_TEMPLATE, "rebind_watch"),
                      "outage": (OUTAGE_TEMPLATE, "retry_self")}[notice["kind"]]
    text, said = phrase(f"schedule_watch_{notice['kind']}", template, step=step, details=details, label=notice["label"])
    try:
        send_with_budget(owner_chat_id(root), text, role="system", system_type="schedule_watch_notice",
                         require_write=True, ensure_record_boundary=True, progress_meta=said)
    except Exception:
        log.warning("watch %s: its notice was not confirmed; not retried", notice["schedule_id"], exc_info=True)
