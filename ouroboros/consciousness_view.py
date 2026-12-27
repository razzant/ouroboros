"""Read-only consciousness facts from places, current roots, durable results and the ledger's period view."""

from collections import Counter
import contextlib
from datetime import datetime, timezone
import json
import logging
import pathlib
import time
from typing import Any
from zoneinfo import ZoneInfo

from ouroboros.consciousness_hold import held_sentence
from ouroboros.deadline_utils import parse_deadline_ts, utc_offset_text
from ouroboros.host_notice import phrase
from ouroboros.settings_setup_contract import month_ends, monthly_budget
from ouroboros.usage_origin import cause_label
from ouroboros.text_sentences import first_sentence

log = logging.getLogger(__name__)
RECENT_WAKE_LIMIT = 50
_DISPLAY_ZONE = None  # the server's local zone; the browser fixture generator pins one


@contextlib.contextmanager
def _reading(store_name: str):
    """Name the store of a ``StoreBusy`` leaving this read on the same exception, so its
    reason, cause and rollback facts travel unchanged; an inner read's name stands.
    Helpers both stores share raise identical messages, so only the reader knows the store."""
    from ouroboros.store import StoreBusy

    try:
        yield
    except StoreBusy as exc:
        exc.store_name = getattr(exc, "store_name", "") or store_name
        raise


def _zone_suffix(moment: datetime) -> str:
    """`` (UTC+03:00)``: the zone the instant is printed in; the offset belongs to that moment
    (a DST switch or a half-hour zone moves it), so it is read once, at the event."""
    return f" ({utc_offset_text(moment)})"


def _clock_of(iso_value: Any) -> str:
    """Server-local clock, with a short date unless today, and the zone it is printed in
    (``?`` when absent): a reader in another zone must not read it as their own."""
    parsed = parse_deadline_ts(str(iso_value or ""))
    if parsed is None:
        return "?"
    return clock_at(parsed.timestamp())


def clock_at(epoch: float) -> str:
    """``_clock_of`` for an epoch instant."""
    at = datetime.fromtimestamp(float(epoch), timezone.utc).astimezone(_DISPLAY_ZONE)
    today = datetime.fromtimestamp(time.time()).astimezone(_DISPLAY_ZONE).date()
    date = f"{at:%b} {at.day} " if at.date() != today else ""
    return date + at.strftime("%H:%M") + _zone_suffix(at)


def describe_consciousness_state(snapshot: dict, requested_enabled: bool | None, *, supervisor_failed: bool = False) -> dict:
    """Project the alarm clock's snapshot into one honest status + detail line
    for the client headline (unknown stored control does not say Off by itself — #1307).
    The appointment is the scheduled time; the next attempt is where skips and refusals moved it.
    Without a clock the server says why (``supervisor_failed``): a supervisor that failed to start
    cannot wake it until a restart; otherwise Ouroboros is still starting (or waits for a provider)."""
    saved_on_only = requested_enabled is True and (not snapshot or snapshot.get("enabled") is False)
    outcome = str(snapshot.get("last_wake_outcome") or "")
    note = ""  # what follows from the state, said beneath it (``detail_note``); only a held own wake has one
    detail_copy = {}
    wake_at = snapshot.get("next_wake_at")
    deadline = parse_deadline_ts(str(wake_at or ""))
    due = deadline is not None and deadline.timestamp() <= time.time()
    when = "due since" if due else "at"
    clock = _clock_of(wake_at)
    wake = snapshot.get("live_wake_task_id")
    if requested_enabled is not False and snapshot.get("stop_held_here"):
        detail = STOPPED_HERE if requested_enabled is True else STOPPED_HERE_UNKNOWN
        requested_enabled = False
        status = "disabled"
    elif requested_enabled is None:
        status, detail = "unknown", "The stored consciousness control is unknown: runtime state is unavailable or recovering."
    elif not requested_enabled:  # the places it already read (a Paused one does not hear either); unread, as Stop says
        heard = heard_sentence(snapshot.get("places_brief"))
        status, detail = "disabled", (f"Panic turned it off. {heard}" if snapshot.get("stop_source") == "panic" else heard)
    elif saved_on_only:
        status, detail = ("stopped", NOT_STARTED) if supervisor_failed else ("starting", STARTING)
    elif wake and snapshot.get("live_wake_held"):
        status, (detail, note) = "wake_paused", held_sentence(snapshot.get("live_wake_hold"))
    elif wake:
        status = "thinking"
        detail, detail_copy = phrase(status, "Wake-up {task} is running.", task=wake)
    elif outcome in {"skipped:owner_chat_unknown", "skipped:allowance_unknown", "failed"}:
        # An unread owner slot is unknown, never empty: a known empty slot wakes in Main.
        status = "wake_failed" if outcome == "failed" else outcome.removeprefix("skipped:")
        reason = snapshot.get("last_error")
        fallback = "runner error" if status == "wake_failed" else "unknown error"
        slot = "{reason}" if reason else fallback  # a reader's error is a value, never translation input
        template = {
            "owner_chat_unknown": f"The owner chat could not be read ({slot}); retry {when} {{time}}.",
            "allowance_unknown": f"The usage ledger could not be read ({slot}); retry {when} {{time}}.",
            "wake_failed": f"The last wake-up failed ({slot}); next attempt {when} {{time}}, backing off.",
        }[status]
        detail, detail_copy = phrase(status, template, time=clock, **({"reason": reason} if reason else {}))
    elif outcome == "skipped:allowance_exhausted":
        spent, daily = snapshot.get("spent_24h_usd"), snapshot.get("daily_usd")
        status = "allowance_exhausted"
        at_least = "at least " if int(snapshot.get("unknown_unmetered") or 0) > 0 else ""
        degraded = "; ledger integrity degraded" if snapshot.get("integrity_degraded") else ""
        # A later window read that failed leaves the amount unknown now, never $0; the skip stays what happened.
        known = type(spent) in (int, float)
        counted = (f"({at_least}{{spent}} of {{daily}} in the last 24 h{degraded})" if known
                   else "at its last check; what it spent in the last 24 h is unknown now")
        detail, detail_copy = phrase(status, f"Daily allowance spent {counted}; next check {when} {{time}}.", time=clock, **(
            {"spent": f"${float(spent):.2f}", "daily": f"${float(daily or 0):.2f}"} if known else {}))
    elif outcome == "rejected:budget_exhausted" and (rests := monthly_budget()):  # only a paid model is refused this way
        turn = datetime.fromtimestamp(month_ends(), ZoneInfo(rests.zone))  # another limit is looked at at once (``_due_at``)
        status = "month_exhausted"
        detail, detail_copy = phrase(status, "Rests with the month, until {day}.", day=f"{turn:%B} {turn.day}")
    elif outcome.startswith("rejected:"):
        status = "wake_rejected"
        detail, detail_copy = phrase(status, f"The last wake-up was refused ({{reason}}); next attempt {when} {{time}}.",
                                     reason=outcome.split(":", 1)[1], time=clock)
    elif outcome in {"paused", "pausing"}:
        status = "wake_paused"
        detail, detail_copy = phrase(status, f"The last wake-up returned while {outcome}; its task card shows the current "
                                     f"state. Next wake check {when} {{time}}.", time=clock)
    elif outcome == "unknown":
        status = "wake_outcome_unknown"
        detail, detail_copy = phrase(status, f"The last wake-up's outcome is unconfirmed; next check {when} {{time}}.", time=clock)
    elif outcome == "stopped:budget":
        spent_now = snapshot.get("allowance_status") == "exhausted"
        status = "allowance_exhausted" if spent_now else "due" if due else "sleeping"
        limit, then = "its" if spent_now else "a", "due" if status == "due" else "next check"
        detail, detail_copy = phrase(status, f"Last wake-up stopped at {limit} spending limit; {then} {when} {{time}}.", time=clock)
    elif due and snapshot.get("appointment_at"):
        status = "due"
        detail, detail_copy = phrase(status, "Due since {time}; the wake-up has not started yet.", time=_clock_of(snapshot["appointment_at"]))
    elif due:  # only the scheduled time says since when; a legacy state's retry time cannot
        status, detail = "due", "Due; the wake-up has not started yet."
    else:
        status = "sleeping"
        detail, detail_copy = phrase(status, "Sleeping until {time}.", time=clock)
    unconfirmed_on = saved_on_only and requested_enabled is True
    effective = None if unconfirmed_on else requested_enabled
    drop = ("detail_note", "detail_notice") if effective is True else ("detail_note", "detail_notice", "panic_choice_available")
    return {**{key: value for key, value in snapshot.items() if key not in drop},
            "enabled": effective, "status": status, "detail": detail, **({"detail_note": note} if note else {}),
            **({"detail_notice": detail_copy["notice"]} if detail_copy else {}),
            **({"saved_enabled": True} if unconfirmed_on else {}),
            "position": SAVED_ON if unconfirmed_on else position_words(effective, snapshot.get("places_brief")),
            "position_short": SAVED_ON if unconfirmed_on else position_words(effective, snapshot.get("places_brief"), short=True),
            "gloss": SWITCH_GLOSS}


# ---- The switch's words (owner 15.11, decision 5A; SPEC §2.14). One switch, named Consciousness and glossed as what
# Ouroboros does on its own, its two positions named by what they mean. This is their one home: the app shows them from
# the server's answers (/api/consciousness, /api/state, /api/places, the setup bootstrap), and the /bg replies (every
# surface, headless included) and the mind's own fact are written here. Before a turn the product names what changes
# from this install's facts; a place says on its human's screens why it is quiet, never inside the place.
SWITCH_GLOSS = "When Ouroboros acts"
POSITION_WORDS = {False: "Only when you write to it", True: "Also on its own and in places"}
# The owner's names of the stored levels (21.10); web/modules/consciousness_autonomy.js holds the same, a test keeps them equal.
LEVEL_NAMES = {"observe": "Advises", "act": "Acts", "full": "Changes itself"}
PEOPLE_DAYS = 7  # "how many people wrote there lately": the week before the turn
_NAMED = 3  # places named before «and N more»; the dialog's details list every one


ON_WITHOUT_PLACES = "Also on its own"  # an install with no place says nothing of places (SPEC §2.17)
# Off, while a linked Ouroboros of my human's may start work here: whole on the Dashboard, short in a one-line row.
# Off still lets its requests for work start; its other words wake nothing while Off, so its place is heard like any
# other.
LINKED_OFF_WORDS = ("Only when you write to it or your Ouroboroses ask for work", "Only when asked")
UNKNOWN_OFF_WORDS = "Background wakes are off"
UNKNOWN_ASSIGNMENTS = "Whether your Ouroboroses can start work here could not be read."
LINKED_OFF_LINE = "Requests from your Ouroboroses still start work."  # its full line where Off is explained
# Fixed host lines a native surface can translate by exact text. Composed details and Panic prose relay verbatim.
STOPPED_HERE = "Stopped in this process; the saved switch still says on."
STOPPED_HERE_UNKNOWN = "Stopped in this process; the saved switch could not be confirmed."
NOT_STARTED = "Cannot wake: Ouroboros did not finish starting. Restart Ouroboros."
STARTING = "Waits for Ouroboros to finish starting."
SAVED_ON = "Saved switch: On"
NOTHING_WAKES = "Nothing wakes it between your messages."
PLACES_UNREAD = f"{UNKNOWN_ASSIGNMENTS} Its places are heard, not answered."
FIXED_DETAILS = frozenset({STOPPED_HERE, STOPPED_HERE_UNKNOWN, NOT_STARTED, STARTING, NOTHING_WAKES, PLACES_UNREAD,
                           UNKNOWN_ASSIGNMENTS, LINKED_OFF_LINE})


def letters_start_work(places) -> bool | None:
    """A place view of a linked Ouroboros whose letters start work here now, as the state snapshot stamps it on
    ``places_brief`` (``place_projection.starts_work_here``)."""
    from ouroboros.place_projection import any_assignment_permission

    if not isinstance(places, list):
        return None
    return any_assignment_permission(place.get("letters_start_work") for place in places
                                     if isinstance(place, dict) and (place.get("connector") == "ouroboros"
                                                                    or "letters_start_work" in place))


def position_words(enabled: Any, places=None, *, short: bool = False) -> str:
    """The switch's position by meaning; ``""`` while the stored control is unknown (never Off). ``places`` is the
    install's place read (``None``: not read): on, an install that holds no place at all is not told of places; off,
    one whose linked Ouroboros may start work here names it (``short``: the one-line row's words)."""
    if not isinstance(enabled, bool):
        return ""
    if not enabled:
        letters = letters_start_work(places)
        if letters is True:
            return LINKED_OFF_WORDS[1 if short else 0]
        if letters is None:
            return UNKNOWN_OFF_WORDS
    return ON_WITHOUT_PLACES if enabled and isinstance(places, list) and not places else POSITION_WORDS[enabled]


def _count(n: int, one: str, many: str = "") -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _same(a: str, b: str) -> bool:
    return "".join(str(a).lower().split()) == "".join(str(b).lower().split())


def _place_fact(place, circle: str = "") -> dict:
    """``{place_id, label, state}`` of a stored place or of a view row, its label as the Circles row names it (display
    only): said once, without the service it is on and without its circle's name when more is left («Telegram · Lab chat ·
    Research» in the circle Research reads «Lab chat»; «Slack» stays)."""
    from ouroboros.place_projection import said_once

    get = place.get if isinstance(place, dict) else lambda key, default="": getattr(place, key, default)
    provider = str(get("provider", "") or "")
    parts = said_once(str(get("label", "") or provider)).split(" · ")
    if len(parts) > 1 and provider and _same(parts[0], provider):
        parts = parts[1:]
    if len(parts) > 1 and circle and _same(parts[-1], circle):
        parts = parts[:-1]
    return {"place_id": str(get("place_id", "") or ""), "state": str(get("state", "") or ""), "label": " · ".join(parts)}


def _ranked(places, people=None, circles=None) -> list[dict]:
    """Places with the people who wrote there lately (``recent_people``), the busiest first, then by name; ``circles``
    maps a place id to its circle's name."""
    counts, circles = (people or {}).get("by_place") or {}, circles or {}
    capped = set((people or {}).get("capped_places") or ())
    facts = [_place_fact(place, circles.get(_place_fact(place)["place_id"], "")) for place in places or ()]
    facts = [{**fact, "people": counts.get(fact["place_id"]), **({"people_capped": True} if fact["place_id"] in capped else {})}
             for fact in facts]
    return sorted(facts, key=lambda fact: (-(fact["people"] or 0), fact["label"].lower()))


SWITCH_PREVIEW_COPY = {
    "off": "Ouroboros will act only when you write to it.",
    "off_linked": "Ouroboros will act only when you write to it or your Ouroboroses ask for work.",
    "off_unknown_assignments": "Background wakes will stop. " + UNKNOWN_ASSIGNMENTS,
    "off_unknown_places": "Its places will be heard, not answered; which ones could not be read.",
    "off_places": "{n} places will be heard, not answered: {names}.",
    "keep": "Your chats, your tasks and the schedules you asked for keep working.",
    "zero": "Ouroboros will also act on its own, but its allowance is $0.00: it cannot wake until you raise it in Costs.",
    "on": "Ouroboros will also wake between your messages.",
    "advises": "Advises: in {n} places it reads and thinks; what it would say waits for you.",
    "answer": "It may answer in {n} places: {names}.",
    "silent": "In {n} Silent places it only reads.",
    "on_unknown_places": "Where it may answer could not be read.",
    "unread": ("What arrived while it was off waits; at its first wake it sees what is unread there and decides what "
               "to read and answer."),
    "names_join": "{prior} and {last}",
    "names_more": "{names} and {n} more",
    "people": "{n} people wrote there in the last {days} days.",
    "people_capped": "At least {n} people wrote there in the last {days} days.",
    "stop_waiting": "Its waiting wake-up is asked to stop now.",
    "stop_running": "The wake running now is asked to stop now.",
    "stop_waiting_tasks": "Its waiting wake-up and its {n} own tasks are asked to stop now.",
    "stop_running_tasks": "The wake running now and its {n} own tasks are asked to stop now.",
    "stop_tasks": "Its {n} own tasks are asked to stop now.",
}
# English needs one extra form per counted sentence; the translation memory owns the locale's plural rules.
_SWITCH_PREVIEW_SINGULAR = {
    "off_places": "{n} place will be heard, not answered: {names}.",
    "advises": "Advises: in {n} place it reads and thinks; what it would say waits for you.",
    "answer": "It may answer in {n} place: {names}.",
    "silent": "In {n} Silent place it only reads.",
    "people": "{n} person wrote there in the last {days} days.",
    "people_capped": "At least {n} person wrote there in the last {days} days.",
    "stop_waiting_tasks": "Its waiting wake-up and its {n} own task are asked to stop now.",
    "stop_running_tasks": "The wake running now and its {n} own task are asked to stop now.",
    "stop_tasks": "Its {n} own task is asked to stop now.",
}


def _switch_template(key: str, n) -> str:
    default = SWITCH_PREVIEW_COPY[key]
    return _SWITCH_PREVIEW_SINGULAR.get(key, default) if n == 1 else default


def _english_switch_word(key: str, **params) -> str:
    return _switch_template(key, params.get("n")).format(**params)


def _localized_switch_word(drive_root):
    from ouroboros import i18n_memory as memory

    tag = memory.current_language()

    def word(key: str, **params) -> str:
        # The translation memory sees only the registered key and fixed template; names are substitutions.
        line = memory.fmt(f"code:consciousness.preview.{key}", params, tag,
                          _switch_template(key, params.get("n")), drive_root=drive_root)
        return line if line.strip() else _english_switch_word(key, **params)

    return word


def _named(facts: list[dict], word=_english_switch_word) -> str:
    """Names are opaque substitutions, never translation keys."""
    labels = [fact["label"] or fact["place_id"] for fact in facts[:_NAMED]]
    if len(facts) > _NAMED:
        return word("names_more", names=", ".join(labels), n=len(facts) - _NAMED)
    return labels[0] if len(labels) == 1 else word("names_join", prior=", ".join(labels[:-1]), last=labels[-1])


def _people_line(people, word=_english_switch_word) -> str:
    """Distinct writers in the last week; omit unread or zero, name a capped result as a lower bound."""
    total = int((people or {}).get("total") or 0)
    if not total:
        return ""
    return word("people_capped" if people.get("capped") else "people", n=total, days=PEOPLE_DAYS)


def heard_sentence(places) -> str:
    """What Off leaves in the places, said beside the position: ``places`` is one read of the place store (stored places
    or view rows), ``None`` when it could not be read. A Paused place does not hear either, so it is not counted."""
    if places is None:
        return PLACES_UNREAD
    hearing = [fact for fact in map(_place_fact, places) if fact["state"] != "paused"]
    said = f"{_count(len(hearing), 'place')} {'is' if len(hearing) == 1 else 'are'} heard, not answered." if hearing else ""
    letters = letters_start_work(places)
    if letters is True:
        return f"{LINKED_OFF_LINE} {said}".strip()
    if letters is None:
        return f"{UNKNOWN_ASSIGNMENTS} {said}".strip()
    return said or NOTHING_WAKES


def _running_line(running, word=_english_switch_word) -> str:
    """Off asks to stop both running/held wakes and own tasks, without promising an instant end or saved result."""
    wake = bool((running or {}).get("live_wake_task_id"))
    tasks = int((running or {}).get("tasks_running") or 0)
    if wake:
        key = "stop_waiting" if running.get("live_wake_held") else "stop_running"
        return word(f"{key}_tasks", n=tasks) if tasks else word(key)
    return word("stop_tasks", n=tasks) if tasks else ""


def switch_preview(to: str, places, *, people=None, circles=None, autonomy: str = "", daily_usd=None,
                   running=None, letters: bool | None = False, after_panic: dict | None = None,
                   word=_english_switch_word) -> dict:
    """What turning the switch ``to`` ("on" | "off") changes, said before it happens, from this install's facts:
    ``places`` (stored places or view rows; ``None`` unread), ``people`` (``recent_people``; ``None`` unread),
    ``circles`` (place id → its circle's name), ``autonomy`` and ``daily_usd`` (turning on), ``running`` (turning off:
    the state line's live wake and own tasks). ``{"to", "lines", "places"}``: one sentence a line and every place the
    turn concerns with its people, for the dialog's details (``None`` when the places could not be read: the app still
    asks, with these lines). ``letters``: a linked Ouroboros's letters start work here, Off or not. ``after_panic``
    (turning on; ``supervisor.panic_choice.preview_start``): Panic's or an unknown stop, or Panic-stopped work my
    human's desktop confirmation may hand over. The answer then says what the turn means for that work, and carries
    ``after_panic``.
    A fact absent says nothing. ``word`` renders ordinary sentences only; the Panic lines remain as written."""
    if to == "off":
        hearing = None if places is None else _ranked([p for p in places if _place_fact(p)["state"] != "paused"],
                                                      people, circles)
        lines = [word("off_linked" if letters is True else "off_unknown_assignments" if letters is None else "off")]
        if hearing is None:
            lines.append(word("off_unknown_places"))
        elif hearing:
            lines += [word("off_places", n=len(hearing), names=_named(hearing, word)), _people_line(people, word)]
        lines += [_running_line(running, word), word("keep")]
        return {"to": "off", "lines": [line for line in lines if line], "places": hearing}
    if after_panic and after_panic.get("why") == "held":
        return {"to": "on", "lines": after_panic_lines(after_panic), "places": [],
                "after_panic": {"why": "held", "choice": bool(after_panic.get("choice")),
                                "held": after_panic.get("held"), "basis": str(after_panic.get("basis") or "")}}
    facts = _ranked(places or (), people, circles)
    active = [fact for fact in facts if fact["state"] == "active"]
    silent = [fact for fact in facts if fact["state"] == "silent"]
    if daily_usd == 0:
        lines = [word("zero")]
    else:
        lines = [word("on")]
        if active and autonomy == "observe":
            lines.append(word("advises", n=len(active)))
        elif active:
            lines.append(word("answer", n=len(active), names=_named(active, word)))
    if silent and daily_usd != 0:
        lines.append(word("silent", n=len(silent)))
    if places is None:
        lines.append(word("on_unknown_places"))
    if active or silent:
        lines.append(word("unread"))
    preview = {"to": "on", "lines": lines, "places": None if places is None else active + silent}
    if after_panic:
        lines += after_panic_lines(after_panic)
        preview["after_panic"] = {"why": str(after_panic["why"]), "choice": bool(after_panic.get("choice")),
                                  "held": after_panic.get("held"), "basis": str(after_panic.get("basis") or "")}
    return preview


def after_panic_lines(shown: dict) -> list:
    """What a Turn on after Panic means, one sentence a line, from ``preview_start``'s facts: true of the desktop
    confirmation and of a plain Start elsewhere (which hands over no choice; the app's switch says so)."""
    why, held = shown.get("why"), shown.get("held")
    lines = ["Consciousness is already on; tasks stopped by Panic still wait for your decision in this run."
             if why == "held" else "Panic turned consciousness off." if why == "panic" else
             "How consciousness was stopped could not be read."]
    if held is None and why == "panic":
        lines.append("Nothing starts right now: whether Panic stopped any task could not be read, so this turn hands "
                     "over no choice to resume tasks.")
    elif held and shown.get("choice"):
        lines += [f"Nothing starts right now: {_count(held, 'task')} stopped by Panic "
                  f"{'stays' if held == 1 else 'stay'} stopped at this press.",
                  "Confirmed in the desktop app, Ouroboros may on its later wakes decide "
                  f"{'whether to resume it' if held == 1 else 'which of them to resume'}, "
                  "even one the Panic was pressed for.",
                  "A task you stopped or paused separately stays stopped, and deadlines, money and autonomy limits "
                  "stay in force.",
                  "Turning consciousness off, or restarting Ouroboros, ends that choice."]
    elif held:
        lines.append(f"Nothing starts right now: {_count(held, 'task')} stopped by Panic "
                     f"{'stays' if held == 1 else 'stay'} stopped, and this {'action' if why == 'held' else 'turn'} "
                     f"hands over no choice to resume {'it' if held == 1 else 'them'}.")
    else:
        lines.append("Nothing starts right now, and this turn hands over no choice to resume Panic-stopped tasks.")
    return lines


def panic_start_sentence(shown: dict | None) -> str:
    """What a confirmed Start after Panic did about the work Panic stopped, after the switch's own words: "" for an
    ordinary Start or when no such work was shown."""
    held = len((shown or {}).get("holds") or ())
    if not held:
        return ""
    tasks = _count(held, "task")
    return (f" No task was started; on its wakes Ouroboros may now decide which of the {tasks} stopped by Panic to resume."
            if shown.get("choice") else f" {tasks} stopped by Panic {'stays' if held == 1 else 'stay'} stopped.")


def read_switch_preview(drive_root, to: str, running=None, *, localized: bool = False) -> dict:
    """``switch_preview`` from this install's stores (``GET /api/consciousness?switch=on|off``, read at the press): one
    place-store read with each place's circle and, turning off, the week's people of every hearing place; ``running``
    is the caller's state line. A read that fails says less, never a guess: no place list says «its places», no people
    count says nothing. Native UI can opt into the installation's translated ordinary lines."""
    from ouroboros.place_arrivals import recent_people
    from ouroboros.place_projection import letters_can_start_work
    from ouroboros.places import place_records
    from ouroboros.runtime_limits import get_consciousness_autonomy, get_consciousness_daily_usd

    try:
        # A preview only reads: it projects an unimported legacy store in memory and never materializes the import.
        records = place_records(drive_root, persist_import=False)
        places = list(records.places.values())
        circles = {p.place_id: str((records.circle_context(p.place_id) or {}).get("name") or "") for p in places}
    except Exception:
        log.warning("Places unreadable for the switch preview", exc_info=True)
        places, circles = None, {}
    people = None
    if places:
        try:
            people = recent_people(drive_root, [p.place_id for p in places if p.state != "paused"], days=PEOPLE_DAYS,
                                   services={p.place_id: p.provider for p in places})
        except Exception:
            log.warning("Recent people unreadable for the switch preview", exc_info=True)
    offer = None
    if to == "on":  # passive preview facts when a Panic or unknown stop stands; empty for an ordinary Start
        from supervisor.panic_choice import preview_start

        offer = preview_start(drive_root)
    return switch_preview(to, places, people=people, circles=circles, autonomy=get_consciousness_autonomy(),
                          daily_usd=get_consciousness_daily_usd(), running=running, after_panic=offer,
                          letters=letters_can_start_work(drive_root, records=records) if places is not None else None,
                          word=_localized_switch_word(drive_root) if localized else _english_switch_word)


def on_sentence(at: str, places, autonomy: str = "", daily_usd: Any = None, allowance: str = "") -> str:
    """The switch's first words as it turns consciousness on (every surface's /bg start): when it wakes next, then the
    sentences the app's dialog said before the turn (``switch_preview``), so Telegram and the CLI hear the same. A $0
    allowance, or one spent for the last 24 hours (``allowance``: the window's status), names no wake."""
    rest = switch_preview("on", places, autonomy=autonomy, daily_usd=daily_usd)["lines"][1:]
    if daily_usd == 0:
        head = "Consciousness on, but its allowance is $0.00: it cannot wake until you raise it in Costs."
    elif allowance == "exhausted":
        head = "Consciousness on, but its allowance for the last 24 hours is spent: it wakes once there is room in it again."
    elif allowance == "allowance_unknown":
        head = "Consciousness on, but its spending could not be read: it wakes once it can be read and there is room."
    else:
        head = f"Consciousness on: Ouroboros also acts on its own; next wake at {at}."
    return " ".join([head, *rest])


def status_reply(described: dict) -> str:
    """The /bg status reply on every surface: the switch's position (with the level while on), the host's state line
    and what follows from it."""
    level = LEVEL_NAMES.get(str(described.get("level") or "")) if described.get("enabled") else ""
    head = described.get("position") or described.get("status") or "state unknown"
    note = f" {described['detail_note']}" if described.get("detail_note") else ""
    return f"🧠 Consciousness: {head}{f' ({level})' if level else ''} — {described.get('detail', '')}{note}"


# Why a place is quiet, by its one cause, first match wins (the Panic or the switch before the place's own word, the
# allowance before the level): ``word`` for its row, ``note`` for its sheet, ``door`` where the cause is changed.
# A note promises only waking (what turning it on, or room in the allowance, brings): a Silent or Advises place still
# sends nothing then, so no note says it will answer.
QUIET = {
    "panic": ("Hears only · Panic", "Panic turned consciousness off: it only hears here, and nothing here wakes it until "
              "you turn it on.", "consciousness"),
    "off": ("Hears only · consciousness off", "Consciousness is off: it only hears here, and nothing here wakes it until "
            "you turn it on.", "consciousness"),
    "allowance": ("Waits · allowance spent", "Its allowance for the last 24 hours is spent: nothing here starts a new wake "
                  "until there is room in it again.", "costs"),
    "advises": ("Replies wait for you · Advises", "Advises: it reads and thinks here; what it would say waits for you in "
                "its conversation here.", "consciousness"),
}
# A $0 allowance has no reset to wait for: only the owner's change opens it.
ZERO_ALLOWANCE = "Its allowance is $0.00: nothing here starts a new wake until you raise it in Costs."
# A linked Ouroboros's place: the switch and the allowance decide what wakes it there on its own, never the work a
# letter of that Ouroboros assigns, which the link's own choices admit or refuse (``peer_links.effective_permissions``).
ASSIGNMENT_NOTES = {
    True: " A letter from the linked Ouroboros that assigns work is no wake: that work still starts here.",
    False: " A letter from the linked Ouroboros that assigns work is refused here."}


def place_quiet(state: str, *, switch: str, autonomy: str = "", allowance: str = "", limit_usd: Any = None,
                assignments: bool | None = None) -> dict | None:
    """``{cause, word, note, door}`` when a place that would speak is quiet for a cause beyond its own stored word, else
    ``None``. ``switch``: "on" | "off" | "panic" | "unknown" (no claim); ``allowance``: the window's status and
    ``limit_usd`` its daily limit. A Paused place says Paused and a Silent one Silent: their own words already say it.
    ``assignments`` (a linked Ouroboros's place only; ``None`` elsewhere) is whether a letter of that Ouroboros that
    assigns work starts work here now: an Off or spent-allowance note then says so apart, since neither governs it."""
    if state == "paused" or switch == "unknown":
        return None
    if switch in ("panic", "off"):
        cause = switch
    elif allowance == "exhausted":
        cause = "allowance"
    elif state == "active" and autonomy == "observe":
        cause = "advises"
    else:
        return None
    word, note, door = QUIET[cause]
    if cause == "allowance" and isinstance(limit_usd, (int, float)) and limit_usd <= 0:
        note = ZERO_ALLOWANCE
    if assignments is not None and cause in ("off", "allowance"):
        note += ASSIGNMENT_NOTES[bool(assignments)]
    return {"cause": cause, "word": word, "door": door, "note": note}


def connect_note(switch: str) -> str:
    """The Add flow's words about where a new place lands (it starts Silent), true for the switch as it stands."""
    if switch in ("off", "panic"):
        return "It starts Silent: it sends nothing there until you make it Active. While consciousness is off, it only hears."
    return "It starts Silent: it hears and thinks there and sends nothing until you make it Active."


def first_run_words(autonomy: str = "act") -> dict:
    """The setup step's words, true for the autonomy the offer names (Advises answers nowhere): the gloss, the two
    positions (an install being set up holds no place yet), the step's question, what each position does while the
    owner is away, what a subscription alone pays with (said once, beside the allowance) and where to change it later;
    ``summaryLead`` is Summary's lead, since this first setup's Start also begins the first conversation. ``meaning``
    (their whole) and ``choice`` (the on position) are kept for pages built before the step said them."""
    places = ("reads and thinks in places you make Active; what it would say waits for you" if autonomy == "observe"
              else "answers in places you make Active")
    # Start begins the first conversation either way (owner 21.11, 1C); on, the wakes go on before a reply.
    lead = "What should Ouroboros do while you're away? Either way, Start begins your first conversation."
    off_away = "When you're away, it works only on what you asked. Places you connect are heard, not answered."
    on_away = ("When you're away, it also wakes on its own within its daily allowance, even before your first reply, "
               f"and {places}.")
    return {"gloss": SWITCH_GLOSS + ".", "choice": POSITION_WORDS[True], "off": POSITION_WORDS[False],
            "on": ON_WITHOUT_PLACES, "lead": lead, "offAway": off_away, "onAway": on_away,
            "meaning": f"{lead} Off: {off_away} On: {on_away}",
            "subscriptionCost": "On a subscription alone its wakes use the subscription's quota between your messages.",
            "door": "Change it later in Dashboard › Consciousness; the allowance is in Dashboard › Costs.",
            "summaryLead": "Check your choices. Start Ouroboros saves them and begins your first conversation."}


FIRST_RUN = first_run_words()


def mind_fact(places, *, enabled: Any, stop_source: str = "", panic: bool = False) -> str:
    """The switch as a fact for the mind while its places only hear (the 7 Nov reading: places «work separately»):
    facts only, never a rule of conduct; only when the switch is known off (or a Panic waits) and a place is not
    Paused; else nothing."""
    if not (panic or enabled is False):
        return ""
    hearing = [fact for fact in map(_place_fact, places or ()) if fact["state"] != "paused"]
    if not hearing:
        return ""
    who = ("a Panic waits" if panic else {"owner": "my human turned it off", "panic": "my human pressed Panic",
                                          "agent_tool": "I turned it off"}.get(stop_source, ""))
    return (f"Consciousness is off{f' ({who})' if who else ''}: my own wakes and the schedules I set for myself have "
            f"stopped; my human's chats and tasks, and the schedules my human asked for, still reach me. In my "
            f"{_count(len(hearing), 'connected place')} what arrives is recorded and wakes nothing until it is on.")


def off_sentence(places, *, letters: bool | None = False) -> str:
    """The switch's first words as it turns consciousness off (owner 09.11, variant A; words 15.11, 5A). ``places`` is
    one read of the place store, None when it could not be read; a Paused place does not hear either. ``letters``: a
    linked Ouroboros's letters still start work here."""
    said = ("Consciousness off: Ouroboros acts only when you write to it or your Ouroboroses ask for work." if letters is True
            else ("Consciousness off. " + UNKNOWN_ASSIGNMENTS if letters is None
                  else "Consciousness off: Ouroboros acts only when you write to it."))
    if places is None:
        return said + " Its places are heard, not answered."
    hearing = [fact for fact in map(_place_fact, places) if fact["state"] != "paused"]
    if not hearing:
        return said
    return said + f" {heard_sentence(places)}"


def stopping_words(task_ids, *, wake: str, rows: dict, authors, places) -> str:
    """«Stopping now: …» naming each live item a stop ends, from what is in memory: its own wake-up, a reply in a
    place (named from the place store read beside it, else «a place»), an autonomous task by its queue title, else
    its id. ``rows`` maps a task id to its in-memory ``title`` and ``metadata``; ``authors`` are live place authors."""
    from ouroboros.consciousness_authority import is_focus_wake, is_own_clock_wake
    from ouroboros.place_projection import said_once

    named: dict[str, str] = {}
    for place in places or ():
        for key in (place.place_id, *place.legacy_binding_ids):
            named.setdefault(key, said_once(place.label or place.provider))
    woke, replies, tasks = False, [], []
    for task_id in task_ids:
        row = rows.get(task_id) or {}
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        focus, presence = (meta.get(key) if isinstance(meta.get(key), dict) else {} for key in ("focus", "presence"))
        if task_id == wake or is_own_clock_wake(meta):
            woke = True
        elif task_id in authors or is_focus_wake(meta) or presence:
            cause = str(meta.get("consciousness_cause") or "")
            key = str(focus.get("place_id") or (cause.removeprefix("place:") if cause.startswith("place:") else "")
                      or presence.get("binding_id") or "")
            replies.append(f"a reply in {named.get(key) or 'a place'}")
        else:
            tasks.append(f"«{row.get('title') or task_id}»")
    items = (["its wake-up"] if woke else []) + replies + tasks
    if not items:
        return ""
    return "Stopping now: " + (items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}") + "."


def detailed_consciousness_state(drive_root, snapshot: dict, requested_enabled: bool | None) -> dict:
    """The switch's state with the detailed panel's recent wakes and their coverage."""
    from ouroboros.store import StoreBusy
    from ouroboros.usage_store import UsageLockUnavailable

    snapshot = describe_consciousness_state(snapshot, requested_enabled)
    # The lists' caption names their coverage or the read that could not stand.
    template, values = "Wakes that reached a model call in the last 48 h", {}
    try:
        ids = wake_ids(drive_root, time.time())
        wakes = recent_wakes(drive_root, snapshot.get("places_brief"),
                             live_wake_task_id=snapshot.get("live_wake_task_id", ""), ids=ids)
        if len(ids) == RECENT_WAKE_LIMIT:
            places = sum(wake.get("cause") == "focus" for wake in wakes)
            own = len(wakes) - places
            if own and places:
                template = ("The latest {own} of its own wakes and {places} wakes in places "
                            "that reached a model call in the last 48 h")
                values = {"own": own, "places": places}
            else:
                template = "The latest {count} wakes that reached a model call in the last 48 h"
                values = {"count": RECENT_WAKE_LIMIT}
    except UsageLockUnavailable:
        wakes, template = None, "Recent wakes could not be read: usage ledger busy."
    except StoreBusy as exc:
        store = getattr(exc, "store_name", "") or "data"
        wakes, template, values = None, "Recent wakes could not be read: {store} store busy.", {"store": store}
    coverage, copy = phrase("recent_wakes_coverage", template, **values)
    return {**snapshot, "recent_wakes": wakes, "recent_wakes_coverage": coverage,
            "recent_wakes_coverage_notice": copy["notice"]}


def describe_consciousness(clock, *, supervisor_failed: bool = False) -> dict:
    """Read the same stored control as /api/state, including unknown and no-clock boot states."""
    from supervisor.state import control_value, load_state

    known, enabled = control_value(load_state(), "bg_consciousness_enabled")
    requested = bool(enabled) if known else None
    if clock is not None:
        return clock.details_snapshot(requested)
    return {**describe_consciousness_state({}, requested, supervisor_failed=supervisor_failed), "recent_wakes": []}


def place_views(drive_root, allowance=None, *, rooms=True) -> list[dict]:
    """Stored PlaceSummary facts with each place's circle (one store read) and the caller's allowance, no connector
    discovery and no switch read: a brief view says no quiet cause. ``rooms=False`` opens no store to count them."""
    from ouroboros.place_arrivals import place_facts
    from ouroboros.place_projection import place_view
    from ouroboros.places import place_records

    records = place_records(drive_root, persist_import=False)
    facts = (place_facts(drive_root, records.places.values(), full=False) if rooms
             else dict.fromkeys(records.places, {"rooms": None}))
    return [place_view(drive_root, place, allowance=allowance, brief=True, records=records, facts=facts)
            for place in records.places.values()]


def places_text(drive_root, views) -> str:
    """The places as my own map: each circle once with its whole words and its places under it, then the places in
    no circle. A place I put in a circle says so: there my human's words still restrict, but consent needs their
    placement. One author's exact note words print whole once (numbered where repeated); a repeat names that note."""
    return format_wake_places(wake_place_lines(drive_root, views))


def wake_place_lines(drive_root, views):
    """Freeze the map before decorating each line of a rule with its speaker's label."""
    from ouroboros.places import PlaceError, place_owner_accounts
    if views is None:
        return ["unknown (place index unavailable)"]
    try:
        counted = place_owner_accounts(drive_root)  # one read: the accounts each place's connector account confirms
    except PlaceError:
        counted = {}
    groups: dict[str, list] = {}
    for view in views:
        groups.setdefault((view.get("circle") or {}).get("circle_id", ""), []).append(view)
    repeats = Counter((note["author"], note["text"]) for view in views for note in view.get("notes") or [])
    seen: dict = {}  # where each (author, exact words) first printed whole, for a later repeat to name
    lines = []
    for key in sorted(groups, key=lambda key: (not key, str((groups[key][0].get("circle") or {}).get("name", "")))):
        indent = "  " if key or len(groups) > 1 else ""
        if key:  # its words like a note's lines, with their author, once for every place in it
            circle = groups[key][0]["circle"]
            lines.append(f'circle {circle["name"]} [{key}]' + ("" if circle["text"] else ": no words yet"))
            lines.append(("  words (", circle["text_author"], "): ", circle["text"]))
        elif indent:
            lines.append("not in a circle:")
        for view in groups[key]:
            lines.extend(indent + line if isinstance(line, str) else (indent + line[0], *line[1:])
                         for line in _place_lines(drive_root, view, counted, repeats, seen))
    if lines:
        lines.append("a place's rooms: configure_presence(action='inspect', place_id=<its id in brackets>)")
    return lines


def format_wake_places(lines, mask=str) -> str:
    """Mask complete speaker labels and rule bodies before adding repeated prefixes, never by parsing the display."""
    return "\n  ".join(part for line in lines for part in (
        [mask(line)] if isinstance(line, str) else
        [line[0] + mask(line[1]) + line[2] + text for text in mask(line[3]).splitlines()])) or "none"


def _place_lines(drive_root, view, counted, repeats, seen) -> list:
    from ouroboros.place_arrivals import recent_identity
    from ouroboros.places import OWNER_VOICE, OwnerAccount, owner_account_matches
    identity = recent_identity(drive_root, view["place_id"])
    sending = (identity or {}).get("sends_as") or {}
    owner = sending.get("kind") == "user" and owner_account_matches(
        counted.get(view["place_id"]) or [OwnerAccount(**a) for a in view.get("owner_accounts", [])],
        sending["id"], view.get("account_id", ""))
    voice = ""
    if sending:
        voice = (f'; as Ouroboros (bot {sending["label"]})' if sending["kind"] == "bot"
                 else f'; writes as {sending["label"]}' + (" (your human's own account)" if owner else ""))
    count, rooms = view.get("unanswered"), view.get("rooms")
    # A count; the closing line names the reader of every room, sealed ones included.
    held = f"rooms: {len(rooms)}" if rooms else "no captured room" if rooms == [] else "rooms unknown"
    circle = view.get("circle") or {}
    placed = ""
    if circle.get("text") and circle["placed_by"] not in OWNER_VOICE:  # words I wrote there stay my own record
        placed = ("; you placed it in this circle: your human's words there still restrict it, but consent needs their "
                  "placement" if circle.get("text_author") in OWNER_VOICE else "; you placed it in this circle")
    here = f'{view.get("label") or view["place_id"]} [{view["place_id"]}]'
    lines = [f'{here}: {view["state"]}; open turns: {count if count is not None else "unknown"}; {held}{voice}{placed}']
    for number, note in enumerate(view.get("notes") or [], 1):
        same = (note["author"], note["text"])  # one author's exact words: similar words are not copies (BIBLE P1)
        if same in seen:  # printed whole above: one source, said once
            lines.append(f'  note ({note["author"]}) repeats {seen[same]}')  # the host's words: no author's colon
            continue
        seen[same] = f"note {number} on {here}"  # where it printed whole, for a later repeat to name
        tag = f" {number}" if repeats[same] > 1 else ""  # numbered on each line where another note repeats it
        lines.append((f"  note{tag} (", note["author"], "): ", note["text"]))
    return lines


def cause_views(rows, places) -> list[dict] | None:
    if rows is None:
        return None
    return [{**row, "label": cause_label(row["cause"], places or ())} for row in rows]


def root_views(roots, places) -> list[dict]:
    return [{**root, "cause": root["consciousness_cause"],
             "cause_label": cause_label(root["consciousness_cause"], places or ())} for root in roots]


def known_spend_text(usd: float, unmetered_calls: int) -> str:
    """Known dollars beside the calls recorded without a price (the ledger's ``unknown_unmetered``): what those cost
    is unknown, so while any stands behind them the dollars are a floor, "at least" (BIBLE P8). The one wording of
    the own wake's spend by cause and of a place focus's allowance line (``presence_context._allowance_line``)."""
    return f'{"at least " if unmetered_calls else ""}${usd:.2f} ({unmetered_calls} unmetered calls)'


def spend_text(rows) -> str:
    if rows is None:
        return "unknown"
    return "; ".join(f'{row["label"]}: {known_spend_text(row["usd"], row["unmetered_calls"])}'
                     for row in rows) or "none"


def cache_writes_text(drive_root, now: float = 0.0) -> str:
    """The install's cache writes (and measured 24 h uncached input / upstream switches, Fork 5A)
    as one wake fact (``gateway.cost_period``, read once per wake). A view that cannot be read is
    said as unknown, never as none, and the wake goes on."""
    try:
        from ouroboros.gateway.cost_period import cost_period

        view = cost_period(pathlib.Path(drive_root), "24h", now=now or None)
        base = _cache_writes_line(view["cache_writes"])
        extra = _uncached_input_line(view.get("uncached_input") or ())
        return f"{base}\n- install uncached input (24 h): {extra}" if extra else base
    except Exception:
        log.warning("The last day's cache writes could not be read for this wake", exc_info=True)
        return "unknown (could not be read)"


def _uncached_input_line(rows) -> str:
    """Compact 24 h uncached-input summary with % shares (empty when no measured uncached input exists, e.g. local/idle).

    Lists every cause without silently dropping ``moved_upstream`` (matching ``_cache_writes_line``).
    """
    classes: dict[str, dict] = {}
    for row in rows:
        held = classes.setdefault(row["class"], {"calls": 0, "tokens": 0})
        held["calls"] += int(row.get("calls") or 0)
        held["tokens"] += int(row.get("uncached_tokens") or 0)
    if not classes:
        return ""
    calls = sum(h["calls"] for h in classes.values())
    tokens = sum(h["tokens"] for h in classes.values())
    if tokens <= 0:
        return ""
    order = sorted(classes.items(), key=lambda item: (-item[1]["tokens"], item[0]))
    parts = [
        f"{name} {held['calls']} ({held['tokens']:,} tok, {round(held['tokens'] / tokens * 100)}%)"
        for name, held in order
    ]
    moved = classes.get("moved_upstream")
    moved_note = (
        f"; after upstream switch: {round(moved['tokens'] / tokens * 100)}% ({moved['tokens']:,} tok / {moved['calls']} calls)"
        if moved and moved["tokens"] > 0
        else ""
    )
    return f"{calls} calls, {tokens:,} tokens{moved_note}; causes: " + ", ".join(parts)


def _cache_writes_line(rows) -> str:
    """``cost_period``'s cache-write rows as one line: the calls that wrote, their tokens, the writes' share of recorded
    cost, then every class of what the writes followed, in the Costs page's own order (share of cost, then tokens). A
    class goes without its detail (route and block names). A call whose cost no tariff could share is counted as
    unsplit: a class's dollars are of its other calls, and where no call's cost could be shared the share is unknown,
    never zero."""
    classes: dict[str, dict] = {}
    for row in rows:
        held = classes.setdefault(row["class"], {"calls": 0, "tokens": 0, "usd": 0.0, "unsplit": 0})
        held["calls"] += row["calls"]
        held["tokens"] += row["write_tokens"]
        held["usd"] += row["write_cost"]
        held["unsplit"] += row["unshared_calls"]
    if not classes:
        return "none recorded in the last 24 h"
    calls, tokens, usd, unsplit = (sum(held[key] for held in classes.values()) for key in ("calls", "tokens", "usd", "unsplit"))

    def named(name, held) -> str:
        if held["unsplit"] >= held["calls"]:
            return f'{name} {held["calls"]}'  # none of its calls' cost could be shared: no dollars, never $0.00
        return f'{name} {held["calls"]} ${held["usd"]:.2f}' + (f' ({held["unsplit"]} unsplit)' if held["unsplit"] else "")

    money = ("write share of cost unknown" if unsplit >= calls else
             f"${usd:.2f} write share of recorded cost" + (f", {unsplit} unsplit" if unsplit else ""))
    order = sorted(classes.items(), key=lambda item: (-item[1]["usd"], -item[1]["tokens"], item[0]))
    return (f"{calls} in the last 24 h, {tokens:,} tokens, {money}; by what they followed: "
            + ", ".join(named(name, held) for name, held in order))


def roots_text(rows) -> str:
    if rows is None:
        return "unknown"
    return "; ".join(f'{row["task_id"]}: {row["title"]} ({row["cause_label"]})' for row in rows) or "none"


def first_reply_at(drive_root, task_id: str) -> str | None:
    """Earliest confirmed receipt or automatic release, using this task's dialogue index.

    Authored mode-0 replies prove release, not provider delivery; a call's spoken row a meeting
    peer reported played is ``delivered`` on its own row. Failed/uncertain receipts, drafts
    and task summaries prove neither. Read pages, never a global log.
    """
    from ouroboros import dialogue_store
    first = None
    with _reading("dialogue"):  # the lazy iterator reads at its first step and at every page
        for stored in dialogue_store.iter_probes(drive_root, "chat", [("task_id", task_id)]):
            row = stored.row
            transport = row.get("transport") or {}
            delivery = transport.get("delivery") or {}
            receipt = row.get("type") == "presence_delivery" and delivery.get("state") in {"accepted", "delivered"}
            released = (row.get("direction") == "out" and str(row.get("source") or "").startswith("presence:")
                        and delivery.get("state") in {"authored", "delivered"})
            if row.get("task_id") != task_id or not (receipt or released):
                continue
            stamp = str(delivery.get("reported_at") or row.get("ts") or "")
            instant = parse_deadline_ts(stamp)
            if instant is not None and (first is None or instant < first[0]):
                first = instant, stamp
    return first[1] if first else None


def wake_ids(drive_root, now: float) -> list[str]:
    """Newest distinct wake roots off the allowance's category/time index.

    Its own wakes and the places' each keep half of the page; the half one side leaves unused goes
    to the other, so a flood of place wakes never hides its own (a cut always fills the page). The
    stamped cause decides the side; an unstamped legacy root is its own, as in the allowance.
    """
    from ouroboros import usage_store
    from ouroboros.consciousness_allowance import ROOT_HORIZON_SEC, _MONEY_KIND

    with usage_store.read(drive_root, allow_stale=True) as txn:
        rows = txn.conn.execute(
            "SELECT root_task_id, place FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY place "
            "ORDER BY last DESC, root_task_id DESC) AS n FROM (SELECT root_task_id, MAX(ts_last_epoch) AS last, "
            "COALESCE(MAX(json_extract(extra, '$.consciousness_cause')), '') LIKE 'place:%' AS place "
            "FROM attempts INDEXED BY attempts_category_time "
            "WHERE category = 'consciousness' AND ts_last_epoch >= ? AND root_task_id != '' "
            f"AND {_MONEY_KIND} AND state != 'released' AND (ts_dispatched IS NOT NULL "
            "OR kind IN ('subscription_session', 'external_unmetered')) GROUP BY root_task_id)) "
            f"WHERE n <= {RECENT_WAKE_LIMIT} ORDER BY last DESC, root_task_id DESC",
            (now - ROOT_HORIZON_SEC,)).fetchall()
    sides = [[root for root, place in rows if place == side] for side in (0, 1)]
    keep = [max(RECENT_WAKE_LIMIT // 2, RECENT_WAKE_LIMIT - len(other)) for other in reversed(sides)]
    kept = {root for side, room in zip(sides, keep) for root in side[:room]}
    return [root for root, _place in rows if root in kept]


def _wake_notes(drive_root, ids: list[str]) -> dict:
    """One PK-addressed read of the whole results excluded from display documents."""
    from ouroboros.store import open_store

    with open_store(drive_root, write=False) as txn:
        return dict(txn.conn.execute(
            "SELECT task_id, json_extract(body, '$.result') FROM task_bodies "
            "WHERE task_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),)))


def _wake_phase(row: dict, clock_live: bool) -> str:
    """Terminal card outcome, or the existing work classifier over stored activity facts."""
    from ouroboros.gateway.work_status import classify_member
    from ouroboros.project_dialogue import outcome_phase, owner_wait_projection
    from ouroboros.task_status import FINAL_STATUSES
    from ouroboros.work_stop import stop_presentation

    status = str(row.get("status") or "")
    if status in FINAL_STATUSES:
        return outcome_phase(row, {})
    phase = {"running": "working", "requested": "queued", "scheduled": "queued",
             "queued": "queued", "paused": "budget_paused"}.get(status, "working" if clock_live else "unknown")
    stop = stop_presentation(row)
    if stop["stop"] or stop["waiting"]:
        phase = "budget_paused"
    facts = {**row, "activity_id": row["task_id"], "phase": phase}
    wait = facts.pop("owner_wait", None) or {}
    if wait.get("quiz_id"):
        quiz = (row.get("owner_quiz") or {}).get(wait["quiz_id"]) or {}
        facts["owner_wait"] = {**owner_wait_projection(wait["quiz_id"], wait, quiz),
                               "quiz_id": wait["quiz_id"], "quiz_state": quiz.get("state", "unknown")}
    activity = classify_member(facts, row)["activity"]
    return "running" if activity == "working" else activity


def recent_wakes(drive_root, places, *, live_wake_task_id: str = "", now: float | None = None,
                 ids: list[str] | None = None) -> list[dict]:
    """At most 50 wakes that reached a model call in the last 48 h, with room for both kinds, newest first.

    Wakes that never reached a model call are not listed. Selection uses the
    allowance's ledger horizon; reservations alone are not calls. Facts come
    from display documents, whole notes from one PK read, focus replies from
    the dialogue task index. Missing historical evidence stays unknown.
    """
    from ouroboros.consciousness_authority import wake_cause
    from ouroboros.task_results import TASK_COST_META_FIELDS
    from ouroboros.task_status import FINAL_STATUSES
    from ouroboros.task_store import display_documents
    from ouroboros.terminal_time import terminal_time_fact
    from ouroboros.task_finalization import quiet_finish

    if ids is None:
        ids = wake_ids(drive_root, time.time() if now is None else now)
    if not ids:
        return []
    with _reading("task"):
        documents = display_documents(drive_root, ids)
        notes = _wake_notes(drive_root, ids)
    rows = []
    for task_id in ids:
        if task_id not in documents:
            continue
        row = json.loads(documents[task_id])
        metadata = row.get("metadata") or {}
        # Category-only legacy roots use the allowance's own-clock fallback.
        cause = "focus" if wake_cause(metadata) == "focus" else "own"
        focus = metadata.get("focus") or {}
        sending = (focus.get("identity") or {}).get("sends_as") if cause == "focus" else None
        place_id = str(focus.get("place_id") or "")
        usage = (row.get("loop_outcome") or {}).get("usage") or {}
        rows.append({"task_id": task_id, "cause": cause,
                     **({"as": {"label": sending["label"], "owner": bool(focus.get("identity_owner"))}} if sending else {}),
                     "chat_id": row.get("chat_id"), "conversation": str(focus.get("conversation_key") or ""),
                     "place_label": cause_label(f"place:{place_id}", places or ()) if place_id else "",
                     **({"place_id": place_id} if place_id else {}),  # the Shade's door to that place's sheet
                     "started_at": row.get("started_at"),
                     **({"first_reply_at": first_reply_at(drive_root, task_id)} if cause == "focus" else {}),
                     "ended_at": terminal_time_fact(row)["occurred_at"],
                     "live": live_wake_task_id == task_id or row.get("status") not in FINAL_STATUSES,
                     "phase": _wake_phase(row, live_wake_task_id == task_id), "quiet": quiet_finish(row),
                     **({"tool_calls": row["tool_calls"]} if "tool_calls" in row else {}),
                     **({"rounds": usage["total_rounds"]} if "total_rounds" in usage else {}),
                     "checks": row.get("safety_checks", []), "note": notes.get(task_id),
                     **({"summary": first_sentence(row["wake_summary"])} if isinstance(row.get("wake_summary"), str) and row["wake_summary"] else {}),
                     **({"said_owner": bool(row["owner_message_sent"])} if "owner_message_sent" in row else {}),
                     **({"spoke_elsewhere": True} if row.get("spoke_elsewhere") is True else {}),
                     **{k: row[k] for k in TASK_COST_META_FIELDS if k in row}})
    return rows
