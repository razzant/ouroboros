"""The start a cold sleep keeps when its author wakes in time.

A cold sleep frees the process, and its return captures the start again. The Runtime section differs after any sleep,
so a provider read a whole transcript as new after ten minutes' rest. My human chose on 3 December 2026 that a return
under 55 minutes goes as a warm one does: the answered request's system row and tool list go out again byte for byte,
and what changed meanwhile comes at the end. It narrows an earlier choice of that day, that a cold Resume renders Runtime
again (#4789), to the returns refused here (``broken_by``).

Each part of a capture is of one of three kinds (``part_kind``). What binds the work (rules, rights, tools, limits, its
contract, the holds admission enforces on its tree) captures the start again once it changes, as do a word of my human's
it has not read and anything that cannot be told apart (``stated_authority``). The host's reports of how things stand are
told after the sent rows where they read otherwise, each text compared whole with the one the start shows
(``return_changes``), beside the rows a running work has for the roster, marks, mail and each round's facts. My memory and
the work's own log are read as in any running work, and what was computed for the sent start rides with it: the record
saves it and the kept start returns it (``CARRIED``). The return's row is state too: it belongs to the start it completes
(``KeptStart.rows_of``).

The plan behind a kept start is this process's own capture. The start in view says of itself what was saved of it
(``KeptStart``); a view drawn later (an overflow, a chosen memory form) shows the state captured at the return.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, fields, replace
from itertools import chain
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

from ouroboros import transcript_prefix
from ouroboros.context_fit import ContextFitProjection
from ouroboros.task_tree_ledger import TREE_NOTES_HEADING

log = logging.getLogger(__name__)
LEASE_KEY = "start_lease"  # beside a chosen cold sleep's continuation (``owner_wait.continuation_state``)
KEPT = "kept"
#: What a cold sleep's return can send, as the waiting tool tells it (``tools/control_task_results.py``): these words
#: state the rule of ``broken_by`` and ``rebind_kept`` and change with it. They promise no more than the rule holds:
#: a start it cannot verify, or one the window no longer fits, is captured again.
COLD_WAKE_WORDS = (
    f"a return under {int(transcript_prefix.ENTRIES_KEPT_SEC // 60)} minutes after your last answered request started "
    "can reuse that request as its prefix, as a warm wake does, if it still fits and route, account, app run and "
    "what binds you match; an explicit Resume, a control or an unread instruction captures the start again")
RETURN_CHANGES_NAME = "ouroboros_return_changes"  # ``return_changes``; a later one replaces it (``context_source_view``)

BIND, TELL, CARRY = "bind", "tell", "carry"
#: The kind of each captured part by its name (``part_name``); any other name, a part without one included, binds. CARRY:
#: my memory, its navigation and my work's own log, which a running work meets at the end of its transcript or by reading,
#: never in its start, and my held notes. TELL: the host's reports of how things stand. The two mixed sections bind but for
#: what of them ``_TOLD_FACTS`` and ``_TOLD_PARAGRAPHS`` name, which is told.
_KINDS = {**dict.fromkeys((
    "identity", "world", "registry", "scratchpad", "shared_understanding", "knowledge_index", "knowledge_outline",
    "project_knowledge_index", "project_knowledge_outline", "project_journal", "project_workpad", "return_facts",
    "return_facts_words", "own_time_offer", "unclaimed_room", "recent_progress", "recent_tools", "recent_events"), CARRY),
    **dict.fromkeys(("health", "review_activity", "review_records", "review_continuity", "helper_facts"), TELL)}
#: What the record saves of the sent start, computed for it, which the kept start returns as saved (``_as_sent``): the
#: identity of its capture, its receipt and measures, its witnesses, the handbook's place, the reports it shows, how far
#: its marks were told, what its capture noted on the work's context and the form it went out in (``_count_from``).
CARRIED = ("drawn_from", "memory_facts", "memory_line", "witnesses", "book_placement", "reports", "marks_at", "reach", "skills",
           "layouts")
#: The two sections that mix facts with authority, as a request shows them (a label of the capture may follow a heading).
_MIXED = {"runtime": ("Runtime context", re.compile(r"## Runtime context\n\n(?=\{)")),
          "drive_state": ("Drive state", re.compile(r"## Drive state\n(?:_[^\n]*_\n)?\n(?=\{)"))}
#: What of their JSON, by its path, only observes. A key not named here binds; every change of a named one is told at the
#: end of the request (``return_changes``).
_TOLD_FACTS = {
    "runtime": tuple((key,) for key in (
        "context_captured_at", "queue", "budget", "vitals", "storage", "kept_services", "scheduled_tasks", "official_update",
        "body_candidates", "owner_quote_handles", "live_works_present", "current_chat", "current_chat_rule",
        "main_routing_manifest", "project_routing_manifest", "project_last_task_result", "commit_review_authority",
        "plan_review_authority")) + (("task", "absolute_ceiling_at"), ("capabilities", "delegation")),
    "drive_state": (("last_owner_message_at",), ("evolution_cycle",), ("evolution_consecutive_failures",),
                    ("last_evolution_task_at",)),
}
#: Inside an observed fact, yet my human's: the limits of Settings that admission enforces. Those of money are not here:
#: each round's facts row says them as they are (``loop_messages.context_facts_line``).
_LIMITS = (("queue", "max_workers"), ("queue", "max_active_subagents_per_root"))
#: The paragraphs after the JSON that only observe. Any other one binds. The tree's shared notes, which end the Runtime
#: section, bind by the holds admission enforces alone (``section_floor.BindingSection``).
_TOLD_PARAGRAPHS = ("OpenRouter changes since ", "Projection of state/state.json ")
#: What a told text goes by where another replaces it or it is gone: its heading, or its first words up to a fact.
_NAME = re.compile(r"#.*|(?:[^\s\d:({]+ ?){0,3}")
_NOTE = "- ["  # the name of each of the tree's shared notes, which begin with their time: later ones join those shown
_UNNAMED = re.compile(r"(?:stable|head|dynamic)_\d+")  # ``section_floor.capture_sections``: a place, not a name


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("ascii")).hexdigest()[:16]


def _at(facts: Any, path: Sequence[str]) -> Any:
    for key in path:
        facts = facts.get(key) if isinstance(facts, dict) else None
    return facts


def part_name(part: Any) -> str:
    """A captured part's name: its report family, else its producer's section id; a place in the capture is no name."""
    name = getattr(part, "report_family", "") or part.section_id
    return "unnamed" if _UNNAMED.fullmatch(name) else name


def part_kind(part: Any) -> str:
    """``BIND``, ``TELL`` or ``CARRY``: what becomes of a change of ``part`` at a timely return (``_KINDS``)."""
    from ouroboros.held_notes import HeldNoteSection

    return CARRY if isinstance(part, HeldNoteSection) else _KINDS.get(part_name(part), BIND)


def _binding(name: str, text: str, binds: Sequence[str] = ()) -> Any:
    """What of a section binds: all of it, or its facts without the observations, and what its producer read beside it
    (``binds``). An unreadable shape stays whole: nothing here tells its parts apart."""
    try:
        facts, end = json.JSONDecoder().raw_decode(text, text.index("{")) if name in _TOLD_FACTS else (None, 0)
    except ValueError:
        facts = None
    if facts is not None:
        limits = [_at(facts, path) for path in _LIMITS]
        for path in _TOLD_FACTS[name]:
            if isinstance(node := _at(facts, path[:-1]), dict):
                node.pop(path[-1], None)
        text = [facts, limits, [part for part in text[end:].partition(TREE_NOTES_HEADING)[0].split("\n\n")
                                if part.strip() and not part.startswith(_TOLD_PARAGRAPHS)]]
    return [text, list(binds)] if binds else text


def stated_authority(core: Any) -> dict[str, str]:
    """A digest of each captured part that binds its work, by the part's name, and of the Supervisor's configuration.

    Read from the sources a start is drawn from, so a form shortened for a window states the same as its whole text."""
    from ouroboros.safety_config import get_safety_mode, safety_configuration
    from ouroboros.settings_integrity import runtime_settings

    stated: dict[str, list] = {
        "governance": [core.base_prompt, core.bible_md, core.body_map, core.development_required, core.development_md,
                       core.reference_book_errors],
        "connections": [core.connections],
        "safety": [safety_configuration(runtime_settings()), get_safety_mode(), get_safety_mode("consciousness")]}
    for sections, text in ((core.semi_stable_sections, core.semi_stable_text), (core.dynamic_head_sections, core.dynamic_head_text),
                           (core.dynamic_sections, core.dynamic_text)):
        if not sections:  # a capture without sections cannot tell its observations apart
            stated.setdefault("unnamed", []).append(text)
        for part in sections:
            if part_kind(part) == BIND:
                name = part_name(part)
                stated.setdefault(name, []).append(_binding(name, part.full_text, getattr(part, "binds", ())))
    return {name: _digest(parts) for name, parts in stated.items()}


def _row_id(row: Mapping[str, Any]) -> str:
    """One row's exact identity: the chat row it names (an address, an address as its reference, its row digest), else
    the row itself. A room and client id is never one: two rows can share it (an alias names no row)."""
    named = [str(name) for name in (row.get("address"), row.get("ref"), row.get("msg_id"))
             if str(name or "").startswith("row:")]
    digest = (row.get("origin_ref") or {}).get("row_sha256") or row.get("row_sha256")
    return f"row {named[0].rsplit('#', 1)[-1]}" if named else f"row {str(digest)[:12]}" if digest else _digest(row)


def _words(core: Any) -> Optional[list[str]]:
    """The rows of my human's words for this work that the captured view holds, each by its exact identity
    (``_row_id``); ``None`` when the view cannot tell: a store's gap, or a Project whose journal it could not read
    (an unread source never means nothing new). A work in Main has no room of its own (``owner_words``), and a marked
    row is told with its mark."""
    from ouroboros.memory_view import MAIN_ROOM

    view = core.memory_view
    if view is None:
        return []
    room, own = view.room or {}, view.owner_words_sources
    rows, gaps = [row for row in own.get("rows") or () if row.get("carrier") != "marked"], [*(own.get("gaps") or ())]
    if str(room.get("room_id") or MAIN_ROOM) != MAIN_ROOM:
        rows += [*(room.get("origins") or ()), *(room.get("project_words") or ()),
                 *(row for row in room.get("lane1") or () if row.get("owner_side"))]
        gaps += [*(room.get("origin_gaps") or ()), *(row for row in rows if set(row) == {"line"})]
        gaps += [view.store_status] if not view.active else []  # a bare room read nothing of the Project's journal
    return None if gaps else [*map(_row_id, rows)]


def lease_record(ctx: Any, plan: Any) -> dict:
    """What a chosen cold sleep saves beside its continuation, so that its return can tell whether the start still
    holds: the application's run, what bound the work and my human's words it held, with what the start carries
    (``CARRIED``); a start sent again saves what it was sent with. ``{}`` for every other saved state: its return
    captures anew."""
    from ouroboros.context_view_facts import memory_facts
    from ouroboros.model_sleep import MODE_COLD
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.return_facts import REACH_KEY
    from ouroboros.section_floor import shown_core

    sleep, core = getattr(ctx, "_model_sleep", None), getattr(plan, "core", None)
    if not isinstance(sleep, dict) or sleep.get("mode") != MODE_COLD or core is None:
        return {}
    try:
        mode = ctx.active_context_mode
        shown = plan.projection(mode)
        placed = shown.book_placement
        record = {"run": current_custody_session_id(), "authority": stated_authority(core), "words": sorted(set(_words(core) or ())),
                  "marks_at": core.memory_view_sequence,
                  "reach": getattr(ctx, REACH_KEY, None), "skills": [getattr(ctx, "_skill_digests_at_start", None),
                                                                     sorted(getattr(ctx, "_skill_changes_observed", ()))],
                  "drawn_from": shown_core(plan, mode), "memory_facts": shown.memory_facts,
                  "memory_line": memory_facts(plan, mode), "witnesses": shown.assembly_witnesses,
                  "book_placement": placed and [placed.block, placed.note_span],
                  "reports": shown.reports if isinstance(shown, KeptStart) else _shown_reports(core, shown),
                  "boundary": getattr(slot := getattr(ctx, "model_turn_state", None), "boundary", None),
                  "layouts": getattr(slot, "layouts", None)}
        return {LEASE_KEY: json.loads(json.dumps(record))}
    except Exception:  # a sleep is never refused for it
        log.warning("A cold sleep's start could not be described; its return captures the start again", exc_info=True)
        return {}


def broken_by(ctx: Any, state: Mapping[str, Any], shown: Any, plan: Any, *, mode: Optional[str], route: str,
              now: Optional[float] = None) -> str:
    """The first reason, before any route is asked, why this return captures its start again; "" when none is known."""
    from ouroboros.budget_pause import RAIL_MODEL_SLEEP, REASON_SLEEP
    from ouroboros.context_sections import _refresh_content
    from ouroboros.loop_messages import _pending_owner_input_kinds
    from ouroboros.process_custody import current_custody_session_id

    row, record = state.get("_pause_row") or {}, state.get(LEASE_KEY) or {}
    grant = row.get("grant") or {}
    if row.get("reason") != REASON_SLEEP or row.get("rail") != RAIL_MODEL_SLEEP:
        return "not_a_sleep"
    if grant.get("authority") != "sleep_readiness" or grant.get("owner_pause_fence_id"):
        return "resumed_by_hand"
    woke = str((row.get("sleep_ready") or {}).get("reason") or "control:not recorded")  # ``model_sleep.wake_reason``
    if woke == "owner_text" or woke.startswith("control:") or _pending_owner_input_kinds(ctx):
        return "owner_input"  # a word that binds this work, and that it has not read, ended the sleep or came since
    if not record.keys() >= {*CARRIED}:
        return "no_record"  # saved by a body that carried less, or by a restart that ended a warm sleep
    if record.get("run") != current_custody_session_id():
        return "another_run"
    if mode is None or mode != getattr(ctx, "active_context_mode", None):
        return "context_mode"
    sent = (getattr(ctx, transcript_prefix.ROUTE_SENDS_ATTR, None) or {}).get(route) or {}
    acting = transcript_prefix.route_key(getattr(ctx, "active_model", ""), getattr(ctx, "active_use_local", False))
    if not route == acting == getattr(ctx, transcript_prefix.LAST_ROUTE_ATTR, None) or not isinstance(sent.get("sent_at"), (int, float)):
        return "another_route"
    if (time.time() if now is None else now) - sent["sent_at"] >= transcript_prefix.ENTRIES_KEPT_SEC:
        return "too_late"
    if not shown or not transcript_prefix.same_start(sent, shown, state["tool_schemas"]):
        return "start_not_sent"  # rebuilt after the answered request, or never answered in this form
    if _refresh_content(shown["content"], fresh_live=None, only_if_smaller=False)[1]:
        return "stale_stop"  # it still bakes a stop's payload the current form withholds (#4789)
    stated = stated_authority(plan.core)
    changed = [name for name in stated.keys() | record["authority"].keys() if stated.get(name) != record["authority"].get(name)]
    heard = {*record["words"], *map(_row_id, [{"address": key} for key in getattr(ctx, "_held_owner_messages", None) or ()]
                                    + [item for item in getattr(ctx, "_owner_directives", None) or () if isinstance(item, dict)])}
    if (words := _words(plan.core)) is None or not heard.issuperset(words):  # in its start, or delivered since by its row
        changed.append("owner_words")
    return "changed: " + ", ".join(sorted(changed)) if changed else ""


def _by_id(value: Any) -> Any:
    """``value`` without its nulls, each list of works as an object under their ids: what a change is counted in."""
    if isinstance(value, dict):
        return {key: _by_id(item) for key, item in value.items() if item is not None}
    for name in ("task_id", "work_id"):
        if isinstance(value, list) and value and all(isinstance(item, dict) and item.get(name) for item in value):
            if len({item[name] for item in value}) == len(value):
                return {item[name]: _by_id({key: part for key, part in item.items() if key != name}) for item in value}
    return value


def _change(was: Any, now: Any) -> Any:
    """What makes ``now`` of ``was``, as a merge patch: an object names its changed keys, null takes one away."""
    if not (isinstance(was, dict) and isinstance(now, dict)):
        return now
    return {key: _change(was.get(key), now.get(key)) for key in {**now, **was} if was.get(key) != now.get(key)}


def patched(was: Any, change: Any) -> Any:
    """``now`` of ``was`` and the ``change`` between them (``_change``)."""
    if not (isinstance(was, dict) and isinstance(change, dict)):
        return change
    now = {**was, **{key: patched(was.get(key), item) for key, item in change.items()}}
    return {key: item for key, item in now.items() if item is not None}


def returned(row: Mapping[str, Any]) -> dict:
    """What a return's row tells of the Runtime section, as its change (``return_changes``); {} for any other row."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, host_row_intact

    if not isinstance(row, dict) or row.get(HOST_CONTEXT_KIND_KEY) != RETURN_CHANGES_NAME or not host_row_intact(row):
        return {}
    told = re.search(r"^Runtime context: (?=\{)", row["content"], re.M)
    return json.JSONDecoder().raw_decode(row["content"], told.end())[0] if told else {}


def _as_read(name: str, text: str) -> tuple[Any, str]:
    """A mixed section as a request shows it: its facts, the works under their ids in either form of their list, and the
    text after them. It stands there exactly once, or this raises: a quoted copy could be taken for it."""
    from ouroboros.live_works import listed_works

    [found] = _MIXED[name][1].finditer(text)
    facts, end = json.JSONDecoder().raw_decode(text, found.end())
    after, live = text[end:], facts.get("live_works_present")
    if isinstance(live, dict) and isinstance(live.get("works"), str):
        live["works"], after = listed_works(after)
    return _by_id(facts), after


def _start_text(content: Any) -> str:
    return content if isinstance(content, str) else "\n\n".join(block.get("text") or "" for block in content)


def _shortened(memory_facts: Mapping[str, Any]) -> set:
    """The sections a view shows at their shorter form (``memory_floor``'s receipt)."""
    return {row["section_id"] for row in memory_facts.get("host_sections_addressed") or ()}


def _reported(core: Any, shortened: Collection[str]) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """What the host reports in a capture: the facts of the two mixed sections, and by its name (``_NAME``) each text they
    say after them and each told part. All in the form a start has them. One at its shorter form (``shortened``) addresses
    its whole text, so the same summary of another source is another text."""
    from ouroboros.section_floor import predicted_section

    facts, reports = {}, {}
    for part in chain(core.semi_stable_sections, core.dynamic_head_sections, core.dynamic_sections):
        name, text, whole = part_name(part), part.full_text, ""
        if part.section_id in shortened and part.operative_view is not None:
            text, whole = part.operative_view, f"[its whole text: {predicted_section(part)['reader']}]"
        if name in _MIXED:
            facts[name], after = _as_read(name, text)
            notes = getattr(part, "notes", ())
            texts = [*after.partition(TREE_NOTES_HEADING)[0].split("\n\n"), *(notes and [TREE_NOTES_HEADING]), *notes,
                     whole and f"{_MIXED[name][0]} {whole}"]
        else:
            texts = [f"{text}\n\n{whole}"] if part_kind(part) == TELL else []
        for text in filter(None, map(str.strip, texts)):
            reports.setdefault(_NAME.match(text)[0].strip(), []).append(text)
    return facts, reports


def _shown_reports(core: Any, shown: Any) -> dict[str, list[str]]:
    """What a record saves of the reports in the start in view: the digest of each text, by its name."""
    return {name: [*map(_digest, texts)] for name, texts in _reported(core, _shortened(shown.memory_facts))[1].items()}


def return_changes(shown: Mapping[str, Any], core: Any, shortened: Collection[str], reports: Mapping[str, Any],
                   read_later: Collection[str] = ()) -> list[dict]:
    """The row that tells what the host reports in the start in view (``shown``) and reads otherwise in this return's
    capture (``core``), in the form that start has it (``shortened``: the sections at their shorter one). Together they say
    what a start captured now would, but for my memory and this work's own log, which a running work reads for itself.
    Each text is compared whole with what the record saved under its name (``reports``): one that differs is told whole,
    and one that went is said to be no longer reported. Counted from that start, so the latest such row is complete, and
    bound to it (``KeptStart.rows_of``); nothing for a start without Runtime facts. ``read_later``: facts that start shows
    as they were read after this capture, which tells nothing of them."""
    from ouroboros.context_budget import START_BOUND_KEY, bound_host_row
    from ouroboros.section_floor import predicted_section, retain_section

    start, told, (facts, texts) = _start_text(shown["content"]), [], _reported(core, shortened)
    if "runtime" not in facts:
        return []
    there = {name: _as_read(name, start)[0] for name in facts}
    for name, now in facts.items():
        now.update({key: there[name].get(key) for key in read_later})
        if change := _change(there[name], now):
            told.append(f"{_MIXED[name][0]}: {json.dumps(change, ensure_ascii=False, separators=(',', ':'))}")
    for name in dict.fromkeys([*texts, *reports]):
        said, saved = texts.get(name, []), reports.get(name) or []
        if name == _NOTE:
            if new := [text for text in said if _digest(text) not in saved]:
                told.append("New in the tree's shared notes:\n" + "\n".join(new))
        elif [*map(_digest, said)] != saved:
            told += said or [f"{name}\n\nNo longer reported."]
    before, at_return = (read["runtime"].get("context_captured_at") for read in (there, facts))
    news = "\n\n".join([
        "[SYSTEM NOTICE]\nThis work slept, and its request begins exactly as it did before: what the host reports there was "
        f"captured at {before}. It was captured again at the return, {at_return}, and what reads otherwise follows. Runtime "
        "context and Drive state name only what differs: a value replaces the one there, null says it is no longer reported, "
        "works stand under their ids with only what changed of each, and whatever is not named stands. Any other text here "
        "replaces the one there that opens with the same words, or, saying it is no longer reported, takes it away. A later "
        "notice like this one replaces it.", *told])
    for part in chain(core.semi_stable_sections, core.dynamic_head_sections, core.dynamic_sections):
        if part.section_id in shortened and predicted_section(part)["reader"] in news:  # what it addresses can be read
            retain_section(part, root=core.section_root, task_id=core.section_task_id)
    return [{**bound_host_row(RETURN_CHANGES_NAME, news), START_BOUND_KEY: transcript_prefix.message_digest(shown)}]


def rebind_kept(ctx: Any, state: Mapping[str, Any], sent: Sequence[dict], added: Sequence[dict], plan: Any, *,
                mode: Optional[str], route: str, trial: Callable, bind: Callable,
                use_local: Optional[bool] = None) -> Optional[tuple]:
    """``(plan, mode, messages)`` of a return that sends its answered start again, or None: the start is captured again.

    ``sent``: the transcript as the checkpoint holds it, with the rows this return already added after it. ``added``:
    rows a capture would add, skipped where they already stand. ``bind(plan, rows)`` fits them to the route as any
    restore does; the start holds only when that fit changes none of it, on the account that answered it, and its
    sender (``use_local``: the lane its send takes) puts the list out as it did then. The slot keeps what became of a
    sleep's start, for the next request's record (``transcript_prefix.attempt_prefix_fact``)."""
    kept, view, rows = None, None, []
    try:
        why = broken_by(ctx, state, sent[0] if sent else None, plan, mode=mode, route=route)
        if not why:
            record = state[LEASE_KEY]
            news = return_changes(sent[0], plan.core, _shortened(record["memory_facts"]), record["reports"])
            stated = {_digest(row.get("content")) for row in sent if row.get("role") == "user"} if added else set()
            view, rows = _as_sent(plan, mode, sent, record, *news), [
                *sent, *news, *(row for row in added if _digest(row.get("content")) not in stated)]
    except Exception:  # what cannot be compared counts as changed; the return itself goes on
        log.warning("A sleep's answered start could not be checked; this return captures it again", exc_info=True)
        why = "unreadable"
    sender = ((getattr(ctx, transcript_prefix.ROUTE_SENDS_ATTR, None) or {}).get(route) or {}).get("sender")
    if not why and (not (tried := trial(mode)).same or not sender  # the list goes out as its sender put it then
                    or transcript_prefix.sender_identity(ctx, route, tried.fitted.schemas, use_local) != sender):
        why = "tools"
    if not why:
        bound, held = bind(view, rows)
        if held != mode or len(rows) < len(sent) or any(  # a row the fit left as it was is the same object
                new is not old and transcript_prefix.message_digest(new) != transcript_prefix.message_digest(old)
                for new, old in zip(rows, sent)):
            why = "window"
        elif not _same_account(getattr(ctx, "_accumulated_usage", None), bound):
            why = "another_account"
        else:
            kept = bound, held, [*sent, *rows[len(sent):]]
            _count_from(ctx, state[LEASE_KEY])
    if why != "not_a_sleep":
        setattr(ctx, transcript_prefix.START_LEASE_ATTR, why or KEPT)
    return kept


def _count_from(ctx: Any, record: Mapping[str, Any]) -> None:
    """A capture notes on the work's context what later changes are told from, and no request carries this process's
    capture: the kept start takes back how far its view reaches (``return_facts``) and the skills' files as it first saw
    them (``skill_readiness``), of which this capture was a later look. The new loop's turn slot takes back where Claude
    Code's last answered request ended and the form its start has there (``claudexor_model_source``)."""
    from ouroboros.return_facts import REACH_KEY

    (first, changed), now = record["skills"], getattr(ctx, "_skill_digests_at_start", None) or {}
    setattr(ctx, REACH_KEY, record["reach"])
    if (slot := getattr(ctx, "model_turn_state", None)) is not None:
        slot.boundary, slot.layouts = record["boundary"] and tuple(record["boundary"]), dict(record["layouts"] or {})
    if first is not None:
        ctx._skill_digests_at_start = first
        ctx._skill_changes_observed = {*changed, *(name for name in first.keys() & now.keys() if first[name] != now[name])}


@dataclass(frozen=True)
class KeptStart(ContextFitProjection):
    """The answered start sent again, saying of itself what it said before the sleep: its receipt, the capture it was
    drawn from and that capture's measures. A view drawn later begins from ``own`` (``section_floor.own_view``).

    ``news``, its return's row, belongs to it as its system row does: whatever rebuilds a request composes it from a view
    and the rows that follow that view (``ContextFitProjection.rows_of``), so this start has the row wherever it comes
    back, and no other start has it."""

    drawn_from: str = ""
    memory_line: str = ""  # the memory part of its facts rows (``context_view_facts.memory_facts``)
    reports: Optional[dict] = None  # what it shows of the host's reports, as its record saved them (``_shown_reports``)
    own: Optional[ContextFitProjection] = None  # what this process captured and would have shown
    own_marks_at: Optional[int] = None  # and how far that capture had read the marks
    news: Optional[dict] = None  # its return's row (``return_changes``), bound to it
    after: str = ""  # the row that one was put after (``transcript_prefix.message_digest``)

    def rows_of(self, rows: Sequence[dict]) -> list[dict]:
        """With this start's own row among them. Where a view of another route had none, it goes back after the row it
        followed; where this start was patched in place (``recounted``), it stands for the one counted before."""
        from ouroboros.context_budget import START_BOUND_KEY

        own = self.news and self.news[START_BOUND_KEY]
        kept = [row for row in rows if row.get(START_BOUND_KEY) in (None, own)]
        if own is None or any(START_BOUND_KEY in row for row in kept):
            return kept
        at = [i for i, row in enumerate(rows) if START_BOUND_KEY in row] or [
            i + 1 for i, row in enumerate(rows) if transcript_prefix.message_digest(row) == self.after] or [len(rows)]
        return [*super().rows_of(rows[:at[-1]]), dict(self.news), *super().rows_of(rows[at[-1]:])]


def recounted(plan: Any, messages: list) -> Any:
    """``plan`` once the start it keeps was patched where it stands (``context_sections``: the works of now, for a refused
    size): the row that completes it is counted from it as it reads now and bound to it, in ``messages`` too. The works
    it shows were read after this return's capture, so the row tells nothing of them and says no more than it did."""
    from ouroboros.context_budget import START_BOUND_KEY
    from ouroboros.section_floor import kept_view

    name, kept = kept_view(plan)
    start = kept and kept.system_message()
    if kept is None or kept.news is None or transcript_prefix.message_digest(start) == kept.news[START_BOUND_KEY]:
        return plan
    try:
        [news] = return_changes(start, plan.core, _shortened(kept.memory_facts), kept.reports, ("live_works_present",))
    except Exception:  # what it says of this start stands, though some of it may repeat what the start says now
        log.warning("A kept start's return row could not be counted again", exc_info=True)
        news = {**kept.news, START_BOUND_KEY: transcript_prefix.message_digest(start)}
    kept = replace(kept, news=news)
    messages[1:] = kept.rows_of(messages[1:])
    return replace(plan, **{name: kept})


def _as_sent(plan: Any, mode: str, sent: Sequence[dict], record: Mapping[str, Any], news: Optional[dict] = None) -> Any:
    """``plan`` whose ``mode`` view is the sent start: its system row, its history data row, what is saved of them
    (``CARRIED``) and the row its return adds after them (``news``). The plan counts marks from the saved start's own
    boundary, so a change made meanwhile is told."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, PROGRAM_HISTORY_KIND
    from ouroboros.section_floor import RequiredBookPlacement

    history = next((row.get("content") for row in sent if row.get(HOST_CONTEXT_KIND_KEY) == PROGRAM_HISTORY_KIND), "")
    name = f"{mode}_projection" if mode != "nano" or plan.nano_projection is not None else "max_projection"
    own, placed = plan.projection(mode), record["book_placement"]
    projection = KeptStart(**{field.name: getattr(own, field.name) for field in fields(own)} | {
        "system_content_json": json.dumps(sent[0]["content"], ensure_ascii=False, sort_keys=True),
        "room_data": history if isinstance(history, str) else "",
        "book_placement": placed and RequiredBookPlacement(placed[0], tuple(placed[1]) if placed[1] else None),
        "assembly_witnesses": tuple(record["witnesses"]), "memory_facts": record["memory_facts"],
        "drawn_from": record["drawn_from"], "memory_line": record["memory_line"], "reports": record["reports"],
        "own": own, "own_marks_at": plan.core.memory_view_sequence,
        "news": news, "after": transcript_prefix.message_digest(sent[-1])})
    return replace(plan, core=replace(plan.core, memory_view_sequence=record["marks_at"]), **{name: projection})


def _same_account(usage: Any, plan: Any) -> bool:
    """Whether the last accepted request is this plan's own account's: the size anchor is kept by provider, model and
    the account that answered, and only for an answer whose input is known (``context_anchor``)."""
    from ouroboros.context_anchor import main_input_anchor

    anchor, last = main_input_anchor(usage, plan)[0], (usage or {}).get("_last_round_cache_usage") or {}
    return anchor is not None and anchor.round == last.get("round")
