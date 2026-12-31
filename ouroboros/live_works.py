"""One read-only present for new heads, derived from the independent-root roster.

Focus is the model's authored account of its work. It is deliberately distinct
from the web card's latest visible narration and never supplies routing authority.

``works`` holds one row per listed root: its id, title, room, state, ``started_at``,
open questions, waiting and hold facts, ``tails`` (what of it still runs) and focus.
``other_live_work`` is a sibling of ``works``, present only when not empty: ended
roots whose helpers or runs go on (``peer_roster.unlisted_live_work``, from queue and recorded task facts) and unlisted live place turns. It is never a row
field, and ``works`` can be empty while it lists running helpers.

The Runtime section's shorter form (``context_sections.runtime_host_section``) states each work as one line,
``work_line``; the late roster note leaves out what the request in view already says of them (``works_said``).
"""
from __future__ import annotations

import json
import pathlib
from collections import Counter


def work_bindings(root, ids):
    """Read the works' placements together. Keep a damaged binding distinct from an unbound task."""
    from ouroboros.projects_registry import binding_address
    from ouroboros.store_bindings import slim_rows

    keys = {tid: tid.strip() for tid in ids}
    try:
        rows = slim_rows(root, keys.values())
    except Exception as exc:
        return {}, dict.fromkeys(keys, type(exc).__name__)
    bound, gaps = {}, {}
    for tid, key in keys.items():
        if key not in rows:
            continue
        pid, chat = binding_address(rows[key])
        if pid:
            bound[tid] = {"chat_id": chat or None, "project_id": pid}
        if not chat:
            gaps[tid] = "ValueError"
    return bound, gaps


def name_work_rooms(root, rows, bound, gaps):
    """The move wins over the queue. Only then read the names, once, without dialogue activity."""
    from ouroboros.project_facts import sanitize_project_id
    from ouroboros.projects_registry import PROJECT_ACTIVE, list_reserved_projects

    by_project = {}
    for row in rows:
        tid = row["task_id"]
        row.update(bound.get(tid, {}))
        if tid in gaps:
            row.setdefault("unavailable", {})["project"] = gaps[tid]
            if tid not in bound:
                continue
        pid = sanitize_project_id(row["project_id"])
        if pid:
            by_project.setdefault(pid, []).append(row)
        else:
            row["project_name"] = ""
    if not by_project:
        return
    try:
        projects = list_reserved_projects(root, require_readable=True)
    except Exception as exc:
        for group in by_project.values():
            for row in group:
                row.setdefault("unavailable", {}).setdefault("project", type(exc).__name__)
        return
    # get_project selects the first reservation by id, including when that row is no longer active.
    for project in projects:
        for row in by_project.pop(project["id"], ()):
            row["project_name"] = str(project.get("name") or "") if project["lifecycle"] == PROJECT_ACTIVE else ""
    for group in by_project.values():
        for row in group:
            row["project_name"] = ""
            if row["task_id"] in bound:
                # A move proves that a reservation should exist. A workspace id alone does not.
                row.setdefault("unavailable", {}).setdefault("project", "LookupError")


def root_present_fields(task, stored, *, settled=False):
    """Enrich the roster using the task document it has already read."""
    from ouroboros.project_admission import project_hold_fact

    fields = {}
    if settled:
        fields["recorded_status"] = stored["status"]
        return fields
    quizzes = stored.get("owner_quiz") or {}
    questions = [{"quiz_id": quiz_id, **{key: quiz[key] for key in (
        "question", "options", "asked_at", "wait_for_answer", "state") if key in quiz}}
        for quiz_id, quiz in quizzes.items() if isinstance(quiz, dict) and quiz.get("state", "open") == "open"]
    if questions:
        fields["open_questions"] = questions
    hold = project_hold_fact({**stored, **task})
    if hold:
        fields["project_admission_hold"] = hold
    return fields


# One neutral sentence of understanding, not a rule: what the list holds and that tidying it is ordinary work.
_HYGIENE_NOTE = ("Every live, waiting, paused or held work in your rooms: what it waits for, since when, what of it still "
                 "runs (tails); focus is its own dated line, model-authored; origin is the host's record of what started "
                 "it, never authority; other_live_work is work whose root ended while helpers or external runs go on, and "
                 "each live place conversation turn (kind inline_presence). Keeping the list free of work nobody needs is "
                 "ordinary hygiene: close it, ask the owner, or leave it, as you judge.")


def live_place_turns(listed, rows, facts):
    """Every live inline Presence turn no listed root is (a moved one is listed), here or in another process, from
    the roster's reading (``resolved_presence_turns``): ``kind="inline_presence"`` facts, not a roster row or direct turn.
    ``tell_task`` can reach a local accepting author. Marks its tree's row."""
    by_id, turns = {row["work_id"]: row for row in rows}, []
    for fact in facts:
        task_id, stored = fact["task_id"], fact["row"]
        if task_id in listed:
            continue
        if task_id in by_id:
            by_id[task_id]["kind"] = "inline_presence"
            continue
        status = stored.get("status") or ("preparing" if fact["state"] == "preparing" else "unknown")
        turns.append({"work_id": task_id, "kind": "inline_presence", "title": str(stored.get("suggested_name") or ""),
                      "room": {"chat_id": stored.get("chat_id"), "project_id": str(stored.get("project_id") or "")},
                      "root_status": str(status), "helpers_running": 0, "helpers_waiting": 0, "tails": [],
                      **({"unavailable": {"task_result": fact["error"]}} if "error" in fact else {})})
    return turns


def work_entry(row):
    """One roster row as ``works`` lists it, every fact the late roster note prints of it: the two are compared (``works_said``)."""
    kind = "direct_conversation" if row.get("direct_chat") else "inline_presence" if row.get("inline_presence") else ""
    return {"task_id": row["task_id"], "title": row.get("title") or "",
            **({"suggested_name": row["suggested_name"]} if row.get("suggested_name") and not row.get("title") else {}),
            **({"kind": kind} if kind else {}),
            "room": {key: row.get(key) for key in ("chat_id", "project_id", "project_name")},
            "state": row["status"], "started_at": row.get("started_at"),
            "open_questions": row.get("open_questions") or [], "waiting": row.get("waiting") or [],
            **{key: row[key]
               for key in ("origin", "focus", "project_admission_hold", "lane_wait", "recorded_status", "tails", "unavailable",
                           "stop", "release", "refusal")
               if key in row}}


def live_works_present(root, *, exclude=""):
    """Project every host-listed root; stale/missing source observations stay explicit. A root's dated ``focus``
    stands once, whole (no second copy of its text and date beside it), and its ``stop`` is already closed by
    ``work_stop.stop_view`` in ``works`` and ``other_live_work`` alike."""
    from ouroboros.peer_roster import independent_roots

    roster = independent_roots(pathlib.Path(root))
    works = [work_entry(row) for row in roster["roots"] if row["task_id"] != exclude]
    from ouroboros.peer_roster import unlisted_live_work

    listed = {row["task_id"] for row in roster["roots"]}
    # Copies: ``live_place_turns`` marks a row, and the dicts the producer returned stay as it returned them.
    other = [dict(row) for row in unlisted_live_work(pathlib.Path(root), listed)]
    other += live_place_turns(listed | {exclude}, other, roster.get("presence_turns") or ())
    return {"works": works,
            "incomplete": roster["incomplete"] or any(row.get("unavailable") for row in other),
            **({"other_live_work": other} if other else {}), "note": _HYGIENE_NOTE,
            "queue_snapshot": roster["queue_snapshot"]}


_HANDLE_FIXED = {"kind": "task_source", "root": "artifact_store"}  # every retained focus source has these two values
# The shorter Runtime form states, once, how to read the lines that follow its JSON object.
WORKS_LINES_HEADING = "Running works (live_works_present.works), one line each"
WORKS_LINES_LEGEND = (": `- <task_id>` and its facts as key=JSON. chat, project_id and project_name are its room (an "
                      "empty project is left out), started its start; an absent open_questions or waiting is empty; "
                      "focus is its dated focus whole (focus_at its date); every other key stands as the row records it.")
# Said only while a listed work's line dates from a version that kept the source it named (``focus.normalize_focus``).
_SOURCE_LEGEND = (" focus_source is the reader an older focus names and focus_sha256 with focus_size what it answered then, "
                  "read with get_task_result(task_id=<task_id>, include_focus_source=True, "
                  "focus_source_sha256=<focus_sha256>).")
# Said only while a listed work is paused.
_PAUSE_LEGEND = (" pause, which waiting does not repeat, is what stops a work until a resume: by is who asked and why, "
                 "other_presses who else did (by null: named nobody; first: placed it), pause_since when by asked, paused_at "
                 "when it stopped; a number names the line `Pause <n>`, said once for the works that share it. live_roots reads "
                 "the rest: ids, host times, card labels, repeats, presses of an earlier Pause.")
# What a line leaves of a Pause: the host's own handles, which no tool takes, its stamp of the press beside the author's
# time, and the labels of my human's card, whose code is ``reason``. ``live_roots`` reads them with the rest of the row.
_PAUSE_LEAVES = ("fence_id", "generation", "request_id", "requested_at", "text", "ui_code")
_PAUSE_LINE = "Pause "


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _pause_once(facts):
    """A paused work's facts with its Pause said once. A row states one Pause in ``stop``, in its ``waiting`` row and in
    ``release``: ``pause`` holds what they say together, the same for every work stopped by one word, and ``pause_since``
    and ``paused_at`` the work's own times. ``other_presses`` keeps every other press of this Pause by its author, also one
    that named nobody, and marks the one that placed it: a mind must not take for its own a Pause that somebody else placed.
    An exact repeat, a press of an earlier Pause and ``_PAUSE_LEAVES`` leave. A refused resume and records that differ keep
    the row whole."""
    stop, waits = facts.get("stop") or {}, facts.get("waiting") or []
    held = next((wait for wait in waits if wait.get("kind") == "owner_pause"), None)
    if (not held or stop.get("cause") != "pause" or facts.get("refusal")
            or any(stop.get(key, value) != value for key, value in held.items() if key != "by")):
        return facts
    by, since, paused_at, fence = stop.get("by"), held.get("since"), stop.get("paused_at"), stop.get("fence_id")
    said = {key: value for key, value in sorted({**held, **stop}.items())
            if key not in (*_PAUSE_LEAVES, "kind", "cause", "since", "paused_at", "other_presses")}
    if by:
        said["by"] = {key: value for key, value in sorted(by.items()) if key != "at" or value != since}
    if others := [{"by": press.get("by"), **({"first": True} if press.get("request_id") == stop.get("request_id") else {})}
                  for press in stop.get("other_presses") or ()
                  if press.get("fence_id", fence) == fence and press.get("by") != by]:
        said["other_presses"] = others
    if paused_at and said.get("settlement") == "settled":  # ``paused_at`` says it; what still finishes stands in ``tails``
        del said["settlement"]
    kept = {key: value for key, value in facts.items() if key not in ("stop", "waiting", "release", "refusal")}
    waits = [wait for wait in waits if wait is not held]
    return {**kept, **({"waiting": waits} if waits else {}), "pause": said, **({"pause_since": since} if since else {}),
            **({"paused_at": paused_at} if paused_at else {})}


def work_line(work, pauses=None):
    """Every fact of one ``works`` entry on one line, the Runtime section's shorter form of it (owner 26.11.2026,
    D2: the last form the host chooses). Only what the legend restores leaves: the field names' JSON, the room's
    empty project, empty lists, the focus author (always this work: ``peer_roster._compact_root``) and its retained
    source's fixed kind and root and its path, which ``focus_source_sha256`` selects through the reader the legend
    names (the whole row stays in the retained full section), and what a row repeats of its Pause (``_pause_once``),
    which stands as its number where ``pauses`` ({its JSON: number}) has it. Unknown fields stay whole."""
    facts = dict(_pause_once(work))
    if pauses and "pause" in facts:
        facts["pause"] = pauses.get(_json(facts["pause"]), facts["pause"])
    task_id, room, focus = facts.pop("task_id"), facts.pop("room", None), facts.pop("focus", None)
    pairs = [(key, facts.pop(key)) for key in ("state", "title") if key in facts]
    if isinstance(room, dict) and set(room) == {"chat_id", "project_id", "project_name"}:
        pairs += [("chat", room["chat_id"])] + [(key, room[key]) for key in ("project_id", "project_name") if room[key] != ""]
    elif "room" in work:
        pairs.append(("room", room))
    pairs += [("started", facts.pop("started_at"))] if "started_at" in facts else []
    pairs += [(key, value) for key, value in facts.items() if not (key in ("open_questions", "waiting") and value == [])]
    if isinstance(focus, dict):
        focus = dict(focus)
        pairs += [(name, focus.pop(key)) for key, name in (("text", "focus"), ("authored_at", "focus_at"),
                                                           ("source_ref", "focus_source")) if key in focus]
        if focus.get("author_task_id") == task_id:
            focus.pop("author_task_id")
        handle = focus.get("source_handle")
        if (isinstance(handle, dict) and set(handle) == {*_HANDLE_FIXED, "path", "size", "sha256"}
                and all(handle[key] == value for key, value in _HANDLE_FIXED.items())):
            focus.pop("source_handle")
            pairs += [("focus_sha256", handle["sha256"]), ("focus_size", handle["size"])]
        pairs += [(f"focus_{key}", value) for key, value in focus.items()]
    elif "focus" in work:
        pairs.append(("focus", focus))
    return f"- {task_id} " + " ".join(f"{key}={_json(value)}" for key, value in pairs)


def works_lines(works):
    """The text after the shorter Runtime object: the legend once, each Pause that several works share once, then one line
    per work; nothing for none, or when an entry is not a work's row (the list then stays whole in the object)."""
    if not works or not all(isinstance(work, dict) and isinstance(work.get("task_id"), str) for work in works):
        return ""
    sourced = any(isinstance(work.get("focus"), dict) and "source_ref" in work["focus"] for work in works)
    said = Counter(_json(facts["pause"]) for facts in map(_pause_once, works) if "pause" in facts)
    pauses = {text: n for n, text in enumerate((text for text, count in said.items() if count > 1), 1)}
    lines = [f"{_PAUSE_LINE}{n}: {text}" for text, n in pauses.items()] + [work_line(work, pauses) for work in works]
    legend = WORKS_LINES_LEGEND + (_SOURCE_LEGEND if sourced else "") + (_PAUSE_LEGEND if said else "")
    return f"\n\n{WORKS_LINES_HEADING}{legend}\n" + "\n".join(lines)


def listed_works(text):
    """``works_lines`` read back from the text it opens: ``({task_id: {key: value}}, what follows)``; raises for another
    shape. A Pause reads the same whether its line holds it, names its number, or is an earlier version's, which said it
    twice: a work that returns after an update can still show such lines."""
    _before, block = text.split(f"\n\n{WORKS_LINES_HEADING}", 1)
    block, end, rest = block.partition("\n\n")
    works, pauses, decode = {}, {}, json.JSONDecoder().raw_decode
    for line in block.split("\n")[1:]:
        if line.startswith(_PAUSE_LINE):
            number, said = line[len(_PAUSE_LINE):].split(": ", 1)
            pauses[int(number)] = json.loads(said)
            continue
        _dash, task_id, pairs = line.split(" ", 2)
        facts, at = works.setdefault(task_id, {}), 0
        while at < len(pairs):
            key = pairs[at:pairs.index("=", at)]
            facts[key], stop = decode(pairs, at + len(key) + 1)
            at = stop + 1  # one space between two pairs
        if isinstance(facts.get("pause"), int):
            facts["pause"] = pauses.get(facts["pause"], facts["pause"])
    return {task_id: _pause_once(facts) for task_id, facts in works.items()}, end + rest


def head_works(messages):
    """The list of running works the head in view carries, as the mind reads it there: ``(its position, {task_id: facts},
    its observation's ``incomplete``)``, or None when no row in view holds a Runtime section that lists works. A block of
    another shape (a pasted or quoted fragment) is skipped, never read as the head's."""
    marker = "## Runtime context\n\n"
    for at, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        for text in [content] if isinstance(content, str) else [
                block.get("text") or "" for block in content or () if isinstance(block, dict)]:
            if marker not in text:
                continue
            try:
                runtime, end = json.JSONDecoder().raw_decode(text, text.rindex(marker) + len(marker))
            except ValueError:
                continue
            live = runtime.get("live_works_present") if isinstance(runtime, dict) else None
            works, incomplete = (live.get("works"), live.get("incomplete")) if isinstance(live, dict) else (None, None)
            if not isinstance(incomplete, bool):
                continue
            if isinstance(works, list) and all(isinstance(work, dict) and isinstance(work.get("task_id"), str)
                                               for work in works):
                return at, {work["task_id"]: _facts(work) for work in works}, incomplete
            if isinstance(works, str):
                try:
                    return at, listed_works(text[end:])[0], incomplete
                except (AttributeError, TypeError, ValueError):
                    continue
    return None


def _facts(work):
    return {key: value for key, value in work.items() if key != "task_id"}


def works_said(messages, rows):
    """What the request in view says of running works beside the roster's notes, by position: ``{at: ({task_id: whether it
    is stated there exactly as ``rows`` ({task_id: roster row}) has it now, None where it is said to be gone}, whether the
    list is incomplete, None where not said)}``. The head's list says it, and after a kept start its return's row, which
    names what reads otherwise than that list (``start_lease.return_changes``); {} without a list."""
    from ouroboros.start_lease import _by_id, patched, returned

    if (head := head_works(messages)) is None:
        return {}
    at, listed, incomplete = head

    def now(task_id, facts):
        if task_id not in rows:
            return False
        work = json.loads(_json(work_entry(rows[task_id])))
        return _by_id(facts) in (_by_id(_facts(work)), _by_id(listed_works(works_lines([work]))[0][task_id]))

    said = {at: ({task_id: now(task_id, facts) for task_id, facts in listed.items()}, incomplete)}
    for after, message in enumerate(messages):
        if live := returned(message).get("live_works_present"):
            works = dict.fromkeys(listed) if (works := live.get("works", {})) == [] else works  # []: none runs any more
            said[after] = ({task_id: None if change is None else now(task_id, patched(_by_id(listed.get(task_id)), change))
                            for task_id, change in works.items()}, live.get("incomplete"))
    return said


def context_present(env, task):
    """Capture at head construction, including queued heads with older ingress metadata."""
    root = task.get("budget_drive_root") or getattr(env, "budget_drive_root", None) or env.drive_root
    return live_works_present(root, exclude=str(task.get("id") or ""))


def compact_other_live_work(rows):
    """Count known foreign work; keep unknowns, holds and control facts whole.

    These are not the addressable independent roots. Their exact titles, rooms and
    run IDs remain in the retained runtime capture, before this form can be shown.
    """
    if not isinstance(rows, list):
        return rows
    statuses, tails, exceptions = Counter(), Counter(), []
    running = waiting = 0
    fields = {'work_id', 'title', 'room', 'root_status', 'helpers_running', 'helpers_waiting', 'tails'}
    tail_fields = {'kind', 'state', 'code', 'text', 'count', 'ids'}
    for row in rows:
        if (not isinstance(row, dict) or set(row) - fields or not row.get('work_id')
                or row.get('root_status') not in ('completed', 'failed', 'cancelled', 'running')
                or not isinstance(row.get('tails', []), list)
                or any(not isinstance(row.get(key, 0), int) for key in ('helpers_running', 'helpers_waiting'))):
            exceptions.append(row)
            continue
        statuses[row['root_status']] += 1
        running += row.get('helpers_running', 0)
        waiting += row.get('helpers_waiting', 0)
        unknown = []
        for tail in row.get('tails') or ():
            if (not isinstance(tail, dict) or set(tail) - tail_fields or tail.get('state') != 'live'
                    or tail.get('kind') not in ('helper', 'run', 'review')
                    or not isinstance(tail.get('count', 1), int)
                    or tail.get('code') not in ('delegated_running', 'helpers_running', 'review_work_finishing')):
                unknown.append(tail)
            else:
                tails[tail['code']] += tail.get('count', 1)
        if unknown:
            exceptions.append({'work_id': row['work_id'], 'root_status': row['root_status'], 'tails': unknown})
    return {'count': len(rows), 'counted_root_statuses': dict(statuses),
            'counted_helpers_running': running, 'counted_helpers_waiting': waiting,
            'confirmed_tails': dict(tails), 'unabridged': exceptions,
            'fact': 'Other live work is outside the independent-root roster; an ended root does not confirm its tails ended.',
            'details': 'retained full runtime section: live_works_present.other_live_work'}
