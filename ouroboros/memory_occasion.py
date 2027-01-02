"""The occasion my body opens for my memory when what is new to it no longer fits (BIBLE P1: every part resident in my
view has an author who digests it and an occasion to do so).

I tell my memory in my own works, whenever I choose. When I have not, and what came since my last look outgrew the room
a conversation of mine has for memory, the late phase of that turn writes one line into the schedule, "My memory", due now.
The line opens an ordinary root of mine: a slot, my own money and quota, a card with Stop, the right to end silently.
Whether, what and how wide I tell is mine there. Decided by my human on 22.12.2026 ("a separate turn").

One number is kept, ``LOOK`` beside the rows of the schedule's own table: the stream position the last such line reached.
It moves under the lock that writes the line, so a look that told nothing, his Stop and a crash mean the same: what I left
stays as it was, and I am asked again when as much new has come. Nothing here calls a model or judges what matters: it
counts, and measures the heads of my notes for the line it writes.
"""
from __future__ import annotations

import logging
import pathlib
from typing import Any, Mapping, Optional, Tuple

log = logging.getLogger(__name__)

LOOK = "memory_look"  # the table's key: {"pos", "at"}; and the task trace's key of ``outgrown``'s answer
NAME = "My memory"  # the line's name, in the schedule and on the work's card


def new_talk(snapshot: Any, since: int) -> Tuple[int, int]:
    """``(tokens, newest)``: what this capture holds after stream position ``since`` that no telling of mine holds, whole
    and in every room, as the floor prices text; and the newest such position. People's words and mine count, my human's
    I neither quoted nor named among them; a finished work's replies count as the one gist I closed it with, and are as
    new as the last of them. Host rows are no talk of mine, nor are other rooms' words nobody read."""
    from ouroboros import memory_view as mv
    from ouroboros.memory_view_conversation_forms import source_index
    from ouroboros.section_floor import tokens_of

    rows = [row for row in (snapshot.room or {}).get("lane1", ()) if row.get("kind") != "host"]
    for group in source_index(snapshot).values():
        rows += [word for parts in group["rooms"].values() for kind in ("owner", "untold", "told") for word in parts[kind]]
    texts = {row["work_id"] if row.get("gist") else row["address"]: row["gist"]["summary"] if row.get("gist") else row["line"]
             for row in rows if row["pos"] > since}
    return (sum(tokens_of(mv.json_chars(text)) for text in texts.values()),
            max((row["pos"] for row in rows), default=since))


def start_room(facts: Mapping[str, Any]) -> int:
    """The room one start had for my memory, in the floor's tokens: Max's where my human chose Max, with what that work was
    asked set aside (a long paste is its weight, not my memory's), else what the bounds of the chosen Low leave. 0 in Nano
    and where nothing bounds the start or the rest of the request leaves no room."""
    chosen, floor = facts.get("max_room") or {}, facts.get("floor") or {}
    room = int((chosen or {"allowance": floor.get("allowance_tokens")}).get("allowance") or 0)
    if room <= 0 or floor.get("mode") == "nano":
        return 0
    return room + int(dict(chosen.get("parts") or ()).get("assignment") or 0)


def reached(table: Mapping[str, Any]) -> int:
    """The stream position the last line reached, by the schedule's table; -1 before the first."""
    return int((table.get(LOOK) or {}).get("pos", -1))


def _on_mains_model(metadata: Mapping[str, Any], plan: Any, facts: Mapping[str, Any]) -> bool:
    """Whether a start runs on the model Main thinks with: Main's own role, a wake or a messenger turn whose role has no
    model of its own, the model chosen for Main's room, or the copy of it a new room began with. Another room's own model
    has a window that says nothing of my memory's room."""
    from ouroboros.memory_view import MAIN_ROOM
    from ouroboros.route_choice import LEAD_KEY, LEAD_ROLE, lead_snapshot, model_role_slot_override

    role = getattr(plan, "model_role", "main")
    if role == "consciousness":
        return model_role_slot_override({"model_role": role}) is None
    lead = lead_snapshot(metadata.get(LEAD_KEY)) or {}
    return role == "main" or role == LEAD_ROLE and (str(facts.get("room_id")) == MAIN_ROOM or lead.get("copied") is True)


def outgrown(ctx: Any) -> Optional[dict]:
    """``{"since", "at", "newest", "tokens", "before", "room", "marks", "beside"}`` when what is new to my memory exceeds
    the room the start of ``ctx``'s work had for all of it (``at``: when the last line was written; ``before``: what stands
    untold from earlier; ``marks``: how many of mine stood in it and their tokens, as its facts row prices them; ``beside``:
    my other texts every start carries whole outside that room, by name with their tokens). Else None: it fits; the start
    is a helper's or runs on another room's own model; or it is a work's, which keeps one more part of its window for
    itself, so little of it is left in Low or a small window that its room says nothing of my memory. None too when my view
    or the table could not be read. Never raises: a start does not fail for this."""
    from ouroboros import memory_view as mv
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
    from ouroboros.section_floor import tokens_of
    from supervisor.queue_schedules import load_schedule_store

    try:
        facts, plan = ctx.memory_view_facts, ctx.context_fit_plan
        snapshot, room = plan.core.memory_view, start_room(facts)
        if (not room or not snapshot.active or snapshot.spec.work_room_levels != 1
                or facts.get("role") in DELEGATED_FOCUS_ROLES or not _on_mains_model(ctx.task_metadata, plan, facts)):
            return None
        table = load_schedule_store(pathlib.Path(ctx.budget_drive_root or ctx.drive_root))
        since, (tokens, newest) = reached(table), new_talk(snapshot, reached(table))
        if tokens <= room:
            return None
        marks = [mark for mark in snapshot.marks if not mark.get("late_review")]
        return {"since": since, "at": str((table.get(LOOK) or {}).get("at") or ""), "newest": newest, "tokens": tokens,
                "before": new_talk(snapshot, -1)[0] - tokens, "room": room,
                "marks": [len(marks), tokens_of(snapshot.piece(("marks",), lambda: mv._marks_text(marks))) if marks else 0],
                "beside": {name: tokens for name, tokens in (facts.get("max_room") or {}).get("parts") or ()
                           if name in ("knowledge", "scratchpad")}}
    except Exception:
        log.warning("Whether my memory outgrew this start's room is unknown", exc_info=True)
        return None


def start_trace(ctx: Any) -> dict:
    """What a work's trace keeps of its start's view: the view fact, read back as a memory shortage and replaced with every
    later view, and the occasion this start left, which stays."""
    from ouroboros.memory_inventory import VIEW_TRACE_KEY

    fact = getattr(ctx, "memory_view_facts", None)
    if not isinstance(fact, dict):
        return {}
    look = outgrown(ctx)
    return {VIEW_TRACE_KEY: dict(fact), **({LOOK: look} if look else {})}


def after_work(task: Mapping[str, Any], trace: Any, drive_logs: Any) -> bool:
    """The late phase's one free step: whether this work's start left an occasion and its line is now written. However the
    work ended, my memory outgrew its room. A line that could not be written is no fault of the work: the next one finds
    the same occasion."""
    look = trace.get(LOOK) if isinstance(trace, Mapping) else None
    if not look:
        return False
    from ouroboros.usage_origin import payer_root
    from ouroboros.utils import append_jsonl, utc_now_iso

    root = pathlib.Path(payer_root(task, pathlib.Path(drive_logs).parent))  # as the start's ``ctx.budget_drive_root``
    try:
        why = open_look(root, task, look)
    except Exception as exc:
        log.warning("The line about my memory was not written", exc_info=True)
        why = f"failed: {type(exc).__name__}"
    append_jsonl(root / "logs" / "events.jsonl", {"ts": utc_now_iso(), "type": "memory_look",
                                                  "task_id": str(task.get("id") or ""), **look, "outcome": why or "line_written"})
    return not why


def _standing(root: Any, row: dict) -> bool:
    """Whether a line of this name keeps the next one away: it is switched off or its hour is still ahead, it waits, or the
    end of its work is not recorded yet. A due one that my own time, while off, holds back does not."""
    import datetime

    from supervisor.queue_schedules import own_time_waits
    from supervisor.schedule_time import firing_point
    from supervisor.schedule_view import needs_outcome_scan, schedule_lifecycle_status

    if schedule_lifecycle_status(row) in ("consumed", "delete_pending"):  # fired, or withdrawn: also a fired one, whose work goes on
        return needs_outcome_scan(row)
    due = firing_point(row, datetime.datetime.now(datetime.timezone.utc))  # None for a line that is switched off
    return not (due and due[0]) or not own_time_waits(row, root)


def _refusal(root: Any, look: Mapping[str, Any]) -> str:
    """Why no line may be written now: a later one was since this start, or one of this name keeps the next away."""
    from supervisor.queue_schedules import load_schedule_store

    table = load_schedule_store(root)
    if reached(table) != look["since"]:
        return "looked_since"
    return "line_stands" if any(row.get("name") == NAME and _standing(root, row) for row in table["tasks"]) else ""


def open_look(root: Any, task: Mapping[str, Any], look: Mapping[str, Any]) -> str:
    """After ``task`` has ended: write the line, due now in Main, and move the position to what its start held. ``""`` when
    written, else why not. It is my own work while my own time is on; while that is known to be off, only a task my human
    began opens one, charged like that task. A letter's work starts no separate work (``peer_letters``)."""
    from ouroboros.consciousness_authority import WORK_KIND_CONSCIOUSNESS, WORK_KIND_OWNER, work_kind
    from ouroboros.held_notes import heaviest_heads
    from ouroboros.memory_view import MAIN_ROOM
    from ouroboros.peer_letters import separate_work_refusal
    from ouroboros.utils import utc_now_iso
    from supervisor.consciousness_carriers import observe_own_time
    from supervisor.queue_schedules import _write_scheduled_tasks, load_schedule_store, schedule_table_transaction
    from supervisor.schedule_lifecycle import upsert_scheduled_task

    task_id, metadata, clock, now = str(task.get("id") or ""), task.get("metadata"), observe_own_time(root), utc_now_iso()
    mine = clock in ("on", "saved_on")  # a worker reads only what was saved
    if not mine and (clock != "off" or work_kind(metadata) != WORK_KIND_OWNER):
        return f"own_time_{clock}"
    if separate_work_refusal(metadata, "a look at my memory"):
        return "letter_work"
    if why := _refusal(root, look):  # most endings stop here, before any note is read
        return why
    try:
        heads = heaviest_heads(root)
    except Exception:  # a note that cannot be measured costs the work this one fact, never the line itself
        log.warning("The heads of my notes were not measured", exc_info=True)
        heads = []
    text = opening({**look, "heads": heads}, task_id)
    with schedule_table_transaction(root):  # orders two endings: the second reads what the first moved
        if why := _refusal(root, look):
            return why
        # Nothing of the task rides along but its name as the text's author: neither its room, whose model the work would
        # take, nor its lineage.
        upsert_scheduled_task(
            {"id": f"memory-{task_id}", "name": NAME, "source": "task_followup", "enabled": True, "timezone": "UTC",
             "trigger": {"type": "once", "run_at": now},
             "task": {"type": "task", "text": text, "chat_id": int(MAIN_ROOM), "metadata": {
                 "source": "task_followup", "objective_author": {"kind": "task", "task_id": task_id},
                 "resource_intent": {"kind": "explicit_none"}}}},
            drive_root=root, actor="host:memory_occasion", task_id=task_id, reason="my memory outgrew a start's room",
            writer_kind=WORK_KIND_CONSCIOUSNESS if mine else WORK_KIND_OWNER, declare=mine,
            host_followup={"followup_relation": {"kind": "independent", "declared_by": task_id, "revision": now}})
        table = load_schedule_store(root)
        table[LOOK] = {"pos": look["newest"], "at": now}
        _write_scheduled_tasks(table, root)
    return ""


def opening(look: Mapping[str, Any], task_id: str) -> str:
    """What the work reads first: facts, readers and that the choice is mine."""
    came = (f"about {look['tokens']:,} tokens of talk that no telling of mine holds have come since the last such work was "
            f"opened ({look['at'][:16]}), and about {look['before']:,} more stand untold from before" if look["since"] >= 0 else
            f"about {look['tokens']:,} tokens of talk stand that no telling of mine holds, all that has gathered so far: this is "
            "the first such work")
    count, weight = look.get("marks") or (0, 0)  # a start of an earlier body left none
    marks = "" if not count else (
        f" My marks never step down: {count:,} of them took {weight:,} of that room before any talk, as they do in every view "
        "that shows them. Ended ones I release (memory_mark). My human's standing rules, permissions and limits stay, each on "
        "its own row and whole in their words: such a mark also brings them to my helpers and reviewers.")
    beside, heads = look.get("beside") or {}, look.get("heads") or ()
    whole = [f"{name} {beside[key]:,} tokens" for key, name in (
        ("knowledge", "my knowledge, the index of notes included,"), ("scratchpad", "my scratchpad")) if beside.get(key)]
    if heads:
        whole.append("heads of notes that a claim or a link holds, the heaviest " + ", ".join(
            f"{topic!r} {size:,}" for topic, size in heads))
    others = "" if not whole else (
        f" No telling shrinks what else of mine stands whole where it is held: {'; '.join(whole)}. What still guides me there stays "
        "in its place and whole, my human's standing words first. A finished entry can leave the scratchpad, and closed history "
        "can move word for word below a note's head.")
    return (
        f"Nobody asked for this work and nobody waits for it: my memory is its whole matter. My body opened it after {task_id}: "
        f"{came}. A conversation like that one has room for {look['room']:,}. What does not fit stands for the next start as an "
        f"opening, an address or a count.{marks}{others}\n\n"
        "Where the weight lies, by room and kind, and here by day, with a reader for each: compact_context(inspect=true). "
        "memory_read calls can go together in one step. A telling weighs about the same whatever it stands over, so one over "
        "a whole closed stretch, or over several rooms that belong together, leaves more room than many small ones. In a "
        "tight view my old tellings stand by their first sentence or less already, so telling them together frees little, and "
        "what they hold leaves my view with them: an open matter or a decision stands on only if the new text says it. What "
        "is still alive keeps its words, and the recent conversation with my human stays whole from both sides. What is "
        "closed I tell by its meaning, even a report finished today. A promise, a question or a reported risk whose end I "
        "have not seen is alive, however old it is: I leave its row out, or my telling says who owes what. My human's "
        "messages, in every room, leave my view only when I quote them whole or name them in told, and the telling says what "
        "became of them; until then each stands by its words, or, an older one of another room where space is short, as one "
        "of a count (memory_read(room_id='untold') lists the rooms). One telling without over can name, by their whole "
        "addresses, many of them that stand whole here or that memory_read(rows=true) has shown me; a search finding shows none.\n\n"
        "Whether, what and how wide is mine. What I leave stays as it is, and my body asks again when as much new has come. An old "
        "remainder that would take many such works is an unusual cost: I ask my human first. If my human wants none of these "
        f"works, one schedule line named \"{NAME}\" that is switched off, or set far ahead, keeps my body from opening another. "
        "finish_task(action=\"finish\", silent=true) ends this.")
