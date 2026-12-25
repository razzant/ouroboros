"""Incremental card display facts of a task (the narration line, the tool count) in the task's own
card row (``store_task_cards``), never in the body and never activity authority.

The delivery seam records visible model narration; the loop publishes its existing tool-result
counter. Each is one row-only merge (count never down, newest line wins) that reads and writes no
body and moves no document signature; it waits at most the acquisition slice, so a worker loop or
the supervisor's delivery consumer never queues behind a long store hold for a display fact, and
a busy or refusing store keeps the previous card. The census reads the card from the hot row it
already reads. Old tasks without these facts keep an empty narration line. The display join
uses recorded titles and revisioned waits from the same captured result and queue actor.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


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


def record_narration(root, row):
    """Only an appended, explicitly model-authored progress row of visible speech supplies this line;
    the model's display reasoning (``reasoning``) stays in the card's details."""
    if row.get("narration") is not True or row.get("reasoning") is True:
        return
    text = str(row.get("content", row.get("text", "")) or "")
    # The worker's presentation prefix is removed by the room card as well.
    if text.startswith("💬"):
        text = text[1:].lstrip()
    if text.strip():
        _record(root, row.get("task_id"), {"last_line": text, "last_line_at": str(row.get("ts") or "")})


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
