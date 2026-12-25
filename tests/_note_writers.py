"""Every kind of writer admitted by its own real door, then begun as a worker begins it: who a note says wrote it is read
from the records those doors leave, never from metadata a test composed (``ouroboros/note_signature.py``).

``desk`` is ``tests.test_sent_acts.desk``: one supervisor, its late bus, its queue and mailboxes.
"""
from __future__ import annotations

import hashlib
import pathlib
import time
from dataclasses import replace
from types import SimpleNamespace

from ouroboros import places
from ouroboros.presence_bindings import conversation_key
from ouroboros.presence_runner import PresenceTurnEvent, _build_task, capture_presence_event
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.tool_context import ToolContext
from ouroboros.utils import utc_now_iso

MINE = {"platform_actor_id": "11", "display_name": "Alex"}  # the account ``place`` confirms as my human's
KATE = {"platform_actor_id": "77", "display_name": "Kate"}
# What a worker copies from its admitted row into the live metadata (``agent._prepare_task_context``).
_LIVE = ("parent_task_id", "root_task_id", "delegation_role", "drive_root", "child_drive_root", "budget_drive_root",
         "origin_message_ref", "origin_message_text", "objective_author", "owner_corpus")


def quiet(monkeypatch):
    """The doors' settings and switches, without a provider: helpers may start, own time is on, no start list is built."""
    from ouroboros.tools import control
    from tests._helper_owner_words_shared import _api_row, _settings

    monkeypatch.setattr("ouroboros.presence_context._own_work_section", lambda *_a: "")
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    monkeypatch.setenv("TOTAL_BUDGET", "1000")
    for switch in ("autonomous_work_enabled", "own_time_enabled"):
        monkeypatch.setattr(f"supervisor.consciousness_carriers.{switch}", lambda *_a, **_k: True)


def begin(desk, task, *, drive=None):
    """The RUNNING record of an admitted row and the live context its tools see."""
    from ouroboros.agent import OuroborosAgent
    from ouroboros.consciousness_authority import apply_consciousness_authority
    from ouroboros.contracts.task_contract import attach_task_contract

    task, home = attach_task_contract(apply_consciousness_authority(task)), drive or desk.root
    agent = SimpleNamespace(env=SimpleNamespace(drive_root=home, budget_drive_root=None), _task_started_ts=time.time())
    assert OuroborosAgent._persist_running_record(agent, task) is True
    chat = task.get("chat_id")
    ctx = ToolContext(repo_dir=desk.root, drive_root=home, budget_drive_root=str(task.get("budget_drive_root") or ""), task_id=str(task["id"]),
                      current_chat_id=None if chat in (None, "") else int(chat), task_contract=task.get("task_contract") or {},
                      task_metadata={**(task.get("metadata") or {}), **{key: task[key] for key in _LIVE if task.get(key) not in (None, "")}},
                      is_direct_chat=bool(task.get("_is_direct_chat")), project_id=str(task.get("project_id") or ""),
                      event_queue=SimpleNamespace(put_nowait=desk.lane.append))
    ctx.task_depth, ctx._admission_author = int(task.get("depth") or 0), task.get("admission_author")
    ctx.task_attempt, ctx._active_builtin_tool_result = 1, None
    desk.running[ctx.task_id] = {"task": task, "attempt": 1}
    return ctx


def place(root, *, owner="11", label="Admin", provider="telegram", conversation="-100", connector="bridge"):
    made = places.connect_place(root, connector=connector, provider=provider, account_id="bot-1", conversation_id=conversation,
                                label=label, wakes=["mention", "any_message"])
    if owner:
        places.edit_place(root, made.place_id, "confirm_owner_account", author="owner", platform_actor_id=owner, account_id="bot-1")
    return made


def heard(root, actor, *, sid="e-1", provider="telegram", account="bot-1", conversation="-100", title="Admin chat", connector="bridge",
          text="hello", files=(), **message):
    """One event of a connected place as its room keeps it (``capture_presence_event``): ``(admission, event)``."""
    from ouroboros.presence_admission import admit_presence_turn

    event = PresenceTurnEvent(sid, provider, account, conversation, "", conversation_key(provider, account, conversation, ""), actor,
                              {"title": title, "chat_type": "supergroup"}, {"message_id": sid, "sent_at": utc_now_iso(), **message}, text,
                              facts=("mention",))
    admission = admit_presence_turn(drive_root=root, authenticated_transport_skill=connector, provider=provider, account_id=account,
                                    conversation_id=conversation)
    capture_presence_event(admission, event, drive_root=root, staged_files=files)
    return admission, event


def place_turn(desk, actor, **said):
    """The turn one captured event (``heard``) of a connected place opens (``_build_task``)."""
    admission, event = heard(desk.root, actor, **said)  # the room hears it first, as the door does
    allowed = replace(admission, allowance={"status": "available", "remaining_usd": 2})
    return begin(desk, _build_task(allowed, event, drive_root=desk.root, staged_files=()))


def _direct(desk, chat, text, metadata, author=None):
    from supervisor.worker_chat_lane import _seed_task, prepare_conversation_task

    return begin(desk, prepare_conversation_task(SimpleNamespace(), _seed_task(chat, text, None, None, metadata, author), desk.root))


def owner_turn(desk, chat=1, author=None, **metadata):
    """The turn the owner door opens in ``chat``: every message through it is stamped, a program's call too. ``author``:
    a program's note, which the door stamps with its author instead."""
    ref = {"chat_id": chat, "client_message_id": "c-1", "ts": "2026-12-24T10:00:00+00:00", "text_sha256": hashlib.sha256(b"Do it").hexdigest()}
    stamp = {} if author else {"work_kind": "owner", "origin_message_ref": ref, "origin_message_text": "Do it"}
    return _direct(desk, chat, "Do it", {"client_message_id": "c-1", **stamp, **metadata}, author)


def own_wake(desk):
    from ouroboros.consciousness_wake import wake_task_metadata

    return _direct(desk, 1, "[Wake-up · heartbeat]", wake_task_metadata("act", "heartbeat"))


def _admitted(desk, act):
    """The one row ``act`` puts in the queue once the supervisor caught up, taken from it."""
    before = {row["id"] for row in desk.pending}
    answer = act()
    desk.catch_up()
    [task] = [row for row in desk.pending if row["id"] not in before] or [answer]
    assert isinstance(task, dict), answer
    desk.pending.remove(task)
    return task


def started(desk, ctx, title="Homepage", **args):
    from ouroboros.tools.control_routing import _start_task

    if ctx.task_metadata.get("focus") and "destination" not in args:
        args["destination"] = "place"
    return begin(desk, _admitted(desk, lambda: _start_task(ctx, "Do the long work.", title=title, **args)))


def helper(desk, ctx):
    from ouroboros.tools.control_scheduling import _schedule_task

    task = _admitted(desk, lambda: _schedule_task(ctx, subagent_id="api-builder", objective="Check the stand", expected_output="A line",
                                                  memory_mode="empty"))
    return begin(desk, task, drive=pathlib.Path(task["drive_root"]))


def fired(desk, ctx, *, proved=True, editor=None):
    """A follow-up ``ctx`` set, fired by the real scheduler pass; ``proved=False``: a definition saved before proofs;
    ``editor``: another turn that rewrote its text before it fired."""
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from supervisor import queue
    from supervisor.queue_schedules import _write_scheduled_tasks, schedule_transaction

    def act():
        where = {"destination": "place"} if ctx.task_metadata.get("focus") else {}
        answer = _handle_schedule_followup(ctx, relation="independent", run_at="2000-01-01T00:00:00+00:00", objective="Check back on it", **where)
        assert answer.startswith("FOLLOWUP_SCHEDULED"), answer
        if not proved:
            with schedule_transaction(desk.root):
                data = queue.load_schedule_store(desk.root)
                for row in data["tasks"]:
                    row.pop("place_capture_sha256", None)
                _write_scheduled_tasks(data, desk.root)
        if editor:
            row = queue.load_schedule_store(desk.root)["tasks"][-1]
            changed = _manage_schedules(editor, action="update", schedule_id=row["id"], reason="clearer", objective="Check it once more")
            assert "SCHEDULE_UPDATED" in changed or "updated" in changed.lower(), changed
        queue.check_scheduled_tasks()
        return answer
    return begin(desk, _admitted(desk, act))


def continued(desk, ctx, press="press-0001-abcdef"):
    from supervisor.continuation_admission import admit_continuation

    def act():
        write_task_result(desk.root, ctx.task_id, "cancelled", result="interrupted",
                          cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
        desk.running.pop(ctx.task_id, None)
        outcome = admit_continuation(ctx.task_id, action_nonce=press)
        assert outcome["ok"], outcome
        return outcome
    return begin(desk, _admitted(desk, act))


def moved(desk, ctx, name="Homepage"):
    """``ctx``'s work bound to a new Project; returns that Project's chat."""
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(desk.root, name.lower(), name=name)
    bind_task_to_project(desk.root, ctx.task_id, project["id"], origin={"absent": "system"})
    assert load_task_result(desk.root, ctx.task_id)
    return int(project["chat_id"])
