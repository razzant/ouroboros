"""Owner Batch4 (6B): the model's own warm/cold sleep, through its REAL consumers.

``await_messages`` (its default in-slot wait untouched), the owner-wait park
loops, the execution clocks, the supervisor park/grant, the cold park at the
round boundary, the sleep-wake policy with its vetoes, and the Restart/Panic
holds are driven directly.
"""

from __future__ import annotations

import datetime
import json
import time
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _fast_hold, _install_queue, _loop_ctx, _quiet_external


def _ctx(tmp_path, task_id="sleeper", *, root="sleeper"):
    from ouroboros.model_wait import TaskModelWait

    ctx = SimpleNamespace(task_id=task_id, root_task_id=root, drive_root=tmp_path, budget_drive_root=tmp_path,
                          task_attempt=1, _loop_mailbox_seen_ids=set(), task_metadata={},
                          owner_wait_callback=lambda *_a, **_k: "unknown", pending_events=[],
                          event_queue=SimpleNamespace(put=lambda _e: None), current_chat_id=0,
                          _budget_paused_sec=0.0)
    ctx.model_wait_context = TaskModelWait(task={"id": task_id, "root_task_id": root,
                                                 "budget_drive_root": str(tmp_path)},
                                           drive_root=tmp_path, event_queue=None, worker_slot_held=False)
    ctx.model_wait_context.tool_context = ctx
    return ctx


def _result(tmp_path, task_id, status="running", **fields):
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, task_id, status, chat_id=0, **fields)


def _mail(tmp_path, task_id, text, *, sender="", kind="task_message", msg_id=None):
    from ouroboros.owner_mailbox import write_owner_message

    assert write_owner_message(tmp_path, text, task_id, msg_id=msg_id or f"m-{time.time_ns()}", kind=kind)
    if sender:  # write_owner_message has no sender field: stamp it as the task-message writers do
        from ouroboros.owner_mailbox import _mailbox_path

        path = _mailbox_path(tmp_path, task_id)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[-1]["source_task_id"] = sender
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _await_tool(ctx, **args):
    """The registered tool through the executor's public dispatch (``ToolRegistry.execute``), whose
    guards read the ``repo_dir`` every ``ToolContext`` carries."""
    from ouroboros.tools.registry import ToolRegistry

    ctx.repo_dir = getattr(ctx, "repo_dir", None) or ctx.drive_root
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    return registry.execute("await_messages", args)


def test_an_unnamed_mode_sleeps_and_a_named_in_slot_wait_is_unchanged(tmp_path):
    """Owner Q2=A: with no mode named, an omitted or positive timeout_sec or a selector sleeps; a named
    in_slot and a zero window hold the slot as before, and in_slot never takes a selector."""
    from ouroboros.tools.control_task_results import _await_messages

    _result(tmp_path, "peer")
    ctx = _ctx(tmp_path)
    out = json.loads(_await_messages(ctx, 1, mode="in_slot"))
    assert out["reason"] == "timeout" and out["slot"] == "held"
    assert json.loads(_await_messages(ctx, 0))["slot"] == "held", "a zero window is a peek in the slot"
    refused = _await_messages(ctx, 1, mode="in_slot", senders=["peer"])
    assert "in_slot takes only timeout_sec" in refused and not getattr(ctx, "_model_sleep", None)
    armed = json.loads(_await_messages(ctx, 30))
    assert armed["reason"] == "sleep_armed" and ctx._model_sleep["wake_at"] and ctx._model_sleep["any_mail"]
    assert ctx._model_sleep["mode"] == armed["mode"] in {"cold", "warm"}
    ctx._model_sleep, ctx._owner_wait_requested = None, ""
    assert json.loads(_await_messages(ctx, senders=["peer"]))["reason"] == "sleep_armed"  # an older call's list
    assert ctx._model_sleep["tasks"] == ["peer"] and "senders" not in ctx._model_sleep and not ctx._model_sleep["any_mail"]
    ctx._model_sleep, ctx._owner_wait_requested = None, ""
    bare = json.loads(_await_messages(ctx))
    assert bare["reason"] == "sleep_armed" and ctx._model_sleep["any_mail"] and not ctx._model_sleep["wake_at"]
    from ouroboros.model_sleep import wake_reason

    assert not wake_reason(ctx, ctx._model_sleep)
    _mail(tmp_path, ctx.task_id, "from an unselected peer", sender="peer")
    assert wake_reason(ctx, ctx._model_sleep)
    presence = _ctx(tmp_path, task_id="presence")
    presence.owner_wait_callback = None
    assert json.loads(_await_messages(presence))["slot"] == "held"
    assert not getattr(presence, "_model_sleep", None)


def test_timeout_sec_is_the_wake_time_of_any_sleep_and_an_explicit_time_still_outranks_it(tmp_path):
    """#3332: timeout_sec is a sleep's wake time whether the mode is omitted or named warm/cold, beside
    the selected sources. An explicit wake_after_sec/wake_at still outranks it, a zero or omitted one arms
    no time (events only), and a negative or non-integer one is refused as an unnamed sleep refuses it."""
    _result(tmp_path, "sleeper")
    _result(tmp_path, "child")
    ctx = _ctx(tmp_path)

    def arm(**args):
        ctx._model_sleep, ctx._owner_wait_requested, ctx._owner_wait_deadline_at = None, "", ""
        out = _await_tool(ctx, **args)
        assert '"reason": "sleep_armed"' in out, (args, out)
        assert ctx._model_sleep["mode"] == args.get("mode", ctx._model_sleep["mode"]), (args, out)
        return ctx._model_sleep

    for mode in ({}, {"mode": "warm"}, {"mode": "cold"}):
        before = datetime.datetime.now(datetime.timezone.utc)
        sleep = arm(timeout_sec=60, tasks=["child"], **mode)
        after = datetime.datetime.now(datetime.timezone.utc)
        assert sleep["wake_at"] and ctx._owner_wait_deadline_at == sleep["wake_at"], mode
        wake = datetime.datetime.fromisoformat(sleep["wake_at"])
        assert before + datetime.timedelta(seconds=60) <= wake <= after + datetime.timedelta(seconds=60)
        assert sleep["tasks"] == ["child"] and sleep["any_mail"] is False
    later = "2099-01-01T00:00:00+00:00"
    assert arm(mode="warm", timeout_sec=60, wake_at=later)["wake_at"] == later
    soon = datetime.datetime.fromisoformat(arm(mode="cold", timeout_sec=3600, wake_after_sec=5)["wake_at"])
    assert soon <= datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=5)
    assert arm(mode="warm")["wake_at"] == arm(mode="cold", timeout_sec=0)["wake_at"] == ""
    for mode in ({}, {"mode": "warm"}, {"mode": "cold"}):
        for bad in (-5, "soon"):
            ctx._model_sleep = None
            refused = _await_tool(ctx, timeout_sec=bad, **mode)
            assert refused.startswith("⚠️ TOOL_ARG_ERROR (await_messages)") and not ctx._model_sleep, refused


def test_a_warm_sleeps_arming_answer_says_what_its_process_holds_and_a_cold_one_says_none(tmp_path, monkeypatch):
    """A warm sleep keeps its process: its arming answer carries that process's measured size under the name of its
    measure, with no advice. A cold sleep releases the process and says none; so does a turn on a thread of the server,
    whose process is not its own. Where no size is observed none is said, a lifetime peak is never told as the size
    then, and a reading that fails or answers no number never refuses the sleep."""
    from ouroboros import update_generation_facts

    _result(tmp_path, "sleeper")
    ctx = _ctx(tmp_path)

    def arm(mode):
        ctx._model_sleep, ctx._owner_wait_requested, ctx._owner_wait_deadline_at = None, "", ""
        return json.loads(_await_tool(ctx, mode=mode, timeout_sec=60))

    for measure, words in (("footprint", "physical footprint at arming"), ("current", "resident size at arming"),
                           ("peak", "its lifetime peak: the size at arming is not observed here")):
        monkeypatch.setattr(update_generation_facts, "_rss", lambda measure=measure: (300 * 2 ** 20, measure))
        warm, cold = arm("warm"), arm("cold")
        assert warm["reason"] == cold["reason"] == "sleep_armed" and (warm["mode"], cold["mode"]) == ("warm", "cold")
        assert warm["process_memory"] == f"300 MiB ({words})" and "process_memory" not in cold
    ctx.task_metadata = {"_execution_owner": {"kind": "direct", "lane": "conversation", "executor": "inline_degraded"}}
    assert "process_memory" not in arm("warm"), "the server's size is not this turn's"
    ctx.task_metadata = {"_execution_owner": {"kind": "direct", "lane": "conversation", "executor": "worker"}}
    assert arm("warm")["process_memory"].startswith("300 MiB"), "a turn its own worker carries says its size"
    ctx.task_metadata = {}
    for unobserved in ((None, "unobserved"), (1, "a measure nothing names"), ("no number", "current")):
        monkeypatch.setattr(update_generation_facts, "_rss", lambda sample=unobserved: sample)
        failed = arm("warm")
        assert failed["reason"] == "sleep_armed" and "process_memory" not in failed, unobserved
    monkeypatch.setattr(update_generation_facts, "_rss", lambda: 1 / 0)
    failed = arm("warm")
    assert failed["reason"] == "sleep_armed" and "process_memory" not in failed, "a sleep is never refused for it"


def test_selectors_are_validated_and_a_ready_source_answers_at_once(tmp_path):
    from ouroboros import model_sleep
    from ouroboros.tools.control_task_results import _await_messages

    _result(tmp_path, "sleeper")
    _result(tmp_path, "peer-a")
    _result(tmp_path, "child-1")
    ctx = _ctx(tmp_path)
    assert "task ghost is unknown" in _await_messages(ctx, mode="warm", tasks=["ghost"])
    assert "not delegated runs of this task" in _await_messages(ctx, mode="warm", runs=["run-x"])
    assert "not both" in _await_messages(ctx, mode="warm", wake_at="2099-01-01T00:00:00+00:00", wake_after_sec=5)
    chosen = model_sleep.selectors(ctx, senders=["peer-a"], wake_after_sec=60)
    assert chosen["any_mail"] is False and chosen["wake_at"]
    # Already-terminal selected task with nothing else to wait on: answered at once, told, nothing armed.
    _result(tmp_path, "child-1", "completed")
    ready = json.loads(_await_messages(ctx, mode="warm", tasks=["child-1"]))
    assert ready == {"reason": "ready", "woke_by": "task:child-1:completed", "slept": False, "mode": "warm",
                     "ended": [{"task_id": "child-1", "status": "completed"}]}
    assert not getattr(ctx, "_model_sleep", None)
    # A passed wake time and pending owner words also answer at once.
    past = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=5)).isoformat()
    assert json.loads(_await_messages(ctx, mode="warm", wake_at=past))["woke_by"] == "timeout"
    _mail(tmp_path, "sleeper", "please stop and summarise", kind="owner_text")
    assert json.loads(_await_messages(ctx, mode="warm", senders=["peer-a"]))["woke_by"] == "owner_text"


def test_a_warm_sleep_wakes_only_on_its_selected_source_and_never_loses_one_landing_before_the_park(tmp_path):
    """Check → install → recheck: selected mail written after the tool's check but
    before the park wakes the very first poll; unselected mail never wakes it."""
    from ouroboros.owner_wait import checkpoint_owner_wait, direct_owner_wait
    from ouroboros.tools.control_task_results import _await_messages

    _result(tmp_path, "sleeper")
    _result(tmp_path, "peer-a")
    _result(tmp_path, "peer-b")
    ctx = _ctx(tmp_path)
    armed = json.loads(_await_messages(ctx, mode="warm", senders=["peer-a"]))
    assert armed["reason"] == "sleep_armed" and ctx._owner_wait_requested.startswith("sleep:")
    checkpoint = checkpoint_owner_wait(ctx, [{"role": "user", "content": "x"}], {}, {}, 1, [], set())
    assert checkpoint["reason"] == "sleep" and checkpoint["quiz_id"] == ""
    assert checkpoint["sleep"]["tasks"] == ["peer-a"]
    _mail(tmp_path, "sleeper", "noise", sender="peer-b")          # unselected: stays unread, no wake
    _mail(tmp_path, "sleeper", "tests done", sender="peer-a")     # lands before the park
    assert direct_owner_wait(ctx, checkpoint) == "mail:peer-a"
    from ouroboros.owner_mailbox import OwnerMailboxPeek

    assert OwnerMailboxPeek().pending(tmp_path, "sleeper", set(), 1), "nothing was acknowledged by the wake"


def test_one_list_a_named_tasks_letter_end_or_host_notice_wakes_and_an_unnamed_tasks_letter_waits(tmp_path):
    """#4536: a sleep names a task once, in ``tasks``: its letter, its end or the host's notice about it wakes the
    sleep, and a letter from a task it did not name stays unread (owner 6B). An older call's ``senders`` is read into
    the same list, each id checked once; an old saved row that named a task only as a sender now wakes on its end too."""
    from ouroboros import model_sleep
    from ouroboros.owner_mailbox import write_task_message
    from ouroboros.tools.control_task_results import _await_messages

    for task_id in ("sleeper", "named", "other"):
        _result(tmp_path, task_id)
    ctx = _ctx(tmp_path)
    assert "tasks: task ghost is unknown" in _await_messages(ctx, mode="warm", senders=["ghost"])
    armed = json.loads(_await_tool(ctx, mode="warm", tasks=["named"], senders=["named"]))  # the real registry path
    sleep = ctx._model_sleep
    assert armed["reason"] == "sleep_armed" and (sleep["tasks"], sleep["any_mail"]) == (["named"], False)
    assert "senders" not in sleep and "ended" not in armed and armed["senders"].startswith("read as tasks")
    old = {"mode": "warm", "senders": ["named"], "any_mail": False}  # saved before one list
    _mail(tmp_path, "sleeper", "noise", sender="other")
    write_task_message(tmp_path, "the host's word about it", "sleeper", source_task_id="named", provenance="system")
    assert model_sleep.wake_reason(ctx, sleep) == model_sleep.wake_reason(ctx, old) == "", "only its own letter wakes"
    _mail(tmp_path, "sleeper", "news", sender="named")
    assert model_sleep.wake_reason(ctx, sleep) == model_sleep.wake_reason(ctx, old) == "mail:named"
    noticed, ended = _ctx(tmp_path, task_id="noticed"), _ctx(tmp_path, task_id="ended")
    write_task_message(tmp_path, "a subtask is silent", "noticed", source_task_id="sub", provenance="system",
                       work_attention={"kind": "silence", "task_id": "sub", "episode_id": "e1",
                                       "waiting_for_task_id": "named"})
    for row in (sleep, old):
        assert model_sleep.wake_reason(noticed, row) == "work_attention:sub"
        assert model_sleep.wake_reason(ended, row) == ""
    _result(tmp_path, "named", "completed")
    for row in (sleep, old):
        assert model_sleep.wake_reason(ended, row) == "task:named:completed", row


def test_a_named_task_already_ended_is_told_and_the_sleep_arms_on_what_can_still_happen(tmp_path):
    """#4536, the council's amendment: arming tells a named task that already ended (id and status) and leaves it out
    of the saved sleep, which arms on what can still happen; with nothing else named left (a wake time beside them is
    only a net) its end answers at once, as before. Its unread letter still answers at once. A native task wait keeps
    its own all/any rule."""
    from ouroboros import model_sleep
    from ouroboros.tools.control_task_results import _await_messages

    for task_id, status in (("sleeper", "running"), ("done", "completed"), ("lost", "failed"), ("live", "running"),
                            ("still", "running")):
        _result(tmp_path, task_id, status)
    ctx = _ctx(tmp_path)
    told = [{"task_id": "done", "status": "completed"}, {"task_id": "lost", "status": "failed"}]

    def arm(**selected):
        ctx._model_sleep, ctx._owner_wait_requested = None, ""
        return json.loads(_await_messages(ctx, mode="warm", **selected))

    armed = arm(tasks=["done", "live", "lost"])
    assert armed["reason"] == "sleep_armed" and armed["ended"] == told and "read their results" in armed["note"]
    assert ctx._model_sleep["tasks"] == ["live"] and ctx._model_sleep["any_mail"] is False
    assert model_sleep.wake_reason(ctx, ctx._model_sleep) == "", "an end it was told never wakes the sleep"
    _result(tmp_path, "live", "completed")
    assert model_sleep.wake_reason(ctx, ctx._model_sleep) == "task:live:completed", "an end while asleep wakes it"
    timed = arm(tasks=["done"], wake_after_sec=600)  # a clock beside the named tasks is a net, not something left
    assert timed == {"reason": "ready", "woke_by": "task:done:completed", "slept": False, "mode": "warm",
                     "ended": told[:1]} and not ctx._model_sleep
    timed = arm(tasks=["done", "still"], wake_after_sec=600)
    assert timed["reason"] == "sleep_armed" and timed["ended"] == told[:1]
    assert ctx._model_sleep["tasks"] == ["still"] and ctx._model_sleep["wake_at"] and not ctx._model_sleep["any_mail"]
    assert arm(tasks=["done", "lost"]) == {"reason": "ready", "woke_by": "task:done:completed", "slept": False,
                                           "mode": "warm", "ended": told}, "nothing left: the end answers at once"
    assert not ctx._model_sleep
    _mail(tmp_path, "sleeper", "last words", sender="done")
    lettered = arm(tasks=["done", "still"])
    assert (lettered["reason"], lettered["woke_by"], lettered["ended"]) == ("ready", "mail:done", told[:1])
    waiter = _ctx(tmp_path, task_id="waiter")  # an empty mailbox: a task wait wakes on any mail
    native = {"tasks": ["lost", "still"], "any_mail": True, "task_wait": {"mode": "all_terminal", "task_ids": []}}
    armed = model_sleep.request_sleep(waiter, native, model_sleep.MODE_WARM)
    assert armed["reason"] == "sleep_armed" and "ended" not in armed and waiter._model_sleep["tasks"] == ["lost", "still"]


def test_every_named_task_ended_by_its_effective_result_answers_at_once_while_its_index_says_it_runs(tmp_path):
    """#4536: when every named task has ended, the effective result that said so answers the sleep at once, also while
    the indexed status still reads the canonical row (a child's settled replica over a row that says it runs): an answer
    never lists a task as ended while the sleep it arms still waits on it (Astra B8, Fable F6)."""
    from ouroboros.tools.control_task_results import _await_messages

    child_drive = tmp_path / "state" / "headless_tasks" / "forked" / "data"
    child_drive.mkdir(parents=True)
    _result(tmp_path, "sleeper")
    _result(tmp_path, "forked", "running", child_drive_root=str(child_drive))
    _result(child_drive, "forked", "completed", result="settled in its own drive")
    ctx = _ctx(tmp_path)
    answer = json.loads(_await_messages(ctx, mode="warm", tasks=["forked"]))
    assert answer == {"reason": "ready", "woke_by": "task:forked:completed", "slept": False, "mode": "warm",
                      "ended": [{"task_id": "forked", "status": "completed"}]}, answer
    assert not getattr(ctx, "_model_sleep", None)


def test_a_sleep_on_a_task_whose_record_is_gone_reports_it_lost_instead_of_waiting_forever(tmp_path):
    """#6668 defect 17: an ordinary sleep (``await_messages``) names a task whose record existed at arming and is
    gone by the next poll. The indexed readiness read used to leave the missing id out, so the sleep waited on it
    forever; it now ends the way a sleeping ``wait_task`` ends a lost source — reported lost
    (``task_wait:unknown:<id>``, unknown, never success) — also through the warm park's own reader. A lost
    source never hides a ready fact: a settled sibling's end still wakes the sleep as its end."""
    from ouroboros import model_sleep, task_store
    from ouroboros.owner_wait import _sleep_wake
    from ouroboros.tools.control_task_results import _await_messages

    for task_id in ("sleeper", "watched", "sibling"):
        _result(tmp_path, task_id)
    ctx = _ctx(tmp_path)
    armed = json.loads(_await_messages(ctx, mode="warm", tasks=["watched", "sibling"]))
    assert armed["reason"] == "sleep_armed" and ctx._model_sleep["tasks"] == ["watched", "sibling"]
    assert not model_sleep.wake_reason(ctx, ctx._model_sleep), "both records are readable: the sleep waits"
    # The record is gone after arming: the sleep ends by reporting it lost, never a missing id left out.
    assert task_store.delete_document(tmp_path, "watched")
    assert model_sleep.wake_reason(ctx, ctx._model_sleep) == "task_wait:unknown:watched"
    assert _sleep_wake(ctx, {"wait_id": "w", "sleep": ctx._model_sleep}) == "task_wait:unknown:watched"
    notice = model_sleep.wake_notice(ctx._model_sleep, "task_wait:unknown:watched", 1.0, ctx=ctx)["content"]
    assert "task watched you named having no readable record" in notice and "unknown, not success" in notice
    assert "of the task wait you chose" not in notice, "an ordinary sleep did not choose a task wait"
    # A ready fact still wakes first: the sibling's settled end, not the lost report.
    _result(tmp_path, "sibling", "completed")
    assert model_sleep.wake_reason(ctx, ctx._model_sleep) == "task:sibling:completed"


def test_the_arming_answer_says_the_sleep_as_the_work_line_does_and_a_cold_root_gives_its_folders_turn_up(
        tmp_path, monkeypatch):
    """One wording (#4536): the armed answer says what wakes the sleep in the work line's clauses, a task named by the
    id the mind gave it ("Selected mail wakes you" is gone). A root's cold sleep says its recorded folder's turn goes
    with its process (``gives_up``), a root's retry too: its lineage, not its physical id, makes it a root; a warm
    sleep, a helper's sleep, a root without a recorded folder and a turn on the conversation lane, which holds no
    folder's turn (Astra r2 Important #2), say nothing of it."""
    from ouroboros import model_sleep
    from ouroboros.tools.control_task_results import _await_messages

    for task_id in ("sleeper", "named", "other"):
        _result(tmp_path, task_id)
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(model_sleep, "cold_blockers", lambda _ctx, **_kw: [])

    def note(**selected):
        ctx._model_sleep, ctx._owner_wait_requested = None, ""
        armed = json.loads(_await_messages(ctx, **selected))
        assert armed["reason"] == "sleep_armed", armed
        return armed["note"] + armed.get("gives_up", "")

    later = "2099-01-01T00:00:00+00:00"
    assert f"Sleeping until “named” writes or finishes or {later}; owner input" in note(mode="warm", tasks=["named"],
                                                                                         wake_at=later)
    assert "Sleeping until one of 2 tasks writes or finishes; owner input" in note(mode="warm", tasks=["named", "other"])
    assert "Sleeping until a message arrives; owner input" in note(mode="warm")
    folder = f"The turn in your folder {tmp_path / 'folder'} goes with this process"
    assert not any(folder in note(mode=mode, tasks=["named"]) or "Selected mail" in note(mode=mode, tasks=["named"])
                   for mode in ("warm", "cold")), "no recorded folder: nothing to give up"
    ctx.project_id, ctx.workspace_root, ctx.workspace_mode = "room-a", str(tmp_path / "folder"), "external"
    assert folder in note(mode="cold", tasks=["named"]) and folder not in note(mode="warm", tasks=["named"])
    ctx.task_metadata["_execution_owner"] = {"kind": "direct", "lane": "conversation"}
    assert folder not in note(mode="cold", tasks=["named"]), "a conversation-lane turn holds no folder's turn"
    ctx.task_metadata["_execution_owner"] = {"kind": "pooled", "lane": "project"}
    assert folder in note(mode="cold", tasks=["named"]), "a pooled root's does"
    del ctx.task_metadata["_execution_owner"]
    closed = "If your work ends while you sleep, you are closed with it"
    ctx.task_id, ctx.root_task_id = "sleeper-2", "sleeper"  # a restored retry of the root: a new physical id
    ctx.task_metadata.update(root_task_id="sleeper", delegation_role="root", original_task_id="sleeper",
                             timeout_retry_from="sleeper")
    _result(tmp_path, "sleeper-2")
    retried = note(mode="cold")
    assert folder in retried and closed not in retried, "a root's retry is a root"
    ctx.task_metadata = {"root_task_id": "sleeper", "parent_task_id": "sleeper", "delegation_role": "subagent"}
    assert folder not in note(mode="cold", tasks=["named"]), "a helper's tree holds its root's folder"
    assert closed in note(mode="cold") and folder not in note(mode="cold"), "a helper that named nothing"


def test_a_named_warm_sleep_saves_its_timeout_sec_and_that_time_wakes_the_park(tmp_path):
    """#3332: the saved continuation carries the wake time beside the selected task; the time wakes it."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.owner_wait import checkpoint_owner_wait, direct_owner_wait

    _result(tmp_path, "sleeper")
    _result(tmp_path, "child")
    ctx = _ctx(tmp_path)
    armed = _await_tool(ctx, mode="warm", tasks=["child"], timeout_sec=1)
    assert '"reason": "sleep_armed"' in armed, armed
    wake_at = ctx._model_sleep["wake_at"]
    assert wake_at, "the named warm sleep kept no wake time"
    checkpoint = checkpoint_owner_wait(ctx, [{"role": "user", "content": "x"}], {}, {}, 1, [], set())
    saved = json.loads(read_actor_source_bytes(tmp_path, "sleeper", checkpoint["source_ref"]))
    assert saved["sleep"]["wake_at"] == saved["wait_deadline_at"] == wake_at
    assert saved["sleep"]["tasks"] == ["child"] and saved["sleep"]["mode"] == "warm"
    assert direct_owner_wait(ctx, checkpoint) == "timeout", "the selected child still runs: only the time wakes it"


def test_a_cold_wake_says_when_it_was_ready_granted_and_started_and_a_missing_time_stays_unsaid():
    """A cold return names when its wake became ready, was granted and the work started; the wait for a turn after
    readiness is said apart from the sleep. A time it does not know is not said, never invented; a warm wake passes
    none and reads as before."""
    from ouroboros import model_sleep
    from ouroboros.pause_notices import FILES_MAY_DIFFER, TOOLS_ENDED

    at = 1_790_000_000.0
    iso = [datetime.datetime.fromtimestamp(at + delta, datetime.timezone.utc).isoformat(timespec="seconds")
           for delta in (0, 2, 300)]
    whole = model_sleep.wake_notice({"mode": "cold"}, "mail:peer", 3600.0, ready_at=at, granted_at=at + 2,
                                    started_at=at + 300)["content"]
    assert (f"You slept 3600s (cold) and were woken by mail from peer. The wake became ready at {iso[0]} and was granted "
            f"at {iso[1]}. Your work started at {iso[2]}: you waited 300s for your turn after the wake was ready. Mail you "
            "did not select") in whole
    unready = model_sleep.wake_notice({"mode": "cold"}, "", 60.0, by={"actor": "owner"}, ready_at=None,
                                      granted_at=at + 2, started_at=at + 300)["content"]
    assert f"The wake was granted at {iso[1]}. Your work started at {iso[2]}. Mail" in unready
    assert "became ready" not in unready and "your turn" not in unready
    warm = model_sleep.wake_notice({"mode": "warm"}, "timeout", 5.0)["content"]
    assert warm.startswith("[SYSTEM NOTICE]\nYou slept 5s (warm) and were woken by the wake time you chose. Mail you did")
    # Only a cold sleep ended the browser and the services; the process of a warm one is still here.
    assert TOOLS_ENDED in whole and TOOLS_ENDED not in warm and FILES_MAY_DIFFER in whole
    assert model_sleep.wake_notice({"mode": "cold"}, "timeout", 5.0, ready_at=0, granted_at="soon")["content"] == (
        model_sleep.wake_notice({"mode": "cold"}, "timeout", 5.0)["content"]), "nothing known: nothing said"


def test_an_owner_pause_or_stop_control_is_never_filtered(tmp_path):
    from ouroboros import model_sleep
    from ouroboros.owner_mailbox import KIND_OWNER_PAUSE

    _result(tmp_path, "sleeper")
    _result(tmp_path, "peer-a")
    ctx = _ctx(tmp_path)
    chosen = model_sleep.selectors(ctx, senders=["peer-a"])
    assert model_sleep.wake_reason(ctx, chosen) == ""
    _mail(tmp_path, "sleeper", "owner_pause", kind=KIND_OWNER_PAUSE)
    assert model_sleep.wake_reason(ctx, chosen) == "control:owner_pause"


def test_sleep_is_excluded_from_execution_once_and_the_deadline_does_not_move(tmp_path):
    from ouroboros import model_sleep
    from ouroboros.model_wait import execution_elapsed_seconds

    ctx = _ctx(tmp_path)
    waiter = ctx.model_wait_context
    waiter.started_monotonic -= 150.0                       # 150 s of wall time: 100 s working...
    model_sleep.begin(ctx)
    waiter.sleep_started_monotonic -= 50.0                  # ...then the last 50 s asleep
    ctx._model_sleep_started -= 50.0
    assert 99.0 <= waiter.executed_seconds() <= 101.0
    slept = model_sleep.end(ctx)
    assert 49.0 <= slept <= 51.0 and 49.0 <= waiter.budget_paused_sec <= 51.0
    assert 99.0 <= waiter.executed_seconds() <= 101.0, "folded once, never subtracted twice"
    # The supervisor's row: live exclusion while parked, folded at the grant.
    now = time.time()
    meta = {"started_at": now - 300, "sleep_parked_at": now - 120}
    assert 179.0 <= execution_elapsed_seconds(meta, now) <= 181.0


def test_the_pooled_park_excludes_the_sleep_live_and_the_grant_folds_it(tmp_path, monkeypatch):
    from supervisor import worker_owner_wait
    from supervisor.worker_owner_wait import handle_owner_wait

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _result(tmp_path, "sleeper")
    proc = SimpleNamespace(pid=77, is_alive=lambda: True)
    commands: list = []
    worker = SimpleNamespace(wid=0, proc=proc, busy_task_id="sleeper", reaping=False, active_capacity=True,
                             in_q=SimpleNamespace(put=commands.append))
    workers.WORKERS[0] = worker
    meta = {"task": {"id": "sleeper"}, "worker_id": 0, "attempt": 1, "started_at": time.time() - 10}
    workers.RUNNING["sleeper"] = meta
    ctx = SimpleNamespace(RUNNING=workers.RUNNING, WORKERS=workers.WORKERS, DRIVE_ROOT=tmp_path)
    checkpoint = {"wait_id": "w1", "task_attempt": 1, "source_ref": {"x": 1}, "reason": "sleep",
                  "budget_paused_sec": 0.0, "sleep_started_at": time.time(),
                  "sleep": {"senders": ["peer-a"], "any_mail": False}}
    handle_owner_wait({"task_id": "sleeper", "wait_id": "w1", "task_attempt": 1, "worker_id": 0, "pid": 77,
                       "phase": "park", "checkpoint": checkpoint}, ctx)
    assert isinstance(meta.get("sleep_parked_at"), float) and worker.active_capacity is False
    meta["sleep_parked_at"] -= 30.0
    parked_at = meta["sleep_parked_at"]
    meta["owner_wait_resume_requested"] = True
    monkeypatch.setattr(worker_owner_wait, "_resume_memory_allowed", lambda *_a: True)
    monkeypatch.setattr(worker_owner_wait, "_resume_authority_allowed", lambda *_a: True)
    before_grant = time.time()
    assert worker_owner_wait._grant_resume("sleeper", meta, worker) is True
    after_grant = time.time()
    assert "sleep_parked_at" not in meta
    assert before_grant - parked_at <= meta["budget_paused_sec"] <= after_grant - parked_at


def test_a_cold_sleep_is_refused_over_its_own_live_writers(tmp_path, monkeypatch):
    from ouroboros import model_sleep
    from ouroboros.tools import services

    _result(tmp_path, "sleeper")
    ctx = _ctx(tmp_path)
    record = SimpleNamespace(task_id="sleeper", name="dev-server", proc=SimpleNamespace(poll=lambda: None))
    monkeypatch.setitem(services._SERVICES, "sleeper:dev-server", record)
    with pytest.raises(ValueError, match="service dev-server"):
        model_sleep.request_sleep(ctx, model_sleep.selectors(ctx, wake_after_sec=60), model_sleep.MODE_COLD)
    services._SERVICES.pop("sleeper:dev-server", None)
    armed = model_sleep.request_sleep(ctx, model_sleep.selectors(ctx, wake_after_sec=60), model_sleep.MODE_COLD)
    assert armed["reason"] == "sleep_armed" and ctx._model_sleep["mode"] == "cold"


def test_cold_refusal_and_default_sleep_distinguish_unbound_starts(tmp_path):
    from ouroboros import delegate_custody as custody, model_sleep

    ctx = _ctx(tmp_path)
    _result(tmp_path, ctx.task_id)
    for token in ("invoke-one", "invoke-two"):
        assert custody.emit(tmp_path, custody.START_REQUESTED, {
            "task_id": ctx.task_id, "root_task_id": ctx.task_id, "source": "delegate_start",
            "invocation_id": token, "idempotency_key": token, "route": "route", "request": {"prompt": token}})
    chosen = model_sleep.selectors(ctx, wake_after_sec=60)
    with pytest.raises(model_sleep.ColdSleepBlocked) as refused:
        model_sleep.request_sleep(ctx, chosen, model_sleep.MODE_COLD)
    kept = model_sleep.request_default_sleep(ctx, chosen)["kept_process"]
    assert all(label in str(refused.value) and label in kept
               for label in ("delegated_run invoke-one", "delegated_run invoke-two"))


def _cold_park(tmp_path, monkeypatch, workers, task_id="sleeper", arm=None, barrier=None, **selected):
    """``arm(ctx)`` arms the sleep through the tool instead of these ``selected`` sources."""
    from ouroboros import budget_pause, model_sleep
    from supervisor.events_budget import install_exact_budget_pause

    _result(tmp_path, task_id)
    ctx, limit_ctx = _loop_ctx(tmp_path, task_id)
    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    monkeypatch.setattr(model_sleep, "cold_blockers", lambda _ctx, **_kw: [])
    if arm is None:
        ctx._model_sleep = {"sleep_id": "s1", "mode": "cold", **model_sleep.selectors(ctx, **selected)}
    else:
        arm(ctx)
    with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
        budget_pause.enter_cold_sleep(limit_ctx)
    budget_pause.end_dispatch_fence(task_id)
    row = raised.value.pause
    workers.RUNNING[task_id] = {"task": {"id": task_id, "type": "task", "chat_id": 0, "root_task_id": task_id},
                                "worker_id": 0, "attempt": 1}
    sup = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          WORKERS=workers.WORKERS, sort_pending=lambda: None,
                          persist_queue_snapshot=barrier or (lambda reason="": True), bridge=None)
    install_exact_budget_pause(sup, task_id, budget_pause.exact_pause_marker(row)["checkpoint"])
    return row


def test_a_cold_sleep_parks_exactly_and_only_its_own_readiness_wakes_it(tmp_path, monkeypatch):
    from ouroboros.budget_pause import budget_pause_row
    from supervisor.sleep_wake import wake_ready_sleepers

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _result(tmp_path, "peer-a")
    row = _cold_park(tmp_path, monkeypatch, workers, senders=["peer-a"])
    assert row["reason"] == "sleep" and row["sleep"]["tasks"] == ["peer-a"] and "sleep_seen" in row
    parked = workers.PENDING[0]
    assert parked["_budget_pause"]["reason"] == "sleep" and parked["_budget_pause"]["scope"] == "task"
    assert wake_ready_sleepers(queue) == [], "nothing selected has happened yet"
    _mail(tmp_path, "sleeper", "unrelated", sender="someone-else")
    assert wake_ready_sleepers(queue) == []
    _mail(tmp_path, "sleeper", "done", sender="peer-a")
    # A published sleep can become ready as its writer finishes the confirmation.
    parked["_park_confirmation"] = {"source": "worker_event", "grant_id": "", "ts": row["paused_at"]}
    outcome = wake_ready_sleepers(queue, only="sleeper")
    assert outcome[0]["ok"] is True and outcome[0]["ready"]["reason"] == "mail:peer-a"
    handoff = workers.PENDING[0]["_budget_pause_resume"]
    assert handoff["selected_by"] == "sleep_wake"
    assert "_park_confirmation" not in parked
    assert budget_pause_row(tmp_path, "sleeper")["sleep_ready"]["reason"] == "mail:peer-a"


def test_a_ready_sleeper_at_a_reached_limit_asks_its_tariff_off_the_loop_before_its_grant(tmp_path, monkeypatch):
    """The sleep-wake Resume is a supervisor-loop door (#5062): at the reached limit a cold tariff of the route its
    continuation opens on is read on a short-lived thread and nothing is granted while it is read; a $0 tariff then
    wakes it."""
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 0.0)
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/free-model")
    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    _result(tmp_path, "peer-a")
    row = _cold_park(tmp_path, monkeypatch, workers, senders=["peer-a"])
    parked = workers.PENDING[0]
    _mail(tmp_path, "sleeper", "done", sender="peer-a")
    parked["_park_confirmation"] = {"source": "worker_event", "grant_id": "", "ts": row["paused_at"]}
    tariffs.gate.clear()
    outcome = wake_ready_sleepers(queue, only="sleeper")
    assert outcome[0]["ok"] is False and outcome[0]["error"] == "tariff_reading"
    assert "_budget_pause_resume" not in workers.PENDING[0]
    tariffs.gate.set()
    assert tariffs.settled()
    assert wake_ready_sleepers(queue, only="sleeper")[0]["ok"] is True
    assert workers.PENDING[0]["_budget_pause_resume"]["selected_by"] == "sleep_wake"
    assert [(model, thread) for model, thread, _q in tariffs.reads] == [("vendor/free-model", "pricing-warm")]


def test_a_ready_cold_sleep_wakes_with_unrecorded_park_activity(tmp_path, monkeypatch):
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.task_results import load_task_result
    from ouroboros.utils import iter_jsonl_objects
    from supervisor import park_confirmation, queue_publication, restart_retention
    from supervisor.sleep_wake import wake_ready_sleepers

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _result(tmp_path, "peer-a")
    with monkeypatch.context() as fault:
        fault.setattr(park_confirmation, "_append_activity", lambda *_a: False)
        pause = _cold_park(tmp_path, monkeypatch, workers, barrier=q.publish_queue_snapshot, senders=["peer-a"])
        _mail(tmp_path, "sleeper", "done", sender="peer-a")
        assert wake_ready_sleepers(q, only="sleeper")[0]["ok"]
    (task,) = q.PENDING
    assert task["_budget_pause_resume"] and "_park_confirmation" not in task
    # The release uses a provisional snapshot until the grant commits.
    # Both that snapshot and the confirmed one carry Activity separately.
    saved = load_queue_document(tmp_path, fresh=True)
    (receipt,) = saved["park_activity"]
    assert receipt["event"]["pause_id"] == pause["pause_id"]
    card = load_task_result(tmp_path, "sleeper", strict=True)
    assert restart_retention.publish_pending_parks(q, "park_debt_retry", final=True)
    assert load_task_result(tmp_path, "sleeper", strict=True) == card
    assert not queue_publication.pending_park_activity()
    assert [e for e in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
            if e.get("event_id") == receipt["event"]["event_id"]] == [receipt["event"]]


def test_a_wake_between_the_park_cas_and_its_receipt_keeps_the_parks_one_event(tmp_path, monkeypatch):
    """A cold sleep can be ready the moment its park's CAS lands: the wake reads it confirmed and retires the ticket
    before the writer stages the park's receipt. The grant inherits that receipt, so the park keeps its one event."""
    from ouroboros.budget_pause import budget_pause_row
    from ouroboros.utils import iter_jsonl_objects
    from supervisor import park_confirmation, queue_publication, restart_retention
    from supervisor.sleep_wake import wake_ready_sleepers

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _result(tmp_path, "peer-a")
    address, woken = park_confirmation.address_task_event, {}

    def wake_before_the_receipt(running, drive_root, event):
        if running and drive_root is not None and "outcomes" not in woken:  # the writer, after its CAS
            woken["outcomes"] = None
            assert budget_pause_row(tmp_path, "sleeper")["state"] == "paused"
            _mail(tmp_path, "sleeper", "done", sender="peer-a")
            woken["outcomes"] = wake_ready_sleepers(q, only="sleeper")
        return address(running, drive_root, event)

    monkeypatch.setattr(park_confirmation, "address_task_event", wake_before_the_receipt)
    pause = _cold_park(tmp_path, monkeypatch, workers, barrier=q.publish_queue_snapshot, senders=["peer-a"])
    (outcome,) = woken["outcomes"]
    assert outcome["ok"], outcome
    (task,) = q.PENDING
    assert task["_budget_pause_resume"]["grant_id"] == outcome["grant_id"]
    assert "_park_confirmation" not in task and "_budget_pause" not in task
    (receipt,) = queue_publication.pending_park_activity()  # the grant carried the writer's debt
    assert restart_retention.publish_pending_parks(q, "park_debt_retry", final=True)
    parked = [e for e in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
              if e.get("type") == "budget_scope_paused" and e.get("pause_id") == pause["pause_id"]]
    assert parked == [receipt["event"]] and parked[0]["park_state"] == "paused" and parked[0]["chat_id"] == 0


def test_a_crash_after_a_wake_grant_recovers_the_parks_one_event_under_its_own_grant(tmp_path, monkeypatch):
    """The wake's provisional snapshot saves the park's source-only ticket beside the grant its event names (none)
    and the Activity still owed; the process ends right after the grant's CAS. Boot revokes that grant: recovery
    writes the park's one event, never a second one attributed to the revoked grant."""
    from ouroboros import budget_pause
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.utils import iter_jsonl_objects
    from supervisor import park_confirmation, queue_publication
    from supervisor.sleep_wake import wake_ready_sleepers

    class Crash(BaseException):
        pass

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _result(tmp_path, "peer-a")
    record = budget_pause.set_budget_pause

    def card_unavailable(*_args, **_kwargs):
        raise OSError("the card store refused its write")

    def grant_then_crash(root, tid, row, **kwargs):
        written = record(root, tid, row, **kwargs)
        if row.get("state") == budget_pause.STATE_RESUME_GRANTED:
            raise Crash()  # the grant is durable; its own publication never happens
        return written

    with monkeypatch.context() as fault:
        fault.setattr(park_confirmation, "_append_activity", lambda *_a: False)
        fault.setattr(park_confirmation, "write_task_result", card_unavailable)
        pause = _cold_park(tmp_path, monkeypatch, workers, barrier=q.publish_queue_snapshot, senders=["peer-a"])
        (task,) = q.PENDING
        assert task["_park_confirmation"]["source"] == "worker_event"  # confirmed; its card and event still owed
        assert budget_pause.budget_pause_row(tmp_path, "sleeper")["state"] == "paused"
        _mail(tmp_path, "sleeper", "done", sender="peer-a")
        fault.setattr(budget_pause, "set_budget_pause", grant_then_crash)
        with pytest.raises(Crash):
            wake_ready_sleepers(q, only="sleeper")
    grant_id = budget_pause.budget_pause_row(tmp_path, "sleeper")["grant"]["grant_id"]
    saved = load_queue_document(tmp_path, fresh=True)
    (row,) = saved["pending"]
    assert (row["task"]["_park_confirmation"], row["task"]["_park_confirmation_grant"]) == ("worker_event", "")
    assert row["task"]["_budget_pause_resume"]["grant_id"] == grant_id
    (receipt,) = saved["park_activity"]
    q.PENDING.clear()
    queue_publication.reset()  # the next process: its restore revokes the undispatched grant
    assert q.restore_pending_from_snapshot() == 1
    after = budget_pause.budget_pause_row(tmp_path, "sleeper")
    assert after["state"] == "paused" and after["grant"]["revoked_at"] and after["paused_confirmed_at"]
    parked = [e for e in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
              if e.get("type") == "budget_scope_paused" and e.get("pause_id") == pause["pause_id"]]
    assert parked == [receipt["event"]], parked
    assert not queue_publication.pending_park_activity()
    assert not {"_park_confirmation", "_park_confirmation_grant"} & set(q.PENDING[0])


def test_readiness_is_recorded_but_never_overrides_an_owner_pause_or_a_restart_hold(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.budget_pause import budget_pause_row
    from supervisor.sleep_wake import wake_ready_sleepers

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    past = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=1)).isoformat()
    _cold_park(tmp_path, monkeypatch, workers, wake_at=past)
    time.sleep(1.2)
    owner_pause.install_fence(tmp_path, "sleeper", request_id="p")
    vetoed = wake_ready_sleepers(queue)
    assert vetoed[0]["error"] == "sleep_wake_vetoed" and vetoed[0]["veto"] == "owner_pause"
    assert budget_pause_row(tmp_path, "sleeper")["sleep_ready"]["reason"] == "timeout", "readiness kept"
    owner_pause.release_fence(tmp_path, "sleeper", reason="test")
    # The owner's Restart now holds it: the kept readiness still does not wake it.
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Owner restart",
                         hold_never_started=True)
    held = wake_ready_sleepers(queue)
    assert held[0]["veto"] == "owner_restart_hold"
    assert workers.PENDING[0]["_budget_pause"]["reason"] == "sleep", "the saved sleep itself is retained"


def test_a_panic_boot_holds_a_cold_sleeper_before_its_marker_is_consumed(tmp_path, monkeypatch):
    from supervisor.events_budget import HOLD_PANIC, budget_hold_fact

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=1)
    queue.persist_queue_snapshot(reason="before_panic")
    workers.PENDING[:] = []
    (tmp_path / "state" / "panic_stop.flag").write_text("panic", encoding="utf-8")
    assert queue.restore_pending_from_snapshot() == 1
    assert budget_hold_fact(workers.PENDING[0])["reason"] == HOLD_PANIC


def test_an_ordinary_restart_restores_a_cold_sleep_that_wakes_itself(tmp_path, monkeypatch):
    from supervisor.events_budget import budget_hold_fact
    from supervisor.sleep_wake import wake_ready_sleepers

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_after_sec=1)
    # An update or crash recovery: neither the owner's Restart flag nor a Panic flag.
    assert queue.persist_queue_snapshot(reason="before_update")
    workers.PENDING[:] = []
    assert queue.restore_pending_from_snapshot() == 1
    assert budget_hold_fact(workers.PENDING[0]) is None
    time.sleep(1.2)
    outcome = wake_ready_sleepers(queue)
    assert outcome[0]["ok"] is True and outcome[0]["ready"]["reason"] == "timeout"


def test_a_named_cold_sleep_parks_its_timeout_sec_and_that_time_wakes_it(tmp_path, monkeypatch):
    """#3332: the saved pause row carries the wake time beside the selected task; the time wakes it."""
    from supervisor.sleep_wake import wake_ready_sleepers

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _result(tmp_path, "child")

    def arm(ctx):
        armed = _await_tool(ctx, mode="cold", tasks=["child"], timeout_sec=1)
        assert '"reason": "sleep_armed"' in armed, armed

    row = _cold_park(tmp_path, monkeypatch, workers, arm=arm)
    assert row["sleep"]["mode"] == "cold" and row["sleep"]["tasks"] == ["child"]
    assert row["sleep"]["wake_at"], "the named cold sleep kept no wake time"
    time.sleep(1.2)
    outcome = wake_ready_sleepers(queue)
    assert outcome[0]["ok"] is True and outcome[0]["ready"]["reason"] == "timeout", outcome


@pytest.mark.parametrize("source", ["mail", "task", "runs"])
def test_read_errors_do_not_hide_a_selected_time_or_become_a_wake(tmp_path, monkeypatch, source):
    from ouroboros import delegate_custody_current, model_sleep, owner_wait, task_store
    from supervisor.sleep_wake import _readiness

    ctx = _ctx(tmp_path)
    failure = OSError(f"unreadable {source}")

    def broken(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(owner_wait, "_wait_entries", lambda _ctx: [])
    monkeypatch.setattr(model_sleep, "_owned_runs", lambda *_a, **_k: {})
    monkeypatch.setattr(delegate_custody_current, "run", lambda *_a: None)
    monkeypatch.setattr(model_sleep, "_service_wake", lambda _pin: "")
    # The typed task reader propagates store-open failures.
    # The service reader instead turns its own read failure into an unknown wake.
    reader = {"mail": (owner_wait, "_wait_entries"), "task": (task_store, "task_versions"),
              "runs": (model_sleep, "_owned_runs")}[source]
    monkeypatch.setattr(*reader, broken)
    chosen = {"tasks": ["selected"], "runs": ["run-one"], "body_runs": [["run-one", "inv"]],
              "services": [{"name": "selected-service"}], "wake_at": "2000-01-01T00:00:00+00:00"}
    assert owner_wait._sleep_wake(ctx, {"sleep": chosen}) == "timeout"
    assert _readiness(SimpleNamespace(DRIVE_ROOT=tmp_path), {"id": "sleeper"},
                      {"sleep": chosen}) == "timeout"
    assert model_sleep.request_sleep(ctx, chosen, "warm")["woke_by"] == "timeout"
    assert not getattr(ctx, "_model_sleep", None), "an already-ready source never parks"
    chosen["wake_at"] = "2099-01-01T00:00:00+00:00"
    with pytest.raises(OSError) as raised:
        model_sleep.wake_reason(ctx, chosen)
    assert raised.value is failure, "no ready source: preserve the original read failure"
    assert owner_wait._sleep_wake(ctx, {"sleep": chosen}) == ""


def test_failed_selected_task_does_not_hide_another_task_or_an_exited_service(tmp_path, monkeypatch):
    from ouroboros import model_sleep, owner_wait, task_results

    _result(tmp_path, "ready", "completed")
    ctx = _ctx(tmp_path)
    load = task_results.read_document

    def task_read(root, task_id, **kwargs):
        if task_id == "broken":
            raise OSError("broken selected task")
        return load(root, task_id, **kwargs)

    monkeypatch.setattr(task_results, "read_document", task_read)
    chosen = {"tasks": ["broken", "ready"]}
    assert model_sleep.wake_reason(ctx, chosen) == "task:ready:completed"
    monkeypatch.setattr(model_sleep, "_service_wake", lambda _pin: "service:server:exited:0")
    chosen = {"tasks": ["broken"], "services": [{"name": "server"}]}
    assert owner_wait._sleep_wake(ctx, {"sleep": chosen}) == "service:server:exited:0"


@pytest.mark.parametrize("source", ["runs", "mail"])
def test_failed_read_preserves_direct_wait_and_owner_control_priority(tmp_path, monkeypatch, source):
    from ouroboros import model_sleep, owner_wait

    _result(tmp_path, "sleeper")
    ctx = _ctx(tmp_path)
    def broken(*_a, **_k):
        raise OSError("unreadable selected run")
    reader = (model_sleep, "_owned_runs") if source == "runs" else (owner_wait, "_wait_entries")
    with monkeypatch.context() as fault:
        fault.setattr(*reader, broken)
        chosen = {"runs": ["run-one"], "wake_at": "2000-01-01T00:00:00+00:00"}
        checkpoint = {"wait_id": "wait", "reason": "sleep", "sleep": chosen, "quiz_id": "",
                      "wait_deadline_at": chosen["wake_at"]}
        assert owner_wait.direct_owner_wait(ctx, checkpoint) == "timeout"
    _mail(tmp_path, "sleeper", "pause", kind="owner_pause")
    assert model_sleep.wake_reason(ctx, chosen) == "control:owner_pause"
    assert owner_wait._fresh_wake(ctx, "", "timeout") == "control:owner_pause"


@pytest.mark.parametrize("source", ["runs", "mail"])
def test_pooled_sleep_requests_resume_after_read_failure_when_its_time_is_due(tmp_path, monkeypatch, source):
    import queue
    from ouroboros import model_sleep, owner_wait

    _result(tmp_path, "sleeper")
    ctx = _ctx(tmp_path)
    events = []
    def broken(*_a, **_k):
        raise OSError("unreadable selected run")
    reader = (model_sleep, "_owned_runs") if source == "runs" else (owner_wait, "_wait_entries")
    monkeypatch.setattr(*reader, broken)
    chosen = {"runs": ["run-one"], "wake_at": "2000-01-01T00:00:00+00:00"}
    checkpoint = {"wait_id": "wait", "sleep": chosen, "wait_deadline_at": chosen["wake_at"]}
    class Commands:
        calls = 0
        def get(self, **_kwargs):
            self.calls += 1
            assert self.calls <= 3, "the ready clock did not request resume after parking"
            if self.calls > 1 and not any(e.get("phase") == "resume" for e in events):
                raise queue.Empty()
            return {"type": "owner_wait", "task_id": "sleeper", "task_attempt": 1,
                    "wait_id": "wait", "phase": "parked" if self.calls == 1 else "resume_granted"}
    assert owner_wait.worker_owner_wait(0, Commands(), SimpleNamespace(put=events.append),
                                        ctx, checkpoint) == "timeout"
    assert [e["phase"] for e in events] == ["park", "resume"]


def test_failed_wake_refresh_cannot_invent_a_reason(tmp_path, monkeypatch):
    from ouroboros import owner_wait
    failure = OSError("mailbox unavailable")
    def broken(_ctx):
        raise failure
    monkeypatch.setattr(owner_wait, "_wait_entries", broken)
    with pytest.raises(OSError) as raised:
        owner_wait._fresh_wake(_ctx(tmp_path), "", "unknown")
    assert raised.value is failure


def test_cold_clock_is_recorded_after_read_failure_but_owner_pause_still_vetoes(tmp_path, monkeypatch):
    from ouroboros import deadline_utils, owner_pause, owner_wait
    from ouroboros.budget_pause import budget_pause_row
    from supervisor.sleep_wake import wake_ready_sleepers

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_at="2099-01-01T00:00:00+00:00")
    owner_pause.install_fence(tmp_path, "sleeper", request_id="p")
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.datetime(2100, 1, 1,
                                                                          tzinfo=datetime.timezone.utc))
    def unreadable(_ctx):
        raise OSError("mailbox unavailable")
    monkeypatch.setattr(owner_wait, "_wait_entries", unreadable)
    outcome = wake_ready_sleepers(queue)
    assert outcome[0]["ready"]["reason"] == "timeout"
    assert outcome[0]["veto"] == "owner_pause" and not outcome[0]["ok"]
    row = budget_pause_row(tmp_path, "sleeper")
    assert row["sleep_ready"]["reason"] == "timeout" and not row.get("grant")


@pytest.mark.parametrize("status,expected", [("running", ""), ("completed", "task:selected:completed")])
def test_a_live_selected_id_costs_its_status_column_and_a_final_one_its_effective_result(tmp_path, monkeypatch,
                                                                                          status, expected):
    """One indexed status read answers for every named id; only an id that column calls final is confirmed through
    its effective result, the one body read a poll takes (#4536 D4): a live id never reads its evidence."""
    import sqlite3
    from contextlib import contextmanager
    from ouroboros import model_sleep, owner_wait, task_status, task_store
    from supervisor.sleep_wake import _readiness

    _result(tmp_path, "selected", status, result="large evidence" * 10000)
    _result(tmp_path, "other", "running")
    original, effective = task_store.open_store, task_status.load_effective_task_result
    reads, confirmed = [], []

    @contextmanager
    def observed(*args, **kwargs):
        with original(*args, **kwargs) as txn:
            def authorize(action, table, column, _db, _trigger):
                if action == sqlite3.SQLITE_READ:
                    reads.append((table, column))
                return sqlite3.SQLITE_OK
            txn.conn.set_authorizer(authorize)
            try:
                yield txn
            finally:
                txn.conn.set_authorizer(lambda *_args: sqlite3.SQLITE_OK)

    monkeypatch.setattr(task_store, "open_store", observed)
    monkeypatch.setattr(task_status, "load_effective_task_result",
                        lambda root, task_id, **kw: confirmed.append(task_id) or effective(root, task_id, **kw))
    chosen = {"tasks": ["other", "selected"]}
    ctx = _ctx(tmp_path)
    assert model_sleep.wake_reason(ctx, chosen) == expected
    assert owner_wait._sleep_wake(ctx, {"sleep": chosen}) == expected
    assert _readiness(SimpleNamespace(DRIVE_ROOT=tmp_path), {"id": "sleeper"}, {"sleep": chosen}) == expected
    assert ("tasks", "status") in reads
    assert confirmed == (["selected"] * 3 if expected else []), "a live id is never read past its status column"
    assert any(table == "task_bodies" for table, _column in reads) is bool(expected)


def test_a_named_tasks_end_waits_for_its_files_and_an_interrupted_one_follows_its_retry(tmp_path):
    """#4536 D4 (#3747): a named task has ended once its effective result settled, as wait_task reads it. A child
    whose files are still being captured reads running though its column says completed: no reader wakes on the
    bare column; once captured, each does. An interrupted predecessor follows its retry, live or ended."""
    from ouroboros import model_sleep, owner_wait, task_store
    from supervisor.sleep_wake import _readiness

    ctx, workspace = _ctx(tmp_path), str(tmp_path / "workspace")

    def readers(chosen):  # the warm poll, the cold pass and the arming check read one rule
        return {model_sleep.wake_reason(ctx, chosen), owner_wait._sleep_wake(ctx, {"sleep": chosen}),
                _readiness(SimpleNamespace(DRIVE_ROOT=tmp_path), {"id": "sleeper"}, {"sleep": chosen})}

    _result(tmp_path, "child", "completed", workspace_root=workspace, artifact_status="finalizing")
    assert task_store.task_versions(tmp_path, ["child"])["child"][1] == "completed", "the column alone says ended"
    assert readers({"tasks": ["child"]}) == {""}, "its files are still being captured"
    _result(tmp_path, "child", "completed", workspace_root=workspace, artifact_status="ready")
    assert readers({"tasks": ["child"]}) == {"task:child:completed"}
    _result(tmp_path, "old", "interrupted", superseded_by="new", retry_task_id="new")
    _result(tmp_path, "new", "running", supersedes_task_id="old", original_task_id="old", timeout_retry_from="old")
    assert readers({"tasks": ["old"]}) == {""}, "its retry still runs"
    _result(tmp_path, "new", "completed", supersedes_task_id="old", original_task_id="old", timeout_retry_from="old")
    assert readers({"tasks": ["old"]}) == {"task:old:completed"}, "the end its retry reached"


def test_busy_sleep_poll_logs_one_traceback_then_counts_and_resets(tmp_path, monkeypatch, caplog):
    from ouroboros import owner_wait, task_store
    from ouroboros.store import StoreBusy

    ctx = _ctx(tmp_path)
    checkpoint = {"wait_id": "one", "sleep": {"tasks": ["selected"]}}
    busy = True

    def read(*_args):
        if busy:
            raise StoreBusy("locked")
        return {"selected": (1, "running", False)}

    monkeypatch.setattr(task_store, "task_versions", read)
    for _ in range(3):
        assert owner_wait._sleep_wake(ctx, checkpoint) == ""
    records = [r for r in caplog.records if r.name == "ouroboros.owner_wait"]
    assert [bool(r.exc_info) for r in records] == [True, False, False]
    assert [r.args[-1] for r in records] == [1, 2, 3]
    busy = False
    assert owner_wait._sleep_wake(ctx, checkpoint) == ""
    busy = True
    assert owner_wait._sleep_wake(ctx, checkpoint) == ""
    assert caplog.records[-1].exc_info and caplog.records[-1].args[-1] == 1
    checkpoint = {**checkpoint, "wait_id": "two"}
    assert owner_wait._sleep_wake(ctx, checkpoint) == ""
    assert caplog.records[-1].exc_info and caplog.records[-1].args[-1] == 1


def test_wake_grant_has_no_durable_permission_until_its_snapshot(tmp_path, monkeypatch):
    from ouroboros.budget_pause import budget_pause_row
    from supervisor.sleep_wake import wake_ready_sleepers

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _result(tmp_path, "peer")
    original = _cold_park(tmp_path, monkeypatch, workers, senders=["peer"], barrier=q.publish_queue_snapshot)
    _mail(tmp_path, "sleeper", "ready", sender="peer")
    before = q.QUEUE_SNAPSHOT_PATH.read_bytes()

    class Crash(BaseException):
        pass

    def crash(reason):
        assert reason == "budget_exact_resume_granted"
        assert not q._queue_lock._is_owned()
        assert budget_pause_row(tmp_path, "sleeper")["state"] == "paused"
        raise Crash()

    with monkeypatch.context() as fault, pytest.raises(Crash):
        fault.setattr(q, "publish_queue_snapshot", crash)
        wake_ready_sleepers(q)
    assert q.QUEUE_SNAPSHOT_PATH.read_bytes() == before
    workers.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 1
    assert workers.PENDING[0]["_budget_pause"]["checkpoint"]["source_ref"] == original["source_ref"]
    assert wake_ready_sleepers(q)[0]["ok"]
    assert wake_ready_sleepers(q) == []


def test_one_publication_for_all_ready_pauses_and_none_for_unready(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp
    from ouroboros.utils import atomic_write_json
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests._budget_pause_exact_helpers import _install_queue, _parked

    q, state, _ = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    for i in range(3):
        task, row = _parked(tmp_path, monkeypatch, task_id=f"tech-{i}")
        bp.end_dispatch_fence(task["id"])
        row.update(
            reason="authority", rail=bp.RAIL_CONTROL_AUTHORITY, cause="dispatch_fence_unreadable", state="paused"
        )
        bp.set_budget_pause(tmp_path, task["id"], row)
        task["_budget_pause"] = bp.exact_pause_marker(row)
    atomic_write_json(
        tmp_path / "state/queue_dispatch.json", {"generation": "g", "budget_root_fences": [], "members": {}}
    )
    barriers, writes = [], []
    publish, write = q.publish_queue_snapshot, q.atomic_write_text

    def counted(reason=""):
        barriers.append(reason)
        return publish(reason=reason)

    def counted_write(path, data):
        writes.append((path.name, len(data)))
        return write(path, data)

    monkeypatch.setattr(q, "publish_queue_snapshot", counted)
    monkeypatch.setattr(q, "atomic_write_text", counted_write)
    with monkeypatch.context() as blocked:
        def refuse(reason):
            barriers.append(reason)
            return False
        blocked.setattr(q, "publish_queue_snapshot", refuse)
        refused = wake_ready_sleepers(q)
    assert len(barriers) == 1 and len(refused) == 3
    assert all(reply["error"] == "snapshot_not_persisted" for reply in refused)
    assert all("_budget_pause_resume" not in t and bp.budget_pause_row(tmp_path, t["id"])["state"] == "paused"
               for t in q.PENDING)
    barriers.clear()
    outcomes = wake_ready_sleepers(q)
    woken = [o for o in outcomes if o.get("ok")]
    snapshot_writes = [w for w in writes if w[0] == "queue_snapshot.json"]
    assert len(woken) == 3 and len(snapshot_writes) == len(barriers) == 1
    assert not wake_ready_sleepers(q) and len(barriers) == 1


def _sleep_after_consumed_resume(tmp_path, monkeypatch, *, fold_first=True, before_second=None,
                                 park_second=True, expect_second_park=True, **second_arm):
    import copy
    from ouroboros import budget_pause, model_sleep, owner_wait
    from supervisor.events_budget import _handle_budget_pause
    from tests.test_budget_pause_lineage_restore import _install, _sup, _workers

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    monkeypatch.setattr(model_sleep, "cold_blockers", lambda _ctx, **_kw: [])
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    for tid in ("sleeper", "peer-a"):
        _result(tmp_path, tid)
    sent, events, sup = _workers(workers), [], _sup(tmp_path, queue, workers)
    workers.WORKERS[0].busy_task_id, workers.WORKERS[0].proc = "sleeper", SimpleNamespace(pid=77, is_alive=lambda: True)
    workers.RUNNING["sleeper"] = {"task": {"id": "sleeper", "type": "task", "chat_id": 0, "root_task_id": "sleeper"},
                                  "worker_id": 0, "attempt": 1, "started_at": time.time() - 60.0}
    ctx, limit_ctx = _loop_ctx(tmp_path, "sleeper")
    ctx.repo_dir, ctx._loop_mailbox_seen_ids, ctx._budget_paused_sec = tmp_path, set(), 0.0
    ctx.event_queue = SimpleNamespace(put=events.append)

    def park_cold(*, expect_park=True, **arm):
        ctx._model_sleep, ctx._owner_wait_requested, ctx._owner_wait_deadline_at = None, "", ""
        assert '"reason": "sleep_armed"' in _await_tool(ctx, mode="cold", **arm)
        if not expect_park:
            budget_pause.enter_cold_sleep(limit_ctx)
            return None
        with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
            budget_pause.enter_cold_sleep(limit_ctx)
        budget_pause.end_dispatch_fence("sleeper")
        _install(sup, "sleeper", raised.value.pause)
        return raised.value.pause

    first_pause = park_cold(wake_after_sec=3600)
    first_grant = queue.resume_budget_paused_task("sleeper")
    assert first_grant["ok"] is True
    workers.assign_tasks()
    restored_messages: list[dict] = []
    _, _, _, _, restored_round, _ = budget_pause.resume_paused_loop(
        limit_ctx.tools, budget_pause.load_budget_pause(ctx, sent[0]["_budget_pause_resume"]),
        restored_messages, {}, {}, set(), budget_remaining_usd=5.0,
    )
    consumed_evt = next(evt for evt in events if evt.get("phase") == "consumed")
    if fold_first:
        _handle_budget_pause(consumed_evt, sup)
    carrier = copy.deepcopy(workers.RUNNING["sleeper"]["task"]["_budget_pause_resume"])
    assert carrier["pause_id"] == first_pause["pause_id"] and carrier["authority"] == "explicit_resume"

    restored_messages.extend([
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_step", "type": "function", "function": {"name": "step", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_step", "content": "completed_once"},
    ])
    limit_ctx.messages, limit_ctx.round_idx = restored_messages, restored_round + 1
    sent.clear()
    events.clear()
    if before_second:
        before_second(ctx, sup, workers)
    second = park_cold(expect_park=expect_second_park, **second_arm) if park_second else None
    return queue, workers, sup, ctx, limit_ctx, sent, events, first_pause, first_grant, consumed_evt, carrier, second


@pytest.mark.parametrize("source", ["time", "mail"])
def test_a_second_cold_sleep_after_a_consumed_explicit_resume_wakes_once_and_resumes_without_replay(
    tmp_path, monkeypatch, source
):
    from ouroboros import budget_pause, deadline_utils, owner_pause
    from supervisor.sleep_wake import wake_ready_sleepers

    arm = {"wake_at": "2099-06-01T00:00:00+00:00"} if source == "time" else {"senders": ["peer-a"]}
    queue, workers, _sup, ctx, limit_ctx, sent, _events, first_pause, first_grant, _cevt, _carrier, second_pause = (
        _sleep_after_consumed_resume(tmp_path, monkeypatch, **arm)
    )
    assert second_pause["pause_id"] != first_pause["pause_id"] and second_pause["pause_generation"] == 2
    assert wake_ready_sleepers(queue) == []
    if source == "time":
        monkeypatch.setattr(deadline_utils, "utc_now",
                            lambda: datetime.datetime(2099, 6, 1, 0, 0, 5, tzinfo=datetime.timezone.utc))
        expected = "timeout"
    else:
        _mail(tmp_path, "sleeper", "peer reply ready", sender="peer-a")
        expected = "mail:peer-a"

    owner_pause.install_fence(tmp_path, "sleeper", request_id="hold-check")
    assert wake_ready_sleepers(queue)[0]["veto"] == "owner_pause"
    owner_pause.release_fence(tmp_path, "sleeper", reason="test")

    outcomes = wake_ready_sleepers(queue)
    assert len(outcomes) == 1 and outcomes[0].get("ok") is True and outcomes[0]["ready"]["reason"] == expected, outcomes
    assert wake_ready_sleepers(queue) == []
    workers.assign_tasks()
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["sleeper"]
    handoff = sent[0]["_budget_pause_resume"]
    assert (handoff["pause_id"], handoff["pause_generation"], handoff["authority"]) == (
        second_pause["pause_id"], 2, "sleep_readiness"
    ) and handoff["grant_id"] != first_grant["grant_id"]

    woken_messages: list[dict] = []
    _, _, _, _, round_after_wake, _ = budget_pause.resume_paused_loop(
        limit_ctx.tools, budget_pause.load_budget_pause(ctx, handoff), woken_messages, {}, {}, set(),
        budget_remaining_usd=5.0,
    )
    assert round_after_wake == limit_ctx.round_idx
    assert [m["content"] for m in woken_messages if m.get("tool_call_id") == "call_step"] == ["completed_once"]
    assert len([m for m in woken_messages if m.get("tool_call_id") == "call_b"]) == 1
    notice = woken_messages[-1]["content"]
    assert ("the wake time you chose" if source == "time" else "mail from peer-a") in notice
    # The times the return passed through (readiness observed, the grant, the work's start), from the pause row itself;
    # the sleep is measured to readiness and the turn after it said apart.
    row, iso = budget_pause.budget_pause_row(tmp_path, "sleeper"), lambda at: datetime.datetime.fromtimestamp(
        at, datetime.timezone.utc).isoformat(timespec="seconds")
    ready, granted, started = row["sleep_ready"]["observed_at"], row["grant"]["granted_at_ts"], row["grant"]["consumed_at"]
    assert f"You slept {max(0.0, ready - row['paused_at']):.0f}s (cold)" in notice, notice
    assert (f"The wake became ready at {iso(ready)} and was granted at {iso(granted)}. Your work started at {iso(started)}: "
            f"you waited {started - ready:.0f}s for your turn after the wake was ready.") in notice, notice
    with pytest.raises(ValueError):
        budget_pause.load_budget_pause(ctx, handoff)


def test_late_first_consumption_and_prefix_snapshot_restore_keep_clocks_and_current_grant(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from supervisor.events_budget import _handle_budget_pause, budget_hold_fact
    from supervisor.sleep_wake import wake_ready_sleepers

    queue, workers, sup, ctx, limit_ctx, sent, events, _p1, _g1, late_consumed, prefix_p1_carrier, second_pause = (
        _sleep_after_consumed_resume(tmp_path, monkeypatch, fold_first=False, senders=["peer-a"])
    )
    folded_first = second_pause["paused_duration_sec"]
    assert folded_first > 0 and "_budget_pause_resume" not in workers.PENDING[0]
    _handle_budget_pause(late_consumed, sup)
    assert "_budget_pause_resume" not in workers.PENDING[0]
    assert budget_pause.budget_pause_row(tmp_path, "sleeper")["paused_duration_sec"] == pytest.approx(folded_first)

    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    snap["pending"][0]["task"]["_budget_pause_resume"] = prefix_p1_carrier
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snap), encoding="utf-8")
    workers.PENDING.clear()
    assert queue.restore_pending_from_snapshot() == 1
    restored = workers.PENDING[0]
    assert budget_hold_fact(restored) is None and "_budget_pause_resume" not in restored
    assert restored["_budget_pause"]["checkpoint"]["pause_id"] == second_pause["pause_id"]

    _mail(tmp_path, "sleeper", "done", sender="peer-a")
    woke = wake_ready_sleepers(queue)
    assert len(woke) == 1 and woke[0].get("ok") is True and woke[0]["grant_id"] != _g1["grant_id"]
    assert wake_ready_sleepers(queue) == []

    workers.assign_tasks()
    meta = workers.RUNNING["sleeper"]
    before_late = (meta["sleep_parked_at"], meta["budget_paused_sec"], meta["task"]["_budget_pause_resume"]["grant_id"])
    _handle_budget_pause(late_consumed, sup)
    assert (meta["sleep_parked_at"], meta["budget_paused_sec"], meta["task"]["_budget_pause_resume"]["grant_id"]) == before_late

    handoff = sent[0]["_budget_pause_resume"]
    budget_pause.resume_paused_loop(
        limit_ctx.tools, budget_pause.load_budget_pause(ctx, handoff), [], {}, {}, set(), budget_remaining_usd=5.0
    )
    _handle_budget_pause(next(evt for evt in events if evt.get("phase") == "consumed"), sup)
    assert "sleep_parked_at" not in meta and meta["budget_paused_sec"] >= folded_first
    assert meta["budget_paused_sec"] == pytest.approx(budget_pause.budget_pause_row(tmp_path, "sleeper")["paused_duration_sec"])
    with pytest.raises(ValueError):
        budget_pause.load_budget_pause(ctx, handoff)


@pytest.mark.parametrize(
    ("case_id", "kind", "row_state", "grant_fields", "task", "lends"),
    [
        ("auto_sleep_granted", "exact", "resume_granted",
         {"authority": "sleep_readiness", "selected_by": "sleep_wake"},
         {"id": "r", "_budget_pause_resume": {"grant_id": "g1"}}, False),
        ("auto_sleep_resumed_handoff", "exact", "resumed",
         {"authority": "sleep_readiness", "consumed_at": 1.0},
         {"id": "r", "_budget_pause_resume": {"grant_id": "g1"}}, False),
        ("auto_authority_granted", "exact", "resume_granted",
         {"authority": "authority_readable", "selected_by": "authority_readable"},
         {"id": "r", "_budget_pause_resume": {"grant_id": "g1"}}, False),
        ("unknown_exact_not_repaired_by_handoff", "exact", "resume_granted",
         {"authority": "unexpected", "selected_by": "owner"},
         {"id": "r", "_budget_pause_resume": {"grant_id": "g1", "authority": "explicit_resume", "selected_by": "owner"}},
         False),
        ("null_exact_not_repaired_by_selection", "exact", "resumed",
         {"authority": None, "selected_by": "owner", "consumed_at": 1.0},
         {"id": "r", "_resume_selection": {"selected_by": "owner", "grant_id": "g1", "grant_generation": 1}},
         False),
        ("unknown_or_null_warm", "warm", "released", {"authority": None, "selected_by": "owner"}, {"id": "r"}, False),
        ("absent_exact_without_proof", "exact", "resume_granted", {},
         {"id": "r", "_budget_pause_resume": {"grant_id": "g1"}}, False),
        ("absent_exact_non_owner_selected_by", "exact", "resume_granted", {"selected_by": "child-1"},
         {"id": "r", "_budget_pause_resume": {"grant_id": "g1"}}, False),
        ("absent_warm_without_proof", "warm", "released", {}, {"id": "r"}, False),
        ("legacy_owner_exact_unconsumed", "exact", "resume_granted", {"selected_by": "owner"}, {"id": "r"}, True),
        ("legacy_owner_exact_handoff", "exact", "resumed", {"selected_by": "owner", "consumed_at": 1.0},
         {"id": "r", "_budget_pause_resume": {"grant_id": "g1"}}, True),
        ("legacy_owner_exact_retired_durable_only", "exact", "resumed",
         {"selected_by": "owner", "consumed_at": 1.0}, {}, False),
        ("legacy_owner_warm_live", "warm", "released", {"selected_by": "owner"}, {"id": "r"}, True),
        ("legacy_owner_warm_retired_durable_only", "warm", "released", {"selected_by": "owner"}, {}, False),
        ("modern_explicit_exact_unconsumed", "exact", "resume_granted",
         {"authority": "explicit_resume", "selected_by": "owner"}, {"id": "r"}, True),
        ("modern_explicit_exact_retained_selection", "exact", "resumed",
         {"authority": "explicit_resume", "consumed_at": 1.0},
         {"id": "r", "_resume_selection": {"selected_by": "owner", "grant_id": "g1", "grant_generation": 1}}, True),
        ("modern_explicit_warm_live", "warm", "released", {"authority": "explicit_resume"}, {"id": "r"}, True),
        ("modern_explicit_warm_retired_durable_only", "warm", "released", {"authority": "explicit_resume"}, {}, False),
    ],
    ids=lambda val: val if isinstance(val, str) else None,
)
def test_root_resume_grants_synthetic_provenance_table(case_id, kind, row_state, grant_fields, task, lends):
    from supervisor.events_budget import _root_resume_grants, resume_basis

    grant = {"grant_id": "g1", "generation": 1, **grant_fields}
    pause = ({"state": row_state, "pause_id": "p1", "resume_generation": 1, "grant": grant}
             if kind == "exact" else {})
    owner = ({"state": row_state, "fence_id": "f1", "generation": 1, "resume_grant": grant}
             if kind == "warm" else {})
    durable_id = {"grant_id": "g1", "generation": 1, "pause_id": "p1" if kind == "exact" else ""}
    state = {"task": task, "pause": pause, "owner_fence": owner, "latch": None,
             "basis": resume_basis("r", pause, owner)}
    assert _root_resume_grants(state) == (durable_id if lends else {}, durable_id), case_id


def test_automatic_sleep_wake_grants_no_new_child_selection_while_preserving_explicit_choice(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from supervisor import events_budget as eb
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests.test_restart_retention import _queued

    queue, workers, sup, ctx, limit_ctx, sent, events, _p1, first_grant, _cevt, _carrier, _second_pause = (
        _sleep_after_consumed_resume(tmp_path, monkeypatch, senders=["peer-a"])
    )
    for cid in ("prior-selected", "held-model", "held-owner"):
        write_task_result(tmp_path, cid, STATUS_SCHEDULED, chat_id=0, root_task_id="sleeper", parent_task_id="sleeper")
        row = _queued(cid, root_task_id="sleeper", parent_task_id="sleeper")
        eb.hold_budget_row(row, reason=eb.HOLD_SAVED_WORK, result_root=tmp_path)
        workers.PENDING.append(row)
    prior_child, held_model, held_owner = (next(r for r in workers.PENDING if r["id"] == cid)
                                           for cid in ("prior-selected", "held-model", "held-owner"))
    prior_child.pop(eb.BUDGET_HOLD_KEY)
    prior_child[eb.SELECTION_KEY] = {
        "selected_by": "sleeper", "selected_at": "2026-11-21T00:00:00+00:00", "by": {"actor": "ouroboros"},
        "root_grant_id": first_grant["grant_id"], "root_resume_generation": 1,
    }

    _mail(tmp_path, "sleeper", "ready", sender="peer-a")
    assert wake_ready_sleepers(queue)[0].get("ok") is True
    assert eb.live_root_resume_grant(queue, "sleeper", tmp_path) == {}
    assert queue.resume_budget_paused_task("held-model", selected_by="sleeper")["error"] == "root_resume_grant_missing"
    assert eb.budget_resume_dispatch_allowed(queue, prior_child) is True

    workers.assign_tasks()
    assert [t["id"] for t in sent] == ["sleeper"]
    handoff = sent[0]["_budget_pause_resume"]
    budget_pause.resume_paused_loop(
        limit_ctx.tools, budget_pause.load_budget_pause(ctx, handoff), [], {}, {},
        ctx._loop_mailbox_seen_ids, budget_remaining_usd=5.0,
    )
    assert eb.live_root_resume_grant(queue, "sleeper", tmp_path) == {}
    assert queue.resume_budget_paused_task("held-model", selected_by="sleeper")["error"] == "root_resume_grant_missing"
    _handle_consumed = next(evt for evt in events if evt.get("phase") == "consumed")
    eb._handle_budget_pause(_handle_consumed, sup)
    assert eb._root_resume_grants(eb._root_resume_state(queue, "sleeper", tmp_path)) == (
        {}, {"grant_id": handoff["grant_id"], "generation": 1, "pause_id": _second_pause["pause_id"]}
    )
    assert queue.resume_budget_paused_task("held-model", selected_by="sleeper")["error"] == "root_resume_grant_missing"
    assert eb.budget_hold_fact(held_model) is not None

    owner_choice = queue.resume_budget_paused_task("held-owner")
    assert owner_choice["ok"] is True and not held_owner[eb.SELECTION_KEY].get("root_grant_id")
    assert eb.budget_resume_dispatch_allowed(queue, held_owner) is True

    _result(tmp_path, "peer-b")
    ctx._model_sleep, ctx._owner_wait_requested, ctx._owner_wait_deadline_at = None, "", ""
    assert '"reason": "sleep_armed"' in _await_tool(ctx, mode="cold", senders=["peer-b"])
    with pytest.raises(budget_pause.BudgetPauseRequested) as third_sleep:
        budget_pause.enter_cold_sleep(limit_ctx)
    budget_pause.end_dispatch_fence("sleeper")
    eb.install_exact_budget_pause(sup, "sleeper", budget_pause.exact_pause_marker(third_sleep.value.pause)["checkpoint"])
    explicit = queue.resume_budget_paused_task("sleeper")
    assert explicit["ok"] is True
    assert eb.live_root_resume_grant(queue, "sleeper", tmp_path)["grant_id"] == explicit["grant_id"]
    assert queue.resume_budget_paused_task("held-model", selected_by="sleeper")["ok"] is True


@pytest.mark.parametrize("delivery", ["supervisor_first", "sleep_boundary_first", "deferred", "reply_lost",
                                      "receipt_missing", "file_write_failed", "consumed_at_latest_write",
                                      "definitely_unsent", "refused"])
def test_cold_sleep_observes_one_child_resume_before_the_next_park(tmp_path, monkeypatch, delivery):
    """Run a legitimate choice through the tool and supervisor, varying only transport/confirmation order."""
    import queue as std_queue

    from ouroboros import budget_pause, config, work_stop
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests.test_restart_retention import _queued

    submitted, handled, tries = [], [], []
    observed, rows = {}, {}
    original_read = work_stop.read_resume_attempt
    original_child_read = work_stop.read_child_resume_outcome
    original_keep_attempt = work_stop._keep_attempt

    def setup(ctx, sup, workers):
        for task_id in ("chosen-child", "other-child"):
            write_task_result(tmp_path, task_id, STATUS_SCHEDULED, chat_id=0,
                              root_task_id="sleeper", parent_task_id="sleeper", delegation_role="subagent")
            rows[task_id] = row = _queued(task_id, root_task_id="sleeper", parent_task_id="sleeper",
                                          delegation_role="subagent")
            eb.hold_budget_row(row, reason=eb.HOLD_SAVED_WORK, result_root=tmp_path)
            workers.PENDING.append(row)
        ctx.pending_events = []
        first = budget_pause.budget_pause_row(tmp_path, "sleeper")
        assert first["grant"]["consumed_at"]

        def apply():
            assert budget_pause.budget_pause_row(tmp_path, "sleeper")["pause_id"] == first["pause_id"]
            (request,) = submitted
            handled.append(request["request_id"])
            eb._handle_budget_resume_child(request, sup)
            if delivery == "consumed_at_latest_write":
                assert observed["consumed_at_latest_write"] == request["request_id"]
                assert not work_stop._child_resume_outcome_path(tmp_path, "sleeper", request["request_id"]).exists()

        def put(event):
            assert event["type"] == "budget_resume_child"
            tries.append(event["request_id"])
            if delivery == "definitely_unsent" or delivery == "deferred" and len(tries) == 1:
                raise std_queue.Full
            submitted.append(event)
            if delivery in {"supervisor_first", "receipt_missing", "refused"}:
                apply()
            if delivery == "reply_lost":
                raise BrokenPipeError("synthetic lost send reply")

        def read(root, requester, task_id, request_id):
            result = original_child_read(root, requester, task_id, request_id)
            if submitted and not handled:
                assert not result
                apply()  # the body observes no answer until this original request is handled
            return result

        if delivery == "receipt_missing":
            monkeypatch.setattr(work_stop, "_keep_attempt", lambda *_args: False)
        if delivery in {"receipt_missing", "file_write_failed"}:
            monkeypatch.setattr(work_stop, "keep_child_resume_outcome", lambda *_args: None)
        if delivery == "consumed_at_latest_write":
            def keep_then_consume(root, task_id, record):
                kept = original_keep_attempt(root, task_id, record)
                if task_id == "chosen-child" and (request_id := record.get("request_id")):
                    assert original_child_read(root, "sleeper", task_id, request_id)["ok"] is True
                    work_stop.retire_child_resume_outcome(root, "sleeper", request_id)
                    observed["consumed_at_latest_write"] = request_id
                return kept

            monkeypatch.setattr(work_stop, "_keep_attempt", keep_then_consume)
        if delivery == "refused":
            # An ordinary independent owner Resume already released the target.
            from supervisor.queue_transitions import resume_budget_paused_task
            assert resume_budget_paused_task("chosen-child")["ok"]
        if delivery in {"receipt_missing", "definitely_unsent"}:
            monkeypatch.setattr(config, "CHILD_RESUME_CONFIRM_WAIT_SEC", 0.0)
        monkeypatch.setattr(work_stop, "read_child_resume_outcome", read)
        monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_args: None)
        ctx.event_queue.put_nowait = put
        observed["reply"] = join_ledger._resume_child_task(ctx, "chosen-child", reason="continue this ordinary work")
        observed["pause_id"] = first["pause_id"]

    expects_park = delivery not in {"receipt_missing", "definitely_unsent", "refused"}
    queue, _workers, _sup, ctx, limit, _sent, _events, _p1, _grant, _cevt, _carrier, second = (
        _sleep_after_consumed_resume(tmp_path, monkeypatch, before_second=setup,
                                     expect_second_park=expects_park, senders=["peer-a"])
    )
    assert len(set(tries)) == 1 and len(tries) == (2 if delivery in {"deferred", "definitely_unsent"} else 1), observed
    assert not ctx.pending_events, "no later flush can submit an ambiguous or already sent choice"
    assert len(submitted) == len(handled) == (0 if delivery == "definitely_unsent" else 1)
    if delivery == "receipt_missing":
        assert rows["chosen-child"].get(eb.SELECTION_KEY), "the operation happened but its receipt is missing"
    if delivery == "refused":
        refusal = original_read(tmp_path, "chosen-child")
        assert refusal["request_id"] == handled[0] and refusal["ok"] is False
    if delivery == "reply_lost":
        assert "unconfirmed" in observed["reply"].lower()
    if expects_park:
        record = original_read(tmp_path, "chosen-child")
        assert record["request_id"] == handled[0] and record["ok"] is True
        assert second["pause_id"] != observed["pause_id"]
        _mail(tmp_path, "sleeper", "ready", sender="peer-a")
        assert wake_ready_sleepers(queue)[0]["ok"] is True
        assert eb.budget_resume_dispatch_allowed(queue, rows["chosen-child"])
        assert not eb.live_root_resume_grant(queue, "sleeper", tmp_path)
        assert eb.budget_hold_fact(rows["other-child"])
    else:
        assert budget_pause.budget_pause_row(tmp_path, "sleeper")["pause_id"] == observed["pause_id"]
        notice = limit.messages[-1]["content"]
        assert "cold sleep was not taken" in notice and tries[0] in notice
        assert {"receipt_missing": "unconfirmed", "definitely_unsent": "was not submitted", "refused": "was not granted"}[delivery] in notice


@pytest.mark.parametrize("outcome", ["lineage_refused", "unknown"])
def test_child_resume_consumes_only_known_answer_and_default_wait_keeps_the_process(tmp_path, monkeypatch, outcome):
    from ouroboros import budget_pause, config, store, work_stop
    from supervisor import events_budget as eb, queue_transitions

    monkeypatch.setattr(config, "CHILD_RESUME_CONFIRM_WAIT_SEC", 0.0)
    # Set up the already-resumed sleeper; the second park is the action under test,
    # and must not run until there is a tracked child selection to protect it from.
    _, _, _, ctx, limit, _, _, first, *_ = _sleep_after_consumed_resume(tmp_path, monkeypatch, park_second=False)
    request = {"type": "budget_resume_child", "requested_by": "sleeper", "task_id": "chosen-child",
               "request_id": "ordinary-child-selection"}
    ctx._model_sleep, ctx._owner_wait_requested = None, ""
    ctx._child_resumes_before_sleep = {request["request_id"]: (request, "live")}
    from ouroboros import update_generation_facts

    monkeypatch.setattr(update_generation_facts, "_rss", lambda: (300 * 2 ** 20, "current"))
    kept = json.loads(_await_tool(ctx, senders=["peer-a"]))  # no mode named: the process stays, and says what it holds
    assert kept["mode"] == "warm" and kept["kept_process"] and kept["process_memory"] == "300 MiB (resident size at arming)"
    assert ctx._child_resumes_before_sleep
    ctx._model_sleep, ctx._owner_wait_requested = None, ""

    calls = []

    def lost_reply(*args, **kwargs):
        calls.append(kwargs["request_id"])
        raise RuntimeError("synthetic lost reply after transition")

    monkeypatch.setattr(queue_transitions, "resume_budget_paused_task", lost_reply)
    row = {"id": "chosen-child", "parent_task_id": "sleeper"} if outcome == "unknown" else {}
    sup = SimpleNamespace(DRIVE_ROOT=tmp_path, PENDING=[row], RUNNING={}, bridge=SimpleNamespace(push_log=lambda _: None))
    monkeypatch.setattr(eb, "_address_ctx", lambda *_: None)
    with store.open_store(tmp_path, write=True):
        if outcome == "unknown":
            with pytest.raises(RuntimeError, match="synthetic lost reply"):
                eb._handle_budget_resume_child(request, sup)
        else:
            eb._handle_budget_resume_child(request, sup)
    assert '"mode": "cold"' in _await_tool(ctx, mode="cold", senders=["peer-a"])
    budget_pause.enter_cold_sleep(limit)
    notice = limit.messages[-1]["content"]
    assert "cold sleep was not taken" in notice and request["request_id"] in notice
    assert budget_pause.budget_pause_row(tmp_path, "sleeper")["pause_id"] == first["pause_id"]
    remains = work_stop.read_child_resume_outcome(tmp_path, "sleeper", "chosen-child", request["request_id"])
    if outcome == "unknown":
        assert "unconfirmed" in notice and remains["ok"] is None and calls == [request["request_id"]]
        assert request["request_id"] in ctx._child_resumes_before_sleep
    else:
        assert "not_a_budget_paused_descendant" in notice and not remains and not calls
        assert not ctx._child_resumes_before_sleep


@pytest.mark.parametrize("case", ["late_grant", "later_owner_door", "child_ended", "still_unconfirmed",
                                  "buffered_prefix", "buffered_uncertain_drain", "refused_once", "unsent_once"])
def test_child_resume_outcome_across_cold_retry(tmp_path, monkeypatch, case):
    import queue as std_queue
    from ouroboros import budget_pause, config, model_sleep, owner_wait, work_stop
    from ouroboros.control_actor import owner_door
    from ouroboros.task_results import STATUS_COMPLETED, STATUS_SCHEDULED, write_task_result
    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests.test_restart_retention import _queued

    attempted, submitted, handled = [], [], []
    ordinary = [{"type": "send_message", "text": word, "system_type": "main_notice"}
                for word in ("first", "second")]
    buffered = case.startswith("buffered_")
    rows = {}

    def handle(sup, request):
        handled.append(request["request_id"])
        eb._handle_budget_resume_child(request, sup)

    def before_cold(ctx, sup, workers):
        for tid in ("chosen-child", "other-child"):
            write_task_result(tmp_path, tid, STATUS_SCHEDULED, chat_id=0, root_task_id="sleeper",
                              parent_task_id="sleeper", delegation_role="subagent")
            rows[tid] = row = _queued(tid, root_task_id="sleeper", parent_task_id="sleeper",
                                      delegation_role="subagent")
            eb.hold_budget_row(row, reason=eb.HOLD_SAVED_WORK, result_root=tmp_path)
            workers.PENDING.append(row)
        ctx.pending_events = list(ordinary) if buffered else []
        if case == "refused_once":
            # A separate, ordinary owner action has already released this hold.
            from supervisor.queue_transitions import resume_budget_paused_task

            assert resume_budget_paused_task("chosen-child")["ok"]

        def put(event):
            attempted.append(event["request_id"])
            if buffered or case == "unsent_once":
                raise std_queue.Full
            submitted.append(event)
            if case == "refused_once":
                handle(sup, event)
            else:
                raise BrokenPipeError("synthetic lost submission reply")

        ctx.event_queue.put_nowait = put
        assert join_ledger._resume_child_task(ctx, "chosen-child", reason="continue this ordinary work")

    monkeypatch.setattr(config, "CHILD_RESUME_CONFIRM_WAIT_SEC", 0.0)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_args: None)
    q, _workers, sup, ctx, limit, _sent, _events, first, *_ = _sleep_after_consumed_resume(
        tmp_path, monkeypatch, before_second=before_cold, expect_second_park=False, senders=["peer-a"])
    request_id = attempted[0]
    notice = limit.messages[-1]["content"]
    assert "cold sleep was not taken" in notice and request_id in notice
    assert budget_pause.budget_pause_row(tmp_path, "sleeper")["pause_id"] == first["pause_id"]
    assert ("queued behind" if buffered else {"refused_once": "was not granted",
            "unsent_once": "was not submitted"}.get(case, "unconfirmed")) in notice

    if case in {"late_grant", "later_owner_door", "child_ended"}:
        if case == "child_ended":
            _workers.PENDING.remove(rows["chosen-child"])
            write_task_result(tmp_path, "chosen-child", STATUS_COMPLETED)
        handle(sup, submitted[0])  # the one original event lands between the two park attempts
    if case in {"later_owner_door", "still_unconfirmed"}:
        # A different door writes a newer answer, even when our request did not arrive.
        with owner_door("api_task_resume"):
            other = q.resume_budget_paused_task("chosen-child")
        if case == "still_unconfirmed":
            assert other["ok"] is True
    if buffered:
        assert ctx.pending_events[:2] == ordinary
        assert len(ctx.pending_events) == 3 and ctx.pending_events[2]["request_id"] == request_id
        sent = []

        def put(event):
            sent.append(event)
            if event["type"] == "budget_resume_child":
                submitted.append(event)
                handle(sup, event)
                if case == "buffered_uncertain_drain":
                    raise BrokenPipeError("synthetic lost drain reply")

        # Exercise the real warm wait's FIFO drain. The synthetic scheduler returns
        # this wait immediately; it never handles the ordinary notices externally.
        commands = SimpleNamespace(get=lambda timeout: {**sent[-1], "phase": "resume_granted"})

        def drain():
            return owner_wait.worker_owner_wait(0, commands, SimpleNamespace(put=put), ctx, {"wait_id": "test-wait"})

        if case == "buffered_uncertain_drain":
            with pytest.raises(BrokenPipeError, match="lost drain reply"):
                drain()
        else:
            with monkeypatch.context() as warm:
                warm.setattr(model_sleep, "cold_blockers", lambda *_a, **_kw: [{"kind": "local_service"}])
                warm.setattr("ouroboros.tools.control_events.child_resume_sleep_gaps",
                             lambda *_a: pytest.fail("default warm sleep must not poll cold confirmation"))
                assert '"mode": "warm"' in _await_tool(ctx, senders=["peer-a"])
                budget_pause.enter_cold_sleep(limit)
                drain()
        assert [event["text"] for event in sent[:2]] == ["first", "second"]
        assert [event["type"] for event in sent[2:]] == (["budget_resume_child"] if case == "buffered_uncertain_drain"
                                                        else ["budget_resume_child", "owner_wait"])
    assert not ctx.pending_events
    exact = work_stop.read_resume_attempt(tmp_path, "chosen-child")
    if buffered or case in {"late_grant", "refused_once"}:
        assert exact["request_id"] == request_id and exact["ok"] is (case != "refused_once")
    elif case in {"later_owner_door", "still_unconfirmed"}:
        assert exact["by"] == {"actor": "owner"} and not exact.get("request_id")
    else:
        assert not exact

    assert '"reason": "sleep_armed"' in _await_tool(ctx, mode="cold", senders=["peer-a"])
    if case == "child_ended":
        budget_pause.enter_cold_sleep(limit)
        notice = limit.messages[-1]["content"]
        assert request_id in notice and "not_a_budget_paused_descendant" in notice
        assert "unconfirmed" not in notice and not ctx._child_resumes_before_sleep
        assert '"reason": "sleep_armed"' in _await_tool(ctx, mode="cold", senders=["peer-a"])
    if case == "still_unconfirmed":
        budget_pause.enter_cold_sleep(limit)
        assert request_id in limit.messages[-1]["content"] and "unconfirmed" in limit.messages[-1]["content"]
        assert budget_pause.budget_pause_row(tmp_path, "sleeper")["pause_id"] == first["pause_id"]
        assert request_id in ctx._child_resumes_before_sleep
    else:
        with pytest.raises(budget_pause.BudgetPauseRequested) as second:
            budget_pause.enter_cold_sleep(limit)
        budget_pause.end_dispatch_fence("sleeper")
        assert second.value.pause["pause_id"] != first["pause_id"]
        eb.install_exact_budget_pause(sup, "sleeper", budget_pause.exact_pause_marker(second.value.pause)["checkpoint"])
        _mail(tmp_path, "sleeper", "ready", sender="peer-a")
        assert wake_ready_sleepers(q)[0]["ok"] is True
        assert not eb.live_root_resume_grant(q, "sleeper", tmp_path)
        assert not ctx._child_resumes_before_sleep
    processed = buffered or case in {"late_grant", "later_owner_door", "child_ended", "refused_once"}
    assert handled == ([request_id] if processed else [])
    assert [event["request_id"] for event in submitted] == ([] if case == "unsent_once" else [request_id])
    assert attempted == [request_id] * (2 if case == "unsent_once" else 1)
    assert eb.budget_hold_fact(rows["other-child"])


@pytest.mark.parametrize("boundary", ["ready", "observe", "veto", "grant"])
def test_sleep_contention_is_local_to_one_sleeper_and_preserves_the_batch(tmp_path, monkeypatch, boundary):
    from ouroboros import budget_pause, store
    from supervisor import sleep_wake

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    for name in ("first", "busy", "last"):
        _cold_park(tmp_path, monkeypatch, workers, task_id=name, wake_at="2099-01-01T00:00:00+00:00")
        _mail(tmp_path, name, "wake", kind="owner_text")
    probes = []
    write, observe, veto = budget_pause.set_budget_pause, budget_pause.observe_task_runs, sleep_wake._vetoed

    def probe(name, point):
        if name == "busy" and boundary == point:
            probes.append(store.bounded_wait(10))
            raise store.StoreBusy("busy", reason="contention")

    def writing(root, tid, row, **kw):
        assert not queue._queue_lock._is_owned()
        probe(tid, "grant" if row["state"] == "resume_granted" else "ready")
        return write(root, tid, row, **kw)

    def observing(root, tid, **kw):
        probe(tid, "observe")
        return observe(root, tid, **kw)

    def vetoing(q, task):
        probe(task["id"], "veto")
        return veto(q, task)

    with monkeypatch.context() as busy:
        busy.setattr(budget_pause, "set_budget_pause", writing)
        busy.setattr(budget_pause, "observe_task_runs", observing)
        busy.setattr(sleep_wake, "_vetoed", vetoing)
        outcomes = sleep_wake.wake_ready_sleepers(queue)
    assert probes == [0]
    assert {item["task_id"] for item in outcomes if item.get("ok")} == {"first", "last"}
    blocked = next(t for t in queue.PENDING if t["id"] == "busy")
    assert "_budget_pause" in blocked and "_budget_pause_resume" not in blocked
    [resumed] = sleep_wake.wake_ready_sleepers(queue)
    assert resumed["task_id"] == "busy" and resumed["ok"]
    assert not sleep_wake.wake_ready_sleepers(queue)


@pytest.mark.parametrize("later", ["uncarried", "manual", "staged", "running", "new_pause", "rollback_busy", "moved"])
def test_only_an_orphaned_automatic_grant_of_this_pause_is_recovered(tmp_path, monkeypatch, later):
    from ouroboros import budget_pause as bp, store
    from supervisor.sleep_wake import wake_ready_sleepers

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    _cold_park(tmp_path, monkeypatch, workers, wake_at="2099-01-01T00:00:00+00:00")
    _mail(tmp_path, "sleeper", "wake", kind="owner_text")
    task, = q.PENDING
    write = bp.set_budget_pause
    proposal = {}

    def disputed(root, tid, row, **kw):
        if row["state"] == "resume_granted":
            write(root, tid, row, **kw)
            proposal.update(task["_budget_pause_resume"])
            if later == "moved":
                q.PENDING[:] = [task.copy()]
                return row  # the new carrier holds the exact proposed grant
            if later == "rollback_busy":
                q.PENDING[:] = [task.copy()]
                q.PENDING[0].pop("_budget_pause_resume")
                return row  # original carrier vanished between the CAS and its confirmation
            error = store.StoreBusy("commit outcome unknown", reason="contention")
            error.rollback_confirmed = False
            raise error
        if proposal:
            if later != "rollback_busy":
                pytest.fail("tried to withdraw a carried grant")
            raise store.StoreBusy("rollback busy", reason="contention")
        return write(root, tid, row, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(bp, "set_budget_pause", disputed)
        assert not wake_ready_sleepers(q, only="sleeper")[0]["ok"]
    task, = q.PENDING
    before = bp.budget_pause_row(tmp_path, "sleeper")
    assert before["state"] == "resume_granted" and before["grant"]["grant_id"] == proposal["grant_id"]
    assert "_budget_pause" in task and task.get("_budget_pause_resume") == (proposal if later == "moved" else None)
    if later == "manual":
        before["grant"].update(selected_by="owner", authority="explicit_resume")
        write(tmp_path, "sleeper", before)
    elif later == "staged":
        task["_budget_pause_resume"] = proposal
    elif later == "running":
        q.RUNNING["sleeper"] = {"task": {"id": "sleeper", "_budget_pause_resume": proposal}}
    elif later == "new_pause":
        task["_budget_pause"]["checkpoint"]["pause_id"] = "other"
    outcomes = wake_ready_sleepers(q, only="sleeper")
    after = bp.budget_pause_row(tmp_path, "sleeper")
    if later in {"uncarried", "rollback_busy"}:
        assert outcomes[0]["ok"] and outcomes[0]["grant_generation"] == 2
        assert after["grant"]["grant_id"] == task["_budget_pause_resume"]["grant_id"] != proposal["grant_id"]
        assert before["sleep_ready"] == after["sleep_ready"]
        assert not wake_ready_sleepers(q, only="sleeper")
    else:
        assert outcomes == [] and after == before and "_budget_pause" in task
