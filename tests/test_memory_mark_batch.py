"""memory_mark: batch release has one reason and accounts for every id, including partial failures; the tool's
own text names who sees a mark."""
import contextlib
import errno
import inspect
import json
import os
from datetime import timedelta
from types import SimpleNamespace

import pytest

from ouroboros import chronicle_store, store as sqlite
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.deadline_utils import utc_now
from ouroboros.platform_layer import acquire_exclusive_file_lock
from ouroboros.tools.chronicle import _chronicle_write, _memory_mark, _memory_read, chronicle_tools
from ouroboros.tools.registry import ToolContext
from tests._chronicle_busy import _Pauses, _can_begin, _work


def marks(root):
    ctx, _, ids = _work(root)
    return ctx, ids


def test_release_accounts_for_successes_and_refusals_and_uses_one_reason(tmp_path):
    ctx, ids = marks(tmp_path)
    result = json.loads(_memory_mark(ctx, release_ids=[ids[0], "missing", ids[1]], reason="considered together"))
    assert not result["ok"] and result["reason"] == "partial"
    assert result["released_ids"] == ids[:2]
    assert [item["id"] for item in result["refused"]] == ["missing"]
    assert all(item["reason"] and item["detail"] for item in result["refused"])
    store = ChronicleStore(tmp_path)
    assert [mark["id"] for mark in store.active_marks("1")] == ids[2:]
    releases = [r for r in store.records() if r["kind"] == "mark_release"]
    assert [r["reason"] for r in releases] == ["considered together"] * 2
    success = json.loads(_memory_mark(ctx, release_ids=ids[2:], reason="also done"))
    assert success["ok"] and success["released_ids"] == ids[2:] and success["refused"] == []


@pytest.mark.parametrize("bad", [[], "one", ["same", "same"]])
def test_invalid_arrays_do_not_release_anything(tmp_path, bad):
    ctx, ids = marks(tmp_path)
    assert "TOOL_ARG_ERROR" in _memory_mark(ctx, release_ids=bad, reason="done")
    assert [m["id"] for m in ChronicleStore(tmp_path).active_marks("1")] == ids


def test_release_cannot_be_mixed_with_another_operation_or_aliased(tmp_path):
    ctx, ids = marks(tmp_path)
    for other in ({"task_id": "task0001"}, {"mark_id": ids[0], "visibility": "meaning"}):
        assert "TOOL_ARG_ERROR" in _memory_mark(ctx, release_ids=ids, reason="done", **other)
    schemas = {entry.name: entry.schema["parameters"]["properties"] for entry in chronicle_tools()}
    assert schemas["memory_mark"]["release_ids"]["type"] == "array"
    assert "release_id" not in schemas["memory_mark"]
    assert "release_mark_ids" not in schemas["chronicle_write"]
    with pytest.raises(TypeError):
        _memory_mark(ctx, release_id=ids[0], reason="old argument")
    assert [m["id"] for m in ChronicleStore(tmp_path).active_marks("1")] == ids


def test_io_failure_does_not_hide_the_other_results(tmp_path, monkeypatch):
    ctx, ids = marks(tmp_path)
    original = ChronicleStore.release_mark

    def release(store, mark_id, author, reason):
        if mark_id == ids[1]:
            raise OSError("temporarily unavailable")
        return original(store, mark_id, author, reason)

    monkeypatch.setattr(ChronicleStore, "release_mark", release)
    result = json.loads(_memory_mark(ctx, release_ids=ids, reason="done"))
    assert result["released_ids"] == [ids[0], ids[2]]
    assert result["refused"] == [{"id": ids[1], "reason": "unavailable", "detail": "temporarily unavailable"}]


def _fail_next_append_after_close(monkeypatch, journal):
    from ouroboros import utils

    open_append, close = utils._open_jsonl_append, os.close
    pending = []

    def remember(path):
        if path == journal and not pending:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0))
            pending.append(fd)
            return fd
        return open_append(path)

    def close_once(fd):
        close(fd)
        if pending and fd == pending[0]:
            pending[0] = None  # descriptor numbers can be reused
            raise OSError(errno.EIO, "late chronicle close")

    monkeypatch.setattr(utils, "_open_jsonl_append", remember)
    monkeypatch.setattr(os, "close", close_once)


def test_batch_release_separates_unconfirmed_late_close_from_saved_and_refused(tmp_path, monkeypatch):
    ctx, ids = marks(tmp_path)
    store = ChronicleStore(tmp_path)
    _fail_next_append_after_close(monkeypatch, store.log_path)

    result = json.loads(_memory_mark(ctx, release_ids=[ids[0], "missing", ids[1]], reason="done"))

    assert not result["ok"] and result["reason"] == "partial"
    assert result["released_ids"] == [ids[1]]
    assert [row["id"] for row in result["refused"]] == ["missing"]
    [unknown] = result["unconfirmed"]
    assert unknown["id"] == ids[0]
    [record_id] = unknown["record_ids"]
    assert record_id != ids[0] and "memory_read" in unknown["detail"]
    assert store.get(record_id)["target_id"] == ids[0]
    assert [row["id"] for row in store.active_marks("1")] == ids[2:]


@pytest.mark.parametrize("operation", ["mark", "mark_view", "note"])
def test_single_chronicle_write_reports_unconfirmed_record_after_late_close(tmp_path, monkeypatch, operation):
    ctx, ids = marks(tmp_path)
    store = ChronicleStore(tmp_path)
    _fail_next_append_after_close(monkeypatch, store.log_path)
    if operation == "note":
        response = _chronicle_write(ctx, kind="note", text="possibly saved")
    elif operation == "mark_view":
        response = _memory_mark(ctx, mark_id=ids[0], visibility="meaning", reason="enough")
    else:
        response = _memory_mark(ctx, task_id="task0001", text="possibly saved")
    result = json.loads(response)
    assert not result["ok"] and result["reason"] == "write_unconfirmed" and result["operation"] == operation
    [record_id] = result["record_ids"]
    observed = store.get(record_id)  # recovery establishes visibility independently of the write receipt
    assert observed["kind"] == operation
    if operation == "mark_view":
        assert result["mark_id"] == observed["target_id"] == ids[0] != record_id
    else:
        assert observed["text"] == "possibly saved"


def test_fsync_failure_does_not_confirm_a_visible_chronicle_record(tmp_path, monkeypatch):
    ctx, _ids = marks(tmp_path)
    store = ChronicleStore(tmp_path)
    fsync, journal = os.fsync, store.log_path.stat()

    def fail_on_journal(fd):
        if os.path.samestat(os.fstat(fd), journal):
            raise OSError(errno.EIO, "chronicle sync")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_on_journal)
    result = json.loads(_chronicle_write(ctx, kind="note", text="visible after failed sync"))
    assert not result["ok"] and result["reason"] == "write_unconfirmed"
    [record_id] = result["record_ids"]
    assert store.get(record_id)["text"] == "visible after failed sync"


def test_the_mark_tool_text_says_who_sees_a_mark_on_every_route():
    """memory_mark's own text names the readers the view really gives a mark (memory_view.ROLE_DEFAULTS) and that the
    owner's chat shows nothing of it; the fact lives in the description, which direct OpenAI routes carry whole
    (test_openai_chat_custom_contract.test_actual_profile_catalogs_carry_every_tool_lead_whole)."""
    from ouroboros.memory_view import ROLE_DEFAULTS

    schema = {entry.name: entry.schema for entry in chronicle_tools()}["memory_mark"]
    reach = ("A room mark (the default scope) is in view of every integrating focus and of that room's helpers and "
             "session starts, a global one of every focus, helper and session start: ")
    assert reach in schema["description"] and "; a mark adds nothing to my human's chat." in schema["description"]
    # What a release does to my human's row, read where the code makes it (the marked-row test below).
    assert ("If I release a mark on my human's row, it stops bringing the row when the host next gathers their words "
            "for a work; other sources may still carry it") in schema["description"]
    assert ("Only a chat-row target carries one of my human's rows, a source addressed by a row included; a mark on "
            "a task or a record carries none.") in schema["description"]
    integrating = {role for role, spec in ROLE_DEFAULTS.items() if spec.marks == "all"}
    helpers = {role for role, spec in ROLE_DEFAULTS.items() if spec.marks == "room_and_global"}
    assert integrating == {"integrator", "consciousness", "presence"} and helpers == {"child", "nanny"}
    anchor = schema["parameters"]["properties"]["anchor"]["description"]
    assert anchor.startswith("Optional action this mark is tied to:")
    assert "meets me at" not in anchor
    # The reach differs by scope, so the description names the scope a mark gets when none is given (`reach`
    # above), and that scope is the handler's own default.
    assert inspect.signature(_memory_mark).parameters["scope"].default == "room"


def test_a_mark_lands_where_its_schema_says_when_no_room_is_named(tmp_path):
    """The mark schema's room default is the handler's on both paths: a record's mark lands in that record's room,
    any other target's in this task's room; either is a room mark when no scope is given."""
    here = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1)
    other = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0002", current_chat_id=7)
    note = json.loads(_chronicle_write(other, kind="note", text="a note of room seven"))
    by_record = json.loads(_memory_mark(here, node_id=note["node_id"], text="keep"))
    by_task = json.loads(_memory_mark(here, task_id="task0001", text="keep"))
    assert (by_record["room_id"], by_task["room_id"]) == ("7", "1")
    assert by_record["scope"] == by_task["scope"] == "room"
    schema = {entry.name: entry.schema for entry in chronicle_tools()}["memory_mark"]
    room = schema["parameters"]["properties"]["room_id"]["description"]
    assert room.endswith("Default: the record's room for a node_id target, else this task's own room.")


def test_a_marked_row_of_my_human_travels_to_the_work_readers_and_my_own_view_shows_the_mark(tmp_path):
    """What the description states, read where the code makes it. A mark on a chat row of my human's own words puts
    that row, verbatim and dated, into the set every helper, session, plan council and reviewer of a work in the
    mark's room reads (``owner_words.work_words``): a Main mark reaches each work outside the Projects and no
    Project work, a global mark every work; a mark on a row of mine, a task or a record carries nothing. My own view
    shows who spoke in the marked row, their quoted words while visibility is full, and the mark's text as mine
    (``memory_view_marks.mark_lines``).
    A release ends that mark's carriage while the mark, its reason and the row stay readable, and another mark on the
    same row keeps carrying it."""
    from ouroboros import chat_chain, dialogue_store as ds, memory_view as mv, owner_words as ow
    from ouroboros.projects_registry import bind_task_to_project, create_project

    ts = "2026-11-10T09:30:00+00:00"
    ds.append(tmp_path, "chat", {"ts": ts, "direction": "in", "chat_id": 1, "text": "Keep the old cookie name",
                                 "client_message_id": "cm-1", "task_id": ""})
    ds.append(tmp_path, "chat", {"ts": ts, "direction": "out", "chat_id": 1, "text": "I will rename the cookie",
                                 "client_message_id": "out-1", "task_id": "root0001"})
    rows = {row.get("client_message_id"): chat_chain.format_address(address)
            for address, row, _pos in chat_chain.iter_rows(tmp_path)}
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1)
    theirs = json.loads(_memory_mark(ctx, address=rows["cm-1"], text="Their standing ask", quote="old cookie"))
    assert json.loads(_memory_mark(ctx, address=rows["out-1"], text="My own promise"))["ok"]
    assert json.loads(_memory_mark(ctx, task_id="root0001", text="A lesson on my own task"))["ok"]
    note = json.loads(_chronicle_write(ctx, kind="note", text="A note of my own"))
    assert json.loads(_memory_mark(ctx, node_id=note["node_id"], text="A lesson on my own note"))["ok"]
    room = create_project(tmp_path, "quotas", name="Quotas")["chat_id"]
    bind_task_to_project(tmp_path, "work0003", "quotas", room, origin={"absent": "system"})

    def carried(task_id):
        work = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task_id, current_chat_id=1)
        return [(row["carrier"], row["ts"], row["text"]) for row in ow.work_words(work)[0]]

    def my_marks():  # the marking root's own rendered view, its marks section
        task = {"id": "root0001", "chat_id": 1}
        view = mv.render_room(mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path)))
        return view.split("## Marks I keep in view", 1)[1].split("\n## ", 1)[0]

    assert carried("work0002") == [("marked", ts, "Keep the old cookie name")]  # mine stays out
    assert carried("work0003") == []  # a Main mark is no Project work's
    shown = my_marks()
    assert f"[My human; {rows['cm-1']}]: \"old cookie\" (10 of 24 characters)\n  Mine: Their standing ask — marked by " in shown
    assert "Keep the old cookie name" not in shown  # the row's words travel to the others, not into my mark
    assert json.loads(_memory_mark(ctx, mark_id=theirs["mark_id"], visibility="meaning", reason="meaning only"))["ok"]
    assert f"Their standing ask — on [My human; {rows['cm-1']}]; marked by " in my_marks() and "old cookie" not in my_marks()
    twin = json.loads(_memory_mark(ctx, address=rows["cm-1"], text="The same ask, read again"))
    assert json.loads(_memory_mark(ctx, release_ids=[theirs["mark_id"]], reason="scope it wider"))["ok"]
    assert carried("work0002") == [("marked", ts, "Keep the old cookie name")]  # another mark still carries the row
    assert json.loads(_memory_mark(ctx, release_ids=[twin["mark_id"]], reason="read again in the global one"))["ok"]
    assert carried("work0002") == []  # released: the row no longer rides with this work's words
    released = _memory_read(ctx, node_id=theirs["mark_id"])
    assert "Their standing ask" in released and "scope it wider" in released  # the mark and its reason stay readable
    by_address = _memory_read(ctx, room_id="1", rows=True, **{"from": rows["cm-1"], "to": rows["cm-1"]})
    assert "Keep the old cookie name" in by_address  # the row itself, read by its own address after the release
    assert json.loads(_memory_mark(ctx, address=rows["cm-1"], text="For every work", scope="global"))["ok"]
    assert carried("work0003") == [("marked", ts, "Keep the old cookie name")]  # a global mark: every work


@pytest.mark.parametrize("end", ["stop", "deadline", "budget"])
def test_freeing_the_lock_as_the_wait_ends_never_admits_a_late_release(tmp_path, monkeypatch, end):
    ctx, store, ids = _work(tmp_path)
    original = ChronicleStore.release_mark
    attempts = []
    with contextlib.ExitStack() as reader:
        def release(mine, mark, *args):
            if mark == ids[1]:
                reader.enter_context(store._index())
            return original(mine, mark, *args)

        def acquire(*args, **kw):
            attempts.append(1)
            return acquire_exclusive_file_lock(*args, **kw)

        def meanwhile(n):
            reader.close()
            if end == "stop":
                # Even if the Stop is seen only once, it ends this call.
                reasons = iter(("cancelled",))
                ctx.model_wait_context = SimpleNamespace(control_reason=lambda: next(reasons, None))
            if end == "deadline":
                ctx.task_metadata["deadline_at"] = (utc_now() - timedelta(seconds=1)).isoformat()
                ctx.model_wait_context = SimpleNamespace(control_reason=lambda: None)

        monkeypatch.setattr(ChronicleStore, "release_mark", release)
        monkeypatch.setattr(chronicle_store, "acquire_exclusive_file_lock", acquire)
        pauses = _Pauses(monkeypatch, meanwhile, PAUSE_SEC=60 if end == "budget" else 1)
        answer = json.loads(_memory_mark(ctx, release_ids=ids, reason="done"))
    assert len(pauses.slept) == 1 and len(attempts) == 2
    assert answer["released_ids"] == ids[:1] and answer["reason"] == "partial"
    assert [each["id"] for each in answer["refused"]] == ids[1:]
    assert "nothing was written" not in str(answer)
    assert [mark["id"] for mark in store.active_marks()] == ids[1:]


@pytest.mark.parametrize("end", ["stop", "deadline"])
def test_a_control_that_changed_during_begin_exclusive_prevents_the_append(tmp_path, monkeypatch, end):
    ctx, store, ids = _work(tmp_path)
    before, begins = store.log_path.read_bytes(), []
    execute = sqlite._StoreConnection.execute

    def after_begin(db, sql, *args):
        result = execute(db, sql, *args)
        if sql == "BEGIN EXCLUSIVE":
            begins.append(1)
            if end == "stop":
                ctx.model_wait_context = SimpleNamespace(control_reason=lambda: "cancelled")
            else:
                ctx.task_metadata["deadline_at"] = (utc_now() - timedelta(seconds=1)).isoformat()
        return result

    monkeypatch.setattr(sqlite._StoreConnection, "execute", after_begin)
    answer = json.loads(_memory_mark(ctx, release_ids=ids, reason="done"))
    assert begins == [1] and not answer["released_ids"] and [row["id"] for row in answer["refused"]] == ids
    assert store.log_path.read_bytes() == before and _can_begin(store) and not store.lock_path.exists()


@pytest.mark.parametrize("ends_it, waited", [("nothing", 60), ("a Stop", 20), ("controls nobody can read", 60), ("the deadline", 1)])
def test_a_batch_has_one_allowance_which_a_stop_or_the_deadline_ends(tmp_path, monkeypatch, ends_it, waited):
    ctx, store, ids = _work(tmp_path)
    pauses, before = _Pauses(monkeypatch, PAUSE_SEC=20), store.log_path.read_bytes()
    if ends_it == "the deadline":  # already inside the time kept for the final answer
        ctx.task_metadata["deadline_at"] = (utc_now() + timedelta(seconds=100)).isoformat()
    elif ends_it != "nothing":
        ctx.model_wait_context = SimpleNamespace(control_reason=lambda: {"a Stop": "cancelled" if pauses.slept else None}[ends_it])
    with store._index():
        answer = json.loads(_memory_mark(ctx, release_ids=ids, reason="done"))
    assert [(each["id"], each["reason"]) for each in answer["refused"]] == [(ident, "unavailable") for ident in ids]
    cause = "cancelled" if ends_it == "a Stop" else "expired"
    assert all(cause in each["detail"] for each in answer["refused"]), answer
    assert sum(pauses.slept) == waited and store.log_path.read_bytes() == before
    ctx.model_wait_context = None
    assert json.loads(_memory_mark(ctx, release_ids=ids, reason="done"))["released_ids"] == ids


@pytest.mark.parametrize("task, scope, stopped", [("child", "cascade", True), ("child", "single", False),
                                                  ("root0001", "single", True)])
@pytest.mark.parametrize("when", ["asleep", "before append"])
def test_immediate_stop_reaches_only_the_member_it_covers_before_the_sweep(
        tmp_path, monkeypatch, task, scope, stopped, when):
    from ouroboros import config
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import write_task_result

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    ctx, store, _ = _work(tmp_path)
    lead = ctx.task_id
    write_task_result(tmp_path, lead, "running", root_task_id=lead)
    if task != lead:
        ctx.task_metadata.update(root_task_id=lead, parent_task_id=lead, delegation_role="subagent")
        write_task_result(tmp_path, task, "running", **ctx.task_metadata)
    ctx.task_id, ctx.root_task_id = task, lead
    ctx.task_lifecycle_bound = True
    ctx.model_wait_context = SimpleNamespace(control_reason=lambda: None)  # the loop hasn't observed the Stop
    trial, trials = ChronicleStore._trial, []

    def stop():
        request_cancel(tmp_path, lead, source="test", reason="owner Stop", requested_stop_policy="immediate", scope=scope)

    def before_append(self, *args):
        result = trial(self, *args)
        trials.append(result)
        if when == "before append":
            stop()
        return result

    with contextlib.ExitStack() as reader:
        reader.enter_context(store._index())

        def pause(n):
            reader.close()
            if when == "asleep":
                stop()

        monkeypatch.setattr(ChronicleStore, "_trial", before_append)
        pauses = _Pauses(monkeypatch, pause)
        answer = _memory_mark(ctx, task_id="task0001", text="new mark")
    assert len(pauses.slept) == 1 and len(trials) == (0 if stopped and when == "asleep" else 1)
    assert ("cancelled" in answer if stopped else json.loads(answer)["ok"]), answer
    assert [r["text"] for r in store.active_marks()].count("new mark") == int(not stopped)


@pytest.mark.parametrize("target, fault, expected", [
    ("parent", "once", "cancelled"), ("sibling", "once", "saved"),
    ("parent", "held", "expired"), ("parent", "uninspectable", "stop_unreadable"),
])
def test_a_busy_parent_lookup_cannot_hide_a_cascade_at_append(tmp_path, monkeypatch, target, fault, expected):
    """The control arrives during the trial. The tree root alone cannot decide whether it covers this helper."""
    from ouroboros import cancel_stop_observation, config
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import write_task_result

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    ctx, store, ids = _work(tmp_path)
    root = ctx.task_id
    for task, parent in ((root, ""), ("parent", root), ("child", "parent"), ("sibling", root)):
        write_task_result(tmp_path, task, "running", root_task_id=root, parent_task_id=parent)
    ctx.task_id, ctx.task_lifecycle_bound = "child", True
    ctx.task_metadata.update(parent_task_id="parent", root_task_id=root, delegation_role="subagent")
    before, trial, read = store.log_path.read_bytes(), ChronicleStore._trial, cancel_stop_observation._stop_row
    requested, probes = [], []

    def during_trial(self, *args):
        result = trial(self, *args)
        if not requested:
            requested.append(request_cancel(tmp_path, target, source="test", reason="Stop",
                                            requested_stop_policy="immediate", scope="cascade"))
        return result

    def lookup(txn, task_id, **kwargs):
        if requested and task_id == ctx.task_id:
            probes.append(store.lock_path.exists())
            if fault != "once" or not pauses.slept:
                reason = "uninspectable" if fault == "uninspectable" else "contention"
                raise sqlite.StoreBusy("cannot read parent", reason=reason)
        return read(txn, task_id, **kwargs)

    def between(_n):
        assert not store.lock_path.exists() and _can_begin(store)

    monkeypatch.setattr(ChronicleStore, "_trial", during_trial)
    monkeypatch.setattr(cancel_stop_observation, "_stop_row", lookup)
    pauses = _Pauses(monkeypatch, between, PAUSE_SEC=20)
    answer = json.loads(_memory_mark(ctx, release_ids=ids, reason="done"))
    assert probes[:2] == ([True] if fault == "uninspectable" else [True, False])
    assert sum(pauses.slept) == {"once": 20, "held": 60, "uninspectable": 0}[fault]
    if expected == "saved":
        assert answer["released_ids"] == ids and [r["target_id"] for r in store.records(kinds=["mark_release"])] == ids
    else:
        assert not answer["released_ids"] and [r["id"] for r in answer["refused"]] == ids
        assert all(expected in row["detail"] for row in answer["refused"]), answer
        assert store.log_path.read_bytes() == before


def test_only_standalone_attribution_can_lack_a_current_task_row(tmp_path, monkeypatch):
    ctx, store, ids = _work(tmp_path)
    pauses, before = _Pauses(monkeypatch), store.log_path.read_bytes()
    ctx.task_lifecycle_bound = True
    refused = json.loads(_memory_mark(ctx, release_ids=ids, reason="done"))
    assert [row["id"] for row in refused["refused"] if "stop_unreadable" in row["detail"]] == ids
    assert store.log_path.read_bytes() == before and not pauses.slept
    ctx.task_lifecycle_bound = False
    assert json.loads(_memory_mark(ctx, release_ids=ids, reason="done"))["released_ids"] == ids
