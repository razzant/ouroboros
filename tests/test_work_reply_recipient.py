"""One web Reply on a work's card: which physical attempt answers, how that work's own tree hears it, and which
other live readers hear it as context.

Invented works on a temporary data root, the real store, mailboxes, intake facts and Project bindings. Where only the
reader is chosen, the accepted owner row's quote is a fixed fake (``_host_quote`` is the host door's own concern); the
room's door itself (``_door``) takes a saved row and quotes it as the host does.
"""
from __future__ import annotations

import json
import types

import pytest

from ouroboros import dialogue_store as ds
from ouroboros import owner_relay, work_reply
from ouroboros.chat_chain import format_address, row_address
from ouroboros.chat_references import ingress_reply
from ouroboros.conversation_lease import follow_loop_admission, open_author_intake, root_intake
from ouroboros.owner_mailbox import _mailbox_path
from ouroboros.owner_quiz import quiz_states, record_asked, record_publication
from ouroboros.owner_relay import ROUTED_BY_HEAD
from ouroboros.projects_registry import create_project
from ouroboros.server_routing_context import RootSnapshot
from ouroboros.task_results import write_task_result

_HOST_QUOTE, _CARRY = work_reply._host_quote, owner_relay.carry_at_receipt  # the door's own, before any test fakes them

QUOTE = {"source": {"address": "row:1@2026-11-23T10:00:00Z#aaaa", "chat_id": 1, "ts": "2026-11-23T10:00:00Z",
                    "label": "Main"}, "text": "Use the smaller set.", "attachments": [],
         "owner_row": {"text": "Use the smaller set.", "chat_id": 1, "ts": "2026-11-23T10:00:00Z"}}
SOURCE = {"chat_id": 1, "row_sha256": "f" * 64}


@pytest.fixture
def world(tmp_path, monkeypatch):
    from supervisor import queue

    monkeypatch.setattr(work_reply, "_host_quote", lambda *_a: dict(QUOTE))
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **_k: None)
    (tmp_path / "memory" / "owner_mailbox").mkdir(parents=True)
    return types.SimpleNamespace(root=tmp_path, ctx=types.SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[]))


def _root(tid, **extra):
    return {"id": tid, "chat_id": 1, "delegation_role": "root", "root_task_id": tid, **extra}


def _running(world, task, attempt=1, status="running", handoff=""):
    """The dispatcher's RUNNING row; ``handoff``: the ``phase_generation`` its put stamped on the row and the copy."""
    write_task_result(world.root, task["id"], status, chat_id=task["chat_id"], title=task["id"],
                      **{k: v for k, v in task.items() if k in ("delegation_role", "root_task_id", "original_task_id",
                                                                "timeout_retry_from", "supersedes_task_id")})
    if handoff:
        task = {**task, "_attempt": attempt, "_phase_generation": handoff}
    world.ctx.RUNNING[task["id"]] = {"task": task, "attempt": attempt, **({"phase_generation": handoff} if handoff else {})}
    return task


def _route(world, quoted, row="f"):
    """One accepted Reply; ``row`` names its source row, so two Replies are two relays, never one replayed."""
    return work_reply.route_work_reply(world.ctx, {"work_task_id": quoted, "address": f"task:{quoted}"},
                                       {**SOURCE, "row_sha256": row * 64}, None)


def _park(world, task, **controls):
    """The supervisor's exact park: the same attempt leaves RUNNING for PENDING with its controls."""
    world.ctx.RUNNING.pop(task["id"], None)
    parked = {key: value for key, value in task.items() if key != "_phase_generation"}
    world.ctx.PENDING.append({**parked, **controls})
    write_task_result(world.root, task["id"], "scheduled", chat_id=task["chat_id"], title=task["id"],
                      delegation_role="root", root_task_id=task["id"])
    return world.ctx.PENDING[-1]


SLEEP = {"_budget_pause": {"reason": "sleep", "sleep": {"sleep_id": "s"}}}


def _mail(world, tid):
    path = _mailbox_path(world.root, tid)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _retry(world, first="first", second="second"):
    """A timed-out root and its retry: a fresh physical id under the same logical root."""
    write_task_result(world.root, first, "interrupted", chat_id=1, title=first, delegation_role="root",
                      root_task_id=first, superseded_by=second, retry_task_id=second)
    return _running(world, _root(second, root_task_id=first, original_task_id=first,
                                 timeout_retry_from=first, supersedes_task_id=first))


@pytest.mark.parametrize("quoted", ["first", "second", "child"])
def test_the_live_retry_answers_its_old_card_its_own_card_and_its_childs_and_counts_once(world, monkeypatch, quoted):
    from supervisor import queue

    _retry(world)
    if quoted == "child":
        write_task_result(world.root, "child", "running", chat_id=1, title="child", parent_task_id="first",
                          root_task_id="first", delegation_role="subagent")
    fence = {"status": "active", "owner_message_generation": 0, "task_id": "second"}
    monkeypatch.setitem(queue.ACCEPTANCE_FENCES, "first", fence)
    assert open_author_intake(world.root, "second", "work:second", attempt=1)
    delivery = _route(world, quoted)
    assert (delivery.outcome, delivery.target, delivery.logical, delivery.room) == ("delivered", "second", "first", 1)
    assert [row["work_reply"] for row in _mail(world, "second")] == [True]
    assert not _mail(world, "first") and not _mail(world, "child"), "never the finished predecessor or the child"
    assert fence["owner_message_generation"] == 1, "the logical root's acceptance fence revises its seal"
    assert _route(world, quoted).outcome == "delivered" and len(_mail(world, "second")) == 1
    assert fence["owner_message_generation"] == 1, "a replay neither writes nor counts again"


def test_the_logical_roots_owner_pause_holds_its_retry_and_the_room_answers(world, monkeypatch):
    from ouroboros import owner_pause

    _retry(world)
    asked = []
    monkeypatch.setattr(owner_pause, "read_fence", lambda _root, key: asked.append(key) or (
        {"state": owner_pause.FENCE_PAUSED} if key == "first" else {}))
    delivery = _route(world, "second")
    assert (delivery.outcome, delivery.reason, delivery.target) == ("fallback", "paused", "second")
    assert set(asked) == {"first"}, "Pause is read on the logical root, never on the physical id"
    assert [row["host_carried"]["handled_by_source_room"] for row in _mail(world, "second")] == [True]


def test_a_reply_receipt_without_the_body_keeps_the_indexed_root_binding_only(world, monkeypatch):
    from ouroboros import task_results
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.store import StoreBusy

    room = create_project(world.root, "survey")["chat_id"]
    _retry(world)
    _running(world, _root("unbound"))
    bind_task_to_project(world.root, "first", "survey", room, origin={"absent": "system"})

    def busy(*args, **kwargs):
        raise StoreBusy("body unavailable", reason="contention")

    monkeypatch.setattr(task_results, "load_task_result", busy)
    assert work_reply.received_place(world.root, "second") == [str(room), "survey"]
    assert work_reply.received_place(world.root, "unbound") is None
    monkeypatch.setattr(task_results, "load_task_result", lambda *a, **kw: {"chat_id": 1})
    assert work_reply.received_place(world.root, "second") == [str(room), "survey"]


def test_a_missing_registry_preserves_unbound_main_only_while_bindings_are_proved(world):
    from ouroboros.project_registry_recovery import witness_path
    from tests._bindings import break_bindings, save_bindings

    _retry(world)
    for tid in ("main", "broken"):
        _running(world, _root(tid))
    save_bindings(world.root, {"bindings": {"first": {"project_id": "lost", "project_chat_id": 7}, "broken": None}})
    witness_path(world.root).touch()
    delivery = _route(world, "main")
    assert (delivery.outcome, delivery.room, delivery.project_id) == ("delivered", 1, "")
    assert work_reply.received_place(world.root, "main") == ["1", ""]
    for tid in ("second", "broken"):
        assert _route(world, tid).reason == "unresolved" and not _mail(world, tid)
        assert work_reply.received_place(world.root, tid) is None
    break_bindings(world.root)
    assert _route(world, "main", row="b").reason == "unresolved" and len(_mail(world, "main")) == 1
    assert work_reply.received_place(world.root, "main") is None


def test_a_missing_registry_preserves_main_folder_scope_without_relaxing_bindings_or_reservation_one(world, monkeypatch):
    from ouroboros import route_choice
    from ouroboros.project_registry_recovery import registry_path, witness_path
    from ouroboros.tools import vision_media_recipient
    from supervisor import queue
    from tests._bindings import break_bindings, heal_bindings, save_bindings

    monkeypatch.setattr(queue, "PENDING", world.ctx.PENDING)
    monkeypatch.setattr(queue, "RUNNING", world.ctx.RUNNING)
    monkeypatch.setattr(route_choice, "route_settings_view", lambda: {})
    monkeypatch.setattr(vision_media_recipient, "addressed_media_route", lambda _task, tid, *_: tid)
    scopes = (("lane", "proj_0123456789ab"), ("leased", "survey"), ("bound", "survey"), ("damaged", "proj_0123456789ab"))
    for tid, pid in scopes:
        _running(world, _root(tid, project_id=pid))
        write_task_result(world.root, tid, "running", project_id=pid)
    save_bindings(world.root, {"bindings": {"bound": {"project_id": "survey", "project_chat_id": 7}, "damaged": None}})
    witness_path(world.root).touch()

    for tid, sha in (("lane", "1"), ("leased", "2")):
        assert work_reply.accepted_reply_attachment_route(world.root, tid, []) == tid
        delivery = _route(world, tid, row=sha)
        assert (delivery.outcome, delivery.room, delivery.project_id) == ("delivered", 1, "")
        assert work_reply.received_place(world.root, tid) == ["1", ""]
    for tid, sha in (("bound", "3"), ("damaged", "4")):
        assert work_reply.accepted_reply_attachment_route(world.root, tid, []) is None
        assert _route(world, tid, row=sha).reason == "unresolved" and not _mail(world, tid)
        assert work_reply.received_place(world.root, tid) is None

    break_bindings(world.root)
    for tid, sha in (("lane", "5"), ("leased", "6")):
        assert work_reply.accepted_reply_attachment_route(world.root, tid, []) is None
        assert _route(world, tid, row=sha).reason == "unresolved" and len(_mail(world, tid)) == 1
        assert work_reply.received_place(world.root, tid) is None
    heal_bindings(world.root)

    for lifecycle, sha in (("active", "7"), ("deleting", "8")):
        registry_path(world.root).write_text(
            json.dumps({"projects": [{"id": "legacy", "chat_id": 1, "lifecycle": lifecycle}]}), encoding="utf-8")
        delivery = _route(world, "lane", row=sha)
        if lifecycle == "active":
            assert (delivery.outcome, delivery.room, delivery.project_id) == ("delivered", 1, "legacy")
            assert work_reply.accepted_reply_attachment_route(world.root, "lane", []) == "lane"
        else:
            assert delivery.reason == "unresolved"
            assert work_reply.accepted_reply_attachment_route(world.root, "lane", []) is None
        assert work_reply.received_place(world.root, "lane") is None


# --- Old nested rows name only a parent: the root is proved through them, never guessed --------------------------------


def _old_child(world, tid, parent, **extra):
    """An older body's stored child row: it names its parent, never its tree's root."""
    write_task_result(world.root, tid, "completed", chat_id=1, title=tid, parent_task_id=parent,
                      delegation_role="subagent", **extra)


@pytest.mark.parametrize("shape", ["stored", "live_middle", "root_recorded_above", "retried_root", "under_the_retry"])
def test_an_old_grandchilds_card_reaches_the_attempt_of_the_root_its_parents_prove(world, shape):
    if shape in ("retried_root", "under_the_retry"):
        _retry(world)
        root, attempt = "first", "second"
    else:
        _running(world, _root("root"))
        root = attempt = "root"
    above = attempt if shape == "under_the_retry" else root
    recorded = {"root_task_id": root} if shape == "root_recorded_above" else {}
    _old_child(world, "mid", above, **recorded)
    if shape == "live_middle":
        world.ctx.RUNNING["mid"] = {"task": {"id": "mid", "chat_id": 1, "parent_task_id": root,
                                             "delegation_role": "subagent"}, "attempt": 1}
    _old_child(world, "leaf", "mid")
    assert open_author_intake(world.root, attempt, f"work:{attempt}", attempt=1)
    delivery = _route(world, "leaf")
    assert (delivery.outcome, delivery.target, delivery.logical) == ("delivered", attempt, root)
    assert [row.get("work_reply") for row in _mail(world, attempt)] == [True]
    assert not _mail(world, "mid") and not _mail(world, "leaf"), "no ancestor on the way is an addressee"


@pytest.mark.parametrize("broken", [
    "missing_parent", "cycle", "own_parent", "top_is_no_root", "recorded_root_missing", "recorded_root_is_a_child",
    "recorded_root_names_another", "unreadable_parent", "past_the_bound", "a_places_root"])
def test_an_old_nested_card_whose_ancestry_proves_no_owner_root_names_no_addressee(world, monkeypatch, broken):
    """An eligible-looking root runs beside each chain; a chain that does not prove it writes nothing anywhere."""
    from ouroboros import task_results

    _running(world, _root("root", **(SHAPES["place_delegated"][0] if broken == "a_places_root" else {})))
    assert open_author_intake(world.root, "root", "work:root", attempt=1)
    # a parentless running row that records another root and is no retry of it: no root itself
    _running(world, _root("stray", root_task_id="elsewhere"))
    assert open_author_intake(world.root, "stray", "work:stray", attempt=1)
    above = {"missing_parent": "gone", "cycle": "leaf", "top_is_no_root": "top"}.get(broken, "root")
    recorded = {"recorded_root_missing": "gone", "recorded_root_is_a_child": "other",
                "recorded_root_names_another": "stray"}.get(broken)
    write_task_result(world.root, "top", "completed", chat_id=1, title="top", delegation_role="subagent")
    _old_child(world, "other", "root")
    _old_child(world, "mid", above, **({"root_task_id": recorded} if recorded else {}))
    _old_child(world, "leaf", "leaf" if broken == "own_parent" else "mid")
    if broken == "past_the_bound":
        monkeypatch.setattr(work_reply, "_ANCESTOR_HOPS", 1)
    if broken == "unreadable_parent":
        stored = task_results.load_task_result

        def read(root, tid, *args, **kwargs):
            if tid == "mid" and kwargs.get("strict"):
                raise ValueError("unreadable task authority")
            return stored(root, tid, *args, **kwargs)

        monkeypatch.setattr(task_results, "load_task_result", read)
    delivery = _route(world, "leaf")
    assert (delivery.outcome, delivery.reason, delivery.target, delivery.logical) == ("fallback", "unresolved", "", "")
    assert delivery.quote == QUOTE, "the source room still answers the accepted words"
    assert not any(_mail(world, tid) for tid in ("root", "stray", "top", "other", "mid", "leaf", "gone"))


@pytest.mark.parametrize("control, reason", [("stop", "not_reading"), ("owner_pause", "paused"), ("hold", "paused")])
def test_the_proved_roots_own_controls_judge_an_old_grandchilds_reply(world, monkeypatch, control, reason):
    from ouroboros import owner_pause
    from ouroboros.cancel_intents import request_cancel

    _running(world, _root("root", **({"_owner_hold": True} if control == "hold" else {})))
    _old_child(world, "mid", "root")
    _old_child(world, "leaf", "mid")
    assert open_author_intake(world.root, "root", "work:root", attempt=1)
    asked = []
    if control == "stop":
        request_cancel(world.root, "root", reason="owner stop")
    if control == "owner_pause":
        monkeypatch.setattr(owner_pause, "read_fence", lambda _root, key: asked.append(key) or (
            {"state": owner_pause.FENCE_PAUSED} if key == "root" else {}))
    delivery = _route(world, "leaf")
    assert (delivery.outcome, delivery.reason, delivery.target, delivery.logical) == ("fallback", reason, "root", "root")
    assert not any(row.get("work_reply") for row in _mail(world, "root")), "no active Reply past a control"
    assert control != "owner_pause" or set(asked) == {"root"}, "Pause is read on the proved root"


@pytest.mark.parametrize("state, expected", [
    ("queued", "delivered"),     # just started or woken back to PENDING: its first drain reads the mailbox
    ("preparing", "delivered"),  # RUNNING, no intake fact of this attempt yet
    ("closed", "not_reading"),   # this attempt's final drain closed its intake while the row still runs
    ("resumed", "delivered"),    # attempt 2: attempt 1's closed fact proves nothing about it
    ("settled", "not_reading"),  # its result settled; only post-work remains
])
def test_a_live_work_without_open_intake_takes_the_reply_unless_its_last_drain_closed(world, state, expected):
    task = _root("work")
    if state == "queued":
        write_task_result(world.root, "work", "requested", chat_id=1, title="work", delegation_role="root")
        world.ctx.PENDING.append(task)
    else:
        _running(world, task, attempt=2 if state == "resumed" else 1,
                 status="completed" if state == "settled" else "running")
    if state in {"closed", "resumed"}:
        assert open_author_intake(world.root, "work", "work:work", attempt=1)
        follow_loop_admission(types.SimpleNamespace(drive_root=world.root, task_id="work", task_attempt=1,
                                                    task_metadata={}), False)
    delivery = _route(world, "work")
    assert (delivery.outcome if expected == "delivered" else delivery.reason) == expected
    assert bool(_mail(world, "work")) is (expected == "delivered"), "a non-reader's mailbox gets no active Reply"


def test_a_resumed_owner_turn_reads_under_a_work_fact_whose_final_close_ends_the_reply(world, monkeypatch):
    from ouroboros import conversation_lease

    monkeypatch.setattr(conversation_lease, "owner_conversation_key", lambda _task: "owner:1")
    turn = _running(world, {**_root("turn"), "_attempt": 1})
    assert open_author_intake(world.root, "turn", "owner:1", attempt=1)  # attempt 1: its carrier's own fact
    with root_intake(world.root, turn):
        fact = json.loads(conversation_lease._intake_path(world.root, "turn").read_text())
        assert fact["conversation_key"] == "owner:1", "the carrier's fact is never replaced"
    conversation_lease.close_author_intake(world.root, "turn")  # CarrierTurn.ended()
    resumed = _running(world, {**_root("turn"), "_attempt": 2}, attempt=2)
    ctx = types.SimpleNamespace(drive_root=world.root, task_id="turn", task_attempt=2, task_metadata={})
    with root_intake(world.root, resumed):
        assert _route(world, "turn").outcome == "delivered"
        follow_loop_admission(ctx, False)  # the resumed loop's final drain
        assert _route(world, "turn").reason == "not_reading", "RUNNING alone never reopens a closed last drain"


def test_a_vanished_work_still_leaves_passive_context_with_the_source_rooms_readers(world):
    watcher = _running(world, _root("watcher"))
    delivery = _route(world, "gone")
    assert (delivery.outcome, delivery.reason, delivery.target) == ("fallback", "unresolved", "")
    assert delivery.quote == QUOTE, "the accepted words are quoted whatever happened to their destination"
    roots = RootSnapshot(pairs=(({"task_id": watcher["id"], "status": "running", "room_reader": True}, frozenset({1})),))
    work_reply.carry_reply_context(world.ctx, roots, 1, delivery)
    (entry,) = _mail(world, "watcher")
    assert entry["host_carried"] == {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True, "context_only": True}


def test_a_reader_moved_to_another_project_is_no_reader_of_its_old_chat_at_choice_or_at_delivery(world, monkeypatch):
    from ouroboros import owner_relay
    from ouroboros.projects_registry import bind_task_to_project, create_project

    nova = int(create_project(world.root, "nova", name="Nova")["chat_id"])
    target, moved, late, stays = (_running(world, _root(tid)) for tid in ("target", "moved", "late", "stays"))
    bind_task_to_project(world.root, "moved", "nova", nova, origin={"absent": "system"})
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    delivery = _route(world, "target")
    assert delivery.outcome == "delivered" and delivery.room == 1
    real = owner_relay.write_relay

    def move_late_first(drive, tid, **kwargs):
        if tid == "late":  # its Project changes while the context waits for its mail lock
            bind_task_to_project(world.root, "late", "nova", nova, origin={"absent": "system"})
        return real(drive, tid, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", move_late_first)
    roots = RootSnapshot(pairs=tuple(({"task_id": t["id"], "status": "running", "room_reader": True},
                                      frozenset({1, nova} if t["id"] == "moved" else {1}))
                                     for t in (target, moved, late, stays)))
    work_reply.carry_reply_context(world.ctx, roots, 1, delivery)
    assert [row["host_carried"]["went_to"] for row in _mail(world, "stays")] == ["target"]
    assert not _mail(world, "moved") and not _mail(world, "late"), "the old chat_id alone makes no reader"
    assert [row.get("work_reply") for row in _mail(world, "target")] == [True], "the answering work gets no copy"


def test_the_answering_work_moved_while_its_reply_waits_names_its_new_room(world, monkeypatch):
    from ouroboros import owner_relay
    from ouroboros.projects_registry import bind_task_to_project, create_project

    nova = int(create_project(world.root, "nova", name="Nova")["chat_id"])
    _running(world, _root("target"))
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    real = owner_relay.write_relay

    def move_first(drive, tid, **kwargs):
        bind_task_to_project(world.root, "target", "nova", nova, origin={"absent": "system"})
        return real(drive, tid, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", move_first)
    delivery = _route(world, "target")
    assert (delivery.outcome, delivery.room) == ("delivered", nova), "the room readers hear is the one it answers in"


def test_a_refusal_before_mail_write_returns_the_reply_to_the_writing_room(world, monkeypatch):
    from ouroboros import utils

    _running(world, _root("target"))
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    append = utils.append_jsonl

    def refuse(path, entry, **kwargs):
        if path == _mailbox_path(world.root, "target"):
            kwargs["outcome"]["write_attempted"] = False
            return False
        return append(path, entry, **kwargs)

    monkeypatch.setattr(utils, "append_jsonl", refuse)
    row = _reply_row(world, "target")
    _door(world, monkeypatch, row)
    assert world.turns == [(1, row["text"])] and not _mail(world, "target")


def test_a_live_work_before_its_first_result_uses_its_current_chat_at_each_door(world, monkeypatch):
    from ouroboros import route_choice
    from ouroboros.tools import vision_media_recipient
    from supervisor import queue

    room = create_project(world.root, "survey")["chat_id"]
    task = _root("opening", chat_id=str(room))
    world.ctx.PENDING.append(task)
    monkeypatch.setattr(queue, "PENDING", world.ctx.PENDING)
    monkeypatch.setattr(queue, "RUNNING", world.ctx.RUNNING)
    monkeypatch.setattr(route_choice, "route_settings_view", lambda: {})
    monkeypatch.setattr(vision_media_recipient, "addressed_media_route", lambda task, tid, *_: tid)
    assert work_reply.accepted_reply_attachment_route(world.root, "opening", []) == "opening"
    assert work_reply.received_place(world.root, "opening") is None
    write = owner_relay.write_relay

    def change_before_append(*args, **kwargs):
        world.ctx.PENDING[0] = _root("opening", chat_id=1)
        return write(*args, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", change_before_append)
    delivery = _route(world, "opening")
    assert (delivery.outcome, delivery.room, delivery.project_id) == ("delivered", 1, "")


@pytest.mark.parametrize("chat", [True, 1.0])
def test_a_number_coerced_to_one_is_neither_main_nor_a_reply_receipt(world, chat):
    _running(world, _root("malformed", chat_id=chat))
    assert _route(world, "malformed").reason == "unresolved"
    assert work_reply.received_place(world.root, "malformed") is None
    assert not _mail(world, "malformed")


@pytest.mark.parametrize("lifecycle", ["active", "deleting"])
def test_a_legacy_reservation_of_one_never_becomes_main_or_a_schedule_grant(world, lifecycle):
    from ouroboros.project_registry_recovery import registry_path
    from tests._bindings import save_bindings

    _running(world, _root("work"))
    # The binding predates the current reservation. Its Project id still wins.
    save_bindings(world.root, {"bindings": {"work": {"project_id": "legacy", "project_chat_id": 7}}})
    project = {"id": "legacy", "chat_id": 1, "lifecycle": lifecycle}
    registry_path(world.root).write_text(json.dumps({"projects": [project]}), encoding="utf-8")
    delivery = _route(world, "work")
    if lifecycle == "active":
        assert (delivery.outcome, delivery.room, delivery.project_id) == ("delivered", 1, "legacy")
    else:
        assert delivery.reason == "unresolved" and not _mail(world, "work")
    assert work_reply.received_place(world.root, "work") is None
    assert work_reply.recorded_reply_place({"chat_id": 1, "project_id": "legacy"}) is None


@pytest.mark.parametrize("from_main", [False, True])
def test_a_reply_to_a_legacy_project_at_one_reaches_its_project_observers(world, monkeypatch, from_main):
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.project_registry_recovery import registry_path
    from tests._bindings import save_bindings

    source = create_project(world.root, "source", name="Source")
    for tid in ("work", "observer", "main"):
        _running(world, _root(tid))
    save_bindings(world.root, {"bindings": {tid: {"project_id": "legacy", "project_chat_id": 7}
                                            for tid in ("work", "observer")}})
    legacy = {"id": "legacy", "name": "Legacy", "chat_id": 1, "lifecycle": "active"}
    registry_path(world.root).write_text(json.dumps({"projects": [source, legacy]}), encoding="utf-8")
    _door(world, monkeypatch, _reply_row(world, "work", chat_id=1 if from_main else source["chat_id"]))
    assert not world.turns and [item["work_reply"] for item in _mail(world, "work")] == [True]
    assert [item["host_carried"] for item in _mail(world, "observer")] == [
        {"went_to": "work", "context_only": True, PROJECT_REPLY_CONTEXT: True}]
    assert [item["host_carried"] for item in _mail(world, "main")] == (
        [{"went_to": "work", "context_only": True}] if from_main else [])


def test_a_private_telegram_number_matching_a_project_only_admits_the_owners_letter(world):
    from ouroboros import peer_letter_reply

    chat = create_project(world.root, "survey")["chat_id"]
    metadata = {"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:10", "origin_suppressed": True}
    _running(world, _root("author", chat_id=chat, metadata=metadata))
    write_task_result(world.root, "author", "running", metadata=metadata)
    assert _route(world, "author").reason == "unresolved" and not _mail(world, "author")
    digest = "a" * 64
    address = "row:1@2026-12-24T00:00:00Z#"
    key = f"letter:answer:{address}{digest}"
    reply = {"address": key, "kind": "peer_letter", "row_address": address + digest[:12], "row_sha256": digest,
             "letter_part": "answer", "task_id": "author", "letter_id": "letter", "ordinary": True,
             peer_letter_reply.CAPTURE: {"key": key, "author": "Peer", "words": "A peer's reply"}}
    delivery = work_reply.route_work_reply(world.ctx, reply, SOURCE, None)
    assert (delivery.outcome, delivery.room, delivery.project_id) == ("delivered", chat, "")
    assert work_reply.received_place(world.root, "author") is None


def test_the_observer_selection_includes_the_retry_root_and_the_rows_distinct_work_address(world, monkeypatch):
    from ouroboros import store_bindings
    from ouroboros.projects_registry import bind_task_to_project

    room = create_project(world.root, "survey")["chat_id"]
    _retry(world)
    _running(world, _root("elsewhere", chat_id=2))
    for tid in ("first", "card"):
        bind_task_to_project(world.root, tid, "survey", room, origin={"absent": "system"})
    row = {**QUOTE["owner_row"], "direction": "in", "source": "web", "task_id": "entry",
           "parent_task_id": "parent", "root_task_id": "root",
           "reply_to": {"work_task_id": "card", "task_id": "writer", "address": "task:card"}}
    delivery = work_reply.WorkReply("delivered", "target", _root("target", chat_id=room, project_id="survey"), room,
                                    quote={**QUOTE, "owner_row": row}, logical="target", project_id="survey")
    roots = RootSnapshot(pairs=tuple(({"task_id": tid, "status": "running", "room_reader": True}, frozenset())
                                     for tid in ("elsewhere", "second")))
    selected, read = [], store_bindings.slim_rows_in

    def capture(txn, ids):
        selected.append(set(ids))
        return read(txn, selected[-1])

    monkeypatch.setattr(store_bindings, "slim_rows_in", capture)
    monkeypatch.setattr(store_bindings, "projection", lambda *_: pytest.fail("a Reply read the whole bindings map"))
    monkeypatch.setattr(owner_relay, "carry_at_receipt", lambda *a, **kw: None)
    work_reply.carry_reply_context(world.ctx, roots, 1, delivery)
    assert not _mail(world, "elsewhere")
    assert [entry["host_carried"]["went_to"] for entry in _mail(world, "second")] == ["target"]
    reader = {"first", "second", "entry", "parent", "root", "card", "target"}
    assert selected == [reader | {"elsewhere"}, reader]


def test_a_pinned_binding_snapshot_cannot_authorize_mail_even_if_entered_only_at_append(world, monkeypatch):
    from ouroboros import store_bindings

    for tid in ("target", "observer"):
        _running(world, _root(tid))
    with store_bindings.one_read():
        assert _route(world, "target").reason == "unresolved"
    assert not _mail(world, "target")
    delivery = _route(world, "target")
    assert delivery.outcome == "delivered"
    write, attempted = owner_relay.write_relay, []

    def pinned(drive, tid, **kwargs):
        attempted.append(tid)
        with store_bindings.one_read():
            return write(drive, tid, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", pinned)
    assert _route(world, "target", row="a").reason == "unresolved"
    roots = RootSnapshot(pairs=(({"task_id": "observer", "status": "running", "room_reader": True}, frozenset({1})),))
    work_reply.carry_reply_context(world.ctx, roots, 1, delivery)
    assert attempted == ["target", "observer"]
    assert len(_mail(world, "target")) == 1 and not _mail(world, "observer")


@pytest.mark.parametrize("fence, moved", [({"status": "active"}, True), ({"status": "sealed"}, False), (None, False)])
def test_owner_words_count_only_on_an_active_acceptance_fence(fence, moved):
    assert work_reply.owner_message_landed(fence) is moved
    assert (fence or {}).get("owner_message_generation", 0) == int(moved)


# --- The two edges of the contract: the loop's end, and the work's own tree -----------------------------------------


def test_the_reply_after_the_loops_last_drain_and_after_its_end_reaches_the_source_room(world):
    """The distinguishing flow on the real intake: preparing reads, the final drain closes, and the loop's end (the
    ``with`` exited, the result not stored yet, the row still RUNNING) still reads nothing — the source room answers,
    not a mailbox no loop drains again."""
    task = _running(world, _root("work"))
    ctx = types.SimpleNamespace(drive_root=world.root, task_id="work", task_attempt=1, task_metadata={})
    with root_intake(world.root, task):
        assert _route(world, "work").outcome == "delivered"  # preparing/reading: its first drain takes it
        follow_loop_admission(ctx, False)  # the final drain is about to read
        assert _route(world, "work").reason == "not_reading"  # the last drain closed it
    assert _route(world, "work").reason == "not_reading", "after the loop, before the stored result, the room answers"
    assert [row.get("work_reply") for row in _mail(world, "work")] == [True], "no active Reply after the last drain"


def test_a_crashed_writers_open_intake_is_no_preparation(world, monkeypatch):
    """A vanished/dead writer's standing open fact reads nothing: it is not the preparing branch that takes a Reply."""
    from ouroboros import conversation_lease

    _running(world, _root("work"))
    assert open_author_intake(world.root, "work", "work:work", attempt=1)
    monkeypatch.setattr(conversation_lease, "_writer_alive", lambda _pid: False)  # the writer is gone
    assert _route(world, "work").reason == "not_reading", "a dead writer's open fact is not preparation"
    assert not _mail(world, "work")


def _reply_row(world, quoted, text="Use the smaller set.", files=(), *, chat_id=1):
    """My human's web Reply on ``quoted``'s card: the row the door accepted, its reference the work card
    as acceptance resolves it (``chat_references.resolve_reply``: address, author and preview) and links to the work."""
    from ouroboros import dialogue_store
    from ouroboros.chat_references import resolve_reply

    card = resolve_reply(world.root, f"task:{quoted}") or {"address": f"task:{quoted}"}
    row = {"chat_id": chat_id, "direction": "in", "source": "web", "ts": "2026-11-23T10:00:00+00:00", "text": text,
           "client_message_id": f"reply-to-{quoted}", "reply_to": {**card, "work_task_id": quoted},
           **({"attachments": list(files)} if files else {})}
    dialogue_store.append(world.root, "chat", row)
    return row


def _door(world, monkeypatch, row):
    """The room's door takes the accepted Reply ``row`` (``server_owner_routing._route_owner_message``), quoted as the
    host quotes it; the receipt's session placements are joined. Returns the row's address."""
    from ouroboros import server_owner_routing
    from ouroboros.owner_relay import owner_row_address, owner_row_source

    threads, turns = [], world.__dict__.setdefault("turns", [])
    monkeypatch.setattr(work_reply, "_host_quote", _HOST_QUOTE)
    monkeypatch.setattr(owner_relay, "carry_at_receipt", lambda *a, **k: threads.append(_CARRY(*a, **k)) or threads[-1])
    monkeypatch.setattr(server_owner_routing, "_decision_turn_metadata", lambda _c, _chat, _id, metadata, _r, **_k: metadata)
    world.ctx.handle_chat_direct = lambda *args, **_kw: turns.append(args[:2])
    server_owner_routing._route_owner_message(object(), world.ctx, {
        "chat_id": row["chat_id"], "text": row["text"], "client_message_id": row["client_message_id"], "log_text": row["text"],
        "origin_message_ref": owner_row_source(row)[0], "accepted_source_row": row,
        "task_metadata": {"reply_reference": dict(row["reply_to"])}})
    for thread in threads:
        if thread is not None:
            thread.join(10)
            assert not thread.is_alive()
    return owner_row_address(row)


def _member(world, tid, parent, root, status="running"):
    write_task_result(world.root, tid, status, chat_id=1, title=tid, parent_task_id=parent, root_task_id=root,
                      delegation_role="subagent")


def _helper_ctx(world, tid, parent, root):
    from tests._delegate_start_shared import _ctx

    ctx = _ctx(world.root, tid)
    ctx.task_metadata = {"root_task_id": root, "parent_task_id": parent, "delegation_role": "subagent"}
    ctx._owner_directives, ctx.task_attempt = [], 1
    return ctx


def _posts(stub):
    """``(run_id, frame address)`` of every frame POST the stub engine received."""
    return [(post["run_id"], json.loads(post["text"])["frame"]["owner_words"]["address"]) for post in stub.posts]


@pytest.fixture
def custody():
    from ouroboros import delegate_custody

    delegate_custody._CUSTODY.clear()
    yield
    delegate_custody._CUSTODY.clear()


def test_a_delivered_reply_reaches_its_works_live_tree_at_receipt_as_any_row_and_only_the_work_answers(
        world, monkeypatch, custody):
    """The door delivers my human's Reply to the work, which alone answers it; at once its tree hears it as any row that
    reached the work: each live helper's mail (one ``carry`` entry, ``reached this work``, no answer owed, no relay
    opened; a sleeping helper woken), one frame for each open session on a route with live input, a helper's and the
    work's own, ``unsupported`` where the route takes none. A review's session gets nothing. The helper's drain shows
    the words as addressed to it, stages the file and lists the row as its own work's for Safety, with the work card
    it replies to as acceptance captured it. A replayed door adds nothing. Beside it, another root reading the room
    keeps its quiet observer copy: it is not woken, neither its helper nor its session hears anything of the Reply,
    and neither it nor its helper lists the Reply for Safety."""
    from ouroboros import delegate_message_store as frames, model_sleep, owner_words as ow
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.delegate_interactions import place_rows_into_runs
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.owner_mailbox import OwnerMailboxPeek
    from tests._delegate_start_shared import _Stub, _install, _open_run, _row
    from tests._helper_owner_words_shared import _drain

    _path, ref = store_upload(b"regional figures", "regions.txt", data_dir=world.root)
    claim_refs([ref], world.root)
    for tid in ("target", "observer"):
        _running(world, _root(tid))
        assert open_author_intake(world.root, tid, f"work:{tid}", attempt=1)
        _member(world, f"{tid}-helper", tid, tid)
    _member(world, "target-done", "target", "target", status="completed")
    for run, task, root, extra in (("run-live", "target-helper", "target", {}),
                                   ("run-deaf", "target-helper", "target", {"route_id": "deaf-route"}),
                                   ("run-review", "target-helper", "target", {"source": "review_substrate"}),
                                   ("run-root", "target", "target", {}),
                                   ("run-observer", "observer-helper", "observer", {})):
        _open_run(world.root, run, task_id=task, root_task_id=root, **extra)
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""},
                                       harnesses=[_row(), _row("deaf-route", live_input="none")]))
    sleeper = _helper_ctx(world, "target-helper", "target", "target")
    assert model_sleep.wake_reason(sleeper, {"senders": ["someone-else"]}) == ""  # asleep: nothing for it yet
    row = _reply_row(world, "target", files=[ref])
    address = _door(world, monkeypatch, row)
    assert [entry.get("work_reply") for entry in _mail(world, "target")] == [True], "the work alone owes the answer"
    (entry,) = _mail(world, "target-helper")
    assert (entry["msg_id"], entry["host_carried"], entry["source_task_id"]) == (
        f"relay:carry:{address}:target-helper", {"went_to": ""}, "target")
    assert not entry.get("work_reply") and entry["owner_rows"][0]["text"] == row["text"]
    assert not _mail(world, "target-done")
    assert model_sleep.wake_reason(sleeper, {"senders": ["someone-else"]}) == "control:relay_entry"
    assert sorted(_posts(stub)) == [("run-live", address), ("run-root", address)], "one frame per live-input session"
    [wire] = [json.loads(post["text"]) for post in stub.posts if post["run_id"] == "run-live"]
    assert (wire["kind"], wire["frame"]["relation"], wire["frame"]["source_task_id"]) == ("task_message", "starter",
                                                                                          "target-helper")
    assert wire["text"] == "\n".join([  # the bytes the helper's session receives, exactly
        f"[Owner words quoted verbatim; {row['ts']}; Main; carried to this work by the host (reached this work); "
        f"handle {address}]", row["text"],
        "[Host reference: the message these owner words reply to; context, not the owner's words]",
        json.dumps(row["reply_to"], ensure_ascii=False),  # the work card as acceptance captured it, whole
        "[Host-retained attachments]", json.dumps([ref], ensure_ascii=False),
        "[Host fact: the attachments named above are retained by the host; the task that started this session holds "
        "them and can be asked for them.]"])
    assert [(f["outcome"], f["untold"]) for f in frames.placed_words(sleeper, "run-deaf")] == [("unsupported", True)]
    assert frames.placed_words(sleeper, "run-review") == [] and frames.placed_words(sleeper, "run-observer") == []
    _door(world, monkeypatch, row)  # the door replayed: nothing more is written or sent
    assert len(_mail(world, "target-helper")) == 1 and len(stub.posts) == 2 and len(_mail(world, "target")) == 1
    messages, controls = _drain(sleeper, [{"role": "user", "content": "your assignment"}])
    said = "\n".join(str(message["content"]) for message in messages)
    assert controls["owner_carried_addressed"] == [address]
    assert "carried to this work by the host (reached this work)" in said and row["text"] in said
    assert "[Host attachment delivery]" in said and "regions.txt" in said, "its file is staged for the helper"
    [source] = [item for item in ow.safety_sources(sleeper) if item.get("msg_id") == address]
    assert source["carried"] is True and source["content"] == row["text"], "the work's own row for Safety"
    assert (source["reply_to"]["address"], source["reply_to"]["snippet"]) == ("task:target", "target"), "with its card"
    assert not owner_reply_owed(sleeper) and not getattr(sleeper, "_open_relays", None)
    # The other root reading the room: its quiet copy wakes no one and goes down to none of its tree.
    (observed,) = _mail(world, "observer")
    assert observed["host_carried"] == {"went_to": "target", "context_only": True}
    assert not OwnerMailboxPeek(waking_only=True).pending(world.root, "observer", set(), 1)
    observer = _helper_ctx(world, "observer", "", "observer")
    observer.task_metadata = {"root_task_id": "observer", "delegation_role": "root"}
    _drain(observer)
    assert not _mail(world, "observer-helper") and not any(address in line for line in place_rows_into_runs(observer))
    assert frames.placed_words(observer, "run-observer") == [] and len(stub.posts) == 2
    observing_helper = _helper_ctx(world, "observer-helper", "observer", "observer")
    _drain(observing_helper)
    for watcher in (observer, observing_helper):  # neither lists another work's Reply as its own for Safety
        assert not [item for item in ow.safety_sources(watcher) if item.get("msg_id") == address]


@pytest.mark.parametrize("cold, in_project", [(False, False), (True, False), (False, True)],
                         ids=["mirrored-running", "mirrored-cold", "in-project"])
def test_mirrored_project_reply_reaches_the_observers_tree_as_room_context(world, monkeypatch, custody, cold, in_project):
    from ouroboros import delegate_continuation, delegate_message_store as frames, owner_words
    from ouroboros.chat_uploads import claim_refs, store_upload
    from ouroboros.delegated_owner_projection import capture_rows, start_bodies
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.model_sleep import wake_reason
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.projects_registry import bind_task_to_project
    from tests._delegate_start_shared import _Stub, _install, _open_run
    from tests._helper_owner_words_shared import _drain

    room = create_project(world.root, "survey", name="Survey")["chat_id"]
    foreign = create_project(world.root, "archive", name="Archive")
    for tid in ("target", "observer"):
        task = _running(world, _root(tid))
        bind_task_to_project(world.root, tid, "survey", room, origin={"absent": "system"})
        if tid == "observer" and cold:
            _park(world, task, **SLEEP)
        else:
            assert open_author_intake(world.root, tid, f"work:{tid}", attempt=1)
    _running(world, _root("main"))
    _running(world, _root("foreign-room", chat_id=foreign["chat_id"], project_id=foreign["id"]))
    world.ctx.PENDING.append(_root("queued", chat_id=room, project_id="survey"))
    _park(world, _running(world, _root("held-cold", chat_id=room, project_id="survey")), _owner_hold=True, **SLEEP)
    for tid in ("observer", "main", "foreign-room", "queued", "held-cold"):
        _member(world, f"{tid}-helper", tid, tid)
        _open_run(world.root, f"run-{tid}", task_id=f"{tid}-helper", root_task_id=tid)
    _open_run(world.root, "run-observer-root", task_id="observer", root_task_id="observer")
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    _path, ref = store_upload(b"heron count", "survey.txt", data_dir=world.root)
    claim_refs([ref], world.root)
    row = _reply_row(world, "target", text="Use the heron count.", files=[ref], chat_id=room if in_project else 1)
    row_address = owner_relay.owner_row_address(row)
    # Another session already saw the very same context in START, including its target and standing.
    _open_run(world.root, "run-observer-started", task_id="observer", root_task_id="observer")
    evidence = {}
    capture_rows(owner_words._chat_words(row, key=row_address, carrier="went to target", source="owner_mailbox",
                                        root=world.root, attachments=owner_relay.origin_files(row, world.root)), evidence)
    existing = delegate_continuation.run_start_evidence
    monkeypatch.setattr(delegate_continuation, "run_start_evidence", lambda root, run: (
        (evidence["keys"], evidence["frames"], start_bodies(evidence)) if run == "run-observer-started" else existing(root, run)))
    address = _door(world, monkeypatch, row)
    assert world.turns == [] and [entry.get("work_reply") for entry in _mail(world, "target")] == [True]
    assert [entry["host_carried"] for entry in _mail(world, "observer")] == [
        {"went_to": "target", "context_only": True, PROJECT_REPLY_CONTEXT: True}]
    [member_mail] = _mail(world, "observer-helper")
    assert member_mail["msg_id"] == f"relay:carry-context:{address}:observer-helper"
    assert member_mail["host_carried"] == {"went_to": "target"} and not member_mail.get("work_reply")
    assert not any(_mail(world, f"{tid}-helper") for tid in ("main", "foreign-room", "queued", "held-cold"))
    assert not any(_mail(world, tid) for tid in ("foreign-room", "queued", "held-cold"))
    assert [entry["host_carried"] for entry in _mail(world, "main")] == (
        [] if in_project else [{"went_to": "target", "context_only": True}])
    assert sorted(_posts(stub)) == [("run-observer", address), ("run-observer-root", address)]
    for post in stub.posts:
        text = json.loads(post["text"])["text"]
        assert row["text"] in text and "went to target" in text and "task:target" in text and "survey.txt" in text
        assert "does not place them in the session" in text and "task that started this session holds" not in text
    observer = _helper_ctx(world, "observer", "", "observer")
    observer.task_metadata = {"root_task_id": "observer", "delegation_role": "root"}
    helper = _helper_ctx(world, "observer-helper", "observer", "observer")
    assert not wake_reason(observer, {"any_mail": True})
    assert wake_reason(helper, {"any_mail": True}) == "control:relay_entry"
    _door(world, monkeypatch, row)
    root_messages, _ = _drain(observer)
    helper_messages, controls = _drain(helper)
    assert len(_mail(world, "observer-helper")) == 1 and len(stub.posts) == 2
    assert "[Host attachment delivery]" not in str(root_messages) and "[Host attachment delivery]" in str(helper_messages)
    for reader in (observer, helper):
        assert row["text"] not in str(owner_words.safety_sources(reader)) and not owner_reply_owed(reader)
        assert not getattr(reader, "_open_relays", None)
    assert not controls.get("owner_carried_addressed")
    assert frames.placed_words(helper, "run-observer")[0]["outcome"] == "delivered"


@pytest.mark.parametrize("change", ["drive", "hold", "logical_root", "room", "project_id", "row_visibility", "closed_project"])
def test_a_project_reply_observers_mailbox_and_audience_are_rechecked_at_append(world, monkeypatch, change):
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, update_project

    room = create_project(world.root, "survey", name="Survey")["chat_id"]
    other = create_project(world.root, "other", name="Other")["chat_id"]
    for tid in ("target", "observer"):
        _running(world, _root(tid, chat_id=room, project_id="survey"))
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    _member(world, "helper", "observer", "observer")
    attempted = []
    real = owner_relay.write_relay

    def write(drive, tid, **kw):
        if tid == "observer":
            attempted.append(tid)
            if change == "drive":
                world.ctx.RUNNING[tid]["task"]["drive_root"] = str(world.root / "new-drive")
            elif change == "hold":
                world.ctx.RUNNING[tid]["task"]["_owner_hold"] = True
            elif change == "logical_root":
                world.ctx.RUNNING[tid]["task"].update(root_task_id="target", original_task_id="target",
                                                      timeout_retry_from="target")
            elif change == "project_id":
                world.ctx.RUNNING[tid]["task"].pop("project_id")  # the same raw number is not membership
            elif change == "closed_project":
                assert update_project(world.root, "survey", closed={
                    "at": "2026-11-23T10:00:01+00:00", "by": "owner", "note": "Closed in the test"})
            else:
                moved = tid if change == "room" else "target"
                bind_task_to_project(world.root, moved, "other", other, origin={"absent": "system"})
        return real(drive, tid, **kw)

    monkeypatch.setattr(owner_relay, "write_relay", write)
    _door(world, monkeypatch, _reply_row(world, "target"))
    assert attempted == ["observer"] and not world.turns and [item["work_reply"] for item in _mail(world, "target")] == [True]
    if change in ("room", "row_visibility"):
        assert RoomResolver(world.root, strict=True)("observer" if change == "room" else "target") == other
    assert not _mail(world, "observer") and not _mail(world, "helper")
    assert not _mailbox_path(world.root / "new-drive", "observer").exists()


@pytest.mark.parametrize("moved_at_append", [False, True])
def test_mirrored_reply_to_an_old_unbound_project_work_verifies_addressee_and_requires_proved_observers(
        world, monkeypatch, moved_at_append, tmp_path_factory):
    from ouroboros import store_bindings
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.projects_registry import bind_task_to_project, project_scope_admission

    folder = str(tmp_path_factory.mktemp("fieldwork").resolve())
    room = create_project(world.root, "survey", name="Survey", working_dir=folder)["chat_id"]
    other = create_project(world.root, "other", name="Other")["chat_id"]
    _running(world, _root("target", chat_id=room))
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    _running(world, _root("admitted", chat_id=room, project_id="survey"))
    _running(world, _root("bound"))
    bind_task_to_project(world.root, "bound", "survey", room, origin={"absent": "system"})
    _running(world, _root("unproved", chat_id=room))
    _running(world, _root("elsewhere", chat_id=other, project_id="other"))
    for tid in ("admitted", "bound", "unproved", "elsewhere"):
        _member(world, f"{tid}-helper", tid, tid)
    # Both starts use Survey's folder. Only one reads the room where the Reply was written.
    scope = project_scope_admission(world.root, workspace_root=folder)
    assert scope["project_id"] == "survey"
    for tid, chat, source, mid in (("main-folder", 1, "web", "web-8"),
                                   ("phone-folder", room, "skill:telegram", f"tg:123:{room}:8")):
        opener = f"{tid}-turn"
        write_task_result(world.root, opener, "completed", chat_id=chat, _is_direct_chat=True,
                          metadata={"source": source, "client_message_id": mid})
        metadata = {"objective_author": {"kind": "task", "task_id": opener},
                    "resource_intent": {"kind": "explicit_resource", "root": folder}}
        fields = dict(chat_id=chat, project_id="survey", _project_admission=scope, workspace_root=folder,
                      source="promote_chat_to_task", metadata=metadata)
        _running(world, _root(tid, **fields))
        write_task_result(world.root, tid, "running", **fields)
        write_task_result(world.root, f"{tid}-helper", "running", chat_id=chat, project_id="survey",
                          parent_task_id=tid, root_task_id=tid, delegation_role="subagent")
    row = _reply_row(world, "target")
    real_write, real_projection, moved = owner_relay.write_relay, store_bindings.projection, []

    def write(drive, tid, **kw):
        if moved_at_append and tid in ("admitted", "bound") and not moved:
            moved.append(tid)
            monkeypatch.setattr(store_bindings, "projection", real_projection)
            bind_task_to_project(world.root, "target", "other", other, origin={"absent": "system"})
            monkeypatch.setattr(store_bindings, "projection",
                                lambda *_: pytest.fail("a Reply read the whole bindings map"))
        return real_write(drive, tid, **kw)

    monkeypatch.setattr(owner_relay, "write_relay", write)
    monkeypatch.setattr(store_bindings, "projection", lambda *_: pytest.fail("a Reply read the whole bindings map"))
    address = _door(world, monkeypatch, row)
    assert not world.turns and [item.get("work_reply") for item in _mail(world, "target")] == [True]
    assert [item["host_carried"] for item in _mail(world, "main-folder")] == [
        {"went_to": "target", "context_only": True}]
    for tid in ("unproved", "unproved-helper", "elsewhere", "elsewhere-helper",
                "main-folder-helper", "phone-folder", "phone-folder-helper"):
        assert not _mail(world, tid)
    if moved_at_append:
        assert len(moved) == 1
        for tid in ("admitted", "admitted-helper", "bound", "bound-helper"):
            assert not _mail(world, tid)
    else:
        for tid in ("admitted", "bound"):
            assert [item["host_carried"] for item in _mail(world, tid)] == [
                {"went_to": "target", "context_only": True, PROJECT_REPLY_CONTEXT: True}]
            assert [item["msg_id"] for item in _mail(world, f"{tid}-helper")] == [
                f"relay:carry-context:{address}:{tid}-helper"]


@pytest.mark.parametrize("outcome", ["main_fallback", "project_unconfirmed", "older_observer"])
def test_main_fallback_unconfirmed_reply_and_old_observer_mail_stay_root_only(world, monkeypatch, outcome):
    from ouroboros import delegate_interactions
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.projects_registry import bind_task_to_project
    from tests._helper_owner_words_shared import _drain

    room = create_project(world.root, "survey", name="Survey")["chat_id"]
    for tid in ("target", "observer"):
        _running(world, _root(tid))
        bind_task_to_project(world.root, tid, "survey", room, origin={"absent": "system"})
    _member(world, "helper", "observer", "observer")
    offered = []
    monkeypatch.setattr(delegate_interactions, "place_at_receipt", lambda _root, tree, _rows: offered.append(tree))
    row = _reply_row(world, "target", chat_id=room if outcome == "project_unconfirmed" else 1)
    quote = owner_relay.owner_quote(world.root, row)
    if outcome == "older_observer":
        owner_relay.write_relay(world.root, "observer", relay_id=f"context:{quote['source']['address']}",
                               note="", quotes=[quote], chat_id=1, teller_task_id="", canonical_root=world.root,
                               host_carried={"went_to": "target", "context_only": True})
        assert open_author_intake(world.root, "target", "work:target", attempt=1)
    elif outcome == "main_fallback":
        world.ctx.RUNNING["target"]["task"]["disabled_tools"] = ["send_user_message"]
    else:
        real = owner_relay.write_relay

        def write(drive, tid, **kw):
            if tid == "target":
                raise owner_relay.RelayWriteUnconfirmed("synthetic unknown write")
            return real(drive, tid, **kw)

        monkeypatch.setattr(owner_relay, "write_relay", write)
    _door(world, monkeypatch, row)
    [mail] = _mail(world, "observer")
    assert PROJECT_REPLY_CONTEXT not in mail["host_carried"]
    if outcome == "project_unconfirmed":
        assert mail["host_carried"]["delivery_unconfirmed"] is True and not world.turns
    observer = _helper_ctx(world, "observer", "", "observer")
    observer.task_metadata = {"root_task_id": "observer", "delegation_role": "root"}
    _drain(observer)
    assert not _mail(world, "helper") and "observer" not in offered


@pytest.mark.parametrize("state", ["finished", "paused", "cannot_answer"])
def test_a_project_head_fallback_carried_as_room_context_keeps_the_addressed_work_quiet(world, monkeypatch, custody, state):
    from ouroboros import owner_words
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.model_sleep import wake_reason
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from tests._delegate_start_shared import _Stub, _install, _open_run
    from tests._helper_owner_words_shared import _drain

    source = create_project(world.root, "source")
    destination = create_project(world.root, "other") if state == "cannot_answer" else source
    room = source["chat_id"]
    target = _root("target", chat_id=destination["chat_id"], project_id=destination["id"])
    if state == "finished":
        _running(world, target, status="completed")
    elif state == "paused":
        _running(world, {**target, "_owner_hold": True})
    else:
        _running(world, {**target, "disabled_tools": ["send_user_message"]})
    observer = _running(world, _root("observer", chat_id=room, project_id=source["id"]))
    if state == "paused":
        _park(world, observer, **SLEEP)
    if destination != source:
        _running(world, _root("mirror", chat_id=destination["chat_id"], project_id=destination["id"]))
        _member(world, "mirror-helper", "mirror", "mirror")
    for tid in ("target", "observer"):
        _member(world, f"{tid}-helper", tid, tid)
        _open_run(world.root, f"run-{tid}", task_id=f"{tid}-helper", root_task_id=tid)
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    # A failed immediate helper write is caught up from the *same* passive root entry at its next drain.
    write = owner_relay._carry_to_member

    def fail_once(*args):
        monkeypatch.setattr(owner_relay, "_carry_to_member", write)
        raise OSError("synthetic receipt-time helper mail failure")

    if state == "finished":
        monkeypatch.setattr(owner_relay, "_carry_to_member", fail_once)
    row = _reply_row(world, "target", chat_id=room)
    address = _door(world, monkeypatch, row)
    assert world.turns == [(room, row["text"])]  # one answer, solely in the source Project
    assert [entry["host_carried"] for entry in _mail(world, "target")] == ([] if state == "finished" else [
        {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True}])
    assert not _mail(world, "target-helper") and not _mail(world, "mirror-helper")
    [observed] = _mail(world, "observer")
    assert observed["host_carried"] == {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True,
                                      "context_only": True, PROJECT_REPLY_CONTEXT: True}
    root = _helper_ctx(world, "observer", "", "observer")
    root.task_metadata = {"root_task_id": "observer", "delegation_role": "root"}
    assert not wake_reason(root, {"any_mail": True})
    assert bool(_mail(world, "observer-helper")) is (state != "finished")
    assert _posts(stub) == [("run-observer", address)]
    _drain(root)
    [member] = _mail(world, "observer-helper")
    assert (member["msg_id"], member["host_carried"]) == (
        f"relay:carry-context:{address}:observer-helper", {"went_to": ROUTED_BY_HEAD})
    helper = _helper_ctx(world, "observer-helper", "observer", "observer")
    assert wake_reason(helper, {"any_mail": True}) == "control:relay_entry"
    _drain(helper)
    assert row["text"] not in str(owner_words.safety_sources(helper)) and not owner_reply_owed(helper)
    assert _posts(stub) == [("run-observer", address)] and not owner_reply_owed(root)


@pytest.mark.parametrize("fault, quoted", [
    ("room", "target"), ("retry_lookup", "child"), ("state", "second"), ("card_read", "first"),
    ("card_read", "child"), ("card_read", "old_child")])
def test_reply_resolution_gap_excludes_the_proved_target_tree_but_not_its_neighbors(
        world, monkeypatch, custody, fault, quoted):
    from ouroboros import cancel_intents, task_results
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.store import StoreBusy
    from tests._delegate_start_shared import _Stub, _install, _open_run

    room = create_project(world.root, "survey")["chat_id"]
    if quoted == "target":
        tid = logical = quoted
        _running(world, _root(tid, chat_id=room, project_id="survey"))
    else:
        _retry(world)
        tid, logical = "second", "first"
        for attempt in (tid, logical):
            bind_task_to_project(world.root, attempt, "survey", room, origin={"absent": "system"})
        if quoted == "child":
            _member(world, quoted, tid, logical, status="completed" if fault == "card_read" else "running")
        elif quoted == "old_child":
            _old_child(world, quoted, tid)
    _running(world, _root("observer", chat_id=room, project_id="survey"))
    _member(world, "target-helper", tid, logical)
    _member(world, "observer-helper", "observer", "observer")
    _open_run(world.root, "run-target", task_id="target-helper", root_task_id=logical)
    _open_run(world.root, "run-observer", task_id="observer-helper", root_task_id="observer")
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    row = _reply_row(world, quoted, chat_id=room)
    assert row["reply_to"]["kind"] == "work_card"
    assert ingress_reply(world.root, {"reply_to": f"task:{quoted}"}, route_work=True) == row["reply_to"]
    fallbacks = []
    describe = work_reply.work_reply_fallback
    monkeypatch.setattr(work_reply, "work_reply_fallback", lambda delivery: fallbacks.append(describe(delivery)) or fallbacks[-1])

    def busy(*_args, **_kwargs):
        raise StoreBusy("addressed Reply read busy", reason="contention")

    if fault == "retry_lookup":
        lookup, failed = cancel_intents._validated_single_cancel_target, []

        def read(root, start):
            if start == logical and not failed:
                failed.append(start)
                raise cancel_intents.CancelIntentLineageIndeterminate("retry leaf unreadable")
            return lookup(root, start)

        monkeypatch.setattr(cancel_intents, "_validated_single_cancel_target", read)
    elif fault == "card_read":
        read_task = task_results.load_task_result

        def read_card(root, task_id, **kwargs):
            if task_id == quoted and kwargs.get("strict"):
                # The accepted card's first full read fails; its indexed lineage and observer reads still work.
                monkeypatch.setattr(task_results, "load_task_result", read_task)
                busy()
            return read_task(root, task_id, **kwargs)

        monkeypatch.setattr(task_results, "load_task_result", read_card)
    else:
        monkeypatch.setattr(work_reply, "_room" if fault == "room" else "_recipient_state", busy)

    address = _door(world, monkeypatch, row)
    assert world.turns == [(room, row["text"])] and fallbacks == [
        {"target": "", "state": "unresolved", "rule": work_reply.FALLBACK_RULE}]
    assert not any(_mail(world, name) for name in (tid, logical, quoted, "target-helper"))
    [observed] = _mail(world, "observer")
    assert observed["host_carried"] == {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True,
                                       "context_only": True, PROJECT_REPLY_CONTEXT: True}
    assert [entry["msg_id"] for entry in _mail(world, "observer-helper")] == [f"relay:carry-context:{address}:observer-helper"]
    assert _posts(stub) == [("run-observer", address)]


def test_reply_to_a_middle_retry_excludes_its_tree_after_both_card_reads_fail(world, monkeypatch, custody):
    from ouroboros import task_results
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project
    from ouroboros.store import StoreBusy
    from tests._delegate_start_shared import _Stub, _install, _open_run

    room = create_project(world.root, "survey")["chat_id"]
    # The historical new-id retry shape: each successor names its immediate predecessor and the same logical root.
    _retry(world)
    world.ctx.RUNNING.pop("second")
    write_task_result(world.root, "second", "interrupted", superseded_by="third", retry_task_id="third")
    _running(world, _root("third", root_task_id="first", original_task_id="second",
                          timeout_retry_from="second", supersedes_task_id="second"))
    _retry(world, "other-first", "observer")
    for tid in ("first", "second", "third", "other-first", "observer"):
        bind_task_to_project(world.root, tid, "survey", room, origin={"absent": "system"})
    for name, tid, logical in (("target", "third", "first"), ("observer", "observer", "other-first")):
        _member(world, f"{name}-helper", tid, logical)
        _open_run(world.root, f"run-{name}", task_id=f"{name}-helper", root_task_id=logical)
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    row = _reply_row(world, "second", chat_id=room)
    assert row["reply_to"]["kind"] == "work_card"
    assert ingress_reply(world.root, {"reply_to": "task:second"}, route_work=True) == row["reply_to"]

    read_task, read_index = task_results.load_task_result, RoomResolver.lineage
    reads = []

    def read_card(root, tid, **kwargs):
        if tid == "second" and kwargs.get("strict"):
            if not reads:
                reads.append("full busy")
                raise StoreBusy("addressed card read busy", reason="contention")
            result = read_task(root, tid, **kwargs)
            if reads == ["full busy", "index busy"] and result:
                reads.append("full recovered")
            return result
        return read_task(root, tid, **kwargs)

    def indexed_card(resolver, tid):
        if tid == "second" and reads == ["full busy"]:
            reads.append("index busy")
            raise StoreBusy("addressed card index busy", reason="contention")
        return read_index(resolver, tid)

    monkeypatch.setattr(task_results, "load_task_result", read_card)
    monkeypatch.setattr(RoomResolver, "lineage", indexed_card)
    address = _door(world, monkeypatch, row)
    assert reads == ["full busy", "index busy", "full recovered"]
    assert world.turns == [(room, row["text"])]
    assert not any(_mail(world, tid) for tid in ("first", "second", "third", "target-helper"))
    [observed] = _mail(world, "observer")
    assert observed["host_carried"] == {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True,
                                       "context_only": True, PROJECT_REPLY_CONTEXT: True}
    assert [entry["msg_id"] for entry in _mail(world, "observer-helper")] == [
        f"relay:carry-context:{address}:observer-helper"]
    assert _posts(stub) == [("run-observer", address)]


def test_main_reply_to_a_middle_retry_excludes_its_own_quiet_copy(world, monkeypatch):
    from ouroboros import task_results
    from ouroboros.store import StoreBusy

    _retry(world)
    world.ctx.RUNNING.pop("second")
    write_task_result(world.root, "second", "interrupted", superseded_by="third", retry_task_id="third")
    _running(world, _root("third", root_task_id="first", original_task_id="second",
                          timeout_retry_from="second", supersedes_task_id="second"))
    _retry(world, "other-first", "observer")
    _member(world, "observer-helper", "observer", "other-first")
    row = _reply_row(world, "second")
    assert row["reply_to"]["kind"] == "work_card"

    read_task, reads = task_results.load_task_result, []

    def read_card(root, tid, **kwargs):
        middle = tid == "second" and kwargs.get("strict")
        if middle and not reads:
            reads.append("busy")
            raise StoreBusy("addressed card read busy", reason="contention")
        result = read_task(root, tid, **kwargs)
        if middle and result:
            reads.append("recovered")
        return result

    monkeypatch.setattr(task_results, "load_task_result", read_card)
    _door(world, monkeypatch, row)
    assert reads[:2] == ["busy", "recovered"]
    assert world.turns == [(1, row["text"])]
    assert not _mail(world, "third"), "the proved retry is the addressee, not an observer"
    [observed] = _mail(world, "observer")
    assert observed["host_carried"] == {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True, "context_only": True}
    assert not _mail(world, "observer-helper")


def test_a_reply_with_unreadable_bindings_keeps_admitted_observers_and_rejects_a_proved_move(world, monkeypatch):
    from ouroboros import delegate_interactions, owner_pause
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.server_routing_context import addressable_roots
    from tests._bindings import break_bindings, heal_bindings

    source, other = create_project(world.root, "survey")["chat_id"], create_project(world.root, "other")["chat_id"]
    for tid, room, project in (("target", other, "other"), ("observer", source, "survey"), ("paused", source, "survey"),
                               ("private-turn", source, ""), ("mirror", other, "other"), ("moved", source, "survey")):
        private = {"_is_direct_chat": True, "_project_scope_none": True} if not project else {}
        _running(world, _root(tid, chat_id=room, project_id=project, **private))
        _member(world, f"{tid}-helper", tid, tid)
    owner_pause.install_fence(world.root, "paused", request_id="pause-observer")
    row = _reply_row(world, "target", chat_id=source)
    break_bindings(world.root)
    assert addressable_roots(world.ctx).gap == "StoreMigrating"

    frames, rechecked = [], []
    monkeypatch.setattr(delegate_interactions, "place_at_receipt", lambda _root, tree, _rows: frames.append(tree))
    write = owner_relay.write_relay

    def at_append(drive, tid, **kwargs):
        if tid == "moved":
            rechecked.append(tid)
            heal_bindings(world.root)
            bind_task_to_project(world.root, tid, "other", other, origin={"absent": "system"})
        return write(drive, tid, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", at_append)
    address = _door(world, monkeypatch, row)
    assert world.turns == [(source, row["text"])] and rechecked == ["moved"]
    [observed] = _mail(world, "observer")
    assert observed["host_carried"] == {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True,
                                       "context_only": True, PROJECT_REPLY_CONTEXT: True}
    assert [entry["msg_id"] for entry in _mail(world, "observer-helper")] == [f"relay:carry-context:{address}:observer-helper"]
    for tid in ("target", "paused", "private-turn", "mirror", "moved"):
        assert not _mail(world, tid) and not _mail(world, f"{tid}-helper")
    assert frames == ["observer"]


@pytest.mark.parametrize("change", ["target_moved", "target_project_unreadable", "target_room_unreadable"])
def test_other_project_trees_do_not_expand_or_lose_the_source_room_after_receipt(world, monkeypatch, change):
    from ouroboros import project_admission
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project
    from ouroboros.store import StoreBusy

    source = create_project(world.root, "source", name="Source")["chat_id"]
    destination = create_project(world.root, "target-room", name="Target")["chat_id"]
    elsewhere = create_project(world.root, "elsewhere", name="Elsewhere")["chat_id"]
    for tid, room in (("target", destination), ("observer", source), ("former", destination), ("different", elsewhere)):
        pid = {source: "source", destination: "target-room", elsewhere: "elsewhere"}[room]
        _running(world, _root(tid, chat_id=room, project_id=pid))
        _member(world, f"{tid}-helper", tid, tid)
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    saved = _reply_row(world, "target", chat_id=source)
    carry, lookup = owner_relay.carry_held_at_receipt, project_admission.reserved_project_for_chat

    def after_receipt(*args, **kwargs):
        carry(*args, **kwargs)
        if change == "target_moved":
            bind_task_to_project(world.root, "target", "elsewhere", elsewhere, origin={"absent": "system"})
        elif change == "target_room_unreadable":
            resolve = RoomResolver.__call__

            def read_target(resolver, task_id, *args, **kwargs):
                if task_id == "target":
                    raise StoreBusy("target lineage busy", reason="contention")
                return resolve(resolver, task_id, *args, **kwargs)

            monkeypatch.setattr(RoomResolver, "__call__", read_target)
        else:
            def read(root, chat_id, *, rows=None):
                if chat_id == destination and rows is not None:
                    raise ValueError("broken routing fields in just the destination Project")
                return lookup(root, chat_id, rows=rows)

            monkeypatch.setattr(project_admission, "reserved_project_for_chat", read)

    monkeypatch.setattr(owner_relay, "carry_held_at_receipt", after_receipt)
    address = _door(world, monkeypatch, saved)
    assert not world.turns and _mail(world, "target")[0]["work_reply"]
    assert [entry["host_carried"] for entry in _mail(world, "observer")] == [
        {"went_to": "target", "context_only": True, PROJECT_REPLY_CONTEXT: True}]
    assert [entry["msg_id"] for entry in _mail(world, "observer-helper")] == [f"relay:carry-context:{address}:observer-helper"]
    assert not any(_mail(world, tid) for tid in ("different", "different-helper", "former", "former-helper"))


def test_a_reply_to_a_message_of_the_work_is_listed_for_safety_with_that_message(world, monkeypatch, custody):
    """The card case's control: my human's Reply to a message the work wrote (its chat row, linked to the work at
    acceptance) reaches the work's live helper, whose Safety check lists it with the message it answers, read whole."""
    from ouroboros import dialogue_store, owner_words as ow
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_references import resolve_reply
    from tests._helper_owner_words_shared import _drain

    _running(world, _root("target"))
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    _member(world, "helper", "target", "target")
    asked = {"chat_id": 1, "direction": "out", "ts": "2026-11-23T09:00:00+00:00", "text": "Shall I print the samples?"}
    dialogue_store.append(world.root, "chat", asked)
    message = format_address(row_address(asked))
    row = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-11-23T10:00:00+00:00", "text": "Yes, print them.",
           "client_message_id": "reply-to-row", "reply_to": {**resolve_reply(world.root, message), "work_task_id": "target"}}
    dialogue_store.append(world.root, "chat", row)
    address = _door(world, monkeypatch, row)
    assert [entry.get("work_reply") for entry in _mail(world, "target")] == [True]
    helper = _helper_ctx(world, "helper", "target", "target")
    _drain(helper)
    [source] = [item for item in ow.safety_sources(helper) if item.get("msg_id") == address]
    assert source["carried"] is True and source["reply_to"]["address"] == message
    assert "Shall I print the samples?" in source["reply_to"]["text"]


@pytest.mark.parametrize("state", ["paused", "held", "finished", "unconfirmed"])
def test_a_reply_its_work_cannot_take_now_reaches_nothing_of_its_tree(world, monkeypatch, custody, state):
    """No delivery, no carriage: a paused, held or finished addressee is answered by its source room, and a write whose
    outcome is unconfirmed is no delivery; in each, nothing goes down the work's tree at receipt and no session is
    framed (the room's answer and the unconfirmed copy's readers are the door's other contracts)."""
    from ouroboros import owner_pause, utils
    from tests._delegate_start_shared import _Stub, _install, _open_run

    if state == "finished":
        write_task_result(world.root, "target", "completed", chat_id=1, title="target", delegation_role="root",
                          root_task_id="target", result="Done.")
    else:
        _running(world, _root("target", **({"_owner_hold": {"reason": "test"}} if state == "held" else {})))
        assert open_author_intake(world.root, "target", "work:target", attempt=1)
    _member(world, "helper", "target", "target")
    _open_run(world.root, "run-live", task_id="helper", root_task_id="target")
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    if state == "paused":
        monkeypatch.setattr(owner_pause, "read_fence", lambda _root, key: (
            {"state": owner_pause.FENCE_PAUSED} if key == "target" else {}))
    if state == "unconfirmed":  # the append lands, its receipt is lost
        append = utils.append_jsonl
        monkeypatch.setattr(utils, "append_jsonl", lambda path, *a, **k: append(path, *a, **k) and path != _mailbox_path(
            world.root, "target"))
    _door(world, monkeypatch, _reply_row(world, "target"))
    assert [bool(entry.get("work_reply")) for entry in _mail(world, "target")] == {
        "paused": [False], "held": [False], "finished": [], "unconfirmed": [True]}[state]
    assert not _mail(world, "helper") and stub.posts == [], "no copy, no wake and no frame down its tree"


@pytest.mark.parametrize("fault", ["quote", "placement"])
def test_a_carriage_that_fails_after_the_reply_is_delivered_breaks_nothing_of_the_delivery(
        world, monkeypatch, custody, fault):
    """The work's letter is written before its tree is carried. A carriage that fails there, the tree's quote of the row
    or a session placement that cannot start, is logged and leaves the delivery whole: the work holds its one letter,
    the other reading work its quiet copy, the room a delivered receipt. What the receipt did not carry, the work's
    drain does (members are mailed before sessions are placed, so a failed placement leaves the helper its copy)."""
    from ouroboros import delegate_interactions, server_owner_routing
    from tests._delegate_start_shared import _Stub, _install, _open_run
    from tests._helper_owner_words_shared import _drain

    for tid in ("target", "observer"):
        _running(world, _root(tid))
        assert open_author_intake(world.root, tid, f"work:{tid}", attempt=1)
    _member(world, "helper", "target", "target")
    _open_run(world.root, "run-live", task_id="helper", root_task_id="target")
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    raised, receipts, quote, place = [], [], owner_relay.owner_quote, delegate_interactions.place_at_receipt

    def fail(*_args, **_kwargs):
        raised.append(fault)
        raise OSError("simulated carriage fault")

    if fault == "quote":  # the work's own letter is quoted first; the tree's quote of the row, after that letter, fails
        monkeypatch.setattr(owner_relay, "owner_quote", lambda *a, **k: fail() if _mail(world, "target") else quote(*a, **k))
    else:
        monkeypatch.setattr(delegate_interactions, "place_at_receipt", fail)
    monkeypatch.setattr(server_owner_routing, "_record_routing_receipt", lambda *_a, **kwargs: receipts.append(kwargs))
    address = _door(world, monkeypatch, _reply_row(world, "target"))
    assert raised == [fault], "the fault was met once, by the tree's carriage"
    assert [entry.get("work_reply") for entry in _mail(world, "target")] == [True], "the work keeps its one letter"
    assert [entry["host_carried"] for entry in _mail(world, "observer")] == [{"went_to": "target", "context_only": True}]
    assert [(receipt["target"], receipt["status"]) for receipt in receipts] == [("target", "delivered")]
    assert len(_mail(world, "helper")) == {"quote": 0, "placement": 1}[fault] and stub.posts == []
    monkeypatch.setattr(owner_relay, "owner_quote", quote)
    monkeypatch.setattr(delegate_interactions, "place_at_receipt", place)
    target = _helper_ctx(world, "target", "", "target")
    target.task_metadata = {"root_task_id": "target", "delegation_role": "root"}
    _drain(target)
    assert [entry["msg_id"] for entry in _mail(world, "helper")] == [f"relay:carry:{address}:helper"], "its drain carries"


def test_a_retrys_reply_reaches_the_helpers_and_sessions_under_both_of_its_attempts(world, monkeypatch, custody):
    """A hard-timeout retry (saved by an older version) answers under its logical root: the door carries the Reply to
    the helpers born under either attempt and frames every open session of the logical tree, the retry's own included.
    The cascade from the physical attempt alone would miss the session of a helper parented to the earlier attempt;
    the settled predecessor gets nothing, and the retry no copy of its own Reply."""
    from ouroboros.delegate_custody_reconcile import tree_open_runs
    from tests._delegate_start_shared import _Stub, _install, _open_run

    _retry(world)  # ``first`` interrupted; ``second`` runs under the logical root ``first``
    assert open_author_intake(world.root, "second", "work:second", attempt=1)
    _member(world, "early", "first", "first")
    _member(world, "late", "second", "first")
    for run, task in (("run-second", "second"), ("run-early", "early"), ("run-late", "late")):
        _open_run(world.root, run, task_id=task, root_task_id="first")  # a START records its ctx's root
    assert {run.run_id for run in tree_open_runs(world.root, "second")} == {"run-second", "run-late"}
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    address = _door(world, monkeypatch, _reply_row(world, "first"))  # the old card names the logical root
    for helper in ("early", "late"):
        (entry,) = _mail(world, helper)
        assert (entry["msg_id"], entry["host_carried"], entry["source_task_id"]) == (
            f"relay:carry:{address}:{helper}", {"went_to": ""}, "first")
    assert sorted(_posts(stub)) == [("run-early", address), ("run-late", address), ("run-second", address)]
    assert not _mail(world, "first"), "the settled predecessor gets nothing"
    assert [row.get("work_reply") for row in _mail(world, "second")] == [True], "the retry answers; no copy of its own"


@pytest.mark.parametrize("old_directive", [False, True], ids=["current", "before-the-card-was-recorded"])
def test_the_recipients_drain_and_round_top_write_and_frame_nothing_twice(world, monkeypatch, custody, old_directive):
    """The receipt's copies and frames, then the recipient's own drain over its held Reply (``carry_to_members``) and
    its round top (``place_rows_into_runs``): the same address and relay id, so no member is written again and no
    session takes a second frame; the round top tells the work once what the host placed in its session. The work's
    own Safety row and a new helper's inherited row name the accepted card, including when the work has the old
    directive without its card. Beside it, a row its source room answered while the work
    was paused goes down only as passive context: a ``carry-context`` copy that wakes no one, with no frame."""
    from ouroboros.delegate_interactions import place_rows_into_runs
    from ouroboros.owner_mailbox import passive_mail
    from ouroboros.owner_words import safety_sources
    from ouroboros.safety import _build_check_prompt
    from ouroboros.tools import control
    from tests._delegate_start_shared import _Stub, _install, _open_run
    from tests._helper_owner_words_shared import _api_row, _child, _drain, _root as _worker_root, _schedule, _settings

    _running(world, _root("target"))
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    _member(world, "helper", "target", "target")
    for run, task in (("run-helper", "helper"), ("run-root", "target")):
        _open_run(world.root, run, task_id=task, root_task_id="target")
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    reply = _reply_row(world, "target", text="Yes, go ahead.")
    address = _door(world, monkeypatch, reply)
    assert len(_mail(world, "helper")) == 1 and len(stub.posts) == 2
    answered = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-11-23T09:00:00+00:00",
                "text": "Said while it was paused", "client_message_id": "handled-1"}
    handled = owner_relay.owner_row_address(answered)
    owner_relay.write_relay(world.root, "target", relay_id=f"handled:work-reply:{handled}", note="", chat_id=1,
                            quotes=[owner_relay.owner_quote(world.root, answered, address=handled)], teller_task_id="",
                            canonical_root=world.root,
                            host_carried={"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True})
    target = _worker_root(world.root, metadata={"root_task_id": "target", "delegation_role": "root"}, owner_said=False)
    target.task_id, target.current_chat_id, target.task_attempt = "target", 1, 1
    _drain(target)
    assert owner_relay.held_owner_messages(target)[address]["carried"]["work_reply"] is True
    [source] = [item for item in safety_sources(target) if item.get("msg_id") == address]
    assert source["reply_to"]["address"] == "task:target", "the work's own Safety row names the card it answers"
    mail = {entry["msg_id"]: entry for entry in _mail(world, "helper")}
    assert set(mail) == {f"relay:carry:{address}:helper", f"relay:carry-context:{handled}:helper"}, "nothing twice"
    assert mail[f"relay:carry-context:{handled}:helper"]["host_carried"] == {
        "went_to": ROUTED_BY_HEAD, "handled_by_source_room": True}
    told = place_rows_into_runs(target)
    assert told == [f"[Host fact: my human's row {address} for session run run-root: delivered]"]
    assert len(stub.posts) == 2 and handled not in {addr for _run, addr in _posts(stub)}, "no frame twice, none passive"
    assert place_rows_into_runs(target) == [] and len(stub.posts) == 2
    assert passive_mail(mail[f"relay:carry-context:{handled}:helper"]), "the room's answered row wakes no one"
    assert not passive_mail(mail[f"relay:carry:{address}:helper"]), "the Reply is the helper's work's own input"

    # An old drain wrote the same digest and words without its card. The held row must fill that gap on scheduling.
    [directive] = [item for item in target._owner_directives if item.get("msg_id") == address]
    if old_directive:
        directive.pop("reply_to", None)
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    _, _, payload = _schedule(target, objective="Compare the two sets")
    helper = _child(world.root, payload)
    assert not _mail(world, helper.task_id) and not owner_relay.held_owner_messages(helper)
    prompt = _build_check_prompt("run_command", {"cmd": ["echo", "fixture"]}, ctx=helper, configured_secrets=())
    occasion = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1]
                          .split("\nProposed tool call:", 1)[0])["occasion"]
    [carried] = [source for source in occasion["sources"] if source.get("carried")]
    assert carried["content"] == reply["text"]
    assert carried["reply_to"] == {"address": "task:target", "kind": "work_card", "task_id": "target", "chat_id": 1,
                                   "role": "assistant", "author_label": "Ouroboros", "snippet": "target"}


# --- One attempt, several handoffs: a loop's close or dead writer speaks for its own handoff alone --------------------


def _closed_by_loop(world, task):
    """The loop's own scope ran and ended (``agent.handle_task``): its positive close stands."""
    with root_intake(world.root, task):
        pass


def test_two_replies_across_one_same_attempt_redispatch_both_reach_the_work(world):
    """A cold sleep leaves the loop without a terminal (``BudgetPauseRequested``), the supervisor parks the SAME attempt
    (``install_exact_budget_pause`` keeps ``_attempt``) and its wake hands it out again under a fresh
    ``phase_generation``. Parking, asleep and preparing again it takes the words; only the final close ends them."""
    from ouroboros.budget_pause import BudgetPauseRequested
    from ouroboros.conversation_lease import _intake_path

    first = _running(world, _root("work"), handoff="g1")
    with pytest.raises(BudgetPauseRequested), root_intake(world.root, first):
        assert _route(world, "work", row="a").outcome == "delivered"  # handoff g1 reads
        raise BudgetPauseRequested({"pause_id": "p", "rail": "model_sleep"})  # its loop leaves for a cold sleep
    assert not _intake_path(world.root, "work").exists(), "a park ends no reading: no close is left for it"
    assert _route(world, "work", row="b").outcome == "delivered", "parking: still RUNNING, the words wait for its wake"
    _park(world, first, **SLEEP)  # the supervisor's park: the same attempt waits in PENDING
    assert _route(world, "work", row="c").outcome == "delivered", "an unheld cold sleep wakes for it"
    world.ctx.PENDING.clear()
    second = _running(world, _root("work"), handoff="g2")  # the wake: attempt 1 again, a fresh handoff
    assert _route(world, "work", row="d").outcome == "delivered", "preparing again"
    with root_intake(world.root, second):
        assert _route(world, "work", row="e").outcome == "delivered"
        follow_loop_admission(types.SimpleNamespace(drive_root=world.root, task_id="work", task_attempt=1,
                                                    task_metadata={}), False)  # g2's final drain
        assert _route(world, "work", row="7").reason == "not_reading", "its own final close still ends the Reply"
    assert _route(world, "work", row="9").reason == "not_reading", "and so does its loop's end before the result"
    assert json.loads(_intake_path(world.root, "work").read_text())["phase_generation"] == "g2"
    assert [row["work_reply"] for row in _mail(world, "work")] == [True] * 5, "a to e: each once, none lost"


def test_a_close_naming_an_earlier_handoff_of_the_attempt_does_not_close_this_one(world):
    """Defence in depth for the close a final end leaves: should the attempt be handed out again, the earlier
    handoff's close is not this handoff's (``conversation_lease._same_handoff``)."""
    import os

    from ouroboros import conversation_lease

    _running(world, _root("work"), handoff="g2")
    conversation_lease._write_intake(world.root, "work", {"accepting": False, "conversation_key": "work:work",
                                                          "pid": os.getpid(), "attempt": 1, "phase_generation": "g1"})
    assert _route(world, "work").outcome == "delivered"
    conversation_lease._write_intake(world.root, "work", {"accepting": False, "conversation_key": "work:work",
                                                          "pid": os.getpid(), "attempt": 1, "phase_generation": "g2"})
    assert _route(world, "work", row="a").reason == "not_reading", "its own handoff's close ends it"


def test_a_dead_writers_open_fact_ends_only_its_own_handoff(world, monkeypatch):
    """A planned restart keeps a warm wait's attempt (``workers``' ``continuing_wait``) and its process dies: the open
    fact it left reads nothing while that handoff stands, and the same attempt handed out again prepares."""
    from ouroboros import conversation_lease

    _running(world, _root("work"), handoff="g1")
    conversation_lease._write_intake(world.root, "work", {"accepting": True, "conversation_key": "work:work",
                                                          "pid": 1, "attempt": 1, "phase_generation": "g1"})
    monkeypatch.setattr(conversation_lease, "_writer_alive", lambda _pid: False)  # its writer is gone
    assert _route(world, "work", row="a").reason == "not_reading", "the dead writer's own handoff reads nothing"
    _running(world, _root("work"), handoff="g2")  # the preserved successor's handoff: attempt 1 again
    assert _route(world, "work", row="b").outcome == "delivered", "preparing: g1's dead writer is not g2's"
    assert [row["work_reply"] for row in _mail(world, "work")] == [True]


def test_a_fact_naming_no_handoff_is_judged_by_its_attempt_as_before(world):
    """An older writer's close (written before facts named handoffs) still ends this attempt: no handoff on one side
    leaves the attempt to decide, so an upgrade never turns a closed loop into a reader."""
    import os

    from ouroboros import conversation_lease

    _running(world, _root("work"), handoff="g2")
    conversation_lease._write_intake(world.root, "work", {"accepting": False, "conversation_key": "work:work",
                                                          "pid": os.getpid(), "attempt": 1})
    assert _route(world, "work").reason == "not_reading"
    assert not _mail(world, "work")


def test_a_loops_intake_fact_names_its_handoff_through_its_drain_and_end(world, monkeypatch):
    from ouroboros import conversation_lease
    from ouroboros.conversation_lease import _intake_path, author_intake_closed
    from supervisor.worker_chat_lane import open_owner_intake

    task = _running(world, _root("work"), handoff="g1")
    with root_intake(world.root, task):
        follow_loop_admission(types.SimpleNamespace(drive_root=world.root, task_id="work", task_attempt=1,
                                                    task_metadata={}), False)
    fact = json.loads(_intake_path(world.root, "work").read_text())
    assert (fact["accepting"], fact["attempt"], fact["phase_generation"]) == (False, 1, "g1")
    assert author_intake_closed(world.root, "work", "", attempt=1, handoff="g1")
    assert not author_intake_closed(world.root, "work", "", attempt=1, handoff="g2")
    assert author_intake_closed(world.root, "work", "", attempt=1), "a reader naming no handoff: the attempt decides"
    monkeypatch.setattr(conversation_lease, "owner_conversation_key", lambda _task: "owner:1")
    turn = {**_root("turn"), "_attempt": 1}
    assert open_owner_intake(turn, world.root) == "owner:1"  # the host's fact, before any put
    assert "phase_generation" not in json.loads(_intake_path(world.root, "turn").read_text())
    assert open_owner_intake({**turn, "_phase_generation": "g1"}, world.root) == "owner:1"  # its carrier's take
    assert json.loads(_intake_path(world.root, "turn").read_text())["phase_generation"] == "g1"


# --- A work no first drain will reach cannot take the source room's Reply -------------------------------------------


@pytest.mark.parametrize("hold", ["_owner_hold", "_project_admission_restore_hold", "_cancel_intent_authority_hold"])
def test_a_held_queued_work_cannot_take_the_reply_and_keeps_it_as_context(world, hold):
    """``worker_assignment`` dispatches none of these rows (a restore-time unknown cancel authority is resolved before
    any dispatch): the source room answers and the work finds the words as passive context at a later drain."""
    write_task_result(world.root, "work", "requested", chat_id=1, title="work", delegation_role="root")
    world.ctx.PENDING.append({**_root("work"), hold: {"reason": "test"}})
    delivery = _route(world, "work")
    assert (delivery.outcome, delivery.reason, delivery.target) == ("fallback", "paused", "work")
    assert [(row.get("work_reply"), row["host_carried"].get("handled_by_source_room"))
            for row in _mail(world, "work")] == [(None, True)], "context only: no active Reply, no answer owed"


BINDING = "binding-1"
DOOR = {"origin_message_ref": {"chat_id": 1, "client_message_id": "owner-late-answer", "ts": "2026-10-29T13:00:00Z"}}
AUTHORITY = {"presence_binding_authority": {"binding_id": BINDING}}
SHAPES = {  # the records tests/test_presence_related_owner_work.py illustrates: how an owner's work, old and new, reads
    "plain": ({}, True),
    "related": ({"metadata": {"presence_binding_relation": {"binding_id": BINDING}}}, True),
    "old_owner_root": ({"metadata": {"work_kind": "owner", **AUTHORITY}, "source": "presence_promote", **DOOR}, True),
    "place_delegated": ({"metadata": AUTHORITY}, False),
    "ceiling_only": ({"task_contract": {"capability_ceiling": {}}}, False),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_an_addressed_reply_reaches_the_owners_work_by_its_whole_record_never_a_places(world, shape):
    extra, answers = SHAPES[shape]
    _running(world, _root("work", **extra))
    assert open_author_intake(world.root, "work", "work:work", attempt=1)
    delivery = _route(world, "work")
    assert (delivery.outcome, delivery.reason if not answers else "") == (
        ("delivered", "") if answers else ("fallback", "unresolved")), "a place's own work is no recipient"
    assert [row.get("work_reply") for row in _mail(world, "work")] == ([True] if answers else [])


@pytest.mark.parametrize("carrier", ["task", "metadata", "contract"])
def test_a_work_that_withholds_its_return_tool_cannot_take_the_reply_and_keeps_it_as_context(world, carrier):
    """Active delivery owes an answer in the source room through ``send_user_message``; with no way to give it the room
    answers (the work is named, its saved result readable) and the work still finds the words as context."""
    off = ["send_user_message"]
    extra = {"task": {"disabled_tools": off}, "metadata": {"metadata": {"disabled_tools": off}},
             "contract": {"task_contract": {"disabled_tools": off}}}[carrier]
    _running(world, _root("work", **extra))
    assert open_author_intake(world.root, "work", "work:work", attempt=1)
    delivery = _route(world, "work")
    assert (delivery.outcome, delivery.reason, delivery.target) == ("fallback", "cannot_answer", "work")
    assert work_reply.work_reply_fallback(delivery)["reader"]["arguments"]["task_id"] == "work"
    assert [(row.get("work_reply"), row["host_carried"].get("handled_by_source_room"))
            for row in _mail(world, "work")] == [(None, True)], "context only: no active Reply, no answer owed"


def test_withholding_any_other_tool_leaves_the_reply_with_its_work(world):
    _running(world, _root("work", disabled_tools=["send_photo", "show_card", "web_search"]))
    assert open_author_intake(world.root, "work", "work:work", attempt=1)
    assert _route(world, "work").outcome == "delivered"
    assert [row.get("work_reply") for row in _mail(world, "work")] == [True]


@pytest.mark.parametrize("standing, outcome, reason, mail", [
    ("reading", "fallback", "cannot_answer", [(None, True)]),
    ("queued", "fallback", "cannot_answer", [(None, True)]),  # its first drain reads, but it could not answer
    ("held", "fallback", "paused", [(None, True)]),  # the stronger state names itself
    ("closed", "fallback", "not_reading", []),  # no drain ever: nothing is written
])
def test_the_missing_return_tool_only_changes_what_would_have_been_a_delivery(world, standing, outcome, reason, mail):
    task = _root("work", disabled_tools=["send_user_message"])
    if standing == "reading":
        _running(world, task)
        assert open_author_intake(world.root, "work", "work:work", attempt=1)
    elif standing == "closed":
        _running(world, task)
        assert open_author_intake(world.root, "work", "work:work", attempt=1)
        follow_loop_admission(types.SimpleNamespace(drive_root=world.root, task_id="work", task_attempt=1,
                                                    task_metadata={}), False)
    else:
        write_task_result(world.root, "work", "requested", chat_id=1, title="work", delegation_role="root")
        world.ctx.PENDING.append({**task, **({"_owner_hold": {"reason": "test"}} if standing == "held" else {})})
    delivery = _route(world, "work")
    assert (delivery.outcome, delivery.reason) == (outcome, reason)
    assert [(row.get("work_reply"), row["host_carried"].get("handled_by_source_room"))
            for row in _mail(world, "work")] == mail


def test_a_return_tool_withheld_while_the_reply_waits_for_its_mail_lock_gives_the_words_to_the_room(world, monkeypatch):
    """The recipient is judged again under its mail lock, return capability included: never an active Reply a work
    that has since lost the means to answer."""
    from ouroboros import owner_relay

    task = _running(world, _root("work"))
    assert open_author_intake(world.root, "work", "work:work", attempt=1)
    real, withheld = owner_relay.write_relay, []

    def withhold_first(drive, tid, **kwargs):
        if kwargs.get("work_reply") and not withheld:  # chosen as a reader that answers; the tool goes before its lock
            withheld.append(tid)
            world.ctx.RUNNING[tid]["task"] = {**task, "disabled_tools": ["send_user_message"]}
        return real(drive, tid, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", withhold_first)
    delivery = _route(world, "work")
    assert withheld == ["work"] and (delivery.outcome, delivery.reason) == ("fallback", "cannot_answer")
    assert [row.get("work_reply") for row in _mail(world, "work")] == [None], "no active Reply"
    assert [row["host_carried"]["handled_by_source_room"] for row in _mail(world, "work")] == [True]


def test_only_real_mailbox_readers_hear_a_reply_as_context_and_none_needs_a_return_tool(world, monkeypatch):
    """The roster's reader flag is a first look; a deep review runs no loop, a place's work or a ceiling-bound task is
    no owner's reader, an old owner root is, and a work without its return tool may still observe."""
    from ouroboros import project_admission

    _running(world, _root("target"))
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    delivery = _route(world, "target")
    assert delivery.outcome == "delivered"
    readers = {"old_owner_root": SHAPES["old_owner_root"][0], "plain": {}, "observer": {"disabled_tools": ["send_user_message"]},
               "review": {"type": "deep_self_review"}, "place": SHAPES["place_delegated"][0],
               "ceiling": SHAPES["ceiling_only"][0]}
    tasks = {tid: _running(world, _root(tid, **extra)) for tid, extra in readers.items()}
    roots = RootSnapshot(pairs=tuple(({"task_id": tid, "status": "running", "room_reader": True}, frozenset({1}))
                                     for tid in tasks))
    monkeypatch.setattr(project_admission, "_registry_snapshot",
                        lambda *a, **k: pytest.fail("Main-only context read Project reservations"))
    work_reply.carry_reply_context(world.ctx, roots, 1, delivery)
    heard = {tid for tid in tasks if _mail(world, tid)}
    assert heard == {"old_owner_root", "plain", "observer"}
    for tid in heard:
        (entry,) = _mail(world, tid)
        assert entry["host_carried"] == {"went_to": "target", "context_only": True} and not entry.get("work_reply")


@pytest.mark.parametrize("when", ["after_the_census", "at_the_lock"])
@pytest.mark.parametrize("state, hears", [
    ("reading", True),    # control: its intake is open
    ("preparing", True),  # control: no fact of this handoff yet, so its first drain observes
    ("closed", False),    # its last drain closed while its row still runs
    ("held", False),      # a dispatch hold on its running row
])
def test_an_observer_that_stops_reading_after_the_census_gets_no_passive_copy(world, monkeypatch, when, state, hears):
    """The roster's reader flag is a census: it says a running root may read. The same reader rule as the addressed
    work's (no return tool) is read before the copy is written and again inside its locked admit, so a root that closed
    its last drain or took a hold since hears nothing, and a reading or preparing one still does."""
    from ouroboros import owner_relay

    _running(world, _root("target"))
    assert open_author_intake(world.root, "target", "work:target", attempt=1)
    delivery = _route(world, "target")
    assert delivery.outcome == "delivered"
    _running(world, _root("observer"))
    if state != "preparing":
        assert open_author_intake(world.root, "observer", "work:observer", attempt=1)
    roots = RootSnapshot(pairs=(({"task_id": "observer", "status": "running", "room_reader": True}, frozenset({1})),))

    def stop_reading():
        if state == "closed":
            follow_loop_admission(types.SimpleNamespace(drive_root=world.root, task_id="observer", task_attempt=1,
                                                        task_metadata={}), False)
        elif state == "held":
            world.ctx.RUNNING["observer"]["task"]["_owner_hold"] = {"reason": "test"}

    real, writes = owner_relay.write_relay, []

    def write_relay(drive, tid, **kwargs):
        writes.append(tid)
        if when == "at_the_lock":
            stop_reading()  # after the choice, before the mail lock's admit
        return real(drive, tid, **kwargs)

    if when == "after_the_census":
        stop_reading()
    monkeypatch.setattr(owner_relay, "write_relay", write_relay)
    work_reply.carry_reply_context(world.ctx, roots, 1, delivery)
    assert writes == ([] if when == "after_the_census" and not hears else ["observer"]), "refused before or at the write"
    assert [row["host_carried"] for row in _mail(world, "observer")] == (
        [{"went_to": "target", "context_only": True}] if hears else [])


@pytest.mark.parametrize("queued", [False, True], ids=["running", "queued"])
def test_a_deep_self_review_runs_no_mail_loop_so_the_source_room_answers(world, queued):
    review = _root("review", type="deep_self_review")
    if queued:
        write_task_result(world.root, "review", "requested", chat_id=1, title="review", delegation_role="root")
        world.ctx.PENDING.append(review)
    else:
        _running(world, review, handoff="g1")  # running, no intake fact: not "preparing", it never opens one
    delivery = _route(world, "review")
    assert (delivery.outcome, delivery.reason, delivery.target) == ("fallback", "not_reading", "review")
    assert not _mail(world, "review"), "nothing would ever drain it"


# --- A transition while the Reply waits for the work's mail lock ------------------------------------------------------


@pytest.mark.parametrize("parked_as, outcome, reason, mail", [
    ("cold_sleep", "delivered", "reading", [True]),   # its sleep wakes for the words
    ("owner_pause", "fallback", "paused", [None]),    # the room answers; the work keeps them as context
    ("other_drive", "fallback", "not_reading", []),   # never another mailbox than the one verified
    pytest.param("failed_wake", "fallback", "paused", [None], id="failed-wake"),
])
def test_a_reading_work_parked_while_the_reply_waits_for_its_mail_lock_is_judged_as_it_is_now(
        world, monkeypatch, parked_as, outcome, reason, mail):
    from ouroboros import owner_relay
    from ouroboros.budget_pause import exact_pause_marker
    from ouroboros.conversation_lease import close_author_intake

    task = _running(world, _root("work"), handoff="g1")
    assert open_author_intake(world.root, "work", "work:work", attempt=1)
    failed = {**SLEEP["_budget_pause"], "state": "paused", "pause_id": "p", "task_attempt": 1,
              "grant": {"grant_id": "g", "revoked_at": 2, "return_refusal": "saved_work_unverified"}}
    controls = {"cold_sleep": SLEEP, "owner_pause": {"_budget_pause": {"reason": "owner"}},
                "failed_wake": {"_budget_pause": exact_pause_marker(failed, default_root="work")},
                "other_drive": {**SLEEP, "drive_root": str(world.root / "elsewhere")}}[parked_as]
    real, moved = owner_relay.write_relay, []

    def park_first(drive, tid, **kwargs):
        if kwargs.get("work_reply") and not moved:  # chosen while RUNNING; parked before its mail lock
            moved.append(tid)
            close_author_intake(world.root, "work", own=True, attempt=1)  # its loop left for the park ...
            _park(world, task, **controls)  # ... and the supervisor parked the same attempt
        return real(drive, tid, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", park_first)
    delivery = _route(world, "work")
    assert moved == ["work"] and (delivery.outcome, delivery.reason) == (outcome, reason)
    assert [row.get("work_reply") for row in _mail(world, "work")] == mail
    assert not (world.root / "elsewhere").exists(), "nothing written beside a drive it was not chosen on"


# --- Settlement retires the close a loop leaves ----------------------------------------------------------------------


def test_settlement_retires_the_loops_closed_intake_also_of_a_work_that_never_had_mail(world):
    """The task-done seam and the off-loop sweep share ``task_custody.settle_task_mailbox``: a settled work's closed
    intake fact goes with its mailbox, and a work with no mailbox at all is still listed by its fact."""
    from ouroboros.conversation_lease import _intake_path
    from ouroboros.owner_mailbox import cleanup_task_mailbox, sweep_settled_owner_mailboxes

    for tid in ("done", "late", "live"):
        _closed_by_loop(world, _running(world, _root(tid), handoff="g1"))  # no mail ever written for any of them
        assert json.loads(_intake_path(world.root, tid).read_text())["accepting"] is False
    for tid in ("done", "late"):
        write_task_result(world.root, tid, "completed", chat_id=1, title=tid, result="done")
    assert cleanup_task_mailbox(world.root, "done") and not _intake_path(world.root, "done").exists(), "task-done seam"
    report = sweep_settled_owner_mailboxes(world.root)
    assert report["removed"] == ["late"] and not _intake_path(world.root, "late").exists(), "the sweep lists its fact"
    assert _intake_path(world.root, "live").exists() and report["kept"] == 1, "an unsettled work keeps its close"


# --- A park is durable before its loop leaves: until the row is parked, the park itself decides -----------------------


def _saved_park(world, tid, reason, *, attempt=1, state="paused", grant=None):
    """The attempt's durable pause, independent of its position in the queue."""
    from ouroboros.budget_pause import RAIL_MODEL_SLEEP, RAIL_OWNER_PAUSE, set_budget_pause

    rail = {"sleep": RAIL_MODEL_SLEEP, "owner": RAIL_OWNER_PAUSE}.get(reason, "global_exhausted")
    return set_budget_pause(world.root, tid, {
        "pause_id": f"p-{reason}-{attempt}", "state": state, "task_attempt": attempt, "reason": reason, "rail": rail,
        "scope": "root", "root_task_id": tid, "paused_at": 1.0, "source_ref": f"src-{tid}", "physical_calls": 1,
        **({"grant": grant} if grant else {}),
        **({"sleep": {"sleep_id": "s", "until": "2099-01-01T00:00:00Z"}} if reason == "sleep" else {})})


@pytest.mark.parametrize("reason, outcome", [
    ("budget", ("fallback", "paused")),     # money: it waits for a Resume, so the room answers
    ("owner", ("fallback", "paused")),      # a Pause
    ("authority", ("fallback", "paused")),  # a technical park
    ("sleep", ("delivered", "reading")),    # a voluntary unheld sleep wakes for the words
])
def test_a_park_saved_before_its_loop_leaves_decides_the_reply_until_the_row_is_parked(world, reason, outcome):
    from ouroboros.budget_pause import BudgetPauseRequested

    task = _running(world, _root("work"), handoff="g1")
    with pytest.raises(BudgetPauseRequested), root_intake(world.root, task):
        assert _route(world, "work", row="a").outcome == "delivered"  # reading
        pause = _saved_park(world, "work", reason)
        inside = _route(world, "work", row="b")  # its fact still open, the park already durable
        raise BudgetPauseRequested(pause)
    after = _route(world, "work", row="c")  # the loop left; the row is RUNNING until the supervisor parks it
    assert (inside.outcome, inside.reason) == (after.outcome, after.reason) == outcome
    mail = _mail(world, "work")
    assert [row.get("work_reply") for row in mail].count(True) == (3 if reason == "sleep" else 1), "a park holds none"
    assert sum(1 for row in mail if (row.get("host_carried") or {}).get("handled_by_source_room")) == (
        0 if reason == "sleep" else 2), "a held park keeps the words as context"


@pytest.mark.parametrize("failed_read", [True, False], ids=["failed-read", "lost-worker"])
def test_a_revoked_sleep_grant_decides_the_reply_while_the_row_is_still_running(world, monkeypatch, failed_read):
    from ouroboros.budget_pause import budget_pause_row, exact_pause_marker
    from ouroboros.consciousness_wake import wake_task_metadata
    from ouroboros.work_stop import stop_presentation
    from supervisor import queue, state
    from supervisor.budget_resume import revoke_exact_budget_resume
    from supervisor.exact_resume_publication import record_failed_wake_return

    monkeypatch.setattr(queue, "DRIVE_ROOT", world.root)
    monkeypatch.setattr(state, "load_state", lambda: {"bg_consciousness_enabled": True})
    task = _running(world, _root("work", metadata=wake_task_metadata("act", "heartbeat")), handoff="g2")
    grant = {"grant_id": "g", "generation": 2}
    pause = _saved_park(world, "work", "sleep", state="resume_granted", grant=grant)
    marker = exact_pause_marker(pause)
    handoff = task["_budget_pause_resume"] = {
        **marker["checkpoint"], "grant_id": grant["grant_id"], "grant_generation": grant["generation"], "pause": marker}
    if failed_read:
        record_failed_wake_return(types.SimpleNamespace(
            budget_drive_root=world.root, task_id="work", task_attempt=1, budget_pause_resume=handoff))
    # The first read can fail before intake opens. Only the source room can answer then.
    row = _reply_row(world, "work", text="Before revocation")
    with monkeypatch.context() as patch:
        _door(world, patch, row)
    assert world.turns == ([(1, row["text"])] if failed_read else [])
    [before] = _mail(world, "work")
    assert before["owner_rows"] == [row]
    assert (before.get("work_reply"), before.get("host_carried", {}).get("handled_by_source_room")) == (
        (None, True) if failed_read else (True, None))
    current = budget_pause_row(world.root, "work")
    assert current["state"] == "resume_granted" and not current["grant"].get("revoked_at")
    assert "refusal" not in exact_pause_marker(current) and not stop_presentation({"budget_pause": current})["resumable"]
    # Worker health revokes on its copy before install_exact_budget_pause moves the RUNNING row.
    assert revoke_exact_budget_resume(dict(task), "worker_death_before_consumption")
    delivery = _route(world, "work")
    [_, entry] = _mail(world, "work")
    assert entry["owner_rows"] == [QUOTE["owner_row"]]
    if failed_read:
        assert (delivery.outcome, delivery.reason) == ("fallback", "paused")
        assert entry["host_carried"]["handled_by_source_room"] and not entry.get("work_reply")
    else:
        assert (delivery.outcome, delivery.reason) == ("delivered", "reading")
        assert entry["work_reply"] is True


@pytest.mark.parametrize("failed_read", [False, True], ids=["lost-worker", "failed-read"])
@pytest.mark.parametrize("before_revocation", [True, False], ids=["before-revocation", "after-revocation"])
def test_deferred_sleep_repark_keeps_reply_and_wake_policy_through_shutdown(
        world, monkeypatch, failed_read, before_revocation):
    from ouroboros import budget_pause as bp
    from ouroboros.consciousness_wake import wake_task_metadata
    from ouroboros.pause_notices import WAKE_RETURN_REFUSED
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.task_results import load_task_result
    from ouroboros.utils import iter_jsonl_objects
    from ouroboros.work_stop import continuation_refusal, stop_presentation
    from ouroboros.working_checkpoint import checkpoint_path
    from supervisor import park_confirmation, worker_health
    from supervisor.exact_resume_publication import record_failed_wake_return
    from supervisor.queue_publication import persist_queue_snapshot
    from supervisor.sleep_wake import wake_ready_sleepers
    from supervisor.task_reaper import TerminalFileRecoveryPending
    from tests._budget_pause_exact_helpers import _install_queue, cold_park
    from tests._worker_recovery_helpers import InertProcess, _pool_events

    q, state, workers = _install_queue(world.root, monkeypatch)
    _pool_events(workers, monkeypatch)
    world.ctx = q
    # Unlike the routing-only fixture this recovery uses the real publication barrier.
    monkeypatch.setattr(q, "persist_queue_snapshot", persist_queue_snapshot)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    monkeypatch.setattr(state, "load_state", lambda: {"bg_consciousness_enabled": True})
    tid = "sleeper"
    _running(world, _root(tid, type="task", _attempt=1, metadata=wake_task_metadata("act", "heartbeat")))
    cold_park(world.root, monkeypatch, workers, q, tid, wake_after_sec=3600)
    assert _route(world, tid, row="a").outcome == "delivered"
    [first] = wake_ready_sleepers(q, only=tid)
    assert first["ok"], first
    meta = workers.RUNNING[tid] = {"task": workers.PENDING.pop(), "worker_id": 0, "attempt": 1}
    handoff = meta["task"]["_budget_pause_resume"]
    if failed_read:
        record_failed_wake_return(types.SimpleNamespace(
            budget_drive_root=world.root, task_id=tid, task_attempt=1, budget_pause_resume=handoff))
    worker = workers.WORKERS[0] = types.SimpleNamespace(busy_task_id=tid, proc=InertProcess())
    worker.proc.terminate()
    job = dict(worker=worker, worker_id=0, task_id=tid, task=dict(meta["task"]), meta=meta,
               attempt=1, drive_root=str(world.root), exitcode=1)
    read, gaps = bp.budget_pause_row, []

    def unavailable(root, key):
        if before_revocation:
            if len(gaps) == 2:  # the reaper and shutdown both missed it, then revocation can read again
                return read(root, key)
        elif job["task"].get("_budget_pause_resume"):  # let the reaper revoke, then miss the park through shutdown
            return read(root, key)
        gaps.append(key)
        raise OSError("pause temporarily unreadable")

    with monkeypatch.context() as gap:
        gap.setattr(bp, "budget_pause_row", unavailable)
        with pytest.raises(TerminalFileRecoveryPending):
            worker_health._complete_exact_budget_pause_after_death(job, world.root, job["task"], tid, 1)
    workers.WORKERS.clear()  # no process to signal during shutdown
    assert q.RUNNING[tid] is meta and not q.PENDING and gaps == [tid]
    assert not checkpoint_path(world.root, tid, 1).exists()
    grant = read(world.root, tid)["grant"]
    assert bool(grant.get("revoked_at")) is not before_revocation
    assert bool(grant.get("return_refusal")) is failed_read
    delivery = _route(world, tid, row="b")
    assert (delivery.outcome, delivery.reason) == (("fallback", "paused") if failed_read else ("delivered", "reading"))
    assert [entry.get("work_reply") for entry in _mail(world, tid)] == [True, None if failed_read else True]
    if not failed_read and not before_revocation:
        point = meta["task"]["_budget_pause"]["checkpoint"]
        with monkeypatch.context() as mismatch:
            mismatch.setitem(point, "source_ref", {"path": "another"})
            assert _route(world, tid, row="c").reason == "paused"
        with monkeypatch.context() as fence:
            fence.setitem(q.BUDGET_ROOT_FENCES, tid, {"status": "paused", "fence_id": "later"})
            assert _route(world, tid, row="d").reason == "paused"

    def card_unavailable(*args, **kwargs):
        raise OSError("the park's card cannot be saved until boot")

    with monkeypatch.context() as gap:
        gap.setattr(bp, "budget_pause_row", unavailable)
        if failed_read and not before_revocation:
            gap.setattr(park_confirmation, "write_task_result", card_unavailable)
        assert workers.kill_workers(force=True, stop_source="server_shutdown", retain_saved_work=True,
                                    terminal_status="cancelled", archive_service_logs=False, reconcile_delegate_custody=False)
    assert gaps == [tid, tid] and not q.RUNNING and [task["id"] for task in q.PENDING] == [tid]
    if failed_read and not before_revocation:
        [saved] = load_queue_document(world.root, fresh=True)["pending"]
        assert saved["task"]["_park_confirmation"] and saved["task"]["_park_confirmation_grant"] == handoff["grant_id"]
    q.PENDING.clear()
    q.init(world.root)
    assert q.restore_pending_from_snapshot() == 1
    [back] = q.PENDING
    stored = load_task_result(world.root, tid, strict=True)
    pause = stored["budget_pause"]
    assert stored["status"] == "scheduled" and pause["state"] == "paused" and pause["grant"]["revoked_at"]
    assert pause["grant"]["grant_id"] == handoff["grant_id"] and not back.get("_budget_pause_resume")
    assert back["_budget_pause"]["checkpoint"]["source_ref"] == pause["source_ref"] == handoff["source_ref"]
    [wake] = wake_ready_sleepers(q, only=tid)
    if failed_read:
        assert not wake["ok"] and stop_presentation(back)["resumable"]
        refusal = {"reason": "restore_refused:saved_work_unverified", "task_attempt": 1,
                   "pause_id": handoff["pause_id"], "grant_id": handoff["grant_id"]}
        [event] = [e for e in iter_jsonl_objects(world.root / "logs" / "events.jsonl")
                   if e.get("type") == "budget_scope_paused" and e.get("park_grant_id") == handoff["grant_id"]]
        assert stored["reason_code"] == "restore_refused" and stored["result"] == WAKE_RETURN_REFUSED
        assert continuation_refusal(back) == stored["resource_limit"]["refusal"] == event["refusal"] == refusal
        assert stored["resource_limit"]["auto_resume"] is event["auto_resume"] is False
        assert stored["resource_limit"]["resume_policy"] == bp.RESUME_POLICY
        assert q.resume_budget_paused_task(tid)["ok"]
    else:
        assert wake["ok"] and not continuation_refusal(back)
    assert back["_budget_pause_resume"]["grant_id"] != handoff["grant_id"]


def test_a_failed_money_return_leaves_the_reply_to_the_room_after_the_fence_lifts(world, monkeypatch):
    from ouroboros.budget_pause import budget_pause_row, exact_pause_marker
    from ouroboros.consciousness_wake import wake_task_metadata
    from ouroboros.work_stop import stop_presentation
    from supervisor import queue, state
    from supervisor.budget_resume import revoke_exact_budget_resume
    from supervisor.exact_resume_publication import apply_handoff, record_failed_wake_return

    monkeypatch.setattr(queue, "DRIVE_ROOT", world.root)
    monkeypatch.setattr(state, "load_state", lambda: {"bg_consciousness_enabled": True})
    task = _park(world, _root("work", metadata=wake_task_metadata("act", "heartbeat")))
    grant = {"grant_id": "g", "generation": 2, "granted_at": "2026-11-23T10:00:00Z"}
    pause = _saved_park(world, "work", "budget", state="resume_granted", grant=grant)
    marker = task["_budget_pause"] = {**exact_pause_marker(pause), "fence_id": "f"}
    world.ctx.BUDGET_ROOT_FENCES = {"work": {"status": "paused", "fence_id": "f"}}
    handoff = {**marker["checkpoint"], "grant_id": "g", "grant_generation": 2, "pause": marker}
    with queue._queue_lock:
        apply_handoff(world.ctx, task, handoff, grant, marker, {}, actor=True, observed_fence={})
    assert not world.ctx.BUDGET_ROOT_FENCES and "_budget_pause" not in task
    world.ctx.RUNNING["work"] = {"task": world.ctx.PENDING.pop(), "attempt": 1}
    assert _route(world, "work", row="a").outcome == "delivered"
    record_failed_wake_return(types.SimpleNamespace(
        budget_drive_root=world.root, task_id="work", task_attempt=1, budget_pause_resume=handoff))
    delivery = _route(world, "work", row="b")
    assert (delivery.outcome, delivery.reason) == ("fallback", "paused")
    first, second = _mail(world, "work")
    assert first["work_reply"] and second["host_carried"]["handled_by_source_room"] and not second.get("work_reply")
    assert budget_pause_row(world.root, "work")["state"] == "resume_granted"
    assert revoke_exact_budget_resume(dict(task), "worker_death_before_consumption")
    restored = budget_pause_row(world.root, "work")
    assert restored["grant"]["revoked_at"] and "refusal" not in exact_pause_marker(restored)
    assert stop_presentation({"budget_pause": restored})["reason"]["code"] == "spending_limit"


@pytest.mark.parametrize("change", ["none", "later_attempt", "replacement_grant", "other_source", "consumed"])
def test_a_failed_technical_return_holds_only_its_own_preparing_reader(world, change):
    task = _running(world, _root("work"), attempt=2 if change == "later_attempt" else 1, handoff="g2")
    grant = {"grant_id": "g", "return_refusal": "saved_work_unverified"}
    if change == "consumed":
        grant["consumed_at"] = 2
    pause = _saved_park(world, "work", "authority", state="resume_granted", grant=grant)
    task["_budget_pause_resume"] = {"pause_id": pause["pause_id"],
                                    "source_ref": "other" if change == "other_source" else pause["source_ref"],
                                    "grant_id": "new" if change == "replacement_grant" else "g"}
    delivery = _route(world, "work")
    assert (delivery.outcome, delivery.reason) == (
        ("fallback", "paused") if change == "none" else ("delivered", "reading"))


@pytest.mark.parametrize("pause", ["older_attempt", "granted", "consumed", "abandoned"])
def test_a_pause_that_is_no_park_of_this_handoff_leaves_the_reply_to_the_work(world, pause):
    """Only this attempt's saved, ungranted money park (``pausing``/``paused``) decides; an older attempt's pause, a granted
    or consumed one (the handoff that runs it now) and an abandoned one leave the preparing work its Reply."""
    attempt = 2 if pause == "older_attempt" else 1
    _running(world, _root("work"), attempt=attempt, handoff="g2")
    state = {"older_attempt": "paused", "granted": "resume_granted", "consumed": "resumed", "abandoned": "abandoned"}
    _saved_park(world, "work", "budget", attempt=1, state=state[pause])
    assert _route(world, "work").outcome == "delivered"
    assert [row["work_reply"] for row in _mail(world, "work")] == [True]


@pytest.mark.parametrize("end", ["terminal", "money_park", "sleep_park"])
def test_a_direct_owner_turns_carrier_route_through_its_terminal_or_its_park(world, monkeypatch, end):
    """The real carrier (``worker_chat_lane.CarrierTurn``) owns the turn's ``owner:`` fact, never ``root_intake``. Its
    terminal is stored before ``ended()`` removes the fact (``emit_task_results`` inside the body, ``ended`` in
    ``run_worker_task``'s ``finally``); its park is durable before the body leaves."""
    import queue as stdqueue
    from contextlib import nullcontext

    from ouroboros import conversation_lease
    from ouroboros.budget_pause import BudgetPauseRequested
    from supervisor.worker_chat_lane import CarrierTurn

    monkeypatch.setattr(conversation_lease, "owner_conversation_key", lambda _task: "owner:1")
    turn = _running(world, {**_root("turn"), "_is_direct_chat": True, "metadata": {}}, handoff="g1")
    carrier = CarrierTurn(turn, world.root, stdqueue.Queue())
    try:
        assert carrier.intake == "owner:1"
        with pytest.raises(BudgetPauseRequested) if end != "terminal" else nullcontext(), root_intake(world.root, turn):
            assert _route(world, "turn", row="a").outcome == "delivered"  # reading under its carrier's fact
            if end == "terminal":
                follow_loop_admission(types.SimpleNamespace(drive_root=world.root, task_id="turn", task_attempt=1,
                                                            task_metadata={}), False)  # its final drain
                inside = _route(world, "turn", row="b")
            else:
                pause = _saved_park(world, "turn", "budget" if end == "money_park" else "sleep")
                inside = _route(world, "turn", row="b")  # the carrier's fact still open
                raise BudgetPauseRequested(pause)
        if end == "terminal":
            write_task_result(world.root, "turn", "completed", chat_id=1, title="turn", result="done")  # stored first
        carrier.ended()  # then the carrier lets go of its fact
        assert not conversation_lease._intake_path(world.root, "turn").exists()
        after = _route(world, "turn", row="c")
    finally:
        carrier.ended()
    expected = {"terminal": ("fallback", "not_reading"), "money_park": ("fallback", "paused"),
                "sleep_park": ("delivered", "reading")}[end]
    assert (inside.outcome, inside.reason) == (after.outcome, after.reason) == expected
    assert [row.get("work_reply") for row in _mail(world, "turn")].count(True) == (3 if end == "sleep_park" else 1)


@pytest.mark.parametrize("mail", [False, True], ids=["no_mail", "with_mail"])
def test_settlement_never_reports_gone_an_intake_fact_it_could_not_remove(world, monkeypatch, mail):
    """A refused intake unlink keeps the id ``kept`` in the sweep even when its mailbox did go (the sweep's own
    ``cleanup_task_mailbox`` answer, never the vanished ``.jsonl``), and the next pass removes it and says so."""
    import pathlib

    from ouroboros.conversation_lease import _intake_path
    from ouroboros.owner_mailbox import cleanup_task_mailbox, sweep_settled_owner_mailboxes, write_task_message

    _closed_by_loop(world, _running(world, _root("done"), handoff="g1"))
    if mail:  # words after its last drain: unread, carried into its row by the same settlement
        write_task_message(world.root, "Late words.", "done", source_task_id="parent")
    write_task_result(world.root, "done", "completed", chat_id=1, title="done", result="done")
    real, refusing = pathlib.Path.unlink, [True]

    def unlink(self, *args, **kwargs):
        if refusing[0] and self.name == "done.intake.json":
            raise PermissionError("a reader holds it open")  # as Windows refuses
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "unlink", unlink)
    assert _mailbox_path(world.root, "done").exists() is mail
    assert sweep_settled_owner_mailboxes(world.root) == {"removed": [], "kept": 1}, "the sweep first: the fact stayed"
    assert _intake_path(world.root, "done").exists() and not _mailbox_path(world.root, "done").exists()
    assert cleanup_task_mailbox(world.root, "done") is False, "a single cleanup says the same"
    refusing[0] = False  # the reader let go: the next pass removes it and says so
    assert sweep_settled_owner_mailboxes(world.root) == {"removed": ["done"], "kept": 0}
    assert not _intake_path(world.root, "done").exists()


# --- Autonomous work held by Consciousness Off or Panic cannot consume the source room's Reply -----------------------


@pytest.mark.parametrize("kind", ["own", "focus", "started"])
@pytest.mark.parametrize("standing", ["queued", "cold_sleep", "running"])
@pytest.mark.parametrize("gate", ["off", "panic"])
def test_autonomous_work_held_by_consciousness_off_or_panic_falls_back_to_source_room(
        world, monkeypatch, kind, standing, gate):
    from ouroboros import consciousness as clock_module
    from ouroboros.consciousness_wake import wake_task_metadata
    from supervisor import state

    own = wake_task_metadata("act", "heartbeat")
    meta = {
        "own": own,
        "focus": {**own, "wake_cause": "focus", "consciousness_cause": "place:mail"},
        "started": {"initiator": "consciousness", "work_kind": "consciousness", "consciousness_cause": "started"},
    }[kind]
    enabled, panic = {"value": gate != "off"}, {"value": gate == "panic"}
    monkeypatch.setattr(state, "load_state", lambda: {"bg_consciousness_enabled": enabled["value"]})
    monkeypatch.setattr(clock_module, "panic_blocks_wake", lambda _root: panic["value"])

    task = _root("auto", metadata=meta)
    if standing == "running":
        _running(world, task, handoff="g1")
        assert open_author_intake(world.root, "auto", "work:auto", attempt=1)
    else:
        write_task_result(world.root, "auto", "scheduled", chat_id=1, title="auto", delegation_role="root")
        world.ctx.PENDING.append({**task, **(SLEEP if standing == "cold_sleep" else {})})

    held = _route(world, "auto", row="a")
    assert (held.outcome, held.reason, held.target) == ("fallback", "paused", "auto")
    assert [(r.get("work_reply"), (r.get("host_carried") or {}).get("handled_by_source_room"))
            for r in _mail(world, "auto")] == [(None, True)]

    enabled["value"], panic["value"] = True, False
    live = _route(world, "auto", row="b")
    assert (live.outcome, live.target) == ("delivered", "auto")
    assert [r.get("work_reply") for r in _mail(world, "auto")] == [None, True]


def test_consciousness_off_preserves_owner_work_stops_closed_and_passive_observer_contracts(world, monkeypatch):
    from ouroboros import consciousness as clock_module
    from ouroboros import owner_relay
    from supervisor import state

    enabled = {"value": False}
    monkeypatch.setattr(state, "load_state", lambda: {"bg_consciousness_enabled": enabled["value"]})
    monkeypatch.setattr(clock_module, "panic_blocks_wake", lambda _root: False)
    auto_meta = {"initiator": "consciousness", "work_kind": "consciousness", "consciousness_cause": "started"}

    # Ordinary owner work (unmarked, owner-marked, and owner-commissioned) still receives Replies while Off.
    for tid, meta in (("plain", {}), ("owner", {"work_kind": "owner"}),
                      ("commissioned", {"initiator": "consciousness", "work_kind": "owner"})):
        write_task_result(world.root, tid, "requested", chat_id=1, title=tid, delegation_role="root")
        world.ctx.PENDING.append(_root(tid, metadata=meta))
        delivery = _route(world, tid, row=tid[0])
        assert (delivery.outcome, delivery.target) == ("delivered", tid)
        assert [r.get("work_reply") for r in _mail(world, tid)] == [True]

    # A closed autonomous work stays not_reading (no passive context written into a dead mailbox).
    closed = _running(world, _root("closed-auto", metadata=auto_meta), handoff="g1")
    _closed_by_loop(world, closed)
    assert _route(world, "closed-auto", row="d").reason == "not_reading"
    assert not _mail(world, "closed-auto")

    # Turning Consciousness Off while waiting for the mail lock rechecks inside admit and falls back.
    enabled["value"] = True
    _running(world, _root("race-auto", metadata=auto_meta), handoff="g1")
    assert open_author_intake(world.root, "race-auto", "work:race-auto", attempt=1)
    real, flipped = owner_relay.write_relay, []

    def flip_off(drive, tid, **kwargs):
        if kwargs.get("work_reply") and not flipped:
            flipped.append(tid)
            enabled["value"] = False
        return real(drive, tid, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", flip_off)
    raced = _route(world, "race-auto", row="e")
    assert flipped == ["race-auto"] and (raced.outcome, raced.reason) == ("fallback", "paused")
    assert [(r.get("work_reply"), (r.get("host_carried") or {}).get("handled_by_source_room"))
            for r in _mail(world, "race-auto")] == [(None, True)]

    # Passive room observer: autonomous work held by Off gets no passive copy; ordinary owner work still does.
    monkeypatch.setattr(owner_relay, "write_relay", real)
    _running(world, _root("target", metadata={"work_kind": "owner"}), handoff="g1")
    _running(world, _root("obs-owner", metadata={"work_kind": "owner"}), handoff="g1")
    _running(world, _root("obs-auto", metadata=auto_meta), handoff="g1")
    delivery = _route(world, "target", row="9")
    assert delivery.outcome == "delivered"
    roots = RootSnapshot(pairs=tuple(({"task_id": tid, "status": "running", "room_reader": True}, frozenset({1}))
                                     for tid in ("target", "obs-owner", "obs-auto")))
    work_reply.carry_reply_context(world.ctx, roots, 1, delivery)
    assert [r["host_carried"] for r in _mail(world, "obs-owner")] == [{"went_to": "target", "context_only": True}]
    assert not _mail(world, "obs-auto")


def _row(root, chat_id, text, ts, **extra):
    row = ds.append(root, "chat", {"chat_id": chat_id, "ts": ts, "text": text, **extra}, feed=True).row
    return format_address(row_address(row))


def _ask(root, asker, chat_id, quiz_id="route"):
    """``asker``'s question published as ``message_bus.send_quiz`` stores it: its card's row address."""
    record_asked(root, asker, quiz_id=quiz_id, question="Which route?", options=["River", "Weir"],
                 wait_for_answer=True, chat_id=chat_id)
    record_publication(root, asker, quiz_id, chat_id)
    return _row(root, chat_id, "Which route?", "2026-11-30T09:00:00+00:00", direction="out", type="quiz",
                task_id=asker, client_message_id=f"quiz_publication:{asker}:{quiz_id}",
                quiz={"quiz_id": quiz_id, "options": [{"label": "River"}, {"label": "Weir"}], "state": "open"})


def test_a_reply_to_a_question_reaches_its_asking_work_as_the_works_card_and_rows_do(world):
    """A whole-row Reply to a question card resolves, like the work's card and its other rows, to the work that asked
    it, whose mailbox takes the words; a Reply answers nothing: the question stays open."""
    room = create_project(world.root, "survey", name="Survey notes", origin="owner_ui")["chat_id"]
    _running(world, {"id": "asker", "chat_id": room, "delegation_role": "root", "root_task_id": "asker"})
    assert open_author_intake(world.root, "asker", "work:asker", attempt=1)
    question = _ask(world.root, "asker", room)
    note = _row(world.root, room, "Counting herons at the weir first.", "2026-11-30T08:55:00+00:00",
                direction="out", task_id="asker", type="proactive_message")
    plain = _row(world.root, room, "The bank closes at noon.", "2026-11-30T08:50:00+00:00", direction="in")
    verdicts = {name: ingress_reply(world.root, {"reply_to": address}, route_work=True)
                for name, address in (("question", question), ("note", note), ("card", "task:asker"), ("plain", plain))}
    assert (verdicts["question"]["address"], verdicts["question"]["kind"]) == (question, "question")
    assert {name: (v.get("work_task_id"), v.get("ordinary")) for name, v in verdicts.items()} == {
        "question": ("asker", None), "note": ("asker", None), "card": ("asker", None), "plain": (None, True)}
    outcomes = [work_reply.route_work_reply(world.ctx, verdicts[name], {"chat_id": room, "row_sha256": sha * 64}, None)
                for name, sha in (("question", "a"), ("note", "b"), ("card", "c"))]
    assert [delivery.outcome for delivery in outcomes] == ["delivered"] * 3
    assert [row.get("work_reply") for row in _mail(world, "asker")] == [True] * 3
    block = quiz_states(world.root, "asker")["route"]
    assert block["state"] == "open" and "answered_index" not in block and not block.get("comment")


def test_a_direct_main_turns_question_takes_its_reply_as_an_ordinary_turn_like_its_other_rows(world):
    write_task_result(world.root, "turn", "running", chat_id=1, title="turn", _is_direct_chat=True)
    question = _ask(world.root, "turn", 1, quiz_id="digest")
    answer = _row(world.root, 1, "Here is the tally so far.", "2026-11-30T08:58:00+00:00", direction="out", task_id="turn")
    verdicts = {name: ingress_reply(world.root, {"reply_to": address}, route_work=True)
                for name, address in (("question", question), ("answer", answer))}
    assert verdicts["question"]["kind"] == "question"
    assert {name: (v.get("work_task_id"), v.get("ordinary")) for name, v in verdicts.items()} == {
        "question": (None, True), "answer": (None, True)}
    assert quiz_states(world.root, "turn")["digest"]["state"] == "open"
