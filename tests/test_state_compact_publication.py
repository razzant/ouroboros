"""Both /api/state views observe one census. Only the older wire pays for complete maps."""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading

import pytest

from ouroboros import projects_registry as registry, store_bindings
from ouroboros.gateway import state, state_publication as publication
from ouroboros.task_results import write_task_result
from tests._budget_pause_exact_helpers import _parked
from tests._queue_state import gateway  # noqa: F401
from tests._state_publication import (  # noqa: F401
    STATE_FIELDS, _get, _nested, _payload, _request, fail_actor_selection, serving_gateway,
)


COMPACT = b"view=compact"
LEGACY = {"task_bindings", "task_bindings_revision", "task_bindings_unchanged", "project_chat_ids"}


def _read(serving, query=COMPACT):
    response = _get(serving.app, query)
    return _payload(response), int(response.headers[publication.GENERATION_HEADER])


def _running(serving, task_id):
    task = {"id": task_id, "chat_id": 1, "root_task_id": task_id, "delegation_role": "root"}
    write_task_result(serving.root, task_id, "running", chat_id=1, root_task_id=task_id)
    serving.queue.RUNNING[task_id] = {"task": task, "started_at": 1.0, "attempt": 1}


def _move(root, task_id, project):
    registry.bind_task_to_project(root, task_id, project["id"], origin={"absent": "system"})


def _episodes(*ids, last_status="completed"):
    from ouroboros.owner_continue import binding_sha

    rows = {tid: {"task_id": tid, "chat_id": 1, "status": "completed"} for tid in ids}
    rows[ids[-1]]["status"] = last_status
    for prior, current in zip(ids, ids[1:]):
        link = {"successor_task_id": current, "action_nonce": "nonce-1234"}
        binding = {"verb": "continue", "predecessor_task_id": prior, **link}
        receipt = {"binding": binding, "binding_sha256": binding_sha(binding)}
        rows[prior]["continued_by"] = {**receipt, **link, "state": "admitted"}
        rows[current].update(continuation_admission=receipt, metadata={"continuation": {"predecessor_task_id": prior}})
    return rows


@pytest.mark.parametrize("dated", [False, True])
def test_compact_never_requests_or_encodes_the_complete_maps(serving, monkeypatch, dated):
    from ouroboros import dialogue_store, room_messages
    from ouroboros.gateway import state_addresses

    project = registry.create_project(serving.root, "atlas", name="Atlas")
    registry.create_project(serving.root, "quiet", name="Quiet")
    _running(serving, "working")
    _move(serving.root, "working", project)
    _move(serving.root, "old-unrelated", project)
    if dated:
        dialogue_store.ensure(serving.root)
        room_messages.run(serving.root, lambda: False)
    calls, selections = [], []
    select = store_bindings.slim_rows_in

    def selected(txn, ids):
        selections.append(set(ids))
        return select(txn, selections[-1])

    def unexpected(*args, **kwargs):
        calls.append(1)  # counted even when the projection would catch the error
        raise AssertionError("lifetime export on the compact path")

    monkeypatch.setattr(store_bindings, "slim_rows_in", selected)
    monkeypatch.setattr(state_addresses, "placement_revision", lambda root: "opaque")
    for module, names in ((registry, ("all_task_project_bindings", "readable_rooms", "projects_summary")),
                          (store_bindings, ("projection", "display")), (room_messages, ("read",)),
                          (dialogue_store, ("rooms",)), (publication, ("wire_bindings", "map_revision"))):
        for name in names:
            monkeypatch.setattr(module, name, unexpected)
    body, generation = _read(serving, COMPACT + b"&bindings_since=ignored")
    assert set(body) == (STATE_FIELDS - LEGACY) | {"view", "placement_revision"}
    assert body["view"] == "compact" and body["placement_revision"] == "opaque"
    assert body["project_listable_count"] == 2
    if dated:
        assert body["project_messages_revision"]
    else:
        assert body["project_messages_revision"] is None
    assert {p["id"] for p in body["projects"]} == {"atlas", "quiet"}
    assert next(p for p in body["projects"] if p["id"] == "quiet")["has_thread_activity"] is False
    [activity] = body["active_chat_activities"]
    assert (activity["project_id"], activity["project_name"]) == ("atlas", "Atlas")
    [work] = body["works"]
    assert work["room"] == project["chat_id"] and work["convertible_to_project"] is False
    assert _read(serving)[1] == generation
    assert set().union(*selections) == {"working"} and not calls
    assert serving.app.state.state_publication.held.legacy is None


def test_pins_and_a_question_of_an_ended_work_survive_beyond_the_first_page(serving):  # noqa: F811
    from ouroboros.owner_quiz import reconcile_terminal, record_asked, record_publication
    from supervisor.message_bus import log_chat

    root, task_id = serving.root, "old-task"
    project = registry.create_project(root, "earlier", name="Older Project")
    chat = project["chat_id"]
    write_task_result(root, task_id, "running", root_task_id=task_id, project_id=project["id"], chat_id=chat)
    block = record_asked(root, task_id, quiz_id="format", question="Which output format?",
                         options=["PDF", "HTML"], chat_id=chat)
    record_publication(root, task_id, "format", chat)
    log_chat("out", chat, 1, block["question"], task_id=task_id, record_type="quiz", quiz=block,
             drive_root=root, require_write=True)
    write_task_result(root, task_id, "completed", result="Ready")
    reconcile_terminal(root, task_id)
    for index in range(53):
        registry.create_project(serving.root, f"newer-{index:02}", origin="owner_ui")
    registry.update_project(serving.root, "newer-00", pinned=True)
    body, _ = _read(serving)
    assert len(body["projects"]) == 52 and body["project_listable_count"] == 54
    assert body["projects"][0]["id"] == "newer-00"
    assert body["projects"][-1]["id"] == project["id"]
    assert body["rooms"][str(project["chat_id"])]["amber"] is True
    assert [q["task_id"] for q in body["current_questions"]] == [task_id]
    legacy, _ = _read(serving, b"")
    assert legacy["projects"] == body["projects"] and legacy["current_questions"] == body["current_questions"]


@pytest.mark.parametrize("compact_first", [True, False])
def test_the_legacy_map_is_encoded_once_and_hashed_as_sent(serving, monkeypatch, compact_first):  # noqa: F811
    project = registry.create_project(serving.root, "atlas", name="Atlas")
    for tid in ("later", "earlier"):
        _move(serving.root, tid, project)
    expected = {tid: {"project_id": "atlas", "chat_id": project["chat_id"]} for tid in ("later", "earlier")}
    encoded, encode = [], publication.encode

    def counting(value):
        data = encode(value)
        if value == expected:
            encoded.append(data)
        return data

    monkeypatch.setattr(publication, "encode", counting)
    if compact_first:
        compact, generation = _read(serving)
        assert not encoded
    legacy, original = _read(serving, b"")
    if not compact_first:
        compact, generation = _read(serving)
    assert generation == original and set(legacy) == STATE_FIELDS
    assert legacy["projects"] == compact["projects"] and legacy["project_chat_ids"] == [project["chat_id"]]
    assert legacy["task_bindings"] == expected and legacy["task_bindings_unchanged"] is False
    wire = json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode()
    revision = hashlib.sha256(wire).hexdigest()[:16]
    assert legacy["task_bindings_revision"] == revision
    for since in (revision, revision.upper() + "extra", ""):
        again, same = _read(serving, f"bindings_since={since}".encode())
        assert same == original and again["task_bindings_unchanged"] is (since == revision)
        assert again["task_bindings"] == (None if since == revision else expected)
    _running(serving, "new-work")
    changed, newer = _read(serving, f"bindings_since={revision}".encode())
    assert newer > original and changed["task_bindings"] is None
    assert encoded == [wire]


def test_message_dates_moving_through_every_export_never_discard_or_reencode_addresses(serving, monkeypatch):
    from contextvars import Context

    from ouroboros import dialogue_store as ds, room_messages
    from ouroboros.project_pages import project_page

    root = serving.root
    project = registry.create_project(root, "atlas", origin="owner_ui")
    chat = project["chat_id"]
    _move(root, "stored", project)
    ds.ensure(root)
    room_messages.run(root, lambda: False)
    expected = {"stored": {"project_id": project["id"], "chat_id": chat}}
    encode, dates = publication.encode, room_messages.project_revision
    encoded, ticks = [], []

    def counted(value):
        if value == expected or value == [chat]:
            encoded.append(value)
        return encode(value)

    def moving(root, projects):
        token = dates(root, projects)
        ticks.append(token)
        # An independent writer commits after the legacy date read on every pass.
        Context().run(ds.append, root, "chat", {"chat_id": chat, "direction": "in", "text": "Later",
                                               "ts": f"2026-01-01T00:00:0{len(ticks)}Z"}, feed=True, emit_live=False)
        return token

    monkeypatch.setattr(publication, "encode", counted)
    revision = hashlib.sha256(encode(expected)).hexdigest()[:16]
    with monkeypatch.context() as racing:
        racing.setattr(room_messages, "project_revision", moving)
        for i, since in enumerate(("", revision, "other"), 1):
            before = project_page(root, mode="browse")
            compact, generation = _read(serving)
            assert compact["project_messages_revision"] == before["catalog_revision"]
            body, full = _read(serving, f"bindings_since={since}".encode())
            assert full == generation and body["projects"] == compact["projects"] == before["projects"]
            assert body["project_messages_revision"] is None and len(ticks) == i
            assert body["project_chat_ids"] == [chat] and body["project_listable_count"] == 1
            assert body["task_bindings_revision"] == revision
            assert body["task_bindings_unchanged"] is (since == revision)
            assert body["task_bindings"] == (None if since == revision else expected)
    settled, final = _read(serving, b"")
    assert settled["project_messages_revision"] == dates(root, [project]) and _read(serving, b"")[1] == final
    assert encoded.count(expected) == encoded.count([chat]) == 1


def test_quiet_activity_unknown_retries_on_the_same_stamp(serving, monkeypatch):
    registry.create_project(serving.root, "quiet", name="Quiet")
    with monkeypatch.context() as busy:
        busy.setattr(store_bindings, "display_activity", lambda root, ids: (frozenset(), False))
        gap, before = _read(serving)
        key = serving.app.state.state_publication.held.key
    assert gap["project_listable_count"] == 1 and "has_thread_activity" not in gap["projects"][0]
    fresh, after = _read(serving)
    assert after > before and serving.app.state.state_publication.held.key == key
    assert fresh["projects"][0]["has_thread_activity"] is False and _read(serving)[1] == after


@pytest.mark.parametrize("failure", ["bindings", "progress"])
def test_history_gap_reuses_only_after_activity_reads_succeed(serving, monkeypatch, failure):
    from ouroboros import dialogue_import, dialogue_store as ds, room_messages
    from tests._dialogue import seed

    root = serving.root
    chat = registry.create_project(root, "quiet")["chat_id"]
    segment = "progress_20260101T000000.jsonl"
    seed(root, archives={segment: ["{broken\n"]})
    ds.ensure(root)
    ds.mark_room_read(root, chat, 0)  # A room row that still needs a progress probe.
    _, pending = _read(serving)
    publisher = serving.app.state.state_publication
    old = publication._component(publisher.held.key, "dialogue")
    assert _read(serving)[1] == pending

    assert dialogue_import.import_segment(root, "progress", segment)["bad"] == 1
    with monkeypatch.context() as busy:
        if failure == "bindings":
            busy.setattr(store_bindings, "display_activity", lambda root, ids: (frozenset(), False))
        else:
            busy.setattr(room_messages, "project_activity", lambda *a, **kw: (set(), False))
        failed, before = _read(serving)
        key = publisher.held.key
    new = publication._component(key, "dialogue")
    assert before > pending and new.ends == old.ends and new.state != old.state
    fresh, after = _read(serving)
    assert after > before and publisher.held.key == key
    assert fresh["projects"] == failed["projects"] and "has_thread_activity" not in fresh["projects"][0]
    assert _read(serving, b"")[1] == _read(serving)[1] == after

    ds.append(root, "progress", {"chat_id": chat, "text": "Step"}, emit_live=False)
    active, latest = _read(serving)
    assert latest > after and active["projects"][0]["has_thread_activity"] is True


def test_partial_feed_reuses_the_read_but_retries_a_failed_page(serving, monkeypatch):
    registry.create_project(serving.root, "atlas", name="Atlas")
    path = registry._registry_path(serving.root)
    saved = path.read_bytes()
    rows = json.loads(saved)
    rows["projects"].append({"chat_id": 9100})
    path.write_text(json.dumps(rows), encoding="utf-8")

    with monkeypatch.context() as busy:
        def fail(*args, **kwargs):
            raise OSError("unavailable")

        busy.setattr(registry, "display_registry_snapshot", fail)
        failed, before = _read(serving)
    assert failed["projects"] == [] and failed["project_listable_count"] is None
    partial, after = _read(serving)
    assert after > before and [p["id"] for p in partial["projects"]] == ["atlas"]
    assert partial["project_listable_count"] is None
    assert _read(serving)[1] == after
    path.write_bytes(saved)
    whole, latest = _read(serving)
    assert latest > after and whole["project_listable_count"] == 1


def test_a_pending_first_import_cannot_confirm_a_previously_empty_map(serving):
    from ouroboros import store

    root = serving.root
    first, _ = _read(serving, b"")
    revision = first["task_bindings_revision"]
    assert revision and first["task_bindings"] == {} and not store.store_path(root).exists()
    legacy = store_bindings.legacy_path(root)
    legacy.write_text(json.dumps({"_schema_version": store_bindings.LEGACY_SCHEMA_VERSION, "bindings": {
        "stored": {"project_id": "atlas", "project_chat_id": 123}}}), encoding="utf-8")
    serving.queue.PENDING.append({"id": "stored", "chat_id": 1, "title": "Earlier work"})
    compact, _ = _read(serving)
    assert compact["placement_revision"] is None and not compact["active_chat_activities_complete"]
    assert not compact["works"][0]["convertible_to_project"]
    full, _ = _read(serving, f"bindings_since={revision}".encode())
    assert full["task_bindings"] == {} and full["task_bindings_revision"] == ""
    assert full["task_bindings_unchanged"] is False
    assert legacy.exists() and not store.store_path(root).exists()


def test_legacy_reservations_need_fresh_history_at_an_unchanged_first_use_stamp(serving, monkeypatch):
    from ouroboros import dialogue_store

    store_bindings.prepare(serving.root)
    monkeypatch.setattr(registry, "_reply_registry_identity", lambda root: "first-use")
    monkeypatch.setattr(registry, "registry_profile", lambda stamp: "profile", raising=False)
    monkeypatch.setattr(registry, "registry_reusable", lambda stamp: False, raising=False)
    first, before = _read(serving, b"")
    assert first["project_chat_ids"] == [] and first["task_bindings_revision"]
    dialogue_store.append(serving.root, "chat", {
        "type": "project_started", "chat_id": 1, "project_id": "rose",
        "role": "system", "direction": "out", "text": "Saved notice",
    })
    full, after = _read(serving, f"bindings_since={first['task_bindings_revision']}".encode())
    assert after > before and full["project_chat_ids"] is None and full["project_listable_count"] is None
    assert full["task_bindings_unchanged"] and full["task_bindings"] is None


def test_names_refresh_without_reencoding_the_map_and_a_profile_change_retires_it(serving, monkeypatch):
    from ouroboros.launch_roots import witness_path

    project = registry.create_project(serving.root, "atlas", name="Atlas")
    _running(serving, "work")
    _move(serving.root, "work", project)
    exports, read = [], state._task_bindings_safe

    def counted(*args, **kwargs):
        exports.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(state, "_task_bindings_safe", counted)
    original, before = _read(serving, b"")
    registry.update_project(serving.root, "atlas", name="New name")
    renamed, after = _read(serving, f"bindings_since={original['task_bindings_revision']}".encode())
    assert after > before and renamed["active_chat_activities"][0]["project_name"] == "New name"
    assert renamed["task_bindings_unchanged"] and exports == [1]
    witness_path(serving.root).write_text(json.dumps({"phase": "complete", "initialization_id": "fresh"}))
    again, latest = _read(serving, b"")
    assert latest > after and again["task_bindings"] == original["task_bindings"] and exports == [1, 1]


@pytest.mark.parametrize("advance", [False, True])
def test_a_slow_legacy_reader_does_not_block_compact_or_own_the_shared_export(serving, monkeypatch, advance):
    project = registry.create_project(serving.root, "atlas")
    _move(serving.root, "offscreen", project)
    started, release = threading.Event(), threading.Event()
    exports, read = [], state._task_bindings_safe

    def gated(*args, **kwargs):
        exports.append(1)
        started.set()
        assert release.wait(15)
        return read(*args, **kwargs)

    monkeypatch.setattr(state, "_task_bindings_safe", gated)

    async def scenario():
        def ask(query=b""):
            return asyncio.create_task(state.api_state(_request(serving.app, query)))

        first = ask()
        try:
            assert await asyncio.to_thread(started.wait, 10)
            older = [ask(), ask()]
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            compact = await asyncio.wait_for(ask(COMPACT), 10)
            assert _payload(compact)["view"] == "compact" and not any(t.done() for t in older)
            if advance:
                await asyncio.to_thread(_running, serving, "new-work")
                newer = await asyncio.wait_for(ask(COMPACT), 10)
                assert newer.headers[publication.GENERATION_HEADER] == "2" and not any(t.done() for t in older)
        finally:
            release.set()
        return compact, await asyncio.gather(*older)

    compact, older = asyncio.run(scenario())
    assert {r.headers[publication.GENERATION_HEADER] for r in [compact, *older]} == {"1"}
    assert all(set(_payload(r)["task_bindings"]) == {"offscreen"} for r in older)
    if advance:
        body, latest = _read(serving, b"")
        assert latest == 2 and body["works"][0]["work_id"] == "new-work"
        assert set(body["task_bindings"]) == {"offscreen"}
    assert exports == [1] and serving.app.state.state_publication.productions == (2 if advance else 1)


def test_two_readers_after_a_queue_change_share_a_fresh_census(serving, monkeypatch):
    from supervisor.queue_publication import mark_dirty_locked

    _running(serving, "working")
    captured, release = threading.Event(), threading.Event()
    snapshot = state._state_snapshot

    def gated(request, **observed):
        result = snapshot(request, **observed)
        captured.set()
        assert release.wait(15)
        return result

    monkeypatch.setattr(state, "_state_snapshot", gated)

    async def scenario():
        first = asyncio.create_task(state.api_state(_request(serving.app, COMPACT)))
        try:
            assert await asyncio.to_thread(captured.wait, 10)
            with serving.queue._queue_lock:
                del serving.queue.RUNNING["working"]
                mark_dirty_locked("work ended")
            later = [asyncio.create_task(state.api_state(_request(serving.app, query))) for query in (b"", COMPACT)]
            await asyncio.sleep(0)
        finally:
            release.set()
        return await first, await asyncio.gather(*later)

    before, after = asyncio.run(scenario())
    assert [row["work_id"] for row in _payload(before)["works"]] == ["working"]
    assert all(_payload(response)["works"] == [] for response in after)
    assert {response.headers[publication.GENERATION_HEADER] for response in after} == {"2"}
    assert serving.app.state.state_publication.productions == 2


def test_a_move_during_legacy_export_cannot_be_spliced_into_the_old_census(serving, monkeypatch):  # noqa: F811
    project = registry.create_project(serving.root, "atlas")
    _running(serving, "turn")
    compact, original = _read(serving)
    assert compact["works"][0]["room"] == 1
    started, release = threading.Event(), threading.Event()
    read = state._task_bindings_safe

    def after_census(*args, **kwargs):
        started.set()
        assert release.wait(15)
        return read(*args, **kwargs)

    monkeypatch.setattr(state, "_task_bindings_safe", after_census)

    async def scenario():
        response = asyncio.create_task(state.api_state(_request(serving.app)))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            _move(serving.root, "turn", project)
        finally:
            release.set()
        return await response

    response = asyncio.run(scenario())
    body = _payload(response)
    assert int(response.headers[publication.GENERATION_HEADER]) > original
    assert body["task_bindings"]["turn"]["chat_id"] == body["works"][0]["room"] == project["chat_id"]
    fresh, _ = _read(serving)
    assert fresh["works"] == body["works"] and fresh["placement_revision"] != compact["placement_revision"]


def test_an_unread_placement_stamp_retries_without_a_source_change(serving, monkeypatch):  # noqa: F811
    from ouroboros.gateway import state_addresses

    _move(serving.root, "stored", registry.create_project(serving.root, "survey", origin="owner_ui"))
    with monkeypatch.context() as failed:
        failed.setattr(state_addresses, "placement_revision", lambda root: None)
        gap, before = _read(serving)
    assert gap["placement_revision"] is None
    fresh, after = _read(serving)
    assert after > before and fresh["placement_revision"]
    assert _read(serving)[1] == after


def test_a_failed_actor_selection_withholds_unproved_actions_and_retries(serving, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    outer, nearer = _nested(SimpleNamespace(root=serving.root, pending=serving.queue.PENDING,
                                           running=serving.queue.RUNNING))
    with monkeypatch.context() as busy:
        fail_actor_selection(busy, "atlas-helper")
        gap, before = _read(serving)
    assert gap["active_chat_activities_complete"] is False and gap["main_attention"] == []
    assert gap["main_attention_gaps"] == [{"reason": "task_bindings_unavailable"}]
    assert gap["works"][0]["room"] == outer["chat_id"]
    assert gap["works_gaps"] == [{"reason": "owner_action_unconfirmed", "task_id": "atlas-helper"}]
    fresh, after = _read(serving)
    assert after > before and fresh["active_chat_activities_complete"] and fresh["works_complete"]
    [action] = fresh["main_attention"]
    assert (action["task_id"], action["chat_id"]) == ("atlas-helper", nearer["chat_id"])


def test_a_failed_legacy_read_never_confirms_a_clients_revision(serving, monkeypatch):  # noqa: F811
    project = registry.create_project(serving.root, "atlas")
    _move(serving.root, "moved", project)
    expected = {"moved": {"project_id": "atlas", "chat_id": project["chat_id"]}}
    revision = hashlib.sha256(publication.encode(expected)).hexdigest()[:16]

    def unreadable(*args, **kwargs):
        raise OSError("legacy export unavailable")

    with monkeypatch.context() as busy:
        busy.setattr(registry, "all_task_project_bindings", unreadable)
        compact, first = _read(serving)
        failed, same = _read(serving, f"bindings_since={revision}".encode())
    assert first == same and not (LEGACY & compact.keys())
    assert failed["task_bindings"] == {} and failed["task_bindings_revision"] == ""
    assert failed["task_bindings_unchanged"] is False
    fresh, after = _read(serving, b"")
    assert after > first and fresh["task_bindings"] == expected and fresh["task_bindings_revision"] == revision


def test_upkeep_is_addressed_even_without_a_queue_owner(serving, monkeypatch):  # noqa: F811
    from ouroboros import post_task_checkpoint

    write_task_result(serving.root, "upkeep", "completed", chat_id=1, _is_direct_chat=True)
    project = registry.create_project(serving.root, "notes")
    _move(serving.root, "upkeep", project)
    monkeypatch.setattr(post_task_checkpoint, "POST_TASK_SYNTHESIS_INFLIGHT",
                        {(str(serving.root.resolve()), "upkeep"): None})
    body, _ = _read(serving)
    assert body["active_chat_activities"] == []
    [work] = body["works"]
    assert (work["room"], work["project_id"]) == (project["chat_id"], "notes")


def test_a_run_left_by_an_earlier_episode_uses_the_proven_successors_room(serving):  # noqa: F811
    from ouroboros import delegate_custody

    root = serving.root
    for record in _episodes("original", "later").values():
        write_task_result(root, **record)
    assert delegate_custody.emit(root, delegate_custody.STARTED,
                                 {"run_id": "left", "task_id": "original", "root_task_id": "original"})
    project = registry.create_project(root, "notes")
    _move(root, "later", project)
    body, _ = _read(serving)
    assert body["active_chat_activities"] == []
    [work] = body["works"]
    assert work["episode"] == {"task_id": "later", "live": False}
    assert work["room"] == project["chat_id"] and work["project_id"] == "notes"
    assert {control["target"] for control in work["controls"] if control["action"] == "stop"} == {"original"}


def test_a_middle_episode_move_matters_beside_an_unrelated_live_binding(serving, monkeypatch):  # noqa: F811
    root = serving.root
    other = registry.create_project(root, "stranger")
    _running(serving, "other-root")
    _move(root, "other-root", other)
    records = _episodes("origin", "middle", "latest", last_status="scheduled")
    records["origin"]["title"] = "Compare the versions"
    records["latest"]["metadata"]["continuation"]["work_id"] = "origin"
    _parked(root, monkeypatch, task_id="latest", extra={"chat_id": 1, "metadata": records["latest"]["metadata"]})
    for record in records.values():
        write_task_result(root, **record)
    serving.queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps({"pending": [], "running": []}), encoding="utf-8")

    def read():
        body, generation = _read(serving)
        works = {work["work_id"]: work for work in body["works"]}
        assert works["other-root"]["room"] == other["chat_id"]
        work = works["origin"]
        assert work["episode"]["task_id"] == "latest"
        assert {c["action"] for c in work["controls"]} >= {"resume", "stop"}
        return generation, work["convertible_to_project"], body["works_gaps"]

    assert read()[1:] == (True, [])
    _move(root, "middle", registry.create_project(root, "earlier"))
    with monkeypatch.context() as failing:
        fail_actor_selection(failing, "middle")
        before, offer, gaps = read()
    assert not offer and {"reason": "conversion_rooms_unavailable", "task_id": "latest"} in gaps
    after, offer, gaps = read()
    assert after > before and not offer and gaps == []


def _addresses(serving, status=200, **body):
    from ouroboros.gateway.state_addresses import _response

    request = _request(serving.app)
    request.scope.update(method="POST", path="/api/state/resolve")
    response = _response(request, json.dumps(body).encode())
    assert response.status_code == status, response.body
    return json.loads(response.body)


def _unknown_placement(serving, chat, revision):
    from ouroboros.gateway.state_addresses import placement_revision

    assert placement_revision(serving.root) is None
    _addresses(serving, 503)
    _addresses(serving, 503, chat_ids=[chat])
    _addresses(serving, 503, task_ids=["stored"])
    compact, _ = _read(serving)
    assert compact["placement_revision"] is None
    assert "has_thread_activity" not in compact["projects"][0]
    full, _ = _read(serving, f"bindings_since={revision}".encode())
    assert full["task_bindings_revision"] == "" and full["task_bindings"] == {}
    assert full["task_bindings_unchanged"] is False and full["project_chat_ids"] == [chat]
    return compact


@pytest.mark.parametrize("handoff", ["nothing_to_export", "legacy_file_kept", "completed"])
@pytest.mark.parametrize("importing", [False, True])
def test_a_returning_question_waits_for_the_old_writers_move(gateway, handoff, importing, monkeypatch):  # noqa: F811
    from contextlib import nullcontext
    from ouroboros import store, utils
    from ouroboros.owner_quiz import reconcile_terminal, record_asked, record_publication
    from supervisor.message_bus import log_chat

    root, client = gateway.root, gateway.client
    room = registry.create_project(root, "quiet", origin="reconcile")
    write_task_result(root, "moved", "completed", chat_id=1)
    block = record_asked(root, "moved", quiz_id="q", question="Where?", options=["Here"], chat_id=1)
    record_publication(root, "moved", "q", 1)
    log_chat("out", 1, 1, block["question"], task_id="moved", record_type="quiz", quiz=block,
             client_message_id="quiz_publication:moved:q", drive_root=root, require_write=True)
    reconcile_terminal(root, "moved")
    store_bindings.prepare(root)
    legacy = store_bindings.legacy_path(root)
    path = "/api/tasks/moved?quiz_id=q"
    views = ("/api/state", "/api/state?view=compact")

    def interrupted(*args):
        raise OSError("archive unavailable")

    empty = {"_schema_version": 1, "bindings": {}}
    if handoff == "legacy_file_kept":
        legacy.write_text(json.dumps(empty), encoding="utf-8")
        monkeypatch.setattr(store_bindings, "_archive", interrupted)
        assert store_bindings.import_legacy(root)["move_pending"]
        # The import committed. Warm the shared publication before the old writer
        # changes only the file, without a binding revision or export fence.
        monkeypatch.setattr(utils, "_RACY_NS", 0)
        generations = set()
        for view in (*views, views[0]):
            response = client.get(view)
            generations.add(response.headers[publication.GENERATION_HEADER])
            body = response.json()
            [question] = body["current_questions"]
            assert body["current_questions_complete"] and question["native"]
            assert (question["task_id"], question["quiz_id"], question["chat_id"]) == ("moved", "q", 1)
            address = client.get(path).json()["question_rooms"]["q"]
            assert (address["state"], address["chat_id"], address["project_id"]) == ("known", 1, "")
            assert address["row_address"].startswith("row:1@")
        assert len(generations) == 1
    elif handoff == "completed":
        _move(root, "unrelated", registry.create_project(root, "other"))
    assert store_bindings.export_for_older_body(root)["status"] == handoff
    older = json.loads(legacy.read_text(encoding="utf-8")) if legacy.exists() else empty
    older["bindings"]["moved"] = {"project_id": room["id"], "project_chat_id": room["chat_id"]}
    legacy.write_text(json.dumps(older), encoding="utf-8")
    with store.importing(root) if importing else nullcontext():
        for view in views:
            body = client.get(view).json()
            assert not body["current_questions_complete"] and body["current_questions"] == []
            assert {"reason": "question_source_unavailable", "task_id": "moved"} in body["current_questions_gaps"]
        assert client.get(path).json()["question_rooms"]["q"] == {"state": "unknown"}
    assert store_bindings.import_legacy(root)["inserted"] == 1
    address = client.get(path).json()["question_rooms"]["q"]
    assert address["project_id"] == room["id"] and address["row_address"].startswith("row:1@")
    for view in views:
        body = client.get(view).json()
        [question] = body["current_questions"]
        assert body["current_questions_complete"] and question["project_id"] == room["id"]
        assert question["row_address"] == address["row_address"]


@pytest.mark.parametrize("store_state", ["absent", "no_receipt", "none", "done_without_file"])
def test_a_legacy_file_needs_a_committed_import_even_for_a_quiet_project(serving, store_state, monkeypatch):
    from ouroboros import store

    root = serving.root
    chat = registry.create_project(root, "quiet", origin="reconcile")["chat_id"]
    if store_state == "no_receipt":
        with store.open_store(root, write=True) as txn:
            txn.set_meta("probe", 1)
    elif store_state != "absent":
        store_bindings.prepare(root)
        if store_state == "done_without_file":
            with store.open_store(root, write=True) as txn:
                txn.set_meta(store_bindings.IMPORT, {"state": "done", "legacy": True})
    first, _ = _read(serving, b"")
    assert first["projects"][0]["has_thread_activity"] is False
    legacy = store_bindings.legacy_path(root)
    row = {"project_id": "quiet", "project_chat_id": chat}
    raw = json.dumps({"bindings": {"stored": row}, "_schema_version": 1}).encode()
    legacy.write_bytes(raw)
    serving.queue.PENDING.append({"id": "stored", "chat_id": 1, "title": "Earlier work"})
    compact = _unknown_placement(serving, chat, first["task_bindings_revision"])
    assert not compact["active_chat_activities_complete"] and not compact["works"][0]["convertible_to_project"]
    assert legacy.read_bytes() == raw and store.store_path(root).exists() == (store_state != "absent")
    if store_state == "none":
        # The import commits first. A failed archive leaves the file and a readable move.
        def interrupted(*args):
            raise OSError("archive unavailable")

        monkeypatch.setattr(store_bindings, "_archive", interrupted)
        assert store_bindings.import_legacy(root)["move_pending"] and legacy.exists()
        address = {"project_id": "quiet", "chat_id": chat}
        assert _addresses(serving, task_ids=["stored"])["tasks"]["stored"]["binding"] == address
        compact, _ = _read(serving)
        assert compact["placement_revision"] and compact["projects"][0]["has_thread_activity"] is True
        assert _read(serving, b"")[0]["task_bindings"] == {"stored": address}


@pytest.mark.parametrize("damage", ["failed", "owed", "malformed", "null", "broken_json", "table", "epoch", "sequence"])
def test_a_warm_placement_needs_the_same_proof_with_or_without_task_ids(serving, damage):
    from ouroboros import store

    root = serving.root
    chat = registry.create_project(root, "quiet", origin="reconcile")["chat_id"]
    store_bindings.prepare(root)
    assert _addresses(serving)["placement_revision"]
    assert _addresses(serving, chat_ids=[chat])["chats"] == {str(chat): True}
    first, _ = _read(serving, b"")
    assert first["task_bindings_revision"]
    with store.open_store(root, write=True) as txn:
        if damage == "table":
            txn.conn.execute("DROP TABLE task_bindings")  # DDL alone need not advance commit_seq
        elif damage == "epoch":
            txn.conn.execute("DELETE FROM meta WHERE key=?", (store_bindings.EPOCH,))
        elif damage == "sequence":
            txn.set_meta(store_bindings.SEQ, True)
        elif damage == "broken_json":
            txn.conn.execute("UPDATE meta SET value='{' WHERE key=?", (store_bindings.IMPORT,))
        else:
            txn.set_meta(store_bindings.IMPORT, None if damage == "null" else {"state": damage})
    _unknown_placement(serving, chat, first["task_bindings_revision"])


@pytest.mark.parametrize("version", [None, 14])
def test_first_use_and_pre_binding_stores_read_empty_without_an_upgrade(serving, version):
    from ouroboros import store
    from ouroboros.gateway.state_addresses import placement_revision

    root = serving.root
    chat = registry.create_project(root, "quiet", origin="reconcile")["chat_id"]
    if version is not None:
        with store.open_store(root, write=True) as txn:
            txn.conn.execute("DROP TABLE task_bindings")
            txn.conn.execute("DROP TABLE binding_texts")
            txn.conn.execute("DELETE FROM meta WHERE key=?", (store_bindings.EPOCH,))
            txn.set_meta("schema_version", version)
    stamp = placement_revision(root)
    assert stamp and _addresses(serving)["placement_revision"] == stamp
    assert _addresses(serving, chat_ids=[chat])["chats"] == {str(chat): True}
    assert _addresses(serving, task_ids=["stored"])["tasks"]["stored"]["binding"] is None
    assert store_bindings.display_activity(root, {"quiet"}) == (frozenset(), True)
    if version is None:
        assert not store.store_path(root).exists()
    else:
        with store.open_store(root, write=False) as txn:
            assert txn.meta("schema_version") == version and not store_bindings._present(txn)
