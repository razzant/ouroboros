"""The automatic start's two-pass capture must agree with the pinned full reader."""

from collections import OrderedDict
from contextlib import closing, contextmanager, nullcontext
from contextvars import Context
import json
import sqlite3

import pytest

from ouroboros import chat_chain as cc, chronicle_heads as heads, chronicle_store as cs
from ouroboros import context, dialogue_store as ds, memory_inventory as mi, memory_sealing
from ouroboros import memory_reading as reading, memory_view as mv, memory_view_job, projects_registry, room_membership
from ouroboros.chat_references import reference_from_row
from ouroboros.platform_layer import kernel_file_locks_enforced
from ouroboros.presence_bindings import conversation_key
from ouroboros.presence_runner import presence_chat_id
from ouroboros.tools.chronicle import _memory_mark
from ouroboros.tools.tool_context import ToolContext
from tests import _memory_inventory_shared as shared
from tests._dialogue import confirm_first_use, import_all, resume_chat_import
from tests._memory_view_synthetic import held_plan


TASK = {"id": "read-view", "chat_id": 1, "_is_direct_chat": True, "memory_view": {"owner_words": True},
        "metadata": {"governing_owner_words": [{"source": "initial_user", "text": "Check the fixtures."}]}}
ROUTE = {"provider": "github", "account_id": "fixture", "conversation_id": "repo.1", "thread_id": "issue.1"}
PLACE = presence_chat_id(conversation_key(*ROUTE.values()))
TRANSPORT = {**ROUTE, "actor": {"platform_actor_id": "visitor", "display_name": "Fixture Visitor", "is_bot": False}}


def _word(minute, text, **fields):
    return shared.msg(f"2026-01-02T00:{minute:02d}:00+00:00", text, **fields)


def _address(row):
    return cc.format_address(cc.row_address(row))


def _position(root, row):
    pos = cc.stream_position_of(root, _address(row))
    assert pos is not None
    return pos


def _seal(root, row, text, *, metadata=None):
    pos = _position(root, row)
    result = cs.ChronicleStore(root).publish_page(room_id=str(row["chat_id"]), text=text, author=shared.MIND,
                                                 covers={"rows": [cc.source_row_id(row)], "stream_span": [pos, pos]},
                                                 metadata=metadata)
    assert result.ok, result


def _mark(root, row, text):
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="mark-fixture", current_chat_id=1)
    result = json.loads(_memory_mark(ctx, address=_address(row), text=text, scope="global"))
    assert result["ok"], result


def _fill(root):
    result = mi.fill_tail(root, lambda: False)
    assert result["state"] == "done", result


@pytest.fixture
def root(tmp_path):
    confirm_first_use(tmp_path)
    import_all(tmp_path)
    store = cs.ChronicleStore(tmp_path)
    assert store.ensure_activated()["kind"] == "activation"
    if not kernel_file_locks_enforced(store.lock_path):
        pytest.skip("fixture filesystem has name-only locks; the automatic two-pass reader requires kernel locks")
    return tmp_path


@pytest.fixture
def scene(root):
    older = _word(0, "The first open Main message.", source="web", client_message_id="old")
    marked = _word(1, "Keep the blue cabinet.", source="web", client_message_id="marked")
    other = {"chat_id": PLACE, "source": "presence:github", "transport": TRANSPORT}
    closed = _word(2, "This arrival was retold.", **other)
    reply = _word(3, "I replied to the first arrival.", chat_id=PLACE, direction="out", type="presence_delivery",
                  task_id="place-reply", source="presence:github", transport={**ROUTE, "delivery": {"state": "delivered"}})
    opened = _word(4, "This arrival is still open.", **other)
    for row in (older, marked, closed, reply, opened):
        ds.append(root, "chat", row)
    _seal(root, closed, "The first Place arrival stands here.")
    _mark(root, marked, "The cabinet rule.")
    _fill(root)
    return older, marked, opened


def _view(root, monkeypatch, *, full=False, task=TASK, budget=None):
    """The context's real start consumer (or its budget consumer), cold for each arm."""
    with monkeypatch.context() as cold:
        cold.setattr(memory_view_job, "JOBS_SINCE", None)  # keep the real inline consumer under the observation hooks
        cold.setattr(projects_registry, "_TASK_LINEAGE", {})
        cold.setattr(projects_registry, "_ROOM_ANSWERS", {})
        cold.setattr(room_membership, "_SAVED_TARGETS", {})
        cold.setattr(mv, "_STORIES", OrderedDict())
        rendered = []
        with cs.capture(root) if full else nullcontext():
            _, view = context._capture_memory_view(task, root, None, rendered=rendered, budget_capture=budget)
    assert view.active and view.store_status.get("tail_facts") != "filling", view.store_status
    return view, rendered


def _same(got, expected):
    view, owner_rows = got
    full, full_owner_rows = expected
    assert view.chronicle_sequence == full.chronicle_sequence
    assert mv.snapshot_json(view) == mv.snapshot_json(full)
    assert mv.render_room(view) == mv.render_room(full)
    assert mv.render_story(view) == mv.render_story(full)
    assert owner_rows == full_owner_rows
    if view.room:
        assert reading.whole_positions(view.room, {}) == reading.whole_positions(full.room, {})


def _credited(root, view):
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id=TASK["id"], current_chat_id=1)
    ctx.context_fit_plan = held_plan(view, mv.FULL_VIEW, sequence=view.chronicle_sequence)
    reading.note_view(ctx, messages=[{"role": "system", "content": mv.render_room(view)}])
    return {pos for first, last in reading.record_of(ctx)["rooms"]["1"]["spans"] for pos in range(first, last + 1)}


@contextmanager
def _capture_reads(root, monkeypatch, *, before_whole=lambda _count: None):
    """Observe the real HeadPage scan and second-pass connections, and bound chronicle publications to test writers."""
    snapshots, scanned, opened = [], [], []
    read, facts = cs._read_snapshot, heads.HeadPage.facts
    current, publishing = cs.ChronicleStore._current, cs.ChronicleStore._publishing
    writer_active = False

    def snapshot(store, *args, **kwargs):
        assert store.data_root == root
        result = read(store, *args, **kwargs)
        snapshots.append(result)
        return result

    def scan(page):
        scanned.append(page)
        return facts(page)

    def connect(store, *args, **kwargs):
        nonlocal writer_active
        whole = kwargs.get("any_offset", False)
        if whole:
            assert kwargs.get("probe_lock") is False and not writer_active
            writer_active = True
            try:
                # An independent publisher must not read under our pinned capture.
                Context().run(before_whole, len(opened) + 1)
            finally:
                writer_active = False
        conn = current(store, *args, **kwargs)
        if whole:
            assert conn is not None
            opened.append(conn)
        return conn

    def publish(store, *args, **kwargs):
        assert writer_active, "the fully indexed view entered the chronicle publication path"
        return publishing(store, *args, **kwargs)

    with monkeypatch.context() as watch:
        watch.setattr(cs, "_read_snapshot", snapshot)
        watch.setattr(heads.HeadPage, "facts", scan)
        watch.setattr(cs.ChronicleStore, "_current", connect)
        watch.setattr(cs.ChronicleStore, "_publishing", publish)
        yield snapshots, scanned, opened
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
    assert cs.ChronicleStore(root)._pinned() is None


def test_the_automatic_start_uses_heads_and_the_passive_meter_keeps_its_original_scope(root, scene, monkeypatch):
    older, marked, opened = scene
    full = _view(root, monkeypatch, full=True)
    with _capture_reads(root, monkeypatch) as (snapshots, heads_read, whole_reads):
        actual = _view(root, monkeypatch)
    assert len(snapshots) == 1 and heads_read and len(whole_reads) == 2
    _same(actual, full)
    view, rendered = actual
    assert view.owner_words.count(marked["text"]) == 1 and view.owner_words.count("Check the fixtures.") == 1
    assert any(row.get("row_sha256") == cc.source_row_id(marked) and row.get("carrier") == "marked"
               for row in view.owner_words_sources["rows"])
    assert sum(row["text"] == marked["text"] for row in rendered) == 1
    assert _position(root, older) in _credited(root, view) == _credited(root, full[0])
    assert all(text in mv.render_room(view) for text in ("The cabinet rule.", "Fixture Visitor", opened["text"]))

    # Without other conversations an ordinary start does not enter the two-pass reader either.
    local = {**TASK, "memory_view": {**TASK["memory_view"], "other_conversations": False}}
    full_local = _view(root, monkeypatch, full=True, task=local)
    tail = cs.ChronicleStore(root).tail_state()
    with _capture_reads(root, monkeypatch) as (snapshots, heads_read, whole_reads):
        _same(_view(root, monkeypatch, task=local), full_local)
        budget = {}
        passive, emitted = _view(root, monkeypatch, budget=budget)
    assert len(snapshots) == 2 and not heads_read and not whole_reads
    assert passive is budget["memory_view"] and passive.room is None and not passive.conversations and not emitted
    assert passive.marks == view.marks and cs.ChronicleStore(root).tail_state() == tail
    # Report the name-only tier to the capability gate, independent of the host's temporary filesystem.
    with monkeypatch.context() as locks:
        locks.setattr(heads, "kernel_file_locks_enforced", lambda *_args, **_kw: False)
        with _capture_reads(root, monkeypatch) as (snapshots, heads_read, whole_reads):
            _same(_view(root, monkeypatch), full)
    assert len(snapshots) == 1 and not heads_read and not whole_reads


def test_an_extension_and_new_seal_between_passes_belong_to_the_next_start(root, scene, monkeypatch):
    older, _, _ = scene
    full_before = _view(root, monkeypatch, full=True)
    store = cs.ChronicleStore(root)
    upper_before = store.tail_state()["upper"]
    later = _word(5, "This arrived during capture.", client_message_id="during")

    def publish_after_heads(count):
        if count != 1:
            return
        ds.append(root, "chat", later)
        mi.rows_after_frontier(root)  # the ordinary writer-eligible reader must really extend the stored prefix
        assert store.tail_state()["upper"] > upper_before
        _seal(root, older, "This page belongs to the next start.")

    with _capture_reads(root, monkeypatch, before_whole=publish_after_heads) as (snapshots, heads_read, whole_reads):
        during = _view(root, monkeypatch)
    assert len(snapshots) == 1 and heads_read and len(whole_reads) == 2
    _same(during, full_before)
    following = _view(root, monkeypatch)
    _same(following, _view(root, monkeypatch, full=True))
    next_view, _ = following
    assert next_view.chronicle_sequence > during[0].chronicle_sequence
    assert later["text"] in mv.render_room(next_view)
    assert "This page belongs to the next start." in mv.render_story(next_view)
    assert _position(root, older) not in reading.whole_positions(next_view.room, {})


def test_a_changed_proof_on_the_second_fetch_discards_the_entire_capture(root, scene, monkeypatch):
    older, marked, _ = scene
    older_pos = _position(root, older)
    before, _ = _view(root, monkeypatch, full=True)
    assert older_pos in reading.whole_positions(before.room, {})
    correction = _word(5, "Keep the green cabinet instead.", source="web", client_message_id="corrected")
    owner_renders, render = [], mv._owner_words_block

    def render_once(*args, **kwargs):
        result = render(*args, **kwargs)
        owner_renders.append(result)
        return result

    def replace_after_open_rows(count):
        if count != 2:
            return
        seq = next(address["hint"]["seq"] for address, row, _pos in cc.iter_rows(root) if row["text"] == marked["text"])
        ds.revise_text(root, "chat", seq, "This text now has a different source identity.")
        ds.append(root, "chat", correction)
        _fill(root)  # invalidates the source of the already captured heads, even for the second (sealed-row) fetch
        _seal(root, older, "Only the later capture holds this page.")
        _mark(root, correction, "The corrected cabinet rule.")

    with monkeypatch.context() as one_render:
        one_render.setattr(mv, "_owner_words_block", render_once)
        with (shared.capture_attempts(monkeypatch) as (attempts, unproven),
              _capture_reads(root, monkeypatch, before_whole=replace_after_open_rows) as reads):
            retried = _view(root, monkeypatch)
    snapshots, heads_read, whole_reads = reads
    assert attempts == [True, False] and unproven == ["heads_unproven"]
    assert len(snapshots) == 2 and snapshots[0].memo is not snapshots[1].memo and heads_read and len(whole_reads) == 2
    assert snapshots[1].tail_pages and all(not isinstance(page, heads.HeadPage) for page in snapshots[1].tail_pages)
    assert len(owner_renders) == 1 and owner_renders[0] == retried[0].owner_words
    _same(retried, _view(root, monkeypatch, full=True))
    view, _ = retried
    assert view.chronicle_sequence > before.chronicle_sequence
    assert "The corrected cabinet rule." in mv.render_room(view)
    assert correction["text"] in view.owner_words
    assert all(row.get("row_sha256") != cc.source_row_id(marked) for row in view.owner_words_sources["rows"])
    credited = _credited(root, view)
    assert older_pos not in credited and _position(root, correction) in credited


def test_a_proof_miss_on_the_second_of_two_page_facts_retries_once_with_the_full_reader(root, monkeypatch):
    rows = [_word(minute, text, source="web", client_message_id=f"pair-{minute}")
            for minute, text in enumerate(("The first of two open messages.", "The second of two open messages."))]
    for row in rows:
        ds.append(root, "chat", row)
    _fill(root)
    expected = _view(root, monkeypatch, full=True)
    positions, other = [_position(root, row) for row in rows], "0" * 64
    with closing(sqlite3.connect(cs.ChronicleStore(root).index_path)) as db, db:
        stored = {pos: (seq, sha, frame) for pos, seq, sha, frame in db.execute(
            "SELECT pos, t.seq, t.row_sha256, h.head FROM tail_rows AS t JOIN tail_heads AS h USING (pos)")}
        assert sorted(stored) == positions
        identities = {pos: stored[pos][:2] for pos in positions}
        seq, sha, frame = stored[positions[1]]
        prefix = f"[{positions[1]},{seq},\x1f"
        assert frame.startswith(f"{prefix}{sha}\x1f")  # a typed frame repeats the identity it is joined with
        # The second head names another row beside the columns that still join it: only the second pass can tell.
        db.execute("UPDATE tail_heads SET head=? WHERE pos=?", (prefix + other + frame[len(prefix) + len(sha):],
                                                                positions[1]))
    hydrated, read_whole = [], memory_sealing.read_whole

    def observe(store, source, wanted):
        hydrated.append(dict(wanted))
        return read_whole(store, source, wanted)

    monkeypatch.setattr(memory_sealing, "read_whole", observe)
    with (shared.capture_attempts(monkeypatch) as (attempts, unproven),
          _capture_reads(root, monkeypatch) as (snapshots, scanned, opened)):
        retried = _view(root, monkeypatch)
    assert attempts == [True, False] and unproven == ["heads_unproven"]  # exactly one retry, with the full reader
    assert len(scanned) == 1 and [fact[0] for fact in scanned[0].facts()] == positions  # one page of the two facts
    assert hydrated == [{positions[0]: identities[positions[0]], positions[1]: (seq, other)}]
    assert list(hydrated[0]) == positions and len(opened) == 1  # the first fact proves, the second does not
    assert len(snapshots) == 2 and snapshots[0].memo is not snapshots[1].memo
    assert snapshots[1].tail_pages and all(not isinstance(page, heads.HeadPage) for page in snapshots[1].tail_pages)
    _same(retried, expected)


def test_a_failed_widening_preserves_the_current_place_name_and_audience(root, monkeypatch):
    from ouroboros import places

    places.connect_place(root, connector="slack-bridge", provider="slack", account_id="T1", label="Slack")
    route = {"provider": "slack", "account_id": "T1", "conversation_id": "C7", "thread_id": "1.5"}
    room = presence_chat_id(conversation_key(*route.values()))
    channel = {"name": "old-channel", "channel_type": "channel", "is_private": False}
    older = _word(0, "Older open message.", chat_id=room, source="presence:slack",
                  transport={**route, "conversation": channel})
    newer = _word(1, "Newer sealed message.", chat_id=room, source="presence:slack",
                  transport={**route, "conversation": {**channel, "name": "new-channel", "is_private": True}})
    receipt = ds.append(root, "chat", older)
    ds.append(root, "chat", newer)
    # The story uses the label saved with the page: it does not resolve the current room.
    _seal(root, newer, "One sealed arrival.", metadata={"room_label": "Recorded label at sealing"})
    _fill(root)
    task = {**TASK, "chat_id": room, "_presence_turn": True, "_is_direct_chat": False}

    def replace_prefix(count):
        if count == 2:  # after fetching open rows, before proving the selected sealed rows
            ds.revise_text(root, "chat", receipt.seq, "Edited older open message.")
            _fill(root)

    with (shared.capture_attempts(monkeypatch) as (attempts, unproven),
          _capture_reads(root, monkeypatch, before_whole=replace_prefix) as (snapshots, head_reads, whole_reads)):
        retried = _view(root, monkeypatch, task=task)
    assert attempts == [True, False] and unproven == ["heads_unproven"]
    assert len(snapshots) == 2 and head_reads and len(whole_reads) == 2
    assert snapshots[1].tail_pages and all(not isinstance(page, heads.HeadPage) for page in snapshots[1].tail_pages)
    full = _view(root, monkeypatch, task=task, full=True)
    assert full[0].spec.role == "presence" and full[0].spec.room_id == str(room)
    heading = f"## This room (Slack · new-channel · private channel · thread 1.5 [chat_id={room}])"
    assert heading in mv.render_room(full[0])
    rendered = mv.render_room(retried[0])
    assert heading in rendered
    assert "Edited older open message." in rendered and newer["text"] not in rendered
    _same(retried, full)


@pytest.mark.parametrize("retry", [False, True], ids=["grouped", "late-miss"])
def test_cold_story_keeps_its_final_link_across_head_capture(root, scene, monkeypatch, retry):
    older, marked, _ = scene
    writer, parent = "missing-page-writer", "moved-parent"
    project = projects_registry.create_project(root, "later-room")
    anchor = _word(5, "The words this page covers.")
    final = _word(6, "The page writer's final reply.", direction="out", task_id=writer,
                  terminal_origin="model_final")
    summary = _word(7, "Done", direction="system", type="task_summary", status="completed", task_id=writer,
                    parent_task_id=parent, root_task_id=parent)
    ds.append(root, "chat", anchor)
    pos = _position(root, anchor)
    page = cs.ChronicleStore(root).publish_page(
        room_id="1", text="An acting Main page.", covers={"rows": [cc.source_row_id(anchor)], "stream_span": [pos, pos]},
        author={"kind": "mind", "task_id": writer, "focus": {"role": "root", "task_id": writer}})
    assert page.ok, page
    for row in (final, summary):
        ds.append(root, "chat", row)
    projects_registry.bind_task_to_project(root, parent, project["id"], origin={"absent": "mid_task_no_origin"})
    _fill(root)

    def links(view):
        return next(entry["terminal_links"] for entry in view.story if entry["id"] == page.record["id"])

    expected = _view(root, monkeypatch, full=True)
    [expected_link] = links(expected[0])
    assert _address(final) in expected_link and _address(summary) not in expected_link
    observed = []

    def before_whole(count):
        # Another reader cannot see either tentative answer while the proof is incomplete.
        observed.append((count, projects_registry.RoomResolver(root)(writer), bool(mv._STORIES)))
        if retry and count == 2:
            raise heads.HeadsUnproven("synthetic sealed-row proof miss")

    with (shared.capture_attempts(monkeypatch) as (attempts, unproven),
          _capture_reads(root, monkeypatch, before_whole=before_whole) as (snapshots, head_reads, whole_reads)):
        actual = _view(root, monkeypatch)
    view, owner_rows = actual
    assert links(view) == [expected_link]
    _same(actual, expected)
    assert (attempts, unproven) == (([True, False], ["heads_unproven"]) if retry else ([True], []))
    assert head_reads and len(snapshots) == (2 if retry else 1) and len(whole_reads) == (1 if retry else 2)
    assert observed == [(1, 0, False), (2, 0, False)]
    assert older["text"] in mv.render_room(view) and sum(row["text"] == marked["text"] for row in owner_rows) == 1


@pytest.mark.parametrize("story", [False, True], ids=["no-story", "story-without-terminal-links"])
def test_a_project_created_before_the_first_membership_read_keeps_the_moved_reply(root, monkeypatch, story):
    reader = projects_registry.create_project(root, "reader")
    task = {**TASK, "chat_id": reader["chat_id"], "_is_direct_chat": False, "delegation_role": "subagent",
            "memory_view": {"story": story, "other_conversations": True}}
    moved = _word(1, "This reply follows its work into the new Project.", direction="out", task_id="moving-turn")
    ds.append(root, "chat", _word(0, "This question stays in Main."))
    ds.append(root, "chat", moved)
    _fill(root)

    def appearances(view):
        return [(room["room_id"], word["line"]) for group in view.conversations for room in group["rooms"]
                for word in room["words"] if word["address"] == _address(moved)]

    assert [room for room, _line in appearances(_view(root, monkeypatch, full=True, task=task)[0])] == ["1"]
    created = []

    def move():
        project = projects_registry.create_project(root, "destination")
        projects_registry.bind_task_to_project(root, moved["task_id"], project["id"], origin={"absent": "mid_task_no_origin"})
        created.append(str(project["chat_id"]))

    # No story: move before the live census. A story without terminal links already needs membership for
    # legacy units; move between the journal-size read and that first use, while the story is being captured.
    owner, name = (cs.ChronicleStore, "stored_state") if story else (mv, "row_lineage")
    read = getattr(owner, name)

    def read_after_move(*args, **kwargs):
        value = read(*args, **kwargs)
        if not created:
            Context().run(move)
        return value

    with monkeypatch.context() as race:
        race.setattr(owner, name, read_after_move)
        with _capture_reads(root, monkeypatch) as (snapshots, head_reads, whole_reads):
            actual, _ = _view(root, monkeypatch, task=task)
    assert actual.spec.role == "child" and actual.spec.room_id == str(reader["chat_id"])
    assert head_reads and len(snapshots) == len(whole_reads) == 1  # exercised heads without a retry
    expected, _ = _view(root, monkeypatch, full=True, task=task)
    [(room, line)] = appearances(expected)
    assert [room] == created and moved["text"] in line
    assert appearances(actual) == [(room, line)]
    assert mv.render_room(actual).count(moved["text"]) == 1


def test_a_legacy_reply_retries_membership_before_hydrating_its_final_placement(root, scene, monkeypatch):
    project = projects_registry.create_project(root, "letter-room", name="Letter Room")
    room = project["chat_id"]
    target = _word(5, "The original Reply target.", chat_id=room, source="web", kind="room_echo")
    ref = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
    reply = _word(6, "This Reply should lose its Project placement when the target changes.", reply_to=ref)
    receipt = ds.append(root, "chat", target)
    ds.append(root, "chat", reply)
    _fill(root)

    task = {**TASK, "memory_view": {"room_id": str(room)}}

    def project_words(view):
        return [word["address"] for word in view.room["lane1"]]

    assert _address(reply) in project_words(_view(root, monkeypatch, full=True, task=task)[0])
    found, target_facts = [], room_membership._target_facts

    def edit_after_lookup(rooms, candidate):
        observed = target_facts(rooms, candidate)
        if candidate.get("address") == ref["address"]:
            found.append(observed[0])
            if len(found) == 1:
                ds.revise_text(root, "chat", receipt.seq, "The target was edited, so the old address no longer answers.")
        return observed

    with monkeypatch.context() as race:
        race.setattr(room_membership, "_target_facts", edit_after_lookup)
        with _capture_reads(root, monkeypatch) as (snapshots, heads_read, whole_reads):
            raced, _ = _view(root, monkeypatch, task=task)
    assert len(snapshots) == 1 and heads_read and len(whole_reads) == 2
    assert found and room_membership.TARGET_ABSENT in found[1:]
    assert _address(reply) not in project_words(raced)
    assert [word["address"] for group in raced.conversations for item in group["rooms"]
            if item["room_id"] == "1" for word in item["words"]].count(_address(reply)) == 1


def test_heads_preserve_both_identical_rows_in_interrupted_import_order(tmp_path, monkeypatch):
    from ouroboros import memory_sealing

    # No client message id: these are two stored rows, not replay of one accepted ingress.
    a = _word(1, "One message with identical bytes.")
    b = _word(2, "Between the two occurrences.")
    c = _word(3, "After both occurrences.")
    resume_chat_import(tmp_path, monkeypatch, [ds.encode(a) + "\n", b], [a, c])
    raw = list(cc.iter_room_rows(tmp_path, "1"))
    _opening, first, between, second, last = raw
    assert [entry[1] for entry in raw[1:]] == [a, b, a, c]
    assert [entry[2] for entry in raw] == [0, 3, 4, 1, 2]
    printed_a = cc.format_address(first[0])
    assert printed_a == cc.format_address(second[0])  # content address, not an occurrence id
    locators = [cc.resolve_row(tmp_path, entry[0])[1] for entry in (first, second)]
    assert all(locator["status"] == "ok" for locator in locators)
    assert locators[0]["seq"] < locators[1]["seq"]

    store = cs.ChronicleStore(tmp_path)
    assert store.ensure_activated()["kind"] == "activation"
    if not kernel_file_locks_enforced(store.lock_path):
        pytest.skip("fixture filesystem has name-only locks; the automatic two-pass reader requires kernel locks")
    _fill(tmp_path)
    full = _view(tmp_path, monkeypatch, full=True)
    hydrate, fetched = memory_sealing.read_whole, []

    def read_whole(store, source, wanted):
        result = hydrate(store, source, wanted)
        fetched.append(dict(wanted))
        return result

    with monkeypatch.context() as watch:
        watch.setattr(memory_sealing, "read_whole", read_whole)
        with _capture_reads(tmp_path, monkeypatch) as (snapshots, heads_read, whole_reads):
            actual = _view(tmp_path, monkeypatch)
    assert len(snapshots) == 1 and heads_read and len(whole_reads) == 1
    selected, = fetched
    for entry, locator in zip((first, second), locators):
        assert selected[entry[2]] == (locator["seq"], entry[0]["row_sha256"])

    _same(actual, full)
    view = actual[0]
    lane = view.room["lane1"]
    addresses = [cc.format_address(entry[0]) for entry in raw]
    positions = [entry[2] for entry in raw]
    assert [(row["address"], row["pos"], row.get("reader_rank", row["pos"])) for row in lane] == list(
        zip(addresses, positions, sorted(positions)))
    assert all(entry[1]["text"] in row["line"] for entry, row in zip(raw, lane))
    rendered, printed = mv.render_room(view).splitlines(), [cc.short_address(entry[0]) for entry in raw]
    assert len(set(addresses)) == 4 and len(set(printed)) == 5  # each occurrence prints its own number
    assert [line for line in rendered if any(shown in line for shown in printed)] == [row["line"] for row in lane]
    assert _credited(tmp_path, view) == set(positions)
    # The shared public address opens the first occurrence; beginning at B still includes the second.
    for start, end, expected in ((lane[1]["address"], lane[2]["address"], [first, between]),
                                 (lane[2]["address"], lane[4]["address"], [between, second, last])):
        assert list(cc.iter_room_rows(tmp_path, "1", from_addr=start, to_addr=end)) == expected
