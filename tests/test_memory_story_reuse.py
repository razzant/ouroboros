"""Exact reuse of the story capture (cost law L13): one capture per exact source identity, byte for byte.

``memory_view.capture_story`` keeps the last story of a chronicle with what it read (journal size, legacy units,
room labels, page writers' later terminal rows, helper route) and reuses it only while every source answers as it
did. Each law compares the reused capture with a fresh full capture of the same state, byte for byte, after a
change that moves the story (so a stale reuse would differ), and counts the captures an unchanged state costs.
"""
from __future__ import annotations

import dataclasses
import json

import pytest

from ouroboros import chat_chain, memory_inventory, memory_sealing
from ouroboros import memory_view as mv
from ouroboros.chronicle_store import ChronicleStore
from tests import _memory_inventory_shared as shared

MAIN = {"id": "turn0001", "chat_id": 1}
KID = {"id": "kid00001", "chat_id": 1, "delegation_role": "subagent"}
WRITER = {"kind": "mind", "task_id": "w1", "focus": {"role": "root", "task_id": "w1"}}


@pytest.fixture
def captures(monkeypatch):
    """Count the full story captures (the reads a reuse spares)."""
    calls = []
    original = mv._capture_story

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(mv, "_capture_story", counted)
    mv._STORIES.clear()
    yield calls
    mv._STORIES.clear()


def _story(root):
    return mv.capture_story(ChronicleStore(root), root, mv.room_labeler(root))


def _story_bytes(root):
    """The story as captured and as told in every form the floor can choose (``render_story`` levels)."""
    story, status, refusals = _story(root)
    snapshot = mv.MemoryViewSnapshot(spec=mv.ROLE_DEFAULTS["integrator"], store_status={"state": "active"},
                                     frontier={}, story=tuple(story), legacy_blocks=status,
                                     fallback_refusals=tuple(refusals))
    pages = tuple(entry["id"] for entry in story if entry["kind"] != "legacy")
    forms = (mv.FULL_VIEW, mv.FloorLevel(addressed=(("F3", tuple(e["room_id"] for e in story)),)),
             mv.FloorLevel(addressed=(("F5", pages),)), mv.FloorLevel(addressed=(("F5l", pages),)))
    return (json.dumps([story, status, refusals], sort_keys=True, ensure_ascii=False),
            *(mv.render_story(snapshot, form) for form in forms))


def _view(root, task=MAIN):
    return mv.snapshot_json(mv.capture_memory_view(root, task, mv.view_spec_for_task(task, root)))


def _fresh(read, *args):
    held = dict(mv._STORIES)
    mv._STORIES.clear()
    try:
        return read(*args)
    finally:
        mv._STORIES.clear()
        mv._STORIES.update(held)


def _page(root, room, first, last, author=shared.MIND):
    from ouroboros.tools.chronicle import page_covers

    addresses = {pos: address for address, _row, pos in chat_chain.iter_rows(root)}
    covers = page_covers(root, room, from_addr=addresses[first], to_addr=addresses[last])["covers"]
    result = ChronicleStore(root).publish_page(room_id=room, text=f"Page {room} {first}-{last}.", covers=covers,
                                               author=author)
    assert result.ok, result
    return result.record["id"]


def _append(root, **row):
    shared.append(root / "logs" / "chat.jsonl", shared.msg("2026-09-04T00:00:00+00:00", "", **row))


def test_an_unchanged_state_reuses_one_capture_byte_for_byte(tmp_path, captures):
    """Every focus that carries a story reads one capture: the view's, a child's and a direct read alike."""
    shared.world(tmp_path)
    _page(tmp_path, "1", 10, 12, author=WRITER)
    main, kid, story = _view(tmp_path), _view(tmp_path, KID), _story_bytes(tmp_path)
    assert len(captures) == 1
    assert (main, kid, story) == (_fresh(_view, tmp_path), _fresh(_view, tmp_path, KID), _fresh(_story_bytes, tmp_path))
    assert len(captures) == 4  # the three fresh references alone captured again
    assert json.loads(main)["story"] == json.loads(kid)["story"]


def _rename(root, rooms):
    from ouroboros.projects_registry import list_reserved_projects, update_project

    project = next(p for p in list_reserved_projects(root) if p["chat_id"] == rooms["alpha"])
    assert update_project(root, project["id"], name="Alpha renamed")


@pytest.mark.parametrize("change", [
    "chat_row", "correction", "legacy_binding", "route", "switch"])
def test_every_source_change_is_seen_and_the_reuse_equals_a_fresh_capture(tmp_path, captures, monkeypatch, change):
    """A change of each source moves the story (it differs from before), and the capture after it equals a fresh
    full capture byte for byte, story and whole view: a reuse never serves a state that no longer holds."""
    route = [("light-one", False)]  # the folding helper's route as the one rule gives it: model and lane
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda _role, **_read: route[0])
    switch = {"bg_consciousness_enabled": False}
    monkeypatch.setattr("supervisor.state.load_state", lambda: dict(switch))
    rooms = shared.world(tmp_path)
    page = _page(tmp_path, "1", 10, 12, author=WRITER)
    alpha = _page(tmp_path, str(rooms["alpha"]), 13, 13)
    if change == "binding":  # the writer's later terminal row, then its task bound to another room
        _append(tmp_path, direction="system", type="task_summary", task_id="w1", status="completed")
    before, held = _story_bytes(tmp_path), len(captures)
    if change == "chat_row":  # a row of no page writer: no source of the story moves
        _append(tmp_path, client_message_id="later")
    elif change == "writer_terminal_row":
        _append(tmp_path, direction="system", type="task_summary", task_id="w1", status="completed")
    elif change == "seal":
        _page(tmp_path, str(rooms["beta"]), 14, 14)
    elif change == "fold":
        store = ChronicleStore(tmp_path)
        assert store.publish_part(room_id=str(rooms["alpha"]), text="A part.", member_ids=[alpha],
                                  author=shared.MIND, expected_sequence=store.room_head(str(rooms["alpha"]))).ok
    elif change == "correction":
        assert ChronicleStore(tmp_path).correct(page, "Corrected words.", shared.MIND).ok
    elif change == "selection":
        store = ChronicleStore(tmp_path)
        account = store.publish_account(room_id="1", text="My account.", sources=[page], author=shared.MIND)
        assert account.ok and store.select_account(account.record["id"], replaces=[page], author=shared.MIND,
                                                   reason="tells it").ok
    elif change == "label":
        _rename(tmp_path, rooms)
    elif change == "route":  # the same model, now on the local runtime (Light's box ticked): the line names the lane
        route[0] = ("light-one", True)
    elif change == "switch":  # consciousness turned on: from now on the helper folds nothing, and the line says so
        switch["bg_consciousness_enabled"] = True
    elif change == "binding":
        from ouroboros.projects_registry import bind_task_to_project

        bind_task_to_project(tmp_path, "w1", "beta", origin={"absent": "post_hoc_unresolved"})
    elif change == "legacy_binding":  # a row inside an old memory range changes room: only the legacy units move
        from ouroboros.projects_registry import bind_task_to_project

        bind_task_to_project(tmp_path, "t1", "beta", origin={"absent": "post_hoc_unresolved"})
    after = _story_bytes(tmp_path)
    assert (len(captures) == held) is (change == "chat_row")  # reused only while nothing the story reads moved
    assert after == _fresh(_story_bytes, tmp_path)
    assert ("no helper folds them while my consciousness is on" in after[1]) is (change == "switch")
    assert _view(tmp_path) == _fresh(_view, tmp_path)
    assert (after == before) is (change == "chat_row")


def test_a_capture_outside_one_pins_its_own_state(tmp_path, captures):
    """``memory_read``'s story and ``_read_story`` may call it outside a capture: one pinned state answers all."""
    shared.world(tmp_path)
    _page(tmp_path, "1", 10, 12, author=WRITER)
    assert ChronicleStore(tmp_path).stored_state() is None
    first = _story(tmp_path)
    assert _story(tmp_path) == first and len(captures) == 1


def test_view_receipts_keep_story_tokens_and_live_room_coverage(tmp_path, captures):
    """E8: the ``context_memory_view`` receipt of a build that reused the story (story tokens, room tokens, live
    rooms, marks) equals the receipt of a fresh build of the same state."""
    from ouroboros import memory_floor

    shared.world(tmp_path)
    _page(tmp_path, "1", 10, 12, author=WRITER)
    _story(tmp_path)  # the story a later build reuses

    def receipt():
        snapshot = mv.capture_memory_view(tmp_path, MAIN, mv.view_spec_for_task(MAIN, tmp_path))
        return memory_floor.view_receipt(snapshot, mv.render_story(snapshot), mv.render_room(snapshot), {})

    reused = receipt()
    assert len(captures) == 1
    assert reused == _fresh(receipt)
    assert reused["blocks"]["story_tokens"] > 0 and reused["blocks"]["conversations"] > 0


def _sealing_world(root):
    rooms = shared.world(root, legacy=False)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])
    store = ChronicleStore(root)
    addresses = {pos: address["row_sha256"] for address, _row, pos in chat_chain.iter_rows(root)}
    page = store.publish_page(room_id=alpha, text="A page that seals Main.", author=WRITER,
                              covers={"rows": [addresses[11]], "rooms": {"1": [addresses[11]]}, "stream_span": [11, 11]},
                              metadata={"closure_delivery": "closing-alpha"})
    assert page.ok, page
    page = page.record["id"]
    part = store.publish_part(room_id=alpha, text="A part over the page.", member_ids=[page],
                              author=shared.MIND, expected_sequence=store.room_head(alpha))
    assert part.ok, part
    account = store.publish_account(room_id=alpha, text="An account that cites the page.",
                                    sources=[page], author=shared.MIND)
    assert account.ok, account
    telling = store.publish_telling(room_id=beta, text="A telling with a nested source.",
                                    rooms={"1": [addresses[19]]}, tellings=[account.record["id"]], author=WRITER,
                                    metadata={"terminal_after_pos": {beta: 19, "1": 19}})
    assert telling.ok, telling
    corrected = store.correct(page, "Correction on the folded page.", shared.MIND)
    assert corrected.ok, corrected
    empty = store.publish_telling(room_id=beta, text="This telling takes records, not rows.",
                                  tellings=[part.record["id"]], author=shared.MIND)
    assert empty.ok, empty
    rows = [shared.msg("2026-09-04T00:01:00+00:00", "Alpha is closed.", chat_id=int(alpha), direction="system",
                      delivery_id="closing-alpha", type="project_closure"),
            shared.msg("2026-09-04T00:02:00+00:00", "Completed.", chat_id=int(alpha), direction="system",
                       type="task_summary", task_id="w1", status="completed"),
            shared.msg("2026-09-04T00:03:00+00:00", "Beta final.", chat_id=int(beta), direction="out",
                       terminal_origin="model_final", task_id="w1"),
            shared.msg("2026-09-04T00:04:00+00:00", "Not linked to either writer.", chat_id=int(beta), direction="out",
                       terminal_origin="model_final", task_id="nobody")]
    shared.append(root / "logs" / "chat.jsonl", *rows)
    return store, page, corrected.record["id"], telling.record["id"], empty.record["id"], rows


@pytest.mark.parametrize("state, role", [("fresh", "integrator"), ("hit", "integrator"), ("storyless", "integrator"),
                                         ("fresh", "child"), ("storyless", "nanny")])
def test_pinned_capture_shares_sealing_facts_without_changing_view(tmp_path, captures, monkeypatch, state, role):
    store, page, revision, telling, empty, rows = _sealing_world(tmp_path)
    spec = dataclasses.replace(mv.ROLE_DEFAULTS[role], room_id="1", story=state != "storyless")
    if state == "hit":
        _story(tmp_path)

    def view():
        return mv.capture_memory_view(tmp_path, MAIN if role == "integrator" else KID, spec)

    calls = []
    original = ChronicleStore._source_state
    nested = store.get(telling)["over"]["tellings"][0]["id"]

    def seen(self, db, ref):
        if ref["id"] == nested:
            calls.append(nested)
        return original(self, db, ref)

    with monkeypatch.context() as watch:
        watch.setattr(ChronicleStore, "_source_state", seen)
        snapshot = view()
    assert len(calls) == 1  # this nested graph used to expand once per global interpretation
    assert snapshot.active and snapshot.room["facts"]["tellings"] == 1
    # The page's part stands under a telling homed in Beta: that telling is named for the page's row.
    assert [(fact["id"], fact["revision"], fact["kind"]) for fact in snapshot.room["sealed_by"]] == [
        (empty, empty, "telling"), (telling, telling, "telling")]
    if spec.story:
        story = {entry["id"]: entry for entry in snapshot.story}
        assert page not in story and story[empty]["holds"]["rooms"] == 0
        assert "Correction on the folded page." in mv.render_story(snapshot)
        assert "host-linked, not what the telling stands over" in "\n".join(story[telling]["terminal_links"])

    by_room = memory_inventory.open_rows_by_room(tmp_path)
    hashes = {chat_chain.row_address(row)["row_sha256"] for row in rows[:3]}
    assert hashes <= memory_sealing.linked_rows(tmp_path, store, by_room)
    assert chat_chain.row_address(rows[3])["row_sha256"] not in memory_sealing.linked_rows(tmp_path, store, by_room)
    with monkeypatch.context() as old:
        old.setattr(memory_sealing, "sealing_records", lambda store, story_records=None: (
            store.room_records(None, kinds=("page", "telling")) if story_records is None else ()))
        # The unshared consumers from before this change, in the same freshness state.
        if state == "fresh":
            reference = _fresh(view)
        else:
            reference = view()
    assert mv.snapshot_json(snapshot) == mv.snapshot_json(reference)


def test_story_hit_does_not_skip_a_nested_source_failure_in_the_new_capture(tmp_path, captures, monkeypatch):
    _store, _page, _revision, telling, _empty, _rows = _sealing_world(tmp_path)
    assert telling in _story_bytes(tmp_path)[0] and len(captures) == 1

    def unreadable(*_args):
        raise OSError("Nested source could not be interpreted.")

    monkeypatch.setattr(ChronicleStore, "_source_state", unreadable)
    result = json.loads(_view(tmp_path))
    assert len(captures) == 1  # the existing story was reused; the independent sealing read still failed visibly
    assert result["store_status"] == {"state": "journal_unreadable",
                                      "reason": "OSError: Nested source could not be interpreted."}
    assert not result["story"]


@pytest.mark.parametrize("reader", ["standalone", "passive", "story-only", "linked-only"])
def test_fresh_story_only_seeds_sealing_for_live_consumers(tmp_path, captures, monkeypatch, reader):
    _store, _page, _revision, telling, _empty, _rows = _sealing_world(tmp_path)
    calls = []
    original = memory_sealing.sealing_records

    def counted(store, story_records=None):
        calls.append(story_records is not None)
        return original(store, story_records)

    monkeypatch.setattr(memory_sealing, "sealing_records", counted)
    if reader == "standalone":
        story, _status, _refusals = _story(tmp_path)
    else:
        spec = dataclasses.replace(mv.ROLE_DEFAULTS["integrator"], room_id="1" if reader == "passive" else None,
                                   other_conversations=reader == "linked-only")
        snapshot = mv.capture_memory_view(tmp_path, MAIN, spec, activate=reader != "passive")
        assert snapshot.active and snapshot.room is None
        story = snapshot.story
    assert len(captures) == 1 and telling in {entry["id"] for entry in story}
    assert calls == ([True, False] if reader == "linked-only" else [])


def test_an_empty_sealing_capture_is_not_a_miss_or_a_future_answer(tmp_path, monkeypatch):
    from ouroboros.chronicle_store import capture

    shared.world(tmp_path)
    store = ChronicleStore(tmp_path)
    reads = []
    original = ChronicleStore.room_records

    def counted(self, *args, **kwargs):
        reads.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ChronicleStore, "room_records", counted)
    with capture(tmp_path, tail="none"):
        assert memory_sealing.room_seals(store, "1") == ({}, [])
        assert memory_sealing.linked_rows(tmp_path, store, {}) == set()
        assert len(reads) == 1
    page = store.publish_page(room_id="1", text="A later page.", author=WRITER,
                              covers={"rows": ["s1"], "stream_span": [10, 10]})
    assert page.ok, page
    with capture(tmp_path, tail="none"):
        assert [record["id"] for record in memory_sealing.sealing_records(store)] == [page.record["id"]]
        assert len(reads) == 2
