"""Grouped history preserves the memory view, its readers and the author's read credit."""

from collections import OrderedDict
from contextlib import nullcontext

import pytest

from ouroboros import chat_chain, chronicle_heads, chronicle_store, context, dialogue_store, memory_sealing
from ouroboros import memory_view_job, projects_registry, room_membership
from ouroboros import memory_inventory as inventory
from ouroboros import memory_reading as reading
from ouroboros import memory_view as mv
from ouroboros.chronicle_store import ChronicleStore, capture
from ouroboros.host_notice import HISTORY_TEMPLATES
from ouroboros.memory_coverage import UNREAD_LEFT
from ouroboros.presence_bindings import conversation_key
from ouroboros.presence_runner import presence_chat_id
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.projects_registry import bind_task_to_project, create_project, list_projects
from ouroboros.terminal_projection import _project_row
from ouroboros.tool_call_log import _ACTIVE_CALL
from ouroboros.tools.chronicle import _memory_read, publish_covered_page
from ouroboros.tools.tool_context import ToolContext
from tests import _memory_inventory_shared as shared
from tests._bindings import save_bindings
from tests._dialogue import confirm_first_use, import_all
from tests._memory_view_synthetic import held_plan
from tests._store_shared import result_exists, seed_result


ROUTE = {"provider": "github", "account_id": "fixture", "conversation_id": "repo.1", "thread_id": "issue.1"}
PLACE = presence_chat_id(conversation_key(*ROUTE.values()))


@pytest.fixture
def root(tmp_path):
    confirm_first_use(tmp_path)
    import_all(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    return tmp_path


def _row(minute, text, **fields):
    return shared.msg(f"2026-01-02T00:{minute:02d}:00+00:00", text, **fields)


def _addr(row):
    return chat_chain.format_address(chat_chain.row_address(row))


def _put(root, *rows):
    for row in rows:
        dialogue_store.append(root, "chat", row)


def _seal(root, room, *rows):
    refs = [chat_chain.source_row_id(row) for row in rows]
    positions = {address["row_sha256"]: pos for address, _, pos in chat_chain.iter_room_rows(root, room)}
    covered = [positions[ref] for ref in refs]
    result = ChronicleStore(root).publish_page(room_id=str(room), text="Earlier words stand here.", author=shared.MIND,
                                               covers={"rows": refs, "stream_span": [min(covered), max(covered)]})
    assert result.ok, result


def _fill(root):
    assert inventory.fill_tail(root, lambda: False)["state"] == "done"


def _reader(root):
    return ToolContext(repo_dir=root, drive_root=root, task_id="reader01", current_chat_id=1)


def _readback(ctx, room, address):
    return _memory_read(ctx, room_id=str(room), rows=True, **{"from": address, "to": address})


def _parity(root, monkeypatch, chat=1, *, level=None, readbacks=(), all_seals=False, full_first=False):
    """Compare the ordinary consumers with a non-view capture; keep the seal scope identical.

    Inventory keeps ordered entries, including addresses/metadata and gaps, not just deduplicated row hashes.
    The optional full-seal control checks a room whose complete history matters to ordinary rendering.
    """
    task = {"id": "reader01", "type": "task", "chat_id": chat, "_is_direct_chat": chat == 1}
    scope = inventory.conversation_seal_rooms({}, list_projects(root))
    kernel_locks = chronicle_heads.kernel_file_locks_enforced(ChronicleStore(root).lock_path)

    def unscoped(*args, **kwargs):
        kwargs.pop("sealed_rooms", None)
        return scoped_reader(*args, **kwargs)

    scoped_reader = inventory.open_rows_by_room

    def cold(read, *, full, unscoped_seals, check_path=False):
        # Each entry point starts cold, even after fixture writes or another reader of the same rows.
        # Swap the caches before creating a resolver; leave the original containers intact.
        with monkeypatch.context() as patch:
            patch.setattr(projects_registry, "_TASK_LINEAGE", {})
            patch.setattr(projects_registry, "_ROOM_ANSWERS", {})
            patch.setattr(room_membership, "_SAVED_TARGETS", {})
            patch.setattr(mv, "_STORIES", OrderedDict())
            patch.setattr(memory_view_job, "JOBS_SINCE", None)  # observe the real inline start
            snapshots, scans, fetches = [], [], []
            if check_path:
                read_snapshot, facts = chronicle_store._read_snapshot, chronicle_heads.HeadPage.facts
                read_whole = memory_sealing.read_whole

                def observe_snapshot(store, tail, **kwargs):
                    snapshot = read_snapshot(store, tail, **kwargs)
                    if tail == "all":
                        snapshots.append(any(isinstance(page, chronicle_heads.HeadPage) for page in snapshot.tail_pages))
                    return snapshot

                def observe_facts(page):
                    scans.append(page)
                    return facts(page)

                def observe_fetch(*args, **kwargs):
                    result = read_whole(*args, **kwargs)
                    fetches.append(bool(result))
                    return result

                patch.setattr(chronicle_store, "_read_snapshot", observe_snapshot)
                patch.setattr(chronicle_heads.HeadPage, "facts", observe_facts)
                patch.setattr(memory_sealing, "read_whole", observe_fetch)
            if unscoped_seals:
                patch.setattr(inventory, "open_rows_by_room", unscoped)
            with capture(root) if full else nullcontext():
                result = read()
            if check_path:
                headed = kernel_locks and not full
                assert snapshots == [headed], (read.__name__, snapshots)  # no second full capture after a headed retry
                assert bool(scans) == headed and any(fetches) == headed, read.__name__
            return result

    def memory_view():
        _, snapshot = context._capture_memory_view(task, root, None)
        assert snapshot.active and snapshot.store_status.get("tail_facts") != "filling", snapshot.store_status
        text = (mv.render_story(snapshot), mv.render_room(snapshot))
        if level is not None:
            text += (mv.render_room(snapshot, level),)
        return snapshot, text

    def grouped():
        gaps, quiet, sealed, ordered = {}, {}, {}, set()
        # The inventory's own default capture reads whole rows. A full arm is already pinned above.
        with capture(root, view_plan=inventory.tail_read_plan(heads=True)):
            opened = inventory.open_rows_by_room(root, gaps=gaps, quiet=quiet, sealed=sealed, ordered_seals=ordered,
                                                  sealed_rooms=scope)
        return list(opened.items()), gaps, list(quiet.items()), list(sealed.items()), ordered

    def consumers(*, full, unscoped_seals=False):
        def run(read):
            return cold(read, full=full, unscoped_seals=unscoped_seals)

        snapshot, text = cold(memory_view, full=full, unscoped_seals=unscoped_seals, check_path=True)
        catalogue = tuple(run(lambda: _memory_read(_reader(root), room_id=selector))
                          for selector in ("*", "conversations"))
        returned = tuple(run(lambda: _readback(_reader(root), room, address)) for room, address in readbacks)
        return snapshot, text, catalogue, returned

    results = {full: (*consumers(full=full), cold(grouped, full=full, unscoped_seals=False, check_path=True))
               for full in (full_first, not full_first)}
    view, text, catalogue, returned, grouped_view = results[False]
    full, full_text, full_catalogue, full_returned, grouped_full = results[True]
    assert grouped_view == grouped_full
    assert mv.snapshot_json(view) == mv.snapshot_json(full)
    assert (text, catalogue, returned) == (full_text, full_catalogue, full_returned)
    if all_seals:
        unscoped_view, unscoped_text, unscoped_catalogue, _ = consumers(full=True, unscoped_seals=True)
        assert mv.snapshot_json(unscoped_view) == mv.snapshot_json(full)
        assert (unscoped_text, unscoped_catalogue) == (full_text, full_catalogue)
    return view, text, catalogue, returned, grouped_view


def _room(view, chat):
    return next(room for group in view.conversations for room in group["rooms"] if room["room_id"] == str(chat))


@pytest.mark.parametrize("ref_kind", ["exact", "client-and-time", "room-and-text"])
def test_a_late_opening_projects_the_physical_row_until_its_reference_is_ambiguous(root, monkeypatch, ref_kind):
    chat = create_project(root, "opening-room")["chat_id"]
    original = _row(1, "Look at the blue cabinet.", source="web", client_message_id="opening")
    _put(root, original)
    _seal(root, 1, original)
    _fill(root)
    narrow = ref_kind != "room-and-text"
    ref = build_owner_message_ref(chat_id=1, client_message_id=original["client_message_id"] if narrow else "",
                                  ts=original["ts"] if narrow else "", text=original["text"])
    if ref_kind == "exact":
        ref["row_sha256"] = chat_chain.source_row_id(original)
    save_bindings(root, {"bindings": {"opening-task": {"project_id": "opening-room", "project_chat_id": chat,
                                                       "source_ref": ref, "source_text": original["text"]}}})
    address = _addr(original)
    view, _, _, [opening], _ = _parity(root, monkeypatch, chat, readbacks=[(chat, address)])
    assert [word["address"] for word in view.room["lane1"]] == [address]
    assert view.room["origins"] == [] and original["text"] in opening

    rival = _row(2, original["text"], source="web", client_message_id="rival")
    _put(root, rival)
    # Only a reader extends a complete prefix. Exercise the ambiguity with both rows stored: when the
    # reference is ambiguous the rival would otherwise be live and no stored row would need widening.
    assert len(inventory.rows_after_frontier(root)) == 2
    assert ChronicleStore(root).tail_state()["anchor"][1] == chat_chain.source_row_id(rival)
    view, text, _, [opening, other], _ = _parity(root, monkeypatch, chat, readbacks=[(chat, address), (chat, _addr(rival))])
    assert [word["address"] for word in view.room["lane1"]] == ([address] if narrow else [])
    assert view.room["origins"] == [] and rival["text"] not in other
    assert (original["text"] in opening) is narrow
    assert (HISTORY_TEMPLATES["origin_visibility"] in text[1]) is not narrow


def _late_missing_child_rows():
    stamped = _row(1, "First note with a parent stamp.", direction="out", task_id="missing-child",
                   parent_task_id="moved-root", root_task_id="moved-root", delegation_role="subagent")
    early = _row(0, "Earlier note with just the task ID.", direction="out", task_id="missing-child")
    sibling = _row(2, "Second note with just the task ID.", direction="out", task_id="missing-child")
    return early, stamped, sibling


@pytest.mark.parametrize("full_first", [False, True], ids=["view-first", "full-first"])
def test_late_lineage_and_reserved_task_rooms_reopen_rows_sealed_in_main(root, monkeypatch, full_first):
    project = create_project(root, "moved-work")
    chat = project["chat_id"]
    early, stamped, sibling = _late_missing_child_rows()
    reserved = _row(3, "A reply written to Main before it found its room.", direction="out", task_id="reserved-work")
    _put(root, early, stamped, sibling, reserved)
    _seal(root, 1, early, stamped, sibling, reserved)
    _fill(root)
    assert not result_exists(root, "missing-child")
    bind_task_to_project(root, "moved-root", project["id"], origin={"absent": "mid_task_no_origin"})
    seed_result(root, "reserved-work", {"chat_id": chat, "status": "completed"})

    # A missing child has no stored lineage to warm. Only its middle row carries the now-bound parent;
    # the first stays sealed in Main and the last follows the room answer established in this pass.
    view, text, _, readbacks, grouped = _parity(
        root, monkeypatch, chat, readbacks=[(chat, _addr(row)) for row in (stamped, sibling, reserved)],
        full_first=full_first)
    assert [chat_chain.format_address(entry[0]) for entry in dict(grouped[0])[str(chat)]] == [
        _addr(row) for row in (stamped, sibling, reserved)]
    assert [word["address"] for word in view.room["lane1"]] == [_addr(sibling), _addr(reserved)]
    assert all(row["text"] in text[1] for row in (sibling, reserved))
    assert early["text"] not in text[1]
    assert stamped["text"] in readbacks[0]
    # The indexed room reader can miss legacy lineage known only to the grouped pass. Parity above compares its
    # actual result, including a miss; the physical addresses must still return the exact original rows.
    for row in (early, sibling, reserved):
        physical, _ = chat_chain.resolve_row(root, _addr(row))
        assert physical == row


@pytest.mark.parametrize(("failed_fetch", "warm"), [(1, False), (2, False), (2, True), (None, False)],
                         ids=["open-fetch", "sealed-fetch", "sealed-fetch-warm", "success-warms-next-view"])
def test_abandoned_head_grouping_cannot_change_the_full_retry_words(root, monkeypatch, failed_fetch, warm):
    if not chronicle_heads.kernel_file_locks_enforced(ChronicleStore(root).lock_path):
        pytest.skip("the two-pass reader requires kernel file locks")
    project = create_project(root, "moved-work")
    early, stamped, sibling = _late_missing_child_rows()
    closed = _place_word(3, "An arrival sealed in the Place.")
    opened = _place_word(4, "A later arrival keeps the Place open.")
    _put(root, early, stamped, sibling, closed, opened)
    _seal(root, 1, early, stamped, sibling)
    _seal(root, PLACE, closed)
    _fill(root)
    assert not result_exists(root, "missing-child")
    bind_task_to_project(root, "moved-root", project["id"], origin={"absent": "mid_task_no_origin"})

    task = {"id": "reader01", "type": "task", "chat_id": project["chat_id"]}
    spec = mv.view_spec_for_task(task, root)
    reads, read_whole = [], memory_sealing.read_whole

    def unavailable(store, source, wanted):
        reads.append({sha for _seq, sha in wanted.values()})
        if len(reads) == failed_fetch:
            # A separate reader can finish while this grouping is still tentative.
            assert projects_registry.RoomResolver(root)("another-child", "moved-root") == project["chat_id"]
            raise chronicle_heads.HeadsUnproven("synthetic whole-row read unavailable")
        return read_whole(store, source, wanted)

    def cold(*, heads):
        with monkeypatch.context() as patch:
            patch.setattr(projects_registry, "_TASK_LINEAGE", {})
            patch.setattr(projects_registry, "_ROOM_ANSWERS", {})
            patch.setattr(mv, "_STORIES", OrderedDict())
            if warm:
                assert projects_registry.RoomResolver(root)("missing-child", "moved-root") == project["chat_id"]
            if heads:
                patch.setattr(memory_sealing, "read_whole", unavailable)
            snapshot = mv.capture_memory_view(root, task, spec, heads=heads)
            if heads and failed_fetch is not None:
                assert projects_registry.RoomResolver(root)("another-child") == project["chat_id"]
            elif heads:
                patch.setattr(memory_sealing, "read_whole", read_whole)
                following = mv.capture_memory_view(root, task, spec)
                assert early["text"] in mv.render_room(following)
        assert snapshot.active, snapshot.store_status
        return mv.render_room(snapshot)

    expected, retried = cold(heads=False), cold(heads=True)
    assert len(reads) == (failed_fetch or 2)
    assert {chat_chain.source_row_id(row) for row in (stamped, sibling)} <= reads[0]
    assert (chat_chain.source_row_id(early) in reads[0]) is warm
    if len(reads) == 2:
        assert reads[1] == {chat_chain.source_row_id(closed)}
    assert sibling["text"] in expected and (early["text"] in expected) is warm
    assert retried == expected


def test_grouping_asks_a_head_only_for_keys_the_projection_holds(root, monkeypatch):
    """A new read before widening must not silently see an unprojected key as absent."""
    if not chronicle_heads.kernel_file_locks_enforced(ChronicleStore(root).lock_path):
        pytest.skip("the two-pass reader requires kernel file locks")
    project = create_project(root, "guard-work")
    chat = project["chat_id"]
    early, stamped, sibling = _late_missing_child_rows()
    unresolved = _row(5, "An owner Reply whose saved target cannot be read.", source="web",
                     reply_to={"unresolved": True})
    contact = _row(6, "An owner answer to a private card.", direction="in", task_id="contact-work",
                   quiz={"presence_contact": {"task_id": "contact-work", "binding_id": "b" * 32,
                                              "source_event_id": "guard:contact"}})
    arrived = _place_word(7, "A later arrival keeps the Place open.")
    gist = _finish(8, "guard-work", wake_summary="The guarded work's conclusion.", wake_summary_own=True,
                   terminal_time={"attempt": {"task_attempt": 0}})
    _put(root, early, stamped, sibling, unresolved, contact, arrived, gist)
    _seal(root, 1, early, stamped, sibling, gist)
    _fill(root)
    bind_task_to_project(root, "moved-root", project["id"], origin={"absent": "mid_task_no_origin"})

    asked = set()
    served = chronicle_heads.HeadPage._heads

    class Recording(dict):
        # Record missing as well as present keys. Only the quiz is narrowed inside a nested dict;
        # reply_to and presence_contact are kept whole. This observes direct asks, not reads on copies.
        def __init__(self, meta, path=()):
            super().__init__(meta)
            self.path = path
            if not path and isinstance(meta.get("quiz"), dict):
                self["quiz"] = Recording(meta["quiz"], ("quiz",))

        def __getitem__(self, key):
            asked.add((*self.path, key))
            return super().__getitem__(key)

        def get(self, key, default=None):
            asked.add((*self.path, key))
            return super().get(key, default)

        def __contains__(self, key):
            asked.add((*self.path, key))
            return super().__contains__(key)

    def recording(page, wanted=None):
        facts = served(page, wanted)
        for fact in facts:
            if len(fact) == 5:  # only heads, never a whole-row miss
                fact[4] = Recording(fact[4])
        return facts

    monkeypatch.setattr(chronicle_heads.HeadPage, "_heads", recording)
    scope = inventory.conversation_seal_rooms({}, list_projects(root))
    gaps, quiet, sealed, ordered = {}, {}, {}, set()
    with capture(root, view_plan=inventory.tail_read_plan(heads=True)):
        opened = inventory.open_rows_by_room(root, gaps=gaps, quiet=quiet, sealed=sealed,
                                              ordered_seals=ordered, sealed_rooms=scope)

    assert {"1", str(chat), str(PLACE)} <= set(opened)
    assert {("chat_id",), ("direction",), ("reply_to",)} <= asked
    held = {*chronicle_heads._FIELDS, *chronicle_heads._NESTED, "quiz", "source_keys"}
    # Reader ranks are set during grouping, not stored on a row.
    assert {path[0] for path in asked} <= held | {"_reader_rank", "_event_reader_rank"}
    assert {path for path in asked if len(path) > 1} <= {("quiz", "presence_contact")}


def test_legacy_telegram_mirror_credits_only_whole_words_and_an_exact_read(root, monkeypatch):
    first = _row(1, "Words before the mirror.")
    mirrored = _row(2, "I labelled the three cabinets before the movers came. The first label says blue, the second "
                    "says green, and the last one has the address of the new room written below the handle.",
                    chat_id=987654, user_id=42, source="skill:telegram", client_message_id="tg-1")
    # An unanswered owner message is immune, even at the emergency address level.
    last = _row(3, "I found the green label.", direction="out", task_id="reply")
    _put(root, first, mirrored, last)
    _seal(root, 987654, mirrored)
    _fill(root)
    level = mv.FloorLevel(addressed=(("F7", (_addr(mirrored),)),))  # an ordinary owner transport row
    view, (_, whole, pointer), _, [other], _ = _parity(root, monkeypatch, level=level, readbacks=[(987654, _addr(mirrored))])
    assert [word["address"] for word in view.room["lane1"]] == [_addr(row) for row in (first, mirrored, last)]
    assert not view.room["lane1"][1]["immune"]
    assert mirrored["text"] in whole and mirrored["text"] in other and mirrored["text"] not in pointer
    address = view.room["lane1"][1]["address"]
    assert shared.short(root, mirrored) in pointer

    ctx = _reader(root)
    ctx.active_context_mode = "max"
    ctx.context_fit_plan = held_plan(view, level)
    reading.note_view(ctx, messages=[{"role": "system", "content": pointer}])
    store = ChronicleStore(root)
    result, covers, facts, _, _ = publish_covered_page(root, store, shared.MIND, "1", "The words shown whole.",
                                                       {"to": _addr(last)}, reader=ctx, told=[_addr(first)])
    assert result.ok and covers["rows"] == [chat_chain.source_row_id(row) for row in (first, last)]
    assert facts["left_open"][UNREAD_LEFT]["count"] == 1
    token = _ACTIVE_CALL.set({"tool_call_id": "read-mirror"})
    try:
        exact = _readback(ctx, 1, address)
    finally:
        _ACTIVE_CALL.reset(token)
    assert mirrored["text"] in exact
    reading.note_view(ctx, messages=[{"role": "tool", "tool_call_id": "read-mirror", "content": exact}])
    result, covers, _, _, _ = publish_covered_page(root, store, shared.MIND, "1", "The words read by address.",
                                                   {"from": address, "to": address}, reader=ctx, told=[address])
    assert result.ok and covers["rows"] == [chat_chain.source_row_id(mirrored)]


def _place_word(minute, text, *, bot=False):
    return _row(minute, text, chat_id=PLACE, source="presence:github",
                transport={**ROUTE, "actor": {"platform_actor_id": "visitor", "is_bot": bot}})


def test_active_place_seals_include_rows_of_ordinary_provenance(root, monkeypatch):
    before, after = _place_word(1, "First automated arrival.", bot=True), _place_word(4, "Second automated arrival.", bot=True)
    echo = _row(2, "A person spoke between the arrivals.", chat_id=PLACE, source="web", kind="room_echo")
    notice = _row(3, "A program left a notice.", chat_id=PLACE, direction="system", type="project_notice")
    _put(root, before, echo, notice, after)
    _seal(root, PLACE, echo, notice)
    _fill(root)
    view, text, (catalogue, _), _, grouped = _parity(root, monkeypatch, all_seals=True)
    place = _room(view, PLACE)
    assert place["engaged"] and place["overheard"] and "events" not in place  # the bot arrivals alone establish no conversation
    assert [chat_chain.format_address(entry[0]) for entry in dict(grouped[3])[str(PLACE)]] == [_addr(echo), _addr(notice)]
    assert all(row["text"] in text[1] for row in (before, after))
    assert f"memory_read(room_id='{PLACE}', rows=true)" in catalogue
    words = _memory_read(_reader(root), room_id=str(PLACE), rows=True)
    offsets = [words.index(row["text"]) for row in (before, echo, notice, after)]
    assert offsets == sorted(offsets)


def _finish(minute, task, **fields):
    return _row(minute, "Finished counting.", direction="system", type="task_summary", task_id=task,
                root_task_id=task, status="completed", summary_kind="terminal_root_projection", **fields)


def test_the_latest_ordinary_seal_changes_the_place_gate_for_local_seals(root, monkeypatch):
    reply = _row(1, "My open Main reply.", direction="out", task_id="main-reply", reply_attempt=0)
    read, unread = _place_word(2, "A word seen by the work."), _place_word(3, "A word the work did not see.")
    delivery = _row(4, "My outward reply.", chat_id=PLACE, direction="out", type="presence_delivery", task_id="reply-work",
                    source="presence:github", transport={**ROUTE, "delivery": {"state": "delivered"}})
    _put(root, reply, read, unread, delivery)
    pos = chat_chain.stream_position_of(root, _addr(read))
    assert pos is not None
    stamp = {"room": str(PLACE), "spans": [[pos, pos]], "spans_exact": True, "events": [], "messages": []}
    finish = _finish(5, "reply-work", read_spans=stamp)
    gist = _finish(6, "main-reply", wake_summary="My Main work's conclusion.", wake_summary_own=True,
                   terminal_time={"attempt": {"task_attempt": 0}})
    scheduled = {"task_id": "report", "root_task_id": "report", "delegation_role": "root", "status": "completed",
                 "result": "The scheduled report.", "wake_silent": True,
                 "metadata": {"presence": {"binding_id": "1" * 32, "event": ROUTE},
                              "schedule_occurrence": {"schedule_id": "weekly", "token": "slot"}},
                 "task_contract": {"capability_ceiling": {"skill_name": "fixture-place"}}}
    report = {**_project_row("report", scheduled, {}, {"chat_id": 1}), "ts": _row(7, "")["ts"]}
    _put(root, finish, gist, report)
    _seal(root, 1, finish, gist, report)
    _fill(root)

    def ranks(snapshot):
        words = {word["address"]: word["rank"] for word in _room(snapshot, PLACE)["words"]}
        return [words[_addr(row)] for row in (read, unread)]

    level = mv.FloorLevel(addressed=(("F2", ("work:main-reply:final",)),))
    before, text, _, _, _ = _parity(root, monkeypatch, level=level)
    assert before.room["lane1"][0]["gist"]["established"] and ranks(before) == [1, 2]
    assert gist["wake_summary"] in text[2]

    ordinary = _row(8, "A later ordinary row, also sealed.")
    _put(root, ordinary)
    _seal(root, 1, ordinary)
    _fill(root)
    after, text, _, [original_gist], grouped = _parity(root, monkeypatch, level=level, readbacks=[(1, _addr(gist))],
                                                       all_seals=True)
    assert "1" not in dict(grouped[3]) and ranks(after) == [1, 1]  # the gate decides which seals the joins read
    # It never decides what tells an open reply: its work's finish is looked up whoever holds it.
    assert after.room["lane1"][0]["gist"] == before.room["lane1"][0]["gist"] and gist["wake_summary"] in text[2]
    assert gist["text"] in original_gist


def test_finishes_that_records_hold_reach_open_replies_without_another_read(root, monkeypatch):
    """Terminal rows stand whole in the pages the grouping read, so held finishes are looked up there, one of them or
    forty: the tail is read once and the whole-row reads stay the rows shown."""
    if not chronicle_heads.kernel_file_locks_enforced(ChronicleStore(root).lock_path):
        pytest.skip("the two-pass reader requires kernel file locks")
    reads, tails, read_whole, tail_input = [], [], memory_sealing.read_whole, inventory._tail_input
    monkeypatch.setattr(memory_sealing, "read_whole",
                        lambda store, source, wanted: reads.append(set(wanted)) or read_whole(store, source, wanted))
    monkeypatch.setattr(inventory, "_tail_input", lambda *args, **kwargs: tails.append(kwargs) or tail_input(*args, **kwargs))
    task, held, counts = {"id": "reader01", "type": "task", "chat_id": 1}, [], []
    for batch in (range(1), range(1, 40)):
        replies = [_row(n, f"Reply {n}.", direction="out", task_id=f"work{n}") for n in batch]
        finishes = [_finish(n, f"work{n}", wake_summary=f"Work {n} is done.") for n in batch]
        _put(root, *replies, *finishes)
        _seal(root, 1, *finishes)
        _fill(root)
        held += [chat_chain.stream_position_of(root, _addr(row)) for row in finishes]
        reads.clear()
        tails.clear()
        view = mv.capture_memory_view(root, task, mv.view_spec_for_task(task, root))
        assert [word["gist"]["summary"] for word in view.room["lane1"]] == [f"Work {n} is done." for n in range(batch.stop)]
        assert None not in held and not set().union(*reads) & set(held)
        counts.append((len(reads), len(tails)))
    assert counts == [(1, 1), (1, 1)]


def test_first_room_appearance_breaks_a_gist_tie_at_one_physical_position(root, monkeypatch):
    other = 987655
    first = _row(1, "Main appears before the other room.")
    echo = _row(2, "The other room's first open word.", chat_id=other, source="web", kind="room_echo")
    reply = _row(3, "My Main reply before the shared finish.", direction="out", task_id="shared-gist", reply_attempt=0)
    finish = _finish(4, "shared-gist", chat_id=other, wake_summary="The two rooms share a conclusion.",
                     wake_summary_own=True, terminal_time={"attempt": {"task_attempt": 0}})
    _put(root, first, echo, reply, finish)
    _seal(root, 1, first)
    _fill(root)

    address = _addr(finish)
    level = mv.FloorLevel(addressed=(("F1", (address,)),))
    view, (_, _, folded), _, [readback], grouped = _parity(root, monkeypatch, level=level, readbacks=[(other, address)])
    opened = dict(grouped[0])
    assert list(opened) == ["1", str(other)]  # without Main's first (closed) row this order reverses
    assert opened["1"][-1] == opened[str(other)][-1]
    gist = view.room["lane1"][0]["gist"]
    assert (gist["room_id"], gist["address"], gist["established"]) == (str(other), address, True)
    shown = shared.short(root, finish)
    assert f"memory_read(room_id='{other}', rows=true, from='{shown}', to='{shown}')" in folded
    assert finish["text"] in readback
