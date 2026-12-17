"""Block B of the memory view, ``## My story`` (``ouroboros.memory_view.render_story``).

The retold old memory comes first, every unfolded record whole whatever its block (no block
is privileged; the physical floor, F3, is what turns a room's records into one line), then
my parts and accounts of every room in stream order, then the pages no part or account holds
yet in publication order, so a new page joins the end and every byte before it stays; a record
folded into a part shows only through the part, and the mind's corrections and rejections
of a part's members stand under it. What is folded is ``memory_inventory``'s one rule. The
block is byte-identical for every focus that carries a story, a child included, and depends
on no capture time, task, room or chat row. Each rule is pinned in both directions on a
fixture with three rooms besides Main and twenty rows.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from ouroboros import chat_chain, chronicle_store
from ouroboros import memory_inventory as mi
from ouroboros import memory_view as mv
from ouroboros.chronicle_store import ChronicleStore
from tests import _memory_inventory_shared as shared
from tests import _memory_view_synthetic as syn

MAIN = {"id": "turn0001", "chat_id": 1}
KID = {"id": "kid00001", "chat_id": 1, "delegation_role": "subagent"}
HELPER = {"kind": "helper", "route": "configured-light"}
OLD = "### Old memory retold by a helper before the update (not lived; "
WHOLE = OLD + "exact sources readable by id)"


def _snapshot(root, task=MAIN):
    return mv.capture_memory_view(root, task, mv.view_spec_for_task(task, root))


def _story(root, task=MAIN) -> str:
    return mv.render_story(_snapshot(root, task))


def _page(root, room, first, last, *, author=shared.MIND, text=None):
    from ouroboros.tools.chronicle import page_covers

    addresses = {pos: address for address, _row, pos in chat_chain.iter_rows(root)}
    covers = page_covers(root, room, from_addr=addresses[first], to_addr=addresses[last])["covers"]
    result = ChronicleStore(root).publish_page(room_id=room, text=text or f"Page {room} {first}-{last}.",
                                               covers=covers, author=author)
    assert result.ok, result
    return result.record["id"]


def _part(root, room, members, text="A part of my story."):
    store = ChronicleStore(root)
    result = store.publish_part(room_id=room, text=text, member_ids=members, author=shared.MIND,
                                expected_sequence=store.room_head(room))
    assert result.ok, result
    return result.record["id"]


def _headers(text):
    return [line for line in text.split("\n") if line.startswith("### ")]


def _fold_block_zero(root, rooms):
    _page(root, str(rooms["alpha"]), 2, 5)
    _page(root, "777", 4, 4)
    _page(root, "1", 0, 5)


def test_retellings_come_first_then_pages_of_all_rooms_in_publication_order(tmp_path):
    """The story closes the cached block B: a newly sealed page, whatever its room and period, joins the end
    and leaves every byte before it unchanged; a fold is a settled retelling and stands before the pages."""
    rooms = shared.world(tmp_path)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])
    # Published newest stream first: sequence and record time run against the stream.
    late = _page(tmp_path, beta, 14, 14)
    early = _page(tmp_path, "1", 10, 12)
    middle = _page(tmp_path, alpha, 13, 13)
    text = _story(tmp_path)
    headers = _headers(text)
    assert headers[0] == WHOLE
    assert [header.rsplit(" ", 1)[1] for header in headers[1:]] == [late, early, middle]
    assert headers[1].startswith(f"### Project Beta [chat_id={beta}] · ")
    assert headers[2].startswith("### Main · 2026-09-03 00:00Z → 2026-09-03 00:02Z · page ")
    whole = "#### legacy-b00-r1 — 2026-09-01 00:00Z → 2026-09-01 00:05Z — Main — 4 rows retold in 10 chars\n  Main talk."
    later = ("#### legacy-b01-r1 — 2026-09-02 00:00Z → 2026-09-02 00:03Z (block period) — Main — no row of this room in "
             "that period; retold in 15 chars\n  Main was quiet.")
    assert whole in text and text.index(whole) < text.index(later) < text.index(headers[1])
    assert "memory_read(node_id='legacy-" not in text  # whole: no pointer line repeats a record
    # A child reads the same story, byte for byte: no block is privileged for anyone.
    assert _story(tmp_path, KID) == text
    newest = _page(tmp_path, "777", 15, 15)
    grown = _story(tmp_path)
    assert grown.startswith(text.split("\n\nPages sealed by me")[0] + "\n\n### ")
    assert [header.rsplit(" ", 1)[1] for header in _headers(grown)[1:]] == [late, early, middle, newest]
    part = _part(tmp_path, beta, [late])  # its period is the latest of all, its place still before the pages
    assert [header.rsplit(" ", 1)[1] for header in _headers(_story(tmp_path))[1:]] == [part, early, middle, newest]


def test_a_pointers_period_is_its_rooms_own_rows_and_without_rows_the_marked_block_period(tmp_path):
    """A retold record names the period of its room's rows, not its block's; a room with no row in
    its block names the block's period, marked as such. The story (whole records, every focus) and
    the room page of a storyless focus (a nanny) say the same; under the floor (F3) the pointer line
    of a room names the same periods and sizes."""
    rooms = shared.world(tmp_path)
    alpha = rooms["alpha"]
    text = _story(tmp_path, KID)
    assert text == _story(tmp_path)
    # The transport's one row of block zero is at 00:04, Alpha's rows of block one end at 00:01.
    assert ("#### legacy-b00-r777 — 2026-09-01 00:04Z → 2026-09-01 00:04Z — Transport — 1 row retold in 17 chars\n"
            "  A transport line.") in text
    assert (f"#### legacy-b01-r{alpha} — 2026-09-02 00:00Z → 2026-09-02 00:01Z — Alpha — 2 rows retold in 13 chars\n"
            "  Alpha worked.") in text
    # Main's rows span the whole first block: the same minutes, and no mark.
    assert "#### legacy-b00-r1 — 2026-09-01 00:00Z → 2026-09-01 00:05Z — Main — 4 rows retold in 10 chars\n  Main talk." in text
    # Main has no row in the second block: that block's period, marked, and what its address holds.
    quiet = "2026-09-02 00:00Z → 2026-09-02 00:03Z (block period)"
    assert f"#### legacy-b01-r1 — {quiet} — Main — no row of this room in that period; retold in 15 chars\n  Main was quiet." in text
    assert "0 rows retold" not in text and text.count("(block period)") == 1
    # The floor's one line per room names the same facts: the pointer form of each record.
    snapshot = _snapshot(tmp_path)
    lines = mv.render_story(snapshot, mv.FloorLevel((("F3", ("1", "777", str(alpha))),))).split("\n")
    assert ("- Main; 2026-09-01 00:00Z → 2026-09-01 00:05Z; 2026-09-02 00:00Z → 2026-09-02 00:03Z (block period); 2 retold "
            "records in 25 chars: legacy-b00-r1, legacy-b01-r1; memory_read(node_id=<id>) reads each") in lines
    assert "- Transport; 2026-09-01 00:04Z → 2026-09-01 00:04Z; 1 retold record in 17 chars: legacy-b00-r777; memory_read(node_id=<id>) reads each" in lines
    # A nanny carries no story: its room page shows its room's retold records whole, under the same periods.
    nanny = {"id": "nan00001", "chat_id": 1, "delegation_role": "subagent",
             "configured_subagent": {"route": {"kind": "agent_session"}}}
    room = mv.render_room(_snapshot(tmp_path, nanny))
    assert f"#### legacy-b01-r1 — {quiet}\n  Main was quiet." in room
    assert "#### legacy-b00-r1 — 2026-09-01 00:00Z → 2026-09-01 00:05Z\n  Main talk." in room
    # A focus with a story never repeats on its room page what the story shows whole.
    for task in (MAIN, KID):
        assert "legacy-b0" not in mv.render_room(_snapshot(tmp_path, task)), task["id"]


def test_a_room_less_pointer_names_the_old_writers_count_and_length_never_zero_rows(tmp_path):
    """A record without rows of its room (a mixed era) says what its address holds — the old writer's
    message count and the retelling's length — instead of «0 rows retold»; with rows it names the rows."""
    import json

    rooms = shared.world(tmp_path, activate=False)
    path = tmp_path / "memory" / "dialogue_blocks.json"
    blocks = json.loads(path.read_text(encoding="utf-8"))
    blocks[1] = {"type": "era", "range": "2026-09-02 00:00 - 00:03", "message_count": 4,
                 "content": "A mixed era of four messages."}  # the same count: the ranges stay exact
    path.write_text(json.dumps(blocks), encoding="utf-8")
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    snapshot = _snapshot(tmp_path)
    lines = mv.render_story(snapshot).split("\n")
    era = [line for line in lines if "legacy-b01-rlegacy" in line]
    assert era == ["#### legacy-b01-rlegacy — 2026-09-02 00:00Z → 2026-09-02 00:03Z (block period) — Unknown provenance "
                   "[legacy mixed record] — 4 messages retold (the old writer's count) in 29 chars"]
    assert lines[lines.index(era[0]) + 1] == "  A mixed era of four messages."
    short = mv.render_story(snapshot, mv.FloorLevel((("F3", ("legacy",)),))).split("\n")
    assert ("- Unknown provenance [legacy mixed record]; 2026-09-02 00:00Z → 2026-09-02 00:03Z (block period); 1 retold "
            "record in 29 chars: legacy-b01-rlegacy; memory_read(node_id=<id>) reads each") in short
    assert ("#### legacy-b00-r1 — 2026-09-01 00:00Z → 2026-09-01 00:05Z — Main — 4 rows retold in 10 chars"
            ) in lines  # rows of its room: the rows, not the old count
    assert f"legacy-b01-r{rooms['alpha']}" not in "\n".join(lines)


def test_a_part_shows_its_members_do_not_and_corrections_of_members_stand_under_it(tmp_path):
    shared.world(tmp_path)
    first, second = _page(tmp_path, "1", 10, 11), _page(tmp_path, "1", 12, 12)
    plain = _part(tmp_path, "1", [first, second])
    text = _story(tmp_path)
    assert f"part {plain}" in text and first not in text and second not in text
    assert "correction by me of" not in text  # no correction, no line
    store = ChronicleStore(tmp_path)
    fix = store.correct(first, "The first page, said right.", shared.MIND, expected_sequence=store.room_head("1"))
    assert fix.ok
    corrected = _story(tmp_path)
    assert f"- correction by me of {first}:\n  The first page, said right." in corrected
    assert corrected.count("correction by me of") == 1 and second not in corrected  # no cascade
    # The map names the printed correction by its own record and the member as of it, never its words.
    from ouroboros.memory_form_facts import memory_composition
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    snapshot, ident = _snapshot(tmp_path), fix.record["id"]

    def changes(view, level=mv.FULL_VIEW):
        parts = memory_composition(view, level)["blocks"]["story"]["parts"]
        return [c for p in parts if p["kind"] == "story_record" and p["sources"][0]["id"] == plain for c in p.get("changes", ())]
    whole = changes(snapshot)
    assert [(c["kind"], c["id"], c["target"]) for c in whole] == [("correction", ident, first)]
    assert whole[0]["read"]["arguments"] == {"node_id": ident, "revision": ident}
    assert whole[0]["target_read"]["arguments"] == {"node_id": first, "revision": ident}
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader")
    assert "The first page, said right." in _memory_read(ctx, **whole[0]["target_read"]["arguments"])
    assert "TOOL_ARG_ERROR" not in _memory_read(ctx, **whole[0]["read"]["arguments"])
    assert "said right" not in json.dumps(whole)
    assert changes(snapshot, mv.FloorLevel((("F5", (plain,)),))) == []  # the address form prints no correction
    old = json.loads(mv.snapshot_json(snapshot))
    next(e for e in old["story"] if e["id"] == plain)["fixes"][0].pop("id")  # a capture from before change ids
    gap = changes(mv.snapshot_from_json(json.dumps(old)))[0]
    assert gap["read_gap"] and "read" not in gap and gap["target_navigation"]["arguments"] == {"node_id": first}


def test_a_correction_of_a_page_folded_twice_stands_under_the_surviving_part(tmp_path):
    """Regression: a correction reaches through nested parts. page -> part -> part, then the
    page is corrected: the outer part shows it; the inner part (folded) does not appear."""
    shared.world(tmp_path)
    page = _page(tmp_path, "1", 10, 11)
    inner = _part(tmp_path, "1", [page])
    outer = _part(tmp_path, "1", [inner], text="An older part of my story.")
    assert "correction by me of" not in _story(tmp_path)
    store = ChronicleStore(tmp_path)
    assert store.correct(page, "The page, said right.", shared.MIND, expected_sequence=store.room_head("1")).ok
    text = _story(tmp_path)
    assert f"part {outer}" in text and f"part {inner}" not in text
    assert f"- correction by me of {page}:\n  The page, said right." in text and text.count("correction by me of") == 1


def test_the_one_folded_rule_removes_a_pointer_only_when_every_row_is_sealed_and_counts_the_block(tmp_path):
    rooms = shared.world(tmp_path)
    before = _story(tmp_path)
    assert "folded 0 of 2 blocks" in before and "#### legacy-b00-r777 — " in before
    _page(tmp_path, str(rooms["alpha"]), 2, 5)
    _page(tmp_path, "1", 0, 1)  # Main's rows of block zero are 0, 1, 4 and 5: a partial page folds nothing
    partial = _story(tmp_path)
    assert "#### legacy-b00-r1 — " in partial and "folded 0 of 2 blocks" in partial
    assert f"legacy-b00-r{rooms['alpha']}" not in partial and "Alpha began." not in partial
    _page(tmp_path, "1", 4, 5)
    _page(tmp_path, "777", 4, 4)
    folded = _story(tmp_path)
    assert "legacy-b00-" not in folded and "folded 1 of 2 blocks" in folded
    # A record without rows folds only through a part, and the part then tells that period.
    assert "#### legacy-b01-r1 — " in folded and "  Main was quiet." in folded
    part = _part(tmp_path, "1", ["legacy-b01-r1"], text="Main was quiet that day.")
    assert "legacy-b01-r1 — " not in _story(tmp_path) and f"part {part}" in _story(tmp_path)
    assert "Main was quiet." not in _story(tmp_path) and "Main was quiet that day." in _story(tmp_path)


def test_the_story_always_ends_with_the_pages_line_and_the_progress_line_only_while_folding(tmp_path):
    """The story's last line is permanent: my pages (and the date I last sealed one), a helper's drafts,
    the parts — zeros say zeros, a helper's draft is not mine, a page folded into a part still counts.
    The folding progress is a separate line that leaves when the old memory is all folded."""
    rooms = shared.world(tmp_path)
    lines = _story(tmp_path).split("\n")
    assert lines[-2] == "Pages sealed by me: 0; drafted by a helper: 0; parts: 0." and lines[-3] == ""
    assert lines[-1].startswith("Story status: the helper retelling is folded 0 of 2 blocks; 6 retold records are still open "
                                "(12 rows,") and "helper route " in lines[-1] and "pages sealed" not in lines[-1]
    _page(tmp_path, str(rooms["alpha"]), 6, 7, author=HELPER)
    assert _story(tmp_path).split("\n")[-2] == "Pages sealed by me: 0; drafted by a helper: 1; parts: 0."
    _fold_block_zero(tmp_path, rooms)
    _page(tmp_path, str(rooms["beta"]), 8, 9)
    _part(tmp_path, "1", ["legacy-b01-r1"])
    _part(tmp_path, "1", [_page(tmp_path, "1", 10, 11)])
    done = _story(tmp_path)
    assert "Story status:" not in done and "Old memory retold" not in done  # the visible end of the transition
    store = ChronicleStore(tmp_path)
    latest = max(str(record["ts"])[:10] for record in store.records(kinds=("page",)) if record["author"]["kind"] == "mind")
    assert done.split("\n")[-1] == f"Pages sealed by me: 5 (latest {latest}); drafted by a helper: 1; parts: 2."
    # All folded through parts alone: no page yet, and the line says so instead of falling silent.
    quiet = tmp_path / "quiet"
    quiet.mkdir()
    quiet_rooms = shared.world(quiet)
    for unit in ("b00-r1", f"b00-r{quiet_rooms['alpha']}", "b00-r777", "b01-r1", f"b01-r{quiet_rooms['alpha']}",
                 f"b01-r{quiet_rooms['beta']}"):
        _part(quiet, unit.split("-r")[1], [f"legacy-{unit}"])
    assert "Story status:" not in _story(quiet)
    assert _story(quiet).split("\n")[-1] == "Pages sealed by me: 0; drafted by a helper: 0; parts: 6."
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    shared.world(fresh, legacy=False)
    assert _story(fresh).split("\n")[-3:] == [mv._STORY_INTRO, "", "Pages sealed by me: 0; drafted by a helper: 0; parts: 0."]
    assert "Story status:" not in _story(fresh) and "No page or part is sealed yet." not in _story(fresh)


def test_a_helper_refusal_receipt_is_one_line_after_the_status_and_absent_without_one(tmp_path):
    from ouroboros.memory_form_facts import ordinary_composition
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    rooms = shared.world(tmp_path)
    assert "A helper could not fold" not in _story(tmp_path)
    unit = f"legacy-b01-r{rooms['beta']}"
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="fallback-helper")
    ref = chat_chain.retain_memory_source(ctx, "memory_fallback_response", b"Retained helper response.")
    path = ref["read"]["arguments"]["path"]
    receipt = {"input_sha256": "e" * 64, "kind": "context_overflow", "at": "2026-10-03T00:00:00+00:00",
               "response_ref": ref}
    assert ChronicleStore(tmp_path).publish([], scan_state={"fallback_refusals": {unit: receipt}}).ok
    lines = _story(tmp_path).split("\n")
    refusal = [line for line in lines if line.startswith("A helper could not fold")]
    assert refusal == ["A helper could not fold: Beta; 2026-09-02 00:02Z → 2026-09-02 00:03Z; context_overflow; "
                       f"its answer: read_file(root='runtime_data', path='{path}')"]
    assert lines.index(refusal[0]) == next(i for i, line in enumerate(lines) if line.startswith("Story status:")) + 1
    def mapped(snapshot):
        parts = ordinary_composition(snapshot)["blocks"]["story"]["parts"]
        return next(p["sources"][0] for p in parts if p["kind"] == "refusal")
    snapshot = _snapshot(tmp_path)
    source = mapped(snapshot)
    assert source["retold_record"]["read"]["arguments"] == {"node_id": unit, "revision": unit}
    assert source["answer"]["read"]["tool"] == "memory_read"
    fork = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "fork", budget_drive_root=tmp_path, task_id="reader")
    assert not (fork.drive_root / path).exists()
    assert "Retained helper response." in _memory_read(fork, **source["answer"]["read"]["arguments"])
    old = json.loads(mv.snapshot_json(snapshot))
    retained = old["fallback_refusals"][0].pop("source_ref")
    for fields in ({}, {"source_ref": {k: v for k, v in retained.items() if k != "task_id"}}):
        old["fallback_refusals"][0].update(fields)
        legacy = mapped(mv.snapshot_from_json(json.dumps(old)))["answer"]
        assert legacy["canonical_path"] == path and legacy["read_gap"] and "read" not in legacy
    # A receipt without a readable answer says so; the retelling's own id is not the helper's answer.
    bare = {**receipt, "response_ref": {}}
    assert ChronicleStore(tmp_path).publish([], scan_state={"fallback_refusals": {unit: bare}}).ok
    refusal = [line for line in _story(tmp_path).split("\n") if line.startswith("A helper could not fold")]
    assert refusal == ["A helper could not fold: Beta; 2026-09-02 00:02Z → 2026-09-02 00:03Z; context_overflow; "
                       "its answer was not retained"]
    answer = mapped(_snapshot(tmp_path))["answer"]
    assert answer.get("read_gap") and "read" not in answer


def test_drafts_rejections_corrections_and_indented_texts(tmp_path):
    shared.world(tmp_path)
    store = ChronicleStore(tmp_path)
    draft = _page(tmp_path, "1", 10, 10, author=HELPER, text="A helper's page.\n## Not a section")
    text = _story(tmp_path)
    assert "(draft by a helper (Light), not yet accepted or rejected by me)" in text
    assert "  A helper's page.\n  ## Not a section" in text and "\n## Not a section" not in text
    assert store.decide(draft, False, shared.MIND, "wrong reading").ok
    assert draft not in _story(tmp_path)  # a rejected draft does not act
    accepted = _page(tmp_path, "1", 10, 10, author=HELPER, text="A better helper page.")
    assert store.decide(accepted, True, shared.MIND, "right").ok
    assert "(drafted by a helper (Light), accepted by me)" in _story(tmp_path)
    mine = _page(tmp_path, "1", 11, 12, text="My own page.")
    result = store.correct(mine, "My own page, corrected.", shared.MIND, expected_sequence=store.room_head("1"))
    captured = _snapshot(tmp_path)
    text = _story(tmp_path)
    # The correction stands under the page's own words, signed and dated; nothing is replaced or re-announced.
    signed = f"  My own page.\n\n  [correction {result.record['id']} by mind (root, task t1), {result.record['ts'][:10]}]\n  My own page, corrected."
    assert signed in text and "corrected by me" not in text
    assert text.count("(draft by a helper") == 0
    # A delegated child's draft is signed by the child, not by Light.
    child = {"kind": "helper", "task_id": "kid00001", "route": {}, "focus": {"role": "child", "task_id": "kid00001"}}
    _page(tmp_path, "1", 19, 19, author=child, text="A child's page.")
    text = _story(tmp_path)
    assert "(draft by a helper (child, task kid00001), not yet accepted or rejected by me)" in text
    assert text.count("(draft by a helper") == 1 and "(draft by a helper (Light)" not in text

    from ouroboros.memory_form_facts import ordinary_composition
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    assert store.correct(mine, "Words added after capture.", shared.MIND, expected_revision=result.record["id"],
                         expected_sequence=store.room_head("1")).ok
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader")
    parts = ordinary_composition(mv.snapshot_from_json(mv.snapshot_json(captured)))["blocks"]["story"]["parts"]
    source = next(s for part in parts for s in part.get("sources", ()) if s.get("id") == mine)
    args = source["read"]["arguments"]
    assert args == {"node_id": mine, "revision": result.record["id"]}
    document = _memory_read(ctx, **args)
    assert "My own page, corrected." in document and "Words added after capture." not in document
    assert "Words added after capture." in _memory_read(ctx, node_id=mine)


def test_the_story_is_byte_identical_for_every_integrator_and_changes_only_with_the_chronicle(tmp_path, monkeypatch):
    rooms = shared.world(tmp_path)
    _page(tmp_path, str(rooms["alpha"]), 13, 13)
    tasks = [MAIN, {"id": "rootA001", "chat_id": rooms["alpha"]}, {"id": "rootB001", "chat_id": rooms["beta"]},
             {"id": "wake0001", "chat_id": 1, "metadata": {"usage_category": "consciousness"}},
             {"id": "pres0001", "chat_id": 555, "metadata": {"presence": {"binding_id": "b"}}},
             {"id": "kid00001", "chat_id": 1, "delegation_role": "subagent"}]
    clock = iter(f"2026-10-0{n}T00:00:00+00:00" for n in range(1, 9))
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: next(clock))
    stories = {task["id"]: _story(tmp_path, task) for task in tasks}
    assert len(set(stories.values())) == 1, stories.keys()  # a child reads the same bytes: no block is privileged
    story = stories["turn0001"]
    assert "  Main talk." in story and "  Alpha worked." in story and "memory_read(node_id='legacy-" not in story
    assert story == _story(tmp_path, {**KID, "id": "kid00002", "chat_id": rooms["beta"]})
    assert '{"' not in story and " ago" not in story and "captured" not in story.lower()
    assert not [line for line in story.split("\n") if re.match(r"\s*\d+[.)] ", line)]  # no ordinals
    assert "turn0001" not in story and "rootA001" not in story
    shared.append(tmp_path / "logs" / "chat.jsonl", shared.msg("2026-09-04T00:00:00+00:00", "a new word"))
    (tmp_path / "memory" / "knowledge").mkdir(parents=True, exist_ok=True)
    (tmp_path / "memory" / "knowledge" / "topic.md").write_text("a knowledge note", encoding="utf-8")
    assert _story(tmp_path) == story  # a chat row or a knowledge note is not the story
    _page(tmp_path, str(rooms["beta"]), 14, 14)
    assert _story(tmp_path) != story  # a new page is
    nanny = {"id": "nan00001", "chat_id": 1, "delegation_role": "subagent",
             "configured_subagent": {"route": {"kind": "agent_session"}}}
    assert _story(tmp_path, nanny) == ""


def test_every_story_reads_every_unfolded_retold_record_whole_and_no_block_is_privileged(tmp_path):
    """Every unfolded record of the old retelling is whole in the story of Main, a root, consciousness,
    Presence and a child, whatever its block: the first block has no entitlement of its own and a later
    one is not a pointer by number. The room page never repeats what the story shows whole; a nanny has no
    story and reads its own room's retold records on its room page. Only the floor (F3) or my selection of an
    account turns a retold record into an address."""
    rooms = shared.world(tmp_path)
    alpha = rooms["alpha"]
    first = (f"#### legacy-b00-r{alpha} — 2026-09-01 00:02Z → 2026-09-01 00:05Z — Alpha — 3 rows retold in 12 chars\n"
             "  Alpha began.")
    later = (f"#### legacy-b01-r{alpha} — 2026-09-02 00:00Z → 2026-09-02 00:01Z — Alpha — 2 rows retold in 13 chars\n"
             "  Alpha worked.")
    root = {"id": "rootA001", "chat_id": alpha}
    for task in (MAIN, root, {"id": "wake0001", "chat_id": 1, "metadata": {"usage_category": "consciousness"}},
                 {"id": "pres0001", "chat_id": 555, "metadata": {"presence": {"binding_id": "b"}}}, KID):
        text = _story(tmp_path, task)
        assert first in text and later in text and "  Beta asked." in text, task["id"]
        assert "memory_read(node_id='legacy-" not in text, task["id"]  # nothing retold is a pointer by its block
        assert text.index(first) < text.index(later), task["id"]
    nanny = {"id": "nan00001", "chat_id": 1, "delegation_role": "subagent",
             "configured_subagent": {"route": {"kind": "agent_session"}}}
    assert _story(tmp_path, nanny) == "" and "Alpha began." not in mv.render_room(_snapshot(tmp_path, nanny))
    assert "  Main talk." in mv.render_room(_snapshot(tmp_path, nanny))  # its own room, on its room page
    for task in (root, {**KID, "id": "kid00003", "chat_id": alpha}):
        room = mv.render_room(_snapshot(tmp_path, task))
        assert "Alpha began." not in room and "Alpha worked." not in room, task["id"]  # whole in the story already
    # The floor, not the block number, makes a room's records one line; the horizon stays in it.
    level = mv.FloorLevel((("F3", (str(alpha),)),))
    short = _story(tmp_path).replace(first, "").replace(later, "")
    taken = mv.render_story(_snapshot(tmp_path), level)
    assert "Alpha began." not in taken and "Alpha worked." not in taken and "  Main talk." in taken
    assert (f"- Alpha; 2026-09-01 00:02Z → 2026-09-02 00:01Z; 2 retold records in 25 chars: legacy-b00-r{alpha}, "
            f"legacy-b01-r{alpha}; memory_read(node_id=<id>) reads each") in taken.split("\n")
    assert short != taken  # the room's line stands where its records stood


def test_an_import_not_completed_names_its_reason_and_the_untouched_old_file(tmp_path, monkeypatch):
    shared.world(tmp_path, activate=False)
    monkeypatch.setattr(ChronicleStore, "ensure_activated",
                        lambda self, **kw: {"kind": "import_pending", "reason": "legacy_memory_lock_busy"})
    text = _story(tmp_path)
    assert text.split("\n")[0] == "## My story — unavailable now (legacy_memory_lock_busy)"
    assert "read_file(root='runtime_data', path='memory/dialogue_blocks.json')" in text


def test_gaps_unknown_ranges_and_the_flat_file_are_pointers_with_honest_periods(tmp_path):
    shared.world(tmp_path, cursor=False, flat="The flat old summary.")
    lines = _story(tmp_path).split("\n")
    gap = [line for line in lines if line.startswith("- memory gap: ")]
    assert len(gap) == 1 and gap[0].startswith(
        "- memory gap: Unknown provenance [legacy mixed record]; period known from the retelling text only; "
        "the old cursor file is missing while legacy blocks exist; memory_read(node_id='legacy-cursor-gap-")
    # Rows not established: the old writer's own count, then the length; the flat file has only its length.
    assert ("#### legacy-b00-r1 — 2026-09-01 00:00 - 00:05 (block period) — Main — 4 messages retold (the old "
            "writer's count) in 10 chars") in lines
    assert _story(tmp_path, KID) == _story(tmp_path)
    assert any(line.startswith("#### legacy-flat-") and line.endswith(
        " — period known from the retelling text only — Unknown provenance [legacy mixed record] — retold in 21 chars")
        for line in lines) and "  The flat old summary." in lines
    short = mv.render_story(_snapshot(tmp_path), mv.FloorLevel((("F3", ("1", "legacy")),))).split("\n")
    assert ("- Main; 2026-09-01 00:00 - 00:05 (block period); 2026-09-02 00:00 - 00:03 (block period); 2 retold records "
            "in 25 chars: legacy-b00-r1, legacy-b01-r1; memory_read(node_id=<id>) reads each") in short
    assert any(line.startswith("- Unknown provenance [legacy mixed record]; period known from the retelling text "
                               "only; 1 retold record in 21 chars: legacy-flat-") for line in short)


def test_a_pages_verified_quotes_stand_under_its_text_and_a_page_without_quotes_shows_none(tmp_path):
    """Regression: a helper writes people's words only
    through its quotes, so the story shows each verified quote under the page's text and the
    floor measures it with the page; a page without quotes renders as before."""
    from ouroboros.chronicle_import import row_lineage
    from ouroboros.tools.chronicle import _quote_resolver, page_covers

    shared.world(tmp_path)
    plain = _page(tmp_path, "1", 10, 10, author=HELPER, text="The room started.")
    addresses = {pos: address for address, _row, pos in chat_chain.iter_rows(tmp_path)}
    covers = page_covers(tmp_path, "1", from_addr=addresses[11], to_addr=addresses[11])["covers"]
    quote = {"address": chat_chain.format_address(addresses[11]), "text": "next please", "speaker": "human"}
    result = ChronicleStore(tmp_path).publish_page(room_id="1", text="The owner asked to go on.", covers=covers,
                                                   author=HELPER, quotes=[quote],
                                                   quote_resolver=_quote_resolver(tmp_path, row_lineage(tmp_path)))
    assert result.ok, result
    text = _story(tmp_path)
    block = text.split(f"page {result.record['id']}", 1)[1]
    assert block.split("\n")[1:3] == ["  The owner asked to go on.", f"- quote (human, {quote['address']}): next please"]
    plain_block = text.split(f"page {plain}", 1)[1].split("### ", 1)[0]
    assert "The room started." in plain_block and "- quote (" not in plain_block


def test_a_view_without_the_story_reads_its_own_rooms_pages_alone(tmp_path, monkeypatch):
    """A view that prints no story (a nanny's) takes its room's pages and parts from that room's records: the
    entries the whole story gives the room, and no other room's page read."""
    rooms = shared.world(tmp_path)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])
    _page(tmp_path, alpha, 13, 13, text="Alpha's page.")
    _part(tmp_path, "1", [_page(tmp_path, "1", 10, 11, text="Main's page."), _page(tmp_path, "1", 12, 12)])
    _page(tmp_path, beta, 14, 14, text="Beta's page.")
    store, label = ChronicleStore(tmp_path), mv.room_labeler(tmp_path)
    units = {unit.record_id: unit for unit in mi.legacy_units(store, tmp_path)}
    whole = mv._story_pages(store, label, units)
    parsed, real = [], json.loads
    monkeypatch.setattr(chronicle_store, "json", SimpleNamespace(dumps=json.dumps,
                                                                 loads=lambda text: parsed.append(text) or real(text)))
    for room, others in (("1", ("Alpha's page.", "Beta's page.")), (alpha, ("Main's page.", "Beta's page."))):
        parsed.clear()
        own = mv._story_pages(store, label, units, room)
        assert own == [entry for entry in whole if entry["kind"] == "account" or entry["room_id"] == room] and own
        assert not [text for text in parsed if any(other in text for other in others)]


@pytest.mark.parametrize("quotes,fixes,steps,error,match", [
    ([None], [{}], (), AttributeError, "has no attribute 'get'"),
    ([None], [], (), AttributeError, "has no attribute 'get'"),
    ([], [{}], (), KeyError, "kind"),
    ([None], [{}], ("F7",), KeyError, "kind"),
    ([None], [], ("F7",), None, ""),
    ([None], [{}], ("F5l",), KeyError, "kind"),
    ([None], [], ("F5", "F7"), AttributeError, "has no attribute 'get'"),
])
def test_saved_story_quotes_and_fixes_are_read_in_form_order(quotes, fixes, steps, error, match):
    from ouroboros.memory_form_facts import holding_room

    page, = syn.placed_pages(1, 100)
    page.update(quotes=quotes, fixes=fixes)
    snapshot = mv.snapshot_from_json(mv.snapshot_json(syn.snapshot(story=[page])))
    ident = page["id"]
    level = mv.FloorLevel(tuple((step, (f"quote:{ident}:0" if step == "F7" else ident,)) for step in steps))
    if error is None:
        story = mv.render_story(snapshot, level)
        assert ident in story and "- quote (" not in story
        assert holding_room(snapshot, level)["tokens"]["pages without part"] > 0
        assert mv.story_chars(snapshot, level) == mv.json_chars(story)
        # The no-quote run may be cached, but revealing the broken quote must fail on every attempt.
        for _ in range(2):
            with pytest.raises(AttributeError, match="has no attribute 'get'"):
                mv.story_chars(snapshot)
            assert mv.story_chars(snapshot, level) == mv.json_chars(story)
    else:
        for read in (mv.render_story, mv.story_chars, holding_room):
            with pytest.raises(error, match=match):
                read(snapshot, level)


def test_a_grouped_story_record_without_kind_still_fails_without_told_members():
    page, = syn.placed_pages(1, 100)
    del page["kind"]
    snapshot = syn.snapshot(story=[page])
    level = mv.FloorLevel((("F5", (page["id"],)), ("F5a", ("story",))))
    for read in (mv.render_story, mv.story_chars):
        with pytest.raises(KeyError, match="kind"):
            read(snapshot, level)


def test_a_whole_story_record_reads_its_body_before_quotes_and_fixes():
    from ouroboros.memory_form_facts import holding_room
    from ouroboros.memory_floor import story_measure

    page, = syn.placed_pages(1, 100)
    del page["text"]
    page.update(quotes=[None], fixes=[{}])
    snapshot = syn.snapshot(story=[page])
    for read in (mv.render_story, mv.story_chars, holding_room):
        with pytest.raises(KeyError) as exc:
            read(snapshot, mv.FULL_VIEW)
        assert exc.value.args == ("text",), read.__name__
    with pytest.raises(KeyError) as exc:
        story_measure(snapshot.story)
    assert exc.value.args == ("text",)


@pytest.mark.parametrize("field,broken,match", [
    ("quotes", [None], "has no attribute 'get'"),
    ("text", None, "has no attribute 'strip'"),
])
def test_floor_listing_keeps_quote_and_lead_predicate_order(field, broken, match):
    from ouroboros.memory_forms import list_elements

    page, = syn.placed_pages(1, 100)
    if field == "quotes":
        del page["text"]  # F7 inspects the quote before either listing asks for the body.
    else:
        page["told_by"] = "a-teller"  # F5l checks the text before this exclusion.
    page[field] = broken
    with pytest.raises(AttributeError, match=match):
        list_elements(syn.snapshot(story=[page]))


def test_unfolded_pages_price_each_full_record_including_quotes_omitted_by_the_fit(monkeypatch):
    from ouroboros import memory_floor as mf

    page, = syn.placed_pages(1, 100)
    quoted = syn.said(0, "human", "Measure this quote exactly.")
    page.update(text='A path \\ and a "quote".\nA second line.',
                quotes=[{"speaker": "human", "address": quoted["address"], "text": quoted["line"]}])
    # At 1 mod 4, rounding each record separately differs from rounding their combined escaped length.
    page["text"] += "x" * ((1 - mv.json_chars("\n".join(mv._page_lines(page)))) % 4)
    sibling = dict(page, id="page-001", quotes=[dict(page["quotes"][0])])
    snapshot = syn.snapshot(story=[page, sibling])
    full = ["\n".join(mv._page_lines(entry)) for entry in snapshot.story]
    tokens = sum(mf.view_tokens(text) for text in full)
    assert tokens != mf.tokens_of(sum(map(mv.json_chars, full)))
    level = mv.FloorLevel((("F7", (f"quote:{page['id']}:0",)),))
    assert mv.story_chars(snapshot, level) < mv.story_chars(syn.snapshot(story=[page, sibling]))

    escape, scanned = mv.json_chars, []

    def count_escape(text):
        scanned.append(text)
        return escape(text)

    monkeypatch.setattr(mv, "json_chars", count_escape)
    expected = {"pages": 2, "tokens": tokens, "rooms": [["Main", tokens, 2]]}
    assert mf.unfolded_pages(snapshot) == expected
    assert scanned == [mv.page_quote_lines(page)[0]]
    scanned.clear()
    assert mf.unfolded_pages(snapshot) == expected
    assert not scanned


def test_story_prices_reuse_two_forms_when_fit_alternates_a_real_f7_quote(monkeypatch):
    from ouroboros import memory_view_parts as parts

    plain, quoted = syn.placed_pages(2, 100)
    row = syn.said(0, "human", 'Keep "this".\nЯ сказал: \\')
    quoted["quotes"] = [{"speaker": "human", "address": row["address"], "text": row["line"]}]
    snapshot = syn.snapshot(story=[plain, quoted])
    quote_id, = mv.story_quote_rows(snapshot)
    full, f7 = mv.FULL_VIEW, mv.FloorLevel((("F7", (quote_id,)),))
    f7_with_room = mv.FloorLevel((("F7", (quote_id, row["address"])),))
    third = mv.FloorLevel((("F5", (plain["id"],)),))
    before = mv.snapshot_json(snapshot)
    expected = {level: mv.json_chars(mv.render_story(snapshot, level)) for level in (full, f7, third)}
    assert expected[full] > expected[f7]
    assert mv.json_chars(mv.render_story(snapshot, f7_with_room)) == expected[f7]
    other = syn.snapshot(story=[dict(plain, text="A different capture."), quoted])
    other_expected = mv.json_chars(mv.render_story(other, full))
    assert other_expected != expected[full]

    walked, runs, page_quotes = [], mv._story_runs, parts.page_quotes

    def walk(view, gone, put):
        walked.append(gone)
        return runs(view, gone, put)

    def nonempty_page_quotes(entry, *args, **kwargs):
        assert entry.get("quotes"), "no quote walk for a plain record"
        return page_quotes(entry, *args, **kwargs)

    monkeypatch.setattr(mv, "_story_runs", walk)
    monkeypatch.setattr(parts, "page_quotes", nonempty_page_quotes)
    for level in (full, f7, full, f7_with_room, full, third, full, f7):
        assert mv.story_chars(snapshot, level) == expected[f7 if level == f7_with_room else level]
    # The third form displaced the less recent F7 total, not the just-used full total.
    assert walked == [{}, {"F7": (quote_id,)}, {"F5": (plain["id"],)}, {"F7": (quote_id,)}]
    assert mv.snapshot_json(snapshot) == before
    assert mv.story_chars(other, full) == other_expected
    assert len(walked) == 5


def test_story_measure_matches_rendered_prices_without_reformatting_cold_pages(monkeypatch):
    from ouroboros import memory_floor as mf, memory_view_legacy as legacy

    pages = syn.placed_pages(2, 100)
    for page in pages:
        page.update(text='Я saw a \\ and a "quote".\nNext line.',
                    quotes=[{"speaker": "human", "address": "row:quote", "text": "Name it\nagain."}],
                    fixes=[{"kind": "correction", "target": "older", "text": 'Keep "both" lines.'}])
        # Give both pages escaped lengths 1 mod 4: rounding once for their sum gives a different price.
        page["text"] += "x" * ((1 - mv.json_chars("\n".join(mv._page_lines(page)))) % 4)
    part = dict(pages[0], kind="part", id="part-001")
    telling = dict(pages[0], kind="telling", id="telling-001", holds={"records": 1})
    account = dict(pages[0], kind="account", id="account-001", selection="chosen-001")
    told = dict(pages[0], id="held-001", told_by=account["id"])
    del told["text"]  # Only the account's aggregate, not the held record's own display, is read.
    old = dict(pages[0], kind="legacy", id="legacy-001", text='Old "words".\nStill here. \\')
    gap = dict(old, id="legacy-gap", gap="source unreadable")
    address = dict(old, id="legacy-address", text="", transfer=True, provenance="Imported from its author")
    retellings = [old, gap, address]
    ordinary = [*pages, part, telling]
    story = [*retellings, *ordinary, account, told]

    snapshot = syn.snapshot(story=story)
    snapshot.legacy_blocks.update(accounts=1, accounts_shown=1, tellings=1)
    rendered = mv.render_story(snapshot)
    assert "1 story records told through this account" in rendered
    assert all(f"memory_read(node_id='{entry['id']}')" in rendered for entry in (gap, address))
    drawn = {entry["id"]: mf.view_tokens("\n".join(mv._page_lines(entry))) for entry in [*ordinary, account]}
    drawn.update({entry["id"]: mf.view_tokens(legacy.retold_record(entry)) for entry in retellings})
    assert {entry["id"]: mf.drawn_tokens(entry) for entry in story} == {**drawn, told["id"]: 0}
    page_tokens = sum(drawn[page["id"]] for page in pages)

    formatted, page_lines = [], mv._page_lines

    def count_format(entry, *args, **kwargs):
        if entry["kind"] != "account":
            formatted.append(entry["id"])
        return page_lines(entry, *args, **kwargs)

    retold, retold_record = [], legacy.retold_record

    def count_retold(entry):
        retold.append(entry["id"])
        return retold_record(entry)

    monkeypatch.setattr(mv, "_page_lines", count_format)
    monkeypatch.setattr(legacy, "retold_record", count_retold)
    assert mf.story_measure(iter(story), snapshot.legacy_blocks) == {
        "tokens": mf.view_tokens(rendered), "drawn": drawn,
        "unfolded": {"pages": 2, "tokens": page_tokens, "rooms": [["Main", page_tokens, 2]]},
    }
    assert formatted == [entry["id"] for entry in ordinary]
    assert retold == [entry["id"] for entry in retellings]
