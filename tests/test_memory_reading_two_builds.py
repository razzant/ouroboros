"""What one context build showed and what its work read is still credited on the next build of the same work.

Two consecutive builds by the real builder (``context._capture_context_core`` and ``context._build_context_fit_plan``):
the capture identity the reading record keys its guards on is the plan's own ``core_sha256`` as the builder computes it
over the core with its held view, never a value a test set. One capture is credited once however many requests carry
it; a second capture is credited too, beside what the first left; and a write on the next build stands over what both
showed and what the work read between them. Both directions: a work that was shown and read nothing takes nothing.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

from ouroboros import chat_chain, memory_reading as reading
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.tools.chronicle import _chronicle_write, publish_covered_page
from ouroboros.tools.registry import ToolContext
from tests import _memory_inventory_shared as shared
from tests.test_memory_reading_follows_delivery import _append, read
from tests.test_memory_view_room import _addr, _ts

TASK = {"type": "task", "text": "hi", "id": "tmain", "chat_id": 1}


def test_two_real_builds_credit_each_capture_once_and_a_write_on_the_next_uses_both(tmp_path, monkeypatch):
    from ouroboros import context, memory_view_conversation_forms as forms
    from tests._memory_view_context import world

    env, memory, rooms = world(tmp_path)
    root, alpha = memory.drive_root, str(rooms["alpha"])
    store = ChronicleStore(root)
    store.ensure_activated()
    first = shared.msg(_ts(40), "the crates are counted", chat_id=1)
    reply = shared.msg(_ts(41), "noted: forty crates", chat_id=1, direction="out", task_id="told0001", root_task_id="told0001")
    _append(root, first, reply)
    far_a = shared.msg(_ts(42), "alpha: the export is slow", chat_id=int(alpha))
    far_b = shared.msg(_ts(43), "alpha: it is fast again", chat_id=int(alpha))
    _append(root, far_a, far_b)
    held = publish_covered_page(root, store, shared.MIND, alpha, "Alpha's export was slow and recovered.",
                                {"from": _addr(far_a), "to": _addr(far_b)})[0]
    assert held.ok, held
    page = held.record["id"]

    def build():
        core = context._capture_context_core(env, memory, dict(TASK), None, None)
        evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=10_000_000)
        return context._build_context_fit_plan(env, core, dict(TASK), preferred_mode="max", tool_schemas=None,
                                               route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))

    usage: dict = {}
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="tmain", current_chat_id=1)
    ctx._accumulated_usage = usage
    ctx.active_context_mode = "max"
    drawn_calls, real_drawn = [], forms.drawn_whole
    monkeypatch.setattr(forms, "drawn_whole", lambda *a, **kw: drawn_calls.append(1) or real_drawn(*a, **kw))

    def accept(plan, extra=()):
        """One accepted request of ``plan``: its own messages as the builder made them, plus tool results."""
        ctx.context_fit_plan = plan
        reading.note_view(ctx, usage, [*plan.messages_for("max"), *extra])
        return copy.deepcopy(reading.record_of(ctx, usage))

    def positions(room):
        return {address["row_sha256"]: at for address, _row, at in chat_chain.iter_room_rows(root, room)}

    # --- the first build: what it showed is credited, under the builder's own identity -------------------------
    one = build()
    assert len(one.core_sha256) == 64 and int(one.core_sha256, 16) >= 0  # the builder's hash, nothing set here
    assert one.core.memory_view is not None and one.core.memory_view.active  # over the core with its held view
    seen = accept(one)
    assert seen["story_view"] == one.core_sha256
    main_spans = seen["rooms"]["1"]["spans"]
    first_positions = positions("1")
    first_sha = chat_chain.row_address(first)["row_sha256"]
    assert reading.inside(main_spans, first_positions[first_sha])  # Main's words, whole
    shown_revision = seen["revisions"][page]
    assert page in seen["nodes"] and shown_revision  # the story drew the page whole, at this revision
    # The same capture in a second request: nothing is credited a second time, and the other conversations'
    # words are not searched again.
    assert accept(one) == seen and len(drawn_calls) == 1
    # What the work reads between the builds: an exact read, credited when a request delivers its whole result.
    note = store.publish([{"kind": "note", "room_id": alpha, "text": "Alpha: watch the export.", "task_id": "other001",
                           "author": {**shared.MIND, "task_id": "other001"}}]).record["id"]
    assert note not in seen["nodes"]
    read(ctx, call_id="n1", node_id=note)
    between = copy.deepcopy(reading.record_of(ctx, usage))
    assert note in between["nodes"] and between["story_view"] == one.core_sha256

    # --- the world moves, and the second build is another capture --------------------------------------------
    assert store.correct(page, "The export was slow for an hour.", shared.MIND).ok
    later = shared.msg(_ts(44), "and two crates are missing", chat_id=1)
    _append(root, later)
    two = build()
    assert len(two.core_sha256) == 64 and two.core_sha256 != one.core_sha256
    after = accept(two)
    assert after["story_view"] == two.core_sha256 and len(drawn_calls) == 2  # the second capture is credited too
    assert after["revisions"][page] != shown_revision  # at the revision the second build drew, not the first's
    rows_now, alpha_positions = positions("1"), positions(alpha)
    later_sha = chat_chain.row_address(later)["row_sha256"]
    foreign = [alpha_positions[chat_chain.row_address(row)["row_sha256"]] for row in (far_a, far_b)]
    # Stream positions are shared by rooms: the next position after the first build's last Main row is Alpha's.
    assert max(first_positions.values()) + 1 == foreign[0] < foreign[1] < rows_now[later_sha]
    credited = after["rooms"]["1"]["spans"]
    assert reading.inside(credited, rows_now[later_sha])
    assert not any(reading.inside(credited, at) for at in foreign)
    assert all(any(lo <= a and b <= hi for lo, hi in credited) for a, b in main_spans)  # the first's stay
    assert note in after["nodes"] and page in after["nodes"]  # what was read between the builds is still read
    assert accept(two) == after and len(drawn_calls) == 2  # and this capture too is credited once

    # --- a write on the next build stands over what both builds showed and what was read ----------------------
    his = [chat_chain.format_address(address) for address, row, _at in chat_chain.iter_room_rows(root, "1") if row["direction"] == "in"]
    told = json.loads(_chronicle_write(ctx, kind="telling", text="The crates: forty counted, two missing; alpha's export.",
                                       over=[{"to": _addr(later)}, page, {"room_id": alpha, "note_ids": [note]}], told=his))
    assert told["ok"], told
    record = store.get(told["node_id"])
    taken = set(record["over"]["rooms"]["1"])
    # It takes exactly the rows of Main the two builds drew whole, no more and no fewer, and beside them, never as rows read,
    # the host's facts of works that ended; the rest it names unread.
    drawn = {sha for sha, at in rows_now.items() if any(lo <= at <= hi for lo, hi in credited)}
    assert drawn <= taken and len(taken - drawn) == record["over"]["through_gist"]["host_facts"]["count"]
    assert len(taken) < len(rows_now) and record["over"]["left"]["unread"]
    assert {first_sha, later_sha} <= taken  # a row of each build
    assert [ref["id"] for ref in record["over"]["tellings"]] == [page]
    assert record["over"]["tellings"][0]["revision"] == after["revisions"][page]  # frozen as the second build showed it
    assert record["over"]["rooms"][alpha] == ["note:" + note]
    assert store.decide(told["node_id"], False, shared.MIND, "to try the same as a work that saw nothing").ok
    # The other direction: the same call by a work that was shown and read nothing takes nothing.
    blind = ToolContext(repo_dir=root, drive_root=root, task_id="blind001", current_chat_id=1)
    refused = json.loads(_chronicle_write(blind, kind="telling", text="The crates.",
                                          over=[{"to": _addr(later)}, page, {"room_id": alpha, "note_ids": [note]}]))
    assert not refused["ok"] and refused["reason"] == "not_read", refused


def test_marks_released_and_set_while_a_build_captures_reach_the_next_build_and_each_capture_is_credited(tmp_path,
                                                                                                          monkeypatch):
    """Marks change in both directions while the first build's capture holds its state: one is released and another
    set. The first build's request carries the marks its capture read, the released one and not the new one; the next
    build, another capture, carries the new one and not the released one; the reading record credits each capture
    once, under the identity its own build computed (``core_sha256``)."""
    from ouroboros import context, memory_view as mv
    from tests._memory_view_context import world

    env, memory, _rooms = world(tmp_path)
    root = memory.drive_root
    store = ChronicleStore(root)
    store.ensure_activated()
    target, kept_text, set_text = {"kind": "task", "task_id": "tmain"}, "Mark kept: the crates.", "Mark set: the shelves."
    kept = store.mark(target, kept_text, shared.MIND, room_id="1")
    assert kept.ok, kept
    changed, capture_marks = [], mv._capture_marks

    def marks_held(chronicle, *args, **kwargs):  # inside the build's capture, its marks read: a writer changes them
        if not changed and chronicle._pinned() is not None:
            changed.append(ChronicleStore(root).release_mark(kept.record["id"], shared.MIND, "counted").ok)
            changed.append(ChronicleStore(root).mark(target, set_text, shared.MIND, room_id="1").ok)
        return capture_marks(chronicle, *args, **kwargs)

    def build():
        core = context._capture_context_core(env, memory, dict(TASK), None, None)
        evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=10_000_000)
        return context._build_context_fit_plan(env, core, dict(TASK), preferred_mode="max", tool_schemas=None,
                                               route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))

    usage: dict = {}
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="tmain", current_chat_id=1)
    ctx._accumulated_usage = usage
    ctx.active_context_mode = "max"

    def accept(plan):
        """One accepted request of ``plan``: what it sent, and the reading record after it."""
        ctx.context_fit_plan = plan
        sent = plan.messages_for("max")
        reading.note_view(ctx, usage, sent)
        return json.dumps(sent, ensure_ascii=False), copy.deepcopy(reading.record_of(ctx, usage))

    with monkeypatch.context() as capturing:
        capturing.setattr(mv, "_capture_marks", marks_held)
        one = build()
    assert changed == [True, True]
    sent, seen = accept(one)
    assert kept_text in sent and set_text not in sent and seen["story_view"] == one.core_sha256
    two = build()
    sent, after = accept(two)
    assert set_text in sent and kept_text not in sent and two.core_sha256 != one.core_sha256
    assert after["story_view"] == two.core_sha256 and accept(two)[1] == after  # credited once, as its own capture
