"""A start is refused only for what has no address. Where a small window cannot hold even the addresses of my human's
standing messages, they stand by count beside a reader that returns each of them: there alone, and never what this work
is governed by. Each start here is the one the host sends; no test calls a model or the network."""
from __future__ import annotations

import bisect
import dataclasses
import json
import re

import pytest

from ouroboros import context_fit as cf, memory_floor as mf, memory_reading as reading, memory_view as mv
from ouroboros.chat_chain import row_address
from ouroboros.chronicle_import import row_lineage
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_view_conversation_forms import drawn_whole
from ouroboros.tools.chronicle import _chronicle_write, _memory_read, _quote_resolver
from tests import _memory_inventory_shared as shared, _memory_scale_fixture as scale
from tests.test_chronicle_telling import ctx_for, sha, whole
from tests.test_context_fit_walk_equality import _core, _env, resolver
from tests.test_memory_reading_follows_delivery import read
from tests.test_memory_view_room import _addr, _view, MAIN_TASK
from tests.test_memory_view_telling import span

SHORT = ("yes, go", "1A 2A 3B", "да, делай")


def install(root):
    rooms = shared.projects(root)
    shared.import_all(root)
    ChronicleStore(root).ensure_activated()
    return {name: str(chat) for name, chat in rooms.items()}


def said(root, chats, many, *, told=False, month=10):
    """``many`` messages of my human's over these rooms, two of three shorter than their own address, each answered by me.
    One telling of mine takes my replies; with ``told`` it takes the messages too."""
    his, taken = [], {}
    for n in range(many):
        room, at = chats[n % len(chats)], f"2026-{month:02d}-{1 + n // 96:02d}T{n // 4 % 24:02d}:{n % 4 * 15:02d}"
        ask = shared.msg(at + ":00+00:00", scale.text(f"Request {n}: ", 500) if n % 3 == 2 else SHORT[n % 3], chat_id=int(room),
                         client_message_id=f"{month}-{n}")
        done = shared.msg(at + ":40+00:00", f"I checked order {n}.", chat_id=int(room), direction="out", task_id=f"i{month}{n:04d}")
        his.append(ask)
        taken.setdefault(room, []).extend(map(sha, (ask, done) if told else (done,)))
        shared.append(root / "logs" / "chat.jsonl", ask, done)
    assert ChronicleStore(root).publish_telling(room_id="1", text="I checked the orders.", author=shared.MIND, rooms=taken).ok
    return his


def newest(root, room, words):
    row = shared.msg("2026-12-01T08:00:00+00:00", words, chat_id=int(room), client_message_id="newest")
    shared.append(root / "logs" / "chat.jsonl", row)
    return row


def start(root, room, window=80_000, *, mode="nano", captured=None, **more):
    """The next start of this room: ``(its captured view, the plan, the text it sends)``, or the refusal raised."""
    task = {**MAIN_TASK, "chat_id": int(room), **more}
    snapshot = dataclasses.replace(captured) if captured else _view(root, task)[0]
    core = _core(root, connections=2000, snap=snapshot)
    plan = cf.build_context_fit_plan(_env(core), core, task, preferred_mode=mode, tool_schemas=scale.tools(),
                                     route_resolver=resolver(window))
    return snapshot, plan, json.dumps(plan.messages_for(plan.initial_mode), ensure_ascii=False)


def rows_read(ctx, room, bounds):
    """Every row address a printed range reader returns, page after page."""
    found = set()
    while True:
        head, second, body = _memory_read(ctx, room_id=room, rows=True, **bounds).split("\n", 2)
        found |= set(re.findall(r"; (row:-?\d+@\S+?#[0-9a-f]{12})\]", body))
        if not (more := re.match(r"next: from=(\S+)", second)):
            return found
        bounds = {**bounds, "from": more[1]}


def reached(ctx, line):
    """What the readers a count line prints lead to, each called as printed: a range, or the directory and the rooms it names."""
    found = set()
    for room, first, last in re.findall(r"memory_read\(room_id='([^']+)'(?:, rows=true, from='([^']+)', to='([^']+)')?\)", line):
        rooms = {room: {"from": first, "to": last}} if first else {
            each: {} for each in re.findall(r"memory_read\(room_id='(-?\d+)', rows=true\)", _memory_read(ctx, room_id=room))}
        for each, bounds in rooms.items():
            found |= rows_read(ctx, each, bounds)
    return found


@pytest.mark.parametrize("where", ["this room", "other rooms", "a project", "a project where I told them"])
def test_hundreds_of_standing_messages_end_no_start_and_each_is_read_by_the_line_that_counts_it(tmp_path, where):
    rooms = install(tmp_path)
    home, chats = {"this room": ("1", ["1"]), "other rooms": ("1", [rooms["alpha"], rooms["beta"]])}.get(
        where, (rooms["alpha"], [rooms["alpha"]]))
    his, last = said(tmp_path, chats, 450, told=where.endswith("told them")), newest(tmp_path, home, "And today, please.")
    snapshot, plan, text = start(tmp_path, home)
    lines = [line for line in text.split("\\n") if re.search(r"(^|: )450 ", line)]
    assert len(lines) == 1, [line[:200] for line in lines]
    assert {_addr(row) for row in his} <= reached(ctx_for(tmp_path, "reader01"), lines[0])
    assert last["text"] in text and str(row_address(last)["row_sha256"])[:12] in text  # after my last reply: whole
    assert re.search(r"1 lines/45\d sources", text.split("### Physical floor", 1)[1])  # and the floor note counts them


def test_a_count_no_shorter_than_the_words_it_replaces_is_given_back(tmp_path, monkeypatch):
    """One short told message in a Project beside hundreds that stand: its line of count would cost the start its last room."""
    alpha = install(tmp_path)["alpha"]
    said(tmp_path, [alpha], 1, month=9, told=True)
    said(tmp_path, [alpha], 450)
    captured, _plan, text = start(tmp_path, alpha)
    assert f"chat {alpha} / 9-0]" in text and "1 messages by count" not in text and "450 earlier rows" in text

    def refused(window):
        try:
            start(tmp_path, alpha, window, captured=captured)
        except cf.MinimumViewUnfit:
            return True
        return False
    windows, every = range(74_000, 80_001), mf.last_forms
    least = bisect.bisect_left(windows, True, key=lambda window: not refused(window))
    monkeypatch.setattr(mf, "last_forms", lambda snapshot: ([], *every(snapshot)[1:]))
    assert 0 < least == bisect.bisect_left(windows, True, key=lambda window: not refused(window)) < len(windows)


def test_a_told_message_that_governs_this_work_never_stands_by_count(tmp_path):
    alpha = install(tmp_path)["alpha"]
    his = said(tmp_path, [alpha], 450, told=True)
    snapshot, _plan, text = start(tmp_path, alpha, origin_message_ref=row_address(his[7]))
    assert f"chat {alpha} / 10-7]" in text and f"chat {alpha} / 10-8]" not in text and "\\n449 messages by count" in text


def test_a_helper_without_my_story_drops_what_a_record_only_kept_with_its_first_sentence(tmp_path):
    """A nanny's room page has no later stage for a quote a telling keeps from the page below it."""
    install(tmp_path)
    ctx, store = ctx_for(tmp_path, "close001"), ChronicleStore(tmp_path)
    ask, done = (shared.msg(f"2026-10-01T08:0{n}:00+00:00", words, **more) for n, words, more in (
        (0, "Never on a Monday.", {"client_message_id": "m1"}), (1, "Noted.", {"direction": "out", "task_id": "t1"})))
    shared.append(tmp_path / "logs" / "chat.jsonl", ask, done)
    author = {**shared.MIND, "task_id": "close001"}
    page = store.publish_page(room_id="1", text="The days.", author=author, quotes=whole(ask), covers={"rows": [sha(ask), sha(done)],
                              "stream_span": [0, 9], "count": 2}, quote_resolver=_quote_resolver(tmp_path, row_lineage(tmp_path)))
    assert page.ok, page
    told = json.loads(_chronicle_write(ctx, kind="telling", text="What they asked of the days.", over=[page.record["id"]]))
    assert told["ok"], told
    snapshot = _view(tmp_path, {**MAIN_TASK, "delegation_role": "subagent", "id": "nanny001"}, story=False, role="nanny")[0]
    [entry] = [entry for entry in snapshot.room["under_parts"] if entry["id"] == told["node_id"]]
    across = {**entry, "scope": "across", "status": ""}  # as a telling over several conversations stands
    assert ask["text"] in mv._retold(across) and ask["text"] not in mv._retold(across, True)


def test_the_quotes_of_a_telling_across_conversations_stay_while_hundreds_of_messages_go_by_count(tmp_path):
    """Its shortest form is its first sentence with them (owner, 22 Dec 2026), on any window."""
    rooms = install(tmp_path)
    his = said(tmp_path, [rooms["alpha"], rooms["beta"]], 450)
    asked = [shared.msg(f"2026-09-01T08:0{n}:00+00:00", scale.text(f"In detail, {room}: ", 900), chat_id=int(room), client_message_id=f"d{n}")
             for n, room in enumerate(("1", rooms["alpha"]))]
    shared.append(tmp_path / "logs" / "chat.jsonl", *asked)
    ctx = ctx_for(tmp_path, "close001")
    for row in asked:
        read(ctx, call_id=str(row["chat_id"]), room_id=str(row["chat_id"]), rows=True, **{"from": _addr(row), "to": _addr(row)})
    saved = json.loads(_chronicle_write(ctx, kind="telling", text="What each asked for.", quotes=whole(*asked), over=[
        span(row, row, row["chat_id"]) for row in asked]))
    assert saved["ok"], saved
    _snapshot, _plan, text = start(tmp_path, "1")
    assert f"Emergency window form: {len(his)} messages of my human's I have not told, 2 rooms" in text
    assert all(row["text"] in text for row in asked)


@pytest.mark.parametrize("mode", ["nano", "low", "max"])
def test_wherever_a_start_was_built_without_this_form_it_sends_the_same_bytes(tmp_path, monkeypatch, mode):
    """Over a sweep of windows: no frame counts them while a later one, Nano the last, still holds their addresses."""
    rooms = install(tmp_path)
    said(tmp_path, ["1", rooms["alpha"], rooms["beta"]], 450)
    newest(tmp_path, "1", "And today, please.")
    captured = _view(tmp_path, MAIN_TASK)[0]

    def sent(window):
        try:
            return start(tmp_path, "1", window, mode=mode, captured=captured)[2]
        except cf.MinimumViewUnfit:
            return "refused"
    windows = [*range(78_000, 90_000, 3_000), *range(128_000, 146_000, 3_000)]  # where Nano refused, and where Low gave way to it
    now = [sent(window) for window in windows]
    monkeypatch.setattr(mf, "last_forms", lambda _snapshot: ())
    before = [sent(window) for window in windows]
    assert [window for window, old, new in zip(windows, before, now) if old not in ("refused", new)] == []
    assert before[0] == "refused" != now[0] and before[-1] != "refused"


def test_a_targets_number_never_counts_them(tmp_path):
    """My human's own Nano on a large window: its number may be missed and says so; their words keep their addresses."""
    rooms = install(tmp_path)
    his = said(tmp_path, [rooms["alpha"], "1"], 450)
    _snapshot, plan, text = start(tmp_path, "1", 1_000_000)
    level, stages = mf.kept_level(_snapshot, plan.projection(plan.initial_mode).memory_facts), mf._elements(_snapshot).stages
    assert plan.initial_mode == "nano" and "window_count" not in {stages[step, ident] for step, ids in level.addressed for ident in ids}
    assert all(_addr(row) in text for row in his if row["chat_id"] != 1)


def test_what_stands_by_count_is_read_by_nobody_and_closes_nothing(tmp_path):
    rooms = install(tmp_path)
    his = said(tmp_path, [rooms["alpha"]], 450)
    snapshot, plan, _text = start(tmp_path, "1")
    level = dict(mf.kept_level(snapshot, plan.projection(plan.initial_mode).memory_facts).addressed)
    assert not drawn_whole(snapshot, level).get(rooms["alpha"])
    ctx = ctx_for(tmp_path, "close001")
    ctx.context_fit_plan, ctx.active_context_mode = plan, plan.initial_mode
    reading.note_view(ctx)
    refused = json.loads(_chronicle_write(ctx, kind="telling", text="All of it.", over=[span(his[0], his[-1], rooms["alpha"])]))
    assert (refused["ok"], refused["reason"]) == (False, "not_read")
