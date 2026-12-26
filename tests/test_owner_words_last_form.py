"""A start is refused only for what has no address. Where a small window cannot hold even the addresses of my human's
standing messages, they stand by count beside a reader that returns each of them: last of all, once a start would be
refused or a refused request has nothing else to yield, and never what this work is governed by. Each start and send here
is the host's own; no test calls a model or the network."""
from __future__ import annotations

import bisect
import dataclasses
import json
import re
from types import SimpleNamespace

import pytest

from ouroboros import context_fit as cf, memory_floor as mf, memory_forms, memory_reading as reading, memory_view as mv
from ouroboros.chat_chain import full_address, row_address
from ouroboros.chronicle_import import row_lineage
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.held_notes import HeldNoteSection
from ouroboros.memory_view_conversation_forms import drawn_whole
from ouroboros.tool_policy import initial_tool_schemas
from ouroboros.tools.chronicle import _chronicle_write, _memory_read, _quote_resolver
from tests import _memory_inventory_shared as shared, _memory_scale_fixture as scale
from tests._context_source_fixtures import _tool
from tests.test_chronicle_telling import ctx_for, sha, whole
from tests.test_context_fit_walk_equality import _core, _env, resolver
from tests.test_context_local_density import (_exact, _first_turn, _flat, _instance, _one_notice, _own_wake, _start,
                                              _task_tools, _uniform, routes)  # noqa: F401
from tests.test_memory_reading_follows_delivery import read
from tests.test_memory_view_room import _addr, _view, MAIN_TASK
from tests.test_memory_view_telling import span

SHORT = ("yes, go", "1A 2A 3B", "да, делай")
LINE = "A line of the long output.\n"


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


def core_for(root, task, captured=None, *, notes=(), **change):
    core = _core(root, connections=2000, snap=dataclasses.replace(captured) if captured else _view(root, task)[0])
    return dataclasses.replace(core, dynamic_sections=(*core.dynamic_sections, *notes), **{
        "user_content_json": json.dumps(task["text"], ensure_ascii=False) if "text" in task else core.user_content_json, **change})


def start(root, room, window=80_000, *, mode="nano", captured=None, notes=(), **more):
    """The next start of this room: ``(its captured view, the plan, the text it sends)``, or the refusal raised."""
    task = {**MAIN_TASK, "chat_id": int(room), **more}
    core = core_for(root, task, captured, notes=notes)
    plan = cf.build_context_fit_plan(_env(core), core, task, preferred_mode=mode, tool_schemas=scale.tools(),
                                     route_resolver=resolver(window))
    return core.memory_view, plan, json.dumps(plan.messages_for(plan.initial_mode), ensure_ascii=False)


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
        rooms = {room: {"from": full_address(ctx.drive_root, first), "to": full_address(ctx.drive_root, last)}} if first else {
            each: {} for each in re.findall(r"memory_read\(room_id='(-?\d+)', rows=true\)", _memory_read(ctx, room_id=room))}
        for each, bounds in rooms.items():
            found |= rows_read(ctx, each, bounds)
    return found


@pytest.mark.parametrize("where", ["this room", "other rooms", "a project", "a project where I told them"])
def test_hundreds_of_standing_messages_end_no_start_and_each_is_read_by_the_line_that_counts_it(tmp_path, where):
    rooms = install(tmp_path)
    home, chats = {"this room": ("1", ["1"]), "other rooms": ("1", [rooms["alpha"], rooms["beta"]])}.get(
        where, (rooms["alpha"], [rooms["alpha"]]))
    many = 600 if where in ("this room", "a project") else 450  # a short answer beside its id is a short line
    his, last = said(tmp_path, chats, many, told=where.endswith("told them")), newest(tmp_path, home, "And today, please.")
    snapshot, plan, text = start(tmp_path, home)
    lines = [line for line in text.split("\\n") if re.search(rf"(^|: ){many} ", line)]
    assert len(lines) == 1, [line[:200] for line in lines]
    assert {_addr(row) for row in his} <= reached(ctx_for(tmp_path, "reader01"), lines[0])
    assert last["text"] in text and shared.short(tmp_path, last) in text  # after my last reply: whole
    note = text.split("### Physical floor", 1)[1]
    assert re.search(rf"1 lines/{many // 10}\d sources", note) and "owner addresses" not in note  # the floor note counts them, once


def test_the_one_line_counts_a_conversation_the_walk_had_left_standing_too(tmp_path):
    rooms = install(tmp_path)
    said(tmp_path, [rooms["alpha"], rooms["beta"]], 40)
    snapshot = _view(tmp_path, MAIN_TASK)[0]
    table, first = mf._elements(snapshot), snapshot.conversations[0]["key"]
    taken = memory_forms.Selection(table, {("F6a", first)}, aggregates=mf._LIST_FORMS)
    price = lambda level: mf.tokens_of(mv.room_chars(snapshot, level))  # noqa: E731
    memory_forms.take_last_forms(table.last, taken, price(taken.level(memory_forms.LADDER)) - 1,
                                 lambda chosen: chosen.level(memory_forms.LADDER), price, set())
    text = mv.render_room(snapshot, taken.level(memory_forms.LADDER))
    assert "40 messages of my human's I have not told, 2 rooms" in text and "(500 chars" not in text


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


@pytest.mark.parametrize("mode, long", [("nano", 0), ("low", 0), ("max", 0), ("nano", 24_000)])
def test_wherever_a_start_was_built_without_this_form_it_sends_the_same_bytes(tmp_path, monkeypatch, mode, long):
    """Over a sweep of windows: no frame counts them while a later one, Nano the last, still holds their addresses, nor
    while a pointer to a long message does."""
    rooms = install(tmp_path)
    said(tmp_path, ["1", rooms["alpha"], rooms["beta"]], 450)
    newest(tmp_path, "1", "And today, please.")
    captured = _view(tmp_path, MAIN_TASK)[0]

    def sent(window):
        try:
            return start(tmp_path, "1", window, mode=mode, captured=captured, **({"text": "A line. " * (long // 8)} if long else {}))[2]
        except cf.MinimumViewUnfit:
            return "refused"
    windows = [*range(78_000, 90_000, 3_000), *range(128_000, 146_000, 3_000)]  # where Nano refused, and where Low gave way to it
    now = [sent(window) for window in windows]
    monkeypatch.setattr(mf, "last_forms", lambda _snapshot: ())
    before = [sent(window) for window in windows]
    assert [window for window, old, new in zip(windows, before, now) if old not in ("refused", new)] == []
    assert before[0] == "refused" != now[0] and before[-1] != "refused"
    assert any("[Exact task input source]" in text for text in before) is bool(long)


def test_a_targets_number_never_counts_them(tmp_path):
    """My human's own Nano on a large window: its number may be missed and says so; their words keep their addresses."""
    rooms = install(tmp_path)
    his = said(tmp_path, [rooms["alpha"], "1"], 450)
    _snapshot, plan, text = start(tmp_path, "1", 1_000_000)
    level, stages = mf.kept_level(_snapshot, plan.projection(plan.initial_mode).memory_facts), mf._elements(_snapshot).stages
    assert plan.initial_mode == "nano" and "window_count" not in {stages[step, ident] for step, ids in level.addressed for ident in ids}
    assert all(shared.short(tmp_path, row) in text for row in his if row["chat_id"] != 1)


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


# The order: each other form first, on the start's way out (``rescued_start``) and on a refused request's (``memory_rest``).

def by_count(text):
    return [int(n) for n in re.findall(r"(\d+) messages of my human's I have not told", text)]


def held_note(chars):
    return HeldNoteSection("held_topic", "## Held note\n\n" + "What this work is about. " * (chars // 25), topic="topic",
                           revision="r1", window_label="[Held note topic, version r1]", source_chars=chars)


def test_a_held_note_steps_to_its_reader_before_any_message_goes_by_count(tmp_path):
    rooms = install(tmp_path)
    said(tmp_path, [rooms["alpha"], rooms["beta"]], 110)
    text = start(tmp_path, "1", notes=(held_note(10_000),))[2]
    assert "Head omitted at the physical window's emergency floor" in text and text.count("(500 chars)") == 36 and not by_count(text)


@pytest.mark.parametrize("density", [0.97, 1.02], ids=["it admits the addresses", "it refuses them"])
def test_a_local_start_asks_its_servers_exact_count_before_any_message_goes_by_count(routes, monkeypatch, tmp_path, density):  # noqa: F811
    """The estimate refuses the view with its addresses by some hundred tokens (owner, 15.11 and 28.11)."""
    rooms = install(tmp_path)
    said(tmp_path, [rooms["alpha"], rooms["beta"]], 500)
    _instance(monkeypatch, _exact(_uniform(counted := [], density), window=80_000), window=80_000)
    core = core_for(tmp_path, MAIN_TASK)
    plan = _start(_env(core), core, MAIN_TASK, routes[0], tools=scale.tools())()
    shown, text = plan.projection("nano"), _flat(plan.messages_for("nano"))
    assert len(counted) == 1 and shown.user_content_json is None
    assert (by_count(text), text.count("(500 chars)"), "exact_view_tokens" in shown.memory_facts) == (
        ([], 166, True) if density < 1 else ([500], 0, False))


@pytest.mark.parametrize("mode", ["nano", "max"])
@pytest.mark.parametrize("events, shown_by", [(20, "whole"), (900, "projection")])
def test_a_wake_starts_with_the_most_of_its_observation_that_fits_beside_the_count(tmp_path, events, shown_by, mode):
    """A wake is what tells the standing messages: where it stopped, their number would only grow."""
    rooms = install(tmp_path)
    said(tmp_path, [rooms["alpha"], rooms["beta"]], 450)
    task = {**MAIN_TASK, "id": "wake0001", "text": "Look around."}
    _own_wake(events)(SimpleNamespace(drive_root=tmp_path), task)
    _snapshot, plan, text = start(tmp_path, "1", mode=mode, **task)
    shown = plan.projection(plan.initial_mode).user_content_json
    assert (plan.initial_mode, by_count(text)) == ("nano", [450]) and shown == (None if shown_by == "whole" else json.dumps(
        task["metadata"]["wake_observation"]["projection_text"], ensure_ascii=False))


@pytest.mark.parametrize("many, chars, sent", [
    (120, 12_000, ("pointer", [])), (450, 8_000, ("whole", [450])), (450, 60_000, ("pointer", [450]))])
def test_a_long_message_goes_as_before_beside_the_addresses_and_only_then_beside_the_count(tmp_path, many, chars, sent):
    """In my human's own Nano: whole, by its pointer, then whole beside the count, then by its pointer beside it."""
    rooms = install(tmp_path)
    said(tmp_path, [rooms["alpha"], rooms["beta"]], many)
    _snapshot, plan, text = start(tmp_path, "1", text="A pasted line of text. " * (chars // 23))
    shown = plan.projection("nano").user_content_json
    assert ("whole" if shown is None else "pointer" if "[Exact task input source]" in shown else shown, by_count(text)) == sent


def test_the_groups_go_one_after_another_and_only_until_the_start_fits(tmp_path):
    """The words I told in the Project pay first, the held note's reader before them; those in another room keep their
    addresses, and this room's short ones their text."""
    rooms = install(tmp_path)
    said(tmp_path, [rooms["alpha"]], 60, month=9, told=True)
    said(tmp_path, [rooms["alpha"]], 3)
    said(tmp_path, [rooms["beta"]], 200)
    head = held_note(15_000)
    captured = _view(tmp_path, {**MAIN_TASK, "chat_id": int(rooms["alpha"])})[0]

    def text(window):
        try:
            return start(tmp_path, rooms["alpha"], window, captured=captured, notes=(head,))[2]
        except cf.MinimumViewUnfit:
            return ""
    windows = range(66_000, 90_000)
    least = windows[bisect.bisect_left(windows, True, key=lambda window: bool(
        (shown := text(window)) and "60 messages by count" not in shown))]  # it holds every address
    shown = text(least - 300)
    assert "Head omitted" in shown and "60 messages by count" in shown and not by_count(shown)
    assert shown.count("(500 chars)") >= 66 and "yes, go" in shown.split("## This room", 1)[1]


WINDOWS = {250: 84_000, 450: 81_000}  # the smallest frames that hold so many addresses, to a few hundred tokens


def turn(routes, monkeypatch, root, many, tokens, rows=(), answer=None, **change):  # noqa: F811
    """A turn of Main through the product's own loop on a local stub: ``(what its start showed, each request it sent)``.
    ``rows``: what stands after the start already; ``answer``: the stub's (``_served_task``)."""
    _one_notice(monkeypatch)
    rooms, task = install(root), {**MAIN_TASK, "type": "task", "text": "Continue in this room."}
    window = WINDOWS[many]
    said(root, [rooms["alpha"], rooms["beta"]], many)
    env = SimpleNamespace(drive_root=root, repo_dir=root / "repo")
    env.repo_dir.mkdir()
    _instance(monkeypatch, _exact(tokens, window=window), window=window)
    plan = _start(env, core_for(root, task, **change), task, routes[0], window=window,
                  tools=initial_tool_schemas(_task_tools(env, task), context_mode="nano"))()
    planned = _flat(plan.messages_for("nano"))
    (env.repo_dir / "long.txt").write_text(LINE * 1_600, encoding="utf-8")
    reply, usage, sent, _passes, _ctx = _first_turn(env, task, plan, monkeypatch, rows=rows, answer=answer)
    assert reply == "Reply.", usage.get("_last_llm_error")
    return planned, [_flat(request["messages"]) for request in sent]


@pytest.mark.parametrize("over", [20, 600])
def test_a_first_send_its_server_refuses_goes_out_again_with_the_count(routes, monkeypatch, tmp_path, over):  # noqa: F811
    """An address costs a real tokenizer more than its estimate: the start fits, its first send is ``over`` tokens over
    (by fewer than the clock line its next send adds, the request still looks as if it fits)."""
    density, plain = [], _uniform([], 1.0)

    def tokens(payload):
        density[:] = density or [(WINDOWS[250] - 8_192 + over) / plain(payload)]
        return round(plain(payload) * density[0])
    planned, [sent] = turn(routes, monkeypatch, tmp_path, 250, tokens)
    assert not by_count(planned) and by_count(sent) == [250]


def test_a_refusals_own_number_reaches_the_count_where_the_estimate_still_fits(tmp_path):
    """The smallest window whose estimate holds the refused request with every address: only the server's number asks more."""
    rooms = install(tmp_path)
    said(tmp_path, [rooms["alpha"], rooms["beta"]], 450)
    captured, windows = _view(tmp_path, MAIN_TASK)[0], range(84_000, 92_000)

    def counted(window, refused):
        plan = start(tmp_path, "1", window, captured=captured)[1]
        rows = plan.messages_for("nano")
        moved = plan.reproject_for_route(window_tokens=plan.window_tokens, known_window=True, admitted=True, ratio=1.0, start_mode="nano",
            output_reserve=plan.output_reserve_tokens, tool_schemas=scale.tools(), current_messages=rows, refused_tokens=refused, last_forms=True)
        return by_count(_flat(moved.reproject_transcript(rows, moved.initial_mode)))
    least = windows[bisect.bisect_left(windows, True, key=lambda window: not counted(window, 0))]
    assert counted(least, 3_000) == [450]


def test_a_work_captured_again_after_a_restart_goes_on_with_the_count(routes, monkeypatch, tmp_path):  # noqa: F811
    """No estimate refuses its capture (``held_note_resume``), so it stands over the window until the request is refused."""
    planned, [sent] = turn(routes, monkeypatch, tmp_path, 450, _uniform([], 1.0), held_note_resume={"entries": []})
    assert not by_count(planned) and by_count(sent) == [450]


def test_nanos_own_frame_pays_a_refusal_before_any_message_goes_by_count(tmp_path):
    """A work in Low that its server refused steps to Nano in its last step: the shorter tool list saves what was asked."""
    rooms = install(tmp_path)
    said(tmp_path, [rooms["alpha"], rooms["beta"]], 450)
    _snapshot, plan, _text = start(tmp_path, "1", 138_000, mode="low")
    rows = [*plan.messages_for("low"), {"role": "assistant", "content": "Working."}, {"role": "user", "content": "x" * 230_000}]
    moved = plan.reproject_for_route(window_tokens=plan.window_tokens, known_window=True, admitted=True, ratio=1.0, start_mode="low",
        output_reserve=plan.output_reserve_tokens, tool_schemas=scale.tools(), nano_tools=scale.tools()[:1], current_messages=rows,
        refused_tokens=1_000, last_forms=True)
    text = _flat(moved.reproject_transcript(rows, moved.initial_mode))
    assert (plan.initial_mode, moved.initial_mode, by_count(text), text.count("(500 chars)")) == ("low", "nano", [], 150)


@pytest.mark.parametrize("asked", [False, True], ids=["an output nobody asked a size for", "a passage I asked for"])
def test_a_result_the_window_cannot_hold_yields_and_no_message_goes_by_count(routes, monkeypatch, tmp_path, asked):  # noqa: F811
    """An unasked one yields before memory's rest. A passage of my own choice comes after it (owner 2A): no count of messages
    could hold it, so they keep their addresses and it goes behind its own."""
    def answer(sent):
        call = {"id": "read-1", "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": "long.txt", "max_chars": 40_000})}}
        return ({"message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}
                if len(sent) == 1 else {"message": {"role": "assistant", "content": "Reply."}})
    planned, sent = turn(routes, monkeypatch, tmp_path, 250, _uniform([], 1.0), **(
        {"answer": answer} if asked else {"rows": _tool(text=LINE * 500)}))  # the count could have held this one
    assert len(sent) == 1 + asked and LINE[:-1] not in sent[-1] and not by_count(sent[-1])
    assert planned.count("(500 chars)") == sent[-1].count("(500 chars)") == 83
