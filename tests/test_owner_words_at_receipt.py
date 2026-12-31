"""My human's words for running work are carried by the host at receipt (invariant 26, D6).

The moment a work receives my human's row, the host puts it in the mail of every live member of the work's tree
(``owner_relay.carry_at_receipt``: one ``host_carried`` entry by address, sleeping members woken as by any relay)
and frames it into every open session of the tree on a host thread (``delegate_interactions.place_at_receipt``),
with no turn of the root, of a nanny or of any focus, and no seat. The root's drain (``carry_to_members``) and the
starter's round top (``place_rows_into_runs``) stay as catch-up: one transaction chooses a row's frame for a run
whoever places it (``delegate_message_store.place_frame``), so nothing reaches a member or a session twice, and the
starter is told once what the host placed in its sessions (``untold``).
"""
from __future__ import annotations

import json
import queue

import pytest

from ouroboros import dialogue_store
from ouroboros.chat_chain import format_address, row_address
from ouroboros.owner_mailbox import drain_owner_entries
from ouroboros.task_results import write_task_result
from tests._delegate_start_shared import _Stub, _ctx, _install, _open_run, _row


@pytest.fixture(autouse=True)
def _fresh_custody_memo():
    from ouroboros import delegate_custody as custody

    custody._CUSTODY.clear()
    yield
    custody._CUSTODY.clear()


def _tree(tmp_path):
    """A running root with a nanny, a scheduled grandchild not yet started and a settled helper; the nanny's live
    session, its session on a route with no live input, a review's session and the system review's it asked for, the
    root's own session and a foreign tree's session; my human's row accepted in Main. Returns ``(row, address)``."""
    row = {"chat_id": 1, "direction": "in", "ts": "2026-11-09T10:00:00+00:00", "text": "Add the charts too",
           "client_message_id": "m-1"}
    dialogue_store.append(tmp_path, "chat", row)
    write_task_result(tmp_path, "t-root", "running", delegation_role="root", root_task_id="t-root")
    for task_id, status, parent in (("t-nanny", "running", "t-root"), ("t-child", "scheduled", "t-nanny"),
                                    ("t-done", "completed", "t-root")):
        write_task_result(tmp_path, task_id, status, delegation_role="subagent", parent_task_id=parent,
                          root_task_id="t-root")
    _open_run(tmp_path, "run-live")
    _open_run(tmp_path, "run-deaf", route_id="deaf-route")
    _open_run(tmp_path, "run-review", source="review_substrate")
    _open_run(tmp_path, "run-system", source="deep_self_review")
    _open_run(tmp_path, "run-root", task_id="t-root")
    _open_run(tmp_path, "run-foreign", task_id="t-other", root_task_id="t-other")
    return row, format_address(row_address(row))


def _mail(tmp_path, task_id):
    return {entry["msg_id"]: entry for entry in drain_owner_entries(tmp_path, task_id, include_acknowledged=True)}


def _posts(stub):
    """``(run_id, idempotency key, frame address, the words line)`` of every POST the stub received."""
    out = []
    for post in stub.posts:
        wire = json.loads(post["text"])
        assert wire["kind"] == "task_message" and wire["frame"]["relation"] == "starter"
        out.append((post["run_id"], post["key"], wire["frame"]["owner_words"]["address"], wire["text"].split("\n")[1]))
    return out


def _receive(tmp_path):
    """The host's receipt of the row by the root (the room delivered it): its placement thread, joined."""
    from ouroboros.owner_relay import carry_row_at_receipt

    thread = carry_row_at_receipt(tmp_path, "t-root", 1, "m-1")
    if thread is not None:
        thread.join(10)
        assert not thread.is_alive()
    return thread


def _nanny(tmp_path):
    ctx = _ctx(tmp_path, "t-nanny")
    ctx.task_metadata = {"root_task_id": "t-root", "parent_task_id": "t-root", "delegation_role": "subagent"}
    ctx._owner_directives, ctx.task_attempt = [], 1
    return ctx


@pytest.mark.parametrize("catch_up", [False, True])
@pytest.mark.parametrize("nested_workspace", [False, True])
def test_helper_finishing_files_still_gets_the_correction_once(tmp_path, monkeypatch, catch_up, nested_workspace):
    from ouroboros import owner_relay, owner_words

    row, address = _tree(tmp_path)
    _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""},
                                harnesses=[_row(), _row("deaf-route", live_input="none")]))
    words = {owner_words.FIELD: [{"text": "Original instruction", "source": "origin_message", "ref": "chat 1 / m-0"}]}
    workspace = {"workspace_root": str(tmp_path / "work")}
    metadata = {**words, **(workspace if nested_workspace else {})}
    stored = write_task_result(tmp_path, "finishing", "completed", artifact_status="pending", metadata=metadata,
                               delegation_role="subagent", parent_task_id="t-root", root_task_id="t-root",
                               **words, **({} if nested_workspace else workspace))
    assert owner_words.FIELD not in stored["metadata"] and stored[owner_words.FIELD] == words[owner_words.FIELD]
    root = _ctx(tmp_path, "t-root")
    root.task_metadata, root._owner_directives = {"root_task_id": "t-root"}, []
    owner_relay.retain_owner_message(root, row)
    for _ in range(2):
        if catch_up:
            owner_relay.carry_to_members(root, delivered=True)
        else:
            _receive(tmp_path)
        for member in ("t-nanny", "t-child", "finishing"):
            [entry] = drain_owner_entries(tmp_path, member, include_acknowledged=True)
            assert entry["msg_id"] == f"relay:carry:{address}:{member}"
            assert entry["owner_rows"][0]["text"] == row["text"]
        assert not _mail(tmp_path, "t-done")


def test_carriage_uses_the_rooms_accepted_row_when_another_message_shares_its_id(tmp_path, monkeypatch):
    from ouroboros import owner_relay
    from tests import _dialogue as dialogue_test

    first = {"direction": "in", "chat_id": 1, "client_message_id": "m-1", "text": "Add the chart",
             "ts": "2026-11-09T10:00:00+00:00"}
    second = {**first, "text": "Explain the legend", "ts": "2026-11-09T10:01:00+00:00"}
    dialogue_test.seed(tmp_path, live={"chat": [first, second]})
    dialogue_test.import_all(tmp_path)
    captures = []

    def capture(_drive, _work, quotes, **kw):
        [quote] = quotes
        captures.append((quote["text"], quote["source"]["address"], kw.get("went_to")))

    monkeypatch.setattr(owner_relay, "carry_at_receipt", capture)
    owner_relay.carry_row_at_receipt(tmp_path, "recipient", 1, "m-1")
    owner_relay.carry_room_context(tmp_path, 1, "m-1", [{"task_id": "other"}], "recipient")
    assert captures == []  # old deliveries know too little to associate either message
    ref, words = owner_relay.owner_row_source(first)
    owner_relay.carry_row_at_receipt(tmp_path, "recipient", 1, "m-1", source_ref=ref)
    owner_relay.carry_room_context(tmp_path, 1, "m-1", [{"task_id": "other", "drive_root": str(tmp_path)}],
                                  "recipient", source_ref=ref)
    address = format_address(row_address(first))
    assert captures == [(words, address, None), (words, address, "recipient")]
    [carried] = _mail(tmp_path, "other")[f"relay:carry-context:{address}:other"]["owner_rows"]
    assert carried["text"] == words and owner_relay.owner_row_address(carried) == address


def _round_top(ctx, messages):
    from ouroboros.loop_round_limits import _drain_incoming_messages

    return _drain_incoming_messages(messages, queue.Queue(), ctx.drive_root, ctx.task_id, None, set(), owner_ctx=ctx,
                                    place_live_runs=True)


def _said(messages):
    """Everything the turn's messages say (the drain merges consecutive user content)."""
    return "\n".join(str(message["content"]) for message in messages)


@pytest.mark.parametrize("door", ["relay", "room"])
@pytest.mark.parametrize("failure", ["construct", "start"])
def test_receipt_survives_session_thread_refusal_and_the_starters_drain_catches_up(tmp_path, monkeypatch, door, failure):
    from types import SimpleNamespace

    from ouroboros import delegate_interactions as interactions, owner_relay

    row, address = _tree(tmp_path)
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""},
                                       harnesses=[_row(), _row("deaf-route", live_input="none")]))
    attempts = []

    def refuse(*_args, **_kwargs):
        attempts.append(failure)
        if failure == "construct":
            raise OSError("thread resources unavailable")

        def start():
            raise RuntimeError("can't start new thread")

        return SimpleNamespace(start=start)

    monkeypatch.setattr(interactions, "threading", SimpleNamespace(Thread=refuse))
    if door == "relay":
        delivery, fresh = owner_relay.write_relay(tmp_path, "t-root", relay_id="relay-in-room",
                                                 note="Please use this note.", chat_id=1, teller_task_id="teller",
                                                 quotes=[owner_relay.owner_quote(tmp_path, row)])
        assert fresh
        owner_relay.publish_relay(tmp_path, "t-root", delivery, None)
        [saved] = dialogue_store.rows_by_client_id(tmp_path, delivery["msg_id"])
        assert saved.row["text"] == "Please use this note."
        member_id = f"relay:carry:{address}:t-nanny"
    else:
        # The first failure cannot stop a second room reader's copy or its own independent placement attempt.
        write_task_result(tmp_path, "t-other", "running", delegation_role="root", root_task_id="t-other")
        owner_relay.carry_room_context(tmp_path, 1, "m-1", [{"task_id": "t-root"}, {"task_id": "t-other"}],
                                      "recipient", source_ref=owner_relay.owner_row_source(row)[0])
        assert _mail(tmp_path, "t-other")[f"relay:carry-context:{address}:t-other"]["host_carried"] == {"went_to": "recipient"}
        member_id = f"relay:carry-context:{address}:t-nanny"
    assert attempts == [failure] * (2 if door == "room" else 1) and not stub.posts
    assert member_id in _mail(tmp_path, "t-nanny"), "mailbox delivery stands without the optional placement thread"
    nanny, messages = _nanny(tmp_path), [{"role": "user", "content": "your assignment"}]
    _round_top(nanny, messages)
    _round_top(nanny, messages)
    assert [(run, ref, text) for run, _key, ref, text in _posts(stub)] == [("run-live", address, row["text"])]


def test_the_host_carries_at_receipt_with_no_turn_and_the_catch_up_sends_nothing_twice(tmp_path, monkeypatch):
    """No worker, no seat and no turn of the root or the nanny, both asleep (their drain and round top are tripwires
    here): the row reaches the mail of every live member, the grandchild scheduled but not started included, which
    wakes the nanny whatever it chose to sleep on, and each open session of the tree on a route that takes live
    input (the nanny's and the root's own) once, framed as its starter's; the route with no live input records
    ``unsupported`` with no POST; a review's session, a foreign tree's session and a settled member get nothing. A
    receipt retried writes and sends nothing more. Then the catch-up: the nanny's round top sends nothing twice and
    tells it once what the host placed in each of its sessions, while it still places a row of its own set the host
    never carried, and a helper it schedules now is born holding the row; the root's drain writes no member again."""
    from ouroboros import delegate_interactions, delegate_message_store as frames, model_sleep, owner_relay
    from ouroboros import owner_words as ow
    from ouroboros.owner_relay import carry_to_members, retain_owner_message

    row, address = _tree(tmp_path)
    assert model_sleep.wake_reason(_nanny(tmp_path), {"senders": ["t-other"]}) == ""  # asleep: nothing for it yet
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""},
                                       harnesses=[_row(), _row("deaf-route", live_input="none")]))

    def tripwire(*_a, **_k):
        raise AssertionError("the receipt must not wait for a drain or a round top")

    with monkeypatch.context() as patch:
        for module, name in ((owner_relay, "carry_to_members"), (delegate_interactions, "place_rows_into_runs")):
            patch.setattr(module, name, tripwire)
        assert _receive(tmp_path) is not None
    carried = f"relay:carry:{address}:"
    for member in ("t-nanny", "t-child"):
        [entry] = _mail(tmp_path, member).values()
        assert entry["msg_id"] == carried + member and entry["host_carried"] == {"went_to": ""}
        assert entry["source_task_id"] == "t-root" and entry["owner_rows"][0]["text"] == row["text"]
    assert _mail(tmp_path, "t-done") == {} and _mail(tmp_path, "t-root") == {}
    posted = _posts(stub)
    assert sorted(run for run, *_rest in posted) == ["run-live", "run-root"]
    assert {(addr, line) for _run, _key, addr, line in posted} == {(address, row["text"])}
    assert [(f["outcome"], f["untold"]) for f in frames.placed_words(_nanny(tmp_path), "run-deaf")] == [("unsupported", True)]
    assert all(frames.placed_words(_nanny(tmp_path), run) == [] for run in ("run-review", "run-system", "run-foreign"))
    sources = {json.loads(post["text"])["frame"]["source_task_id"] for post in stub.posts}
    assert sources == {"t-nanny", "t-root"}  # each frame names its session's starter
    _receive(tmp_path)  # a retried receipt: the members hold the id, each session's frame ended the row
    assert len(stub.posts) == 2 and all(len(_mail(tmp_path, member)) == 1 for member in ("t-nanny", "t-child"))
    assert model_sleep.wake_reason(_nanny(tmp_path), {"senders": ["t-other"]}) == "control:relay_entry"

    # The nanny wakes: its round top shows the carried row, writes its child nothing, sends nothing twice, tells it
    # once what the host placed, and still places a row of its own set the host never carried.
    nanny = _nanny(tmp_path)
    own = ow._row("Keep the API", source="owner_mailbox", carrier="held", task_id="t-root",
                  ts="2026-11-09T09:00:00+00:00", ref="chat 1 / m-0")
    nanny.task_metadata[ow.FIELD] = [own]
    own_address = owner_relay._pristine_form(nanny, own)[0]
    messages = [{"role": "user", "content": "your assignment"}]
    controls = _round_top(nanny, messages)
    assert controls["owner_carried_addressed"] == [address]
    assert set(_mail(tmp_path, "t-child")) == {carried + "t-child", f"relay:carry:{own_address}:t-child"}
    said = _said(messages)
    for fact in (f"[Host fact: my human's row {address} for session run run-live: delivered]",
                 f"[Host fact: my human's row {address} for session run run-deaf: unsupported (route_live_input_none)]"):
        assert said.count(fact) == 1
    assert [line for _run, _key, _addr, line in _posts(stub)[2:]] == ["Keep the API"]  # its own row, placed once
    assert {run for run, *_rest in _posts(stub)[2:]} == {"run-live"} and len(stub.posts) == 3
    _round_top(nanny, messages)
    assert _said(messages).count(f"{address} for session run run-live: delivered]") == 1  # told once
    assert len(stub.posts) == 3 and len(_mail(tmp_path, "t-child")) == 2  # nothing sent or written twice
    assert "chat 1 / m-1" in {r["ref"] for r in ow.governing_words_for_schedule(nanny)[ow.FIELD]}  # a new helper's birth
    # The root's drain, the catch-up of the same receipt: no member is written again, its session hears nothing new.
    root = _ctx(tmp_path, "t-root")
    root.task_metadata, root._owner_directives = {"root_task_id": "t-root"}, []
    retain_owner_message(root, row)
    carry_to_members(root, delivered=True)
    assert len(_mail(tmp_path, "t-nanny")) == 1 and len(_mail(tmp_path, "t-child")) == 2
    assert delegate_interactions.place_rows_into_runs(root) == [
        f"[Host fact: my human's row {address} for session run run-root: delivered]"]
    assert len(stub.posts) == 3 and delegate_interactions.place_rows_into_runs(root) == []


def test_delivery_unknown_replays_the_same_frame_bytes_whoever_places_next(tmp_path, monkeypatch):
    """The host's POST whose fate is unknown records ``delivery_unknown``; the next pass sends the SAME frame, its
    id and bytes, never a re-derivation: the starter's round top first (still unknown: no new fact line, the host's
    frame told), then a receipt retried by the host, which delivers it and makes it untold again, so the starter's
    next round top tells it the delivery once."""
    from ouroboros import delegate_message_store as frames
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    _row_, address = _tree(tmp_path)
    lost = _install(monkeypatch, _Stub(error=ClaudexorUnavailable("daemon_unreachable", "reset", status_code=503)))
    _receive(tmp_path)
    first = {run: (key, text) for run, key, _addr, text in _posts(lost)}
    assert set(first) == {"run-live", "run-root"}
    assert [f["outcome"] for f in frames.placed_words(_nanny(tmp_path), "run-live")] == ["delivery_unknown"]
    nanny, messages = _nanny(tmp_path), [{"role": "user", "content": "your assignment"}]
    again = _install(monkeypatch, _Stub(error=ClaudexorUnavailable("daemon_unreachable", "reset", status_code=503)))
    _round_top(nanny, messages)
    assert [(run, key, text) for run, key, _addr, text in _posts(again)] == [("run-live", *first["run-live"])]
    assert "for session run run-live" not in _said(messages)  # the same outcome: no new fact line
    delivered = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    _receive(tmp_path)  # the host's next receipt of the row: the same bytes under the same key, both sessions
    assert sorted((run, key, text) for run, key, _addr, text in _posts(delivered)) == sorted(
        (run, *sent) for run, sent in first.items())
    assert [(f["outcome"], f.get("untold")) for f in frames.placed_words(nanny, "run-live")] == [("delivered", True)]
    _round_top(nanny, messages)
    assert _said(messages).count(f"{address} for session run run-live: delivered]") == 1
    assert len(delivered.posts) == 2 and len(frames.placed_words(nanny, "run-live")) == 1  # one frame, ever


def test_a_route_without_live_input_hears_the_row_with_its_next_continuation(tmp_path, monkeypatch):
    """The session whose route takes no live input gets no POST at receipt (``unsupported``, ended); once the nanny
    holds the carried row, the continuation it starts carries the row's words whole and records it for its START, and
    the next one carries it whole again: the engine may continue in a fresh session that reads only that prompt."""
    from ouroboros.delegate_continuation import continuation_words

    row, address = _tree(tmp_path)
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""},
                                       harnesses=[_row(), _row("deaf-route", live_input="none")]))
    _receive(tmp_path)
    assert "run-deaf" not in {run for run, *_rest in _posts(stub)}
    nanny = _nanny(tmp_path)
    _round_top(nanny, [{"role": "user", "content": "your assignment"}])
    printed = {}
    tail = continuation_words(nanny, printed)
    assert f"\n{row['text']}\n" in tail and "chat 1 / m-1]" in tail and printed["keys"]
    assert continuation_words(nanny) == tail


def test_place_frame_chooses_one_frame_per_row_and_run_for_every_placer(tmp_path):
    """Two placers of one row into one run get one frame: the second gets the first's frame back while it may be
    delivered (its id and bytes), nothing once an outcome ended the row, and a new frame only after the run had no
    live turn; a host frame is untold until marked, a starter's frame never is."""
    from ouroboros import delegate_message_store as frames

    entry = _open_run(tmp_path, "run-1")
    starter, host = _nanny(tmp_path), _nanny(tmp_path)
    words = {"address": "row:1@2026-11-09T10:00:00+00:00#0123456789ab", "chat_id": 1, "ts": "2026-11-09T10:00:00+00:00"}
    created, prior = frames.place_frame(host, entry, "the words", words, host=True)
    assert prior == "" and created["untold"] is True and created["outcome"] == "prepared"
    again, prior = frames.place_frame(starter, entry, "the words", words)
    assert prior == "prepared" and again["frame"]["message_id"] == created["frame"]["message_id"]
    assert again["wire_text"] == created["wire_text"]
    frames.record_outcome(starter, "run-1", created["frame"]["message_id"], "not_active", "between_turns")
    fresh, prior = frames.place_frame(starter, entry, "the words", words)
    assert prior == "not_active" and fresh["frame"]["message_id"] != created["frame"]["message_id"]
    assert "untold" not in fresh
    frames.record_outcome(starter, "run-1", fresh["frame"]["message_id"], "delivered", "")
    assert frames.place_frame(host, entry, "the words", words, host=True) == (None, "delivered")
    frames.mark_told(starter, "run-1", [created["frame"]["message_id"]])
    assert [f.get("untold") for f in frames.placed_words(starter, "run-1")] == [None, None]


def test_each_ingress_carries_at_receipt(tmp_path, monkeypatch):
    """The room's sole reader takes the row as addressed mail and its member hears it at once; the room's other live
    root hears it as context and so does its member, naming where it went; a head's ``tell_task`` quoting a row to an
    independent root carries the row on to that root's member at the steer, before any drain of the root."""
    from supervisor import queue as q
    from supervisor.steering import _handle_steer_task
    from ouroboros import server_owner_routing, server_routing_context as routing
    from ouroboros.owner_relay import quote_rows
    from ouroboros.project_registry_recovery import initialize_new_root
    from ouroboros.projects_registry import create_project
    from tests.test_owner_relay import context
    from tests.test_project_routing_v664 import _ctx as routing_ctx
    from tests.test_routing_root_snapshot import _Now, _root, _route
    from tests.test_steer_relay import _supervisor_ctx
    from tests import _dialogue as dialogue_test

    initialize_new_root(tmp_path)  # A healthy root has its empty Project registry before any history is written.
    dialogue_test.seed(tmp_path, archives={"chat_20261108T000000.jsonl": [
        {"chat_id": 777, "direction": "in", "ts": "2026-11-08T08:00:00Z", "text": "Old room notes"}]})
    room = create_project(tmp_path, "receipt-room")
    chat = int(room["chat_id"])
    running = {tid: {"task": _root(tid, chat_id=chat, project_id=room["id"], drive_root=str(tmp_path)), "started_at": 1.0}
               for tid in ("root-a", "root-b")}
    for tid in running:
        write_task_result(tmp_path, tid, "running", delegation_role="root", root_task_id=tid)
        write_task_result(tmp_path, f"{tid}-helper", "running", delegation_role="subagent", parent_task_id=tid,
                          root_task_id=tid)
    from ouroboros import owner_pause
    owner_pause.install_fence(tmp_path, "root-b", request_id="press-1")  # root-a is the room's sole reader
    ctx = routing_ctx(tmp_path, running=running)
    monkeypatch.setattr(server_owner_routing.threading, "Thread", _Now)
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    row = {"chat_id": chat, "direction": "in", "ts": "2026-11-09T10:01:00Z", "text": "and the charts?",
           "client_message_id": "m-2"}
    dialogue_store.append(tmp_path, "chat", row)
    assert dialogue_store.range_coverage(tmp_path, "chat")["pending"] == 1
    _route(ctx, "m-2", chat_id=chat, row=row)
    address = format_address(row_address(row))
    assert "m-2:root-a" in _mail(tmp_path, "root-a")
    assert _mail(tmp_path, "root-a-helper")[f"relay:carry:{address}:root-a-helper"]["host_carried"] == {"went_to": ""}
    assert _mail(tmp_path, "root-b-helper")[f"relay:carry-context:{address}:root-b-helper"]["host_carried"] == {
        "went_to": "root-a"}
    dialogue_test.import_all(tmp_path)
    # A tell_task quoting a Main row to an independent root: its helper holds the row at the steer.
    main_row = {"chat_id": 1, "direction": "in", "ts": "2026-11-09T10:02:00Z", "text": "Tell them: ship Friday",
                "client_message_id": "m-3"}
    dialogue_store.append(tmp_path, "chat", main_row)
    main_address = format_address(row_address(main_row))
    quotes, _error = quote_rows(context(tmp_path, main_row), [main_address])
    supervisor_ctx = _supervisor_ctx(tmp_path, [])
    supervisor_ctx.RUNNING, supervisor_ctx.persist_queue_snapshot = {"root-b": running["root-b"]}, lambda **_kw: True
    _handle_steer_task({"target_task_id": "root-b", "message": "yours now", "quotes": quotes, "relay_id": "r-3",
                        "routing_token": "r-3", "chat_id": 1, "client_message_id": "m-3",
                        "issuer": {"kind": "task", "task_id": "head"}}, supervisor_ctx)
    entry = _mail(tmp_path, "root-b-helper")[f"relay:carry:{main_address}:root-b-helper"]
    assert entry["host_carried"] == {"went_to": ""} and entry["owner_rows"][0]["text"] == main_row["text"]
    assert entry["source_task_id"] == "root-b"


def test_unlogged_owner_followup_still_reaches_its_reader_without_an_address(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import owner_relay, server_routing_context as routing
    from ouroboros.dialogue_evidence import read_room_source
    from ouroboros.projects_registry import create_project
    from supervisor import queue as q
    from tests.test_project_routing_v664 import _ctx as routing_ctx
    from tests.test_routing_root_snapshot import _root, _route

    room = create_project(tmp_path, "receipt-room")
    chat, task_id = room["chat_id"], "reader"
    task = _root(task_id, chat_id=chat, project_id=room["id"], drive_root=str(tmp_path))
    ctx = routing_ctx(tmp_path, running={task_id: {"task": task, "started_at": 1.0}})
    write_task_result(tmp_path, task_id, "running", delegation_role="root", root_task_id=task_id)
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))
    source_reads, receipts = [], []
    monkeypatch.setattr(owner_relay, "_delivery_source", lambda *a, **kw: source_reads.append(a))
    bridge = SimpleNamespace(send_routing_ack=lambda _room, **receipt: receipts.append(receipt))

    _route(ctx, "unlogged-followup", chat_id=chat, bridge=bridge)

    [mail] = _mail(tmp_path, task_id).values()
    assert mail["text"] == "how is it going?" and mail["origin_suppressed"] is True
    assert "origin_message_ref" not in mail
    [receipt] = receipts
    assert receipt["status"] == "delivered" and receipt["client_message_id"] == ""
    assert "source_row_address" not in receipt
    source = read_room_source(tmp_path, chat, task_id=task_id)
    [delivery] = [row for row in source["rows"] if row["stream"] == "mailbox"]
    assert delivery["text"] == mail["text"] and "row_address" not in delivery
    reader = _ctx(tmp_path, task_id)
    reader.current_chat_id, reader.task_metadata = chat, {"root_task_id": task_id}
    messages = [{"role": "user", "content": "your assignment"}]
    _round_top(reader, messages)
    assert mail["text"] in _said(messages) and not getattr(reader, "_held_owner_messages", None)
    assert "source_row_address" not in reader.last_owner_delivery and source_reads == []


@pytest.mark.parametrize("receipt_before_body", [False, True])
def test_frames_the_receipt_could_not_send_wait_for_the_body_which_sends_them_once_the_engine_answers(
        tmp_path, monkeypatch, receipt_before_body):
    """An engine that cannot be discovered at receipt sends nothing: the host writes the frames ahead (``prepared``,
    untold). A relay published without any body leaves the same durable obligation as a receipt beside a live
    body. Its next observation pass sends one frame per row and run. The starter's round top stays the
    idempotent catch-up: it sends nothing the body ended and tells the outcome once."""
    import time

    from ouroboros import delegate_collection, delegate_custody_current as current
    from ouroboros import delegate_message_store as frames, delegate_feed
    from ouroboros.gateways import claudexor as gw

    row, address = _tree(tmp_path)

    class Engine:  # the body's observing transport: every held run answers that it runs
        def get_run(self, run_id, timeout_sec=None):
            return {"summary": {"runId": run_id, "state": "running", "effectiveAccess": "readonly"}, "lastSeq": 1,
                    "pendingInteractions": []}

        def close(self):
            pass

    def undiscovered(*_a, **_k):
        raise gw.ClaudexorUnavailable("daemon_not_discovered", "no descriptor")

    def written(run_id):
        return [(f["outcome"], f.get("untold")) for f in frames.placed_words(
            frames.starter(tmp_path, current.run(tmp_path, run_id)), run_id)]

    def until(predicate):
        deadline = time.monotonic() + 10
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.02)
        return predicate()

    monkeypatch.setattr(delegate_feed, "_TICK_SEC", 0.05)  # the body's pass, quickened
    monkeypatch.setattr(gw, "ClaudexorGateway", undiscovered)
    if receipt_before_body:
        from ouroboros import owner_relay
        from tests.test_owner_relay import context

        assert delegate_collection.body_runtime(tmp_path) is None
        quotes, error = owner_relay.quote_rows(context(tmp_path, row), [address])
        assert not error
        relay, _ = owner_relay.write_relay(tmp_path, "t-root", relay_id="outside-body", note="Carry these words",
                                          quotes=quotes, chat_id=1, teller_task_id="teller")
        threads, carry = [], owner_relay.carry_relay_at_receipt
        monkeypatch.setattr(owner_relay, "carry_relay_at_receipt",
                            lambda *args: threads.append(carry(*args)) or threads[-1])
        owner_relay.publish_relay(tmp_path, "t-root", relay, None)
        assert len(threads) == 1 and threads[0] is not None
        threads[0].join(10)
        assert not threads[0].is_alive()
        assert written("run-live") == written("run-root") == [("prepared", True)]
    runtime = delegate_collection.start_body_runtime(tmp_path, gateway_factory=Engine)
    try:
        if not receipt_before_body:
            _receive(tmp_path)
        assert written("run-live") == written("run-root") == [("prepared", True)], "written ahead, nothing sent"
        assert written("run-review") == written("run-foreign") == []
        assert until(lambda: runtime.observation("run-live").get("answered"))
        assert frames.pending_runs(tmp_path, ("run-live", "run-root")) == {"run-live", "run-root"}
        stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
        assert until(lambda: not frames.pending_runs(tmp_path, ("run-live", "run-root"))), "the body sends what receipt could not"
    finally:
        delegate_collection.stop_body_runtime(tmp_path, wait=True)
    posted = {(run, addr, line) for run, _key, addr, line in _posts(stub)}
    assert {("run-live", address, row["text"]), ("run-root", address, row["text"])} <= posted
    assert written("run-live") == written("run-root") == [("delivered", True)], "one frame each, ended, untold"
    sent = len(stub.posts)
    nanny, messages = _nanny(tmp_path), [{"role": "user", "content": "your assignment"}]
    _round_top(nanny, messages)
    assert len(stub.posts) == sent, "the round top sends nothing the body ended"
    assert _said(messages).count(f"[Host fact: my human's row {address} for session run run-live: delivered]") == 1


def test_the_roots_drain_carries_its_direct_reply_to_its_members_once_as_any_row_and_wakes_them(tmp_path):
    """My human's Reply addressed to a root has one recipient, the root, which answers it. The root's own drain
    catch-up (here with no carriage at receipt before it) gives each live member one copy as any row that reached
    the work (``carry``, ``reached this work``, no answer owed): a sleeping helper wakes, and a second pass adds
    nothing. Beside it, a row the source room answered while the root could not (``handled_by_source_room``) goes down
    as passive context: one ``carry-context`` copy that wakes no one and owes nothing."""
    from ouroboros.loop_messages import owner_authority_kinds
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.model_sleep import wake_reason
    from ouroboros.owner_mailbox import _mailbox_path, passive_mail
    from ouroboros.owner_relay import ROUTED_BY_HEAD, carry_to_members, owner_quote, write_relay

    said = {}
    for name, ts, text in (("reply", "2026-11-23T10:00:00+00:00", "Only for the root"),
                           ("answered", "2026-11-23T09:00:00+00:00", "Said while it was paused")):
        row = {"chat_id": 1, "direction": "in", "ts": ts, "text": text, "client_message_id": f"m-{name}"}
        dialogue_store.append(tmp_path, "chat", row)
        said[name] = (row, format_address(row_address(row)))
    (reply, address), (answered, handled) = said["reply"], said["answered"]
    write_task_result(tmp_path, "t-root", "running", delegation_role="root", root_task_id="t-root")
    write_task_result(tmp_path, "t-nanny", "running", delegation_role="subagent", parent_task_id="t-root",
                      root_task_id="t-root")
    root = _ctx(tmp_path, "t-root")
    root.task_metadata, root._owner_directives, root.task_attempt = {"root_task_id": "t-root"}, [], 1
    write_relay(tmp_path, "t-root", relay_id=f"work-reply:{address}", note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, reply, address=address)], canonical_root=tmp_path, work_reply=True)
    write_relay(tmp_path, "t-root", relay_id=f"handled:work-reply:{handled}", note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, answered, address=handled)], canonical_root=tmp_path,
                host_carried={"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True})
    assert not wake_reason(_nanny(tmp_path), {"any_mail": True})  # asleep: nothing for it yet
    _drain_incoming_messages([], queue.Queue(), tmp_path, "t-root", None, set(), owner_ctx=root)
    for _ in range(2):
        carry_to_members(root, delivered=True)
        assert root._carriage_memo["failed"] is False
    mail = _mail(tmp_path, "t-nanny")
    assert set(mail) == {f"relay:carry:{address}:t-nanny", f"relay:carry-context:{handled}:t-nanny"}
    assert _mailbox_path(tmp_path, "t-nanny").read_text(encoding="utf-8").count("\n") == 2, "each row once"
    entry, context = mail[f"relay:carry:{address}:t-nanny"], mail[f"relay:carry-context:{handled}:t-nanny"]
    carried = entry["host_carried"]
    assert carried["went_to"] == "" and not {"context_only", "handled_by_source_room", "work_reply"} & set(carried)
    assert entry["source_task_id"] == "t-root" and not entry.get("work_reply")
    assert context["host_carried"] == {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True}
    assert owner_authority_kinds([entry]) == ["relay_entry"] and owner_authority_kinds([context]) == []
    assert not passive_mail(entry) and passive_mail(context), "the Reply is the work's input; the room's answer is not"
    assert wake_reason(_nanny(tmp_path), {"any_mail": True}) == "control:relay_entry"


def _held_with_a_reply(tmp_path):
    """The root of ``_tree`` holding the ordinary row, my human's direct Reply to it as ``inject_relay`` holds it (a
    row that reached the work, owed only by the root), and a row its source room answered while it could not
    (passive context for its tree). Returns ``(root, ordinary address, reply address, answered address)``."""
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_relay import ROUTED_BY_HEAD, owner_quote, retain_owner_message, write_relay

    row, address = _tree(tmp_path)
    reply = {"chat_id": 1, "direction": "in", "ts": "2026-11-23T10:00:00+00:00", "text": "Only for the root",
             "client_message_id": "m-2"}
    answered = {"chat_id": 1, "direction": "in", "ts": "2026-11-23T09:00:00+00:00", "text": "Said while it was paused",
                "client_message_id": "m-3"}
    for said in (reply, answered):
        dialogue_store.append(tmp_path, "chat", said)
    reply_address, handled = (format_address(row_address(said)) for said in (reply, answered))
    root = _ctx(tmp_path, "t-root")
    root.task_metadata, root._owner_directives, root.task_attempt = {"root_task_id": "t-root"}, [], 1
    retain_owner_message(root, row)
    write_relay(tmp_path, "t-root", relay_id=f"work-reply:{reply_address}", note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, reply, address=reply_address)], canonical_root=tmp_path, work_reply=True)
    write_relay(tmp_path, "t-root", relay_id=f"handled:work-reply:{handled}", note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, answered, address=handled)], canonical_root=tmp_path,
                host_carried={"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True})
    _drain_incoming_messages([], queue.Queue(), tmp_path, "t-root", None, set(), owner_ctx=root)
    return root, address, reply_address, handled


def test_the_round_top_frames_a_direct_reply_into_the_roots_session_as_any_row_and_never_a_room_answered_row(
        tmp_path, monkeypatch):
    """The catch-up agrees with the receipt: the root's round top sends its own session the ordinary row and my human's
    Reply to it alike, a lost frame replaying its recorded bytes, and nothing for the row its source room answered,
    whose words its session reads with its next continuation."""
    from ouroboros import delegate_interactions as interactions, owner_relay
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    root, address, reply_address, handled = _held_with_a_reply(tmp_path)
    held = owner_relay.held_owner_messages(root)
    assert held[reply_address]["carried"] == {"went_to": "", "work_reply": True}
    assert held[handled]["carried"]["handled_by_source_room"] is True
    lost = _install(monkeypatch, _Stub(error=ClaudexorUnavailable("daemon_unreachable", "reset", status_code=503)))
    first = interactions.place_rows_into_runs(root)
    sent = _posts(lost)
    assert sorted((run, addr) for run, _key, addr, _text in sent) == sorted(
        [("run-root", address), ("run-root", reply_address)]), "both rows that reached the work, to its own session"
    for owed in (address, reply_address):
        assert any(f"{owed} for session run run-root: delivery_unknown" in line for line in first)
    assert not any(handled in line for line in first)
    delivered = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    assert sorted(interactions.place_rows_into_runs(root)) == sorted(
        f"[Host fact: my human's row {owed} for session run run-root: delivered]" for owed in (address, reply_address))
    assert sorted(_posts(delivered)) == sorted(sent), "each frame already owed goes again as it was recorded"
    assert interactions.place_rows_into_runs(root) == [] and len(delivered.posts) == 2, "ended: nothing again"
    assert handled not in {addr for _run, _key, addr, _text in _posts(delivered)}


def test_an_open_session_takes_a_direct_reply_live_and_a_room_answered_row_only_with_its_continuation(
        tmp_path, monkeypatch):
    """A helper's session hears my human's Reply to its work as it hears any row that reached the work: its starter
    (the nanny) holds the copy as addressed to its work and frames it into its live session, ``unsupported`` where the
    route takes no live input; the continuation it starts carries the words as well. The row the source room answered
    is the whole scope of a passive row's delivery to a session: held as context, no live frame, its words in the
    next continuation only."""
    from ouroboros import delegate_message_store as frames
    from ouroboros.delegate_continuation import continuation_words

    root, address, reply_address, handled = _held_with_a_reply(tmp_path)
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""},
                                       harnesses=[_row(), _row("deaf-route", live_input="none")]))
    nanny, messages = _nanny(tmp_path), [{"role": "user", "content": "your assignment"}]
    controls = _round_top(nanny, messages)  # its drain holds what the root's drain carried; its round top frames
    assert sorted(controls["owner_carried_addressed"]) == sorted([address, reply_address])
    said = _said(messages)
    assert "carried to this work by the host (reached this work)" in said and "Only for the root" in said
    assert "the source room handles the answer; context only" in said and "Said while it was paused" in said
    assert sorted(addr for run, _key, addr, _text in _posts(stub) if run == "run-live") == sorted([address, reply_address])
    assert handled not in {addr for _run, _key, addr, _text in _posts(stub)}, "the room's answered row is no frame"
    assert {(f["frame"]["owner_words"]["address"], f["outcome"]) for f in frames.placed_words(nanny, "run-deaf")} == {
        (address, "unsupported"), (reply_address, "unsupported")}
    tail = continuation_words(nanny)
    assert "Only for the root" in tail and "chat 1 / m-2" in tail and "Said while it was paused" in tail
    assert "Only for the root" in continuation_words(root), "the root's own session reads it as well"


def test_unconfirmed_room_copy_reaches_late_members_and_continuations_without_live_frames(tmp_path, monkeypatch):
    from ouroboros import delegate_interactions, owner_relay, owner_words
    from ouroboros.delegate_continuation import continuation_words
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT

    row, address = _tree(tmp_path)
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""},
                                       harnesses=[_row(), _row("deaf-route", live_input="none")]))
    placements = []
    monkeypatch.setattr(delegate_interactions, "place_at_receipt", lambda *args: placements.append(args))
    owner_relay.carry_room_context(tmp_path, 1, "m-1", [{"task_id": "t-root"}], "chosen-root",
                                  source_ref=owner_relay.owner_row_source(row)[0], delivery_unconfirmed=True)
    quiet = {"went_to": "chosen-root", "context_only": True, "delivery_unconfirmed": True, PROJECT_REPLY_CONTEXT: True}
    assert _mail(tmp_path, "t-nanny")[f"relay:carry-context:{address}:t-nanny"]["host_carried"] == quiet
    write_task_result(tmp_path, "t-later", "scheduled", delegation_role="subagent", parent_task_id="t-root",
                      root_task_id="t-root")
    root = _ctx(tmp_path, "t-root")
    root.task_metadata, root.task_attempt = {"root_task_id": "t-root"}, 1
    root_messages = [{"role": "user", "content": "your assignment"}]
    _round_top(root, root_messages)
    assert _mail(tmp_path, "t-later")[f"relay:carry-context:{address}:t-later"]["host_carried"] == quiet
    assert len(_mail(tmp_path, "t-nanny")) == 1, "the drain must not duplicate the earlier host copy"
    assert "delivery to chosen-root unconfirmed; context only" in _said(root_messages)

    nanny, messages = _nanny(tmp_path), [{"role": "user", "content": "your assignment"}]
    _round_top(nanny, messages)
    assert row["text"] in _said(messages) and "delivery to chosen-root unconfirmed; context only" in _said(messages)
    born = owner_words.governing_words_for_schedule(nanny)[owner_words.FIELD]
    assert [(item["text"], item["carrier"]) for item in born] == [(row["text"], "went to chosen-root (unconfirmed)")]
    tail = continuation_words(nanny)
    assert row["text"] in tail and "went to chosen-root (unconfirmed)" in tail
    assert not placements and not _posts(stub), "neither the receipt nor a later drain sends session input live"


@pytest.mark.parametrize("passive", [{"context_only": True}, {"handled_by_source_room": True}])
def test_a_passive_row_takes_no_frame_where_frames_are_chosen_and_the_same_row_ordinary_takes_one(tmp_path, monkeypatch, passive):
    """One boundary for both placers: the row's carriage decides. Passive (``member_carriage``), the host's receipt
    thread frames it into no open session; the same row ordinary is framed into every open session of the tree on a
    route with live input."""
    from ouroboros import delegate_interactions as interactions
    from ouroboros.owner_relay import owner_quote

    row, address = _tree(tmp_path)
    quote = owner_quote(tmp_path, row, address=address)
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""},
                                       harnesses=[_row(), _row("deaf-route", live_input="none")]))
    for quiet in (passive, {}):
        thread = interactions.place_at_receipt(tmp_path, "t-root", [({address}, address, quote, "t-root", "", quiet)])
        assert thread is not None
        thread.join(10)
        assert not thread.is_alive()
        assert sorted(run for run, *_rest in _posts(stub)) == ([] if quiet else ["run-live", "run-root"])
