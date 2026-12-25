"""A final the mind selects after it already spoke is new speech where its connector declares no in-conversation send
tool (a peer URL, mail recipients); where it does (``records_room``: the Slack, Telegram, GitHub, AgentRQ shape) the
finish is the turn's record and people hear only what it sends (owner 06.11, 2A). Silence and handoffs stay explicit.

The real Host routes, skill token, place admission, turn gate, production agent bootstrap,
registered ``finish_task``, loop finalization, current place state and Safety check, terminal
pipeline, replay and work polls run with a scripted model. ``Transport`` mirrors the installed
Telegram adapter without importing Hub code: its tool queues a provider send that its worker
delivers and reports through the Host's own receipt writer (an interim acknowledgement, a
multipart or formatted text, a file without a caption, a reaction), ``submit`` is
``custody.record_submission`` and ``poll`` is ``runtime.process_one_work`` over ``host.poll``.
Each output identity is sent once. Nothing leaves the process; no provider is contacted.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from ouroboros import places
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.presence_runner import _read_previous_turn, run_presence_turn
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.registry import ToolEntry
from tests._cases import chosen_rows

TOKEN = "explicit-final-token"
HEADERS = {"X-Skill-Token": TOKEN}
KEY = "chat:a:r:0"
ACK = "On it: checking the three services now."
FINAL = "All three services are healthy; the nightly backup finished at 03:10."
RESULT = "Report: all three services are healthy."
NOTE = "Sent the full report through the transport; nothing more to say here."
CHILD = "work-explicit-final-child"
CHILD_ANSWER = "The independent audit found no drift."
SEND_SCHEMA = {"name": "bridge_send", "description": "Queue one provider send in this conversation.",
               "parameters": {"type": "object", "properties": {
                   "text": {"type": "string"}, "kind": {"type": "string"}, "parts": {"type": "integer"},
                   "format": {"type": "string"}, "state": {"type": "string"}, "thread_id": {"type": "string"},
                   "conversation_id": {"type": "string"},
                   "foreign_task": {"type": "string"}, "request_id": {"type": "string"}}}}
# The same transport under the connector's own declared surface name: ``records_room`` publishes its declaration.
RECORDS_SEND = extension_surface_name("bridge", "send")
# A Slack-shaped reaction door: it names the account, conversation and message, never the thread (``gesture_room``).
RECORDS_REACT = extension_surface_name("bridge", "react")
REACT_SCHEMA = {"name": RECORDS_REACT, "description": "React to one message.",
                "parameters": {"type": "object", "properties": {
                    "account_id": {"type": "string"}, "conversation_id": {"type": "string"},
                    "message_id": {"type": "string"}, "emoji": {"type": "string"}}}}
RECORD_NOTE = "[FOCUS_FINISH_IS_A_RECORD]"


class Transport:
    """The installed adapter's custody contract, in process; ``provider`` is every physical send."""

    def __init__(self):
        self.client = self.recorder = None
        self.provider: list[dict] = []
        self.work: dict[str, str] = {}
        self.sent: set[str] = set()

    def tool(self, ctx, text="", kind="message", parts=1, format="plain", state="delivered",
             thread_id="", conversation_id="", foreign_task="", request_id="send"):
        """The connector's tool queues; its outbox worker sends and reports (here before returning)."""
        if text == "BOOM":  # the connector's own typed failure: an ``is_error`` result the finish must still read
            from ouroboros.tools.tool_result import ToolResult
            return ToolResult(status="error", code="TOOL_ERROR", text="provider rejected the send")
        event = ctx.task_metadata["presence"]["event"]
        chunks = text.split("|") if parts > 1 else [text]
        message = ({"kind": "operation", "method": "setMessageReaction", "reaction": [{"type": "emoji", "emoji": "\U0001F44D"}]}
                   if kind == "reaction" else {"kind": kind, **({"file_name": "report.pdf"} if kind == "document" else {})})
        for part, chunk in enumerate(chunks):
            self.provider.append({"origin": "tool", "kind": kind, "text": chunk, "thread_id": thread_id})
            self.recorder.record("bridge", receipt(f"tool:{request_id}", str(part), chunk, state=state, fmt=format,
                                                   message=message, thread_id=thread_id, origin="tool",
                                                   task_id=foreign_task or ctx.task_id, source=event["source_event_id"]))
        return json.dumps({"ok": True, "state": "queued", "request_id": request_id})

    def react(self, ctx, conversation_id="", message_id="", emoji="", account_id=""):
        """The provider reaction itself; a gesture is not speech and leaves no text."""
        self.provider.append({"origin": "tool", "kind": "reaction", "text": "", "message_id": message_id, "emoji": emoji})
        return json.dumps({"ok": True, "state": "delivered", "message_id": message_id})

    def deliver(self, identity, text, task_id, source):
        """One automatic send per output identity, reported through the real receipt route."""
        if identity in self.sent:
            return
        self.sent.add(identity)
        self.provider.append({"origin": "automatic", "kind": "message", "text": text, "thread_id": ""})
        reply = self.client.post("/presence/delivery", headers=HEADERS, json=receipt(
            identity, "0", text, origin="automatic", task_id=task_id, source=source))
        assert reply.status_code == 200 and reply.json()["recorded"] is True, reply.text

    def submit(self, event_id, body):
        assert body["ok"] is True and body["outcome"] in {"message", "silent", "tool_delivered", "deferred"}
        if body["text"] and body["outcome"] in {"message", "deferred"}:
            self.deliver(body.get("output_ref") or f"presence:{event_id}:turn", body["text"], body["turn_ref"], event_id)
        observed = body.get("continuation_ref") or (body["work_ref"] if body["outcome"] == "deferred" else "")
        assert observed or body["outcome"] != "deferred", "deferred submission requires work_ref"
        if observed:
            self.work[observed] = event_id
        if body.get("continuation_ref") and body["work_ref"] and body["work_ref"] != body["continuation_ref"]:
            self.work[body["work_ref"]] = event_id

    def poll(self):
        for ref, event_id in list(self.work.items()):
            reply = self.client.get(f"/presence/work/{ref}", headers=HEADERS)
            assert reply.status_code in {200, 202}, reply.text
            body = reply.json()
            outputs = list(body.get("outputs") or [])
            if body.get("output_ref") and body.get("text"):
                outputs.append(body)
            for output in outputs:
                if output["outcome"] in {"message", "deferred"} and output.get("text"):
                    self.deliver(output["output_ref"], output["text"], ref, event_id)
            child = next((value for value in (body.get("child_work_ref"), body.get("work_ref"))
                          if value and value not in {ref, body.get("turn_ref")}), "")
            if child:
                self.work.setdefault(child, event_id)
            if body["status"] in {"completed", "failed", "cancelled"}:
                if body["outcome"] in {"message", "deferred"} and body.get("text") and not body.get("output_ref"):
                    self.deliver(f"presence-work:{ref}", body["text"], ref, event_id)
                del self.work[ref]

    def texts(self, origin=None):
        return [row["text"] for row in self.provider if origin in (None, row["origin"])]


def receipt(delivery_id, part, text, *, state="delivered", fmt="plain", message=None, thread_id="",
            origin="tool", task_id="", source=""):
    return {"schema_version": 1, "delivery_id": delivery_id, "part_id": part, "state": state,
            "provider": "chat", "account_id": "a", "conversation_id": "r", "thread_id": thread_id,
            "text": text, "format": fmt, "message": message or {"kind": "message"},
            "origin": {"kind": origin, "task_id": task_id, "source_event_id": source}}


def call(name, arguments, identifier=None):
    return {"content": None, "tool_calls": [{"id": identifier or name, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments)}}]}


def send(tool="bridge_send", **arguments):
    return call(tool, arguments, "send-" + str(arguments.get("request_id", "send")))


def record_send(**arguments):
    """A send through the connector's declared door into this conversation (``records_room``)."""
    return send(RECORDS_SEND, conversation_id="r", **arguments)


def finish(**arguments):
    return call("finish_task", {"action": "finish", **arguments}, "finish")


@pytest.fixture
def room(tmp_path, monkeypatch):
    from ouroboros.presence_carrier import set_presence_runner
    from tests.conversation_carrier_support import host_lane, join_host_lane_carriers
    from tests.test_host_service_api import _seed_token
    from tests.test_presence_continuation_bootstrap import install_bootstrap_harness, wait_for

    data = tmp_path / "data"
    host_lane(monkeypatch, data)  # a Host serving alone: no supervisor queue of its own
    h = install_bootstrap_harness(monkeypatch, data, review_mode="off")
    _seed_token(data, skill="bridge", token=TOKEN, permissions=["presence"], manifest_permissions=["presence"])
    place = places.connect_place(data, connector="bridge", provider="chat", account_id="a",
                                 conversation_id="r", wakes=["mention"])
    transport = Transport()

    def factory(**kwargs):
        agent = h.factory(**kwargs)
        agent.tools.register(ToolEntry(name="bridge_send", schema=SEND_SCHEMA, handler=transport.tool,
                                       timeout_sec=30, safety_policy="skip"))
        agent.tools.register(ToolEntry(name=RECORDS_SEND, schema={**SEND_SCHEMA, "name": RECORDS_SEND}, handler=transport.tool,
                                       timeout_sec=30, safety_policy="skip"))
        agent.tools.register(ToolEntry(name=RECORDS_REACT, schema=REACT_SCHEMA, handler=transport.react,
                                       timeout_sec=30, safety_policy="skip"))
        return agent

    app = create_host_service_app(data, presence_runner=lambda **kw: run_presence_turn(
        repo_dir=h.repo, drive_root=data, agent_factory=factory, **kw))
    with TestClient(app) as client:
        transport.client, transport.recorder = client, app.state.host_service_context.presence_deliveries
        yield SimpleNamespace(h=h, data=data, place=place, client=client, transport=transport)
        # The room's turns end and their carriers settle before its Host, tables and roots are given back.
        h.release.set()
        wait_for(lambda: not app.state.host_service_context.presence_turns.live(), timeout=60, what="the room's turns")
        join_host_lane_carriers()
    set_presence_runner(data, None)


@pytest.fixture
def records_room(room, monkeypatch):
    """The room whose connector declares an in-conversation ``effect: message`` tool (targets within account,
    conversation and thread): a focus's finish here is its record, never posted."""
    from ouroboros import extension_registry_state as registry

    manifest = SimpleNamespace(raw_extra={"tools": [{"name": "send", "effect": "message", "target": ["conversation_id"],
                                                     "conversation": "conversation_id", "thread": "thread_id"}]})
    bundle = registry._ExtensionRegistrations(generation_digest="g1", loaded_skill=SimpleNamespace(manifest=manifest))
    monkeypatch.setitem(registry._tools, RECORDS_SEND, {"skill": "bridge", "extension_generation": "g1"})
    monkeypatch.setitem(registry._extensions, "bridge", bundle)
    return room


@pytest.fixture
def gesture_room(room, monkeypatch):
    """``records_room`` whose connector also declares a reaction door that names no thread."""
    from ouroboros import extension_registry_state as registry

    manifest = SimpleNamespace(raw_extra={"tools": [
        {"name": "send", "effect": "message", "target": ["conversation_id"], "conversation": "conversation_id",
         "thread": "thread_id"},
        {"name": "react", "effect": "gesture", "target": ["account_id", "conversation_id"],
         "conversation": "conversation_id", "message": "message_id"}]})
    bundle = registry._ExtensionRegistrations(generation_digest="g1", loaded_skill=SimpleNamespace(manifest=manifest))
    for name in (RECORDS_SEND, RECORDS_REACT):
        monkeypatch.setitem(registry._tools, name, {"skill": "bridge", "extension_generation": "g1"})
    monkeypatch.setitem(registry._extensions, "bridge", bundle)
    return room


def turn(room, event_id="chat:a:1", version=0, reporting=1, text="Please check the three services.", client=None,
         thread_id=""):
    payload = {"event": {"source_event_id": event_id, "provider": "chat", "account_id": "a",
                         "conversation_id": "r", "thread_id": thread_id, "conversation_key": "ignored-by-host",
                         "actor": {"platform_actor_id": "person"}, "conversation": {},
                         "message": {"message_id": event_id}, "text": text, "facts": ["mention"]},
               **({"delivery_reporting_version": 1} if reporting else {}),
               **({"continuation_version": version} if version else {})}
    reply = (client or room.client).post("/presence/turn", json=payload, headers=HEADERS)
    assert reply.status_code == 200, reply.text
    return reply.json()


def settle(room, body, event_id="chat:a:1"):
    """Submit like the adapter, then poll until every observed reference has settled."""
    import time

    room.transport.submit(event_id, body)
    deadline = time.monotonic() + 60
    while room.transport.work and CHILD not in room.transport.work and time.monotonic() < deadline:
        room.transport.poll()
        time.sleep(0.02)
    assert not set(room.transport.work) - {CHILD}, "an author's reference never settled"
    view = room.client.get(f"/presence/work/{body['turn_ref']}", headers=HEADERS).json()
    return view, load_task_result(room.data, body["turn_ref"])


def pointer_of(room, ref, seconds=60):
    """The turn thread writes its pointer just after its terminal row, which a version-2 poll can see first."""
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pointer = _read_previous_turn(room.data, KEY) or {}
        if pointer.get("task_id") == ref and not pointer.get("continuing"):
            return pointer
        time.sleep(0.02)
    raise AssertionError("the turn's pointer never landed")


def receipts(room, task_id):
    from ouroboros import dialogue_store

    return [entry.row for entry in dialogue_store.iter_rows(room.data, "chat")
            if entry.row.get("type") == "presence_delivery" and entry.row.get("task_id") == task_id]


INTERIM = {
    "ack": {"text": ACK},
    "multipart": {"text": "Checking the API|then the database", "parts": 2},
    "formatted": {"text": "<b>Checking</b> the services", "format": "html"},
    "document": {"text": "", "kind": "document"},
    "reaction": {"text": "", "kind": "reaction"},
    "accepted": {"text": ACK, "state": "accepted"},
    "uncertain": {"text": ACK, "state": "uncertain"},
}


@pytest.mark.parametrize("interim,version", chosen_rows([
    *((name, 0) for name in INTERIM), ("ack", 1), ("ack", 2), ("reaction", 2)], 0, 1, 9))
def test_a_final_after_interim_speech_is_new_speech_once(room, interim, version):
    room.h.script = [send(**INTERIM[interim]), finish(answer=FINAL)]
    body = turn(room, version=version)
    if version == 2:  # the early envelope is custody, never this author's speech
        assert (body["status"], body["outcome"], body["text"], body["continuation_ref"]) == (
            "continuing", "deferred", "", body["turn_ref"])
    else:
        assert (body["status"], body["outcome"], body["text"]) == ("completed", "message", FINAL)
    view, stored = settle(room, body)
    assert (view["status"], view["outcome"], view["text"]) == ("completed", "message", FINAL)
    assert stored["metadata"]["presence_outcome"] == "message"
    assert stored["metadata"]["presence_result_text"] == FINAL
    interim_texts = INTERIM[interim]["text"].split("|") if INTERIM[interim].get("parts") else [INTERIM[interim]["text"]]
    assert room.transport.texts() == [*interim_texts, FINAL], "the final is spoken once, after the interim send"
    calls = room.h.calls
    assert turn(room, version=version) == body and room.h.calls == calls == 2  # replay: no generation, no resend
    settle(room, body)
    assert room.transport.texts().count(FINAL) == 1
    pointer = pointer_of(room, body["turn_ref"])
    confirmed = [text for text in interim_texts if text and INTERIM[interim].get("state") != "uncertain"]
    # A version-2 transport can report the final's own receipt before the turn writes this pointer.
    assert pointer["message"] == FINAL and [text for text in pointer["transport_sends"] if text != FINAL] == confirmed


@pytest.mark.parametrize("version", [0, 1, 2])
def test_a_records_only_final_after_an_ack_returns_once_then_stays_the_record(records_room, version):
    """The 30.10 class in its loud form: the ack went out, the final is not posted; the finish comes back once with
    the ack listed and the way to send, and the next finish is the turn's record (outcome silent, text on the card)."""
    room = records_room
    room.h.script = [record_send(text=ACK), finish(answer=FINAL), finish(answer=FINAL)]
    body = turn(room, version=version)
    view, stored = settle(room, body)
    assert (view["outcome"], view["text"]) == ("silent", "") and stored["metadata"]["presence_outcome"] == "silent"
    assert room.transport.texts() == [ACK], "nothing but the explicit send reaches the person"
    assert stored["result"] == FINAL and stored["wake_silent"] is True  # the record on the card; the wake ended quiet
    assert room.h.calls == 3
    note = json.dumps(room.h.inputs[-1], ensure_ascii=False)
    assert RECORD_NOTE in note and ACK in note and RECORDS_SEND in note
    assert "do not resend while its outcome is unknown" in note
    assert "only if you know they were not sent here" in note and "Finish again to keep this text as your record" in note
    assert "A non-silent finish_task answer is posted" not in note  # the posting-form facts do not apply here
    pointer = pointer_of(room, body["turn_ref"])
    assert (pointer["outcome"], pointer["message"], pointer["finish_note"], pointer["transport_sends"]) == ("silent", "", FINAL, [ACK])


def test_a_send_riding_with_a_records_only_finish_is_accepted_and_a_failed_one_is_read_first(records_room):
    room = records_room
    riding = {"content": None, "tool_calls": [*record_send(text=RESULT)["tool_calls"], *finish(answer=FINAL)["tool_calls"]]}
    room.h.script = [riding]
    view, stored = settle(room, turn(room))
    assert (view["outcome"], view["text"]) == ("silent", "") and room.transport.texts() == [RESULT]
    assert stored["result"] == FINAL and room.h.calls == 1, "a well-formed turn pays no extra round"
    assert RECORD_NOTE not in json.dumps(room.h.inputs, ensure_ascii=False)
    failing = {"content": None, "tool_calls": [*record_send(text="BOOM", request_id="boom")["tool_calls"], *finish(answer=FINAL)["tool_calls"]]}
    room.h.script = [failing, finish(answer=FINAL), finish(answer=FINAL)]
    seen, calls = len(room.h.inputs), room.h.calls
    view, stored = settle(room, turn(room, event_id="chat:a:2"), event_id="chat:a:2")
    rounds = [json.dumps(messages, ensure_ascii=False) for messages in room.h.inputs[seen:]]
    assert room.h.calls - calls == 3 and len(rounds) == 3, (room.h.calls - calls, len(rounds))
    assert "unobserved_tool_results" in rounds[1] and RECORD_NOTE not in rounds[1]  # the failed send is read, not a ride
    assert RECORD_NOTE in rounds[2], "then the wordy finish that sent nothing returns once"
    assert (view["outcome"], view["text"]) == ("silent", "") and room.transport.texts() == [RESULT]  # BOOM never left


@pytest.mark.parametrize("place_thread", ["", "thread-3"])
def test_a_threadless_gesture_on_the_waking_message_in_a_thread_rides_and_any_other_target_is_read_first(
        gesture_room, place_thread):
    """The reaction door names no thread, so its call addresses ``chat:a:r:0`` while the waking message lives in
    thread ``thread-3``. Its exact message, conversation and account make it this turn's gesture, also where the Place
    itself is that thread (a migrated legacy binding, ``places_migration``) and so no Place row claims the threadless
    call. A reaction on another message, conversation or account is an ordinary result the finish must read first."""
    from dataclasses import replace

    room = gesture_room
    if place_thread:
        places._write(room.data, room.place.place_id, lambda row: replace(row, thread_id=place_thread))
    react = call(RECORDS_REACT, {"conversation_id": "r", "message_id": "chat:a:1", "emoji": "eyes"}, "react")
    room.h.script = [{"content": None, "tool_calls": [*react["tool_calls"], *finish(answer=FINAL, silent=True)["tool_calls"]]}]
    view, stored = settle(room, turn(room, thread_id="thread-3"))
    assert (view["outcome"], view["text"]) == ("silent", "") and room.h.calls == 1, "a well-formed gesture pays no extra round"
    assert [row["message_id"] for row in room.transport.provider] == ["chat:a:1"] and room.transport.texts() == [""]
    rounds = json.dumps(room.h.inputs, ensure_ascii=False)
    assert "unobserved_tool_results" not in rounds and RECORD_NOTE not in rounds
    foreign = [{"conversation_id": "r", "message_id": "chat:a:other"},
               {"conversation_id": "elsewhere", "message_id": "chat:a:3"},
               {"conversation_id": "r", "message_id": "chat:a:4", "account_id": "b"}]
    for number, target in enumerate(foreign, start=2):
        elsewhere = call(RECORDS_REACT, {**target, "emoji": "eyes"}, "react")
        room.h.script = [{"content": None, "tool_calls": [*elsewhere["tool_calls"], *finish(answer=FINAL, silent=True)["tool_calls"]]},
                         finish(answer=FINAL, silent=True)]
        seen, calls = len(room.h.inputs), room.h.calls
        settle(room, turn(room, event_id=f"chat:a:{number}", thread_id="thread-3"), event_id=f"chat:a:{number}")
        later = [json.dumps(messages, ensure_ascii=False) for messages in room.h.inputs[seen:]]
        assert room.h.calls - calls == 2 and "unobserved_tool_results" in later[1], (target, later[-1][-400:])
    assert [row["message_id"] for row in room.transport.provider] == ["chat:a:1", "chat:a:other", "chat:a:3", "chat:a:4"]


@pytest.mark.parametrize("then", ["finish", "prose"])
def test_a_prose_final_in_a_records_only_place_returns_the_note_once_then_the_finish_is_the_record(records_room, then):
    """Review R1 MAJOR-2: a tool-less final carries nothing that rides, so after an ack it gets the one return with the
    ack listed and the way to send; the finish that follows is the record, and the person hears only the ack. The note
    is one-shot facts, so an explicit finish_task and the same prose again both stand (no selection is owed)."""
    room = records_room
    after = finish(answer=FINAL) if then == "finish" else {"content": FINAL, "tool_calls": []}
    room.h.script = [record_send(text=ACK), {"content": FINAL, "tool_calls": []}, after]
    view, stored = settle(room, turn(room))
    assert (view["outcome"], view["text"]) == ("silent", "") and room.transport.texts() == [ACK]
    assert stored["result"] == FINAL and stored["wake_silent"] is True and room.h.calls == 3
    note = json.dumps(room.h.inputs[-1], ensure_ascii=False)
    assert RECORD_NOTE in note and ACK in note and RECORDS_SEND in note and FINAL not in room.transport.texts()
    rows = room.h.inputs[-1]  # the note's request carries the words it asks to send, as the model's own row before it
    at = next(index for index, row in enumerate(rows) if RECORD_NOTE in str(row.get("content")))
    assert (rows[at - 1].get("role"), rows[at - 1].get("content")) == ("assistant", FINAL), rows[at - 1]
    assert note.count(RECORD_NOTE) == 1, "the note is shown once"


def test_a_records_only_note_lets_the_model_send_the_answer_it_wrote_once(records_room):
    """Review round 2 (Grok, Astra 3): after an ack through the door the model writes its answer as prose; the note
    returns it once, and the model, which can only copy what its request shows, sends those exact words through the
    door with its finish. The person receives the answer once and the finish is the turn's silent record."""
    room = records_room

    def send_what_it_wrote(messages):
        written = [row.get("content") for row in messages
                   if row.get("role") == "assistant" and isinstance(row.get("content"), str)]
        words = next((text for text in reversed(written) if text.strip()), "")
        door = record_send(text=words, request_id="answer")["tool_calls"] if words else []
        return {"content": None, "tool_calls": [*door, *finish(answer=FINAL)["tool_calls"]]}

    room.h.script = [record_send(text=ACK), {"content": FINAL, "tool_calls": []}, send_what_it_wrote]
    view, stored = settle(room, turn(room))
    assert room.transport.texts() == [ACK, FINAL], "the answer reaches the person once, through the door"
    assert (view["outcome"], view["text"]) == ("silent", "") and stored["metadata"]["presence_outcome"] == "silent"
    assert stored["result"] == FINAL and room.h.calls == 3
    assert [RECORD_NOTE in json.dumps(rows, ensure_ascii=False) for rows in room.h.inputs] == [False, False, True]


def test_a_peer_message_at_the_final_drain_leaves_the_answer_once_before_the_record_note(records_room, monkeypatch):
    """Review round 3 (Astra 4): an independent task's message reaches the finish's final drain after the answer's
    provisional row, so that row stays in the transcript; the record note's request then holds the answer once, before
    the peer's message and the note, never a second copy of it."""
    from ouroboros import loop
    from ouroboros.owner_mailbox import write_task_message
    room = records_room
    peer, drain, injected = "The peer archive is available.", loop._drain_incoming_messages, []

    def peer_at_close(messages, incoming, root, task_id, *args, **kwargs):
        if not injected and messages[-1].get("role") == "assistant" and messages[-1].get("content") == FINAL:
            assert write_task_message(root, peer, task_id, source_task_id="synthetic-peer", provenance="independent_task")
            injected.append(True)
        return drain(messages, incoming, root, task_id, *args, **kwargs)

    monkeypatch.setattr(loop, "_drain_incoming_messages", peer_at_close)
    room.h.script = [record_send(text=ACK), {"content": FINAL, "tool_calls": []}, finish(answer=FINAL)]
    view, stored = settle(room, turn(room))
    rows = room.h.inputs[-1]
    answers = [index for index, row in enumerate(rows) if row.get("role") == "assistant" and row.get("content") == FINAL]
    notes = [index for index, row in enumerate(rows) if RECORD_NOTE in str(row.get("content"))]
    peers = [index for index, row in enumerate(rows) if peer in str(row.get("content"))]
    assert injected and len(answers) == len(peers) == len(notes) == 1 and answers[0] < peers[0] < notes[0], (
        answers, peers, notes)
    assert (view["outcome"], view["text"]) == ("silent", "") and room.transport.texts() == [ACK]


def test_a_prose_final_into_a_records_only_turn_keeps_the_owed_reply(records_room):
    """R3 on the prose path too: my human's Main message, already in the transcript, owes a reply; a tool-less
    records-only final is refused at the common exit like a silent finish would be, instead of ending the turn quietly
    with their message unanswered (a place send clears no Main debt)."""
    from ouroboros.owner_mailbox import write_owner_message
    room = records_room

    def owner_writes_then_send(_messages):
        write_owner_message(room.data, "One more thing.", room.h.agents[-1].tools._ctx.task_id, msg_id="owner-1")
        return record_send(text=ACK)

    room.h.script = [owner_writes_then_send, {"content": FINAL, "tool_calls": []}, finish(answer=FINAL), None]
    view, stored = settle(room, turn(room))
    assert "One more thing." in json.dumps(room.h.inputs[1], ensure_ascii=False), "their message reached the mind first"
    assert room.h.calls >= 3 and "owner_reply_owed" in json.dumps(room.h.inputs[2], ensure_ascii=False), "the prose final was refused"
    assert room.transport.texts() == [ACK] and stored["metadata"]["presence_outcome"] == "silent"


def test_a_main_message_into_a_records_only_turn_keeps_the_owed_reply(records_room):
    """R3: my human's Main message into the running focus owes a reply; a records-only finish is refused like a
    silent one would be, instead of ending quietly with their message unanswered."""
    from ouroboros.owner_mailbox import write_owner_message
    room = records_room

    def owner_writes_then_finish(_messages):
        write_owner_message(room.data, "One more thing.", room.h.agents[-1].tools._ctx.task_id, msg_id="owner-1")
        return finish(answer=FINAL)

    room.h.script = [owner_writes_then_finish, finish(answer=FINAL), None]
    view, stored = settle(room, turn(room))
    assert "owner_reply_owed" in json.dumps(room.h.inputs[1:], ensure_ascii=False)
    assert room.transport.texts() == [], "nothing is posted into the place"


def test_a_silent_records_only_place_keeps_the_held_draft(records_room):
    """R4: Silent keeps the draft in its own task, not in the room; records-only applies to Active only."""
    from ouroboros import dialogue_store
    room = records_room

    def silence_then_finish(_messages):
        places.edit_place(room.data, room.place.place_id, "set_state", author="owner", state="silent")
        return finish(answer=FINAL)

    room.h.script = [silence_then_finish]
    view, stored = settle(room, turn(room))
    assert (view["outcome"], view["text"]) == ("silent", "") and room.h.calls == 1
    held = [entry.row for entry in dialogue_store.iter_rows(room.data, "chat") if entry.row.get("held")]
    assert [row["text"] for row in held] == ["Reply held."] and "held_text" not in held[0]
    assert stored["result"] == FINAL
    assert RECORD_NOTE not in json.dumps(room.h.inputs, ensure_ascii=False)


@pytest.mark.parametrize("version", [0, 1, 2])
def test_explicit_silence_after_a_tool_delivered_the_result_adds_nothing(room, version):
    room.h.script = [send(text=RESULT), finish(silent=True, answer=NOTE)]
    body = turn(room, version=version)
    view, stored = settle(room, body)
    assert (view["outcome"], view["text"], view["output_ref"]) == ("silent", "", "")
    assert room.transport.texts() == [RESULT]
    assert stored["result"] == NOTE and stored["wake_silent"] is True  # the words stay internal
    pointer = pointer_of(room, body["turn_ref"])
    assert (pointer["outcome"], pointer["message"], pointer["finish_note"]) == ("silent", "", NOTE)
    assert pointer["transport_sends"] == [RESULT]


@pytest.mark.parametrize("version", [0, 1, 2])
def test_a_quiet_finish_keeps_an_admitted_handoff_pollable(room, version):
    from ouroboros.tools.control_routing import _finish_swarm_handoff

    def admit_then_finish(_messages):
        # Promotion admission is outside this fixture: retain its scheduled child and receipt.
        ctx = room.h.agents[-1].tools._ctx
        write_task_result(room.data, CHILD, "scheduled", delegation_role="root", root_task_id=CHILD,
                          description="Independent audit", metadata={"presence": dict(ctx.task_metadata["presence"])})
        _finish_swarm_handoff(ctx, {"task_id": CHILD}, "Admission receipt", status="scheduled")
        return finish(silent=True, answer=NOTE)

    room.h.script = [admit_then_finish]
    body = turn(room, version=version)
    if version == 2:
        assert (body["status"], body["outcome"], body["text"]) == ("continuing", "deferred", "")
    else:  # versions 0 and 1 learn of the child only from this terminal body
        assert (body["status"], body["outcome"], body["text"], body["work_ref"]) == ("completed", "deferred", "", CHILD)
    view, stored = settle(room, body)
    assert (view["outcome"], view["text"], view["child_work_ref"]) == ("deferred", "", CHILD)
    assert stored["metadata"]["presence_outcome"] == "deferred" and stored["metadata"]["presence_result_text"] == ""
    assert CHILD in room.transport.work and room.transport.texts() == []
    room.transport.poll()  # the scheduled child is still pending
    assert room.transport.texts() == []
    write_task_result(room.data, CHILD, "completed", result=CHILD_ANSWER, terminal_origin="model_final",
                      metadata=load_task_result(room.data, CHILD)["metadata"])
    room.transport.poll()
    room.transport.poll()
    assert room.transport.texts() == [CHILD_ANSWER] and not room.transport.work
    pointer = pointer_of(room, body["turn_ref"])
    assert (pointer["outcome"], pointer["message"], pointer["finish_note"], pointer["work_ref"]) == (
        "deferred", "", NOTE, CHILD)


@pytest.mark.parametrize("version", [0, 1, 2])
def test_a_hold_at_replay_keeps_admitted_work_observable(room, version):
    """A lost first answer, then a pause: the retry's speech stays held, the child's result still arrives."""
    import time

    from ouroboros.tools.control_routing import _finish_swarm_handoff

    def admit_then_answer(_messages):
        ctx = room.h.agents[-1].tools._ctx
        write_task_result(room.data, CHILD, "scheduled", delegation_role="root", root_task_id=CHILD,
                          description="Independent audit", metadata={"presence": dict(ctx.task_metadata["presence"])})
        _finish_swarm_handoff(ctx, {"task_id": CHILD}, "Admission receipt", status="scheduled")
        return finish(answer=FINAL)

    room.h.script = [admit_then_answer]
    ref = turn(room, version=version)["turn_ref"]  # this answer never reaches the transport's custody
    deadline = time.monotonic() + 60
    while (load_task_result(room.data, ref) or {}).get("status") != "completed":
        assert time.monotonic() < deadline, "the author never settled"
        time.sleep(0.02)
    places.edit_place(room.data, room.place.place_id, "set_state", author="owner", state="paused")
    replay = turn(room, version=version)
    if version != 2:
        assert (replay["outcome"], replay["text"], replay["work_ref"]) == ("deferred", "", CHILD)
    room.transport.submit("chat:a:1", replay)
    for _ in range(3):
        room.transport.poll()
    assert room.transport.texts() == []
    places.edit_place(room.data, room.place.place_id, "set_state", author="owner", state="active")
    write_task_result(room.data, CHILD, "completed", result=CHILD_ANSWER, terminal_origin="model_final",
                      metadata=load_task_result(room.data, CHILD)["metadata"])
    for _ in range(3):
        room.transport.poll()
    assert room.transport.texts() == [CHILD_ANSWER] and room.h.calls == 1


@pytest.mark.parametrize("hold", ["silent", "advises", "safety"])
def test_current_place_state_and_safety_still_govern_a_final_after_an_ack(room, monkeypatch, hold):
    from ouroboros import dialogue_store

    checked = []
    if hold == "advises":  # the level the owner's sheet calls Advises, stamped when the focus starts
        monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_AUTONOMY", "observe")

    def check(name, subject, **_kw):
        if name != "place_reply":  # tool-call checks stay the harness's
            return True, ""
        checked.append(subject["text"])
        return (hold != "safety" or subject["text"] != FINAL), "Reconsider: the backup time is unverified."

    monkeypatch.setattr("ouroboros.safety.check_safety", check)

    def change_state_then_finish(_messages):
        if hold in {"silent", "paused"}:
            places.edit_place(room.data, room.place.place_id, "set_state", author="owner", state=hold)
        return finish(answer=FINAL)

    revised = "All three services are healthy."
    room.h.script = [send(text=ACK), change_state_then_finish, finish(answer=revised)]
    view, stored = settle(room, turn(room))
    if hold == "safety":  # the flag returned to the mind; its revision is the reply
        assert (view["outcome"], view["text"]) == ("message", revised)
        assert checked == [FINAL, revised] and room.transport.texts() == [ACK, revised]
        assert "Reconsider: the backup time is unverified." in json.dumps(room.h.inputs[-1])
        return
    assert (view["outcome"], view["text"]) == ("silent", "") and room.transport.texts() == [ACK]
    assert checked == [] and room.h.calls == 2
    held = [entry.row for entry in dialogue_store.iter_rows(room.data, "chat") if entry.row.get("held")]
    assert [row["text"] for row in held] == ["Reply held."] and "held_text" not in held[0]
    assert stored["result"] == FINAL
    assert stored["metadata"]["presence_outcome"] == "silent"


def test_receipts_of_another_task_or_thread_neither_select_nor_count(room):
    room.h.script = [send(text="Elsewhere in the thread", thread_id="9", request_id="thread"),
                     send(text="Another task's send", foreign_task="other-task", request_id="other"),
                     finish(answer=FINAL)]
    body = turn(room)
    view, _stored = settle(room, body)
    assert (view["outcome"], view["text"]) == ("message", FINAL)
    assert room.transport.texts() == ["Elsewhere in the thread", "Another task's send", FINAL]
    assert [row["text"] for row in receipts(room, body["turn_ref"]) if row["transport"]["origin"]["kind"] == "tool"] == [
        "Elsewhere in the thread"]  # attributed to the task, but another conversation key
    assert pointer_of(room, body["turn_ref"])["transport_sends"] == []


def test_late_and_unknown_confirmations_never_resend_or_rewrite_the_answer(room):
    room.h.script = [send(text=ACK, state="uncertain", request_id="ack"), finish(answer=FINAL)]
    body = turn(room, version=1)
    view, _stored = settle(room, body)
    assert (view["outcome"], view["text"]) == ("message", FINAL) and room.transport.texts() == [ACK, FINAL]
    ref = body["turn_ref"]
    late = receipt("tool:ack", "0", ACK, task_id=ref, source="chat:a:1")
    for _ in range(2):  # the uncertain acknowledgement is confirmed late, then reported again
        assert room.client.post("/presence/delivery", headers=HEADERS, json=late).status_code == 200
    calls = room.h.calls
    assert turn(room, version=1) == body
    assert room.client.get(f"/presence/work/{ref}", headers=HEADERS).json() == view
    room.transport.submit("chat:a:1", body)
    room.transport.poll()
    assert room.h.calls == calls and room.transport.texts() == [ACK, FINAL]


class WorkerDeath(BaseException):
    """The worker process dies here: nothing after it runs."""


def promoted_root(room, monkeypatch, responses, *, chat_id=1, project=None, crash=False, turn_script=None,
                  physical_attempt=None):
    """A root promoted from this conversation keeps the speaker carrier: the real loop and pipeline run it.

    A response may be a callable of the messages, like a turn's script; ``None`` is a provider that returns nothing.
    ``chat_id`` is the room it was admitted in (``"place"``: the conversation's own room); ``project`` binds it
    there, as admission does. ``pending`` holds the pipeline's events for the supervisor. ``crash``: the worker
    dies inside the result store, after its answer was owed. ``turn_script`` replaces the source turn's one finish.
    ``physical_attempt`` supplies the admitted worker's attempt when exercising the terminal proof; omitted keeps
    the helper's original unnumbered fixture."""
    import queue

    from ouroboros import agent_task_pipeline as pipeline, loop
    from ouroboros.tools.registry import ToolRegistry

    room.h.script = (list(turn_script) if turn_script is not None
                     else [finish(answer="I will compile the report as separate work.")])
    body = turn(room)
    room.transport.submit("chat:a:1", body)
    root_id = "promoted-place-root"
    started = load_task_result(room.data, body["turn_ref"])
    chat_id = started["chat_id"] if chat_id == "place" else chat_id
    presence = dict(started["metadata"]["presence"])
    metadata = {"presence": presence, "delegation_role": "root"}
    if project is not None:
        from ouroboros.projects_registry import bind_task_to_project

        bind_task_to_project(room.data, root_id, project["id"], project["chat_id"], origin={"absent": "system"})
    registry = ToolRegistry(repo_dir=room.h.repo, drive_root=room.data)
    registry._ctx.task_id, registry._ctx.task_metadata, registry._ctx.is_direct_chat = root_id, metadata, False
    registry.register(ToolEntry(name="bridge_send", schema=SEND_SCHEMA, handler=room.transport.tool,
                                timeout_sec=30, safety_policy="skip"))
    task = {"id": root_id, "type": "task", "chat_id": chat_id, "text": "Compile the report", "metadata": metadata,
            "delegation_role": "root", "_skip_post_task_synthesis": True}
    admission = {}
    if physical_attempt is not None:
        from ouroboros.task_status import execution_owner_record

        task["_attempt"] = physical_attempt
        task["_execution_owner"] = execution_owner_record(room.data, task, "pooled")
        admission.update(task_attempt=physical_attempt, execution_owner=task["_execution_owner"])
    write_task_result(room.data, root_id, "running", metadata=metadata, delegation_role="root", root_task_id=root_id,
                      chat_id=chat_id, **admission)
    responses, inputs = iter(responses), []

    def respond(_llm, messages, *_a, **_kw):
        inputs.append(json.loads(json.dumps(messages)))
        response = next(responses, None)
        return (response(messages) if callable(response) else response), 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", respond)
    text, usage, trace = loop.run_llm_loop(
        [{"role": "user", "content": "Compile the report"}], registry, SimpleNamespace(default_model=lambda: "test-model"),
        room.data / "logs", lambda *_a, **_kw: None, queue.Queue(), task_id=root_id, drive_root=room.data)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    if crash:
        def die(*_a, **_k):
            raise WorkerDeath()

        monkeypatch.setattr(pipeline, "_store_task_result", die)
    pending = []
    try:
        pipeline.emit_task_results(SimpleNamespace(drive_root=room.data, repo_dir=room.h.repo), None, None, pending,
                                   task, text, usage, trace, 0.0, room.data / "logs", ctx=registry._ctx)
    except WorkerDeath:
        assert crash
    return SimpleNamespace(id=root_id, trace=trace, inputs=inputs, stored=load_task_result(room.data, root_id),
                           pending=pending, chat_id=chat_id)


def supervise(root, monkeypatch, events):
    """The supervisor's own send handler and bus for the pipeline's events: canonical rows and live frames.
    No connector is reached; the place hears only what ``Transport`` polls."""
    from collections import deque

    from ouroboros.utils import append_jsonl
    from supervisor import events_chat_delivery as delivery
    from supervisor import message_bus

    frames, bridge = [], message_bus.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    for name, value in (("DATA_DIR", root), ("get_bridge", lambda: bridge), ("load_state", lambda: {"owner_id": 1}),
                        ("publish_event", lambda *_a, **_k: None)):
        monkeypatch.setattr(message_bus, name, value)
    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    ctx = SimpleNamespace(DRIVE_ROOT=root, RUNNING={}, append_jsonl=append_jsonl, send_with_budget=message_bus.send_with_budget)
    for event in events:
        if event.get("type") == "send_message":
            delivery._handle_send_message(event, ctx)
    return frames


def room_speech(root, chat_id, task_id):
    from ouroboros.gateway.history import _assemble_history_response

    messages = json.loads(_assemble_history_response(root, chat_id, 20, 0))["messages"]
    return [m["text"] for m in messages if m.get("task_id") == task_id and m.get("role") == "assistant"]


@pytest.mark.parametrize("case", ["speech", "silent", "held"])
def test_a_promoted_place_root_in_a_project_answers_there_once_beside_its_conversation(room, monkeypatch, case):
    """Its conversation hears the Presence result; the internal Project it lives in keeps the ordinary final,
    once, through the owed outbox, whatever the place's state or an earlier acknowledgement; ``silent=True``
    keeps no chat row anywhere and its words stay the run's internal note."""
    from ouroboros.projects_registry import create_project
    from supervisor.terminal_delivery import pending_deliveries

    project = create_project(room.data, "report", name="Report")
    answer = "The compiled report is attached above."

    def pause_then_finish(_messages):
        places.edit_place(room.data, room.place.place_id, "set_state", author="owner", state="paused")
        return finish(answer=answer)

    final = {"speech": finish(answer=answer), "silent": finish(silent=True, answer=NOTE), "held": pause_then_finish}
    root = promoted_root(room, monkeypatch, [send(text=ACK, request_id="root"), final[case]],
                         chat_id=project["chat_id"], project=project)
    sends = [event for event in root.pending if event.get("type") == "send_message"]
    assert [event.get("type") for event in root.pending].count("presence_result") == 1
    before = room.transport.texts()
    room.transport.work[root.id] = "chat:a:1"
    room.transport.poll()
    outward = room.transport.texts()[len(before):]
    owed = [row for row in pending_deliveries(room.data, strict=True) if row.get("task_id") == root.id]
    supervise(room.data, monkeypatch, root.pending)
    assert room.transport.texts() == before + outward  # the local final reached no connector
    if case == "silent":
        assert sends == owed == outward == [] and room_speech(room.data, project["chat_id"], root.id) == []
        assert root.stored["result"] == NOTE and root.stored["wake_silent"] is True
        return
    assert [event["chat_id"] for event in sends] == [project["chat_id"]]
    assert [row["delivery_id"] for row in owed] == [sends[0]["delivery_id"]]  # owed before it left
    assert room_speech(room.data, project["chat_id"], root.id) == [answer]
    assert answer not in room_speech(room.data, 1, root.id)  # Main keeps its own completion mirror
    assert not [row for row in pending_deliveries(room.data, strict=True) if row.get("task_id") == root.id]
    assert outward == ([] if case == "held" else [answer])
    assert root.stored["metadata"]["presence_outcome"] == ("silent" if case == "held" else "message")


def test_a_records_only_handed_off_root_in_a_project_still_answers_there_once(records_room, monkeypatch):
    """R6 under one speech rule (owner 21.11, 1A): the place hears nothing from the final of a door connector's
    handed-off root (one return with the record note, then its record), while the internal Project it lives in still
    receives that final as its ordinary answer, once."""
    from ouroboros.projects_registry import create_project

    room = records_room
    project = create_project(room.data, "report", name="Report")
    answer = "The compiled report is attached above."
    root = promoted_root(room, monkeypatch, [finish(answer=answer), finish(answer=answer)], chat_id=project["chat_id"],
                         project=project, turn_script=[finish(silent=True, answer=NOTE)])
    assert len(root.inputs) == 2 and RECORD_NOTE in json.dumps(root.inputs[-1], ensure_ascii=False)
    assert root.stored["metadata"]["presence_outcome"] == "silent" and root.stored.get("wake_silent") is not True
    before = room.transport.texts()
    room.transport.work[root.id] = "chat:a:1"
    room.transport.poll()
    assert room.transport.texts() == before, "nothing from the final reaches the place"
    supervise(room.data, monkeypatch, root.pending)
    assert room_speech(room.data, project["chat_id"], root.id) == [answer]


def test_my_humans_message_holds_a_records_only_focus_turn_never_a_root_it_handed_off(records_room, monkeypatch):
    """R3 keeps its scope (owner 21.11, 1A): the focus turn above owes my human's Main message a reply before its
    records-only finish; a handed-off root's words never went to my human, so its finish is the record note's one
    return and then its record, never the owed-reply refusal."""
    from ouroboros.owner_mailbox import write_owner_message

    room = records_room

    def owner_writes_then_finish(_messages):
        write_owner_message(room.data, "One more thing.", "promoted-place-root", msg_id="owner-1")
        return finish(answer=FINAL)

    root = promoted_root(room, monkeypatch, [owner_writes_then_finish, finish(answer=FINAL), finish(answer=FINAL)],
                         turn_script=[finish(silent=True, answer=NOTE)])
    words = json.dumps(root.inputs, ensure_ascii=False)
    assert "One more thing." in words, "my human's message reached the root"
    assert "owner_reply_owed" not in words and RECORD_NOTE in words
    assert root.stored["result"] == FINAL and root.stored["metadata"]["presence_outcome"] == "silent"


@pytest.mark.parametrize("case", ["held", "unbound", "live"])
def test_an_inline_turn_whose_work_lives_in_a_project_answers_there_once(room, monkeypatch, case):
    """An inline turn turned into a Project mid-flight (the owner's Turn into project, the mind's move_to_project:
    a binding) keeps the chosen Project contract: its ordinary final is owed to that Project before the turn returns,
    whatever its place hears. The inline runner hands back no buffered events: without a live bus the outbox replay
    delivers it, with one it leaves at once; either way once. Unbound, the place alone hears it; silent stays a note."""
    import queue

    from ouroboros import dialogue_store
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from supervisor import terminal_delivery as td
    from tests._cancel_intents_shared import _CaptureQueue

    project = create_project(room.data, "report", name="Report")
    bus = queue.Queue()
    if case == "live":  # the Host's registered runner builds the turn's agent on the supervisor bus (``presence_carrier.set_presence_runner``)
        made = room.h.factory
        monkeypatch.setattr(room.h, "factory", lambda **kwargs: made(**{**kwargs, "event_queue": bus}))

    def bind_then_finish(_messages):
        tid = room.h.agents[-1].tools._ctx.task_id
        if case != "unbound":
            bind_task_to_project(room.data, tid, project["id"], project["chat_id"], origin={"absent": "system"})
        if case == "held":
            places.edit_place(room.data, room.place.place_id, "set_state", author="owner", state="paused")
        return finish(silent=True, answer=NOTE) if case == "silent" else finish(answer=FINAL)

    room.h.script = [bind_then_finish]
    body = turn(room)
    tid = body["turn_ref"]
    view, stored = settle(room, body)
    owed = [row for row in td.pending_deliveries(room.data, strict=True) if row.get("task_id") == tid]
    live = []
    while not bus.empty():
        event = bus.get_nowait()
        live += [event] if event.get("type") == "send_message" and event.get("task_id") == tid else []
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0.0)
    replayed = _CaptureQueue()
    supervise(room.data, monkeypatch, live)
    td.replay_pending_deliveries(room.data, event_queue=replayed)
    supervise(room.data, monkeypatch, replayed.events)
    td.replay_pending_deliveries(room.data, event_queue=replayed)  # nothing left to send again
    local = room_speech(room.data, project["chat_id"], tid)
    heard = room.transport.texts()
    if case in {"silent", "unbound"}:
        assert owed == live == replayed.events == [] and local == []
        assert heard == ([] if case == "silent" else [FINAL])
        assert stored["result"] == (NOTE if case == "silent" else FINAL)
        return
    assert [(row["chat_id"], row["text"]) for row in owed] == [(project["chat_id"], FINAL)]  # owed before it returned
    assert len(live) == (case == "live") and len(replayed.events) == (case != "live")
    assert [event["delivery_id"] for event in live + replayed.events] == [owed[0]["delivery_id"]]
    assert local == [FINAL]  # once, in the Project's durable history
    assert FINAL not in room_speech(room.data, 1, tid)  # no Main mirror of the final
    assert not [row for row in td.pending_deliveries(room.data, strict=True) if row.get("task_id") == tid]
    assert heard == ([] if case == "held" else [FINAL])  # the place hears only its own reply
    assert (view["outcome"], stored["metadata"]["presence_outcome"]) == (("silent",) * 2 if case == "held"
                                                                         else ("message",) * 2)
    place_room = stored["chat_id"]
    assert not [entry.row for entry in dialogue_store.iter_rows(room.data, "chat")  # no local final in the place room
                if entry.row.get("task_id") == tid and entry.row.get("chat_id") == place_room
                and entry.row.get("direction") == "out" and entry.row.get("type") != "presence_delivery"]


@pytest.mark.parametrize("admitted", [1, "place"])
def test_a_promoted_place_root_outside_any_project_answers_only_its_conversation(room, monkeypatch, admitted):
    """No internal Project, no local final: Main, or a place room whose id passes the Project range."""
    from ouroboros.contracts.chat_id_policy import is_project_chat_id
    from supervisor.terminal_delivery import pending_deliveries

    answer = "The compiled report is attached above."
    root = promoted_root(room, monkeypatch, [finish(answer=answer)], chat_id=admitted)
    assert admitted == 1 or is_project_chat_id(root.chat_id)
    assert [event.get("type") for event in root.pending if event.get("type") in {"send_message", "presence_result"}] == [
        "presence_result"]
    assert not [row for row in pending_deliveries(room.data, strict=True) if row.get("task_id") == root.id]
    room.transport.work[root.id] = "chat:a:1"
    room.transport.poll()
    assert room.transport.texts().count(answer) == 1
    supervise(room.data, monkeypatch, root.pending)
    # Its words exist once, as the place's own record of what was said there: no ordinary final in any room.
    assert [(row["type"], row["text"]) for row in receipts(room, root.id)] == [("presence_delivery", answer)]
    from ouroboros import dialogue_store
    assert [entry.row for entry in dialogue_store.iter_rows(room.data, "chat") if entry.row.get("task_id") == root.id
            and entry.row.get("direction") == "out" and entry.row.get("type") != "presence_delivery"] == []


CARRIER = {"binding_id": "b1", "transport_skill": "bridge", "event": {"conversation_key": KEY, "source_event_id": "e1"}}


@pytest.mark.parametrize("shape,admitted,local", [
    ("promoted", "bound", True), ("promoted", "main", False), ("scheduled", "place_room", False), ("continued", "registered_unbound", False)])
def test_each_presence_carrier_root_answers_in_the_project_it_actually_lives_in(tmp_path, monkeypatch, shape,
                                                                                 admitted, local):
    """Promoted, schedule-born and hard-timeout-continued roots keep their Presence result; the room rule alone
    (a binding, an admitted registered Project chat, a continued root's original) proves a Project, never a number
    or a registration."""
    from ouroboros import agent_task_pipeline as pipeline
    from ouroboros.projects_registry import bind_task_to_project, create_project

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    project = create_project(tmp_path, "report", name="Report")
    tid = {"promoted": "carrier-root", "scheduled": "carrier-schedule", "continued": "carrier-retry"}[shape]
    lineage = ({"root_task_id": "carrier-original", "original_task_id": "carrier-original",
                "timeout_retry_from": "carrier-original"} if shape == "continued" else {"root_task_id": tid})
    chat = {"born_in_project": project["chat_id"], "place_room": 1_234_567}.get(admitted, 1)
    if admitted in {"bound", "original_bound"}:
        bind_task_to_project(tmp_path, lineage["root_task_id"], project["id"], project["chat_id"], origin={"absent": "system"})
    metadata = {"presence": dict(CARRIER), **({"schedule_occurrence": {"schedule_id": "s1"}} if shape == "scheduled" else {})}
    task = {"id": tid, "type": "task", "chat_id": chat, "text": "Compile the report", "metadata": metadata,
            "delegation_role": "root", "_skip_post_task_synthesis": True, **lineage,
            **({"project_id": project["id"]} if admitted == "registered_unbound" else {})}
    write_task_result(tmp_path, tid, "running", metadata=metadata, delegation_role="root", chat_id=chat, **lineage)
    pending = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None, pending, task,
                               "The report is compiled.", {"terminal_origin": "model_final"},
                               {"tool_calls": [], "reasoning_notes": []}, 0.0, tmp_path / "logs",
                               ctx=SimpleNamespace(task_id=tid, task_metadata=metadata, drive_root=tmp_path))
    kinds = [event.get("type") for event in pending if event.get("type") in {"send_message", "presence_result"}]
    assert kinds == (["presence_result", "send_message"] if local else ["presence_result"])
    if local:
        final = next(event for event in pending if event.get("type") == "send_message")
        assert (final["chat_id"], final["text"]) == (project["chat_id"], "The report is compiled.")
        assert final["delivery_id"].startswith(f"final:{tid}:")


@pytest.mark.parametrize("bound,admitted", [(True, 1_234_567), (False, 1), (False, 1_234_567)])
def test_a_project_room_unreadable_at_finalization_stays_owed_until_the_room_rule_reads(tmp_path, monkeypatch, bound,
                                                                                       admitted):
    """A strict room read that cannot answer when the root finishes is unknown, never "no Project": its final is
    owed without an address (never the conversation's room, which may be a place), and that debt holds the Done
    card and so Main's completion mirror. The existing outbox replay addresses it once the read answers: the
    Project the root lives in, once, or nothing when it lives in none. Its conversation hears the Presence result
    as before."""
    from ouroboros import agent_task_pipeline as pipeline
    from ouroboros.projects_registry import _registry_path, bind_task_to_project, create_project
    from ouroboros.terminal_projection import _delivery_disposition
    from supervisor import terminal_delivery as td
    from tests._cancel_intents_shared import _CaptureQueue

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0.0)
    project = create_project(tmp_path, "report", name="Report")
    tid, answer = "carrier-unread", "The report is compiled."
    if bound:
        bind_task_to_project(tmp_path, tid, project["id"], project["chat_id"], origin={"absent": "system"})
    metadata = {"presence": dict(CARRIER)}
    task = {"id": tid, "type": "task", "chat_id": admitted, "text": "Compile the report", "metadata": metadata,
            "delegation_role": "root", "root_task_id": tid, "_skip_post_task_synthesis": True}
    write_task_result(tmp_path, tid, "running", metadata=metadata, delegation_role="root", chat_id=admitted,
                      root_task_id=tid)
    registry = _registry_path(tmp_path)
    moving = registry.with_name(registry.name + ".moving")
    registry.rename(moving)  # missing beside its commit witness: the registry is unavailable, not empty
    pending = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None, pending, task,
                               answer, {"terminal_origin": "model_final"}, {"tool_calls": [], "reasoning_notes": []},
                               0.0, tmp_path / "logs", ctx=SimpleNamespace(task_id=tid, task_metadata=metadata,
                                                                            drive_root=tmp_path))
    assert [event.get("type") for event in pending if event.get("type") in {"send_message", "presence_result"}] == [
        "presence_result"]
    owed = [row for row in td.pending_deliveries(tmp_path, strict=True) if row.get("task_id") == tid]
    assert [(row["text"], row.get("chat_id")) for row in owed] == [(answer, None)]
    assert _delivery_disposition(tmp_path, tid)["state"] == "owed"  # the Done card and Main mirror wait
    bus = _CaptureQueue()
    assert td.replay_pending_deliveries(tmp_path, event_queue=bus) == [] and bus.events == []  # still unknown
    assert td.pending_deliveries(tmp_path, strict=True) == owed  # unaddressed, no dispatch spent
    moving.rename(registry)
    replayed = td.replay_pending_deliveries(tmp_path, event_queue=bus)
    assert replayed == ([owed[0]["delivery_id"]] if bound else [])
    assert [(event["chat_id"], event["text"]) for event in bus.events] == ([(project["chat_id"], answer)] if bound
                                                                           else [])
    supervise(tmp_path, monkeypatch, bus.events)
    assert room_speech(tmp_path, project["chat_id"], tid) == ([answer] if bound else [])
    assert room_speech(tmp_path, 1, tid) == room_speech(tmp_path, admitted, tid) == []
    assert not [row for row in td.pending_deliveries(tmp_path, strict=True) if row.get("task_id") == tid]
    assert _delivery_disposition(tmp_path, tid)["state"] == ("delivered" if bound else "")
    assert td.replay_pending_deliveries(tmp_path, event_queue=bus) == [] and len(bus.events) == int(bound)


@pytest.mark.parametrize("silent", [False, True])
def test_a_promoted_place_root_speaks_a_new_final_after_an_interim_send_or_stays_silent(room, monkeypatch, silent):
    """Promoted work answers its own conversation through the poll; it chose silence or new words."""
    root = promoted_root(room, monkeypatch, [
        send(text=RESULT if silent else ACK, request_id="root"),
        finish(silent=True, answer=NOTE) if silent else finish(answer="The compiled report is attached above.")])
    assert not any(row.get("is_error") for row in root.trace["tool_calls"]), root.trace["tool_calls"]
    before = room.transport.texts()
    room.transport.work[root.id] = "chat:a:1"
    room.transport.poll()
    if silent:
        assert root.stored["metadata"]["presence_outcome"] == "silent" and root.stored["result"] == NOTE
        assert room.transport.texts() == before
    else:
        assert root.stored["metadata"]["presence_outcome"] == "message"
        assert room.transport.texts()[len(before):] == ["The compiled report is attached above."]
    assert not room.transport.work


@pytest.mark.parametrize("silent", [True, False], ids=["silent", "speech"])
def test_a_retained_roots_finish_keeps_its_choice_when_the_place_store_breaks_after_validation(room, monkeypatch,
                                                                                               silent):
    """Review round 4 (Astra): a retained legacy root's finish is validated while the place store is readable, then the
    store cannot be read through the result write, so its selection resolves no carrier. An accepted silent finish is
    never words all the same: the result is quiet with no outward body, and polls after the repair deliver nothing.
    A non-silent finish of that doorless root with an empty carrier is still its speech, as on the target."""
    import sys

    from ouroboros import places
    from ouroboros.tools import control_runtime
    private, public = "The private notebook entry selected as silent.", "The compiled report, for the room."
    path, root_id, checks = places.places_path(room.data), "promoted-place-root", []
    original, read_row, validate = path.read_bytes(), load_task_result, control_runtime.completion_request

    def legacy_source(root, task_id):  # the source turn's bytes from before the migration name only the old binding
        stored = read_row(root, task_id)
        if task_id != root_id and stored and "place_id" in stored.get("metadata", {}).get("presence", {}):
            stored = json.loads(json.dumps(stored))
            presence = stored["metadata"]["presence"]
            presence["binding_id"] = presence.pop("place_id")
        return stored

    def validate_then_lose_store(ctx, arguments):
        request, error = validate(ctx, arguments)
        if ctx.task_id == root_id and not checks:
            checks.append("accepted" if request and not error else "refused")
            path.write_bytes(b"{")  # unreadable until the root's result is written
        return request, error

    monkeypatch.setattr(sys.modules[__name__], "load_task_result", legacy_source)  # what promoted_root reads
    monkeypatch.setattr(control_runtime, "completion_request", validate_then_lose_store)
    try:
        root = promoted_root(room, monkeypatch, [finish(silent=True, answer=private) if silent else finish(answer=public)])
    finally:
        path.write_bytes(original)
    metadata = root.stored["metadata"]
    assert checks == ["accepted"] and "binding_id" in metadata["presence"] and "place_id" not in metadata["presence"]
    for _ in range(2):  # the store is readable again: the connector polls the root's work
        room.transport.work[root.id] = "chat:a:1"
        room.transport.poll()
    if silent:
        assert private not in room.transport.texts(), "an explicitly silent finish is never words"
        assert root.stored.get("wake_silent") is True and len(root.inputs) == 1
        assert (metadata["presence_outcome"], metadata["presence_result_text"]) == ("silent", "")
    else:
        assert (metadata["presence_outcome"], metadata["presence_result_text"]) == ("message", public)
        assert room.transport.texts().count(public) == 1


def test_a_refused_place_root_is_never_told_the_frozen_completion_names(room, monkeypatch):
    """The real loop's refusal round: the flag returns and the next finish is ordinary ``finish_task``."""
    def check(name, subject, **_kw):
        return (name != "place_reply" or subject["text"] != FINAL), "Reconsider: the backup time is unverified."

    monkeypatch.setattr("ouroboros.safety.check_safety", check)
    root = promoted_root(room, monkeypatch, [finish(answer=FINAL), finish(silent=True, answer=NOTE)])
    assert "Reconsider: the backup time is unverified." in json.dumps(root.inputs[-1])
    assert "presence_finish" not in json.dumps(root.inputs) and "tool_delivered" not in json.dumps(root.inputs)
    assert root.stored["metadata"]["presence_outcome"] == "silent"


def test_a_refused_silent_finish_stays_silent_when_the_provider_then_fails(room, monkeypatch):
    """The refused selection leaves no accepted request, only its quiet candidate; the forced exit
    keeps that candidate quiet, so its words are the finish note and never the conversation's."""
    monkeypatch.setattr("ouroboros.loop_model_call._route_candidates", lambda *_a: [])  # no fallback route
    root = promoted_root(room, monkeypatch, [  # finishing beside an unread result is refused
        {"content": None, "tool_calls": [*send(text=RESULT, request_id="root")["tool_calls"],
                                         *finish(silent=True, answer=NOTE)["tool_calls"]]},
        None])
    assert [row["reason"].split(":")[0] for row in root.trace["completion_refusals"]] == ["unobserved_tool_results"]
    assert root.stored["wake_silent"] is True and root.stored["result"] == NOTE
    before = room.transport.texts()
    room.transport.work[root.id] = "chat:a:1"
    room.transport.poll()
    assert (root.stored["metadata"]["presence_outcome"], root.stored["metadata"]["presence_result_text"]) == (
        "silent", "")
    assert room.transport.texts() == before and before[-1] == RESULT and NOTE not in before


def test_a_fresh_forced_answer_after_a_silent_selection_is_new_speech(room, monkeypatch):
    """A selected silent finish meets the supervisor's finalization grace before its exit: the
    wrap-up's fresh words replace the quiet candidate, so the terminal is ordinary speech, once."""
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message

    wrapped = "Out of time: the report is compiled; two figures are unverified."

    def finish_as_the_deadline_arrives(_messages):
        write_owner_message(room.data, "deadline", task_id="promoted-place-root", msg_id="grace",
                            kind=KIND_FINALIZE_NOW)
        return finish(silent=True, answer=NOTE)

    root = promoted_root(room, monkeypatch, [finish_as_the_deadline_arrives, {"content": wrapped}])
    assert root.trace["forced_finalization"]["reason_code"] == "finalization_grace"
    assert root.stored.get("wake_silent") is not True and root.stored["result"] == wrapped
    room.transport.work[root.id] = "chat:a:1"
    room.transport.poll()
    assert (root.stored["metadata"]["presence_outcome"], root.stored["metadata"]["presence_result_text"]) == (
        "message", wrapped)
    assert room.transport.texts().count(wrapped) == 1 and NOTE not in room.transport.texts()


@pytest.mark.parametrize("form", ["native", "text"])
def test_a_place_root_at_its_round_limit_keeps_the_silence_it_selected(room, monkeypatch, form):
    """A forced rail reads finish_task's one contract: the retained carrier's silence, as a call or the
    same request in its text, stays internal words and no speech; the rail stays the recorded cause."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    request = {"action": "finish", "silent": True, "answer": NOTE}
    root = promoted_root(room, monkeypatch, [
        send(text=RESULT, request_id="root"),
        finish(silent=True, answer=NOTE) if form == "native" else {"content": json.dumps(request)}])
    assert root.trace["forced_completion_request"]["status"] == "selected"
    assert (root.stored["wake_silent"], root.stored["result"]) == (True, NOTE)
    assert (root.stored["reason_code"], root.stored["terminal_origin"]) == ("round_limit", "model_final")
    assert (root.stored["metadata"]["presence_outcome"], root.stored["metadata"]["presence_result_text"]) == (
        "silent", "")
    before = room.transport.texts()
    room.transport.work[root.id] = "chat:a:1"
    room.transport.poll()
    assert room.transport.texts() == before and before[-1] == RESULT and NOTE not in before


@pytest.mark.parametrize("form", ["native", "text"])
def test_a_place_root_keeps_its_sentence_out_of_the_place_at_its_round_limit(room, monkeypatch, form):
    """The root's sentence stays in its record; silence still belongs to its reply carrier."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    request = {"action": "finish", "silent": True, "summary": "A line for the human.", "answer": NOTE}
    root = promoted_root(room, monkeypatch, [
        send(text=RESULT, request_id="root"),
        finish(silent=True, summary=request["summary"], answer=NOTE) if form == "native"
        else {"content": json.dumps(request)}])
    fact = root.trace["forced_completion_request"]
    assert fact["status"] == "selected"
    assert root.stored["wake_silent"] is True and root.stored["wake_summary"] == request["summary"]
    assert NOTE not in room.transport.texts() and NOTE not in root.stored["metadata"]["presence_result_text"]
    assert request["summary"] not in room.transport.texts()
    assert request["summary"] not in root.stored["metadata"]["presence_result_text"]


def test_a_voided_place_final_points_at_finish_task_and_frozen_registries_keep_their_words(tmp_path, monkeypatch):
    from ouroboros.loop_delivery import _void_presence_completion
    from ouroboros.place_reply import prepare_focus_reply
    from ouroboros.presence_context import presence_finish_not_accepted_note

    monkeypatch.setattr("ouroboros.tool_access.canonical_data_root", lambda _ctx: tmp_path)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_kw: (True, ""))
    place = places.connect_place(tmp_path, connector="bridge", provider="chat", account_id="a", conversation_id="r")
    # The real setter on a promoted root's retained carrier, which names no wake cause.
    carrier = {"binding_id": "b1", "place_id": place.place_id, "transport_skill": "bridge",
               "event": {"conversation_key": KEY, "source_event_id": "event1"}}
    ctx = SimpleNamespace(task_metadata={"presence": carrier}, task_id="promoted", drive_root=tmp_path)
    assert prepare_focus_reply(ctx, FINAL)[0] and ctx._presence_completion["outcome"] == "message"
    messages = []
    _void_presence_completion(ctx, messages)
    note = messages[-1]["content"]
    assert note.startswith("[FINISH_NOT_ACCEPTED]") and "finish_task" in note and "silence is valid" in note
    assert "presence_finish" not in note and "tool_delivered" not in note
    assert ctx._presence_completion is None and ctx._presence_completion_accepted is False
    legacy = SimpleNamespace(task_id="frozen", drive_root=tmp_path, task_metadata={"presence": {
        "binding_id": "b1", "event": {"conversation_key": KEY, "source_event_id": "event1"}}})
    frozen = presence_finish_not_accepted_note(legacy, {"outcome": "message"})
    assert frozen.startswith("[PRESENCE_FINISH_NOT_ACCEPTED]") and "tool_delivered" in frozen


@pytest.mark.parametrize("origin,refused,handoff", [
    ("host_notice", False, False), ("host_notice", False, True),
    ("model_final", True, False), ("model_final", True, True)])
def test_forced_or_refused_words_never_ride_speech_or_a_handoff(tmp_path, monkeypatch, origin, refused, handoff):
    """A host-authored final is never speech or a note; a Safety refusal at a forced exit holds its words."""
    from ouroboros.presence_delivery import PresenceDeliveryRecorder
    from ouroboros.presence_runner import build_presence_result_event
    from tests.test_place_focus import task_for

    place = places.connect_place(tmp_path, connector="bridge", provider="chat", account_id="a", conversation_id="r")
    from ouroboros.presence_admission import admit_presence_turn
    from ouroboros.presence_runner import PresenceTurnEvent
    admission = admit_presence_turn(drive_root=tmp_path, authenticated_transport_skill="bridge", provider="chat",
                                    account_id="a", conversation_id="r")
    event = PresenceTurnEvent("event1", "chat", "a", "r", "", KEY, {"platform_actor_id": "person"}, {}, {}, "hi",
                              facts=("mention",))
    monkeypatch.setattr("ouroboros.presence_context._own_work_section", lambda *_args: "")
    task = task_for((tmp_path, place, admission, event))
    write_task_result(tmp_path, task["id"], "running", metadata=task["metadata"])
    PresenceDeliveryRecorder(tmp_path).record("bridge", receipt("tool:ack", "0", ACK, task_id=task["id"], source="event1"))
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_kw: (not refused, "Reconsider"))
    ctx = SimpleNamespace(task_metadata=task["metadata"], task_id=task["id"], drive_root=tmp_path,
                          _swarm_handoff_attempt={"status": "scheduled", "task_id": CHILD} if handoff else None)
    monkeypatch.setattr("ouroboros.tool_access.canonical_data_root", lambda _ctx: tmp_path)
    row = build_presence_result_event(task, "Words that must not be spoken.", ctx, terminal_origin=origin,
                                      retain_scheduled_handoff=handoff)
    assert (row["outcome"], row["text"], row["work_ref"]) == (("deferred", "", CHILD) if handoff else ("silent", "", ""))
    assert "finish_note" not in row and task["metadata"]["presence_result_text"] == ""
