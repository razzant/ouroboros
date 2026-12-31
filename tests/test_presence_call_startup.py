"""An ordinary connector call across the Host Service, Presence, and Live Conversation."""
from __future__ import annotations

import asyncio
import json
import queue
import socket
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import call_protocol as cp, dialogue_store, extension_loader, places, presence_call
from ouroboros.contracts.live_conversation import Audio, LiveEvent
from ouroboros.contracts.realtime import CatalogModel, ProviderCatalog, RealtimeRoute, RouteFacts
from ouroboros.gateway.host_service import HostServiceContext, create_host_service_app
from ouroboros.skill_builtin import install_builtin_skill
from ouroboros.skill_loader import (
    find_skill, requested_skill_permissions, save_enabled, save_skill_grants, skill_state_dir_path,
)
from tests._extension_loader_shared import _clear_loader_state, _prepare_extension  # noqa: F401
from tests._socket_seal import block_network_except_socketpair
from tests.conversation_carrier_support import host_lane

REPO = Path(__file__).resolve().parents[1]
RATE = 24000
INPUT = b"\x39\x02" * (RATE // 50)
OUTPUT = b"\x24\x07" * (RATE // 50)
QUESTION = "Can you hear the test caller?"
ANSWER = "The test caller is audible."
CONNECTION = "voice_fixture"
SETTING = "VOICE_FIXTURE_CREDENTIAL"
CONNECTOR = "phone_fixture"
TOKEN = b"test-connector-identity"
OPENING = "incoming-test-call"
TIMEOUT = 45  # hang detector, not a startup-latency assertion on a loaded test host


class FixtureVoice:
    """Native session boundary only; answer once, and only after receiving the test PCM."""

    renewal_ready = True
    output_bound_tokens = None

    def __init__(self, selected, options, *, observe):
        self.selected = selected
        self.wire = {"type": "fixture.setup"}
        self.events = asyncio.Queue()
        self.answered = False

    async def open(self):
        self.events.put_nowait([LiveEvent("ready", {"input_rate": RATE, "output_rate": RATE})])

    async def send(self, command):
        if not isinstance(command, Audio) or command.pcm != INPUT or self.answered:
            return
        assert command.rate == RATE
        self.answered = True
        self.events.put_nowait([
            LiveEvent("caption", {"speaker": "owner", "item_id": "heard", "text": QUESTION, "final": True}),
            LiveEvent("response_started", {"response_id": "reply"}),
            LiveEvent("audio", {"item_id": "said", "rate": RATE, "pcm": OUTPUT}),
            LiveEvent("caption", {"speaker": "ouroboros", "item_id": "said", "text": ANSWER, "final": True}),
            LiveEvent("response_done", {"response_id": "reply", "usage": {}, "raw_usage": {}, "status": "completed"}),
        ])

    async def receive(self):
        return await self.events.get()

    def final_captions(self):
        return []

    async def close(self):
        pass


def register_fixture_voice(api):
    """Entry point loaded via the ordinary extension registration API."""
    api.register_realtime_provider("voice", route=RealtimeRoute("testvoice", "wss://fixture.invalid/voice", "testvoice/"),
        session=FixtureVoice, catalog=ProviderCatalog("Test voice",
            (CatalogModel("voice", "Fixture", RouteFacts(conversation_window_tokens=1_000_000, basis="estimator"),
                          default=True),), (SETTING,)))


def _seal_network(monkeypatch):
    """Refuse connections except the numeric loopback connect inside ``socketpair``."""
    def no_network(*args, **kwargs):
        pytest.fail("A keyless Presence call must not open a network connection")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    block_network_except_socketpair(monkeypatch, no_network)


def test_the_network_seal_passes_only_the_windows_self_pipe(monkeypatch):
    """The call fixture allows asyncio's self-pipe on each thread without opening other connections."""
    if sys.platform != "win32":
        fallback = getattr(socket, "_fallback_socketpair", None)
        if fallback is None:
            pytest.skip("this interpreter carries no TCP socketpair fallback to exercise")
        monkeypatch.setattr(socket, "socketpair", fallback)
    _seal_network(monkeypatch)
    assert asyncio.run(asyncio.sleep(0, result="ran")) == "ran"
    loops = []
    portal = threading.Thread(target=lambda: loops.append(asyncio.run(asyncio.sleep(0, result="thread"))))
    portal.start()
    portal.join(TIMEOUT)
    assert loops == ["thread"]
    with pytest.raises(pytest.fail.Exception):
        socket.create_connection(("192.0.2.1", 9))
    with socket.socket() as arbitrary:
        with pytest.raises(pytest.fail.Exception):
            arbitrary.connect(("127.0.0.1", 9))
        with pytest.raises(pytest.fail.Exception):
            arbitrary.connect_ex(("::1", 9))
    with pytest.raises(pytest.fail.Exception):
        socket.getaddrinfo("fixture.invalid", 443)


@pytest.fixture
def call_world(tmp_path, monkeypatch):
    from ouroboros import config, live_usage
    from ouroboros.gateway.host_service import HostServiceAuthError
    from ouroboros.presence_executions import PresenceTurnExecutions
    from supervisor import message_bus, workers

    _seal_network(monkeypatch)
    # The catalog price feed is not under test; no connection or response has a vendor tariff.
    monkeypatch.setattr(live_usage, "warm_quote", lambda **_: None)
    monkeypatch.setenv("OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS", "true")
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({SETTING: "fixture-only"}), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)
    provider, _, root = _prepare_extension(tmp_path, CONNECTION,
        "from tests.test_presence_call_startup import register_fixture_voice as register\n",
        ["realtime_provider", "read_settings"], [SETTING])
    save_skill_grants(root, CONNECTION, [SETTING], content_hash=provider.content_hash,
        requested_keys=[SETTING], granted_permissions=["realtime_provider"], requested_permissions=["realtime_provider"])
    assert extension_loader.load_extension(provider, lambda: {SETTING: "fixture-only"}, drive_root=root) is None
    result = install_builtin_skill("live_conversation", drive_root=root, seed_dir=REPO / "skills",
                                   turn_on_when_ready=True)
    assert result["ok"], result
    save_enabled(root, "live_conversation", True)
    feature = find_skill(root, "live_conversation")
    permissions = requested_skill_permissions(feature.manifest.permissions, feature.manifest.subscribe_events)
    save_skill_grants(root, feature.name, [], content_hash=feature.content_hash, requested_keys=[],
        granted_permissions=permissions, requested_permissions=permissions)
    assert extension_loader.load_extension(feature, dict, drive_root=root) is None
    state = skill_state_dir_path(root, "live_conversation")
    state.mkdir(parents=True, exist_ok=True)
    (state / "conversation.json").write_text(json.dumps({"enabled": True, "provider": f"{CONNECTION}:voice"}),
                                             encoding="utf-8")

    host_lane(monkeypatch, root)
    monkeypatch.setattr(workers, "REPO_DIR", REPO)
    event_q = queue.Queue()
    monkeypatch.setattr(workers, "get_event_q", lambda **_: event_q)
    published = []
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(broadcast=published.append))
    monkeypatch.setattr("ouroboros.presence_admission.focus_enabled", lambda _root: True)
    monkeypatch.setattr("ouroboros.presence_admission.focus_allowance",
                        lambda _root: {"status": "available", "remaining_usd": 2})
    monkeypatch.setattr(config, "get_consciousness_autonomy", lambda: "act")
    place = places.connect_place(root, connector=CONNECTOR, provider="phone", account_id="line",
                                 conversation_id="caller", wakes=["direct_message"])
    assert place.state == "active"

    # Model the already-admitted connector identity/permissions; the actual routes, place rechecks,
    # direction grant and matching token digest remain real for both requests.
    def authenticate(_ctx, token):
        if token != TOKEN.decode():
            raise HostServiceAuthError("unexpected connector")
        return CONNECTOR, {"grants": {"presence", "call_peer"}}

    def require(_ctx, skill, claim, permission):
        if skill != CONNECTOR or permission not in claim["grants"]:
            raise HostServiceAuthError("unexpected grant")

    monkeypatch.setattr(HostServiceContext, "authenticate_token_payload", authenticate)
    monkeypatch.setattr(HostServiceContext, "require_permission", require)
    registry = PresenceTurnExecutions()
    executions = []
    start = registry.start_thread

    def track_start(*args, **kwargs):
        execution, started = start(*args, **kwargs)
        if started:
            executions.append(execution)
        return execution, started

    monkeypatch.setattr(registry, "start_thread", track_start)
    monkeypatch.setattr(presence_call, "PROACTIVE_TURNS", registry)
    yield SimpleNamespace(root=root, app=create_host_service_app(root), place=place, executions=executions,
                          published=published)
    assert all(execution.result.done() for execution in executions), "a test Presence execution still owns its turn"


async def _open_response(world, event_id=OPENING):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=world.app),
                                 base_url="http://host.test") as client:
        response = await client.post("/call/open", headers={"x-skill-token": TOKEN.decode()}, json={
            "role": "meeting", "binding_id": world.place.place_id, "mic": True, "speaker": True, "event": {
                "source_event_id": event_id, "provider": "phone", "account_id": "line",
                "conversation_id": "caller", "thread_id": "", "conversation_key": "derived-by-host", "actor": {"platform_actor_id": "test-caller"},
                "conversation": {}, "message": {}, "text": "The local test phone rang.", "facts": ["direct_message"],
            },
        })
    return response


async def _open(world, event_id=OPENING):
    response = await _open_response(world, event_id)
    assert response.status_code == 200, response.text
    return response.json()


@asynccontextmanager
async def _peer(world, path, *, hello=True):
    incoming, outgoing = asyncio.Queue(), asyncio.Queue()
    closes = []

    async def send(message):
        if message["type"] == "websocket.close":
            closes.append(message)
        await outgoing.put(message)

    incoming.put_nowait({"type": "websocket.connect"})
    wire = asyncio.create_task(world.app({"type": "websocket", "scheme": "ws", "path": path,
        "root_path": "", "headers": [(b"x-skill-token", TOKEN)], "query_string": b"", "subprotocols": []},
        incoming.get, send))

    async def receive():
        return await asyncio.wait_for(outgoing.get(), TIMEOUT)

    def control(**fields):
        incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(fields)})

    try:
        accepted = await receive()
        assert accepted["type"] == "websocket.accept", accepted
        if hello:
            control(type="hello", protocol=1, role="meeting", mic=True, speaker=True, rate=RATE, label="Test phone")
        yield receive, control, incoming
    finally:
        incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(wire, TIMEOUT)
        assert len(closes) == 1


async def _settle(world, *, index=0):
    execution = world.executions[index]
    return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(execution.result)), TIMEOUT)


def _observe_normal_backpressure(monkeypatch):
    from ouroboros.call_peers import CallPeerError, LiveCallHub

    held = threading.Event()
    receive_audio = LiveCallHub.receive_audio

    def observe(hub, peer_id, frame):
        try:
            return receive_audio(hub, peer_id, frame)
        except CallPeerError as exc:
            if exc.code == "input_backpressure":
                held.set()
            raise

    monkeypatch.setattr(LiveCallHub, "receive_audio", observe)
    return held


async def _early_pcm(receive, incoming, held):
    from ouroboros.call_peers import AUDIO_QUEUE_FRAMES

    assert json.loads((await receive())["text"])["state"] == "preparing"
    for seq in range(AUDIO_QUEUE_FRAMES + 1):
        incoming.put_nowait({"type": "websocket.receive", "bytes": cp.encode_frame(
            cp.AudioFrame(cp.FRAME_AUDIO_IN, 0, seq, RATE, 0, INPUT))})
    assert await asyncio.to_thread(held.wait, TIMEOUT), "regular PCM never reached the actual queue bound"


@pytest.mark.parametrize("early_pcm", [False, True], ids=["once-live", "while-preparing"])
def test_incoming_call_runs_voice_and_retains_both_utterances(call_world, monkeypatch, early_pcm):
    from ouroboros.agent import OuroborosAgent

    release = threading.Event()
    if early_pcm:
        held = _observe_normal_backpressure(monkeypatch)
        original = OuroborosAgent._prepare_task_start

        def prepare(self, task, settings):
            assert release.wait(TIMEOUT)
            return original(self, task, settings)

        monkeypatch.setattr(OuroborosAgent, "_prepare_task_start", prepare)

    async def exercise(event_id, index):
        call = await _open(call_world, event_id)
        try:
            async with _peer(call_world, call["peer_path"]) as (receive, control, incoming):
                if early_pcm:
                    await _early_pcm(receive, incoming, held)
                    release.set()
                sent = early_pcm
                frames = []
                final_words = set()
                while not (frames and {QUESTION, ANSWER} <= final_words):
                    message = await receive()
                    assert message["type"] == "websocket.send", (message, call_world.published)
                    if message.get("bytes"):
                        frame = cp.decode_frame(message["bytes"])
                        assert frame.kind == cp.FRAME_AUDIO_OUT and frame.rate == RATE
                        frames.append(frame.pcm)
                        if len(b"".join(frames)) >= len(OUTPUT):
                            control(type="played", item_id="said", played_ms=20, played_samples=len(OUTPUT) // 2)
                        continue
                    status = json.loads(message["text"])
                    if status.get("state") == "live" and not sent:
                        replay = await _open_response(call_world, event_id)
                        assert replay.status_code == 409 and replay.json()["code"] == "presence_call_busy"
                        assert "peer_path" not in replay.json() and len(call_world.executions) == index + 1
                        incoming.put_nowait({"type": "websocket.receive", "bytes": cp.encode_frame(
                            cp.AudioFrame(cp.FRAME_AUDIO_IN, 0, 0, RATE, 0, INPUT))})
                        sent = True
                    if status.get("state") == "closed":
                        pytest.fail(f"call closed before exchanging both utterances: {status}")
                    if status.get("type") == "caption" and status.get("final"):
                        final_words.add(status["text"])
                assert sent and b"".join(frames) == OUTPUT
                control(type="bye", reason="test_done")
                await _settle(call_world, index=index)
        finally:
            from ouroboros.call_peers import close_hub

            release.set()
            close_hub(call["call_id"], "test_cleanup")
            if not call_world.executions[index].result.done():
                await _settle(call_world, index=index)
        return call

    first = asyncio.run(exercise(OPENING, 0))
    if not early_pcm:
        # The same conversation can take a different eligible event after the prior call ended.
        second = asyncio.run(exercise("second-incoming-test-call", 1))
        assert second["call_id"] != first["call_id"]
        assert len({execution.turn_id for execution in call_world.executions}) == 2
    # Verify the canonical consumer's room, not a transcript written by the fake provider.
    rows = [entry.row for entry in dialogue_store.iter_rows(call_world.root, "chat")]
    opening, = [row for row in rows if row.get("client_message_id") == OPENING]
    assert opening["chat_id"] != 1
    spoken = [row for row in rows if row.get("task_id") == opening["task_id"] and row.get("text") in {QUESTION, ANSWER}]
    assert [(row["text"], row["direction"], row["chat_id"], row["task_id"]) for row in spoken] == [
        (QUESTION, "in", opening["chat_id"], opening["task_id"]),
        (ANSWER, "out", opening["chat_id"], opening["task_id"]),
    ]
    assert not any((row.get("presence_recovery") or {}).get("code") == "call_start_failed" for row in rows)


@pytest.mark.parametrize(("hello", "phase"), [
    (True, "start"), (False, "start"), (True, "fit"), (True, "upgrade"), (True, "before-room"),
    (True, "stop"), (True, "stop-after-prep"), (True, "retain-busy"), (True, "result-busy"),
    (True, "budget"), (True, "extension"), (True, "origin-stub"), (True, "authority"), (True, "stop-after-error")],
    ids=["backpressured-peer", "no-hello", "typed-fit-refusal", "typed-upgrade-refusal", "before-room",
         "stop-with-pcm", "stop-after-prep", "retain-busy", "result-busy", "budget", "extension", "origin-stub",
         "unavailable-authority", "stop-after-error"])
def test_preparation_failure_is_retained_and_closes_the_call(call_world, monkeypatch, hello, phase):
    from ouroboros import call_peers
    from ouroboros.agent import OuroborosAgent
    from ouroboros.call_peers import LiveCallHub, close_hub, get_hub
    from ouroboros.context_fit import MinimumViewUnfit
    from ouroboros.gateway.history import _assemble_history_response
    from ouroboros.gateway.tasks import _record_stop
    from ouroboros.live_conversation import LiveConversationTurn
    from ouroboros.llm_ollama import OllamaUpgradeRequired
    from ouroboros import deployment_extensions, place_arrivals, plan_record, task_results, terminal_projection
    from ouroboros.task_results import load_task_result
    from ouroboros.store import StoreBusy
    from ouroboros.terminal_time import terminal_time_fact

    release, entered, pcm_accepted = threading.Event(), threading.Event(), threading.Event()
    invoked, voiced = [], []
    marker = "synthetic task preparation failure"
    real_plan_read = plan_record.load_plan_record
    stopped, interrupted = phase.startswith("stop"), phase == "before-room"
    real_preparation = OuroborosAgent._prepare_task_start
    real_write = task_results.write_task_result
    stop_intent, failure_clock, opened = {}, [], []
    observed, publish = threading.Event(), threading.Event()
    real_open = call_peers.open_hub

    def track_hub(spec):
        opened.append(spec.call_id)
        return real_open(spec)

    monkeypatch.setattr(call_peers, "open_hub", track_hub)
    if phase == "stop-after-error":
        error_type = presence_call.PresenceCallPreparationFailed
        initialize = error_type.__init__

        def hold_after_observation(self, *args, **kwargs):
            initialize(self, *args, **kwargs)
            failure_clock.append(self.observed_at)
            observed.set()
            assert publish.wait(TIMEOUT)

        monkeypatch.setattr(error_type, "__init__", hold_after_observation)
    if stopped:
        receive_audio = LiveCallHub.receive_audio

        def observe(hub, peer_id, frame):
            accepted = receive_audio(hub, peer_id, frame)
            if accepted and frame.pcm == INPUT:
                pcm_accepted.set()
            return accepted

        monkeypatch.setattr(LiveCallHub, "receive_audio", observe)
    else:
        held = _observe_normal_backpressure(monkeypatch)

    class LostBeforeRoom(BaseException):
        pass

    def lose_before_room(root, tid):
        assert load_task_result(root, tid, strict=True)["reason_code"] == "call_start_failed"
        # Natural failure wins a later Stop, even before its room line was published.
        assert _record_stop(tid, cascade=False, stop_action_id="test-stop-after-terminal") is None
        assert load_task_result(root, tid, strict=True)["reason_code"] == "call_start_failed"
        raise LostBeforeRoom

    def fail_retention(root, tid, **_named):
        running = load_task_result(root, tid, strict=True)
        assert running["status"] == "running"
        invoked.append({"id": tid})
        entered.set()
        assert release.wait(TIMEOUT)
        raise StoreBusy(marker)

    def fail_origin_stub(root, task):
        fail_retention(root, task["id"])

    def fail_authority_read(root, tid):
        if invoked:  # only the start's one authority read fails; the record is readable at settlement
            return real_plan_read(root, tid)
        invoked.append({"id": tid})
        entered.set()
        assert release.wait(TIMEOUT)
        raise OSError(marker)

    def busy_result(root, tid, status, **fields):
        if fields.get("reason_code") == "call_start_failed":
            original = fields["_publication"]

            def busy_write(*args, **kwargs):
                from ouroboros.cancel_intents import cancellation_projection_lock
                from ouroboros.store import bounded_wait

                # Only the transaction is ordered with Stop, and it cannot wait on acquisition.
                with pytest.raises(TimeoutError):
                    with cancellation_projection_lock(root, wait=False):
                        pytest.fail("terminal save did not hold the Stop projection lock")
                assert bounded_wait(5) == 0
                raise StoreBusy(marker)

            fields["_publication"] = lambda write, *args, **kwargs: original(busy_write, *args, **kwargs)
        return real_write(root, tid, status, **fields)

    def fail_preparation(self, task, settings):
        assert task["metadata"]["execution_transport"]["kind"] == "live_conversation"
        invoked.append(task)
        entered.set()
        assert release.wait(TIMEOUT), "fixture did not release preparation"
        if phase == "fit":
            raise MinimumViewUnfit(marker, fixed_tokens=2048, memory_tokens=1024, reserve_tokens=512,
                                   window_tokens=3072, ratio=1)
        if phase == "upgrade":
            raise OllamaUpgradeRequired(marker)
        if phase in {"stop-after-prep", "extension"}:
            return real_preparation(self, task, settings)
        if phase == "budget":
            return None
        raise RuntimeError(marker)

    if phase == "retain-busy":
        monkeypatch.setattr(place_arrivals, "retain_focus_source", fail_retention)
    elif phase == "origin-stub":
        monkeypatch.setattr("ouroboros.agent._persist_early_origin_stub", fail_origin_stub)
    elif phase == "authority":
        monkeypatch.setattr(plan_record, "load_plan_record", fail_authority_read)
        monkeypatch.setattr(LiveConversationTurn, "run", lambda *_a, **_k: voiced.append(True))
    else:
        monkeypatch.setattr(OuroborosAgent, "_prepare_task_context" if phase in {"fit", "upgrade"} else "_prepare_task_start",
                            fail_preparation)
    if phase == "result-busy":
        monkeypatch.setattr(task_results, "write_task_result", busy_result)
    if phase == "extension":
        monkeypatch.setattr(deployment_extensions, "hold_reason", lambda: deployment_extensions.HOLD_REASON)

    async def exercise():
        call = await _open(call_world)
        frames = []
        try:
            async with _peer(call_world, call["peer_path"], hello=hello) as (receive, _, incoming):
                if stopped:
                    assert json.loads((await receive())["text"])["state"] == "preparing"
                    assert await asyncio.to_thread(entered.wait, TIMEOUT)
                    incoming.put_nowait({"type": "websocket.receive", "bytes": cp.encode_frame(
                        cp.AudioFrame(cp.FRAME_AUDIO_IN, 0, 0, RATE, 0, INPUT))})
                    assert await asyncio.to_thread(pcm_accepted.wait, TIMEOUT), "no ordinary PCM reached the hub"
                elif hello:
                    await _early_pcm(receive, incoming, held)
                task_id = call_world.executions[0].turn_id
                if stopped:
                    if phase == "stop-after-error":
                        release.set()
                        assert await asyncio.to_thread(observed.wait, TIMEOUT)
                    # The actual owner gateway's intent writer before terminal publication.
                    intent = _record_stop(task_id, cascade=False, stop_action_id="test-start-stop")
                    assert intent and intent["request_id"]
                    stop_intent.update(intent)
                    assert load_task_result(call_world.root, task_id, strict=True)["status"] == "running"
                release.set()
                publish.set()
                while not frames or frames[-1]["type"] != "websocket.close":
                    frames.append(await receive())
            if interrupted:
                with pytest.raises(LostBeforeRoom):
                    await _settle(call_world)
            elif phase == "result-busy":
                with pytest.raises(presence_call.PresenceCallPreparationFailed):
                    await _settle(call_world)
            else:
                result = await _settle(call_world)
                assert result.task_id == task_id and not result.text
            assert get_hub(call["call_id"]) is None
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=call_world.app),
                                         base_url="http://host.test") as client:
                response = await client.get(f"/presence/work/{task_id}", headers={"x-skill-token": TOKEN.decode()})
            assert response.status_code == 200, response.text
            assert marker not in response.text
            replay = await _open_response(call_world)
            code = ("presence_attempt_outcome_unknown" if phase == "result-busy" else
                    "presence_turn_cancelled" if stopped else "call_start_failed")
            assert replay.status_code == 409, replay.text
            assert replay.json()["code"] == code and "peer_path" not in replay.json()
            assert marker not in replay.text and opened == [call["call_id"]] and len(call_world.executions) == 1
            return call["call_id"], frames, response.json()
        finally:
            release.set()
            publish.set()
            close_hub(call["call_id"], "test_cleanup")
            if not call_world.executions[0].result.done():
                done, _ = await asyncio.wait({asyncio.wrap_future(call_world.executions[0].result)}, timeout=TIMEOUT)
                for future in done:
                    future.exception()  # preserve the assertion that brought us into cleanup

    with monkeypatch.context() as cut:
        if interrupted:
            cut.setattr(terminal_projection, "settle_terminal_projection", lose_before_room)
        call_id, traffic, work = asyncio.run(exercise())
    assert traffic[-1] == {"type": "websocket.close", "code": 1000, "reason": "call_closed"}
    closed = [state for frame in traffic if (state := json.loads(frame.get("text", "{}"))).get("state") == "closed"]
    if hello:
        state, = closed
        assert state["reason"] == ("presence_ended" if stopped else "call_start_failed")
        assert state.get("detail") == (None if stopped else "The call could not start.")
        assert state.get("notice") == (None if stopped else
                                       {"code": "call_start_failed", "template": state["detail"], "values": {}})
        assert "action" not in state
    else:
        assert traffic == [traffic[-1]]
    assert marker not in repr(traffic) and not voiced
    task, = invoked
    task_id = task["id"]
    stored = load_task_result(call_world.root, task_id)
    if phase == "result-busy":
        assert stored["status"] == "running" and "reason_code" not in stored
        assert work["code"] == "presence_attempt_outcome_unknown"
        assert "occurred_at" not in work and work["text"] == ""
        return
    if stopped:
        assert (stored["status"], stored["reason_code"]) == ("cancelled", "cancelled")
        assert stored["cancel_origin"]["request_id"] == stop_intent["request_id"]
        terminal = terminal_time_fact(stored)
        stop_at = datetime.fromisoformat(stored["cancel_origin"]["requested_at"].replace("Z", "+00:00"))
        assert terminal["source"] == "executor_terminal"
        assert datetime.fromisoformat(terminal["occurred_at"].replace("Z", "+00:00")) >= stop_at
        if phase == "stop-after-error":
            assert datetime.fromisoformat(failure_clock[0].replace("Z", "+00:00")) < stop_at
        assert (work["task_id"], work["status"], work["code"], work["text"]) == (
            task_id, "cancelled", "presence_turn_cancelled", "")
        rows = [entry.row for entry in dialogue_store.iter_rows(call_world.root, "chat")]
        assert all(row.get("text") != "The call could not start." for row in rows)
        summary, = [row for row in rows if row.get("summary_id") == f"task-terminal:{task_id}"]
        assert summary["status"] == "cancelled" and summary["chat_id"] == stored["chat_id"]
        assert summary["terminal_time"] == terminal
        assert not call_world.published
        return
    assert (stored["status"], stored["reason_code"], stored["terminal_origin"]) == (
        "failed", "call_start_failed", "host_notice")
    assert (work["task_id"], work["call_id"], work["code"], work["status"], work["text"]) == (
        task_id, call_id, "call_start_failed", "failed", "")
    terminal = terminal_time_fact(stored)
    assert terminal["source"] == "executor_terminal" and terminal["occurred_at"] == work["occurred_at"]
    expected_private = {"fit": ("context_capacity", "3,584"), "upgrade": ("ollama_guard_unavailable", "Upgrade Ollama"),
                        "budget": ("budget_exhausted", "budget check"),
                        "extension": (deployment_extensions.HOLD_REASON, "required deployment extension"),
                        "authority": ("authority_source_unavailable", "call's authority was unavailable")}
    if phase in expected_private:
        from starlette.requests import Request
        from ouroboros.gateway.tasks import _task_get_response

        code, phrase = expected_private[phase]
        request = Request({"type": "http", "app": SimpleNamespace(state=SimpleNamespace(drive_root=call_world.root)),
                           "query_string": b"", "path_params": {"task_id": task_id}})
        detail = _task_get_response(request)
        assert detail.status_code == 200, detail.body
        owner = json.loads(detail.body)
        assert owner["failure"]["reason_code"] == code and phrase in owner["result"]
        assert phrase not in repr(work) and phrase not in repr(traffic) and marker not in owner["result"]
        if phase == "authority":  # the refusal's own words and source stay inside the agent
            assert "plan/review" not in repr((stored.get("result"), stored.get("failure"), work, traffic))
    if interrupted:
        assert not any(entry.row.get("summary_id") == f"task-terminal:{task_id}"
                       for entry in dialogue_store.iter_rows(call_world.root, "chat"))
        assert terminal_projection.reconcile_terminal_projections(call_world.root) == 1
    assert terminal_projection.reconcile_terminal_projections(call_world.root) == 0
    rows = [entry.row for entry in dialogue_store.iter_rows(call_world.root, "chat")]
    opening, = [row for row in rows if row.get("client_message_id") == OPENING]
    system, = [row for row in rows if row.get("task_id") == task_id and row.get("direction") == "system"]
    assert system["summary_id"] == f"task-terminal:{task_id}"
    assert system["direction"] == "system" and system["task_id"] == opening["task_id"] == task_id
    assert system["chat_id"] == opening["chat_id"] == stored["chat_id"]
    assert system["presence_recovery"]["call_id"] == call_id
    assert system["terminal_time"] == terminal
    history = json.loads(_assemble_history_response(call_world.root, opening["chat_id"], 20, 20))
    message, = [row for row in history["messages"] if row.get("text") == "The call could not start."]
    assert (message["role"], message["system_type"], message["task_id"]) == ("system", "terminal_incident", task_id)
    assert marker not in repr(system) and not call_world.published
    assert not list(call_world.root.glob("**/conversation-wire.jsonl"))


@pytest.mark.parametrize("stop", [True, False], ids=["stop", "late-uncertain"])
def test_only_the_proven_preparation_failure_is_reclassified(call_world, monkeypatch, stop):
    from ouroboros.agent import OuroborosAgent
    from ouroboros.call_peers import close_hub
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.llm_ollama import OllamaUpgradeRequired
    from ouroboros.task_results import load_task_result, write_task_result

    release = threading.Event()
    entered = threading.Event()
    invoked = []

    def end(self, task, *_):
        invoked.append(task["id"])
        entered.set()
        assert release.wait(TIMEOUT)
        if stop:
            raise PhysicalDispatchInterrupted("cancelled")
        error = OllamaUpgradeRequired("unknown outcome after entering the body")
        error.before_task_start = True  # a flag alone cannot prove where the exception came from
        raise error

    monkeypatch.setattr(OuroborosAgent, "_prepare_task_start" if stop else "_handle_task_scoped", end)

    async def exercise():
        call = await _open(call_world)
        try:
            async with _peer(call_world, call["peer_path"]) as (receive, _, _):
                assert json.loads((await receive())["text"])["state"] == "preparing"
                assert await asyncio.to_thread(entered.wait, TIMEOUT)
                if stop:
                    # The supervisor's already-written terminal must remain the first outcome.
                    write_task_result(call_world.root, call_world.executions[0].turn_id, "cancelled",
                                      reason_code="owner_stop")
                release.set()
                states = []
                while (frame := await receive())["type"] != "websocket.close":
                    states.append(json.loads(frame["text"]))
                closed, = [state for state in states if state.get("state") == "closed"]
                assert closed["reason"] == "presence_ended"
            with pytest.raises(PhysicalDispatchInterrupted if stop else OllamaUpgradeRequired) as error:
                await _settle(call_world)
            assert not isinstance(error.value, presence_call.PresenceCallPreparationFailed)
        finally:
            release.set()
            close_hub(call["call_id"], "test_cleanup")

    asyncio.run(exercise())
    task_id, = invoked
    stored = load_task_result(call_world.root, task_id)
    assert (stored["status"], stored.get("reason_code")) == (("cancelled", "owner_stop") if stop else ("running", None))
    row, = [entry.row for entry in dialogue_store.iter_rows(call_world.root, "chat")
            if entry.row.get("summary_id") == f"presence-retained:{task_id}"]
    assert row["presence_recovery"]["code"] == ("presence_turn_cancelled" if stop else "presence_attempt_outcome_unknown")
