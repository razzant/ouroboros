"""Exact transport receipts share autobiography without resending or replay scans."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.requests import Request
from starlette.testclient import TestClient

import ouroboros.presence_delivery as delivery
from ouroboros.gateway.host_service import create_host_service_app
from tests.test_host_service_api import FakeBridge, _seed_presence_behavior, _seed_token
from tests._store_shared import seed_result
from tests._dialogue import chat_rows, healthy_main_fixture, import_all  # noqa: F401 -- the "healthy_main" fixture
from ouroboros import dialogue_store as ds
from tests.test_place_focus import focus as focus, task_for


@pytest.fixture(autouse=True)
def isolated_supervisor(tmp_path, monkeypatch):
    import supervisor.message_bus as bus
    import supervisor.state as state
    from tests.conversation_carrier_support import host_lane

    host_lane(monkeypatch, tmp_path)
    monkeypatch.setattr(bus, "DATA_DIR", tmp_path)
    for name, value in {
        "DRIVE_ROOT": tmp_path, "STATE_PATH": tmp_path / "state/state.json",
        "STATE_LAST_GOOD_PATH": tmp_path / "state/state.last_good.json",
        "STATE_LOCK_PATH": tmp_path / "locks/state.lock",
    }.items():
        monkeypatch.setattr(state, name, value)
    yield
    from ouroboros.presence_carrier import set_presence_runner
    from tests.conversation_carrier_support import join_host_lane_carriers

    join_host_lane_carriers()  # its carriers settle after the waiters: that tail stays in this world
    set_presence_runner(tmp_path, None)  # the runner its Hosts registered for this root leaves with it


def _payload(**changes):
    return {
        "schema_version": 1, "delivery_id": "send:one", "part_id": "0",
        "state": "delivered", "provider": "slack", "account_id": "workspace-1",
        "conversation_id": "D-exact", "thread_id": "100.1", "text": "Exact café\nreply",
        "format": "markdown", "message": {"provider_message_id": "100.2"},
        "origin": {"kind": "tool"}, **changes,
    }


def _client(tmp_path, **kwargs):
    _seed_token(tmp_path, skill="transport", token="receipt-token",
                permissions=["presence"], manifest_permissions=["presence"])
    return TestClient(create_host_service_app(tmp_path, **kwargs))


def _post(client, payload):
    return client.post("/presence/delivery", json=payload, headers={"X-Skill-Token": "receipt-token"})


def _rows(tmp_path):
    return chat_rows(tmp_path)


def _history_request(query=b""):
    """A served request always has its app: the history door reads the serving generation from ``app.state``."""
    return Request({"type": "http", "method": "GET", "path": "/api/chat/history", "query_string": query,
                    "headers": [], "app": SimpleNamespace(state=SimpleNamespace())})


@pytest.mark.parametrize("state,direction", [
    ("delivered", "out"), ("failed", "system"), ("uncertain", "system"),
])
def test_http_records_exact_facts_with_nonterminal_history_type(tmp_path, state, direction, healthy_main):
    client = _client(tmp_path)
    payload = _payload(state=state, message={"provider_message_id": "100.2", "subject": "Café", "to": ["reader@example.test"]})
    assert _post(client, payload).json() == {"ok": True, "recorded": True, "duplicate": False,
                                            "history_coverage": "indexed"}
    row, = _rows(tmp_path)
    assert row["direction"] == direction
    assert row["text"] == payload["text"] and row["format"] == payload["format"]
    assert row["type"] == "presence_delivery" and row["task_id"] == ""
    assert row["source"] == "skill:transport"
    assert row["transport"]["delivery"]["state"] == state
    for key in ("provider", "account_id", "conversation_id", "thread_id", "message", "origin"):
        assert row["transport"][key] == payload[key]
    from ouroboros.gateway.history import make_chat_history_endpoint

    from ouroboros.dialogue_import import export_for_older_body
    export_for_older_body(tmp_path)  # Transition (unit H): history endpoint still owns the file reader.
    request = _history_request()
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(request))
    assert not [item for item in json.loads(response.body)["messages"] if item.get("text") == payload["text"]]
    request = _history_request(f"chat_id={row['chat_id']}".encode())
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(request))
    projected = [item for item in json.loads(response.body)["messages"] if item.get("text") == payload["text"]]
    assert len(projected) == 1
    assert projected[0]["system_type"] == "presence_delivery"


@pytest.mark.parametrize("change", [
    {"schema_version": True}, {"state": "queued"},
    {"part_id": 0}, {"part_id": "part-0"}, {"account_id": ""}, {"origin": {"kind": "tool", "authority": "owner"}}, {"message": []},
    {"sends_as": {"id": "forged", "label": "Forged", "kind": "user"}},
    {"message": {"answered": 1}}, {"message": {"answered": "true"}}, {"message": {"answered": None}},
])
def test_invalid_wire_is_400_without_chat_mutation(tmp_path, change):
    response = _post(_client(tmp_path), _payload(**change))
    assert response.status_code == 400
    assert _rows(tmp_path) == []


def test_auth_permission_and_admission_refusals(tmp_path, monkeypatch):
    client = _client(tmp_path)
    assert client.post("/presence/delivery", json=_payload()).status_code == 403
    _seed_token(tmp_path, skill="ungranted", token="no-permission",
                permissions=[], manifest_permissions=["presence"])
    assert client.post("/presence/delivery", json=_payload(), headers={"X-Skill-Token": "no-permission"}).status_code == 403
    ctx = client.app.state.host_service_context
    monkeypatch.setattr(ctx.rate_limiter, "allow", lambda _key: False)
    assert _post(client, _payload()).status_code == 429
    monkeypatch.setattr(ctx.rate_limiter, "allow", lambda _key: True)
    monkeypatch.setattr(ctx, "_enter_inflight", lambda _skill: False)
    assert _post(client, _payload()).status_code == 429
    assert _rows(tmp_path) == []


def test_duplicate_conflict_physical_parts_and_distinct_skill(tmp_path):
    client = _client(tmp_path)
    assert _post(client, _payload()).status_code == 200
    assert _post(client, _payload()).json()["duplicate"] is True
    for changes in ({"text": "changed"}, {"conversation_id": "another"}, {"message": {"provider_message_id": "other"}}):
        assert _post(client, _payload(**changes)).status_code == 409
    assert _post(client, _payload(part_id="1", text="Part two")).status_code == 200
    assert _post(client, _payload(part_id="status", state="uncertain", text="Remaining part unconfirmed")).status_code == 200
    client.app.state.host_service_context.presence_deliveries.record("another-transport", _payload())
    assert len(_rows(tmp_path)) == 4


def test_receipt_reads_are_addressed_and_repeated_callbacks_reuse_the_named_fact(tmp_path, monkeypatch):
    from tests.test_dialogue_addressed_readers import metered

    ds.append(tmp_path, "chat", {"chat_id": 1, "text": "foreign"})
    recorder = delivery.PresenceDeliveryRecorder(tmp_path)
    with metered(monkeypatch) as first:
        recorder.record("transport", _payload())
    with metered(monkeypatch) as duplicate:
        assert recorder.record("transport", _payload())["duplicate"]
    assert first["steps"] > 0 and duplicate["steps"] == 0
    assert len(_rows(tmp_path)) == 2


def test_simultaneous_identical_callbacks_write_one_row(tmp_path):
    recorder = delivery.PresenceDeliveryRecorder(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: recorder.record("transport", _payload()), range(24)))
    assert sum(not result["duplicate"] for result in results) == 1
    assert len(_rows(tmp_path)) == 1


def test_rotation_and_restart_keep_receipt_identity(tmp_path):
    recorder = delivery.PresenceDeliveryRecorder(tmp_path)
    recorder.record("transport", _payload())
    archive = tmp_path / "archive"
    archive.mkdir(exist_ok=True)
    (archive / "chat_20260918.jsonl").write_text("frozen archive is not read\n", encoding="utf-8")
    assert recorder.record("transport", _payload())["duplicate"] is True
    assert recorder.record("transport", _payload(delivery_id="later"))["duplicate"] is False
    restarted = delivery.PresenceDeliveryRecorder(tmp_path)
    assert restarted.record("transport", _payload())["duplicate"] is True
    assert restarted.record("transport", _payload(delivery_id="later"))["duplicate"] is True
    with pytest.raises(delivery.PresenceDeliveryConflict):
        restarted.record("transport", _payload(text="conflict after restart"))
    assert len(_rows(tmp_path)) == 2


@pytest.mark.parametrize("landed", [False, True])
def test_ambiguous_write_failure_invalidates_projection_before_retry(tmp_path, monkeypatch, landed):
    import supervisor.message_bus as bus

    client = _client(tmp_path)
    writer = bus.log_chat

    def fail(*args, **kwargs):
        if landed:
            writer(*args, **kwargs)
        raise OSError("simulated lost write acknowledgement")

    monkeypatch.setattr(bus, "log_chat", fail)
    assert _post(client, _payload()).status_code == 503
    assert client.app.state.host_service_context.presence_deliveries._index is None
    monkeypatch.setattr(bus, "log_chat", writer)
    retry = _post(client, _payload())
    assert retry.status_code == 200 and retry.json()["duplicate"] is landed
    assert len(_rows(tmp_path)) == 1


def test_gapped_retained_chain_accepts_with_explicit_uncertainty(tmp_path):
    client = _client(tmp_path)
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs/chat.jsonl").write_text("{broken\n", encoding="utf-8")
    response = _post(client, _payload())
    assert response.status_code == 200
    assert response.json() == {"ok": True, "recorded": True, "duplicate": False,
                               "history_coverage": "gapped"}
    assert ds.range_coverage(tmp_path, "chat")["gaps"] == 1
    assert _rows(tmp_path)[0]["type"] == "presence_delivery"
    # A readable later receipt keeps its exact identity even across a gap.
    restarted = delivery.PresenceDeliveryRecorder(tmp_path)
    assert restarted.record("transport", _payload())["duplicate"] is True
    with pytest.raises(delivery.PresenceDeliveryConflict):
        restarted.record("transport", _payload(text="changed"))


def test_readable_history_conflict_still_refuses_even_when_other_rows_are_gapped(tmp_path):
    client = _client(tmp_path)
    assert _post(client, _payload()).status_code == 200
    row = _rows(tmp_path)[0]
    ds.append(tmp_path, "chat", {**row, "text": "conflicting retained text"})
    with pytest.raises(OSError, match="conflicting retained"):
        delivery.PresenceDeliveryRecorder(tmp_path).record("transport", _payload())


def test_receipt_after_torn_tail_starts_a_new_parseable_record(tmp_path):
    recorder = delivery.PresenceDeliveryRecorder(tmp_path)
    assert recorder.record("transport", _payload())["recorded"] is True
    path = tmp_path / "logs/chat.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(b'{"interrupted":')
    import_all(tmp_path)
    assert recorder.record("transport", _payload(delivery_id="next"))["recorded"] is True
    assert ds.range_coverage(tmp_path, "chat")["gaps"] == 1
    assert _rows(tmp_path)[-1]["transport"]["delivery"]["delivery_id"] == "next"
    # Cold reconstruction cannot prove whether the broken row was a receipt.
    late = delivery.PresenceDeliveryRecorder(tmp_path).record("transport", _payload(delivery_id="third"))
    assert late["history_coverage"] == "gapped"


def test_required_writer_refusal_does_not_ack_or_fill_index(tmp_path, monkeypatch):

    client = _client(tmp_path)
    append = ds.append

    def fail(*args, **kwargs):
        raise ds.StoreError("required dialogue append failed")

    monkeypatch.setattr(ds, "append", fail)
    assert _post(client, _payload()).status_code == 503
    assert client.app.state.host_service_context.presence_deliveries._index is None
    assert _rows(tmp_path) == []
    monkeypatch.setattr(ds, "append", append)
    assert _post(client, _payload()).json()["duplicate"] is False


def test_cold_chain_io_failure_remains_retryable(tmp_path, monkeypatch):
    real_reader = ds.require_imported

    def unavailable(*args, **kwargs):
        raise ds.StoreMigrating("Dialogue history is still importing")

    client = _client(tmp_path)
    monkeypatch.setattr(ds, "require_imported", unavailable)
    assert _post(client, _payload()).status_code == 503
    assert _rows(tmp_path) == []
    monkeypatch.setattr(ds, "require_imported", real_reader)
    assert _post(client, _payload()).json()["duplicate"] is False


@pytest.mark.parametrize("owner", ["transport", "another-transport", None])
def test_task_lineage_requires_stored_task_owned_by_reporting_transport(tmp_path, owner):
    if owner is not None:
        seed_result(tmp_path, "turn-1", {
            "_schema_version": 1, "task_id": "turn-1", "status": "completed",
            "metadata": {"presence": {"transport_skill": owner, "binding_id": "b" * 32,
                                      "event": {"source_event_id": "in-1"}}},
        })
    payload = _payload(origin={"kind": "tool", "task_id": "turn-1", "source_event_id": "in-1"})
    assert _post(_client(tmp_path), payload).status_code == 200
    row, = _rows(tmp_path)
    assert row["task_id"] == ("turn-1" if owner == "transport" else "")
    assert row["transport"]["origin"] == payload["origin"]
    assert ("presence_provenance" in row["transport"]["delivery"]) is (owner == "transport")


@pytest.mark.parametrize(("identity", "sends_as_owner", "reporter"), [
    (None, False, "bridge"),
    pytest.param({"reads_as": []}, True, "other-bridge", id='identity1-True-other-bridge'),
    pytest.param({
    "sends_as": {"id": "account", "label": "Mailbox café", "kind": "user"},
}, False, "bridge", id='identity2-False-bridge'),
])
def test_receipt_keeps_focus_identity_snapshot_without_changing_v1(focus, identity, sends_as_owner, reporter):
    root, _, _, _ = focus
    task = task_for(focus)
    task["metadata"]["focus"].update(identity=identity, identity_owner=sends_as_owner)
    seed_result(root, task["id"], {**task, "status": "running"})
    payload = _payload(provider="chat", account_id="a", conversation_id="r", thread_id="",
                       origin={"kind": "automatic", "task_id": task["id"], "source_event_id": "event1"})
    recorder = delivery.PresenceDeliveryRecorder(root)
    assert recorder.record(reporter, payload)["duplicate"] is False
    row, = _rows(root)
    sends_as = (identity or {}).get("sends_as")
    if sends_as and reporter == "bridge":
        assert row["transport"]["sends_as"] == sends_as
        assert row["transport"]["sends_as_owner"] is sends_as_owner
    else:
        assert "sends_as" not in row["transport"] and "sends_as_owner" not in row["transport"]
    assert delivery._payload_from_row(row) == (reporter, payload)
    # Receipt replay uses its original snapshot even after task metadata changes.
    task["metadata"]["focus"].update(identity={"sends_as": {"id": "new", "label": "New", "kind": "bot"}},
                                      identity_owner=not sends_as_owner)
    seed_result(root, task["id"], {**task, "status": "running"})
    assert delivery.PresenceDeliveryRecorder(root).record(reporter, payload)["duplicate"] is True
    assert _rows(root) == [row]


def test_own_clock_receipt_has_no_focus_identity(tmp_path):
    wake = json.loads((Path(__file__).parent / "fixtures/wake_document_214a31b6.json").read_text(encoding="utf-8"))
    assert "finished_at" not in wake and wake["terminal_time"]["occurred_at"] and wake["wake_silent"]
    seed_result(tmp_path, wake["task_id"], wake)
    payload = _payload(origin={"kind": "tool", "task_id": wake["task_id"]})
    delivery.PresenceDeliveryRecorder(tmp_path).record("transport", payload)
    row, = _rows(tmp_path)
    assert "sends_as" not in row["transport"] and "sends_as_owner" not in row["transport"]
    assert delivery._payload_from_row(row) == ("transport", payload)


def _turn_payload(binding_id):
    return {"binding_id": binding_id, "event": {
        "source_event_id": "event-1", "provider": "telegram", "account_id": "bot-1",
        "conversation_id": "room-1", "thread_id": "topic-1", "conversation_key": "ignored",
        "actor": {"platform_actor_id": "user-7"}, "conversation": {}, "message": {}, "text": "Hello",
    }}


@pytest.mark.parametrize("requested,actual", [(None, 0), (0, 0), (1, 1), (1, 0)])
def test_host_negotiates_and_echoes_actual_original_mode(tmp_path, requested, actual):
    _seed_token(tmp_path, skill="telegram-bot", token="receipt-token",
                permissions=["presence"], manifest_permissions=["presence"])
    binding = _seed_presence_behavior(tmp_path)
    captured = []

    def runner(**kwargs):
        captured.append(kwargs["event"].delivery_reporting_version)
        return SimpleNamespace(outcome="message", text="Reply", task_id="turn-1", work_ref="", delivery_reporting_version=actual)

    client = TestClient(create_host_service_app(tmp_path, presence_runner=runner))
    identity = client.get("/identity", headers={"X-Skill-Token": "receipt-token"})
    assert identity.json()["presence_delivery_version"] == 1
    payload = _turn_payload(binding)
    if requested is not None:
        payload["delivery_reporting_version"] = requested
    result = client.post("/presence/turn", json=payload, headers={"X-Skill-Token": "receipt-token"})
    assert result.status_code == 200
    assert captured == [requested or 0]
    assert result.json()["delivery_reporting_version"] == actual


@pytest.mark.parametrize("version", [True, False, -1])
def test_host_rejects_noninteger_or_unknown_turn_mode_before_model(tmp_path, version):
    client = _client(tmp_path, presence_runner=lambda **kwargs: pytest.fail("must not execute"))
    payload = {"delivery_reporting_version": version, "event": {}, "binding_id": "b" * 32}
    response = client.post("/presence/turn", json=payload, headers={"X-Skill-Token": "receipt-token"})
    assert response.status_code == 400


@pytest.mark.parametrize(("version", "status"), [(None, "running"), (0, "completed"), (1, "running")])
def test_deferred_work_echoes_original_persisted_mode(tmp_path, status, version):
    _seed_token(tmp_path, skill="telegram-bot", token="receipt-token",
                permissions=["presence"], manifest_permissions=["presence"])
    binding = _seed_presence_behavior(tmp_path)
    presence = {"binding_id": binding}
    if version is not None:
        presence["delivery_reporting_version"] = version
    seed_result(tmp_path, "work-1", {
        "_schema_version": 1, "task_id": "work-1", "status": status,
        "metadata": {"presence": presence, "presence_outcome": "message"}, "result": "Late reply",
    })
    response = TestClient(create_host_service_app(tmp_path)).get(
        "/presence/work/work-1", params={"binding_id": binding}, headers={"X-Skill-Token": "receipt-token"},
    )
    assert response.status_code == (202 if status == "running" else 200)
    assert response.json()["delivery_reporting_version"] == (version or 0)


def test_inbound_initiated_and_receipt_paths_derive_one_conversation_identity(tmp_path, monkeypatch):
    from ouroboros.presence_bindings import PresenceBinding, PresenceEndpoint
    from tests.frozen_presence_bindings import new_presence_binding_id, save_presence_binding
    from ouroboros.presence_runner import _stable_numeric_id
    from tests.presence_legacy_helpers import legacy_tools as get_tools
    from ouroboros.tools.registry import ToolContext

    _seed_token(tmp_path, skill="telegram-bot", token="receipt-token",
                permissions=["presence"], manifest_permissions=["presence"])
    inbound_binding = _seed_presence_behavior(tmp_path, account_wide=True)
    events = []

    def runner(**kwargs):
        from ouroboros.presence_runner import PresenceTurnResult

        events.append(kwargs["event"])
        return PresenceTurnResult(outcome="silent", text="", task_id="turn", work_ref="")

    client = TestClient(create_host_service_app(tmp_path, presence_runner=runner))
    initiate = next(item for item in get_tools() if item.name == "initiate_presence")
    identities = {}
    bindings = {}
    for thread in ("", "topic-1"):
        endpoint = PresenceEndpoint("telegram", "bot-1", "room-1", thread)
        bindings[thread] = save_presence_binding(tmp_path, PresenceBinding(
            new_presence_binding_id(), "telegram-bot", "community-helper", endpoint, endpoint))
    for thread in ("", "topic-1"):
        payload = _turn_payload(inbound_binding)
        payload["event"].update(source_event_id=f"in-{thread}", thread_id=thread)
        assert client.post("/presence/turn", json=payload, headers={"X-Skill-Token": "receipt-token"}).status_code == 200
        binding = bindings[thread]
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
        assert json.loads(initiate.handler(ctx, binding.binding_id, "Say hello.", f"wake-{thread}"))["ok"] is True
        receipt = _payload(provider="telegram", account_id="bot-1", conversation_id="room-1", thread_id=thread,
                           delivery_id=f"send:{thread}")
        assert _post(client, receipt).status_code == 200
        inbound, initiated = events[-2:]
        row = _rows(tmp_path)[-1]
        key = f"telegram:bot-1:room-1:{thread or '0'}"
        assert inbound.conversation_key == initiated.conversation_key == row["transport"]["conversation_key"] == key
        assert row["chat_id"] == _stable_numeric_id("presence-conversation", key)
        identities[thread] = (key, row["chat_id"])
    assert identities[""][0] != identities["topic-1"][0] and identities[""][1] != identities["topic-1"][1]


def _hub(tmp_path, runner):
    _seed_token(tmp_path, skill="telegram-bot", token="receipt-token", permissions=["presence", "inject_chat"],
                manifest_permissions=["presence", "inject_chat"])
    binding = _seed_presence_behavior(tmp_path)
    bridge = FakeBridge()
    client = TestClient(create_host_service_app(tmp_path, presence_runner=runner, bridge_getter=lambda: bridge))
    return client, binding, client.app.state.host_service_context


def _turn(client, binding, index):
    payload = _turn_payload(binding)
    payload["event"]["source_event_id"] = f"event-{index}"
    return client.post("/presence/turn", json=payload, headers={"X-Skill-Token": "receipt-token"})


def _inject(client):
    return client.post("/chat/inject", json={"text": "hello", "chat_id": 1234},
                       headers={"X-Skill-Token": "receipt-token"})


def _silent(**_kwargs):
    return SimpleNamespace(outcome="silent", text="", task_id="turn", work_ref="")


def test_five_open_turns_leave_receipts_and_inject_admitted(tmp_path):
    entered, release = threading.Semaphore(0), threading.Event()

    def runner(**kwargs):
        entered.release()
        release.wait(10)
        return _silent(**kwargs)

    client, binding, ctx = _hub(tmp_path, runner)
    with ThreadPoolExecutor(max_workers=5) as pool:
        turns = [pool.submit(_turn, client, binding, index) for index in range(5)]
        try:
            # One conversation: the Host gate runs one turn; the other four queue, holding their budget.
            assert entered.acquire(timeout=10)
            deadline = time.monotonic() + 10
            while len(ctx.presence_turns.live()) < 5 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(ctx.presence_turns.live()) == 5
            assert _turn(client, binding, 5).status_code == 429  # the turn budget itself still binds
            assert _post(client, _payload()).status_code == 200
            assert _inject(client).status_code == 202
        finally:
            release.set()
        assert [future.result().status_code for future in turns] == [200] * 5
    assert not any(ctx._inflight.values())


def test_five_open_receipts_leave_turns_and_inject_admitted(tmp_path, monkeypatch):
    entered, release = threading.Semaphore(0), threading.Event()
    client, binding, ctx = _hub(tmp_path, _silent)
    record = ctx.presence_deliveries.record

    def slow_record(skill, payload):
        entered.release()
        release.wait(10)
        return record(skill, payload)

    monkeypatch.setattr(ctx.presence_deliveries, "record", slow_record)
    with ThreadPoolExecutor(max_workers=5) as pool:
        receipts = [pool.submit(_post, client, _payload(part_id=str(index), text=f"Part {index}"))
                    for index in range(5)]
        try:
            assert all(entered.acquire(timeout=10) for _ in range(5))
            assert _post(client, _payload(part_id="5", text="Part 5")).status_code == 429
            assert _turn(client, binding, 0).status_code == 200
            assert _inject(client).status_code == 202
        finally:
            release.set()
        assert [future.result().status_code for future in receipts] == [200] * 5
    assert not any(ctx._inflight.values())


def test_receipt_and_turn_slots_return_on_success_and_on_exceptions(tmp_path, monkeypatch):
    def crashing_runner(**_kwargs):
        raise RuntimeError("runner crashed")

    client, binding, ctx = _hub(tmp_path, crashing_runner)
    assert [_post(client, _payload(part_id=str(index), text=f"Part {index}")).status_code
            for index in range(7)] == [200] * 7  # more than five sequential receipts
    assert [_turn(client, binding, index).status_code for index in range(7)] == [500] * 7

    def failing_record(_skill, _payload):
        raise RuntimeError("history write failed")

    monkeypatch.setattr(ctx.presence_deliveries, "record", failing_record)
    assert [_post(client, _payload(part_id="9")).status_code for _ in range(7)] == [503] * 7
    assert not any(ctx._inflight.values())


@pytest.fixture(autouse=True)
def _focus_admission_enabled(monkeypatch):
    monkeypatch.setattr("ouroboros.presence_admission.focus_enabled", lambda _root: True)
    monkeypatch.setattr("ouroboros.presence_admission.focus_allowance", lambda _root: {"status": "available", "remaining_usd": 10})
