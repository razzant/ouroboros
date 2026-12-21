"""Foreground pass custody across bridge turns while the progress writer owns a slot."""

from queue import Queue
from types import SimpleNamespace

import pytest

from ouroboros import server_liveness, store_bindings
from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
from supervisor import event_observation, events, events_chat_delivery, message_bus
from supervisor.event_observation import ObservedEventQueue, activity_room_retry, main_pass_owns_retry, progress_lineage


class _Bus(ObservedEventQueue):
    def __init__(self):
        super().__init__()
        self.cuts, self.restored = [], []

    def drain_pass_batch(self, limit, remaining, split_telemetry=False):
        self.cuts.append(remaining)
        return super().drain_pass_batch(limit, remaining, split_telemetry)

    def restore_front(self, first_seq, *, retry_first=False):
        self.restored.append((first_seq, retry_first))
        return super().restore_front(first_seq, retry_first=retry_first)


class _Slot:
    """Only write completion is controlled; dispatch, bus and input use their production entrypoints."""

    def __init__(self, trace):
        self.trace, self.pending, self.ready = trace, False, False

    def publish_ready(self):
        if self.pending and self.ready:
            self.trace.append("published")
            self.pending = False
        return not self.pending

    def idle(self):
        pass


@pytest.fixture
def foreground(tmp_path, monkeypatch):
    import server

    bridge, bus, trace, clock, wall = message_bus.LocalChatBridge(), _Bus(), [], [10.0], [1000.0]
    slot = _Slot(trace)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, bridge=bridge, progress_writer=slot,
                          load_state=lambda: {}, append_jsonl=lambda _path, row: pytest.fail(str(row)))
    now = SimpleNamespace(monotonic=lambda: clock[0], time=lambda: wall[0])
    monkeypatch.setattr(server_liveness, "time", now)
    monkeypatch.setattr(event_observation, "time", now)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 0.5)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_TAKE_MAX_EVENTS", 3)
    monkeypatch.setattr(server.display_projections, "record_owner_activity", lambda *a, **kw: None)
    monkeypatch.setattr(message_bus, "record_inbound_message", lambda *a, **kw: {"row": "accepted"})
    offset = [0]

    def drain(*, stopping=lambda: False, event_bus=bus, split_telemetry=True):
        return server._drain_foreground(event_bus, ctx, [clock[0], {}, 0, None], offset, stopping=stopping,
                                        on_restart=lambda *_: pytest.fail("unexpected restart"), idle_timeout=0,
                                        split_telemetry=split_telemetry)

    return SimpleNamespace(server=server, bus=bus, bridge=bridge, trace=trace, clock=clock, wall=wall,
                           slot=slot, ctx=ctx, offset=offset, drain=drain)


def _step(label):
    return {"type": "send_message", "text": label, "is_progress": True, "task_id": "leaf", "root_task_id": "root"}


def _final():
    return {"type": "send_message", "text": "F", "delivery_id": "final:root:1", "task_id": "root"}


def _senders(host, monkeypatch):
    deadline, stamps = [], []

    def send(evt, _ctx, *, progress_writer, first_put, progress_lineage):
        assert progress_writer is host.slot and not progress_writer.pending
        label = evt["text"]
        host.trace.append(label)
        assert store_bindings._ONE_READ.get() is not None and main_pass_owns_retry.get()
        deadline.append(activity_room_retry.get())
        stamps.append(first_put)
        if label == "P1":
            assert progress_lineage == ("leaf", "root")
            activity_room_retry.set(None)  # the first pass spent its one binding retry
            host.slot.pending = True
        elif label == "F":
            assert progress_lineage == ("root",) and first_put is None
            assert host.bus.delivery_outstanding(evt["delivery_id"])

    def wake(_root, *, delivery_id):
        assert not host.bus.delivery_outstanding(delivery_id)
        host.trace.append("wake replay")

    monkeypatch.setitem(events.EVENT_HANDLERS, "send_message", send)
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_done", lambda *_, **__: host.trace.append("Done"))
    monkeypatch.setattr(events_chat_delivery, "request_deferred_delivery_replay", wake, raising=False)
    return deadline, stamps


@pytest.mark.parametrize("expires", [False, True])
def test_accepted_intake_has_its_own_scope_and_keeps_the_cut_and_deadline(foreground, monkeypatch, expires):
    host = foreground
    deadline, stamps = _senders(host, monkeypatch)
    for evt in (_step("P1"), _step("P2"), _final(), {"type": "task_done", "task_id": "root"}):
        host.bus.put(evt)

    def wait(ready):
        # Input appears after the cut and after dispatch offered the write, before it can publish.
        assert host.slot.pending and not ready() and host.bus.cuts == [None]
        host.bridge.enqueue_local_message("correct", client_message_id="M0", received_at="2026-01-01T00:00:00Z")

    def route(_bridge, _ctx, incoming):
        assert host.trace == ["P1"] and host.slot.pending
        assert store_bindings._ONE_READ.get() is None and not main_pass_owns_retry.get()
        assert activity_room_retry.get() is None
        assert incoming["origin_message_ref"] == {"row": "accepted"}
        assert (incoming["client_message_id"], incoming["received_at"]) == ("M0", "2026-01-01T00:00:00Z")
        host.trace.append("M0")
        # Late foreground must stay outside this pass.
        host.bus.put({"type": "work_lead", "task_id": "other"})
        delta = 0.75 if expires else 0.125
        host.clock[0] += delta
        host.wall[0] += delta
        host.slot.ready = True

    monkeypatch.setattr(host.bridge, "wait_inbox_or", wait)
    monkeypatch.setattr(host.server, "_route_owner_message", route)
    assert host.drain() is True and host.offset == [2]
    if expires:
        assert host.trace == ["P1", "M0", "published"]
        assert host.bus.restored == [(2, False)] and host.bus.qsize() == 4
        assert deadline == [10.5] and stamps == [1000.0]
    else:
        assert host.trace == ["P1", "M0", "published", "P2", "F", "wake replay", "Done"]
        assert not host.bus.restored and host.bus.qsize() == 1
        assert deadline == [10.5, None, None] and stamps == [1000.0, 1000.0, None]
        assert sum(cut is None for cut in host.bus.cuts) == 1


def test_intake_error_restores_the_suffix_and_keeps_first_unpublished_step(foreground, monkeypatch):
    host = foreground
    _senders(host, monkeypatch)
    for evt in (_step("P1"), _final(), {"type": "task_done", "task_id": "root"}):
        host.bus.put(evt)

    wait_inbox_or = host.bridge.wait_inbox_or

    def wait(ready):
        assert not ready()
        for key in ("first", "tail"):
            host.bridge.enqueue_local_message(key, client_message_id=key)

    def route(_bridge, _ctx, incoming):
        assert host.slot.pending and host.bus.cuts == [None]
        assert store_bindings._ONE_READ.get() is None
        host.trace.append(incoming["text"])
        if incoming["text"] == "first":
            raise RuntimeError("intake failed")
        assert host.offset == [2]  # the original bridge handed back only id 2
        host.slot.ready = True

    monkeypatch.setattr(host.bridge, "wait_inbox_or", wait)
    monkeypatch.setattr(host.server, "_route_owner_message", route)
    with pytest.raises(RuntimeError, match="intake failed"):
        host.drain()
    assert host.bus.restored == [(2, False)] and host.bus.qsize() == 2
    assert host.offset == [2] and host.slot.pending and host.bus.delivery_outstanding(_final()["delivery_id"])
    # The next turn must use the actual bridge's retained input rather than enqueue a replacement.
    monkeypatch.setattr(host.bridge, "wait_inbox_or", wait_inbox_or)
    assert host.drain() is True and host.offset == [3]
    assert host.trace == ["P1", "first", "tail", "published", "F", "wake replay", "Done"]
    assert host.bus.qsize() == 0 and not host.slot.pending


def test_plain_queue_keeps_proven_room_refusal_and_bridge_retry_wait(foreground, monkeypatch):
    host, bus, retries, waits = foreground, Queue(), [], []
    host.ctx.progress_writer = None
    bus.put(_step("plain"))

    def send(evt, _ctx):
        tries = evt.get("_room_retries", 0)
        retries.append(tries)
        if not tries:
            return events.RETRY_PROGRESS

    intake = host.bridge.get_updates
    monkeypatch.setitem(events.EVENT_HANDLERS, "send_message", send)
    monkeypatch.setattr(host.bridge, "get_updates", lambda offset, timeout: waits.append(timeout) or intake(offset, 0))
    assert host.drain(event_bus=bus, split_telemetry=False) is True
    assert retries == [0] and waits == [ACQUISITION_SLICE_SEC] and bus.qsize() == 1
    assert host.drain(event_bus=bus, split_telemetry=False) is False
    assert retries == [0, 1] and bus.empty()


def test_progress_and_named_barrier_share_producer_lineage_without_sibling_dependence():
    leaf = {**_step("leaf"), "parent_task_id": "parent", "_progress_ancestors": ["parent", "middle", "root"]}
    sibling = {**leaf, "text": "sibling", "task_id": "other"}
    final = {**_final(), "task_id": "leaf", "root_task_id": "root"}
    assert progress_lineage(leaf) == ("leaf", "parent", "root", "middle")
    assert progress_lineage(final, barrier=True) == ("leaf",)
    assert progress_lineage({"type": "send_message"}, barrier=True) == ()
    assert progress_lineage({"type": "send_message", "delivery_id": "final:leaf:ref"}, barrier=True) is None
    bus = ObservedEventQueue()
    for event in (sibling, {"type": "send_message", "is_progress": True, "text": "unknown"}, leaf, final):
        bus.put(event)
    assert [evt[0]["text"] for evt in bus.drain(4)] == ["unknown", "leaf", "F", "sibling"]
    del final["task_id"]
    del final["root_task_id"]
    for event in (sibling, leaf, final):
        bus.put(event)
    assert [evt[0]["text"] for evt in bus.drain(3)] == ["sibling", "leaf", "F"]


@pytest.mark.parametrize("mode", ["committed", "deferred", "required", "authored"])
def test_progress_notice_stays_english_in_storage_and_projects_once_live(tmp_path, monkeypatch, mode):
    from collections import OrderedDict
    from threading import Event

    from ouroboros import dialogue_retry, dialogue_store, host_notice, i18n_memory, utils
    from ouroboros.chat_references import projection_fields
    from supervisor.progress_writer import ProgressWriter

    bridge, delivered, entries, misses = message_bus.LocalChatBridge(), [], {}, []
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda topic, frame: delivered.append((topic, frame)))
    bridge._broadcast_fn = lambda frame: delivered.append((frame["type"], frame))
    monkeypatch.setattr(utils, "_log_sink", bridge.push_log)
    monkeypatch.setattr(i18n_memory, "current_language", lambda: "ru")
    monkeypatch.setattr(i18n_memory, "cached_memory", lambda _root, _tag: {"entries": entries})

    def record_missing(root, lang, items, *, once, host_template):
        misses.append((root, lang, once, host_template, [item["key"] for item in items]))
        return {"accepted": 0, "dropped": 1}  # no generator runs; a duplicate offer would still be observable

    monkeypatch.setattr(i18n_memory, "record_missing", record_missing)
    template = "Subagent completed ({role})."
    text, fields = host_notice.phrase("subagent_finished", template, details="task child", role="Analyst")
    canonical = fields["notice"]
    incoming = {"notice": {**canonical, "line": "A stale reader's line", "phrase": "old", "step_text": "old"}}
    if mode == "deferred":
        for name, value in {"_rows": OrderedDict(), "_bytes": 0, "_requested": Event(), "_wake": None,
                            "_counts": dict.fromkeys(dialogue_retry._counts, 0), "_in_flight": None,
                            "_eviction_burst": False, "_retry_after": 0.0}.items():
            monkeypatch.setattr(dialogue_retry, name, value)
        incoming.update(row_address="unconfirmed", stored_history_id="progress:999")

    def refuse_before_write(*_args, **_kwargs):
        raise OSError("temporary storage failure before the write")

    dialogue_store.ensure(tmp_path)
    queued = mode in {"committed", "deferred"}
    writer = ProgressWriter(tmp_path, signal=bridge.inbox_signal, stopping=lambda: False)

    def send():
        message_bus.send_with_budget(6, text, is_progress=True, role="" if mode == "authored" else "system",
                                     system_type="subagent_terminal_notice", progress_meta=incoming,
                                     require_write=mode == "required",
                                     offer_progress=writer.offer if mode != "authored" else None)

    try:
        if mode == "required":
            with monkeypatch.context() as refused:
                refused.setattr(dialogue_store, "append", refuse_before_write)
                with pytest.raises(OSError, match="before the write"):
                    send()
            assert not writer.pending and not delivered and not misses
        with monkeypatch.context() as attempt:
            if mode == "deferred":
                attempt.setattr(dialogue_store, "append_progress", refuse_before_write)
            send()
            assert writer.pending == queued
            if queued:
                with bridge.inbox_signal:
                    assert bridge.inbox_signal.wait_for(lambda: writer.ready, timeout=5)
                assert not delivered and not misses
                assert writer.publish_ready()
        assert [kind for kind, _ in delivered] == ["chat", message_bus.CHAT_OUTBOUND, "log"]
        chat, outgoing, log = [frame for _, frame in delivered]
        assert log["data"]["notice"] == canonical
        assert (chat["content"], outgoing["text"]) == (text, text)
        if mode == "authored":
            assert chat["role"] == "assistant" and "notice" not in chat and "notice" not in outgoing
            assert not misses
        else:
            assert chat["role"] == outgoing["role"] == "system"
            assert chat["notice"] == outgoing["notice"] == {**canonical, "line": text, "phrase": text}
            assert misses == [(tmp_path, "ru", True, True, [i18n_memory.key_text(template)])]
        if mode == "deferred":
            assert all(not ({"row_address", "stored_history_id"} & frame.keys())
                       for frame in (log["data"], chat, outgoing))
            assert log["data"]["pending_row"] == chat["pending_row"] == outgoing["pending_row"]
            [held] = dialogue_retry.held_rows(tmp_path, "progress")
            assert held["notice"] == canonical and not list(dialogue_store.iter_rows(tmp_path, "progress"))
            entries[i18n_memory.key_text(template)] = {"text": "Помощник завершил работу ({role})."}
            assert dialogue_retry.drain() == 1 and len(misses) == 1
            [(_, confirmation)] = delivered[3:]
            assert confirmation["type"] == "chat_row_saved" and confirmation["pending_row"] == chat["pending_row"]
            assert not ({"content", "text"} & confirmation.keys())
        [saved] = dialogue_store.iter_rows(tmp_path, "progress")
        assert saved.row["notice"] == canonical and saved.row["text"] == text
        if mode != "deferred":
            assert log["data"]["row_address"] == chat["row_address"] == outgoing["row_address"] == projection_fields(saved.row)["row_address"]
            assert log["data"]["stored_history_id"] == chat["stored_history_id"] == outgoing["stored_history_id"] == f"progress:{saved.seq}"
        if mode == "deferred":
            assert confirmation["row_address"] == projection_fields(saved.row)["row_address"]
            assert confirmation["stored_history_id"] == f"progress:{saved.seq}"
            history_view = host_notice.view(saved.row, drive_root=tmp_path)
            assert history_view["notice"]["line"] == "Помощник завершил работу (Analyst)."
    finally:
        writer.close()
