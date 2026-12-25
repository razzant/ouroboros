"""The real Main header and System row for the direct-turn publication barrier (#3879)."""
import json
import os

import pytest

from tests._shared import producer_evidence_dir
from tests._work_projection_shared import state_fields
from tests.test_conversation_lane_admission import lane as lane, pool as pool
from tests.test_subscription_setup_browser import PROFILE_FRAME, subscription_ui as subscription_ui

pytestmark = pytest.mark.ui_browser


def test_direct_admission_waits_for_the_queue_write(subscription_ui, lane, monkeypatch):
    from playwright.sync_api import expect

    from ouroboros import config
    from supervisor import active_activity, conversation_lane, inline_carrier, message_bus, queue, worker_chat_lane, workers

    ui, root = subscription_ui, lane.root
    page = ui["page"]
    # The reused lane fixture owns this fake Project turn; it is not part of this Main witness.
    workers.RUNNING.pop("owner")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    monkeypatch.setattr(active_activity, "_DIRECT_ACTIVITY_REGISTRY", active_activity.DirectActivityRegistry())
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    monkeypatch.setattr(queue, "QUEUE_PUBLICATION", None)
    monkeypatch.setattr(inline_carrier, "start_inline_turn", lambda *a, **kw: pytest.fail("no inline execution"))

    frames, sockets, evidence = [], [], {}
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "publish_event", lambda *a, **kw: None)
    monkeypatch.setattr(workers, "send_with_budget",
                        lambda *a, **kw: message_bus.send_with_budget(*a, **kw, local_only=True))

    blocked = True
    failures = []
    atomic_write = queue.atomic_write_text

    def write(path, content):
        assert path.parent == root / "state"
        if blocked and path == queue.QUEUE_SNAPSHOT_PATH:
            failures.append(path)
            return False
        return atomic_write(path, content)

    def dispatch():
        with workers._queue_lock:
            return conversation_lane.dispatch_awaiting_turns()

    def snapshot():
        available = {"complete": True}
        fields = state_fields(root, {}, availability=available)
        assert available["complete"]
        return {"supervisor_ready": True, "projects": [], "active_chat_activities_complete": True, **fields}

    # Screenshots and facts land in one published producer destination: bare pytest falls
    # back into the same scratch folder, while the safe runner's evidence root carries
    # them past the released scratch (tests/_shared.py::producer_evidence_dir; the
    # paging browser's destination pattern).
    out = producer_evidence_dir(root / "screenshots", "direct-admission-ui",
                                env="DIRECT_ADMISSION_UI_EVIDENCE_DIR")

    def capture(name, rendered):
        evidence[name] = {"shown": rendered.inner_text(), "state": snapshot()}
        page.screenshot(path=str(out / f"{name}.png"), animations="disabled")

    monkeypatch.setattr(queue, "atomic_write_text", write)
    meta = worker_chat_lane.handle_chat_direct(1, "Check the trail map.", task_metadata={"client_message_id": "cm-3879"})
    task_id = meta["task"]["id"]
    assert failures and conversation_lane.publish_awaiting_rows() is False and dispatch() == 0
    assert lane.spare.in_q.empty() and meta["worker_id"] is None

    page.route("**/*", lambda r: r.fallback() if r.request.url.startswith(ui["url"] + "/") else r.abort())
    page.route(ui["url"] + "/api/state", lambda r: r.fulfill(json=snapshot()))
    page.route_web_socket("**/ws", lambda s: (sockets.append(s), s.send(PROFILE_FRAME)))
    page.goto(ui["url"] + "/")
    badge = page.locator("#chat-status")
    expect(badge).to_have_text("Preparing", timeout=10000)
    [row] = snapshot()["active_chat_activities"]
    assert (row["activity_id"], row["client_message_id"], row["phase"], row["carrier"]) == (
        task_id, "cm-3879", "preparing", "awaiting")
    capture("01-preparing", badge)

    blocked = False
    assert conversation_lane.publish_awaiting_rows() is True
    durable = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert [row["id"] for row in durable["running"]] == [task_id]
    assert dispatch() == 1
    packet = lane.spare.in_q.get_nowait()
    assert (packet["id"], packet["_conversation_prepare"]["client_message_id"]) == (task_id, "cm-3879")
    assert dispatch() == 0 and lane.spare.in_q.empty()
    [row] = snapshot()["active_chat_activities"]
    assert (row["activity_id"], row["phase"], row["carrier"]) == (task_id, "working", "worker")
    expect(badge).to_have_text("Working", timeout=10000)
    capture("02-handoff", badge)

    blocked = True
    conversation_lane.arm(None)  # No lane can retry this distinctly addressed first intake.
    start = len(frames)
    assert worker_chat_lane.handle_chat_direct(1, "Read the western marker.",
        task_metadata={"client_message_id": "cm-refused-3879"}) is None
    [refused] = [frame for frame in frames[start:] if frame.get("system_type") == "task_not_started"]
    refused_id = refused["task_id"]
    assert refused["role"] == "system" and refused_id != task_id and refused_id not in workers.RUNNING
    assert lane.spare.in_q.empty()
    sockets[-1].send(json.dumps(refused))
    notice = page.locator(f'#chat-messages [data-system-type="task_not_started"][data-task-id="{refused_id}"]')
    expect(notice).to_be_visible(timeout=10000)
    expect(notice).to_contain_text("The queue write could not be confirmed; the turn did not start.")
    expect(badge).to_have_text("Working")  # The distinct refusal does not conclude the first turn.
    capture("03-refused", notice)
    evidence["handoff"] = {"task_id": packet["id"], "queue_before_dispatch": durable}
    evidence["refusal"] = refused
    (out / "admission.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
