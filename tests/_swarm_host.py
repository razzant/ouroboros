"""One supervisor with its real queue, pool, reservation and admission over an isolated root; no model turn can start."""
import asyncio
import copy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import config
from ouroboros.llm import LLMClient
from ouroboros.utils import append_jsonl
from supervisor import git_ops, queue, state, worker_chat_lane as lane, workers
from tests._socket_seal import block_network_except_socketpair


class ForbiddenModelEntry(AssertionError):
    pass


class ImmediateThread:
    def __init__(self, target, args=(), kwargs=None, **_options):
        self.target, self.args, self.kwargs = target, args, kwargs or {}

    def start(self):
        self.target(*self.args, **self.kwargs)


class Bridge:
    def __init__(self):
        self.acks, self.frames = [], []

    def send_routing_ack(self, chat_id, **payload):
        self.acks.append({"chat_id": chat_id, **copy.deepcopy(payload)})

    def broadcast(self, payload):
        self.frames.append(copy.deepcopy(payload))

    def chat_transport(self, _chat_id):
        return {}


@pytest.fixture
def host(tmp_path, monkeypatch, request):
    root = tmp_path / "data"
    root.mkdir()
    repo_root = tmp_path / "isolated-repo"
    repo_root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("OUROBOROS_REPO_DIR", str(repo_root))
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    state.init(root)
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    queue.init(root)
    pending, running, sequence = [], {}, {"value": 0}
    pool = {0: SimpleNamespace(active_capacity=True, readiness_exhausted=False, reaping=False, busy_task_id=None)}
    for module in (workers, queue):
        monkeypatch.setattr(module, "DRIVE_ROOT", root)
        monkeypatch.setattr(module, "PENDING", pending)
        monkeypatch.setattr(module, "RUNNING", running)
        monkeypatch.setattr(module, "QUEUE_SEQ_COUNTER_REF", sequence)
    monkeypatch.setattr(queue, "ADMISSION_RESERVATIONS", {})
    monkeypatch.setattr(queue, "ACCEPTANCE_FENCES", {})
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo_root)
    monkeypatch.setattr(workers, "REPO_DIR", repo_root)
    monkeypatch.setattr(workers, "WORKERS", pool)
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    notices, model_attempts = [], []
    bridge = Bridge()
    send = lambda chat_id, text, **metadata: notices.append({"chat_id": chat_id, "text": text, **metadata})
    monkeypatch.setattr(workers, "send_with_budget", send)
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: bridge)
    monkeypatch.setattr("ouroboros.server_owner_routing.threading", SimpleNamespace(Thread=ImmediateThread))

    def forbidden_model(*args, **kwargs):
        model_attempts.append({"entry": "LLMClient", "kwargs_keys": sorted(kwargs)})
        raise ForbiddenModelEntry("No model call is permitted in the admission probe")

    async def forbidden_model_async(*args, **kwargs):
        return forbidden_model(*args, **kwargs)

    def forbidden_lane(*args, **kwargs):
        # The owner conversation's admission to the lane (its RUNNING row) is the model-owning turn's door.
        model_attempts.append({"entry": "admit_owner_turn", "text": args[1] if len(args) > 1 else None,
                               "task_metadata": copy.deepcopy(kwargs.get("task_metadata"))})
        raise ForbiddenModelEntry("Swarm entered the owner conversation lane before managed admission")

    def forbidden_actor():
        model_attempts.append({"entry": "_get_chat_agent"})
        raise ForbiddenModelEntry("Swarm constructed the model-owning actor before managed admission")

    # Windows creates its asyncio socketpair through connect. Prepare the loop
    # before sealing sockets; API calls still run with every network/model guard.
    event_loop = asyncio.new_event_loop()
    def close_loop():
        try:
            event_loop.run_until_complete(event_loop.shutdown_asyncgens())
            event_loop.run_until_complete(event_loop.shutdown_default_executor())
        finally:
            event_loop.close()
    request.addfinalizer(close_loop)

    monkeypatch.setattr(LLMClient, "chat", forbidden_model)
    monkeypatch.setattr(LLMClient, "chat_async", forbidden_model_async)
    monkeypatch.setattr(lane, "admit_owner_turn", forbidden_lane)
    monkeypatch.setattr(workers, "_get_chat_agent", forbidden_actor)
    monkeypatch.setattr("ouroboros.server_owner_routing._decision_turn_metadata",
                        lambda _ctx, _chat, _id, meta, _roots=None, **_kw: meta)
    # Later asyncio/TestClient loops also need their Windows self-pipe, not provider access.
    block_network_except_socketpair(monkeypatch, forbidden_model)
    ctx = SimpleNamespace(
        DRIVE_ROOT=root, PENDING=pending, RUNNING=running, WORKERS=pool, bridge=bridge,
        enqueue_task=queue.enqueue_task, persist_queue_snapshot=queue.persist_queue_snapshot,
        load_state=lambda: {"owner_id": 1, "owner_chat_id": 1}, append_jsonl=append_jsonl,
        consciousness=SimpleNamespace(inject_observation=lambda *_: None, pause=lambda: None, resume=lambda: None),
        handle_chat_direct=lane.handle_chat_direct,
        send_with_budget=send, get_chat_agent=lambda: SimpleNamespace(_busy=False),
    )
    for actual in (state.DRIVE_ROOT, queue.DRIVE_ROOT, git_ops.DRIVE_ROOT, workers.DRIVE_ROOT):
        assert Path(actual).resolve() == root.resolve()
    assert state.STATE_PATH == root / "state/state.json"
    assert queue.QUEUE_SNAPSHOT_PATH == root / "state/queue_snapshot.json"
    assert config.SETTINGS_PATH == root / "settings.json"
    assert not config.SETTINGS_PATH.exists()
    assert os.environ.get("OUROBOROS_ALLOW_LIVE_DATA_TESTS") != "1"
    assert os.environ.get("OUROBOROS_ALLOW_LIVE_REPO_TESTS") != "1"
    return SimpleNamespace(root=root, ctx=ctx, bridge=bridge, pending=pending, running=running,
                           notices=notices, attempts=model_attempts, monkeypatch=monkeypatch,
                           run_async=event_loop.run_until_complete)
