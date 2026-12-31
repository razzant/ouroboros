"""The four traps a lane carrier would fall into if a process predicate stood for a fact (A5), and the
wake's preparation as the carrier's first step (A6).

Transport: the spawner states the proxy policy to every child; all but one forked on macOS keep
the server's, and that one reads the environment alone. Presence post-task: the Host's waiting request is an admission fact on the task.
Detach: the verb's "already in background" is the carrier's lane, never the process; a detach
transfers its exact bound runs like any cold sleep. Wakes: the clock admits with the facts only its
process holds; the carrier observes, renders and binds, and the accepted boundary returns with the terminal.
"""

from types import SimpleNamespace

import pytest

from ouroboros import utils
from ouroboros.task_carrier import EXECUTOR_INLINE_DEGRADED, EXECUTOR_WORKER, LANE_CONVERSATION, LANE_PROJECT


def test_transport_policy_is_the_spawners_fact_not_the_process_predicate(monkeypatch):
    monkeypatch.delenv(utils.TRANSPORT_NO_PROXY_ENV, raising=False)
    monkeypatch.delenv(utils.WORKER_PROCESS_ENV, raising=False)
    assert utils.transport_no_proxy() is False
    monkeypatch.setenv(utils.WORKER_PROCESS_ENV, "1")
    assert utils.transport_no_proxy() is True  # a child that received no statement keeps the legacy worker default
    monkeypatch.setenv(utils.TRANSPORT_NO_PROXY_ENV, "0")
    assert utils.transport_no_proxy() is False  # a spawned carrier keeps the server's policy
    monkeypatch.setenv(utils.TRANSPORT_NO_PROXY_ENV, "1")
    assert utils.transport_no_proxy() is True  # a child forked on macOS avoids OS proxy lookup


class _FakeProcess:
    def __init__(self):
        self.pid, self.daemon = 1, True

    def start(self):
        pass


def test_every_child_is_told_the_spawners_transport_policy(monkeypatch):
    """Review M3: a child is TOLD the server's own policy (proxies honoured), never left to the unstated worker default
    (no proxy); one forked on macOS is told to avoid OS proxy lookup (fork safety). A child forked elsewhere keeps the
    proxy: there the lookup reads the environment alone."""
    from ouroboros import platform_layer
    from supervisor import worker_process

    captured = []

    class Ctx:
        def __init__(self, method):
            self.method = method

        def get_start_method(self):
            return self.method

        def Process(self, *, target, args, kwargs):
            captured.append(args)
            return _FakeProcess()

    monkeypatch.delenv(utils.TRANSPORT_NO_PROXY_ENV, raising=False)
    monkeypatch.delenv(utils.WORKER_PROCESS_ENV, raising=False)
    monkeypatch.setattr(platform_layer, "can_hold_children", lambda: True)  # else a host without descriptors spawns
    for macos, method in ((mac, name) for mac in (True, False) for name in ("spawn", "forkserver", "fork")):
        captured.clear()
        monkeypatch.setattr(platform_layer, "IS_MACOS", macos)
        worker_process.spawn_worker_process(Ctx(method), 0, None, None, "/repo", "/data")
        assert len(captured[0]) == 8 and captured[0][-1] is (macos and method == "fork"), (macos, method)
    monkeypatch.setenv(utils.TRANSPORT_NO_PROXY_ENV, "1")  # a server whose own policy avoids proxies
    captured.clear()
    worker_process.spawn_worker_process(Ctx("spawn"), 0, None, None, "/repo", "/data")
    assert captured[0][-1] is True


@pytest.mark.parametrize("linux, holds, method, taken", [
    (True, True, "forkserver", "forkserver"), (True, False, "forkserver", "spawn"), (True, False, "spawn", "spawn"),
    (True, False, "fork", "fork"), (False, False, "forkserver", "forkserver")])
def test_a_linux_without_process_descriptors_starts_a_worker_that_can_still_be_forced_to_end(
        monkeypatch, linux, holds, method, taken):
    """Only its descriptor names a forkserver's child for a signal. Where the system gives none, the choice falls before
    the launch: a child of this very process keeps its number until its exit is read here. Every other start stays."""
    import multiprocessing

    from ouroboros import platform_layer
    from supervisor import worker_process

    started, told = [], []

    class Ctx:
        def __init__(self, name):
            self.name = name

        def get_start_method(self):
            return self.name

        def Process(self, **_how):
            started.append(self.name)
            return _FakeProcess()

    monkeypatch.setattr(platform_layer, "IS_LINUX", linux)
    monkeypatch.setattr(platform_layer, "can_hold_children", lambda: holds)
    monkeypatch.setattr(multiprocessing, "get_context", Ctx)
    monkeypatch.setattr(worker_process, "log", SimpleNamespace(warning=lambda text, *how: told.append(text % how)))
    worker_process.spawn_worker_process(Ctx(method), 7, None, None, "/repo", "/data")
    assert started == [taken]
    assert len(told) == int(taken != method)


def test_only_a_preparatory_start_tells_its_child_to_warm_its_code(monkeypatch):
    """#2988: a child of the start an assisted update owns is told the clean base it expects, to check before it
    imports its own code ahead of its ``worker_ready``. Both kinds take the spawner's ordinary launch inputs."""
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV
    from supervisor import worker_process

    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv("MINIMAX_REGION", "CN_ZH")
    monkeypatch.setenv("MINIMAX_API_KEY", "fake-key-must-not-ride-bootstrap")
    started = []

    class Ctx:
        def get_start_method(self):
            return "spawn"

        def Process(self, **kwargs):
            started.append(kwargs)
            return _FakeProcess()

    worker_process.spawn_worker_process(Ctx(), 0, None, None, "/repo", "/data")
    worker_process.spawn_worker_process(Ctx(), 1, None, None, "/repo", "/data", preload_base="b" * 40)
    assert started[0]["target"] is started[1]["target"] is worker_process.worker_main
    assert [len(item["args"]) for item in started] == [8, 8]
    inputs = started[0]["kwargs"]["launch_inputs"]
    assert inputs["MINIMAX_REGION"] == "CN_ZH" and "MINIMAX_API_KEY" not in inputs
    assert started[0]["kwargs"] == {"launch_inputs": inputs}
    assert started[1]["kwargs"] == {"launch_inputs": inputs, "preload_base": "b" * 40}


def _policy_entry(*args, **kwargs):
    """The real worker entry and settings reload, without an agent or provider send."""
    import os
    from pathlib import Path

    from ouroboros import agent, config, extension_loader, subagent_runtime
    from supervisor.worker_process import worker_main

    # A previously started forkserver need not see the test parent's current environment.
    config.SETTINGS_PATH = Path(args[4]) / "settings.json"

    class PolicyAgent:
        def handle_task(self, task):
            from urllib.request import getproxies_environment

            args[2].put(("transport_policy", utils.transport_no_proxy(), utils.in_worker_process(),
                         sorted(getproxies_environment()), os.environ.get("NO_PROXY")))
            errors = []
            snapshot = subagent_runtime.apply_task_start_settings_or_disclose(
                task["id"], lambda kind, **_facts: errors.append(kind))
            args[2].put(("task_region", task["id"], snapshot.settings["MINIMAX_REGION"], errors))
            return []

    agent.make_agent = lambda **_: PolicyAgent()
    extension_loader.reload_all = lambda *_a, **_k: None
    worker_main(*args, **kwargs)


@pytest.mark.parametrize("method, forbidden, exceptions", [
    ("spawn", False, ""), ("forkserver", False, ""), ("spawn", True, ""), ("spawn", True, "runner.lan")])
def test_a_spawned_or_forkserver_carrier_keeps_the_servers_proxy_policy(
        tmp_path, monkeypatch, method, forbidden, exceptions):
    """Trap 1 in the child itself: a carrier started by the default start methods (spawn on macOS/Windows,
    forkserver on Linux) keeps the server's proxy policy. Python asks the system for proxies only where the environment
    names nothing (``urllib.request.getproxies``): the word that keeps the policy must not count there, and a child
    told not to ask must find something named, whichever library looks: the person's own exceptions in both spellings
    (some programs read the capital one first), else this computer. #5229: the same child also recovers a shadowed
    launch setting on its next task after Undo. By its first task it has written its own row in the process ledger."""
    import json
    import multiprocessing
    import os
    import queue as stdqueue
    import time

    from ouroboros import config, process_custody
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV
    from supervisor import worker_process
    from tests._shared import stop_socket_sharer

    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{method} is not available on this platform")
    for name in (utils.TRANSPORT_NO_PROXY_ENV, utils.WORKER_PROCESS_ENV, "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    if forbidden:
        monkeypatch.setenv(utils.TRANSPORT_NO_PROXY_ENV, "1")
    if exceptions:
        monkeypatch.setenv("no_proxy", exceptions)
    assert utils.transport_no_proxy() is forbidden  # the server's own policy
    document = tmp_path / "settings.json"
    document.write_text('{"MINIMAX_REGION": "global_en"}', encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", document)
    monkeypatch.setenv(PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(PROJECTED_PROPOSALS_ENV, "{}")
    monkeypatch.setenv("MINIMAX_REGION", "CN_ZH")
    config.apply_settings_to_env(config.load_settings(strict=True))
    assert os.environ["MINIMAX_REGION"] == "global_en"
    assert "cn_zh" not in os.environ[PROJECTED_SETTINGS_ENV].lower()
    monkeypatch.setattr(worker_process, "worker_main", _policy_entry)
    ctx = multiprocessing.get_context(method)
    incoming, outgoing = ctx.Queue(), ctx.Queue()
    proc = worker_process.spawn_worker_process(ctx, 0, incoming, outgoing, tmp_path, tmp_path)

    def read_report(tag, deadline):
        while time.monotonic() < deadline:
            try:
                event = outgoing.get(timeout=1)
            except stdqueue.Empty:
                assert proc.is_alive(), ("the child ended before its report", proc.exitcode)
                continue
            if isinstance(event, tuple) and event[:1] == (tag,):
                return event
        pytest.fail(f"No {tag} report from the worker")

    try:
        incoming.put({"id": "policy-probe", "type": "task"})
        deadline = time.monotonic() + 180  # a cold child imports the worker stack on a loaded machine
        _tag, told, in_worker, named, no_proxy = read_report("transport_policy", deadline)
        assert (told, in_worker) == (forbidden, True)
        if forbidden:
            assert "no" in named and no_proxy == (exceptions or "localhost")
        else:
            assert not any(name.startswith("ouroboros") for name in named)
        ledger = process_custody.ledger_path(tmp_path).read_text(encoding="utf-8").splitlines()
        row, = [row for row in map(json.loads, ledger) if row["purpose"] == "worker:0"]
        assert (row["pid"], row["pgid"], row["session_id"]) == (proc.pid, 0, process_custody.current_custody_session_id())
        assert process_custody.process_fingerprint_matches(row, require_measured=True), "it describes the child itself"
        assert read_report("task_region", deadline) == ("task_region", "policy-probe", "global_en", [])
        document.write_text("{}", encoding="utf-8")  # the document after Undo removed the saved choice
        incoming.put({"id": "after-undo", "type": "task"})
        assert read_report("task_region", deadline) == ("task_region", "after-undo", "CN_ZH", [])
    finally:
        try:
            incoming.put(None)  # the worker loop's own end
            proc.join(timeout=15)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        finally:
            worker_process.close_worker_stop_channel(proc)
            for channel in (incoming, outgoing):
                channel.close()
                channel.cancel_join_thread()
            stop_socket_sharer()
    assert proc.exitcode == 0  # the ordinary queue shutdown was sufficient


def _warm_entry(*args, **kwargs):
    """The real ``worker_main`` in a real child (as ``_policy_entry``), its agent, extension reload, base check and
    first-party walk replaced: the walk answers, as what it could not import, the steps this child took before it."""
    from ouroboros import agent, extension_loader
    from supervisor import worker_chat_lane, worker_process

    seen, authority = [], worker_process._prepare_worker_task_runtime
    agent.make_agent = lambda **_: SimpleNamespace()
    extension_loader.reload_all = lambda *_a, **_k: None
    worker_process._prepare_worker_task_runtime = lambda: seen.append("authority") or authority()
    worker_process._clean_base_refusal = lambda base: seen.append(f"check:{base}") or ""
    worker_chat_lane.preload_first_party_code = lambda: [*seen, "walk"]
    worker_process.worker_main(*args, **kwargs)


def test_a_told_child_checks_its_base_then_warms_before_its_worker_ready(tmp_path, monkeypatch):
    """#2988 in a real spawned child, never this process (its environment, buses and ``sys`` stay the test's): a
    child told its base loads the update authority, checks that base, walks its own code and only then writes its
    ``worker_ready``, which says it warmed and carries the check and the walk as the birth's sections."""
    import json
    import multiprocessing
    import queue as stdqueue
    import time

    from supervisor import worker_process
    from tests._shared import stop_socket_sharer

    monkeypatch.setattr(worker_process, "worker_main", _warm_entry)
    ctx = multiprocessing.get_context("spawn")
    incoming, outgoing = ctx.Queue(), ctx.Queue()
    proc = worker_process.spawn_worker_process(ctx, 1, incoming, outgoing, tmp_path, tmp_path, preload_base="b" * 40)
    events, row = tmp_path / "logs" / "events.jsonl", None
    try:
        deadline = time.monotonic() + 180  # a cold child imports the worker stack on a loaded machine
        while row is None and time.monotonic() < deadline:
            try:
                outgoing.get(timeout=1)  # its frames keep flowing while it boots
            except stdqueue.Empty:
                assert proc.is_alive(), ("the child ended before its worker_ready", proc.exitcode)
            lines = (events.read_text(encoding="utf-8") if events.exists() else "").split("\n")[:-1]
            row = next((r for r in map(json.loads, filter(None, lines)) if r.get("type") == "worker_ready"), None)
    finally:
        try:
            incoming.put(None)  # the worker loop's own end
            proc.join(timeout=15)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        finally:
            worker_process.close_worker_stop_channel(proc)
            for channel in (incoming, outgoing):
                channel.close()
                channel.cancel_join_thread()
            stop_socket_sharer()
    assert row is not None, "no worker_ready within the deadline"
    assert row["preload"] is True and row["preload_failed"] == ["authority", "check:" + "b" * 40, "walk"]
    assert {"preload_check", "preload"} <= set(row["sections_ms"])


def test_presence_post_task_reads_the_admission_fact_not_the_process():
    from ouroboros.agent_task_pipeline import presence_request_waits

    waiting = {"_is_direct_chat": True, "metadata": {"source": "presence", "presence": {"binding_id": "b"},
                                                     "presence_request_waits": True}}
    assert presence_request_waits(waiting) is True
    not_waiting = {**waiting, "metadata": {**waiting["metadata"], "presence_request_waits": False}}
    assert presence_request_waits(not_waiting) is False
    assert presence_request_waits({"_is_direct_chat": True, "metadata": {}}) is False


def test_detach_is_already_background_only_on_the_project_lane():
    from ouroboros.model_detach import arm_detach

    def ctx(owner):
        return SimpleNamespace(task_metadata={"_execution_owner": owner}, task_id="t", _model_sleep=None,
                               _owner_wait_requested="", owner_wait_callback=None)

    pooled = arm_detach(ctx({"kind": "pooled", "lane": LANE_PROJECT, "executor": EXECUTOR_WORKER}), "r")
    assert pooled["status"] == "already_in_background"
    lane = arm_detach(ctx({"kind": "direct", "lane": LANE_CONVERSATION, "executor": EXECUTOR_WORKER}), "r")
    assert lane.get("status") != "already_in_background"  # a carried owner turn still holds the foreground
    inline = arm_detach(ctx({"kind": "direct", "lane": LANE_CONVERSATION, "executor": EXECUTOR_INLINE_DEGRADED}), "r")
    assert inline.get("status") != "already_in_background"


def test_a_detach_transfers_its_bound_run_like_any_cold_sleep(monkeypatch, tmp_path):
    """The one delegated run the body can take is no blocker for a detach, exactly as for an await."""
    import threading

    from ouroboros import model_sleep

    run = {"run_id": "run-1", "invocation_id": "inv-1"}
    monkeypatch.setattr("ouroboros.budget_pause.observe_task_runs",
                        lambda root, task_id, **k: {"custody_read": "ok", "runs": [run] if task_id == "t" else []})
    monkeypatch.setattr("ouroboros.delegate_custody.custody_root", lambda ctx: tmp_path)
    monkeypatch.setattr("ouroboros.sleep_custody.transferable_pairs", lambda root, tid: [("run-1", "inv-1")])
    monkeypatch.setattr("ouroboros.tools.services._SERVICES", {})
    monkeypatch.setattr("ouroboros.tools.services._LOCK", threading.Lock())
    monkeypatch.setattr("ouroboros.owner_pause._member_coordinates", lambda ctx: (tmp_path, "t", "t"))
    monkeypatch.setattr("ouroboros.owner_pause.tree_model_custody", lambda *_a, **_k: (set(), []))
    monkeypatch.setattr("ouroboros.owner_pause.tree_member_results",
                        lambda root, tree, linked=(): SimpleNamespace(unresolved={}, members={}))
    monkeypatch.setattr("ouroboros.delegate_custody_current.tree_task_ids", lambda root, tree: set())
    monkeypatch.setattr("ouroboros.tool_custody.task_process_blockers", lambda root, members: [])
    monkeypatch.setattr("ouroboros.process_custody._read_ledger_strict", lambda root: (True, []))
    monkeypatch.setattr(model_sleep, "_canonical_root", lambda ctx: tmp_path)
    ctx = SimpleNamespace(task_id="t", _model_sleep={"intent": "continue_in_background"}, drive_root=str(tmp_path),
                          budget_drive_root=str(tmp_path))
    detach = {"intent": "continue_in_background", "tasks": [], "senders": []}
    assert model_sleep.cold_blockers(ctx, chosen=detach, allow_transfer=True) == []
    assert [b["kind"] for b in model_sleep.cold_blockers(ctx, chosen=detach, allow_transfer=False)] == ["delegated_run"]


def test_the_clock_admits_with_its_facts_and_the_carrier_prepares_the_wake(monkeypatch, tmp_path):
    from ouroboros import consciousness as clock_module, consciousness_wake

    assert not hasattr(clock_module, "observe_wake") and not hasattr(clock_module, "render_wake_message")
    task = {"id": "w1", "chat_id": 1, "text": "[Wake-up · heartbeat]", "metadata": {"wake_cause": "own_clock"},
            "_wake_prepare": {"boundary": {"seq": 3}, "since": 10.0, "now": 20.0, "reason": "heartbeat", "level": "act",
                              "repo_dir": str(tmp_path), "last_wake_at": 5.0, "last_wake_task_id": "w0",
                              "disabled_tools": [], "window": {"settled_usd": 1.0, "unknown_unmetered": 0,
                                                               "limit_usd": 5.0, "spend_by_cause": None},
                              "counted_roots": [], "max_tasks": 2, "interval": 600, "appointment_at": 20.0,
                              "clock": {"consciousness_appointment_at": 20.0, "floor": 900, "ceiling": 14400}}}
    observed, rendered = [], []
    observation = SimpleNamespace(full_text=lambda: "EVENTS", overview_text=lambda s: "OVERVIEW",
                                  source_bytes=lambda: b"{}\n", captured_at="t", window={}, counts=lambda: {},
                                  gaps=[], boundary=None)
    monkeypatch.setattr(consciousness_wake, "observe_wake", lambda root, **kw: observed.append(kw) or observation)
    monkeypatch.setattr(consciousness_wake, "render_wake_message", lambda *a, **kw: rendered.append(kw) or f"RENDERED:{kw['events']}")
    monkeypatch.setattr(consciousness_wake, "previous_wake_text", lambda *a, **kw: "prev")

    def bind(root, task, obs, render, *, safety_mask, previous, place_views):
        assert obs is observation and task["text"] == "RENDERED:EVENTS" and previous == "prev"
        assert safety_mask is observed[0]["safety_mask"]
        return {"task_id": task["id"], "seq": 4}

    monkeypatch.setattr(consciousness_wake, "bind_wake_observation", bind)
    monkeypatch.setattr("ouroboros.consciousness_view.place_views", lambda root, window: None)
    consciousness_wake.prepare_wake(task, tmp_path)
    [observation_args] = observed
    assert callable(observation_args.pop("safety_mask"))
    assert callable(observation_args.pop("question_mask"))
    assert observation_args == {"boundary": {"seq": 3}, "since": 10.0, "now": 20.0, "reason": "heartbeat",
                                "clock": {"consciousness_appointment_at": 20.0, "floor": 900, "ceiling": 14400}}
    assert task["text"] == "RENDERED:EVENTS" and "_wake_prepare" not in task
    assert task["metadata"]["wake_observation"]["accepted_boundary"] == {"task_id": "w1", "seq": 4}
    assert rendered[0]["previous_wake"] == "prev" and rendered[0]["running"] == 0


def test_a_carried_turn_detaches_against_the_servers_published_pool(tmp_path, monkeypatch):
    """Astra C1: a conversation carrier owns no pool table (its own ``supervisor.workers`` is empty). The verb
    reads the server's published pool facts, so a started healthy pool (at idle only the lane's spare) admits
    the handoff, and a disabled one keeps the dialogue in its process with the server's reason."""
    import json

    from ouroboros import model_detach, model_sleep
    from supervisor import workers

    monkeypatch.setenv(utils.WORKER_PROCESS_ENV, "1")  # a carrier process ...
    monkeypatch.setattr(workers, "WORKERS", {})  # ... whose own pool table is empty
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.setattr("supervisor.update_merge.active_update_tx", lambda: None)
    monkeypatch.setattr("ouroboros.native_task_wait.armed_conflict", lambda ctx: "")
    armed = []
    monkeypatch.setattr(model_sleep, "request_sleep",
                        lambda ctx, chosen, mode: armed.append(chosen) or {"reason": "sleep_armed"})

    def publish(**pool):
        (tmp_path / "state").mkdir(exist_ok=True)
        (tmp_path / "state" / "queue_snapshot.json").write_text(json.dumps({"pending": [], "running": [], **pool}))

    ctx = SimpleNamespace(task_metadata={"_execution_owner": {"kind": "direct", "lane": LANE_CONVERSATION,
                                                              "executor": EXECUTOR_WORKER}},
                          task_id="t", _model_sleep=None, _owner_wait_requested="", owner_wait_callback=lambda *a: None)
    publish(worker_total=0, lane_carrier_total=1, worker_pool_disabled_reason="")
    accepted = model_detach.arm_detach(ctx, "long work")
    assert accepted.get("ok") is True and accepted.get("status") == "detach_armed" and len(armed) == 1
    publish(worker_total=2, lane_carrier_total=1, worker_pool_disabled_reason="worker_readiness_exhausted")
    refused = model_detach.arm_detach(ctx, "long work")
    assert refused["error"] == "worker_pool_unavailable" and refused["pool"]["disabled_reason"] == "worker_readiness_exhausted"
    assert len(armed) == 1
