"""Task-session MCP over a real stdio server process: one initialized session per live task loop.

Every call goes through the real ToolRegistry, the loop's tool executor (thread hop,
custody rows) and the real MCP SDK client against a small SDK server process that
logs its own starts, calls and answered pings. Default servers and discovery keep
their per-call processes; a task session keeps state, closes on both loop-cleanup
paths, on a settings change and after an unanswered call, and never resends.
"""
from __future__ import annotations

import copy
import time

import pytest

from ouroboros import mcp_catalog, mcp_client, mcp_task_session, owner_pause
from tests._invocation_harness import _registry, claims, owner
from tests._mcp_task_harness import (  # noqa: F401  (autouse fixture)
    _private_mcp, alive, body, call, eventually, fixture_server, restarted, rows, session_of, wire,
)


def test_one_session_per_task_loop_while_default_calls_and_listing_stay_per_call(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    session_raw, session_log = fixture_server(tmp_path, "fx", task_session=True)
    plain_raw, plain_log = fixture_server(tmp_path, "plain")
    wire(monkeypatch, registry, session_raw, plain_raw)
    discovery = rows(session_log, "start")
    assert len(discovery) == 1 and discovery[0]["guard"] == "" and discovery[0]["task_scope"] is False
    with owner(registry):
        answered = [call(registry, "bump") for _ in range(3)]
        plain = [body(call(registry, "bump", server_id="plain")) for _ in range(2)]
    counted = [body(result) for result in answered]
    assert not any(result.host_annotations for result in answered)  # a loop's first session replaced nothing
    assert [row["count"] for row in counted] == [1, 2, 3] and len({row["pid"] for row in counted}) == 1
    assert [row["count"] for row in plain] == [1, 1] and len({row["pid"] for row in plain}) == 2
    starts = rows(session_log, "start")
    assert len(starts) == 2 and starts[1]["pid"] == counted[0]["pid"]
    assert starts[1]["task_scope"] is True and starts[1]["guard"] == "" and starts[1]["token"] is False
    assert alive(counted[0]["pid"])
    assert not claims(tmp_path)  # every answered call discharged its MCP duty
    mcp_task_session.close_context_sessions(registry._ctx)
    assert session_of(registry).closure == "closed" and not alive(counted[0]["pid"])


def test_server_error_result_keeps_the_session(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    raw, log = fixture_server(tmp_path, task_session=True)
    wire(monkeypatch, registry, raw)
    with owner(registry):
        first = body(call(registry, "bump"))
        failed = call(registry, "fail")
        after = body(call(registry, "bump"))
    assert failed.status == "error" and failed.meta["mcp_is_error"] is True and "fixture says no" in failed.text
    assert after == {"pid": first["pid"], "count": 2}
    mcp_task_session.close_context_sessions(registry._ctx)


def test_timeout_after_send_closes_the_session_and_never_resends(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    raw, log = fixture_server(tmp_path, task_session=True)
    manager, settings = wire(monkeypatch, registry, raw)
    with owner(registry):
        first = body(call(registry, "bump", timeout=15))  # a server's start is not the budget under test
        manager.reconfigure({**settings, "MCP_TOOL_TIMEOUT_SEC": 2})  # only the hang call's budget; same identity
        started = time.monotonic()
        hung = call(registry, "hang", timeout=15)
        waited = time.monotonic() - started
        assert hung.status == "timeout" and hung.meta["mcp_call_not_sent"] is False, hung
        assert "remote outcome is unknown" in hung.text and waited < 2 + 3  # inside the loop's outer margin
        assert eventually(lambda: not alive(first["pid"]))
        remaining = claims(tmp_path)
        assert len(remaining) == 1 and next(iter(remaining.values()))["external_pending"]  # effect unknown
        manager.reconfigure(settings)  # the replacement server's start gets the ordinary budget again
        replaced = call(registry, "bump", timeout=15)
        again = call(registry, "bump", timeout=15)
    second = body(replaced)
    assert second["pid"] != first["pid"] and second["count"] == 1
    assert restarted(replaced) == "a call did not finish in time"  # the mind learns the state did not carry over
    assert body(again) == {"pid": second["pid"], "count": 2} and restarted(again) is None  # said once
    assert [row["tool"] for row in rows(log, "call")].count("hang") == 1  # never resent
    mcp_task_session.close_context_sessions(registry._ctx)


def test_idle_session_answers_the_servers_pings(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    raw, log = fixture_server(tmp_path, task_session=True)
    wire(monkeypatch, registry, raw)
    with owner(registry):
        first = body(call(registry, "bump"))
        idle_from = time.time()
        time.sleep(1.5)  # no call: only the session's own reader can answer
        pongs = [row for row in rows(log, "pong") if row["at"] > idle_from]
        second = body(call(registry, "bump"))
    assert len(pongs) >= 4, pongs
    assert second == {"pid": first["pid"], "count": 2}
    mcp_task_session.close_context_sessions(registry._ctx)


@pytest.mark.parametrize("running", [False, True], ids=["before_start", "live_session"])
def test_pause_after_tool_admission_refuses_before_any_start_or_send(tmp_path, monkeypatch, running):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    raw, log = fixture_server(tmp_path, task_session=True)
    wire(monkeypatch, registry, raw)
    with owner(registry):
        first = body(call(registry, "bump")) if running else None
        bound = mcp_task_session._not_live_owner

        def pause_after_registry_admission(ctx):  # the owner's Pause lands inside this invocation
            owner_pause.install_fence(tmp_path, "root", request_id="task-session-pause")
            return bound(ctx)
        monkeypatch.setattr(mcp_task_session, "_not_live_owner", pause_after_registry_admission)
        refused = call(registry, "bump")
    assert refused.status == "blocked" and refused.meta["mcp_call_not_sent"] is True, refused
    assert len(rows(log, "call")) == (1 if running else 0)
    assert len(rows(log, "start")) == (2 if running else 1)  # discovery, plus the live session
    if running:
        assert alive(first["pid"])  # Pause fences new effects; it does not end the session
    assert not claims(tmp_path)
    mcp_task_session.close_context_sessions(registry._ctx)


def test_derived_context_cannot_start_or_use_a_session(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    raw, log = fixture_server(tmp_path, task_session=True)
    wire(monkeypatch, registry, raw)
    derived = copy.copy(registry)
    derived._ctx = copy.copy(registry._ctx)  # a review collector or voice view
    with owner(registry):
        refused = call(derived, "bump")
        owned = body(call(registry, "bump"))
        derived._ctx = copy.copy(registry._ctx)  # a copy made after the session exists
        refused_later = call(derived, "bump")
    for result in (refused, refused_later):
        assert result.status == "error" and result.meta["mcp_call_not_sent"] is True
        assert "MCP_TASK_SESSION_UNAVAILABLE" in result.text and "own live tool loop" in result.text
    assert owned["count"] == 1 and len(rows(log, "start")) == 2 and len(rows(log, "call")) == 1
    mcp_task_session.close_context_sessions(registry._ctx)


@pytest.mark.parametrize("cold_pause", [False, True], ids=["loop_exit", "cold_pause"])
def test_loop_cleanup_closes_on_both_paths_and_retires_the_context(tmp_path, monkeypatch, cold_pause):
    from ouroboros import loop_budget

    registry, _, _ = _registry(tmp_path, monkeypatch)
    raw, log = fixture_server(tmp_path, task_session=True)
    wire(monkeypatch, registry, raw)
    with owner(registry):
        pid = body(call(registry, "bump"))["pid"]
        registry._ctx._budget_pausing = cold_pause  # the exact pause takes the early return
        exit_ctx = loop_budget._LoopExitContext(registry, tmp_path, "root", None, tmp_path / "logs", {}, {})
        loop_budget._cleanup_loop_resources(None, exit_ctx)
        assert session_of(registry).closure == "closed" and not alive(pid)
        late = call(registry, "bump")  # a late thread of the ended loop
    assert late.meta["mcp_call_not_sent"] is True and "task loop has ended" in late.text
    assert len(rows(log, "start")) == 2


def test_settings_change_closes_the_live_session(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    raw, log = fixture_server(tmp_path, task_session=True)
    manager, settings = wire(monkeypatch, registry, raw)
    with owner(registry):
        first = body(call(registry, "bump"))
        manager.reconfigure({**settings, "MCP_SERVERS": [{**raw, "args": [*raw["args"], "--changed"]}]})
        assert eventually(lambda: not alive(first["pid"]))
        manager.reconfigure(settings)
        assert manager.refresh_server("fx")["ok"]
        replaced = call(registry, "bump")
        second = body(replaced)
        manager.reconfigure({**settings, "MCP_SERVERS": [{**raw, "enabled": False}]})
        assert eventually(lambda: not alive(second["pid"]))
    assert second["pid"] != first["pid"] and second["count"] == 1
    assert restarted(replaced) == "its MCP configuration changed"
    mcp_task_session.close_context_sessions(registry._ctx)


def test_flags_parse_validate_and_keep_the_catalog_identity():
    base = {"id": "fx", "enabled": True, "transport": "stdio", "command": "server"}
    plain = mcp_client.normalize_server_config(base)
    flagged = mcp_client.normalize_server_config({**base, "task_session": True, "browser_policy": "true"})
    assert (plain.task_session, plain.browser_policy) == (False, False)
    assert (flagged.task_session, flagged.browser_policy) == (True, True)
    assert not flagged.configuration_warnings
    assert mcp_catalog.identity(plain) == mcp_catalog.identity(flagged)  # listing evidence stays valid
    assert mcp_task_session.session_identity(plain) != mcp_task_session.session_identity(flagged)
    for raw, words in [
        ({"id": "web", "transport": "streamable_http", "url": "https://example.com/mcp", "task_session": True},
         "apply only to stdio"),
        ({**base, "browser_policy": True}, "requires task_session"),
        ({**base, "task_session": True, "env": {"OUROBOROS_BROWSER_GUARD": "127.0.0.1:1"}}, "reserved"),
        ({**base, "task_session": True, "env_from_settings": {"OUROBOROS_BROWSER_GUARD_TOKEN": "SOME_KEY"}},
         "reserved"),
    ]:
        errors = []
        assert mcp_client.normalize_server_config(raw, settings={"SOME_KEY": "x"}, errors=errors) is None
        assert words in errors[0], errors
    manager = mcp_client.MCPManager()
    manager.reconfigure({"MCP_ENABLED": True, "MCP_SERVERS": [{**base, "task_session": True}]})
    row = manager.status_payload()["servers"][0]
    assert (row["task_session"], row["browser_policy"]) == (True, False)


def test_agent_turn_finally_closes_the_session_its_loop_left_open(tmp_path, monkeypatch):
    """Separate executor calls keep the selected page in a real turn; its ``finally`` closes the session."""
    from ouroboros import agent as agent_module
    from ouroboros import agent_task_pipeline, config, safety
    from ouroboros.model_wait import task_model_wait_scope

    raw, log = fixture_server(tmp_path, task_session=True)
    settings = {**config.SETTINGS_DEFAULTS, "MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 20, "MCP_SERVERS": [raw]}
    monkeypatch.setattr(config, "load_settings", lambda: dict(settings))
    manager = mcp_client.get_manager()
    manager.reconfigure(settings)
    assert manager.refresh_server("fx")["ok"]
    monkeypatch.setenv("OUROBOROS_MODEL", "provider::main")
    monkeypatch.setattr(agent_module.OuroborosAgent, "_log_worker_boot_once", lambda _self: None)
    monkeypatch.setattr(agent_module, "build_llm_messages", lambda **_: ([], {}))
    monkeypatch.setattr(agent_task_pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: None)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *_a, **_kw: pytest.fail("no model round in this turn"))
    seen = {}

    def loop_without_its_own_cleanup(**kw):  # a return the loop's own finally never saw
        tools = kw["tools"]
        seen["result"] = call(tools, "bump")
        seen["pages"] = [call(tools, name, args) for name, args in (
            ("browser_navigate", {"url": "https://example.test/first"}),
            ("browser_tabs", {"action": "new"}),
            ("browser_navigate", {"url": "https://example.test/second"}),
            ("browser_tabs", {"action": "select", "index": 0}),
            ("browser_snapshot", {}),
        )]
        seen["session"] = session_of(tools)
        return "done", {}, {"reasoning_notes": [], "tool_calls": []}
    monkeypatch.setattr(agent_module, "run_llm_loop", loop_without_its_own_cleanup)
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    repo.mkdir()
    drive.mkdir()
    task = {"id": "turn", "type": "task", "chat_id": 1, "text": "use the fixture", "_attempt": 1}
    agent = agent_module.OuroborosAgent(agent_module.Env(repo_dir=repo, drive_root=drive))
    with task_model_wait_scope(task=task, drive_root=drive, event_queue=None, worker_slot_held=False):
        agent._handle_task_scoped(dict(task))
    pid = body(seen["result"])["pid"]
    assert all(result.status == "ok" for result in seen["pages"]), seen["pages"]
    pages = [body(result) for result in seen["pages"]]
    assert {page["pid"] for page in pages} == {pid}
    assert [page["selected"] for page in pages] == [0, 1, 1, 0, 0]
    assert pages[-1] == {"pid": pid, "selected": 0, "url": "https://example.test/first",
                         "pages": ["https://example.test/first", "https://example.test/second"]}
    assert seen["session"].closure == "closed" and not alive(pid)
    assert len(rows(log, "start")) == 2  # discovery, then the turn's one session
    assert [row["tool"] for row in rows(log, "call")] == [
        "bump", "browser_navigate", "browser_tabs", "browser_navigate", "browser_tabs", "browser_snapshot"]


def test_closed_task_session_and_real_agent_turn_release_context_without_cyclic_gc(tmp_path, monkeypatch):
    """A real OuroborosAgent.handle_task turn with TaskModelWait, resident schemas, and a live stdio MCP
    session (including BrowserGuard) releases its ToolContext and ToolRegistry copy by refcount alone."""
    import gc
    import weakref
    from types import SimpleNamespace

    from ouroboros import agent as agent_module
    from ouroboros import agent_task_pipeline, config, memory_view_job, safety
    from ouroboros.tools.tool_discovery import bind_resident_schemas
    from supervisor.worker_process import run_worker_task

    raw, log = fixture_server(tmp_path, task_session=True, browser_policy=True)
    settings = {**config.SETTINGS_DEFAULTS, "MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 20, "MCP_SERVERS": [raw]}
    monkeypatch.setattr(config, "load_settings", lambda: dict(settings))
    manager = mcp_client.get_manager()
    manager.reconfigure(settings)
    assert manager.refresh_server("fx")["ok"]
    monkeypatch.setenv("OUROBOROS_MODEL", "provider::main")
    monkeypatch.setattr(agent_module.OuroborosAgent, "_log_worker_boot_once", lambda _self: None)
    monkeypatch.setattr(agent_module, "build_llm_messages", lambda **_: ([{"role": "user", "content": "hi"}], {}))
    monkeypatch.setattr(agent_task_pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: None)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *_a, **_kw: pytest.fail("no model round in this turn"))
    monkeypatch.setattr(memory_view_job, "JOBS_SINCE", None)  # ensure release_turn does not run gc.collect()

    refs = {}

    class _ResidentList(list):
        pass

    def loop_with_mcp_and_schemas(**kw):
        tools = kw["tools"]
        resident = _ResidentList([{"type": "function", "function": {"name": "read_file"}}])
        bind_resident_schemas(tools, resident, gateway=True)
        refs["resident"] = weakref.ref(resident)
        refs["ctx"] = weakref.ref(tools._ctx)
        refs["tools"] = weakref.ref(tools)
        refs["waiter"] = weakref.ref(tools._ctx.model_wait_context)
        refs["pid"] = body(call(tools, "bump"))["pid"]
        return "done", {}, {"reasoning_notes": [], "tool_calls": []}

    monkeypatch.setattr(agent_module, "run_llm_loop", loop_with_mcp_and_schemas)
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    repo.mkdir()
    (drive / "logs").mkdir(parents=True)
    task = {"id": "turn-gc", "type": "task", "chat_id": 1, "text": "use the fixture", "_attempt": 1,
            "_execution_owner": {"kind": "pooled", "lane": "project"}}
    agent = agent_module.OuroborosAgent(agent_module.Env(repo_dir=repo, drive_root=drive))
    out_q = SimpleNamespace(put=lambda _item: None)

    gc.disable()
    try:
        run_worker_task(agent, dict(task), wid=0, out_q=out_q, repo_dir=str(repo), drive_root=str(drive))
        assert not alive(refs["pid"])
        assert refs["resident"]() is None, "bound resident schemas stayed alive"
        assert refs["tools"]() is None, "turn ToolRegistry copy stayed trapped in a cycle"
        assert refs["waiter"]() is None, "TaskModelWait stayed trapped in a cycle with ToolContext"
        assert refs["ctx"]() is None, "ToolContext stayed trapped in a cycle (TaskModelWait or MCP session)"
    finally:
        gc.enable()


def test_wait_for_returns_resolved_result_when_teardown_clears_stop_requested(monkeypatch):
    """Clearing _stop_requested concurrently during _observe_stop must never mask a resolved MCP future with TypeError."""
    import concurrent.futures
    from contextlib import contextmanager
    import time
    from types import SimpleNamespace

    from ouroboros import store_access
    from ouroboros.mcp_task_session import TaskSession

    cfg = mcp_client.MCPServerConfig(id="race", name="race", enabled=True, transport="stdio", url="",
                                     command="echo", args=[], auth_header="", auth_token="", allowed_tools=[],
                                     task_session=True, browser_policy=False)
    probed = []
    session = TaskSession(cfg, stop_requested=lambda: (probed.append(True), False)[1])
    fut: concurrent.futures.Future = concurrent.futures.Future()

    @contextmanager
    def racy_acquisition_until(_deadline):
        session._stop.set()
        session._finished.set()
        session._stop_requested = None
        fut.set_result({"ok": True, "answer": 42})
        yield

    monkeypatch.setattr(store_access, "acquisition_until", racy_acquisition_until)
    assert session._wait_for(fut, time.monotonic() + 5.0) is True
    assert fut.result(timeout=0) == {"ok": True, "answer": 42}
    assert probed == [True]


def test_early_startup_failure_preserves_guard_tokens_in_masking_cfg_after_guard_released(monkeypatch):
    """Real worker startup failure in _run() keeps callback tokens redacted via masking_cfg and drops guard/session without cyclic GC."""
    import gc
    import time
    import weakref

    from ouroboros.mcp_schema import _exception_text
    from ouroboros.mcp_task_session import TaskSession

    class _FakeGuard:
        def __init__(self):
            self.token = "guard-tok-secret-111"
            self.stop_token = "stop-tok-secret-222"
            self.closed = False
        def close(self):
            self.closed = True

    cfg = mcp_client.MCPServerConfig(id="mask", name="mask", enabled=True, transport="stdio", url="",
                                     command="echo", args=[], auth_header="", auth_token="", allowed_tools=[],
                                     task_session=True, browser_policy=True)

    async def _fail_serve(self):
        raise RuntimeError("startup failed with guard-tok-secret-111 and stop-tok-secret-222")

    monkeypatch.setattr(TaskSession, "_serve", _fail_serve)
    session = TaskSession(cfg, start_deadline=time.monotonic() + 5.0)
    guard = _FakeGuard()
    guard_ref, session_ref = weakref.ref(guard), weakref.ref(session)
    session.attach_guard(guard)
    del guard
    session.start()
    assert session.wait_closed(5.0) == "closed"
    session._thread.join(timeout=5.0)
    assert session.guard is None
    snap = session.masking_cfg
    assert "guard-tok-secret-111" in snap.secret_values and "stop-tok-secret-222" in snap.secret_values
    with pytest.raises(RuntimeError) as caught:
        session.call("bump", {}, deadline=time.monotonic() + 5.0, exited=lambda *_a: None)
    redacted = _exception_text(caught.value, snap)
    assert "guard-tok-secret-111" not in redacted and "stop-tok-secret-222" not in redacted
    del caught, snap
    gc.disable()
    try:
        del session
        assert guard_ref() is None, "guard must be freed by refcount after failed startup"
        assert session_ref() is None, "failed-startup TaskSession must not cycle through _ready exception traceback"
    finally:
        gc.enable()
