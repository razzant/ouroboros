"""A skill's stdio processes share the activation lease; ordinary MCP servers do not."""

from __future__ import annotations

import asyncio
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from itertools import count
from types import SimpleNamespace

import pytest

from ouroboros import config, mcp_catalog, mcp_client, mcp_task_session, skill_install_record, skill_mcp
from ouroboros.extension_registry_state import live_skill_replacement_guard
from ouroboros.skill_install_record import activation_journal_path
from ouroboros.skill_loader import SkillReviewState, load_skill, save_enabled, save_review_state
from ouroboros.work_domain import WorkDomainRefused
from tests._invocation_harness import owner


SERVER = '''import json, os, sys, time
from pathlib import Path

state = Path(os.environ['OUROBOROS_SKILL_STATE_DIR'])
with (state / 'starts').open('a') as report:
    report.write(f'{os.getpid()}\\n')
for line in sys.stdin:
    request = json.loads(line)
    if 'id' not in request:
        continue
    if request['method'] == 'initialize':
        result = {'protocolVersion': request['params']['protocolVersion'], 'capabilities': {'tools': {}},
                  'serverInfo': {'name': 'fixture', 'version': '1'}}
    elif request['method'] == 'tools/call':
        with (state / 'calls').open('a') as report:
            report.write(f'{os.getpid()}\\n')
        if request['params'].get('arguments', {}).get('hold'):
            deadline = time.monotonic() + 10
            while not (state / 'release').exists() and time.monotonic() < deadline:
                time.sleep(0.01)
        result = {'content': [{'type': 'text', 'text': 'fixture answered'}]}
    else:
        result = {'tools': [{'name': 'inspect', 'inputSchema': {'type': 'object'}}]}
    print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)
with (state / 'exits').open('a') as report:
    report.write(f'{os.getpid()}\\n')
'''


@pytest.fixture()
def installed(tmp_path, monkeypatch):
    assert mcp_client._MCP_SDK_AVAILABLE
    drive = tmp_path / "data"
    package = drive / "skills" / "external" / "fixture"
    package.mkdir(parents=True)
    (package / "SKILL.md").write_text(
        "---\nname: fixture\ndescription: Synthetic MCP fixture\nversion: 1.0.0\ntype: script\n"
        "runtime: agent_python\nscripts: [server.py]\n"
        'mcp_servers: [{"id": "fixture", "entry": "server.py", "task_session": true}]\n---\nbody\n',
        encoding="utf-8")
    (package / "server.py").write_text(SERVER, encoding="utf-8")
    monkeypatch.setattr(config, "DATA_DIR", drive)
    monkeypatch.setattr(config, "SETTINGS_PATH", drive / "settings.json")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(tmp_path / "no-repo"))
    monkeypatch.setenv("OUROBOROS_AGENT_PYTHON", sys.executable)
    loaded = load_skill(package, drive)
    save_review_state(drive, loaded.name, SkillReviewState(status="clean", content_hash=loaded.content_hash))
    save_enabled(drive, loaded.name, True, actor="owner_ui")
    row = {"id": "fixture", "enabled": True, "transport": "stdio", "skill": "fixture", "task_session": True}
    manager = mcp_client.MCPManager()
    manager.reconfigure({"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 10, "MCP_SERVERS": [row]})
    bound = manager.server_config("fixture")
    assert not bound.skill_error
    return SimpleNamespace(drive=drive, package=package, manager=manager, row=row, bound=bound,
                           state=drive / "state" / "skills" / "fixture")


def _writer(world):
    with live_skill_replacement_guard(world.drive, "fixture") as refusal:
        return refusal


@pytest.mark.parametrize("consumer", ["refresh", "settings_test", "one_call", "task_session"])
def test_bound_stdio_keeps_replacement_out_until_process_is_joined(installed, monkeypatch, consumer):
    world = installed
    real_stdio, observations = mcp_client.stdio_client, []

    @asynccontextmanager
    async def observe_join(*args, **kwargs):
        async with real_stdio(*args, **kwargs) as streams:
            observations.append(_writer(world))
            yield streams
        assert (world.state / "exits").read_text() == (world.state / "starts").read_text()
        observations.append(_writer(world))  # even the SDK's exit is inside the lease

    monkeypatch.setattr(mcp_client, "stdio_client", observe_join)
    if consumer == "task_session":
        session = mcp_task_session.TaskSession(world.bound)
        session.start()
        try:
            assert session._ready.result(timeout=10)
            assert _writer(world) == "skill_in_use"  # a task's idle initialized server still uses the payload
        finally:
            session.close("fixture done")
            assert session.wait_closed(10) == "closed"
    elif consumer == "one_call":
        result = asyncio.run(mcp_client._call_tool_async(world.bound, "inspect", {}, timeout_sec=10))
        assert result.status == "ok" and result.text == "fixture answered", result
    else:
        result = (world.manager.refresh_server("fixture") if consumer == "refresh"
                  else world.manager.test_server(world.row))
        assert result["ok"] and result["tool_count"] == 1, result
    assert observations == ["skill_in_use", "skill_in_use"]
    assert _writer(world) == ""


def test_a_cancelled_stdio_body_keeps_the_lease_while_its_exit_runs(installed, monkeypatch):
    world, sdk = installed, mcp_client.stdio_client

    async def check():
        started, closing, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def hold_close(*args, **kwargs):
            async with sdk(*args, **kwargs) as streams:
                try:
                    yield streams
                finally:
                    closing.set()
                    await finish.wait()

        async def opened():
            async with mcp_client._transport_factory(world.bound):
                started.set()
                await asyncio.Future()

        monkeypatch.setattr(mcp_client, "stdio_client", hold_close)
        running = asyncio.create_task(opened())
        try:
            await asyncio.wait_for(started.wait(), 10)
            running.cancel()
            await asyncio.wait_for(closing.wait(), 10)
            assert not running.done() and _writer(world) == "skill_in_use"
        finally:
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await running
        assert _writer(world) == ""

    asyncio.run(check())


@pytest.mark.parametrize("pending", ["writer", "journal"])
def test_bound_start_refuses_during_active_or_interrupted_activation(installed, pending):
    world = installed
    if pending == "writer":
        with live_skill_replacement_guard(world.drive, "fixture") as refusal:
            assert not refusal
            with pytest.raises(WorkDomainRefused, match="MCP_SKILL_UNAVAILABLE.*skill_replacement_in_progress"):
                asyncio.run(mcp_client._list_tools_async(world.bound, timeout_sec=10))
    else:
        journal = activation_journal_path(world.drive, "fixture")
        journal.parent.mkdir(parents=True)
        journal.write_text("interrupted", encoding="utf-8")
        # The writer was interrupted between the two renames, so the name is absent for now.
        world.package.rename(world.package.with_name(".previous"))
        for result in (world.manager.refresh_server("fixture"), world.manager.test_server(world.row)):
            assert not result["ok"] and result["code"] == "MCP_SKILL_UNAVAILABLE", result
            assert "activation_unsettled:" in result["error"] and "restart Ouroboros" in result["error"]
        with pytest.raises(WorkDomainRefused, match="activation_unsettled:"):
            asyncio.run(mcp_client._list_tools_async(world.bound, timeout_sec=10))
    assert not (world.state / "starts").exists()


def test_same_release_layout_replacement_retires_catalog_and_binding(installed, tmp_path):
    world = installed
    assert world.manager.refresh_server("fixture")["ok"]
    staged = tmp_path / "staged"
    shutil.copytree(world.package, staged)
    (staged / "empty-folder").mkdir()
    with live_skill_replacement_guard(world.drive, "fixture") as refusal:
        assert not refusal
        world.package.rename(tmp_path / "prior")
        staged.rename(world.package)

    fresh = skill_mcp.bind_config(world.bound)
    assert not fresh.skill_error and world.bound.skill_revision == fresh.skill_revision
    assert mcp_catalog.identity(world.bound) != mcp_catalog.identity(fresh)
    assert mcp_task_session.session_identity(world.bound) != mcp_task_session.session_identity(fresh)
    assert world.manager.rebind() == ["fixture"] and world.manager.list_tools_for_registry() == []
    # The manager uses this predicate atomically with task-session registration; only the rebound config may join.
    registered = []
    assert not world.manager._task_session_live(world.bound, lambda: registered.append("stale"))
    assert world.manager._task_session_live(fresh, lambda: registered.append("current"))
    assert registered == ["current"]
    with pytest.raises(WorkDomainRefused, match="skill changed since it was bound") as refused:
        asyncio.run(mcp_client._list_tools_async(world.bound, timeout_sec=10))
    assert refused.value.mcp_unsent_joined is True
    assert len((world.state / "starts").read_text().splitlines()) == 1
    assert world.manager.refresh_server("fixture")["ok"]
    assert len((world.state / "starts").read_text().splitlines()) == 2


@pytest.mark.parametrize("consumer", ["rebind", "settings"])
def test_incoherent_activation_observation_preserves_outstanding_mcp_call(installed, monkeypatch, consumer):
    world = installed
    manager, tool = world.manager, "mcp_fixture__inspect"
    assert manager.refresh_server("fixture")["ok"]
    catalog = mcp_catalog.catalog_path("fixture")
    before = catalog.read_bytes()
    ctx = SimpleNamespace(task_id="fixture-task", task_attempt=1, drive_root=world.drive)

    def call(**arguments):
        with owner(SimpleNamespace(_ctx=ctx)):
            return manager._call_tool_result(tool, arguments, ctx)

    with ThreadPoolExecutor(max_workers=1) as pool:
        outstanding = pool.submit(call, hold=True)
        try:
            deadline = time.monotonic() + 8
            while not (world.state / "calls").exists() and not outstanding.done() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert (world.state / "calls").exists(), outstanding.result(timeout=2)
            assert not outstanding.done()
            session = vars(ctx)[mcp_task_session._SLOT].sessions["fixture"]
            clock = count()
            with monkeypatch.context() as moving:
                # Simulate repeated publication of another skill's journal without changing fixture's package.
                moving.setattr(skill_install_record, "activation_directory_revision", lambda _drive: (next(clock),))
                if consumer == "rebind":
                    assert manager.rebind() == []
                else:
                    assert manager.reconfigure({"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 11,
                                                "MCP_SERVERS": [world.row]})
                assert session.usable(), session.close_reason
                assert mcp_task_session.session_identity(manager.server_config("fixture")) == session.identity
                assert manager.resolve_tool_name(tool).status == "skill_unavailable"
                assert manager.list_tools_for_registry() == []
                assert "observed consistently" in manager.catalog_notices()[0]["detail"]
                assert not manager._task_session_live(world.bound, lambda: pytest.fail("registered during deferral"))
                for result in (manager.refresh_server("fixture"), manager.test_server(world.row)):
                    assert not result["ok"] and "observed consistently" in result["error"], result
                deferred = call()
                assert deferred.status == "unavailable" and "observed consistently" in deferred.text
                assert catalog.read_bytes() == before
                assert len((world.state / "starts").read_text().splitlines()) == 2
                assert len((world.state / "calls").read_text().splitlines()) == 1
            (world.state / "release").touch()
            assert outstanding.result(timeout=10).status == "ok"
            assert call().status == "ok"
            assert (world.state / "calls").read_text().splitlines() == [
                (world.state / "starts").read_text().splitlines()[-1]] * 2

            if consumer == "rebind":
                # A real skill readiness change retires even at the same installed bytes.
                save_enabled(world.drive, "fixture", False, actor="owner_ui")
                assert manager.rebind() == []
                assert manager.resolve_tool_name(tool).status == "skill_unavailable"
            else:
                # A real Settings change is authoritative even while skill observation is deferred.
                with monkeypatch.context() as moving:
                    moving.setattr(skill_install_record, "activation_directory_revision", lambda _drive: (next(clock),))
                    assert manager.reconfigure({"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 11,
                                                "MCP_SERVERS": [{**world.row, "enabled": False}]})
                assert manager.resolve_tool_name(tool).status == "server_disabled"
            assert session.wait_closed(10) == "closed"
        finally:
            (world.state / "release").touch()
            mcp_task_session.close_context_sessions(ctx)


def test_incoherent_activation_observation_defers_physical_stdio_start(installed, monkeypatch):
    clock = count()
    monkeypatch.setattr(skill_install_record, "activation_directory_revision", lambda _drive: (next(clock),))
    with pytest.raises(WorkDomainRefused, match="observed consistently") as refused:
        asyncio.run(mcp_client._list_tools_async(installed.bound, timeout_sec=10))
    assert refused.value.mcp_unsent_joined is True
    assert not (installed.state / "starts").exists()
