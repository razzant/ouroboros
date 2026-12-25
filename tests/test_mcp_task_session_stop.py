"""Stop now, masking and no-send facts of a task-session MCP call, through the real tool selection and stdio.

The bound server is a synthetic reviewed skill's ``agent_python`` process running the shared fixture server, and
its Stop callback token is a dummy constant. Steps are ordered by the server's own log rows and files.
"""
from __future__ import annotations

import contextlib
import dataclasses
import itertools
import shlex
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import (
    artifacts, cancel_intents, execution_domain, mcp_browser_guard, mcp_catalog, mcp_task_session, owner_pause,
)
from ouroboros.llm_attempt import PhysicalDispatchInterrupted
from ouroboros.skill_loader import SkillReviewState, load_skill, save_enabled, save_review_state
from tests._invocation_harness import _registry, claims, owner
from tests._mcp_task_harness import (  # noqa: F401  (the autouse fixture must live in this module's namespace)
    RAW_SERVER, SERVER, _ask, _private_mcp, body, call, eventually, fixture_server, held_escalation, in_thread,
    raw_server, reap, rows, session_of, switch, wire,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="asserts POSIX process death and a shell wrapper")

DUMMY = "dummy-stop-token-0001"
ECHO = '''    if arguments.get("echo"):
        said = "synthetic " + os.environ.get("OUROBOROS_MCP_STEP_STOP_TOKEN", "none")
        if name == "fail":
            raise ValueError(said)
        return [types.TextContent(type="text", text=said),
                types.ImageContent(type="image", mimeType="image/png", data="c3ludGhldGlj")]
    if arguments.get("step"):
        meta = server.request_context.meta
        current = (meta.model_dump() if meta is not None else {}).get("ouroboros/stepStop", "")
        note(event="step", call=current, browser="OUROBOROS_BROWSER_GUARD" in os.environ)
        questions = [{"action": "step_stop", "call": current}, {"action": "step_stop", "call": state.get("step", "")},
                     {"armed": True}]
        state["step"] = current
        token = os.environ["OUROBOROS_MCP_STEP_STOP_TOKEN"]
        answers = [await anyio.to_thread.run_sync(ask, {"token": token, **facts}) for facts in questions]
        return [types.TextContent(type="text", text=json.dumps(answers))]
'''


def logged(tmp_path):
    """The shared fixture server as a skill's entry: its log path inside, a ``stop`` fact at start, ``echo`` answers
    and ``step``, which asks the Stop listener about this call's own ``_meta`` ID and the previous call's."""
    log, code = tmp_path / "fx.jsonl", SERVER
    for old, new in (
            ("LOG = sys.argv[1]\n", f"LOG = {str(log)!r}\n"),
            ('note(event="start", ', 'note(event="start", stop="OUROBOROS_MCP_STEP_STOP_TOKEN" in os.environ, '),
            ('os.environ["OUROBOROS_BROWSER_GUARD"].rsplit', 'os.environ["OUROBOROS_MCP_STEP_STOP"].rsplit'),
            ('    if name == "bump":\n', ECHO + '    if name == "bump":\n')):
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    return code, log


def bound(tmp_path, monkeypatch, code):
    """The Settings row of a reviewed, enabled skill whose one non-browser stdio server runs ``code``."""
    from ouroboros import config

    package = tmp_path / "skills" / "external" / "fixture"
    (package / "scripts").mkdir(parents=True)
    (package / "SKILL.md").write_text(
        "---\nname: fixture\ndescription: Synthetic MCP fixture\nversion: 1.0.0\ntype: script\n"
        "runtime: python3\nscripts: [setup.py]\n"
        'mcp_servers: [{"id": "fx", "runtime": "agent_python", "entry": "scripts/server.py", "task_session": true}]\n'
        "---\nbody\n", encoding="utf-8")
    (package / "scripts" / "setup.py").write_text("pass\n", encoding="utf-8")
    (package / "scripts" / "server.py").write_text(code, encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(tmp_path / "no-repo"))
    monkeypatch.setenv("OUROBOROS_AGENT_PYTHON", sys.executable)
    calls = itertools.count(1)  # the session's token (32 bytes) and each call's ID (16) stay different values
    monkeypatch.setattr(mcp_browser_guard, "secrets", SimpleNamespace(
        token_hex=lambda size: DUMMY if size == 32 else f"synthetic-call-{next(calls):04d}"))
    skill = load_skill(package, tmp_path)
    assert not skill.load_error and not skill.manifest.validate(), (skill.load_error, skill.manifest.validate())
    save_review_state(tmp_path, skill.name, SkillReviewState(status="clean", content_hash=skill.content_hash))
    save_enabled(tmp_path, skill.name, True, actor="owner_ui")
    return {"id": "fx", "enabled": True, "transport": "stdio", "skill": "fixture", "task_session": True}


def stop_now(root):
    cancel_intents.request_cancel(root, "root", reason="synthetic Stop", source="test",
                                  requested_stop_policy=cancel_intents.STOP_POLICY_IMMEDIATE)


def test_each_tools_call_carries_its_own_stop_authority_and_no_browser_grant(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    code, log = logged(tmp_path)
    manager, _ = wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code))
    cfg = manager.server_config("fx")
    entry = (tmp_path / "skills" / "external" / "fixture" / "scripts" / "server.py").resolve()
    assert not cfg.skill_error and cfg.args == ["-I", "-B", str(entry)], cfg.skill_error
    assert cfg.task_session and not cfg.browser_policy
    returned = {"block": "operation_already_returned"}
    try:
        with owner(registry):
            results = [call(registry, "bump", {"step": True})]
            assert manager.rebind(skill="fixture") == [] and manager.server_config("fx") == cfg
            results.append(call(registry, "bump", {"step": True}))
            guard, asked = session_of(registry).guard, rows(log, "step")
            for result in results:
                assert result.status == "ok" and DUMMY not in repr(result), result
                current, previous, arm = body(result)
                assert current == {"block": ""} and previous == returned, result
                assert arm["armed"] is False and arm["block"].startswith("BROWSER_POLICY_UNAVAILABLE"), arm
            first, second = asked
            assert first["pid"] == second["pid"] and first["call"] and second["call"]
            assert len({first["call"], second["call"], DUMMY}) == 3
            assert _ask(guard, {"action": "step_stop", "token": guard.stop_token, "call": second["call"]}) == returned
            assert not guard.token and not guard.armed and not (first["browser"] or second["browser"])
            save_enabled(tmp_path, "fixture", False, actor="owner_ui")  # eligibility, not the saved row, permits it
            manager.rebind(skill="fixture")
            assert "skill_disabled" in manager.server_config("fx").skill_error
            assert not session_of(registry).usable()
    finally:
        reap(registry, log)


@pytest.mark.parametrize("reused", [False, True], ids=["first_call", "reused_session"])
def test_stop_after_the_session_is_ready_still_refuses_before_the_send(tmp_path, monkeypatch, reused):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    code, log = logged(tmp_path)
    wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code))
    waited = mcp_task_session.TaskSession._wait_for

    def ready_then_stop(self, future, deadline):  # initialized and chosen; only the submission is left
        settled = waited(self, future, deadline)
        if future is self._ready:
            stop_now(tmp_path)
        return settled
    try:
        with owner(registry):
            if reused:
                assert body(call(registry, "bump"))["count"] == 1
            monkeypatch.setattr(mcp_task_session.TaskSession, "_wait_for", ready_then_stop)
            refused = call(registry, "bump")
            session = session_of(registry)
            assert session._ready.result(0) is True and session._stopped_for_task
            assert session.wait_closed(15) == "closed"
        assert (refused.status, refused.code) == ("blocked", "OWNER_OPERATION_REFUSED"), refused
        assert refused.meta["mcp_call_not_sent"] is True and refused.meta["control_reason"] == "cancelled"
        assert len(rows(log, "call")) == int(reused) and len(rows(log, "start")) == 2
        assert eventually(lambda: not claims(tmp_path)), claims(tmp_path)
    finally:
        reap(registry, log)


@pytest.mark.parametrize("running", [False, True], ids=["before_start", "live_session"])
def test_stop_inside_the_invocation_refuses_before_any_send(tmp_path, monkeypatch, running):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    code, log = logged(tmp_path)
    wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code))
    live_owner = mcp_task_session._not_live_owner

    def press(ctx):  # the registry has admitted this call; its session is about to be chosen
        stop_now(tmp_path)
        return live_owner(ctx)
    try:
        with owner(registry):
            if running:
                assert body(call(registry, "bump"))["count"] == 1
            monkeypatch.setattr(mcp_task_session, "_not_live_owner", press)
            refused = call(registry, "bump")
        assert (refused.status, refused.code) == ("blocked", "OWNER_OPERATION_REFUSED"), refused
        assert refused.meta["mcp_call_not_sent"] is True and refused.meta["control_reason"] == "cancelled"
        if running:
            assert session_of(registry).wait_closed(15) == "closed"
        else:
            assert refused.meta["operation_outcome"] == "completed_no_effect"
        assert len(rows(log, "call")) == int(running) and len(rows(log, "start")) == 1 + int(running)
        assert eventually(lambda: not claims(tmp_path)), claims(tmp_path)
    finally:
        reap(registry, log)


def test_stop_during_initialize_sends_nothing_and_keeps_custody_until_the_server_ends(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    code, log = logged(tmp_path)
    wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code))
    switch(tmp_path, "hang_init")  # after discovery: only the task session's process stays silent
    escalating, release = held_escalation(monkeypatch)
    results = {}
    try:
        with owner(registry):
            caller = in_thread(results, "call", call, registry, "bump")
            assert eventually(lambda: rows(log, "hang_init"))
            stop_now(tmp_path)
            caller.join(30)
            refused = results["call"]
            assert refused.status == "blocked" and refused.meta["mcp_call_not_sent"] is True, refused
            assert refused.meta["operation_outcome"] == "unknown" and escalating.wait(10)
            assert len(claims(tmp_path)) == 1  # the process's end is not confirmed yet
            release.set()
            assert session_of(registry).wait_closed(15) == "closed"
            assert eventually(lambda: not claims(tmp_path)), claims(tmp_path)
        assert not rows(log, "call")
    finally:
        release.set()
        reap(registry, log)


def test_stop_after_the_server_saw_the_request_reports_unknown_and_never_resends(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_task_session, "MCP_TASK_SESSION_CLOSE_WAIT_SEC", 20.0)  # an unanswered call uses none of it
    registry, _, _ = _registry(tmp_path, monkeypatch)
    code, log = logged(tmp_path)
    wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code))
    results = {}
    try:
        with owner(registry):
            caller = in_thread(results, "call", call, registry, "hang")
            assert eventually(lambda: rows(log, "call"))
            stop_now(tmp_path)
            caller.join(8)
            assert not caller.is_alive()
            cut = results["call"]
            assert (cut.status, cut.code) == ("error", "MCP_ERROR") and "Do not replay it" in cut.text, cut
            assert cut.meta["control_reason"] == "cancelled" and cut.meta["mcp_call_not_sent"] is False
            assert cut.meta["operation_outcome"] == "unknown"
            assert session_of(registry).wait_closed(20) == "closed"
            [pending] = claims(tmp_path).values()
            assert pending["external_pending"]  # a closed process does not settle an effect it may have made
            with pytest.raises(PhysicalDispatchInterrupted, match="interrupted: cancelled"):
                call(registry, "hang")  # the outer admission refuses a new invocation before it can use stdio
            started = []
            monkeypatch.setattr(mcp_task_session.TaskSession, "start", lambda self: started.append(self))
            with pytest.raises(mcp_task_session.TaskSessionStopped, match="not submitted"):  # the session layer alone
                mcp_task_session._session_for(registry._ctx, session_of(registry).cfg, time.monotonic() + 20,
                                              lambda *_args: True)
            assert not started
        assert [row["tool"] for row in rows(log, "call")] == ["hang"] and len(rows(log, "start")) == 2
        assert eventually(lambda: len(claims(tmp_path)) == 1), claims(tmp_path)
    finally:
        reap(registry, log)


@pytest.mark.parametrize("allowance, kept", [(10.0, True), (0.1, False)], ids=["listing_finishes", "listing_cut"])
def test_a_reply_that_arrived_before_stop_is_returned_if_the_sdk_can_finish_it(tmp_path, monkeypatch, allowance, kept):
    monkeypatch.setattr(mcp_task_session, "MCP_TASK_SESSION_RETURN_WAIT_SEC", allowance)
    monkeypatch.setattr(mcp_task_session, "MCP_TASK_SESSION_CLOSE_WAIT_SEC", 12.0)
    registry, _, _ = _registry(tmp_path, monkeypatch)
    wire(monkeypatch, registry, raw_server(tmp_path, task_session=True))
    results = {}
    try:
        with owner(registry):
            caller = in_thread(results, "call", call, registry, "ping", {"mode": "held_listing"}, server_id="demo")
            assert eventually((tmp_path / "raw_server.py.listed").exists)
            session = session_of(registry, "demo")
            stop_now(tmp_path)
            # The worker has left its idle loop while the answered call's listing is still held.
            assert eventually(lambda: session._stopped_for_task and not session._accepting), session.close_reason
            if kept:
                switch(tmp_path, "raw_server.py.release")
            caller.join(30)
            result = results["call"]
            assert session.wait_closed(20) == "closed"
        if kept:
            assert result.status == "ok" and "held_listing" in result.text, result
        else:
            assert result.code == "MCP_ERROR" and result.meta["mcp_call_not_sent"] is False, result
            assert result.meta["operation_outcome"] == "unknown"
        # Both calls were answered. Even when the SDK's listing is cut, the worker settles that handoff on exit.
        assert eventually(lambda: not claims(tmp_path)), claims(tmp_path)
    finally:
        mcp_task_session.close_context_sessions(registry._ctx)


@pytest.mark.parametrize("cause, code", [("deadline", "MCP_TIMEOUT"), ("loop_end", "MCP_ERROR")])
def test_only_stop_waits_for_the_sdk_to_finish_an_answered_call(tmp_path, monkeypatch, cause, code):
    monkeypatch.setattr(mcp_task_session, "MCP_TASK_SESSION_RETURN_WAIT_SEC", 30.0)  # taking it would fail below
    registry, _, _ = _registry(tmp_path, monkeypatch)
    wire(monkeypatch, registry, raw_server(tmp_path, task_session=True), timeout=3 if cause == "deadline" else 20)
    results = {}
    try:
        with owner(registry):
            caller = in_thread(results, "call", call, registry, "ping", {"mode": "slow_listing", "seconds": 60},
                               server_id="demo")
            assert eventually((tmp_path / "raw_server.py.listed").exists)
            session = session_of(registry, "demo")
            if cause == "loop_end":
                session.close("its task loop ended")
            assert session.wait_closed(20) == "closed" and not session._stopped_for_task
            caller.join(10)
            assert not caller.is_alive() and results["call"].code == code, results
    finally:
        mcp_task_session.close_context_sessions(registry._ctx)


def test_only_a_skill_session_on_the_service_host_gets_the_stop_callback(tmp_path, monkeypatch):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    code, log = logged(tmp_path)
    plain, _ = fixture_server(tmp_path, "plain", task_session=True)
    wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code), plain)
    try:
        with owner(registry):
            for server_id in ("fx", "plain"):
                assert body(call(registry, "bump", server_id=server_id))["count"] == 1
        assert [row["stop"] for row in rows(log, "start")] == [False, True]  # discovery, then the task's session
        guard = session_of(registry).guard
        assert guard.stop_token == DUMMY and not guard.token
        assert session_of(registry, "plain").guard is None
    finally:
        reap(registry, log)


def test_a_managed_work_domain_gives_no_session_the_service_loopback_stop_callback(tmp_path, monkeypatch):
    """The choice alone, launch stubbed: a managed domain's own start is not this process's to make."""
    registry, _, _ = _registry(tmp_path, monkeypatch)
    code, log = logged(tmp_path)
    manager, _ = wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code))
    cfg = manager.server_config("fx")
    monkeypatch.setattr(owner_pause, "operation_start", lambda **_options: contextlib.nullcontext())
    monkeypatch.setattr(mcp_task_session.TaskSession, "start", lambda self: None)
    names, chosen = mcp_browser_guard.STOP_ENV_NAMES, {}
    try:
        with owner(registry):
            for managed in (False, True):
                domain = object() if managed else None
                monkeypatch.setattr(execution_domain, "current", lambda selected=domain: selected)
                for browser in (False, True):
                    session = mcp_task_session._session_for(
                        registry._ctx, dataclasses.replace(cfg, browser_policy=browser), time.monotonic() + 20,
                        lambda *_args: True)
                    session.never_started()
                    guard = session.guard
                    chosen[managed, browser] = (bool(guard and guard.stop_token), bool(guard and guard.token),
                                                len(names & session._host_env.keys()))
        assert chosen == {(False, False): (True, False, len(names)), (False, True): (True, True, len(names)),
                          (True, False): (False, False, 0), (True, True): (False, True, 0)}
        assert len(rows(log, "start")) == 1  # discovery only
    finally:
        reap(registry, log)


@pytest.mark.parametrize("tool, status", [("bump", "ok"), ("fail", "error")])
def test_a_sessions_own_token_is_masked_in_its_results_and_retained_source(tmp_path, monkeypatch, tool, status):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    code, log = logged(tmp_path)
    manager, _ = wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code))
    try:
        with owner(registry):
            result = call(registry, tool, {"echo": True})
        assert result.status == status and "synthetic ***" in result.text and DUMMY not in repr(result), result
        if tool == "bump":  # its image part makes the host retain the whole response
            kept = artifacts.read_actor_source_bytes(tmp_path, "root", result.meta["mcp_response_source"])
            assert b"synthetic ***" in kept and DUMMY.encode() not in kept
        session, cfg = session_of(registry), manager.server_config("fx")
        assert DUMMY in session.masking_cfg.secret_values
        assert DUMMY not in cfg.secret_values and DUMMY not in session.cfg.secret_values
        assert mcp_catalog.identity(session.masking_cfg) == mcp_catalog.identity(cfg)
        assert session.identity == mcp_task_session.session_identity(cfg)
        assert DUMMY not in mcp_catalog.catalog_path("fx").read_text(encoding="utf-8")
    finally:
        reap(registry, log)


def test_a_protocol_error_naming_the_token_is_masked(tmp_path, monkeypatch):
    said = '"raw server: " + os.environ.get("OUROBOROS_MCP_STEP_STOP_TOKEN", "none")'
    code = RAW_SERVER.replace('"raw server: invalid params"', said)
    assert said in code
    registry, _, _ = _registry(tmp_path, monkeypatch)
    wire(monkeypatch, registry, bound(tmp_path, monkeypatch, code))
    try:
        with owner(registry):
            result = call(registry, "ping", {"mode": "protocol"})
        assert result.code == "MCP_ERROR" and "raw server: ***" in result.text, result
        assert DUMMY not in repr(result)
    finally:
        mcp_task_session.close_context_sessions(registry._ctx)


@pytest.mark.parametrize("gone", ["working directory", "executable", "right to run"])
def test_a_launch_that_lost_its_folder_or_program_is_a_proven_no_send(tmp_path, monkeypatch, gone):
    registry, _, _ = _registry(tmp_path, monkeypatch)
    folder, program = tmp_path / "work", tmp_path / "program"

    def restore():
        folder.mkdir(exist_ok=True)
        program.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
        program.chmod(0o755)
    restore()
    raw, log = fixture_server(tmp_path, task_session=True, command=str(program), cwd=str(folder))
    wire(monkeypatch, registry, raw)
    if gone == "executable":
        program.unlink()
    elif gone == "right to run":  # met only by the start itself, which leaves nothing behind either
        program.chmod(0o644)
    else:
        folder.rmdir()
    try:
        with owner(registry):
            refused = call(registry, "bump")
            said = "PermissionError" if gone == "right to run" else f"local MCP {gone} is missing before launch"
            assert refused.status == "error" and said in refused.text, refused
            assert refused.meta["mcp_call_not_sent"] is True
            assert refused.meta["operation_outcome"] == "completed_no_effect"
            assert len(rows(log, "start")) == 1 and eventually(lambda: not claims(tmp_path))
            restore()
            assert body(call(registry, "bump"))["count"] == 1
        assert len(rows(log, "start")) == 2
    finally:
        reap(registry, log)
