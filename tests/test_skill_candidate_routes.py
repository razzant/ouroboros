"""Synthetic checks of extension publication-to-child admission and worker recovery."""

import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros import extension_loader, extension_process_runner as runner
from ouroboros.extension_registry_state import live_publication, live_skill_replacement_guard
from ouroboros.gateway import extensions
from ouroboros.skill_install_record import activation_journal_path
from ouroboros.skill_loader import SkillReviewState, find_skill, save_enabled, save_review_state
from ouroboros.tools.extension_dispatch import _dispatch_extension_tool_result, _extension_dispatch_candidate
from ouroboros.tools.tool_context import ToolContext
from tests._extension_loader_shared import _add_fake_native_dep, _mark_isolated_deps_installed, _write_ext_skill
from tests._shared import clean_extension_runtime_state
from tests.test_extension_route_streaming import collect_response

_NAME = "route_sample"
_HTTP = f"/api/extensions/{_NAME}/sample"
_WS = extension_loader.extension_surface_name(_NAME, "sample")
_TOOL = extension_loader.extension_surface_name(_NAME, "echo")
_REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("changed", [False, True])
def test_oop_http_authorization_stays_with_generation_across_body_read(tmp_path, monkeypatch, changed):
    desc = {"skill": _NAME, "methods": ("POST",), "extension_generation": "old", "out_of_process": True}
    routes = {_HTTP: desc}
    monkeypatch.setattr(extensions, "list_routes", lambda: dict(routes))
    monkeypatch.setattr(extension_loader, "runtime_state_for_skill_name",
                        lambda *a, **k: {"desired_live": True, "live_loaded": True})
    monkeypatch.setattr("ouroboros.config.get_skills_repo_path", lambda: str(tmp_path))
    sent = []

    def dispatch(spec, payload, **_):
        sent.append((spec["extension_generation"], payload["method"]))
        return JSONResponse({"ok": True})

    async def receive():
        if changed:
            routes[_HTTP] = {**desc, "extension_generation": "new", "methods": ("GET",)}
        return {"type": "http.request", "body": b"example", "more_body": False}

    monkeypatch.setattr(runner, "dispatch_extension_route_subprocess", dispatch)
    request = Request({"type": "http", "method": "POST", "path": _HTTP, "headers": [],
                       "path_params": {"skill": _NAME, "rest": "sample"},
                       "app": SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path, repo_dir=_REPO))}, receive)
    response = asyncio.run(extensions.api_extension_dispatch(request))
    assert (response.status_code, sent) == ((409, []) if changed else (200, [("old", "POST")]))


@pytest.mark.parametrize("mode", ["route", "ws"])
@pytest.mark.parametrize("pending", [False, True])
def test_interaction_host_refuses_stale_publication_or_unsettled_landing(tmp_path, monkeypatch, pending, mode):
    spec = {"skill": _NAME, "extension_generation": "current" if pending else "previous", "content_hash": "release"}
    monkeypatch.setattr("ouroboros.extension_registry_state.live_publication", lambda _: {
        "generation": "current", "content_hash": "release", "installation": "current-install"})
    monkeypatch.setattr(runner, "_skill_for_dispatch", lambda *_: pytest.fail("refused before resolving the target"))
    if pending:
        journal = activation_journal_path(tmp_path, _NAME)
        journal.parent.mkdir(parents=True)
        journal.write_text("{}", encoding="utf-8")
    expected = "activation_unsettled" if pending else runner.PAYLOAD_REPLACED
    if mode == "route":
        refusal = runner.dispatch_extension_route_subprocess(spec, {}, drive_root=tmp_path, repo_dir=_REPO)
        assert (refusal.status_code, json.loads(refusal.body)["code"]) == (409, expected)
    else:
        with pytest.raises(runner.ExtensionProcessError) as refusal:
            runner.dispatch_extension_ws_subprocess(spec, {}, drive_root=tmp_path, repo_dir=_REPO)
        assert refusal.value.failure_kind == expected


@pytest.fixture
def live_sample(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    clean_extension_runtime_state()
    root = tmp_path / "skills" / "external"
    _write_ext_skill(root, _NAME, permissions=["route", "ws_handler", "tool"],
                     extra_frontmatter="dependencies:\n  - dummy_pkg\n", plugin_body="""
def register(api):
    api.register_route('sample', lambda request: {'version': 'sample'})
    api.register_ws_handler('sample', lambda message: {'version': 'sample'})
    api.register_tool('echo', lambda ctx: 'sample', description='Fixture echo', schema={})
""")
    skill = find_skill(tmp_path, _NAME, repo_path="")
    save_enabled(tmp_path, _NAME, True)
    save_review_state(tmp_path, _NAME, SkillReviewState(status="pass", content_hash=skill.content_hash))
    skill = find_skill(tmp_path, _NAME, repo_path="")
    _add_fake_native_dep(skill)
    _mark_isolated_deps_installed(tmp_path, skill)
    assert extension_loader.load_extension(skill, lambda: {}, drive_root=tmp_path, repo_path="") is None
    pub = live_publication(_NAME)
    assert pub["installation"] and pub["content_hash"] == skill.content_hash
    try:
        yield tmp_path, pub
    finally:
        clean_extension_runtime_state()


@pytest.mark.parametrize("boundary", ["response_entry", "before_spawn"])
def test_http_late_retirement_stays_retryable_without_spawning(live_sample, monkeypatch, boundary):
    from ouroboros import extension_registry_state as registry

    root, pub = live_sample
    spec = extension_loader.list_routes()[_HTTP]
    response = runner.dispatch_extension_route_subprocess(spec, {"method": "GET", "path": _HTTP},
                                                           drive_root=root, repo_dir=_REPO)
    if boundary == "response_entry":
        monkeypatch.setattr(registry._extensions[_NAME], "generation_digest", "later")
    else:
        # Refresh the publication just after staging the response, without changing the inert payload.
        monkeypatch.setattr(registry, "live_publication", lambda _: {**pub, "generation": "later"})
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: pytest.fail("old response must not spawn"))
    events = asyncio.run(collect_response(response))
    assert events[0]["status"] == 409
    assert json.loads(events[-1]["body"])["code"] == runner.PAYLOAD_REPLACED


@pytest.mark.parametrize("mode", ["route", "ws"])
@pytest.mark.parametrize("observed", ["current", "old_content_hash", "old_installation", "unsettled"])
def test_interaction_child_admits_only_bound_current_installation(live_sample, monkeypatch, mode, observed):
    root, pub = live_sample
    real_child = runner._child_process
    sent = []

    @contextmanager
    def staged(payload, **kwargs):
        assert payload["mode"] == mode
        assert (payload["content_hash"], payload["installation"], payload["extension_generation"]) == (
            pub["content_hash"], pub["installation"], pub["generation"])
        # Exercise the consumer with previously observed metadata; only the current inert sample is installed.
        payload = dict(payload)
        if observed == "old_content_hash":
            payload["content_hash"] = "old-release"
        elif observed == "old_installation":
            payload["installation"] = "old-installation"
        elif observed == "unsettled":
            journal = activation_journal_path(root, _NAME)
            journal.parent.mkdir(parents=True, exist_ok=True)
            journal.write_text("{}", encoding="utf-8")
        sent.append(mode)
        with real_child(payload, **kwargs) as child:
            yield child

    monkeypatch.setattr(runner, "_child_process", staged)
    expected = "activation_unsettled" if observed == "unsettled" else runner.PAYLOAD_REPLACED
    if mode == "route":
        spec = extension_loader.list_routes()[_HTTP]
        response = runner.dispatch_extension_route_subprocess(spec, {"method": "GET", "path": _HTTP},
                                                               drive_root=root, repo_dir=_REPO)
        events = asyncio.run(collect_response(response))
        result = json.loads(b"".join(row.get("body", b"") for row in events))
        assert events[0]["status"] == (200 if observed == "current" else 409), events
        if observed == "current":
            assert result == {"version": "sample"}
        else:
            assert result["code"] == expected and "version" not in result
    else:
        spec = extension_loader.list_ws_handlers()[_WS]

        def dispatch():
            return runner.dispatch_extension_ws_subprocess(spec, {"type": _WS}, drive_root=root, repo_dir=_REPO)

        if observed == "current":
            assert dispatch() == {"version": "sample"}
        else:
            with pytest.raises(runner.ExtensionProcessError) as caught:
                dispatch()
            assert caught.value.failure_kind == expected
    assert sent == [mode]


def test_bound_tool_child_holds_name_through_import_call_and_releases(live_sample, monkeypatch):
    from ouroboros import skill_loader

    root, pub = live_sample
    monkeypatch.setenv("OUROBOROS_EXTENSION_PROCESS_CHILD", "1")  # the real child's in-process load
    tool = extension_loader.get_tool(_TOOL)
    assert tool["out_of_process"] and runner.bound_tool_installation(tool) == pub["installation"]
    observed = {}

    def child_entry(payload, **_spawn):
        assert payload["installation"] == pub["installation"]
        # Give the actual child entry an empty registry, as in a fresh subprocess.
        extension_loader.unload_extension(_NAME)
        path, output = root / "tool-input.json", root / "tool-result.json"
        path.write_text(json.dumps({**payload, "result_path": str(output)}), encoding="utf-8")
        with monkeypatch.context() as child:
            for owner, phase in ((skill_loader, "discover_skill_identity"), (extension_loader, "load_extension"),
                                 (runner, "_call_tool")):
                def checked(*args, _method=getattr(owner, phase), _phase=phase, **kw):
                    with live_skill_replacement_guard(root, _NAME) as refusal:
                        observed.setdefault(_phase, []).append(refusal)
                    return _method(*args, **kw)

                child.setattr(owner, phase, checked)
            runner._child_main(str(path))
        result = json.loads(output.read_text(encoding="utf-8"))
        assert result.get("ok"), result
        return result

    monkeypatch.setattr(runner, "_run_child", child_entry)
    assert runner.dispatch_extension_tool_subprocess(tool, ToolContext(drive_root=root, repo_dir=_REPO), {}) == "sample"
    # The handler's lazy imports read the installed folder, so activation stays refused through the call.
    assert observed == {"discover_skill_identity": ["skill_in_use"], "load_extension": ["skill_in_use"],
                        "_call_tool": ["skill_in_use"]}
    with live_skill_replacement_guard(root, _NAME) as refusal:
        assert not refusal  # released once the call reported


def test_route_child_holds_lease_through_stream_and_background_then_releases(tmp_path, monkeypatch):
    from ouroboros.extension_registry_state import skill_use_lease
    from tests.test_extension_route_streaming import prepare_route, route_response

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    clean_extension_runtime_state()
    try:
        _, spec, root = prepare_route(tmp_path, '''import asyncio, time
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse
async def held(request, name):
    deadline = time.monotonic() + 30
    while not (request.app.state.drive_root / name).exists() and time.monotonic() < deadline:
        await asyncio.sleep(.01)
def stream(request):
    async def chunks():
        yield b'first'
        await held(request, 'body')
        import dummy_pkg
        yield dummy_pkg.VALUE.encode()
    async def after():
        await held(request, 'background')
        import dummy_pkg
        (request.app.state.drive_root / 'background.done').write_text(dummy_pkg.VALUE)
    return StreamingResponse(chunks(), background=BackgroundTask(after))
def register(api):
    api.register_route('stream', stream)
''')
        seen = []

        async def observe(message):
            more = message.get("more_body", False)
            if message.get("type") == "http.response.body" and (message.get("body") == b"first" or not more):
                with live_skill_replacement_guard(root, "stream_skill") as refusal:
                    with skill_use_lease(root, "stream_skill") as reader:
                        seen.append((refusal, reader))
                (root / ("body" if more else "background")).touch()

        events = asyncio.run(collect_response(route_response(spec, root), observer=observe))
        assert b"".join(e.get("body", b"") for e in events) == b"firstisolated-native-risk"
        # A real child refuses activation mid-stream and after its final body while background work
        # still imports from the folder; other readers still share it.
        assert seen == [("skill_in_use", ""), ("skill_in_use", "")]
        assert (root / "background.done").read_text() == "isolated-native-risk"
        with live_skill_replacement_guard(root, "stream_skill") as refusal:
            assert not refusal  # released once the child finished
    finally:
        clean_extension_runtime_state()


def test_bound_tool_reports_retryable_refusal_if_replacement_owns_the_lease(live_sample, monkeypatch):
    root, _pub = live_sample
    tool = extension_loader.get_tool(_TOOL)
    run_child = runner._run_child

    def while_busy(payload, **kwargs):
        with live_skill_replacement_guard(root, _NAME) as refusal:
            assert not refusal
            return run_child(payload, **kwargs)

    monkeypatch.setattr(runner, "_run_child", while_busy)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_kw: (True, ""))
    result = _dispatch_extension_tool_result(ToolContext(drive_root=root, repo_dir=_REPO), _TOOL, tool, {})
    assert result.code == "EXTENSION_UNAVAILABLE" and result.meta.get("physical_dispatch"), result


@pytest.mark.parametrize("turn_off", [False, True], ids=["rollback", "owner-off"])
def test_bound_dispatch_miss_reconciles_by_name_after_rollback(live_sample, monkeypatch, turn_off):
    from ouroboros import extension_reconcile_queue as queue

    root, pub = live_sample
    tool = extension_loader.get_tool(_TOOL)
    assert tool["extension_generation"] == pub["generation"]
    # Publish A, then put the worker on the same already-adopted generation.
    fingerprint = queue.publish_extension_generation(root)
    monkeypatch.setattr("ouroboros.extension_companion.is_server_process", lambda: False)
    assert queue.adopt_published_extension_generation(root, lambda: {}, repo_path="")["action"] == "in_sync"
    monkeypatch.setattr(extension_loader, "reload_all", lambda *_a, **_kw: pytest.fail("unexpected full reload"))
    monkeypatch.setattr("ouroboros.config.get_skills_repo_path", lambda: str(root / "empty-repo"))
    ctx = ToolContext(drive_root=root, repo_dir=_REPO)
    skill = find_skill(root, _NAME, repo_path="")
    journal, aside = activation_journal_path(root, _NAME), root / "rollback-source"
    journal.parent.mkdir(parents=True, exist_ok=True)
    with live_skill_replacement_guard(root, _NAME) as refusal:
        assert not refusal
        journal.write_text("{}", encoding="utf-8")
        skill.skill_dir.rename(aside)
        try:
            result = _dispatch_extension_tool_result(ctx, _TOOL, tool, {})
            assert result.code == "EXTENSION_UNAVAILABLE" and not result.meta.get("physical_dispatch")
            assert extension_loader.get_tool(_TOOL) is None
            if turn_off:
                save_enabled(root, _NAME, False, actor="owner")
        finally:
            aside.rename(skill.skill_dir)
            journal.unlink()

    recovered, _ = _extension_dispatch_candidate(ctx, _TOOL)
    assert queue.published_extension_generation(root) == fingerprint
    if turn_off:
        assert recovered is None
    else:
        assert runner.bound_tool_installation(recovered) == pub["installation"]
        monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_kw: (True, ""))
        result = _dispatch_extension_tool_result(ctx, _TOOL, recovered, {})
        assert result.code == "OK" and result.text == "sample", result
