"""Exact background reads exercise registries and the one-shot SDK transport on synthetic data."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pytest

from ouroboros import config, extension_loader, mcp_catalog, mcp_client, mcp_result_images
from ouroboros.skill_loader import SkillReviewState, find_skill, save_enabled, save_review_state
from ouroboros.tools.tool_context import ToolContext
from ouroboros.watch_reader import bind_watch, read_watch
from tests._extension_loader_shared import _clear_loader_state, _write_ext_skill  # noqa: F401


@pytest.fixture
def extension(tmp_path, monkeypatch, request):
    root = tmp_path / "data"
    monkeypatch.setattr(config, "REPO_DIR", Path(__file__).resolve().parents[1])
    name = "watch_fixture"
    calls = tmp_path / "calls.jsonl"
    mode = getattr(request, "param", None)
    code = f"""
import json
import os
from pathlib import Path

def read(event_id):
    with Path({str(calls)!r}).open("a") as log:
        log.write(json.dumps(event_id) + "\\n")
    if event_id == "failed":
        return '{{"ok":false,"private":"test-private-body"}}'
    if event_id == "partial":
        return '{{"complete":false,"state":"ready"}}'
    if event_id == "duplicate":
        return '{{"state":"ready","state":"ended"}}'
    if event_id == "isolation":
        env_token = os.environ.get("HOST_SERVICE_TOKEN", "")
        return json.dumps({{"child": os.environ.get("OUROBOROS_EXTENSION_PROCESS_CHILD") == "1",
            "scoped": env_token.startswith("watch.") and get_token().use_in_request() == env_token}})
    return json.dumps({{"state":"ready","event_id":event_id}})

async def read_async(**kwargs):
    return read(**kwargs)

def register(api):
    global get_token
    get_token = api.get_skill_token
    for tool in ("event", "send"):
        api.register_tool(tool, {"read_async" if mode == "async" else "read"}, description=tool, schema={{
            "type":"object", "properties":{{"event_id":{{"type":"string"}}}},
            "required":["event_id"], "additionalProperties":False}})
"""
    sources = root / "skills" / "external"
    if mode == "local":
        sources = tmp_path / "connected-skills"
        monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(sources))
    frontmatter = "tools:\n- name: event\n  effect: read\n- name: send\n  effect: write\n"
    if mode == "sign-in":
        frontmatter += ('sign_in: [{id: fixture, label: Fixture, issuer: https://source.example.test, '
                        'scopes: [read], accounts: many, optional: true}]\n')
    leaf = _write_ext_skill(sources, name, plugin_body=code, permissions=["tool"], extra_frontmatter=frontmatter)
    if mode == "isolated":
        (leaf / "native-marker.so").write_bytes(b"Detection only: not an imported library")
    save_enabled(root, name, True)
    loaded = find_skill(root, name)
    assert loaded is not None
    save_review_state(root, name, SkillReviewState(status="pass", content_hash=loaded.content_hash))
    loaded = find_skill(root, name)
    assert extension_loader.load_extension(loaded, lambda: {}, drive_root=root) is None
    ctx = ToolContext(repo_dir=config.REPO_DIR, drive_root=root)
    tool = extension_loader.extension_surface_name(name, "event")
    # Use the actual Safety fast path even in Full. If the exact declaration was lost it must not run a checker.
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "full")
    from ouroboros import safety

    def no_checker(*args, **kwargs):
        pytest.fail("the ordinary declared-read path must skip the Safety model")

    monkeypatch.setattr(safety, "get_safety_mode", no_checker)
    return ctx, tool, leaf, calls


def test_extension_exact_call_and_live_disable(extension):
    ctx, tool, leaf, calls = extension
    args = {"event_id": "demo"}
    binding = bind_watch(ctx, tool, args)
    assert not calls.exists()
    assert "demo" not in json.dumps(binding)
    assert read_watch(ctx.drive_root, json.loads(json.dumps(binding)), tool, args) == {"state": "ready", "event_id": "demo"}
    with pytest.raises(ValueError, match="differs"):
        read_watch(ctx.drive_root, binding, tool, {"event_id": "changed"})
    save_enabled(ctx.drive_root, leaf.name, False)
    with pytest.raises(ValueError, match="disabled or not ready") as lost:
        read_watch(ctx.drive_root, binding, tool, args)
    assert lost.value.code == "access_lost"
    assert calls.read_text().splitlines() == ['"demo"']


def test_extension_source_change_and_contract_guards(extension):
    ctx, tool, leaf, calls = extension
    args = {"event_id": "demo"}
    for refused, match in (("run_command", "supports"),
                           (extension_loader.extension_surface_name(leaf.name, "send"), "read declaration")):
        with pytest.raises(ValueError, match=match):
            bind_watch(ctx, refused, args)
    with pytest.raises(ValueError, match="validated"):
        bind_watch(ctx, tool, {"event_id": True})
    ctx.task_contract = {"disabled_tools": [tool]}
    with pytest.raises(ValueError, match="may not use"):
        bind_watch(ctx, tool, args)
    ctx.task_contract = {}
    binding = bind_watch(ctx, tool, args)
    with (leaf / "plugin.py").open("a") as writer:
        writer.write("\n# changed after approval\n")
    with pytest.raises(ValueError, match="disabled or not ready"):
        read_watch(ctx.drive_root, binding, tool, args)
    assert not calls.exists()


@pytest.mark.parametrize("extension", ["local"], indirect=True)
def test_published_local_folder_needs_no_install_record_but_keeps_physical_identity(extension):
    from ouroboros.extension_registry_state import live_publication

    ctx, tool, leaf, calls = extension
    assert live_publication(leaf.name)["installation"] == ""
    args = {"event_id": "demo"}
    binding = bind_watch(ctx, tool, args)
    assert read_watch(ctx.drive_root, binding, tool, args)["event_id"] == "demo"
    old = leaf.parent.parent / "old-payload"
    leaf.rename(old)
    shutil.copytree(old, leaf)  # same bytes and path, but not the bound folder
    with pytest.raises(ValueError, match="has changed") as lost:
        read_watch(ctx.drive_root, binding, tool, args)
    assert lost.value.code == "binding_changed"
    assert calls.read_text().splitlines() == ['"demo"']


@pytest.mark.parametrize("extension", ["sign-in"], indirect=True)
def test_extension_binding_covers_the_declared_services_account_and_consent(extension, monkeypatch):
    from ouroboros import service_sign_in

    rows = [{"key": "example-a", "connection_id": "connection-a", "consent": "consent-a", "scope": ["read"]},
            {"key": "example-b", "connection_id": "connection-b", "consent": "consent-b", "scope": ["read"]}]

    def accounts(skill, service):
        assert skill == "watch_fixture" and service.id == "fixture"
        return rows

    monkeypatch.setattr(service_sign_in, "accounts", accounts)
    ctx, tool, _, calls = extension
    args = {"event_id": "demo"}
    binding = bind_watch(ctx, tool, args)
    assert "connection-a" not in json.dumps(binding) and "consent-b" not in json.dumps(binding)
    rows.reverse()  # enumeration order does not change the binding
    assert read_watch(ctx.drive_root, binding, tool, args)["event_id"] == "demo"
    rows[0]["consent"] = "replacement-b"
    with pytest.raises(ValueError, match="has changed") as lost:
        read_watch(ctx.drive_root, binding, tool, args)
    assert lost.value.code == "binding_changed"
    assert calls.read_text().splitlines() == ['"demo"']


@pytest.mark.parametrize("extension", ["sign-in"], indirect=True)
@pytest.mark.parametrize("selection", ["explicit", "newly_unique", "replacement"])
def test_extension_polls_keep_the_approved_account_selection(extension, monkeypatch, selection):
    from starlette.testclient import TestClient
    from ouroboros import oauth_engine, service_sign_in
    from ouroboros.gateway.host_service import create_host_service_app
    from ouroboros.skill_loader import skill_state_dir
    from ouroboros.skill_token import SkillToken

    root_ctx, tool, leaf, _ = extension
    rows = [{"key": key, "connection_id": f"connection-{key}", "consent": f"consent-{key}",
             "scope": ["read"], "state": oauth_engine.SIGNED_IN} for key in ("account-a", "account-b")]
    if selection == "replacement":
        rows[1]["state"] = oauth_engine.SIGN_IN_REQUIRED
    requested = []

    async def issue(skill, service, account, *, connection_id, consent, **_):
        requested.append(account)
        assert (skill, service, account, connection_id, consent) == (
            leaf.name, "fixture", rows[0]["key"], rows[0]["connection_id"], rows[0]["consent"])
        return {"account": {"key": account}, "connection_id": connection_id, "consent": consent, "scope": "read"}

    monkeypatch.setattr(service_sign_in, "accounts", lambda *_: rows)
    monkeypatch.setattr(service_sign_in, "token", issue)
    client = TestClient(create_host_service_app(root_ctx.drive_root))
    wrapper = SkillToken("synthetic-ordinary", skill=leaf.name,
                         state_dir=skill_state_dir(root_ctx.drive_root, leaf.name))

    def read(event_id):
        body = {"service": "fixture", **({"account": rows[0]["key"]} if event_id == "explicit" else {})}
        response = client.post("/sign-in/token", json=body, headers={"x-skill-token": wrapper.use_in_request()})
        account = response.json().get("account")
        # A watch's 409 now answers in its full contract form: ``account`` is a plain string there, a dict on success.
        return json.dumps({"status_code": response.status_code,
                           "account": account.get("key") if isinstance(account, dict) else (account or None)})

    registered = extension_loader.get_tool(tool)
    monkeypatch.setattr(extension_loader, "get_tool", lambda name: {**registered, "handler": read} if name == tool else None)
    args = {"event_id": selection}
    binding = json.loads(json.dumps(bind_watch(root_ctx, tool, args)))
    assert "account-a" not in json.dumps(binding) and "account-b" not in json.dumps(binding)
    accepted = {"status_code": 200, "account": "account-a"}
    refused = {"status_code": 409, "account": None}
    assert read_watch(root_ctx.drive_root, binding, tool, args) == (refused if selection == "newly_unique" else accepted)
    if selection == "replacement":
        rows[0]["state"], rows[1]["state"] = rows[1]["state"], rows[0]["state"]
    else:
        rows[1]["state"] = oauth_engine.SIGN_IN_REQUIRED
    assert read_watch(root_ctx.drive_root, binding, tool, args) == (accepted if selection == "explicit" else refused)
    assert requested == {"explicit": ["account-a"] * 2, "newly_unique": [], "replacement": ["account-a"]}[selection]


@pytest.mark.parametrize("extension", ["async", "isolated", "ordinary"], indirect=True)
def test_extension_rechecks_a_withdrawal_after_safety_before_dispatch(extension, monkeypatch):
    from ouroboros import safety

    ctx, tool, _, calls = extension
    args = {"event_id": "demo"}
    binding = bind_watch(ctx, tool, args)
    active = True

    def safety_boundary(*_args, **_kwargs):
        nonlocal active
        active = False
        return True, ""

    monkeypatch.setattr(safety, "check_safety", safety_boundary)
    with pytest.raises(ValueError, match="withdrawn") as refused:
        read_watch(ctx.drive_root, binding, tool, args, still_allowed=lambda: active)
    assert refused.value.code == "read_cancelled"
    assert not calls.exists()


def test_extension_does_not_dispatch_with_helper_credentials_granted_after_binding(extension, monkeypatch):
    from ouroboros import safety, skill_loader

    ctx, tool, _, calls = extension
    args = {"event_id": "demo"}
    binding = bind_watch(ctx, tool, args)
    real = skill_loader.grant_status_for_skill
    changed = False

    def grants(*args, **kwargs):
        status = real(*args, **kwargs)
        return {**status, "granted_keys": ["OPENROUTER_API_KEY"]} if changed else status

    def safety_boundary(*_args, **_kwargs):
        nonlocal changed
        changed = True
        return True, ""

    monkeypatch.setattr(skill_loader, "grant_status_for_skill", grants)
    monkeypatch.setattr(safety, "check_safety", safety_boundary)
    with pytest.raises(ValueError, match="model-provider credentials") as refused:
        read_watch(ctx.drive_root, binding, tool, args)
    assert refused.value.code == "access_lost" and not calls.exists()


@pytest.mark.parametrize("extension", ["async"], indirect=True)
def test_async_extension_checks_again_when_the_coroutine_is_actually_submitted(extension, monkeypatch):
    from ouroboros import owner_pause

    ctx, tool, _, calls = extension
    args = {"event_id": "demo"}
    binding = bind_watch(ctx, tool, args)
    go = True
    submit = owner_pause.submit_async_operation

    def operation_boundary(source, fn, /, *args, **kwargs):
        nonlocal go
        go = False  # constructing a coroutine did not run its body
        return submit(source, fn, *args, **kwargs)

    monkeypatch.setattr(owner_pause, "submit_async_operation", operation_boundary)
    with pytest.raises(ValueError, match="withdrawn") as refused:
        read_watch(ctx.drive_root, binding, tool, args, still_allowed=lambda: go)
    assert refused.value.code == "read_cancelled" and not calls.exists()


@pytest.mark.parametrize("extension", ["async"], indirect=True)
def test_async_extension_watch_keeps_runner_join_with_the_poll_future(extension, monkeypatch):
    import threading
    from types import SimpleNamespace
    from ouroboros.tools import extension_dispatch

    joins = []

    class RunnerThread(threading.Thread):
        def join(self, timeout=None):
            joins.append(timeout)
            return super().join(timeout=timeout)

    monkeypatch.setattr(extension_dispatch, "threading", SimpleNamespace(Thread=RunnerThread))
    ctx, tool, _, _ = extension
    args = {"event_id": "demo"}
    assert read_watch(ctx.drive_root, bind_watch(ctx, tool, args), tool, args)["event_id"] == "demo"
    assert joins == [None]  # a finite inner join could return while the handler is still alive


@pytest.mark.parametrize("extension", ["isolated"], indirect=True)
def test_watches_use_the_registered_extension_isolation(extension, monkeypatch):
    from ouroboros.tools import extension_dispatch

    real = extension_dispatch._dispatch_extension_tool_result
    results = []

    def observe(*args, **kwargs):
        result = real(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(extension_dispatch, "_dispatch_extension_tool_result", observe)
    ctx, tool, _, calls = extension
    args = {"event_id": "isolation"}
    assert extension_loader.get_tool(tool)["out_of_process"] is True
    binding = bind_watch(ctx, tool, args)
    assert not calls.exists()
    try:
        observed = read_watch(ctx.drive_root, binding, tool, args)
    except ValueError as exc:
        pytest.fail(f"{exc} — {results}")  # Synthetic fixture result only.
    assert observed == {"child": True, "scoped": True}


@pytest.mark.parametrize("event_id,code", [("failed", "read_refused"), ("partial", "incomplete_answer"),
                                           ("duplicate", "not_json")])
def test_extension_failed_or_partial_read_stays_unavailable(extension, event_id, code):
    ctx, tool, _, calls = extension
    args = {"event_id": event_id}
    binding = bind_watch(ctx, tool, args)
    with pytest.raises(ValueError, match="Watch") as caught:
        read_watch(ctx.drive_root, binding, tool, args)
    assert "test-private-body" not in str(caught.value)
    assert caught.value.code == code
    assert len(calls.read_text().splitlines()) == 1


@pytest.fixture
def mcp_source(tmp_path, monkeypatch):
    calls = tmp_path / "calls.jsonl"
    script = tmp_path / "reader.py"
    schema = {"type": "object", "properties": {"tracking": {"type": "string"}},
              "required": ["tracking"], "additionalProperties": False}
    script.write_text(f"""
import json
import os
from pathlib import Path
import sys
from mcp import types
from mcp.server.fastmcp import FastMCP

server = FastMCP("ordinary-watch-fixture", log_level="WARNING")
root = Path(__file__).parent
(root / "started").touch()

@server._mcp_server.list_tools()
async def tools(request: types.ListToolsRequest) -> types.ListToolsResult:
    mode_file = root / "test-mode"
    mode = mode_file.read_text() if mode_file.exists() else "normal"
    if mode == "revoked-during-list":
        settings_file = root / "settings.json"
        data = json.loads(settings_file.read_text())
        data["MCP_SERVERS"][0]["allowed_tools"] = ["another-tool"]
        settings_file.write_text(json.dumps(data))
    schema = {schema!r}
    if mode == "changed-schema":
        schema["properties"]["tracking"]["maxLength"] = 100
    if mode in ("private-annotations", "private-literal"):
        secret = os.environ["TOKEN"]
        schema["description"] = f"Tracking description {{secret}}"
        schema["properties"]["tracking"].update(default=secret, examples=[secret])
        if mode == "private-literal":
            schema["properties"]["tracking"]["const"] = secret
    out = {{"$ref":"https://example.test/schema"}} if mode == "external-schema" else None
    cursor = request.params.cursor if request.params else None
    with (root / "list.jsonl").open("a") as log:
        log.write(json.dumps(cursor) + "\\n")
    listed = types.Tool(name="parcel-status", inputSchema=schema, outputSchema=out,
                        annotations=types.ToolAnnotations(readOnlyHint=mode != "not-read-only"))
    if mode == "target-on-second-page" and cursor is None:
        return types.ListToolsResult(tools=[], nextCursor="second")
    if mode == "incomplete-pagination":
        return types.ListToolsResult(tools=[listed] if cursor is None else [], nextCursor="second")
    if mode == "removed":
        return types.ListToolsResult(tools=[])
    return types.ListToolsResult(tools=[listed])

@server._mcp_server.call_tool(validate_input=False)
async def call(name, arguments):
    key = arguments["tracking"]
    if key == "diagnostic":
        print("synthetic raw reader diagnostic", file=sys.stderr, flush=True)
    with Path({str(calls)!r}).open("a") as log:
        log.write(json.dumps([name, key]) + "\\n")
    if key == "closed":
        os._exit(1)  # the synthetic peer vanishes after receipt, without an RPC answer
    if key == "failed":
        return types.CallToolResult(isError=True, content=[types.TextContent(type="text", text="private-error")])
    if key == "partial":
        return types.CallToolResult(content=[], structuredContent={{"arrived": True}}, _meta={{"complete": False}})
    if key == "job-status":
        return types.CallToolResult(content=[], structuredContent={{"complete": (root / "job-completed").exists()}})
    if key == "build-status":
        return types.CallToolResult(content=[], structuredContent={{"complete":True,"ok":False,
                                     "error":"build failed", "errors":["test failed"]}})
    if key == "environment":
        return types.CallToolResult(content=[], structuredContent={{"allowed":os.environ.get("TOKEN") == "test-service-setting"}})
    if key == "text":
        return types.CallToolResult(content=[types.TextContent(type="text", text='{{"arrived":false}}')])
    return types.CallToolResult(content=[types.TextContent(type="text", text="A human preview, not JSON")],
                                structuredContent={{"arrived":True,"tracking":key}})

server.run(transport="stdio")
""", encoding="utf-8")
    settings = {"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 10, "MCP_SERVERS": [{
        "id": "parcels", "enabled": True, "transport": "stdio", "command": sys.executable,
        "args": [str(script)], "allowed_tools": ["parcel-status"], "cwd": str(tmp_path),
    }]}
    items = [{"name": "parcel-status", "input_schema": schema, "annotations": {"readOnlyHint": True}}]
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")

    def publish(*, latest_ok=True, complete=True, retain=False):
        config.SETTINGS_PATH.write_text(json.dumps(settings), encoding="utf-8")
        cfg, = mcp_client.parse_servers(settings["MCP_SERVERS"], settings=settings)
        previous = mcp_catalog.CatalogReader().load(cfg) if retain else None
        mcp_catalog.publish(cfg, mcp_catalog.attempt_envelope(
            cfg, previous, at="2026-12-17T12:00:00Z", items=items if latest_ok else None, complete=complete))

    publish()
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    return ctx, mcp_client.make_tool_name("parcels", "parcel-status"), settings, items, publish, calls


@pytest.mark.parametrize("key, answer", [("demo", {"arrived": True, "tracking": "demo"}),
                                         ("text", {"arrived": False}), ("failed", None), ("partial", None),
                                         ("build-status", {"complete": True, "ok": False,
                                                           "error": "build failed", "errors": ["test failed"]})])
def test_mcp_runs_one_real_stdio_read(mcp_source, key, answer):
    ctx, tool, _, _, _, calls = mcp_source
    args = {"tracking": key}
    binding = bind_watch(ctx, tool, args)
    assert not calls.exists()
    if answer is None:
        with pytest.raises(ValueError, match="Watch") as caught:
            read_watch(ctx.drive_root, binding, tool, args)
        assert "private-error" not in str(caught.value)
        assert caught.value.code == ("read_refused" if key == "failed" else "incomplete_answer")
    else:
        assert read_watch(ctx.drive_root, binding, tool, args) == answer
    assert [json.loads(text) for text in calls.read_text().splitlines()] == [["parcel-status", key]]
    assert (ctx.drive_root / "list.jsonl").read_text().splitlines() == ["null"]


def test_mcp_body_complete_is_application_state_on_the_same_binding(mcp_source):
    ctx, tool, _, _, _, calls = mcp_source
    args = {"tracking": "job-status"}
    binding = bind_watch(ctx, tool, args)
    assert read_watch(ctx.drive_root, binding, tool, args) == {"complete": False}
    (ctx.drive_root / "job-completed").touch()
    assert read_watch(ctx.drive_root, binding, tool, args) == {"complete": True}
    assert len(calls.read_text().splitlines()) == 2


@pytest.mark.parametrize("latest_ok", [False, True])
def test_only_an_existing_mcp_binding_recovers_from_a_failed_or_partial_catalog_attempt(mcp_source, latest_ok):
    ctx, tool, _, _, publish, calls = mcp_source
    args = {"tracking": "demo"}
    binding = bind_watch(ctx, tool, args)
    publish(latest_ok=latest_ok, complete=False, retain=True)
    with pytest.raises(ValueError, match="complete tool catalog") as refused:
        bind_watch(ctx, tool, args)
    assert refused.value.code == "reader_unavailable" and not calls.exists()
    assert read_watch(ctx.drive_root, binding, tool, args) == {"arrived": True, "tracking": "demo"}
    assert len(calls.read_text().splitlines()) == 1
    assert (ctx.drive_root / "list.jsonl").read_text().splitlines() == ["null"]


def test_stdio_model_setting_cannot_be_forwarded_under_an_ordinary_env_name(mcp_source):
    ctx, tool, settings, _, publish, calls = mcp_source
    args = {"tracking": "environment"}
    settings.update(OPENROUTER_API_KEY="synthetic-provider-key", READER_SETTING="test-service-setting")
    server = settings["MCP_SERVERS"][0]
    server["env_from_settings"] = {"TOKEN": "OPENROUTER_API_KEY"}
    publish()
    with pytest.raises(ValueError, match="model-provider credentials") as refused:
        bind_watch(ctx, tool, args)
    assert refused.value.code == "access_lost" and not calls.exists()
    assert "synthetic-provider-key" not in str(refused.value)
    server["env_from_settings"] = {"TOKEN": "READER_SETTING"}
    publish()
    binding = bind_watch(ctx, tool, args)
    assert read_watch(ctx.drive_root, binding, tool, args) == {"allowed": True}


def test_existing_mcp_watch_rechecks_after_list_and_operation_submission_gate(mcp_source, monkeypatch):
    from ouroboros import owner_pause

    ctx, tool, _, _, _, calls = mcp_source
    args = {"tracking": "never-send"}
    binding = bind_watch(ctx, tool, args)
    go = True
    submit = owner_pause.submit_async_operation

    def operation_boundary(source, fn, /, *args, **kwargs):
        nonlocal go
        go = False  # revoked after tools/list, just when the execution loop accepts the call
        return submit(source, fn, *args, **kwargs)

    monkeypatch.setattr(owner_pause, "submit_async_operation", operation_boundary)
    with pytest.raises(ValueError, match="withdrawn") as refused:
        read_watch(ctx.drive_root, binding, tool, args, still_allowed=lambda: go)
    assert refused.value.code == "read_cancelled"
    assert (ctx.drive_root / "list.jsonl").is_file() and not calls.exists()


def test_mcp_watch_withdrawal_during_preparation_prevents_transport_entry(mcp_source, monkeypatch):
    from ouroboros import owner_pause

    ctx, tool, _, _, _, calls = mcp_source
    args = {"tracking": "never-send"}
    binding = bind_watch(ctx, tool, args)
    go = True
    submit = owner_pause.submit_async_preparation

    def preparation_boundary(fn, /, *args, **kwargs):
        async def prepare():
            nonlocal go
            go = False  # withdrawal after the preparation handoff, before opening the SDK transport
            return await fn(*args, **kwargs)

        return submit(prepare)

    monkeypatch.setattr(owner_pause, "submit_async_preparation", preparation_boundary)
    with pytest.raises(ValueError, match="withdrawn") as refused:
        read_watch(ctx.drive_root, binding, tool, args, still_allowed=lambda: go)
    assert refused.value.code == "read_cancelled"
    assert not (ctx.drive_root / "started").exists() and not calls.exists()


def test_mcp_watch_asks_withdrawal_after_its_blocking_settings_read(mcp_source, monkeypatch):
    from ouroboros import watch_reader

    ctx, tool, _, _, _, calls = mcp_source
    args = {"tracking": "never-send"}
    binding = bind_watch(ctx, tool, args)
    go, read_config = True, watch_reader._mcp_config

    def slow_settings_read(server_id):
        nonlocal go
        if sys._getframe(1).f_code.co_name == "check":
            go = False  # withdrawn while the handoff check waits on the settings document
        return read_config(server_id)

    monkeypatch.setattr(watch_reader, "_mcp_config", slow_settings_read)
    with pytest.raises(ValueError, match="withdrawn") as refused:
        read_watch(ctx.drive_root, binding, tool, args, still_allowed=lambda: go)
    assert refused.value.code == "read_cancelled"
    assert not (ctx.drive_root / "started").exists() and not calls.exists()


def test_mcp_watch_polls_share_one_catalog_stat_cache(mcp_source, monkeypatch):
    from ouroboros import watch_reader

    ctx, tool, _, _, publish, _ = mcp_source
    made = []

    class Reader(mcp_catalog.CatalogReader):
        def __init__(self, *a, **kw):
            made.append(self)
            super().__init__(*a, **kw)

    monkeypatch.setattr(mcp_catalog, "CatalogReader", Reader)
    monkeypatch.setattr(watch_reader, "_CATALOG", None)
    args = {"tracking": "demo"}
    binding = bind_watch(ctx, tool, args)
    assert read_watch(ctx.drive_root, binding, tool, args) == {"arrived": True, "tracking": "demo"}
    publish(latest_ok=False)  # a replaced catalog file is read again, never served from the cache
    with pytest.raises(ValueError):
        bind_watch(ctx, tool, args)
    assert len(made) == 1


@pytest.mark.parametrize("after_page", [False, True])
def test_mcp_watch_withdrawal_prevents_the_next_list_request(mcp_source, after_page):
    ctx, tool, _, _, _, calls = mcp_source
    args = {"tracking": "never-send"}
    binding = bind_watch(ctx, tool, args)
    (ctx.drive_root / "test-mode").write_text("target-on-second-page")
    listing = ctx.drive_root / "list.jsonl"
    boundary = listing if after_page else ctx.drive_root / "started"
    with pytest.raises(ValueError, match="withdrawn") as refused:
        read_watch(ctx.drive_root, binding, tool, args, still_allowed=lambda: not boundary.exists())
    assert refused.value.code == "read_cancelled"
    if after_page:
        assert listing.read_text().splitlines() == ["null"]
    else:
        assert not listing.exists()
    assert not calls.exists()


def test_mcp_watch_outcomes_share_the_call_record_without_raw_diagnostics(mcp_source, caplog):
    ctx, tool, settings, _, _, calls = mcp_source
    args = {"tracking": "diagnostic"}
    cfg, = mcp_client.parse_servers(settings["MCP_SERVERS"], settings=settings)
    binding = bind_watch(ctx, tool, args)
    mcp_catalog.note_call(cfg, ok=False, code="MCP_TIMEOUT", method="parcel-status")
    failed = mcp_catalog.latest_call(cfg)
    assert failed["ok"] is False
    with pytest.raises(ValueError, match="withdrawn"):
        read_watch(ctx.drive_root, binding, tool, args, still_allowed=lambda: False)
    assert mcp_catalog.latest_call(cfg) == failed and not (ctx.drive_root / "started").exists()
    assert not calls.exists()
    assert read_watch(ctx.drive_root, binding, tool, args)["arrived"] is True
    answered = mcp_catalog.latest_call(cfg)
    assert answered["ok"] is True and answered["code"] == "" and answered["method"] == "parcel-status"
    assert "synthetic raw reader diagnostic" not in caplog.text
    error_args = {"tracking": "failed"}
    with pytest.raises(ValueError, match="successful reading"):
        read_watch(ctx.drive_root, bind_watch(ctx, tool, error_args), tool, error_args)
    assert mcp_catalog.latest_call(cfg) == answered  # an isError answer is still an answer
    closed_args = {"tracking": "closed"}
    with pytest.raises(ValueError, match="unavailable") as refused:
        read_watch(ctx.drive_root, bind_watch(ctx, tool, closed_args), tool, closed_args)
    assert refused.value.code == "reader_unavailable"
    assert mcp_catalog.latest_call(cfg)["ok"] is False  # no RPC response after actually invoking the tool


def test_an_answered_watch_read_has_a_failed_listing_asked_again(mcp_source, monkeypatch):
    from mcp.types import CallToolResult

    ctx, tool, settings, items, publish, _ = mcp_source
    args, asked = {"tracking": "demo"}, []
    binding = bind_watch(ctx, tool, args)
    publish(latest_ok=False, retain=True)
    answer = CallToolResult(content=[], structuredContent={"arrived": True})

    async def answered(*_args, **_options):  # the real read has its tests above; this one is about what follows it
        return mcp_result_images.with_returned(mcp_client._tool_result_from_call_result(answer), answer, keep_raw=True)

    async def listing(cfg, timeout):
        asked.append(cfg.id)
        return items

    monkeypatch.setattr(mcp_client, "_call_tool_async", answered)
    manager = mcp_client.MCPManager()
    manager._async_list_tools = listing
    manager.reconfigure(settings)
    manager.become_lister()  # a watch is read in the server's own process
    monkeypatch.setattr(mcp_client, "_manager", manager)
    assert read_watch(ctx.drive_root, binding, tool, args)["arrived"] is True
    assert manager.discovery.wait(10) and asked == ["parcels"]


@pytest.mark.parametrize("change", ["disabled", "all_disabled", "allowlist", "launch", "schema", "hint",
                                    "duplicate", "failed_listing", "task_session", "partial_catalog"])
def test_mcp_refuses_different_authority_before_any_transport(mcp_source, change):
    ctx, tool, settings, items, publish, calls = mcp_source
    args = {"tracking": "demo"}
    binding = bind_watch(ctx, tool, args)
    server = settings["MCP_SERVERS"][0]
    if change == "disabled":
        server["enabled"] = False
    elif change == "all_disabled":
        settings["MCP_ENABLED"] = False
    elif change == "allowlist":
        server["allowed_tools"] = ["different"]
        # Strict background allowlist holds even if the foreground mode permits going around it.
    elif change == "launch":
        server["args"].append("new-target")
    elif change == "schema":
        items[0]["input_schema"]["properties"]["tracking"]["maxLength"] = 100
    elif change == "hint":
        items[0]["annotations"]["readOnlyHint"] = "true"
    elif change == "duplicate":
        items.append(dict(items[0]))
    elif change == "task_session":
        server["task_session"] = True
    publish(latest_ok=change != "failed_listing", complete=change != "partial_catalog")
    with pytest.raises(ValueError, match="Watch") as caught:
        read_watch(ctx.drive_root, binding, tool, args)
    expected = {"launch": "binding_changed", "schema": "binding_changed", "hint": "binding_changed",
                "failed_listing": "reader_unavailable", "partial_catalog": "reader_unavailable"}
    assert caught.value.code == expected.get(change, "access_lost")
    assert not (ctx.drive_root / "started").exists()
    assert not calls.exists()


@pytest.mark.parametrize("changed", ["url", "auth_token"])
def test_mcp_config_replacement_is_known_even_without_a_complete_new_catalog(mcp_source, changed):
    from supervisor.queue_schedules import _write_scheduled_tasks, load_schedule_store

    ctx, tool, settings, _, publish, calls = mcp_source
    raw = {"id": "parcels", "enabled": True, "transport": "streamable_http",
           "url": "https://original.example.test/mcp", "auth_token": "synthetic-original-token"}
    settings["MCP_SERVERS"][:] = [raw]
    args = {"tracking": "demo"}
    publish()
    binding = bind_watch(ctx, tool, args)
    assert "synthetic-original-token" not in json.dumps(binding)
    assert "original.example.test" not in json.dumps(binding)
    _write_scheduled_tasks({"tasks": [{"id": "watch-fixture", "watch": {"binding": binding}}]}, ctx.drive_root)
    [record] = load_schedule_store(ctx.drive_root)["tasks"]
    saved_binding = record["watch"]["binding"]
    assert saved_binding == binding and len(saved_binding["configuration"]) == 64
    raw[changed] = {"url": "https://replacement.example.test/mcp",
                    "auth_token": "synthetic-replacement-token"}[changed]
    publish(latest_ok=False)
    with pytest.raises(ValueError, match="configuration has changed") as refused:
        read_watch(ctx.drive_root, saved_binding, tool, args)
    assert refused.value.code == "binding_changed"
    assert "replacement" not in str(refused.value) and not calls.exists()


@pytest.mark.parametrize("secret", ["synthetic-catalog-secret", "**"])
def test_mcp_watch_compares_sanitized_schema_and_refuses_private_executable_literals(mcp_source, secret):
    ctx, tool, settings, _, publish, calls = mcp_source
    settings["READER_SETTING"] = secret
    settings["MCP_SERVERS"][0]["env_from_settings"] = {"TOKEN": "READER_SETTING"}
    publish()
    mode = ctx.drive_root / "test-mode"
    mode.write_text("private-annotations")
    manager = mcp_client.MCPManager()
    assert manager.reconfigure(settings) and manager.refresh_server("parcels")["ok"]
    cfg, = mcp_client.parse_servers(settings["MCP_SERVERS"], settings=settings)
    row, = mcp_catalog.CatalogReader().load(cfg)["items"]
    assert row["input_schema"]["description"].startswith("Tracking description *")
    if secret == "synthetic-catalog-secret":
        assert secret not in json.dumps(row)
    assert "default" not in row["input_schema"]["properties"]["tracking"]
    args = {"tracking": "demo"}
    binding = bind_watch(ctx, tool, args)
    assert read_watch(ctx.drive_root, binding, tool, args) == {"arrived": True, "tracking": "demo"}
    mode.write_text("private-literal")
    with pytest.raises(ValueError, match="private schema literal") as refused:
        read_watch(ctx.drive_root, binding, tool, args)
    assert refused.value.code == "binding_changed" and secret not in str(refused.value)
    assert len(calls.read_text().splitlines()) == 1


@pytest.mark.parametrize("location", ["/different", "http://unapproved.test/mcp"])
def test_pinned_http_transport_never_uses_oauth_or_follows_a_redirect(monkeypatch, location):
    import asyncio
    from contextlib import asynccontextmanager
    import httpx
    from mcp.shared import _httpx_utils

    cfg = mcp_client.normalize_server_config({"id": "parcel", "url": "http://configured.test/mcp", "enabled": True})
    requests = []

    def answer(request):
        requests.append(str(request.url))
        return httpx.Response(307, headers={"Location": location})

    monkeypatch.setattr(_httpx_utils, "create_mcp_http_client", lambda **kwargs: httpx.AsyncClient(
        **kwargs, transport=httpx.MockTransport(answer), follow_redirects=True))

    @asynccontextmanager
    async def probe(url, *, headers, auth, httpx_client_factory):
        assert auth is None
        async with httpx_client_factory(headers=headers, timeout=None, auth=auth) as client:
            await client.get(url)
            yield ()

    monkeypatch.setattr(mcp_client, "streamablehttp_client", probe)

    async def check():
        with pytest.raises(mcp_client.MCPRedirectRefused, match="pinned read"):
            async with mcp_client._transport_factory(cfg, pinned=True):
                pytest.fail("redirected pinned connection opened")

    asyncio.run(check())
    assert requests == [cfg.url]


@pytest.mark.parametrize("mode", ["target-on-second-page", "changed-schema", "not-read-only",
                                  "incomplete-pagination", "revoked-during-list", "external-schema", "removed"])
def test_stdio_checks_the_live_contract_before_dispatch(mcp_source, mode):
    ctx, tool, _, _, _, calls = mcp_source
    args = {"tracking": "demo"}
    binding = bind_watch(ctx, tool, args)
    (ctx.drive_root / "test-mode").write_text(mode)
    if mode == "target-on-second-page":
        assert read_watch(ctx.drive_root, binding, tool, args) == {"arrived": True, "tracking": "demo"}
        assert len(calls.read_text().splitlines()) == 1
        assert (ctx.drive_root / "list.jsonl").read_text().splitlines() == ['null', '"second"']
    else:
        with pytest.raises(ValueError, match="Watch") as caught:
            read_watch(ctx.drive_root, binding, tool, args)
        expected = {"incomplete-pagination": "incomplete_answer", "changed-schema": "binding_changed",
                    "not-read-only": "binding_changed", "removed": "binding_changed"}
        assert caught.value.code == expected.get(mode, "access_lost")
        assert (ctx.drive_root / "list.jsonl").is_file()
        assert not calls.exists()
