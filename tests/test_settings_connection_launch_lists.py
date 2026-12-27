"""Settings HTTP, persisted bytes, and runtime readers of the two launch-backed lists (#5044)."""

import json

import pytest

from tests.test_settings_partial_save import APP, KEY_A, KEY_B, _client, _in_force, _save, _stored
from tests.test_settings_partial_save import document as document, isolated_settings as isolated_settings

API, MCP = "OUROBOROS_CONNECTIONS", "MCP_SERVERS"


def _api(secret, *, name="team", enabled=True):
    return {"kind": "openrouter", "name": name, "enabled": enabled, "api_key": secret}


def _api_binding(secret):
    return {**_api(secret), "kind": "openai-compatible", "base_url": "https://routes.example.invalid/api/v1"}


def _mcp(secret, *, ident="alpha", enabled=False):
    return {"id": ident, "name": "Fixture", "enabled": enabled, "transport": "streamable_http",
            "url": "https://tools.example.invalid/mcp", "auth_token": secret, "headers": {"X-Fixture": secret}}


def _read(client):
    response = client.get("/api/settings")
    assert response.status_code == 200
    view = response.json()
    assert KEY_A not in response.text and KEY_B not in response.text
    return view


def _posted(key, view, rows):
    return {key: rows, "if_unchanged": {key: view["_meta"]["tokens"][key]}}


def _saved(client, body):
    response = _save(client, body)
    assert response.status_code == 200, response.text
    assert KEY_A not in response.text and KEY_B not in response.text
    return response.json()


def _main_control(client, name):
    from starlette.routing import Route

    from ouroboros.gateway.owner_effort import api_owner_subagents_mode
    from ouroboros.gateway.settings import api_owner_context_mode

    handler, mode = {"context": (api_owner_context_mode, "low"),
                     "subagents": (api_owner_subagents_mode, "swarm")}[name]
    path = f"/api/owner/{name}-mode"
    client.app.routes.append(Route(path, handler, methods=["POST"]))
    response = client.post(path, json={"mode": mode}, headers=APP)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("writer", ["context", "subagents", "generic", "exact"])
def test_unrelated_owner_writes_keep_both_layers_and_local_rows(writer, document, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document
    from ouroboros.settings_launch_inputs import list_layer_key

    document.write_text(json.dumps({"TOTAL_BUDGET": 100, "GITHUB_REPO": "", "_github_local_revision": "fixture"}))
    launch = {API: _api(KEY_A), MCP: _mcp(KEY_A, enabled=True)}
    for key, row in launch.items():
        monkeypatch.setenv(key, json.dumps([row]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document)
    view = _read(client)
    builtin = {"kind": "openrouter", "name": "default", "enabled": False}
    _saved(client, _posted(API, view, [*view[API], builtin]))
    view = _read(client)
    local_mcp = dict(_mcp("fixture-local", ident="local"), name="Local")
    _saved(client, _posted(MCP, view, [{**view[MCP][0], "allowed_tools": ["read"]}, local_mcp]))
    stored = _stored(document)
    keys = (API, MCP, list_layer_key(API), list_layer_key(MCP), "_github_local_revision")

    if writer == "exact":
        changes = _owner_update_settings(fields_on_saved_document({"TOTAL_BUDGET": 101}))
    elif writer == "generic":
        changes = _saved(client, {"TOTAL_BUDGET": 101})["changes"]
    else:
        response = _main_control(client, writer)
        assert response["project_id"] == ""
        changes = response.get("changes", {})  # the Main subagents switch has no receipt field

    landed = _stored(document)
    changed_key, chosen = {"context": ("OUROBOROS_CONTEXT_MODE", "low"), "subagents": ("OUROBOROS_SUBAGENTS_MODE", "swarm"),
                           "generic": ("TOTAL_BUDGET", 101), "exact": ("TOTAL_BUDGET", 101)}[writer]
    assert landed[changed_key] == chosen
    assert {key: landed[key] for key in keys} == {key: stored[key] for key in keys}
    assert changes is not None and not set(keys) & changes.keys()
    assert KEY_A not in document.read_text()
    renewed_api, renewed_mcp = _api(KEY_B), _mcp(KEY_B, enabled=True)
    effective = _in_force([API, MCP], {API: json.dumps([renewed_api]), MCP: json.dumps([renewed_mcp])})
    assert effective == {API: [renewed_api, builtin], MCP: [dict(renewed_mcp, allowed_tools=["read"]), local_mcp]}


def test_main_write_preserves_a_closed_list_and_does_not_pin_an_open_one(document, monkeypatch):
    from ouroboros.settings_launch_inputs import list_layer_key

    marker = list_layer_key(MCP)
    document.write_text(json.dumps({MCP: [], marker: False}))
    monkeypatch.setenv(MCP, json.dumps([_mcp(KEY_A)]))
    monkeypatch.setenv(API, json.dumps([_api(KEY_A)]))
    client = _client(monkeypatch, document)
    _main_control(client, "context")
    saved = _stored(document)
    assert saved[MCP] == [] and saved[marker] is False
    assert API not in saved and list_layer_key(API) not in saved
    view = _read(client)
    assert view[MCP] == [] and len(view[API]) == 1
    _saved(client, {"unset": [MCP], "if_unchanged": {MCP: view["_meta"]["tokens"][MCP]}})
    assert marker not in _stored(document) and MCP not in _stored(document)
    assert len(_read(client)[MCP]) == 1


def test_builtin_switch_preserves_launch_api_row_and_the_live_reader_rotates(document, monkeypatch):
    from ouroboros import config, settings_integrity as si

    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(API, json.dumps([_api(KEY_A)]))
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    view = _read(client)
    builtin = {"kind": "openrouter", "name": "default", "enabled": False}
    receipt = _saved(client, _posted(API, view, [*view[API], builtin]))
    assert set(receipt["changes"]) == {API}
    assert receipt["changes"][API]["withheld"] == "structure"
    assert _stored(document)[API] == [builtin]
    assert KEY_A not in document.read_text() and "team" not in {row["name"] for row in _stored(document)[API]}
    assert receipt["changes"][API]["token"] == _read(client)["_meta"]["tokens"][API]
    rotated = _api(KEY_B)
    assert _in_force([API], {API: json.dumps([rotated])})[API] == [rotated, builtin]
    monkeypatch.setenv(API, json.dumps([rotated]))
    assert json.loads(si.runtime_setting(API)) == [rotated, builtin]
    monkeypatch.delenv(API)
    assert json.loads(si.runtime_setting(API)) == [builtin]


def test_adding_hopscotch_keeps_a_whitespace_key_launch_row_inherited(document, monkeypatch):
    from ouroboros import config, hopscotch, settings_integrity as si

    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    launch = _api_binding(" ")
    monkeypatch.setenv(API, json.dumps([launch]))
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    view = _read(client)
    assert view[API][0]["api_key"] == "***"
    added = {**_api("fixture-hopscotch-key", name="hopscotch"), "kind": "openai-compatible",
             "profile": hopscotch.PROFILE, "base_url": hopscotch.BASE_URL}
    _saved(client, _posted(API, view, [*view[API], added]))
    assert _stored(document)[API] == [added]

    rotated = {**launch, "api_key": KEY_B}
    monkeypatch.setenv(API, json.dumps([rotated]))
    assert json.loads(si.runtime_setting(API)) == [rotated, added]
    monkeypatch.delenv(API)
    assert json.loads(si.runtime_setting(API)) == [added]

    monkeypatch.setenv(API, json.dumps([rotated]))
    view = _read(client)
    cleared = {**rotated, "api_key": ""}
    _saved(client, _posted(API, view, [dict(view[API][0], api_key=""), view[API][1]]))
    assert _stored(document)[API] == [cleared, added]
    monkeypatch.setenv(API, json.dumps([{**rotated, "api_key": KEY_A}]))
    assert json.loads(si.runtime_setting(API)) == [cleared, added]


def test_an_old_page_echoes_only_the_secret_it_saw(document, monkeypatch):
    from ouroboros.secret_masking import configured_secret_values, installation_secret_bytes

    key, real = " \r\nABCDE-old-key ", " Bonjour..."
    echo = " ABCDE..."  # the old eight characters after a single-line field drops CR/LF
    server = dict(_mcp("fixture-header"), auth_token=key)
    document.write_text(json.dumps({"OPENAI_API_KEY": key, API: [_api(key), _api(real, name="other")],
                                    MCP: [server], "MY_OLD_TOKEN": "different-value"}))
    client = _client(monkeypatch, document)
    assert b'"api_key": " Bonjour..."' in installation_secret_bytes()
    assert "Bonjour..." in configured_secret_values()
    view = _read(client)
    kept, other = view[API]
    reply = _saved(client, {"OPENAI_API_KEY": echo, API: [dict(kept, api_key=echo), dict(other, enabled=False)],
                            MCP: [dict(view[MCP][0], auth_token=echo)], "MY_NEW_TOKEN": real, "MY_OLD_TOKEN": real})
    assert reply["ignored_keys"] == dict.fromkeys(["OPENAI_API_KEY", f"{API}[0].api_key"], "POST /api/settings")
    stored = _stored(document)
    assert stored["OPENAI_API_KEY"] == stored[API][0]["api_key"] == stored[MCP][0]["auth_token"] == key
    assert stored["MY_NEW_TOKEN"] == stored["MY_OLD_TOKEN"] == stored[API][1]["api_key"] == real
    assert stored[API][1]["enabled"] is False
    reply = _saved(client, {"OPENAI_API_KEY": real, API: [_api(real)], MCP: [dict(server, auth_token=real)]})
    assert not reply.get("ignored_keys")
    stored = _stored(document)
    assert stored["OPENAI_API_KEY"] == stored[API][0]["api_key"] == real.strip()
    assert stored[MCP][0]["auth_token"] == real


@pytest.mark.parametrize("older_page", [False, True])
def test_a_launch_key_with_a_space_before_it_stays_inherited_beside_a_neighbours_edit(document, monkeypatch, older_page):
    from ouroboros import config
    from ouroboros import settings_integrity as si

    monkeypatch.setenv(si.PROJECTED_SETTINGS_ENV, "{}")
    monkeypatch.setenv(API, json.dumps([_api(f" {KEY_A}")]))
    config.apply_settings_to_env(config.load_settings())
    client = _client(monkeypatch, document, project=True)
    view = _read(client)
    assert view[API][0]["api_key"] == KEY_A[:8] + "..."
    if older_page:
        view[API][0]["api_key"] = " " + KEY_A[:7] + "..."
    added = _api("fixture-added-key", name="added")
    _saved(client, _posted(API, view, [*view[API], added]))
    assert _stored(document)[API] == [added] and KEY_A not in document.read_text()

    rotated = _api(f" {KEY_B}")
    monkeypatch.setenv(API, json.dumps([rotated]))
    assert json.loads(si.runtime_setting(API)) == [rotated, added]


@pytest.mark.parametrize("key,entry", [(API, _api), (MCP, _mcp)])
def test_a_launch_row_can_be_switched_both_ways_without_a_ghost_or_copy(key, entry, document, monkeypatch):
    from ouroboros import config

    monkeypatch.setenv(key, json.dumps([entry(KEY_A, enabled=False)]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document, project=True)
    view = _read(client)
    for enabled in (True, False):
        _saved(client, _posted(key, view, [{**view[key][0], "enabled": enabled}]))
        view = _read(client)
        assert view[key][0]["enabled"] is enabled
        assert _stored(document)[key] == []
        assert KEY_A not in document.read_text()
        assert _in_force([key], {key: json.dumps([entry(KEY_B, enabled=not enabled)])})[key] == [entry(KEY_B, enabled=enabled)]
        assert _in_force([key], {})[key] == []


@pytest.mark.parametrize("key,entry,changed", [
    (API, _api_binding, {"base_url": "https://routes.example.invalid/api/another-tenant"}),
    (MCP, _mcp, {"url": "https://tools.example.invalid/another-tenant?tenant=west"}),
])
def test_launch_enable_is_a_choice_of_that_binding_not_the_row_id(key, entry, changed, document, monkeypatch):
    from ouroboros import config

    original = {**entry(KEY_A), "enabled": False}
    monkeypatch.setenv(key, json.dumps([original]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document)
    read = _read(client)
    _saved(client, _posted(key, read, [{**read[key][0], "enabled": True}]))
    rotated = {**entry(KEY_B), "enabled": False}
    moved = {**rotated, **changed}

    def effective(*rows):
        return [row["enabled"] for row in _in_force([key], {key: json.dumps(rows)})[key]]

    assert effective(rotated) == [True]
    assert effective(moved) == [False] and effective(moved, rotated) == [False, False]
    raw = document.read_text()
    assert KEY_A not in raw and KEY_B not in raw and original.get("base_url", original.get("url")) not in raw


def test_launch_stdio_switch_does_not_follow_argv_or_cwd(document, monkeypatch):
    from ouroboros import config

    entry = {"id": "fixture", "name": "Fixture", "transport": "stdio", "command": "fixture-command",
             "args": ["fixture-script", "synthetic-private-value"], "cwd": "/a-fixture", "enabled": False}
    monkeypatch.setenv(MCP, json.dumps([entry]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document)
    view = _read(client)
    _saved(client, _posted(MCP, view, [{**view[MCP][0], "enabled": True}]))
    assert _read(client)[MCP][0]["enabled"] is True
    for change in ({"args": ["other-script"]}, {"cwd": "/another-fixture"}):
        assert _in_force([MCP], {MCP: json.dumps([{**entry, **change}])})[MCP][0]["enabled"] is False
    assert "synthetic-private-value" not in document.read_text() and "fixture-command" not in document.read_text()


def test_launch_stdio_lifetime_binds_to_the_operator_row_across_editor_saves(document, monkeypatch):
    from ouroboros import config
    from ouroboros.mcp_client import parse_servers

    row = {"id": "stdio", "name": "Fixture", "transport": "stdio", "enabled": False, "command": "fixture-program",
           "args": ["fixture-argument"], "env": {"COLOR": "fixture-env"}, "allowed_tools": ["lookup"]}
    monkeypatch.setenv(MCP, json.dumps([row]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document, project=True)

    def change(**fields):
        view = _read(client)
        receipt = _saved(client, _posted(MCP, view, [dict(view[MCP][0], **fields)]))
        assert receipt["changes"][MCP]["token"] == _read(client)["_meta"]["tokens"][MCP]
        assert _stored(document)[MCP] == []

    change(allowed_tools=[])
    change(task_session=True)
    change(enabled=True, schemas_at_start=True)  # sees an edited lifetime but must bind the original row again
    current, = parse_servers(config.load_settings()[MCP])
    assert current.task_session and current.enabled and current.schemas_at_start and current.allowed_tools == []
    for word in ("fixture-program", "fixture-argument", "fixture-env"):
        assert word not in document.read_text()
    for row_after in (dict(row, command="another-program"), dict(row, args=["another-argument"]),
                      dict(row, env={"COLOR": "another-value"})):
        fresh, = parse_servers(_in_force([MCP], {MCP: json.dumps([row_after])})[MCP])
        assert not fresh.task_session and not fresh.enabled and not fresh.schemas_at_start
        assert (fresh.command, fresh.args, fresh.env, fresh.allowed_tools) == (
            row_after["command"], row_after["args"], row_after["env"], ["lookup"])
    assert _in_force([MCP], {})[MCP] == []

    # An intentional literal replacement still writes a complete local row.
    replacement = dict(row, command="new-local-program", task_session=True)
    _saved(client, {MCP: [replacement]})
    assert _stored(document)[MCP] == [replacement]
    assert _in_force([MCP], {})[MCP] == [replacement]


@pytest.mark.parametrize("policy", [{"browser_policy": True, "command": "fixture-program"}, {"skill": "fixture-skill"}])
def test_launch_stdio_lifetime_only_edit_cannot_override_skill_or_browser_policy(policy, document, monkeypatch):
    from ouroboros import config

    row = {"id": "guarded", "name": "Fixture", "transport": "stdio", "task_session": True, "enabled": False, **policy}
    monkeypatch.setenv(MCP, json.dumps([row]))
    config.load_settings(migrate=True)
    document.write_text(json.dumps({"TOTAL_BUDGET": 20}))
    client = _client(monkeypatch, document)
    view, before = _read(client), document.read_bytes()
    refused = _save(client, _posted(MCP, view, [dict(view[MCP][0], task_session=False)]))
    assert refused.status_code == 409 and refused.json()["code"] == "launch_rows_changed"
    assert document.read_bytes() == before and _read(client)[MCP][0]["task_session"] is True


@pytest.mark.parametrize("transport", ["stdio", "streamable_http", "sse"])
@pytest.mark.parametrize("field, initial, posted, expected", [
    ("allowed_tools", " read, , find ", " lookup, , read_two ", ["lookup", "read_two"]),
    ("allowed_tools", " read, find ", [], []),
    ("schemas_at_start", " YeS ", False, False),
    ("schemas_at_start", "off", " ON ", True),
])
def test_mcp_editor_saves_only_the_chosen_launch_option(transport, field, initial, posted, expected, document, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway import settings
    from ouroboros.mcp_client import parse_servers
    from ouroboros.settings_launch_inputs import list_layer_key

    server = {"slug": "ALPHA!", "name": " Fixture ", "transport": f" {transport.upper()} ",
              "allowed_tools": " read, , find "}
    server[field] = initial
    if transport == "stdio":
        server.update(command=" private-program ", args=["private-flag"], env={"FIXTURE": "private-env"})
    else:
        server.update(url="https://tools.example.invalid/private", auth_token=KEY_A, headers={"X-Fixture": KEY_A})
    monkeypatch.setenv(MCP, json.dumps([server]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document, project=True)
    applied = []

    def observe_apply(_request, current, *_):
        applied.extend(parse_servers(current[MCP], settings=current))

    monkeypatch.setattr(settings, "_apply_settings_save_side_effects", observe_apply)
    view = _read(client)
    assert view[MCP][0]["allowed_tools"] == ["read", "find"]
    form = {"url": "", "command": "", "args": [], "headers": {}, "auth_header": "Authorization", **view[MCP][0]}
    for key in ("name", "url", "command"):
        form[key] = form[key].strip()
    form[field] = posted
    receipt = _saved(client, _posted(MCP, view, [form]))
    assert len(applied) == 1 and getattr(applied[0], field) == expected
    assert receipt["changes"][MCP]["token"] == _read(client)["_meta"]["tokens"][MCP]
    stored = _stored(document)
    assert stored[MCP] == []
    choice = stored[list_layer_key(MCP)]["choices"]["alpha"]
    assert set(choice) == {field, "binding"} and choice[field] == expected
    for private_value in (KEY_A, "private-program", "private-env", "private-flag", server.get("url", KEY_A)):
        assert private_value not in document.read_text()

    def parsed(row):
        return parse_servers(_in_force([MCP], {MCP: json.dumps([row])})[MCP])[0]

    assert getattr(parsed(server), field) == expected
    changed = (dict(server, args=["new-flag"]) if transport == "stdio" else dict(server, auth_token=KEY_B))
    projected = parsed(changed)
    if transport == "stdio":
        assert projected.args == ["new-flag"]
        if field == "allowed_tools" and expected:  # the new launch list and saved list do not overlap
            assert not projected.enabled and projected.allowed_tools == expected
        else:
            assert getattr(projected, field) == getattr(parse_servers([server])[0], field)
    else:
        assert projected.auth_token == KEY_B and getattr(projected, field) == expected


def test_mcp_rebinding_one_option_discards_preceding_bound_choices(document, monkeypatch):
    from ouroboros import config
    from ouroboros.mcp_client import parse_servers

    a = {**_mcp(KEY_A), "allowed_tools": ["read"], "schemas_at_start": False}
    b = {**a, "url": "https://tools.example.invalid/other", "auth_token": KEY_B}

    def active(row):
        return parse_servers(_in_force([MCP], {MCP: json.dumps([row])})[MCP])[0]

    monkeypatch.setenv(MCP, json.dumps([a]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document)
    view = _read(client)
    _saved(client, _posted(MCP, view, [{**view[MCP][0], "enabled": True, "allowed_tools": [], "name": "Chosen"}]))
    assert active(a).allowed_tools == [] and active(a).enabled
    stale = _read(client)

    monkeypatch.setenv(MCP, json.dumps([b]))
    wrong = _save(client, _posted(MCP, stale, [{**stale[MCP][0], "schemas_at_start": True}]))
    assert wrong.status_code == 409 and wrong.json()["code"] == "settings_changed_elsewhere"
    assert active(b).allowed_tools == ["read"] and not active(b).enabled
    view = _read(client)
    _saved(client, _posted(MCP, view, [{**view[MCP][0], "schemas_at_start": True}]))
    assert active(b).schemas_at_start and active(b).allowed_tools == ["read"] and not active(b).enabled
    assert not active(a).schemas_at_start and active(a).allowed_tools == ["read"] and not active(a).enabled
    assert active(a).name == active(b).name == "Chosen"

    monkeypatch.setenv(MCP, json.dumps([a]))
    view = _read(client)
    _saved(client, _posted(MCP, view, [{**view[MCP][0], "enabled": True}]))
    assert active(a).enabled and active(a).allowed_tools == ["read"] and not active(a).schemas_at_start
    assert not active(b).enabled and not active(b).schemas_at_start


@pytest.mark.parametrize("change", ["url", "args", "env", "key", "auth_token"])
def test_mcp_tool_ceiling_reaches_registry_after_launch_changes_and_later_save(change, document, monkeypatch):
    from ouroboros import config, mcp_client
    from ouroboros.settings_launch_inputs import launch_binding_key_path
    from tests.test_mcp_client import _FakeTransport, _settings, _wire_manager

    monkeypatch.setattr(mcp_client, "get_runtime_mode", lambda: "advanced")
    a = dict(_mcp(KEY_A, enabled=True), schemas_at_start=False)
    if change in ("args", "env"):
        a = {key: a[key] for key in ("id", "name", "enabled", "schemas_at_start")}
        a.update(transport="stdio", command="fixture-program", args=["fixture-argument"], env={"COLOR": "fixture-env"})
    b = {**a, **{"url": {"url": "https://moved.example.invalid/mcp"},
                  "args": {"args": ["fixture-new-argument"]}, "env": {"env": {"COLOR": "fixture-new-env"}},
                  "key": {}, "auth_token": {"auth_token": KEY_B}}[change]}

    def launch(row):
        monkeypatch.setenv(MCP, json.dumps([row] if row else []))

    def offered():
        manager, transport = mcp_client.MCPManager(), _FakeTransport()
        transport.list_response = [{"name": name, "description": "fixture",
                                    "input_schema": {"type": "object", "properties": {}}} for name in ("read", "add")]
        _wire_manager(manager, transport)
        manager.reconfigure(_settings(*_in_force([MCP])[MCP]))
        assert manager.refresh_server("alpha")["ok"] and not transport.call_calls
        return ({row["raw_name"] for row in manager.list_tools_for_registry()},
                manager.resolve_tool_name("mcp_alpha__add").status)

    launch(a)
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document)
    assert offered() == ({"add", "read"}, "callable")
    view = _read(client)
    _saved(client, _posted(MCP, view, [{**view[MCP][0], "allowed_tools": ["read"]}]))
    assert offered() == ({"read"}, "disallowed")
    launch(b)
    if change == "key":
        key = launch_binding_key_path(document)
        key.rename(key.with_suffix(".old-fixture"))
        assert offered() == ({"read"}, "disallowed")  # passive read, before boot recreates the comparison key
        assert not key.exists()
        config.load_settings(migrate=True)
    assert offered() == ({"read"}, "disallowed")

    # A save while the launch row is absent does not forget its restriction when it reappears.
    launch(None)
    view = _read(client)
    assert view[MCP] == []
    local = dict(_mcp("fixture-local", ident="local"), url="https://local.example.invalid/mcp")
    _saved(client, _posted(MCP, view, [local]))
    launch(b)
    view = _read(client)
    _saved(client, _posted(MCP, view, [dict(row, schemas_at_start=True) if row["id"] == "alpha" else row
                                      for row in view[MCP]]))
    assert _read(client)[MCP][0]["schemas_at_start"] is True
    assert offered() == ({"read"}, "disallowed")
    assert _stored(document)[MCP] == [local]
    for private in (KEY_A, KEY_B, "fixture-program", "fixture-new-argument", "fixture-new-env", b.get("url", KEY_A)):
        assert private not in document.read_text()


def test_rebinding_other_mcp_options_does_not_transfer_tool_authority(document, monkeypatch):
    from ouroboros import config, mcp_client
    from tests.test_mcp_client import _settings

    a = _mcp(KEY_A, enabled=True)
    b = dict(a, url="https://other.example.invalid/mcp", auth_token=KEY_B, allowed_tools=["read", "extra"])
    monkeypatch.setenv(MCP, json.dumps([a]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document)
    view = _read(client)
    _saved(client, _posted(MCP, view, [dict(view[MCP][0], allowed_tools=["read", "lookup"])]))
    monkeypatch.setenv(MCP, json.dumps([b]))
    view = _read(client)
    assert view[MCP][0]["allowed_tools"] == ["read"]
    _saved(client, _posted(MCP, view, [dict(view[MCP][0], schemas_at_start=True)]))
    expected = {"allowed_tools": ["read"], "schemas_at_start": True, "enabled": True}
    assert {key: _read(client)[MCP][0][key] for key in expected} == expected
    assert mcp_client.parse_servers(_in_force([MCP], {MCP: json.dumps([a])})[MCP])[0].allowed_tools == ["read", "lookup"]

    monkeypatch.setenv(MCP, json.dumps([dict(b, allowed_tools=["extra"])]))
    view = _read(client)
    assert view[MCP][0]["enabled"] is False  # never pass [] to the runtime as the intersection
    _saved(client, _posted(MCP, view, [dict(view[MCP][0], schemas_at_start=False)]))
    config.load_settings(migrate=True)  # a fresh boot read, not a cached result of Save
    view = _read(client)
    assert view[MCP][0]["enabled"] is False and view[MCP][0]["schemas_at_start"] is False
    manager = mcp_client.MCPManager()
    manager.reconfigure(_settings(*_in_force([MCP])[MCP]))
    assert manager.resolve_tool_name("mcp_alpha__extra").status == "server_disabled"
    assert not manager.list_tools_for_registry()
    before = document.read_bytes()
    refused = _save(client, _posted(MCP, view, [dict(view[MCP][0], enabled=True)]))
    assert refused.status_code == 409 and "choose Allowed tools" in refused.text and document.read_bytes() == before
    original = mcp_client.parse_servers(_in_force([MCP], {MCP: json.dumps([a])})[MCP])[0]
    assert original.enabled and original.allowed_tools == ["read", "lookup"]
    _saved(client, _posted(MCP, view, [dict(view[MCP][0], enabled=True, allowed_tools=["extra"])]))
    restored = mcp_client.parse_servers(_in_force([MCP])[MCP])[0]
    assert restored.enabled and restored.allowed_tools == ["extra"] and not restored.schemas_at_start


def test_mcp_add_and_remove_are_effective_for_the_server_parser_after_reload(document, monkeypatch):
    from ouroboros.mcp_client import parse_servers

    monkeypatch.setenv(MCP, json.dumps([_mcp(KEY_A)]))
    client = _client(monkeypatch, document, project=True)
    first = _read(client)
    beta = {"id": "beta", "transport": "streamable_http", "url": "https://others.example.invalid/mcp", "enabled": False}
    _saved(client, _posted(MCP, first, [*first[MCP], beta]))
    saved = _stored(document)
    assert saved[MCP] == [beta]
    assert KEY_A not in document.read_text() and _mcp(KEY_A)["url"] not in document.read_text()
    launch = {MCP: json.dumps([_mcp(KEY_B)])}
    servers = parse_servers(_in_force([MCP], launch)[MCP])
    assert [row.id for row in servers] == ["alpha", "beta"]
    assert (servers[0].auth_token, servers[0].headers["X-Fixture"]) == (KEY_B, KEY_B)
    second = _read(client)
    _saved(client, _posted(MCP, second, [row for row in second[MCP] if row["id"] != "alpha"]))
    _saved(client, {"TOTAL_BUDGET": 42})
    assert _in_force([MCP], launch)[MCP] == [beta]


@pytest.mark.parametrize("key,entry,id_field", [(API, _api, "name"), (MCP, _mcp, "id")])
@pytest.mark.parametrize("replace", [False, True])
def test_removing_local_row_does_not_tombstone_future_launch_unless_it_replaced_an_inherited_id(
        key, entry, id_field, replace, document, monkeypatch):
    from ouroboros.settings_launch_inputs import launch_row_id

    launch = entry(KEY_A)
    local = {**entry(KEY_B), id_field: launch[id_field] if replace else "local"}
    monkeypatch.setenv(key, json.dumps([launch]))
    client = _client(monkeypatch, document)
    view = _read(client)
    _saved(client, _posted(key, view, [local] if replace else [*view[key], local]))
    view = _read(client)
    _saved(client, _posted(key, view, [row for row in view[key] if launch_row_id(key, row) != launch_row_id(key, local)]))
    future = {**local, **({"api_key": "fixture-provider"} if key == API else {"auth_token": "fixture-mcp"})}
    future_launch = [future] if replace else [launch, future]
    assert _in_force([key], {key: json.dumps(future_launch)})[key] == ([] if replace else future_launch)


def test_an_ambiguous_launch_server_is_not_chosen_by_a_mask(document, monkeypatch):
    monkeypatch.setenv(MCP, json.dumps([_mcp(KEY_A), _mcp(KEY_B, ident="ALPHA!")]))
    client = _client(monkeypatch, document)
    view = _read(client)
    assert [row["id"] for row in view[MCP]] == ["alpha", "alpha"]
    response = _save(client, _posted(MCP, view, [view[MCP][0]]))
    assert response.status_code == 409 and response.json()["code"] == "MCP_ID_AMBIGUOUS_SECRET"
    assert not document.exists()


@pytest.mark.parametrize("key,saved_rows,startup", [(API, [_api(KEY_A)], [_api(KEY_B, name="hidden")]),
                                                     (MCP, [_mcp(KEY_A)], [_mcp(KEY_B, ident="hidden")])])
def test_deleting_last_legacy_row_does_not_expose_the_previously_hidden_launch_list(
        key, saved_rows, startup, document, monkeypatch):
    document.write_text(json.dumps({key: saved_rows}), encoding="utf-8")
    monkeypatch.setenv(key, json.dumps(startup))
    client = _client(monkeypatch, document, project=True)
    first = _read(client)
    assert len(first[key]) == 1 and "hidden" not in str(first[key])
    _saved(client, _posted(key, first, []))
    _saved(client, {"TOTAL_BUDGET": 42})
    assert _read(client)[key] == []
    assert _in_force([key], {key: json.dumps(startup)})[key] == []


@pytest.mark.parametrize("key,entry", [(API, _api), (MCP, _mcp)])
def test_a_stale_masked_list_cannot_save_or_imply_full_replacement(key, entry, document, monkeypatch):
    # The leading bytes of both credentials are identical: the displayed mask isn't a freshness condition.
    monkeypatch.setenv(key, json.dumps([entry(KEY_A)]))
    client = _client(monkeypatch, document)
    first = _read(client)
    rotated = KEY_A[:-1] + "b"
    monkeypatch.setenv(key, json.dumps([entry(rotated)]))
    second = client.get("/api/settings").json()
    assert first[key] == second[key]
    assert first["_meta"]["tokens"][key] != second["_meta"]["tokens"][key]
    for rows in ([], first[key]):
        response = _save(client, _posted(key, first, rows))
        assert response.status_code == 409 and response.json()["code"] == "settings_changed_elsewhere"
        assert not document.exists()
    response = _save(client, {key: second[key]})
    assert response.status_code == 409 and response.json()["code"] == "launch_rows_changed"
    assert not document.exists()


@pytest.mark.parametrize("key,entry,field", [(API, _api_binding, "base_url"), (MCP, _mcp, "url")])
@pytest.mark.parametrize("older_page", [False, True])
def test_a_moved_binding_cannot_carry_a_launch_secret_but_a_literal_full_save_can_replace_it(
        key, entry, field, document, monkeypatch, older_page):
    secret = "api_key" if key == API else "auth_token"
    row = entry(KEY_A)
    if older_page:
        row[secret] = " " + KEY_A
    monkeypatch.setenv(key, json.dumps([row]))
    client = _client(monkeypatch, document)
    address = "https://different.example.invalid/api/v1"
    view = _read(client)
    if older_page:
        view[key][0][secret] = " " + KEY_A[:7] + "..."
    rejected = _save(client, _posted(key, view, [{**view[key][0], field: address}]))
    expected = "MCP_HEADER_REENTER" if older_page and key == MCP else "launch_rows_changed"
    assert rejected.status_code == 409 and rejected.json()["code"] == expected
    assert not document.exists()
    deliberate = {**entry(KEY_B), field: address}
    _saved(client, {key: [deliberate]})
    assert _stored(document)[key] == [deliberate]
    assert _in_force([key], {key: json.dumps([entry(KEY_A)])})[key] == [deliberate]


def test_gigachat_launch_blank_password_survives_a_neighbour_save(document, monkeypatch):
    row = {"kind": "gigachat", "name": "work", "credentials": KEY_A, "password": "   "}
    monkeypatch.setenv(API, json.dumps([row]))
    client = _client(monkeypatch, document)
    view = _read(client)
    assert view[API][0]["password"] == ""
    _saved(client, _posted(API, view, [*view[API], _api(KEY_B)]))
    assert _stored(document)[API] == [_api(KEY_B)]
    renewed = dict(row, password=" padded ")
    monkeypatch.setenv(API, json.dumps([renewed]))
    view = _read(client)
    assert view[API][0]["password"] == "***set***"
    refused = _save(client, _posted(API, view, [dict(view[API][0], password=""), view[API][1]]))
    assert refused.status_code == 409 and refused.json()["code"] == "launch_rows_changed"


@pytest.mark.parametrize("verify", [True, False])
def test_gigachat_launch_tls_form_spelling_can_change_label_but_not_tls(verify, document, monkeypatch):
    row = {"kind": "gigachat", "name": "work", "credentials": KEY_A, "verify_ssl_certs": verify, "enabled": False}
    monkeypatch.setenv(API, json.dumps([row]))
    client = _client(monkeypatch, document)
    view = _read(client)
    form = dict(view[API][0], label="GigaChat at work", verify_ssl_certs=str(verify).lower())
    _saved(client, _posted(API, view, [form]))
    assert _stored(document)[API] == [] and KEY_A not in document.read_text()
    renewed = dict(row, credentials=KEY_B)
    assert _in_force([API], {API: json.dumps([renewed])})[API] == [dict(renewed, label=form["label"])]
    before, view = document.read_bytes(), _read(client)
    refused = _save(client, _posted(API, view, [dict(view[API][0], verify_ssl_certs=str(not verify).lower())]))
    assert refused.status_code == 409 and refused.json()["code"] == "launch_rows_changed"
    assert document.read_bytes() == before


def test_named_launch_label_and_consent_remain_choices_without_pinning_the_key(document, monkeypatch):
    from ouroboros import config
    from ouroboros.llm_ollama_guard import consented

    endpoint = "http://fixture.invalid/v1"
    row = {**_api(KEY_A), "kind": "openai-compatible", "base_url": endpoint}
    monkeypatch.setenv(API, json.dumps([row]))
    config.load_settings(migrate=True)
    client = _client(monkeypatch, document)
    first = _read(client)
    _saved(client, _posted(API, first, [{**first[API][0], "label": "Keep this label", "continue_unconfirmed": endpoint}]))
    second = _read(client)
    assert second[API][0]["label"] == "Keep this label"
    assert consented(endpoint, second[API][0]["continue_unconfirmed"])
    moved = {**row, "base_url": "http://fixture.invalid/other", "api_key": KEY_B}
    at_other = _in_force([API], {API: json.dumps([moved])})[API][0]
    assert at_other.get("continue_unconfirmed", "") == "" and at_other["label"] == "Keep this label"
    _saved(client, _posted(API, second, [{**second[API][0], "continue_unconfirmed": ""}]))
    fresh = _in_force([API], {API: json.dumps([{**row, "api_key": KEY_B, "continue_unconfirmed": endpoint}])})[API][0]
    assert fresh["label"] == "Keep this label" and fresh["api_key"] == KEY_B
    assert not consented(endpoint, fresh["continue_unconfirmed"])
    assert KEY_A not in document.read_text() and endpoint not in document.read_text() and _stored(document)[API] == []


def test_intentional_full_document_save_materializes_an_effective_roster(document, monkeypatch):
    from ouroboros import config
    from ouroboros.settings_launch_inputs import list_layer_key

    # Name the checker's unchanged route in the synthetic install. A full save of a new named
    # provider's inferred model is a different operation (an explicit checker change).
    document.write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": "fixture/checker",
                                    "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_RUNTIME_MODE": "advanced"}),
                        encoding="utf-8")
    config.initialize_runtime_mode_baseline("advanced")
    saved_row = _mcp("a-separately-authored-token", ident="beta")
    monkeypatch.setenv(MCP, json.dumps([_mcp(KEY_A)]))
    monkeypatch.setenv(API, json.dumps([_api(KEY_A)]))
    client = _client(monkeypatch, document)
    view = _read(client)
    _saved(client, _posted(MCP, view, [*view[MCP], saved_row]))
    assert list_layer_key(MCP) in _stored(document) and _stored(document)[MCP] == [saved_row]

    monkeypatch.setenv(MCP, json.dumps([_mcp(KEY_B)]))
    monkeypatch.setenv(API, json.dumps([_api(KEY_B)]))
    config.save_settings(config.load_settings(), allow_elevation=True)
    full = {API: [_api(KEY_B)], MCP: [_mcp(KEY_B), saved_row]}
    stored = _stored(document)
    assert all(stored[key] == rows and list_layer_key(key) not in stored for key, rows in full.items())
    assert _in_force(full, {API: json.dumps([_api(KEY_A)]), MCP: json.dumps([_mcp(KEY_A)])}) == full


def test_full_document_save_does_not_grant_authority_to_change_checker(document):
    from ouroboros import config
    from ouroboros.safety_config import SupervisorOwnerRefusal

    document.write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": "fixture/old",
                                    "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_RUNTIME_MODE": "advanced"}),
                        encoding="utf-8")
    config.initialize_runtime_mode_baseline("advanced")
    before = document.read_bytes()
    with pytest.raises(SupervisorOwnerRefusal):
        config.save_settings({**config.load_settings(), "OUROBOROS_MODEL_SAFETY": "fixture/new"}, allow_elevation=True)
    assert document.read_bytes() == before


def test_materializing_a_filtered_empty_list_drops_choices_without_reopening_launch(document, monkeypatch):
    from ouroboros import config
    from ouroboros.settings_launch_inputs import list_layer_key

    document.write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": "fixture/checker",
                                    "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_RUNTIME_MODE": "advanced"}),
                        encoding="utf-8")
    config.initialize_runtime_mode_baseline("advanced")
    monkeypatch.setenv(MCP, json.dumps([_mcp(KEY_A, enabled=True)]))
    client = _client(monkeypatch, document)
    _saved(client, _posted(MCP, _read(client), []))
    assert _stored(document)[list_layer_key(MCP)]["choices"] == {"alpha": None}
    config.save_settings(config.load_settings())
    assert _stored(document)[list_layer_key(MCP)] is False and _read(client)[MCP] == []
