"""Watch reads use the same PluginAPI as foreground extensions, with pinned authority."""

from __future__ import annotations

import contextvars
import json
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from ouroboros import config, extension_loader, safety, service_sign_in
from ouroboros.extension_registry_state import live_publication, live_skill_replacement_guard
from ouroboros.extension_plugin_api import PluginAPIImpl, _PluginAPIConfig
from ouroboros.oauth_engine import SignInRequired
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.skill_loader import SkillReviewState, find_skill, save_enabled, save_review_state, save_skill_grants
from ouroboros.skill_token import WatchDispatchRefused, WatchSignIn, watch_sign_in
from ouroboros.tools import extension_dispatch
from ouroboros.tools.extension_dispatch import _dispatch_extension_tool_result
from ouroboros.tools.tool_context import ToolContext
from ouroboros.utils import atomic_write_json
from ouroboros.watch_reader import bind_watch, read_watch
from tests._extension_loader_shared import _clear_loader_state, _write_ext_skill  # noqa: F401


@pytest.fixture
def installed(tmp_path, monkeypatch, request):
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / "data"
    settings = root / "settings.json"
    # read_watch creates its taskless context from the serving repo, not the binding caller's context.
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    root.mkdir()
    atomic_write_json(settings, {"WATCH_FIXTURE_TOKEN": "synthetic-a", "GITHUB_REPO": "synthetic/one"})
    code = '''
import json
from pathlib import Path

def register(api):
    def read(kind, rotate=False):
        if kind == "stop":
            return json.dumps(api.get_stop_state())
        key = "GITHUB_REPO" if kind == "repo" else "WATCH_FIXTURE_TOKEN"
        if rotate:
            # Deterministic synthetic owner rotation during this handler's preparation.
            settings = Path(api.get_state_dir()).parents[2] / "settings.json"
            next_settings = settings.with_suffix(".next")
            next_settings.write_text(json.dumps({**json.loads(settings.read_text()), key: "synthetic-b"}))
            next_settings.replace(settings)
        try:
            values = api.get_settings([key]) if kind != "strict" else api.get_settings_state([key])["values"]
        except ValueError:
            return json.dumps({"fixture": "caught"})
        return json.dumps({"fixture": values.get(key)})

    api.register_tool("read", read, description="Read the synthetic observation", schema={
        "type": "object", "properties": {"kind": {"type": "string"}, "rotate": {"type": "boolean"}},
        "required": ["kind"], "additionalProperties": False})
'''
    name = "watch_pipeline_candidate_activation_fixture" if request.param == "activation" else "watch_pipeline_fixture"
    # The manifest spells github_repo; the handler asks for GITHUB_REPO, which the allowlist admits in any case.
    leaf = _write_ext_skill(root / "skills" / "external", name, plugin_body=code,
                            permissions=["tool", "read_settings"], env_from_settings=["WATCH_FIXTURE_TOKEN", "github_repo"],
                            extra_frontmatter="plugin_api: '2.6'\ntools:\n- name: read\n  effect: read\n")
    if request.param == "isolated":
        (leaf / "native-marker.so").write_bytes(b"A marker only; the plugin imports no native code")
    save_enabled(root, name, True)
    loaded = find_skill(root, name)
    save_review_state(root, name, SkillReviewState(status="pass", content_hash=loaded.content_hash))
    save_skill_grants(root, name, ["WATCH_FIXTURE_TOKEN"], content_hash=loaded.content_hash,
                      requested_keys=["WATCH_FIXTURE_TOKEN"])
    assert extension_loader.load_extension(find_skill(root, name), config.load_settings, drive_root=root) is None
    ctx = ToolContext(repo_dir=repo, drive_root=root)
    tool = extension_loader.extension_surface_name(name, "read")
    assert bool(extension_loader.get_tool(tool).get("out_of_process")) == (request.param == "isolated")
    return ctx, tool


@pytest.mark.parametrize("installed", ["in_process", "isolated"], indirect=True)
def test_taskless_watch_has_the_ordinary_stop_binding(installed):
    ctx, tool = installed
    args = {"kind": "stop"}
    binding = bind_watch(ctx, tool, args)
    result = read_watch(ctx.drive_root, binding, tool, args)
    assert (result["status"], result["reason"]) == ("continue", "no_task")
    with pytest.raises(ValueError) as stopped:
        read_watch(ctx.drive_root, binding, tool, args, still_allowed=lambda: False)
    assert stopped.value.code == "read_cancelled"


@pytest.mark.parametrize("installed", ["in_process", "isolated"], indirect=True)
@pytest.mark.parametrize("kind", ["legacy", "strict"])
def test_api_never_delivers_rotated_settings_to_a_watch(installed, kind):
    ctx, tool = installed
    args = {"kind": kind, "rotate": False}
    assert read_watch(ctx.drive_root, bind_watch(ctx, tool, args), tool, args) == {"fixture": "synthetic-a"}
    args = {**args, "rotate": True}
    binding = bind_watch(ctx, tool, args)
    assert "synthetic-a" not in json.dumps(binding)
    with pytest.raises(ValueError) as changed:
        read_watch(ctx.drive_root, binding, tool, args)
    assert changed.value.code == "binding_changed"
    assert "synthetic" not in str(changed.value)
    foreground = _dispatch_extension_tool_result(ctx, tool, extension_loader.get_tool(tool), {**args, "rotate": False})
    assert foreground.code == "OK"
    assert json.loads(foreground.text) == {"fixture": "synthetic-b"}


@pytest.mark.parametrize("installed", ["in_process", "isolated"], indirect=True)
def test_watch_pins_a_declared_setting_the_api_reads_without_a_grant(installed, monkeypatch):
    ctx, tool = installed
    args, settings = {"kind": "repo"}, ctx.drive_root / "settings.json"
    monkeypatch.setenv("GITHUB_REPO", "synthetic/operator")  # the operator's own variable; the document still wins
    binding = bind_watch(ctx, tool, args)
    assert "synthetic/one" not in json.dumps(binding)
    assert read_watch(ctx.drive_root, binding, tool, args) == {"fixture": "synthetic/one"}  # unchanged: read
    atomic_write_json(settings, {"WATCH_FIXTURE_TOKEN": "synthetic-a", "GITHUB_REPO": "synthetic/two"})
    with pytest.raises(ValueError) as changed:
        read_watch(ctx.drive_root, binding, tool, args)
    assert changed.value.code == "binding_changed" and "synthetic" not in str(changed.value)
    binding = bind_watch(ctx, tool, args)
    assert read_watch(ctx.drive_root, binding, tool, args) == {"fixture": "synthetic/two"}


@pytest.mark.parametrize("installed", ["in_process", "isolated"], indirect=True)
def test_watch_refuses_a_declared_setting_saved_during_its_read(installed):
    ctx, tool = installed
    args = {"kind": "repo", "rotate": True}  # only GITHUB_REPO changes mid-read; the token stays as bound
    binding = bind_watch(ctx, tool, args)
    with pytest.raises(ValueError) as changed:
        read_watch(ctx.drive_root, binding, tool, args)
    assert changed.value.code == "binding_changed" and "synthetic" not in str(changed.value)


@pytest.mark.parametrize("installed", ["in_process", "isolated"], indirect=True)
def test_taskless_watch_reads_the_operators_only_input(installed, monkeypatch):
    ctx, tool = installed
    args, settings = {"kind": "repo"}, ctx.drive_root / "settings.json"
    atomic_write_json(settings, {"WATCH_FIXTURE_TOKEN": "synthetic-a"})  # GITHUB_REPO stays unset in the document
    monkeypatch.setenv("GITHUB_REPO", "synthetic/operator")  # the operator's variable is its only input
    binding = bind_watch(ctx, tool, args)
    assert read_watch(ctx.drive_root, binding, tool, args) == {"fixture": "synthetic/operator"}
    monkeypatch.setenv("GITHUB_REPO", "synthetic/operator-two")  # a permitted operator input changed
    with pytest.raises(ValueError) as changed:
        read_watch(ctx.drive_root, binding, tool, args)
    assert changed.value.code == "binding_changed" and "synthetic" not in str(changed.value)
    binding = bind_watch(ctx, tool, args)
    assert read_watch(ctx.drive_root, binding, tool, args) == {"fixture": "synthetic/operator-two"}


def test_registration_token_switches_only_in_its_current_watch(tmp_path):
    def api(skill):
        return PluginAPIImpl(_PluginAPIConfig(skill_name=skill, permissions=[], env_allowlist=[],
                                              state_dir=tmp_path / "state" / "skills" / skill,
                                              settings_reader=lambda: {}))

    skill = api("fixture")
    retained = skill.get_skill_token()
    other = api("other").get_skill_token()
    foreground = retained.use_in_request()
    with watch_sign_in(WatchSignIn(tmp_path, "fixture", "fixture-hash", {}, lambda: None)):
        scoped = skill.get_skill_token()
        copied = contextvars.copy_context()
        assert retained.use_in_request() == scoped.use_in_request() != foreground
        with pytest.raises(WatchDispatchRefused):
            other.use_in_request()
    with pytest.raises(WatchDispatchRefused):
        scoped.use_in_request()
    with pytest.raises(WatchDispatchRefused):
        copied.run(retained.use_in_request)
    assert retained.use_in_request() == foreground


@pytest.mark.parametrize("method,surface", [("GET", "accounts"), ("POST", "token")])
@pytest.mark.parametrize("at", ["authenticate", "response"])
def test_watch_sign_in_does_not_report_account_loss_when_verification_is_unavailable(
        tmp_path, monkeypatch, method, surface, at):
    name = "watch_sign_in_fixture"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "REPO_DIR", Path(__file__).resolve().parents[1])
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    _write_ext_skill(tmp_path / "skills" / "external", name, permissions=["tool"],
                     extra_frontmatter='plugin_api: "2.6"\ntools:\n- name: read\n  effect: read\n'
                     'sign_in: [{id: fixture, label: Fixture, issuer: "https://example.invalid", scopes: [read]}]\n',
                     plugin_body='''
import httpx
import json

def register(api):
    def read():
        response = httpx.request(METHOD, f"/sign-in/{SURFACE}",
                                 headers={"x-skill-token": api.get_skill_token().use_in_request()},
                                 json={"service": "fixture"} if METHOD == "POST" else None)
        return json.dumps({"status_code": response.status_code, "body": response.json()})

    api.register_tool("read", read, description="Read via scoped Host Service", schema={"type": "object"})
'''.replace("METHOD", repr(method)).replace("SURFACE", repr(surface)))
    save_enabled(tmp_path, name, True)
    loaded = find_skill(tmp_path, name)
    save_review_state(tmp_path, name, SkillReviewState(status="pass", content_hash=loaded.content_hash))
    assert extension_loader.load_extension(find_skill(tmp_path, name), config.load_settings, drive_root=tmp_path) is None
    host = TestClient(create_host_service_app(tmp_path))
    allowed, handling, token_calls = True, False, 0
    row = {"key": "fixture-key", "label": "Fixture", "state": "signed_in", "scope": ["read"],
           "client": {"label": "Fixture"}, "connection_id": "fixture-connection", "consent": "fixture-consent"}

    def accounts(*_):
        nonlocal allowed
        if handling and at == "response":
            allowed = False
        return [row]

    async def issue_token(*_, **__):
        nonlocal token_calls
        token_calls += 1
        return {"account": {"key": row["key"]}, "scope": "read", "connection_id": row["connection_id"],
                "consent": row["consent"], "access_token": "synthetic-bearer"}

    def local_request(method, path, **kwargs):
        nonlocal allowed, handling
        handling = True
        if at == "authenticate":
            allowed = False
        return host.request(method, path, **kwargs)

    monkeypatch.setattr(service_sign_in, "accounts", accounts)
    monkeypatch.setattr(service_sign_in, "token", issue_token)
    monkeypatch.setattr(httpx, "request", local_request)
    tool = extension_loader.extension_surface_name(name, "read")
    ctx = ToolContext(repo_dir=config.REPO_DIR, drive_root=tmp_path)
    binding = bind_watch(ctx, tool, {})
    assert read_watch(tmp_path, binding, tool, {}, still_allowed=lambda: allowed) == {
        "status_code": 503,
        "body": {"ok": False, "code": "SIGN_IN_UNAVAILABLE", "reason": "watch_verification_unavailable"},
    }
    assert token_calls == int(method == "POST" and at == "response")


@pytest.mark.parametrize("relay", ["raise", "answer"])
def test_failed_watch_read_reports_the_sign_in_loss_its_skill_was_told(tmp_path, monkeypatch, relay):
    name = "watch_sign_in_loss_fixture"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "REPO_DIR", Path(__file__).resolve().parents[1])
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    _write_ext_skill(tmp_path / "skills" / "external", name, permissions=["tool"],
                     extra_frontmatter='plugin_api: "2.6"\ntools:\n- name: read\n  effect: read\n'
                     'sign_in: [{id: fixture, label: Fixture, issuer: "https://example.invalid", scopes: [read]}]\n',
                     plugin_body='''
import httpx

def register(api):
    def read():
        response = httpx.request("POST", "/sign-in/token", json={"service": "fixture"},
                                 headers={"x-skill-token": api.get_skill_token().use_in_request()})
        if response.status_code != 200:
            if RELAY:
                return response.text  # a skill that relays the Host Service's own ok:false answer
            raise RuntimeError("synthetic skill failure")  # a skill that drops the Host Service's answer
        return "{}"

    api.register_tool("read", read, description="Read via scoped Host Service", schema={"type": "object"})
'''.replace("RELAY", "True" if relay == "answer" else "False"))
    save_enabled(tmp_path, name, True)
    loaded = find_skill(tmp_path, name)
    save_review_state(tmp_path, name, SkillReviewState(status="pass", content_hash=loaded.content_hash))
    assert extension_loader.load_extension(find_skill(tmp_path, name), config.load_settings, drive_root=tmp_path) is None
    host, answers = TestClient(create_host_service_app(tmp_path)), []
    row = {"key": "fixture-key", "label": "Fixture", "state": "signed_in", "scope": ["read"],
           "client": {"label": "Fixture"}, "connection_id": "fixture-connection", "consent": "fixture-consent"}

    async def expired(*_, **__):
        raise SignInRequired("expired")

    def local_request(method, path, **kwargs):
        answers.append(host.request(method, path, **kwargs))
        return answers[-1]

    monkeypatch.setattr(service_sign_in, "accounts", lambda *_: [row])
    monkeypatch.setattr(service_sign_in, "token", expired)
    monkeypatch.setattr(httpx, "request", local_request)
    tool = extension_loader.extension_surface_name(name, "read")
    binding = bind_watch(ToolContext(repo_dir=config.REPO_DIR, drive_root=tmp_path), tool, {})
    with pytest.raises(ValueError) as lost:
        read_watch(tmp_path, binding, tool, {})
    assert lost.value.code == "access_lost"  # the owner's sign-in prompt, not an outage retry
    [answer] = answers
    assert answer.status_code == 409 and answer.json()["ok"] is False  # the answer itself says ok:false
    assert {k: answer.json().get(k) for k in ("reason", "service", "account")} == {
        "reason": "expired", "service": "fixture", "account": "fixture-key"}


@pytest.mark.parametrize("installed", ["isolated"], indirect=True)
@pytest.mark.parametrize("after,code", [
    ("busy", "reader_unavailable"),       # a replacement holds the lease; the bound publication still serves
    ("unpublish", "reader_unavailable"),  # the unload before republication; the owner still wants it live
    ("republish", "binding_changed"),     # the update landed as another publication
    ("disable", "access_lost"),           # the owner switched it off while the replacement held the lease
], ids=["busy", "unpublish", "republish", "disable"])
def test_watch_tells_an_update_in_flight_from_a_loss(installed, monkeypatch, after, code):
    ctx, tool = installed
    args, name = {"kind": "repo"}, extension_loader.get_tool(tool)["skill"]
    binding = bind_watch(ctx, tool, args)
    original = live_publication(name)
    assert original
    dispatch, answers = extension_dispatch._dispatch_extension_tool_result, []
    loads = []

    def dispatched(*a, **kw):
        answers.append(dispatch(*a, **kw))  # the real dispatcher and child, refused by the held lease
        if after == "disable":
            save_enabled(ctx.drive_root, name, False)
        if after != "busy":
            extension_loader.unload_extension(name)
        if after == "republish":
            # A separate activation doesn't inherit the watch context. Keep this thread's writer lease.
            loads.append(contextvars.Context().run(
                extension_loader.load_extension,
                find_skill(ctx.drive_root, name), config.load_settings, drive_root=ctx.drive_root))
        return answers[-1]

    monkeypatch.setattr(extension_dispatch, "_dispatch_extension_tool_result", dispatched)
    with live_skill_replacement_guard(ctx.drive_root, name) as refusal:
        assert refusal == ""
        with pytest.raises(ValueError) as refused:
            read_watch(ctx.drive_root, binding, tool, args)
    assert [answer.code for answer in answers] == ["EXTENSION_UNAVAILABLE"]
    if after == "republish":
        assert loads == [None]
        current = live_publication(name)
        assert current and current["generation"] != original["generation"]
    assert refused.value.code == code and "synthetic" not in str(refused.value)
    if after == "busy":  # nothing changed: once the lease is free, the same binding reads again
        assert read_watch(ctx.drive_root, binding, tool, args) == {"fixture": "synthetic/one"}


@pytest.fixture
def candidate_watch(installed, tmp_path, request):
    from ouroboros.skill_candidate import prepare_candidate

    ctx, tool = installed
    root, name = ctx.drive_root, extension_loader.get_tool(tool)["skill"]
    args = {"kind": "repo"}
    binding = bind_watch(ctx, tool, args)
    workspace = tmp_path / "workspace"
    source = workspace / name
    source.mkdir(parents=True)
    target = find_skill(root, name).skill_dir
    manifest = (target / "SKILL.md").read_text(encoding="utf-8")
    code = (target / "plugin.py").read_text(encoding="utf-8").replace("values.get(key)", '"v2"')
    if getattr(request, "param", "") == "remove_tool":
        manifest = manifest.replace("- name: read\n", "- name: other\n")
        code = code.replace('api.register_tool("read",', 'api.register_tool("other",')
    (source / "SKILL.md").write_text(manifest, encoding="utf-8")
    (source / "plugin.py").write_text(code, encoding="utf-8")
    writer = ToolContext(repo_dir=ctx.repo_dir, drive_root=root, task_id="activation-fixture",
                         workspace_root=workspace, workspace_mode="external_workspace")
    candidate = {"root": "active_workspace", "path": name}

    with prepare_candidate(writer, name, candidate, activating=True) as prepared:
        yield prepared, ctx, root, name, tool, args, binding


@pytest.mark.parametrize("installed", ["activation"], indirect=True)
@pytest.mark.parametrize("cut", ["before_lookup", "before_check"])
def test_watch_waits_for_candidate_activation_to_settle(candidate_watch, monkeypatch, cut):
    from ouroboros import skill_candidate_activation, watch_reader
    from ouroboros.skill_install_record import activation_blocks_setup

    prepared, _, root, name, tool, args, binding = candidate_watch
    select = watch_reader._extension
    with live_skill_replacement_guard(root, name) as refusal, monkeypatch.context() as patch:
        assert not refusal

        def land():
            # The real activation writes its landing journal and unloads before finishing setup.
            skill_candidate_activation._land(prepared, {})

        def select_then_land(*a, **kw):
            selected = select(*a, **kw)
            land()
            return selected

        if cut == "before_lookup":
            land()
        else:
            patch.setattr(watch_reader, "_extension", select_then_land)
        with pytest.raises(ValueError) as waiting:
            read_watch(root, binding, tool, args)
        assert activation_blocks_setup(root, name) and extension_loader.get_tool(tool) is None
        assert waiting.value.code == "reader_unavailable"
        assert str(waiting.value) == "Watch extension replacement is still being settled."

    save_enabled(root, name, False, actor="owner_ui")
    with pytest.raises(ValueError) as disabled_while_landing:
        read_watch(root, binding, tool, args)
    assert disabled_while_landing.value.code == "access_lost"

    assert skill_candidate_activation.settle_interrupted_activation(root, name) == "restored_previous"
    assert not activation_blocks_setup(root, name)
    with pytest.raises(ValueError) as lost:
        read_watch(root, binding, tool, args)
    assert lost.value.code == "access_lost"


@pytest.mark.parametrize("installed", ["activation"], indirect=True)
@pytest.mark.parametrize("candidate_watch", ["replace", "remove_tool"], indirect=True)
def test_watch_waits_for_server_pickup_of_a_finished_activation(candidate_watch, monkeypatch, request):
    from ouroboros import extension_reconcile_queue, skill_candidate_activation as activation
    from ouroboros.skill_install_record import activation_blocks_setup

    prepared, ctx, root, name, tool, args, binding = candidate_watch
    original = live_publication(name)
    with live_skill_replacement_guard(root, name) as refusal, monkeypatch.context() as writer:
        assert not refusal
        # A worker's unload does not touch the server's process-local registration.
        writer.setattr(extension_loader, "unload_extension", lambda _name: None)
        journal, _, _ = activation._land(prepared, {})
        save_review_state(root, name, SkillReviewState(status="pass", content_hash=journal["candidate_hash"]))
        save_skill_grants(root, name, ["WATCH_FIXTURE_TOKEN"], content_hash=journal["candidate_hash"],
                          requested_keys=["WATCH_FIXTURE_TOKEN"])
        extension_reconcile_queue.request_extension_reconcile(root, name, reason="reviewed replacement")
        activation._write_journal(root, name, {**journal, "phase": "done"})

    assert activation._read_journal(root, name)["phase"] == "done" and not activation_blocks_setup(root, name)
    assert live_publication(name) == original and find_skill(root, name).content_hash != original["content_hash"]
    with pytest.raises(ValueError) as waiting:
        read_watch(root, binding, tool, args)
    assert waiting.value.code == "reader_unavailable"

    assert extension_reconcile_queue.process_extension_reconcile_requests(root, config.load_settings)
    assert live_publication(name)["content_hash"] == journal["candidate_hash"]
    with pytest.raises(ValueError) as old:
        read_watch(root, binding, tool, args)
    removed = extension_loader.get_tool(tool) is None
    assert removed == (request.node.callspec.params["candidate_watch"] == "remove_tool")
    assert old.value.code == ("access_lost" if removed else "binding_changed")
    current_tool = extension_loader.extension_surface_name(name, "other") if removed else tool
    assert read_watch(root, bind_watch(ctx, current_tool, args), current_tool, args) == {"fixture": "v2"}


@pytest.mark.parametrize("installed", ["activation"], indirect=True)
def test_watch_waits_for_republication_after_rollback(candidate_watch, monkeypatch):
    from ouroboros import skill_candidate_activation as activation, skill_uninstall_state

    prepared, _, root, name, tool, args, binding = candidate_watch
    with live_skill_replacement_guard(root, name) as refusal:
        assert not refusal
        journal, _, _ = activation._land(prepared, {})

    reconcile, observations = skill_uninstall_state.reconcile_after_aborted_change, []

    def observe_then_reconcile(*a, **kw):
        assert not activation.journal_path(root, name).exists()
        assert live_publication(name) is None and find_skill(root, name).content_hash == journal["base_hash"]
        with pytest.raises(ValueError) as waiting:
            read_watch(root, binding, tool, args)
        observations.append(waiting.value.code)
        reconcile(*a, **kw)

    monkeypatch.setattr(skill_uninstall_state, "reconcile_after_aborted_change", observe_then_reconcile)
    assert activation.settle_interrupted_activation(root, name) == "restored_previous"
    assert observations == ["reader_unavailable"]
    assert read_watch(root, binding, tool, args) == {"fixture": "synthetic/one"}
