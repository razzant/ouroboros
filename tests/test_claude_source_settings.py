"""The owner's Claude Code model source choice, read from a real settings document as Ouroboros starts its Claudexor.

A start passes ``CLAUDEXOR_CLAUDE_MODEL_SOURCE=on`` for a saved On or, where the document is absent or was read and
leaves the choice unset, for an operator's own ``OUROBOROS_CLAUDE_MODEL_SOURCE``. A value this process mirrored
earlier, a document nobody could read and an inherited engine variable decide nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import pytest
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import config
from ouroboros.claudexor_model_source import ENGINE_ENV, KEY, carry, start_fact
from ouroboros.settings_integrity import (
    PROJECTED_PROPOSALS_ENV,
    PROJECTED_SETTINGS_ENV,
    task_settings_scope,
    task_settings_snapshot,
)
from tests._settings_http import isolated_settings as isolated_settings
from tests._settings_http import settings_app

ON, OFF = ("on", {"given": True}), (None, {"given": False})
UNREAD = (None, {"given": False, "refused": "settings_unreadable"})


@pytest.fixture
def document(isolated_settings, monkeypatch):
    """The path of a settings file nobody wrote yet, in a process no launch variable or earlier projection reached."""
    for name in (KEY, PROJECTED_SETTINGS_ENV, PROJECTED_PROPOSALS_ENV, config.SETTINGS_INTEGRITY_ENV):
        monkeypatch.delenv(name, raising=False)
    return isolated_settings


def save(document, values, *, mirror=False):
    document.write_text(json.dumps(values), encoding="utf-8")
    if mirror:  # what a boot and every Save do: the process environment repeats the settings in force
        config.apply_settings_to_env(config.load_settings())


def engine_start():
    """The variable a start leaves in an environment that inherited it, and what the start says of it."""
    env = {ENGINE_ENV: "on", "KEPT": "1"}
    refused = carry(env)
    assert env["KEPT"] == "1"
    return env.get(ENGINE_ENV), start_fact(env, refused)


@pytest.mark.parametrize("saved, start", [
    (True, ON), ("true", ON), ("1", ON), (" Yes ", ON),
    (False, OFF), ("false", OFF), (0, OFF), ("", OFF), ("later", OFF),
])
def test_a_saved_choice_decides_against_an_opposite_launch_variable(document, monkeypatch, saved, start):
    monkeypatch.setenv(KEY, "false" if start == ON else "true")
    save(document, {KEY: saved})
    assert engine_start() == start


@pytest.mark.parametrize("values", [None, {}, {KEY: None}], ids=["no file", "no key", "null"])
def test_a_launch_variable_decides_only_a_choice_left_unset(document, monkeypatch, values):
    if values is not None:
        save(document, values)
    assert engine_start() == OFF
    monkeypatch.setenv(KEY, "true")
    assert engine_start() == ON
    monkeypatch.setenv(KEY, "off")
    assert engine_start() == OFF


def test_a_removed_choice_does_not_return_from_our_own_mirror(document):
    save(document, {KEY: True}, mirror=True)
    assert engine_start() == ON
    save(document, {})
    assert os.environ[KEY] == "true" and engine_start() == OFF
    document.unlink()
    assert os.environ[KEY] == "true" and engine_start() == OFF


def test_an_operators_variable_counts_again_once_the_saved_choice_over_it_is_removed(document, monkeypatch):
    monkeypatch.setenv(KEY, "true")
    save(document, {KEY: False}, mirror=True)
    assert os.environ[KEY] == "false" and engine_start() == OFF
    save(document, {})
    assert engine_start() == ON


@pytest.mark.parametrize("held", ["mirror", "launch variable"])
@pytest.mark.parametrize("text", ["", "[", "null", "[]", None], ids=["empty", "cut", "null", "list", "not a file"])
def test_an_unreadable_document_starts_the_engine_without_the_source_and_says_so(document, monkeypatch, text, held):
    if held == "mirror":
        save(document, {KEY: True}, mirror=True)
    else:
        monkeypatch.setenv(KEY, "true")
    if text is None:
        document.unlink(missing_ok=True)
        document.mkdir()
    else:
        document.write_text(text, encoding="utf-8")
    assert config._settings_flag_enabled(KEY) is True  # a live flag keeps the value in force; a new engine must not
    assert engine_start() == UNREAD


def test_a_changed_pin_or_an_unusable_policy_leaves_the_choice_unread(document, monkeypatch, tmp_path):
    from ouroboros import deployment_policy

    save(document, {KEY: True})
    with monkeypatch.context() as pinned:
        pinned.setenv(config.SETTINGS_INTEGRITY_ENV, hashlib.sha256(b"what was pinned").hexdigest())
        assert engine_start() == UNREAD
    assert engine_start() == ON
    try:
        with monkeypatch.context() as managed:
            managed.setenv(deployment_policy.POLICY_ENV, str(tmp_path / "no-such-policy.json"))
            deployment_policy.reset_for_tests()
            assert engine_start() == UNREAD
    finally:
        deployment_policy.reset_for_tests()


@pytest.mark.parametrize("process, older, expected", [("true", "false", ON), ("false", "true", OFF)])
def test_a_new_engine_reads_the_installations_launch_not_the_tasks(document, monkeypatch, process, older, expected):
    save(document, {})
    monkeypatch.setenv(KEY, process)
    with task_settings_scope(task_settings_snapshot({KEY: older}, {KEY: older})):
        assert engine_start() == expected


def test_a_running_tasks_older_choice_does_not_reach_a_new_engine(document):
    save(document, {KEY: True})
    older, environ = config.load_settings(), {}
    config.apply_settings_to_env(older, environ=environ)
    save(document, {KEY: False})
    with task_settings_scope(task_settings_snapshot(older, environ)):
        assert environ[KEY] == "true" and engine_start() == OFF


@pytest.mark.parametrize("text, start", [(json.dumps({KEY: True}), ON), ("[", UNREAD)], ids=["saved On", "unreadable"])
def test_the_engine_ouroboros_starts_gets_the_choice_and_its_status_says_so(document, monkeypatch, text, start):
    from ouroboros import claudexor_daemon, claudexor_runtime, process_custody

    monkeypatch.setenv(ENGINE_ENV, "on")  # inherited by this process: nobody's choice here
    save(document, {KEY: True}, mirror=True)
    document.write_text(text, encoding="utf-8")
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(status=lambda **_: {}))
    monkeypatch.setattr(claudexor_daemon.OwnedClaudexorDaemon, "_classify_liveness", lambda _self: (None, "running", ""))
    child, spawned = SimpleNamespace(pid=424244, poll=lambda: None), []

    def spawn(_command, *, env, on_spawn, **_kwargs):
        spawned.append(env)
        on_spawn(child)
        return child

    monkeypatch.setattr(process_custody, "spawn_supervised", spawn)
    manager = claudexor_daemon.OwnedClaudexorDaemon()
    selected = SimpleNamespace(command=["fixture-node"], version="6.7.0", build_sha="fixture", source="download")
    manager._spawn(selected, manager._generation)
    assert [(env.get(ENGINE_ENV), manager.status_dict()["claude_model_source"]) for env in spawned] == [start]
    attached = claudexor_daemon.OwnedClaudexorDaemon().status_dict()
    assert attached["claude_model_source"] is None  # another program's start: unknown


def settings_client(monkeypatch, document):
    from ouroboros.gateway import settings
    from supervisor import message_bus

    app = settings_app(monkeypatch, document)
    app.routes.append(Route("/api/settings", settings.api_settings_get, methods=["GET"]))
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(configure_from_settings=lambda _settings: None))
    return TestClient(app, headers={"X-Ouroboros-Surface": "app"})


def shown_settings(monkeypatch, document):
    """A reader of GET Settings: the choice shown, whether the environment is named as its origin, an unread document."""
    client = settings_client(monkeypatch, document)

    def shown():
        body = client.get("/api/settings").json()
        return body[KEY], KEY in body["_meta"]["from_environment"], body["_meta"].get("unreadable", False)

    return shown


def test_settings_name_the_environment_only_for_a_choice_the_read_document_leaves_unset(document, monkeypatch):
    shown = shown_settings(monkeypatch, document)
    assert shown() == ("false", False, False)
    monkeypatch.setenv(KEY, "true")
    assert shown() == ("true", True, False)
    save(document, {KEY: None})
    assert shown() == ("true", True, False)
    save(document, {KEY: True})
    assert shown() == ("true", False, False)  # saved, though the variable agrees
    document.write_text("[", encoding="utf-8")
    assert shown() == ("true", False, True)  # the value in force stays shown; whose it is stays unsaid


def test_settings_do_not_name_our_own_mirror_as_the_environment(document, monkeypatch):
    shown = shown_settings(monkeypatch, document)
    save(document, {KEY: True}, mirror=True)
    save(document, {})
    assert os.environ[KEY] == "true" and shown() == ("false", False, False)


@pytest.mark.parametrize("initial, launch, choose", [
    ({KEY: None}, "true", False), ({KEY: None}, "false", True),
    ({}, "true", False), ({KEY: False}, "true", True),
], ids=["null-on", "null-off", "absent-on", "explicit-off"])
def test_settings_switch_receipt_and_guarded_inverse_preserve_inheritance(document, monkeypatch, initial, launch, choose):
    from ouroboros.gateway import owner_settings

    save(document, initial)
    monkeypatch.setenv(KEY, launch)
    audits = []
    monkeypatch.setattr(owner_settings, "owner_audit", lambda _request, action, data: audits.append((action, data)))
    client = settings_client(monkeypatch, document)
    first = client.get("/api/settings").json()
    inherited = initial.get(KEY) is None
    assert (KEY in first["_meta"]["from_environment"]) == inherited
    response = client.post("/api/settings", json={KEY: choose})
    assert response.status_code == 200, response.text
    change = response.json()["changes"][KEY]
    assert (change["old"], change["new"]) == (first[KEY], str(choose).lower())
    assert json.loads(document.read_text())[KEY] is choose
    installed = client.get("/api/settings").json()
    assert KEY not in installed["_meta"]["from_environment"]
    assert change["token"] == installed["_meta"]["tokens"][KEY] != first["_meta"]["tokens"][KEY]
    assert (audits[-1][0], audits[-1][1]["changes"][KEY]) == ("settings_changed", {k: change[k] for k in ("old", "new")})
    assert change.get("old_absent", False) == (KEY not in initial)
    assert change.get("undo_unset", change.get("old_absent", False)) == inherited

    inverse = {"unset": [KEY]} if inherited else {KEY: change["old"] == "true"}
    restored = client.post("/api/settings", json={**inverse, "if_unchanged": {KEY: change["token"]}})
    assert restored.status_code == 200, restored.text
    assert restored.json()["changes"][KEY]["new"] == first[KEY]
    body = client.get("/api/settings").json()
    assert body[KEY] == first[KEY] and (KEY in body["_meta"]["from_environment"]) == inherited
    disk = json.loads(document.read_text())
    if inherited:
        assert KEY not in disk
    else:
        assert disk[KEY] is False


def test_settings_refuse_undo_if_explicit_off_was_replaced_by_null(document, monkeypatch):
    save(document, {KEY: True})
    monkeypatch.setenv(KEY, "true")
    client = settings_client(monkeypatch, document)
    response = client.post("/api/settings", json={KEY: False})
    assert response.status_code == 200, response.text
    token = response.json()["changes"][KEY]["token"]
    save(document, {**json.loads(document.read_text()), KEY: None})
    saved = document.read_bytes()
    assert client.get("/api/settings").json()["_meta"]["tokens"][KEY] != token
    stale = client.post("/api/settings", json={KEY: True, "if_unchanged": {KEY: token}})
    assert stale.status_code == 409 and stale.json()["code"] == "settings_changed_elsewhere", stale.text
    assert stale.json()["saved"] is False and document.read_bytes() == saved
