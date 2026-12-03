"""Rollback: the body before this one (``ROLLBACK_BASE``) on this body's settings and rooms. Three cases, each with
every connection attempt recorded and refused, each re-chosen through the surface the owner uses there:

- Main on another computer (``claudexor@<name>::…``): refused before any send (``connection_unavailable``); Main is
  chosen again in one step through ``POST /api/settings``.
- A room with a model on another computer, Main on a key: the room reads tolerantly as following Main; its model is
  chosen again through the room composer (``POST /api/owner/chat-model`` with ``project_id``).
- An agent with its own computer: the older body does not know the key and starts it on this Mac; the roster and the
  review pool stay whole and no roster row carries an engine.

The remote routes are not rewritten to a local form for it."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from ouroboros import remote_placement as placement
from tests._remote_engine_stand import choose_room_model

REPO = pathlib.Path(__file__).resolve().parents[1]
ROLLBACK_BASE = "b2dde760"
REMOTE = "claudexor@vps::codex=gpt-6"
KEYED = "openrouter::anthropic/claude-opus-5.5"
SESSION = {"kind": "agent_session", "target_id": "codex=gpt-6", "credential_profile_id": "mac-pin"}
# The invented engine REMOTE names, saved and trusted when the room chose it (``choose_room_model``).
VPS = {"OUROBOROS_ENGINE_CONNECTIONS": [{"name": "vps", "label": "Build box", "ssh_host": "ops@build.invalid",
                                         "trusted": True}],
       "OUROBOROS_ENGINE_TRUST": json.dumps({"vps": {"store": "store-build-1",
                                                     "principal": "SHA256:test-host-key/1000"}})}


@pytest.fixture
def old_body(tmp_path):
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{ROLLBACK_BASE}^{{commit}}"],
                      capture_output=True).returncode != 0:
        pytest.skip(f"{ROLLBACK_BASE} is not in this checkout's history")
    old = tmp_path / "old-body"
    old.mkdir()
    archive = subprocess.run(["git", "-C", str(REPO), "archive", ROLLBACK_BASE, "ouroboros", "supervisor"],
                             capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(old)], input=archive, check=True)
    return old


_PRELUDE = r'''
import asyncio, json, pathlib, socket, sys
# The loop's own self-pipe is a loopback socketpair that Windows builds by connect(): made before the refusal below.
LOOP = asyncio.new_event_loop()
attempts = []
def refuse(*args, **kwargs):
    attempts.append(repr(args[:2])[:200])
    raise OSError("recording transport: nothing leaves this test")
socket.create_connection = refuse
socket.socket.connect = lambda self, address: refuse(address)
socket.socket.connect_ex = lambda self, address: refuse(address)
from ouroboros import config
config.SETTINGS_PATH = pathlib.Path(sys.argv[1])
DRIVE = pathlib.Path(sys.argv[2])
from starlette.requests import Request
from ouroboros.gateway import settings as gateway_settings
for name in ("_start_supervisor_if_needed_for_request", "_apply_settings_to_env", "_apply_settings_save_side_effects"):
    if hasattr(gateway_settings, name):
        setattr(gateway_settings, name, lambda *_a, **_k: None)
gateway_settings.apply_runtime_provider_defaults = lambda document: (document, False, [])

def post(handler, path, payload):
    body = json.dumps(payload).encode()
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}
    async def run():
        request = Request({"type": "http", "method": "POST", "path": path, "headers": [], "query_string": b"",
                           "scheme": "http"}, receive)
        return await handler(request)
    answer = LOOP.run_until_complete(run())
    return answer.status_code, json.loads(answer.body)

def outcome(fn):
    try:
        fn()
        return "resolved"
    except Exception as exc:
        return getattr(exc, "code", "") or type(exc).__name__
out = {}
'''

_MAIN = _PRELUDE + r'''
from ouroboros.llm_routing import resolve_target
settings = config.load_settings()
out["refused"] = outcome(lambda: resolve_target(settings["OUROBOROS_MODEL"], settings))
out["status"], _body = post(gateway_settings.api_settings_post, "/api/settings", {"OUROBOROS_MODEL": sys.argv[3]})
out["main"] = config.load_settings()["OUROBOROS_MODEL"]
out["attempts"] = attempts
print(json.dumps(out))
'''

_ROOM = _PRELUDE + r'''
from ouroboros.gateway import owner_effort
from ouroboros.composer_cognition import project_model_choice
from ouroboros.projects_registry import _load
owner_effort.request_drive_root = lambda request: DRIVE
row = lambda: _load(DRIVE, strict=True, project_id="")["projects"][0]
out["reads_as"] = project_model_choice(row())
out["status"], out["answer"] = post(owner_effort.api_owner_chat_model, "/api/owner/chat-model",
                                    {"project_id": "p1", "kind": "model", "model": sys.argv[3]})
out["room"] = project_model_choice(row())
out["attempts"] = attempts
print(json.dumps(out))
'''

_AGENT = _PRELUDE + r'''
from ouroboros.configured_subagents import SOURCE_INVALID, resolve_configured_subagents
from ouroboros.reviewer_slot_config import _pool_rows
from ouroboros.subagent_runtime import select_subagent_snapshot
settings = config.load_settings()
resolution = resolve_configured_subagents(settings)
out["invalid"] = resolution.source == SOURCE_INVALID
out["rows"] = [row.subagent_id for row in (resolution.config.items if resolution.config else ())]
out["pool"] = [slot.subagent_id for slot in _pool_rows(settings)]
snapshot, _legacy = select_subagent_snapshot(settings, subagent_id="builder")
out["route"] = snapshot["route"]
out["attempts"] = attempts
print(json.dumps(out))
'''


def _run(old, tmp_path, script, settings, *extra, drive=None):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONPATH=str(old), OUROBOROS_DATA_DIR=str(tmp_path / "data"))
    result = subprocess.run([sys.executable, "-c", script, str(path), str(drive or tmp_path / "drive"), *extra],
                            capture_output=True, text=True, env=env, cwd=str(old), timeout=180)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_a_remote_main_is_refused_before_any_send_and_chosen_again_in_settings(old_body, tmp_path):
    out = _run(old_body, tmp_path, _MAIN, {"OUROBOROS_MODEL": REMOTE, "OPENROUTER_API_KEY": "sk-test"}, KEYED)
    assert out["refused"] == "connection_unavailable"
    assert out["status"] == 200 and out["main"] == KEYED
    assert out["attempts"] == []


def test_a_remote_room_follows_main_and_is_chosen_again_in_its_composer(old_body, tmp_path, monkeypatch):
    from ouroboros import projects_registry as registry

    drive = tmp_path / "drive"
    registry.create_project(drive, "p1", name="Build")
    # Chosen through the room's door while vps was saved and trusted; the older body below sees neither.
    choose_room_model(monkeypatch, tmp_path / "room-choice", drive, "p1", REMOTE, **VPS)
    assert registry.get_project(drive, "p1")["model_choice"]["model"] == REMOTE  # kept as this body wrote it
    out = _run(old_body, tmp_path, _ROOM, {"OUROBOROS_MODEL": KEYED, "OPENROUTER_API_KEY": "sk-test"}, KEYED,
               drive=drive)
    assert out["reads_as"] == {"kind": "main"}
    assert out["status"] == 200, out["answer"]
    assert out["room"] == {"kind": "model", "model": KEYED, "use_local": False}
    assert out["attempts"] == []


def test_an_agent_with_its_own_computer_starts_on_this_mac_and_the_roster_stays_whole(old_body, tmp_path):
    from ouroboros.configured_subagents import configured_subagents_dict, parse_configured_subagents

    roster = parse_configured_subagents({"enabled": True, "items": [
        {"subagent_id": "builder", "recommended_use": "build", "access": "full", "route": {**SESSION, "engine": "vps"}},
        {"subagent_id": "rev", "recommended_use": "review", "access": "readonly", "review_eligible": True,
         "route": dict(SESSION)},
        {"subagent_id": "model", "recommended_use": "m", "route": {"kind": "api_model", "target_id": REMOTE}}]})
    settings = {"OUROBOROS_MODEL": KEYED, "OPENROUTER_API_KEY": "sk-test",
                "OUROBOROS_SUBAGENTS": json.dumps(configured_subagents_dict(roster)),
                placement.COMPUTERS_KEY: '{"builder":"vps"}', placement.NEW_SESSIONS_KEY: "vps",
                "OUROBOROS_ENGINE_CONNECTIONS": [{"name": "vps", "ssh_host": "example.invalid", "trusted": True}]}
    placement.carry_legacy_computers(settings, dict(settings))  # the write seam over a PR-era stored file
    rows = json.loads(settings["OUROBOROS_SUBAGENTS"])["items"]
    assert all("engine" not in row["route"] and "@" not in row["route"]["target_id"] for row in rows)
    out = _run(old_body, tmp_path, _AGENT, settings)
    assert not out["invalid"] and out["rows"] == ["builder", "rev", "model"] and out["pool"] == ["rev"]
    assert "engine" not in out["route"] and out["route"]["target_id"] == "codex=gpt-6"  # on this Mac there
    assert out["attempts"] == []
