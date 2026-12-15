"""Compose the Colab recovery launch with the real owner writer and boot finalizer."""
from __future__ import annotations

import ast
import builtins
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from io import BytesIO
from types import SimpleNamespace
from urllib import request as urllib_request

import pytest

from tests._git_ops_recovery_shared import _git
from tests.test_colab_bootstrap import _notebook_source_body
from tests.test_recovery_point import (  # noqa: F401 -- pytest discovers the imported fixtures
    _arm_colab_server_phase, bootstrap, colab_boot, managed,
)


@pytest.mark.skipif(sys.platform == "win32", reason="Colab's startup uses POSIX flock")
def test_confirmed_colab_copy_is_saved_before_the_same_pending_update_finishes(tmp_path, monkeypatch, request, capsys):
    home = tmp_path / "home"
    home.mkdir()
    for key in tuple(os.environ):
        if key.startswith("GIT_") or key in {"GITHUB_TOKEN", "GITHUB_REPO", "GH_TOKEN"}:
            monkeypatch.delenv(key)
    for key, value in {"HOME": str(home), "USERPROFILE": str(home), "XDG_CONFIG_HOME": str(home),
                       "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_ALLOW_PROTOCOL": "file"}.items():
        monkeypatch.setenv(key, value)

    def no_network(*_args, **_kwargs):
        raise AssertionError("this test has no live network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)
    server, _meta, (repo, drive, _git_calls, _) = request.getfixturevalue("colab_boot")
    from ouroboros import config
    from ouroboros.colab_bootstrap import server_command
    from ouroboros.repo_remotes import automatic_push_off
    from supervisor import git_ops, state as supervisor_state, update_merge

    drive.mkdir(exist_ok=True)
    # Status/conclusion and a recovered-draft notice read supervisor state too.
    monkeypatch.setattr(supervisor_state, "DRIVE_ROOT", drive)
    monkeypatch.setattr(supervisor_state, "STATE_PATH", drive / "state" / "state.json")
    monkeypatch.setattr(supervisor_state, "STATE_LAST_GOOD_PATH", drive / "state" / "state.last_good.json")
    monkeypatch.setattr(supervisor_state, "STATE_LOCK_PATH", drive / "locks" / "state.lock")
    settings = drive / "settings.json"
    monkeypatch.setattr(config, "HOME", home)
    monkeypatch.setattr(config, "DATA_DIR", drive)
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)
    token, chosen = "saved-fixture", "Studio/Chosen"
    saved = {"GITHUB_TOKEN": token, "GITHUB_REPO": "", "OUROBOROS_UPDATE_CHANNEL": "development"}
    settings.write_text(json.dumps(saved), encoding="utf-8")

    # Only the new commit declares explicit selection; the saved rollback target is
    # a local source-only fixture that this test never imports or starts.
    helper = repo / "ouroboros" / "colab_bootstrap.py"
    helper.parent.mkdir()
    helper.write_text("# fixture predating the explicit-choice marker\n", encoding="utf-8")
    _git(repo, "add", "ouroboros/colab_bootstrap.py")
    _git(repo, "commit", "-qm", "pre-update source")
    pre = _git(repo, "rev-parse", "HEAD")
    owner_file = repo / "owner-draft.txt"
    draft = b"my uncommitted draft\n"
    owner_file.write_bytes(draft)
    attempt = "colab-copy-recovery"
    state, stash, error = update_merge.stash_local_changes_for_update(attempt)
    assert state == "ok" and stash and not owner_file.exists(), error
    assert _git(repo, "show", f"{stash}^3:{owner_file.name}") == draft.decode().strip()
    helper.write_text("CODE_COPY_WAITS_FOR_CHOICE = True\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "updated source")
    target = _git(repo, "rev-parse", "HEAD")
    git_ops._write_update_intent({"target_sha": target, "branch": "ouroboros"})
    update_merge.write_update_tx({"phase": "pending_boot_smoke", "strategy": "replace", "attempt_id": attempt,
        "pre_update_sha": pre, "pre_update_branch": "ouroboros", "merge_commit": target,
        "target_sha": target, "pre_restart_smoke": "passed", "stash_sha": stash})
    tx = repo / ".git" / update_merge.UPDATE_TX_MARKER_NAME
    intent = repo / ".git" / git_ops.UPDATE_INTENT_MARKER_NAME
    before_settings, before_tx, before_intent = (p.read_bytes() for p in (settings, tx, intent))
    _git(repo, "config", "--local", "ouroboros.codeCopyPush", "false")  # the owner kept the code here before

    calls, launches = [], []

    def github(req, *, timeout):
        assert req.get_method() == "GET" and timeout == 15
        assert req.get_header("Authorization") == f"Bearer {token}"
        url = req.full_url
        calls.append(url)
        if url == "https://api.github.com/user":
            return BytesIO(b'{"login":"actual-account"}')
        assert url.lower() == "https://api.github.com/repos/studio/chosen"
        return BytesIO(json.dumps({"full_name": chosen, "visibility": "private", "id": 123,
                                   "permissions": {"push": True}}).encode())

    monkeypatch.setattr(urllib_request, "build_opener", lambda *_handlers: SimpleNamespace(open=github))

    def capture(argv, *, cwd, env):
        launches.append((argv, cwd, env))
        return object()

    body = _notebook_source_body()
    start = next(i for i, node in enumerate(body) if getattr(node, "name", None) == "_bootstrap_git_dir")
    end = next(i for i, node in enumerate(body) if getattr(node, "name", None) == "_colab_launch")
    scope = dict(REPO_DIR=repo, DATA_DIR=drive, _settings_file=settings, os=os, sys=sys, re=re,
                 json=json, pathlib=pathlib, contextmanager=contextmanager,
                 subprocess=SimpleNamespace(run=subprocess.run, Popen=capture, SubprocessError=subprocess.SubprocessError))
    exec(compile(ast.Module(body=body[start:end + 1], type_ignores=[]), "colab_quickstart.py", "exec"), scope)  # noqa: S102 -- the checked-out notebook, not external input

    def answers(*values):
        replies = iter(values)
        scope["input"] = lambda _prompt: next(replies)

    def still_pending(*, kept=True):
        assert automatic_push_off(repo) is kept
        assert [tx.read_bytes(), intent.read_bytes()] == [before_tx, before_intent]
        assert _git(repo, "rev-parse", "HEAD") == target
        assert not owner_file.exists() and stash in _git(repo, "stash", "list", "--format=%H").splitlines()

    answers("studio/chosen", "CANCEL")
    with pytest.raises(RuntimeError, match="no GitHub code copy was chosen"):
        scope["_colab_launch"](None, True)
    out = capsys.readouterr().out
    assert f"returns to {pre[:12]}" in out and f"github.com/{chosen} (private)" in out
    assert not launches and settings.read_bytes() == before_settings
    still_pending()

    answers("studio/chosen", "CONNECT")
    _process, recovering, _seed, origin, telegram = scope["_colab_launch"](None, True)
    assert recovering and origin is None and telegram is None
    assert f"GitHub account: actual-account\nCode copy: github.com/{chosen} (private)" in capsys.readouterr().out
    assert calls == ["https://api.github.com/user", "https://api.github.com/repos/studio/chosen"] * 2 + [
        "https://api.github.com/user", f"https://api.github.com/repos/{chosen}"]
    [(argv, cwd, env)] = launches
    assert cwd == str(repo) and env["OUROBOROS_SETTINGS_PATH"] == str(settings)
    assert argv[:2] == [sys.executable, "-c"] and argv[3:6] == [str(repo), str(drive), str(settings)]
    assert settings.read_bytes() == before_settings
    still_pending()

    execs = []

    def intercept_exec(name, *args, **kwargs):
        if name == "os":
            return SimpleNamespace(environ=os.environ, name=os.name, path=os.path, fsdecode=os.fsdecode,
                                   execv=lambda program, command: execs.append((program, command)))
        if name == "sys":
            return SimpleNamespace(argv=["-c", *argv[3:]], path=[])
        return builtins.__import__(name, *args, **kwargs)

    def start_child():
        with monkeypatch.context() as child:
            child.setattr(os, "environ", env.copy())
            exec(argv[2], {"__builtins__": {**vars(builtins), "__import__": intercept_exec}})  # noqa: S102 -- captured payload

    # An inherited repository binding installed between selection and child start is not the notebook's checkout.
    env["GIT_DIR"] = str(repo / ".git")
    with pytest.raises(RuntimeError, match="Git repository overrides"):
        start_child()
    del env["GIT_DIR"]
    assert not execs and settings.read_bytes() == before_settings
    still_pending()

    # What moved after the confirmation keeps the earlier choice: first the recipient, then the document.
    _git(repo, "remote", "add", "origin", "git@github.com:other/copy.git")
    with pytest.raises(RuntimeError, match="Git origin changed"):
        start_child()
    _git(repo, "remote", "remove", "origin")
    assert settings.read_bytes() == before_settings
    settings.write_text(json.dumps({**saved, "TOTAL_BUDGET": 75}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="settings changed"):
        start_child()
    settings.write_bytes(before_settings)
    assert not execs
    still_pending()

    start_child()
    command = server_command(repo)
    assert execs == [(command[0], command)]
    persisted = settings.read_bytes()
    choice = json.loads(persisted)
    assert {key: choice[key] for key in saved} == {**saved, "GITHUB_REPO": chosen}
    still_pending(kept=False)  # a real settings write and execv are still not a completed update

    ready = threading.Event()
    ready.set()
    observed = _arm_colab_server_phase(server, monkeypatch, repo, drive, target, ready, True)
    server._boot_managed_update_tasks()
    [result] = observed
    assert result["finalized"] is True and result["observed"] == {
        "outcome": "applied", "attempt_id": attempt, "commit": target}
    assert not tx.exists() and not intent.exists()
    assert _git(repo, "rev-parse", "HEAD") == target and owner_file.read_bytes() == draft
    assert settings.read_bytes() == persisted and _git(repo, "remote") == ""
