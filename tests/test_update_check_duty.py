"""The 6-hour background update probe (owner 8.12.2026): strictly subordinate to manual,
boot, and check-and-describe checks and to owner updates.

Fetches only the selected channel into the background update probe's own bare Git under the
installation's data (``state/update-probe.git``) without touching the serving checkout's object
store, refs, ``FETCH_HEAD`` or ``.git/config``, nor ``update_letter.json``, GitHub HTTP, official tag
lists, or any model. A comparison with the local HEAD lends the probe's objects to that one read child
only, never to a writer. Publishes only inside
``update_state_for``'s own callback under the state lock, and drops silently if any check started
meanwhile, any check is running, the channel changed, the owner is busy, or state is uninitialized.
Each committed record, changed tip or not, publishes one ``update_progress_changed``; nothing else does.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

import supervisor.git_ops as git_ops
from ouroboros import server_boot, update_letter as ul


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, message, **files):
    for name, text in files.items():
        (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _no(description):
    def refuse(*_args, **_kwargs):
        raise AssertionError(description)
    return refuse


def _run(restarting=lambda: False, *, repo=None):
    return server_boot.background_update_check(restarting, repo=repo)


def _build_managed_repo(monkeypatch, tmp_path, *, channel="development", initialize_state=True):
    """Real local official Git remote + managed checkout + real supervisor.state."""
    import supervisor.state as supervisor_state
    from ouroboros import config, deployment_policy, llm, update_qualification
    from ouroboros.gateway import control, update_progress
    from supervisor import update_merge
    from tests._workspace_git import _git_environment

    clean_env = _git_environment()
    for key in (set(os.environ) - set(clean_env)) | {"OUROBOROS_GIT"}:
        monkeypatch.delenv(key, raising=False)
    for key in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{key}_NAME", "Update test")
        monkeypatch.setenv(f"{key}_EMAIL", "update@test.invalid")
    official, local, data = tmp_path / "official", tmp_path / "local", tmp_path / "data"
    official.mkdir()
    data.mkdir()
    _git(official, "init", "-q", "-b", "main")
    base = _commit(official, "release 1.0.0", **{"BIBLE.md": "# Constitution\n", "app.py": "A = 1\n", "VERSION": "1.0.0\n"})
    _git(official, "branch", "ouroboros-stable", base)
    _git(official, "branch", "ouroboros", base)
    _git(official, "tag", "v1.0.0", base)

    _git(tmp_path, "clone", "-q", "--origin", "managed", "-b", "ouroboros", str(official), str(local))
    _git(local, "branch", "ouroboros-stable", base)
    (local / ".git" / git_ops.MANAGED_REPO_META_NAME).write_text(json.dumps({
        "managed_remote_name": "managed", "managed_remote_branch": "ouroboros",
        "managed_local_branch": "ouroboros", "managed_remote_url": str(official),
    }), encoding="utf-8")

    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", channel)
    monkeypatch.delenv("OUROBOROS_DISABLE_MANAGED_UPDATES", raising=False)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_REPO_DIR", str(local))
    monkeypatch.setattr(git_ops, "REPO_DIR", local)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", data)
    monkeypatch.setattr(git_ops, "BRANCH_DEV", "ouroboros")
    monkeypatch.setattr(git_ops, "BRANCH_STABLE", "ouroboros-stable")
    monkeypatch.setattr(supervisor_state, "DRIVE_ROOT", data)
    monkeypatch.setattr(supervisor_state, "STATE_PATH", data / "state" / "state.json")
    monkeypatch.setattr(supervisor_state, "STATE_LAST_GOOD_PATH", data / "state" / "state.last_good.json")
    monkeypatch.setattr(supervisor_state, "STATE_LOCK_PATH", data / "locks" / "state.lock")
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr("ouroboros.server_process.server_source_baseline", lambda: _git(local, "rev-parse", "HEAD"))
    monkeypatch.setattr(llm.LLMClient, "chat", _no("probe must never call a model"))
    monkeypatch.setattr(llm.LLMClient, "chat_async", _no("probe must never call a model"))
    monkeypatch.setattr(ul, "request_description", _no("probe must never request a description"))
    monkeypatch.setattr(update_qualification, "_get_json", _no("probe must never hit GitHub HTTP"))
    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "")
    monkeypatch.setattr(update_progress, "snapshot", lambda tx=None: {})
    monkeypatch.setattr(control, "get_version", lambda: "1.0.0")
    monkeypatch.setattr(update_merge, "_UPDATE_LOCK_HELD", False)
    # The probe must NEVER call managed_update_lock_held() (flock contention causes owner 409).
    monkeypatch.setattr(update_merge, "managed_update_lock_held", _no("probe must never take managed_update.lock"))

    notified: list[int] = []
    monkeypatch.setattr(update_progress, "_notify", lambda: notified.append(1))
    if initialize_state:
        supervisor_state.init_state()

    def push_branch(branch: str, message: str, *, tag: str = "", **files) -> str:
        _git(official, "checkout", "-q", branch)
        sha = _commit(official, message, **files)
        if tag:
            _git(official, "tag", tag, sha)
        return sha

    def push_stable(tag: str, message: str, *, force_tag: bool = False, **files) -> str:
        _git(official, "checkout", "-q", "main")
        sha = _commit(official, message, **files)
        _git(official, "branch", "-f", "ouroboros-stable", sha)
        if force_tag:
            _git(official, "tag", "-f", tag, sha)
        else:
            _git(official, "tag", tag, sha)
        return sha

    def all_refs() -> dict[str, str]:
        raw = _git(local, "for-each-ref", "--format=%(refname) %(objectname)")
        return dict(line.split(" ", 1) for line in raw.splitlines() if line)

    def probe_refs() -> dict[str, str]:
        """Refs of the background update probe's own Git (empty while no store exists)."""
        probe = git_ops._update_source.probe_git_dir()
        if not (probe / "HEAD").is_file():
            return {}
        raw = _git(probe, "for-each-ref", "--format=%(refname) %(objectname)")
        return dict(line.split(" ", 1) for line in raw.splitlines() if line)

    return SimpleNamespace(
        official=official, local=local, data=data, base=base, notified=notified,
        push_branch=push_branch, push_stable=push_stable, all_refs=all_refs, probe_refs=probe_refs,
    )


@pytest.fixture
def managed(monkeypatch, tmp_path):
    return _build_managed_repo(monkeypatch, tmp_path, channel="development", initialize_state=True)


# ---------------------------------------------------------------------------
# 1. Cadence, serving lifespan wiring & prompt stop
# ---------------------------------------------------------------------------

def test_cadence_default_and_serving_lifespan_wiring(monkeypatch):
    assert server_boot.UPDATE_CHECK_SEC == 6 * 3600
    cadence = inspect.signature(server_boot.update_check_cadence).parameters
    assert cadence["interval"].default == 6 * 3600
    # The providerless serving lifespan hands over its own stop and restart events at the real
    # startup seam: tests/test_server_capture_exit.py reads what the executable passed.

    started = []

    class FakeThread:
        def __init__(self, *, target=None, args=(), daemon=None, name=None):
            self.target, self.args, self.daemon, self.name = target, args, daemon, name
            started.append(self)

        def start(self):
            pass

    monkeypatch.setattr(server_boot.threading, "Thread", FakeThread)
    said = []
    monkeypatch.setattr("ouroboros.execution_domain.say_what_panic_leaves", lambda: said.append("panic"))
    monkeypatch.setattr("ouroboros.desktop_autostart.follow_moved_app", lambda: None)
    monkeypatch.setattr("ouroboros.provider_models.configured_kinds", lambda _s: set())
    stop, r1, r2, r3 = (threading.Event() for _ in range(4))
    server_boot.start_background_services(
        {}, local_model=False, boot_managed_update=lambda: None, warm_daemon=False,
        update_check=(stop, r1, r2, r3),
    )
    assert said == ["panic"], "every start says what a Panic would leave running"
    duty = [t for t in started if t.name == "update-check"]
    assert len(duty) == 1 and duty[0].daemon is True
    assert duty[0].target is server_boot.update_check_cadence
    assert duty[0].args[0] is stop
    restarting = duty[0].args[1]
    assert restarting() is False
    r2.set()
    assert restarting() is True


def test_cadence_waits_full_interval_and_stops_promptly():
    stop, first_done = threading.Event(), threading.Event()
    calls: list[float] = []

    def tick(_restarting):
        calls.append(time.monotonic())
        first_done.set()

    started = time.monotonic()
    t = threading.Thread(
        target=lambda: server_boot.update_check_cadence(stop, lambda: False, interval=0.04, check=tick),
        daemon=True,
    )
    t.start()
    assert first_done.wait(2.0), "cadence did not tick after one interval"
    assert calls[0] - started >= 0.03
    stop.set()
    t.join(1.0)
    assert not t.is_alive(), "cadence did not stop promptly"

    # Stopping immediately runs zero ticks.
    stop_early = threading.Event()
    early_calls: list[int] = []
    t2 = threading.Thread(
        target=lambda: server_boot.update_check_cadence(stop_early, lambda: False, interval=60.0, check=lambda _: early_calls.append(1)),
        daemon=True,
    )
    t2.start()
    t0 = time.monotonic()
    stop_early.set()
    t2.join(1.0)
    assert not t2.is_alive() and early_calls == [] and (time.monotonic() - t0) < 0.5


# ---------------------------------------------------------------------------
# 2. Isolated probe fetch argv & publication (B7)
# ---------------------------------------------------------------------------

def test_probe_fetch_argv_pins_compat_flags_and_probe_refs(monkeypatch, managed):
    """The probe's refs are ordinary refs of the selected feed in the probe's own bare Git. Nothing the
    probe writes reaches the serving checkout or a linked worktree of the same repository."""
    captured_cmds: list[list[str]] = []
    real_run = git_ops._run_git_process_bounded

    def spy_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", spy_run)
    linked = managed.data.parent / "actor"
    _git(managed.local, "worktree", "add", "-q", str(linked), "-b", "actor")

    def linked_witness() -> str:
        return _git(linked, "show-ref", "--head", "--dereference")
    before = linked_witness()
    install_refs_before = managed.all_refs()
    assert _run() == ""
    fetch_cmds = [c for c in captured_cmds if "fetch" in c]
    assert len(fetch_cmds) == 1
    cmd = fetch_cmds[0]
    assert cmd[cmd.index("fetch") : cmd.index("--")] == ["fetch", "--quiet", "--no-tags", "--refmap=", "--prune"]
    assert "gc.auto=0" in cmd
    assert f"--git-dir={managed.data / 'state' / 'update-probe.git'}" in cmd[: cmd.index("fetch")]
    assert "+refs/heads/ouroboros:refs/heads/ouroboros" in cmd
    assert managed.notified == [1]
    assert managed.probe_refs() == {"refs/heads/ouroboros": managed.base}
    assert managed.all_refs() == install_refs_before
    assert linked_witness() == before

    # Control: the witness does see a repository-wide ref, so its silence above is not deafness.
    _git(managed.local, "update-ref", "refs/probe-control", managed.base)
    try:
        assert linked_witness() != before
    finally:
        _git(managed.local, "update-ref", "-d", "refs/probe-control")
    assert linked_witness() == before


def test_probe_writes_only_its_own_git_and_a_manual_check_owns_the_install_store(monkeypatch, managed, tmp_path):
    """Write footprint and counterfactual on real local Git. Positive control: a manual check writes the
    installation's Git (refs, FETCH_HEAD, objects). The probe: a fingerprint of the serving ``.git`` is
    identical before and after, the target exists only in the probe's own store, and a later passive read
    resolves it with no fetch and with the probe's objects lent to exactly those read children."""
    from ouroboros.gateway import control

    def fingerprint() -> str:
        digest = hashlib.sha256()
        for path in sorted(p for p in (managed.local / ".git").rglob("*") if p.is_file()):
            digest.update(str(path.relative_to(managed.local / ".git")).encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()

    real_run = git_ops._run_git_process_bounded

    # Positive control: the manual, fetching check owns the installation's Git and does write it.
    untouched = fingerprint()
    checked = control._checked_payload()
    assert checked["check_ok"] is True
    manual_before = fingerprint()
    assert manual_before != untouched
    install_refs_at_manual_check = managed.all_refs()
    assert managed.all_refs().get("refs/remotes/managed/ouroboros") == managed.base
    assert (managed.local / ".git" / "FETCH_HEAD").is_file()
    # A passive read alone writes nothing (it does not refresh the index under its optional lock).
    control._managed_update_payload(fetch=False, include_tags=False)
    assert fingerprint() == manual_before

    target = managed.push_branch("ouroboros", "dev build", **{"app.py": "A = 2\n"})
    probe = git_ops._update_source.probe_git_dir()
    probe_objects = probe / "objects"
    assert _run() == ""

    assert fingerprint() == manual_before, "the probe left the serving .git byte for byte as it was"
    assert managed.all_refs() == install_refs_at_manual_check
    assert install_refs_at_manual_check.get("refs/ouroboros-managed/tags/v1.0.0") == managed.base
    assert probe.is_dir() and "bare = true" in probe.joinpath("config").read_text()
    assert probe.parent == managed.data / "state" and managed.data in probe.parents

    # Counterfactual: the target is in the probe's store and is in the installation's store only after
    # a manual fetch brings its own copy (below).
    assert managed.probe_refs() == {"refs/heads/ouroboros": target}
    assert _git(probe, "cat-file", "-e", f"{target}^{{commit}}") == ""
    plain = subprocess.run(["git", "cat-file", "-e", f"{target}^{{commit}}"], cwd=managed.local, capture_output=True)
    assert plain.returncode != 0, "the installation's own object store must not hold a probe-only target"

    # The passive read resolves the probe-only target; only its read children are lent the objects.
    seen: list[tuple[str, dict | None]] = []

    def spy_run(cmd, **kwargs):
        seen.append((cmd[1] if len(cmd) > 1 else "", kwargs.get("env")))
        return real_run(cmd, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_ops, "_run_git_process_bounded", spy_run)
        passive = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive["available"] is True and passive["latest_sha"] == target and passive["behind"] == 1
    assert passive["latest_version"] == "1.0.0" and passive["checked_at"]
    assert seen, "the passive read ran Git"
    assert not {"fetch", "ls-remote", "pull", "merge", "reset", "rebase", "gc", "repack"} & {c.split()[0] for c, _ in seen}
    assert not any(c.startswith(("--git-dir=", "config", "update-ref", "init")) for c, _ in seen), \
        "a passive read never runs a probe-store command"
    lent = [(c, e) for c, e in seen if e and e.get("GIT_ALTERNATE_OBJECT_DIRECTORIES")]
    assert lent, "no read child was lent the probe's objects"
    for _cmd, env in lent:
        assert env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] == str(probe_objects)
        assert env["GIT_NO_LAZY_FETCH"] == "1"

    # A manual check afterwards fetches its own copy: its writer is never lent the probe's objects.
    control._checked_payload()
    assert managed.all_refs().get("refs/remotes/managed/ouroboros") == target
    moved = tmp_path / "probe-aside"
    probe.rename(moved)
    try:
        assert subprocess.run(["git", "cat-file", "-e", f"{target}^{{commit}}"], cwd=managed.local,
                              capture_output=True).returncode == 0, "install refs stand on the installation's objects"
    finally:
        moved.rename(probe)


@pytest.mark.parametrize("channel", ["stable", "qa", "development"])
def test_changed_probe_writes_cache_and_notifies_without_letter_description_or_model(monkeypatch, tmp_path, channel):
    from ouroboros.gateway import control

    env = _build_managed_repo(monkeypatch, tmp_path, channel=channel, initialize_state=True)
    monkeypatch.setattr(git_ops, "ensure_official_update_remote", _no("probe must not touch .git/config"))
    monkeypatch.setattr(git_ops, "git_fetch_bounded", _no("probe must not fetch install refs"))
    monkeypatch.setattr(git_ops, "list_official_update_tags", _no("probe must not read official tags"))
    monkeypatch.setattr(ul, "refresh_after_check", _no("probe must not write update_letter.json"))

    if channel == "stable":
        target = env.push_stable("v1.0.1", "release 1.0.1", **{"app.py": "A = 2\n", "VERSION": "1.0.1\n"})
    elif channel == "qa":
        target = env.push_branch("ouroboros-stable", "qa build", **{"app.py": "A = 2\n"})
    else:
        target = env.push_branch("ouroboros", "dev build", **{"app.py": "A = 2\n"})

    config_before = (env.local / ".git" / "config").read_bytes()
    install_refs_before = env.all_refs()
    fetch_head = env.local / ".git" / "FETCH_HEAD"
    fetch_head_before = fetch_head.read_bytes() if fetch_head.exists() else None

    assert _run() == ""
    assert env.notified == [1]
    assert (env.local / ".git" / "config").read_bytes() == config_before
    assert env.all_refs() == install_refs_before
    assert (fetch_head.read_bytes() if fetch_head.exists() else None) == fetch_head_before
    assert not ul.record_path(env.data).exists()
    assert not ul.material_path(env.data).exists()

    probe_refs = set(env.probe_refs())
    if channel == "development":
        assert probe_refs == {"refs/heads/ouroboros"}
    elif channel == "qa":
        assert probe_refs == {"refs/heads/ouroboros-stable"}
    else:
        assert {"refs/heads/main", "refs/heads/ouroboros-stable",
                "refs/tags/v1.0.1"} <= probe_refs
        assert all(k.startswith(("refs/heads/", "refs/tags/v")) for k in probe_refs)

    passive = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive["available"] is True
    assert passive["latest_sha"] == target
    assert passive["checked_at"]
    assert passive["behind"] == 1
    assert passive["latest_version"] == ("1.0.1" if channel == "stable" else "1.0.0")


def test_probe_only_announces_then_an_offline_press_binds_the_last_manual_range(monkeypatch, managed):
    from ouroboros.gateway import control

    admitted = []
    monkeypatch.setattr(control, "_admit_description_task", lambda _id, _text, meta: admitted.append(meta) or "")
    b = managed.push_branch("ouroboros", "build B", VERSION="1.0.1\n")
    b_key = {"base_sha": managed.base, "target_sha": b, "update_channel": "development",
             "target_ref": "managed/ouroboros"}

    def press():
        async def body():
            return {"mode": "offer", **b_key}

        with monkeypatch.context() as offline:
            offline.setattr(git_ops._update_source, "_git_network_bounded", _no("the press must not fetch"))
            return asyncio.run(control.api_update_description(SimpleNamespace(json=body)))

    assert _run() == ""
    passive = control._managed_update_payload(fetch=False, include_tags=False)
    assert (passive["latest_sha"], passive["latest_version"], passive["letter"]) == (b, "1.0.1", None)
    refused = press()
    assert (refused.status_code, json.loads(refused.body)["reason"]) == (503, "offer_unavailable")
    assert not admitted

    checked = control._checked_payload()
    assert checked["letter"]["material"]["key"] == b_key
    assert _run() == ""  # Another observation of B changes the check stamp, not the pins.
    response = press()
    assert response.status_code == 200 and json.loads(response.body)["key"] == b_key
    assert [meta["update_description"]["key"] for meta in admitted] == [b_key]

    c = managed.push_branch("ouroboros", "build C", VERSION="1.0.2\n")
    letter_before = ul.record_path(managed.data).read_bytes()
    assert _run() == ""
    response = press()
    assert (response.status_code, json.loads(response.body)["reason"]) == (409, "offer_changed")
    assert len(admitted) == 1 and ul.record_path(managed.data).read_bytes() == letter_before
    assert managed.probe_refs()["refs/heads/ouroboros"] == c
    assert managed.all_refs()["refs/remotes/managed/ouroboros"] == b


def test_unchanged_probe_refreshes_checked_at_and_notifies_once_more(monkeypatch, managed):
    """The same tip on a later probe: one fetch, only ``checked_at`` moves in the cache and one more
    ``update_progress_changed`` asks a connected page to read again (it may still show a failed manual
    check). A failed fetch or an unavailable state store afterwards publishes nothing."""
    import supervisor.state as supervisor_state

    managed.push_branch("ouroboros", "dev 1", **{"app.py": "A = 2\n"})
    stamps = iter(["2026-12-09T10:00:00Z", "2026-12-09T16:00:00Z", "2026-12-09T22:00:00Z"])
    monkeypatch.setattr(git_ops, "utc_now_iso", lambda: next(stamps))
    monkeypatch.setattr(ul, "refresh_after_check", _no("probe must not write letter"))

    assert _run() == ""
    assert managed.notified == [1]
    first_cache = dict(supervisor_state.load_state()["managed_update_cache"])
    assert first_cache["checked_at"] == "2026-12-09T10:00:00Z"

    # Second probe with nothing changed: 1 fetch, updates ONLY checked_at, 1 notify, 0 letter/material.
    fetches = 0
    real_fetch = git_ops._update_source.git_fetch_probe_bounded

    def count_fetch(*args, **kwargs):
        nonlocal fetches
        fetches += 1
        return real_fetch(*args, **kwargs)

    monkeypatch.setattr(git_ops._update_source, "git_fetch_probe_bounded", count_fetch)
    assert _run() == ""
    assert fetches == 1
    assert managed.notified == [1, 1], "an unchanged tip with a fresh checked_at still publishes one notice"
    second_cache = dict(supervisor_state.load_state()["managed_update_cache"])
    assert second_cache["checked_at"] == "2026-12-09T16:00:00Z"
    assert {k: v for k, v in second_cache.items() if k != "checked_at"} == {
        k: v for k, v in first_cache.items() if k != "checked_at"
    }
    assert not ul.record_path(managed.data).exists()
    assert not ul.material_path(managed.data).exists()

    # Third probe: the fetch fails, so nothing is published and no notice follows.
    monkeypatch.setattr(git_ops._update_source, "git_fetch_probe_bounded", lambda *_a, **_k: (128, "", "fatal"))
    assert _run() == ""
    monkeypatch.setattr(git_ops._update_source, "git_fetch_probe_bounded", real_fetch)
    with monkeypatch.context() as mp:
        mp.setattr(
            supervisor_state, "update_state_for",
            lambda *a, **k: (_ for _ in ()).throw(supervisor_state.StateUnavailable("lock_timeout", "update")),
        )
        assert _run() == ""
    assert managed.notified == [1, 1]
    assert supervisor_state.load_state()["managed_update_cache"] == second_cache


# ---------------------------------------------------------------------------
# 3. Subordination: yields to running check, drops on check started meanwhile
#    (including manual check whose state write failed), channel switch, owner busy
# ---------------------------------------------------------------------------

def test_probe_does_not_start_while_a_check_runs(monkeypatch, managed):
    from supervisor import git_ops_updates as gu

    monkeypatch.setattr(git_ops._update_source, "git_fetch_probe_bounded", _no("probe must not fetch while check runs"))
    with gu.fetching_update_check():
        assert _run() == "press"
    assert managed.notified == []

    # Boot check (fetch=True) also marks a check in flight so the probe yields during boot check.
    probe_answers = []
    real_compute = git_ops.compute_managed_update_status

    def spy_boot_compute(*, fetch=False):
        probe_answers.append(_run())
        return real_compute(fetch=fetch)

    monkeypatch.setattr(git_ops, "compute_managed_update_status", spy_boot_compute)
    assert git_ops.current_repo_dir() == managed.local
    notices = []
    server_boot.run_boot_update_check(True, notices.append)
    assert probe_answers == ["press"]
    assert notices == [{"type": "update_status_ready", "available": False, "check_ok": True}]


def test_probe_drops_when_manual_check_started_meanwhile_even_if_state_write_failed(monkeypatch, managed):
    """Astra 1: if a manual check started during the probe — even if its state write failed —
    the probe must drop its observation silently with no write and no notify."""
    import supervisor.state as supervisor_state
    from ouroboros.gateway import control

    sha_b = managed.push_branch("ouroboros", "build B", **{"app.py": "A = 2\n"})
    # Baseline cache holds an earlier state (empty) before the race.
    assert "managed_update_cache" not in supervisor_state.load_state()

    real_fetch_probe = git_ops._update_source.git_fetch_probe_bounded

    def probe_fetch_then_overlapping_manual_check(*args, **kwargs):
        res = real_fetch_probe(*args, **kwargs)
        # Newer commit C arrives; a manual check starts and confirms C while its state.json write fails.
        managed.push_branch("ouroboros", "build C", **{"app.py": "A = 3\n"})
        with monkeypatch.context() as mp:
            mp.setattr(
                supervisor_state, "update_state_for",
                lambda *a, **k: (_ for _ in ()).throw(supervisor_state.StateUnavailable("lock_timeout", "update")),
            )
            manual = control._checked_payload()
        assert manual["check_ok"] is True
        assert manual["latest_sha"] != sha_b and manual["letter"] is None
        assert any("check could not be saved" in w for w in manual["warnings"])
        return res

    monkeypatch.setattr(git_ops._update_source, "git_fetch_probe_bounded", probe_fetch_then_overlapping_manual_check)
    # Restore count after manual check's own notify so we check only whether the probe notifies.
    notify_before = len(managed.notified)
    assert _run() == "press"
    assert len(managed.notified) == notify_before + 1, "only the manual check notified; the dropped probe did not"
    assert "managed_update_cache" not in supervisor_state.load_state(), "probe must not write B after manual check started"
    # The manual check knew C, but without its own cache receipt it publishes no range facts or material
    # (CLIENT_CONTRACT §15): a later offer press must not treat an unrecorded check as the last one.
    assert ul.read_record(managed.data) is None and not ul.material_path(managed.data).exists()


def test_unsaved_manual_check_says_so_and_keeps_the_saved_receipt_of_the_last_check(monkeypatch, managed):
    """A manual check of C whose state.json write fails keeps C's facts in its answer and says it was not saved;
    the description record and the cache stay the last saved check's (B), so no range of C is offered as described
    and B's range is not presented as C's (CLIENT_CONTRACT §15)."""
    import supervisor.state as supervisor_state
    from ouroboros.gateway import control

    sha_b = managed.push_branch("ouroboros", "build B", **{"app.py": "A = 2\n"})
    saved = control._checked_payload()
    assert saved["check_ok"] is True and saved["latest_sha"] == sha_b
    warning = "This update check could not be saved. Other windows may show an older result."
    assert warning not in saved["warnings"] and "check_saved" not in saved
    before = ul.read_record(managed.data)
    assert before["checked_key"]["target_sha"] == sha_b and before["material"]["key"]["target_sha"] == sha_b

    sha_c = managed.push_branch("ouroboros", "build C", **{"app.py": "A = 3\n"})
    with monkeypatch.context() as mp:
        mp.setattr(
            supervisor_state, "update_state_for",
            lambda *a, **k: (_ for _ in ()).throw(supervisor_state.StateUnavailable("lock_timeout", "update")),
        )
        unsaved = control._checked_payload()
    assert (unsaved["check_ok"], unsaved["latest_sha"], unsaved["available"]) == (True, sha_c, True)
    assert unsaved["check_saved"] is False
    assert warning in unsaved["warnings"]
    # Nothing of C was recorded: the letter still names B's range, which the panel does not offer for C.
    assert unsaved["letter"]["checked_key"]["target_sha"] == sha_b
    assert ul.read_record(managed.data) == before
    assert supervisor_state.load_state()["managed_update_cache"]["latest_sha"] == sha_b


@pytest.mark.parametrize("scenario", ["first-press", "older-record", "admission-unknown"])
def test_check_and_describe_after_an_unsaved_check_says_so_and_what_became_of_the_request(
        monkeypatch, managed, scenario):
    """With no description record nothing is requested, and the refusal still says the check was not saved and what it
    found. Over a record of an earlier B the one writer is for C, the update this press found (CLIENT_CONTRACT §15)."""
    import supervisor.state as supervisor_state
    from ouroboros.gateway import control

    admitted = []

    def admit(_id, _text, meta):
        admitted.append(meta)
        if scenario == "admission-unknown":
            raise OSError("Admission did not answer")
        return ""

    monkeypatch.setattr(control, "_admit_description_task", admit)

    async def body():
        return {"mode": "latest"}

    if scenario != "first-press":
        managed.push_branch("ouroboros", "build B", VERSION="1.0.1\n")
        assert control._checked_payload()["check_ok"] is True
    sha_c = managed.push_branch("ouroboros", "build C", VERSION="1.0.2\n")
    with monkeypatch.context() as mp:
        mp.setattr(
            supervisor_state, "update_state_for",
            lambda *a, **k: (_ for _ in ()).throw(supervisor_state.StateUnavailable("lock_timeout", "update")),
        )
        response = asyncio.run(control.api_update_description(SimpleNamespace(json=body)))
    reply = json.loads(response.body)
    if scenario == "admission-unknown":
        assert (response.status_code, reply["check_saved"], reply["available"]) == (500, False, True)
        assert reply["update_channel"] == "development"  # the channel that check read, so a page holding another ignores it
        assert reply["latest_short_sha"] and sha_c.startswith(reply["latest_short_sha"])
        assert "reason" not in reply and len(admitted) == 1  # no confirmed refusal, no repeat
    elif scenario == "older-record":
        assert (response.status_code, reply["status"], reply["key"]["target_sha"]) == (200, "queued", sha_c)
        assert reply["update"]["check_saved"] is False and reply["task_id"]
        assert [meta["update_description"]["key"]["target_sha"] for meta in admitted] == [sha_c]
    else:
        assert (response.status_code, reply["reason"]) == (503, "request_not_recorded")
        assert (reply["check_saved"], reply["available"], reply["latest_version"]) == (False, True, "1.0.2")
        assert reply["update_channel"] == "development"
        assert sha_c.startswith(reply["latest_short_sha"]) and reply["latest_short_sha"]
        assert admitted == [] and ul.read_record(managed.data) is None


def test_probe_drops_when_channel_switched_just_before_publication(monkeypatch, managed):
    """Astra 2: channel switched right before the state callback mutates state.json -> probe drops with no write/notify."""
    import supervisor.state as supervisor_state

    managed.push_branch("ouroboros", "dev build", **{"app.py": "A = 2\n"})
    real_update = supervisor_state.update_state_for
    writes = 0

    def switch_channel_on_lock(drive_root, mutator, **kwargs):
        nonlocal writes
        monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", "stable")

        def wrapped(saved):
            mutator(saved)
            nonlocal writes
            writes += 1

        return real_update(drive_root, wrapped, **kwargs)

    monkeypatch.setattr(supervisor_state, "update_state_for", switch_channel_on_lock)
    assert _run() == ""
    assert writes == 0, "mutator must abort before saving when channel switched"
    assert managed.notified == []
    assert "managed_update_cache" not in supervisor_state.load_state()


@pytest.mark.parametrize("busy_kind", ["update_lock_flag", "active_tx", "progress_active", "progress_restart", "restarting"])
def test_probe_yields_when_owner_is_busy_both_before_fetch_and_at_publish(monkeypatch, managed, busy_kind):
    import supervisor.state as supervisor_state
    from ouroboros.gateway import update_progress
    from supervisor import update_merge

    managed.push_branch("ouroboros", "dev build", **{"app.py": "A = 2\n"})

    def set_busy(mp):
        if busy_kind == "update_lock_flag":
            mp.setattr(update_merge, "_UPDATE_LOCK_HELD", True)
        elif busy_kind == "active_tx":
            mp.setattr(update_merge, "active_update_tx", lambda: {"phase": "applying_merge"})
        elif busy_kind == "progress_active":
            mp.setattr(update_progress, "snapshot", lambda tx=None: {"current_generation": True, "active": True})
        elif busy_kind == "progress_restart":
            mp.setattr(update_progress, "snapshot", lambda tx=None: {
                "current_generation": True, "active": False, "restart_required": True, "result": "restart_required",
            })

    # 1. Busy before start: probe does not even fetch.
    with monkeypatch.context() as mp:
        mp.setattr(git_ops._update_source, "git_fetch_probe_bounded", _no("busy probe must not fetch"))
        set_busy(mp)
        assert _run(restarting=lambda: busy_kind == "restarting") == "owner"
    assert managed.notified == []

    # 2. Becomes busy right before publish inside state callback: probe drops with no write or notify.
    real_fetch = git_ops._update_source.git_fetch_probe_bounded
    restarting_flag = [False]
    with monkeypatch.context() as mp:
        def become_busy_after_fetch(*args, **kwargs):
            res = real_fetch(*args, **kwargs)
            set_busy(mp)
            if busy_kind == "restarting":
                restarting_flag[0] = True
            return res

        mp.setattr(git_ops._update_source, "git_fetch_probe_bounded", become_busy_after_fetch)
        assert _run(restarting=lambda: restarting_flag[0]) == "owner"
    assert managed.notified == []
    assert "managed_update_cache" not in supervisor_state.load_state()


# ---------------------------------------------------------------------------
# 4. Stable target validation (Astra 3), failed fetch INFO log (S3), uninitialized state (S5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("packed", [False, True], ids=["loose", "packed"])
def test_manual_check_replaces_a_legacy_nested_release_name(monkeypatch, tmp_path, packed):
    from ouroboros.gateway import control
    from supervisor.update_source import MANAGED_TAG_NAMESPACE as index

    env = _build_managed_repo(monkeypatch, tmp_path, channel="stable")
    _git(env.local, "remote", "set-url", "managed", env.official.as_uri())
    _git(env.official, "tag", "v1.0.1/rc", env.base)
    _git(env.official, "tag", "v1.9.0/notes", env.base)
    _git(env.local, "fetch", "--no-tags", "--refmap=", "managed", f"+refs/tags/v*:{index}/v*")
    _git(env.local, "tag", "v1.0.1/notes", env.base)
    if packed:
        _git(env.local, "pack-refs", "--all")
    _git(env.official, "tag", "-d", "v1.0.1/rc")
    release = env.push_stable("v1.0.1", "release 1.0.1", VERSION="1.0.1")

    result = control._checked_payload()
    assert result["latest_sha"] == release, result.get("warnings")
    assert result["target_ref"] == f"{index}/v1.0.1"
    assert result["checked_at"]
    actual = env.all_refs()
    assert f"{index}/v1.0.1/rc" not in actual
    assert actual[f"{index}/v1.9.0/notes"] == actual["refs/tags/v1.0.1/notes"] == env.base


def test_manual_check_keeps_the_advertised_spelling_of_a_renamed_prerelease(managed):
    from ouroboros.gateway import control
    from supervisor.update_source import MANAGED_TAG_NAMESPACE as index

    old, new = "v1.0.1-rc.1", "v1.0.1-RC.1"
    _git(managed.local, "remote", "set-url", "managed", managed.official.as_uri())
    _git(managed.local, "update-ref", f"{index}/{old}", managed.base)
    _git(managed.local, "tag", old, managed.base)
    target = managed.push_branch("ouroboros", "new spelling", tag=new, VERSION="1.0.1-rc.1")

    result = control._checked_payload()
    assert result["latest_sha"] == target, result.get("warnings")
    assert result["check_ok"] is True
    actual = managed.all_refs()
    assert f"{index}/{old}" not in actual and actual[f"{index}/{new}"] == target
    assert actual[f"refs/tags/{old}"] == managed.base and f"refs/tags/{new}" not in actual


def test_stable_v101_stays_offered_after_unpublished_v102_probe_fetch(monkeypatch, tmp_path):
    """Astra 3: Stable v1.0.1 is published, then a later probe fetches v1.0.2 into probe refs
    without publishing v1.0.2. Passive GET /api/update/status must STILL offer v1.0.1."""
    import supervisor.state as supervisor_state
    from ouroboros.gateway import control

    env = _build_managed_repo(monkeypatch, tmp_path, channel="stable", initialize_state=True)
    sha_101 = env.push_stable("v1.0.1", "release 1.0.1", **{"app.py": "A = 2\n", "VERSION": "1.0.1\n"})

    assert _run() == ""
    assert env.notified == [1]
    before = control._managed_update_payload(fetch=False, include_tags=False)
    assert before["available"] is True
    assert before["latest_sha"] == sha_101
    assert before["target_ref"] == "refs/ouroboros-managed/tags/v1.0.1"
    assert before["checked_at"]

    # Now v1.0.2 lands upstream; probe fetches v1.0.2 into the worktree's probe refs, but publish fails (lock timeout).
    sha_102 = env.push_stable("v1.0.2", "release 1.0.2", **{"app.py": "A = 3\n", "VERSION": "1.0.2\n"})
    with monkeypatch.context() as mp:
        mp.setattr(
            supervisor_state, "update_state_for",
            lambda *a, **k: (_ for _ in ()).throw(supervisor_state.StateUnavailable("lock_timeout", "update")),
        )
        assert _run() == ""

    assert env.notified == [1], "a probe whose record the state store did not commit publishes nothing"
    assert env.probe_refs().get("refs/tags/v1.0.2") == sha_102
    assert env.probe_refs().get("refs/tags/v1.0.1") == sha_101

    # Passive read validates the specific published tag v1.0.1 — never searching probe refs for v1.0.2.
    after = control._managed_update_payload(fetch=False, include_tags=False)
    assert after["available"] is True
    assert after["latest_sha"] == sha_101
    assert after["target_ref"] == "refs/ouroboros-managed/tags/v1.0.1"
    assert after["checked_at"] == before["checked_at"]

    # If the published tag v1.0.1 is moved to another commit, passive read falls back to "needs a check".
    _git(git_ops._update_source.probe_git_dir(), "update-ref", "refs/tags/v1.0.1", sha_102)
    invalidated = control._managed_update_payload(fetch=False, include_tags=False)
    assert invalidated["available"] is False
    assert not invalidated.get("checked_at")
    assert "official_status_requires_check" in invalidated["warnings"]


def test_stable_passive_read_rejects_stale_cache_when_install_refs_hold_newer_release(monkeypatch, tmp_path):
    """3A + (a) + (b) on real local Git:
    (a) probe publishes v1.0.1 newer than install refs' v1.0.0 -> passive read offers v1.0.1;
    (b) probe fetches v1.0.2 into probe refs without publishing -> passive read keeps offering v1.0.1;
    (3A) manual check fetches v1.0.2 into install refs while state.json save fails -> passive read
         must NOT serve stale v1.0.1; it matches base 2d7b84bb ("needs a check" on v1.0.2).
    """
    import supervisor.state as supervisor_state
    from ouroboros.gateway import control

    env = _build_managed_repo(monkeypatch, tmp_path, channel="stable", initialize_state=True)
    # Seed install refs with v1.0.0 via a real manual check first.
    initial_check = control._checked_payload()
    assert initial_check["target_ref"] == "refs/ouroboros-managed/tags/v1.0.0"
    assert env.all_refs().get("refs/ouroboros-managed/tags/v1.0.0") == env.base

    # (a) Probe discovers and publishes v1.0.1 (newer than install refs' v1.0.0).
    sha_101 = env.push_stable("v1.0.1", "release 1.0.1", **{"app.py": "A = 101\n", "VERSION": "1.0.1\n"})
    assert _run() == ""
    passive_a = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive_a["available"] is True
    assert passive_a["target_ref"] == "refs/ouroboros-managed/tags/v1.0.1"
    assert passive_a["latest_sha"] == sha_101
    assert passive_a.get("from_cache") is True
    assert passive_a.get("checked_at")

    # (b) Probe fetches v1.0.2 into probe refs, then aborts before publishing.
    sha_102 = env.push_stable("v1.0.2", "release 1.0.2", **{"app.py": "A = 102\n", "VERSION": "1.0.2\n"})
    real_fetch_probe = git_ops._update_source.git_fetch_probe_bounded
    fetched = {"done": False}

    def fetch_then_busy(*args, **kwargs):
        out = real_fetch_probe(*args, **kwargs)
        fetched["done"] = True
        return out

    with monkeypatch.context() as mp:
        mp.setattr(git_ops._update_source, "git_fetch_probe_bounded", fetch_then_busy)
        assert _run(restarting=lambda: fetched["done"]) == "owner"
    assert env.probe_refs().get("refs/tags/v1.0.2") == sha_102
    passive_b = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive_b["available"] is True
    assert passive_b["target_ref"] == "refs/ouroboros-managed/tags/v1.0.1"
    assert passive_b["latest_sha"] == sha_101

    # (3A) Manual check fetches v1.0.2 into install refs, while state.json write fails.
    with monkeypatch.context() as mp:
        mp.setattr(
            supervisor_state, "update_state_for",
            lambda *a, **k: (_ for _ in ()).throw(supervisor_state.StateUnavailable("lock_timeout", "update")),
        )
        manual = control._checked_payload()
    assert manual["target_ref"] == "refs/ouroboros-managed/tags/v1.0.2"
    assert env.all_refs().get("refs/ouroboros-managed/tags/v1.0.2") == sha_102

    passive_3a = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive_3a["target_ref"] == "refs/ouroboros-managed/tags/v1.0.2"
    assert passive_3a["available"] is False
    assert passive_3a["latest_sha"] == ""
    assert not passive_3a.get("checked_at")
    assert not passive_3a.get("from_cache")
    assert "official_status_requires_check" in passive_3a["warnings"]


def test_stable_target_matches_rejects_retargeted_tag_across_namespaces(monkeypatch, tmp_path):
    """3B on real local Git: a release tag must match target_sha in every namespace where it exists
    (the background probe's own Git and the managed install refs); if retargeted in either,
    stable_target_matches returns False."""
    import supervisor.state as supervisor_state
    from ouroboros.gateway import control

    env = _build_managed_repo(monkeypatch, tmp_path, channel="stable", initialize_state=True)
    probe_read, serving_read = git_ops._update_source.probe_readers()
    sha_old = env.push_stable("v1.0.1", "release 1.0.1", **{"app.py": "A = 101\n", "VERSION": "1.0.1\n"})
    assert _run() == ""
    assert git_ops._update_source.stable_target_matches(
        "managed", "refs/ouroboros-managed/tags/v1.0.1", sha_old,
        capture=serving_read, probe_capture=probe_read,
    ) is True

    # Upstream retargets v1.0.1; manual check updates managed install refs while state.json write fails.
    sha_hotfix = env.push_stable(
        "v1.0.1", "release 1.0.1 hotfix", force_tag=True, **{"app.py": "A = 1011\n", "VERSION": "1.0.1\n"}
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            supervisor_state, "update_state_for",
            lambda *a, **k: (_ for _ in ()).throw(supervisor_state.StateUnavailable("lock_timeout", "update")),
        )
        control._checked_payload()
    assert env.all_refs().get("refs/ouroboros-managed/tags/v1.0.1") == sha_hotfix
    assert env.probe_refs().get("refs/tags/v1.0.1") == sha_old

    # Cross-namespace disagreement rejects BOTH old and hotfix in stable_target_matches.
    assert git_ops._update_source.stable_target_matches(
        "managed", "refs/ouroboros-managed/tags/v1.0.1", sha_old,
        capture=serving_read, probe_capture=probe_read,
    ) is False
    assert git_ops._update_source.stable_target_matches(
        "managed", "refs/ouroboros-managed/tags/v1.0.1", sha_hotfix,
        capture=serving_read, probe_capture=probe_read,
    ) is False

    passive = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive["available"] is False
    assert passive["latest_sha"] == ""
    assert not passive.get("checked_at")
    assert not passive.get("from_cache")

    # Once both namespaces agree on sha_hotfix (after a probe refresh), stable_target_matches passes.
    assert _run() == ""
    assert env.probe_refs().get("refs/tags/v1.0.1") == sha_hotfix
    assert git_ops._update_source.stable_target_matches(
        "managed", "refs/ouroboros-managed/tags/v1.0.1", sha_hotfix,
        capture=serving_read, probe_capture=probe_read,
    ) is True


@pytest.mark.parametrize("rc, stderr, category", [
    (128, "fatal: unable to access 'https://alice:tok'enSecret99@example.invalid/repo.git/': 403\nsecond line", "error"),
    (124, "git fetch exceeded 30s and was terminated", "timeout"),
])
def test_failed_fetch_writes_nothing_and_logs_one_category_line_without_remote_text(monkeypatch, managed, caplog, rc, stderr, category):
    """The automatic probe's failure line names a category only: the remote's stderr (which may carry
    URL userinfo) never reaches the log. A manual check keeps its own diagnostics."""
    import supervisor.state as supervisor_state

    monkeypatch.setattr(git_ops._update_source, "git_fetch_probe_bounded", lambda *_a, **_k: (rc, "", stderr))

    with caplog.at_level(logging.INFO, logger="supervisor.git_ops"):
        assert _run() == ""

    assert managed.notified == []
    assert "managed_update_cache" not in supervisor_state.load_state()
    info_records = [r for r in caplog.records if r.levelno == logging.INFO and "probe fetch failed" in r.getMessage()]
    assert len(info_records) == 1
    msg = info_records[0].getMessage()
    assert msg == f"background update probe fetch failed ({category})"


def test_uninitialized_state_publishes_nothing(monkeypatch, tmp_path):
    """S5: before state.json initialization, the probe publishes nothing and creates no state files."""
    import supervisor.state as supervisor_state
    from ouroboros.gateway import control

    env = _build_managed_repo(monkeypatch, tmp_path, channel="development", initialize_state=False)
    env.push_branch("ouroboros", "dev build", **{"app.py": "A = 2\n"})
    state_json = env.data / "state" / "state.json"
    init_witness = env.data / "state" / "state.initialized.json"
    assert supervisor_state.read_state(env.data).quality == "uninitialized"

    assert _run() == ""
    assert env.notified == []
    assert not state_json.exists() and not init_witness.exists()
    passive = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive["available"] is False
    assert not passive.get("checked_at")



def test_probe_store_holds_the_feeds_it_fetched_and_inherits_no_location_variable(monkeypatch, managed, tmp_path):
    """Each probe selects one feed and keeps its own refs. Even an install with repository-location
    overrides starts the bare store's real commands without them, and never writes to the named stores."""
    us = git_ops._update_source
    foreign = tmp_path / "foreign.git"
    _git(tmp_path, "init", "-q", "--bare", str(foreign))
    install_refs = managed.all_refs()
    local_config = (managed.local / ".git" / "config").read_bytes()
    observed = []
    real_run = git_ops._run_git_process_bounded

    def observe(cmd, **kwargs):
        observed.append((cmd, kwargs["env"]))
        return real_run(cmd, **kwargs)

    with monkeypatch.context() as mp:
        mp.setenv("GIT_OBJECT_DIRECTORY", str(foreign / "objects"))
        mp.setenv("GIT_DIR", str(managed.local / ".git"))
        mp.setattr(git_ops, "_run_git_process_bounded", observe)
        assert us.git_fetch_probe_bounded(str(managed.official), update_channel="development")[0] == 0
    assert len(observed) == 2 and "init" in observed[0][0] and "fetch" in observed[1][0]
    assert all(not ({"GIT_DIR", "GIT_OBJECT_DIRECTORY"} & env.keys()) for _, env in observed)
    assert managed.probe_refs() == {"refs/heads/ouroboros": managed.base}
    assert not any(p.is_file() for p in (foreign / "objects").rglob("*"))
    assert managed.all_refs() == install_refs
    assert (managed.local / ".git" / "config").read_bytes() == local_config

    stable_tip = managed.push_stable("v1.0.1", "release 1.0.1", **{"app.py": "A = 2\n", "VERSION": "1.0.1\n"})
    assert us.git_fetch_probe_bounded(str(managed.official), update_channel="stable") == (0, "", "")
    assert managed.probe_refs() == {
        "refs/heads/main": stable_tip, "refs/heads/ouroboros-stable": stable_tip,
        "refs/heads/ouroboros": managed.base, "refs/tags/v1.0.0": managed.base, "refs/tags/v1.0.1": stable_tip,
    }
    assert managed.all_refs() == install_refs


def test_passive_read_never_fetches_and_a_missing_probe_store_leaves_its_facts_unresolved(monkeypatch, managed):
    """(1) A read lent the probe's objects cannot fetch a missing object (a partial-style checkout would
    otherwise ask its promisor remote). (2) When the probe's store is gone, so is the evidence for its cached
    tip: the passive read says a check is needed and claims neither availability nor a check time."""
    from ouroboros.gateway import control

    target = managed.push_branch("ouroboros", "dev build", **{"app.py": "A = 2\n"})
    assert _run() == ""
    passive = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive["available"] is True and passive["latest_sha"] == target

    # (2) the store disappears (a cleanup, a different data root): no borrowed objects, no stale verdict.
    aside = managed.data / "state" / "gone.git"
    git_ops._update_source.probe_git_dir().rename(aside)
    try:
        lost = control._managed_update_payload(fetch=False, include_tags=False)
    finally:
        aside.rename(git_ops._update_source.probe_git_dir())
    assert lost["available"] is False and lost["latest_sha"] == ""
    assert not lost.get("checked_at") and not lost.get("from_cache")
    assert "official_status_requires_check" in lost["warnings"]


    # (1) A read lent the probe's objects cannot fetch a missing object. Counterfactual first: with the
    # checkout declaring that promisor remote, an ordinary read really does fetch a missing blob and so
    # writes the serving object store. The same kind of read with the probe's objects lent neither
    # fetches nor writes.
    def objects_written() -> str:
        return hashlib.sha256(b"".join(sorted(p.read_bytes() for p in (managed.local / ".git/objects").rglob("*")
                                                if p.is_file()))).hexdigest()

    _git(managed.local, "config", "extensions.partialClone", "managed")
    _git(managed.local, "config", "remote.managed.promisor", "true")
    blob = _git(managed.official, "rev-parse", f"{target}:app.py")
    before_plain = objects_written()
    plain = git_ops.git_capture(["git", "cat-file", "-p", blob])
    assert plain[0] == 0 and plain[1] == "A = 2", plain  # lazily fetched: the ordinary read reached the remote
    assert objects_written() != before_plain
    qa_build = managed.push_branch("ouroboros-stable", "qa build", **{"app.py": "A = 3\n"})
    qa_blob = _git(managed.official, "rev-parse", f"{qa_build}:app.py")
    before_guarded = objects_written()
    guarded = git_ops._update_source.read_serving_git(
        ["git", "cat-file", "-p", qa_blob],
        extra_objects=git_ops._update_source.probe_objects_dir())
    assert guarded[0] != 0 and "A = 3" not in guarded[1], guarded
    assert objects_written() == before_guarded, "the lent read fetched nothing into the serving store"


def test_manual_check_record_is_served_while_no_probe_store_exists(monkeypatch, managed):
    """A record the owner's own Check wrote has its tip on the installation's objects and no probe
    behind it. A passive read keeps serving it while the probe's store does not exist: nothing is
    lent, nothing is fetched and the serving ``.git`` is untouched (compatibility for records written
    before the background probe, or by installations that never ran it)."""
    from ouroboros.gateway import control

    def fingerprint() -> str:
        digest = hashlib.sha256()
        for path in sorted(p for p in (managed.local / ".git").rglob("*") if p.is_file()):
            digest.update(str(path.relative_to(managed.local / ".git")).encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()

    target = managed.push_branch("ouroboros", "dev build", **{"app.py": "A = 2\n"})
    checked = control._checked_payload()
    assert checked["check_ok"] is True and checked["latest_sha"] == target and checked["checked_at"]
    assert git_ops.load_state()["managed_update_cache"]["latest_sha"] == target
    assert managed.probe_refs() == {}
    assert git_ops._update_source.probe_objects_dir() is None

    before = fingerprint()
    real_run = git_ops._run_git_process_bounded
    seen: list[tuple[list, dict | None]] = []

    def spy_run(cmd, **kwargs):
        seen.append((cmd, kwargs.get("env")))
        return real_run(cmd, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_ops, "_run_git_process_bounded", spy_run)
        passive = control._managed_update_payload(fetch=False, include_tags=False)
    assert passive["available"] is True and passive["latest_sha"] == target and passive["behind"] == 1
    assert passive["from_cache"] is True and passive["checked_at"] == checked["checked_at"]
    assert seen, "the passive read ran Git"
    assert not {"fetch", "ls-remote", "pull", "merge", "reset", "rebase", "gc", "repack",
                "config", "update-ref", "init"} & {c[1] for c, _ in seen}
    assert not any(e and e.get("GIT_ALTERNATE_OBJECT_DIRECTORIES") for _c, e in seen), \
        "with no probe store there is nothing to lend"
    comparisons = [e for c, e in seen if c[1] in {"merge-base", "rev-list"}]
    assert comparisons and all(e.get("GIT_NO_LAZY_FETCH") == "1" for e in comparisons)
    version_reads = [e for c, e in seen if c[:2] == ["git", "show"] and c[-1] == f"{target}:VERSION"]
    assert version_reads and all(e and e.get("GIT_NO_LAZY_FETCH") == "1" for e in version_reads)
    assert fingerprint() == before
    assert managed.probe_refs() == {}


# ---------------------------------------------------------------------------
# 5. Off-loop POST /api/git/promote (kept per S1)
# ---------------------------------------------------------------------------

def test_api_git_promote_runs_off_the_event_loop(monkeypatch, managed):
    from ouroboros.gateway import control

    loop_thread = threading.current_thread()
    worker_threads: list[threading.Thread] = []
    real_promote = git_ops.promote_branch_exact

    def tracked_promote(dev, stable, push_remote=False):
        worker_threads.append(threading.current_thread())
        return real_promote(dev, stable, push_remote=push_remote)

    monkeypatch.setattr(git_ops, "promote_branch_exact", tracked_promote)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        runtime_branch_defaults=lambda: ("ouroboros", "ouroboros-stable"),
    )))
    response = asyncio.run(control.api_git_promote(request))
    assert response.status_code == 200
    assert worker_threads and worker_threads[0] is not loop_thread
