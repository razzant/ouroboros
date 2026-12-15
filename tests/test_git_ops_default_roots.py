"""D13 pin: supervisor/git_ops pre-init roots follow the OUROBOROS_* env.

The defect class (issue #455): ``git_ops.REPO_DIR`` / ``DRIVE_ROOT`` were
hardcoded ``~/Ouroboros`` defaults, resolved once and blind to the env, so a
fully env-isolated process still wrote ``managed_update_stash_restored
(context=test)`` into the LIVE ``data/logs/supervisor.jsonl`` through
``update_merge._log_supervisor``. Pre-init the roots now resolve PER CALL from
the env via the config path SSOT (module ``__getattr__``); ``init()``, worker
rebinds and test monkeypatches pin them as real module attributes.
"""

import os
import pathlib
import subprocess
import sys

import pytest

import supervisor.git_ops as git_ops
import supervisor.update_merge as update_merge

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

_UNSET = object()


def _unpin(request, name: str) -> None:
    """Remove a pinned root attribute for the test, restoring it afterwards.

    ``monkeypatch.delattr`` cannot do this: module ``__getattr__`` makes
    ``hasattr`` true while the attribute is absent from ``__dict__``.
    """
    saved = git_ops.__dict__.get(name, _UNSET)
    git_ops.__dict__.pop(name, None)

    def _restore():
        git_ops.__dict__.pop(name, None)
        if saved is not _UNSET:
            setattr(git_ops, name, saved)

    request.addfinalizer(_restore)


def test_unpinned_roots_follow_env_per_call(request, monkeypatch, tmp_path):
    _unpin(request, "DRIVE_ROOT")
    _unpin(request, "REPO_DIR")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "iso-data"))
    monkeypatch.setenv("OUROBOROS_REPO_DIR", str(tmp_path / "iso-repo"))
    assert git_ops.DRIVE_ROOT == tmp_path / "iso-data"
    assert git_ops.REPO_DIR == tmp_path / "iso-repo"
    # PER CALL: a later env change is followed, not cached.
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "late-data"))
    assert git_ops.DRIVE_ROOT == tmp_path / "late-data"
    assert git_ops.current_drive_root() == tmp_path / "late-data"


def test_pinned_roots_win_over_env(monkeypatch, tmp_path):
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "pinned")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "env-root"))
    assert git_ops.DRIVE_ROOT == tmp_path / "pinned"
    assert git_ops.current_drive_root() == tmp_path / "pinned"


def test_log_supervisor_writes_into_env_root_when_unpinned(request, monkeypatch, tmp_path):
    """The issue #455 writer path itself: _log_supervisor lands in the env root."""
    _unpin(request, "DRIVE_ROOT")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "iso"))
    update_merge._log_supervisor({"type": "hermetic_probe", "context": "test"})
    probe = tmp_path / "iso" / "logs" / "supervisor.jsonl"
    assert probe.is_file()
    assert "hermetic_probe" in probe.read_text(encoding="utf-8")


def test_pre_isolation_import_still_writes_isolated_root(tmp_path):
    """Red on the pre-fix tree: all four OUROBOROS_* set, module imported, and
    the write STILL went to the (fake) home live root instead of the isolated
    one — the exact issue #455 reproduction, hermetic via a throwaway HOME."""
    fake_home = tmp_path / "home"
    iso = tmp_path / "iso"
    fake_home.mkdir()
    env = {**os.environ,
           "HOME": str(fake_home),
           "OUROBOROS_APP_ROOT": str(iso),
           "OUROBOROS_REPO_DIR": str(iso / "repo"),
           "OUROBOROS_DATA_DIR": str(iso / "data"),
           "OUROBOROS_SETTINGS_PATH": str(iso / "data" / "settings.json")}
    env.pop("OUROBOROS_PYTEST_ACTIVE", None)
    env.pop("OUROBOROS_TEST_LIVE_DATA_ROOT", None)
    script = (
        "import supervisor.update_merge as um\n"
        "um._log_supervisor({'type': 'hermetic_probe', 'context': 'test'})\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=str(REPO_ROOT), env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    live_shaped = fake_home / "Ouroboros" / "data"
    leaked = [str(p) for p in live_shaped.rglob("*") if p.is_file()] if live_shaped.exists() else []
    assert not leaked, f"write leaked into the live-shaped root: {leaked}"
    assert (iso / "data" / "logs" / "supervisor.jsonl").is_file()


def test_record_checkout_facts_and_state_respect_split_git_ops_drive_root(monkeypatch, tmp_path):
    """Regression for the 2026-12-01 roll_check incident: when git_ops.DRIVE_ROOT points at
    root B while supervisor.state remains bound to root A, checkout facts and state locks must
    operate strictly on root B and never mutate root A's state.json or state.last_good.json."""
    import json
    from supervisor import git_ops_reset, state as sup_state

    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_uninit = tmp_path / "root_uninit"
    for r in (root_a, root_b, root_uninit):
        r.mkdir(parents=True, exist_ok=True)

    # Initialize A and B independently; bind module-global state to A.
    sup_state.init(root_b)
    sup_state.save_state({"current_branch": "ouroboros", "current_sha": "b" * 40})
    sup_state.init(root_a)
    sup_state.save_state({"current_branch": "ouroboros", "current_sha": "a" * 40})
    before_a_primary = (root_a / "state" / "state.json").read_bytes()
    before_a_backup = (root_a / "state" / "state.last_good.json").read_bytes()

    # Rebind ONLY git_ops.DRIVE_ROOT to B (the exact roll_check.py split):
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root_b)
    git_ops_reset._record_checkout_facts({"current_branch": "master", "current_sha": "6" * 40},
                                         invalidate_bootstrap=False)

    assert (root_a / "state" / "state.json").read_bytes() == before_a_primary
    assert (root_a / "state" / "state.last_good.json").read_bytes() == before_a_backup
    saved_b = json.loads((root_b / "state" / "state.json").read_text(encoding="utf-8"))
    assert saved_b["current_branch"] == "master"
    assert saved_b["current_sha"] == "6" * 40
    # Uninitialized foreign root B must fail closed cleanly (logged, never mutates A or creates state in uninit):
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root_uninit)
    git_ops_reset._record_checkout_facts({"current_branch": "master", "current_sha": "7" * 40},
                                         invalidate_bootstrap=False)
    assert (root_a / "state" / "state.json").read_bytes() == before_a_primary
    assert not (root_uninit / "state" / "state.json").exists()


def _launch(tmp_path, monkeypatch=None, *, git=False):
    """Synthetic launch tuple: ``app/repo`` and ``app/data`` exported, plus an unrelated repository and data root."""
    roots = {name: tmp_path / rel for name, rel in (("repo", "app/repo"), ("data", "app/data"),
                                                      ("other_repo", "master"), ("other_data", "elsewhere/data"))}
    if git:
        from tests._workspace_git import git_repository

        git_repository(roots["repo"])
        git_repository(roots["other_repo"])
    for path in roots.values():
        (path / "state").mkdir(parents=True)
    env = {"OUROBOROS_APP_ROOT": str(tmp_path / "app"), "OUROBOROS_REPO_DIR": str(roots["repo"]),
           "OUROBOROS_DATA_DIR": str(roots["data"])}
    if monkeypatch is not None:
        for key, value in env.items():
            monkeypatch.setenv(key, value)
    return roots, env


def test_foreign_checkout_guards_only_the_launch_data_root(tmp_path):
    """#4696: only another repository over the launch's own data root is refused. An explicit separate pair is the
    caller's, and a repository beside the data root or under its parent is not the launch's unless the tuple says so."""
    from ouroboros.launch_roots import foreign_checkout

    roots, env = _launch(tmp_path)
    assert foreign_checkout(roots["repo"], roots["data"], env) == ""
    assert str(roots["repo"]) in foreign_checkout(roots["other_repo"], roots["data"], env)
    assert foreign_checkout(roots["other_repo"], roots["other_data"], env) == ""
    assert foreign_checkout(roots["repo"], roots["other_data"], env) == ""
    elsewhere = {**env, "OUROBOROS_REPO_DIR": str(tmp_path / "chosen" / "repo")}
    assert foreign_checkout(tmp_path / "chosen" / "repo", roots["data"], elsewhere) == ""
    assert foreign_checkout(roots["repo"], roots["data"], elsewhere)  # beside the data, yet not the launch's repo


def test_foreign_checkout_accepts_physical_aliases_of_the_launch_pair(tmp_path):
    from ouroboros.launch_roots import foreign_checkout

    roots, env = _launch(tmp_path)
    try:
        (tmp_path / "repo-link").symlink_to(roots["repo"], target_is_directory=True)
        (tmp_path / "data-link").symlink_to(roots["data"], target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory links are unavailable here")
    assert foreign_checkout(tmp_path / "repo-link", tmp_path / "data-link", env) == ""
    assert foreign_checkout(roots["other_repo"], tmp_path / "data-link", env)


@pytest.mark.parametrize("pair,owned", [(("repo", "data"), True), (("other_repo", "other_data"), True),
                                        (("other_repo", "data"), False)])
def test_checkout_bookkeeping_follows_one_decision_on_the_operation_pair(monkeypatch, tmp_path, caplog, pair, owned):
    """#4696, inert: spies replace the state writer, the watermark stamp, the smoke process and the install plan.
    The launch's own pair and an explicit separate pair keep recording, invalidating and stamping; another repository
    over the launch's data root leaves its receipt bytes, state, observed stamp and dependency watermark untouched and
    syncs nothing into this interpreter."""
    import json
    import logging
    import subprocess as sp

    import ouroboros.startup_migrations as migrations
    from supervisor import git_ops_reset

    roots, _env = _launch(tmp_path, monkeypatch, git=True)
    repo, drive = roots[pair[0]], roots[pair[1]]
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", drive)
    recorded, stamps, plans, smoke = [], [], [], {"rc": 0}

    def update(mutator, **_kw):
        row = {}
        mutator(row)
        recorded.append(row)
        return row

    monkeypatch.setattr(git_ops, "update_state", update)
    monkeypatch.setattr(migrations, "stamp", lambda root, **kw: stamps.append((root, kw)))
    monkeypatch.setattr(git_ops, "append_jsonl", lambda *_a, **_k: None)
    monkeypatch.setattr(git_ops_reset, "_clean_dev_head", lambda: "")
    monkeypatch.setattr(git_ops_reset, "_SMOKED", {})
    snapshot = {"repo": str(repo), "head": "6" * 40, "branch": "master", "dependencies": {}}
    monkeypatch.setattr(git_ops_reset, "_bootstrap_snapshot", lambda: dict(snapshot))
    subprocess_run = sp.run
    monkeypatch.setattr(git_ops_reset.subprocess, "run", lambda cmd, **kw:
                        sp.CompletedProcess(cmd, smoke["rc"], "", "") if cmd[1:2] == ["-c"]
                        else subprocess_run(cmd, **kw))
    receipt, sentinel = drive / "state" / "git_bootstrap.json", b'{"sentinel": "the launch receipt"}'
    facts = {"current_branch": "master", "current_sha": "6" * 40}

    class OrdinaryCheckout(Exception):
        pass

    def start_ordinary_checkout(*_a, **_kw):
        raise OrdinaryCheckout

    with monkeypatch.context() as shortcuts:
        from ouroboros import utils

        reads = []
        shortcuts.setattr(utils, "read_json_dict", lambda path: reads.append(path) or dict(snapshot))
        shortcuts.setattr(utils, "atomic_write_json", lambda *_a, **_kw: pytest.fail("unexpected receipt write"))
        shortcuts.setattr(git_ops_reset, "body_replacement_refusal", lambda: "")
        shortcuts.setattr(git_ops_reset, "_forget_bootstrap_receipt", lambda: None)
        shortcuts.setattr(git_ops_reset, "_record_checkout_facts", lambda *_a, **_kw: None)
        shortcuts.setattr(git_ops, "_is_launcher_managed_repo", lambda: False)
        shortcuts.setattr(git_ops, "git_capture", start_ordinary_checkout)
        if owned:
            assert git_ops_reset.checkout_and_reset("master", reason="bootstrap") == (True, "unchanged bootstrap")
            assert git_ops_reset.import_test() == {"ok": True, "skipped": "unchanged_bootstrap"}
        else:
            with pytest.raises(OrdinaryCheckout):
                git_ops_reset.checkout_and_reset("master", reason="bootstrap")
            assert git_ops_reset.import_test()["returncode"] == 0
        assert reads == ([receipt, receipt] if owned else [])

    receipt.write_bytes(sentinel)
    with caplog.at_level(logging.WARNING, logger="supervisor.git_ops"):
        git_ops_reset._record_checkout_facts(dict(facts))
    assert (recorded, stamps) == (([facts], [(drive, {"observed_state_sha": "6" * 40})]) if owned else ([], []))
    assert receipt.exists() is not owned and (owned or receipt.read_bytes() == sentinel)
    assert owned or "Checkout facts skipped" in caplog.text

    receipt.write_bytes(sentinel)
    assert git_ops_reset.import_test()["ok"]
    assert (json.loads(receipt.read_text(encoding="utf-8")) == snapshot) if owned else receipt.read_bytes() == sentinel

    receipt.write_bytes(sentinel)
    smoke["rc"] = 1
    assert not git_ops_reset.import_test()["ok"]
    assert stamps[-1:] == ([(drive, {"dependencies": None})] if owned else [])
    assert receipt.exists() is not owned and (owned or receipt.read_bytes() == sentinel)

    def fingerprint(*_args):
        raise RuntimeError("synthetic: the watermark and the installer are never reached")

    monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE", raising=False)
    monkeypatch.setattr(git_ops_reset, "body_replacement_refusal", lambda: "")
    monkeypatch.setattr(git_ops_reset, "_dependency_install_plan",
                        lambda path: plans.append(path) or (["synthetic"], "synthetic", tmp_path / "absent.lock"))
    monkeypatch.setattr(git_ops_reset, "_dependency_fingerprint", fingerprint)
    ok, why = git_ops_reset.sync_runtime_dependencies("test")
    assert (ok, len(plans)) == ((False, 1) if owned else (True, 0))
    assert owned or "binds its data root" in why


def test_boot_settlement_needs_its_explicit_pair_to_be_the_process_git_pair(monkeypatch, tmp_path):
    """#4696: finalization takes the explicit pair while its fact writer and push take the process's Git binding, so a
    pair that binding does not hold, or another repository over the launch's data root, leaves the handoff as found.
    The server's pair (``_bootstrap_supervisor_repo`` binds Git to it first) and an explicit separate pair settle."""
    from ouroboros import body_adoption

    roots, _env = _launch(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(body_adoption, "finalize_on_boot",
                        lambda data, repo, **_kw: calls.append((repo, data)) or {"outcome": "none"})

    def settle(bound, explicit):
        monkeypatch.setattr(git_ops, "REPO_DIR", roots[bound[0]])
        monkeypatch.setattr(git_ops, "DRIVE_ROOT", roots[bound[1]])
        return body_adoption.settle_on_boot(roots[explicit[1]], roots[explicit[0]], supervisor_ready=True)

    assert settle(("repo", "data"), ("repo", "data")) == {"outcome": "none"}
    assert settle(("other_repo", "other_data"), ("other_repo", "other_data")) == {"outcome": "none"}
    assert settle(("repo", "data"), ("other_repo", "data")) == {}
    assert settle(("repo", "data"), ("repo", "other_data")) == {}
    assert settle(("other_repo", "data"), ("other_repo", "data")) == {}
    assert calls == [(roots["repo"], roots["data"]), (roots["other_repo"], roots["other_data"])]
