"""Requirements changes, targets and failed installs determine dependency sync."""
import pathlib
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from supervisor import git_ops, git_ops_reset
from ouroboros import startup_migrations as m
from ouroboros.tools import shell_process


@pytest.fixture
def pip_children(monkeypatch):
    """A pip double owns no OS process; keep the real publish/wait/retire path."""
    calls, children, exit_code = [], set(), [0]

    class PipChild:
        returncode = None

        def wait(self, *, timeout):
            self.returncode = exit_code[0]
            # This synthetic child has no descendants. An exited real root alone
            # cannot provide that fact; leave the production rule untouched.
            self._ouroboros_tree_settled = True
            return self.returncode

        def poll(self):
            return self.returncode

    def start(cmd, **kwargs):
        calls.append(cmd)
        child = PipChild()
        children.add(child)
        return child

    # Replace only this module's process boundary, not the shared stdlib Popen.
    monkeypatch.setattr(git_ops_reset, "subprocess", SimpleNamespace(
        Popen=start, TimeoutExpired=subprocess.TimeoutExpired, CalledProcessError=subprocess.CalledProcessError))
    # This unit never measures other process trees. Retirement of our child is real.
    monkeypatch.setattr(shell_process, "maintain_tracked_children", lambda: None)
    yield calls, exit_code
    leaked = children & shell_process._active_subprocesses
    # A failed assertion must not leave our in-memory handles for the next test.
    shell_process._active_subprocesses.difference_update(leaked)
    assert not leaked, f"dependency sync left {len(leaked)} of its synthetic pip children registered"


def test_success_fingerprint_skips_only_unchanged_install(tmp_path, monkeypatch, pip_children):
    req = tmp_path / "requirements-runtime.lock"
    req.write_text("example==1\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE")
    monkeypatch.setattr("ouroboros.platform_layer.pip_install_target_args", lambda _exe: ["--target", str(tmp_path / "env")])
    calls, code = pip_children
    synced = git_ops_reset.sync_runtime_dependencies("test")
    assert synced[0], synced
    assert git_ops_reset.sync_runtime_dependencies("test")[1].startswith("unchanged:")
    assert len(calls) == 1
    req.write_text("example==2\n", encoding="utf-8")
    assert git_ops_reset.sync_runtime_dependencies("test")[0]
    assert len(calls) == 2
    marker = m.watermarks(tmp_path / "data")["dependencies"]
    monkeypatch.setenv("PYTHONUSERBASE", str(tmp_path / "other-target"))
    code[0] = 1
    assert not git_ops_reset.sync_runtime_dependencies("test")[0]
    assert m.watermarks(tmp_path / "data")["dependencies"] == marker
    code[0] = 0
    assert git_ops_reset.sync_runtime_dependencies("test")[0]
    assert len(calls) == 4


def test_send_path_never_invokes_readback(tmp_path, monkeypatch):
    from ouroboros import model_send_seal
    from tests._context_reports import _dispatch
    monkeypatch.setattr(model_send_seal, "verify_sealed_candidate", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("send readback")))
    assert _dispatch(tmp_path, "task")["state"] == "settled"


def test_system_scope_seals_are_readable_and_not_false_unlogged(tmp_path, monkeypatch):
    from ouroboros import model_send_seal, observability
    from ouroboros.usage_accounting import UsageScope
    from tests import _context_reports as fixture
    # System calls carry the production non-task scope, outside task Pause fences.
    monkeypatch.setattr(fixture, "_scope", lambda root, task_id: UsageScope(
        drive_root=root, task_id=task_id, root_task_id=task_id, non_task_operation=True,
        category="system", source="test.model_send"))
    for task in ("system:ui_translation", "system:update_letter"):
        row = fixture._dispatch(tmp_path, task)
        manifest = observability.read_call_manifest_ref(tmp_path, row["candidate_manifest_ref"], task_id=task)
        assert manifest["model_send_seal"]["attempt_id"] == row["attempt_id"]
    report = model_send_seal.reconcile_model_send_seals(tmp_path)
    assert report["unlogged_attempts"] == report["orphan_seals"] == report["facts_written"] == 0


@pytest.mark.parametrize("shape", ["head-kept", "head-moved", "change-list-timed-out"])
def test_a_checkout_drops_only_the_bytecode_of_sources_it_changed(tmp_path, monkeypatch, caplog, shape):
    """A moved HEAD deletes this interpreter's caches of the ``.py`` files it changed or deleted, and nothing else:
    a person's ``my-draft.pyc`` (real bytecode), an unchanged module's cache, invalid headers, a folder in a slot
    and caches reached through links stay. A change list that cannot be read keeps every cache."""
    import importlib.util
    import logging
    import os
    import py_compile
    import sys

    from tests._workspace_git import commit, git, git_repository

    tag = sys.implementation.cache_tag
    repo = git_repository(tmp_path / "repo", unborn=True)
    (repo / ".gitignore").write_text("__pycache__\n", encoding="utf-8")
    for name in ("pkg/code.py", "pkg/notes.py", "pkg/kept.py", "pkg/gone.py", "linked/mod.py"):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text("VALUE = 1\n", encoding="utf-8")
    old = commit(repo)
    for name in ("pkg/code.py", "pkg/notes.py", "linked/mod.py"):
        (repo / name).write_text("VALUE = 2\n", encoding="utf-8")
    (repo / "pkg" / "gone.py").unlink()
    new = commit(repo)
    git(repo, "branch", "ouroboros", old if shape == "head-kept" else new)
    git(repo, "checkout", "-q", "--detach", old)

    def compiled(source, slot):
        slot.parent.mkdir(exist_ok=True)
        py_compile.compile(str(repo / source), cfile=str(slot), doraise=True)
        assert slot.read_bytes()[:4] == importlib.util.MAGIC_NUMBER  # real bytecode: the header the checkout reads
        return slot

    with monkeypatch.context() as scoped:  # the names this interpreter itself gives a source's caches
        scoped.setattr(sys, "pycache_prefix", None)
        slots = [(source, importlib.util.cache_from_source(str(repo / source), optimization=level))
                 for source, level in (("pkg/code.py", ""), ("pkg/code.py", 1), ("pkg/gone.py", ""))]
    stale = [compiled(source, pathlib.Path(slot)) for source, slot in slots]
    cache = repo / "pkg" / "__pycache__"
    kept = [compiled("pkg/code.py", cache / "my-draft.pyc"), compiled("pkg/kept.py", cache / f"kept.{tag}.pyc")]
    for name, payload in ((f"notes.{tag}.pyc", b"a person's notes, never bytecode\n"),
                          (f"gone.{tag}.opt-2.pyc", importlib.util.MAGIC_NUMBER)):
        slot = cache / name
        slot.write_bytes(payload)
        kept.append(slot)
    (cache / f"code.{tag}.opt-2.pyc").mkdir()
    (cache / f"code.{tag}.opt-2.pyc" / "draft.txt").write_bytes(b"draft\n")
    kept.append(cache / f"code.{tag}.opt-2.pyc" / "draft.txt")
    shared = tmp_path / "shared-cache"
    shared.mkdir()
    shared_file = compiled("pkg/notes.py", shared / "notes.pyc")
    shared_module = compiled("linked/mod.py", shared / f"mod.{tag}.pyc")
    kept += [shared_file, shared_module]
    links = {}
    for link, target, is_dir in ((cache / f"notes.{tag}.opt-1.pyc", shared_file, False),
                                 (repo / "linked" / "__pycache__", shared, True)):
        try:
            link.symlink_to(target, target_is_directory=is_dir)
        except OSError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 1314):
                raise
        else:
            links[link] = os.readlink(link)
    before = {path: path.read_bytes() for path in stale + kept}

    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_read_managed_repo_meta", lambda: {})
    monkeypatch.setattr(git_ops, "_read_update_intent", lambda: {})
    monkeypatch.setattr(git_ops, "_has_remote", lambda *a: False)
    monkeypatch.setattr(git_ops, "update_state", lambda fn: fn({}))
    if shape == "change-list-timed-out":
        bounded = git_ops._run_git_process_bounded
        monkeypatch.setattr(git_ops, "_run_git_process_bounded", lambda cmd, **kw: bounded(cmd, **kw)
                            if cmd[1:2] != ["diff-tree"] else (git_ops.FETCH_TIMEOUT_RC, b"", b"git process timed out"))
    caplog.set_level(logging.WARNING, logger="supervisor.git_ops")

    assert git_ops_reset.checkout_and_reset("ouroboros") == (True, "ok")

    assert git(repo, "rev-parse", "HEAD").decode().strip() == (old if shape == "head-kept" else new)
    after = {path: path.read_bytes() for path in stale + kept if os.path.lexists(path)}
    assert after == {path: data for path, data in before.items() if not (shape == "head-moved" and path in stale)}
    assert {link: os.readlink(link) for link in links} == links
    assert ("Bytecode compiled from" in caplog.text) is (shape == "change-list-timed-out")


def test_a_failed_import_test_forgets_the_fingerprint_so_the_next_sync_runs_pip(tmp_path, monkeypatch):
    """A drifted environment (packages removed after a sync) must be re-synced: the import test that
    finds it broken clears the fingerprint; a passing import test keeps it."""
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops_reset.sys, "frozen", False, raising=False)
    m.stamp(tmp_path / "data", dependencies="fingerprint")
    result = Mock(returncode=0, stdout="import_ok", stderr="")
    monkeypatch.setattr(git_ops_reset.subprocess, "run", lambda *a, **kw: result)
    assert git_ops_reset.import_test()["ok"]
    assert m.watermarks(tmp_path / "data")["dependencies"] == "fingerprint"
    result.returncode = 1
    assert not git_ops_reset.import_test()["ok"]
    assert m.watermarks(tmp_path / "data")["dependencies"] is None


def test_torn_watermarks_never_fail_a_checkout_or_a_sync(tmp_path, monkeypatch, pip_children):
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    (tmp_path / "data" / "state").mkdir(parents=True)
    (tmp_path / "data" / "state" / "migrations.json").write_bytes(b"")  # torn
    monkeypatch.setattr(git_ops, "update_state", lambda mutator: None)
    git_ops_reset._record_checkout_facts({"current_sha": "abc"})  # logs; never raises into the checkout
    req = tmp_path / "requirements-runtime.lock"
    req.write_text("example==1\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE")
    monkeypatch.setattr("ouroboros.platform_layer.pip_install_target_args", lambda _exe: ["--target", str(tmp_path / "env")])
    calls, _ = pip_children
    assert git_ops_reset.sync_runtime_dependencies("test")[0] and len(calls) == 1  # not known synced: pip runs


def _old_fingerprint(req, cmd):
    """The receipt formula before packaged hosts were keyed by content: a source run must keep it."""
    import hashlib
    import json
    import os
    import site
    import sys
    import sysconfig
    facts = {"requirements_sha256": hashlib.sha256(req.read_bytes()).hexdigest(), "command": cmd,
             "interpreter": [sys.executable, sys.version, sys.prefix, sys.base_prefix],
             "target": [site.getuserbase(), sysconfig.get_path("purelib")],
             "environment": {key: os.environ.get(key, "") for key in
                             ("PYTHONUSERBASE", "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_CONFIG_FILE", "VIRTUAL_ENV")}}
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode("utf-8")).hexdigest()


def test_a_packaged_fingerprint_follows_the_app_content_not_its_path(tmp_path, monkeypatch):
    """The same app moved, remounted or re-extracted keeps its receipt (no checkout/reset, import smoke or pip
    re-sync at every start); another build, Python or machine re-syncs; paths outside the bundle stay absolute."""
    import json
    import platform
    import sys
    import sysconfig

    req = tmp_path / "repo" / "requirements-runtime.lock"
    req.parent.mkdir()
    req.write_text("example==1\n", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_APP_VERSION", "7.9.0")

    def bundle(name, *, sha="b" * 64, dist="1.0", python=None):
        root = tmp_path / name / "Ouroboros.app" / "Contents" / "Frameworks"
        purelib = root / "python-standalone" / "lib" / "python3.10" / "site-packages"
        (purelib / f"pkg-{dist}.dist-info").mkdir(parents=True)
        (purelib / f"pkg-{dist}.dist-info" / "METADATA").write_text(f"Name: pkg\nVersion: {dist}\n", encoding="utf-8")
        (root / "repo_bundle_manifest.json").write_text(json.dumps({"source_sha": "a" * 40, "bundle_sha256": sha}))
        return root, purelib, pathlib.Path(python) if python else root / "python-standalone" / "bin" / "python3"

    def fingerprint(root, purelib, python, userbase=tmp_path / "data" / "state" / "python-userbase"):
        monkeypatch.setenv("OUROBOROS_BUNDLE_DIR", str(root))
        monkeypatch.setenv("PYTHONUSERBASE", str(userbase))  # an external destination: never relative
        monkeypatch.setenv("VIRTUAL_ENV", str(root / "env"))  # inside the bundle, like any field's path
        monkeypatch.setattr(sys, "executable", str(python))
        for name in ("prefix", "base_prefix"):
            monkeypatch.setattr(sys, name, str(python.parent.parent))
        monkeypatch.setattr(sysconfig, "get_path", lambda key, *a, **k: str(purelib))
        return git_ops_reset._dependency_fingerprint(
            req, [str(python), "-m", "pip", "install", "-q", "--target", str(root / "site"), "-r", str(req)])

    here = fingerprint(*bundle("Desktop"))
    assert fingerprint(*bundle("Applications")) == here, "a moved copy: the old receipt keyed on its path"
    assert fingerprint(*bundle("Volume"), userbase=tmp_path / "other-userbase") != here, "an external target re-syncs"
    assert fingerprint(*bundle("other-build", sha="c" * 64)) != here
    assert fingerprint(*bundle("other-packages", dist="2.0")) != here
    monkeypatch.setattr(platform, "machine", lambda: "x86_64-other")
    assert fingerprint(*bundle("other-machine")) != here
    monkeypatch.undo()
    monkeypatch.setenv("OUROBOROS_APP_VERSION", "7.9.0")
    monkeypatch.setattr(sys, "version", sys.version + " other")
    assert fingerprint(*bundle("other-python")) != here
    # A container keeps its venv outside the seed bundle: that path stays part of the key.
    monkeypatch.undo()
    monkeypatch.setenv("OUROBOROS_APP_VERSION", "7.9.0")
    seed, _purelib, _python = bundle("seed")
    venv = [tmp_path / name / "venv" / "lib" / "site-packages" for name in ("body", "other-body")]
    first = fingerprint(seed, venv[0], venv[0].parents[2] / "bin" / "python")
    assert fingerprint(seed, venv[0], venv[0].parents[2] / "bin" / "python") == first
    assert fingerprint(seed, venv[1], venv[1].parents[2] / "bin" / "python") != first


def test_a_source_run_keeps_the_receipt_it_had(tmp_path, monkeypatch):
    import sys

    req = tmp_path / "requirements-runtime.lock"
    req.write_text("example==1\n", encoding="utf-8")
    cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", str(req)]
    monkeypatch.delenv("OUROBOROS_BUNDLE_DIR", raising=False)
    assert git_ops_reset._dependency_fingerprint(req, cmd) == _old_fingerprint(req, cmd)
    monkeypatch.setenv("OUROBOROS_BUNDLE_DIR", str(tmp_path))  # a checkout launched from source: no manifest
    assert git_ops_reset._dependency_fingerprint(req, cmd) == _old_fingerprint(req, cmd)
