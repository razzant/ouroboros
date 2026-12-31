"""Exercise the offline entry in fresh interpreters, with no launcher or live checkout."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

from ouroboros.platform_layer import merge_hidden_kwargs


SOURCE = Path(__file__).resolve().parents[1]
CLI = "scripts/finish_rollback.py"
BRANCH = "ouroboros"


def _git_path():
    folders = [Path(p) for p in os.get_exec_path() if os.path.isabs(p)]
    if sys.platform == "darwin":
        folders.extend((Path("/Library/Developer/CommandLineTools/usr/bin"),
                        Path("/Applications/Xcode.app/Contents/Developer/usr/bin")))
    for folder in folders:
        path = folder / ("git.exe" if os.name == "nt" else "git")
        if path.is_file() and os.access(path, os.X_OK):
            path = path.resolve(strict=True)
            if sys.platform == "darwin" and path == Path("/usr/bin/git"):
                continue  # Apple's installer stub can open a dialog even for --version.
            if not path.is_relative_to(SOURCE):
                return path
    raise AssertionError("This test needs an installed Git outside the candidate")


def _environment(top, git, paths):
    home, scratch = top / "home", top / "tmp"
    home.mkdir()
    scratch.mkdir()
    keep = {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PYTEST_CURRENT_TEST", "OUROBOROS_TEST_LIVE_DATA_ROOT"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep or k.startswith("OURO_PROC_CONTAINER_")}
    system = [p for p in os.defpath.split(os.pathsep) if os.path.isabs(p)]
    env.update(PATH=os.pathsep.join((str(git.parent), *system)), OUROBOROS_GIT=str(git),
               HOME=str(home), USERPROFILE=str(home), LOCALAPPDATA=str(home), APPDATA=str(home),
               XDG_CONFIG_HOME=str(home), XDG_CACHE_HOME=str(home), XDG_DATA_HOME=str(home),
               TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch), OUROBOROS_PYTEST_ACTIVE="1",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1",
               GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1",
               GIT_CEILING_DIRECTORIES=str(top), GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0",
               GIT_AUTHOR_NAME="Fixture", GIT_COMMITTER_NAME="Fixture",
               GIT_AUTHOR_EMAIL="test@example.invalid", GIT_COMMITTER_EMAIL="test@example.invalid")
    for key, path in zip(("APP_ROOT", "REPO_DIR", "DATA_DIR", "SETTINGS_PATH", "PID_FILE"), paths, strict=True):
        env["OUROBOROS_" + key] = str(path)
    return env


def _sources(trusted, repo):
    # Work from candidate files, including uncommitted fixes. Never clone its Git metadata.
    def copy(target, relative):
        src = SOURCE / relative
        assert src.resolve(strict=True) == src and src.is_file()
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())

    for name in (CLI, "VERSION", "BIBLE.md", "ouroboros/project_model_capability.json",
                 "ouroboros/claudexor_runtime_pin.json"):
        copy(trusted, name)
    for package in ("ouroboros", "supervisor"):
        assert not trusted.is_relative_to(SOURCE / package)
        for root, dirs, files in os.walk(SOURCE / package):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {"__pycache__", "node_modules"}]
            for name in files:
                if name.endswith(".py") and not name.startswith("."):
                    copy(trusted, (Path(root) / name).relative_to(SOURCE))
        (repo / package).mkdir()
        (repo / package / "__init__.py").write_bytes(b"raise SystemExit('imported installed code')\n")
    for module in ("store", "store_bindings", "usage_store", "evidence_packs", "delegate_restart_records",
                   "consciousness_transitions", "dialogue_store", "task_source_store", "install_identity",
                   "gateway/update_progress"):
        copy(repo, f"ouroboros/{module}.py")
    copy(repo, "supervisor/state_initialization.py")
    # The installed commit declares the writer protocol. Its code must never be loaded by the helper.
    (repo / "ouroboros/gateway/control.py").write_bytes(
        b'UPDATE_LAUNCH_BINDING = 1\nraise SystemExit("imported installed writer")\n')
    (repo / "BIBLE.md").write_bytes(b"fixture constitution\n")
    # Current rules on the helper, only a few pinned paths on the synthetic
    # installation. Neither tree needs an old program or an old Git object.
    copy(trusted, ".gitattributes")
    (repo / ".gitattributes").write_bytes(b"*.svg text eol=lf\n*.wire -text\n")
    (repo / "icon.svg").write_bytes(b"<svg/>\n")
    (repo / "sample.wire").write_bytes(b"exact\n")
    for tree in (trusted, repo):
        (tree / "local.cmd").write_bytes(b"rem one\n")


# Bind the fixture roots before importing the candidate's handoff producers.
_PREPARE = """
import json, sys
from pathlib import Path
trusted, repo, profile = map(Path, sys.argv[1:])
sys.path.insert(0, str(trusted))
from supervisor import update_handoff as handoff
assert Path(handoff.__file__).resolve() == trusted / "supervisor/update_handoff.py"
marker = repo / ".git/ouroboros-update-tx.json"
tx = json.loads(marker.read_bytes())
tx.update(rollback_observation=handoff.observe(profile, repo, tx), boot_attempts=1)
marker.write_bytes(json.dumps(tx).encode())
tx.update(phase="rollback_handoff", rollback_reason="post_boot_smoke_failed")
tx["rollback_handoff"] = handoff.prepare(profile, repo, tx)
marker.write_bytes(json.dumps(tx, indent=3).encode() + b"\\r\\n")
"""


def _snapshot(root, *, metadata_only=False):
    # Record the whole installation, including the Git index, reflogs and empty directories.
    # The CLI already hashes the trusted sources. Avoid rereading those and their object store.
    rows = {}
    for path in (root, *root.rglob("*")):
        info = path.lstat()
        assert stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode), path
        digest = None if metadata_only or stat.S_ISDIR(info.st_mode) else hashlib.sha256(path.read_bytes()).digest()
        rows[path] = info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns, digest
    return rows


def test_finish_rollback_without_settings_in_a_fresh_interpreter(tmp_path):
    top = tmp_path.resolve(strict=True)
    trusted, app = top / "trusted", top / "app"
    repo, profile = app / "repo", app / "data"
    state, settings, pid = profile / "state", profile / "settings.json", app / "launcher.pid"
    paths = app, repo, profile, settings, pid
    executable = _git_path()
    env = _environment(top, executable, paths)

    def run(cwd, *cmd, code=0):
        result = subprocess.run(list(map(str, cmd)), cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                                timeout=120, **merge_hidden_kwargs({}))
        assert result.returncode == code, (result.stdout, result.stderr)
        return result.stdout

    def git(tree, *args):
        return run(tree, executable, "--no-optional-locks", "-c", "maintenance.auto=false", "-c", "gc.auto=0",
                   "-c", "core.autocrlf=true", "-c", "commit.gpgsign=false", *args)

    state.mkdir(parents=True)
    (profile / "locks").mkdir()
    for tree in (trusted, repo):
        tree.mkdir()
        git(tree, "init", "-q", "--template=", "-b", BRANCH)
        assert (tree / ".git").is_dir() and not git(tree, "remote")
    _sources(trusted, repo)
    # This fixture disables system configuration, including MinGit's autocrlf.
    git(repo, "config", "--local", "core.autocrlf", "true")
    ignore = top / "personal.ignore"
    ignore.write_bytes(b"personal.txt\n")
    git(repo, "config", "--local", "core.excludesFile", str(ignore))
    for tree in (trusted, repo):
        git(tree, "add", "--", ".")
        git(tree, "commit", "-qm", "fixture")
        # Force Git to produce these worktree bytes rather than leaving the
        # original files in place after add. Both attribute policies see true.
        if tree == repo:
            for name in git(tree, "ls-files", "-z").split(b"\0")[:-1]:
                (tree / os.fsdecode(name)).unlink()
            git(tree, "checkout-index", "--all", "--index")
        else:
            (tree / "local.cmd").unlink()
            git(tree, "checkout-index", "--index", "--", "local.cmd")
        assert not git(tree, "status", "--porcelain", "--untracked-files=all")
        assert git(tree, "cat-file", "blob", "HEAD:local.cmd") == b"rem one\n"
        assert (tree / "local.cmd").read_bytes() == b"rem one\r\n"
    assert b"\r" not in (trusted / "BIBLE.md").read_bytes()
    assert (repo / "BIBLE.md").read_bytes() == b"fixture constitution\r\n"
    assert (repo / "icon.svg").read_bytes() == b"<svg/>\n"
    assert (repo / "sample.wire").read_bytes() == b"exact\n"

    # Update can record a planned commit before it moves HEAD. Leave the base checked out.
    base = git(repo, "rev-parse", "HEAD").decode().strip()
    target = git(repo, "commit-tree", "HEAD^{tree}", "-p", base, "-m", "planned").decode().strip()
    stamp, attempt, generation = "2025-01-01T00:00:00Z", "a" * 12, "b" * 32

    def save(path, **values):
        path.write_bytes(json.dumps(values).encode())

    save(repo / ".git/ouroboros-managed.json", managed_local_branch=BRANCH, managed_repo_dir=str(repo))
    save(state / "install.json", root=str(profile), id="c" * 32, created_at=stamp)
    save(state / "state.initialized.json", schema_version=1, origin="first_boot", phase="complete",
         initialization_id=generation, created_at=stamp, completed_at=stamp)
    link = dict(operation_id="d" * 32, tx_attempt_id=attempt, base_sha=base, target_sha=target, started_at=stamp,
                generation="executor", outcome="")
    save(state / "state.json", _schema_version=1, initialization_id=generation, current_sha=base,
         current_branch=BRANCH, owner_id=1, owner_chat_id=1, owner_external_id=None, owner_external_chat_id=None,
         evolution_mode_enabled=False, evolution_owner_stopped=True, bg_consciousness_enabled=False,
         bg_consciousness_stop_source="panic", managed_update_attempt=link)
    (state / "state.last_good.json").write_bytes((state / "state.json").read_bytes())
    (state / "panic_stop.flag").write_bytes(b"panic\n")
    marker = repo / ".git/ouroboros-update-tx.json"
    binding = dict(profile=str(profile), repo=str(repo), install_id="c" * 32,
                   initialization_id=generation, attempt_id=attempt)
    save(marker, _schema_version=1, phase="pending_boot_smoke", pre_update_sha=base, pre_update_branch=BRANCH,
         base_sha=base, target_sha=target, merge_commit=target, target_ref="managed/ouroboros",
         update_channel="development", attempt_id=attempt, requested_at=stamp, pre_restart_smoke="pending",
         rollback_attempted=False, local_work_carrier="none", stash_sha="", launch_binding=binding, progress_linked=True)
    python = sys.executable, "-I", "-B"
    run(repo, *python, "-c", _PREPARE, trusted, repo, profile)
    raw = marker.read_bytes()
    assert not settings.exists()
    helper = git(trusted, "rev-parse", "HEAD").decode().strip()
    trusted_before = _snapshot(trusted, metadata_only=True)
    flags = ("--app-root", app, "--repo", repo, "--profile", profile, "--settings-path", settings, "--pid-file", pid)

    def cli(status, *args):
        before = _snapshot(app)
        out = run(repo, *python, trusted / CLI, *flags, *args, code=int(status == "refused"))
        report = json.loads(out)
        assert report["status"] == status, report
        assert _snapshot(trusted, metadata_only=True) == trusted_before
        after = _snapshot(app)
        if status == "completed":
            assert report["marker_removal"] == "removed"
            folder = Path(report["evidence"])
            assert before.keys() - after.keys() == {marker}
            assert after.keys() - before.keys() == {
                pid, state / "server.lock", profile / "locks/managed_update.lock", folder.parent.parent,
                folder.parent, folder, folder / "update.json", folder / "observation.json", folder / "README.txt"}
            parents = {app, profile, state, profile / "locks", marker.parent}
            for path in before.keys() & after.keys():
                # Only a parent gaining or losing a name can change size or timestamps.
                end = 2 if path in parents else None
                assert before[path][:end] == after[path][:end], path
        else:
            assert report["marker_removal"] == "not attempted"
            assert after == before
        return report

    primary = state / "state.json"
    saved = primary.read_bytes()
    recovered = json.loads(saved)
    del recovered["managed_update_attempt"]
    save(primary, **recovered)
    cli("refused")
    primary.write_bytes(saved)
    preview = cli("preview")
    token, decision = preview["preview_sha256"], preview["decision"]
    assert decision["checkout"]["head"] == base and decision["checkout"]["branch"] == BRANCH
    assert decision["helper"]["head"] == helper
    assert decision["marker_sha256"] == hashlib.sha256(raw).hexdigest()
    assert decision["installation"]["settings_path"] == str(settings)
    apply = "--apply", token
    personal = repo / "personal.txt"
    personal.write_bytes(b"preserve\n")
    assert not git(repo, "ls-files", "--others", "--exclude-standard", "-z")
    assert "personal.txt" in cli("refused", *apply)["message"]
    personal.unlink()
    cmd = repo / "local.cmd"
    original, info = cmd.read_bytes(), cmd.stat()
    cmd.write_bytes(b"rem two\r\n")
    os.utime(cmd, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert cmd.stat().st_mtime_ns == info.st_mtime_ns and cmd.read_bytes() != original
    cli("refused", *apply)
    cmd.write_bytes(original)
    os.utime(cmd, ns=(info.st_atime_ns, info.st_mtime_ns))
    result = cli("completed", *apply)
    assert result["decision"] == decision and result["preview_sha256"] == token
    folder = profile / "archive/rollback" / token[:40]
    assert result["evidence"] == preview["evidence"] == str(folder)
    assert (folder / "update.json").read_bytes() == raw
    proof = json.loads((folder / "observation.json").read_bytes())
    assert proof["observation"] == decision and proof["preview_sha256"] == token
    assert proof["stage"] == "before_marker_removal"
    assert (state / "panic_stop.flag").read_bytes() == b"panic\n"
    assert base in (folder / "README.txt").read_text(encoding="utf-8")
    cli("refused", *apply)
