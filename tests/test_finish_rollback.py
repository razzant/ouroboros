"""Offline recovery on temporary files. No Git, launch, process survey or network."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from ouroboros import config, deployment_policy, git_observation, git_selection, install_identity
from ouroboros import launch_custody, owned_shutdown, platform_layer, settings_integrity, utils
from scripts import finish_rollback as cli
from supervisor import git_ops, git_ops_updates, state, update_merge


BASE, HELPER, STASH = "a" * 40, "b" * 40, "d" * 40


def _never(*args, **kwargs):
    pytest.fail("Unexpected Git, checkout or stash operation")


def _files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def _git_fixture(case, monkeypatch):
    """Exercise actual path, branch, index, raw-file and operation checks with a byte-only Git stand-in."""
    for checkout in (case.repo, case.source):
        git = checkout / ".git"
        git.mkdir(parents=True)
        (git / "HEAD").write_bytes(b"ref: refs/heads/ouroboros\n")
        for name in ("index", "config"):
            (git / name).write_bytes(b"fixture")
        (checkout / "BIBLE.md").write_bytes(b"constitution\n")
    for name in cli._HELPER_FILES:
        helper = case.source / name
        helper.parent.mkdir(exist_ok=True)
        helper.write_bytes(b"helper")
    (case.repo / ".git" / git_ops.MANAGED_REPO_META_NAME).write_text(
        json.dumps({"managed_repo_dir": str(case.repo), "managed_local_branch": "ouroboros"}))
    oid = b"c" * 40
    case.answers = {
        "--version": b"git version fixture\n", "config": b"", "symbolic-ref": b"refs/heads/ouroboros\n",
        "show-ref": BASE.encode() + b"\n", "ls-tree": b"100644 blob " + oid + b"\tBIBLE.md\0",
        "--stage": b"H 100644 " + oid + b" 0\tBIBLE.md\0", "--others": b"", "check-attr": b"",
        "cat-file": oid + b" blob\n", "hash-object": oid + b"\n", "--eol": b"i/lf w/none attr/\tBIBLE.md\0",
    }

    def capture(cmd, *, cwd, env, text, require_settled, **kwargs):
        assert cmd[0] == str(case.git) and require_settled and not text
        assert env["GIT_ALLOW_PROTOCOL"] == "" and env["GIT_NO_LAZY_FETCH"] == env["GIT_NO_REPLACE_OBJECTS"] == "1"
        assert env["GIT_OPTIONAL_LOCKS"] == "0" and "GIT_TRACE" not in env
        assert "--no-recurse" not in cmd
        if cmd[1] == "--version":
            assert env["GIT_CONFIG_GLOBAL"] == os.devnull
            assert env["GIT_CONFIG_NOSYSTEM"] == env["GIT_ATTR_NOSYSTEM"] == "1"
            case.options = {env[f"GIT_CONFIG_KEY_{i}"].lower(): env[f"GIT_CONFIG_VALUE_{i}"]
                            for i in range(int(env["GIT_CONFIG_COUNT"]))}
            case.git_paths = {k: env.get(k) for k in ("PATH", "GIT_EXEC_PATH", "GIT_TEMPLATE_DIR")}
        if cmd[1] == "hash-object":
            assert "--no-filters" in cmd
        if cmd[1] == "rev-parse":
            return 0, (HELPER if cwd == case.source else BASE).encode() + b"\n", b""
        key = cmd[2] if cmd[1] == "ls-files" else cmd[1]
        if key == "hash-object" and (cwd / "BIBLE.md").read_bytes() != b"constitution\n":
            return 0, b"e" * 40 + b"\n", b""
        output = case.answers[key]
        if cwd == case.source and key in ("ls-tree", "--stage", "hash-object"):
            output += b"".join(output.replace(b"BIBLE.md", name.encode()) for name in cli._HELPER_FILES)
        return 0, output, case.warning if key == "--others" else b""

    def files(repo, head, paths):
        assert head == (HELPER if repo == case.source else BASE)
        return {name: case.bible if name == "BIBLE.md" else b"helper" for name in paths}

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", capture)
    monkeypatch.setattr(git_ops, "git_capture", _never)
    monkeypatch.setattr(git_ops_updates, "boot_checkout_refusal", lambda repo: "")
    monkeypatch.setattr(git_observation, "read_target_files", files)
    monkeypatch.setattr(update_merge, "rollback_managed_update", _never)
    monkeypatch.setattr(update_merge, "restore_stash_with_marker", _never)


@pytest.fixture
def case(tmp_path, monkeypatch, capsys):
    from supervisor import update_handoff

    top = tmp_path.resolve()
    app, root = top / "app", top / "app/data"
    (root / "state").mkdir(parents=True)
    c = SimpleNamespace(root=root, repo=app / "installed", source=top / "trusted", git=top / "git",
                        pid=app / "launcher.pid", settings=app / "settings.json", warning=b"", bible=b"constitution")
    c.git.write_bytes(b"never executed")
    c.settings.write_bytes(b'{"credential":"private-settings-value"}')
    _git_fixture(c, monkeypatch)
    c.marker = c.repo / ".git" / update_merge.UPDATE_TX_MARKER_NAME
    c.receipt = root / "state/switch_receipt.json"
    c.receipt.write_bytes(b'{"preserve":true}')
    c.panic = root / "state/panic_stop.flag"
    c.panic.write_bytes(b"panic")
    (root / "state/install.json").write_text(json.dumps({"id": "1" * 32, "root": str(root)}))
    for name in ("state.initialized.json", "state.json"):
        (root / "state" / name).write_text(json.dumps({"phase": "complete", "initialization_id": "2" * 32}))
    c.tx = {"phase": "rollback_handoff", "_schema_version": 1, "attempt_id": "f" * 12,
            "pre_update_branch": "ouroboros", "pre_update_sha": BASE, "target_sha": "3" * 40,
            "stash_sha": STASH, "stash_rescue_path": str(root / "archive/rescue/saved"),
            "rollback_rescue": {"path": str(root / "archive/rescue/later"), "ref": "refs/rescue/later"},
            "rollback_handoff": {}, "rollback_observation": {}}
    c.raw = json.dumps(c.tx, indent=3).encode() + b"\r\n"
    c.marker.write_bytes(c.raw)
    monkeypatch.setattr(cli, "SOURCE", c.source)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root, raising=False)
    monkeypatch.setattr(git_ops, "REPO_DIR", c.repo, raising=False)
    monkeypatch.setattr(state, "DRIVE_ROOT", root)
    monkeypatch.setattr(state, "STATE_PATH", root / "state/state.json")
    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "")
    monkeypatch.setattr(launch_custody, "writer_selection", lambda root: ([], [], True))
    monkeypatch.setattr(owned_shutdown, "owned_records", lambda root, **kw: [])

    def verify(profile, repo, tx):
        assert (profile, repo, tx) == (root, c.repo, c.tx)
        if update_merge._UPDATE_LOCK_HELD:
            assert c.pid.exists() and (root / "state/server.lock").exists()
            assert (root / "locks/git-bootstrap.lock").exists()
            c.locked.append((root / "archive").exists())

    c.locked = []
    c.owner = update_handoff
    monkeypatch.setattr(update_handoff, "verify", verify)
    monkeypatch.delenv(settings_integrity.SETTINGS_INTEGRITY_ENV, raising=False)
    monkeypatch.setenv("OUROBOROS_GIT", str(c.git))
    argv = []
    for flag, key, path in (("app-root", "APP_ROOT", app), ("profile", "DATA_DIR", root),
                            ("repo", "REPO_DIR", c.repo), ("settings-path", "SETTINGS_PATH", c.settings),
                            ("pid-file", "PID_FILE", c.pid)):
        argv.extend(["--" + flag, str(path)])
        monkeypatch.setattr(config, key, path)
        monkeypatch.setenv("OUROBOROS_" + key, str(path))

    def run(*flags, arguments=None, **env):
        with monkeypatch.context() as fresh:
            launch = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")
                      and k != "OUROBOROS_MANAGED_REPO_DIR"}
            fresh.setattr(os, "environ", {**launch, "GIT_TRACE": str(top / "trace"), **env})
            code = cli.main([*(arguments or argv), *flags])
        output = capsys.readouterr().out
        assert "private-settings-value" not in output
        report = json.loads(output)
        assert (code == 0) == (report["status"] in ("preview", "completed"))
        return report

    c.run, c.argv = run, argv
    return c


def test_only_this_rollbacks_partial_exports_are_visible_without_private_details(case):
    c = case
    c.receipt.write_text(json.dumps({"steps": {
        "bindings": {"texts_missing": ["private-task"]},
        "source_containers": {"status": "restored", "skipped_containers": [{"error": "private-path"}]},
        "wake_transitions": {"status": "failed", "error": "private-wake"}}}))
    assert "export_gaps" not in c.run()["decision"]["switch_receipt"]
    c.tx["rollback_handoff"]["mode"] = "deferred"
    c.marker.write_text(json.dumps(c.tx))
    preview = c.run()
    assert preview["decision"]["switch_receipt"]["export_gaps"] == {
        "missing_openings": 1, "skipped_containers": 1, "source_export_failed": False, "wake_export_failed": True}
    assert c.run("--apply", preview["preview_sha256"])["status"] == "completed"
    saved = (Path(preview["evidence"]) / "README.txt").read_text()
    assert "Incomplete exports" in saved and '"missing_openings": 1' in saved
    assert "private-" not in saved + json.dumps(preview)


def test_preview_and_locked_completion_preserve_exact_original(case):
    c = case
    before = _files(c.root.parent.parent)
    preview = c.run()
    assert preview["status"] == "preview", preview
    assert _files(c.root.parent.parent) == before and not c.locked
    token = preview["preview_sha256"]
    report = c.run("--apply", token)
    assert report["status"] == "completed", report
    assert c.locked == [False, True] and not c.marker.exists()
    folder = Path(report["evidence"])
    assert folder.parent == c.root / "archive/rollback" and len(folder.name) <= 40
    assert (folder / "update.json").read_bytes() == c.raw
    proof = json.loads((folder / "observation.json").read_bytes())
    assert proof["observation"] == preview["decision"] and proof["preview_sha256"] == token
    assert proof["observation"]["marker_sha256"] == hashlib.sha256(c.raw).hexdigest()
    text = (folder / "README.txt").read_text()
    assert STASH in text and "refs/rescue/later" in text and "before_marker_removal" == proof["stage"]
    assert b"private-settings-value" not in b"".join(_files(folder).values())
    assert c.receipt.read_bytes() == b'{"preserve":true}' and c.panic.read_bytes() == b"panic"
    assert c.run("--apply", token)["status"] == "refused"


def test_managed_deployment_refuses_before_even_the_git_version_probe(case, monkeypatch):
    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "managed by deployment")
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", _never)
    report = case.run()
    assert report["status"] == "refused" and report["message"] == "managed by deployment"
    assert case.marker.read_bytes() == case.raw


def test_checkout_ignores_personal_ignore_file_and_preserves_literal_names(case):
    assert case.run()["status"] == "preview"
    assert case.options["core.excludesfile"] == case.options["core.attributesfile"] == os.devnull
    assert case.options["core.precomposeunicode"] == "false"


def test_worktree_config_switch_alone_does_not_configure_the_main_checkout(case):
    case.answers["config"] = b"extensions.worktreeconfig\0"
    assert case.run()["status"] == "preview"
    (case.repo / ".git/config.worktree").write_bytes(b"[core]\n\tautocrlf = true\n")
    assert case.run()["status"] == "refused" and case.marker.read_bytes() == case.raw


def test_absent_handoff_never_creates_locks_or_an_archive(case):
    c = case
    c.marker.unlink()

    def contents():
        return {p: None if p.is_dir() else p.read_bytes() for base in (c.root, c.repo) for p in base.rglob("*")}

    before = contents()
    for args in ((), ("--apply", "a" * 64)):
        assert c.run(*args)["status"] == "refused"
        assert contents() == before and not c.pid.exists() and not c.locked


def test_only_exact_handoff_and_raw_bytes(case):
    c = case
    token = c.run()["preview_sha256"]
    for patch in ({"phase": "rolling_back"}, {"_schema_version": True}, {"_schema_version": 2},
                  {"stash_restore": {}}, {"stash_restored": False}, {"pre_update_sha": BASE[:12]}):
        c.marker.write_bytes(json.dumps({**c.tx, **patch}).encode())
        assert c.run()["status"] == "refused"
    for raw in (c.raw.replace(b'"rollback_handoff": {', b'"rollback_handoff": {"x":1,"x":2'),
                c.raw.replace(b'"rollback_handoff": {', b'"rollback_handoff": {"x":NaN'),
                b"{", c.raw.rstrip()):
        c.marker.write_bytes(raw)
        assert c.run("--apply", token)["status"] == "refused" and c.marker.read_bytes() == raw
    assert not (c.root / "archive").exists()


def test_paths_and_permission_are_explicit(case, monkeypatch):
    for args in (case.argv[:-2], [*case.argv[:-1], "relative"], [*case.argv, "--apply", BASE]):
        with pytest.raises(SystemExit) as error:
            case.run(arguments=args)
        assert error.value.code == 2
    assert case.run("--apply", "0" * 64)["status"] == "refused"
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda **kw: ("unreadable", {}))
    assert case.run()["status"] == "refused"
    assert case.marker.read_bytes() == case.raw and not case.pid.exists()


def test_absent_settings_are_bound_and_never_created(case):
    c = case
    saved = c.run()["preview_sha256"]
    c.settings.unlink()
    before = _files(c.root.parent.parent)
    preview = c.run()
    assert preview["decision"]["installation"]["settings_revision"] is None
    token = preview["preview_sha256"]
    assert token != saved and c.run("--apply", saved)["status"] == "refused"
    for pin in ("invalid", "1" * 64):
        result = c.run(OUROBOROS_SETTINGS_SHA256=pin)
        assert result["status"] == "refused" and result["error"] == "SettingsIntegrityError"
    assert _files(c.root.parent.parent) == before
    c.settings.write_bytes(b"{}")
    assert c.run("--apply", token)["status"] == "refused"
    assert not c.pid.exists() and c.marker.read_bytes() == c.raw
    c.settings.unlink()
    assert c.run("--apply", token)["status"] == "completed"
    assert not c.settings.exists()


def test_absent_settings_cannot_be_created_as_a_lock(case):
    case.settings.unlink()
    args = [*case.argv[:-1], str(case.settings)]
    assert case.run(arguments=args, OUROBOROS_PID_FILE=str(case.settings))["status"] == "refused"
    assert not case.settings.exists()


def test_settings_appearing_during_final_verification_keep_marker(case, monkeypatch):
    case.settings.unlink()
    token = case.run()["preview_sha256"]
    verify = case.owner.verify

    def changed(*args):
        verify(*args)
        if case.locked == [False, True]:
            case.settings.write_bytes(b"{}")

    monkeypatch.setattr(case.owner, "verify", changed)
    assert case.run("--apply", token)["status"] == "refused"
    assert case.settings.read_bytes() == b"{}" and case.marker.read_bytes() == case.raw


def test_unknown_settings_never_count_as_absent(case, monkeypatch):
    for data in (b"{", b"null"):
        case.settings.write_bytes(data)
        assert case.run()["error"] == "SettingsDocumentUnknown"
    case.settings.write_bytes(b"{}")
    original = Path.open

    def unreadable(path, *args, **kwargs):
        if path == case.settings:
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", unreadable)
    assert case.run()["error"] == "SettingsDocumentUnknown"
    assert case.marker.read_bytes() == case.raw


def test_dangling_settings_link_is_not_absence(case):
    case.settings.unlink()
    try:
        case.settings.symlink_to(case.settings.with_name("missing"))
    except OSError as error:
        pytest.skip(f"Cannot create a symlink on this host: {error}")
    assert case.run()["status"] == "refused" and case.settings.is_symlink()


def test_missing_settings_parent_is_bound_without_creating_tail(case, monkeypatch):
    c = case
    app = c.root.parent
    missing = app / "absent" / "nested" / "settings.json"
    args = [*c.argv[:6], "--settings-path", str(missing), *c.argv[8:]]
    monkeypatch.setattr(config, "SETTINGS_PATH", missing)
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(missing))
    before = _files(app.parent)
    preview = c.run(arguments=args)
    assert preview["status"] == "preview"
    assert preview["decision"]["installation"]["settings_revision"] is None
    assert str(app) in preview["decision"]["installation"]["directories"]
    assert not (app / "absent").exists()
    for pin in ("invalid", "1" * 64):
        result = c.run(arguments=args, OUROBOROS_SETTINGS_SHA256=pin)
        assert result["status"] == "refused" and result["error"] == "SettingsIntegrityError"
    assert _files(app.parent) == before
    token = preview["preview_sha256"]
    (app / "absent").mkdir()
    assert c.run("--apply", token, arguments=args)["status"] == "refused"
    assert c.marker.read_bytes() == c.raw and not (app / "absent" / "nested").exists()
    (app / "absent").rmdir()
    assert c.run("--apply", token, arguments=args)["status"] == "completed"
    assert not (app / "absent").exists() and not missing.exists()


def test_missing_settings_parent_created_during_apply_keeps_marker(case, monkeypatch):
    c = case
    app = c.root.parent
    missing = app / "absent" / "nested" / "settings.json"
    args = [*c.argv[:6], "--settings-path", str(missing), *c.argv[8:]]
    monkeypatch.setattr(config, "SETTINGS_PATH", missing)
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(missing))
    token = c.run(arguments=args)["preview_sha256"]
    verify = c.owner.verify

    def changed(*call_args):
        verify(*call_args)
        if c.locked == [False, True]:
            (app / "absent").mkdir()

    monkeypatch.setattr(c.owner, "verify", changed)
    assert c.run("--apply", token, arguments=args)["status"] == "refused"
    assert (app / "absent").is_dir() and not (app / "absent" / "nested").exists()
    assert c.marker.read_bytes() == c.raw


def test_missing_settings_parent_rejects_links_checkouts_files_and_ambiguity(case, monkeypatch):
    c = case
    app = c.root.parent
    blocked = app / "regular"
    blocked.write_bytes(b"not a dir")
    bad_paths = [
        c.repo / "absent" / "settings.json",
        c.source / "absent" / "settings.json",
        blocked / "absent" / "settings.json",
        app / "absent" / ".." / "other" / "settings.json",
        app / "absent" / "..",
    ]
    for label, target in (("link", app), ("dangling", app / "nowhere")):
        link = app / label
        try:
            link.symlink_to(target)
        except OSError as error:
            pytest.skip(f"Cannot create a symlink on this host: {error}")
        bad_paths.append(link / "absent" / "settings.json")
    for path in bad_paths:
        args = [*c.argv[:6], "--settings-path", str(path), *c.argv[8:]]
        monkeypatch.setattr(config, "SETTINGS_PATH", path)
        monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(path))
        assert c.run(arguments=args)["status"] == "refused", path
        assert not (app / "absent").exists() and not (c.repo / "absent").exists()
        assert not (c.source / "absent").exists() and c.marker.read_bytes() == c.raw
    valid = app / "absent" / "settings.json"
    args = [*c.argv[:6], "--settings-path", str(valid), *c.argv[8:]]
    monkeypatch.setattr(config, "SETTINGS_PATH", valid)
    assert c.run(arguments=args, OUROBOROS_SETTINGS_PATH=str(app / "link" / "absent" / "settings.json"))["status"] == "refused"
    assert c.run(arguments=args, OUROBOROS_SETTINGS_PATH=str(app / "other" / "settings.json"))["status"] == "refused"
    assert c.run(arguments=args, OUROBOROS_SETTINGS_PATH=str(app / "absent" / ".." / "absent" / "settings.json"))["status"] == "refused"
    assert not (app / "absent").exists() and c.marker.read_bytes() == c.raw


@pytest.mark.parametrize("matched", [True, False, None])
def test_profile_case_variant_follows_install_identity_owner(case, monkeypatch, matched):
    c = case
    variant = c.root.with_name(c.root.name.upper())
    record = {"id": "1" * 32, "root": str(variant), "created_at": "2025-01-01T00:00:00+00:00"}
    (c.root / "state/install.json").write_text(json.dumps(record))
    real_samefile = os.path.samefile

    def samefile(a, b):
        if {Path(a), Path(b)} == {c.root, variant}:
            if matched is None:
                raise OSError("unreadable")
            return matched
        return real_samefile(a, b)

    monkeypatch.setattr(os.path, "samefile", samefile)
    monkeypatch.setattr(install_identity, "_IDENTITIES", {})
    if matched is True:
        assert c.run()["status"] == "preview"
        assert c.owner._identity_state(c.root)[0]["id"] == "1" * 32
    else:
        assert c.run()["status"] == "refused"
        with pytest.raises(ValueError, match="Cannot verify the current profile"):
            c.owner._identity_state(c.root)


@pytest.mark.parametrize("field,value", [
    ("root", None), ("root", 123), ("root", "other"), ("id", "9" * 32), ("initialization_id", "9" * 32),
])
def test_profile_case_variant_keeps_root_id_and_generation_checks(case, monkeypatch, field, value):
    c = case
    variant = c.root.with_name(c.root.name.upper())
    record = {"id": "1" * 32, "root": str(variant), "created_at": "2025-01-01T00:00:00+00:00"}
    if field == "root":
        record["root"] = str(c.root.with_name("other")) if value == "other" else value
        (c.root / "state/install.json").write_text(json.dumps(record))
        monkeypatch.setattr(install_identity, "_IDENTITIES", {})
        assert c.run()["status"] == "refused"
        with pytest.raises(ValueError, match="Cannot verify the current profile"):
            c.owner._identity_state(c.root)
        return
    real_samefile = os.path.samefile
    same = lambda a, b: True if {Path(a), Path(b)} == {c.root, variant} else real_samefile(a, b)
    if field == "id":
        record["id"] = value
        (c.root / "state/install.json").write_text(json.dumps(record))
        monkeypatch.setattr(os.path, "samefile", same)
        monkeypatch.setattr(install_identity, "_IDENTITIES", {})
        monkeypatch.setattr(install_identity, "recorded_id", lambda root: "1" * 32)
        assert c.run()["status"] == "refused"
        return
    (c.root / "state/install.json").write_text(json.dumps(record))
    (c.root / "state/state.json").write_text(json.dumps({"phase": "complete", "initialization_id": value}))
    monkeypatch.setattr(os.path, "samefile", same)
    monkeypatch.setattr(install_identity, "_IDENTITIES", {})
    assert c.run()["status"] == "refused"


def test_selected_bundle_uses_only_its_own_relocation_paths(case):
    bundle = case.git.parent / git_selection.BUNDLED_GIT_DIR
    case.git = git_selection._bundled_entry(bundle, sys.platform)
    case.git.parent.mkdir(parents=True)
    case.git.write_bytes(b"never executed")
    report = case.run(OUROBOROS_GIT=str(case.git), GIT_EXEC_PATH="other", GIT_TEMPLATE_DIR="other")
    assert report["status"] == "preview"
    assert case.git_paths["PATH"].split(os.pathsep)[0] == str(case.git.parent)
    expected = git_selection.bundled_environment(bundle, {})
    for name in ("GIT_EXEC_PATH", "GIT_TEMPLATE_DIR"):
        assert case.git_paths[name] == expected.get(name)


def test_direct_and_resolved_branch_and_commit_must_agree(case):
    marker = case.repo / ".git/HEAD"
    token = case.run()["preview_sha256"]
    for record in (b"ref: refs/heads/alias\n", BASE.encode() + b"\n", marker.read_bytes() + b"extra"):
        marker.write_bytes(record)  # Git still reports the same final branch and commit.
        assert case.run("--apply", token)["status"] == "refused"
    marker.write_bytes(b"ref: refs/heads/ouroboros\r\n")
    assert case.run()["status"] == "preview"
    case.answers["show-ref"] = HELPER.encode() + b"\n"
    assert case.run()["status"] == "refused" and case.marker.read_bytes() == case.raw


def test_legacy_launcher_can_name_only_the_original_branch(case):
    meta = case.repo / ".git" / git_ops.MANAGED_REPO_META_NAME
    for row in ({}, {"managed_local_branch": "other"}, {"managed_local_branch": "ouroboros", "managed_repo_dir": ""},
                {"managed_local_branch": "ouroboros", "managed_repo_dir": str(case.source)}):
        meta.write_text(json.dumps(row))
        assert case.run()["status"] == "refused" and case.marker.read_bytes() == case.raw
    meta.write_text(json.dumps({"managed_local_branch": "ouroboros"}))
    preview = case.run()
    assert preview["status"] == "preview"
    assert case.run("--apply", preview["preview_sha256"])["status"] == "completed"


def test_unverified_handoff_grants_nothing(case, monkeypatch):
    c = case
    token = c.run()["preview_sha256"]
    before = _files(c.root.parent.parent)
    for error in (OSError("unreadable"), ValueError("unbound")):
        def refuse(*args):
            raise error

        monkeypatch.setattr(c.owner, "verify", refuse)
        assert c.run()["status"] == c.run("--apply", token)["status"] == "refused"
        assert _files(c.root.parent.parent) == before


def test_late_edits_and_inconclusive_git_keep_marker(case):
    c = case
    token = c.run()["preview_sha256"]
    for key, replacement in (("--stage", b"h 100644 " + b"c" * 40 + b" 0\tBIBLE.md\0"),
                             ("--stage", b"H 100644 " + b"d" * 40 + b" 0\tBIBLE.md\0"),
                             ("--others", b"note\0"), ("symbolic-ref", b"refs/heads/other\n"),
                             ("cat-file", b"missing\n"), ("config", b"filter.lfs.process\0")):
        old, c.answers[key] = c.answers[key], replacement
        assert c.run("--apply", token)["status"] == "refused"
        c.answers[key] = old
    c.warning = b"warning: could not open directory"
    assert c.run()["status"] == "refused"
    c.warning, c.bible = b"", b"  \n"
    assert c.run()["status"] == "refused"
    c.bible = b"constitution"
    (c.repo / "BIBLE.md").write_bytes(b"later edit")
    assert c.run("--apply", token)["status"] == "refused"
    assert c.marker.read_bytes() == c.raw and (c.repo / "BIBLE.md").read_bytes() == b"later edit"


@pytest.fixture
def crlf(case, monkeypatch):
    """A tracked text eol=crlf script, including a last line without a terminator."""
    def oid(data):
        return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest().encode()

    case.blob = b"@echo off\necho first\necho last"
    case.script = case.repo / "run.cmd"
    case.script.write_bytes(case.blob.replace(b"\n", b"\r\n"))
    case.attrs = b"run.cmd\0text\0set\0run.cmd\0eol\0crlf\0"
    case.cached = case.attrs
    case.stage = b"H 100644 " + oid(case.blob) + b" 0\trun.cmd\0"
    case.scripts = [case.script]
    case.eol = b"i/lf    w/crlf  attr/                 "
    case.conversions = []
    case.autocrlf = None
    capture = git_ops._run_git_process_bounded

    def git(cmd, **kw):
        if kw["cwd"] != case.repo:
            return capture(cmd, **kw)
        if cmd[1] == "config" and case.autocrlf is not None:
            assert "--no-includes" in cmd and "--file" in cmd
            value = case.autocrlf if "--get" in cmd else b"core.autocrlf"
            return 0, value + b"\0", b""
        names = [path.name.encode() for path in case.scripts]
        if cmd[1] == "check-attr":
            assert kw["input_data"] == b"".join(name + b"\0" for name in names)
            assert cmd[-3:] == ["--all", "-z", "--stdin"]
            case.conversions.append("index" if "--cached" in cmd else "worktree")
            return 0, case.cached if "--cached" in cmd else case.attrs, b""
        if cmd[1:3] == ["ls-files", "--eol"]:
            case.conversions.append("eol")
            data = b"i/lf w/lf attr/\tBIBLE.md\0" + b"".join(case.eol + b"\t" + name + b"\0" for name in names)
            return 0, data, b""
        code, data, err = capture(cmd, **kw)
        if cmd[1] == "ls-tree":
            data += b"".join(b"100644 blob " + oid(case.blob) + b"\t" + name + b"\0" for name in names)
        elif cmd[1:3] == ["ls-files", "--stage"]:
            data += b"".join(case.stage.replace(b"run.cmd", name) for name in names)
        elif cmd[1] == "hash-object":
            assert cmd[2:] == ["--no-filters", "--stdin-paths"]
            data += b"".join(oid(path.read_bytes()) + b"\n" for path in case.scripts)
        elif cmd[1] == "cat-file":
            assert cmd[2] == "--batch-check=%(objectname) %(objecttype)"
            data = b"".join(item + b" blob\n" for item in kw["input_data"].splitlines())
        return code, data, err

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", git)
    return case


def test_exact_crlf_survives_preview_and_apply(crlf):
    before = crlf.script.read_bytes()
    token = crlf.run()["preview_sha256"]
    assert crlf.run("--apply", token)["status"] == "completed"
    assert crlf.script.read_bytes() == before


def test_windows_implicit_crlf_is_batched_with_pinned_scripts(crlf, monkeypatch):
    # The old checkout left most paths unspecified. No local autocrlf key and
    # the helper cannot see MinGit's system config. Use only the byte stand-in.
    monkeypatch.setattr(cli.offline, "sys", SimpleNamespace(platform="win32"))
    for i in range(32):
        path = crlf.repo / f"source {i:02}.py"
        path.write_bytes(crlf.script.read_bytes())
        crlf.scripts.append(path)
    preview = crlf.run()
    assert preview["status"] == "preview", preview
    assert crlf.conversions == ["index", "worktree", "eol"]
    last = crlf.scripts[-1]
    original = last.read_bytes()
    for change in (original.replace(b"first", b"other"), original.replace(b"\r\n", b"\n", 1)):
        last.write_bytes(change)
        assert crlf.run()["status"] == "refused" and crlf.marker.read_bytes() == crlf.raw
    last.write_bytes(original)
    assert crlf.run("--apply", preview["preview_sha256"])["status"] == "completed"


def test_autocrlf_needs_a_text_checkout_and_respects_local_overrides(crlf, monkeypatch):
    crlf.cached = crlf.attrs = b""
    monkeypatch.setattr(cli.offline, "sys", SimpleNamespace(platform="linux"))
    assert crlf.run()["status"] == "refused"
    crlf.autocrlf = b"true"
    assert crlf.run()["status"] == "preview"
    monkeypatch.setattr(cli.offline, "sys", SimpleNamespace(platform="win32"))
    for setting in (b"false", b"input"):
        crlf.autocrlf = setting
        assert crlf.run()["status"] == "refused"
    crlf.autocrlf = None
    assert crlf.run()["status"] == "preview"
    # An unchanged file may still have its old Windows bytes after an
    # upgrade adds * text=auto eol=lf. Explicit binary data stays exact.
    crlf.cached = crlf.attrs = b"run.cmd\0text\0auto\0run.cmd\0eol\0lf\0"
    assert crlf.run()["status"] == "preview"
    for attr in (b"text\0unset", b"text\0set\0run.cmd\0eol\0lf", b"filter\0unspecified",
                 b"working-tree-encoding\0UTF-16", b"ident\0set", b"crlf\0set"):
        crlf.cached = crlf.attrs = b"run.cmd\0" + attr + b"\0"
        assert crlf.run()["status"] == "refused"
    crlf.cached = crlf.attrs = b"run.cmd\0text\0auto\0"
    assert crlf.run()["status"] == "preview"
    for eol in (b"i/-text w/-text attr/", b"i/lf w/mixed attr/", b"i/mixed w/crlf attr/",
                b"i/lf w/crlf attr/\tother.cmd\0i/lf w/crlf attr/"):
        crlf.eol = eol
        assert crlf.run()["status"] == "refused" and crlf.marker.read_bytes() == crlf.raw


def test_crlf_must_match_the_first_raw_observation(crlf, monkeypatch):
    capture = git_ops._run_git_process_bounded

    def earlier_bytes(cmd, **kw):
        code, data, err = capture(cmd, **kw)
        if kw["cwd"] == crlf.repo and cmd[1] == "hash-object":
            data = data.splitlines()[0] + b"\n" + b"0" * 40 + b"\n"
        return code, data, err

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", earlier_bytes)
    assert "differ from HEAD" in crlf.run()["message"]
    assert crlf.marker.read_bytes() == crlf.raw


def test_crlf_never_hides_edits_or_a_different_index(crlf):
    c = crlf
    token = c.run()["preview_sha256"]
    before = c.script.read_bytes()
    for edit in (before.replace(b"first", b"later"), before.replace(b"\r\n", b"\n", 1),
                 before + b"\r\n", c.blob):
        c.script.write_bytes(edit)
        assert c.run("--apply", token)["status"] == "refused"
    c.script.write_bytes(before)
    c.stage = c.stage.replace(b"100644", b"100755")
    assert c.run()["status"] == "refused" and c.marker.read_bytes() == c.raw


@pytest.mark.parametrize("late", ["run.cmd", ".git/index", ".git/HEAD"])
def test_crlf_checkout_rechecks_after_hashing(crlf, monkeypatch, late):
    capture = git_ops._run_git_process_bounded

    def changed(cmd, **kw):
        result = capture(cmd, **kw)
        if kw["cwd"] == crlf.repo and cmd[1:3] == ["ls-files", "--others"]:
            (crlf.repo / late).write_bytes(b"later change")
        return result

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", changed)
    assert crlf.run()["status"] == "refused" and (crlf.repo / late).read_bytes() == b"later change"
    assert crlf.marker.read_bytes() == crlf.raw


def test_crlf_needs_matching_attributes_without_other_conversions(crlf):
    attrs = crlf.attrs
    crlf.cached = b""
    assert crlf.run()["status"] == "refused"
    crlf.cached = attrs
    for other in (attrs.replace(b"crlf", b"lf"), attrs[:-1], attrs.replace(b"run.cmd", b"other.cmd"),
                  attrs + b"run.cmd\0filter\0unspecified\0", attrs + b"run.cmd\0working-tree-encoding\0UTF-16\0",
                  attrs + b"run.cmd\0ident\0set\0"):
        crlf.attrs = other
        assert crlf.run()["status"] == "refused"
    crlf.attrs = attrs
    info = crlf.repo / ".git/info"
    info.mkdir()
    (info / "attributes").write_bytes(b"*.cmd text eol=crlf\n")
    assert crlf.run()["status"] == "refused"
    assert crlf.marker.read_bytes() == crlf.raw


@pytest.mark.parametrize("name", ["MERGE_HEAD", "index.lock", "hooks/post-checkout", git_ops.UPDATE_INTENT_MARKER_NAME])
def test_other_git_owners_keep_marker(case, name):
    file = case.repo / ".git" / name
    file.parent.mkdir(exist_ok=True)
    file.write_bytes(b"pending")
    assert case.run()["status"] == "refused" and case.marker.read_bytes() == case.raw


def test_conflicting_environment_and_unconfirmed_writers(case, monkeypatch):
    assert case.run(OUROBOROS_PID_FILE="")["status"] == "refused"
    assert case.run(GIT_DIR=str(case.source / ".git"))["status"] == "refused"
    assert case.run(GIT_CONFIG_PARAMETERS="")["status"] == "refused"
    with monkeypatch.context() as guard:
        guard.setattr(owned_shutdown, "owned_records", lambda *a, **kw: [{"kind": "service"}])
        assert case.run()["status"] == "refused"
    monkeypatch.setattr(launch_custody, "writer_selection", lambda root: ([], [], False))
    assert case.run()["status"] == "refused"
    assert case.marker.read_bytes() == case.raw and not case.pid.exists()


def test_held_lock_or_pending_adoption_prevents_preview(case):
    for path in (case.pid, case.root / "state/server.lock", case.root / "locks/managed_update.lock"):
        path.parent.mkdir(exist_ok=True)
        with path.open("w+b") as handle:
            platform_layer.file_lock_exclusive_nb(handle.fileno())
            try:
                assert case.run()["status"] == "refused"
            finally:
                platform_layer.file_unlock(handle.fileno())
    (case.source / ".git/ouroboros-body-adoption").write_bytes(b"pending")
    assert case.run()["status"] == "refused" and case.marker.read_bytes() == case.raw


def test_pending_reset_or_other_switch_prevents_release(case):
    c = case
    token = c.run()["preview_sha256"]
    witness = c.root / "state/state.initialized.json"
    original = witness.read_bytes()
    witness.write_bytes(b'{"phase":"pending","initialization_id":"2","origin":"owner_reset"}')
    assert c.run("--apply", token)["status"] == "refused"
    witness.write_bytes(original)
    intent = c.root / "state/switch_intent.json"
    intent.write_bytes(b"{}")
    assert c.run()["status"] == "refused"
    assert intent.read_bytes() == b"{}" and c.marker.read_bytes() == c.raw


@pytest.mark.parametrize("late", ["marker", "settings", "receipt", "tree", "archive", "owner"])
def test_change_under_all_locks_refuses_release(case, monkeypatch, late):
    c = case
    preview, archive = c.run(), cli._archive
    folder = Path(preview["evidence"])

    def after_save(observation):
        at = archive(observation)
        if late == "owner":
            def refuse(*args):
                raise ValueError("handoff changed")

            monkeypatch.setattr(c.owner, "verify", refuse)
        else:
            path = {"marker": c.marker, "settings": c.settings, "receipt": c.receipt,
                    "tree": c.repo / "BIBLE.md", "archive": folder / "README.txt"}[late]
            path.write_bytes(c.raw + b" " if late == "marker" else b"{}")
        return at

    monkeypatch.setattr(cli, "_archive", after_save)
    result = c.run("--apply", preview["preview_sha256"])
    assert result["status"] == "refused" and result["marker_removal"] == "not attempted"
    assert c.marker.read_bytes() == (c.raw + b" " if late == "marker" else c.raw)
    assert (folder / "update.json").read_bytes() == c.raw


def test_sync_failure_retry_and_uncertain_removal(case, monkeypatch):
    c = case
    preview = c.run()
    folder = Path(preview["evidence"])
    flags = ("--apply", preview["preview_sha256"])
    sync = utils.fsync_folder

    def fail(path):
        if path == failure:
            raise OSError("sync failed")
        sync(path)

    monkeypatch.setattr(utils, "fsync_folder", fail)
    failure = folder.parent
    assert c.run(*flags)["status"] == "refused" and c.marker.read_bytes() == c.raw
    saved = _files(folder)
    failure = c.marker.parent
    result = c.run(*flags)
    assert result["status"] == result["marker_removal"] == "unconfirmed"
    assert not c.marker.exists() and _files(folder) == saved
