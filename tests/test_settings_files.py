"""Foreground Setting paths: only invented values and temporary task state."""
from __future__ import annotations

import errno
import json
import os
import pathlib
import stat
import sys

import pytest

from ouroboros.tools import process_facts as facts
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.workspace_preflight import OPEN_SCRATCH_DIR, SESSION_SCRATCH_DIRNAME
from tests._private_scratch import _synthetic_temp_parent  # noqa: F401 -- isolated scratch parent

TASK_ID = "settings-files-test"
KEY = "GARDEN_CARD"
VALUE = "-----BEGIN NOTE-----\r\na fictional garden marker\r\n-----END NOTE-----"
WRITTEN = VALUE.replace("\r\n", "\n") + "\n"
FILE_ARGS = {facts.SETTINGS_FILE_FIELD: {"CARD_FILE": KEY}}
READER = "import os,pathlib; p=pathlib.Path(os.environ['CARD_FILE']); print(len(p.read_bytes().splitlines()))"
CONSUMER = f"import subprocess,sys; subprocess.run([sys.executable, '-c', {READER!r}], check=True)"
LOCAL_FILES_SUPPORTED = os.name == "posix" and sys.platform in {"darwin", "linux"}
NATIVE = pytest.mark.skipif(not LOCAL_FILES_SUPPORTED, reason="native POSIX foreground files only")


@pytest.fixture
def local(tmp_path, monkeypatch):
    repo, workspace, drive = (tmp_path / name for name in ("repo", "workspace", "drive"))
    for path in (repo, workspace, drive):
        path.mkdir()
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: {KEY: VALUE, "GARDEN_KIND": "rose"})
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_kw: (True, ""))
    ctx = ToolContext(repo_dir=repo, drive_root=drive, workspace_root=workspace, workspace_mode="external", task_id=TASK_ID)
    registry = ToolRegistry(repo, drive)
    registry.set_context(ctx)
    return registry, ctx, drive


def _owner_home(drive):
    return drive / "task_drives" / TASK_ID / SESSION_SCRATCH_DIRNAME


def _notes(drive):
    return list((drive / OPEN_SCRATCH_DIR / TASK_ID).glob("*.json"))


@NATIVE
def test_ownership_precedes_bytes_and_both_directories_are_private(local, monkeypatch):
    _, ctx, drive = local
    opened = []
    real_open = os.open

    def observe(path, flags, *args, **kwargs):
        if pathlib.Path(str(path)).name == "setting-0":
            [owner] = _owner_home(drive).iterdir()
            [note] = _notes(drive)
            record = json.loads((owner / "scratch.json").read_text())
            assert pathlib.Path(record["path"]) == pathlib.Path(path).parent.parent
            assert json.loads(note.read_text())["owner"] == str(owner)
            opened.append(path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", observe)
    paths = []
    for _ in range(2):
        with facts.process_environment_scope(ctx, "run_command", FILE_ARGS) as error:
            assert error is None
            path = pathlib.Path(facts.selected_process_environment()["CARD_FILE"])
            assert str(path) == opened[-1]
            assert path.read_bytes() == WRITTEN.encode()
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            for directory in (path.parent, path.parent.parent):
                assert stat.S_IMODE(directory.stat().st_mode) == 0o700
            for form in (VALUE, WRITTEN, WRITTEN.strip()):
                shown = facts.masked_process_text(f"before {form} {path} {path.parent.parent.name} after")
                assert "garden marker" not in shown and path.parent.parent.name not in shown
                assert "before" in shown and "after" in shown
            paths.append(path)
        assert not path.exists() and not path.parent.parent.exists()
        assert _notes(drive) == [] and list(_owner_home(drive).iterdir()) == []
    assert paths[0] != paths[1]


@NATIVE
@pytest.mark.parametrize("tool,args", [
    ("run_command", {"cmd": [sys.executable, "-c", CONSUMER]}),
    ("run_script", {"interpreter": sys.executable, "script": CONSUMER}),
    ("verify_and_record", {"contract_kind": "explicit_command", "check": [sys.executable, "-c", CONSUMER],
                           "expected": "3", "expected_match": "exact_line"}),
])
def test_native_foreground_consumer_receives_path_and_ordinary_env(local, tool, args):
    registry, _, drive = local
    result = registry.execute_result(tool, {**args, **FILE_ARGS, "env_from_settings": {"PLANT": "GARDEN_KIND"}})
    assert result.status == "ok", result.text
    assert "3" in result.text and "garden marker" not in result.text
    assert _notes(drive) == [] and list(_owner_home(drive).iterdir()) == []


@NATIVE
@pytest.mark.parametrize("cmd,timeout", [([sys.executable, "-c", CONSUMER + "; raise SystemExit(7)"], 10),
                                        ([sys.executable, "-c", CONSUMER + "; import time; time.sleep(3)"], 1)])
def test_command_failure_and_timeout_release_owned_scratch(local, cmd, timeout):
    registry, _, drive = local
    result = registry.execute_result("run_command", {"cmd": cmd, "timeout_sec": timeout, **FILE_ARGS})
    assert result.status != "ok", result.text
    assert _notes(drive) == [] and list(_owner_home(drive).iterdir()) == []


@NATIVE
@pytest.mark.parametrize("tool,extra,code", [
    ("run_command", {"outputs": ["report.txt"]}, "SECRET_FILES_INCOMPATIBLE"),
    ("run_script", {"outputs": ["report.txt"]}, "SECRET_FILES_INCOMPATIBLE"),
    ("verify_and_record", {"contract_kind": "explicit_command", "expected_match": "bytes_equal"}, "SECRET_FILES_INCOMPATIBLE"),
    ("start_service", {}, "SECRET_FILES_UNAVAILABLE"),
    ("run_command", {"env_from_settings": {"CARD_FILE": "GARDEN_KIND"}}, "SECRET_FILES_INVALID"),
    ("run_command", {facts.SETTINGS_FILE_FIELD: {"CARD_FILE": "no such key/and an arbitrary string"}}, "SECRET_FILES_INVALID"),
])
def test_incompatible_or_invalid_requests_stop_before_allocation(local, tool, extra, code, monkeypatch):
    _, ctx, drive = local
    monkeypatch.setattr(facts, "_materialize_settings_files", lambda *_: pytest.fail("must not allocate"))
    with facts.process_environment_scope(ctx, tool, {**FILE_ARGS, **extra}) as error:
        assert error.code == ("CAPABILITY_UNAVAILABLE" if tool == "start_service" else "TOOL_ARG_ERROR")
        assert code in error.text
        assert "arbitrary string" not in error.text
    assert not _owner_home(drive).exists()


@pytest.mark.parametrize("target", ["windows", "remote", "managed", "readonly"])
def test_unsupported_target_or_access_refuses_before_writing(local, target, monkeypatch):
    from types import SimpleNamespace

    _, ctx, drive = local
    if target == "windows":
        monkeypatch.setattr(facts, "sys", SimpleNamespace(platform="win32"))
    elif target == "remote":
        monkeypatch.setattr("ouroboros.workspace_executor.executor_ref_from_ctx", lambda *_: SimpleNamespace(kind="docker"))
    elif target == "managed":
        monkeypatch.setattr("ouroboros.work_domain.managed", lambda: True)
    else:
        monkeypatch.setattr(facts, "settings_environment_allowed", lambda *_: False)
    with facts.process_environment_scope(ctx, "run_command", FILE_ARGS) as error:
        assert error.code == ("ACCESS_BLOCKED" if target == "readonly" else "CAPABILITY_UNAVAILABLE")
        if target != "readonly":
            assert "SECRET_FILES_UNAVAILABLE" in error.text
    assert not _owner_home(drive).exists()


@NATIVE
@pytest.mark.parametrize("place", ["git", "execution", "temp"])
def test_an_unfit_place_is_not_called_an_invalid_setting_and_leaves_nothing(local, tmp_path, monkeypatch, place):
    """The task's own folder inside a Git working tree or over the project, or the temp folder in a Git tree."""
    registry, ctx, drive = local
    if place == "git":
        (tmp_path / ".git").mkdir()
    elif place == "execution":
        ctx.repo_dir = drive
    else:
        (tmp_path / "temp" / ".git").mkdir(parents=True)
    args = {"cmd": [sys.executable, "-c", CONSUMER], **FILE_ARGS}
    for _ in range(2):
        with facts.process_environment_scope(ctx, "run_command", args) as refused:
            assert (refused.status, refused.code) == ("error", "TOOL_ERROR")
            assert "SECRET_FILES_PREPARATION_FAILED" in refused.text and "Settings" not in refused.text
            assert ("overlaps the execution tree" if place == "execution" else "Git working tree") in refused.text
            assert refused.meta["process_not_started"] and refused.meta["operation_outcome"] == "completed_no_effect"
            assert WRITTEN not in refused.text and VALUE not in refused.text
    left = list(_owner_home(drive).iterdir()) if _owner_home(drive).exists() else []
    assert left == [] and not _notes(drive)


@NATIVE
@pytest.mark.parametrize("preparation_fails,keep,dispatch", [
    (False, "files", "registry"),
    (True, "files", "registry"),
    (True, "records", "registry"),
    (True, None, "registry"),
    (True, "files", "direct"),
])
def test_failed_cleanup_keeps_the_custody_record(local, monkeypatch, tmp_path, preparation_fails, keep, dispatch):
    from ouroboros import session_scratch, session_scratch_allocation as allocation
    from ouroboros.tools.shell import _run_shell
    from ouroboros.tools.tool_result import _install_tool_result_sidecar, _published_tool_result, _restore_tool_result_sidecar
    from tests.test_tool_classification_differential import CURRENT_PRODUCER_CONTRACTS, _published_answer

    registry, ctx, drive = local
    prepared = []
    marker_bytes = []
    real_prepare, real_open, real_unlink = allocation.prepare_session_scratch, os.open, os.unlink
    marker_name = session_scratch.SCRATCH_MARKER
    leftover = "settings-cleanup-refusal.txt"

    def record_workspace(*args, **kwargs):
        workspace = real_prepare(*args, **kwargs)
        assert workspace.parent.parent == (tmp_path / "temp").resolve()
        if keep == "records":
            (workspace.parent / leftover).write_bytes(b"synthetic leftover beside w")
        marker_bytes.append((workspace.parent / marker_name).read_bytes())
        prepared.append(workspace)
        return workspace

    def maybe_fail_open(path, flags, *args, **kwargs):
        if preparation_fails and prepared and path == str(prepared[0] / "setting-1"):
            assert (prepared[0] / "setting-0").read_bytes() == WRITTEN.encode()
            raise OSError(errno.ENOSPC, f"synthetic preparation failure: {VALUE}")
        return real_open(path, flags, *args, **kwargs)

    def maybe_keep(path, *args, **kwargs):
        if (keep == "files" and pathlib.Path(path).name == "setting-0"
                or keep == "records" and pathlib.Path(path).name == leftover):
            raise PermissionError("synthetic unlink refusal")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(allocation, "prepare_session_scratch", record_workspace)
    monkeypatch.setattr(os, "open", maybe_fail_open)
    monkeypatch.setattr(os, "unlink", maybe_keep)
    refs = {"CARD_FILE": KEY, "PLANT_FILE": "GARDEN_KIND"}
    args = {"cmd": [sys.executable, "-c", READER], facts.SETTINGS_FILE_FIELD: refs}
    if dispatch == "registry":
        result = registry.execute_result("run_command", args)
    else:
        sentinel = object()
        token = _install_tool_result_sidecar(ctx, sentinel)
        try:
            text = _run_shell(ctx, **args)
            result = _published_tool_result(ctx, sentinel)
            assert text == result.text
        finally:
            _restore_tool_result_sidecar(token)

    [workspace] = prepared
    assert result.status == ("error" if preparation_fails else "ok"), result.text
    if preparation_fails:
        assert result.code == "TOOL_ERROR" and "SECRET_FILES_PREPARATION_FAILED" in result.text
        assert os.strerror(errno.ENOSPC) in result.text and VALUE not in result.text
        expected = CURRENT_PRODUCER_CONTRACTS["native:TOOL_ERROR:SECRET_FILES_PREPARATION_FAILED"]
        assert _published_answer("run_command", result) == expected
    else:
        assert _published_answer("run_command", result) == (False, "ok")
    assert result.meta.get("process_not_started", False) == preparation_fails
    assert result.meta["operation_outcome"] == (
        "completed" if not preparation_fails else "unknown" if keep == "files" else "completed_no_effect")
    assert "garden marker" not in str(result) and workspace.parent.name not in str(result)
    if keep:
        assert result.meta["settings_file_cleanup"] == f"{keep}_unconfirmed"
        assert "SECRET_FILE_CLEANUP_FAILED" in result.text
        [owner] = _owner_home(drive).iterdir()
        [note] = _notes(drive)
        assert json.loads(note.read_text())["owner"] == str(owner)
        assert session_scratch.recorded_scratch(owner / "scratch.json") == workspace.parent
        assert (workspace.parent / marker_name).read_bytes() == marker_bytes[0]
        if keep == "files":
            assert "settings files may remain" in result.text and (workspace / "setting-0").is_file()
        else:
            assert "no settings files remain" in result.text and not workspace.exists()
            assert (workspace.parent / leftover).read_bytes() == b"synthetic leftover beside w"
        monkeypatch.setattr(os, "unlink", real_unlink)
        assert session_scratch.release_session_scratch(owner.parent.parent) == []
        assert not workspace.parent.exists()
    else:
        assert "settings_file_cleanup" not in result.meta and "SECRET_FILE_CLEANUP_FAILED" not in result.text
        assert not workspace.parent.exists() and _notes(drive) == [] and list(_owner_home(drive).iterdir()) == []


def test_invalid_refs_are_not_projected_as_secrets_or_diagnostics(local):
    from ouroboros.safety import _redact_secrets_in_arguments
    from ouroboros.utils import sanitize_tool_args_for_log

    bad = {facts.SETTINGS_FILE_FIELD: {"CARD_FILE": "unknownPrivateMarker"}}
    assert "unknownPrivateMarker" not in str(_redact_secrets_in_arguments(bad, tool_name="run_command", configured_secrets=()))
    assert "unknownPrivateMarker" not in str(sanitize_tool_args_for_log("run_command", bad))
    assert _redact_secrets_in_arguments(FILE_ARGS, tool_name="run_command", configured_secrets=()) == FILE_ARGS


def _delegated(registry, ctx, surface="external_workspace", cap=""):
    from ouroboros.contracts.task_constraint import TaskConstraint

    ctx.task_constraint = TaskConstraint(mode="acting_subagent", surface=surface, write_root=str(ctx.workspace_root))
    ctx.task_metadata = {**(ctx.task_metadata or {}), **({"runtime_mode_cap": cap} if cap else {})}


@pytest.mark.parametrize("cap,granted", [("", True), ("cyber_pro", True), ("pro", False), ("light", False)])
@pytest.mark.parametrize("tool", ["run_command", "start_service"])
def test_the_grant_follows_this_task_s_own_mode_for_both_reference_maps(local, monkeypatch, cap, granted, tool):
    registry, ctx, _ = local
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr("ouroboros.config.get_runtime_mode", lambda: "cyber_pro")
    _delegated(registry, ctx, cap=cap)
    monkeypatch.setattr("ouroboros.config.load_settings", lambda *a, **k: pytest.fail("the policy reads no Settings"))
    for field in ("env_from_settings", *([facts.SETTINGS_FILE_FIELD] if tool != "start_service" else [])):
        refusal = facts.settings_reference_refusal(ctx, tool, {field: {"CARD": KEY}})
        if not granted:
            assert refusal.code == "ACCESS_BLOCKED" and refusal.meta["operation_outcome"] == "completed_no_effect"
        elif field == "env_from_settings" or LOCAL_FILES_SUPPORTED:
            assert refusal is None
        else:
            assert (refusal.status, refusal.code) == ("unavailable", "CAPABILITY_UNAVAILABLE")


def test_a_presence_ceiling_still_refuses_an_otherwise_eligible_actor(local, monkeypatch):
    _, ctx, _ = local
    assert facts.settings_environment_allowed(ctx)
    monkeypatch.setattr("ouroboros.presence_authority.presence_ceiling_from_context", lambda _ctx: object())
    assert not facts.settings_environment_allowed(ctx)


@pytest.mark.parametrize("tool,args,code", [
    ("run_command", {"cmd": ["true"], facts.SETTINGS_FILE_FIELD: {"CARD_FILE": KEY}, "outputs": ["report.txt"]},
     "SECRET_FILES_INCOMPATIBLE" if LOCAL_FILES_SUPPORTED else "SECRET_FILES_UNAVAILABLE"),
    ("run_command", {"cmd": ["true"], facts.SETTINGS_FILE_FIELD: "not a map"}, "SECRET_FILES_INVALID"),
    ("run_command", {"cmd": ["true"], facts.SETTINGS_FILE_FIELD: {"CARD_FILE": KEY}, "env_from_settings": {"CARD_FILE": KEY}},
     "SECRET_FILES_INVALID" if LOCAL_FILES_SUPPORTED else "SECRET_FILES_UNAVAILABLE"),
    ("run_command", {"cmd": ["true"], "env_from_settings": {"NOT=NAME": KEY}}, "env_from_settings"),
    ("denied", {"cmd": ["true"], "env_from_settings": {"CARD": KEY}}, "PROCESS_ENV_REFERENCE_BLOCKED"),
    ("denied", {"cmd": ["true"], facts.SETTINGS_FILE_FIELD: {"CARD_FILE": KEY}}, "PROCESS_ENV_REFERENCE_BLOCKED"),
])
def test_a_call_that_cannot_run_is_refused_before_a_model_or_a_setting_is_read(local, monkeypatch, tool, args, code):
    registry, ctx, drive = local
    if tool == "denied":
        _delegated(registry, ctx)  # an acting subagent under the fixture's ``advanced`` mode
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_kw: pytest.fail("must not be assessed"))
    monkeypatch.setattr("ouroboros.config.selection_settings", lambda *_a, **_kw: pytest.fail("must not read Settings"))
    result = registry.execute_result("run_command", args)
    expected = ("blocked", "ACCESS_BLOCKED") if tool == "denied" else ("error", "TOOL_ARG_ERROR")
    if code == "SECRET_FILES_UNAVAILABLE":
        expected = ("unavailable", "CAPABILITY_UNAVAILABLE")
    assert (result.status, result.code) == expected and code in result.text, result.text
    assert result.meta["process_not_started"] and result.meta["operation_outcome"] == "completed_no_effect"
    assert KEY not in result.text and not _owner_home(drive).exists() and not _notes(drive)


@NATIVE
def test_the_error_names_the_map_it_is_about(local):
    registry, _, _ = local
    missing = {"cmd": ["true"], "env_from_settings": {"CARD": "ABSENT_GARDEN_CARD"}}
    for extra in ({}, {facts.SETTINGS_FILE_FIELD: {}}, {facts.SETTINGS_FILE_FIELD: {"CARD_FILE": KEY}}):
        result = registry.execute_result("run_command", {**missing, **extra})
        assert result.status == "error" and "SECRET_FILES" not in result.text, result.text
    bad_file = registry.execute_result("run_command", {"cmd": ["true"], facts.SETTINGS_FILE_FIELD: {"CARD": "ABSENT_GARDEN_CARD"}})
    assert "SECRET_FILES_INVALID" in bad_file.text
    assert registry.execute_result("run_command", {"cmd": ["true"], facts.SETTINGS_FILE_FIELD: {}}).status == "ok"
