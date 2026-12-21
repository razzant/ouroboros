"""Readonly session inputs preserve native read policy at the actual start seam."""
import copy
import hashlib
import json
import os
import pathlib
import shutil
import stat
import sys

import pytest

from tests.test_delegated_skill_payload import _payload_ctx, _StartStub


def test_admitted_placed_source_handle_carries_digest_to_copy(tmp_path, monkeypatch):
    from ouroboros import artifacts
    from ouroboros.delegate_readonly_inputs import copy_selection, resolve_selection

    ctx = _payload_ctx(tmp_path, monkeypatch)
    data = b"A short fictional note.\n"
    ref = artifacts.store_actor_source_bytes(ctx.drive_root, ctx.task_id, category="tool_results",
                                             source_id="fictional-note", data=data, extension="txt")
    copy_file = artifacts.copy_artifact_file
    expectations = []

    def observe_copy(source, destination, *, expected, mode, **kwargs):
        expectations.append(expected)
        return copy_file(source, destination, expected=expected, mode=mode, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", observe_copy)
    selected = resolve_selection(ctx, [{"root": ref["root"], "path": ref["path"]}])
    [receipt] = copy_selection(selected, tmp_path / "copy")
    assert expectations == [{"sha256": ref["sha256"]}]
    assert receipt["sha256"] == ref["sha256"] and pathlib.Path(receipt["local"]).read_bytes() == data


@pytest.mark.parametrize("failure", ["occupied-address", "work-identity", "local-identity"])
def test_selected_input_refusal_survives_cleanup_error(tmp_path, monkeypatch, caplog, failure):
    from ouroboros import artifact_storage, artifacts, delegate_readonly_inputs as inputs, work_domain

    source = tmp_path / "brief.txt"
    source.write_bytes(b"selected bytes")
    row = {"root": "active_workspace", "path": source.name, "source": str(source)}
    root = tmp_path / "copies"
    if failure.endswith("-identity"):
        row["_expected"] = {"size": source.stat().st_size + 1}
        if failure == "work-identity":
            monkeypatch.setattr(work_domain, "is_work", lambda path: path == str(source))
            monkeypatch.setattr(work_domain, "measure", artifacts.stream_artifact_file)
        else:
            assert not work_domain.is_work(source)
            monkeypatch.setattr(artifact_storage, "clone_file", lambda *_: False)
    else:
        [first] = inputs.copy_selection([row], root)
        occupant = pathlib.Path(first["local"])
        occupant.write_bytes(b"unrelated bytes")

    cleanup_error = PermissionError("selected staging file cannot be removed")
    unlink = pathlib.Path.unlink
    prefix = f".{source.name}.tmp."
    if failure == "local-identity":
        prefix = "." + prefix

    def fail_owned_unlink(path, *args, **kwargs):
        if path.parent == root / inputs.SELECTED_DIR and path.name.startswith(prefix):
            raise cleanup_error
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "unlink", fail_owned_unlink)
    with pytest.raises(inputs.InputSelectionError) as refused:
        inputs.copy_selection([row, row], root)
    error = refused.value
    assert error.code == "input_files_unavailable"
    failed, later = error.results
    assert failed["source"] == str(source) and later["status"] == "not_attempted"
    assert failed["detail"] == str(error.__cause__)
    if failure.endswith("-identity"):
        assert isinstance(error.__cause__, artifacts.ArtifactIdentityError)
        assert failed["status"] == "changed"
        if failure == "local-identity":
            assert error.__cause__.source_path == source
            [staging] = (root / inputs.SELECTED_DIR).iterdir()
            assert staging.name.startswith(prefix) and staging.read_bytes() == source.read_bytes()
    else:
        assert failed["status"] == "copy_failed" and "already holds other bytes" in failed["detail"]
        assert occupant.read_bytes() == b"unrelated bytes"
    [warning] = [record for record in caplog.records if record.name == artifact_storage.__name__]
    assert warning.exc_info[1] is cleanup_error
    assert str(root / inputs.SELECTED_DIR) in warning.getMessage()


def test_selected_input_cleanup_only_error_surfaces_inside_callers_exception_handler(tmp_path, monkeypatch):
    from ouroboros import delegate_readonly_inputs as inputs

    source = tmp_path / "brief.txt"
    source.write_bytes(b"selected bytes")
    row = {"root": "active_workspace", "path": source.name, "source": str(source)}
    root = tmp_path / "copies"
    [first] = inputs.copy_selection([row], root)
    cleanup_error = OSError("redundant staging file cannot be removed")
    unlink = pathlib.Path.unlink

    def fail_redundant_unlink(path, *args, **kwargs):
        if path.parent == root / inputs.SELECTED_DIR and path.name.startswith(f".{source.name}.tmp."):
            raise cleanup_error
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "unlink", fail_redundant_unlink)
    try:
        raise ValueError("unrelated caller error")
    except ValueError:
        with pytest.raises(OSError) as caught:
            inputs.copy_selection([row], root)
    assert caught.value is cleanup_error
    assert pathlib.Path(first["local"]).read_bytes() == source.read_bytes()


def test_selected_input_refusal_preserves_replacement_at_staging_name(tmp_path, monkeypatch):
    from ouroboros import delegate_readonly_inputs as inputs

    source = tmp_path / "brief.txt"
    source.write_bytes(b"selected bytes")
    row = {"root": "active_workspace", "path": source.name, "source": str(source)}
    root = tmp_path / "copies"
    selected = root / inputs.SELECTED_DIR

    def refuse(_reader, _path):
        [staging] = selected.iterdir()
        staging.rename(tmp_path / "moved-original")
        staging.write_bytes(b"another writer's file")
        raise PermissionError("receiver cannot read selected address")

    monkeypatch.setattr(inputs, "_admit_copy_address", refuse)
    with pytest.raises(inputs.InputSelectionError) as refused:
        inputs.copy_selection([row], root, receiving=object())
    assert refused.value.results[0]["status"] == "denied"
    [staging] = selected.iterdir()
    assert staging.read_bytes() == b"another writer's file"


@pytest.mark.parametrize("blocked", [False, True], ids=["duplicate", "rejected-after-chmod"])
def test_readonly_windows_staging_is_removed_without_unlocking_the_selected_file(tmp_path, monkeypatch, blocked):
    from types import SimpleNamespace

    from ouroboros import artifact_storage, delegate_readonly_inputs as inputs

    source = tmp_path / "brief.txt"
    source.write_bytes(b"selected bytes")
    source.chmod(stat.S_IREAD)
    root = tmp_path / "copies"
    selected = root / inputs.SELECTED_DIR
    row = {"root": "active_workspace", "path": source.name, "source": str(source)}
    [first] = inputs.copy_selection([row], root)
    original = pathlib.Path(first["local"])
    first_stamp = original.stat()
    staging_unlink = pathlib.Path.unlink

    def windows_unlink(path, *args, **kwargs):
        if path.parent == selected and not path.stat().st_mode & stat.S_IWRITE:
            raise PermissionError("Windows cannot unlink a read-only file")
        return staging_unlink(path, *args, **kwargs)

    if sys.platform != "win32":
        monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="win32"))
        monkeypatch.setattr(pathlib.Path, "unlink", windows_unlink)
    try:
        if blocked:
            def deny(_reader, _address):
                raise PermissionError("reader denied after copying")

            monkeypatch.setattr(inputs, "_admit_copy_address", deny)
            with pytest.raises(inputs.InputSelectionError) as caught:
                inputs.copy_selection([row], root, receiving=object())
            assert caught.value.results[0]["detail"] == "reader denied after copying"
        else:
            assert inputs.copy_selection([row], root) == [first]
        assert list(selected.iterdir()) == [original.parent]
        assert original.read_bytes() == b"selected bytes"
        assert os.path.samestat(first_stamp, original.stat()) and not os.path.samefile(source, original)
        assert not (original.stat().st_mode | source.stat().st_mode) & stat.S_IWRITE
    finally:  # Windows's ordinary temp cleanup also needs writable fixture files.
        original.chmod(stat.S_IWRITE | stat.S_IREAD)
        source.chmod(stat.S_IWRITE | stat.S_IREAD)


@pytest.mark.parametrize("flag", [
    pytest.param(0, id="stream-without-copystat"),
    pytest.param(stat.UF_IMMUTABLE, id="macos-immutable",
                 marks=pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS file flags")),
    pytest.param(stat.UF_APPEND, id="macos-append-only",
                 marks=pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS file flags")),
])
def test_selected_files_stage_and_retire_without_source_flags(tmp_path, monkeypatch, flag):
    from ouroboros import artifact_storage, delegate_readonly_inputs as inputs

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    source = (ctx.drive_root / "task_drives" / ctx.task_id / "brief.txt").resolve()
    source.parent.mkdir(parents=True)
    body = b"selected bytes\n"
    source.write_bytes(body)
    source.chmod(0o600)
    selection = [{"root": "task_drive", "path": source.name}]
    digest = hashlib.sha256(body).hexdigest()

    if not flag:
        monkeypatch.setattr(artifact_storage, "clone_file", lambda *_: False)
        real_copystat = shutil.copystat

        def blocking_copystat(origin, target, **kwargs):
            if pathlib.Path(origin) == source:
                raise PermissionError("selected source metadata would block removal")
            return real_copystat(origin, target, **kwargs)

        monkeypatch.setattr(shutil, "copystat", blocking_copystat)

    try:
        if flag:
            os.chflags(source, flag)
        retained_root = inputs._retained_root(ctx, "success")
        delivery = inputs.prepare_readonly_inputs(ctx, "success", selection)
        [row] = delivery.selected
        assert (row["sha256"], row["size"]) == (digest, len(body))
        for path in (pathlib.Path(row["retained"]), pathlib.Path(row["local"])):
            assert path.read_bytes() == body and not path.samefile(source)
            if os.name != "nt":
                assert stat.S_IMODE(path.stat().st_mode) == 0o600
            if flag:
                assert path.stat().st_flags & flag == 0
        shutil.rmtree(delivery.scope_root)
        shutil.rmtree(retained_root)

        failed_root = inputs._retained_root(ctx, "failure")

        def fail_manifest(root, _lineage, rows):
            assert root == failed_root
            [copied] = rows
            assert pathlib.Path(copied["local"]).read_bytes() == body
            raise OSError("manifest could not be written")

        monkeypatch.setattr(inputs, "_write_manifest", fail_manifest)
        with pytest.raises(OSError, match="manifest could not be written"):
            inputs.prepare_readonly_inputs(ctx, "failure", selection)
        assert not failed_root.exists()
        assert source.read_bytes() == body
        if flag:
            assert source.stat().st_flags & flag == flag
    finally:
        if flag:
            # A failing regression can leave a flagged temporary behind. Only these fixture files share the name.
            for path in tmp_path.rglob("*brief.txt*"):
                if path.is_file() and (flags := path.stat().st_flags) & flag:
                    os.chflags(path, flags & ~flag)


def test_readonly_source_permissions_do_not_prevent_exact_session_input(tmp_path, monkeypatch):
    from ouroboros import claudexor_daemon, safety
    from ouroboros.tools.registry import ToolRegistry

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata.update(resource_intent={"kind": "explicit_none"}, parent_task_id="parent")
    parent = tmp_path / "data/task_drives/parent"
    parent.mkdir(parents=True)
    source = parent / "notes.txt"
    token = "ghp_" + "a" * 32
    source.write_text("Parent input with " + token, encoding="utf-8")
    source.chmod(0o444)
    binary = parent / "fixture.bin"
    binary.write_bytes(b"\xff\x00" + token.encode() + b"\r\n")
    owner_secret = ctx.drive_root / "settings.json"
    owner_secret.write_text('{"owner": "control"}', encoding="utf-8")
    secret_alias = parent / "ordinary.txt"
    secret_alias.hardlink_to(owner_secret)
    protected = parent / "oracle.txt"
    protected.write_text("black box bytes", encoding="utf-8")
    ctx.task_contract = {"resource_policy": {"protected_artifacts": [{
        "id": "oracle", "role": "black_box_reference", "paths": [str(protected)],
    }]}}
    native = copy.copy(ctx)
    native.task_constraint = {"mode": "local_readonly_subagent"}
    reader = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    reader.set_context(native)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    readable = reader.execute("read_file", {"root": "task_drive", "path": str(source)})
    assert "Parent input with " + token in readable
    assert "control" in reader.execute("read_file", {"root": "task_drive", "path": str(secret_alias)})
    assert "BLOCKED" in reader.execute("read_file", {"root": "task_drive", "path": str(protected)})
    seen = {}

    class Gateway(_StartStub):
        def start_run(self, request, **kwargs):
            scope = pathlib.Path(request["scope"]["root"])
            manifest_text = (scope / "inputs.json").read_text(encoding="utf-8")
            manifest = json.loads(manifest_text)
            sources = {row["source"] for row in manifest}
            assert str(secret_alias) in sources and str(protected) not in sources
            [note] = [row for row in manifest if row["source"] == str(source)]
            delivered = (scope / note["local"]).read_bytes()
            assert delivered == source.read_bytes()
            assert "masked_spans" not in note
            assert note["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
            assert note["sha256"] == hashlib.sha256(delivered).hexdigest()
            [binary_row] = [row for row in manifest if row["source"] == str(binary)]
            assert (scope / binary_row["local"]).read_bytes() == binary.read_bytes()
            assert binary_row["source_sha256"] == binary_row["sha256"]
            return super().start_run(request, **kwargs)

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: Gateway(seen))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    try:
        result = registry.execute_result("delegate_start", {
            "subagent_id": "payload-session", "access": "readonly", "prompt": "Read the parent notes.",
        })
        assert result.status == "ok", result.text
        assert json.loads(result.text).get("run_id") == "run-p1", result.text
        assert source.read_text(encoding="utf-8") == "Parent input with " + token
    finally:
        source.chmod(0o644)


def test_input_copy_failure_is_typed_unrun_without_pending_engine_custody(tmp_path, monkeypatch):
    """An input the host could not copy refuses the start before anything is recorded or sent, and the refusal says
    its inputs were not prepared (``inputs_unprepared``), never its folder. A configured child whose first start is
    so refused ends unrun at $0: its parent reads that its input files could not be prepared and no request to start
    its model was sent, with the producer's own cause, never that its route cannot run, another model or a sign-in;
    its trace and its card name that one cause."""
    from types import SimpleNamespace

    from ouroboros import (
        artifact_storage, artifacts, claudexor_daemon, delegate_custody, safety, subagent_bootstrap, subagent_runtime,
    )
    from ouroboros.agent_dispatch import _blocked_executor_terminal
    from ouroboros.project_dialogue import _completion_verdict
    from ouroboros.subagent_dispatch_notes import _fill_executor_blocked_caps
    from ouroboros.tools.registry import ToolRegistry

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    (ctx.active_repo_dir() / "notes.txt").write_text("permitted input", encoding="utf-8")
    seen = {}
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: _StartStub(seen))
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))

    def unavailable(*args, **kwargs):
        raise OSError("input verification failed")

    monkeypatch.setattr(artifacts, "stream_artifact_file", unavailable)
    monkeypatch.setattr(artifact_storage, "stream_artifact_file", unavailable)  # the copier reads through its own
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    refused = registry.execute_result("delegate_start", {
        "subagent_id": "payload-session", "access": "readonly", "prompt": "Read notes.",
    })
    result = json.loads(refused.text)
    assert result["reason"] == "readonly_inputs_unavailable" and result["definitely_unrun"] is True
    assert "workspace_unprepared" not in result, "an input that could not be copied is its own cause, not the folder"
    assert result["inputs_unprepared"] is True and "input verification failed" in result["detail"], result
    assert "request" not in seen and not delegate_custody.pending_invocations(ctx.drive_root)
    monkeypatch.setattr(subagent_runtime, "exact_start", lambda *_a, **_k: refused)
    monkeypatch.setattr(subagent_runtime, "current_subagent_alternatives", lambda _selected: [{"subagent_id": "b"}])
    child, task = SimpleNamespace(task_id="child"), {"configured_subagent": {"selected_subagent_id": "a"}}
    assert subagent_bootstrap._pre_start_leaf(child, task, {}) == "", "a definite refusal: the child ends unrun"
    assert task["subagent_availability"]["inputs_unprepared"] is True, "the producer's word rides the record"
    cap_info = {}
    _fill_executor_blocked_caps(child, cap_info, None, task)
    text, usage, trace = _blocked_executor_terminal(cap_info, task)  # the child's own $0 terminal, its parent's read
    assert text.startswith("⚠️ SUBAGENT_UNAVAILABLE: this subagent could not start: Ouroboros could not prepare its "
                           "input files (readonly_inputs_unavailable), so no request to start its model was sent. "
                           + result["detail"]), text
    assert text.endswith("By itself this says nothing about whether its route is available or needs a new sign-in; "
                         "this subagent can be scheduled again once the cause above is cleared."), text
    assert "route cannot run" not in text and "working folder" not in text and '"b"' not in text, text
    assert (usage["reason_code"], usage["unavailable_reason"], trace["reasoning_notes"]) == (
        "subagent_inputs_unprepared", "readonly_inputs_unavailable", ["subagent_inputs_unprepared"]), (usage, trace)
    record = {"status": "failed", "reason_code": usage["reason_code"], "outcome_axes": {"execution": {
        "status": usage["execution_status"], "reason_code": usage["reason_code"]}}}
    assert _completion_verdict(record, {}) == "No start sent: input files not prepared; nothing was spent."


@pytest.mark.parametrize("replaced", [False, True], ids=["owned-folder", "replaced-folder"])
def test_interrupted_lineage_staging_cleans_only_its_own_folder(tmp_path, monkeypatch, replaced):
    from ouroboros.delegate_readonly_inputs import CONTAINER, prepare_readonly_inputs
    from ouroboros.task_custody import PublicationClosed, publication_fence
    from ouroboros.tool_access import folderless_scratch_dir

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata.update(resource_intent={"kind": "explicit_none"}, parent_task_id="parent")
    parent = tmp_path / "data/task_drives/parent"
    parent.mkdir(parents=True)
    for name in ("first.txt", "second.txt"):
        (parent / name).write_text(name, encoding="utf-8")
    root = folderless_scratch_dir(ctx, create=False) / CONTAINER / "cancelled"

    def cancelled():
        if not any(root.rglob("*.txt")):
            return False
        if replaced:
            root.rename(root.with_name("moved"))
            root.mkdir()
            (root / "other.txt").write_bytes(b"other owner")
        return True

    with publication_fence(cancelled), pytest.raises(PublicationClosed):
        prepare_readonly_inputs(ctx, root.name)
    if replaced:
        assert (root / "other.txt").read_bytes() == b"other owner"
    else:
        assert not root.exists()
    assert (parent / "first.txt").read_text(encoding="utf-8") == "first.txt"


@pytest.mark.parametrize("refused", ["invocation_folder", "task_scratch"])
def test_a_folderless_readers_working_folder_that_cannot_be_made_says_no_start_was_sent(tmp_path, monkeypatch, refused):
    """A configured read-only helper in a folderless Project works in its own folder under its task's scratch. When
    that folder cannot be made (here the OS refuses exactly that ``mkdir``: the invocation's own folder, as a
    read-only container would, or on a full disk the task's scratch itself, which the start only names until it
    stages its inputs; a refusal by mode bits alone would not hold under Windows or root), nothing is staged,
    recorded or sent: the refusal says its working folder was not prepared, and the child ends unrun at $0 with
    that cause, never a bare tool error, never told that its route cannot run or offered another model."""
    import errno
    from types import SimpleNamespace

    from ouroboros import claudexor_daemon, delegate_custody, safety, subagent_bootstrap, subagent_runtime
    from ouroboros.agent_dispatch import executor_blocked_outcome
    from ouroboros.delegate_readonly_inputs import CONTAINER
    from ouroboros.subagents import SubagentExecutorResolution
    from ouroboros.tool_access import folderless_scratch_dir
    from ouroboros.tools.registry import ToolRegistry

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    scratch = folderless_scratch_dir(ctx, create=False)
    container = scratch / CONTAINER
    if refused == "invocation_folder":
        (ctx.active_repo_dir() / "notes.txt").write_text("permitted input", encoding="utf-8")
        container.mkdir(parents=True)
    seen, refused_at, real_mkdir = {}, [], pathlib.Path.mkdir

    def mkdir(path, *args, **kwargs):  # the one folder this case cannot make
        if refused == "invocation_folder" and path.parent.resolve() == container.resolve():
            refused_at.append(path.name)
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        if refused == "task_scratch" and path.resolve() == scratch.resolve() and not path.exists():
            refused_at.append(path.name)
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: _StartStub(seen))
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    with monkeypatch.context() as patched:
        patched.setattr(pathlib.Path, "mkdir", mkdir)
        refused_start = registry.execute_result("delegate_start", {
            "subagent_id": "payload-session", "access": "readonly", "prompt": "Read notes."})
    result = json.loads(refused_start.text)
    if refused == "task_scratch":  # its first and only attempt: authority named the scratch without making it
        assert refused_at == [scratch.name] and not scratch.exists(), "refused at that one step, nothing made"
    else:
        assert len(refused_at) == 1 and list(container.iterdir()) == [], "refused at that one step, nothing made there"
    assert (result["reason"], result["definitely_unrun"], result["workspace_unprepared"]) == (
        "readonly_inputs_unavailable", True, True), result
    assert "inputs_unprepared" not in result, "the folder's own word, never also its inputs'"
    assert "request" not in seen and not delegate_custody.pending_invocations(ctx.drive_root)
    monkeypatch.setattr(subagent_runtime, "exact_start", lambda *_a, **_k: refused_start)
    monkeypatch.setattr(subagent_runtime, "current_subagent_alternatives", lambda _selected: [{"subagent_id": "b"}])
    child, task = SimpleNamespace(task_id="child"), {"configured_subagent": {"selected_subagent_id": "a"}}
    assert subagent_bootstrap._pre_start_leaf(child, task, {}) == "", "a definite refusal: the child ends unrun"
    text, usage = executor_blocked_outcome(SubagentExecutorResolution("harness", "blocked", reason=result["reason"]),
                                           availability=task["subagent_availability"], task_id="child")
    assert ("could not prepare its working folder (readonly_inputs_unavailable), so no request to start its model "
            "was sent") in text and '"b"' not in text, text
    assert usage["reason_code"] == "subagent_workspace_unprepared", usage


@pytest.mark.parametrize("start", ["fresh", "plan_turn"])
@pytest.mark.parametrize("managed", [False, True], ids=["service_folder", "work_domain_folder"])
def test_only_the_folder_a_reader_works_in_is_named_unprepared_never_its_inputs_staging(tmp_path, monkeypatch,
                                                                                        start, managed):
    """A fresh folderless reader works in a folder made for it: under its task's scratch (the
    task's own container, refused here because it is no folder of the task's, a link elsewhere), or, managed, the
    work-domain folder that becomes its scope (refused here by a full disk). Either failing says its working folder
    was not prepared. A plan-thread turn keeps the folder its thread was created on: the same container or work-domain
    folder only stages its inputs, so the same failure stays the inputs' (``readonly_inputs_unavailable`` alone).
    Each refuses before anything is recorded or sent."""
    import errno
    from types import SimpleNamespace

    from ouroboros import work_domain, workspace_preflight
    from ouroboros.delegate_readonly_inputs import CONTAINER, start_inputs
    from ouroboros.tool_access import folderless_scratch_dir

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    selected = folderless_scratch_dir(ctx) / "notes.txt"  # a turn's selection, staged beside its thread's folder
    selected.write_text("permitted input", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if managed:
        def disk_full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(work_domain, "managed", lambda: True)
        monkeypatch.setattr(workspace_preflight, "_session_scratch", disk_full)
    else:
        (folderless_scratch_dir(ctx) / CONTAINER).symlink_to(elsewhere, target_is_directory=True)
    turn = start == "plan_turn"
    _inputs, refusal = start_inputs(ctx, SimpleNamespace(access="readonly", investigation=False), "inv-1",
                                    [{"root": "task_drive", "path": str(selected)}] if turn else None, None,
                                    str(tmp_path / "thread-folder") if turn else None)
    result = json.loads(refusal.text)
    assert (result["reason"], result["definitely_unrun"]) == ("readonly_inputs_unavailable", True), result
    assert result.get("workspace_unprepared") is (None if turn else True), result
    assert result.get("inputs_unprepared") is (True if turn else None), "one word: the inputs' or the folder's"
    assert list(elsewhere.iterdir()) == [], "nothing was made in a folder that is not the task's"


@pytest.mark.parametrize("change", ["edited", "deleted"])
def test_unknown_start_replays_same_exact_inputs_and_durable_invocation(tmp_path, monkeypatch, change):
    from ouroboros import claudexor_daemon, delegate_custody, safety
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.tools.registry import ToolRegistry

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    source = ctx.active_repo_dir() / "notes.txt"
    source.write_text("original input", encoding="utf-8")
    requests = []

    class Gateway(_StartStub):
        def start_run(self, request, **kwargs):
            requests.append((request, kwargs))
            if len(requests) == 1:
                raise ClaudexorUnavailable("daemon_unreachable", "start response lost")
            scope = pathlib.Path(request["scope"]["root"])
            [note] = [row for row in json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
                      if row["source"] == str(source)]
            assert (scope / note["local"]).read_text(encoding="utf-8") == "original input"
            return super().start_run(request, **kwargs)

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: Gateway({}))
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    result = json.loads(registry.execute("delegate_start", {
        "subagent_id": "payload-session", "access": "readonly", "prompt": "Read notes.",
    }))
    invocation = result["pending_invocation_id"]
    source.write_text("later parent revision", encoding="utf-8") if change == "edited" else source.unlink()
    result = json.loads(registry.execute("delegate_start", {"retry_of": invocation, "prompt": "Read notes."}))
    assert result["run_id"] == "run-p1" and result["idempotent_recovery"] is True
    assert requests[0] == requests[1]
    assert delegate_custody.replay(ctx.drive_root)["run-p1"].invocation_id == invocation
    assert not delegate_custody.pending_invocations(ctx.drive_root)


# -- #2945: lineage copies through the one verified copier, at the real start seam -------------------------------

ROOT = "root-r"
SCOPE = ("evidence", "test", "wire")  # where a record_compression pass may one day look
TEXT = b"A finished record: the same line again keeps it compressible.\n"


def _root_materials(data):
    """A root task's drive and artifacts as delegated work leaves them: binary, Git with read-only packs, QA, and
    records a later compression pass may want (run evidence, test evidence, the call wire journal, small today)."""
    from ouroboros.task_results import write_task_result

    data.mkdir(parents=True, exist_ok=True)
    write_task_result(data, ROOT, "running", root_task_id=ROOT, billing_group={  # its children's billing lineage
        "billing_group_id": ROOT, "billing_group_limit_usd": 10.0,
        "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "rev-1"})
    drive, store = data / "task_drives" / ROOT, data / "task_results" / "artifacts" / ROOT
    files = {"binary": (drive / "fixture.bin", os.urandom(300_000)),
             "pack": (drive / "repo" / ".git" / "objects" / "pack" / "pack-1.pack", os.urandom(200_000)),
             "head": (drive / "repo" / ".git" / "HEAD", b"ref: refs/heads/main\n"),
             "qa": (drive / "qa" / "results.json", b'{"passed": 12}\n'),
             "report": (store / "report.md", b"# Report\n" * 9000),
             "evidence": (store / "delegated_runs" / "run-1" / "evidence" / "out.log", TEXT * 2048),
             "test": (store / "source_handles" / "test-evidence" / "run-1" / "stdout.bin", TEXT * 2048),
             "wire": (store / "conversation-wire.jsonl", b'{"seq": 1}\n')}
    for path, raw in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if os.name != "nt":  # as Git leaves a pack: an ordinary read-only file that still clones
        files["pack"][0].chmod(0o444)
    return {name: path for name, (path, _raw) in files.items()}


def _lineage_ctx(tmp_path, monkeypatch, task_id, parent):
    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_id = task_id
    ctx.task_metadata = {"root_task_id": ROOT, "parent_task_id": parent, "resource_intent": {"kind": "explicit_none"}}
    return ctx


class _Reader(_StartStub):
    """The engine double reads every staged copy when the start reaches it, as the leaf would, and keeps that view."""

    def __init__(self):
        super().__init__({})
        self.views = []

    def start_run(self, request, *, idempotency_key=""):
        scope = pathlib.Path(request["scope"]["root"])
        rows = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
        self.views.append({"scope": scope, "rows": rows, "request": request,
                           "bytes": {row["source"]: (scope / row["local"]).read_bytes() for row in rows}})
        return {"runId": f"run-{len(self.views)}", "runDir": "/tmp/run"}


class _Meter:
    """What the copier physically did: each clone attempt's answer, and the bytes each stream wrote into a sink."""

    def __init__(self, monkeypatch):
        from ouroboros import artifact_storage, artifacts

        self.clones, self.streamed = [], []
        clone, stream = artifact_storage.clone_file, artifact_storage.stream_artifact_file

        def counted_clone(source, destination):
            done = clone(source, destination)
            self.clones.append((str(source), done))
            return done

        def counted_stream(path, sink=None, **kwargs):
            measured = stream(path, sink, **kwargs)
            if sink is not None:
                self.streamed.append((str(path), measured["size"]))
            return measured

        monkeypatch.setattr(artifact_storage, "clone_file", counted_clone)
        monkeypatch.setattr(artifact_storage, "stream_artifact_file", counted_stream)
        monkeypatch.setattr(artifacts, "stream_artifact_file", counted_stream)


def _start_as(tmp_path, monkeypatch, engine, task_id, parent):
    from ouroboros import claudexor_daemon, safety
    from ouroboros.tools.registry import ToolRegistry

    ctx = _lineage_ctx(tmp_path, monkeypatch, task_id, parent)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    return json.loads(registry.execute("delegate_start", {
        "subagent_id": "payload-session", "access": "readonly", "prompt": "Read the lineage."}))


@pytest.mark.parametrize("future_compression", [True, False], ids=["compression-capable", "no-future-compression"])
def test_siblings_and_a_nested_child_each_start_once_with_exact_independent_copies(tmp_path, monkeypatch, future_compression):
    from ouroboros import artifact_storage

    # Exercise the capability boundary, not a hardcoded platform name: when the
    # job cannot compress here, withholding a clone protects no later saving.
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: future_compression)
    data = tmp_path / "data"
    materials = _root_materials(data)
    expected = {str(path): path.read_bytes() for path in materials.values()}
    notes = data / "task_drives" / "c-one" / "notes.md"
    notes.parent.mkdir(parents=True)
    notes.write_bytes(b"the first sibling's notes\n")
    engine, meter = _Reader(), _Meter(monkeypatch)
    for task_id, parent in (("c-one", ROOT), ("c-two", ROOT), ("g-one", "c-one")):  # each starts exactly once
        assert _start_as(tmp_path, monkeypatch, engine, task_id, parent)["status"] == "started"
    assert [view["scope"].parents[1].name for view in engine.views] == ["c-one", "c-two", "g-one"]
    for view in engine.views:
        assert {source: view["bytes"][source] for source in expected} == expected, "every file, byte for byte"
        new_file = stat.S_IMODE(view["scope"].stat().st_mode) & 0o666
        for row in view["rows"]:
            local = view["scope"] / row["local"]
            assert row["sha256"] == row["source_sha256"] == hashlib.sha256(view["bytes"][row["source"]]).hexdigest()
            assert row["size"] == row["source_size"] == len(view["bytes"][row["source"]])
            info = os.lstat(local)
            assert info.st_nlink == 1 and info.st_ino != os.lstat(row["source"]).st_ino, "its own inode"
            assert stat.S_IMODE(info.st_mode) == new_file, "the folder's new-file mode, not the source's"
    assert [str(notes) in view["bytes"] for view in engine.views] == [True, False, True], "own, sibling, parent"
    lineage = {source for view in engine.views for source in view["bytes"]}
    records = {str(materials[name]) for name in SCOPE} if future_compression else set()
    assert not {source for source, _done in meter.clones} & records, "a record a pass may compress is never cloned"
    if not future_compression:
        assert {source for source, _done in meter.clones} == lineage, "no future compression to protect"
    assert sum(size for source, size in meter.streamed if source in records) == 3 * sum(map(len, (
        expected[source] for source in records))), "streamed into each start's copy, once per start"
    if sys.platform == "darwin":  # APFS: every other lineage file is cloned, and none of it is streamed
        assert {source for source, done in meter.clones if done} == lineage - records
        assert not [source for source, _size in meter.streamed if source in lineage - records]
        assert {name for name, path in materials.items() if artifact_storage._may_share(path)} == set(
            materials) - (set(SCOPE) if future_compression else set())
    # Independent inodes: an in-place rewrite of a source and a reader's write into one copy change nothing else.
    binary = materials["binary"]
    copies = [view["scope"] / next(row["local"] for row in view["rows"] if row["source"] == str(binary))
              for view in engine.views]
    with binary.open("r+b") as handle:
        handle.write(b"\x00" * 4096)  # the same size, other bytes
    with copies[0].open("r+b") as handle:
        handle.write(b"written by the first reader")
    assert copies[1].read_bytes() == copies[2].read_bytes() == expected[str(binary)]
    assert binary.read_bytes()[4096:] == expected[str(binary)][4096:] and copies[0].read_bytes() != binary.read_bytes()


@pytest.mark.skipif(sys.platform != "darwin", reason="real APFS clones and transparent compression")
def test_a_staged_record_stays_compressible_while_a_cloned_neighbour_cannot_be(tmp_path, monkeypatch):
    """The floor keeps a file while a clone of it lives (``shared``), and where the volume counts no clones the mark
    it leaves keeps it for good. The records a pass may compress stream, so the real job compresses them whenever it
    comes, the small wire journal grown afterwards included; the cloned report, by design outside that scope, says
    why while its clone lives and is free again once the staged scope retires."""
    from ouroboros import artifact_storage, maintenance, record_compression
    from ouroboros.task_results import write_task_result

    data = tmp_path / "data"
    materials = _root_materials(data)
    assert not any(artifact_storage._may_share(path) for path in materials.values())
    engine = _Reader()
    assert _start_as(tmp_path, monkeypatch, engine, "c-one", ROOT)["status"] == "started"
    assert artifact_storage._may_share(materials["report"]) is True
    assert not any(artifact_storage._may_share(materials[name]) for name in SCOPE)
    counted = artifact_storage._extended_attribute(materials["report"], 0x1000, "I")  # None before macOS 14
    kept, freed = ("shared", "compressed") if counted else ("share_unknown", "share_unknown")
    assert artifact_storage.compression_outcome(materials["report"]) == kept, "its clone lives in the staged scope"
    shutil.rmtree(engine.views[0]["scope"])  # the staged scope retires with its drive, its clones with it
    assert artifact_storage.compression_outcome(materials["report"]) == freed, "a mark without a living clone keeps nothing"
    with materials["wire"].open("ab") as handle:
        handle.write(TEXT * 2048)  # the call's journal grows past the floor after the start
    identities = {name: hashlib.sha256(materials[name].read_bytes()).hexdigest() for name in SCOPE}
    write_task_result(data, ROOT, "completed")
    monkeypatch.setattr(record_compression, "_queue_live", lambda root: (lambda task_id: False))
    assert maintenance.run_job(data, record_compression.JOB, should_stop=lambda: False)["state"] == "done"
    for name in SCOPE:
        assert os.lstat(materials[name]).st_flags & stat.UF_COMPRESSED, name
        assert hashlib.sha256(materials[name].read_bytes()).hexdigest() == identities[name]
    # A later start can preserve already-compressed records as clones: the floor
    # reports compressed_already before shared, so there is no future saving to block.
    meter = _Meter(monkeypatch)
    assert _start_as(tmp_path, monkeypatch, engine, "c-two", ROOT)["status"] == "started"
    view = engine.views[-1]
    for name in SCOPE:
        source = materials[name]
        local = view["scope"] / next(row["local"] for row in view["rows"] if row["source"] == str(source))
        assert (str(source), True) in meter.clones and str(source) not in {path for path, _size in meter.streamed}
        assert os.lstat(local).st_flags & stat.UF_COMPRESSED
        assert artifact_storage.compression_outcome(source) == "compressed_already"
        assert hashlib.sha256(local.read_bytes()).hexdigest() == identities[name]
        with local.open("r+b") as handle:
            handle.write(b"reader-local change")
        assert hashlib.sha256(source.read_bytes()).hexdigest() == identities[name]


def test_store_files_and_flagged_sources_stream_exactly_into_removable_copies(tmp_path, monkeypatch):
    """A SQLite file streams (a clone opens and closes it, dropping this process's locks); an immutable source
    streams on macOS (its clone would carry the flag and refuse its own removal). Either way the copy is exact
    and the whole scope goes with its folder."""
    import sqlite3

    drive = _root_materials(tmp_path / "data")["binary"].parent
    database = drive / "state.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("create table facts (value text)")
        connection.execute("insert into facts values ('kept')")
    connection.close()
    locked = drive / "locked.txt"
    locked.write_bytes(b"an immutable source\n" * 4096)
    flag = getattr(stat, "UF_IMMUTABLE", 0) if sys.platform == "darwin" else 0
    if flag:
        os.chflags(locked, flag)
    engine, meter = _Reader(), _Meter(monkeypatch)
    try:
        assert _start_as(tmp_path, monkeypatch, engine, "c-one", ROOT)["status"] == "started"
        [view] = engine.views
        assert view["bytes"][str(database)] == database.read_bytes() and view["bytes"][str(locked)] == locked.read_bytes()
        assert (str(database), database.stat().st_size) in meter.streamed
        assert str(database) not in {source for source, _done in meter.clones}, "a store file is never cloned"
        if flag:
            assert (str(locked), locked.stat().st_size) in meter.streamed and (str(locked), True) not in meter.clones
        local = view["scope"] / next(row["local"] for row in view["rows"] if row["source"] == str(locked))
        assert not getattr(os.lstat(local), "st_flags", 0)
        shutil.rmtree(view["scope"])
        assert not view["scope"].exists() and database.exists() and locked.exists()
    finally:
        if flag:
            os.chflags(locked, 0)


@pytest.mark.parametrize("mode", ["default", "cyber_pro"])
def test_a_folderless_start_never_copies_the_tasks_source_container_in_any_mode(tmp_path, monkeypatch, mode):
    """The lineage copy skips a task container's own files (``sources.sqlite``, its journal and lock directly under
    the task's ``source_handles/``, in the task's artifact folder or in a task folder on a child's drive) whatever
    the runtime mode, and never materialises a capture only that container holds (it stays readable through
    ``read_file`` and an explicit selection). Run evidence, test evidence, a capture's loose manifests, a user's
    SQLite file, a note named after the container, and an ordinary ``source_handles/sources.sqlite`` of a project
    anywhere else are copied."""
    from ouroboros import config, task_source_store as tss

    if mode == "cyber_pro":
        monkeypatch.setattr(config, "get_runtime_mode", lambda: "cyber_pro")
    data = tmp_path / "data"
    materials = _root_materials(data)
    store, drive = materials["report"].parent, materials["binary"].parent
    tss.put_source(data, ROOT, "delegated_runs/run-0/after-0", b"a capture only the container holds\n",
                   category="delegated_capture", source_id="run-0")
    nested = drive / "task_results" / "artifacts" / "nested-task" / "source_handles"
    skipped = [store / "source_handles" / "sources.sqlite-journal", nested / "sources.sqlite", nested / "sources.sqlite.lock"]
    for path in skipped:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"a container's own file")
    copied = {"evidence": materials["evidence"], "test": materials["test"]}
    for path in (store / "delegated_runs" / "run-0" / "engine-files-manifest.json",
                 store / "delegated_runs" / "run-0" / "workspace_patch.json",
                 drive / "state.sqlite", drive / "notes" / "sources.sqlite", store / "exports" / "sources.sqlite",
                 drive / "project" / "source_handles" / "sources.sqlite",
                 store / "example" / "source_handles" / "sources.sqlite",
                 store / "source_handles" / "sources.sqlite_notes.txt"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"SQLite format 3\x00 a user's own" if path.suffix == ".sqlite" else b"{}\n")
        copied[path.name + str(len(copied))] = path
    engine = _Reader()
    assert _start_as(tmp_path, monkeypatch, engine, "c-one", ROOT)["status"] == "started"
    [view] = engine.views
    sources = {pathlib.Path(source) for source in view["bytes"]}
    assert set(copied.values()) <= sources, set(copied.values()) - sources
    assert not [path for path in sources if path.name.startswith("sources.sqlite") and path not in copied.values()]
    assert not set(skipped) & sources, sources
    assert not [path for path in sources if path.name == "after-0"], "a container-only capture is not materialised"


@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="a POSIX mode a non-root reader cannot pass")
def test_an_unreadable_lineage_file_refuses_the_start_unrun_with_nothing_sent(tmp_path, monkeypatch):
    from ouroboros import delegate_custody

    data = tmp_path / "data"
    materials = _root_materials(data)
    materials["qa"].chmod(0)
    engine = _Reader()
    try:
        result = _start_as(tmp_path, monkeypatch, engine, "c-one", ROOT)
    finally:
        materials["qa"].chmod(0o644)
    assert result["reason"] == "readonly_inputs_unavailable" and result["definitely_unrun"] is True, result
    assert engine.views == [] and not delegate_custody.pending_invocations(data)
    assert "input_files" not in result, "nothing claims to be prepared"


def test_a_selected_exported_file_reaches_the_helper_as_its_own_copy_and_delegates_no_room(tmp_path, monkeypatch):
    """One explicit ``input_files`` selection is the whole set the helper's start reads: the neutral exported
    file arrives as the helper's own verified copy and nothing else is staged. Passing that one file delegates
    no project: the helper reads its own synthetic journal through ``journal_read``, and the policy refuses a
    foreign fictional project (which holds no data here). Fictional ids and this test's data root only."""
    from ouroboros import claudexor_daemon, safety
    from ouroboros.tool_access import resource_root_path
    from ouroboros.tools.project_journal import _project_scope
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata = {"root_task_id": "t-payload", "resource_intent": {"kind": "explicit_none"}}
    data = pathlib.Path(ctx.drive_root)
    exported = resource_root_path(ctx, "task_drive") / "export-for-the-helper.txt"
    exported.parent.mkdir(parents=True, exist_ok=True)
    initial_bytes = b"Exported file: one neutral handoff line.\n"
    exported.write_bytes(initial_bytes)
    source_bytes = exported.read_bytes()
    assert source_bytes == initial_bytes
    engine = _Reader()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    result = json.loads(registry.execute("delegate_start", {
        "subagent_id": "payload-session", "access": "readonly", "prompt": "Read the exported file.",
        "input_files": [{"root": "task_drive", "path": str(exported)}],
    }))
    assert result["status"] == "started", result
    digest = hashlib.sha256(source_bytes).hexdigest()
    [receipt] = result["input_files"]
    assert receipt["status"] == "prepared" and receipt["source"] == str(exported)
    assert receipt["sha256"] == digest and receipt["size"] == len(source_bytes)
    assert "source_handles/delegated_readonly_inputs" in pathlib.Path(receipt["retained"]).as_posix(), receipt
    assert pathlib.Path(receipt["retained"]).read_bytes() == source_bytes, "the retained copy holds this file"

    # The helper's first start reads exactly this one copy: the explicit selection replaced lineage staging.
    [view] = engine.views
    [row] = view["rows"]
    assert row["selected_path"] == str(exported) and row["source"] == str(exported)
    assert row["source_sha256"] == row["sha256"] == digest
    assert row["source_size"] == row["size"] == len(source_bytes)
    copy = view["scope"] / row["local"]
    assert pathlib.Path(receipt["local"]) == copy, "the receipt names the same copy the helper reads"
    assert view["bytes"][str(exported)] == source_bytes and copy.read_bytes() == source_bytes
    assert os.lstat(copy).st_ino != os.lstat(exported).st_ino, "the helper's own resource, not the live file"
    updated_bytes = b"Exported file: later neutral handoff line.\n"
    exported.write_bytes(updated_bytes)
    assert copy.read_bytes() == source_bytes and pathlib.Path(receipt["retained"]).read_bytes() == source_bytes
    with copy.open("r+b") as handle:
        handle.write(b"helper-local")
    assert exported.read_bytes() == updated_bytes, "the live source is untouched by the copy"

    # A helper whose own project is a test-local id: the standard reader pages that project's synthetic rows;
    # the foreign fictional project is refused by the policy decision.
    monkeypatch.setattr("ouroboros.config.DATA_DIR", data)
    from ouroboros.project_facts import project_journal_path

    mine = project_journal_path("mine")
    mine.parent.mkdir(parents=True, exist_ok=True)
    mine.write_bytes(b'{"ts": "2026-01-01T00:00:00Z", "kind": "note", "text": "synthetic helper row"}\n')
    helper = ToolContext(repo_dir=ctx.repo_dir, drive_root=data)
    helper.task_id, helper.project_id = "h-journal", "mine"
    helper.task_metadata = {"parent_task_id": "t-payload", "delegation_role": "subagent",
                            "project_id": "mine", "budget_drive_root": str(data),
                            "resource_intent": {"kind": "explicit_none"}}
    helper_registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=data)
    helper_registry.set_context(helper)
    page = helper_registry.execute("journal_read", {})
    assert "## Project journal (mine)" in page and "synthetic helper row" in page, page
    pid, refusal, code = _project_scope(helper, "alpha", write=False)
    assert pid == "" and code == "ACCESS_BLOCKED" and "only its current project" in refusal


@pytest.mark.parametrize("sparse", [False, True], ids=["text", "sparse-binary"])
def test_an_explicit_selection_of_a_capture_only_its_container_holds_is_delivered_without_a_loose_copy(
    tmp_path, monkeypatch, sparse,
):
    """A delegated run's captured file lives only in its task's container: an explicit ``input_files`` selection of
    it is admitted as ``read_file`` reads it, and its verified bytes stream into the selection's own retained copy,
    which the helper reads. No loose file appears under ``delegated_runs/``."""
    from ouroboros import claudexor_daemon, safety, task_source_store as tss
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools.registry import ToolRegistry
    from tests._sparse_files import assert_sparse_like_native

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata = {"root_task_id": ctx.task_id, "resource_intent": {"kind": "explicit_none"}}
    body = b"the prior run's result, kept once in the task's container\n" * 64
    if sparse:
        if os.name != "posix":
            pytest.skip("POSIX sparse allocation")
        body = b"\0" * (1 << 18) + b"\xffretained extent\n" + b"\0" * (2 << 20)
    tss.put_source(ctx.drive_root, ctx.task_id, "delegated_runs/prior/after-0", body, category="delegated_capture",
                   source_id="prior")
    runs = task_artifact_dir_path(ctx.drive_root, ctx.task_id) / "delegated_runs"
    engine = _Reader()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    result = json.loads(registry.execute("delegate_start", {
        "subagent_id": "payload-session", "access": "readonly", "prompt": "Compare with the prior result.",
        "input_files": [{"root": "artifact_store", "path": "delegated_runs/prior/after-0"}],
    }))
    assert result["status"] == "started", result
    [receipt] = result["input_files"]
    assert receipt["status"] == "prepared" and receipt["sha256"] == hashlib.sha256(body).hexdigest()
    assert receipt["size"] == len(body) and pathlib.Path(receipt["retained"]).read_bytes() == body
    [view] = engine.views
    assert list(view["bytes"].values()) == [body]
    if sparse:
        for key in ("retained", "local"):
            assert_sparse_like_native(pathlib.Path(receipt[key]), len(body), [(1 << 18, b"\xffretained extent\n")])
    assert [path.name for path in runs.rglob("*")] == [], "no loose copy of the capture"


@pytest.mark.skipif(sys.platform == "win32", reason="a directory symlink needs a privilege on Windows")
@pytest.mark.parametrize("vanished", [False, True])
def test_a_container_only_capture_is_selected_through_a_linked_task_folder_as_read_file_reads_it(
    tmp_path, monkeypatch, vanished,
):
    """The task's artifact folder is a link to another volume: ``read_file`` serves the container-only capture, and
    an explicit selection of it is delivered too. A capture gone between the check and the copy is a typed refusal
    that leaves no staging file behind."""
    from ouroboros import claudexor_daemon, safety, task_source_store as tss
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools.registry import ToolRegistry

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata = {"root_task_id": ctx.task_id, "resource_intent": {"kind": "explicit_none"}}
    folder = task_artifact_dir_path(ctx.drive_root, ctx.task_id)
    volume = tmp_path / "archive-volume"
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        folder.rename(volume)
    else:
        volume.mkdir()
    folder.symlink_to(volume, target_is_directory=True)
    body = b"the prior run's result, on a linked volume\n"
    selected = {"root": "artifact_store", "path": "delegated_runs/prior/after-0"}
    tss.put_source(ctx.drive_root, ctx.task_id, selected["path"], body, category="delegated_capture",
                   source_id="prior")
    if vanished:
        monkeypatch.setattr(tss, "iter_source_chunks", lambda *_a, **_k: iter(()))
    engine = _Reader()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    assert "on a linked volume" in str(registry.execute("read_file", selected))
    result = json.loads(registry.execute("delegate_start", {
        "subagent_id": "payload-session", "access": "readonly", "prompt": "Compare with the prior result.",
        "input_files": [selected],
    }))
    if vanished:
        assert result["status"] != "started" and engine.views == [], result
        assert "input_files_unavailable" in json.dumps(result), result
        assert not [path for path in tmp_path.rglob("*") if "selected" in path.parts and path.is_file()]
        return
    assert result["status"] == "started", result
    [receipt] = result["input_files"]
    assert receipt["status"] == "prepared" and pathlib.Path(receipt["retained"]).read_bytes() == body


# -- #5522: the operator's free-space floor under a helper's local input copies ----------------------------------

_MIB = 1 << 20
_FLOOR = 8 << 20
_RESERVE = "OUROBOROS_HELPER_INPUT_RESERVE_BYTES"


def _volume(monkeypatch, *frees):
    """A helper's input folder (``.../delegated_readonly_inputs/<invocation>``) reports ``frees`` in turn, then the
    last again; any other path its real count. Returns the folders asked, one entry per sample."""
    from types import SimpleNamespace

    from ouroboros.delegate_readonly_inputs import CONTAINER

    real, asked = shutil.disk_usage, []

    def usage(path):
        if pathlib.Path(path).parent.name != CONTAINER:
            return real(path)
        asked.append(pathlib.Path(path))
        free = frees[min(len(asked), len(frees)) - 1]
        if isinstance(free, OSError):
            raise free
        return SimpleNamespace(free=free() if callable(free) else free)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    return asked


@pytest.mark.parametrize("body, branch, frees, refused", [
    ("sparse", "file", [_FLOOR + 65536], None),
    ("sparse", "contained", [_FLOOR + 65536], None),
    ("dense", "file", [_FLOOR + 65536], 983040),
    ("dense", "file", [_FLOOR + 4 * _MIB, _FLOOR + _MIB // 2],
     524288),
    ("dense", "contained", [_FLOOR + 4 * _MIB, _FLOOR + _MIB // 2],
     524288),
    ("small", "file", [_FLOOR + _MIB, _FLOOR - 1], 1),
    ("dense", "clone", [_FLOOR + 1024], None),
    ("dense", "clone", [_FLOOR + 1024, _FLOOR - 1], 1),
], ids=["sparse-fits", "contained-sparse-fits", "dense-refused-at-its-first-write", "dense-refused-partway",
        "contained-refused-partway", "refused-once-complete", "clone-fits", "clone-refused-once-made"])
def test_a_selected_copy_keeps_the_operators_free_space_floor_under_its_data(tmp_path, monkeypatch, body, branch,
                                                                             frees, refused):
    """With ``OUROBOROS_HELPER_INPUT_RESERVE_BYTES`` set, a copy into a helper's input folder samples that folder's free
    space before its data, again once that sample no longer covers a write or a MiB carrying data has passed, and once
    the file is complete. Data counts; holes and a clone's shared blocks do not, so a mostly empty 4 MiB image and a
    3 MiB clone fit a volume with far less room above the floor. A refusal, at the first write, partway or once the
    file is complete, leaves no partial copy, names the folder and its shortfall, and says nothing was delivered."""
    from ouroboros import artifact_storage
    from ouroboros import delegate_readonly_inputs as inputs
    from ouroboros import task_source_store as tss

    if body == "sparse" and os.name != "posix":
        pytest.skip("zero blocks are skipped on POSIX only")
    data = {"sparse": b"\xff" + bytes(4 * _MIB - 2) + b"\xff", "small": b"a short note\n"}.get(body) or os.urandom(3 * _MIB)
    source = tmp_path / "image.bin"
    source.write_bytes(data)
    row = {"root": "active_workspace", "path": source.name, "source": str(source)}
    if branch == "contained":  # a capture only its task's container holds, poured from its chunks
        row["_contained"] = (("drive", "task", "delegated_runs/run/image.bin"),
                             {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
        monkeypatch.setattr(tss, "iter_source_chunks",
                            lambda *_a: (data[at:at + _MIB] for at in range(0, len(data), _MIB)))

    def cloned(origin, destination):  # a clone: the volume gives it no new data blocks
        shutil.copyfile(origin, destination)
        return True

    monkeypatch.setattr(artifact_storage, "clone_file", cloned if branch == "clone" else lambda *_a: False)
    monkeypatch.setenv(_RESERVE, str(_FLOOR))
    asked = _volume(monkeypatch, *frees)
    root = tmp_path / inputs.CONTAINER / "inv"
    root.mkdir(parents=True)
    if refused is None:
        [receipt] = inputs.copy_selection([row], root)
        assert pathlib.Path(receipt["local"]).read_bytes() == data
        assert set(asked) == {root} and len(asked) <= 3, asked  # in batches, never a sample per block
        return
    with pytest.raises(inputs.InputSelectionError) as caught:
        inputs.copy_selection([row], root)
    error, [failed] = caught.value, caught.value.results
    assert isinstance(error.__cause__, artifact_storage.CopySpaceError) and error.__cause__.errno is None
    assert str(root) in str(error) and _RESERVE in str(error)
    assert f"{refused} bytes short" in str(error) and "No selected input was delivered" in str(error)
    assert failed["status"] == "copy_failed" and failed["detail"] == str(error.__cause__)
    assert not [path for path in root.rglob("*") if path.is_file()], "no partial copy is left"
    assert source.read_bytes() == data


@pytest.mark.parametrize("stage", ["stream-close", "clone-verify", "probe-offline"])
def test_space_is_checked_on_the_closed_verified_copy(tmp_path, monkeypatch, stage):
    """The verified copier's own publication (also used by automatic lineage) has no outer selection check."""
    import errno
    import io

    from ouroboros import artifact_storage
    from ouroboros import delegate_readonly_inputs as inputs

    root = tmp_path / inputs.CONTAINER / "inv"
    source = tmp_path / "note.txt"
    source.write_bytes(b"note")
    complete = False
    real_open, stream = pathlib.Path.open, artifact_storage.stream_artifact_file

    class ClosingWriter(io.BufferedWriter):
        def close(self):
            nonlocal complete
            super().close()
            complete = True

    def opener(path, mode="r", *args, **kwargs):
        if mode == "xb" and root in path.parents:
            return ClosingWriter(io.FileIO(path, "xb"))
        return real_open(path, mode, *args, **kwargs)

    def cloned(origin, destination):
        shutil.copyfile(origin, destination)
        return True

    def measured(path, sink=None, **kwargs):
        nonlocal complete
        result = stream(path, sink, **kwargs)
        if root in pathlib.Path(path).parents and sink is None:
            complete = True
        return result

    if stage == "clone-verify":
        monkeypatch.setattr(artifact_storage, "clone_file", cloned)
        monkeypatch.setattr(artifact_storage, "stream_artifact_file", measured)
    else:
        monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a: False)
        monkeypatch.setattr(pathlib.Path, "open", opener)
    probe_error = OSError(errno.EIO, "space probe offline")
    asked = _volume(monkeypatch, probe_error if stage == "probe-offline"
                    else lambda: _FLOOR - 1 if complete else _FLOOR + _MIB)
    with pytest.raises(artifact_storage.CopySpaceError) as caught:
        artifact_storage.copy_artifact_file(source, root / source.name, mode=0o600,
                                            expected={"sha256": hashlib.sha256(b"note").hexdigest(), "size": 4},
                                            guard=artifact_storage.FreeSpaceFloor(root, _FLOOR))
    cause = caught.value
    assert str(root) in str(cause)
    if stage == "probe-offline":
        assert cause.__cause__ is probe_error and cause.errno == errno.EIO and not complete and asked == [root]
    else:
        assert complete and "1 bytes short" in str(cause) and asked == [root, root]
    assert not [path for path in root.rglob("*") if path.is_file()]
    assert source.read_bytes() == b"note"


def test_a_contained_copy_checks_space_after_verification_before_publication(tmp_path, monkeypatch):
    """A contained file uses the selection's publication check without going through the verified copier."""
    from ouroboros import artifact_storage, artifacts
    from ouroboros import delegate_readonly_inputs as inputs
    from ouroboros import task_source_store as tss

    root = tmp_path / inputs.CONTAINER / "inv"
    data = b"contained note"
    row = {"path": "note.txt", "source": str(tmp_path / "note.txt"),
           "_contained": (("drive", "task", "note.txt"), {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()})}
    verified = False

    def measure(path, *, expected):
        nonlocal verified
        result = artifact_storage.stream_artifact_file(path, expected=expected)
        assert root in path.parents and result == row["_contained"][1]
        verified = True
        return result

    monkeypatch.setattr(tss, "iter_source_chunks", lambda *_a: iter((data,)))
    monkeypatch.setattr(artifacts, "stream_artifact_file", measure)
    monkeypatch.setenv(_RESERVE, str(_FLOOR))
    asked = _volume(monkeypatch, lambda: _FLOOR - 1 if verified else _FLOOR + _MIB)
    with pytest.raises(inputs.InputSelectionError) as caught:
        inputs.copy_selection([row], root)
    [failed] = caught.value.results
    assert verified and asked == [root, root]
    assert isinstance(caught.value.__cause__, artifact_storage.CopySpaceError)
    assert failed["status"] == "copy_failed" and "1 bytes short" in failed["detail"]
    assert not [path for path in root.rglob("*") if path.is_file()]


@pytest.mark.skipif(os.name != "posix", reason="zero blocks are skipped on POSIX only")
@pytest.mark.parametrize("straddles", [False, True], ids=["shared-last-block", "straddles-after-hole"])
def test_unaligned_contained_chunks_meter_each_touched_block_once(tmp_path, monkeypatch, straddles):
    from ouroboros import delegate_readonly_inputs as inputs
    from ouroboros import task_source_store as tss

    block = 4096
    first = b"x" * (4 * block + 1)  # five blocks; last block still has room
    if straddles:
        # The seek leaves the same one-byte offset in a new block. The final write touches two blocks.
        chunks, frees = (first, bytes(4 * block), b"y" * block), (_FLOOR + 6 * block, _FLOOR + block)
    else:
        # One byte before a hole still lands in a block already charged to this sample.
        chunks, frees = (first, b"y" + bytes(4 * block - 1)), (_FLOOR + 5 * block, _FLOOR)
    data = b"".join(chunks)
    root = tmp_path / inputs.CONTAINER / "inv"
    row = {"path": "image.bin", "source": str(tmp_path / "image.bin"),
           "_contained": (("drive", "task", "image.bin"), {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()})}
    monkeypatch.setattr(tss, "iter_source_chunks", lambda *_a: iter(chunks))
    monkeypatch.setenv(_RESERVE, str(_FLOOR))
    asked = _volume(monkeypatch, *frees)
    if straddles:
        with pytest.raises(inputs.InputSelectionError, match="4096 bytes short"):
            inputs.copy_selection([row], root)
        assert not [path for path in root.rglob("*") if path.is_file()]
    else:
        [receipt] = inputs.copy_selection([row], root)
        assert pathlib.Path(receipt["local"]).read_bytes() == data
    assert asked == [root, root]  # preflight and either write refusal or publication, never a probe per fragment


def test_a_contained_file_samples_before_reading_any_of_its_bytes(tmp_path, monkeypatch):
    """A new file may not spend the previous ordinary file's still-unused sample."""
    from ouroboros import artifact_storage
    from ouroboros import delegate_readonly_inputs as inputs
    from ouroboros import task_source_store as tss

    root = tmp_path / inputs.CONTAINER / "inv"
    source = tmp_path / "first.txt"
    source.write_bytes(b"first")
    second = {"path": "second.txt", "source": str(tmp_path / "second.txt"),
              "_contained": (("drive", "task", "second.txt"), {"size": 6, "sha256": hashlib.sha256(b"second").hexdigest()})}
    pulled = []

    def chunks(*_args):
        pulled.append(True)
        yield b"second"

    monkeypatch.setattr(tss, "iter_source_chunks", chunks)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a: False)
    monkeypatch.setenv(_RESERVE, str(_FLOOR))
    _volume(monkeypatch, lambda: _FLOOR - 1 if list(root.glob("inputs/selected/*/first.txt")) else _FLOOR + _MIB)
    with pytest.raises(inputs.InputSelectionError) as caught:
        inputs.copy_selection([{"path": source.name, "source": str(source)}, second], root)
    assert not pulled and [row["status"] for row in caught.value.results] == ["not_delivered", "copy_failed"]


@pytest.mark.parametrize("value", [None, "0", "12MB", "-1"])
def test_the_floor_is_off_unless_set_and_a_malformed_one_refuses_only_a_start_that_copies(tmp_path, monkeypatch,
                                                                                         value):
    """Unset or 0 keeps no floor and asks the volume nothing, even one that would say it is full. A malformed value
    refuses a copy by its setting's name before anything is copied, a start's automatic lineage copies included;
    verifying a retained copy in place copies nothing and never reads it."""
    from types import SimpleNamespace

    from ouroboros import delegate_readonly_inputs as inputs

    monkeypatch.delenv(_RESERVE, raising=False)
    source = tmp_path / "brief.txt"
    source.write_bytes(b"selected bytes")
    row = {"root": "active_workspace", "path": source.name, "source": str(source)}
    [kept] = inputs.copy_selection([row], tmp_path / inputs.CONTAINER / "kept")
    asked = _volume(monkeypatch, 0)  # a volume that, if asked, has no room left at all
    if value is not None:
        monkeypatch.setenv(_RESERVE, value)
    assert inputs.copy_selection([kept], None)[0]["sha256"] == kept["sha256"], "in place: no copy, no floor"
    root = tmp_path / inputs.CONTAINER / "again"
    if value in (None, "0"):
        [again] = inputs.copy_selection([row], root)
        assert pathlib.Path(again["local"]).read_bytes() == b"selected bytes" and asked == []
        return
    with pytest.raises(ValueError, match=_RESERVE) as caught:
        inputs.copy_selection([row], root)
    assert value not in str(caught.value)
    assert not root.exists() and asked == []
    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    readonly = SimpleNamespace(access="readonly", investigation=False)
    empty, refusal = inputs.start_inputs(ctx, readonly, "empty", None, None)
    assert refusal is None and not empty.lineage and asked == []
    lineage = ctx.drive_root / "task_drives" / ctx.task_id / "lineage.txt"
    lineage.parent.mkdir(parents=True, exist_ok=True)
    lineage.write_bytes(b"actual lineage bytes")
    _inputs, refusal = inputs.start_inputs(ctx, readonly, "with-lineage", None, None)
    result = json.loads(refusal.text)
    assert result["reason"] == "readonly_inputs_unavailable" and _RESERVE in result["detail"], result


@pytest.mark.parametrize("where", ["write", "buffered-close", "close-quota", "folder", "write-floor", "elsewhere"])
def test_a_volume_that_refuses_room_is_named_for_the_copy_it_refused(tmp_path, monkeypatch, where):
    """Distinguish destination writes, actual close and mkdir from a source with the same errno."""
    import errno
    import io

    from ouroboros import artifact_storage
    from ouroboros import delegate_readonly_inputs as inputs

    monkeypatch.delenv(_RESERVE, raising=False)
    data = b"a short note\n" if where in {"buffered-close", "close-quota"} else os.urandom(2 * _MIB)
    code = getattr(errno, "EDQUOT", None) if where == "close-quota" else errno.ENOSPC
    if code is None:
        pytest.skip("platform does not expose EDQUOT")
    source = tmp_path / "image.bin"
    source.write_bytes(data)
    row = {"root": "active_workspace", "path": source.name, "source": str(source)}
    root = tmp_path / inputs.CONTAINER / "inv"
    root.mkdir(parents=True)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a: False)
    asked = _volume(monkeypatch, _FLOOR + 2 * _MIB, OSError(errno.EIO, "cannot resample"))
    if where == "write-floor":
        monkeypatch.setenv(_RESERVE, str(_FLOOR))

    class FullVolume(io.FileIO):  # every write to this new file is refused for room
        def write(self, _data):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    class LateQuota(io.BufferedWriter):
        def close(self):
            if not self.closed:
                super().close()
                raise OSError(code, os.strerror(code))

    real_open, real_mkdir, real_stream = pathlib.Path.open, pathlib.Path.mkdir, artifact_storage.stream_artifact_file

    def opener(path, mode="r", *args, **kwargs):
        if mode == "xb" and root in path.parents:
            if where == "close-quota":
                return LateQuota(io.FileIO(path, "xb"))
            return io.BufferedWriter(FullVolume(path, "xb"))
        return real_open(path, mode, *args, **kwargs)

    def mkdir(path, *args, **kwargs):
        if root in path.parents:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
        return real_mkdir(path, *args, **kwargs)

    def unreadable(path, sink=None, **kwargs):
        if sink is not None:  # the copy's read of its source, not the copy
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real_stream(path, sink, **kwargs)

    if where == "folder":
        monkeypatch.setattr(pathlib.Path, "mkdir", mkdir)
    elif where == "elsewhere":
        monkeypatch.setattr(artifact_storage, "stream_artifact_file", unreadable)
    else:
        monkeypatch.setattr(pathlib.Path, "open", opener)
    with pytest.raises(inputs.InputSelectionError) as caught:
        inputs.copy_selection([row], root)
    error, cause = caught.value, caught.value.__cause__
    assert not [path for path in root.rglob("*") if path.is_file()], "no partial copy is left"
    if where == "elsewhere":
        assert type(cause) is OSError and cause.errno == errno.ENOSPC
        assert "the destination rejected" not in str(error)
        return
    assert isinstance(cause, artifact_storage.CopySpaceError) and cause.errno == code, cause
    assert cause.__cause__.errno == code
    assert str(root) in str(error) and "additional space needed is unknown" in str(error)
    if where == "write-floor":
        assert "free space could not be read" in str(error) and _RESERVE in str(error), error
    else:
        assert asked == [], (error, asked)


def test_restaging_reports_a_measured_deficit_when_the_hash_address_rename_fails(tmp_path, monkeypatch):
    import errno

    from ouroboros import artifact_storage
    from ouroboros import delegate_readonly_inputs as inputs

    source = tmp_path / "note.txt"
    data = b"selected bytes"
    source.write_bytes(data)
    monkeypatch.delenv(_RESERVE, raising=False)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a: False)
    container = tmp_path / inputs.CONTAINER
    [kept] = inputs.copy_selection([{"path": source.name, "source": str(source)}], container / "kept")
    previous = pathlib.Path(kept["local"])
    root = container / "retry"
    local = root / previous.relative_to(container / "kept")
    replace = pathlib.Path.replace
    rejected = OSError(errno.ENOSPC, "simulated full volume at final rename")
    rename_attempts = []

    def replace_at_address(path, target):
        if target == local:
            assert path.parent == root / inputs.SELECTED_DIR and path.read_bytes() == data
            rename_attempts.append(path)
            raise rejected
        return replace(path, target)

    monkeypatch.setenv(_RESERVE, str(_FLOOR))
    asked = _volume(monkeypatch, lambda: _FLOOR - 7 if rename_attempts else _FLOOR + _MIB)
    monkeypatch.setattr(pathlib.Path, "replace", replace_at_address)
    with pytest.raises(inputs.InputSelectionError, match="No selected input was delivered") as caught:
        inputs.copy_selection([kept], root)
    [failed], cause = caught.value.results, caught.value.__cause__
    assert len(rename_attempts) == 1 and set(asked) == {root}
    assert isinstance(cause, artifact_storage.CopySpaceError) and cause.__cause__ is rejected
    assert cause.errno == errno.ENOSPC and failed["status"] == "copy_failed"
    detail = failed["detail"]
    assert detail in str(caught.value) and str(root) in detail and _RESERVE in detail
    assert f"{_FLOOR - 7} bytes free, 7 bytes below its {_FLOOR}-byte floor" in detail
    assert "additional space needed is unknown" in detail
    assert previous.read_bytes() == source.read_bytes() == data
    assert not local.exists() and not [path for path in root.rglob("*") if path.is_file()]


def test_one_volume_keeps_the_floor_across_retention_restaging_and_a_retry(tmp_path, monkeypatch):
    """Retention and a start's restaging share one volume: the retained copy fits above the floor, restaging would
    cross it and is refused partway with the retained map named; trying again retains a new copy first, and that is
    refused before it crosses the floor. Free space never falls under it."""
    from types import SimpleNamespace

    from ouroboros import artifact_storage
    from ouroboros import delegate_readonly_inputs as inputs
    from ouroboros.tool_access import resource_root_path

    size = 3 * _MIB
    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    selected = resource_root_path(ctx, "task_drive") / "image.bin"
    selected.parent.mkdir(parents=True, exist_ok=True)
    selected.write_bytes(os.urandom(size))
    monkeypatch.setenv(_RESERVE, str(_FLOOR))
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a: False)  # every copy writes its data here
    real, frees = shutil.disk_usage, []

    def usage(path):  # the input folders' one volume: what their files leave of the floor and 1.5 copies
        if pathlib.Path(path).parent.name != inputs.CONTAINER:
            return real(path)
        used = sum(item.stat().st_size for item in tmp_path.rglob("*")
                   if inputs.CONTAINER in item.parts and item.is_file())
        frees.append(_FLOOR + size * 3 // 2 - used)
        return SimpleNamespace(free=frees[-1])

    monkeypatch.setattr(shutil, "disk_usage", usage)
    readonly = SimpleNamespace(access="readonly", investigation=False)
    entry = [{"root": "task_drive", "path": str(selected)}]
    first = json.loads(inputs.start_inputs(ctx, readonly, "inv-1", entry, None)[1].text)
    retry = json.loads(inputs.start_inputs(ctx, readonly, "inv-2", entry, None)[1].text)
    for refused in (first, retry):
        assert (refused["reason"], refused["definitely_unrun"]) == ("input_files_unavailable", True), refused
        assert f"bytes short of its {_FLOOR}-byte floor ({_RESERVE})" in refused["detail"], refused
        assert "No selected input was delivered" in refused["detail"]
        assert [row["status"] for row in refused["input_files"]] == ["copy_failed"], refused
    assert "Open the retained selection's map" in first["detail"], "restaging was refused: the retained copy is named"
    assert "Open the retained selection's map" not in retry["detail"], "the retry's own retention was refused"
    [kept] = [item for item in tmp_path.rglob("image.bin") if inputs.CONTAINER in item.parts]
    assert "source_handles" in kept.parts and kept.read_bytes() == selected.read_bytes()
    assert min(frees) >= _FLOOR, frees


@pytest.mark.parametrize("limit", ["floor", "full-volume"])
def test_lineage_copies_refused_for_room_send_nothing_and_suggest_a_selection(tmp_path, monkeypatch, limit):
    """A start's automatic lineage copies keep the same floor, and a full volume is named even without one. Either
    refusal leaves no copy, sends nothing and says that a nonempty selection would replace the automatic copy."""
    import errno

    from ouroboros import artifact_storage, delegate_custody
    from ouroboros.delegate_readonly_inputs import CONTAINER

    data = tmp_path / "data"
    _root_materials(data)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a: False)  # each lineage file writes its data
    if limit == "floor":
        monkeypatch.setenv(_RESERVE, str(1 << 30))
        _volume(monkeypatch, (1 << 30) + 65536)
    else:
        monkeypatch.delenv(_RESERVE, raising=False)
        real_mkdir = pathlib.Path.mkdir

        def mkdir(path, *args, **kwargs):  # the volume refuses the first folder a lineage copy needs
            if CONTAINER in path.parts and "inputs" in path.parts:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
            return real_mkdir(path, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "mkdir", mkdir)
    engine = _Reader()
    result = _start_as(tmp_path, monkeypatch, engine, "c-one", ROOT)
    assert (result["reason"], result["definitely_unrun"]) == ("readonly_inputs_unavailable", True), result
    assert (f"bytes short of its {1 << 30}-byte floor ({_RESERVE})" if limit == "floor" else
            "the destination rejected the copy") in result["detail"], result
    assert "eligible lineage files" in result["detail"], result
    assert "a nonempty input_files selection replaces" in result["detail"], result
    assert "automatic copy with the files it names" in result["detail"], result
    assert engine.views == [] and not delegate_custody.pending_invocations(data)
    assert not [path for path in data.rglob("*") if CONTAINER in path.parts and path.is_file()]


@pytest.mark.parametrize("case", ["settled", "unsettled", "spool-full", "spool-shared", "spool-shared-off"])
def test_a_work_files_copy_refused_for_room_keeps_its_reads_unconfirmed_end_and_the_spool_apart(tmp_path, monkeypatch,
                                                                                               case):
    """A work file with a link on its path is read through the work domain itself (``cat`` into a service spool) and
    poured into the guarded copy. Refused for room partway, a settled read refuses the start as any copy does; a read
    whose end is unconfirmed refuses it as ``work_domain_unsettled``, the floor's words kept. The spool's own lack of
    room is never named as the copy's. On a shared volume its open spool reduces room for the first write;
    a sample after it closes would miss that shortage. A disabled floor still asks the volume nothing."""
    import contextlib
    import errno
    import subprocess
    from types import SimpleNamespace

    from ouroboros import delegate_readonly_inputs as inputs
    from ouroboros import work_domain

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    origin = tmp_path / "work" / "linked" / "scan.bin"
    origin.parent.mkdir(parents=True)
    shared = case.startswith("spool-shared")
    size = 3 * _MIB // 4 if shared else 2 * _MIB + 4
    origin.write_bytes(b"x" * size)
    monkeypatch.setenv(_RESERVE, "0" if case == "spool-shared-off" else str(_FLOOR))
    spool = None
    sampled_during_spool = []

    def shared_volume_free():
        spool_open = spool is not None and not spool.closed
        sampled_during_spool.append(spool_open)
        if spool_open:
            [staging] = (asked[-1] / inputs.SELECTED_DIR).iterdir()
            assert staging.stat().st_size == 0, "sample before the first staging write"
        return _FLOOR + _MIB - (size if spool_open else 0)

    asked = (_volume(monkeypatch, shared_volume_free) if shared else
             _volume(monkeypatch, _FLOOR + 4 * _MIB, _FLOOR + 4 * _MIB, _FLOOR + _MIB // 2))
    spool_error = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(tmp_path / "service-spool"))

    @contextlib.contextmanager
    def linked(spelling):  # the confined descent meets a link: the work domain's own cat reads the file
        raise OSError(errno.ELOOP, "a link", spelling)
        yield  # pragma: no cover

    def cat(argv, *, stdout, **_kwargs):
        nonlocal spool
        if case == "spool-full":  # the service's spool, not the copy, has no room for the read
            raise spool_error
        stdout.write(origin.read_bytes())
        spool = stdout
        result = subprocess.CompletedProcess(argv, 0, None, b"")
        result.backend_settled, result.cli_settled = True, case != "unsettled"
        return result

    monkeypatch.setattr(work_domain, "is_work", lambda path: str(path) == str(origin))
    monkeypatch.setattr(work_domain, "managed", lambda: False)  # exercise only the service's local input copy
    monkeypatch.setattr(work_domain, "work_spelling", lambda path: str(path) if str(path) == str(origin) else "")
    monkeypatch.setattr(work_domain, "container_path", str)
    monkeypatch.setattr(work_domain, "_confined_parent", linked)
    monkeypatch.setattr(work_domain, "run_in_work", cat)
    row = {"root": "active_workspace", "path": origin.name, "source": str(origin)}
    prepared, refusal = inputs.start_inputs(ctx, SimpleNamespace(access="readonly", investigation=False),
                                            "inv-1", None, [row])
    if case == "spool-shared-off":
        assert refusal is None and asked == []
        [copied] = prepared.selected
        assert pathlib.Path(copied["local"]).read_bytes() == origin.read_bytes()
        return
    assert refusal is not None, "the shared spool must not let the copy spend its stale preflight sample"
    result = json.loads(refusal.text)
    assert result["definitely_unrun"] is True, result
    if case == "spool-full":
        assert result["reason"] == "input_files_unavailable" and "cause" not in result, result
        assert "the destination rejected" not in refusal.text and "short of its" not in refusal.text, result
        assert len(asked) == 1  # the preflight; no diagnosis of the source spool as destination failure
        assert result["input_files"][0]["detail"] == str(spool_error), result
        return
    floor_words = f"524288 bytes short of its {_FLOOR}-byte floor ({_RESERVE})"
    assert floor_words in result["detail"], result
    if case in {"settled", "spool-shared"}:
        assert result["reason"] == "input_files_unavailable" and "cause" not in result, result
        assert [row["status"] for row in result["input_files"]] == ["copy_failed"], result
        if shared:
            assert sampled_during_spool == [False, True] and spool.closed
            assert not asked[-1].exists(), "failed invocation left no partial copy"
    else:
        assert (result["reason"], result["cause"]) == ("readonly_inputs_unavailable", "work_domain_unsettled"), result
        assert "stopped by CopySpaceError" in result["detail"] and "copy_failed" not in refusal.text, result
