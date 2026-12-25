"""Explicit ``input_files`` for read-only delegated research (#2593), at the real start seams.

Start scenarios use the registered ``delegate_start`` handler (``exact_start`` and
``_delegate_start``), except when checking exceptions at the preparation boundary. Scheduling goes through
``_schedule_task``. The real schedule -> admission -> snapshot -> worker chain, and what a
child actually receives, is ``tests/test_delegate_input_files_admission.py``.
"""
from __future__ import annotations

import copy
import errno
import hashlib
import json
import os
import pathlib
import shutil
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from tests import _delegate_plan_shared
from tests.test_delegated_skill_payload import _payload_ctx, _StartStub
from tests._cases import case_folders

plan_setup = _delegate_plan_shared.plan_setup


class Recording(_StartStub):
    """Records every request; only this engine double is synthetic."""

    def __init__(self, fail_first=False):
        super().__init__({})
        self.requests, self.fail_first = [], fail_first

    def start_run(self, request, *, idempotency_key=""):
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        self.requests.append(copy.deepcopy(request))
        if self.fail_first and len(self.requests) == 1:
            raise ClaudexorUnavailable("daemon_unreachable", "start response lost")
        return {"runId": f"run-{len(self.requests)}", "runDir": "/tmp/run"}


def _ctx(tmp_path, monkeypatch, *, folderless=False):
    from ouroboros import claudexor_daemon, safety

    ctx = _payload_ctx(tmp_path, monkeypatch)
    if folderless:
        ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    engine = Recording()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    custody._CUSTODY.clear()
    return ctx, engine


def _start(ctx, **params):
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    return json.loads(registry.execute("delegate_start", {
        "subagent_id": "payload-session", "access": "readonly", "prompt": "Compare the selected inputs.", **params}))


def _tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(pathlib.Path(root).rglob("*")) if p.is_file()}


def _drive(ctx):
    return pathlib.Path(ctx.drive_root) / "task_drives" / ctx.task_id


def _retained_home(ctx):
    """The task's canonical retained home, the one that outlives its drive."""
    from ouroboros.artifacts import task_artifact_dir_path

    return task_artifact_dir_path(ctx.drive_root, ctx.task_id) / "source_handles" / "delegated_readonly_inputs"


def _sources(ctx):
    """Two same-named files, binary bytes and a Unicode name, in two permitted roots."""
    drive = _drive(ctx)
    (drive / "a").mkdir(parents=True)
    (drive / "a" / "same.txt").write_bytes(b"drive copy\r\n")
    (drive / "отчёт.bin").write_bytes(b"\xff\x00\x10binary\n")
    (ctx.repo_dir / "src").mkdir()
    (ctx.repo_dir / "src" / "same.txt").write_bytes(b"repository copy\n")
    return [{"root": "task_drive", "path": "a/same.txt"}, {"root": "task_drive", "path": "отчёт.bin"},
            {"root": "active_workspace", "path": "src/same.txt"}]


def _expected(ctx):
    drive = _drive(ctx)
    return [drive / "a" / "same.txt", drive / "отчёт.bin", ctx.repo_dir / "src" / "same.txt"]


@pytest.mark.parametrize("has_data", [True, False], ids=["mixed-extents", "all-hole"])
def test_folderless_selected_input_keeps_holes_when_clone_is_unavailable(tmp_path, monkeypatch, has_data):
    from ouroboros import artifact_storage

    ctx, engine = _ctx(tmp_path, monkeypatch, folderless=True)
    source = _drive(ctx) / "sparse.bin"
    source.parent.mkdir(parents=True)
    chunk = artifact_storage._COPY_CHUNK
    size = 4 * chunk + 37
    with source.open("wb") as handle:
        if has_data:
            for offset in (1 << 16, chunk - 7, 3 * chunk + 11):
                handle.seek(offset)
                handle.write(b"fictional input")
        handle.truncate(size)
    sparse_volume = os.name == "posix" and source.stat().st_blocks * 512 < size // 8
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    clone_attempts = []
    monkeypatch.setattr(artifact_storage, "clone_file", lambda src, dst: clone_attempts.append(src) or False)

    result = _start(ctx, input_files=[{"root": "task_drive", "path": source.name}])
    assert result["status"] == "started", result
    [row] = result["input_files"]
    retained, local = (pathlib.Path(row[key]) for key in ("retained", "local"))
    assert clone_attempts == [source, retained]
    assert local.is_relative_to(engine.requests[0]["scope"]["root"])
    assert (row["size"], row["sha256"]) == (size, expected)
    for copied in (retained, local):
        assert copied.stat().st_size == size
        if sparse_volume:
            assert copied.stat().st_blocks * 512 < size // 8
        assert artifact_storage.stream_artifact_file(copied, expected=row) == {"size": size, "sha256": expected}
    assert not source.samefile(retained) and not retained.samefile(local)
    with source.open("r+b") as handle:
        handle.write(b"changed")
    assert hashlib.sha256(local.read_bytes()).hexdigest() == expected


def test_repository_start_keeps_its_root_and_names_verified_copies_outside_it(tmp_path, monkeypatch):
    ctx, engine = _ctx(tmp_path, monkeypatch)
    selection = _sources(ctx)
    repo_before = _tree(ctx.repo_dir)
    result = _start(ctx, input_files=selection)
    assert result["status"] == "started", result
    [request] = engine.requests
    # The repository stays the run's scope and cwd: nothing is written into it.
    assert request["scope"]["root"] == str(ctx.repo_dir) == result["root"]
    assert "execution" not in request and _tree(ctx.repo_dir) == repo_before
    receipt = result["input_files"]
    assert [(row["root"], row["path"], row["status"], row["carrier"]) for row in receipt] == [
        (entry["root"], entry["path"], "prepared", "outside_scope_path") for entry in selection]
    locals_ = [pathlib.Path(row["local"]) for row in receipt]
    assert len(set(locals_)) == 3, "same basenames never collide"
    for row, local, source in zip(receipt, locals_, _expected(ctx)):
        assert local.read_bytes() == source.read_bytes() and row["source"] == str(source.resolve())
        assert row["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest() and row["size"] == len(source.read_bytes())
        assert ctx.repo_dir not in local.parents and str(local) in request["instructions"]
    assert locals_[1].name == "отчёт.bin"
    assert "SELECTED INPUT FILES" in request["instructions"] and "Preparation is not a read" in request["instructions"]
    assert "cannot confirm this harness may read outside its folder" in request["instructions"]
    staged = locals_[0].parents[3]
    assert staged == _retained_home(ctx) / result["invocation_id"], "the retained bytes are what the run reads"
    assert all(row["retained"] == row["local"] for row in receipt)
    assert not (_drive(ctx) / "delegated_readonly_inputs").exists(), "no second, disposable copy"
    manifest = json.loads((staged / "inputs.json").read_text(encoding="utf-8"))
    assert [row["selected_path"] for row in manifest] == [entry["path"] for entry in selection]
    # The source map is durable custody; the retained bytes are no deliverable of the task.
    record = custody.invocation_record(ctx.drive_root, result["invocation_id"])
    assert record["input_files"] == receipt
    from ouroboros.artifacts import collect_task_artifact_records
    assert not [row for row in collect_task_artifact_records(ctx.drive_root, ctx.task_id) if str(staged) in row["path"]]
    # An earlier retained copy can itself be selected: it is a permitted file, only never walked automatically.
    again = _start(ctx, input_files=[{
        "root": "artifact_store", "path": f"source_handles/delegated_readonly_inputs/{staged.name}/inputs.json"}])
    assert again["status"] == "started" and again["input_files"][0]["status"] == "prepared", again


def test_folderless_start_copies_the_selection_inside_its_scope_even_from_a_prior_staging(tmp_path, monkeypatch):
    ctx, engine = _ctx(tmp_path, monkeypatch, folderless=True)
    (_drive(ctx)).mkdir(parents=True)
    (_drive(ctx) / "notes.txt").write_bytes(b"own notes\n")
    first = _start(ctx)
    assert first["status"] == "started" and "input_files" not in first, first
    # c50-2: the automatic lineage copies are counted in the receipt; a selection that replaces them is not.
    assert "prepared: inputs: automatic lineage, 1 file, 10 bytes" in first["note"], first["note"]
    assert not _retained_home(ctx).exists(), "no selection retains nothing"
    prior = pathlib.Path(engine.requests[0]["scope"]["root"])
    assert json.loads((prior / "inputs.json").read_text(encoding="utf-8"))
    selection = [{"root": "task_drive", "path": f"delegated_readonly_inputs/{prior.name}/inputs.json"}]
    second = _start(ctx, input_files=selection)
    assert second["status"] == "started", second
    assert "automatic lineage" not in second["note"] and "outside the session's folder" not in second["note"]
    assert second["note"].startswith("receipt:\nrequested: "), "a copy inside its scope differs in nothing: no line"
    scope = pathlib.Path(engine.requests[1]["scope"]["root"])
    assert scope != prior and scope.parent == prior.parent
    [row] = second["input_files"]
    assert row["status"] == "prepared" and row["carrier"] == "scope"
    full = hashlib.sha256((prior / "inputs.json").read_bytes()).hexdigest()
    digest = full[:16]  # the short content address; the receipt keeps the whole digest
    assert row["sha256"] == full
    assert pathlib.Path(row["local"]) == scope / "inputs" / "selected" / digest / "inputs.json", "hash-stable name"
    assert pathlib.Path(row["local"]).read_bytes() == (prior / "inputs.json").read_bytes()
    manifest = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
    assert [m for m in manifest if "selected_path" not in m] == [], "selection replaces automatic lineage"
    assert [m["local"] for m in manifest if "selected_path" in m] == [f"inputs/selected/{digest}/inputs.json"]
    instructions = engine.requests[1]["instructions"]
    assert "READONLY INPUTS" in instructions and "SELECTED INPUT FILES" in instructions
    assert "inside this run's folder" in instructions
    assert f"inputs/selected/{digest}/inputs.json in this folder" in instructions
    # The scope copy is scratch; the retained bytes and the source map outlive the drive that held it.
    retained = pathlib.Path(row["retained"])
    assert retained == _retained_home(ctx) / second["invocation_id"] / "inputs" / "selected" / digest / "inputs.json"
    expected = (prior / "inputs.json").read_bytes()
    shutil.rmtree(_drive(ctx))
    assert retained.read_bytes() == expected
    assert custody.invocation_record(ctx.drive_root, second["invocation_id"])["input_files"] == [row]
    assert json.loads((retained.parents[3] / "inputs.json").read_text(encoding="utf-8"))[0]["source"] == row["source"]


def test_nonempty_selection_skips_unrelated_lineage_walk_but_empty_keeps_default(tmp_path, monkeypatch):
    from ouroboros import delegate_readonly_inputs as inputs

    ctx, engine = _ctx(tmp_path, monkeypatch, folderless=True)
    drive = _drive(ctx)
    drive.mkdir(parents=True)
    (drive / "chosen.md").write_bytes(b"chosen\n")
    (drive / "unrelated.md").write_bytes(b"unrelated\n")
    walked = []

    def unreadable_lineage(_base):
        walked.append(True)
        raise OSError("unrelated archive is unreadable")
        yield  # generator: the failure occurs when enumeration begins

    monkeypatch.setattr(inputs, "_input_files", unreadable_lineage)
    selected = _start(ctx, input_files=[{"root": "task_drive", "path": "chosen.md"}])
    assert selected["status"] == "started" and not walked, selected
    [request] = engine.requests
    scope = pathlib.Path(request["scope"]["root"])
    manifest = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
    assert len(manifest) == 1 and manifest[0]["selected_path"] == "chosen.md"
    assert not any("unrelated" in str(row) for row in manifest)
    for options in ({}, {"input_files": []}, {"input_files": None}):
        result = _start(ctx, **options)
        assert result["reason"] == "readonly_inputs_unavailable" and result["definitely_unrun"], result
    assert len(walked) == 3 and len(engine.requests) == 1


def test_an_unrelated_nonregular_lineage_file_refuses_only_the_automatic_inputs(tmp_path, monkeypatch):
    """Real files, no patched walk: a FIFO beside the chosen file refuses the default staging before anything is
    sent, while a nonempty selection never enumerates it."""
    import os

    if not hasattr(os, "mkfifo"):
        pytest.skip("real FIFO requires POSIX")
    ctx, engine = _ctx(tmp_path, monkeypatch, folderless=True)
    drive = _drive(ctx)
    drive.mkdir(parents=True)
    (drive / "chosen.md").write_bytes(b"chosen\n")
    os.mkfifo(drive / "stream.fifo")
    for options in ({}, {"input_files": None}, {"input_files": []}):
        refused = _start(ctx, **options)
        assert (refused["reason"], refused["definitely_unrun"]) == ("readonly_inputs_unavailable", True), refused
        assert "not a regular file" in refused["detail"], refused
        assert "input_files" in refused["detail"], "the way out is named"
    assert engine.requests == []
    selected = _start(ctx, input_files=[{"root": "task_drive", "path": "chosen.md"}])
    assert selected["status"] == "started", selected
    [request] = engine.requests
    manifest = json.loads((pathlib.Path(request["scope"]["root"]) / "inputs.json").read_text(encoding="utf-8"))
    assert [row.get("selected_path") for row in manifest] == ["chosen.md"]


def _listening_socket(path):
    """A live AF_UNIX listener bound at the absolute PATH (short enough for the platform's socket address)."""
    import socket

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(path))
        server.listen(1)
        server.setblocking(False)
    except BaseException:
        server.close()
        raise
    return server


def test_a_live_socket_in_a_drive_is_left_out_of_the_automatic_inputs_and_refused_when_selected(monkeypatch):
    """#4701, real files: a live listener in the parent's task drive holds no bytes, so the read-only child's
    automatic copy leaves it out (input_files omitted, null or []) and copies the neighbour byte for byte without
    connecting to it; an explicit selection of it still refuses (``not_a_file``) with nothing sent. In the artifact
    store the same listener still refuses the automatic copy, naming the selection as the way out."""
    import socket
    import stat
    import sys
    import tempfile

    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.headless import task_state_dir
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolContext

    if sys.platform == "win32" or not hasattr(socket, "AF_UNIX"):
        pytest.skip("POSIX socket-file scenario; it is not run on Windows")
    # A short root, not tmp_path: macOS caps an absolute socket address near 104 bytes.
    with tempfile.TemporaryDirectory(prefix="sock-", dir="/tmp") as short:
        root, engine = _ctx(pathlib.Path(short).resolve(), monkeypatch, folderless=True)
        data, root_id = root.drive_root, root.task_id
        parent_id, child_id = "t-p", "t-child"
        parent_data = task_state_dir(data, parent_id) / "data"
        child_data = task_state_dir(data, child_id) / "data"
        child_data.mkdir(parents=True)
        # Real start admission reads the root's billing binding in the canonical store.
        write_task_result(data, root_id, "running", root_task_id=root_id, billing_group={
            "billing_group_id": root_id, "billing_group_limit_usd": 10.0,
            "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "rev-1"})
        write_task_result(data, parent_id, "running", root_task_id=root_id, parent_task_id=root_id,
                          delegation_role="subagent", drive_root=str(parent_data), budget_drive_root=str(data))
        ctx = ToolContext(repo_dir=root.repo_dir, drive_root=child_data, task_id=child_id,
                          task_constraint=TaskConstraint(mode="local_readonly_subagent"), task_metadata={
                              "root_task_id": root_id, "parent_task_id": parent_id, "budget_drive_root": str(data),
                              "delegation_role": "subagent", "resource_intent": {"kind": "explicit_none"}})
        drive = parent_data / "task_drives" / parent_id
        source, text = drive / "notes.md", b"notes beside a listener\n"
        listener = drive / "sockets" / "tool.sock"
        listener.parent.mkdir(parents=True)
        source.write_bytes(text)
        with _listening_socket(listener) as server:
            assert stat.S_ISSOCK(os.lstat(listener).st_mode)
            notes = []
            for options in ({}, {"input_files": None}, {"input_files": []}):
                started = _start(ctx, **options)
                assert started["status"] == "started", (options, started)
                notes.append(started["note"])
                scope = pathlib.Path(engine.requests[-1]["scope"]["root"])
                rows = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
                [row] = rows  # only the parent's regular file, no extra source or socket
                assert (row["root"], row["source"]) == ("task_drive", str(source)), rows
                assert (scope / row["local"]).read_bytes() == text
                assert row["sha256"] == row["source_sha256"] == hashlib.sha256(text).hexdigest()
                assert row["size"] == row["source_size"] == len(text)
                assert "selected_path" not in row
            assert f"automatic lineage, 1 file, {len(text)} bytes" in notes[0], "the listener is not counted"
            refused = _start(ctx, input_files=[{"root": "task_drive", "path": str(listener)}])
            assert (refused["reason"], refused["definitely_unrun"]) == ("input_files_unavailable", True), refused
            assert [(row["status"], row["source"]) for row in refused["input_files"]] == [
                ("not_a_file", str(listener))], refused
            assert len(engine.requests) == 3 and stat.S_ISSOCK(os.lstat(listener).st_mode)
            with pytest.raises(BlockingIOError):
                server.accept()  # no start connected to the listener
        store = task_artifact_dir_path(parent_data, parent_id)
        store.mkdir(parents=True, exist_ok=True)
        artifact_listener = store / "tool.sock"
        with _listening_socket(artifact_listener):
            refused = _start(ctx)
        assert (refused["reason"], refused["definitely_unrun"]) == ("readonly_inputs_unavailable", True), refused
        assert f"{artifact_listener} is not a regular file" in refused["detail"], refused
        assert "input_files" in refused["detail"], refused
        assert len(engine.requests) == 3


def test_automatic_inputs_refuse_an_own_drive_entry_with_an_ambiguous_spelling(monkeypatch):
    """A literal POSIX name is a separate file, even when its dispatch spelling names a socket."""
    import socket
    import tempfile

    if os.name != "posix" or not hasattr(socket, "AF_UNIX"):
        pytest.skip("requires POSIX literal backslashes and AF_UNIX sockets")
    with tempfile.TemporaryDirectory(prefix="sock-", dir="/tmp") as short:
        ctx, engine = _ctx(pathlib.Path(short).resolve(), monkeypatch, folderless=True)
        drive = _drive(ctx)
        listener = drive / "db" / "tool.sock"
        listener.parent.mkdir(parents=True)
        literal_file = drive / r"db\tool.sock"
        literal_file.write_bytes(b"distinct file bytes\n")
        (drive / "notes.md").write_bytes(b"safe selected input\n")
        with _listening_socket(listener) as server:
            refused = _start(ctx)
            assert (refused["reason"], refused["definitely_unrun"]) == ("readonly_inputs_unavailable", True), refused
            assert "addressed exactly" in refused["detail"] and "input_files" in refused["detail"], refused
            assert engine.requests == []
            selected = _start(ctx, input_files=[{"root": "task_drive", "path": "notes.md"}])
            assert selected["status"] == "started" and len(engine.requests) == 1, selected
            [row] = selected["input_files"]
            assert pathlib.Path(row["local"]).read_bytes() == b"safe selected input\n"
            with pytest.raises(BlockingIOError):
                server.accept()


def test_unpreparable_selection_refuses_typed_with_every_entry_before_any_send(tmp_path, monkeypatch):
    ctx, engine = _ctx(tmp_path, monkeypatch)
    drive = _drive(ctx)
    (drive / "folder").mkdir(parents=True)
    (drive / "ok.txt").write_bytes(b"ok\n")
    oracle = drive / "oracle.txt"
    oracle.write_bytes(b"black box\n")
    ctx.task_contract = {"resource_policy": {"protected_artifacts": [{
        "id": "oracle", "role": "black_box_reference", "paths": [str(oracle)]}]}}
    result = _start(ctx, input_files=[
        {"root": "task_drive", "path": "ok.txt"}, {"root": "task_drive", "path": "absent.txt"},
        {"root": "task_drive", "path": "folder"}, {"root": "task_drive", "path": "oracle.txt"},
        {"root": "task_drive", "path": "../../../escape.txt"}])
    assert result["status"] == "refused" and result["reason"] == "input_files_unavailable", result
    assert [row["status"] for row in result["input_files"]] == [
        "checked", "missing", "not_a_file", "denied", "denied"]
    assert not any(row["status"] == "prepared" for row in result["input_files"])
    # A refusal is its own answer: the per-entry rows and reasons, never a receipt beside them.
    assert "receipt" not in result and "receipt:" not in json.dumps(result), result
    assert engine.requests == [] and not (drive / "delegated_readonly_inputs").exists()
    assert not _retained_home(ctx).exists()
    assert not custody.pending_invocations(ctx.drive_root)
    for bad in ("x", [{"path": ""}], [{"path": "ok.txt", "extra": 1}], [{"root": 3, "path": "ok.txt"}]):
        refused = _start(ctx, input_files=bad)
        assert refused["status"] == "refused" and refused["reason"] in {"input_files_invalid", "TOOL_ARG_ERROR"}, refused
        assert refused["host_code"] == "TOOL_ARG_ERROR", refused
    assert engine.requests == []


def test_explicit_empty_and_omitted_selection_send_the_same_request(tmp_path, monkeypatch):
    ctx, engine = _ctx(tmp_path, monkeypatch)
    omitted, empty = _start(ctx), _start(ctx, input_files=[])
    assert omitted["status"] == empty["status"] == "started"
    assert engine.requests[0] == engine.requests[1]
    assert "input_files" not in omitted and empty["input_files"] == []
    assert "SELECTED INPUT FILES" not in engine.requests[0]["instructions"]
    assert not (_drive(ctx) / "delegated_readonly_inputs").exists() and not _retained_home(ctx).exists()


@pytest.mark.parametrize("failure", [OSError("artifact source changed during read"),
                                      FileNotFoundError("missing file in /changed/input.txt")],
                         ids=["changed-during-read", "missing-under-changed-path"])
def test_a_copy_failure_is_never_prepared(tmp_path, monkeypatch, failure):
    from ouroboros import artifacts

    ctx, engine = _ctx(tmp_path, monkeypatch)
    selection = _sources(ctx)
    older = _retained_home(ctx) / "older" / "kept.txt"
    older.parent.mkdir(parents=True)
    older.write_bytes(b"prior selection")
    real = artifacts.copy_artifact_file
    calls = []

    def flaky(source, destination, **kwargs):
        calls.append(source)
        if len(calls) == 2:
            raise failure
        return real(source, destination, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", flaky)
    result = _start(ctx, input_files=selection)
    assert result["reason"] == "input_files_unavailable" and result["definitely_unrun"] is True, result
    assert [row["status"] for row in result["input_files"]] == ["not_delivered", "copy_failed", "not_attempted"]
    assert all("local" not in row and "retained" not in row for row in result["input_files"])
    assert result["input_files"][1]["detail"] == str(failure)
    assert result["host_code"] == "TOOL_REPORTED_FAILURE", result
    assert "receipt" not in result and "receipt:" not in json.dumps(result), "a refusal is its own answer"
    assert engine.requests == [] and not custody.pending_invocations(ctx.drive_root)
    assert list(_retained_home(ctx).iterdir()) == [older.parent]
    assert older.read_bytes() == b"prior selection"


@pytest.mark.parametrize("fault", ["first-file", "second-file", "scope-manifest"])
def test_folderless_disk_full_after_retention_reports_the_kept_selection(tmp_path, monkeypatch, fault):
    from ouroboros import artifact_storage
    from ouroboros.tools.registry import ToolRegistry

    ctx, engine = _ctx(tmp_path, monkeypatch, folderless=True)
    sources = [(_drive(ctx) / name) for name in ("a/same.txt", "отчёт.bin", "b/same.txt")]
    for source, body in zip(sources, (b"prior selection\r\n", b"\xff\x00\x10binary\n", b"another selected file\n")):
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(body)
    # With no workspace, active_workspace is not the fixture repository.
    selection = [{"root": "task_drive", "path": source.relative_to(_drive(ctx)).as_posix()} for source in sources]
    prior = _start(ctx, input_files=selection)
    assert prior["status"] == "started", json.dumps(prior, ensure_ascii=False)
    [prior_request] = engine.requests
    prior_scope = pathlib.Path(prior_request["scope"]["root"])
    home = _retained_home(ctx)
    prior_retained = home / prior["invocation_id"]
    before = _tree(prior_scope), _tree(prior_retained)
    prior_record = custody.invocation_record(ctx.drive_root, prior["invocation_id"])
    invocation = "f" * 32
    scope, retained = prior_scope.with_name(invocation), home / invocation
    manifest = retained / "inputs.json"
    sources[0].write_bytes(b"new selection, not the earlier invocation\n")
    expected = [path.read_bytes() for path in sources]
    copy_count, fault_at = 0, []
    stream_file, write_bytes = artifact_storage.stream_artifact_file, pathlib.Path.write_bytes

    def stream(path, sink=None, **kwargs):
        nonlocal copy_count
        if sink is not None and scope in pathlib.Path(sink.name).parents:
            assert pathlib.Path(path).is_relative_to(retained) and manifest.is_file()
            copy_count += 1
            if (fault, copy_count) in {("first-file", 1), ("second-file", 2)}:
                assert len(list((scope / "inputs" / "selected").glob("*/*"))) == copy_count - 1
                sink.write(b"partial temporary")
                fault_at.append(fault)
                raise OSError(errno.ENOSPC, "test disk full during scope copy")
        return stream_file(path, sink, **kwargs)

    def write_manifest_bytes(path, body):
        if fault == "scope-manifest" and path.parent == scope and path.name.startswith(".inputs.json.tmp."):
            assert copy_count == len(selection) and manifest.is_file()
            assert [row for row in json.loads(body) if "selected_path" in row]
            write_bytes(path, body[:10])
            fault_at.append(fault)
            raise OSError(errno.ENOSPC, "test disk full writing scope manifest")
        return write_bytes(path, body)

    monkeypatch.setattr(custody, "new_invocation_id", lambda: invocation)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_: False)
    monkeypatch.setattr(artifact_storage, "stream_artifact_file", stream)
    monkeypatch.setattr(pathlib.Path, "write_bytes", write_manifest_bytes)
    refusal = _start(ctx, input_files=selection)

    assert fault_at == [fault]
    assert (refusal["status"], refusal["definitely_unrun"], refusal["inputs_unprepared"]) == ("refused", True, True)
    assert f"read_file(path={json.dumps(str(manifest))})" in refusal["detail"], refusal
    assert "receipt" not in refusal and "workspace_unprepared" not in refusal
    if fault == "scope-manifest":
        assert refusal["reason"] == "readonly_inputs_unavailable" and "input_files" not in refusal
        assert "test disk full writing scope manifest" in refusal["detail"]
    else:
        assert refusal["reason"] == "input_files_unavailable"
        statuses = (["copy_failed", "not_attempted", "not_attempted"] if fault == "first-file" else
                    ["not_delivered", "copy_failed", "not_attempted"])
        assert [row["status"] for row in refusal["input_files"]] == statuses
        assert "test disk full during scope copy" in refusal["input_files"][copy_count - 1]["detail"]
        assert all("local" not in row and "retained" not in row for row in refusal["input_files"])
    assert engine.requests == [prior_request] and custody.invocation_record(ctx.drive_root, invocation) is None
    assert not custody.pending_invocations(ctx.drive_root)
    assert list(scope.parent.iterdir()) == [prior_scope] and set(home.iterdir()) == {prior_retained, retained}
    assert (_tree(prior_scope), _tree(prior_retained)) == before
    assert custody.invocation_record(ctx.drive_root, prior["invocation_id"]) == prior_record

    rows = json.loads(manifest.read_bytes())
    assert [row["selected_path"] for row in rows] == [entry["path"] for entry in selection]
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    readable = registry.execute("read_file", {"path": str(manifest)})
    for row, body in zip(rows, expected):
        digest = hashlib.sha256(body).hexdigest()
        assert (row["sha256"], row["size"]) == (digest, len(body))
        assert digest in readable and (retained / row["local"]).read_bytes() == body


@pytest.mark.parametrize("reason", ["attachment_path_unknown", "attachment_manifest_unavailable"])
def test_input_files_does_not_change_other_selection_refusals(tmp_path, monkeypatch, reason):
    from ouroboros import delegate_documents

    ctx, engine = _ctx(tmp_path, monkeypatch)

    def refuse(*_args, **_kwargs):
        raise delegate_documents.DocumentSelectionError(reason, "existing document refusal")

    monkeypatch.setattr(delegate_documents, "task_inputs", refuse)
    result = _start(ctx, attachment_paths=["attachments/unknown.txt"])
    assert result["status"] == "refused" and result["reason"] == reason, result
    assert "definitely_unrun" not in result and engine.requests == []


def test_retry_replays_the_recorded_request_and_copies_without_recopying_a_changed_source(tmp_path, monkeypatch):
    from ouroboros import claudexor_daemon

    ctx, _engine = _ctx(tmp_path, monkeypatch)
    engine = Recording(fail_first=True)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    selection = _sources(ctx)
    lost = _start(ctx, input_files=selection)
    invocation = lost["pending_invocation_id"]
    staged = sorted(_retained_home(ctx).iterdir())
    copies = {path: path.read_bytes() for path in staged[0].rglob("*") if path.is_file()}
    recorded = custody.invocation_record(ctx.drive_root, invocation)["input_files"]
    (_drive(ctx) / "a" / "same.txt").write_bytes(b"later revision\n")
    conflict = _start(ctx, retry_of=invocation, prompt="", subagent_id=None, access=None, input_files=selection)
    assert conflict["reason"] in {"retry_selector_conflict"}, conflict
    retried = _start(ctx, retry_of=invocation, prompt="", subagent_id=None, access=None)
    assert retried["status"] == "started" and retried["idempotent_recovery"] is True, retried
    assert engine.requests[0] == engine.requests[1]
    assert sorted(_retained_home(ctx).iterdir()) == staged, "no second copy"
    assert {path: path.read_bytes() for path in copies} == copies
    # The caller gets the original source map, read off the record, not a new reading of the changed source.
    assert retried["input_files"] == recorded and len(recorded) == 3
    assert recorded[0]["sha256"] == hashlib.sha256(b"drive copy\r\n").hexdigest()
    assert not (_drive(ctx) / "delegated_readonly_inputs").exists()


@pytest.mark.parametrize("selection", [None, []], ids=["omitted", "explicit-empty"])
def test_a_lost_start_retry_returns_exactly_the_recorded_receipt_or_none(tmp_path, monkeypatch, selection):
    from ouroboros import claudexor_daemon

    ctx, _engine = _ctx(tmp_path, monkeypatch)
    engine = Recording(fail_first=True)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    lost = _start(ctx, **({} if selection is None else {"input_files": selection}))
    invocation = lost["pending_invocation_id"]
    record = custody.invocation_record(ctx.drive_root, invocation)
    assert ("input_files" in record) is (selection is not None) and record.get("input_files", selection) == selection
    retried = _start(ctx, retry_of=invocation, prompt="", subagent_id=None, access=None)
    assert retried["status"] == "started" and retried["idempotent_recovery"] is True, retried
    assert engine.requests[0] == engine.requests[1], "the receipt rides custody, never the request body"
    assert ("input_files" in retried) is (selection is not None) and retried.get("input_files", selection) == selection
    assert "automatic lineage" not in retried["note"], "outside a folderless Project no lineage copies were possible"
    assert not _retained_home(ctx).exists() and not (_drive(ctx) / "delegated_readonly_inputs").exists()


def test_a_folderless_replay_that_selected_nothing_names_its_lineage_gap(tmp_path, monkeypatch):
    """The one start that could have received automatic lineage copies, replayed: their count is not recorded."""
    ctx, engine = _ctx(tmp_path, monkeypatch, folderless=True)
    _drive(ctx).mkdir(parents=True, exist_ok=True)
    (_drive(ctx) / "fact.txt").write_bytes(b"old\n")
    engine.fail_first = True
    lost = _start(ctx, input_files=[])
    retried = _start(ctx, retry_of=lost["pending_invocation_id"], subagent_id=None, access=None, prompt="")
    assert retried["status"] == "started" and retried["idempotent_recovery"] is True, retried
    manifest = json.loads((pathlib.Path(engine.requests[0]["scope"]["root"]) / "inputs.json").read_text(encoding="utf-8"))
    assert manifest and all("selected_path" not in row for row in manifest), "the first send carried lineage copies"
    assert "inputs: automatic lineage, no record" in retried["note"], retried["note"]


def test_continuation_copies_only_its_own_new_selection(tmp_path, monkeypatch):
    from ouroboros import delegate_readonly_inputs as inputs
    from tests.test_investigation_start_roots import _consumer, _folderless

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "readonly", metadata=metadata)
    (scratch / "first.md").write_bytes(b"first\n")
    (scratch / "second.md").write_bytes(b"second\n")
    first = start(input_files=[{"root": "task_drive", "path": "first.md"}])
    assert first["status"] == "started", first
    assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": first["run_id"], "state": "succeeded"})
    custody._CUSTODY.clear()
    (scratch / "unrelated-archive.md").write_bytes(b"unrelated\n")
    real_lineage, real_walk = inputs._lineage_copies, inputs._input_files

    def unexpected_lineage(*_args, **_kwargs):
        raise AssertionError("a selected continuation must not enumerate lineage")

    monkeypatch.setattr(inputs, "_lineage_copies", unexpected_lineage)
    monkeypatch.setattr(inputs, "_input_files", unexpected_lineage)
    second = start(continue_from=first["run_id"], input_files=[{"root": "task_drive", "path": "second.md"}])
    assert second["status"] == "started", second
    [row] = second["input_files"]
    assert row["path"] == "second.md" and pathlib.Path(row["local"]).read_bytes() == b"second\n"
    assert pathlib.Path(row["retained"]).read_bytes() == b"second\n" and row["retained"] != row["local"]
    request = engine.starts[1]
    assert row["local"] in request["instructions"] and first["input_files"][0]["local"] not in request["instructions"]
    assert row["local"] in request["prompt"], "a resumed session reads its own selection in the prompt"
    manifest = json.loads((pathlib.Path(request["scope"]["root"]) / "inputs.json").read_text(encoding="utf-8"))
    assert len(manifest) == 1 and manifest[0]["selected_path"] == "second.md"
    assert pathlib.Path(request["scope"]["root"]) != pathlib.Path(engine.starts[0]["scope"]["root"])
    # Without a selection, an ordinary continuation restages the whole lineage, fresh, the unrelated file included.
    monkeypatch.setattr(inputs, "_lineage_copies", real_lineage)
    monkeypatch.setattr(inputs, "_input_files", real_walk)
    assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": second["run_id"], "state": "succeeded"})
    custody._CUSTODY.clear()
    third = start(continue_from=second["run_id"])
    assert third["status"] == "started" and "input_files" not in third, third
    scope = pathlib.Path(engine.starts[2]["scope"]["root"])
    lineage = {pathlib.Path(item["source"]).name: (scope / item["local"]).read_bytes()
               for item in json.loads((scope / "inputs.json").read_text(encoding="utf-8")) if "selected_path" not in item}
    texts = {"brief.md": scratch.parent / "parent" / "brief.md", "notes.txt": scratch / "notes.txt"}  # text mode
    assert lineage == {**{name: path.read_bytes() for name, path in texts.items()}, "first.md": b"first\n",
                       "second.md": b"second\n", "unrelated-archive.md": b"unrelated\n"}  # exact: CRLF on Windows
    assert scope not in (pathlib.Path(engine.starts[0]["scope"]["root"]), pathlib.Path(request["scope"]["root"]))
    custody._CUSTODY.clear()


# -- scheduled children ---------------------------------------------------------------------------

def _scheduler(tmp_path, monkeypatch, kind="agent_session"):
    from ouroboros.tools.registry import ToolContext
    from tests._shared import configure_test_subagent

    data = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    selected = configure_test_subagent(monkeypatch, kind=kind,
                                       target="some-route=model" if kind == "agent_session" else "openai/test-model")
    (tmp_path / "repo").mkdir(parents=True, exist_ok=True)
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=data)
    ctx.task_id, ctx.pending_events = "t-parent", []
    ctx.task_metadata = {"root_task_id": "t-parent"}
    drive = data / "task_drives" / "t-parent"
    drive.mkdir(parents=True)
    (drive / "brief.md").write_bytes(b"parent brief\n")
    return ctx, selected, drive


def test_schedule_copies_the_selection_before_queueing_and_the_work_order_names_it(tmp_path, monkeypatch):
    from ouroboros.subagent_work_order import compile_external_work_order
    from ouroboros.tools import control
    from tests._store_shared import read_result

    ctx, selected, drive = _scheduler(tmp_path, monkeypatch)
    result = control._schedule_task(ctx, subagent_id=selected, objective="Read the brief", expected_output="Summary",
                                    input_files=[{"root": "task_drive", "path": "brief.md"}])
    [event] = [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
    saved = read_result(ctx.drive_root, event["task_id"])
    [row] = saved["prepared_input_files"]
    assert row["status"] == "prepared" and pathlib.Path(row["local"]).read_bytes() == b"parent brief\n"
    assert pathlib.Path(row["local"]).parents[3] == _retained_home(ctx) / f"scheduled-{event['task_id']}"
    assert row["retained"] == row["local"] and not (drive / "delegated_readonly_inputs").exists()
    # The receipt names count and bytes, not a manifest dump; the stage keeps "prepared is not read" (#2593).
    assert "prepared: inputs: 1 file, 13 bytes, retained before queueing (prepared is not read)" in result
    assert row["local"] not in result
    order = compile_external_work_order(saved)
    # A task drive is each task's own: the child is shown the parent's file by its exact path, which its own
    # task_drive (lineage included) resolves to the very file, not ``task_drive:brief.md`` in its own drive.
    assert row["read_as"] == "task_drive" and row["root"] == "task_drive"
    assert "SELECTED INPUT FILES" in order and f"- task_drive:{row['source']} (selected as task_drive:brief.md)" in order
    (drive / "brief.md").write_bytes(b"edited after queueing\n")
    assert pathlib.Path(row["local"]).read_bytes() == b"parent brief\n", "the queued copy is immutable"


@pytest.mark.parametrize("kind", ["agent_session", "api_model"])
def test_schedule_refuses_unpreparable_and_writing_selections_without_queueing(tmp_path, monkeypatch, kind):
    from ouroboros.tools import control

    ctx, selected, drive = _scheduler(tmp_path, monkeypatch, kind=kind)
    missing = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                     input_files=[{"root": "task_drive", "path": "absent.md"}])
    assert "input_files_unavailable" in missing and '"status": "missing"' in missing and "receipt:" not in missing
    writer = control._schedule_task(ctx, subagent_id=selected, objective="Edit", expected_output="Patch",
                                    write_surface="self_worktree", input_files=[{"path": "brief.md"}])
    assert "input_files_readonly_only" in writer
    ctx.task_contract = {"resource_policy": {"protected_artifacts": [{  # the child inherits this policy
        "id": "brief", "role": "black_box_reference", "paths": [str(drive / "brief.md")]}]}}
    protected = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                       input_files=[{"root": "task_drive", "path": "brief.md"}])
    assert "input_files_unavailable" in protected and '"status": "denied"' in protected, protected
    assert not [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
    assert not _retained_home(ctx).exists()
    assert not list((ctx.drive_root / "state" / "headless_tasks").glob("*")), "no child state was left behind"


@pytest.mark.parametrize("stage", ["copy", "retained-root", "floor", "malformed-floor"])
def test_schedule_reports_failed_storage_without_blaming_the_arguments(tmp_path, monkeypatch, stage):
    """Retaining a scheduled child's selection fails as its inputs' storage, never as the caller's arguments: a full
    disk, the operator's free-space floor (``OUROBOROS_HELPER_INPUT_RESERVE_BYTES``) the copy would cross, or that
    floor malformed. Nothing is queued and no copy is left."""
    from ouroboros import artifacts, delegate_readonly_inputs
    from ouroboros.tools import control
    from ouroboros.tools.tool_result import (
        _install_tool_result_sidecar, _published_tool_result, _restore_tool_result_sidecar,
    )

    ctx, selected, _drive_path = _scheduler(tmp_path, monkeypatch)

    def full_disk(*_args, **_kwargs):
        raise OSError("No space left on device")

    real_usage = shutil.disk_usage
    if stage == "floor":  # the child's retained folder has 1 MiB free under a 1 GiB floor
        monkeypatch.setenv("OUROBOROS_HELPER_INPUT_RESERVE_BYTES", str(1 << 30))
        monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 20) if (
            pathlib.Path(path).parent.name == delegate_readonly_inputs.CONTAINER) else real_usage(path))
    elif stage == "malformed-floor":
        monkeypatch.setenv("OUROBOROS_HELPER_INPUT_RESERVE_BYTES", "12MB")
    else:
        target, name = ((artifacts, "copy_artifact_file") if stage == "copy" else
                        (delegate_readonly_inputs, "_retained_root"))
        monkeypatch.setattr(target, name, full_disk)
    sentinel = object()
    token = _install_tool_result_sidecar(ctx, sentinel)
    try:
        text = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                      input_files=[{"root": "task_drive", "path": "brief.md"}])
        result = _published_tool_result(ctx, sentinel)
    finally:
        _restore_tool_result_sidecar(token)
    cause = {"floor": "bytes short of its 1073741824-byte floor (OUROBOROS_HELPER_INPUT_RESERVE_BYTES)",
             "malformed-floor": "OUROBOROS_HELPER_INPUT_RESERVE_BYTES"}
    assert cause.get(stage, "No space left on device") in text and result.text == text, text
    if stage == "malformed-floor":
        assert "12MB" not in text
    assert result.code == "TOOL_REPORTED_FAILURE" and result.meta["reason"] == "input_files_unavailable"
    assert not [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
    assert not [path for path in tmp_path.rglob("*") if delegate_readonly_inputs.CONTAINER in path.parts and path.is_file()]


def test_bootstrap_hands_the_schedule_receipt_to_the_first_start_only(plan_setup, monkeypatch):
    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.delegate_shared import delegate_result

    p, calls = plan_setup, []
    monkeypatch.setattr(subagent_runtime, "exact_start", lambda ctx, prompt, spec:
                        calls.append(spec) or delegate_result({"status": "started", "run_id": "initial",
                                                                "custody_durable": True}))
    rows = [{"root": "task_drive", "path": "brief.md", "source": "/x/brief.md", "status": "prepared",
             "local": "/x/copy/brief.md", "sha256": "0" * 64, "size": 1}]
    task = {"id": p.ctx.task_id, "objective": "Read the brief", "configured_subagent": p.snapshot,
            "task_contract": {"objective": "Read the brief"}, "prepared_input_files": rows}
    result = json.loads(subagent_bootstrap.bootstrap_before_context(
        p.ctx, task, SimpleNamespace(executor="harness", blocked=False)))
    assert result["status"] == "configured_session_started", result
    spec, = calls
    assert spec["_prepared_inputs"] == rows and "input_files" not in spec


@pytest.mark.parametrize("folderless", [False, True])
def test_first_start_uses_the_schedule_copy_verified_at_the_sender(tmp_path, monkeypatch, folderless):
    from ouroboros import subagent_runtime
    from ouroboros.delegate_readonly_inputs import schedule_selected_inputs

    ctx, engine = _ctx(tmp_path, monkeypatch, folderless=folderless)
    _drive(ctx).mkdir(parents=True)
    (_drive(ctx) / "brief.md").write_bytes(b"queued bytes\n")
    rows = schedule_selected_inputs(ctx, [{"root": "task_drive", "path": "brief.md"}], "child1")
    (_drive(ctx) / "brief.md").write_bytes(b"parent edited later\n")  # the start never rereads the original
    started = json.loads(subagent_runtime.exact_start(ctx, "Read.", {
        "subagent_id": "payload-session", "access": "readonly", "_prepared_inputs": rows}).text)
    assert started["status"] == "started", started
    [row] = started["input_files"]
    assert row["source"] == rows[0]["source"] and pathlib.Path(row["local"]).read_bytes() == b"queued bytes\n"
    assert row["local"] in engine.requests[0]["instructions"]
    if folderless:  # restaged once inside the scope; the lineage walker skipped the schedule copy
        scope = pathlib.Path(engine.requests[0]["scope"]["root"])
        assert scope in pathlib.Path(row["local"]).parents and row["local"] != rows[0]["local"]
        manifest = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
        assert sum(m["sha256"] == rows[0]["sha256"] for m in manifest) == 1, "the same bytes are staged once"
    else:  # the repository keeps its root; the schedule copy is referenced in place, not copied again
        assert row["local"] == rows[0]["local"] and engine.requests[0]["scope"]["root"] == str(ctx.repo_dir)
    pathlib.Path(rows[0]["local"]).write_bytes(b"tampered\n")
    refused = json.loads(subagent_runtime.exact_start(ctx, "Read.", {
        "subagent_id": "payload-session", "access": "readonly", "_prepared_inputs": rows}).text)
    assert refused["reason"] == "input_files_unavailable" and refused["input_files"][0]["status"] == "changed"
    assert len(engine.requests) == 1


def test_the_receiving_childs_policy_limits_what_the_caller_may_select(tmp_path, monkeypatch):
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs

    ctx, _selected, drive = _scheduler(tmp_path, monkeypatch)
    policy = {"protected_artifacts": [{"id": "brief", "role": "black_box_reference", "paths": [str(drive / "brief.md")]}]}
    with pytest.raises(InputSelectionError) as refused:  # the caller itself may read it; the child may not
        schedule_selected_inputs(ctx, [{"root": "task_drive", "path": "brief.md"}], "c1", policy)
    assert [row["status"] for row in refused.value.results] == ["denied"]
    assert "RESOURCE_POLICY_BLOCKED" in refused.value.results[0]["detail"]
    assert not _retained_home(ctx).exists()
    [row] = schedule_selected_inputs(ctx, [{"root": "task_drive", "path": "brief.md"}], "c2")
    assert row["status"] == "prepared"


@pytest.mark.parametrize("call,bootstrap_state,carried", [
    ({"attachment_paths": ["attachments/brief.md"]}, {}, True),  # its own documents keep the parent's input copies
    ({"input_files": [{"path": "own.md"}]}, {}, False),  # its own selection replaces them
    ({"input_files": []}, {"physical_started": True}, False),  # explicitly select none even after independent work
    ({}, {"physical_started": True}, True),  # independent work did not start the work order
    ({}, {"physical_started": True, "assignment_started": True}, False),
    ({}, {"initial_invocation_id": "inv-1"}, False),
    ({"continue_from": " run-independent "}, {"physical_started": True}, False),  # its own selection, never the assignment's
    ({"subagent_id": "independent"}, {}, False),
])
def test_a_model_issued_first_start_carries_the_schedule_receipt_unless_it_selects(tmp_path, monkeypatch, call,
                                                                                 bootstrap_state, carried):
    from ouroboros import subagent_runtime
    from ouroboros.delegate_shared import delegate_result

    rows = [{"root": "task_drive", "path": "brief.md", "source": "/x/brief.md", "status": "prepared",
             "local": "/x/copy/brief.md", "sha256": "0" * 64, "size": 1}]
    ctx = SimpleNamespace(task_id="child", drive_root=tmp_path, budget_drive_root=tmp_path, _configured_actor_bootstrap={
        "canonical_work_order": "WORK ORDER", "work_order_fingerprint": "f", "snapshot": {},
        "prepared_input_files": rows, **bootstrap_state})
    seen = []
    monkeypatch.setattr(subagent_runtime, "exact_start", lambda _ctx, _prompt, spec: seen.append(spec) or
                        delegate_result({"status": "started", "run_id": "r", "custody_durable": True}))
    subagent_runtime.delegate_start_entry(ctx, prompt="Continue with the brief.", **call)
    [spec] = seen
    assert (spec.get("_prepared_inputs") == rows) is carried, spec


# -- the root vocabulary ----------------------------------------------------------------------------

_ROOT_BASE = {
    "active_workspace": lambda ctx, tmp: pathlib.Path(ctx.repo_dir),
    "system_repo": lambda ctx, tmp: pathlib.Path(ctx.repo_dir),
    "runtime_data": lambda ctx, tmp: pathlib.Path(ctx.drive_root),
    "task_drive": lambda ctx, tmp: _drive(ctx),
    "artifact_store": lambda ctx, tmp: _retained_home(ctx).parents[1],
    "user_files": lambda ctx, tmp: tmp / "home",
    "subagent_projects": lambda ctx, tmp: tmp / "projects",
    "deliverables": lambda ctx, tmp: tmp / "deliverables",
}


def test_the_root_vocabulary_is_every_ordinary_file_root_and_the_schema_says_so():
    from ouroboros.delegate_readonly_inputs import INPUT_FILE_ROOTS, input_files_parameter
    from ouroboros.tool_access_types import _ALL_ROOTS
    from ouroboros.tools.control_subagent_spec import schedule_subagent_properties
    from ouroboros.tools.delegate import get_tools

    assert set(INPUT_FILE_ROOTS) == set(_ROOT_BASE) == _ALL_ROOTS - {"skill_payload"}
    start = next(tool.schema for tool in get_tools() if tool.name == "delegate_start")["parameters"]["properties"]["input_files"]
    schedule = schedule_subagent_properties()["input_files"]
    ordinary, ranged = start["items"]["anyOf"]
    assert ranged["required"] == ["git_range"] and ranged["additionalProperties"] is False
    assert ordinary["properties"]["root"]["enum"] == list(INPUT_FILE_ROOTS)
    assert ordinary["required"] == ["path"] and ordinary["additionalProperties"] is False
    assert schedule["items"] == start["items"], "one typed item schema; schedule_subagent's lead pays its budget"
    for parameter in (start, schedule):  # the roots themselves are the enum above
        assert "if one cannot be taken, nothing starts" in parameter["description"]
        assert "a list with an entry replaces them, [] does not" in parameter["description"]
    assert input_files_parameter("x")["input_files"]["description"].endswith(" x")
    # knowledge_notes rides the same two schemas with one typed item, as knowledge_read's address takes it.
    named = [next(tool.schema for tool in get_tools() if tool.name == "delegate_start")["parameters"]["properties"][
        "knowledge_notes"], schedule_subagent_properties()["knowledge_notes"]]
    assert named[0]["items"] == named[1]["items"] == {"type": "object", "required": ["topic"], "additionalProperties": False,
                                                       "properties": {"topic": {"type": "string"}, "scope": {"type": "string"}}}


def test_every_supported_root_prepares_through_the_real_start(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for root in sorted(_ROOT_BASE):
        tmp_path = next(case_paths)
        with subtests.test(root=root), monkeypatch.context() as monkeypatch:
            monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path / "home"))
            monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(tmp_path / "projects"))
            monkeypatch.setenv("OUROBOROS_DELIVERABLES_ROOT", str(tmp_path / "deliverables"))
            ctx, engine = _ctx(tmp_path, monkeypatch)
            source = _ROOT_BASE[root](ctx, tmp_path) / "folder" / "input.txt"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"bytes of {root}\n".encode())
            result = _start(ctx, input_files=[{"root": root, "path": "folder/input.txt"}])
            assert result["status"] == "started", result
            [row] = result["input_files"]
            assert (row["root"], row["status"]) == (root, "prepared")
            assert pathlib.Path(row["local"]).read_bytes() == source.read_bytes() and row["local"] in engine.requests[0]["instructions"]


@pytest.mark.parametrize("root", ["skill_payload", "no_such_root"])
def test_an_unsupported_root_refuses_at_both_consumers_before_anything(tmp_path, monkeypatch, root):
    from ouroboros.delegate_readonly_inputs import InputSelectionError, resolve_selection

    ctx, engine = _ctx(tmp_path, monkeypatch)
    _drive(ctx).mkdir(parents=True)
    (_drive(ctx) / "ok.txt").write_bytes(b"ok\n")
    entries = [{"root": "task_drive", "path": "ok.txt"}, {"root": root, "path": "x.txt"}]
    with pytest.raises(InputSelectionError) as refused:
        resolve_selection(ctx, entries)
    assert [row["status"] for row in refused.value.results] == ["checked", "unsupported_root"]
    assert "active_workspace" in refused.value.results[1]["detail"]
    result = _start(ctx, input_files=entries)
    assert result["status"] == "refused" and engine.requests == [], result
    assert result["reason"] in {"input_files_unavailable", "TOOL_ARG_ERROR"}, result
    from ouroboros.tools import control

    sched_ctx, selected, _drive_dir = _scheduler(tmp_path / "schedule", monkeypatch)
    queued = control._schedule_task(sched_ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                    input_files=[{"root": root, "path": "x.txt"}])
    assert "input_files_unavailable" in queued and '"status": "unsupported_root"' in queued
    assert not [row for row in sched_ctx.pending_events if row["type"] == "schedule_subagent"]


def test_an_omitted_root_is_inferred_from_an_absolute_path_as_read_file_infers_it(tmp_path, monkeypatch):
    ctx, _engine = _ctx(tmp_path, monkeypatch)
    _drive(ctx).mkdir(parents=True)
    source = _drive(ctx) / "absolute.txt"
    source.write_bytes(b"absolute\n")
    (ctx.repo_dir / "relative.txt").write_bytes(b"relative\n")
    result = _start(ctx, input_files=[{"path": str(source)}, {"path": "relative.txt"}])
    assert [row["root"] for row in result["input_files"]] == ["task_drive", "active_workspace"], result


def test_a_packed_handle_reads_back_before_it_is_retained(tmp_path, monkeypatch):
    from ouroboros import evidence_packs

    ctx, _engine = _ctx(tmp_path, monkeypatch)
    packed = _retained_home(ctx).parents[0] / "context_checkpoints" / "handle.txt"
    restored = []

    def materialize(path):
        restored.append(path)
        packed.parent.mkdir(parents=True, exist_ok=True)
        packed.write_bytes(b"restored from the pack\n")
        return packed

    monkeypatch.setattr(evidence_packs, "materialize_path", materialize)
    result = _start(ctx, input_files=[{"root": "artifact_store", "path": "source_handles/context_checkpoints/handle.txt"}])
    assert result["status"] == "started" and restored, result
    assert pathlib.Path(result["input_files"][0]["local"]).read_bytes() == b"restored from the pack\n"


@pytest.mark.parametrize("allowed", [False, True], ids=["receiver-denies", "both-admit"])
def test_selected_retained_file_opens_only_after_both_readers_admit(tmp_path, monkeypatch, allowed):
    from ouroboros import artifacts, delegate_readonly_inputs as inputs, evidence_packs

    ctx, _, _ = _scheduler(tmp_path, monkeypatch)
    canonical = ctx.drive_root
    ctx.drive_root = tmp_path / "execution"
    ctx.task_metadata["budget_drive_root"] = str(canonical)
    neutral = b"A neutral selected document.\n"
    rel = f"source_handles/context_checkpoints/neutral-{hashlib.sha256(neutral).hexdigest()}.txt"
    source = artifacts.task_artifact_dir_path(canonical, ctx.task_id) / rel
    events = []
    admit, read, copy_file = (inputs.admit_selected_source, artifacts.read_actor_source_bytes,
                              artifacts.copy_artifact_file)

    def decide(reader, binding, **kwargs):
        assert binding.target_path == source
        events.append(reader.task_id)
        if reader.task_id == "child" and not allowed:
            raise PermissionError("receiver declines the synthetic selection")
        return admit(reader, binding, **kwargs)

    def restore(root, owner, relative):
        assert (root, owner, relative) == (canonical, ctx.task_id, rel)
        assert events == [ctx.task_id, "child"]
        events.append("restore")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(neutral)
        return source

    def verify(*args, **kwargs):
        assert events == [ctx.task_id, "child", "restore"]
        events.append("verify")
        return read(*args, **kwargs)

    def transfer(*args, **kwargs):
        assert events == [ctx.task_id, "child", "restore", "verify"]
        assert kwargs["expected"] == {"sha256": hashlib.sha256(neutral).hexdigest(), "size": len(neutral)}
        events.append("copy")
        return copy_file(*args, **kwargs)

    monkeypatch.setattr(evidence_packs, "_locate", lambda root, **key: (tmp_path / "pack", {})
                        if (root, key) == (canonical, {"task_id": ctx.task_id, "rel_path": rel}) else None)
    monkeypatch.setattr(evidence_packs, "materialize_handle", restore)
    monkeypatch.setattr(inputs, "admit_selected_source", decide)
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", verify)
    monkeypatch.setattr(artifacts, "copy_artifact_file", transfer)
    selection = [{"root": "artifact_store", "path": rel}]
    if not allowed:
        with pytest.raises(inputs.InputSelectionError) as refusal:
            inputs.schedule_selected_inputs(ctx, selection, "child")
        assert "receiver declines" in refusal.value.results[0]["detail"]
        assert events == [ctx.task_id, "child"] and not source.exists()
        return
    [row] = inputs.schedule_selected_inputs(ctx, selection, "child")
    assert events == [ctx.task_id, "child", "restore", "verify", "copy"]
    assert row["status"] == "prepared" and row["source"] == str(source)
    assert pathlib.Path(row["local"]).read_bytes() == neutral
    assert not pathlib.Path(row["local"]).samefile(source)


def test_presence_reselects_its_issued_copy_with_both_permissions_and_its_original_identity(tmp_path, monkeypatch):
    from ouroboros import artifacts, delegate_readonly_inputs as inputs
    from ouroboros.tools import core_file_tools

    ctx, _ = _ctx(tmp_path, monkeypatch)
    _presence(ctx, ("task_drive", "."))
    _drive(ctx).mkdir(parents=True)
    neutral = b"A neutral selected note.\n"
    (_drive(ctx) / "note.txt").write_bytes(neutral)
    [issued] = inputs.prepare_readonly_inputs(ctx, "first-selection", [
        {"root": "task_drive", "path": "note.txt"},
    ]).selected
    ctx.task_metadata["prepared_input_files"] = [issued]
    expected = {"sha256": hashlib.sha256(neutral).hexdigest(), "size": len(neutral)}
    source = pathlib.Path(issued["local"])
    admit, stream_file, copy_file = (core_file_tools.read_admission, artifacts.stream_artifact_file,
                                     artifacts.copy_artifact_file)
    events = []

    def decide(reader, *args, **kwargs):
        result = admit(reader, *args, **kwargs)
        assert result[2] is None and result[1].target_path == source
        events.append(reader)
        return result

    def verify(path, *args, **kwargs):
        if pathlib.Path(path) == source and events[-1:] != ["copy"]:
            assert len(events) == 2 and events[0] is ctx and events[1] is not ctx
            assert kwargs["expected"] == expected
            events.append("verify")
        return stream_file(path, *args, **kwargs)

    def transfer(path, *args, **kwargs):
        assert pathlib.Path(path) == source and len(events) == 3 and events[-1] == "verify"
        assert kwargs["expected"] == expected
        events.append("copy")
        return copy_file(path, *args, **kwargs)

    monkeypatch.setattr(core_file_tools, "read_admission", decide)
    monkeypatch.setattr(artifacts, "stream_artifact_file", verify)
    monkeypatch.setattr(artifacts, "copy_artifact_file", transfer)
    [new] = inputs.prepare_readonly_inputs(ctx, "second-selection", [{"root": "", "path": str(source)}]).selected
    assert events[2:] == ["verify", "copy"] and new["status"] == "prepared"
    assert {key: new[key] for key in expected} == expected
    copied = pathlib.Path(new["local"])
    assert copied.read_bytes() == neutral and not copied.samefile(source)


@pytest.mark.parametrize("work", [False, True], ids=["service", "work-domain"])
def test_selected_copy_must_match_expected_size_before_publication(tmp_path, monkeypatch, work):
    from ouroboros import artifacts, delegate_readonly_inputs as inputs, work_domain

    source = tmp_path / "note.txt"
    neutral = b"A neutral selected note.\n"
    source.write_bytes(neutral)
    if work:
        monkeypatch.setattr(work_domain, "is_work", lambda path: path == str(source))
        monkeypatch.setattr(work_domain, "measure", artifacts.stream_artifact_file)
    root = tmp_path / "copies"
    expected = {"sha256": hashlib.sha256(neutral).hexdigest(), "size": len(neutral) + 1}
    with pytest.raises(inputs.InputSelectionError) as refusal:
        inputs.copy_selection([{"root": "active_workspace", "path": source.name, "source": str(source),
                                "_expected": expected}], root)
    assert refusal.value.code == "input_files_unavailable"
    assert [row["status"] for row in refusal.value.results] == ["changed"]
    assert not any(path.is_file() for path in root.rglob("*"))


def test_disagreeing_selected_identities_do_not_overwrite_each_other():
    from ouroboros.delegate_readonly_inputs import _agreed_input_identity

    neutral = b"A neutral selected note.\n"
    digest = hashlib.sha256(neutral).hexdigest()
    assert _agreed_input_identity({}) == {}
    assert _agreed_input_identity({}, {"sha256": digest}) == {"sha256": digest}
    assert _agreed_input_identity({"sha256": digest}, {"size": 0}) == {"sha256": digest, "size": 0}
    for key in ("sha256", "size"):
        for empty in (None, ""):
            with pytest.raises(ValueError, match=f"empty selected input identity field: {key}"):
                _agreed_input_identity({}, {key: empty})
    assert _agreed_input_identity({"sha256": digest}, {"sha256": digest, "size": len(neutral)}) == {
        "sha256": digest, "size": len(neutral),
    }
    with pytest.raises(ValueError, match="conflicting selected input identities"):
        _agreed_input_identity({"size": len(neutral)}, {"sha256": digest, "size": len(neutral) + 1})


# -- old calls are never gated ------------------------------------------------------------------------

def _writer(tmp_path, monkeypatch):
    """A real acting caller whose write root is a Git tree: its start provisions a private snapshot."""
    from tests._delegated_transport_shared import _delegating_ctx

    _payload_ctx(tmp_path, monkeypatch)  # the configured row and the data root
    ctx, engine = _ctx(tmp_path, monkeypatch)
    acting = _delegating_ctx(tmp_path, acting=True, task_id="t-writer")
    acting.drive_root = ctx.drive_root
    from ouroboros.task_results import write_task_result

    write_task_result(ctx.drive_root, "t-root", "running", root_task_id="t-root")  # its root exists before it delegates
    return acting, engine


def test_a_writable_start_refuses_only_a_nonempty_selection(tmp_path, monkeypatch):
    ctx, engine = _writer(tmp_path, monkeypatch)
    _drive(ctx).mkdir(parents=True, exist_ok=True)
    (_drive(ctx) / "input.txt").write_bytes(b"input\n")
    refused = _start(ctx, access="workspace_write", input_files=[{"root": "task_drive", "path": "input.txt"}])
    assert refused["reason"] == "input_files_readonly_only" and refused["definitely_unrun"] is True, refused
    assert refused["host_code"] == "TOOL_ARG_ERROR", refused
    assert engine.requests == [] and not _retained_home(ctx).exists()
    omitted, empty = _start(ctx, access="workspace_write"), _start(ctx, access="workspace_write", input_files=[])
    assert omitted["status"] == empty["status"] == "started", (omitted, empty)
    assert "input_files" not in omitted and empty["input_files"] == []
    assert [request["access"] for request in engine.requests] == ["workspace_write", "workspace_write"]
    assert "SELECTED INPUT FILES" not in engine.requests[1]["instructions"]


# -- evidence-only investigations: the other read-only shape ----------------------------------------------

def test_a_folderless_investigation_finds_the_selection_in_the_folder_its_copy_is_made_from(tmp_path, monkeypatch):
    from ouroboros import delegate_readonly_inputs as inputs
    from tests.test_investigation_start_roots import _consumer, _folderless

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    (scratch / "selected.md").write_bytes(b"selected\n")
    (scratch / "unrelated-archive.md").write_bytes(b"unrelated\n")

    def unexpected_lineage(*_args, **_kwargs):
        raise AssertionError("a selected investigation must not enumerate lineage")

    monkeypatch.setattr(inputs, "_lineage_copies", unexpected_lineage)
    monkeypatch.setattr(inputs, "_input_files", unexpected_lineage)
    result = start(input_files=[{"root": "task_drive", "path": "selected.md"}])
    assert result["status"] == "started", result
    [request] = engine.starts
    staged = pathlib.Path(request["scope"]["root"])
    assert request["execution"]["workspaceKind"] == "directory" and request["execution"]["scopePaths"] == ["."]
    [row] = result["input_files"]
    relative = pathlib.Path(row["local"]).relative_to(staged)
    assert relative.parts[:2] == ("inputs", "selected") and (staged / relative).read_bytes() == b"selected\n"
    manifest = json.loads((staged / "inputs.json").read_text(encoding="utf-8"))
    assert len(manifest) == 1 and manifest[0]["selected_path"] == "selected.md"
    assert f"{relative.as_posix()} in this folder" in request["instructions"]
    custody._CUSTODY.clear()


def test_a_git_investigation_keeps_its_copy_and_folder_and_names_the_retained_bytes(tmp_path, monkeypatch):
    from tests.test_investigation_start_roots import _consumer, _project

    _project_root, folder = _project(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", workspace=folder)
    _drive(ctx).mkdir(parents=True, exist_ok=True)
    (_drive(ctx) / "selected.md").write_bytes(b"selected\n")
    baseline = start()
    selected = start(input_files=[{"root": "task_drive", "path": "selected.md"}])
    assert baseline["status"] == selected["status"] == "started", (baseline, selected)
    plain, chosen = engine.starts
    assert plain["scope"] == chosen["scope"] and plain["mode"] == chosen["mode"] and plain["access"] == chosen["access"]
    assert plain["execution"].keys() == chosen["execution"].keys()
    [row] = selected["input_files"]
    assert row["carrier"] == "outside_scope_path" and row["local"] in chosen["instructions"]
    assert pathlib.Path(chosen["execution"]["workspaceRoot"]).name == folder.name
    assert pathlib.Path(chosen["execution"]["workspaceRoot"]) not in pathlib.Path(row["local"]).parents
    custody._CUSTODY.clear()


def test_a_model_cannot_name_the_hosts_private_prepared_rows(tmp_path, monkeypatch):
    """``_prepared_inputs`` copies without read checks, so it is reachable only from a saved task record."""
    from ouroboros.tools.registry import ToolRegistry

    ctx, engine = _ctx(tmp_path, monkeypatch)
    secret = tmp_path / "outside.txt"
    secret.write_bytes(b"not selected\n")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    forged = [{"root": "task_drive", "path": "x", "source": str(secret), "local": str(secret), "status": "prepared",
               "sha256": hashlib.sha256(b"not selected\n").hexdigest(), "size": 13}]
    text = registry.execute("delegate_start", {"subagent_id": "payload-session", "access": "readonly", "prompt": "Read.",
                                               "_prepared_inputs": forged})
    assert "TOOL_ARG_ERROR" in text and engine.requests == [], text


def test_a_long_unicode_name_keeps_its_whole_name_and_leaves_no_temporary(tmp_path, monkeypatch):
    ctx, engine = _ctx(tmp_path, monkeypatch)
    _drive(ctx).mkdir(parents=True)
    name = "отчёт" * 24 + ".md"  # 243 UTF-8 bytes: too long for a temporary sibling to keep whole
    (_drive(ctx) / name).write_bytes(b"long name\n")
    result = _start(ctx, input_files=[{"root": "task_drive", "path": name}])
    assert result["status"] == "started", result
    [row] = result["input_files"]
    assert pathlib.Path(row["local"]).name == name and pathlib.Path(row["local"]).read_bytes() == b"long name\n"
    assert name in engine.requests[0]["instructions"]
    assert not [path.name for path in pathlib.Path(row["local"]).parents[1].iterdir() if path.name.startswith(".")]


@pytest.mark.parametrize("points_outside", [False, True], ids=["inside-its-root", "outside-its-root"])
def test_a_selected_symlink_prepares_exactly_when_read_file_would_read_it(tmp_path, monkeypatch, points_outside):
    from ouroboros.tools.registry import ToolRegistry

    ctx, _engine = _ctx(tmp_path, monkeypatch)
    _drive(ctx).mkdir(parents=True)
    (_drive(ctx) / "real.txt").write_bytes(b"real bytes\n")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside bytes\n")
    (_drive(ctx) / "link.txt").symlink_to(outside if points_outside else _drive(ctx) / "real.txt")
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    read = registry.execute("read_file", {"root": "task_drive", "path": "link.txt"})
    readable = "bytes" in read and "⚠️" not in read
    result = _start(ctx, input_files=[{"root": "task_drive", "path": "link.txt"}])
    [row] = result["input_files"]
    assert (row["status"] == "prepared") is readable, (read, row)
    if readable:
        assert pathlib.Path(row["local"]).read_bytes() == pathlib.Path(row["source"]).read_bytes()


# -- #2593 R1: the Presence ceiling, the receiver's contract carriers, plan threads, the projected schema ------

def _presence(ctx, *grants, vcs=False, read_bindings=(), vcs_bindings=()):
    """A positive Presence ceiling on ``ctx``'s contract, as an admitted Presence turn carries it."""
    from ouroboros.presence_authority import (PresenceCapabilityCeiling, PresenceResourceGrant, PresenceToolGrant,
                                              presence_ceiling_payload)

    tools = ["delegate_start", "read_file"] + (["vcs_read"] if vcs else [])
    operations = ("read", "vcs") if vcs else ("read",)
    ceiling = PresenceCapabilityCeiling(
        skill_name="reader", skill_content_hash="a" * 64, profile_fingerprint="b" * 64, state_fingerprint="c" * 64,
        selection_fingerprint="d" * 64, model_slot="main", inline_max_rounds=5,
        tool_grants=tuple(PresenceToolGrant(name, {"read_file": read_bindings, "vcs_read": vcs_bindings}.get(name, ()))
                          for name in tools),
        resource_grants=tuple(PresenceResourceGrant(root, operations, prefix) for root, prefix in grants), digest="0" * 64)
    ctx.task_contract = {**(ctx.task_contract or {}), "capability_ceiling": presence_ceiling_payload(ceiling)}
    metadata = ctx.task_metadata if isinstance(getattr(ctx, "task_metadata", None), dict) else {}
    if metadata.get("task_contract"):  # attach_task_contract keeps the same contract on both carriers
        metadata["task_contract"] = {**metadata["task_contract"], "capability_ceiling": ctx.task_contract["capability_ceiling"]}


def test_a_presence_ceiling_admits_a_selection_exactly_as_it_admits_read_file(tmp_path, monkeypatch):
    from ouroboros.tools.core_file_tools import read_admission
    from ouroboros.tools.registry import ToolRegistry

    ctx, engine = _ctx(tmp_path, monkeypatch)
    selection = _sources(ctx)
    drive_file, repo_file = selection[0], selection[2]
    _presence(ctx, ("active_workspace", "."), ("system_repo", "."))  # repository reads only, no task drive
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    assert "PRESENCE_RESOURCE_BLOCKED" in registry.execute("read_file", drive_file)
    _root, _binding, denial = read_admission(ctx, **drive_file)
    assert denial.status == "blocked" and denial.code == "ACCESS_BLOCKED"
    assert "PRESENCE_RESOURCE_BLOCKED" in denial.text
    refused = _start(ctx, input_files=[repo_file, drive_file])
    assert refused["reason"] == "input_files_unavailable" and refused["definitely_unrun"] is True, refused
    assert [row["status"] for row in refused["input_files"]] == ["checked", "denied"]
    assert "PRESENCE_RESOURCE_BLOCKED" in refused["input_files"][1]["detail"]
    assert refused["input_files"][1]["detail"].startswith("PermissionError:"), refused
    assert engine.requests == [] and not _retained_home(ctx).exists()
    started = _start(ctx, input_files=[repo_file])  # the granted repository source still hands off
    assert started["status"] == "started", started
    [row] = started["input_files"]
    assert row["status"] == "prepared" and pathlib.Path(row["local"]).read_bytes() == b"repository copy\n"


def test_schedule_refuses_a_source_outside_the_presence_ceiling_before_queueing(tmp_path, monkeypatch):
    from ouroboros.tools import control

    ctx, selected, drive = _scheduler(tmp_path, monkeypatch, kind="api_model")
    (ctx.repo_dir / "notes.md").write_bytes(b"repository notes\n")
    _presence(ctx, ("active_workspace", "."), ("system_repo", "."))
    refused = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                     input_files=[{"root": "task_drive", "path": "brief.md"}])
    assert "input_files_unavailable" in refused and "PRESENCE_RESOURCE_BLOCKED" in refused, refused
    assert not [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
    assert not _retained_home(ctx).exists()


@pytest.mark.parametrize("projected_reader", ["caller", "scheduled-child"])
def test_selected_file_uses_the_actual_read_file_dispatch_root(tmp_path, monkeypatch, projected_reader):
    from ouroboros.tools import control
    from ouroboros.tools.registry import ToolRegistry

    home = tmp_path / "files"
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(home))
    workspace = home / "workspace"
    workspace.mkdir(parents=True)
    source = workspace / "sample.md"
    source.write_bytes(b"ordinary sample\n")
    selection = [{"root": "user_files", "path": str(source)}]
    if projected_reader == "caller":
        ctx, engine = _ctx(tmp_path, monkeypatch)
        ctx.workspace_root, ctx.workspace_mode = workspace, "external"
    else:
        ctx, selected, _ = _scheduler(tmp_path, monkeypatch, kind="api_model")
        options = {"subagent_id": selected, "objective": "Read", "expected_output": "Summary",
                   "workspace_root": str(workspace), "input_files": selection, "memory_mode": "empty"}
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    grants = (("user_files", "workspace/sample.md"),)
    _presence(ctx, *grants)
    if projected_reader == "caller":
        observed = registry.execute("read_file", selection[0])
        assert "PRESENCE_RESOURCE_BLOCKED" in observed, observed
        denied = _start(ctx, input_files=selection)
        assert denied["definitely_unrun"] and denied["input_files"][0]["status"] == "denied"
        assert "PRESENCE_RESOURCE_BLOCKED" in denied["input_files"][0]["detail"] and not engine.requests
    else:
        observed = registry.execute("read_file", selection[0])
        assert "ordinary sample" in observed and "PRESENCE_RESOURCE_BLOCKED" not in observed
        denied = control._schedule_task(ctx, **options)
        assert "PRESENCE_RESOURCE_BLOCKED" in denied and '"status": "denied"' in denied and not ctx.pending_events
    assert not _retained_home(ctx).exists()

    # A real direct start also needs read authority for its entire bound scope.
    _presence(ctx, *grants, ("active_workspace", "." if projected_reader == "caller" else "sample.md"))
    if projected_reader == "caller":
        allowed = _start(ctx, input_files=selection)
        assert allowed["status"] == "started", allowed
        row, = allowed["input_files"]
        assert row["root"] == "active_workspace"
    else:
        allowed = control._schedule_task(ctx, **options)
        event, = ctx.pending_events
        row, = event["prepared_input_files"]
        assert row["root"] == "user_files", allowed  # caller's address, not the recipient's policy root
    assert row["source"] == str(source) and pathlib.Path(row["local"]).read_bytes() == b"ordinary sample\n"


def test_the_childs_policy_binds_even_beside_a_metadata_contract(tmp_path, monkeypatch):
    """``protected_artifacts`` reads a nonempty metadata contract before ``task_contract``: both carry the policy."""
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs

    ctx, _selected, drive = _scheduler(tmp_path, monkeypatch)
    ctx.task_metadata["task_contract"] = {"source": "parent_delegation", "objective": "parent's own"}
    policy = {"protected_artifacts": [{"id": "brief", "role": "black_box_reference", "paths": [str(drive / "brief.md")]}]}
    with pytest.raises(InputSelectionError) as refused:
        schedule_selected_inputs(ctx, [{"root": "task_drive", "path": "brief.md"}], "c1", policy)
    assert [row["status"] for row in refused.value.results] == ["denied"]
    assert "RESOURCE_POLICY_BLOCKED" in refused.value.results[0]["detail"]
    assert ctx.task_metadata["task_contract"] == {"source": "parent_delegation", "objective": "parent's own"}
    assert not _retained_home(ctx).exists()


def test_a_scheduled_selection_refuses_typed_only_on_the_work_domains_not_started_proof(tmp_path, monkeypatch):
    """A work-domain copy of a scheduled ``input_files`` entry that meets the executor's marked
    ``process_not_started`` ``RuntimeError`` (``execution_domain._network_none``) refuses the selection typed, with
    the schedule-time staging removed; the same error without that proof reaches the caller as it is."""
    from ouroboros import work_domain
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs, start_inputs

    ctx, _selected, drive = _scheduler(tmp_path, monkeypatch)
    error = RuntimeError("requires Docker NetworkMode=none; nothing was started")
    calls = []

    def measure(origin, sink):
        calls.append(str(origin))
        raise error

    monkeypatch.setattr(work_domain, "is_work", lambda path: path == str(drive / "brief.md"))
    monkeypatch.setattr(work_domain, "measure", measure)
    entry = [{"root": "task_drive", "path": "brief.md"}]

    error.process_not_started = True
    with pytest.raises(InputSelectionError) as refused:
        schedule_selected_inputs(ctx, entry, "c1")
    assert refused.value.code == "input_files_unavailable"
    assert [(row["path"], row["status"]) for row in refused.value.results] == [("brief.md", "copy_failed")]
    assert "nothing was started" in refused.value.results[0]["detail"]
    assert not (_retained_home(ctx) / "scheduled-c1").exists()

    _, refusal = start_inputs(ctx, SimpleNamespace(access="readonly", investigation=False), "d" * 32, entry, None)
    direct = json.loads(refusal.text)
    assert direct["cause"] == "work_domain_not_started" and direct["definitely_unrun"]
    assert not (_retained_home(ctx) / ("d" * 32)).exists()

    error = RuntimeError("The work domain did not confirm the copy; it may have run there")
    with pytest.raises(RuntimeError) as raised:
        schedule_selected_inputs(ctx, entry, "c2")
    assert raised.value is error and calls == [str(drive / "brief.md")] * 3
    assert not (_retained_home(ctx) / "scheduled-c2").exists()


def test_an_empty_plan_continuation_restates_its_new_selection_outside_the_threads_folder(plan_setup):
    p = plan_setup
    p.snapshot["access"] = "readonly"
    p.ctx.workspace_root, p.ctx.task_constraint = "", {"mode": "local_readonly_subagent"}
    p.ctx.task_metadata = {**(p.ctx.task_metadata or {}), "resource_intent": {"kind": "explicit_none"}}
    p.engine.questions = {"parse": "found", "questions": []}
    first = p.start(mode="plan")
    assert first["status"] == "started", first
    [(_path, thread, _key)] = [call for call in p.engine.calls if call[0] == "/v2/threads"]
    folder = pathlib.Path(thread["scope"]["root"])  # the thread's folder, fixed at its creation
    scopes_before = set(folder.parent.iterdir())
    prior, _payload = p.finish(first["run_id"])
    drive = pathlib.Path(p.ctx.drive_root) / "task_drives" / p.ctx.task_id
    (drive / "second.md").write_bytes(b"second input\n")
    turn = p.start("", continue_from=prior.run_id, mode="plan", input_files=[{"root": "task_drive", "path": "second.md"}])
    assert turn["status"] == "started", turn
    path, request, _key = p.engine.calls[-1]
    assert path == f"/v2/threads/{prior.thread_id}/turns" and "scope" not in request, "the thread keeps its folder"
    assert set(folder.parent.iterdir()) == scopes_before, "a turn must not create an unused scope"
    [row] = turn["input_files"]
    assert row["carrier"] == "outside_scope_path" and folder not in pathlib.Path(row["local"]).parents
    assert pathlib.Path(row["local"]).read_bytes() == b"second input\n"
    assert "SELECTED INPUT FILES" in request["prompt"] and row["local"] in request["prompt"]
    assert "outside this run's folder" in request["prompt"] and "in this folder" not in request["prompt"]
    assert "ACCESS: The starting folder is a location, not a read boundary." in request["prompt"]


def _readonly_plan_thread(p, monkeypatch):
    """A folderless read-only plan made a thread on its first start's staged folder; recorded: staging, registration."""
    from ouroboros import delegate_readonly_inputs

    p.snapshot["access"] = "readonly"
    p.ctx.workspace_root, p.ctx.task_constraint = "", {"mode": "local_readonly_subagent"}
    p.ctx.task_metadata = {**(p.ctx.task_metadata or {}), "resource_intent": {"kind": "explicit_none"}}
    p.engine.questions = {"parse": "found", "questions": []}
    drive = pathlib.Path(p.ctx.drive_root) / "task_drives" / p.ctx.task_id
    drive.mkdir(parents=True, exist_ok=True)
    (drive / "lineage.bin").write_bytes(b"\x00lineage bytes\n" * 4096)
    staged, asked, real = [], [], delegate_readonly_inputs._lineage_copies
    monkeypatch.setattr(delegate_readonly_inputs, "_lineage_copies",
                        lambda ctx, root: staged.append(pathlib.Path(root)) or real(ctx, root))
    monkeypatch.setattr(type(p.engine), "find_project_id", lambda self, root: asked.append(str(root)) or "existing-project")
    first = p.start(mode="plan")
    assert first["status"] == "started", first
    [(_path, thread, _key)] = [call for call in p.engine.calls if call[0] == "/v2/threads"]
    prior, _payload = p.finish(first["run_id"])
    asked.clear()
    return prior, thread["scope"]["root"], drive / "delegated_readonly_inputs", staged, asked


@pytest.mark.parametrize("version", ["4.5.0", "5.1.0"], ids=["engine-registers-threads", "ephemeral-threads"])
def test_plan_turns_stage_nothing_and_keep_their_threads_folder_and_registration(plan_setup, monkeypatch, version):
    """A thread turn has no reader for a new automatic tree: the engine drops the turn's scope
    (``start_review_thread_turn``) and nothing else names one. So each turn stages nothing, says nothing of a scope
    of its own, and records and registers the folder the engine's thread record names (``repoRoot``): adopted where
    the engine registers threads, nothing registered where it does not; never the live scratch. Two empty turns in
    a row, each with its own selection: every turn's prompt still names its copy by absolute path."""
    p = plan_setup
    p.engine.engine_version = version
    prior, folder, container, staged, asked = _readonly_plan_thread(p, monkeypatch)
    drive = container.parent
    for number, name in enumerate(("second.md", "third.md"), 2):
        (drive / name).write_bytes(f"input for turn {number}\n".encode())
        turn = p.start("", continue_from=prior.run_id, mode="plan", input_files=[{"root": "task_drive", "path": name}])
        assert turn["status"] == "started", turn
        path, request, _key = p.engine.calls[-1]
        assert path == f"/v2/threads/{prior.thread_id}/turns" and "scope" not in request
        [row] = turn["input_files"]
        assert row["carrier"] == "outside_scope_path" and row["local"] in request["prompt"]
        assert pathlib.Path(row["local"]).read_bytes() == f"input for turn {number}\n".encode()
        assert staged == [pathlib.Path(folder)] and [item.name for item in container.iterdir()] == [pathlib.Path(folder).name]
        assert "READONLY INPUTS" not in request["instructions"] and "scratch scope" not in json.dumps(request)
        assert custody.invocation_record(p.root, turn["invocation_id"])["request"]["scope"]["root"] == folder == turn["root"]
        assert asked == ([] if version == "5.1.0" else [folder] * (number - 1))
        assert custody.replay(p.root)[turn["run_id"]].continuation_of == prior.run_id
        prior, _payload = p.finish(turn["run_id"])

    # With no new selection or unseen owner words, the turn is still empty;
    # no access paragraph, unused input tree or alternate registration appears.
    turn = p.start("", continue_from=prior.run_id, mode="plan")
    assert turn["status"] == "started" and "input_files" not in turn
    path, request, _key = p.engine.calls[-1]
    assert path == f"/v2/threads/{prior.thread_id}/turns" and "scope" not in request
    assert request["prompt"] == "" and "READONLY INPUTS" not in request["instructions"]
    assert staged == [pathlib.Path(folder)] and [item.name for item in container.iterdir()] == [pathlib.Path(folder).name]
    assert asked == ([] if version == "5.1.0" else [folder] * 3)
    assert custody.invocation_record(p.root, turn["invocation_id"])["request"]["scope"]["root"] == folder == turn["root"]


def test_a_folderless_turn_whose_thread_record_names_no_folder_is_refused_before_anything(plan_setup, monkeypatch):
    """No root stands in for an unknown one: not an empty folder, not the live scratch. The turn is refused typed and
    unrun before its selection is retained, anything is staged or registered, or a request row exists."""
    from ouroboros.artifacts import task_artifact_dir_path

    p = plan_setup
    prior, folder, container, staged, asked = _readonly_plan_thread(p, monkeypatch)
    (container.parent / "second.md").write_bytes(b"input for the refused turn\n")
    p.engine.threads[prior.thread_id]["thread"]["repoRoot"] = None  # the engine's record names no folder
    retained = task_artifact_dir_path(p.ctx.drive_root, p.ctx.task_id) / "source_handles" / "delegated_readonly_inputs"
    calls, kept = len(p.engine.calls), sorted(path.name for path in retained.iterdir()) if retained.is_dir() else []
    requested = len([row for row in custody._iter_rows(custody.event_log_path(p.root)) if row.get("type") == custody.START_REQUESTED])
    turn = p.start("", continue_from=prior.run_id, mode="plan", input_files=[{"root": "task_drive", "path": "second.md"}])
    assert (turn["status"], turn["reason"], turn["definitely_unrun"]) == ("refused", "readonly_inputs_unavailable", True)
    assert "names no folder (repoRoot)" in turn["detail"] and "input_files" not in turn
    assert len(p.engine.calls) == calls and asked == [] and staged == [pathlib.Path(folder)]
    assert [item.name for item in container.iterdir()] == [pathlib.Path(folder).name]
    assert (sorted(path.name for path in retained.iterdir()) if retained.is_dir() else []) == kept
    assert len([row for row in custody._iter_rows(custody.event_log_path(p.root))
                if row.get("type") == custody.START_REQUESTED]) == requested and not custody.pending_invocations(p.root)


@pytest.mark.parametrize(("kind", "fault"), [
    ("folderless", "scan"), ("folderless", "timeout"), ("folderless", "unsettled"),
    ("folderless", "not-started"), ("folderless", "not-started-mkdir"),
    ("bound", "timeout"), ("bound", "unsettled"), ("bound", "not-started"), ("bound", "not-started-mkdir"),
    ("plan", "timeout"), ("plan", "unsettled"), ("plan", "not-started"),
])
def test_managed_input_delivery_refusal_retains_readable_selection(tmp_path, monkeypatch, request, kind, fault):
    import subprocess
    import tarfile

    from ouroboros import delegate_readonly_inputs as inputs, work_domain, workspace_preflight
    from ouroboros.tools.registry import ToolRegistry

    if kind == "plan":
        p = request.getfixturevalue("plan_setup")
        prior, _, container, _, _ = _readonly_plan_thread(p, monkeypatch)
        ctx, calls = p.ctx, p.engine.calls
        def start(**kwargs):
            return p.start("", continue_from=prior.run_id, mode="plan", **kwargs)
    else:
        ctx, engine = _ctx(tmp_path, monkeypatch, folderless=kind == "folderless")
        calls, container = engine.requests, _drive(ctx) / inputs.CONTAINER
        def start(**kwargs):
            return _start(ctx, **kwargs)

    body = b"retained bytes\r\n"
    (_drive(ctx) / "brief.txt").parent.mkdir(parents=True, exist_ok=True)
    (_drive(ctx) / "brief.txt").write_bytes(body)
    invocation = "c" * 32
    manifest = _retained_home(ctx) / invocation / "inputs.json"
    before = list(calls)
    scope = container / invocation
    delivery, walk = inputs._work_delivery, os.walk
    seen = []

    def refuse_before_spawn():
        # Model the marked RuntimeError from execution_domain._network_none.
        refused = RuntimeError("requires Docker NetworkMode=none; nothing was started")
        refused.process_not_started = True
        raise refused

    def allocate_work_copy(*_args):
        if fault == "not-started-mkdir":
            seen.append("mkdir")
            assert manifest.is_file()
            refuse_before_spawn()
        return tmp_path / "work-copy"

    def broken_walk(path, *args, onerror=None, **kwargs):
        if pathlib.Path(path).resolve() != scope.resolve():
            yield from walk(path, *args, onerror=onerror, **kwargs)
            return
        seen.append("scan")
        assert manifest.is_file() and (scope / "inputs.json").is_file()
        yield str(scope), ["inputs"], ["inputs.json"]
        # Model os.walk's default of silently omitting an unreadable directory.
        if onerror is not None:
            onerror(PermissionError("failed to scan staged inputs"))

    def broken_transfer(argv, *, stdin, **_kwargs):
        seen.append("transfer")
        if fault in {"scan", "not-started-mkdir"}:
            pytest.fail("an incomplete scope must not reach transfer")
        assert manifest.is_file()
        if fault == "not-started":
            refuse_before_spawn()
        with tarfile.open(fileobj=stdin) as archive:
            [row] = json.load(archive.extractfile("inputs.json"))
            assert archive.extractfile(row["local"]).read() == body
        if fault == "timeout":
            exc = subprocess.TimeoutExpired(argv, 12)
            exc.tree_ended = True
            raise exc
        result = subprocess.CompletedProcess(argv, 1, b"", b"incomplete work-domain write")
        result.backend_settled = False
        return result

    def managed_delivery(*args):
        # Exercise the real staging and tar transfer caller, not the platform launcher or scratch allocator.
        with monkeypatch.context() as m:
            m.setattr(work_domain, "managed", lambda: True)
            m.setattr(work_domain, "container_path", str)
            m.setattr(work_domain, "run_in_work", broken_transfer)
            m.setattr(workspace_preflight, "_owned_directory", lambda *_: tmp_path / "scratch-owner")
            m.setattr(workspace_preflight, "_session_scratch", allocate_work_copy)
            m.setattr(workspace_preflight, "_note_open_scratch", lambda *_: None)
            if fault == "scan":
                m.setattr(os, "walk", broken_walk)
            return delivery(*args)

    monkeypatch.setattr(custody, "new_invocation_id", lambda: invocation)
    monkeypatch.setattr(inputs, "_work_delivery", managed_delivery)
    result = start(input_files=[{"root": "task_drive", "path": "brief.txt"}])

    assert (result["status"], result["reason"], result["definitely_unrun"]) == (
        "refused", "readonly_inputs_unavailable", True), result
    assert f"read_file(path={json.dumps(str(manifest))})" in result["detail"]
    failed_folder = kind == "folderless" and fault == "not-started-mkdir"
    flag, other = ("workspace_unprepared", "inputs_unprepared") if failed_folder else (
        "inputs_unprepared", "workspace_unprepared")
    assert result[flag] is True and other not in result and "input_files" not in result
    assert result.get("cause") == {"unsettled": "work_domain_unsettled", "not-started": "work_domain_not_started",
                                   "not-started-mkdir": "work_domain_not_started"}.get(fault)
    assert seen == [{"scan": "scan", "not-started-mkdir": "mkdir"}.get(fault, "transfer")]
    assert {"scan": "failed to scan", "timeout": "timed out", "unsettled": "effect may have happened",
            "not-started": "NetworkMode=none", "not-started-mkdir": "NetworkMode=none"}[fault] in result["detail"]
    assert calls == before and not scope.exists()
    assert custody.invocation_record(ctx.drive_root, invocation) is None and not custody.pending_invocations(ctx.drive_root)
    [row] = json.loads(manifest.read_bytes())
    assert (manifest.parent / row["local"]).read_bytes() == body
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    assert hashlib.sha256(body).hexdigest() in registry.execute("read_file", {"path": str(manifest)})


@pytest.mark.parametrize("proof", [None, False, 1], ids=["unmarked", "marked-otherwise", "truthy-not-true"])
def test_only_the_executors_not_started_proof_refuses_a_start(tmp_path, monkeypatch, proof):
    """A ``RuntimeError`` refuses the start as never run only by the executor's own ``process_not_started`` proof: one
    that says a command may have run, or carries nothing, reaches the caller as it is."""
    from ouroboros import delegate_readonly_inputs as inputs

    ctx, _ = _ctx(tmp_path, monkeypatch, folderless=True)
    (_drive(ctx) / "brief.txt").parent.mkdir(parents=True, exist_ok=True)
    (_drive(ctx) / "brief.txt").write_bytes(b"kept\n")
    error = RuntimeError("The work domain did not confirm staging; it may have run there")
    if proof is not None:
        error.process_not_started = proof

    def unconfirmed(*_args):
        raise error

    monkeypatch.setattr(inputs, "_work_delivery", unconfirmed)
    with pytest.raises(RuntimeError) as raised:
        inputs.start_inputs(ctx, SimpleNamespace(access="readonly", investigation=False), "c" * 32,
                            [{"root": "task_drive", "path": "brief.txt"}], None)
    assert raised.value is error


@pytest.mark.parametrize("prompt", ["", "answers"])
def test_a_plan_turn_carries_the_map_and_a_fresh_start_is_unchanged(prompt):
    from ouroboros import delegate_continuation as continuation

    plan = continuation.ContinuationStart(facts={"thread_id": "t", "continuation_of": "r"}, prompt=prompt)
    expected = f"{prompt}\n\nSELECTED" if prompt else "SELECTED"
    assert continuation.with_run_binding(plan, None, "x", "/r", "SELECTED").prompt == expected
    assert continuation.with_run_binding(plan, None, "x", "/r") is plan
    assert continuation.with_run_binding(continuation.NO_CONTINUATION, None, "x", "/r", "SELECTED") \
        is continuation.NO_CONTINUATION


def test_a_plan_turn_restates_its_access_only_beside_what_it_owes():
    """A plan-thread turn owing my human's unseen rows, a selection note or a promotion carries this turn's typed
    access with them, the rows kept whole; a turn owing none is returned untouched even with a real authority."""
    from ouroboros import delegate_continuation as continuation
    from ouroboros.delegate_start_instructions import access_instruction

    readonly = SimpleNamespace(access="readonly", investigation=False)
    access = access_instruction("readonly").strip()
    words = "MY HUMAN'S WORDS FOR THIS WORK\nGo on with the plan."
    plan = continuation.ContinuationStart(facts={"thread_id": "t", "continuation_of": "r"}, prompt="answers")
    assert continuation.with_run_binding(plan, readonly, "x", "/r") is plan
    owed = continuation.with_run_binding(plan._replace(words=words), readonly, "x", "/r").prompt
    assert owed == f"answers\n\n{words}\n\n{access}" and access.startswith("ACCESS: The starting folder is a location")
    assert continuation.with_run_binding(plan, readonly, "x", "/r", "SELECTED").prompt == f"answers\n\n{access}\n\nSELECTED"
    promoted = plan._replace(facts={**plan.facts, "promotion": {"to_access": "workspace_write"}})
    writing = continuation.with_run_binding(promoted, SimpleNamespace(access="workspace_write", investigation=False),
                                            "<run binding sentinel>", "/r").prompt
    assert writing == "answers\n\n" + access_instruction("workspace_write").strip()  # no binding invented


@pytest.mark.parametrize("profile", [{}, {"mode": "local_readonly_subagent"}], ids=["full", "readonly"])
def test_the_projected_schedule_schema_types_each_entry_as_the_handler_does(tmp_path, profile):
    from jsonschema import Draft202012Validator

    from ouroboros.delegate_git_range import STAGED_INDEX
    from ouroboros.delegate_readonly_inputs import InputSelectionError, selection_entries
    from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.task_constraint = profile
    schema = next(tool for tool in registry.schemas() if tool["function"]["name"] == "schedule_subagent")
    catalog = project_function_tools_to_openai_custom([schema])
    wire = catalog.wire_tools()[0]["custom"]["description"]
    projected = json.loads(wire.rpartition("Input must be one JSON object matching this schema: ")[2])
    validator = Draft202012Validator(projected)
    base = {"subagent_id": "x", "objective": "o", "expected_output": "e"}
    ranged = {"git_range": {"base": "v1", "head": "HEAD", "repository": "nested", "path": "src"}}
    for bad in ([{}], [{"path": "a.md", "extra": 1}], ["a.md"], [{**ranged, "path": "other"}],
                [{"git_range": {"head": "HEAD"}}], [{"git_range": {**ranged["git_range"], "flags": "--stat"}}],
                [{"git_range": {"base": "", "head": "HEAD"}}], [{"git_range": {"base": "v1", "head": ""}}]):
        assert list(validator.iter_errors({**base, "input_files": bad})), bad
        with pytest.raises(InputSelectionError):
            selection_entries(bad)
    # An unlisted root fails the wire schema; the handler refuses it per entry (unsupported_root, above).
    assert list(validator.iter_errors({**base, "input_files": [{"path": "a.md", "root": "skill_payload"}]}))
    for good in ([{"path": "a.md"}], [{"root": "task_drive", "path": "a.md"}], [ranged],
                 [{"git_range": {**ranged["git_range"], "base": STAGED_INDEX}}],
                 [{"git_range": {**ranged["git_range"], "head": STAGED_INDEX}}],
                 [{"git_range": {**ranged["git_range"], "repository": "", "path": ""}}], []):
        assert not list(validator.iter_errors({**base, "input_files": good})), good
        assert selection_entries(good) is not None


def test_exact_start_marks_input_file_refusals_without_changing_other_selectors(tmp_path, monkeypatch):
    from ouroboros import delegate_git_range

    ctx, engine = _ctx(tmp_path, monkeypatch)
    _drive(ctx).mkdir(parents=True)
    monkeypatch.setattr(delegate_git_range, "range_binding", lambda *_a: pytest.fail("Git ran during preflight"))
    missing = _start(ctx, input_files=[{"root": "task_drive", "path": "absent.md"},
                                       {"git_range": {"base": "unknown-local-rev", "head": "HEAD"}}])
    assert missing["reason"] == "input_files_unavailable" and missing["definitely_unrun"] is True, missing
    assert [row["status"] for row in missing["input_files"]] == ["missing", "deferred"]
    assert not missing.get("engine_discovery_completed") and not _retained_home(ctx).exists()
    conflict = _start(ctx, retry_of="pending-1", input_files=[])
    assert conflict["reason"] == "retry_selector_conflict" and "definitely_unrun" not in conflict, conflict
    assert engine.requests == []


def test_the_content_address_is_short_and_never_overwrites_other_bytes(tmp_path):
    from ouroboros.delegate_readonly_inputs import ADDRESS_HEX, InputSelectionError, copy_selection

    source = tmp_path / "brief.md"
    source.write_bytes(b"selected bytes\n")
    digest = hashlib.sha256(b"selected bytes\n").hexdigest()
    row = {"root": "task_drive", "path": "brief.md", "source": str(source)}
    [first] = copy_selection([row], tmp_path / "a")
    local = pathlib.Path(first["local"])
    assert local.parent.name == digest[:ADDRESS_HEX] and first["sha256"] == digest
    # 48 characters shorter than the whole digest: Windows' 260-character limit keeps more of a long name.
    assert len(str(local)) == len(str(tmp_path / "a" / "inputs" / "selected" / digest / "brief.md")) - 48
    [again] = copy_selection([row], tmp_path / "a")  # the same bytes at the same address stay
    assert again["local"] == first["local"] and local.read_bytes() == b"selected bytes\n"
    local.write_bytes(b"other bytes\n")  # a colliding or planted occupant is refused, never replaced
    with pytest.raises(InputSelectionError) as refused:
        copy_selection([row], tmp_path / "a")
    assert refused.value.results[0]["status"] == "copy_failed" and "other bytes" in refused.value.results[0]["detail"]
    assert local.read_bytes() == b"other bytes\n"
    assert not [path.name for path in local.parent.iterdir() if path.name.startswith(".")]


def _range_fixture(repo, *, large=False, unchanged=(), padded=False):
    """Two unrelated local commits. Plumbing constructs byte-named entries even on a UTF-8-only filesystem."""
    import os
    import subprocess

    repo.mkdir(parents=True, exist_ok=True)

    def git(*args, data=b""):
        return subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.org", *args],
                              cwd=repo, input=data, stdout=subprocess.PIPE, check=True).stdout.strip().decode("ascii")

    def tree(rows):
        data = b"".join(mode + b" " + oid.encode() + b"\t" + name + b"\0" for mode, oid, name in rows)
        return git("mktree", "-z", data=data)

    git("init", "-q")
    old = git("hash-object", "-w", "--stdin", data=b"old\n")
    stable = [(b"100644 blob", old, name) for name in unchanged]
    archive = tree([(b"100644 blob", old, b"notes.md")])
    before = tree([(b"100644 blob", old, b"readme[1]"), (b"100644 blob", old, b"removed"),
                   (b"040000 tree", archive, b"archive"), *stable])
    base = git("commit-tree", before, "-m", "private base message")
    git("update-ref", "refs/heads/before", base)
    new = git("hash-object", "-w", "--stdin", data=b"new \xff\n")
    binary = git("hash-object", "-w", "--stdin", data=b"\x00\xff\x02")
    rows = [(b"100755 blob", new, b"readme[1]"), (b"100644 blob", binary, b"image"),
            (b"160000 commit", base, b"linked"), (b"100644 blob", old, b"readme1"), *stable]
    if os.name == "posix":
        rows.extend((b"100644 blob", old, name) for name in (b"byte-\xff", b"padded-name "))
    if padded and os.name != "posix":  # the POSIX rows above already hold it; plumbing writes it on Windows too
        rows.append((b"100644 blob", old, b"padded-name "))
    if large:
        blob = git("hash-object", "-w", "--stdin", data=b"long line for the complete patch\n" * 40000)
        rows.append((b"100644 blob", blob, b"large"))
    after = tree(rows)
    head = git("commit-tree", after, "-m", "private head message")
    git("update-ref", "refs/heads/after", head)
    git("config", "diff.ignoreSubmodules", "all")
    git("config", "diff.external", "nonexistent-fixture-diff")
    return {"base": base, "head": head}, {"base": before, "head": after}


def _expected_range(repo, commits, path=""):
    import subprocess

    return subprocess.check_output([  # a name as it is written, for the helper who reads the patch
        "git", "-c", "core.quotePath=false", "diff", "--binary", "--full-index", "--no-color", "--no-ext-diff", "--no-textconv",
        "--no-renames", "--src-prefix=a/", "--dst-prefix=b/", "--ignore-submodules=none", "--submodule=short",
        commits["base"], commits["head"], "--", *([f":(literal){path}"] if path else [])], cwd=repo)


def _git_fixture(repo, *args, data=None):
    import subprocess

    return subprocess.check_output(["git", *args], cwd=repo, input=data)


def _unescape_range(text):
    import re

    return re.sub(rb"\\\\|\\x([0-9a-f]{2})", lambda m: bytes.fromhex(m[1].decode()) if m[1] else b"\\", text.encode())


def test_a_scheduled_childs_reader_metadata_is_what_dispatch_gives_the_child(tmp_path, monkeypatch):
    """The recipient's reader answers for the metadata the child will actually run with
    (``supervisor.task_dispatch``): tree origin and Presence binding authority, never a speaker's event or
    a parent's own handoff. A benign permitted file still reads through it."""
    from ouroboros.consciousness_authority import consciousness_origin_metadata
    from ouroboros.delegate_readonly_inputs import receiving_reader, schedule_selected_inputs
    from ouroboros.dialogue_provenance import presence_binding_authority_metadata
    from supervisor.task_dispatch import build_scheduled_task_payload

    ctx, _selected, drive = _scheduler(tmp_path, monkeypatch, kind="api_model")
    ctx.task_metadata = {
        "root_task_id": "t-parent", "initiator": "consciousness", "usage_category": "consciousness",
        "consciousness_cause": "own_clock", "focus": {"label": "watch"},
        "presence": {"binding_id": "binding-1", "event": {"text": "the speaker's own words"}},
        "prepared_input_files": [{"local": "parent-handoff"}], "held_owner_messages": ["private"], "tool_profile": "x"}
    reader = receiving_reader(ctx, child_task_id="c1", child_drive=tmp_path / "child-drive")
    canonical = build_scheduled_task_payload({
        "tid": "c1", "parent_id": "t-parent", "root_task_id": "t-parent", "delegation_role": "subagent",
        "origin_metadata": consciousness_origin_metadata({**ctx.task_metadata, "task_id": "t-parent"}),
        **presence_binding_authority_metadata(ctx.task_metadata)})["metadata"]
    seen = reader.task_metadata
    for key in ("initiator", "usage_category", "consciousness_cause", "focus", "work_kind", "root_task_id",
                "parent_task_id", "presence_binding_authority"):
        assert seen[key] == canonical[key], key
    assert seen["presence_binding_authority"] == {"binding_id": "binding-1"}
    for key in ("presence", "prepared_input_files", "held_owner_messages", "tool_profile"):
        assert key not in seen, key
    [row] = schedule_selected_inputs(ctx, [{"root": "task_drive", "path": "brief.md"}], "c1")
    assert pathlib.Path(row["local"]).read_bytes() == b"parent brief\n"
    assert drive.exists()


@pytest.mark.parametrize("static, admitted", [("", True), ("native", False)], ids=["inert-empty", "real-selector"])
def test_a_static_bucket_binding_is_inert_only_while_empty(tmp_path, monkeypatch, static, admitted):
    """An ordinary root's read_file binding may fix ``bucket`` to its empty default without refusing a whole-file
    selection; a nonempty selector (or any other fixed operand) still changes what is read and refuses."""
    from ouroboros.presence_authority import PresenceArgumentBinding

    ctx, engine = _ctx(tmp_path, monkeypatch)
    selection = _sources(ctx)
    _presence(ctx, ("active_workspace", "."), ("system_repo", "."), ("task_drive", "."), read_bindings=(PresenceArgumentBinding(("bucket",), "static", static_value=static),))
    result = _start(ctx, input_files=[selection[0]])
    if admitted:
        assert result["status"] == "started", result
        [row] = result["input_files"]
        assert row["status"] == "prepared" and pathlib.Path(row["local"]).is_file()
    else:
        assert result["definitely_unrun"] is True and "PRESENCE_RESOURCE_BLOCKED" in json.dumps(result), result
        assert engine.requests == []


def test_posix_historic_names_without_a_windows_spelling_are_recognized_on_every_host(monkeypatch):
    """A legitimate POSIX name that ends in a space (or a dot, or is reserved) has no Windows directory entry;
    an ordinary name and bracketed names do."""
    import types

    from ouroboros import delegate_git_range

    assert [delegate_git_range._unsafe_win_part(part) for part in
            ("padded-name ", "dotted.", "CON", "a:b", "readme[1]", "ordinary-name.md")] == [
        True, True, True, True, False, False]
    monkeypatch.setattr(delegate_git_range, "os", types.SimpleNamespace(name="nt"))
    assert delegate_git_range._relative_entry("dir/ordinary-name.md").as_posix() == "dir/ordinary-name.md"
    for name in ("padded-name ", "dir /file"):
        with pytest.raises(ValueError, match="no unambiguous Windows spelling"):
            delegate_git_range._relative_entry(name)
    monkeypatch.setattr(delegate_git_range, "os", types.SimpleNamespace(name="posix"))
    assert delegate_git_range._relative_entry("padded-name ").as_posix() == "padded-name "


@pytest.mark.skipif(os.name != "nt", reason="the range refuses a POSIX-only historic name only on Windows")
def test_windows_refuses_a_range_holding_a_posix_name_with_a_trailing_space_and_keeps_ordinary_ones(tmp_path, monkeypatch):
    ctx, engine = _ctx(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "nested"
    _range_fixture(repo, padded=True)
    spec = {"repository": "nested", "base": "before", "head": "after"}
    refused = _start(ctx, input_files=[{"git_range": spec}])
    assert refused["definitely_unrun"] is True and "no unambiguous Windows spelling" in json.dumps(refused), refused
    assert engine.requests == []
    ordinary = _start(ctx, input_files=[{"git_range": {**spec, "path": "readme1"}}])
    assert ordinary["status"] == "started", ordinary


def test_direct_range_delivers_the_complete_two_tree_patch_and_byte_paths(tmp_path, monkeypatch):
    import base64
    import os
    from ouroboros.tools import vcs_read

    ctx, engine = _ctx(tmp_path, monkeypatch)
    repo = ctx.repo_dir / ("nested" if os.name == "nt" else "nested ")
    commits, trees = _range_fixture(repo, large=True)
    (repo / "readme[1]").write_bytes(b"uncommitted contents\n")
    commands = []
    git_command = vcs_read._read_git_command

    def observe(args):
        command, environment = git_command(args)
        assert environment["GIT_NO_REPLACE_OBJECTS"] == environment["GIT_NO_LAZY_FETCH"] == "1"
        assert environment["GIT_ALLOW_PROTOCOL"] == ""
        commands.append(args)
        return command, environment

    monkeypatch.setattr(vcs_read, "_read_git_command", observe)
    result = _start(ctx, input_files=[{"git_range": {"repository": repo.name, "base": "before", "head": "after"}}])
    assert result["status"] == "started", result
    # Each revision is observed once as written, with core.warnAmbiguousRefs forced on so Git itself
    # reports an ambiguous short ref; unrelated diagnostics never block a commit. Only the ids named are typed.
    looked = [args for args in commands if args[-1] in {"before", "after"}]
    assert [args[-1] for args in looked] == ["before", "after"]
    assert all("core.warnAmbiguousRefs=true" in args for args in looked)
    assert [args[-1] for args in commands if args[-1].endswith("^{commit}")] == [
        f"{commits['base']}^{{commit}}", f"{commits['head']}^{{commit}}"]
    diffs = [args for args in commands if args[0] == "diff-tree"]
    assert len(diffs) == 2 and all({"--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=none",
                                    "--submodule=short"} <= set(args) for args in diffs)
    rows = result["input_files"]
    files = {row["path"]: pathlib.Path(row["local"]) for row in rows}
    manifest = json.loads(files["range.json"].read_bytes())
    raw = files["range.patch"].read_bytes()
    assert manifest["repository"] == str(repo) and manifest["trees"] == trees and manifest["commits"] == commits
    assert len(raw) > 1024 * 1024 and raw == _expected_range(repo, commits)
    assert b"GIT binary patch" in raw and b"Subproject commit" in raw and b"old mode 100644" in raw
    assert b"private base message" not in raw and b"private head message" not in raw
    view = manifest["patch"]["text_view"]
    assert view["encoding"] == "utf8-byte-escapes-v1" and _unescape_range(files[view["name"]].read_text(encoding="utf-8")) == raw
    assert manifest["patch"]["size"] == len(raw) and manifest["patch"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert {"path": "removed", "status": "D"} in manifest["changes"]
    assert {"path": "archive/notes.md", "status": "D"} in manifest["changes"]
    if os.name == "posix":
        assert {"path_base64": base64.b64encode(b"byte-\xff").decode(), "status": "A"} in manifest["changes"]
        assert {"path": "padded-name ", "status": "A"} in manifest["changes"]
    request, = engine.requests
    assert request["scope"]["root"] == str(ctx.repo_dir) and all(str(p) in request["instructions"] for p in files.values())
    assert str(repo) in request["instructions"] and commits["base"] in request["instructions"]


def test_a_range_names_its_commits_by_an_ordinary_message_search_and_refuses_a_non_commit(tmp_path, monkeypatch):
    from ouroboros.tools import vcs_read

    ctx, _engine = _ctx(tmp_path, monkeypatch)
    commits, trees = _range_fixture(ctx.repo_dir / "nested")
    looked = []
    capture = vcs_read._capture_read_git
    monkeypatch.setattr(vcs_read, "_capture_read_git", lambda path, args: looked.append(args[-1]) or capture(path, args))
    spec = {"repository": "nested", "base": ":/private base message", "head": ":/private head message"}
    started = _start(ctx, input_files=[{"git_range": spec}])
    assert started["status"] == "started", started
    manifest = json.loads(next(pathlib.Path(row["local"]) for row in started["input_files"]
                               if row["path"] == "range.json").read_bytes())
    assert manifest["commits"] == commits
    # Each search is read once as written, then only the full id it named is typed: no peel joins user text.
    assert [name for name in looked if name.startswith(":/") or name.endswith("^{commit}")] == [
        spec["base"], f"{commits['base']}^{{commit}}", spec["head"], f"{commits['head']}^{{commit}}"]
    looked.clear()
    same = _start(ctx, input_files=[{"git_range": {**spec, "base": spec["head"]}}])  # one spelling: one observation
    assert same["status"] == "started" and looked.count(spec["head"]) == 1, same
    for noncommit in ("after^{tree}", trees["head"], "before:archive"):
        refused = _start(ctx, input_files=[{"git_range": {**spec, "base": "before", "head": noncommit}}])
        assert refused["reason"] == "input_files_unavailable" and refused["definitely_unrun"] is True, refused
        assert f"head={noncommit!r} did not resolve to a commit" in json.dumps(refused)


@pytest.mark.parametrize("reverse", [False, True], ids=["commit-to-index", "index-to-commit"])
def test_staged_range_freezes_exact_binary_and_text_from_the_index_without_touching_it(tmp_path, monkeypatch, reverse):
    import subprocess

    ctx, engine = _ctx(tmp_path, monkeypatch)
    # A colon exercises Git's quoting of the alternate object directory on POSIX.
    repo = ctx.repo_dir / ("nested : staged" if os.pathsep == ":" else "nested staged")
    commits, _ = _range_fixture(repo)
    _git_fixture(repo, "update-ref", "refs/heads/staged", commits["base"])
    _git_fixture(repo, "symbolic-ref", "HEAD", "refs/heads/staged")
    _git_fixture(repo, "read-tree", commits["head"])
    (repo / "added.txt").write_bytes(b"staged text\n")
    _git_fixture(repo, "add", "--", "added.txt")
    (repo / "added.txt").write_bytes(b"unstaged rewrite\n")
    (repo / "intent.txt").write_bytes(b"intent only\n")
    _git_fixture(repo, "add", "-N", "--", "intent.txt")
    (repo / "loose.txt").write_bytes(b"untracked\n")
    admin = repo / ".git"
    index, head = ((admin / file).read_bytes() for file in ("index", "HEAD"))
    lock = admin / "index.lock"
    lock.write_bytes(b"fixture lock\n")
    commit_side, staged_side = ("head", "base") if reverse else ("base", "head")
    spec = {"repository": repo.name, commit_side: "staged", staged_side: "[staged]"}
    result = _start(ctx, input_files=[{"git_range": spec}])
    assert result["status"] == "started", result
    assert (admin / "index").read_bytes() == index and (admin / "HEAD").read_bytes() == head
    assert lock.read_bytes() == b"fixture lock\n"

    rows = result["input_files"]
    files = {row["path"]: pathlib.Path(row["local"]) for row in rows}
    manifest = json.loads(files["range.json"].read_bytes())
    actual = manifest["trees"][staged_side]
    assert manifest["commits"] == {commit_side: commits["base"], staged_side: None}
    assert manifest["kinds"] == {commit_side: "commit", staged_side: "staged_index"}
    assert all(row["git_range"] == {commit_side: commits["base"], staged_side: actual,
                                   "path": "", "kinds": manifest["kinds"]} for row in rows)
    # A unique uncommitted tree was built in scratch, not installed into the source object database.
    assert subprocess.run(["git", "cat-file", "-e", actual], cwd=repo).returncode != 0
    lock.unlink()
    assert _git_fixture(repo, "write-tree").strip().decode() == actual
    raw = files["range.patch"].read_bytes()
    assert raw == _expected_range(repo, {commit_side: commits["base"], staged_side: actual})
    assert b"GIT binary patch" in raw and b"staged text\n" in raw
    assert b"unstaged rewrite" not in raw and b"untracked" not in raw and b"intent.txt" not in raw
    assert {"path": "removed", "status": "A" if reverse else "D"} in manifest["changes"]
    view = manifest["patch"]["text_view"]
    assert _unescape_range(files[view["name"]].read_text(encoding="utf-8")) == raw
    assert manifest["patch"]["sha256"] == hashlib.sha256(raw).hexdigest()
    request, = engine.requests
    assert f"staged index {actual}" in request["instructions"]
    assert request["scope"]["root"] == str(ctx.repo_dir)


@pytest.mark.parametrize("layout", ["split", "sparse"])
def test_staged_range_uses_the_linked_worktrees_own_split_or_sparse_index(tmp_path, monkeypatch, layout):
    ctx, _ = _ctx(tmp_path, monkeypatch)
    origin, repo = ctx.repo_dir / "origin", ctx.repo_dir / "linked"
    commits, _ = _range_fixture(origin)
    _git_fixture(origin, "read-tree", commits["head"])
    _git_fixture(origin, "worktree", "add", "--detach", str(repo), commits["base"])
    if layout == "sparse":
        _git_fixture(repo, "sparse-checkout", "init", "--cone", "--sparse-index")
        assert not (repo / "archive").exists()
        assert b"040000 " in _git_fixture(repo, "ls-files", "--stage", "--sparse")
    (repo / "edit.txt").write_bytes(b"the linked copy only\n")
    _git_fixture(repo, "add", "--", "edit.txt")
    if layout == "split":
        _git_fixture(repo, "config", "core.splitIndex", "true")
        _git_fixture(repo, "update-index", "--split-index")
        assert _git_fixture(repo, "rev-parse", "--shared-index-path").strip()
    index = repo / os.fsdecode(_git_fixture(repo, "rev-parse", "--git-path", "index").rstrip(b"\r\n"))
    shared = {p: p.read_bytes() for folder in {index.parent, origin / ".git"} for p in folder.glob("sharedindex.*")}
    before = index.read_bytes(), (origin / ".git" / "index").read_bytes()
    result = _start(ctx, input_files=[{"git_range": {"repository": "linked", "base": "HEAD", "head": "[staged]"}}])
    assert result["status"] == "started", result
    assert (index.read_bytes(), (origin / ".git" / "index").read_bytes()) == before
    assert {p: p.read_bytes() for folder in {index.parent, origin / ".git"}
            for p in folder.glob("sharedindex.*")} == shared
    files = {row["path"]: pathlib.Path(row["local"]) for row in result["input_files"]}
    manifest = json.loads(files["range.json"].read_bytes())
    assert manifest["changes"] == [{"status": "A", "path": "edit.txt"}]
    assert manifest["trees"]["head"] == _git_fixture(repo, "write-tree").strip().decode()
    assert b"the linked copy only" in files["range.patch"].read_bytes()


@pytest.mark.parametrize("fault", ["missing", "corrupt", "unmerged"])
def test_unavailable_staged_index_refuses_without_retention_or_send(tmp_path, monkeypatch, fault):
    ctx, engine = _ctx(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "nested"
    commits, _trees = _range_fixture(repo)
    index = repo / ".git" / "index"
    spec = {"repository": "nested", "base": "before", "head": "[staged]"}
    if fault == "corrupt":
        index.write_bytes(b"not an index\n")
    elif fault == "unmerged":
        _git_fixture(repo, "read-tree", commits["head"])
        conflict = "archive/conflicted-fixture.txt"
        blob = _git_fixture(repo, "hash-object", "-w", "--stdin", data=b"synthetic sibling\n").strip().decode("ascii")
        _git_fixture(repo, "update-index", "-z", "--index-info", data=f"100644 {blob} 1\t{conflict}\0".encode("ascii"))
        assert f"{blob} 1\t{conflict}" in _git_fixture(repo, "ls-files", "--unmerged").decode("ascii")
        ctx.task_contract = {"resource_policy": {"protected_artifacts": [
            {"id": "sibling", "role": "black_box_reference", "paths": [str(repo / conflict)]}]}}
        spec["path"] = "readme[1]"  # the whole index is invalid, but this scope cannot name its sibling
    original = index.read_bytes() if index.exists() else None
    result = _start(ctx, input_files=[{"git_range": spec}])
    assert result["reason"] == "input_files_unavailable" and result["definitely_unrun"], result
    [failure] = result["input_files"]
    assert failure["status"] == "denied" and not engine.requests
    if fault == "unmerged":
        assert "staged write-tree failed" in failure["detail"] and "fully merged" in failure["detail"], failure
        rendered = json.dumps(result)
        assert conflict not in rendered and blob not in rendered, result
    assert not _retained_home(ctx).exists()
    assert (index.read_bytes() if index.exists() else None) == original


def test_two_staged_ends_use_the_same_tree_even_if_the_index_moves_during_selection(tmp_path, monkeypatch):
    from ouroboros import delegate_git_range

    ctx, _ = _ctx(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "nested"
    commits, trees = _range_fixture(repo)
    _git_fixture(repo, "read-tree", commits["head"])
    capture = delegate_git_range._staged_tree

    def restage(repo, scratch):
        result = capture(repo, scratch)
        _git_fixture(repo, "read-tree", commits["base"])
        return result

    monkeypatch.setattr(delegate_git_range, "_staged_tree", restage)
    result = _start(ctx, input_files=[{"git_range": {"repository": "nested", "base": "[staged]", "head": "[staged]"}}])
    assert result["status"] == "started", result
    [patch] = [row for row in result["input_files"] if row["path"] == "range.patch"]
    assert patch["git_range"] == {"base": trees["head"], "head": trees["head"], "path": "",
                                  "kinds": {"base": "staged_index", "head": "staged_index"}}
    assert pathlib.Path(patch["local"]).read_bytes() == b""


def test_unattempted_range_products_keep_their_immutable_range_identity(tmp_path, monkeypatch):
    from ouroboros import artifacts

    ctx, _engine = _ctx(tmp_path, monkeypatch)
    commits, _trees = _range_fixture(ctx.repo_dir / "nested")
    real = artifacts.copy_artifact_file

    def flaky(source, destination, **kwargs):
        if pathlib.Path(source).name == "range.json":
            raise OSError("artifact source changed during read")
        return real(source, destination, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", flaky)
    result = _start(ctx, input_files=[{"git_range": {"repository": "nested", "base": "before", "head": "after"}}])
    assert result["reason"] == "input_files_unavailable" and result["definitely_unrun"] is True, result
    failed, *later = result["input_files"]
    assert failed["status"] == "copy_failed" and {row["path"] for row in later} >= {"range.patch"}
    assert all(row["status"] == "not_attempted" for row in later)
    assert all(row["git_range"] == {**commits, "path": ""} for row in (failed, *later))


@pytest.mark.parametrize("fault", ["missing-commit", "protected-deletion", "unsupported-domain", "docker", "presence"])
def test_an_unavailable_range_refuses_the_entire_mixed_selection(tmp_path, monkeypatch, fault):
    from ouroboros.tools import control

    ctx, sid, _drive_dir = _scheduler(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "nested"
    _range_fixture(repo)
    spec = {"base": "before", "head": "after", "repository": "nested", "path": "removed"}
    if fault == "missing-commit":
        spec["head"] = "missing-local-ref"
    elif fault == "protected-deletion":
        ctx.task_contract = {"resource_policy": {"protected_artifacts": [
            {"id": "removed", "role": "black_box_reference", "paths": [str(repo / "removed")]}]}}
    elif fault == "unsupported-domain":
        monkeypatch.setattr("ouroboros.work_domain.managed", lambda: True)
    elif fault == "docker":
        ctx.task_metadata["executor_ref"] = {"type": "docker_exec", "container_name": "fixture",
                                             "workspace_host_path": str(repo), "workspace_backend_path": "/app"}
    else:
        _presence(ctx, ("active_workspace", "."), ("task_drive", "."))
    reply = control._schedule_task(ctx, subagent_id=sid, objective="Read", expected_output="Summary",
                                   input_files=[{"root": "task_drive", "path": "brief.md"}, {"git_range": spec}])
    assert "input_files_unavailable" in reply, reply
    if fault in {"docker", "unsupported-domain"}:
        assert "managed or Docker work domain" in reply
    assert not [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
    assert not _retained_home(ctx).exists()


def test_a_receiver_cannot_read_a_protected_historic_directory(tmp_path, monkeypatch):
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs

    ctx, _sid, _drive_dir = _scheduler(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "source"
    _range_fixture(repo)
    policy = {"protected_artifacts": [{"id": "old", "role": "black_box_reference", "paths": [str(repo / "gone")]}]}
    with pytest.raises(InputSelectionError) as error:
        schedule_selected_inputs(ctx, [{"git_range": {"repository": "source", "base": "before", "head": "after",
                                                      "path": "gone/child.txt"}}], "new-child", policy)
    assert "RESOURCE_POLICY_BLOCKED" in error.value.results[0]["detail"]


@pytest.mark.parametrize("staged", [False, True], ids=["commit-ref", "index"])
def test_retry_of_a_range_reuses_the_frozen_bytes_and_request(tmp_path, monkeypatch, staged):
    import subprocess
    from ouroboros import claudexor_daemon

    ctx, _ = _ctx(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "nested"
    commits, _ = _range_fixture(repo)
    if staged:
        _git_fixture(repo, "read-tree", commits["head"])
    engine = Recording(fail_first=True)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    selection = [{"git_range": {"repository": "nested", "base": "before", "head": "[staged]" if staged else "after"}}]
    lost = _start(ctx, input_files=selection)
    invocation = lost["pending_invocation_id"]
    recorded = custody.invocation_record(ctx.drive_root, invocation)["input_files"]
    if staged:
        _git_fixture(repo, "read-tree", commits["base"])
    else:
        subprocess.run(["git", "update-ref", "refs/heads/after", commits["base"]], cwd=repo, check=True)
    retry = _start(ctx, retry_of=invocation, prompt="", subagent_id=None, access=None)
    assert retry["status"] == "started" and retry["idempotent_recovery"]
    assert retry["input_files"] == recorded and engine.requests[0] == engine.requests[1]
    raw = next(pathlib.Path(row["local"]) for row in recorded if row["path"] == "range.patch")
    assert raw.read_bytes() == _expected_range(repo, commits)
    if staged:
        fresh = _start(ctx, input_files=selection)
        assert fresh["status"] == "started", fresh
        [patch] = [row for row in fresh["input_files"] if row["path"] == "range.patch"]
        assert patch["git_range"]["head"] != recorded[0]["git_range"]["head"]
        assert pathlib.Path(patch["local"]).read_bytes() == b""


def test_text_view_recovers_carriage_returns_across_chunk_boundaries(tmp_path, monkeypatch):
    from ouroboros.delegate_git_range import _text_view
    from ouroboros.tools.registry import ToolRegistry

    ctx, _ = _ctx(tmp_path, monkeypatch)
    patch = ctx.repo_dir / "range.patch"
    raw = b"abc" * 21845 + "ß 中\u2028line\u2029again\u0085\r\n".encode() + b"literal \\x0d\r" + bytes(range(256))
    patch.write_bytes(raw)
    view, info = _text_view(patch)
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    output = registry.execute("read_file", {"root": "system_repo", "path": view.name})
    body = "".join(line.split("\t", 1)[1] for line in output.splitlines(keepends=True)[1:])
    assert info["encoding"] == "utf8-byte-escapes-v1" and "ß 中" in body and _unescape_range(body) == raw
    patch.write_bytes("plain UTF-8 ß\n".encode())
    assert _text_view(patch) is None


@pytest.mark.parametrize("root", ["active_workspace", "system_repo"])
@pytest.mark.parametrize("staged", [False, True], ids=["commit", "index"])
@pytest.mark.parametrize(("protected", "path"), [("removed", "removed"), ("archive", "")],
                         ids=["exact-file", "whole-range-with-removed-directory"])
def test_receiver_relative_policy_uses_the_selected_child_folder_too(tmp_path, monkeypatch, root, protected, path, staged):
    from ouroboros import delegate_git_range
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs

    ctx, _, _ = _scheduler(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "source"
    _range_fixture(repo)
    if staged:
        _git_fixture(repo, "read-tree", "after")
    assert not (repo / protected).exists()

    write_names = delegate_git_range._write_diff

    def only_names(repo, args, dest, **options):
        assert args[0] == "--name-status", "policy must settle before producing any patch bytes"
        write_names(repo, args, dest, **options)

    monkeypatch.setattr(delegate_git_range, "_write_diff", only_names)
    policy = {"protected_artifacts": [{"paths": [protected], "deny": ["read_bytes"]}]}
    spec = {"root": root, "repository": "source", "base": "before", "head": "[staged]" if staged else "after", "path": path}
    with pytest.raises(InputSelectionError) as error:
        schedule_selected_inputs(ctx, [{"git_range": spec}], "child", policy, workspace_root=str(repo))
    assert "operation 'read_bytes'" in error.value.results[0]["detail"]
    assert not _retained_home(ctx).exists()


@pytest.mark.parametrize("lane", ["range", "file"])
@pytest.mark.parametrize("participant", ["caller", "scheduled-child"])
def test_each_participants_own_working_folder_anchors_relative_policy_symmetrically(tmp_path, monkeypatch, participant, lane):
    """A selection's admission answers for EVERY participant's own working folder, not a positional flag:
    the caller and the scheduled child each anchor a relative protected path at their own folder, so a
    direct start and a scheduled one refuse symmetrically, an ordinary file as a range. The same contract
    held from another folder names another address, so that selection is admitted (the permitted control)."""
    from ouroboros.delegate_readonly_inputs import InputSelectionError, resolve_selection, schedule_selected_inputs

    ctx, _sid, _drive_dir = _scheduler(tmp_path, monkeypatch)
    own, elsewhere = ctx.repo_dir / "range", ctx.repo_dir / "elsewhere"
    elsewhere.mkdir()
    if lane == "range":
        _range_fixture(own)
        name = "removed"
        entry = {"git_range": {"root": "system_repo", "repository": "range", "base": "before", "head": "after",
                               "path": "removed"}}
    else:
        own.mkdir()
        name, entry = "kept.md", {"root": "system_repo", "path": "range/kept.md"}  # one physical file from any folder
        (own / name).write_bytes(b"kept\n")
    policy = {"protected_artifacts": [{"paths": [name], "deny": ["read_bytes"]}]}  # relative: this folder's
    range_dir = tmp_path / "range-dir"

    def select(folder, child):
        if participant == "caller":  # a direct start: the caller answers for its own folder
            ctx.task_contract, ctx.workspace_root, ctx.workspace_mode = {"resource_policy": policy}, folder, "read_only"
            ctx.task_constraint = {"mode": "local_readonly_subagent"}  # the mode in which a folder inside the repo is a focus
            range_dir.mkdir()
            return resolve_selection(ctx, [entry], range_dir=range_dir)
        return schedule_selected_inputs(ctx, [entry], child, policy, workspace_root=str(folder))

    with pytest.raises(InputSelectionError) as error:
        select(own, "child")
    assert "operation 'read_bytes'" in error.value.results[0]["detail"]
    assert not _retained_home(ctx).exists()
    range_dir.rmdir() if range_dir.exists() else None
    rows = select(elsewhere, "other-child")
    assert [row["path"] for row in rows] == (["range.json", "range.patch"] if lane == "range" else ["range/kept.md"])
    if participant == "scheduled-child":
        assert all(row["status"] == "prepared" and pathlib.Path(row["local"]).is_file() for row in rows)


@pytest.mark.parametrize("participant", ["caller", "scheduled-child"])
def test_a_folderless_participant_anchors_relative_policy_at_its_task_drive(tmp_path, monkeypatch, participant):
    """A folderless task has no workspace_root, yet ``active_repo_dir()`` is its task drive: relative policy anchors
    there, so a protected task-drive path selected through ``root=runtime_data`` is refused before any copy
    while an unprotected sibling is admitted. The receiving reader answers by the same rule."""
    from ouroboros.delegate_readonly_inputs import InputSelectionError, resolve_selection, schedule_selected_inputs
    from ouroboros.tool_access import resource_root_path

    ctx, _sid, drive = _scheduler(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    assert not ctx.workspace_root and ctx.active_repo_dir() == resource_root_path(ctx, "task_drive")
    # The caller's own drive for a direct start; the receiving child's, which it will read, for a scheduled one.
    owner = "t-parent" if participant == "caller" else "child"
    folder = drive.parent / owner
    folder.mkdir(exist_ok=True)
    (folder / "secret.md").write_bytes(b"protected\n")
    (folder / "open.md").write_bytes(b"sibling\n")
    runtime = f"task_drives/{owner}/"
    policy = {"protected_artifacts": [{"paths": ["secret.md"], "deny": ["read_bytes"]}]}  # relative: the drive's
    if participant == "caller":
        ctx.task_contract = {"resource_policy": policy}

    def select(name):
        entry = {"root": "runtime_data", "path": runtime + name}
        if participant == "caller":
            return resolve_selection(ctx, [entry])
        return schedule_selected_inputs(ctx, [entry], "child", policy)

    with pytest.raises(InputSelectionError) as error:
        select("secret.md")
    assert "operation 'read_bytes'" in error.value.results[0]["detail"]
    assert not _retained_home(ctx).exists()
    rows = select("open.md")
    assert [row["path"] for row in rows] == [runtime + "open.md"]
    if participant == "scheduled-child":
        assert all(row["status"] == "prepared" and pathlib.Path(row["local"]).is_file() for row in rows)


def test_the_range_renderer_takes_its_admission_and_never_imports_the_coordinator():
    """One direction (DEVELOPMENT §3): the coordinator imports the renderer and hands it ``RangeAdmission``."""
    import ast

    from ouroboros import delegate_git_range

    tree = ast.parse(pathlib.Path(delegate_git_range.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.update({node.module or "", *(f"{node.module}.{alias.name}" for alias in node.names)})
    assert not [name for name in imported if "delegate_readonly_inputs" in name]


def test_range_presence_ceiling_preserves_the_granted_subdirectory(tmp_path, monkeypatch):
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs

    ctx, _, _ = _scheduler(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "source"
    _range_fixture(repo)
    _presence(ctx, ("active_workspace", "source/removed"), vcs=True)
    spec = {"repository": "source", "base": "before", "head": "after", "path": "removed"}
    rows = schedule_selected_inputs(ctx, [{"git_range": spec}], "allowed-child")
    manifest = next(pathlib.Path(row["local"]) for row in rows if row["path"] == "range.json")
    assert json.loads(manifest.read_bytes())["changes"] == [{"status": "D", "path": "removed"}]
    other = ctx.repo_dir / "other"
    other.mkdir()
    for path, workspace in (("image", ""), (".", ""), ("removed", str(other))):
        with pytest.raises(InputSelectionError) as denied:
            schedule_selected_inputs(ctx, [{"git_range": {**spec, "path": path}}], "other-child",
                                     workspace_root=workspace)
        assert "PRESENCE_RESOURCE_BLOCKED" in denied.value.results[0]["detail"]
    assert not (_retained_home(ctx) / "scheduled-other-child").exists()


def test_a_fixed_vcs_repository_names_one_physical_scope_in_both_reader_folders(tmp_path, monkeypatch):
    from ouroboros import delegate_git_range
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs
    from ouroboros.presence_authority import PresenceArgumentBinding

    ctx, _, _ = _scheduler(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "source"
    _range_fixture(repo)
    other = ctx.repo_dir / "child"
    # Only a second worktree address for the policy check; no Git reads here.
    (other / "source" / ".git").mkdir(parents=True)
    scope = (PresenceArgumentBinding(("repository",), "static", static_value="source"),
             PresenceArgumentBinding(("path",), "static", static_value="removed"))

    def fix(*more):
        _presence(ctx, ("active_workspace", "source/removed"), vcs=True, vcs_bindings=(*scope, *more))

    def argument(name, value):
        return PresenceArgumentBinding((name,), "static", static_value=value)

    entry = {"git_range": {"repository": "source", "base": "before", "head": "after", "path": "removed"}}
    # The range is the whole two-tree patch: vcs_read's diff with every presentation argument at its default.
    # A fixed argument may restate that exact typed default, which restricts nothing; a narrower value, another
    # type or an operand the diff does not take would restrict the reader, so the range still refuses it.
    defaults = (("staged", False), ("stat", False), ("name_only", False), ("max_chars", 0))
    for index, restated in enumerate([*([case] for case in defaults), list(defaults)]):
        fix(*(argument(*case) for case in restated))
        allowed = schedule_selected_inputs(ctx, [entry], f"same-repository-{index}", workspace_root=str(ctx.repo_dir))
        assert {row["source"] for row in allowed} == {str(repo)}, restated
        assert all(row["status"] == "prepared" for row in allowed), restated
    for index, (name, value) in enumerate((
            ("staged", True), ("stat", True), ("name_only", True), ("max_chars", 1),  # narrower
            ("staged", 0), ("stat", 0), ("name_only", "false"), ("max_chars", False), ("max_chars", "0"),  # not typed
            ("max_count", 20), ("unknown", False))):  # not the diff's presentation
        fix(argument(name, value))
        with pytest.raises(InputSelectionError) as restricted:
            schedule_selected_inputs(ctx, [entry], f"restricted-{index}", workspace_root=str(ctx.repo_dir))
        assert "PRESENCE_RESOURCE_BLOCKED" in restricted.value.results[0]["detail"], (name, value)
    # Reading and comparing are two addresses: one folder carries both names here, a read granted under one of them
    # and a comparison fixed to the other each stand where their own grant points; with no comparison grant, refused.
    from dataclasses import replace
    from ouroboros.presence_authority import presence_ceiling_from_context, presence_ceiling_payload

    _presence(ctx, ("system_repo", "source/removed"), ("active_workspace", "source/removed"), vcs=True,
              vcs_bindings=(*scope, argument("root", "active_workspace")))
    ceiling = presence_ceiling_from_context(ctx)

    def grants(read_root, vcs_root):
        ctx.task_contract["capability_ceiling"] = presence_ceiling_payload(replace(ceiling, resource_grants=tuple(
            replace(grant, operations=tuple(op for op, root in (("read", read_root), ("vcs", vcs_root))
                                            if grant.root == root))
            for grant in ceiling.resource_grants if grant.root in (read_root, vcs_root))))

    split = {"git_range": {**entry["git_range"], "root": "system_repo"}}
    grants("system_repo", "active_workspace")
    allowed = schedule_selected_inputs(ctx, [split], "split-grants", workspace_root=str(ctx.repo_dir))
    assert all(row["status"] == "prepared" for row in allowed) and {row["source"] for row in allowed} == {str(repo)}
    grants("system_repo", "")
    with pytest.raises(InputSelectionError):
        schedule_selected_inputs(ctx, [split], "no-comparison", workspace_root=str(ctx.repo_dir))
    assert not (_retained_home(ctx) / "scheduled-no-comparison").exists()
    # The staged comparison may use a fixed grant for precisely these sources. A grant limited to
    # unstaged bytes or to another commit cannot stand in for it.
    _git_fixture(repo, "read-tree", "after")
    staged = {"git_range": {**entry["git_range"], "head": "[staged]"}}
    fix(argument("staged", True), argument("base", "before"))
    allowed = schedule_selected_inputs(ctx, [staged], "staged-comparison", workspace_root=str(ctx.repo_dir))
    assert all(row["git_range"]["kinds"]["head"] == "staged_index" for row in allowed)
    for i, fixed in enumerate((argument("staged", False), argument("base", "after"))):
        fix(fixed)
        with pytest.raises(InputSelectionError) as restricted:
            schedule_selected_inputs(ctx, [staged], f"staged-restricted-{i}", workspace_root=str(ctx.repo_dir))
        assert "PRESENCE_RESOURCE_BLOCKED" in restricted.value.results[0]["detail"]
    fix()
    monkeypatch.setattr(delegate_git_range, "materialize_range", lambda *_a: pytest.fail("range not admitted"))
    with pytest.raises(InputSelectionError) as refused:
        schedule_selected_inputs(ctx, [entry], "different-repository", workspace_root=str(other))
    assert "PRESENCE_RESOURCE_BLOCKED" in refused.value.results[0]["detail"]
    assert not (_retained_home(ctx) / "scheduled-different-repository").exists()


def test_the_git_reported_toplevel_must_be_the_admitted_worktree_itself(tmp_path, monkeypatch):
    """Identity, not spelling: another name for the admitted directory passes, any other directory
    (or one whose identity cannot be read) refuses, and only this one comparison changes."""
    import stat
    import subprocess

    from ouroboros import delegate_git_range
    from ouroboros.tools import vcs_read

    worktree = tmp_path / "Worktree"
    (worktree / "inner").mkdir(parents=True)
    source = (SimpleNamespace(repository_path=worktree, root="active_workspace"), [])

    def accepted(*_args, **_kwargs):
        raise LookupError("past the toplevel check")

    monkeypatch.setattr(vcs_read, "_object", accepted)

    def check(reported):
        done = subprocess.CompletedProcess([], 0, os.fsencode(reported) + b"\n", b"")
        monkeypatch.setattr(vcs_read, "_capture_read_git", lambda *_a: done)
        return delegate_git_range.materialize_range((), source, {"base": "one", "head": "two"}, tmp_path / "out", None)

    names = [worktree]
    try:
        (tmp_path / "alias").symlink_to(worktree, target_is_directory=True)
        names.append(tmp_path / "alias")
    except OSError:
        pass  # a host that cannot link keeps the rest
    if (tmp_path / "worktree").exists():  # a case-insensitive volume: a spelling no resolve() can canonicalize
        names.append(tmp_path / "worktree")
    for name in names:
        with pytest.raises(LookupError, match="past the toplevel check"):
            check(name)
    for other in (worktree / "inner", tmp_path / "missing", tmp_path):
        with pytest.raises(ValueError, match="must name the Git worktree root"):
            check(other)
    assert not (tmp_path / "out").exists()

    real_stat = os.stat
    with monkeypatch.context() as patched:  # an identity that cannot be read proves nothing
        def unreadable(path, *args, **kwargs):
            if str(path) == str(worktree / "inner"):
                raise PermissionError("not readable")
            return real_stat(path, *args, **kwargs)

        patched.setattr(os, "stat", unreadable)
        assert delegate_git_range._same_directory(worktree, worktree) is True
        assert delegate_git_range._same_directory(worktree, worktree / "inner") is False
        blank = os.stat_result((stat.S_IFDIR | 0o755, 0, 7, 1, 0, 0, 0, 0, 0, 0))  # no inode: not an identity
        patched.setattr(os, "stat", lambda *_a, **_k: blank)
        assert delegate_git_range._same_directory(worktree, worktree / "inner") is False


def test_ordinary_input_respects_presence_in_the_receiving_workspace(tmp_path, monkeypatch):
    from ouroboros.tools import control

    ctx, selected, _ = _scheduler(tmp_path, monkeypatch, kind="api_model")
    nested = ctx.repo_dir / "nested"
    nested.mkdir()
    (nested / "one.md").write_bytes(b"nested brief\n")
    (ctx.repo_dir / "other.md").write_bytes(b"outside the starting folder\n")
    options = {"subagent_id": selected, "objective": "Read", "expected_output": "Summary",
               "workspace_root": str(nested)}
    nested_file = {"root": "active_workspace", "path": "nested/one.md"}
    inherited_file = {"root": "active_workspace", "path": "other.md"}
    grants = (("active_workspace", "nested/one.md"), ("active_workspace", "other.md"))
    _presence(ctx, *grants)
    refused = control._schedule_task(ctx, **options, input_files=[nested_file])
    assert "PRESENCE_RESOURCE_BLOCKED" in refused and not ctx.pending_events, refused
    assert not _retained_home(ctx).exists()

    _presence(ctx, *grants, ("active_workspace", "one.md"))
    refused = control._schedule_task(ctx, **options, input_files=[nested_file, inherited_file])
    assert "PRESENCE_RESOURCE_BLOCKED" in refused, refused
    rows = json.loads(refused.partition("input_files: ")[2])  # each entry keeps its own status
    assert [(row["path"], row["status"]) for row in rows] == [("nested/one.md", "checked"), ("other.md", "denied")]
    assert not ctx.pending_events and not _retained_home(ctx).exists()

    _presence(ctx, ("active_workspace", "."))  # ordinary inherited reads remain available
    reply = control._schedule_task(ctx, **options, input_files=[nested_file, inherited_file])
    event, = ctx.pending_events
    assert event["workspace_root"] == str(nested)
    assert [pathlib.Path(row["local"]).read_bytes() for row in event["prepared_input_files"]] == [
        b"nested brief\n", b"outside the starting folder\n"], reply


@pytest.mark.parametrize("ranged", [False, True])
@pytest.mark.parametrize("principal", ["caller", "child"])
def test_selected_copy_obeys_copy_only_policy_before_retention(tmp_path, monkeypatch, ranged, principal):
    from ouroboros import delegate_git_range as git_range, delegate_readonly_inputs as inputs

    ctx, _, _ = _scheduler(tmp_path, monkeypatch)
    root = ctx.repo_dir / "fixture"
    policy = {"protected_artifacts": [{"id": "fixture-policy", "paths": [str(root / "removed")], "deny": ["copy"]}]}
    if principal == "caller":
        ctx.task_contract = {"resource_policy": policy}
    if ranged:
        _range_fixture(root)
        # Only give the host a harmless name/status record. No patch extraction on this denied case.
        def names(_repo, args, dest):
            assert args[0] == "--name-status"
            dest.write_bytes(b"D\0removed\0")

        monkeypatch.setattr(git_range, "_write_diff", names)
        entry = {"git_range": {"repository": root.name, "base": "before", "head": "after"}}
    else:
        root.mkdir()
        (root / "removed").write_text("fixture only", encoding="utf-8")
        entry = {"root": "system_repo", "path": "fixture/removed"}
    monkeypatch.setattr(inputs, "copy_selection", lambda *_a: pytest.fail("copy started after refusal"))
    with pytest.raises(inputs.InputSelectionError) as exc:
        inputs.schedule_selected_inputs(ctx, [entry], "child", policy if principal == "child" else None)
    assert "operation 'copy'" in exc.value.results[0]["detail"]
    assert not _retained_home(ctx).exists()


def test_unchanged_protected_sibling_is_not_part_of_range_content_admission(tmp_path, monkeypatch):
    from ouroboros.delegate_readonly_inputs import schedule_selected_inputs

    ctx, _, _ = _scheduler(tmp_path, monkeypatch)
    root = ctx.repo_dir / "fixture"
    commits, _ = _range_fixture(root, unchanged=(b"unchanged.txt",))
    policy = {"protected_artifacts": [{"paths": [str(root / "unchanged.txt")], "deny": ["read_bytes", "copy"]}]}
    rows = schedule_selected_inputs(ctx, [{"git_range": {"repository": root.name, "base": "before", "head": "after"}}],
                                    "child", policy)
    patch = next(pathlib.Path(row["local"]) for row in rows if row["path"] == "range.patch")
    assert patch.read_bytes() == _expected_range(root, commits) and b"unchanged.txt" not in patch.read_bytes()


@pytest.mark.parametrize("refusal", ["redirected", "protected-destination", "receiving-drive"])
def test_unreadable_copy_address_refuses_before_publication_for_native_child(tmp_path, monkeypatch, refusal):
    from ouroboros.presence_authority import PresenceArgumentBinding
    from ouroboros.tools import control

    ctx, selected, drive = _scheduler(tmp_path, monkeypatch, kind="api_model")
    source = str(drive / "brief.md")
    bindings = [PresenceArgumentBinding(("root",), "static", static_value="runtime_data")]
    if refusal in {"redirected", "receiving-drive"}:
        if refusal == "receiving-drive":
            source = (drive / "brief.md").relative_to(ctx.drive_root).as_posix()
        bindings.append(PresenceArgumentBinding(("path",), "static", static_value=source))
        reason = "PRESENCE_RESOURCE_BLOCKED"
    else:
        ctx.task_contract = {"resource_policy": {"protected_artifacts": [
            {"paths": [str(_retained_home(ctx))], "deny": ["read_bytes"]}]}}
        reason = "RESOURCE_POLICY_BLOCKED"
    _presence(ctx, ("runtime_data", "."), read_bindings=tuple(bindings))
    reply = control._schedule_task(ctx, subagent_id=selected, objective="Read input", expected_output="Summary",
                                   input_files=[{"root": "runtime_data", "path": source}])
    assert reason in reply and '"status": "denied"' in reply, reply
    assert not ctx.pending_events and not any(path.is_file() for path in _retained_home(ctx).rglob("*"))


def test_ambiguous_range_ref_is_not_silently_resolved_after_engine_discovery(tmp_path, monkeypatch):
    import subprocess

    from ouroboros.delegate_evidence import START_BLOCKED

    ctx, engine = _ctx(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "fixture"
    commits, _ = _range_fixture(repo)
    subprocess.run(["git", "tag", "before", commits["head"]], cwd=repo, check=True)
    subprocess.run(["git", "config", "core.warnAmbiguousRefs", "false"], cwd=repo, check=True)
    result = _start(ctx, input_files=[{"git_range": {"repository": "fixture", "base": "before", "head": "after"}}])
    assert result["reason"] == "input_files_unavailable" and result["definitely_unrun"] and result["engine_discovery_completed"]
    assert "ambiguous" in result["input_files"][0]["detail"] and not engine.requests
    rows = list(custody._iter_rows(custody.event_log_path(ctx.drive_root)))
    assert [row["reason"] for row in rows if row["type"] == START_BLOCKED] == [result["reason"]]
    assert not any(row["type"] == custody.START_REQUESTED for row in rows)


@pytest.mark.parametrize("record", [b"R100\0one\0two\0", b"M\0one", b"D\0\0"])
def test_inconsistent_name_status_never_reaches_patch_extraction(tmp_path, monkeypatch, record):
    from ouroboros import delegate_git_range as git_range, delegate_readonly_inputs as inputs

    ctx, _, _ = _scheduler(tmp_path, monkeypatch)
    _range_fixture(ctx.repo_dir / "fixture")

    def names(_repo, args, dest):
        assert args[0] == "--name-status"
        dest.write_bytes(record)

    monkeypatch.setattr(git_range, "_write_diff", names)
    with pytest.raises(inputs.InputSelectionError) as exc:
        inputs.schedule_selected_inputs(ctx, [{"git_range": {"repository": "fixture", "base": "before", "head": "after"}}],
                                        "child")
    assert "name-status" in exc.value.results[0]["detail"] and not _retained_home(ctx).exists()


def test_a_scheduled_reader_has_the_serving_body_its_worker_binds_beside_a_parents_candidate(tmp_path, monkeypatch):
    """A parent authoring a body candidate moved its own repo_dir/system_repo_dir (``body_candidate.bind``); its
    scheduled child's worker binds the serving body (``restore`` skips subagents). The receiver is checked in the
    child's roots, with the parent's contract from either carrier under the child's policy and the child's own
    resource intent; a source passes only where both readers name the same file, each under its own root: the parent's
    ``system_repo`` is the child's folder there (#4924), never the serving file of the same name."""
    from ouroboros.delegate_readonly_inputs import (InputSelectionError, receiving_reader, schedule_selected_inputs,
                                                    selection_label)
    from ouroboros.tools.tool_resolution import system_repo_dir_for

    ctx, _selected, _drive = _scheduler(tmp_path, monkeypatch)
    serving, candidate = ctx.repo_dir, tmp_path / "candidate"
    candidate.mkdir()
    for root, text in ((serving, b"serving\n"), (candidate, b"candidate\n")):
        (root / "same.md").write_bytes(text)
    [agreed] = schedule_selected_inputs(ctx, [{"root": "system_repo", "path": "same.md"}], "unbound")
    assert pathlib.Path(agreed["local"]).read_bytes() == b"serving\n"

    ctx.serving_repo_dir, ctx.repo_dir, ctx.system_repo_dir = serving, candidate, candidate
    ctx.task_metadata["task_contract"] = {"objective": "parent", "resource_policy": {"allowed_origins": []},
                                         "lineage": {"delegation_role": "root", "root_task_id": ctx.task_id}}
    policy, intent = {"allowed_origins": ["https://example.org"]}, {"kind": "explicit_resource", "root": str(candidate)}
    reader = receiving_reader(ctx, policy, workspace_root=str(candidate), child_task_id="c1", resource_intent=intent)
    assert system_repo_dir_for(reader) == pathlib.Path(reader.repo_dir) == serving and reader.serving_repo_dir is None
    assert reader.task_id == "c1"
    for carrier in (reader.task_contract, reader.task_metadata["task_contract"]):
        assert carrier["objective"] == "parent" and carrier["resource_policy"] == policy
        assert carrier["lineage"] == {"parent_task_id": ctx.task_id, "delegation_role": "subagent", "root_task_id": ctx.task_id}
    assert reader.task_metadata["parent_task_id"] == ctx.task_id and reader.task_metadata["delegation_role"] == "subagent"
    assert reader.task_metadata["resource_intent"] == intent and ctx.task_contract == {}
    [handed] = schedule_selected_inputs(ctx, [{"root": "active_workspace", "path": "same.md"}], "candidate-folder",
                                        workspace_root=str(candidate), resource_intent=intent)
    assert pathlib.Path(handed["local"]).read_bytes() == b"candidate\n"
    [named] = schedule_selected_inputs(ctx, [{"root": "system_repo", "path": "same.md"}], "body-name",
                                       workspace_root=str(candidate), resource_intent=intent)
    assert pathlib.Path(named["local"]).read_bytes() == b"candidate\n" and named["root"] == "system_repo"
    # The child is told the place in its own words: its folder and the exact source, not ``system_repo:same.md``,
    # which in the child's world is the serving file; a selection both readers spell alike is shown exactly too.
    assert named["read_as"] == "active_workspace"
    assert selection_label(named) == f"active_workspace:{named['source']} (selected as system_repo:same.md)"
    assert pathlib.Path(named["source"]) == (candidate / "same.md").resolve()
    assert selection_label(handed) == f"active_workspace:{handed['source']} (selected as active_workspace:same.md)"
    # A child none of whose roots holds the candidate is still refused before anything is retained: a parent working
    # in a project folder hands its children that folder, not its candidate.
    project = tmp_path / "project"
    project.mkdir()
    ctx.workspace_root, ctx.workspace_mode = project, "read_only"
    with pytest.raises(InputSelectionError) as refused:
        schedule_selected_inputs(ctx, [{"root": "system_repo", "path": "same.md"}], "project-child",
                                 workspace_root=str(project))
    assert "is in no repository root the receiving child reads" in refused.value.results[0]["detail"]
    assert not (_retained_home(ctx) / "scheduled-project-child").exists()


def test_the_child_reads_the_label_it_is_shown_as_the_very_source_it_received(tmp_path, monkeypatch):
    """Each reader resolves a root name over its own base, so a scheduled child is shown its own root and the exact
    address its own admission accepted: whatever spelling the parent used (an absolute path whose root each infers,
    its own ``system_repo`` for its candidate, its own folder that the child only inherits, its task drive, a folder
    both share), the child's own resolution of the selection it is shown reaches the file whose bytes it holds, and
    the retained ``inputs.json`` says the same."""
    import json

    from ouroboros.delegate_readonly_inputs import receiving_reader, schedule_selected_inputs, selection_label
    from ouroboros.delegate_readonly_inputs import selected_read_binding, selection_entries

    ctx, _selected, drive = _scheduler(tmp_path, monkeypatch)
    serving, candidate, project = ctx.repo_dir, tmp_path / "candidate", tmp_path / "project"
    for root, content in ((candidate, "candidate"), (project, "project"), (serving, "serving")):
        root.mkdir(exist_ok=True)
        (root / "same.md").write_text(content + "\n", encoding="utf-8")
    ctx.serving_repo_dir, ctx.repo_dir, ctx.system_repo_dir = serving, candidate, candidate
    ctx.workspace_root, ctx.workspace_mode = project, "read_only"
    (drive / "brief.md").write_text("parent brief\n", encoding="utf-8")
    for name, entry, folder, expected, own in (
            ("inferred", {"path": str(candidate / "same.md")}, candidate, "candidate", "active_workspace"),
            ("explicit", {"root": "system_repo", "path": "same.md"}, candidate, "candidate", "active_workspace"),
            ("inherited", {"root": "active_workspace", "path": "same.md"}, candidate, "project", "active_workspace"),
            ("drive", {"root": "task_drive", "path": "brief.md"}, candidate, "parent brief", "task_drive"),
            ("shared", {"root": "active_workspace", "path": "same.md"}, project, "project", "active_workspace")):
        child = receiving_reader(ctx, child_task_id=name, workspace_root=str(folder))
        [row] = schedule_selected_inputs(ctx, selection_entries([entry]), name, workspace_root=str(folder))
        assert pathlib.Path(row["local"]).read_text(encoding="utf-8") == expected + "\n", name
        assert row["read_as"] == own and row["root"] == entry.get("root", row["root"]), row
        shown, _, selected = selection_label(row).partition(" (selected as ")
        assert selected == f"{row['root']}:{row['path']})", (name, row)  # and the parent's words, for what it named
        shown_root, shown_path = shown.split(":", 1)
        reached = selected_read_binding(child, {"root": shown_root, "path": shown_path}).target_path
        assert reached == pathlib.Path(row["source"]) and pathlib.Path(shown_path).is_absolute(), (name, row)
        [manifest] = [item for item in json.loads((_retained_home(ctx) / f"scheduled-{name}" / "inputs.json").read_text(
            encoding="utf-8")) if item.get("source") == row["source"] and "local" in item]
        assert manifest["root"] == row["root"] and manifest["read_as"] == own, (name, manifest)


def test_a_retry_address_is_shown_as_the_address_the_child_was_admitted_under(tmp_path, monkeypatch):
    """A retrying task names its predecessor's retained checkpoint by its own artifact address, which the retry link
    resolves to the predecessor's storage: the child is shown that very address (``read_path``), the one its own
    admission accepted and its own resolution reopens; the receipt's ``source`` keeps the storage location."""
    from ouroboros import artifacts
    from ouroboros.delegate_readonly_inputs import admit_selected_source, receiving_reader, schedule_selected_inputs
    from ouroboros.delegate_readonly_inputs import selected_read_binding, selection_label
    from ouroboros.task_results import write_task_result

    ctx, _selected, _drive = _scheduler(tmp_path, monkeypatch)
    root, predecessor = ctx.drive_root, "earlier-attempt"
    write_task_result(root, predecessor, "interrupted", retry_task_id=ctx.task_id)
    write_task_result(root, ctx.task_id, "running", timeout_retry_from=predecessor, original_task_id=predecessor)
    data = b"A retained sample for review.\n"
    ref = artifacts.store_actor_source_bytes(root, predecessor, category="context_checkpoints", source_id="sample",
                                            data=data, extension="txt")
    asked = artifacts.task_artifact_dir_path(root, ctx.task_id) / ref["path"]
    stored = artifacts.task_artifact_dir_path(root, predecessor) / ref["path"]
    [row] = schedule_selected_inputs(ctx, [{"root": "artifact_store", "path": str(asked)}], "retry-child")
    assert row["source"] == str(stored) and pathlib.Path(row["local"]).read_bytes() == data
    assert row["read_path"] == str(asked) and selection_label(row) == f"artifact_store:{asked}"
    shown = selected_read_binding(receiving_reader(ctx, child_task_id="retry-child"),
                                  {"root": "artifact_store", "path": str(asked)})
    admit_selected_source(receiving_reader(ctx, child_task_id="retry-child"), shown)
    assert shown.target_path == stored


@pytest.mark.parametrize("child_folder", ["candidate", "inherited"])
def test_a_candidate_authors_range_reaches_its_child_under_the_childs_own_root(tmp_path, monkeypatch, child_folder):
    """#4924: a parent bound to a body candidate selects two of the candidate's commits as ``system_repo`` (its own
    name for the candidate); the scheduled child, whose ``system_repo`` is the serving checkout, holds the same
    repository as its folder or its inherited parent folder. The range is admitted there and frozen from the
    candidate; a child that holds it under no root is refused before anything is retained."""
    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs, selection_label

    ctx, _selected, _drive = _scheduler(tmp_path, monkeypatch)
    serving, candidate = ctx.repo_dir, tmp_path / "candidate"
    commits, _trees = _range_fixture(candidate)
    ctx.serving_repo_dir, ctx.repo_dir, ctx.system_repo_dir = serving, candidate, candidate
    entry = {"git_range": {"root": "system_repo", "base": "before", "head": "after"}}
    folder = {"workspace_root": str(candidate)} if child_folder == "candidate" else {}
    rows = schedule_selected_inputs(ctx, [entry], "range-child", **folder)
    manifest = json.loads(pathlib.Path(next(row["local"] for row in rows if row["path"] == "range.json")).read_bytes())
    assert manifest["repository"] == str(candidate) and manifest["commits"] == commits
    patch = next(row for row in rows if row["path"] == "range.patch")
    assert pathlib.Path(patch["local"]).read_bytes() == _expected_range(candidate, commits)
    assert {row["root"] for row in rows} == {"system_repo"}  # the receipt keeps the caller's own name
    assert {row["read_as"] for row in rows} == {"active_workspace"}  # and tells the child its own
    assert selection_label(patch).startswith(f"active_workspace:{candidate.resolve()} ")

    project = tmp_path / "project"
    project.mkdir()
    ctx.workspace_root, ctx.workspace_mode = project, "read_only"
    with pytest.raises(InputSelectionError) as refused:
        schedule_selected_inputs(ctx, [entry], "project-child", workspace_root=str(project))
    assert "is in no repository root the receiving child reads" in refused.value.results[0]["detail"]
    assert not (_retained_home(ctx) / "scheduled-project-child").exists()


@pytest.mark.skipif(os.name != "posix", reason="a padded historic name is a literal directory entry on POSIX")
@pytest.mark.parametrize("static, admitted", [("", True), ("native", False)], ids=["inert-empty", "real-selector"])
def test_an_inert_empty_selector_keeps_a_padded_historic_name_literal(tmp_path, monkeypatch, static, admitted):
    """The inert static selector is dropped before the historical resolver is chosen, so a POSIX name ending in a
    space stays literal; a nonempty selector still changes what is read and refuses."""
    from ouroboros.presence_authority import PresenceArgumentBinding

    ctx, engine = _ctx(tmp_path, monkeypatch)
    _range_fixture(ctx.repo_dir / "nested")
    _presence(ctx, ("active_workspace", "."), ("system_repo", "."), vcs=True,
              read_bindings=(PresenceArgumentBinding(("bucket",), "static", static_value=static),))
    result = _start(ctx, input_files=[{"git_range": {"repository": "nested", "base": "before", "head": "after",
                                                      "path": "padded-name "}}])
    if not admitted:
        assert result["definitely_unrun"] is True and "PRESENCE_RESOURCE_BLOCKED" in json.dumps(result), result
        assert engine.requests == []
        return
    assert result["status"] == "started", result
    manifest = next(pathlib.Path(row["local"]) for row in result["input_files"] if row["path"] == "range.json")
    assert json.loads(manifest.read_bytes())["changes"] == [{"status": "A", "path": "padded-name "}]


@pytest.mark.skipif(os.name != "posix", reason="a padded historic name is a literal directory entry on POSIX")
def test_a_root_only_fixed_grant_keeps_the_padded_historic_name_literal(tmp_path, monkeypatch):
    """A Presence grant may fix a read root without a path: that addresses the source's
    root, never its spelling. The padded historical name stays literal instead of
    passing the public reader's dispatch grammar (which strips it into another target),
    while an ordinary selected file with a space in the same root keeps that grammar."""
    from ouroboros.presence_authority import PresenceArgumentBinding

    ctx, engine = _ctx(tmp_path, monkeypatch)
    _range_fixture(ctx.repo_dir / "nested")
    (ctx.repo_dir / "file name.md").write_bytes(b"spaced\n")
    _presence(ctx, ("active_workspace", "."), ("system_repo", "."), vcs=True,
              read_bindings=(PresenceArgumentBinding(("root",), "static", static_value="active_workspace"),))
    result = _start(ctx, input_files=[
        {"root": "active_workspace", "path": "file name.md"},
        {"git_range": {"repository": "nested", "base": "before", "head": "after", "path": "padded-name "}},
    ])
    assert result["status"] == "started", result
    manifest = next(pathlib.Path(row["local"]) for row in result["input_files"] if row["path"] == "range.json")
    assert json.loads(manifest.read_bytes())["changes"] == [{"status": "A", "path": "padded-name "}]
    kept = next(pathlib.Path(row["local"]) for row in result["input_files"] if row["path"] == "file name.md")
    assert kept.read_bytes() == b"spaced\n"


def test_a_diagnostic_git_prints_either_way_is_not_ambiguity(tmp_path, monkeypatch):
    """A repository whose Git prints the same unrelated warning on every read (a deprecated setting) still resolves
    an unambiguous local revision; a genuinely ambiguous one still refuses."""
    import subprocess

    from ouroboros.delegate_readonly_inputs import InputSelectionError, schedule_selected_inputs
    from ouroboros.tools import vcs_read

    ctx, _, _ = _scheduler(tmp_path, monkeypatch)
    repo = ctx.repo_dir / "fixture"
    commits, _ = _range_fixture(repo)
    capture = vcs_read._capture_read_git

    looked = []

    def deprecated(path, args):
        done = capture(path, args)
        if args[-1] in {"before", "after"}:
            looked.append(args[-1])
        # The measured real benign form (git 2.53): a deprecated setting warns on every read.
        return subprocess.CompletedProcess(done.args, done.returncode, done.stdout,
                                           b"warning: core.fsyncObjectFiles is deprecated; use core.fsync instead\n"
                                           + done.stderr)

    monkeypatch.setattr(vcs_read, "_capture_read_git", deprecated)
    entry = {"git_range": {"repository": "fixture", "base": "before", "head": "after"}}
    rows = schedule_selected_inputs(ctx, [entry], "warned")
    manifest = next(pathlib.Path(row["local"]) for row in rows if row["path"] == "range.json")
    assert json.loads(manifest.read_bytes())["commits"] == commits
    assert looked == ["before", "after"]  # one observation per ref
    subprocess.run(["git", "tag", "before", commits["head"]], cwd=repo, check=True)
    with pytest.raises(InputSelectionError) as refused:
        schedule_selected_inputs(ctx, [entry], "ambiguous")
    assert "ambiguous" in refused.value.results[0]["detail"], refused.value.results


def test_every_kind_of_helper_answers_with_the_one_receipt(tmp_path, monkeypatch):
    """c50-1 (owner item 50): a native child, a session child under its nanny and a direct start answer
    through the one builder, in one vocabulary: differences first, then one line per standing of fact."""
    from ouroboros import helper_receipt
    from ouroboros.tools import control, delegate

    built, real = [], helper_receipt.build
    assert delegate.build_receipt is real, "the direct start's name is the same builder"
    spy = lambda facts: built.append(dict(facts)) or real(facts)  # noqa: E731
    monkeypatch.setattr(helper_receipt, "build", spy)
    monkeypatch.setattr(delegate, "build_receipt", spy)
    answers = []
    for kind in ("api_model", "agent_session"):
        ctx, selected, _drive_dir = _scheduler(tmp_path / kind, monkeypatch, kind=kind)
        answers.append(control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                              input_files=[{"root": "task_drive", "path": "brief.md"}]))
    (tmp_path / "direct").mkdir()
    ctx, _engine = _ctx(tmp_path / "direct", monkeypatch)
    selection = _sources(ctx)
    if os.name == "posix":  # a physical repository and literal scope with line separators
        repo, scope = ctx.repo_dir / "range\nrepository", "scope\nnext\u2028file.txt"
        commits, _ = _range_fixture(repo)
        _git_fixture(repo, "read-tree", commits["base"])
        (repo / scope).write_bytes(b"selected staged text\n")
        _git_fixture(repo, "add", "--", scope)
        selection.append({"git_range": {"repository": repo.name, "base": "before", "head": "[staged]", "path": scope}})
    started = _start(ctx, input_files=selection)
    assert started["status"] == "started", started
    answers.append(started["note"])
    assert started["note"].startswith("receipt:"), "a durable start has no custody warning ahead of its receipt"
    if os.name == "posix":
        [patch] = [row for row in started["input_files"] if row["path"] == "range.patch"]
        assert patch["source"] == str(repo.resolve()) and patch["git_range"]["path"] == scope
        assert r"range\nrepository" in started["note"] and r"scope\nnext\u2028file.txt" in started["note"]
        assert str(repo.resolve()) not in started["note"] and scope not in started["note"]
    assert len(built) == 3, built
    for answer in answers:
        receipt = answer[answer.index("receipt:"):].split("\n")
        stages = [row.split(":", 1)[0] for row in receipt if row.split(":", 1)[0] in ("requested", "prepared", "observed")]
        assert stages == sorted(set(stages), key=("requested", "prepared", "observed").index), receipt
        assert "prepared is not read" in answer, answer
        assert row_count(receipt) == len(receipt), receipt
    # Only a session's applied access waits for the engine; a native child's profile is the host's own, known now.
    assert ["applied: pending engine evidence" in answer for answer in answers] == [False, True, True]
    assert "room, origin and marked rows read at its start" in answers[0]
    assert "read at its start" not in answers[1], "a session's work order carries its rows by value"
    # The session child and the direct start both lie outside a session's folder; the native child reads its copies.
    assert ["outside the session's folder" in answer for answer in answers] == [False, True, True]
    assert "evidence-only private copy" not in answers[1], "scheduling promises no copy a later start may not make"
    assert started["input_files"] and all(row["carrier"] == "outside_scope_path" for row in started["input_files"])


def row_count(receipt):
    """Every receipt line is the head, a difference ending in its standing, or a standing's own line."""
    stages = ("requested: ", "prepared: ", "observed: ")
    return sum(1 for row in receipt if row.startswith("receipt:") or row.startswith(stages)
               or row.endswith(("[requested]", "[prepared]", "[observed]")))


@pytest.mark.parametrize("ask,carries", [({}, True), ({"memory_view": {"knowledge": True}}, True),
                                         ({"memory_view": {"story": True}}, False),
                                         ({"memory_view": {"story": False}}, False),
                                         ({"input_sources": "declared"}, False)],
                         ids=["default", "another-field", "story-true", "story-false", "declared"])
def test_a_default_api_child_carries_the_level_i_hold_my_story_at_and_nothing_else_does(tmp_path, monkeypatch, ask,
                                                                                        carries):
    """Owner, 6 Dec 2026: a default API child carries the level I hold my story at now, as places and ids (no text,
    no revision), where every intent field rides: the schedule event and the task document. A memory_view that names
    the story (true sends it whole, false none) and a declared child carry nothing; nor does a session row's nanny,
    nor a parent that holds its story whole: that child's own start fits it, as before."""
    import json

    from ouroboros import memory_floor, memory_view
    from ouroboros.subagents import subagent_intent_fields
    from ouroboros.tools import control
    from tests import _memory_view_synthetic as syn
    from tests._store_shared import read_result

    story = syn.placed_pages(30, 3_000)
    parent = syn.snapshot(story=story)
    level = memory_floor._elements(parent).level({("F5l", page["id"]) for page in story[:20]})
    quiet = [("agent_session", level, False), ("api_model", memory_view.FULL_VIEW, False)]  # a nanny; a whole story
    cases = [("api_model", level, carries)] + (quiet if not ask else [])
    for n, (kind, held, expected) in enumerate(cases):
        ctx, selected, _drive = _scheduler(tmp_path / str(n), monkeypatch, kind=kind)
        ctx.context_fit_plan, ctx.active_context_mode = syn.held_plan(parent, held), "max"
        control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary", **ask)
        [event] = [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
        saved = read_result(ctx.drive_root, event["task_id"])
        if not expected:
            assert "story_floor" not in event and "story_floor" not in saved, (kind, held, ask)
            continue
        carried = memory_floor.story_floor_of(ctx.context_fit_plan, "max")
        assert carried and event["story_floor"] == saved["story_floor"] == carried
        assert subagent_intent_fields(event)["story_floor"] == carried
        assert "Page" not in json.dumps(carried) and "revision" not in json.dumps(carried)
        assert [len(run) for run in carried["F5l"]] == [2]


def test_the_schedule_receipt_names_the_story_a_child_starts_with_from_my_own_measure(tmp_path, monkeypatch):
    """The receipt names the story a scheduled child starts with from the request, the level its intent carries and my
    own view's measure, never a simulation of its start: a default child starts with my story at my level where its
    intent carries it or I hold my story whole, with the tokens my view holds it at and how memory_view changes it; it
    starts whole where no view of mine gives a level (none captured, or no chronicle sequence read: never "at my
    level") and where my view holds no story; memory_view's story says whole or none, and a memory_view the view refuses
    leaves the default; a declared child and a session row's nanny hold none."""
    from ouroboros import memory_floor, memory_view
    from ouroboros.tools import control
    from tests import _memory_view_synthetic as syn

    story = syn.placed_pages(30, 3_000)
    parent = syn.snapshot(story=story)
    level = memory_floor._elements(parent).level({("F5l", page["id"]) for page in story[:20]})
    plan, whole = syn.held_plan(parent, level), syn.held_plan(parent, memory_view.FULL_VIEW)
    held, tail = memory_floor.story_tokens_held(plan, "max"), "estimated from characters (story=true sends it whole, false none)"
    storyless = syn.held_plan(syn.snapshot(role="nanny", story=story), memory_view.FULL_VIEW)
    unplaced = "child default; my story whole, as its start fits it: no view of mine gives a level to start it from"
    cases = [("api_model", plan, {}, f"child default; my story at my level, about {held:,} tokens as I hold it, {tail}"),
             ("api_model", whole, {}, f"child default; my story at my level, about "
                                      f"{memory_floor.story_tokens_held(whole, 'max'):,} tokens as I hold it, {tail}"),
             ("api_model", None, {}, f"{unplaced} (story=false sends none)"),
             ("api_model", syn.held_plan(parent, level, sequence=None), {}, f"{unplaced} (story=false sends none)"),
             ("api_model", plan, {"memory_view": {"story": False, "marks": "everything"}},
              f"child default; my story at my level, about {held:,} tokens as I hold it, {tail}"),
             ("api_model", storyless, {}, "child default; my story whole, as its start fits it: I hold none to start "
                                          "it from (story=false sends none)"),
             ("api_model", plan, {"memory_view": {"story": True}},
              "child default with story=True; my story whole, as its start fits it"),
             ("api_model", plan, {"memory_view": {"story": False}}, "child default with story=False; no story"),
             ("api_model", plan, {"input_sources": "declared"}, "child default; no story"),
             ("agent_session", plan, {}, "nanny default; no story")]
    assert held and memory_floor.story_tokens_held(storyless, "max") == 0
    for n, (kind, view, ask, line) in enumerate(cases):
        ctx, selected, _drive = _scheduler(tmp_path / str(n), monkeypatch, kind=kind)
        ctx.context_fit_plan, ctx.active_context_mode = view, "max"
        answer = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary", **ask)
        assert "memory view: " + line in answer, answer


def test_under_a_start_kept_from_before_a_sleep_the_receipt_names_the_level_my_memory_fits_at_now(tmp_path,
                                                                                                   monkeypatch):
    """A work back from a cold sleep can hold its start from before it (``start_lease.KeptStart``) while the view this
    process captured, from which a later redraw begins (``section_floor.own_view``), holds my story otherwise. A
    default child carries that view's level and the receipt names it as such: the level my memory fits at now, the
    start I hold kept from before my sleep. ``memory_view``, read before the call, names the same level. The same
    plan without the kept start says my level."""
    import dataclasses

    from ouroboros import memory_floor, start_lease
    from ouroboros.tools import control
    from ouroboros.tools.control_subagent_spec import schedule_subagent_properties
    from tests import _memory_view_synthetic as syn
    from tests.test_section_floor import _core, _plan

    pages = syn.placed_pages(4, 3_000)
    snapshot = syn.snapshot(story=pages)
    (tmp_path / "plan").mkdir()
    fresh = _plan(dataclasses.replace(_core(tmp_path / "plan", snapshot=snapshot), memory_view_sequence=104), 1_000_000)
    before = syn.held_plan(snapshot, memory_floor._elements(snapshot).level({("F5", pages[0]["id"])}))
    shown = fresh.max_projection
    kept = start_lease.KeptStart(**({field.name: getattr(shown, field.name) for field in dataclasses.fields(shown)}
                                    | {"memory_facts": before.projection("max").memory_facts, "drawn_from": "before",
                                       "own": shown, "own_marks_at": 104}))
    held = memory_floor.story_tokens_held(fresh, "max")
    assert held > before.projection("max").memory_facts["blocks"]["story_tokens"]  # the start in view holds less
    level = "my story at the level my memory fits at now, "
    assert level in schedule_subagent_properties()["memory_view"]["description"]
    for n, (plan, line) in enumerate((
            (dataclasses.replace(fresh, max_projection=kept),
             f"{level}about {held:,} tokens estimated from characters; the "
             "start I hold was kept from before my sleep (story=true sends it whole, false none)"),
            (fresh, f"my story at my level, about {held:,} tokens as I hold it, estimated from characters"))):
        assert memory_floor.story_tokens_held(plan, "max") == held and memory_floor.story_floor_of(plan, "max") == {}
        ctx, selected, _drive = _scheduler(tmp_path / str(n), monkeypatch, kind="api_model")
        ctx.context_fit_plan, ctx.active_context_mode = plan, "max"
        answer = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary")
        assert "memory view: child default; " + line in answer, answer
        [event] = [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
        assert "story_floor" not in event  # the view this process captured holds my story whole: the child starts so


@pytest.mark.parametrize("view,story,carried", [({"story": False, "marks": "everything"}, True, True),
                                                ({"story": True, "marks": "everything"}, True, True),
                                                ({"story": False}, False, False), ({"story": True}, True, False)],
                         ids=["refused-false", "refused-true", "false", "true"])
def test_a_memory_view_the_view_refuses_leaves_the_child_its_default_start_at_my_level(tmp_path, monkeypatch, view,
                                                                                         story, carried):
    """A memory_view the child's view refuses is refused whole and leaves the child its role default, the story
    included (``memory_view.view_spec_for_task``): the schedule carries my level as for a default child, the child's
    own capture holds it, and the receipt says my level. A story the view takes carries none: true starts it whole,
    false leaves it out, and the capture shows what it names."""
    from ouroboros import context, memory_floor
    from ouroboros.tools import control
    from tests import _memory_inventory_shared as shared
    from tests import _memory_view_synthetic as syn

    pages = syn.placed_pages(30, 3_000)
    parent = syn.snapshot(story=pages)
    plan = syn.held_plan(parent, memory_floor._elements(parent).level({("F5l", page["id"]) for page in pages[:20]}))
    ctx, selected, _drive = _scheduler(tmp_path, monkeypatch, kind="api_model")
    ctx.context_fit_plan, ctx.active_context_mode = plan, "max"
    answer = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                    memory_view=view)
    [event] = [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
    assert event.get("story_floor", {}) == (memory_floor.story_floor_of(plan, "max") if carried else {})
    shared.world(tmp_path / "world")
    child = {"id": event["task_id"], "chat_id": 1,
             **{key: event[key] for key in ("delegation_role", "memory_view", "story_floor") if key in event}}
    spec, snapshot = context._capture_memory_view(child, tmp_path / "world", None)
    assert spec.role == "child" and spec.story is story
    assert snapshot.story_floor == event.get("story_floor", {})
    level = f"my story at my level, about {memory_floor.story_tokens_held(plan, 'max'):,} tokens as I hold it"
    assert (level in answer) is carried, answer


@pytest.mark.parametrize("view,named", [({"marks": "everything"}, True), ({"knowledge": True}, False)],
                         ids=["unknown-value", "known-value"])
def test_a_memory_view_value_the_view_does_not_know_is_named_at_scheduling(tmp_path, monkeypatch, view, named):
    """c50-2: the view refuses an unknown value at the child's start and uses the role default; the parent learns
    it from the schedule receipt, with that default, while a known value reads as nothing differing."""
    from ouroboros.tools import control

    ctx, selected, _drive_dir = _scheduler(tmp_path, monkeypatch, kind="api_model")
    answer = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                    memory_view=view)
    assert ctx.pending_events, answer  # the request is queued either way: nothing here refuses it
    unknown = ("memory_view {'marks': 'everything'} not used (marks is one of all, room_and_global, none): "
               "the child default stands [requested]")
    assert (unknown in answer) is named and ("receipt:\nrequested: " in answer) is not named
    assert ("memory view: child default with knowledge=True" in answer) is not named
