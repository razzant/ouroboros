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

    def observe_copy(source, destination, *, expected):
        expectations.append(expected)
        return copy_file(source, destination, expected=expected)

    monkeypatch.setattr(artifacts, "copy_artifact_file", observe_copy)
    selected = resolve_selection(ctx, [{"root": ref["root"], "path": ref["path"]}])
    [receipt] = copy_selection(selected, tmp_path / "copy")
    assert expectations == [{"sha256": ref["sha256"]}]
    assert receipt["sha256"] == ref["sha256"] and pathlib.Path(receipt["local"]).read_bytes() == data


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


def test_an_explicit_selection_of_a_capture_only_its_container_holds_is_delivered_without_a_loose_copy(
    tmp_path, monkeypatch,
):
    """A delegated run's captured file lives only in its task's container: an explicit ``input_files`` selection of
    it is admitted as ``read_file`` reads it, and its verified bytes stream into the selection's own retained copy,
    which the helper reads. No loose file appears under ``delegated_runs/``."""
    from ouroboros import claudexor_daemon, safety, task_source_store as tss
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools.registry import ToolRegistry

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata = {"root_task_id": ctx.task_id, "resource_intent": {"kind": "explicit_none"}}
    body = b"the prior run's result, kept once in the task's container\n" * 64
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


@pytest.mark.parametrize(("reserve", "free", "shortfall"), [(None, 0, 0), ("0", 0, 0), ("100", 103, 1),
                                                           ("100", 104, 0)])
def test_helper_input_reserve_checks_only_scratch(tmp_path, monkeypatch, reserve, free, shortfall):
    from types import SimpleNamespace

    from ouroboros import artifact_storage, delegate_readonly_inputs as inputs, tool_access

    ctx = _payload_ctx(tmp_path, monkeypatch)
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    source = tool_access.resource_root_path(ctx, "task_drive") / "notes.txt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"note")
    scratch = tmp_path / "scratch-volume"
    scratch.mkdir()
    monkeypatch.setattr(tool_access, "folderless_scratch_dir", lambda *_a, **_kw: scratch)
    key = "OUROBOROS_HELPER_INPUT_RESERVE_BYTES"
    if reserve is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, reserve)
    dest = scratch / inputs.CONTAINER / "new-start" / inputs.SELECTED_DIR
    samples = []

    def disk_usage(path):
        startup = (scratch / inputs.CONTAINER / "new-start").resolve()
        assert path in (dest.resolve(), startup), "only the scratch volume can govern this copy"
        if not path.exists():
            raise FileNotFoundError(path)
        samples.append(path)
        written = sum(file.stat().st_size for file in path.iterdir() if file.is_file())
        return SimpleNamespace(free=free - written)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_args: False)
    authority = SimpleNamespace(access="readonly", investigation=False)
    prepared, refused = inputs.start_inputs(ctx, authority, "new-start", [{"root": "task_drive", "path": str(source)}], None)
    kept = list(inputs._retained_root(ctx, "new-start").rglob(source.name))
    assert len(kept) == 1 and kept[0].read_bytes() == source.read_bytes(), refused
    if shortfall:
        assert prepared == inputs.NO_INPUTS
        result = json.loads(refused.text)
        assert result["definitely_unrun"] and result["reason"] == "input_files_unavailable"
        [failed] = result["input_files"]
        assert failed["status"] == "copy_failed"
        assert str(dest.resolve()) in failed["detail"] and f"{shortfall} bytes before" in failed["detail"]
        assert not list(dest.rglob("*"))
    else:
        assert refused is None
        [receipt] = prepared.selected
        assert pathlib.Path(receipt["local"]).read_bytes() == source.read_bytes()
        assert pathlib.Path(receipt["retained"]) == kept[0]
    assert bool(samples) == (reserve == "100")


@pytest.mark.parametrize("write_enospc", [False, True], ids=["measured-drop", "partial-write-enospc"])
def test_scratch_reserve_removes_only_the_interrupted_stream(tmp_path, monkeypatch, write_enospc):
    import errno
    from contextlib import contextmanager
    from types import SimpleNamespace

    from ouroboros import artifact_storage, delegate_readonly_inputs as inputs
    from ouroboros.temp_sweep import is_atomic_temp

    key = "OUROBOROS_HELPER_INPUT_RESERVE_BYTES"
    monkeypatch.delenv(key, raising=False)
    source = tmp_path / "selected.bin"
    data = b"a" * (1024 * 1024 + 7)  # one real stream chunk, plus seven bytes yet to be written
    source.write_bytes(data)
    [retained] = inputs.copy_selection([{"root": "active_workspace", "path": source.name, "source": str(source)}],
                                       tmp_path / "retain-volume")
    scratch = tmp_path / "scratch-volume"
    dest = scratch / inputs.SELECTED_DIR
    completed = dest / retained["sha256"][:inputs.ADDRESS_HEX] / source.name
    completed.parent.mkdir(parents=True)
    completed.write_bytes(b"earlier destination")
    unrelated = dest / "unrelated.txt"
    unrelated.write_bytes(b"keep me")
    monkeypatch.setenv(key, "100")
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_args: False)
    progress = []

    if write_enospc:
        original_open = pathlib.Path.open

        class FullSink:
            def __init__(self, sink):
                self.sink = sink
                self.fileno = sink.fileno
                self.name = sink.name

            def write(self, chunk):
                if self.sink.tell():
                    self.sink.write(chunk[:2])
                    self.sink.flush()
                    raise OSError(errno.ENOSPC, "simulated full scratch volume")
                return self.sink.write(chunk)

            def flush(self):
                self.sink.flush()

        @contextmanager
        def full_sink(handle):
            with handle:
                yield FullSink(handle)

        def open_with_fault(path, mode="r", *args, **kwargs):
            handle = original_open(path, mode, *args, **kwargs)
            if mode == "xb" and path.parent == dest and is_atomic_temp(path.name):
                return full_sink(handle)
            return handle

        monkeypatch.setattr(pathlib.Path, "open", open_with_fault)

    def disk_usage(path):
        assert path == dest.resolve()
        partial = sum(file.stat().st_size for file in path.iterdir() if is_atomic_temp(file.name))
        progress.append(partial)
        threshold = 1024 * 1024 if write_enospc else 0
        return SimpleNamespace(free=93 if partial > threshold else len(data) + 100 - partial)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    with pytest.raises(inputs.InputSelectionError) as refused:
        inputs.copy_selection([retained], scratch)
    [failed] = refused.value.results
    assert failed["status"] == "copy_failed"
    missing = 12 if write_enospc else 14
    assert str(dest.resolve()) in failed["detail"] and f"{missing} bytes during" in failed["detail"]
    assert max(progress) == 1024 * 1024 + (2 if write_enospc else 0)
    assert pathlib.Path(retained["local"]).read_bytes() == data
    assert set(path for path in scratch.rglob("*") if path.is_file()) == {completed, unrelated}
    assert completed.read_bytes() == b"earlier destination" and unrelated.read_bytes() == b"keep me"


def test_scratch_reserve_final_chunk_drop_cleans_up_readonly_source_copy(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import artifact_storage, delegate_readonly_inputs as inputs
    from ouroboros.temp_sweep import is_atomic_temp

    source = tmp_path / "retained.txt"
    data = b"last chunk"
    source.write_bytes(data)
    row = {"root": "active_workspace", "path": source.name, "source": str(source), "local": str(source),
           "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    scratch = tmp_path / "scratch"
    destination = scratch / inputs.SELECTED_DIR
    destination.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_HELPER_INPUT_RESERVE_BYTES", "100")
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_args: False)

    def disk_usage(path):
        assert path == destination.resolve()
        written = sum(file.stat().st_size for file in path.iterdir() if is_atomic_temp(file.name))
        # There is enough space before the one write. The final post-stream check sees the drop.
        return SimpleNamespace(free=93 if written == len(data) else 100 + len(data))

    def unlink_windows_style(path, *args, **kwargs):
        if path.parent == destination and path.exists() and not (path.stat().st_mode & stat.S_IWRITE):
            raise PermissionError("Windows-style refusal to unlink a read-only temporary file")
        return original_unlink(path, *args, **kwargs)

    original_unlink = pathlib.Path.unlink
    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(pathlib.Path, "unlink", unlink_windows_style)
    source.chmod(0o444)
    try:
        with pytest.raises(inputs.InputSelectionError) as refused:
            inputs.copy_selection([row], scratch)
        [failed] = refused.value.results
        assert failed["status"] == "copy_failed"
        assert str(destination.resolve()) in failed["detail"] and "7 bytes during" in failed["detail"]
        assert source.read_bytes() == data and not (source.stat().st_mode & stat.S_IWRITE)
        assert not list(destination.iterdir())
    finally:
        source.chmod(0o644)


@pytest.mark.parametrize("phase", ["staging-mkdir", "address-mkdir", "address-rename"])
@pytest.mark.parametrize("free_after_failure", [93, 100, None], ids=["measured", "no-deficit", "unavailable"])
def test_scratch_reserve_reports_metadata_enospc(tmp_path, monkeypatch, phase, free_after_failure):
    import errno
    from types import SimpleNamespace

    from ouroboros import artifact_storage, delegate_readonly_inputs as inputs

    source = tmp_path / "selected.txt"
    source.write_bytes(b"selected")
    [retained] = inputs.copy_selection(
        [{"root": "active_workspace", "path": source.name, "source": str(source)}], tmp_path / "retain")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    selected = scratch / inputs.SELECTED_DIR
    local = selected / retained["sha256"][:inputs.ADDRESS_HEX] / source.name
    earlier = scratch / "earlier.txt" if phase == "staging-mkdir" else selected / "other-address" / "earlier.txt"
    earlier.parent.mkdir(parents=True, exist_ok=True)
    earlier.write_bytes(b"keep previous bytes")
    retained_path = pathlib.Path(retained["local"])
    retained_path.chmod(0o444)
    fault_path = selected if phase == "staging-mkdir" else local.parent
    mkdir, replace, unlink = pathlib.Path.mkdir, pathlib.Path.replace, pathlib.Path.unlink
    failed = False
    sampled = []

    def no_space():
        nonlocal failed
        failed = True
        raise OSError(errno.ENOSPC, "simulated full scratch volume")

    def mkdir_with_fault(path, *args, **kwargs):
        if path == fault_path and phase != "address-rename":
            no_space()
        return mkdir(path, *args, **kwargs)

    def replace_with_fault(path, target):
        if target == local:
            no_space()
        return replace(path, target)

    def unlink_with_fault(path, *args, **kwargs):
        if path.parent == selected and path.exists() and not path.stat().st_mode & stat.S_IWRITE:
            raise PermissionError("Windows-style refusal to unlink a read-only temporary file")
        return unlink(path, *args, **kwargs)

    def disk_usage(path):
        assert path.is_relative_to(scratch)
        if not path.exists():
            raise FileNotFoundError(path)
        if not failed:
            return SimpleNamespace(free=200)
        sampled.append(path)
        if free_after_failure is None:
            raise OSError(errno.EIO, "space measurement unavailable")
        return SimpleNamespace(free=free_after_failure)

    monkeypatch.setenv("OUROBOROS_HELPER_INPUT_RESERVE_BYTES", "100")
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_args: False)
    monkeypatch.setattr(pathlib.Path, "mkdir", mkdir_with_fault)
    monkeypatch.setattr(pathlib.Path, "replace", replace_with_fault)
    monkeypatch.setattr(pathlib.Path, "unlink", unlink_with_fault)
    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    try:
        with pytest.raises(inputs.InputSelectionError) as refused:
            inputs.copy_selection([retained], scratch)
        [result] = refused.value.results
        assert result["status"] == "copy_failed" and str(fault_path) in result["detail"]
        measured_at = {"staging-mkdir": scratch, "address-mkdir": selected, "address-rename": local.parent}[phase]
        assert sampled == [measured_at]
        if free_after_failure == 93:
            assert "short by 7 bytes during" in result["detail"]
            if measured_at != fault_path:
                assert f"measured at {measured_at}" in result["detail"]
        else:
            assert "measure the byte shortfall" in result["detail"] or "shortfall could not be measured" in result["detail"]
            assert "short by" not in result["detail"]
        assert set(path for path in scratch.rglob("*") if path.is_file()) == {earlier}
        assert earlier.read_bytes() == b"keep previous bytes"
        assert retained_path.read_bytes() == b"selected" and not retained_path.stat().st_mode & stat.S_IWRITE
    finally:
        retained_path.chmod(0o644)


@pytest.mark.parametrize("free_after_clone", [100, 93])
def test_scratch_reserve_checks_clone_without_charging_logical_size(tmp_path, monkeypatch, free_after_clone):
    from types import SimpleNamespace

    from ouroboros import artifact_storage, delegate_readonly_inputs as inputs

    source = tmp_path / "retained.txt"
    data = b"verified input"
    source.write_bytes(data)
    row = {"root": "active_workspace", "path": source.name, "source": str(source), "local": str(source),
           "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    scratch = tmp_path / "scratch"
    selected = scratch / inputs.SELECTED_DIR
    selected.mkdir(parents=True)
    cloned = []

    def clone_file(origin, destination):
        assert origin == source
        destination.write_bytes(data)
        cloned.append(destination)
        return True

    def disk_usage(path):
        assert path == selected
        return SimpleNamespace(free=free_after_clone if cloned else 100)

    monkeypatch.setenv("OUROBOROS_HELPER_INPUT_RESERVE_BYTES", "100")
    monkeypatch.setattr(artifact_storage, "clone_file", clone_file)
    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    if free_after_clone < 100:
        with pytest.raises(inputs.InputSelectionError, match="could not be prepared") as refused:
            inputs.copy_selection([row], scratch)
        assert "short by 7 bytes during" in refused.value.results[0]["detail"]
        assert not list(selected.iterdir())
    else:
        [receipt] = inputs.copy_selection([row], scratch)
        assert pathlib.Path(receipt["local"]).read_bytes() == data
    assert len(cloned) == 1 and not cloned[0].exists()
    assert source.read_bytes() == data


@pytest.mark.parametrize("contained", [False, True], ids=["work-domain", "contained"])
def test_scratch_reserve_leaves_protected_input_readers_in_charge(tmp_path, monkeypatch, contained):
    from types import SimpleNamespace

    from ouroboros import delegate_readonly_inputs as inputs, task_source_store, work_domain

    data = b"protected input"
    identity = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    source = str(tmp_path / "virtual.txt")
    row = {"root": "active_workspace", "path": "virtual.txt", "source": source}
    if contained:
        row["_contained"] = (("container", "task", "file"), identity)

    def measure(path, sink):
        assert path == source and not contained
        sink.write(data)
        return identity

    def iter_source_chunks(*address):
        assert contained and address == ("container", "task", "file")
        yield data

    monkeypatch.setenv("OUROBOROS_HELPER_INPUT_RESERVE_BYTES", "100")
    monkeypatch.setattr(work_domain, "is_work", lambda path: path == source)
    monkeypatch.setattr(work_domain, "measure", measure)
    monkeypatch.setattr(task_source_store, "iter_source_chunks", iter_source_chunks)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: pytest.fail(f"Unexpected reserve check at {path}"))
    [retained] = inputs.copy_selection([row], tmp_path / "retain")
    assert pathlib.Path(retained["local"]).read_bytes() == data

    scratch = tmp_path / "scratch"
    scratch.mkdir()

    def disk_usage(path):
        assert path.is_relative_to(scratch)
        if not path.exists():
            raise FileNotFoundError(path)
        return SimpleNamespace(free=99)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    with pytest.raises(inputs.InputSelectionError) as refused:
        inputs.copy_selection([retained], scratch)
    assert "short by" in refused.value.results[0]["detail"]
    assert pathlib.Path(retained["local"]).read_bytes() == data


def test_reserved_copy_does_not_discard_a_replacement(tmp_path):
    from ouroboros.artifact_storage import discard_copy_temporary

    path = tmp_path / "copy"
    path.write_bytes(b"original")
    owned = path.lstat()
    path.rename(tmp_path / "moved")
    path.write_bytes(b"other writer")
    discard_copy_temporary(path, owned)
    assert path.read_bytes() == b"other writer"
