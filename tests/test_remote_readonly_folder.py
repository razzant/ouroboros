"""A staged run sends the folder it was given; resulting files return there. Transport is in memory."""
from __future__ import annotations

import io
import json
import subprocess
import tarfile
from hashlib import sha1, sha256
from types import SimpleNamespace

import pytest

from ouroboros import remote_workspace
from ouroboros.gateways.claudexor import ClaudexorUnavailable


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout


def _repo(tmp_path):
    root = tmp_path / "project"
    folder = root / "pkg" / "component"
    folder.mkdir(parents=True)
    (root / "conftest.py").write_bytes(b"ROOT_FIXTURE = 1\n")
    (root / "pkg" / "sibling.py").write_bytes(b"SIBLING = 1\n")
    (folder / "mod.py").write_bytes(b"VALUE = 1\n")
    (root / ".gitattributes").write_text("*.txt text\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "seed")
    (folder / "mod.py").write_bytes(b"VALUE = 2\n")           # unstaged checking input
    (folder / "draft.txt").write_bytes(b"untracked input\r\n")  # eligible untracked input
    return root, folder


def _stage(tmp_path, monkeypatch, folder, access, **extra):
    captured = {}

    def fake_send(facts, script, feed, what):
        buf = io.BytesIO()
        feed(buf)
        data = buf.getvalue()
        captured["tar"] = data
        captured["script"] = script
        identity = ""
        with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as tar:
            for member in tar:
                if member.name == "meta/index":
                    captured["index"] = tar.extractfile(member).read()
                if member.name == "meta/identity":
                    identity = tar.extractfile(member).read().decode()
        return ("a" * 40 + "\n" + identity).encode()

    monkeypatch.setattr(remote_workspace, "run_folder", lambda root, key: "/srv/inst/" + key)
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *a, **k: b"")
    monkeypatch.setattr(remote_workspace, "_send", fake_send)
    gateway = SimpleNamespace(
        tunnel={"connection": "vps", "ssh_host": "ouroboros@vps", "remote_root": "/srv",
                "transport_uid": 501, "engine_owner_uid": 501},
        engine_ref={}, engine_version="99.0.0")
    request = {"prompt": "read", "instructions": "", "access": access, "mode": "ask",
               "scope": {"kind": "project", "root": str(folder)}, **extra}
    staged = remote_workspace.staged_request(gateway, request, idempotency_key="inv-scope")
    return staged, captured


def _work_members(captured):
    with tarfile.open(fileobj=io.BytesIO(captured["tar"]), mode="r|") as tar:
        return sorted(m.name[len("work/"):] for m in tar if m.name.startswith("work/") and m.isfile())


@pytest.mark.parametrize(("placement", "access"), [
    (p, a) for p in ("folderless", "ordinary", "explicit_copy", "selected")
    for a in ("full", "workspace_write", "readonly")
] + [("empty_result", "full"), ("git_error", "full")])
def test_remote_investigation_preserves_folderless_scope(tmp_path, monkeypatch, access, placement):
    import json
    import subprocess
    from pathlib import Path

    from ouroboros import delegate_custody as dc
    from ouroboros import execution_domain, skill_catalogue, subagent_work_order, subagent_worktrees
    from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY, candidate_apply_possible
    from ouroboros.remote_engines import RemoteEngineGateway
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from tests.test_investigation_start_roots import _consumer, _folderless, _scratch_files

    scratch, metadata = _folderless(tmp_path)
    ordinary = tmp_path / "ordinary" if placement == "ordinary" else None
    if ordinary:
        ordinary.mkdir()
        (ordinary / "private.txt").write_bytes(b"ordinary input")
    ctx, engine, start = _consumer(tmp_path, monkeypatch, access, workspace=ordinary, metadata=metadata)
    for name, contents in {"candidate/.git/HEAD": b"fixture git data\n",
                           ".gitattributes": b"*.txt text eol=lf\n", "raw.txt": b"fixture\r\n",
                           "denied.txt": b"never copy fixture\n"}.items():
        path = scratch / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    ctx.task_contract = {"resource_policy": {"protected_artifacts": [
        {"id": "fixture-transfer", "paths": [str(scratch / "denied.txt")], "deny": ["copy"]}]}}

    def scratch_files():
        return {name: body for name, body in _scratch_files(scratch).items()
                if not name.startswith("session_scratch_owners/")}

    before = scratch_files()
    engine.stages_workspace = True
    engine.engine_ref = {}
    engine.engine_version = "99.0.0"
    engine.serves = lambda *_: False
    engine.tunnel = {"connection": "vps", "ssh_host": "ouroboros@vps", "remote_root": "/srv",
                     "transport_uid": 501, "engine_owner_uid": 501}
    monkeypatch.setattr(execution_domain, "start_engine", lambda *_a, **_k: ({}, engine))
    monkeypatch.setattr(subagent_work_order, "_own_body_source", lambda *_a: (None, False))
    monkeypatch.setattr(skill_catalogue, "session_skill_reference_dirs", lambda _ctx: [])
    monkeypatch.setattr(remote_workspace, "run_folder", lambda root, key: "/srv/inst/" + key)
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: b"")
    member_names = []
    shipped = {}
    scripts = []

    def stage(_facts, script, feed, _what):
        scripts.append(script)
        stream = io.BytesIO()
        feed(stream)
        with tarfile.open(fileobj=io.BytesIO(stream.getvalue())) as tar:
            member_names.extend(tar.getnames())
            shipped.update({member.name: tar.extractfile(member).read() for member in tar
                            if member.isfile() and member.name.startswith(("work/", "inputs/"))})
            return b"a" * 40 + b"\n" + tar.extractfile("meta/identity").read()

    monkeypatch.setattr(remote_workspace, "_send", stage)
    local_start = engine.start_run

    def start_run(request, *, idempotency_key=""):
        staged = RemoteEngineGateway._prepare_start(engine, request, idempotency_key)
        return local_start(staged, idempotency_key=idempotency_key)

    engine.start_run = start_run
    options = {"directory_strategy": "copy", "scope_paths": ["."]} if placement == "explicit_copy" else {}
    if placement == "selected":
        (ctx.drive_root / "picked.txt").write_bytes(b"selected fixture\n")
        options["input_files"] = [{"root": "runtime_data", "path": "picked.txt"}]
    if placement == "git_error":
        def fail_git(*args, **kwargs):
            raise subprocess.CalledProcessError(128, ["git"], stderr="synthetic disk failure")
        monkeypatch.setattr(subagent_worktrees, "_initialize_standalone_baseline", fail_git)
    result = start(**options)
    if placement == "git_error":
        assert result["reason"] == "execution_snapshot_failed" and result["definitely_unrun"], result
        assert not member_names and not engine.starts
        return
    if placement == "explicit_copy" and access == "readonly":
        assert result["status"] != "started" and not engine.starts, result
        return
    if (ordinary or placement == "explicit_copy") and access != "readonly":
        assert result.get("reason") == "remote_directory_unsupported", result
        assert not member_names and not engine.starts
        return
    assert result["status"] == "started", result
    [request] = engine.starts
    assert request["access"] == access and request["scope"]["ephemeral"] is True
    held = dc.replay(ctx.drive_root)[result["run_id"]]
    if placement == "selected":
        carrier = "scope" if access == "readonly" else "outside_scope_path"
        assert [row["carrier"] for row in result["input_files"]] == [carrier]
        assert [row["carrier"] for row in held.request_event["input_files"]] == [carrier]
    if access == "readonly":
        assert "execution" not in request and not held.snapshot_id
        if placement == "selected":
            assert "inside this run's folder" in request["instructions"]
        return
    assert "evidence-only investigation in a private worktree (execution_root)" in result["note"]
    assert "private copy (execution_root) of authority_target_root" not in result["note"]
    assert request["execution"]["workspaceRoot"] == request["scope"]["root"]
    assert "workspaceKind" not in request["execution"]
    assert "auxiliaryWritableRoots" not in request["execution"]
    assert not any(name.startswith("work/") for name in shipped)
    [manifest] = [name for name in shipped if name.endswith("/inputs.json")]
    assert manifest.startswith("inputs/")
    members = json.loads(shipped[manifest])
    prefix = manifest.removesuffix("inputs.json")
    assert set(shipped) == {manifest, *(prefix + row["local"] for row in members)}
    expected = ({"picked.txt": b"selected fixture\n"} if placement == "selected" else
                {"notes.txt": b"own notes\n", "brief.md": b"parent brief\n", "HEAD": b"fixture git data\n",
                 ".gitattributes": b"*.txt text eol=lf\n", "raw.txt": b"fixture\r\n"})
    assert {Path(row["source"]).name: shipped[prefix + row["local"]] for row in members} == expected
    for row in members:
        assert sha256(shipped[prefix + row["local"]]).hexdigest() == row["sha256"]
    instructions = request["instructions"]
    assert "standalone worktree" in instructions and "linked worktree of the author's" not in instructions
    if placement == "selected":
        assert "inside this run's folder" not in instructions and " in this folder," not in instructions
        assert "in the separate staged input directory mapped by HOST PATH MAP below" in instructions
    if access == "full":
        assert f"-> /srv/inst/{held.invocation_id}/scratch" in instructions
        assert f"/srv/inst/{held.invocation_id}/scratch" in scripts[0]
    else:
        assert "choose a temp directory on the remote host outside every Git working tree" in instructions
    assert "package-downloads/uv" not in instructions
    assert "not mounted on this remote engine" in instructions
    assert held.authority_source == INVESTIGATION_AUTHORITY and not candidate_apply_possible(held)
    private = Path(held.execution_root)
    assert private != scratch and (private / ".git").is_dir()
    assert sorted(path.name for path in private.iterdir()) == [".git"]
    from ouroboros.delegate_continuation import _adopted_snapshot

    adopted, code, detail = _adopted_snapshot(held, SimpleNamespace(access=access))
    assert not code and not detail
    assert adopted is not None and adopted.standalone
    assert adopted.path == str(private)
    assert scratch_files() == before
    if placement != "empty_result":
        (private / "found.md").write_bytes(b"test result\n")
        (private / ".review-evidence").mkdir()
        (private / ".review-evidence" / "proof.txt").write_bytes(b"test proof\n")
    assert dc.emit(ctx.drive_root, dc.SETTLED, {"run_id": held.run_id, "state": "succeeded"})
    captured = capture_terminal_patch_for_drive(ctx.drive_root, dc.replay(ctx.drive_root)[held.run_id])
    assert captured["disposition"] == dc.EVIDENCE_RETAINED and not private.exists(), captured
    if placement == "empty_result":
        assert not captured.get("patch_artifact") or Path(captured["patch_artifact"]).stat().st_size == 0
    else:
        assert "found.md" in Path(captured["patch_artifact"]).read_text()
        assert captured["named_evidence"]["status"] == "retained"
    assert scratch_files() == before


def test_a_readonly_helper_stages_only_the_subfolder_it_selected(tmp_path, monkeypatch):
    _root, folder = _repo(tmp_path)
    staged, captured = _stage(tmp_path, monkeypatch, folder, "readonly")
    assert staged["scope"]["root"] == "/srv/inst/inv-scope/work" and staged["scope"]["ephemeral"] is True
    assert "execution" not in staged
    # Only the selected subfolder's own files travel; the enclosing worktree and its sibling stay here.
    assert _work_members(captured) == ["draft.txt", "mod.py"]
    assert ".git/info/attributes" in captured["script"]
    expected = sha1(b"blob 17\0untracked input\r\n").hexdigest().encode()
    assert b"100644 " + expected + b" 0\tdraft.txt" in captured["index"].split(b"\0")


def test_a_readonly_helper_at_the_worktree_root_still_stages_the_whole_filtered_copy(tmp_path, monkeypatch):
    root, _folder = _repo(tmp_path)
    staged, captured = _stage(tmp_path, monkeypatch, root, "readonly")
    assert staged["scope"]["root"] == "/srv/inst/inv-scope/work"
    assert ".git/info/attributes" not in captured["script"]
    assert _work_members(captured) == [".gitattributes", "conftest.py", "pkg/component/draft.txt", "pkg/component/mod.py", "pkg/sibling.py"]


def test_an_explicit_whole_copy_and_a_subfolder_have_distinct_bindings(tmp_path, monkeypatch):
    root, folder = _repo(tmp_path)
    whole = {"copy_root": str(root), "folder": [], "snapshot_id": "snap", "provenance": "copy"}
    _, captured = _stage(tmp_path, monkeypatch, root, "workspace_write", mode="agent", _prepared_copy=whole)
    assert _work_members(captured) == [".gitattributes", "conftest.py", "pkg/component/draft.txt", "pkg/component/mod.py", "pkg/sibling.py"]
    for missing in ({"root": str(root), "snapshot_id": "snap"}, None):
        with pytest.raises(ClaudexorUnavailable) as refused:
            _stage(tmp_path, monkeypatch, folder, "workspace_write", mode="agent",
                   **({"_prepared_copy": missing} if missing else {}))
        assert refused.value.code == "remote_snapshot_mismatch"


def test_a_starting_folders_result_comes_home_at_once_and_what_its_project_ignores_follows_when_there_is_room(
        tmp_path, monkeypatch):
    """An ordinary new file comes home in the patch at once; a log its project ignores waits on the host only for
    room here, then the reconcile sweep brings it into the run's capture, the local copy already gone, with no model
    run and the capture's patch untouched; the capture block's readers open its very bytes."""
    from pathlib import Path

    from ouroboros import delegate_custody as dc
    from ouroboros import delegate_custody_current as current
    from ouroboros import remote_deadline, remote_engines, skill_catalogue, subagent_work_order
    from ouroboros import remote_returns as returns
    from ouroboros.task_results import write_task_result
    from tests.test_remote_returns import _framed, _tar_bytes

    root, folder = _repo(tmp_path)
    (root / ".gitignore").write_text("*.log\n")
    monkeypatch.setattr(subagent_work_order, "_own_body_source", lambda *_a: (None, False))
    monkeypatch.setattr(skill_catalogue, "session_skill_reference_dirs", lambda _ctx: [])
    sources = subagent_work_order.session_host_sources(
        SimpleNamespace(), SimpleNamespace(stages_workspace=True), SimpleNamespace(scope_root="", sources=()),
        target_root=str(folder), source_root=str(folder),
        snapshot=SimpleNamespace(snapshot_id="snap", path=str(folder), copy_root=str(root)))
    assert sources["_prepared_copy"] == {"snapshot_id": "snap", "copy_root": str(root), "folder": ["pkg", "component"],
                                         "provenance": "start_folder"}
    execution = {"isolation": "live", "delegated": True, "workspaceRoot": str(folder)}
    request = {"prompt": "read", "instructions": "", "access": "workspace_write", "mode": "agent",
               "scope": {"kind": "project", "root": str(folder)}, "execution": execution, **sources}
    drive = tmp_path / "drive"
    drive.mkdir()
    write_task_result(drive, "root", "running", root_task_id="root")
    assert dc.record_start_requested(drive, run_id="", task_id="child", root_task_id="root", invocation_id="inv-scope",
                                     idempotency_key="inv-scope", max_seconds=60, request=request, project_id="",
                                     project_owned=False, route="test", daemon_store_id="fixture-store")
    assert current.publish(drive, {"event_id": "started", "ts": "2026-11-26T00:00:00Z", "type": dc.STARTED,
                                   "invocation_id": "inv-scope", "run_id": "run-scope", "task_id": "child"})
    event = current.run(drive, "run-scope").request_event
    assert "request" not in event and event["request_shape"]["prepared_copy"] == sources["_prepared_copy"]
    staged, captured = _stage(tmp_path, monkeypatch, folder, "workspace_write", mode="agent", execution=execution, **sources)
    assert _work_members(captured) == ["draft.txt", "mod.py"] and ".git/info/attributes" in captured["script"]
    assert staged["execution"]["workspaceRoot"] == "/srv/inst/inv-scope/work"

    listed, asked = b"draft.txt\0mod.py\0found.md\0run.log\0", {}
    made = {"found.md": b"made remotely\n", "run.log": b"noise\n"}

    def created(name):
        data = made[name]
        blob = sha1(b"blob %d\0" % len(data) + data).hexdigest()
        return (f"diff --git a/{name} b/{name}\nnew file mode 100644\nindex {'0' * 40}..{blob}\n--- /dev/null\n"
                f"+++ b/{name}\n@@ -0,0 +1 @@\n+").encode() + data

    def step(_host, script, sink, what, feed=None):
        fed = io.BytesIO()
        if feed is not None:
            feed(fed)
        asked[what] = (script, [raw.decode() for raw in fed.getvalue().split(b"\0") if raw])
        if what == "Listing the run's result names":
            sink.write(listed)
        elif what == "Reading the run's result":
            new = [name for name in asked[what][1] if name in made]
            sink.write(b"%016d\n" % sum(len(made[name]) for name in new) + b"".join(created(name) for name in new))
        elif what == "Sizing the run's ignored outputs":  # the host's walk of each name it is asked to size
            sink.write(b"".join(b"E\t0\t%s\0f\t%d\t%s\0" % (name.encode(), len(made[name]), name.encode())
                                for name in asked[what][1]) + b"Z\t0\t\0")
        elif what == "Reading the run's ignored outputs":  # the envelope its script asks for: frames, else a tar
            members = [(name, "f", made[name]) for name in asked[what][1]]
            sink.write(_framed(members) if 'sh -c "$F"' in script else
                       _tar_bytes([("./" + name, kind, data) for name, kind, data in members]))
        return SimpleNamespace(code=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(returns, "host_step", step)
    monkeypatch.setattr(returns, "_hold_path", lambda invocation, root=None: tmp_path / "holds" / f"{invocation}.json")
    free = [40_000]  # room for the patch here, none yet for run.log's stream
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: free[0])
    monkeypatch.setattr(remote_workspace, "_bound_host", lambda _ref, **_k: {"connection": "vps", "ssh_host": "u@h", "remote_root": "/srv"})
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: f"{'a' * 40}\n{'b' * 64}\n".encode())
    monkeypatch.setattr(remote_engines, "run_ssh", lambda *_a, sink=None, **_k: sink.write(b""))
    monkeypatch.setattr(remote_deadline, "note_returned", lambda *_a, **_k: None)
    entry = SimpleNamespace(execution_root=str(folder), invocation_id="inv-scope", snapshot_id="snap", request_event=event)
    cap = dc.delegated_capture_dir(drive, "child", "snap")  # where the sweep finds this run's capture again
    result = remote_workspace.mirror_result(entry, {"kind": "remote", "connection": "vps"}, cap)
    assert result["state"] == "applied", result
    assert (folder / "found.md").read_bytes() == made["found.md"] and not (root / "found.md").exists()
    script, kept = asked["Reading the run's result"]
    assert kept == ["draft.txt", "mod.py", "found.md"]
    assert sha1(b"blob %d\0" % len(listed) + listed).hexdigest() in script
    assert b"noise" not in Path(result["patch"]).read_bytes() and not (folder / "run.log").exists()
    assert returns.unreturned("inv-scope") == [
        {**returns.owed("run.log", 6, returns.NO_ROOM), "retry_ignored_output": True},
    ]  # only this ordinary output waits for room
    from ouroboros import artifacts
    from ouroboros.delegate_collection import capture_readers
    from ouroboros.tools.delegate_integration import _capture_block

    view = SimpleNamespace(task_id="child", invocation_id="inv-scope", baseline_sha="a" * 40,
                           execution_root=str(folder), target_root=str(folder), authority_source="", patch_disposed="")
    shown = _capture_block(view, cap, {"status": "ready_with_changes"})["returned_outputs"]
    # The whole return already wrote the capture's manifest: it declares no output yet, and one waits for room.
    assert shown["waiting_for_room"] == 1 and shown["count"] == 0 and shown["files"] == []
    assert shown["folder"] == "pkg/component" and shown["manifest_read"] == {
        "root": "artifact_store", "path": f"delegated_runs/{cap.name}/{returns.RETURNED_MANIFEST}"}
    assert json.loads((cap / returns.RETURNED_MANIFEST).read_text())["files"] == []
    patch = (cap / remote_workspace.RESULT_PATCH_NAME).read_bytes()
    root.rename(tmp_path / "project-gone")  # the original location is no longer available to the collector
    assert not root.exists()
    free[0] = 2 << 20
    row = SimpleNamespace(run_id="run-scope", task_id="child", invocation_id="inv-scope", capture_id="",
                          snapshot_task_id="", snapshot_id="snap", engine_ref={"kind": "remote", "connection": "vps"},
                          remote_copy_retired=False, settled=True, patch_captured=True, patch_disposed="",
                          superseded_by="", review_owned=False, request_event=event)
    assert remote_workspace.room_owed(drive, row)
    outcomes = remote_workspace.retire_settled_copies(drive, [row])
    assert outcomes[0] == {"run_id": "run-scope", "task_id": "child", "action": "remote_files_returned",
                           "state": "returned", "returned": ["run.log"], "waiting": 0}, outcomes
    assert outcomes[1]["action"] == "remote_copy_kept"  # its result is still the parent's to decide
    assert returns.hold("inv-scope") == "" and not remote_workspace.room_owed(drive, row)
    assert (cap / remote_workspace.RESULT_PATCH_NAME).read_bytes() == patch  # the capture's patch is as it was
    manifest = json.loads((cap / returns.RETURNED_MANIFEST).read_text())
    rows = [(item["path"], item["bytes"], item["sha256"]) for item in manifest["files"]]
    assert manifest["folder"] == "pkg/component" and rows == [("run.log", 6, sha256(b"noise\n").hexdigest())]
    block = _capture_block(view, cap, {"status": "ready_with_changes"})
    shown = block["returned_outputs"]
    assert shown["count"] == 1 and shown["waiting_for_room"] == 0 and shown["folder"] == "pkg/component"
    assert shown["files"][0]["sha256"] == sha256(b"noise\n").hexdigest()
    # The run's own reader opens it by its artifact-store path, a successor by the absolute one: the same bytes.
    own = artifacts.delegated_capture_read_target(drive, "child", shown["files"][0]["read"]["path"], tmp_path / "other")
    assert own.read_bytes() == b"noise\n"
    other = capture_readers(block, view, "successor")["returned_outputs"]["files"][0]["read"]["path"]
    assert Path(other).read_bytes() == b"noise\n"


def test_a_result_that_moves_and_deletes_files_applies_and_only_the_names_that_stay_are_proven_on_disk(
        tmp_path, monkeypatch):
    """The collector's patch never renames (``--no-renames``): moving «Отчёт.md» to «Итог.md» is a deletion and a
    creation, and «Старое.md» is deleted. Git applies it to an ordinary copy; the names that stay are proven there with
    their own spellings and the deleted ones are never asked for, so delivery completes; the same result read again is
    already applied."""
    from pathlib import Path

    from ouroboros import remote_returns as returns
    from tests.test_remote_returns import Host, _mirror_stage

    files = {"Отчёт.md": b"report\n", "Старое.md": b"old\n", "README.md": b"readme\n"}
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for name, body in files.items():
        (scratch / name).write_bytes(body)
    _git(scratch, "init", "-q")
    _git(scratch, "add", "-A")
    _git(scratch, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    _git(scratch, "mv", "Отчёт.md", "Итог.md")
    _git(scratch, "rm", "-q", "Старое.md")
    patch = subprocess.run(["git", "diff-index", "--cached", "-p", "--binary", "--full-index", "--no-color",
                            "--no-ext-diff", "--no-textconv", "--no-renames", "HEAD"],
                           cwd=str(scratch), check=True, capture_output=True).stdout
    (tmp_path / "result.patch").write_bytes(patch)
    assert returns.patch_deletions(tmp_path / "result.patch") == [False, True, True]  # Итог, Отчёт, Старое
    monkeypatch.setattr(returns, "_hold_path", lambda invocation, root=None: tmp_path / "holds" / f"{invocation}.json")
    top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, Host([], {}, patch=patch, postimage_bytes=7),
                                               nested=False)
    for name, body in files.items():
        (top / name).write_bytes(body)
    done = mirror()
    assert done["state"] == "applied" and done["patch_state"] == "applied", done
    assert sorted(path.name for path in top.iterdir()) == ["README.md", "Итог.md"] and len(noted) == 1
    assert (top / "Итог.md").read_bytes() == b"report\n"
    again = mirror()  # Git's reverse check finds it in; the deleted names are still never asked for on disk
    assert again["state"] == "already_applied" and again["patch_state"] == "already_applied", again
    assert Path(again["patch"]).read_bytes() == patch


def test_automatic_lineage_honors_artifact_read_and_release_authority(tmp_path, monkeypatch):
    """Automatic folderless lineage staging uses ordinary read_admission (including released and pending
    artifacts across canonical and child-drive artifact stores) while preserving permitted local task ancestry."""
    from pathlib import Path

    from ouroboros import execution_domain, payload_release_state as release_state, skill_catalogue, subagent_work_order
    from ouroboros.remote_engines import RemoteEngineGateway
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from tests.test_investigation_start_roots import _consumer, _folderless

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "full", metadata=metadata)
    data = Path(ctx.drive_root)
    parent_store = data / "task_results" / "artifacts" / "parent"
    parent_store.mkdir(parents=True)
    kept = parent_store / "kept.txt"
    kept.write_bytes(b"permitted parent artifact\n")
    released = parent_store / "released.bin"
    released.write_bytes(b"stale released bytes\n")
    pending = parent_store / "pending.bin"
    pending.write_bytes(b"pending release bytes\n")
    patch_document(data, "parent", lambda doc: {
        **(doc or {}),
        release_state.KEY: {
            "offers": {},
            "operations": {
                "op-pending": {
                    "state": "moving", "staging": "st-1",
                    "files": [{"path": "pending.bin", "slot": "0"}],
                },
            },
            "released": {
                "released.bin": {
                    "at": "2026-12-01T00:00:00Z", "operation": "op-done",
                    "bytes": len(released.read_bytes()), "sha256": sha256(released.read_bytes()).hexdigest(),
                },
            },
        },
    })
    # Also place a released child-drive artifact replica under task_drive to prove task_drive cannot bypass release.
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent")
    child_replica = scratch / "task_results" / "artifacts" / "child" / "child_released.bin"
    child_replica.parent.mkdir(parents=True)
    child_replica.write_bytes(b"child replica of released bytes\n")
    patch_document(data, "child", lambda doc: {
        **(doc or {}),
        release_state.KEY: {
            "offers": {}, "operations": {},
            "released": {
                "child_released.bin": {
                    "at": "2026-12-01T00:00:00Z", "operation": "op-child",
                    "bytes": len(child_replica.read_bytes()), "sha256": sha256(child_replica.read_bytes()).hexdigest(),
                },
            },
        },
    })

    engine.stages_workspace = True
    engine.engine_ref = {}
    engine.engine_version = "99.0.0"
    engine.serves = lambda *_: False
    engine.tunnel = {"connection": "vps", "ssh_host": "ouroboros@vps", "remote_root": "/srv",
                     "transport_uid": 501, "engine_owner_uid": 501}
    monkeypatch.setattr(execution_domain, "start_engine", lambda *_a, **_k: ({}, engine))
    monkeypatch.setattr(subagent_work_order, "_own_body_source", lambda *_a: (None, False))
    monkeypatch.setattr(skill_catalogue, "session_skill_reference_dirs", lambda _ctx: [])
    monkeypatch.setattr(remote_workspace, "run_folder", lambda root, key: "/srv/inst/" + key)
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: b"")
    shipped = {}

    def stage(_facts, _script, feed, _what):
        stream = io.BytesIO()
        feed(stream)
        with tarfile.open(fileobj=io.BytesIO(stream.getvalue())) as tar:
            shipped.update({member.name: tar.extractfile(member).read() for member in tar
                            if member.isfile() and member.name.startswith(("work/", "inputs/"))})
            return b"a" * 40 + b"\n" + tar.extractfile("meta/identity").read()

    monkeypatch.setattr(remote_workspace, "_send", stage)
    local_start = engine.start_run
    engine.start_run = lambda req, *, idempotency_key="": local_start(
        RemoteEngineGateway._prepare_start(engine, req, idempotency_key), idempotency_key=idempotency_key)

    result = start()
    assert result["status"] == "started", result
    [manifest] = [name for name in shipped if name.endswith("/inputs.json")]
    members = json.loads(shipped[manifest])
    prefix = manifest.removesuffix("inputs.json")
    staged_names = {Path(row["source"]).name: shipped[prefix + row["local"]] for row in members}
    assert staged_names == {
        "notes.txt": b"own notes\n",
        "brief.md": b"parent brief\n",
        "kept.txt": b"permitted parent artifact\n",
    }, staged_names


@pytest.mark.parametrize("outcome", ["changes_and_evidence", "empty_result"])
def test_remote_folderless_investigation_returns_result_and_evidence_through_mirror_result(
        tmp_path, monkeypatch, outcome):
    """Harmless synthetic control exercising the supported remote result return path for a folderless
    evidence-only investigation: mirror_result brings back both the remote diff and .review-evidence/ into
    the empty standalone private copy before capture retains evidence and removes the copy."""
    from pathlib import Path

    from ouroboros import delegate_custody as dc
    from ouroboros import (execution_domain, remote_deadline, remote_engines, remote_returns as returns,
                           skill_catalogue, subagent_work_order)
    from ouroboros.remote_engines import RemoteEngineGateway
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch
    from tests.test_investigation_start_roots import _consumer, _folderless, _scratch_files
    from tests.test_remote_returns import _framed, _tar_bytes

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "full", metadata=metadata)
    (ctx.drive_root / "picked.txt").write_bytes(b"selected fixture\n")

    def scratch_files():
        return {name: body for name, body in _scratch_files(scratch).items()
                if not name.startswith("session_scratch_owners/")}

    before = scratch_files()
    remote_ref = {"kind": "remote", "connection": "vps", "ssh_host": "ouroboros@vps",
                  "engine_home": "/srv/engine", "store": "store-1", "principal": "p-1", "remote_root": "/srv"}
    engine.stages_workspace = True
    engine.engine_ref = dict(remote_ref)
    engine.engine_version = "99.0.0"
    engine.serves = lambda *_: False
    engine.tunnel = {"connection": "vps", "ssh_host": "ouroboros@vps", "remote_root": "/srv",
                     "transport_uid": 501, "engine_owner_uid": 501}
    monkeypatch.setattr(execution_domain, "start_engine", lambda *_a, **_k: ({"engine_ref": dict(remote_ref)}, engine))
    monkeypatch.setattr(subagent_work_order, "_own_body_source", lambda *_a: (None, False))
    monkeypatch.setattr(skill_catalogue, "session_skill_reference_dirs", lambda _ctx: [])
    monkeypatch.setattr(remote_workspace, "run_folder", lambda root, key: "/srv/inst/" + key)
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: b"")

    def stage(_facts, _script, feed, _what):
        stream = io.BytesIO()
        feed(stream)
        with tarfile.open(fileobj=io.BytesIO(stream.getvalue())) as tar:
            return b"a" * 40 + b"\n" + tar.extractfile("meta/identity").read()

    monkeypatch.setattr(remote_workspace, "_send", stage)
    local_start = engine.start_run
    engine.start_run = lambda req, *, idempotency_key="": local_start(
        RemoteEngineGateway._prepare_start(engine, req, idempotency_key), idempotency_key=idempotency_key)

    result = start(input_files=[{"root": "runtime_data", "path": "picked.txt"}])
    assert result["status"] == "started", result
    held = dc.replay(ctx.drive_root)[result["run_id"]]
    assert held.engine_ref == remote_ref
    private = Path(held.execution_root)
    assert sorted(path.name for path in private.iterdir()) == [".git"]  # nothing pre-written locally

    finding = b"remote finding\n"
    proof = b"remote proof\n"
    finding_blob = sha1(b"blob %d\0" % len(finding) + finding).hexdigest()
    finding_patch = (f"diff --git a/found.md b/found.md\nnew file mode 100644\nindex {'0' * 40}..{finding_blob}\n"
                     "--- /dev/null\n+++ b/found.md\n@@ -0,0 +1 @@\n+remote finding\n").encode()
    steps = []

    def host_step(_host, _script, sink, what, feed=None):
        steps.append(what)
        if what == "Reading the run's result":
            if outcome == "empty_result":
                sink.write(b"%016d\n" % 0)
            else:
                sink.write(b"%016d\n" % len(finding) + finding_patch)
        return SimpleNamespace(code=0, stdout=b"", stderr=b"")

    def fake_run_ssh(_host, script, *, sink=None, what="", **_kwargs):
        steps.append(what)
        if sink is not None and outcome != "empty_result":
            members = [(".review-evidence/proof.txt", "f", proof)]
            sink.write(_framed(members) if 'sh -c "$F"' in script else _tar_bytes(members))
        return SimpleNamespace(code=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(returns, "host_step", host_step)
    monkeypatch.setattr(returns, "_hold_path", lambda invocation, root=None: tmp_path / "holds" / f"{invocation}.json")
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: 2 << 20)
    monkeypatch.setattr(remote_workspace, "_bound_host",
                        lambda _ref, **_k: {"connection": "vps", "ssh_host": "ouroboros@vps", "remote_root": "/srv"})
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: f"{'a' * 40}\n{'b' * 64}\n".encode())
    monkeypatch.setattr(remote_engines, "run_ssh", fake_run_ssh)
    monkeypatch.setattr(remote_deadline, "note_returned", lambda *_a, **_k: None)

    assert dc.emit(ctx.drive_root, dc.SETTLED, {"run_id": held.run_id, "state": "succeeded"})
    captured = capture_terminal_patch_for_drive(ctx.drive_root, dc.replay(ctx.drive_root)[held.run_id])
    assert "Reading the run's result" in steps
    assert any("evidence" in step for step in steps)
    assert captured["disposition"] == dc.EVIDENCE_RETAINED and not private.exists(), captured
    if outcome == "empty_result":
        assert captured["status"] == "ready_no_changes"
        assert not captured.get("patch_artifact")
    else:
        assert captured["status"] == "ready_with_changes"
        patch_text = Path(captured["patch_artifact"]).read_text()
        assert "found.md" in patch_text and "remote finding" in patch_text
        assert captured["named_evidence"]["status"] == "retained"
        retained = Path(captured["named_evidence"]["evidence_dir"]) / "files" / ".review-evidence" / "proof.txt"
        assert retained.read_bytes() == proof
        assert "INTEGRATE_DELEGATED_INVESTIGATION_EVIDENCE" in _integrate_delegated_patch(ctx, held.run_id, "apply", "no")
    assert scratch_files() == before


def test_remote_workspace_write_with_auxiliary_roots_maps_scratch_and_caches_without_conflicts(tmp_path, monkeypatch):
    """When a remote workspace_write route negotiates auxiliaryWritableRoots, scratch and caches stay
    mapped via aux/0..3 and selected input instructions still avoid conflicting 'in this folder' wording."""
    from ouroboros import execution_domain, skill_catalogue, subagent_work_order
    from ouroboros.remote_engines import RemoteEngineGateway
    from tests.test_investigation_start_roots import _consumer, _folderless

    _scratch, metadata = _folderless(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    (ctx.drive_root / "picked.txt").write_bytes(b"selected fixture\n")
    caps = engine.agent_capabilities()
    caps["harnesses"][0]["accessControl"] = {"auxiliaryWritableRoots": True}
    engine.agent_capabilities = lambda: caps
    engine.stages_workspace = True
    engine.engine_ref = {}
    engine.engine_version = "99.0.0"
    engine.serves = lambda *_: False
    engine.tunnel = {"connection": "vps", "ssh_host": "ouroboros@vps", "remote_root": "/srv",
                     "transport_uid": 501, "engine_owner_uid": 501}
    monkeypatch.setattr(execution_domain, "start_engine", lambda *_a, **_k: ({}, engine))
    monkeypatch.setattr(subagent_work_order, "_own_body_source", lambda *_a: (None, False))
    monkeypatch.setattr(skill_catalogue, "session_skill_reference_dirs", lambda _ctx: [])
    monkeypatch.setattr(remote_workspace, "run_folder", lambda root, key: "/srv/inst/" + key)
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: b"")

    def stage(_facts, _script, feed, _what):
        stream = io.BytesIO()
        feed(stream)
        with tarfile.open(fileobj=io.BytesIO(stream.getvalue())) as tar:
            return b"a" * 40 + b"\n" + tar.extractfile("meta/identity").read()

    monkeypatch.setattr(remote_workspace, "_send", stage)
    local_start = engine.start_run
    engine.start_run = lambda req, *, idempotency_key="": local_start(
        RemoteEngineGateway._prepare_start(engine, req, idempotency_key), idempotency_key=idempotency_key)

    result = start(input_files=[{"root": "runtime_data", "path": "picked.txt"}])
    assert result["status"] == "started", result
    [request] = engine.starts
    aux = request["execution"]["auxiliaryWritableRoots"]
    assert len(aux) == 4 and aux[0].endswith("/aux/0")
    assert f"-> {aux[0]}" in request["instructions"]
    assert "inside this run's folder" not in request["instructions"]
    assert " in this folder," not in request["instructions"]
    assert "not mounted on this remote engine" not in request["instructions"]
