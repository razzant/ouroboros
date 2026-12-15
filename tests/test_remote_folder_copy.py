"""A folderless investigation on a remote engine (#4916): its prepared folder travels to the engine's host as plain
files (``remote_directory``), the engine works in its own private copy of it, and every file the run creates comes
home as an ordinary task file under a name bound to its bytes (``delegate_folder_results.publish_results``): its
basename with its digest's first 12 hex digits, which Files offers and a Continue selects, and no write changes.

Every start goes through the registered ``delegate_start`` handler with the configured session row; only the engine
and the SSH transport are doubles, so this is no live remote qualification.
"""
from __future__ import annotations

import errno
import io
import json
import os
import tarfile
from hashlib import sha256
from pathlib import Path

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import remote_retirement, remote_workspace
from ouroboros.artifacts import immutable_artifact_name
from ouroboros.delegate_start_instructions import FOLDER_RESULTS
from tests._investigation_consumer import (
    FUTURE_REPORT, SAMPLE_MARKER, _assert_unstaged_refusal, _consumer, _folderless, _sample_inputs, _scratch_files,
    _task_input,
)

REF = {"kind": "remote", "connection": "vps", "ssh_host": "ouroboros@vps", "engine_home": "/srv/claudexor",
       "store": "store-1", "principal": "uid=501", "remote_root": "/srv"}
REPORT = b"# Findings\n\nThe table has 3 rows; the total is 42.\n"
FIGURE = bytes(range(256)) * 32  # a binary product: every byte value, NUL and CR among them
TABLE = b"name,value\nalpha,1\nbeta,41\n"


def _named(name, body):
    """The task file name a result of ``name`` holding ``body`` takes first: its basename bound to its bytes."""
    return immutable_artifact_name(Path(Path(name).name), sha256(body).hexdigest()[:12])


REPORT_NAME, FIGURE_NAME, TABLE_NAME = _named("report.md", REPORT), _named("figure.png", FIGURE), _named(
    "table.csv", TABLE)


def _remote(tmp_path, monkeypatch, access, *, workspace=None, metadata=None, free=4 << 30):
    """``_consumer`` whose engine is a remote one: staging over SSH and the POST are doubles, every host-side step
    (``RemoteEngineGateway._prepare_start``) is real, and ``_``-prefixed host facts never reach the engine."""
    from ouroboros import delegate_folder_results as results
    from ouroboros import execution_domain, remote_returns, skill_catalogue, subagent_work_order
    from ouroboros.remote_engines import RemoteEngineGateway

    ctx, engine, start = _consumer(tmp_path, monkeypatch, access, workspace=workspace, metadata=metadata)
    engine.stages_workspace, engine.engine_ref, engine.engine_version = True, dict(REF), "99.0.0"
    engine.serves = lambda *_: False
    engine.tunnel = {"connection": "vps", "ssh_host": "ouroboros@vps", "remote_root": "/srv",
                     "transport_uid": 501, "engine_owner_uid": 501}
    engine.custody_root = ctx.drive_root  # where its start phases are recorded, as ``start_engine`` sets it
    monkeypatch.setattr(execution_domain, "start_engine", lambda *_a, **_k: ({"engine_ref": dict(REF)}, engine))
    monkeypatch.setattr(subagent_work_order, "_own_body_source", lambda *_a: (None, False))
    monkeypatch.setattr(skill_catalogue, "session_skill_reference_dirs", lambda _ctx: [])
    monkeypatch.setattr(remote_workspace, "run_folder", lambda root, key: f"{root}/inst/{key}")
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: b"")
    monkeypatch.setattr(remote_returns.ReturnBudget, "_free", lambda self, where=None: free)
    # A publication's room for the bytes that host sent follows the same stand-in, never the author's disk.
    monkeypatch.setattr(results, "_free", lambda where: remote_returns.ReturnBudget._free(None, where))
    sent = {"scripts": [], "names": [], "files": {}, "posted": []}

    def stage(_facts, script, feed, _what):
        sent["scripts"].append(script)
        stream = io.BytesIO()
        feed(stream)
        with tarfile.open(fileobj=io.BytesIO(stream.getvalue())) as tar:
            sent["names"].extend(tar.getnames())
            sent["files"].update({m.name: tar.extractfile(m).read() for m in tar if m.isfile()})
        identity = sent["files"]["meta/identity"]
        if "printf '%s\\n' directory" in script:  # a folder copy's marker, written last
            return b"directory\n" + identity + b"\n"
        return b"a" * 40 + b"\n" + identity  # a staged Git copy's: its baseline, then its identity

    monkeypatch.setattr(remote_workspace, "_send", stage)
    local_start = engine.start_run

    def start_run(request, *, idempotency_key=""):
        staged = RemoteEngineGateway._prepare_start(engine, request, idempotency_key)
        posted = {key: value for key, value in staged.items() if not str(key).startswith("_")}  # as start_run POSTs
        sent["posted"].append(posted)
        sent["staged"] = staged
        return local_start(posted, idempotency_key=idempotency_key)

    engine.start_run = start_run
    return ctx, engine, start, sent


def _product(engine, entries):
    """The run's ``files`` work product: ``{path: (before, after)}`` bytes or None, as the engine lists them; every
    artifact read is kept in ``engine.requested``."""
    bodies, rows, engine.requested = {}, [], []
    for index, (path, sides) in enumerate(sorted(entries.items())):
        row = {"path": path}
        for side, body in zip(("before", "after"), sides):
            if body is None:
                row[side] = None
                continue
            bodies[f"final/files/{index}/{side}"] = body
            row[side] = {"kind": "file", "sha256": "sha256:" + sha256(body).hexdigest(), "sizeBytes": len(body),
                         "mode": 420, "artifactPath": f"final/files/{index}/{side}"}
        rows.append(row)
    engine.raw = json.dumps({"version": 1, "sourceRoot": engine.starts[-1]["scope"]["root"], "complete": True,
                             "executionRoot": "/engine/envelope", "isolation": "envelope", "scopePaths": ["."],
                             "entries": rows}).encode()

    def stream(rid, path, sink, *, expected=None):
        engine.requested.append(path)
        body = engine.raw if path.endswith("manifest.json") else bodies[path]
        sink.write(body)
        return {"sha256": sha256(body).hexdigest(), "size": len(body)}

    engine.stream_run_artifact = stream


def _results(engine, *, extra=None):
    """What the investigation made: a report and a figure, an unchanged input and its own evidence."""
    _product(engine, {"report.md": (None, REPORT), "out/figure.png": (None, FIGURE),
                      "inputs/selected/table.csv": (TABLE, TABLE),
                      ".review-evidence/run.log": (None, b"checked\n"), **(extra or {})})


def _capture(ctx, held, engine):
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive

    if not custody.replay(ctx.drive_root)[held.run_id].settled:
        assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": held.run_id, "state": "succeeded"})
    try:
        return capture_terminal_patch_for_drive(ctx.drive_root, custody.replay(ctx.drive_root)[held.run_id],
                                                gateway=engine)
    finally:
        custody._CUSTODY.clear()


def _store(ctx):
    from ouroboros.artifacts import task_artifact_dir_path

    return task_artifact_dir_path(ctx.drive_root, "child")


def _root_files(ctx):
    store = _store(ctx)
    return sorted(p.name for p in store.iterdir() if p.is_file() and not p.name.startswith(".")) if store.is_dir() else []


def _card_download(rows, name):
    """The Files card's own test of a root row (``web/modules/result_files.js::projectResultArtifacts``): one path
    part and serving (ready or unstated, no errors, copy status or release), so it links ``artifacts/<name>``."""
    row = rows[name]
    parts = [part for part in str(row.get("relpath") or "").split("/") if part and part != "."]
    return (row.get("kind") != "service_output_version" and len(parts) <= 1
            and str(row.get("status") or "").strip().lower() in ("", "ready")
            and not row.get("errors") and not row.get("copy_status") and not row.get("released"))


def _retire(ctx, held, monkeypatch):
    """One retirement pass over the run's host folder with no engine at hand: what it removed (``retire_staged``)
    and its outcome."""
    from ouroboros import delegate_continuation

    removed = []
    monkeypatch.setattr(remote_retirement, "retire_staged", lambda ref, key: removed.append((ref["connection"], key))
                        or True)
    monkeypatch.setattr(delegate_continuation, "still_continuable", lambda *_a, **_k: False)
    row = custody.replay(ctx.drive_root)[held.run_id]
    try:
        [outcome] = remote_retirement.retire_settled_copies(ctx.drive_root, [row], live_task_ids=set())
    finally:
        custody._CUSTODY.clear()
    return removed, outcome


def _table(ctx):
    (ctx.drive_root / "table.csv").write_bytes(TABLE)
    return [{"root": "runtime_data", "path": "table.csv"}]


def _hashed(monkeypatch):
    """Every file whose bytes are hashed from now on (``stream_artifact_file``, as each reader imports it)."""
    from ouroboros import artifacts, delegate_directory

    seen, real = [], artifacts.stream_artifact_file

    def spy(path, *args, **kwargs):
        seen.append(Path(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(artifacts, "stream_artifact_file", spy)
    monkeypatch.setattr(delegate_directory, "stream_artifact_file", spy)
    return seen


@pytest.mark.parametrize("access", ["workspace_write", "full"])
@pytest.mark.parametrize("selected", [False, True])
def test_the_prepared_folder_travels_as_plain_files_and_the_engine_copies_it(tmp_path, monkeypatch, access, selected):
    scratch, metadata = _folderless(tmp_path)
    before = _scratch_files(scratch)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, access, metadata=metadata)
    result = start(**({"input_files": _table(ctx)} if selected else {}))
    assert result["status"] == "started", result
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    folder = f"/srv/inst/{held.invocation_id}"
    [posted] = sent["posted"]
    assert posted == engine.starts[0] and not [key for key in posted if key.startswith("_")]
    assert posted["execution"] == {"isolation": "envelope", "delegated": True, "workspaceKind": "directory",
                                   "scopePaths": ["."]}
    assert posted["scope"] == {"kind": "project", "root": f"{folder}/work", "ephemeral": True}
    assert (posted["access"], posted["mode"]) == (access, "agent")
    assert sent["staged"]["_staged_folder"] == {"folder": folder, "created": True,
                                                "identity": sent["files"]["meta/identity"].decode()}
    # No Git is made of the folder: plain files under work/, re-hashed on the host before they move into place.
    assert not [name for name in sent["names"] if ".git" in name.split("/")]
    [script] = sent["scripts"]
    assert "for part in work inputs refs;" in script and "printf '%s\\n' directory" in script
    assert "git init" not in script and "git commit" not in script
    staged = Path(held.resource_ref["source_root"])
    assert staged.parent == scratch / "delegated_readonly_inputs"
    local = {f"work/{p.relative_to(staged).as_posix()}": p.read_bytes() for p in staged.rglob("*") if p.is_file()}
    assert {name: body for name, body in sent["files"].items() if name.startswith("work/")} == local
    shipped = {name: body for name, body in sent["files"].items() if name.startswith(("work/", "inputs/"))}
    # A nonempty selection replaces the automatic lineage copies (``INPUT_FILES_CONTRACT``).
    assert (b"own notes\n" in shipped.values(), b"parent brief\n" in shipped.values()) == (not selected,) * 2
    assert (TABLE in shipped.values()) == selected
    note = posted["instructions"]
    assert "REMOTE ENGINE (host fact)" in note and f"private copy of {folder}/work" in note
    assert "come back to the Ouroboros host as its binding describes, and the copy is removed" in note
    # Where returned files go is the publication's own rule: no line sends them to a hidden folder it never publishes.
    assert FOLDER_RESULTS in note and "under .review-evidence/" not in note
    assert f"{staged} -> {folder}/work" in note
    assert "choose a temp directory on the remote host outside every Git working tree" in note
    assert held.engine_ref["kind"] == "remote" and not held.snapshot_id
    assert (held.resource_ref["workspace_kind"], held.resource_ref["strategy"]) == ("directory", "copy")
    assert _scratch_files(scratch) == before  # the source and its selected inputs never change


@pytest.mark.parametrize("access", ["workspace_write", "full"])
def test_an_ordinary_folder_writer_still_refuses_before_anything_is_sent(tmp_path, monkeypatch, access):
    folder = tmp_path / "ordinary"
    folder.mkdir()
    (folder / "private.txt").write_bytes(b"ordinary input\n")
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, access, workspace=folder)
    result = start()
    assert result.get("reason") == "remote_directory_unsupported", result
    assert not sent["scripts"] and not engine.starts


def test_a_readonly_helper_keeps_its_in_place_scope(tmp_path, monkeypatch):
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "readonly", metadata=metadata)
    result = start()
    assert result["status"] == "started", result
    [posted] = sent["posted"]
    assert "execution" not in posted and posted["access"] == "readonly"
    assert "The engine makes its own private copy" not in posted["instructions"]  # the staged readonly copy, as before
    assert "printf '%s\\n' directory" not in sent["scripts"][0]


def test_explicit_ask_on_a_writer_row_sends_selected_files_as_readonly(tmp_path, monkeypatch):
    scratch, metadata = _sample_inputs(tmp_path)
    originals = _scratch_files(scratch)
    _, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    wanted = (SAMPLE_MARKER, "notes.txt")

    result = start(mode="ask", directory_strategy="direct", scope_paths=[], input_files=[_task_input(path) for path in wanted])

    assert result["status"] == "started", result
    [request] = engine.starts
    assert (request["access"], request["mode"]) == ("readonly", "ask")
    assert "execution" not in request and "DIRECTORY COPY" not in request["instructions"]
    manifest = json.loads(sent["files"]["work/inputs.json"])
    assert {row["selected_path"]: sent["files"][f"work/{row['local']}"] for row in manifest} == {
        path: originals[str(Path(path))] for path in wanted}
    assert _scratch_files(scratch) == originals


def test_a_changed_or_foreign_copy_on_the_host_is_never_reused(tmp_path, monkeypatch):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_directory import _marker_identity

    with pytest.raises(ClaudexorUnavailable) as foreign:
        _marker_identity(b"a" * 40 + b"\n" + b"b" * 64 + b"\n", "vps", "/srv/inst/k")  # a staged Git baseline's
    assert foreign.value.code == "remote_stage_changed"
    assert _marker_identity(b"directory\n" + b"c" * 64 + b"\n", "vps", "/srv/inst/k") == "c" * 64
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: b"directory\n" + b"d" * 64 + b"\n")
    result = start()
    assert result.get("reason") == "remote_stage_changed", result
    assert not sent["scripts"] and not engine.starts
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: b"")
    monkeypatch.setattr(remote_workspace, "_send", lambda *_a: b"")
    result = start()
    assert result.get("reason") == "remote_staging_unconfirmed", result
    assert not engine.starts


@pytest.mark.skipif(os.name == "nt", reason="the POSIX host's own script: it needs /bin/sh and executable bits")
@pytest.mark.parametrize("case", ["staged", "full_volume", "mode_changed_on_the_way"])
def test_the_host_stages_a_folder_copy_whole_or_leaves_nothing_there(tmp_path, case):
    """The host's staging of a folder copy (``remote_directory._stage_script``), run by this computer's shell in a
    folder standing in for the host's and fed as ``directory_request`` feeds it: every file, link, folder (an empty
    one too) and owner-executable bit is checked against what was sent, the marker is written in the private incoming
    folder, and only then do the copy and the marker move into place. A volume that fills as the marker is written
    leaves no folder behind (no start received a record to remove it by); a file whose mode changed on the way is
    refused, nothing moved; a copy whose only change is a folder or an executable bit has another identity."""
    import stat
    import subprocess

    from ouroboros import remote_directory

    source = tmp_path / "source"
    (source / "empty").mkdir(parents=True)
    (source / "scripts").mkdir()
    (source / "table.csv").write_bytes(TABLE)
    (source / "scripts" / "run.sh").write_bytes(b"#!/bin/sh\necho 42\n")
    (source / "scripts" / "run.sh").chmod(0o755)

    def staging():
        entries = [("work", "dir", ""), *remote_workspace._folder_entries(source, "work", str(source))]
        meta = {**remote_workspace._inputs_meta(entries), "work_shape": remote_directory._shape(entries)}
        return entries, meta, remote_workspace._identity(b"directory", *(meta[key] for key in sorted(meta)))

    entries, meta, identity = staging()
    if case == "staged":  # the identity covers what the tar carries beyond the blobs and links
        (source / "later").mkdir()
        assert staging()[2] != identity
        (source / "later").rmdir()
        (source / "table.csv").chmod(0o755)
        assert staging()[2] != identity
        (source / "table.csv").chmod(0o644)
        assert staging()[2] == identity
    elif case == "mode_changed_on_the_way":  # after the identity was taken, before the tar reads the file
        (source / "table.csv").chmod(0o755)
    stream = io.BytesIO()
    remote_workspace._tar_feed(None, [], [*meta.items(), ("identity", identity.encode())], members=entries)(stream)
    folder = tmp_path / "host" / "inv"
    script = remote_directory._stage_script(str(folder))
    if case == "full_volume":  # the marker's write fails as on a full volume (ENOSPC)
        script = 'printf() { if [ "$2" = directory ]; then return 28; fi; command printf "$@"; }; ' + script
    run = subprocess.run(["/bin/sh", "-c", script], input=stream.getvalue(), capture_output=True, timeout=60)
    if case != "staged":
        assert run.returncode == (remote_workspace.STAGE_MISMATCH_EXIT if case == "mode_changed_on_the_way"
                                  else 28), run
        assert not folder.exists() and (tmp_path / "host").is_dir(), sorted(map(str, folder.rglob("*")))
        return
    assert run.returncode == 0, run
    assert remote_directory._marker_identity(run.stdout, "vps", str(folder)) == identity
    assert sorted(path.name for path in folder.iterdir()) == [remote_workspace.STAGED_MARKER, "work"]
    work = folder / "work"
    assert (work / "table.csv").read_bytes() == TABLE and (work / "empty").is_dir()
    assert (work / "scripts" / "run.sh").stat().st_mode & stat.S_IXUSR
    assert not (work / "table.csv").stat().st_mode & stat.S_IXUSR


def test_text_and_binary_results_open_from_the_task_files_after_every_copy_is_gone(tmp_path, monkeypatch):
    from ouroboros.task_results import write_task_result
    from tests._task_file_http import task_file_client

    scratch, metadata = _folderless(tmp_path)
    before = _scratch_files(scratch)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    write_task_result(ctx.drive_root, "child", "running", root_task_id="parent", parent_task_id="parent")
    result = start(input_files=_table(ctx))
    assert result["status"] == "started", result
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    _results(engine)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    assert engine.decisions == [{"action": "discard"}]  # the engine's own copy goes; its artifacts stay until retention
    published = {row["source_path"]: row for row in block["published"]}
    assert published["report.md"]["name"] == REPORT_NAME and published["out/figure.png"]["name"] == FIGURE_NAME
    assert {published[path]["outcome"] for path in ("report.md", "out/figure.png")} == {"published"}
    # Each row names its exact bytes for a reader on any drive: the absolute address in the canonical store.
    assert published["report.md"]["read"] == {"root": "artifact_store", "path": str(_store(ctx) / REPORT_NAME)}
    # What a reader opens comes first, the smallest first, then the run's hidden record; the unchanged input (1)
    # never crossed back.
    assert engine.requested == ["final/files/manifest.json", "final/files/3/after", "final/files/2/after",
                                "final/files/0/after"]
    assert published[".review-evidence/run.log"] == {"source_path": ".review-evidence/run.log",
                                                     "outcome": "not_published", "reason": "hidden path"}
    assert "inputs/selected/table.csv" not in published  # an unchanged input is no result
    assert block["status"] == "ready" and "gaps" not in block
    assert _root_files(ctx) == [FIGURE_NAME, REPORT_NAME]
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]
    for path in custody.delegated_capture_dir(ctx.drive_root, "child", held.run_id).glob("after-*"):
        path.unlink()  # the capture's own copies, gone too: the task files stand on their own
    with task_file_client(ctx.drive_root) as http:
        detail = http.get("/api/tasks/child")
        assert detail.status_code == 200, detail.text
        rows = {row.get("name"): row for row in detail.json()["artifacts"] if isinstance(row, dict)}
        for name, body in ((REPORT_NAME, REPORT), (FIGURE_NAME, FIGURE)):
            assert _card_download(rows, name), rows[name]
            served = http.get(f"/api/tasks/child/artifacts/{name}")
            assert served.status_code == 200 and served.content == body, (name, served.status_code)
    assert _scratch_files(scratch) == before and (ctx.drive_root / "table.csv").read_bytes() == TABLE


def test_a_result_name_already_taken_keeps_both_and_names_its_bytes(tmp_path, monkeypatch):
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    store = _store(ctx)
    store.mkdir(parents=True, exist_ok=True)
    (store / "report.md").write_bytes(b"an earlier report\n")
    result = start()
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    _results(engine, extra={"notes/__pycache__/x.cpython-312.pyc": (None, b"\0junk")})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    published = {row["source_path"]: row for row in block["published"]}
    renamed = published["report.md"]["name"]
    assert renamed != "report.md" and renamed.endswith(".md") and sha256(REPORT).hexdigest()[:12] in renamed
    assert (store / "report.md").read_bytes() == b"an earlier report\n" and (store / renamed).read_bytes() == REPORT
    # A name the patch rules leave on the host never crosses back: a final gap, no debt, nothing to let go.
    [junk] = [gap for gap in block["gaps"] if gap["path"] == "notes/__pycache__/x.cpython-312.pyc"]
    assert junk["outcome"] == "kept_by_rule" and junk["note"] and "notes/__pycache__/x.cpython-312.pyc" not in published
    assert "final/files/2/after" not in engine.requested  # its entry, the third by path


def test_a_manifest_bound_to_another_folder_or_naming_outside_it_is_not_captured(tmp_path, monkeypatch):
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    result = start()
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    _results(engine)
    engine.raw = engine.raw.replace(engine.starts[0]["scope"]["root"].encode(), b"/srv/inst/other/work")
    block = _capture(ctx, held, engine)
    assert block["status"] == "failed" and "invalid source" in block["note"], block
    _results(engine, extra={"../escape.md": (None, b"outside\n")})
    block = _capture(ctx, held, engine)
    assert block["status"] == "failed" and "invalid directory manifest entry" in block["note"], block
    assert _root_files(ctx) == [] and engine.decisions == []


@pytest.mark.parametrize("short", ["floor", "ENOSPC", pytest.param("EDQUOT", marks=pytest.mark.skipif(
    not hasattr(errno, "EDQUOT"), reason="no quota error on this platform"))])
def test_a_mac_short_of_room_keeps_the_whole_capture_owed_and_reuses_what_it_verified(tmp_path, monkeypatch, short):
    """Room here is the one shortage that passes by itself, whether this Mac's floor refuses a read or the disk or
    quota fills while its bytes are written: the capture stays owed (transient), nothing is published, recorded or
    owed on the host, and the next try reads only what it has not already verified."""
    from ouroboros import remote_returns

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata,
                                       free=4096 if short == "floor" else 4 << 30)
    result = start()
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    _results(engine)
    if short != "floor":
        _full_here(engine, "final/files/2/after", getattr(errno, short))
    block = _capture(ctx, held, engine)
    assert block["status"] == "failed" and block["retry"] == "transient", block
    assert "out/figure.png" in block["note"] and remote_returns.NO_ROOM in block["note"]
    assert engine.requested == ["final/files/manifest.json", "final/files/3/after", *(  # the small report came
        [] if short == "floor" else ["final/files/2/after"])]
    row = custody.replay(ctx.drive_root)[held.run_id]
    custody._CUSTODY.clear()
    assert not row.patch_captured and not row.patch_disposed and engine.decisions == []
    assert _root_files(ctx) == [] and remote_returns.unreturned(held.invocation_id) == []
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["reason"] == "result_not_disposed" and removed == []
    monkeypatch.setattr(remote_returns.ReturnBudget, "_free", lambda self, where=None: 4 << 30)
    _results(engine)  # and the disk has room again
    engine.requested = []
    block = _capture(ctx, held, engine)  # room again: the same capture, now whole
    assert block["disposition"] == custody.EVIDENCE_RETAINED and _root_files(ctx) == [FIGURE_NAME, REPORT_NAME]
    assert engine.requested == ["final/files/manifest.json", "final/files/2/after", "final/files/0/after"]
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]


def _terminal(engine, rid):
    """The engine's terminal answer for ``rid`` as the body observes it: its state, work product and answer."""
    detail = engine.get_run(rid)
    text = "The findings are in report.md."
    return {**detail, "summary": {**detail["summary"], "runId": rid, "spendUsd": 0.25, "spendEstimated": False},
            "lastSeq": 4, "primaryOutput": {"text": text, "bytes": len(text.encode()), "truncated": False}}


def _let_them_go(invocation_id):
    """The owner's Let them go for the session, through its own handler
    (``POST /api/remote-sessions/<invocation>/release-copy``)."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.engine_connections import api_remote_session_release

    app = Starlette(routes=[Route("/api/remote-sessions/{invocation}/release-copy", api_remote_session_release,
                                  methods=["POST"])])
    with TestClient(app) as http:
        answer = http.post(f"/api/remote-sessions/{invocation_id}/release-copy")
    assert answer.status_code == 200, answer.text
    return answer.json()["released"]


def _sweep(ctx, engine, monkeypatch, removed):
    """One admitted durable reconcile pass as the server's maintenance makes it (``reconcile_orphaned_runs``), the
    run's owner gone and its Continue line ended: the remote engines it attached to, and its outcomes."""
    from ouroboros import delegate_continuation, execution_domain
    from ouroboros.delegate_custody import reconcile_orphaned_runs

    attached = []
    monkeypatch.setattr(execution_domain, "bound_gateway", lambda ref, **_k: attached.append(ref["connection"]) or engine)
    monkeypatch.setattr(delegate_continuation, "still_continuable", lambda *_a, **_k: False)
    monkeypatch.setattr(remote_retirement, "retire_staged", lambda ref, key: removed.append((ref["connection"], key))
                        or True)
    running = lambda: True  # noqa: E731
    try:
        outcomes = reconcile_orphaned_runs(ctx.drive_root, running_task_ids=set(), gateway_factory=lambda: engine,
                                           recoverable_handles=set(), replay_pending=running, observe_pending=running,
                                           attach_remote=running)
    finally:
        custody._CUSTODY.clear()
    return attached, [row for row in outcomes if row.get("run_id")]


def _collected(root, engine, run_id, monkeypatch, *, background):
    """The body's ordinary collection of the run's end: inline, or the maintenance child's capture accepted by the
    next pass (``background``)."""
    from ouroboros import delegate_capture_job, execution_domain, usage_accounting
    from ouroboros.delegate_collection import collect_terminal
    from ouroboros.delegate_custody_current import run as current_run

    monkeypatch.setattr(usage_accounting, "record_subscription_session", lambda *_a, **_k: None)
    if not background:
        return collect_terminal(root, run_id, gateway=engine, detail=_terminal(engine, run_id))
    monkeypatch.setattr(execution_domain, "run_gateway", lambda record, default, **_k: engine)
    first = collect_terminal(root, run_id, gateway=engine, detail=_terminal(engine, run_id), background=True)
    assert first["workspace_capture"]["status"] == "pending", first
    assert delegate_capture_job._capture(root, current_run(root, run_id), lambda: False)
    return collect_terminal(root, run_id, gateway=engine, background=True)


@pytest.mark.parametrize("background", [False, True])
def test_a_file_over_the_session_allowance_waits_named_until_let_go_then_the_ordinary_sweep_disposes(
        tmp_path, monkeypatch, background):
    """The figure is over the session's allowance: the report still arrives and is published, the figure is the
    copy's one named debt and keeps the engine's copy. No sweep reaches the engine for it until the owner lets it
    go; the next ordinary sweep then discards the copy from its saved capture (no read again, no file of it hashed
    again, no new terminal fact, no model) and retires its host folder. The session's card reads the report's return
    from the start, the figure named as waiting beside it, and after the sweep that return alone, nothing waiting."""
    from ouroboros import remote_returns
    from ouroboros.delegate_capture_attempt import collection_due
    from ouroboros.delegate_custody_current import run as current_run

    monkeypatch.setattr(remote_returns, "TOTAL_MAX", 4096)
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    card = _card(ctx, monkeypatch)
    root = ctx.drive_root
    result = start()
    run_id = result["run_id"]
    invocation = custody.replay(root)[run_id].invocation_id
    custody._CUSTODY.clear()
    _results(engine)
    shown = _collected(root, engine, run_id, monkeypatch, background=background)
    block = shown["workspace_capture"]
    assert block["status"] == "ready" and "disposition" not in block, block
    [gap] = block["gaps"]
    assert (gap["path"], gap["outcome"], gap["reason"], gap["size"]) == (
        "out/figure.png", "unreturned", "remote_result_over_budget", len(FIGURE))
    assert "out/figure.png" in block["note"] and "lets them go" in block["note"] and "retry" not in block
    assert _root_files(ctx) == [REPORT_NAME] and engine.decisions == []
    assert [row["path"] for row in remote_returns.unreturned(invocation)] == ["out/figure.png"]
    place, waiting = card(run_id)
    assert place["returned"]["changed_files"] == 1 and [row["path"] for row in waiting] == ["out/figure.png"], place
    entry = current_run(root, run_id)
    terminal = entry.terminal_source["sha256"]
    assert entry.patch_captured and not entry.patch_disposed and not collection_due(entry)  # no retry asks again
    requested, starts = list(engine.requested), len(engine.starts)
    removed = []
    attached, outcomes = _sweep(ctx, engine, monkeypatch, removed)
    assert attached == [] and outcomes == [] and engine.decisions == [] and removed == []  # held: nothing opened
    assert _let_them_go(invocation) == 1
    hashed = _hashed(monkeypatch)
    attached, outcomes = _sweep(ctx, engine, monkeypatch, removed)
    assert attached == ["vps"], outcomes
    assert not [path for path in hashed if custody.delegated_capture_dir(root, entry.task_id, run_id) in path.parents]
    assert [(row["action"], row.get("disposition")) for row in outcomes] == [
        ("remote_result_disposed", custody.EVIDENCE_RETAINED), ("remote_copy_retired", None)], outcomes
    assert engine.decisions == [{"action": "discard"}] and removed == [("vps", invocation)]
    fresh = current_run(root, run_id)
    assert fresh.patch_disposed == custody.EVIDENCE_RETAINED and fresh.remote_copy_retired
    assert fresh.terminal_source["sha256"] == terminal and not collection_due(fresh)
    assert engine.requested == requested and len(engine.starts) == starts  # nothing read again, no model run
    assert _root_files(ctx) == [REPORT_NAME] and (_store(ctx) / REPORT_NAME).read_bytes() == REPORT
    assert remote_returns.unreturned(invocation) == []
    place, waiting = card(run_id)
    assert (place["returned"]["state"], place["returned"]["changed_files"], waiting) == ("returned", 1, []), place
    attached, outcomes = _sweep(ctx, engine, monkeypatch, removed)
    assert attached == [] and outcomes == []  # retired: no later pass reaches the engine for it


def _answering(engine, path, exc):
    """The engine answers the read of ``path`` alone with ``exc``."""
    served = engine.stream_run_artifact

    def stream(rid, artifact, sink, *, expected=None):
        if artifact == path:
            raise exc
        return served(rid, artifact, sink, expected=expected)

    engine.stream_run_artifact = stream


def _full_here(engine, path, code):
    """This computer's disk or quota fills as ``path``'s bytes are kept: the file under the run's sinks refuses the
    write with ``code``, as a full volume does (``remote_returns.CappedSink``), while the engine reads on."""
    served = engine.stream_run_artifact

    class Full:
        def write(self, _chunk):
            raise OSError(code, os.strerror(code))

    def stream(rid, artifact, sink, *, expected=None):
        if artifact == path:
            sink.sink = Full()
        return served(rid, artifact, sink, expected=expected)

    engine.stream_run_artifact = stream


@pytest.mark.parametrize(("answer", "outcome"), [(410, "unavailable"), (413, "unreturned"), ("daemon_busy", "")])
def test_a_file_the_engine_no_longer_holds_or_refuses_is_named_by_its_answer(tmp_path, monkeypatch, answer, outcome):
    """HTTP 410: the engine holds that file no more, a final gap with its reason. Another refusal (413 here) is a
    named debt with its code and status that keeps the engine's copy. A busy engine keeps the whole capture owed."""
    from ouroboros import remote_returns
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    _answering(engine, "final/files/2/after", ClaudexorUnavailable("artifact_unavailable", "not served", status_code=answer)
               if outcome else ClaudexorUnavailable(answer, "the engine is busy"))
    block = _capture(ctx, held, engine)
    waiting = remote_returns.unreturned(held.invocation_id)
    if not outcome:
        assert block["status"] == "failed" and block["retry"] == "transient" and waiting == [], block
        assert _root_files(ctx) == [] and engine.decisions == []
        return
    [gap] = block["gaps"]
    assert (gap["path"], gap["outcome"], gap["status"]) == ("out/figure.png", outcome, answer), gap
    assert _root_files(ctx) == [REPORT_NAME]
    removed, retired = _retire(ctx, held, monkeypatch)
    if answer == 410:
        assert gap["reason"] == "gone_from_engine" and waiting == [], waiting
        assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}]
        assert retired["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]
        return
    assert [(row["path"], row["reason"]) for row in waiting] == [
        ("out/figure.png", "not returned (artifact_unavailable, HTTP 413)")]
    assert "disposition" not in block and engine.decisions == [] and "lets them go" in block["note"]
    assert retired["reason"] == "result_not_disposed" and removed == []


def test_a_file_holding_this_installations_settings_is_withheld_and_the_copy_still_goes(tmp_path, monkeypatch):
    """A result holding this installation's settings is never kept here: a final ``withheld`` gap beside the clean
    report, nothing owed, so the engine's copy is discarded and its host folder retired with no Let them go."""
    from ouroboros import remote_returns, secret_masking

    secret = b'"OPENROUTER_API_KEY": "sk-or-test-0123456789abcdef"'
    monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: (secret,))
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _product(engine, {"report.md": (None, REPORT), "notes/settings-copy.json": (None, b"{" + secret + b"}\n")})
    block = _capture(ctx, held, engine)
    assert block["status"] == "ready" and block["disposition"] == custody.EVIDENCE_RETAINED, block
    [gap] = block["gaps"]
    assert (gap["path"], gap["reason"], gap["outcome"]) == ("notes/settings-copy.json", "installation_settings",
                                                            "withheld")
    assert remote_returns.unreturned(held.invocation_id) == [] and engine.decisions == [{"action": "discard"}]
    assert _root_files(ctx) == [REPORT_NAME]
    kept = custody.delegated_capture_dir(ctx.drive_root, "child", held.run_id)
    assert not [path for path in kept.rglob("*") if path.is_file() and secret in path.read_bytes()]
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]


@pytest.mark.parametrize("answer", [413, 410, "room", "full", "settings"])
def test_a_listing_that_cannot_come_home_is_named_by_its_answer(tmp_path, monkeypatch, answer):
    """No listing names no file: a refused one, or one holding this installation's settings (never kept here), makes
    the copy's unlisted rest its one debt, which the owner lets go like any other and the ordinary sweep then
    disposes; a gone one is final; a Mac short of room, below its floor or with its disk full, keeps it owed. Once
    nothing of such a copy waits, its card's own reader says how its return ended (gone from its engine, or let go),
    with no count of files nobody named and no delivery time, as none came."""
    from ouroboros import remote_returns, secret_masking
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    token = b"sk-or-test-0123456789abcdef"
    monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: (token,))
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata,
                                       free=512 if answer == "room" else 4 << 30)
    card = _card(ctx, monkeypatch)
    ended = {"state": "unlisted", "changed_files": None, "evidence_files": None, "ignored": 0, "at": None}
    root = ctx.drive_root
    run_id = start()["run_id"]
    invocation = custody.replay(root)[run_id].invocation_id
    custody._CUSTODY.clear()
    _results(engine, extra={f"notes/{token.decode()}.md": (None, b"named after a key\n")} if answer == "settings"
             else None)
    if answer in (413, 410):
        _answering(engine, "final/files/manifest.json",
                   ClaudexorUnavailable("artifact_unavailable", "not served", status_code=answer))
    if answer == "full":
        _full_here(engine, "final/files/manifest.json", errno.ENOSPC)
    block = _collected(root, engine, run_id, monkeypatch, background=False)["workspace_capture"]
    waiting = remote_returns.unreturned(invocation)
    assert _root_files(ctx) == [] and engine.requested[1:] == []  # no file of the copy was read
    if answer in ("room", "full"):
        assert block["status"] == "failed" and waiting == [] and engine.decisions == [], block
        assert remote_returns.NO_ROOM in block["note"], block
        return
    [gap] = block["gaps"]
    status = None if answer == "settings" else answer
    assert block["status"] == "ready" and block["file_outputs"] == [] and gap.get("status") == status, block
    if answer == 410:
        assert gap["outcome"] == "unavailable" and waiting == [] and engine.decisions == [{"action": "discard"}]
        assert card(run_id) == ({"run_id": run_id, "computer": "vps", "invocation_id": invocation,
                                 "returned": {**ended, "outcome": "unavailable"}}, [])
        return
    why = ("the run's listing holds this installation's settings" if answer == "settings"
           else "not returned (artifact_unavailable, HTTP 413)")
    assert gap["outcome"] == "unreturned" and [(row["path"], row["reason"]) for row in waiting] == [
        (remote_returns.UNLISTED, why)]
    assert why in block["note"] and "of the run's files" not in block["note"] and engine.decisions == []
    kept = custody.delegated_capture_dir(root, "child", run_id)
    assert not [path for path in kept.rglob("*") if path.is_file() and token in path.read_bytes()]
    place, still = card(run_id)
    assert place["returned"] is None and [row["path"] for row in still] == [remote_returns.UNLISTED], (place, still)
    removed = []
    assert _let_them_go(invocation) == 1
    attached, outcomes = _sweep(ctx, engine, monkeypatch, removed)
    assert attached == ["vps"] and [row["action"] for row in outcomes] == ["remote_result_disposed",
                                                                         "remote_copy_retired"], outcomes
    assert engine.decisions == [{"action": "discard"}] and removed == [("vps", invocation)]
    assert card(run_id) == ({"run_id": run_id, "computer": "vps", "invocation_id": invocation,
                             "returned": {**ended, "outcome": "released"}}, [])


def test_each_result_takes_a_name_bound_to_its_bytes_once_and_never_writes_over_another(tmp_path, monkeypatch):
    """Each result takes its basename with its digest's first 12 hex digits (``_names``), whose letters, Cyrillic
    and accented ones among them, it keeps. A name registered for a result of these bytes is this result already;
    the owner's release of these very bytes under its name stays released; an entry no registration names is an
    earlier pass's own placement only as the staged link that pass left beside it proves (``_staged_links``), and this
    pass registers it and ends that link. A writer's file there, of other bytes or of these very bytes, the owner's
    release of other bytes under the name, or a writer taking it a moment before give the result its longer name, with
    the whole digest, and the writer's file stays as it is, unregistered."""
    from ouroboros import artifacts
    from ouroboros import delegate_folder_results as results
    from ouroboros import payload_release_state as release_state
    from ouroboros.artifact_storage import temporary_sibling
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data, store = Path(ctx.drive_root), _store(ctx)
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent")
    run_id = start()["run_id"]
    held = custody.replay(data)[run_id]
    custody._CUSTODY.clear()
    long = "x" * 300 + ".md"
    made = {"report.md": REPORT, "a/table.csv": TABLE, "c/kept.md": b"kept\n",
            "d/verification_receipts.jsonl": b"{}\n", "e/Attachments": b"x\n", "отчёт.md": b"cyr\n",
            "f/café.md": b"cafe\n", "g/race.md": b"race\n", f"h/{long}": b"long\n", "i/draft.md": b"draft\n",
            "j/other.md": b"other\n", "k/same.md": b"same\n"}
    first = {path: _named(path, body) for path, body in made.items()}
    whole = {path: immutable_artifact_name(Path(Path(path).name), sha256(body).hexdigest())
             for path, body in made.items()}
    store.mkdir(parents=True, exist_ok=True)
    (store / REPORT_NAME).write_bytes(REPORT)  # these very bytes, already the task's
    registered = {"kind": results.RESULT_KIND, "name": REPORT_NAME, "path": str(store / REPORT_NAME),
                  "size": len(REPORT), "sha256": sha256(REPORT).hexdigest(), "status": "ready", "errors": [],
                  "immutable": True}
    artifacts._register_task_artifact_records(store, [registered])
    before = artifacts.registered_task_artifact(data, "child", REPORT_NAME)
    (store / first["i/draft.md"]).write_bytes(b"draft\n")  # these very bytes, placed by a pass that stopped
    os.link(store / first["i/draft.md"], temporary_sibling(store / "result"))  # beside the link it was staged in
    (store / first["j/other.md"]).write_bytes(b"a writer's own file\n")  # other bytes, registered by nobody
    (store / first["k/same.md"]).write_bytes(b"same\n")  # these very bytes, but in a writer's own file

    def released(name, body):
        return {name: {"at": "2026-12-01T00:00:00Z", "operation": "op-done", "bytes": len(body),
                       "sha256": sha256(body).hexdigest()}}

    patch_document(data, "child", lambda doc: {**(doc or {}), release_state.KEY: {
        "offers": {}, "operations": {},
        "released": {**released(first["a/table.csv"], b"other bytes\n"), **released(first["c/kept.md"], b"kept\n")}}})
    real_link = results._link

    def link(temporary, target):
        if target.name == first["g/race.md"]:  # a writer takes the name a moment before
            target.write_bytes(b"their race\n")
        return real_link(temporary, target)

    monkeypatch.setattr(results, "_link", link)
    _product(engine, {path: (None, body) for path, body in made.items()})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    rows = {row["source_path"]: row for row in block["published"]}
    names = {path: row["name"] for path, row in rows.items()}
    assert (rows["c/kept.md"]["outcome"], names["c/kept.md"]) == ("released", first["c/kept.md"])
    assert not (store / first["c/kept.md"]).exists()
    for path in ("report.md", "d/verification_receipts.jsonl", "e/Attachments", "отчёт.md", "f/café.md",
                 f"h/{long}", "i/draft.md"):
        assert (rows[path]["outcome"], names[path]) == ("published", first[path]), rows[path]
    for path in ("a/table.csv", "g/race.md", "j/other.md", "k/same.md"):
        assert (rows[path]["outcome"], names[path]) == ("published", whole[path]), rows[path]
    assert (names["отчёт.md"].split("-")[0], names["f/café.md"].split("-")[0]) == ("отчёт", "café")
    for path, name in names.items():
        if rows[path]["outcome"] == "published":
            assert (store / name).read_bytes() == made[path], path
            assert artifacts.registered_task_artifact(data, "child", name)["kind"] == results.RESULT_KIND, path
    assert artifacts.registered_task_artifact(data, "child", REPORT_NAME) == before  # this result already
    assert (store / first["g/race.md"]).read_bytes() == b"their race\n"
    assert (store / first["j/other.md"]).read_bytes() == b"a writer's own file\n"
    assert (store / first["k/same.md"]).read_bytes() == b"same\n"
    for name in (first["g/race.md"], first["j/other.md"], first["k/same.md"]):
        assert artifacts.registered_task_artifact(data, "child", name) is None
    assert os.stat(store / first["i/draft.md"]).st_nlink == 1  # its staged link ends: the name is its one link
    assert not [name for name in os.listdir(store) if name.startswith(".result.tmp.")]
    assert sorted(_root_files(ctx)) == sorted({*names.values(), first["g/race.md"], first["j/other.md"],
                                               first["k/same.md"]} - {first["c/kept.md"]})
    again = results.publish_results(data, custody.replay(data)[held.run_id])  # the receipt answers a repeat
    custody._CUSTODY.clear()
    assert again == block["published"]


@pytest.mark.parametrize("first", ["result", "user_file"])
def test_a_user_file_and_a_result_of_the_same_name_both_stay_whichever_is_placed_first(tmp_path, monkeypatch, first):
    """The task's ordinary ``user_files`` writer (``artifacts.copy_file_to_task_artifacts``) keeps ``report.md``, and
    a folder copy's result of that path takes its name bound to its bytes, whichever is placed first, even when the
    run's results are published in the instant between the user file's check and its placement. A later write of the
    user file updates its own registered copy in place, its earlier bytes kept as a version, and never the result
    beside it."""
    from ouroboros import artifacts

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data, store = Path(ctx.drive_root), _store(ctx)
    run_id = start()["run_id"]
    held = custody.replay(data)[run_id]
    custody._CUSTODY.clear()
    _product(engine, {"report.md": (None, REPORT)})
    mine = tmp_path / "user_files" / "report.md"
    mine.parent.mkdir()
    mine.write_bytes(b"# My own report\n")
    published, copy = [], artifacts.copy_artifact_file

    def results_meanwhile(source, destination, **kwargs):  # the user file's name is chosen, its bytes not yet placed
        if first == "result" and not published and Path(source).resolve() == mine.resolve():
            published.append(_capture(ctx, held, engine))  # the run's results are published in that very instant
        return copy(source, destination, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", results_meanwhile)
    record = artifacts.copy_file_to_task_artifacts(ctx, mine, kind="user_file")
    if first == "user_file":
        published.append(_capture(ctx, held, engine))
    [result] = published[0]["published"]
    names = (REPORT_NAME, "report.md")  # a result's name is bound to its bytes: the user file keeps its own
    assert (result["outcome"], result["name"], record["name"]) == ("published", *names), (result, record)
    assert (store / result["name"]).read_bytes() == REPORT
    assert (store / record["name"]).read_bytes() == b"# My own report\n"
    assert artifacts.registered_task_artifact(data, "child", result["name"])["kind"] == "delegated_result_file"
    assert sorted(_root_files(ctx)) == sorted(names)
    mine.write_bytes(b"# My own report, revised\n")
    again = artifacts.copy_file_to_task_artifacts(ctx, mine, kind="user_file")
    assert again["name"] == record["name"] and (store / record["name"]).read_bytes() == b"# My own report, revised\n"
    [version] = (data / "task_results" / "artifact_versions" / "child" / record["name"]).iterdir()
    assert version.read_bytes() == b"# My own report\n"
    assert (store / result["name"]).read_bytes() == REPORT and sorted(_root_files(ctx)) == sorted(names)


@pytest.mark.parametrize("winner", ["other_bytes", "these_bytes", "after_its_last_look", "source_link"])
def test_an_immutable_copy_never_replaces_an_entry_a_writer_places_first_at_its_name(tmp_path, monkeypatch, winner):
    """An immutable copy (``copy_file_to_task_artifacts``: a split drive's ``send_file``) takes its name in one atomic
    decision, only while no entry has it (``copy_artifact_file``'s ``exclusive``), whatever it observed of the name
    before: an entry a writer places there after the copy's check, even after its last look before the placement,
    stays as it is. The copy then stands only as these very bytes in a file of their own; over other bytes or the
    source's own file (a hard link, through which the source's later edits would reach the result) it fails and
    replaces nothing. An alias already there at its look is replaced, as before
    (``test_capture_does_not_reuse_mutable_external_file_alias``)."""
    import sys
    from types import SimpleNamespace

    from ouroboros import artifacts
    from ouroboros.task_results import write_task_result

    data = tmp_path / "data"
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent")
    source = tmp_path / "out" / "report.md"
    source.parent.mkdir()
    source.write_bytes(REPORT)
    store = artifacts.task_artifact_dir_path(data, "child", create=True)
    name = immutable_artifact_name(Path("report.md"), sha256(REPORT).hexdigest())
    theirs = REPORT if winner in {"these_bytes", "source_link"} else b"a writer's other bytes\n"
    copy, calls, looks, exists = artifacts.copy_artifact_file, [], [], Path.exists

    def placing(src, dst, **kwargs):
        calls.append(kwargs.get("exclusive"))
        if winner == "source_link":  # the source's own file, linked in after the check
            os.link(src, dst)
        elif winner in {"other_bytes", "these_bytes"}:  # the name was free at the check; a writer takes it now
            Path(dst).write_bytes(theirs)
        return copy(src, dst, **kwargs)

    def looking(self, *args, **kwargs):  # the copy's own looks at its name; a writer lands after the second
        found = exists(self, *args, **kwargs)
        if self == store / name and not found and sys._getframe(1).f_code.co_name == "copy_file_to_task_artifacts":
            looks.append(found)
            if winner == "after_its_last_look" and len(looks) == 2:
                self.write_bytes(theirs)
        return found

    monkeypatch.setattr(artifacts, "copy_artifact_file", placing)
    monkeypatch.setattr(Path, "exists", looking)
    ctx = SimpleNamespace(drive_root=data, task_id="child")
    if winner == "these_bytes":
        record = artifacts.copy_file_to_task_artifacts(ctx, source, kind="send_file", immutable=True)
        assert (record["name"], record["sha256"], record["immutable"]) == (name, sha256(REPORT).hexdigest(), True)
    else:
        with pytest.raises(FileExistsError if winner == "source_link" else artifacts.ArtifactIdentityError):
            artifacts.copy_file_to_task_artifacts(ctx, source, kind="send_file", immutable=True)
        assert artifacts.registered_task_artifact(data, "child", name) is None
    assert calls == [True] and (store / name).read_bytes() == theirs
    assert (store / name).samefile(source) == (winner == "source_link")


def test_a_result_differing_from_a_registered_name_only_by_case_reads_under_that_spelling(tmp_path, monkeypatch):
    """Where the task's folder equates names that differ only by case (macOS, Windows), a result whose very bytes a
    registered immutable ``Report-<digest>.md`` holds is that file, named as registered, so the ordinary reader opens
    it and nothing is registered again; where case counts (Linux), the result's own spelling is a name of its own."""
    from ouroboros import artifacts
    from ouroboros import delegate_folder_results as results

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data, store = Path(ctx.drive_root), _store(ctx)
    run_id = start()["run_id"]
    held = custody.replay(data)[run_id]
    custody._CUSTODY.clear()
    store.mkdir(parents=True, exist_ok=True)
    upper = "R" + REPORT_NAME[1:]
    (store / upper).write_bytes(REPORT)
    artifacts._register_task_artifact_records(store, [{
        "kind": results.RESULT_KIND, "name": upper, "path": str(store / upper), "size": len(REPORT),
        "sha256": sha256(REPORT).hexdigest(), "status": "ready", "errors": [], "immutable": True}])
    folded = (store / REPORT_NAME).exists()  # this volume's own answer
    _product(engine, {"report.md": (None, REPORT)})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    [row] = block["published"]
    assert (row["outcome"], row["name"]) == ("published", upper if folded else REPORT_NAME), row
    assert artifacts.registered_task_artifact(data, "child", row["name"])["sha256"] == sha256(REPORT).hexdigest()
    assert (store / row["name"]).read_bytes() == REPORT
    assert sorted(results._known(store)) == sorted({upper, row["name"]})  # no second row where they are one file


def test_names_a_windows_volume_refuses_are_never_offered(monkeypatch):
    from ouroboros import confined_files
    from ouroboros import delegate_folder_results as results

    digest = sha256(b"x\n").hexdigest()
    monkeypatch.setattr(confined_files, "IS_WINDOWS", True)
    for path, first in (("out/con.md", f"con-{digest[:12]}.md"), ("out/a:b.md", f"a_b-{digest[:12]}.md"),
                        ("out/aux", f"aux-{digest[:12]}"), ("out/report.md", f"report-{digest[:12]}.md"),
                        ("out/figure?.png", f"figure_-{digest[:12]}.png")):
        assert results._names(path, digest)[0] == first, path
    assert results._names("out/figure?.png", digest) == [
        f"figure_-{digest[:12]}.png", f"figure_-{digest}.png", f"result-{digest}.png",
        f"{digest}-result.png"]  # the Files card opens each
    assert results._names("out/данные.тхт", digest)[-2:] == [
        f"result-{digest}", f"{digest}-result"]  # the last names are plain ASCII


def test_a_local_folderless_copy_publishes_its_results_as_task_files_too(tmp_path, monkeypatch):
    """This computer's own engine: every file the copy made becomes a task file and the copy goes."""
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    assert {row["source_path"]: row.get("name") for row in block["published"]} == {
        "report.md": REPORT_NAME, "out/figure.png": FIGURE_NAME, ".review-evidence/run.log": None}
    assert _root_files(ctx) == [FIGURE_NAME, REPORT_NAME]
    assert (_store(ctx) / FIGURE_NAME).read_bytes() == FIGURE


@pytest.mark.skipif(os.name != "posix", reason="POSIX sparse capture")
def test_a_new_local_folderless_result_stays_sparse_in_capture_and_publication(tmp_path, monkeypatch):
    from ouroboros import artifact_storage

    body = b"head" + bytes((2 << 20) - 4) + b"tail" + bytes((1 << 20) - 4)
    probe = tmp_path / "sparse-probe"
    with probe.open("xb") as handle:
        handle.write(b"head")
        handle.truncate(len(body))
    if probe.stat().st_blocks * 512 >= len(body) // 4:
        pytest.skip("the test filesystem does not expose sparse allocation")

    _, metadata = _folderless(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    _product(engine, {"disk.img": (None, body)})
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_: False)

    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    assert "final/files/0/after" in engine.requested
    capture_dir = custody.delegated_capture_dir(ctx.drive_root, held.task_id, run_id)
    manifest = json.loads((capture_dir / "workspace_patch.json").read_bytes())
    [capture] = [record for record in manifest["file_outputs"] if record.get("side") == "after"]
    [published] = block["published"]
    target = _store(ctx) / _named("disk.img", body)
    assert published["outcome"] == "published" and published["read"]["path"] == str(target)
    digest = sha256(body).hexdigest()
    for path, record in ((capture_dir / capture["name"], capture), (target, published)):
        assert path.read_bytes() == body
        info = path.stat()
        assert (record["size"], record["sha256"], info.st_size) == (len(body), digest, len(body))
        allocated = info.st_blocks * 512
        print(f"{path.name} logical bytes={info.st_size} allocated bytes={allocated} sha256={digest}")
        assert allocated < len(body) // 4


def test_an_unconfirmed_discard_keeps_the_copy_and_a_definite_nothing_held_settles_it(tmp_path, monkeypatch):
    from ouroboros.delegate_directory import NOTHING_HELD
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    result = start()
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    _results(engine)
    engine.decide_run = lambda rid, request, *, idempotency_key: {"accepted": False}
    block = _capture(ctx, held, engine)
    assert block.get("retry") == "transient" and block.get("disposition") != custody.EVIDENCE_RETAINED, block
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["reason"] == "result_not_disposed" and removed == []

    def nothing_held(rid, request, *, idempotency_key):
        raise ClaudexorUnavailable("invalid_request", NOTHING_HELD, status_code=409)  # the engine's exact answer

    engine.decide_run = nothing_held
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]


def test_continuing_the_released_run_carries_the_results_it_selects(tmp_path, monkeypatch):
    """``continue_from`` of the first run once its evidence is retained and its host copy retired: the continuation
    stages a new copy of the prepared folder (none of the earlier run's changes in it) and the published report and
    figure it selects travel beside it, their task files unchanged."""
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    first = start()
    held = custody.replay(ctx.drive_root)[first["run_id"]]
    _results(engine)
    assert _capture(ctx, held, engine)["disposition"] == custody.EVIDENCE_RETAINED
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]
    sent["files"].clear()
    later = start(continue_from=first["run_id"], input_files=[{"root": "artifact_store", "path": REPORT_NAME},
                                                             {"root": "artifact_store", "path": FIGURE_NAME}])
    assert later["status"] == "started", later
    successor = custody.replay(ctx.drive_root)[later["run_id"]]
    folder = f"/srv/inst/{successor.invocation_id}"
    assert successor.invocation_id != held.invocation_id and successor.continuation_of == first["run_id"]
    posted = sent["posted"][-1]
    assert posted["continueFrom"] == first["run_id"] and posted["scope"]["root"] == f"{folder}/work"
    assert (posted["execution"]["workspaceKind"], posted["execution"]["isolation"]) == ("directory", "envelope")
    assert "evidence-only investigation in a private copy: none of its changes are in the tree" in posted["prompt"]
    assert f"private copy of {folder}/work" in posted["prompt"]  # a resumed session reads THIS copy's host facts
    assert FOLDER_RESULTS in posted["prompt"] and "under .review-evidence/" not in posted["prompt"]
    from ouroboros.delegate_readonly_inputs import ADDRESS_HEX, SELECTED_DIR

    work = {name: body for name, body in sent["files"].items() if name.startswith("work/")}
    assert not {"work/report.md", "work/out/figure.png"} & set(work)  # none of the earlier run's changes is in it
    for name, body in ((REPORT_NAME, REPORT), (FIGURE_NAME, FIGURE)):  # the selection, inside the copy's scope
        assert work[f"work/{SELECTED_DIR}/{sha256(body).hexdigest()[:ADDRESS_HEX]}/{name}"] == body
    assert (_store(ctx) / REPORT_NAME).read_bytes() == REPORT and (_store(ctx) / FIGURE_NAME).read_bytes() == FIGURE


def test_an_explicit_copy_strategy_starts_the_same_folder_copy(tmp_path, monkeypatch):
    """``directory_strategy='copy'`` named by a folderless start is the engine copy it gets by default."""
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    result = start(directory_strategy="copy", input_files=_table(ctx))
    assert result["status"] == "started", result
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    [posted] = sent["posted"]
    assert posted["scope"] == {"kind": "project", "root": f"/srv/inst/{held.invocation_id}/work", "ephemeral": True}
    assert (posted["execution"]["workspaceKind"], posted["execution"]["isolation"]) == ("directory", "envelope")
    assert (held.resource_ref["strategy"], bool(held.resource_ref["source_root"])) == ("copy", True)
    assert TABLE in sent["files"].values()


@pytest.mark.parametrize(("reason", "refused"), [("artifact_unavailable", True), ("artifact_released", False),
                                                ("payload_release_pending", True)])
def test_lineage_bytes_unavailable_now_refuse_the_start_and_released_ones_are_left_out(
        tmp_path, monkeypatch, reason, refused):
    """``read_admission``'s answer for one automatic lineage copy: bytes that cannot be read now refuse the start typed
    (retryable), never an empty or shorter selection, a Free still moving or accounting among them, which may yet
    keep that file; only the owner's settled release leaves it out."""
    from ouroboros import payload_release_state

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    real = payload_release_state.require_file_available

    def answer(path, *, anchor=None, identity=None):
        if Path(path).name == "notes.txt":
            raise payload_release_state.ReleaseUnavailable(reason)
        return real(path, anchor=anchor, identity=identity)

    monkeypatch.setattr(payload_release_state, "require_file_available", answer)
    result = start()
    if refused:
        assert result.get("reason") == "readonly_inputs_unavailable" and reason in result["detail"], result
        assert not sent["scripts"] and not engine.starts
        return
    assert result["status"] == "started", result
    shipped = {name: body for name, body in sent["files"].items() if name.startswith(("work/", "inputs/"))}
    assert b"own notes\n" not in shipped.values() and b"parent brief\n" in shipped.values()


def test_lineage_copies_follow_the_ordinary_read_and_release_authority(tmp_path, monkeypatch):
    """Automatic lineage reads what ``read_admission`` admits across the canonical and the child drive's stores: a
    permitted parent artifact travels; released ones, a released child replica among them, do not. A file whose Free
    is still moving may yet stay the owner's: the start refuses typed with nothing sent, and once that Free has
    settled without it the file travels."""
    from ouroboros import payload_release_state as release_state
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data = Path(ctx.drive_root)
    store = data / "task_results" / "artifacts" / "parent"
    store.mkdir(parents=True)
    (store / "kept.txt").write_bytes(b"permitted parent artifact\n")
    (store / "released.bin").write_bytes(b"stale released bytes\n")
    (store / "pending.bin").write_bytes(b"pending release bytes\n")

    def released(name, body, operation):
        return {name: {"at": "2026-12-01T00:00:00Z", "operation": operation, "bytes": len(body),
                       "sha256": sha256(body).hexdigest()}}

    patch_document(data, "parent", lambda doc: {**(doc or {}), release_state.KEY: {
        "offers": {}, "operations": {"op-pending": {"state": "moving", "staging": "st-1",
                                                    "files": [{"path": "pending.bin", "slot": "0"}]}},
        "released": released("released.bin", b"stale released bytes\n", "op-done")}})
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent")
    replica = scratch / "task_results" / "artifacts" / "child" / "child_released.bin"
    replica.parent.mkdir(parents=True)
    replica.write_bytes(b"child replica of released bytes\n")
    patch_document(data, "child", lambda doc: {**(doc or {}), release_state.KEY: {
        "offers": {}, "operations": {},
        "released": released("child_released.bin", b"child replica of released bytes\n", "op-child")}})
    result = start()
    assert result.get("reason") == "readonly_inputs_unavailable", result
    assert "payload_release_pending" in result["detail"], result
    assert not sent["scripts"] and not engine.starts
    patch_document(data, "parent", lambda doc: {**doc, release_state.KEY: {**doc[release_state.KEY], "operations": {}}})
    result = start()
    assert result["status"] == "started", result
    shipped = sorted(body for name, body in sent["files"].items()
                     if name.startswith("work/inputs/") and not name.endswith(".json"))
    assert shipped == sorted([b"own notes\n", b"parent brief\n", b"pending release bytes\n",
                              b"permitted parent artifact\n"]), shipped


def test_a_lineage_slot_a_free_moved_before_its_accounting_refuses_the_start_until_that_free_settles(
        tmp_path, monkeypatch):
    """``payload_release.release`` records its moving slots, moves them, then accounts; stopped between, a slot is gone
    from its name and the release still moving, so no crawl entry shows it. The start refuses typed and retryable
    with nothing sent. Settled as released, the file stays out; settled unmoved (its bytes back at their name), it
    travels."""
    from ouroboros import payload_release_state as release_state
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data = Path(ctx.drive_root)
    store = data / "task_results" / "artifacts" / "parent"
    store.mkdir(parents=True)
    (store / "kept.txt").write_bytes(b"permitted parent artifact\n")
    body = b"bytes a Free moved into its staging\n"

    def record(**fields):
        patch_document(data, "parent", lambda doc: {**(doc or {}), release_state.KEY: {
            "offers": {}, "operations": {}, "released": {}, **fields}})

    def shipped():
        return sorted(item for name, item in sent["files"].items()
                      if name.startswith("work/inputs/") and not name.endswith(".json"))

    record(operations={"op-1": {"state": "moving", "staging": "st-1",
                                "files": [{"path": "out/moved.bin", "slot": "0"}]}})
    assert not (store / "out").exists()
    result = start()
    assert result.get("reason") == "readonly_inputs_unavailable", result
    assert "payload_release_pending" in result["detail"], result
    assert not sent["scripts"] and not engine.starts
    record(released={"out/moved.bin": {"at": "2026-12-06T00:00:00Z", "operation": "op-1", "bytes": len(body),
                                       "sha256": sha256(body).hexdigest()}})
    assert start()["status"] == "started"
    assert body not in shipped() and b"permitted parent artifact\n" in shipped()
    sent["files"].clear()
    (store / "out").mkdir()
    (store / "out" / "moved.bin").write_bytes(body)
    record(operations={"op-1": {"state": "accounted", "files": [{"path": "out/moved.bin", "slot": "0"}],
                                "not_moved": [{"path": "out/moved.bin", "reason": "not_moved"}]}})
    assert start()["status"] == "started"
    assert body in shipped()


def test_a_free_that_moves_a_lineage_slot_while_the_crawl_runs_refuses_the_start(tmp_path, monkeypatch):
    """A Free may begin after the crawl has started and move a slot from a folder the crawl has not reached yet; no
    entry ever shows that slot and its release is still moving, so the start refuses typed and retryable with nothing
    sent, never a copy silently short of it."""
    from ouroboros import artifacts
    from ouroboros import payload_release_state as release_state
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data = Path(ctx.drive_root)
    store = data / "task_results" / "artifacts" / "parent"
    (store / "out").mkdir(parents=True)
    (store / "kept.txt").write_bytes(b"permitted parent artifact\n")
    slot, staging = store / "out" / "moved.bin", tmp_path / "staging"
    slot.write_bytes(b"bytes a Free moves while the crawl runs\n")
    staging.mkdir()
    copy = artifacts.copy_artifact_file

    def copying(source, target, **kwargs):
        if Path(source).name == "kept.txt" and slot.exists():  # the crawl's first file of this store
            patch_document(data, "parent", lambda doc: {**(doc or {}), release_state.KEY: {
                "offers": {}, "released": {}, "operations": {"op-1": {
                    "state": "moving", "staging": "st-1", "files": [{"path": "out/moved.bin", "slot": "0"}]}}}})
            os.replace(slot, staging / "0")  # as ``release`` moves a slot after recording it
        return copy(source, target, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", copying)
    result = start()
    assert not slot.exists() and (staging / "0").exists()
    assert result.get("reason") == "readonly_inputs_unavailable", result
    assert "payload_release_pending" in result["detail"], result
    assert not sent["scripts"] and not engine.starts


@pytest.mark.parametrize("root", ["active_workspace", "task_drive"])
def test_a_released_replica_selected_through_any_root_refuses_the_start(tmp_path, monkeypatch, root):
    """A release follows the bytes, never the root that names them: a folderless task's own drive is also its working
    folder, so a released child replica selected through either refuses the start before anything is sent, as
    automatic lineage leaves it out (``read_admission``)."""
    from ouroboros import payload_release_state as release_state
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data, body = Path(ctx.drive_root), b"child replica of released bytes\n"
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent")
    replica = scratch / "task_results" / "artifacts" / "child" / "child_released.bin"
    replica.parent.mkdir(parents=True)
    replica.write_bytes(body)
    patch_document(data, "child", lambda doc: {**(doc or {}), release_state.KEY: {"offers": {}, "operations": {}, "released": {
        "child_released.bin": {"at": "2026-12-01T00:00:00Z", "operation": "op-child", "bytes": len(body),
                               "sha256": sha256(body).hexdigest()}}}})
    result = start(input_files=[{"root": root, "path": "task_results/artifacts/child/child_released.bin"}])
    assert result["status"] == "refused" and result["reason"] == "input_files_unavailable", result
    [row] = result["input_files"]
    assert row["status"] == "denied" and "artifact_released" in row["detail"], row
    assert sent["files"] == {} and engine.starts == [], sent["names"]


def test_only_what_the_run_made_comes_home_and_the_kept_listing_names_the_rest(tmp_path, monkeypatch):
    """An unchanged input larger than the whole return allowance never stops a small result: its bytes and every
    changed file's preimage are this computer's own, named with their digests by the engine's listing, kept whole."""
    big = b"x" * (256 << 10)
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata, free=64 << 10)
    result = start()
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    _product(engine, {"big.bin": (big, big), "report.md": (None, REPORT), "work.md": (b"old\n", b"new\n")})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    assert engine.requested == ["final/files/manifest.json", "final/files/2/after", "final/files/1/after"]  # smallest first
    assert sorted((row.get("source_path") or "", row.get("side") or "") for row in block["file_outputs"]) == [
        ("", ""), ("report.md", "after"), ("work.md", "after")]
    listing = json.loads(Path(block["file_outputs"][0]["path"]).read_bytes())
    assert sha256(json.dumps(listing).encode()).hexdigest() == block["sha256"]
    assert {row["path"]: row["before"] and row["before"]["sha256"] for row in listing["entries"]} == {
        "big.bin": "sha256:" + sha256(big).hexdigest(), "report.md": None,
        "work.md": "sha256:" + sha256(b"old\n").hexdigest()}
    work = _named("work.md", b"new\n")
    assert _root_files(ctx) == [REPORT_NAME, work] and (_store(ctx) / work).read_bytes() == b"new\n"


def test_the_background_capture_publishes_at_the_shared_disposition(tmp_path, monkeypatch):
    """The maintenance child's capture (``publish=False``), its acceptance, then the disposition seam both capture
    paths pass (``retain_run_evidence``): the results become task files there, before the engine's copy goes."""
    from ouroboros import delegate_capture_job, execution_domain
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.subagent_integration_delegated import retain_run_evidence
    from tests._task_file_http import task_file_client

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    root = ctx.drive_root
    write_task_result(root, "child", "running", root_task_id="parent", parent_task_id="parent")
    result = start()
    run_id = result["run_id"]
    _results(engine)
    assert custody.emit(root, custody.SETTLED, {"run_id": run_id, "state": "succeeded"})
    custody._CUSTODY.clear()
    monkeypatch.setattr(execution_domain, "run_gateway", lambda record, default, **_k: engine)
    assert delegate_capture_job.request_or_result(root, current_run(root, run_id), generation=1)["status"] == "pending"
    assert delegate_capture_job._capture(root, current_run(root, run_id), lambda: False)
    assert _root_files(ctx) == [] and engine.decisions == []  # the child prepares the capture; it publishes nothing
    prepared = delegate_capture_job.request_or_result(root, current_run(root, run_id), generation=1)
    assert prepared["status"] == "ready", prepared
    assert delegate_capture_job.accept_result(root, current_run(root, run_id), prepared)
    assert current_run(root, run_id).patch_captured and _root_files(ctx) == []
    block = retain_run_evidence(root, current_run(root, run_id), prepared, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    assert {row.get("name") for row in block["published"]} == {REPORT_NAME, FIGURE_NAME, None}
    with task_file_client(root) as http:
        rows = {row.get("name"): row for row in http.get("/api/tasks/child").json()["artifacts"] if isinstance(row, dict)}
        for name, body in ((REPORT_NAME, REPORT), (FIGURE_NAME, FIGURE)):
            assert _card_download(rows, name), rows[name]
            served = http.get(f"/api/tasks/child/artifacts/{name}")
            assert served.status_code == 200 and served.content == body, name


def test_a_discard_asked_again_reads_the_published_capture_without_hashing_it_again(tmp_path, monkeypatch):
    """The engine did not confirm the discard: the next ordinary collection (``collect_terminal``) asks again from the
    saved capture, whose results are the task's files already (``published_capture``). No file of it is hashed or read
    from the engine again, and the confirmed discard settles the copy."""
    from ouroboros.delegate_collection import collect_terminal
    from ouroboros.delegate_custody_current import run as current_run

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    root = ctx.drive_root
    run_id = start()["run_id"]
    custody._CUSTODY.clear()
    _results(engine)
    discard = engine.decide_run
    engine.decide_run = lambda rid, request, *, idempotency_key: {"accepted": False}
    block = _collected(root, engine, run_id, monkeypatch, background=False)["workspace_capture"]
    assert block.get("retry") == "transient" and "disposition" not in block, block
    assert _root_files(ctx) == [FIGURE_NAME, REPORT_NAME]
    capture = custody.delegated_capture_dir(root, current_run(root, run_id).task_id, run_id)
    requested, hashed = list(engine.requested), _hashed(monkeypatch)
    engine.decide_run = discard
    block = collect_terminal(root, run_id, gateway=engine)["workspace_capture"]
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    assert not [path for path in hashed if capture in path.parents] and engine.requested == requested
    assert current_run(root, run_id).patch_disposed == custody.EVIDENCE_RETAINED


def test_a_release_still_moving_holds_the_publication_until_it_is_accounted(tmp_path, monkeypatch):
    """A name whose Free is still moving holds the publication, as for every publisher: nothing is placed or
    registered and the capture stays owed (transient), the engine's copy kept. Once that Free is accounted as other
    bytes than the result's, the next pass publishes the result under its longer name, with its whole digest, beside
    the name the owner released."""
    from ouroboros import payload_release_state as release_state
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data = Path(ctx.drive_root)
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent")
    run_id = start()["run_id"]
    held = custody.replay(data)[run_id]
    custody._CUSTODY.clear()
    notes, theirs = b"notes\n", b"their notes\n"
    files = [{"path": _named("notes.txt", notes), "slot": "0"}]

    def releases(operation, released):
        patch_document(data, "child", lambda doc: {**(doc or {}), release_state.KEY: {
            "offers": {}, "operations": {"op-1": operation}, "released": released}})

    releases({"state": "moving", "staging": "st-1", "files": files}, {})
    _product(engine, {"notes.txt": (None, notes), "report.md": (None, REPORT)})
    block = _capture(ctx, held, engine)
    assert (block["status"], block["retry"]) == ("failed", "transient"), block
    assert "payload_release_pending" in block["note"] and _root_files(ctx) == [] and engine.decisions == []
    releases({"state": "accounted", "files": files}, {_named("notes.txt", notes): {
        "at": "2026-12-01T00:00:00Z", "operation": "op-1", "bytes": len(theirs), "sha256": sha256(theirs).hexdigest()}})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    assert {row["source_path"]: row["name"] for row in block["published"]} == {
        "notes.txt": immutable_artifact_name(Path("notes.txt"), sha256(notes).hexdigest()), "report.md": REPORT_NAME}


@pytest.mark.parametrize("stop", ["registration", "late_claim"])
def test_a_publication_stopped_before_its_registration_leaves_its_names_to_the_next_pass_which_registers_them(
        tmp_path, monkeypatch, stop):
    """The names are taken and the one registration written under the task's publication lock. When that
    registration fails, or a later result's claim does after an earlier one took its name, the pass stops: each name
    it placed stays, holding the result's very bytes and registered by nobody, beside the staged link that proves it
    the pass's own placement (``_staged_links``); every other staged copy goes, and the task's own ``report.md`` and
    the capture's copies stay as they are. A pass that stops again moves no name and leaves each link, whose removal
    waits for a written registration. The next pass finds each such name with its link, registers that very file and
    removes the link, reading nothing from the engine again: one file each, never a second copy."""
    import contextlib

    from ouroboros import artifacts, payload_release_state
    from ouroboros import delegate_folder_results as results
    from ouroboros.temp_sweep import is_atomic_temp

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    store = _store(ctx)
    store.mkdir(parents=True, exist_ok=True)
    (store / "report.md").write_bytes(b"the task's own report\n")
    register, link = artifacts._register_task_artifact_records, results._link
    lock = payload_release_state.publication_lock
    refused, locked, placed = [], [], []

    @contextlib.contextmanager
    def watched(path, **kwargs):
        with lock(path, **kwargs) as held_lock:
            locked.append(True)
            try:
                yield held_lock
            finally:
                locked.pop()

    def full(store, rows):
        refused.append((bool(locked), sorted(row["name"] for row in rows)))
        raise OSError(errno.ENOSPC, "No space left on device")

    def late(temporary, target):
        if placed:  # a later result's claim fails once an earlier one took its name
            refused.append((bool(locked), [name for name in placed if (store / name).is_file()]))
            raise OSError(errno.ENOSPC, "No space left on device")
        link(temporary, target)  # a taken name raises as ever
        placed.append(target.name)
        return ""

    monkeypatch.setattr(payload_release_state, "publication_lock", watched)
    if stop == "registration":
        monkeypatch.setattr(artifacts, "_register_task_artifact_records", full)
    else:
        monkeypatch.setattr(results, "_link", late)
    block = _capture(ctx, held, engine)
    assert (block["status"], block["retry"]) == ("failed", "transient") and engine.decisions == [], block
    names = [FIGURE_NAME, REPORT_NAME] if stop == "registration" else placed
    assert refused == [(True, names)] and len(names) == (2 if stop == "registration" else 1), refused
    assert _root_files(ctx) == sorted(["report.md", *names])
    assert (store / "report.md").read_bytes() == b"the task's own report\n"
    bodies = {REPORT_NAME: REPORT, FIGURE_NAME: FIGURE}
    inodes = {name: os.stat(store / name).st_ino for name in names}
    for name in names:  # its staged link stays beside it, the proof that it is the pass's own placement
        assert (store / name).read_bytes() == bodies[name] and os.stat(store / name).st_nlink == 2
        assert artifacts.registered_task_artifact(ctx.drive_root, "child", name) is None
    left = [path for path in store.iterdir() if is_atomic_temp(path.name)]  # every other staged copy goes
    assert sorted(os.stat(path).st_ino for path in left) == sorted(inodes.values()), left
    cap_dir = custody.delegated_capture_dir(ctx.drive_root, "child", run_id)
    copies = [cap_dir / row["name"] for row in json.loads((cap_dir / "workspace_patch.json").read_bytes())[
        "file_outputs"] if row.get("side") == "after"]
    assert copies and all(path.is_file() for path in copies)  # the capture keeps its own copies
    block = _capture(ctx, held, engine)  # it stops again: no name moves and each link stays as its one proof
    assert (block["status"], block["retry"]) == ("failed", "transient") and engine.decisions == [], block
    assert _root_files(ctx) == sorted(["report.md", *names]) and len(refused) == 2, refused
    assert {name: (os.stat(store / name).st_ino, os.stat(store / name).st_nlink) for name in names} == {
        name: (inode, 2) for name, inode in inodes.items()}
    assert sorted(os.stat(path).st_ino for path in store.iterdir() if is_atomic_temp(path.name)) == sorted(
        inodes.values())
    assert not [name for name in names if artifacts.registered_task_artifact(ctx.drive_root, "child", name)]
    assert (store / "report.md").read_bytes() == b"the task's own report\n"
    monkeypatch.setattr(artifacts, "_register_task_artifact_records", register)
    monkeypatch.setattr(results, "_link", link)
    requested = list(engine.requested)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.requested == requested, block
    assert {row["source_path"]: row.get("name") for row in block["published"]} == {
        "report.md": REPORT_NAME, "out/figure.png": FIGURE_NAME, ".review-evidence/run.log": None}
    assert [artifacts.registered_task_artifact(ctx.drive_root, "child", name)["kind"]
            for name in (FIGURE_NAME, REPORT_NAME)] == [results.RESULT_KIND] * 2
    assert {name: os.stat(store / name).st_ino for name in names} == inodes  # the very files it left
    assert [os.stat(store / name).st_nlink for name in names] == [1] * len(names)  # each its file's one link again
    assert not [path for path in store.iterdir() if is_atomic_temp(path.name)]
    assert _root_files(ctx) == sorted([FIGURE_NAME, REPORT_NAME, "report.md"])


def _finished(data):
    """The run's task and its root finished and the queue's snapshot running nothing: their whole work is over as
    the owner's Free reads it (``payload_release.holds``, every reader real)."""
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    write_task_result(data, "parent", "completed", result="Checked.", root_task_id="parent", delegation_role="root",
                      reason_code="final_message")
    write_task_result(data, "child", "completed", result="The findings are in report.md.", root_task_id="parent",
                      parent_task_id="parent", reason_code="final_message")
    write_queue_document(data / "state" / "queue_snapshot.json", {"ts": utc_now_iso(), "pending": [], "running": []})


def _free_by_hand(ctx, file, capture=None):
    """The owner frees ``file``, one of the run's ``capture`` (its own folder, unless named) or published from it, by
    hand in Storage -> Free: the mind proposes it (``payload_release.propose``) and the owner's exact choice moves it
    (``payload_release.release``), every proof read as it stands, the run's custody among them."""
    import contextlib

    from ouroboros import payload_release as pr
    from ouroboros.task_store import read_document

    data, store, live = Path(ctx.drive_root), _store(ctx), lambda _task: False
    rel, kept = file.relative_to(store).as_posix(), (capture or file.parent).relative_to(store).as_posix()
    size = file.stat().st_size
    assert pr.holds(data, "child", read_document(data, "child"), live) == ""  # nothing holds it: the owner may
    offer = pr.propose(data, "child", [{"path": rel, "role": "a file the run made, as it came home",
                                         "loss": "these bytes are offered here no more"}],
                       {"report": [f"{kept}/workspace_patch.json"], "method": [f"{kept}/engine-files-manifest.json"],
                        "result": ["task_result"]}, "one result file goes, the rest of the run stays", proposer="mind")
    assert offer["ok"], offer
    [found] = [row for row in pr.candidates(data, live) if row["task_id"] == "child"]
    assert pr.release(data, found["row"], live, lambda: contextlib.nullcontext(True)) == ("", size)
    assert not file.exists()


@pytest.mark.parametrize("place", ["after_capture", "after_stage"])
@pytest.mark.parametrize("free", ["settled", "moving", "uncertain"])
def test_a_capture_copy_freed_before_its_publication_is_left_out_and_the_rest_is_published(tmp_path, monkeypatch,
                                                                                         place, free):
    """Once the task's whole work is over (its run's custody settled too), the owner may free a file of the run's
    capture by hand before its results are published: after a publication that waited for room, so the next ordinary
    collection reads the saved capture, or while a publication stages its bytes. That result is then neither read
    again, asked of the engine nor published, its reason said; the others are published, every other capture file
    still verified, and the engine's copy goes as ever. A Free still moving or uncertain holds the publication:
    nothing placed, nothing discarded, the capture owed."""
    import dataclasses

    from ouroboros import artifact_storage
    from ouroboros import delegate_folder_results as results
    from ouroboros import payload_release_state as release_state
    from ouroboros.delegate_collection import collect_terminal
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.task_store import patch_document
    from ouroboros.temp_sweep import is_atomic_temp

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data = Path(ctx.drive_root)
    run_id = start()["run_id"]
    custody._CUSTODY.clear()
    _finished(data)
    _results(engine)
    cap_dir = custody.delegated_capture_dir(data, "child", run_id)

    def copy_of(rows, path):
        [row] = [row for row in rows if row.get("source_path") == path and row.get("side") == "after"]
        return cap_dir / row["name"]

    def owner_frees(figure):
        if free == "settled":
            return _free_by_hand(ctx, figure)
        rel = figure.relative_to(_store(ctx)).as_posix()
        operation = ({"state": "moving", "staging": "st-1", "files": [{"path": rel, "slot": "0"}]} if free == "moving"
                     else {"state": "accounted", "files": [{"path": rel, "slot": "0"}],
                           "not_moved": [{"path": rel, "reason": "unknown_missing"}]})
        patch_document(data, "child", lambda doc: {**doc, release_state.KEY: {
            "offers": {}, "operations": {"op-1": operation}, "released": {}}})

    if place == "after_capture":
        monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a, **_k: False)
        monkeypatch.setattr(results, "_free", lambda where: len(REPORT))  # the figure's copy would cross the floor
        first = _collected(data, engine, run_id, monkeypatch, background=False)["workspace_capture"]
        assert "disposition" not in first and current_run(data, run_id).collection_attempt["retry"] == "transient"
        assert current_run(data, run_id).patch_captured and _root_files(ctx) == [] and engine.decisions == []
        outputs = json.loads((cap_dir / "workspace_patch.json").read_bytes())["file_outputs"]
        figure, report = copy_of(outputs, "out/figure.png"), copy_of(outputs, "report.md")
        owner_frees(figure)
        monkeypatch.setattr(results, "_free", lambda where: 1 << 30)
        requested, hashed = list(engine.requested), _hashed(monkeypatch)
        block = collect_terminal(data, run_id, gateway=engine)["workspace_capture"]
        assert engine.requested == requested and figure not in hashed  # nothing read or asked for again
        if free == "settled":
            assert report in hashed  # the capture's other files are verified as ever
            writer = dataclasses.replace(current_run(data, run_id), authority_source="")
            assert not results.released_copy(data, writer, figure)  # and an applicable copy's every file
    else:
        stage = results._stage

        def freed_once_staged(*args):
            staged = stage(*args)
            [chosen] = [arg for arg in args if isinstance(arg, list)]  # the chosen rows, whatever their place
            owner_frees(copy_of(chosen, "out/figure.png"))
            return staged

        monkeypatch.setattr(results, "_stage", freed_once_staged)
        block = _collected(data, engine, run_id, monkeypatch, background=False)["workspace_capture"]
    assert not [path for path in _store(ctx).iterdir() if is_atomic_temp(path.name)]  # no staged bytes stay behind
    if free != "settled":
        assert "disposition" not in block and current_run(data, run_id).collection_attempt["retry"] == "transient"
        assert _root_files(ctx) == [] and engine.decisions == [] and not (cap_dir / results.PUBLISHED).exists()
        return
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    rows = {row["source_path"]: row for row in block["published"]}
    assert rows["out/figure.png"] == {"source_path": "out/figure.png", "outcome": "not_published",
                                      "reason": "released by the owner in Storage"}
    assert rows["report.md"]["outcome"] == "published" and _root_files(ctx) == [REPORT_NAME]


@pytest.mark.parametrize("linked", [errno.ENOTSUP, errno.EOPNOTSUPP], ids=["ENOTSUP", "EOPNOTSUPP"])
def test_a_volume_without_links_or_exclusive_renames_places_no_name_and_answers_why(tmp_path, monkeypatch, linked):
    """With neither a hard link nor an exclusive rename, ``_link`` places nothing: no placeholder and no rename over a
    name found free, which a writer outside the store's locks (``write_file``) may take in that very instant, so a held
    name keeps its bytes and a free one stays free. A POSIX volume answers both refusals; on Windows the exclusive
    rename is the native ``os.rename`` and its refusal is raised as it is."""
    from ouroboros import delegate_folder_results as results
    from ouroboros import platform_file_rename

    def refused(*_a, **_k):
        raise OSError(linked, os.strerror(linked))

    def missing(*_a, **_k):
        raise OSError(errno.ENOTSUP, "Exclusive rename unavailable")

    replaced = []
    monkeypatch.setattr(os, "link", refused)
    monkeypatch.setattr(platform_file_rename, "rename_exclusive", missing)
    monkeypatch.setattr(os, "replace", lambda *args, **_k: replaced.append(args))
    temporary, held, plain = (tmp_path / name for name in ("staged", "held.md", "report.md"))
    temporary.write_bytes(b"ours\n")
    held.write_bytes(b"theirs\n")
    if os.name == "nt":
        for target in (held, plain):
            with pytest.raises(OSError) as raised:
                results._link(temporary, target)
            assert raised.value.errno == errno.ENOTSUP
    else:
        why = (f"neither a hard link ({errno.errorcode[linked]}) "
               f"nor an exclusive rename ({errno.errorcode[errno.ENOTSUP]})")
        assert results._link(temporary, held) == why and results._link(temporary, plain) == why
    assert held.read_bytes() == b"theirs\n" and not os.path.lexists(plain) and temporary.read_bytes() == b"ours\n"
    assert replaced == []


def test_a_publication_that_would_cross_this_macs_floor_waits_and_keeps_the_copy(tmp_path, monkeypatch):
    """No clone here, and the second copy of the figure would cross this Mac's free space floor: the publication
    waits (transient) with nothing placed and the engine's copy kept; with room, the next pass publishes both."""
    from ouroboros import artifact_storage
    from ouroboros import delegate_folder_results as results

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a, **_k: False)
    monkeypatch.setattr(results, "_free", lambda where: len(REPORT))  # room above the floor for the report alone
    block = _capture(ctx, held, engine)
    assert (block["status"], block["retry"]) == ("failed", "transient"), block
    assert "Publishing out/figure.png waits: no room on this computer" in block["note"]
    assert _root_files(ctx) == [] and engine.decisions == []
    monkeypatch.setattr(results, "_free", lambda where: 1 << 30)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and _root_files(ctx) == [FIGURE_NAME, REPORT_NAME], block


def test_a_remote_copy_never_reads_a_file_of_the_same_name_and_bytes_here(tmp_path, monkeypatch):
    """A file this computer's prepared folder holds with a result's very name and bytes is read there in place of a
    local run's download (``delegate_directory._local_source``); a remote copy's results all come from its engine's
    stream, and no local read is ever made or asked for."""
    from ouroboros import delegate_directory as directory

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    result = start()
    held = custody.replay(ctx.drive_root)[result["run_id"]]
    (Path(held.resource_ref["source_root"]) / "report.md").write_bytes(REPORT)  # same name and bytes, here
    asked = []
    monkeypatch.setattr(directory, "_local_source", lambda *a, **_k: asked.append(a))
    _product(engine, {"report.md": (None, REPORT)})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    assert asked == [] and engine.requested == ["final/files/manifest.json", "final/files/0/after"]
    assert _root_files(ctx) == [REPORT_NAME] and (_store(ctx) / REPORT_NAME).read_bytes() == REPORT


def _unsaved(monkeypatch):
    """The capture's own record (``workspace_patch.json``) cannot be written: the try stops after what it brought home
    and named is recorded, and the capture stays owed. Returns what lets it be written again."""
    from ouroboros import delegate_directory as directory

    written = directory.atomic_write_json

    def refused(path, *args, **kwargs):
        if Path(path).name == "workspace_patch.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        return written(path, *args, **kwargs)

    monkeypatch.setattr(directory, "atomic_write_json", refused)
    return lambda: monkeypatch.setattr(directory, "atomic_write_json", written)


def _card(ctx, monkeypatch):
    """The remote sessions card's own reader (``engine_connections._listing``, the ``places`` a room's card asks by
    run id) over this test's custody and holds: one run's place, then the files its host copy still holds."""
    from ouroboros import config, remote_identity
    from ouroboros.gateway import engine_connections

    monkeypatch.setattr(config, "DATA_DIR", Path(ctx.drive_root))
    monkeypatch.setenv("OUROBOROS_ENGINE_CONNECTIONS", "[]")
    monkeypatch.setattr(engine_connections, "_live_records", lambda: [])
    monkeypatch.setattr(remote_identity, "this_computer_name", lambda: "MacBook Pro")

    def read(run_id):
        try:
            [place] = engine_connections._listing([run_id])["places"]
        finally:
            custody._CUSTODY.clear()
        return place, engine_connections._waiting(str(place.get("invocation_id") or ""))

    return read


@pytest.mark.parametrize(("linked", "renamed"), [(errno.EPERM, errno.ENOSPC), (errno.EPERM, errno.EACCES),
                                                 (errno.EPERM, errno.EIO), (errno.ENOSPC, None),
                                                 (errno.EACCES, None), (errno.ENAMETOOLONG, None)])
def test_only_both_refused_as_unsupported_leave_a_result_unplaced(tmp_path, monkeypatch, linked, renamed):
    """A full disk, a refused permission, an effect not known or a name the volume refuses is never read as a volume
    without links and exclusive renames: ``_link`` raises it as it is, so the publication fails and is retried, or
    ``_claim`` tries the next name, and nothing is placed or left out."""
    from ouroboros import delegate_folder_results as results
    from ouroboros import platform_file_rename

    def link(*_a, **_k):
        raise OSError(linked, os.strerror(linked))

    def rename(*_a, **_k):
        raise OSError(renamed, os.strerror(renamed))

    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(platform_file_rename, "rename_exclusive", rename)
    temporary, target = tmp_path / "staged", tmp_path / "report.md"
    temporary.write_bytes(b"ours\n")
    with pytest.raises(OSError) as raised:
        results._link(temporary, target)
    assert raised.value.errno == (renamed or linked) and not os.path.lexists(target)
    assert temporary.read_bytes() == b"ours\n"


@pytest.mark.parametrize("renamed", [errno.ENOTSUP, None], ids=["no_exclusive_rename", "exclusive_rename"])
def test_a_link_refused_for_a_permission_is_no_volume_without_links(tmp_path, monkeypatch, renamed):
    """EPERM from ``os.link`` is a ``PermissionError``, which a file's flags or a policy answer as well as a volume
    without links: the platform's exclusive rename still places the result. Where it is unavailable too nothing is
    placed and ``LinkRefused``, that ``PermissionError``, names both refusals. It is no leave to write over the name:
    an ordinary copy refuses with it and replaces nothing (``artifacts.copy_artifact_file``), a free name stays free,
    and the folder publisher keeps the result in its capture (the next test)."""
    from ouroboros import artifacts, platform_file_rename
    from ouroboros import delegate_folder_results as results

    def link(*_a, **_k):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    def unavailable(*_a, **_k):
        raise OSError(renamed, os.strerror(renamed))

    monkeypatch.setattr(os, "link", link)
    if renamed:
        monkeypatch.setattr(platform_file_rename, "rename_exclusive", unavailable)
    temporary, target, held = tmp_path / "staged", tmp_path / "report.md", tmp_path / "held.md"
    temporary.write_bytes(b"ours\n")
    held.write_bytes(b"theirs\n")
    if not renamed:  # the platform's own exclusive rename places it
        assert results._link(temporary, target) == "" and target.read_bytes() == b"ours\n" and not temporary.exists()
        return
    for name in (target, held):
        with pytest.raises(platform_file_rename.LinkRefused) as raised:
            results._link(temporary, name)
        assert isinstance(raised.value, PermissionError) and raised.value.errno == errno.EPERM
        assert raised.value.strerror == "neither a hard link (EPERM) nor an exclusive rename (ENOTSUP)"
        assert raised.value.__cause__.errno == renamed
    with pytest.raises(PermissionError):
        artifacts.copy_artifact_file(temporary, held, exclusive=True)
    assert not os.path.lexists(target) and held.read_bytes() == b"theirs\n" and temporary.read_bytes() == b"ours\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["held.md", "staged"]  # no copy's temporary stays


@pytest.mark.skipif(os.name == "nt", reason="a POSIX volume's answer: Windows renames exclusively by os.rename")
@pytest.mark.parametrize("linked", [errno.ENOTSUP, errno.EPERM], ids=["ENOTSUP", "EPERM"])
def test_a_volume_with_neither_links_nor_exclusive_renames_keeps_results_readable_in_the_capture_after_the_discard(
        tmp_path, monkeypatch, linked):
    """Where the task's files can neither link nor rename exclusively, no result takes a name there (none renamed over
    one found free): each stays in the capture, not published, its row naming why and its capture address, and the
    discard goes ahead as for any published result. After it the Files route (``?relpath=``) reads the exact verified
    bytes there, under the capture's technical name, while the row keeps the run's own file name. A link refused for
    a permission (EPERM) where the exclusive rename is unavailable too places nothing either (``LinkRefused``), is
    named by both refusals and never retried as if the next pass could place it."""
    from urllib.parse import quote

    from ouroboros import platform_file_rename
    from ouroboros.task_results import write_task_result
    from tests._task_file_http import task_file_client

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    store, link, rename = _store(ctx), os.link, platform_file_rename.rename_exclusive

    def refused(source, target, *args, **kwargs):
        if Path(target).parent == store:
            raise OSError(linked, os.strerror(linked))
        return link(source, target, *args, **kwargs)

    def missing(source, target, *args, **kwargs):
        if Path(target).parent == store:
            raise OSError(errno.ENOTSUP, "Exclusive rename unavailable")
        return rename(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "link", refused)
    monkeypatch.setattr(platform_file_rename, "rename_exclusive", missing)
    _product(engine, {"report.md": (None, REPORT), "a/table.csv": (None, TABLE), "b/table.csv": (None, TABLE)})
    block = _capture(ctx, held, engine)
    assert block.get("disposition") == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    rows = {row["source_path"]: row for row in block["published"]}
    assert {path: (row["outcome"], row["code"]) for path, row in rows.items()} == dict.fromkeys(
        ("report.md", "a/table.csv", "b/table.csv"), ("not_published", "no_exclusive_placement"))
    why = f"neither a hard link ({errno.errorcode[linked]}) nor an exclusive rename ({errno.errorcode[errno.ENOTSUP]})"
    assert why in rows["report.md"]["reason"]
    assert _root_files(ctx) == [] and not [item for item in store.iterdir()  # no name, placeholder or temporary
                                           if item.is_file() and item.read_bytes() in (REPORT, TABLE, b"")]
    capture = rows["report.md"]["capture"]
    name = capture.rsplit("/", 1)[-1]
    assert capture == f"delegated_runs/{run_id}/{name}" and name.startswith("after-") and name != "report.md"
    assert rows["a/table.csv"]["capture"] == rows["b/table.csv"]["capture"] != capture
    write_task_result(Path(ctx.drive_root), held.task_id, "running")
    with task_file_client(Path(ctx.drive_root)) as http:
        response = http.get(f"/api/tasks/{held.task_id}/artifacts/{name}?relpath={quote(capture, safe='')}")
    assert response.status_code == 200 and response.content == REPORT, (response.status_code, response.text[:300])


@pytest.mark.parametrize("later", ["home", "gone", "let_go"])
def test_a_listing_that_comes_home_on_a_later_try_settles_the_unlisted_rest_it_owed(tmp_path, monkeypatch, later):
    """A try whose listing was refused names the copy's unlisted rest as its one debt (``UNLISTED``); that try's
    capture was not saved, so the next try asks again. A listing that comes home whole settles that debt, every file
    returning; one the engine no longer holds (HTTP 410) ends it, since none of the copy's files can come home any
    more; once the owner let that rest go, the next try asks the engine for nothing, its gap saying so. Either way
    nothing waits for Let them go: the engine's copy goes and its host folder is retired."""
    from ouroboros import remote_returns
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    served, saved = engine.stream_run_artifact, _unsaved(monkeypatch)
    _answering(engine, "final/files/manifest.json",
               ClaudexorUnavailable("artifact_unavailable", "not served", status_code=413))
    block = _capture(ctx, held, engine)
    assert block["status"] == "failed" and "disposition" not in block, block
    assert [row["path"] for row in remote_returns.unreturned(held.invocation_id)] == [remote_returns.UNLISTED]
    engine.stream_run_artifact = served
    if later == "gone":
        _answering(engine, "final/files/manifest.json",
                   ClaudexorUnavailable("artifact_unavailable", "gone", status_code=410))
    if later == "let_go":
        assert _let_them_go(held.invocation_id) == 1
    saved()
    engine.requested = []
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    assert remote_returns.unreturned(held.invocation_id) == []
    assert _root_files(ctx) == ([FIGURE_NAME, REPORT_NAME] if later == "home" else [])
    if later == "let_go":  # nothing of the copy was asked for again
        assert engine.requested == [] and [gap["reason"] for gap in block["gaps"]] == ["let_go"], block
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]


@pytest.mark.parametrize("when", ["before", "while_read"])
def test_a_file_the_owner_let_go_after_an_earlier_try_is_neither_read_nor_placed_and_the_rest_comes_home(
        tmp_path, monkeypatch, when):
    """A try whose capture was not saved left the figure waiting on the host (refused, HTTP 413). The owner's Let them
    go of it holds on every later try: pressed before that try, no byte of it is asked of the engine; pressed while
    its bytes are read, none of them is placed, as decided under the session's own lock, which the press takes too.
    Its gap says the owner let it go; the report, read again, comes home and is published; nothing waits, so the
    engine's copy goes, the card counts what came, and the host folder is retired."""
    from ouroboros import remote_returns
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    card = _card(ctx, monkeypatch)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    served, saved = engine.stream_run_artifact, _unsaved(monkeypatch)
    _answering(engine, "final/files/2/after",
               ClaudexorUnavailable("artifact_unavailable", "not served", status_code=413))
    block = _capture(ctx, held, engine)
    assert block["status"] == "failed" and "disposition" not in block, block
    assert [row["path"] for row in remote_returns.unreturned(held.invocation_id)] == ["out/figure.png"]
    cap_dir = custody.delegated_capture_dir(ctx.drive_root, "child", run_id)
    (cap_dir / "after-3").unlink()  # the report's verified copy is gone: the next try reads it again
    engine.stream_run_artifact, pressed = served, []
    if when == "before":
        assert _let_them_go(held.invocation_id) == 1
    else:
        def pressed_while_read(rid, artifact, sink, *, expected=None):
            if artifact == "final/files/2/after":
                pressed.append(remote_returns.release(held.invocation_id))  # the owner's press, mid-read
            return served(rid, artifact, sink, expected=expected)

        engine.stream_run_artifact = pressed_while_read
    saved()
    engine.requested = []
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    assert engine.requested == ["final/files/manifest.json", "final/files/3/after", *(
        ["final/files/2/after"] if when == "while_read" else [])], engine.requested
    assert pressed == ([1] if when == "while_read" else []) and not (cap_dir / "after-2").exists()
    [gap] = [gap for gap in block["gaps"] if gap["path"] == "out/figure.png"]
    assert (gap["reason"], gap["outcome"]) == ("let_go", "unreturned"), gap
    assert remote_returns.unreturned(held.invocation_id) == []
    assert {row["source_path"]: row.get("name") for row in block["published"]} == {
        "report.md": REPORT_NAME, ".review-evidence/run.log": None}
    assert _root_files(ctx) == [REPORT_NAME] and (_store(ctx) / REPORT_NAME).read_bytes() == REPORT
    place, waiting = card(run_id)
    assert place["returned"]["changed_files"] == 1 and waiting == [], (place, waiting)
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]


def test_identical_results_stage_one_copy_and_need_room_for_it_once(tmp_path, monkeypatch):
    """Two results with the same bytes and the same name stage one copy here (no clone): room for that one copy
    publishes both under that name, never waiting for room a second copy would take, and the name the first placed
    is known again by its file, never read back for the second."""
    from ouroboros import artifact_storage
    from ouroboros import delegate_folder_results as results
    from ouroboros.temp_sweep import is_atomic_temp

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _product(engine, {"a/table.csv": (None, TABLE), "b/table.csv": (None, TABLE)})
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a, **_k: False)

    def room(where):  # one copy's room and a little, less what is staged there already
        return len(TABLE) + 4 - sum(path.stat().st_size for path in Path(where).iterdir() if is_atomic_temp(path.name))

    monkeypatch.setattr(results, "_free", room)
    hashed = _hashed(monkeypatch)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    assert not [path for path in hashed if path.parent == _store(ctx)], hashed
    assert {row["source_path"]: row["name"] for row in block["published"]} == {"a/table.csv": TABLE_NAME,
                                                                                "b/table.csv": TABLE_NAME}
    assert _root_files(ctx) == [TABLE_NAME] and (_store(ctx) / TABLE_NAME).read_bytes() == TABLE


@pytest.mark.skipif(os.name != "posix", reason="POSIX sparse fallback")
def test_folder_result_publication_stays_sparse_when_the_clone_is_refused(tmp_path, monkeypatch):
    from ouroboros import artifact_storage, artifacts

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, _sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    body = b"head" + bytes((2 << 20) - 4) + b"tail" + bytes((1 << 20) - 4)
    digest = sha256(body).hexdigest()
    _product(engine, {"disk.img": (None, body)})
    store, refused = _store(ctx), []

    def refuse_clone(source, destination):
        refused.append((source, destination))
        return False

    monkeypatch.setattr(artifact_storage, "clone_file", refuse_clone)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    [row] = block["published"]
    target = store / _named("disk.img", body)
    assert row["outcome"] == "published" and row["read"]["path"] == str(target)
    assert (row["size"], row["sha256"]) == (len(body), digest)
    [(source, temporary)] = refused
    assert source.parent == custody.delegated_capture_dir(ctx.drive_root, held.task_id, held.run_id)
    assert temporary.parent == store and not temporary.exists()
    assert artifacts.stream_artifact_file(target, expected=row) == {"size": len(body), "sha256": digest}
    assert target.stat().st_size == len(body)

    probe = store / ".sparse-probe"
    with probe.open("xb") as handle:
        handle.write(b"head")
        handle.truncate(len(body))
    if probe.stat().st_blocks * 512 >= len(body) // 4:
        pytest.skip("the test filesystem does not expose sparse allocation")
    allocated = target.stat().st_blocks * 512
    print(f"folder result logical bytes={len(body)} allocated bytes={allocated} sha256={digest}")
    assert allocated < len(body) // 4


def test_a_publication_whose_receipt_is_lost_reads_each_registered_result_once(tmp_path, monkeypatch):
    """Without its receipt (``PUBLISHED``) a later pass publishes the capture again and finds the registered names
    that hold its results: it reads each one's bytes once, as it stages, and under its lock knows that file again by
    its identity (``_held_by``), placing and registering nothing new."""
    from collections import Counter

    from ouroboros import delegate_folder_results as results
    from ouroboros.delegate_custody_current import run as current_run

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    root, store = ctx.drive_root, _store(ctx)
    run_id = start()["run_id"]
    custody._CUSTODY.clear()
    _results(engine)
    block = _collected(root, engine, run_id, monkeypatch, background=False)["workspace_capture"]
    assert block["disposition"] == custody.EVIDENCE_RETAINED and _root_files(ctx) == [FIGURE_NAME, REPORT_NAME]
    entry = current_run(root, run_id)
    receipt = custody.delegated_capture_dir(root, entry.task_id, run_id) / results.PUBLISHED
    first = json.loads(receipt.read_bytes())["files"]
    receipt.unlink()
    known, hashed = results._known(store), _hashed(monkeypatch)
    assert results.publish_results(root, entry) == first
    assert Counter(path for path in hashed if path.parent == store) == {store / FIGURE_NAME: 1,
                                                                        store / REPORT_NAME: 1}, hashed
    assert results._known(store) == known and _root_files(ctx) == [FIGURE_NAME, REPORT_NAME]


def test_a_result_named_like_a_chat_image_takes_its_own_name_and_opens_as_itself(tmp_path, monkeypatch):
    """The task's files answer a chat image's address (``chat-media-<64 hex>.<ext>``) from the chat's media before any
    file so named (``artifacts.resolve_chat_media_path``): a result of that name takes its content-addressed one,
    which the Files card offers and serves as these bytes."""
    from ouroboros.task_results import write_task_result
    from tests._task_file_http import task_file_client

    plain = f"chat-media-{'ab' * 32}.png"
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    write_task_result(ctx.drive_root, "child", "running", root_task_id="parent", parent_task_id="parent")
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _product(engine, {f"figures/{plain}": (None, FIGURE)})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    [row] = block["published"]
    assert row["name"] == f"chat-media-{'ab' * 32}-{sha256(FIGURE).hexdigest()[:12]}.png", row
    assert _root_files(ctx) == [row["name"]]
    with task_file_client(ctx.drive_root) as http:
        rows = {item.get("name"): item for item in http.get("/api/tasks/child").json()["artifacts"]
                if isinstance(item, dict)}
        assert _card_download(rows, row["name"]), rows[row["name"]]
        served = http.get(f"/api/tasks/child/artifacts/{row['name']}")
        assert served.status_code == 200 and served.content == FIGURE


def test_a_publication_receipt_is_a_record_storage_never_offers_to_free(tmp_path, monkeypatch):
    """The receipt that answers a capture's later passes (``PUBLISHED``) is a record of that publication, which
    Storage keeps as it keeps every manifest (``payload_release.protected``)."""
    from ouroboros import delegate_folder_results as results
    from ouroboros import payload_release

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    assert _capture(ctx, held, engine)["disposition"] == custody.EVIDENCE_RETAINED
    receipt = custody.delegated_capture_dir(ctx.drive_root, "child", run_id) / results.PUBLISHED
    assert receipt.is_file()
    assert payload_release.protected(receipt.relative_to(_store(ctx)).as_posix()) == "protected_record"


def test_a_name_a_writer_registered_as_changeable_is_never_a_results_name(tmp_path, monkeypatch):
    """A name the task's files register for bytes a writer may still change (no ``immutable``: ``write_file`` and the
    like) is passed over even while it holds a result's very bytes: the result takes its longer name, with its whole
    digest, and the writer's file and registration stay as they were."""
    from ouroboros import artifacts
    from ouroboros import delegate_folder_results as results

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    store, digest = _store(ctx), sha256(REPORT).hexdigest()
    store.mkdir(parents=True, exist_ok=True)
    (store / REPORT_NAME).write_bytes(REPORT)
    artifacts._register_task_artifact_records(store, [
        {"kind": "tool_output", "name": REPORT_NAME, "path": str(store / REPORT_NAME), "size": len(REPORT),
         "sha256": digest, "status": "ready", "errors": []}])
    before = artifacts.registered_task_artifact(ctx.drive_root, "child", REPORT_NAME)
    _results(engine)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    names = {row["source_path"]: row.get("name") for row in block["published"]}
    whole = immutable_artifact_name(Path("report.md"), digest)
    assert (names["report.md"], names["out/figure.png"]) == (whole, FIGURE_NAME), names
    assert (store / REPORT_NAME).read_bytes() == REPORT and (store / whole).read_bytes() == REPORT
    assert artifacts.registered_task_artifact(ctx.drive_root, "child", REPORT_NAME) == before
    assert artifacts.registered_task_artifact(ctx.drive_root, "child", whole)["kind"] == results.RESULT_KIND


@pytest.mark.parametrize("winerror", [1, 50, 123])
def test_a_windows_volume_without_links_renames_and_a_bad_name_stays_its_own_error(tmp_path, monkeypatch, winerror):
    """``os.link`` on a Windows volume without hard links answers ERROR_INVALID_FUNCTION (``winerror`` 1, errno EINVAL)
    or ERROR_NOT_SUPPORTED (50): the result takes its name by the exclusive rename instead. ERROR_INVALID_NAME (123,
    EINVAL as well) is the name's own refusal and stays one, which ``_claim`` answers with the next name. A stand-in
    for the native run."""
    from ouroboros import delegate_folder_results as results

    class Refused(OSError):
        def __init__(self):
            super().__init__(errno.EINVAL, "refused")
            self.winerror = winerror

    def link(*_a, **_k):
        raise Refused()

    monkeypatch.setattr(os, "link", link)
    temporary, target = tmp_path / "staged", tmp_path / "report.md"
    temporary.write_bytes(b"ours\n")
    if winerror == 123:
        with pytest.raises(OSError) as refused:
            results._link(temporary, target)
        assert refused.value.winerror == 123 and not target.exists() and temporary.read_bytes() == b"ours\n"
        return
    results._link(temporary, target)
    assert target.read_bytes() == b"ours\n" and not temporary.exists()


def test_a_rule_named_path_holding_a_results_bytes_never_takes_them_home(tmp_path, monkeypatch):
    """A compiled cache file with a report's very bytes is still a path the patch rules leave on the host: its gap
    is ``kept_by_rule``, and the report's verified bytes never become a record of it."""
    pyc = "zz/__pycache__/report.cpython-312.pyc"
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _product(engine, {"report.md": (None, REPORT), pyc: (None, REPORT)})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    assert [(gap["path"], gap["outcome"]) for gap in block.get("gaps", [])] == [(pyc, "kept_by_rule")], block
    assert [row["source_path"] for row in block["file_outputs"] if row.get("source_path")] == ["report.md"]
    assert engine.requested == ["final/files/manifest.json", "final/files/0/after"]
    assert _root_files(ctx) == [REPORT_NAME]


def test_a_mode_alone_changed_never_brings_its_bytes_home(tmp_path, monkeypatch):
    """A file whose content the run left as it was, its mode alone changed, is this computer's own staged input: the
    kept listing records the new mode, and its bytes neither cross back nor become a result."""
    script = b"#!/bin/sh\necho checked\n"
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _product(engine, {"report.md": (None, REPORT), "tools/run.sh": (script, script)})
    listing = json.loads(engine.raw)
    [row] = [row for row in listing["entries"] if row["path"] == "tools/run.sh"]
    row["after"]["mode"] = 0o755
    engine.raw = json.dumps(listing).encode()
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    assert engine.requested == ["final/files/manifest.json", "final/files/0/after"]
    assert _root_files(ctx) == [REPORT_NAME]
    kept = json.loads(Path(block["file_outputs"][0]["path"]).read_bytes())
    assert [entry["after"]["mode"] for entry in kept["entries"] if entry["path"] == "tools/run.sh"] == [0o755]


def test_a_folder_copys_host_folder_waits_for_no_continuation_and_every_other_hold_stays(tmp_path, monkeypatch):
    """A Continue of an evidence-only folder copy stages a copy of its own (its engine makes every directory run a new
    envelope), so once the result is disposed a continuable line keeps nothing on the host. The owner's Keep still
    holds it, and a staged Git copy's continuation still holds its own."""
    import dataclasses

    from ouroboros import delegate_continuation, owner_keep

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    _results(engine)
    assert _capture(ctx, held, engine)["disposition"] == custody.EVIDENCE_RETAINED
    row = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    monkeypatch.setattr(delegate_continuation, "still_continuable", lambda *_a, **_k: True)
    assert remote_retirement.copy_hold(ctx.drive_root, row) == ""
    git = dataclasses.replace(row, resource_ref={**row.resource_ref, "workspace_kind": "git"})
    assert remote_retirement.copy_hold(ctx.drive_root, git) == "continuable"
    monkeypatch.setattr(owner_keep, "is_kept", lambda *_a, **_k: True)
    assert remote_retirement.copy_hold(ctx.drive_root, row) == "owner_keep"


@pytest.mark.parametrize("engine_at", ["here", "remote"])
def test_only_bytes_another_host_sent_keep_this_macs_floor_when_published(tmp_path, monkeypatch, engine_at):
    """A disk just under this Mac's 10 GiB floor (``remote_returns.MAC_FREE_FLOOR``) and no clone: this computer's own
    engine's results need only fit, and are published; the bytes a remote engine sent keep the floor, so their
    publication waits (transient) with nothing placed and the engine's copy kept."""
    import shutil
    from types import SimpleNamespace

    from ouroboros import artifact_storage
    from ouroboros import delegate_folder_results as results
    from ouroboros.remote_returns import MAC_FREE_FLOOR

    scratch, metadata = _folderless(tmp_path)
    floor = results._free
    if engine_at == "here":
        ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    else:
        ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
        monkeypatch.setattr(results, "_free", floor)  # the floor itself, over the disk below
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    monkeypatch.setattr(artifact_storage, "clone_file", lambda *_a, **_k: False)
    store = _store(ctx)  # Only the remote case has room for capture but not publication.
    monkeypatch.setattr(shutil, "disk_usage", lambda where: SimpleNamespace(
        total=1 << 40, used=0, free=MAC_FREE_FLOOR - 1 if engine_at == "here" or Path(where) == store else 1 << 40))
    block = _capture(ctx, held, engine)
    if engine_at == "here":
        assert block["disposition"] == custody.EVIDENCE_RETAINED, block
        assert _root_files(ctx) == [FIGURE_NAME, REPORT_NAME] and (_store(ctx) / FIGURE_NAME).read_bytes() == FIGURE
        return
    assert (block["status"], block["retry"]) == ("failed", "transient"), block
    assert "no room on this computer" in block["note"] and _root_files(ctx) == [] and engine.decisions == []


@pytest.mark.parametrize("ending", ["files", "no_changes", "waiting", "ended"])
def test_the_remote_sessions_card_reads_a_folder_copys_return_and_what_still_waits(tmp_path, monkeypatch, ending):
    """The card's own reader reads a folder copy's receipt as it reads a staged copy's: every file home gives its
    session a receipt counting what came (``returned``), a successful run that changed nothing one of nothing
    (``no_changes``), and a file still waiting on the host the receipt of what came, that file named as waiting. A
    run that ended without success and listed no changed files gets the last receipt saying so (``unlisted``,
    ``ended``), with no count and no time, never a card left reading as if its return were still to come."""
    from ouroboros import remote_returns

    if ending == "waiting":
        monkeypatch.setattr(remote_returns, "TOTAL_MAX", 4096)  # the figure is over the session's allowance
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    card = _card(ctx, monkeypatch)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    if ending in ("no_changes", "ended"):
        state = "succeeded" if ending == "no_changes" else "failed"
        engine.get_run = lambda rid, **_k: {"summary": {"state": state, "effectiveAccess": "workspace_write"}}
    if ending == "ended":
        assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": run_id, "state": "failed"})
    block = _capture(ctx, held, engine)
    place, waiting = card(run_id)
    assert (place["computer"], place["invocation_id"]) == ("vps", held.invocation_id), place
    if ending == "ended":
        assert block["status"] == "ready" and waiting == [], (block, waiting)
        assert place["returned"] == {"state": "unlisted", "outcome": "ended", "changed_files": None,
                                     "evidence_files": None, "ignored": 0, "at": None}, place
        return
    if ending == "waiting":
        assert place["returned"]["changed_files"] == 1 and [row["path"] for row in waiting] == ["out/figure.png"], (
            place, waiting)
        return
    assert block["status"] == "ready" and waiting == [], (block, waiting)
    returned = place["returned"]
    assert {key: returned[key] for key in ("state", "changed_files", "evidence_files", "ignored")} == (
        {"state": "returned", "changed_files": 2, "evidence_files": 1, "ignored": 0} if ending == "files" else
        {"state": "no_changes", "changed_files": 0, "evidence_files": 0, "ignored": 0}), returned
    assert (type(returned["at"]) is float) == (ending == "files"), returned  # nothing delivered, no time


def test_a_capture_retried_from_the_bytes_it_verified_keeps_the_cards_return_time(tmp_path, monkeypatch):
    """The card's time is a delivery's: a later try of the same capture that only reuses the bytes an earlier try
    verified (none read from the engine again) leaves the time that delivery set."""
    from types import SimpleNamespace

    from ouroboros import delegate_folder_results as results

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    card = _card(ctx, monkeypatch)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    clock = [100.0]
    monkeypatch.setattr(results, "time", SimpleNamespace(time=lambda: clock[0]))
    saved = _unsaved(monkeypatch)
    block = _capture(ctx, held, engine)
    assert block["status"] == "failed" and "disposition" not in block, block
    assert card(run_id)[0]["returned"]["at"] == 100.0  # this try brought the files home
    saved()
    clock[0], requested = 200.0, len(engine.requested)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    assert not [path for path in engine.requested[requested:] if path.endswith("/after")]  # nothing read again
    assert card(run_id)[0]["returned"]["at"] == 100.0


def test_a_return_whose_card_receipt_cannot_be_written_keeps_every_debt_it_would_settle(tmp_path, monkeypatch):
    """The card's receipt is written before any debt it settles ends: while it cannot be written, the unlisted rest an
    earlier try named still waits on the card, the capture stays owed and the engine's copy is kept; the next try
    writes it and only then settles that debt."""
    from ouroboros import remote_returns
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    card = _card(ctx, monkeypatch)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    served, saved = engine.stream_run_artifact, _unsaved(monkeypatch)
    _answering(engine, "final/files/manifest.json",
               ClaudexorUnavailable("artifact_unavailable", "not served", status_code=413))
    assert _capture(ctx, held, engine)["status"] == "failed"
    engine.stream_run_artifact = served
    saved()
    written = remote_returns.record_full_return

    def unwritable(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(remote_returns, "record_full_return", unwritable)
    block = _capture(ctx, held, engine)
    assert block["status"] == "failed" and "disposition" not in block and engine.decisions == [], block
    place, waiting = card(run_id)
    assert place["returned"] is None and [row["path"] for row in waiting] == [remote_returns.UNLISTED], (place, waiting)
    monkeypatch.setattr(remote_returns, "record_full_return", written)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    place, waiting = card(run_id)
    assert place["returned"]["state"] == "returned" and waiting == [], (place, waiting)


@pytest.mark.parametrize("gone", ["unavailable", "withheld"])
def test_a_file_an_earlier_try_owed_that_the_next_listing_ends_as_a_final_gap_ends_its_debt_without_counting(
        tmp_path, monkeypatch, gone):
    """A file one try left owed (HTTP 413, the try stopped after its debt was saved) that the next try's complete
    listing ends as a final gap, gone from the engine (HTTP 410) or read and found to hold this installation's
    settings (withheld): that debt ends with the card's receipt, which counts only the report that came home, so
    nothing waits on the card and the discard is not held for Let them go."""
    from ouroboros import remote_returns, secret_masking
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    card = _card(ctx, monkeypatch)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    served, saved = engine.stream_run_artifact, _unsaved(monkeypatch)
    figure = "final/files/2/after"  # ``_product`` lists out/figure.png third
    _answering(engine, figure, ClaudexorUnavailable("artifact_unavailable", "not served", status_code=413))
    assert _capture(ctx, held, engine)["status"] == "failed"
    assert [row["path"] for row in remote_returns.unreturned(held.invocation_id)] == ["out/figure.png"]
    saved()
    engine.stream_run_artifact = served
    if gone == "unavailable":
        _answering(engine, figure, ClaudexorUnavailable("artifact_unavailable", "gone", status_code=410))
    else:  # served now, holding a setting's bytes no other result holds
        monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: (FIGURE[100:140],))
    block = _capture(ctx, held, engine)
    assert block.get("disposition") == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    place, waiting = card(run_id)
    assert waiting == [] and remote_returns.unreturned(held.invocation_id) == [], (place, waiting)
    returned = place["returned"]
    assert (returned["state"], returned["changed_files"], returned["evidence_files"]) == ("returned", 1, 1), returned
    saved_capture = json.loads((custody.delegated_capture_dir(ctx.drive_root, held.task_id, run_id)
                                / "workspace_patch.json").read_text(encoding="utf-8"))
    assert [(gap["path"], gap["outcome"]) for gap in saved_capture["gaps"]] == [("out/figure.png", gone)]
    assert _root_files(ctx) == [REPORT_NAME]


def test_a_record_of_what_waits_that_cannot_be_read_gives_no_full_receipt(tmp_path, monkeypatch):
    """A record of the files waiting on the host that cannot be read may hold debts this return cannot see: the card
    gets no full receipt over it, the capture stays owed and the engine's copy is kept. Once the record reads again
    and holds nothing, the next try writes the receipt and the discard goes ahead."""
    from ouroboros import remote_returns

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    card = _card(ctx, monkeypatch)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    record = remote_returns._hold_path(held.invocation_id)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("{not a record", encoding="utf-8")
    block = _capture(ctx, held, engine)
    assert block["status"] == "failed" and "disposition" not in block and engine.decisions == [], block
    assert card(run_id)[0]["returned"] is None and record.read_text(encoding="utf-8") == "{not a record"
    record.write_text(json.dumps({"invocation_id": held.invocation_id, "files": []}), encoding="utf-8")
    block = _capture(ctx, held, engine)
    assert block.get("disposition") == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    assert card(run_id)[0]["returned"]["changed_files"] == 2


def test_a_capture_copy_freed_while_its_capture_waited_for_room_is_never_read_again(tmp_path, monkeypatch):
    """A try short of room here keeps the bytes it verified and the capture owed. Once the task is over the owner may
    free such a copy in Storage: the next try neither asks the engine for those bytes again nor writes them back at
    their released address. That result is not published, its reason said; the rest come home and are published."""
    from ouroboros import payload_release_state as release_state
    from ouroboros import remote_returns
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata, free=4096)
    data = Path(ctx.drive_root)
    run_id = start()["run_id"]
    held = custody.replay(data)[run_id]
    custody._CUSTODY.clear()
    _finished(data)
    _results(engine)
    block = _capture(ctx, held, engine)
    assert (block["status"], block["retry"]) == ("failed", "transient"), block
    assert engine.requested == ["final/files/manifest.json", "final/files/3/after"]  # the small report came
    cap_dir = custody.delegated_capture_dir(data, "child", held.run_id)
    [report] = [path for path in cap_dir.rglob("*") if path.is_file() and path.read_bytes() == REPORT]
    rel = report.relative_to(_store(ctx)).as_posix()
    report.unlink()  # the owner's Free moved it away and accounted it
    patch_document(data, "child", lambda doc: {**doc, release_state.KEY: {
        "offers": {}, "operations": {"op-1": {"state": "accounted", "files": [{"path": rel, "slot": "0"}]}},
        "released": {rel: {"at": "2026-12-06T00:00:00Z", "operation": "op-1", "bytes": len(REPORT),
                           "sha256": sha256(REPORT).hexdigest()}}}})
    monkeypatch.setattr(remote_returns.ReturnBudget, "_free", lambda self, where=None: 4 << 30)
    engine.requested = []
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    assert engine.requested == ["final/files/manifest.json", "final/files/2/after", "final/files/0/after"]
    assert not report.exists()
    rows = {row["source_path"]: row for row in block["published"]}
    assert rows["report.md"] == {"source_path": "report.md", "outcome": "not_published",
                                 "reason": "released by the owner in Storage"}
    assert rows["out/figure.png"]["outcome"] == "published" and _root_files(ctx) == [FIGURE_NAME]


@pytest.mark.parametrize("free", ["settled", "moving"])
def test_a_capture_copy_freed_while_its_bytes_come_home_again_is_never_placed_at_its_address(tmp_path, monkeypatch,
                                                                                            free):
    """An earlier try kept the figure, then stopped before its capture was saved. While the next try reads the
    figure's bytes from the engine again, the owner frees that copy in Storage: where they would be placed, the task's
    release state is read anew under its publication lock. A settled Free leaves the address empty and the result
    unpublished with its reason; one still moving places nothing there and keeps the capture owed until it settles,
    and the next try asks the engine for nothing again. The report beside it comes home and is published as ever."""
    from ouroboros import delegate_folder_results as results
    from ouroboros import payload_release_state as release_state
    from ouroboros import remote_returns
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data = Path(ctx.drive_root)
    run_id = start()["run_id"]
    held = custody.replay(data)[run_id]
    custody._CUSTODY.clear()
    _finished(data)
    _results(engine)
    served, saved = engine.stream_run_artifact, _unsaved(monkeypatch)
    _answering(engine, "final/files/3/after", ClaudexorUnavailable("artifact_unavailable", "not served", status_code=413))
    block = _capture(ctx, held, engine)  # the figure came home, the report did not, and the capture was not saved
    assert block["status"] == "failed" and "disposition" not in block, block
    figure = custody.delegated_capture_dir(data, "child", held.run_id) / "after-2"
    assert figure.read_bytes() == FIGURE
    rel = figure.relative_to(_store(ctx)).as_posix()

    def owner_frees(state):
        released = {rel: {"at": "2026-12-06T00:00:00Z", "operation": "op-1", "bytes": len(FIGURE),
                          "sha256": sha256(FIGURE).hexdigest()}} if state == "accounted" else {}
        operation = {"state": state, "files": [{"path": rel, "slot": "0"}], **(
            {"staging": "st-1"} if state == "moving" else {})}
        patch_document(data, "child", lambda doc: {**doc, release_state.KEY: {
            "offers": {}, "operations": {"op-1": operation}, "released": released}})

    verified = results.RemoteReturn._verified

    def freed_as_it_is_reached(way, dest, state, size):
        if dest == figure and figure.exists():  # the owner's Free moves it away as this try reaches it
            figure.unlink()
            owner_frees("accounted" if free == "settled" else "moving")
        return verified(way, dest, state, size)

    monkeypatch.setattr(results.RemoteReturn, "_verified", freed_as_it_is_reached)
    engine.stream_run_artifact, engine.requested = served, []
    saved()
    block = _capture(ctx, held, engine)
    assert engine.requested == ["final/files/manifest.json", "final/files/3/after", "final/files/2/after"]
    assert not figure.exists()  # read again before the Free landed, never placed at its address
    if free == "moving":
        assert (block["status"], block["retry"]) == ("failed", "transient") and "disposition" not in block, block
        assert _root_files(ctx) == [] and engine.decisions == []
        owner_frees("accounted")
        engine.requested = []
        block = _capture(ctx, held, engine)
        assert engine.requested == ["final/files/manifest.json"] and not figure.exists()
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    rows = {row["source_path"]: row for row in block["published"]}
    assert rows["out/figure.png"] == {"source_path": "out/figure.png", "outcome": "not_published",
                                      "reason": "released by the owner in Storage"}
    assert rows["report.md"]["outcome"] == "published" and _root_files(ctx) == [REPORT_NAME]
    assert remote_returns.unreturned(held.invocation_id) == []


def test_a_later_wait_reads_the_task_file_names_a_background_publication_gave(tmp_path, monkeypatch):
    """A later wait rebuilds the block from the saved capture (``capture_projection``), not from the disposition that
    published it: the block names the publication's receipt, so the task file name a result took beside a file that
    kept its own name is still read there."""
    from ouroboros import delegate_capture_job, execution_domain
    from ouroboros import delegate_folder_results as results
    from ouroboros.delegate_collection import capture_projection
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.subagent_integration_delegated import retain_run_evidence

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    root, store = ctx.drive_root, _store(ctx)
    write_task_result(root, "child", "running", root_task_id="parent", parent_task_id="parent")
    store.mkdir(parents=True, exist_ok=True)
    (store / "report.md").write_bytes(b"the task's own report\n")
    run_id = start()["run_id"]
    _results(engine)
    assert custody.emit(root, custody.SETTLED, {"run_id": run_id, "state": "succeeded"})
    custody._CUSTODY.clear()
    monkeypatch.setattr(execution_domain, "run_gateway", lambda record, default, **_k: engine)
    assert delegate_capture_job.request_or_result(root, current_run(root, run_id), generation=1)["status"] == "pending"
    assert delegate_capture_job._capture(root, current_run(root, run_id), lambda: False)
    prepared = delegate_capture_job.request_or_result(root, current_run(root, run_id), generation=1)
    assert delegate_capture_job.accept_result(root, current_run(root, run_id), prepared)
    block = retain_run_evidence(root, current_run(root, run_id), prepared, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    alias = f"report-{sha256(REPORT).hexdigest()[:12]}.md"
    assert {row["source_path"]: row.get("name") for row in block["published"]}["report.md"] == alias
    again = capture_projection(root, current_run(root, run_id))
    cap_dir = custody.delegated_capture_dir(root, "child", run_id)
    assert again["published_read"] == {"root": "artifact_store",
                                       "path": f"delegated_runs/{cap_dir.name}/{results.PUBLISHED}"}, again
    receipt = json.loads(Path(again["published_artifact"]).read_bytes())
    assert {row["source_path"]: row.get("name") for row in receipt["files"]}["report.md"] == alias


def test_a_scoped_folder_copy_sends_only_what_its_scope_selects(tmp_path, monkeypatch):
    """A copy scoped to one prepared folder and to a future report sends that folder's files and the folders above it,
    nothing else of the prepared folder. The whole folder (``["."]``) is the default covered above."""
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    result = start(scope_paths=["inputs/task_drive/0", "out/report.md"])
    assert result["status"] == "started", result
    [posted] = sent["posted"]
    assert posted["execution"]["scopePaths"] == ["inputs/task_drive/0", "out/report.md"]
    staged = Path(custody.replay(ctx.drive_root)[result["run_id"]].resource_ref["source_root"])
    custody._CUSTODY.clear()

    def files(folder):
        return {f"work/{path.relative_to(staged).as_posix()}" for path in folder.rglob("*") if path.is_file()}

    chosen, every = files(staged / "inputs" / "task_drive" / "0"), files(staged)
    assert chosen and every - chosen  # the prepared folder holds more than the scope selects
    assert {name for name in sent["files"] if name.startswith("work/")} == chosen
    above = {"work", "work/inputs", "work/inputs/task_drive", "work/inputs/task_drive/0"}
    assert all(name in above or name.startswith("work/inputs/task_drive/0/")
               for name in sent["names"] if name.split("/")[0] == "work"), sent["names"]
    assert sent["staged"]["_sent"]["files"] == len(chosen)


@pytest.mark.parametrize("odd", ["./", "inputs//task_drive/0"])
def test_a_scope_spelling_the_engine_refuses_sends_nothing(tmp_path, monkeypatch, odd):
    """The request carries each scope path as the engine will read it (``delegate_directory.engine_scope_path``).
    Normalized, ``./`` would be the whole folder and ``inputs//task_drive/0`` the plain folder, yet the engine's scope
    grammar refuses both spellings: the copy refuses before reading or sending anything, never in another spelling."""
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    result = start(scope_paths=["out/report.md", odd])
    assert result.get("reason") == "remote_path_unsupported", result
    assert not sent["scripts"] and not sent["posted"] and not engine.starts


def test_a_discard_the_engine_answered_as_finally_interrupted_is_asked_again_under_its_next_key(tmp_path, monkeypatch):
    """The engine journals a discard under its key and answers that key again with its first outcome: one a restart
    interrupted (``delivery_interrupted``) is final for that key. The capture stays owed and the next collection asks
    under the next attempt's key (``delegate_directory._discard``), so the copy goes and its host folder is retired."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    keys, journal = [], {}

    def decide(rid, request, *, idempotency_key):
        keys.append(idempotency_key)
        if journal.setdefault(idempotency_key, "interrupted" if not journal else "discarded") == "interrupted":
            raise ClaudexorUnavailable("delivery_interrupted", "the engine restarted during this command",
                                       status_code=500)
        engine.decisions.append(request)
        return {"accepted": True, "status": "discarded"}

    engine.decide_run = decide
    block = _capture(ctx, held, engine)
    assert block.get("retry") == "transient" and "disposition" not in block and engine.decisions == [], block
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.decisions == [{"action": "discard"}], block
    base = sha256(f"discard:{held.run_id}:investigation".encode()).hexdigest()
    assert keys == [base, f"{base}:1"], keys
    removed, outcome = _retire(ctx, held, monkeypatch)
    assert outcome["action"] == "remote_copy_retired" and removed == [("vps", held.invocation_id)]


def test_a_local_copys_listing_holding_this_installations_settings_keeps_its_capture_partial(tmp_path, monkeypatch):
    """This computer's own engine: a listing holding this installation's settings is never kept and names none of the
    copy's files, so no file of it is known withheld. The capture stays partial and the engine's copy is kept, never
    disposed as if one file were withheld and the rest settled."""
    from ouroboros import secret_masking

    token = b"sk-or-test-0123456789abcdef"
    monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: (token,))
    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine, extra={f"notes/{token.decode()}.md": (None, b"named after a key\n")})
    block = _capture(ctx, held, engine)
    assert block["status"] == "partial" and "disposition" not in block and engine.decisions == [], block
    [gap] = block["gaps"]
    assert gap["reason"] == "installation_settings" and "outcome" not in gap, gap
    assert _root_files(ctx) == [] and engine.requested == ["final/files/manifest.json"]
    kept = custody.delegated_capture_dir(ctx.drive_root, "child", held.run_id)
    assert not [path for path in kept.rglob("*") if path.is_file() and token in path.read_bytes()]


def test_a_lineage_slot_whose_free_ended_uncertain_refuses_and_an_explicit_selection_starts(tmp_path, monkeypatch):
    """A Free accounted without knowing where a slot's bytes went (uncertain) leaves that file unavailable, never
    released: the automatic lineage copy refuses typed, naming the nonempty input_files selection that replaces it,
    and that selection starts without any second Free."""
    from ouroboros import payload_release_state as release_state
    from ouroboros.task_store import patch_document

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data = Path(ctx.drive_root)
    store = data / "task_results" / "artifacts" / "parent"
    store.mkdir(parents=True)
    (store / "kept.txt").write_bytes(b"permitted parent artifact\n")
    patch_document(data, "parent", lambda doc: {**(doc or {}), release_state.KEY: {
        "offers": {}, "released": {}, "operations": {"op-1": {
            "state": "accounted", "files": [{"path": "out/moved.bin", "slot": "0"}],
            "not_moved": [{"path": "out/moved.bin", "reason": "unknown_missing"}]}}}})
    result = start()
    assert result.get("reason") == "readonly_inputs_unavailable", result
    assert "a nonempty input_files selection replaces" in result["detail"], result
    assert not sent["scripts"] and not engine.starts
    result = start(input_files=_table(ctx))
    assert result["status"] == "started", result
    shipped = {name: body for name, body in sent["files"].items() if name.startswith(("work/", "inputs/"))}
    assert TABLE in shipped.values() and b"permitted parent artifact\n" not in shipped.values()


DRAFT = b"# Draft\n\nThe child's own notes, written before or after the result came home.\n"


def _returning(tmp_path, monkeypatch):
    """A child that works on its own execution drive, as its canonical row records, while its investigation ended on
    another host with its results not yet home."""
    from ouroboros.headless import task_state_dir
    from ouroboros.task_results import write_task_result

    _, metadata = _folderless(tmp_path)
    ctx, engine, start, _sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    data = Path(ctx.drive_root)
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent",
                      child_drive_root=str(task_state_dir(data, "child") / "data"))
    run_id = start()["run_id"]
    held = custody.replay(data)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    return ctx, engine, held


def _forked(monkeypatch, ctx):
    """The child as a forked task runs it: on its own execution drive under the canonical root
    (``headless.task_state_dir(<data>, child) / "data"``), the canonical root its budget root, reading through the
    real ``read_file`` (``ToolRegistry``). Returns that drive, its context and its registry."""
    from ouroboros.headless import task_state_dir
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    for name, value in (("OUROBOROS_RUNTIME_MODE", "advanced"), ("OUROBOROS_SAFETY_MODE", "off"),
                        ("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")):
        monkeypatch.setenv(name, value)
    data = Path(ctx.drive_root)
    drive = task_state_dir(data, "child") / "data"
    drive.mkdir(parents=True, exist_ok=True)
    forked = ToolContext(repo_dir=ctx.repo_dir, drive_root=drive, task_id="child", task_constraint=ctx.task_constraint)
    forked.budget_drive_root = str(data)
    forked.task_metadata = {**ctx.task_metadata, "budget_drive_root": str(data)}
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=drive)
    registry.set_context(forked)
    return drive, forked, registry


def _writer(ctx, drive):
    """The task's ordinary writer on ``drive``, under its canonical root: no read-only constraint, and what it writes
    through the loop (``_loop_call``) is traced as a run's own."""
    from ouroboros.tools.registry import ToolContext

    writer = ToolContext(repo_dir=ctx.repo_dir, drive_root=drive, task_id="child")
    writer.budget_drive_root = str(ctx.drive_root)
    return writer


def _ended(ctx, drive):
    """The forked run's own ending on its drive (``agent_task_pipeline._store_task_result``): the row it stores."""
    from types import SimpleNamespace

    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.task_results import load_task_result, write_task_result

    write_task_result(drive, "child", "running", root_task_id="parent", parent_task_id="parent")
    _store_task_result(SimpleNamespace(drive_root=drive, repo_dir=ctx.repo_dir), {
        "id": "child", "type": "task", "root_task_id": "parent", "parent_task_id": "parent", "drive_root": str(drive),
        "child_drive_root": str(drive), "budget_drive_root": str(ctx.drive_root), "delegation_role": "subagent",
        "_skip_post_task_synthesis": True}, "done", {"rounds": 1, "cost": 0}, {"tool_calls": []})
    return load_task_result(drive, "child")


def _sealed(row):
    """What the sealed final says of each file: its name, size and status, and whether a helper returned it."""
    from ouroboros.task_finalization import build_sealed_final_package

    return sorted((item["name"], item["size_bytes"], item["status"], item.get("returned_by_helper", False))
                  for item in build_sealed_final_package(row, "done")["artifact_manifest"])


@pytest.mark.parametrize("written", ["before", "after"])
@pytest.mark.parametrize(("mine", "body"), [("REPORT.md", DRAFT), (REPORT_NAME, DRAFT), (REPORT_NAME, REPORT)],
                         ids=["a_name_of_its_own", "the_reports_name", "the_reports_name_and_bytes"])
def test_a_forked_runs_readers_find_the_returned_files_at_their_one_home_and_its_own_file_stays_its_own(
        tmp_path, monkeypatch, mine, body, written):
    """A forked child works on its own execution drive; what its helpers return has one home, the task's canonical
    store (``publish_results``). No copy of it goes to the run's store, so a file there is the run's own whatever its
    name and bytes, the returned report's among them, written before or after the report came home. The material a
    result review reads (``produced_material``) and the sealed final (from the row ``_store_task_result`` stores) hold
    the exact report and figure, each at its canonical address, beside that file; the report's ``read`` opens it, a
    Continue selecting it carries these bytes, and the run edits its own file as any other. At the run's end that file
    comes home under its name or, where the report has it and holds other bytes, beside it; and at every step, the
    run's ending, its copy-back and its drive's settlement, the Files card offers each file once and opens it."""
    from ouroboros import artifacts, headless, observability, task_custody
    from ouroboros import delegate_folder_results as results
    from ouroboros.delegate_readonly_inputs import copy_selection, resolve_selection
    from ouroboros.result_material import produced_material
    from ouroboros.task_results import write_task_result
    from tests._task_file_http import task_file_client
    from tests.test_result_review import _loop_call

    ctx, engine, held = _returning(tmp_path, monkeypatch)
    data, store = Path(ctx.drive_root), _store(ctx)
    drive, forked, registry = _forked(monkeypatch, ctx)
    writer, own = _writer(ctx, drive), artifacts.task_artifact_dir_path(drive, "child")
    returned = {REPORT_NAME: REPORT, FIGURE_NAME: FIGURE}

    def call(tool, **args):
        row = _loop_call(writer, tool, {"root": "artifact_store", "path": mine, **args})
        assert not row["is_error"], row

    if written == "before":
        call("write_file", content=body.decode("utf-8"))
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    if written == "after":
        call("write_file", content=body.decode("utf-8"))
    reads = {row["name"]: row["read"] for row in block["published"] if row.get("name")}
    assert reads == {name: {"root": "artifact_store", "path": str(store / name)} for name in returned}, block
    kept = {name: artifacts.registered_task_artifact(data, "child", name) for name in returned}
    assert {name: (row["kind"], row["immutable"], row["sha256"]) for name, row in kept.items()} == {
        name: (results.RESULT_KIND, True, sha256(found).hexdigest()) for name, found in returned.items()}, kept
    assert {path.name: path.read_bytes() for path in own.iterdir()} == {mine: body}  # its own file, and no other
    for reader, beside in ((writer, {own / mine: body}), (ctx, {})):  # on the run's drive, and on the canonical one
        material, files = produced_material(reader), {**beside, **{store / name: returned[name] for name in returned}}
        assert {item["path"]: item["sha256"] for item in material["files"]} == {
            str(path.resolve()): sha256(found).hexdigest() for path, found in files.items()}, material
        assert material["issues"] == [], material
    opened = registry.execute("read_file", dict(reads[REPORT_NAME]))
    assert "the total is 42" in opened, opened
    chosen = resolve_selection(forked, [dict(reads[name]) for name in returned])  # what a Continue of them copies
    carried = copy_selection(chosen, tmp_path / "continued")
    assert [Path(row["local"]).read_bytes() for row in carried] == list(returned.values())
    head = body.decode("utf-8").splitlines()[0]
    for old, new in ((head, f"{head}, revised"), (f"{head}, revised", head)):  # there and back
        call("edit_text", old_str=old, new_str=new)
        assert (own / mine).read_bytes() == body.replace(head.encode(), new.encode()), new
    assert {name: (store / name).read_bytes() for name in returned} == returned
    assert _sealed(_ended(ctx, drive)) == sorted([
        (mine, len(body), "ready", False), *((name, len(found), "ready", True) for name, found in returned.items())])
    if mine != REPORT_NAME:
        at_home = there = {mine: body}
    else:  # its name is the report's: only its other bytes are a file of their own, once home
        there = {}
        at_home = {} if body == REPORT else {task_custody._collision(store / mine, sha256(body).hexdigest()).name: body}
    with task_file_client(data) as http:
        def offers(step, expected):
            card = _files_card(http.get("/api/tasks/child").json(), tmp_path / f"{step}.json")["files"]
            assert sorted(item["name"] for item in card) == sorted(expected), (step, card)
            for item in card:
                answer = http.get(item["url"])
                assert (answer.status_code, answer.content) == (200, expected[item["name"]]), (step, item)

        offers("ended", {**returned, **there})
        headless.copy_child_task_result(data, {"id": "child", "drive_root": str(drive)})
        offers("copied_back", {**returned, **at_home})
        observability.retry_pending_child_ref_promotions(data)  # the maintenance pass before a settlement
        assert task_custody.settle_child_drive(data, "child", drive, live=lambda _: False)["reason"] == "related_work_active"
        assert drive.is_dir()
        write_task_result(data, "parent", "completed", result="The parent finished reading the child files.")
        settled = task_custody.settle_child_drive(data, "child", drive, live=lambda _task: False)
        assert settled["status"] == "removed" and not drive.exists(), settled
        offers("settled", {**returned, **at_home})
    assert _root_files(ctx) == sorted({**returned, **at_home})
    assert {name: artifacts.registered_task_artifact(data, "child", name) for name in returned} == kept


@pytest.mark.parametrize("body", [DRAFT, REPORT], ids=["other_bytes", "its_very_bytes"])
def test_a_returned_report_the_owner_freed_is_a_named_gap_that_no_file_of_the_run_fills(tmp_path, monkeypatch, body):
    """The run had a file of its own at the returned report's name, and is over with its files home when the owner
    frees the report (``_free_by_hand``). From then on every reader names the report as released and none takes the
    run's file for it, be that file the report's very bytes: the material a result review reads, the sealed final of a
    run of the task that ends after the Free, and the Files card, which offers what is still here and the report
    without a link. Neither the settlement of the run's drive nor its helper's capture collected again
    (``publish_results``) brings the report back, and the task's files read ready throughout: what the owner let go is
    not missing."""
    from ouroboros import delegate_folder_results as results
    from ouroboros import headless, observability, task_custody
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.result_material import produced_material
    from tests._task_file_http import task_file_client
    from tests.test_result_review import _loop_call

    ctx, engine, held = _returning(tmp_path, monkeypatch)
    data, store = Path(ctx.drive_root), _store(ctx)
    drive, _reader, _reads = _forked(monkeypatch, ctx)
    writer = _writer(ctx, drive)
    wrote = _loop_call(writer, "write_file", {"root": "artifact_store", "path": REPORT_NAME,
                                              "content": body.decode("utf-8")})
    assert not wrote["is_error"], wrote
    assert _capture(ctx, held, engine)["disposition"] == custody.EVIDENCE_RETAINED
    _ended(ctx, drive)
    headless.copy_child_task_result(data, {"id": "child", "drive_root": str(drive)})
    _finished(data)
    captured = custody.delegated_capture_dir(data, "child", held.run_id)
    _free_by_hand(ctx, store / REPORT_NAME, captured)
    here = {FIGURE_NAME: FIGURE}
    if body != REPORT:  # the run's other bytes came home beside the report
        here[task_custody._collision(store / REPORT_NAME, sha256(body).hexdigest()).name] = body
    material = produced_material(writer)
    assert [(item["path"], item["sha256"]) for item in material["files"]] == [
        (str((store / FIGURE_NAME).resolve()), sha256(FIGURE).hexdigest())], material
    assert [issue for issue in material["issues"]
            if issue.startswith("released by the owner in Storage at ") and f": {REPORT_NAME} (" in issue], material
    with task_file_client(data) as http:
        def offers(step):
            detail = http.get("/api/tasks/child").json()
            assert detail["artifact_bundle"]["status"] == "ready", (step, detail["artifact_bundle"])
            card = _files_card(detail, tmp_path / f"{step}.json")["files"]
            assert sorted(item["name"] for item in card) == sorted([REPORT_NAME, *here]), (step, card)
            for item in card:
                if item["name"] == REPORT_NAME:
                    assert (item["note"], item["url"]) == ("released", ""), (step, item)
                else:
                    assert http.get(item["url"]).content == here[item["name"]], (step, item)

        offers("freed")
        assert _sealed(_ended(ctx, drive)) == sorted([
            (REPORT_NAME, len(body), "ready", False), (REPORT_NAME, len(REPORT), "released", True),
            (FIGURE_NAME, len(FIGURE), "ready", True)])
        observability.retry_pending_child_ref_promotions(data)  # the maintenance pass before a settlement
        settled = task_custody.settle_child_drive(data, "child", drive, live=lambda _task: False)
        assert (settled["status"], settled["published"], drive.exists()) == ("removed", 0, False), settled
        offers("settled")
        (captured / results.PUBLISHED).unlink()  # its receipt lost, the capture is published again
        again = {row["source_path"]: row["outcome"]
                 for row in results.publish_results(data, current_run(data, held.run_id))}
        assert (again["report.md"], again["out/figure.png"]) == ("released", "published"), again
        offers("collected_again")
    assert _root_files(ctx) == sorted(here)


@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
@pytest.mark.parametrize("drive_of", ["canonical", "forked"])
def test_no_task_file_write_changes_or_removes_a_returned_file_and_a_draft_beside_it_is_written_as_ever(
        tmp_path, monkeypatch, drive_of, mode):
    """A helper's returned file is the bytes Files offers and a Continue selects at its name, so no write of the task's
    files (``artifact_store``) reaches it, in any runtime mode, the owner's Cyber Pro among them: the result's
    exactness is its own, not a permission a mode grants. On the task's canonical drive each answers what it is
    (``returned_file_block``); a forked run's ``artifact_store`` is its own store, so the returned file's address is
    outside it. A whole or appended ``write_file``, a batch write, ``edit_text``, ``edit_batch`` and ``apply_patch``'s
    update and delete are each refused, and the result's bytes and registration stay. A revised report is written as
    ever under its own name, ``report.md``, and once a forked run's files come home
    (``history_retention.prepare_result_retention``) Files serves both, each exact."""
    from ouroboros import delegate_folder_results as results
    from ouroboros.artifacts import collect_task_artifact_records, registered_task_artifact, task_artifact_dir_path
    from ouroboros.history_retention import prepare_result_retention
    from ouroboros.task_custody import task_custody_lock
    from ouroboros.tools.registry import ToolRegistry
    from tests._task_file_http import task_file_client

    ctx, engine, held = _returning(tmp_path, monkeypatch)
    data, home = Path(ctx.drive_root), _store(ctx)
    assert _capture(ctx, held, engine)["disposition"] == custody.EVIDENCE_RETAINED
    forked, _reader, _reads = _forked(monkeypatch, ctx)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    drive = data if drive_of == "canonical" else forked
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=drive)
    registry.set_context(_writer(ctx, drive))
    store = task_artifact_dir_path(drive, "child")
    at, refusal = ((REPORT_NAME, "a helper's returned file") if drive_of == "canonical" else
                   (str(home / REPORT_NAME), "is outside selected root=artifact_store"))
    registered = registered_task_artifact(data, "child", REPORT_NAME)
    assert registered["kind"] == results.RESULT_KIND and (home / REPORT_NAME).read_bytes() == REPORT
    line = "The table has 3 rows; the total is 42."
    for tool, args in (
            ("write_file", {"path": at, "content": "rewritten\n"}),
            ("write_file", {"path": at, "content": "more\n", "mode": "append"}),
            ("write_file", {"files": [{"path": at, "content": "rewritten\n"}]}),
            ("edit_text", {"path": at, "old_str": "42", "new_str": "43"}),
            ("edit_batch", {"edits": [{"path": at, "old_str": "42", "new_str": "43"}]}),
            ("apply_patch", {"patch": f"*** Update File: {at}\n-{line}\n+{line[:-3]}43.\n"}),
            ("apply_patch", {"patch": f"*** Delete File: {at}\n", "force": True})):
        answer = registry.execute(tool, {"root": "artifact_store", **args})
        assert refusal in answer, (tool, args, answer)
        assert (home / REPORT_NAME).read_bytes() == REPORT, (tool, args)
    assert registered_task_artifact(data, "child", REPORT_NAME) == registered
    revised = REPORT.replace(b"42", b"43")
    answer = registry.execute("write_file", {"root": "artifact_store", "path": "report.md",
                                             "content": revised.decode("utf-8")})
    assert (store / "report.md").read_bytes() == revised, answer
    answer = registry.execute("edit_text", {"root": "artifact_store", "path": "report.md", "old_str": "3 rows",
                                            "new_str": "three rows"})
    revised = revised.replace(b"3 rows", b"three rows")
    assert (store / "report.md").read_bytes() == revised, answer
    assert (home / REPORT_NAME).read_bytes() == REPORT
    if drive_of == "forked":  # the run's files come home at its end
        with task_custody_lock(data, "child") as locked:
            assert locked
            retained, _state = prepare_result_retention(data, forked, "child", {
                "artifacts": collect_task_artifact_records(forked, "child")})
        assert not [item for item in retained["artifacts"] if item.get("copy_status")], retained["artifacts"]
    assert (home / REPORT_NAME).read_bytes() == REPORT and (home / "report.md").read_bytes() == revised
    assert registered_task_artifact(data, "child", REPORT_NAME) == registered
    with task_file_client(data) as http:
        for name, body in ((REPORT_NAME, REPORT), ("report.md", revised)):
            response = http.get(f"/api/tasks/child/artifacts/{name}")
            assert response.status_code == 200 and response.content == body, (name, response.status_code)


@pytest.mark.parametrize("fork_has", ["other_bytes", "these_bytes", "no_identity"])
def test_a_forked_runs_copy_back_never_writes_over_a_returned_file(tmp_path, fork_has):
    """The task's store holds a helper's returned file (``RESULT_KIND``) at a name where the forked run's own store
    has a file too: the run's copy-back at its end (``headless._copy_child_artifacts_to_parent``) writes nothing over
    the result, whose bytes and registration stay. The bytes of the two files decide, whatever the run's row says of
    its own: these very bytes are the result's already; others come home beside it, their row naming that file, under
    the name a settlement of the run's drive gives them too (``returned_file_home``)."""
    from ouroboros import artifacts, task_custody
    from ouroboros import delegate_folder_results as results
    from ouroboros.headless import _copy_child_artifacts_to_parent, task_state_dir
    from ouroboros.task_results import write_task_result

    data = tmp_path / "data"
    child = task_state_dir(data, "child") / "data"
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent",
                      child_drive_root=str(child))
    store = artifacts.task_artifact_dir_path(data, "child", create=True)
    own = artifacts.task_artifact_dir_path(child, "child", create=True)
    report, theirs = store / REPORT_NAME, own / REPORT_NAME
    report.write_bytes(REPORT)
    theirs.write_bytes(REPORT if fork_has == "these_bytes" else DRAFT)
    artifacts._register_task_artifact_records(store, [{
        **artifacts.artifact_record(report, kind=results.RESULT_KIND), "immutable": True}])
    registered = artifacts.registered_task_artifact(data, "child", REPORT_NAME)
    row = artifacts.artifact_record(theirs)
    if fork_has == "no_identity":
        row = {key: value for key, value in row.items() if key not in {"sha256", "size"}}
    with task_custody.task_custody_lock(data, "child") as locked:
        assert locked
        [back] = _copy_child_artifacts_to_parent(data, "child", child, [row])
    assert "copy_status" not in back, back
    assert report.read_bytes() == REPORT and artifacts.registered_task_artifact(data, "child", REPORT_NAME) == registered
    kept = report if fork_has == "these_bytes" else task_custody._collision(report, sha256(DRAFT).hexdigest())
    assert (Path(back["path"]), back["name"], kept.read_bytes()) == (kept, kept.name, theirs.read_bytes()), back
    assert sorted(path.name for path in store.iterdir() if not path.name.startswith(".")) == sorted(
        {report.name, kept.name})


@pytest.mark.parametrize("there", ["these_bytes", "another_file"])
@pytest.mark.parametrize("beside", ["a_returned_file", "an_immutable_copy"])
def test_a_copy_back_takes_a_name_beside_a_file_only_while_it_is_free_or_holds_these_bytes(tmp_path, beside, there):
    """A forked run's own file whose bytes differ from the task's file at its name comes home beside it: beside a
    helper's returned file (``returned_file_home``) or an immutable copy's canonical file. A file already at that name
    is never written over (``free_beside``): one of these very bytes is the copy, nothing copied; another stays as it
    is, and the run's file waits on its drive as a pending reference, as a settlement keeps that drive."""
    from ouroboros import artifacts, task_custody
    from ouroboros import delegate_folder_results as results
    from ouroboros.headless import _copy_child_artifacts_to_parent, task_state_dir
    from ouroboros.task_results import write_task_result

    data = tmp_path / "data"
    child = task_state_dir(data, "child") / "data"
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent",
                      child_drive_root=str(child))
    store = artifacts.task_artifact_dir_path(data, "child", create=True)
    own = artifacts.task_artifact_dir_path(child, "child", create=True)
    report, theirs = store / REPORT_NAME, own / REPORT_NAME
    report.write_bytes(REPORT)
    theirs.write_bytes(DRAFT)
    row, source = artifacts.artifact_record(theirs), theirs.resolve()
    if beside == "a_returned_file":
        artifacts._register_task_artifact_records(store, [{
            **artifacts.artifact_record(report, kind=results.RESULT_KIND), "immutable": True}])
        name = task_custody._collision(report, sha256(DRAFT).hexdigest())
    else:
        row["immutable"] = True
        name = report.with_name(f"{source.stem}_{sha256(str(source).encode('utf-8')).hexdigest()[:8]}{source.suffix}")
    name.write_bytes(DRAFT if there == "these_bytes" else FIGURE)
    held, promotion = (name.stat().st_ino, name.read_bytes()), {"pending_refs": []}
    with task_custody.task_custody_lock(data, "child") as locked:
        assert locked
        [back] = _copy_child_artifacts_to_parent(data, "child", child, [row], promotion=promotion)
    assert ((name.stat().st_ino, name.read_bytes()), report.read_bytes(), theirs.read_bytes()) == (held, REPORT, DRAFT)
    if there == "these_bytes":
        assert ("copy_status" in back, Path(back["path"]), promotion["pending_refs"]) == (False, name, []), back
    else:
        assert back["copy_status"] == "failed" and "FileExistsError" in back["copy_error"], back
        assert [ref["path"] for ref in promotion["pending_refs"]] == [str(source)]


@pytest.mark.parametrize("damage", ["unreadable", "an_entry_outside"])
def test_returned_files_whose_registrations_cannot_be_read_are_a_named_gap_never_none(tmp_path, monkeypatch, damage):
    """A forked run reads the task's returned files as the result review reads them (``returned_files``,
    ``result_material._load_artifact_rows``): a store that registers none has none, but a registration list that cannot
    be read, or an entry naming a file outside the store, is a named gap, never "nothing was returned" and never that
    other file. The run's stored row and its sealed final keep the gap beside what could be read, and its result
    review names why."""
    from ouroboros import delegate_folder_results as results
    from ouroboros.artifacts import _ARTIFACT_MANIFEST
    from ouroboros.result_material import produced_material

    ctx, engine, held = _returning(tmp_path, monkeypatch)
    data, store = Path(ctx.drive_root), _store(ctx)
    drive, _reader, _registry = _forked(monkeypatch, ctx)
    assert results.returned_files(data, "child", drive) == []
    assert _capture(ctx, held, engine)["disposition"] == custody.EVIDENCE_RETAINED
    manifest, kept = store / _ARTIFACT_MANIFEST, []
    if damage == "unreadable":
        manifest.write_text('{"artifacts": {', encoding="utf-8")
        why = "task artifacts could not be listed"
    else:
        document = json.loads(manifest.read_text(encoding="utf-8"))
        (store.parent / "notes.md").write_bytes(DRAFT)
        document["artifacts"]["../notes.md"] = {**document["artifacts"][REPORT_NAME], "name": "../notes.md",
                                               "sha256": sha256(DRAFT).hexdigest(), "size": len(DRAFT)}
        manifest.write_text(json.dumps(document), encoding="utf-8")
        why = f"{Path('child', '..', 'notes.md')}: registration names an invalid shelf entry"  # native spelling
        kept = [(FIGURE_NAME, len(FIGURE), "ready", True), (REPORT_NAME, len(REPORT), "ready", True)]
    gap = ("files returned by helpers", 0, "unavailable", True)
    *returned, last = results.returned_files(data, "child", drive)
    assert [row["name"] for row in returned] == [name for name, *_ in kept] and last["name"] == gap[0], returned
    assert last["status"] == "unavailable" and why in " ".join(last["errors"]), last
    assert _sealed(_ended(ctx, drive)) == sorted([*kept, gap])
    assert any(why in issue for issue in produced_material(_writer(ctx, drive))["issues"])


def _files_card(detail, shown):
    """The Files card a browser builds from a task detail: the real ``web/modules/result_files.js``
    ``projectResultArtifacts`` in Node over the detail's own fields, written to SHOWN."""
    import shutil

    from tests.group_run import run_in_group

    shown.write_text(json.dumps(detail), encoding="utf-8")
    node = shutil.which("node")
    assert node, "Node is required for the Files card's own projection"
    module = (Path(__file__).resolve().parents[1] / "web" / "modules" / "result_files.js").as_uri()
    run = run_in_group([node, "--input-type=module", "-e", f"""
        import {{ readFileSync }} from 'node:fs';
        import {{ projectResultArtifacts }} from {json.dumps(module)};
        const detail = JSON.parse(readFileSync(process.env.OURO_TEST_FILES_DETAIL, 'utf8'));
        process.stdout.write(JSON.stringify(projectResultArtifacts(
            'child', detail.artifacts, detail.artifact_archives, detail.wrap_up_document)));
    """], env={**os.environ, "OURO_TEST_FILES_DETAIL": str(shown)}, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("engine_at", ["here", "remote"])
def test_a_folderless_copy_refuses_an_original_folder_before_staging(tmp_path, monkeypatch, engine_at):
    scratch, metadata = _sample_inputs(tmp_path)
    originals = _scratch_files(scratch)
    if engine_at == "remote":
        ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    else:
        ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    assert ctx.active_repo_dir() == scratch

    result = start(directory_strategy="copy", scope_paths=["sample-folder"], input_files=[_task_input("notes.txt")])

    _assert_unstaged_refusal(result, scratch, originals, engine, "sample-folder")
    if engine_at == "remote":
        assert not sent["scripts"] and not sent["posted"]


@pytest.mark.parametrize("engine_at", ["here", "remote"])
def test_a_scope_narrower_than_the_copy_still_carries_its_explicit_selection(tmp_path, monkeypatch, engine_at):
    """``scope_paths`` naming only a future report still gives the engine the files the start selected:
    ``inputs.json`` and ``inputs/selected`` join the scope's own selectors, on this computer's engine and on another
    host's alike, so the copy holds the inputs its note places inside it; nothing else of the prepared folder
    travels."""
    from ouroboros.delegate_readonly_inputs import ADDRESS_HEX, SELECTED_DIR

    scratch, metadata = _sample_inputs(tmp_path)
    originals = _scratch_files(scratch)
    if engine_at == "remote":
        ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    else:
        ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    paths = (SAMPLE_MARKER, "notes.txt")
    result = start(input_files=[_task_input(path) for path in paths], scope_paths=[FUTURE_REPORT])
    assert result["status"] == "started", result
    [request] = engine.starts
    assert request["execution"]["scopePaths"] == [FUTURE_REPORT, "inputs.json", SELECTED_DIR]
    staged = Path(custody.replay(ctx.drive_root)[result["run_id"]].resource_ref["source_root"])
    custody._CUSTODY.clear()
    manifest_bytes = (staged / "inputs.json").read_bytes()
    selected = {row["selected_path"]: row["local"] for row in json.loads(manifest_bytes)}
    assert set(selected) == set(paths)
    expected = {selected[path]: originals[str(Path(path))] for path in paths}
    for source, address in selected.items():
        digest = sha256(originals[str(Path(source))]).hexdigest()[:ADDRESS_HEX]
        assert address == f"{SELECTED_DIR}/{digest}/{Path(source).name}"
    assert {path: (staged / path).read_bytes() for path in expected} == expected
    assert "inputs.json maps the selected files" in request["instructions"]
    assert "scope_paths selects from staged inputs" in request["instructions"]
    assert (scratch / FUTURE_REPORT).parent.is_dir() and _scratch_files(scratch) == originals
    if engine_at == "remote":
        assert {name: body for name, body in sent["files"].items() if name.startswith("work/")} == {
            "work/inputs.json": manifest_bytes, **{f"work/{path}": body for path, body in expected.items()}}


def test_a_continuation_tells_the_reader_that_its_scope_leaves_out_automatic_inputs(tmp_path, monkeypatch):
    from ouroboros.delegate_readonly_inputs import SCOPED_OUT

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    first = start()
    assert first["status"] == "started", first
    assert "work/inputs.json" in sent["files"] and SCOPED_OUT not in engine.starts[0]["instructions"]
    assert custody.emit(ctx.drive_root, custody.SETTLED, {"run_id": first["run_id"], "state": "succeeded"})
    custody._CUSTODY.clear()
    sent["files"].clear()

    direction = "Write only the follow-up report."
    second = start(continue_from=first["run_id"], scope_paths=[FUTURE_REPORT], prompt=direction)

    assert second["status"] == "started", second
    _, request = engine.starts
    assert request["continueFrom"] == first["run_id"]
    assert request["execution"]["scopePaths"] == [FUTURE_REPORT]
    assert SCOPED_OUT in request["instructions"] and SCOPED_OUT.strip() in request["prompt"]
    assert direction in request["prompt"]
    assert not [name for name in sent["files"] if name.startswith("work/")], sent["files"].keys()
    assert (scratch / "notes.txt").read_bytes() == b"own notes\n"


@pytest.mark.parametrize("scope", [None, ["out/report.md"], ["./out/report.md", "."]], ids=["whole", "part", "both"])
@pytest.mark.parametrize("engine_at", ["here", "remote"])
def test_a_scope_narrower_than_the_copy_promises_no_automatic_input_copies_it_leaves_out(
        tmp_path, monkeypatch, engine_at, scope):
    """Without a selection the start copies the lineage files it may read and maps them in ``inputs.json``, and a
    scope naming the whole copy carries them, as its instructions say. A narrower ``scope_paths`` carries only an
    explicit selection, so its instructions promise no manifest and no copies there: they say the scope leaves
    them out, on this computer's engine and on another host's alike, where none of them travels."""
    from ouroboros.delegate_readonly_inputs import SCOPED_OUT

    scratch, metadata = _folderless(tmp_path)
    if engine_at == "remote":
        ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    else:
        ctx, engine, start = _consumer(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    carried = scope != ["out/report.md"]
    result = start(**({} if scope is None else {"scope_paths": scope}))
    assert result["status"] == "started", result
    custody._CUSTODY.clear()
    request = engine.starts[-1]
    assert ("inputs.json maps the selected files" in request["instructions"]) is carried, request["instructions"]
    assert (SCOPED_OUT in request["instructions"]) is not carried, request["instructions"]
    paths = request["execution"]["scopePaths"]
    assert ("inputs.json" in paths or "." in paths) is carried, paths
    if engine_at == "remote":
        work = {name for name in sent["files"] if name.startswith("work/")}
        assert ("work/inputs.json" in work) is carried, work


@pytest.mark.parametrize("writer", [False, True], ids=["stopped_pass", "writer_since"])
def test_a_publication_stopped_between_placing_and_registering_is_completed_by_the_next_pass(
        tmp_path, monkeypatch, writer):
    """A pass whose process exits after placing its results and before their registration lands removes nothing:
    each placed name stays linked to the temporary it was staged in, and no receipt is written. A result's name is
    bound to its bytes, so the next pass finds these very bytes there and registers those very files, reading nothing
    from the engine, and removes the staged links the exit left (``_staged_links``): each name is its file's one link
    again, as a Free requires (``payload_release_state.regular_file``), and the Files route serves its exact bytes. A
    file a writer put at such a name since is the writer's own, these very bytes or not: no staged link proves it the
    pass's placement, so it stays unregistered and the result takes its longer name; the exit's staged link to the
    file it replaced waits for the sweep of stale temporaries, hidden from Files."""
    import subprocess
    import sys

    from ouroboros import artifacts
    from ouroboros import delegate_folder_results as results
    from ouroboros.payload_release_state import regular_file
    from ouroboros.task_results import write_task_result
    from tests._task_file_http import task_file_client

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine)
    store = _store(ctx)

    def full(temporary, target):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as saved:  # captured and saved; its publication waits, nothing placed
        saved.setattr(results, "_link", full)
        assert _capture(ctx, held, engine)["retry"] == "transient"
    assert _root_files(ctx) == []
    exits = ("import os, pathlib, sys\n"  # the exit itself, in a process of its own: nothing after it runs
             "from ouroboros import artifacts, delegate_custody as custody, delegate_folder_results as results\n"
             "results._space = lambda where: 1 << 40\n"  # its free bytes, the floor kept: no patch above reaches it
             "artifacts._register_task_artifact_records = lambda store, rows: os._exit(17)\n"
             "drive = pathlib.Path(sys.argv[1])\n"
             "results.publish_results(drive, custody.replay(drive)[sys.argv[2]])\n")
    stopped = subprocess.run([sys.executable, "-c", exits, str(ctx.drive_root), run_id], capture_output=True,
                             cwd=Path(__file__).resolve().parents[1], timeout=120)
    assert stopped.returncode == 17, stopped.stderr.decode("utf-8", "replace")

    def links():
        return sorted(entry.name for entry in os.scandir(store) if entry.name.startswith(".result.tmp."))

    assert _root_files(ctx) == [FIGURE_NAME, REPORT_NAME] and len(links()) == 2
    assert [os.stat(store / name).st_nlink for name in (FIGURE_NAME, REPORT_NAME)] == [2, 2]
    assert [artifacts.registered_task_artifact(ctx.drive_root, "child", name) for name in (FIGURE_NAME, REPORT_NAME)
            ] == [None, None]
    cap_dir = custody.delegated_capture_dir(ctx.drive_root, "child", run_id)
    assert not (cap_dir / results.PUBLISHED).exists()  # no receipt
    report = os.stat(store / REPORT_NAME).st_ino
    if writer:  # these very bytes, in a file of the writer's own
        (store / FIGURE_NAME).unlink()
        (store / FIGURE_NAME).write_bytes(FIGURE)
    requested = list(engine.requested)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and engine.requested == requested, block
    figure = immutable_artifact_name(Path("figure.png"), sha256(FIGURE).hexdigest()) if writer else FIGURE_NAME
    assert {row["source_path"]: row.get("name") for row in block["published"]} == {
        "report.md": REPORT_NAME, "out/figure.png": figure, ".review-evidence/run.log": None}
    assert _root_files(ctx) == sorted({FIGURE_NAME, figure, REPORT_NAME}) and len(links()) == (1 if writer else 0)
    assert os.stat(store / REPORT_NAME).st_ino == report  # the very file the exit left
    if writer:  # the writer's file keeps its name and its bytes, and is no result
        assert (store / FIGURE_NAME).read_bytes() == FIGURE and os.stat(store / FIGURE_NAME).st_nlink == 1
        assert artifacts.registered_task_artifact(ctx.drive_root, "child", FIGURE_NAME) is None
    write_task_result(ctx.drive_root, "child", "running", root_task_id="parent", parent_task_id="parent")
    with task_file_client(ctx.drive_root) as http:
        for name, body in ((REPORT_NAME, REPORT), (figure, FIGURE)):
            assert artifacts.registered_task_artifact(ctx.drive_root, "child", name)["kind"] == results.RESULT_KIND
            assert regular_file(store, name)[1] == "", name  # its one link: Keep and Free accept it
            response = http.get(f"/api/tasks/child/artifacts/{name}")
            assert response.status_code == 200 and response.content == body, (name, response.status_code)
        names = {row.get("name") for row in http.get("/api/tasks/child").json()["artifacts"] if isinstance(row, dict)}
        assert not {name for name in names if str(name).startswith(".result.tmp.")}, names
    assert "files" in json.loads((cap_dir / results.PUBLISHED).read_text(encoding="utf-8"))  # the receipt now


def test_one_pass_over_a_saved_capture_reads_the_owners_releases_once_for_every_file(tmp_path, monkeypatch):
    """A later pass that verifies a folder copy's saved capture asks one reading of the task's releases about all of
    its files (``release_view``, ``released_copy``), never one reading per file; the publication's own two readings
    (as it stages, then under its lock) stay as they were."""
    import sys

    from ouroboros import artifacts, payload_release_state

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    _results(engine, extra={f"notes/{index}.md": (None, f"note {index}\n".encode()) for index in range(5)})
    register = artifacts._register_task_artifact_records

    def full(store, rows):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(artifacts, "_register_task_artifact_records", full)
    assert _capture(ctx, held, engine)["retry"] == "transient"  # captured and saved; its publication waits
    monkeypatch.setattr(artifacts, "_register_task_artifact_records", register)
    reads, real = [], payload_release_state.read_release_state

    def counted(*args, **kwargs):
        reads.append(sys._getframe(1).f_code.co_name)
        return real(*args, **kwargs)

    monkeypatch.setattr(payload_release_state, "read_release_state", counted)
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED and len(block["published"]) == 8, block
    assert "require_file_available" not in reads and reads.count("_releases") == 3, reads


def test_a_result_named_like_a_host_record_takes_its_own_name_and_that_record_never_writes_over_it(
        tmp_path, monkeypatch):
    """``memory_export.json`` is a name a host writer keeps at the task's store root and writes over whatever has it:
    a run file of that name takes its name bound to its bytes, so the memory export the finalizer writes there at the
    end (``atomic_write_json`` at that name, as ``headless`` does) leaves the result as published."""
    from ouroboros.utils import atomic_write_json

    scratch, metadata = _folderless(tmp_path)
    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=metadata)
    run_id = start()["run_id"]
    held = custody.replay(ctx.drive_root)[run_id]
    custody._CUSTODY.clear()
    mine = b'{"the run": "its own memory export"}\n'
    _product(engine, {"memory_export.json": (None, mine), "report.md": (None, REPORT)})
    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    row = {item["source_path"]: item for item in block["published"]}["memory_export.json"]
    assert row["outcome"] == "published" and row["name"] == f"memory_export-{sha256(mine).hexdigest()[:12]}.json", row
    atomic_write_json(_store(ctx) / "memory_export.json", {"schema_version": 1, "task": "child"},
                      trailing_newline=True)
    assert Path(row["read"]["path"]).read_bytes() == mine
