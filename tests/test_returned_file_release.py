"""A helper's returned file beside the run's own files: an equal copy registered at its name before or after it came,
and a draft that comes home after the owner freed it.

The task, its helper and its readers are those of ``tests/test_remote_folder_copy.py``: the canonical store holds what
the helper returned, the forked run works on its own drive, and every answer is read where a person or a review reads
it.
"""
from hashlib import sha256
from pathlib import Path

import pytest

from ouroboros import delegate_custody as custody
from ouroboros.artifacts import immutable_artifact_name, registered_task_artifact, task_artifact_dir_path
from tests._task_file_http import task_file_client
from tests.test_remote_folder_copy import (
    DRAFT, FIGURE, FIGURE_NAME, REPORT, REPORT_NAME, _capture, _ended, _finished, _folderless, _forked, _free_by_hand,
    _named, _product, _remote, _returning, _root_files, _sealed, _store, _writer,
)
from tests.test_result_review import _loop_call


def _wrote(writer, name, body):
    row = _loop_call(writer, "write_file", {"root": "artifact_store", "path": name, "content": body.decode("utf-8")})
    assert not row["is_error"], row


def _offered(http):
    """The task's own files (none of its runs' folders) as its detail lists them and each link answers: name -> the
    bytes, or None once released."""
    found = {}
    for row in http.get("/api/tasks/child").json()["artifacts"]:
        if "/" in str(row.get("relpath") or ""):
            continue
        assert row["name"] not in found and "copy_status" not in row, row
        answer = http.get(f"/api/tasks/child/artifacts/{row['name']}")
        assert answer.status_code == (410 if row.get("released") else 200), (row, answer.status_code)
        found[row["name"]] = None if row.get("released") else answer.content
    return found


@pytest.mark.parametrize("sender", ["forked", "canonical"])
@pytest.mark.parametrize(("basename", "body", "short"), [("report.md", REPORT, REPORT_NAME),
                                                         ("figure.png", FIGURE, FIGURE_NAME)], ids=["report", "figure"])
def test_an_equal_copy_registered_at_a_returned_files_name_leaves_it_the_helpers(
        tmp_path, monkeypatch, basename, body, short, sender):
    """Another file had the returned file's short name, so it took the name of its whole digest, which an immutable
    copy of the same bytes takes too. The run then sends the owner its own equal file (``send_file``), twice. The
    bytes are one file, and the helper still returned it: its registration is unchanged, and the result review, the
    stored row, the sealed final and the file's link say and serve what they did before."""
    from ouroboros import delegate_folder_results as results
    from ouroboros.result_material import produced_material

    ctx, engine, held = _returning(tmp_path, monkeypatch)
    data, store = Path(ctx.drive_root), _store(ctx)
    drive, _reader, _registry = _forked(monkeypatch, ctx)
    _wrote(_writer(ctx, data), short, DRAFT)
    assert _capture(ctx, held, engine)["disposition"] == custody.EVIDENCE_RETAINED
    name = immutable_artifact_name(Path(basename), sha256(body).hexdigest())
    registered = registered_task_artifact(data, "child", name)
    captured = custody.delegated_capture_dir(data, "child", held.run_id)
    assert (registered["kind"], Path(registered["source_path"]).parent) == (results.RESULT_KIND, captured), registered
    returned = results.returned_files(data, "child", drive)

    runs = _writer(ctx, drive if sender == "forked" else data)
    runs.current_chat_id = 1
    mine = task_artifact_dir_path(runs.drive_root, "child", create=True) / basename
    mine.write_bytes(body)
    for _time in range(2):
        sent = _loop_call(runs, "send_file", {"file_path": str(mine)})
        assert not sent["is_error"], sent
        assert registered_task_artifact(data, "child", name) == registered
    assert (store / name).read_bytes() == body and (store / short).read_bytes() == DRAFT
    assert results.returned_files(data, "child", drive) == returned
    material = produced_material(_writer(ctx, drive))
    assert str((store / name).resolve()) in {item["path"] for item in material["files"]}, material
    assert (name, len(body), "ready", True) in _sealed(_ended(ctx, drive))
    with task_file_client(data) as http:
        assert http.get(f"/api/tasks/child/artifacts/{name}").content == body


@pytest.mark.parametrize(("path", "body", "copies", "last", "sender"), [
    ("report.md", REPORT, ["report.md"], "result-{}.md", "canonical"),
    ("out/figure.png", FIGURE, ["figure.png"], "result-{}.png", "canonical"),
    ("result.md", REPORT, ["result.md"], "{}-result.md", "canonical"),
    ("report.md", REPORT, ["report.md", "result.md"], "{}-result.md", "canonical"),
    ("report.md", REPORT, ["report.md"], "result-{}.md", "forked"),
], ids=["report", "figure", "named_result", "sent_under_two_names", "came_home_first"])
def test_an_equal_copy_registered_before_the_helpers_file_came_stays_the_runs_own_beside_it(
        tmp_path, monkeypatch, path, body, copies, last, sender):
    """The run first sent the owner its own file (``send_file``), or that copy came home from its drive; only then does
    its helper return the same bytes, whose short name another file has. The run's copy keeps its name, bytes and
    registration, and the helper's file takes a name of its own: the published row's address, the result review, the
    stored row, the sealed final, the file's link and a Continue that selects both find each of them, and a
    publication done again finds the same file."""
    from ouroboros import delegate_folder_results as results
    from ouroboros import headless
    from ouroboros.delegate_readonly_inputs import ADDRESS_HEX, SELECTED_DIR
    from ouroboros.result_material import produced_material
    from ouroboros.task_results import write_task_result

    ctx, engine, start, sent = _remote(tmp_path, monkeypatch, "workspace_write", metadata=_folderless(tmp_path)[1])
    data, store, digest = Path(ctx.drive_root), _store(ctx), sha256(body).hexdigest()
    drive, _reader, registry = _forked(monkeypatch, ctx)
    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent",
                      child_drive_root=str(drive))
    run_id = start()["run_id"]
    held = custody.replay(data)[run_id]
    custody._CUSTODY.clear()
    _product(engine, {path: (None, body)})
    short, name = _named(path, body), last.format(digest)
    _wrote(_writer(ctx, data), short, DRAFT)
    home = drive if sender == "forked" else data
    runs = _writer(ctx, home)
    runs.current_chat_id = 1
    for basename in copies:
        mine = task_artifact_dir_path(home, "child", create=True) / basename
        mine.write_bytes(body)
        answer = _loop_call(runs, "send_file", {"file_path": str(mine)})
        assert not answer["is_error"], answer
    if sender == "forked":
        _ended(ctx, drive)
        headless.copy_child_task_result(data, {"id": "child", "drive_root": str(drive)})
    own = {immutable_artifact_name(Path(basename), digest) for basename in copies}
    registered = {each: registered_task_artifact(data, "child", each) for each in own}
    assert {(row["kind"], row["immutable"], row["sha256"]) for row in registered.values()} == {
        ("user_file", True, digest)}, registered
    before = {each: (store / each).read_bytes() for each in _root_files(ctx)}
    inodes = {each: (store / each).stat().st_ino for each in before}

    block = _capture(ctx, held, engine)
    assert block["disposition"] == custody.EVIDENCE_RETAINED, block
    [published] = block["published"]
    assert {each: registered_task_artifact(data, "child", each) for each in registered} == registered
    assert published["name"] == name, published
    returned = registered_task_artifact(data, "child", name)
    captured = custody.delegated_capture_dir(data, "child", run_id)
    assert (returned["kind"], returned["sha256"], Path(returned["source_path"]).parent) == (
        results.RESULT_KIND, digest, captured), returned
    assert published["read"] == {"root": "artifact_store", "path": str(store / name)}, published
    assert not body.startswith(b"#") or body.decode("utf-8").splitlines()[0] in registry.execute(
        "read_file", dict(published["read"]))
    assert {each: (store / each).read_bytes() for each in _root_files(ctx)} == {**before, name: body}
    assert {each: (store / each).stat().st_ino for each in before} == inodes

    assert [row["name"] for row in results.returned_files(data, "child", drive)] == [name]
    material = produced_material(_writer(ctx, home))
    ours = task_artifact_dir_path(home, "child")
    assert {str((store / name).resolve()), *(str((ours / each).resolve()) for each in own)} <= {
        item["path"] for item in material["files"]}, material
    sealed = _sealed(_ended(ctx, home))
    assert {(name, len(body), "ready", True), *((each, len(body), "ready", False) for each in own)} <= set(sealed)
    with task_file_client(data) as http:
        assert _offered(http) == {**before, name: body}

    (captured / results.PUBLISHED).unlink()  # the pass that stopped before its receipt, done again
    assert results.publish_results(data, custody.replay(data)[run_id]) == block["published"]
    custody._CUSTODY.clear()
    assert registered_task_artifact(data, "child", name) == returned
    assert {each: registered_task_artifact(data, "child", each) for each in registered} == registered
    assert _root_files(ctx) == sorted([*before, name])

    write_task_result(data, "child", "running", root_task_id="parent", parent_task_id="parent")
    sent["files"].clear()
    later = start(continue_from=run_id, input_files=[{"root": "artifact_store", "path": each} for each in [name, *own]])
    assert later["status"] == "started", later
    for each in [name, *own]:
        assert sent["files"][f"work/{SELECTED_DIR}/{digest[:ADDRESS_HEX]}/{each}"] == body, sorted(sent["files"])


@pytest.mark.parametrize("then", ["kept", "freed_too", "name_taken", "the_freed_bytes"])
def test_a_draft_comes_home_beside_a_returned_report_the_owner_freed_first(tmp_path, monkeypatch, then):
    """The owner freed the returned report before the run's own, different file of that name came home. The report
    stays released at its address, and the draft comes home under the name beside it that the settlement of the run's
    drive gives it too (``task_custody._collision``), with a link of its own. Nothing is left pending, and a repeated
    copy-back, the maintenance retry and the settlement change nothing. Where the owner then frees the draft as well,
    none of them brings it back, as none brings back a file holding the very bytes the owner freed. Where another file
    has the name beside, that file stays and the draft waits on its drive until the name is free."""
    from ouroboros import headless, observability, task_custody

    ctx, engine, held = _returning(tmp_path, monkeypatch)
    data, store = Path(ctx.drive_root), _store(ctx)
    drive, _reader, _registry = _forked(monkeypatch, ctx)
    body = REPORT if then == "the_freed_bytes" else DRAFT
    _wrote(_writer(ctx, drive), REPORT_NAME, body)
    theirs = task_artifact_dir_path(drive, "child") / REPORT_NAME
    assert _capture(ctx, held, engine)["disposition"] == custody.EVIDENCE_RETAINED
    _ended(ctx, drive)
    _finished(data)
    captured = custody.delegated_capture_dir(data, "child", held.run_id)
    _free_by_hand(ctx, store / REPORT_NAME, captured)
    beside = task_custody._collision(store / REPORT_NAME, sha256(body).hexdigest())
    files = {REPORT_NAME: None, FIGURE_NAME: FIGURE, **({} if body == REPORT else {beside.name: body})}

    def copy_back():
        back = headless.copy_child_task_result(data, {"id": "child", "drive_root": str(drive)})
        return [ref for ref in back["child_ref_promotion"]["pending_refs"] if ref["kind"] == "task_artifact"]

    with task_file_client(data) as http:
        if then == "name_taken":
            beside.write_bytes(FIGURE)
            for _time in range(2):
                [waits] = copy_back()
                assert (waits["path"], "FileExistsError" in waits["reason"]) == (str(theirs.resolve()), True), waits
            assert (beside.read_bytes(), theirs.read_bytes(), (store / REPORT_NAME).exists()) == (FIGURE, DRAFT, False)
            beside.unlink()  # its writer moved it away: the ordinary retry below brings the draft home
        else:
            assert copy_back() == []
            assert _offered(http) == files
            if then == "freed_too":
                _free_by_hand(ctx, beside, captured)
                files[beside.name] = None
            assert copy_back() == []
            assert _offered(http) == files
        assert observability.retry_pending_child_ref_promotions(data)["pending"] == []
        assert _offered(http) == files
        settled = task_custody.settle_child_drive(data, "child", drive, live=lambda _task: False)
        assert settled["status"] == "removed" and not drive.exists(), settled
        assert _offered(http) == files
    assert _root_files(ctx) == sorted(name for name, held_bytes in files.items() if held_bytes is not None)
