"""A published replica is the same capture at boot, after copyback and after its drive is retired."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from ouroboros import headless, obligations, store, workspace_file_outputs
from ouroboros.artifacts import artifact_record, copy_directory_to_task_artifacts, copy_file_to_task_artifacts
from ouroboros.startup_task_files import recover_terminal_task_files
from ouroboros.task_custody import settle_child_drive
from ouroboros.task_reads import TaskReads
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import execution_owner_record, load_effective_task_result
from ouroboros.tools.subagent_integration import _locate_child_patch
from ouroboros.workspace_patch_rules import declared_capture_paths, unapplied_file_rows
from tests._task_file_http import task_file_client
from tests._workspace_git import commit, git_repository, publish_capture
from tests.test_delegate_sweep_refresh import _kill_env


def _link(path, target):
    try:
        path.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory aliases unavailable on this test volume")
    return path


def _case(tmp_path, monkeypatch, *, direct=False):
    root = tmp_path.resolve() / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    task = {"id": "published", "task_attempt": 1, "workspace_mode": "external_workspace" if direct else "external"}
    work = root.with_name("work")
    if direct:
        work.mkdir()
        task["task_constraint"] = {"mode": "acting_subagent", "surface": "external_workspace", "write_root": str(work)}
    else:
        git_repository(work, unborn=True)
    (work / "report.txt").write_bytes(b"original output\n")
    task["workspace_root"] = str(work)
    child = headless.prepare_task_drive(root, task["id"], "empty")
    facts = {k: v for k, v in task.items() if k != "id"}
    return root, child, work, task, facts


def _visible(root, tid, manifest_address, expected, history=None):
    with task_file_client(root) as http:
        url = f"/api/tasks/{tid}"
        detailed = http.get(url).json()
        assert detailed["workspace_capture"]["manifest"] == manifest_address, detailed.get("workspace_capture")
        for rel, raw in expected.items():
            folder, _, name = rel.rpartition("/")
            opened = http.get(f"{url}/artifacts/{quote(name, safe='')}", params={"relpath": rel} if folder else None)
            assert opened.status_code == 200 and opened.content == raw, rel
        if history:
            (old,) = [row for row in detailed["artifacts"] if row.get("kind") == "workspace_capture_history"
                      and row["name"] == history.name]
            assert old["capture_kind"] == "workspace_patch_manifest"
            assert http.get(f"{url}/artifacts/{history.name}").content == history.read_bytes()
    ctx = SimpleNamespace(task_id="observer", drive_root=root, budget_drive_root=root, task_metadata={})
    _, view, _ = _locate_child_patch(ctx, tid)
    assert view["manifest_verified"] and view["status"] in {"ready", "ready_with_changes"}, view
    return detailed["workspace_capture"], view


@pytest.mark.parametrize("alias_source", ["configured", "caller"])
def test_boot_adopts_published_alias_not_the_now_changed_shared_folder(tmp_path, monkeypatch, alias_source):
    root, child, work, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    alias = _link(root.with_name("linked-data"), root)
    if alias_source == "configured":
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(alias))
    boot = root if alias_source == "configured" else alias
    original, _ = publish_capture(child, task)
    record = load_task_result(child, tid)
    artifacts = [{**row, "path": str(alias / Path(row["path"]).relative_to(root))}
                 for row in record["artifacts"]]
    write_task_result(child, tid, "completed", artifacts=artifacts, result="settled replica")
    write_task_result(root, tid, "running", **facts, child_drive_root=str(alias / child.relative_to(root)),
                      artifact_status="pending")
    exact = {path.name: path.read_bytes() for path in (original / "workspace_patch.json", original / "workspace.patch")}
    (work / "report.txt").write_bytes(b"later unrelated bytes\n")
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("recaptured live work"))
    assert recover_terminal_task_files(boot, set())["recovered"] == [tid]
    stored = load_task_result(root, tid)
    assert stored["result"] == "settled replica"
    manifest = headless.current_workspace_manifest(root, tid, stored)
    assert manifest == headless.task_artifacts_dir(root, tid) / "workspace_patch.json"
    assert manifest.read_bytes() == exact["workspace_patch.json"]
    _visible(root, tid, "workspace_patch.json", exact)


@pytest.mark.parametrize("conflict", [False, True])
def test_boot_can_finish_an_already_adopted_publication_but_not_replace_its_claim(tmp_path, monkeypatch, conflict):
    root, child, work, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    original, _ = publish_capture(child, task)
    write_task_result(child, tid, "completed", result="settled replica")
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifact_status="pending")
    held = headless.adopt_child_drive(root, child, tid)
    assert held["artifact_status"] == "pending" and held["result"] == "settled replica"
    if conflict:
        rows = [{**row, "sha256": "0" * 64} if row["kind"] == "workspace_patch_manifest" else row
                for row in held["artifacts"]]
        write_task_result(root, tid, "completed", artifacts=rows)
    (work / "report.txt").write_bytes(b"subsequent folder content\n")
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("recaptured workspace"))
    report = recover_terminal_task_files(root, set())
    stored = load_task_result(root, tid)
    if conflict:
        assert report["unresolved"] == [tid] and stored["artifact_status"] == "pending"
    else:
        assert report["recovered"] == [tid], report
        assert stored["artifact_status"] == "ready_with_changes"
        assert headless.current_workspace_manifest(root, tid, stored).read_bytes() == (original / "workspace_patch.json").read_bytes()


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
def test_ordinary_copyback_pins_the_first_recovery_file(tmp_path, monkeypatch):
    root, child, work, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    original = b"unapplied\0file"
    (work / r"saved\file.bin").write_bytes(original)
    location, _ = publish_capture(child, task)
    assert location == headless.task_artifacts_dir(child, tid)
    write_task_result(child, tid, "completed", result="settled replica")
    [member] = [row for row in load_task_result(child, tid)["artifacts"]
                if row["kind"] == workspace_file_outputs.UNAPPLIED_FILE_ARTIFACT]
    Path(member["path"]).write_bytes(b"!" * len(original))  # same length, wrong bytes before the ordinary copy
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifact_status="pending")

    adopted = headless.adopt_child_drive(root, child, tid)
    [pending] = [row for row in adopted["child_ref_promotion"]["pending_refs"]
                 if row.get("path") == member["path"]]
    assert pending["failure_kind"] == "immutable_identity_mismatch" and pending["sha256"] == member["sha256"]
    assert not (headless.task_artifacts_dir(root, tid) / member["name"]).exists()
    retired = settle_child_drive(root, tid, child, live=lambda _: False)
    assert retired["status"] == "retained" and child.is_dir(), retired


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("postimage", ["file", "symlink", "deleted"])
def test_recapture_does_not_rewrite_the_fixed_recovery_manifest(tmp_path, monkeypatch, postimage):
    from ouroboros import workspace_patch_capture

    root, _, work, task, _ = _case(tmp_path, monkeypatch)
    literal = work / r"saved\file.bin"
    original = b"old\0bytes that the tracked blob keeps"
    literal.write_bytes(original)
    if postimage != "file":
        commit(work)
        monkeypatch.setattr(workspace_patch_capture, "_PATCH_FILE_REFERENCE_BYTES", 24)
        (work / "report.txt").write_bytes(b"new ordinary output\n")
        literal.unlink()
        if postimage == "symlink":
            literal.symlink_to("report.txt")

    base, first = publish_capture(root, task)
    assert base == headless.task_artifacts_dir(root, task["id"])
    [row] = unapplied_file_rows(first)
    assert row["path"] == literal.name
    side = row["unapplied_postimage"]
    assert (side["kind"] if side is not None else "deleted") == postimage
    members = list(workspace_file_outputs.unapplied_file_artifacts(first))
    previous = {"workspace_patch.json": (base / "workspace_patch.json").read_bytes()}
    if postimage == "file":
        [member] = members
        previous[member["name"]] = original
        literal.write_bytes(b"new\0bytes")
    else:
        assert members == []  # only the manifest can witness the first result
        if postimage == "symlink":
            assert side["link_target"] == "report.txt"
            literal.unlink()
        literal.write_bytes(original)  # the new capture no longer has an omission to recover

    current, manifest = publish_capture(root, task)
    assert current.parent == base / "captures"
    prefix = current.relative_to(base).as_posix()
    assert (base / "workspace_patch.json").read_bytes() == previous["workspace_patch.json"]
    if postimage == "file":
        [new] = list(workspace_file_outputs.unapplied_file_artifacts(manifest))
        previous[f"{prefix}/{new['name']}"] = b"new\0bytes"
    else:
        assert not list(unapplied_file_rows(manifest))
    publication, view = _visible(root, task["id"], f"{prefix}/workspace_patch.json", previous, history=base / "workspace_patch.json")
    assert all(item["name"] not in publication["files"] for item in members)
    assert declared_capture_paths(view) == ["report.txt"]


def test_current_replica_and_prior_history_survive_repeat_and_retirement(tmp_path, monkeypatch):
    root, child, _, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    alias = _link(root.with_name("earlier-data-spelling"), root)
    original, _ = publish_capture(child, task)
    write_task_result(child, tid, "completed", result="settled replica")
    producer = load_task_result(child, tid)
    base = headless.task_artifacts_dir(root, tid)
    old = base / "previous.json"
    old.write_bytes(b'{"old":true}\n')
    (history,) = headless._capture_history([artifact_record(alias / old.relative_to(root), kind="workspace_patch_manifest")])
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifact_status="pending", artifacts=[history])
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("recaptured workspace"))
    assert recover_terminal_task_files(root, set())["recovered"] == [tid]
    for _ in range(2):
        repeated = headless.adopt_child_drive(alias, child, tid)
        assert headless.current_workspace_manifest(root, tid, repeated).resolve() == base / "workspace_patch.json"
    headless.retry_child_task_refs(root, child, tid)

    # A copyback interruption can leave its canonical row pointing at the still retained exact child files.
    row = load_task_result(root, tid)
    assert history in row["artifacts"]  # a ref-only retry did not resolve a path outside its known store spellings
    current = {item["kind"]: item for item in producer["artifacts"] if item["kind"].startswith("workspace_")}
    rows = [{**item, "path": str(alias / Path(current[item["kind"]]["path"]).relative_to(root))}
            if item["kind"] in current else item for item in row["artifacts"]]
    write_task_result(root, tid, "completed", artifacts=rows)
    exact = {path.name: path.read_bytes() for path in (original / "workspace_patch.json", original / "workspace.patch")}
    # One product is only available on the child at the start of real retirement.
    (base / "workspace.patch").unlink()
    retired = settle_child_drive(alias, tid, child, live=lambda _: False)
    assert retired["status"] == "removed", retired
    assert not child.exists()
    stored = load_task_result(root, tid)
    assert headless.current_workspace_manifest(root, tid, stored) == base / "workspace_patch.json"
    assert [item for item in stored["artifacts"] if item.get("kind") == "workspace_capture_history"] == [
        {**history, "path": str(old)}]
    assert old.read_bytes() == b'{"old":true}\n'
    _visible(root, tid, "workspace_patch.json", exact, history=old)


def _reopen_fixed_capture(root, child, task, facts, *, resumed=None):
    tid = task["id"]
    write_task_result(root, tid, "scheduled", **facts, child_drive_root=str(child))
    records = headless.finalize_task_artifacts(root, task)
    base = headless.task_artifacts_dir(root, tid)
    old = {Path(row["path"]).relative_to(base).as_posix(): Path(row["path"]).read_bytes() for row in records
           if row["kind"] in {"workspace_patch_manifest", "workspace_patch", "workspace_registered_output",
                              workspace_file_outputs.UNAPPLIED_FILE_ARTIFACT}}
    assert "workspace_patch.json" in old
    if resumed is not None:
        # Dispatch writes a fresh handoff before its RUNNING mirror, then the loop reopens the capture.
        obligations.drive_started(root, {**task, **resumed, "drive_root": str(child), "_phase_generation": "resumed-handoff"})
    write_task_result(root, tid, "running", **(resumed or {}))
    headless.reopen_capture_at_entry(root, tid)
    assert load_task_result(root, tid)["artifact_status"] == "pending"
    return base, old


@pytest.mark.parametrize("layout", ["producer-path", "configured-alias", "destination-member"])
def test_boot_does_not_adopt_the_manifest_the_resumed_task_made_historical(tmp_path, monkeypatch, layout):
    root, child, _, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    old, _ = publish_capture(child, task)
    write_task_result(child, tid, "completed", result="withdrawn ending")
    producer = load_task_result(child, tid)
    artifacts = producer["artifacts"]
    if layout == "configured-alias":
        alias = _link(root.with_name("configured-data"), root)
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(alias))
        artifacts = [{**row, "path": str(alias / Path(row["path"]).relative_to(root))} for row in artifacts]
    obligations.drive_started(root, {**task, "drive_root": str(child), "_phase_generation": "resumed-handoff"})
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifacts=artifacts,
                      artifact_status=producer["artifact_status"], artifact_finalized_at=producer["artifact_finalized_at"])
    headless.reopen_capture_at_entry(root, tid)
    held = load_task_result(root, tid)
    assert held["artifact_status"] == "pending"
    old_bytes = {name: (old / name).read_bytes() for name in ("workspace_patch.json", "workspace.patch")}

    def no_recapture(*args, **kwargs):
        pytest.fail("recaptured the still owed workspace")

    with monkeypatch.context() as patch:
        patch.setattr(headless, "write_workspace_patch_artifacts", no_recapture)
        report = recover_terminal_task_files(root, set())
        assert report["unresolved"] == [tid] and not report["recovered"], report
        assert headless.adopt_child_drive(root, child, tid) == held
        assert load_task_result(root, tid) == held
        assert tid in obligations.members(root, "pending_drives")

    # A new manifest address admits a new publication even when workspace.patch has the very same bytes.
    write_task_result(child, tid, "completed", artifact_status="finalizing")
    new, _ = publish_capture(child, task)
    write_task_result(child, tid, "completed", result="new ending")
    assert new != old and (new / "workspace.patch").read_bytes() == old_bytes["workspace.patch"]
    assert load_task_result(root, tid) == held  # the producer's own ending has not been copied back
    if layout == "destination-member":
        # Only the PATCH collides and only at its destination. Even a missing historic address is reserved.
        (collision,) = headless._capture_history([artifact_record(new / "workspace.patch", kind="workspace_patch")])
        target = headless.task_artifacts_dir(root, tid) / (new / "workspace.patch").relative_to(old)
        write_task_result(root, tid, "running", artifacts=[*held["artifacts"], {**collision, "path": str(target)}])
        shown, whole, _ = _shown(root, tid)
        assert shown["status"] == whole["status"] == "running"
        assert "artifacts" not in shown
        return
    shown, whole, _ = _shown(root, tid)
    assert shown["status"] == whole["status"] == "completed"
    assert shown["artifact_status"] == whole["artifact_status"] == load_task_result(child, tid)["artifact_status"]
    assert shown["_result_text_present"] and whole["result"] == "new ending"
    assert "artifacts" not in shown
    report = recover_terminal_task_files(root, set())
    assert report["recovered"] == [tid] and not report["unresolved"], report
    assert load_task_result(root, tid)["result"] == "new ending"
    assert {name: (old / name).read_bytes() for name in old_bytes} == old_bytes
    prefix = new.relative_to(old).as_posix()
    _visible(root, tid, f"{prefix}/workspace_patch.json", {f"{prefix}/{name}": (new / name).read_bytes() for name in old_bytes})


def _withdrawn_capture(root, child, task, facts, ending="completed"):
    """The held state above: the resumed row reopened the capture its earlier attempt published on the child, whose
    ended row still names that manifest at the child's own address."""
    tid = task["id"]
    old, _ = publish_capture(child, task, ending=ending)
    write_task_result(child, tid, ending, result="withdrawn ending")
    producer = load_task_result(child, tid)
    assert (producer["status"], producer["result"]) == (ending, "withdrawn ending")
    obligations.drive_started(root, {**task, "drive_root": str(child), "_phase_generation": "resumed-handoff"})
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifacts=producer["artifacts"],
                      artifact_status=producer["artifact_status"], artifact_finalized_at=producer["artifact_finalized_at"])
    headless.reopen_capture_at_entry(root, tid)
    return old


def _shown(root, tid):
    """One history page's read of the task (display views through ``TaskReads``) and the whole-document read."""
    reads = TaskReads(root)
    reads.prefetch([tid])
    return reads.effective(tid), load_effective_task_result(root, tid, materialize_artifacts=False), reads


@pytest.mark.parametrize(("pair", "alias_source"), [
    pytest.param("different", None, id="different"), pytest.param("same", None, id="same"),
    pytest.param("producer-moved", None, id="producer-moved"),
    ("same", "configured"), ("capture-not-ready", "configured"), ("alias-moved", "caller"),
])
def test_capture_readiness_follows_the_selected_failed_ending(tmp_path, monkeypatch, pair, alias_source):
    from ouroboros.headless_status import ARTIFACT_READY_STATUSES
    from ouroboros.post_task_checkpoint import replica_attempt_matches
    from ouroboros.task_store import result_text_at, signature

    root, child, work, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    old = _withdrawn_capture(root, child, task, facts, ending="failed")
    write_task_result(child, tid, "failed", artifact_status="finalizing")
    first, _ = publish_capture(child, task, ending="failed")
    write_task_result(child, tid, "failed", result="first failure")
    headless.adopt_child_drive(root, child, tid)
    canonical = load_task_result(root, tid)
    assert (canonical["status"], canonical["child_status"], canonical["result"]) == ("failed", "failed", "first failure")
    assert canonical["artifact_status"] == "pending" and not canonical.get("artifact_finalized_at")
    assert any(row.get("kind") == "workspace_capture_history" for row in canonical["artifacts"])
    assert not any(row.get("kind") == "workspace_patch_manifest" for row in canonical["artifacts"])

    # A different snapshot of the same working folder and the same physical failed attempt.
    (work / "report.txt").write_bytes(b"second snapshot\n")
    write_task_result(child, tid, "failed", artifact_status="finalizing")
    second, _ = publish_capture(child, task, ending="failed")
    answer = "second failure" if pair in {"different", "alias-moved"} else "first failure"
    write_task_result(child, tid, "failed", result=answer)
    replica = load_task_result(child, tid)
    assert len({old, first, second}) == 3 and replica_attempt_matches(canonical, replica)
    assert replica["status"] == "failed" and replica["result"] == answer
    assert all(canonical.get(key) == replica.get(key) for key in ("terminal_origin", "reason_code", "error"))
    assert replica["artifact_status"] in ARTIFACT_READY_STATUSES
    [manifest] = [Path(row["path"]) for row in replica["artifacts"] if row["kind"] == "workspace_patch_manifest"]
    assert manifest == second / "workspace_patch.json" and manifest.is_file()
    (root / "state" / "queue_snapshot.json").write_text('{"running":[],"pending":[]}', encoding="utf-8")

    read_root = root
    if alias_source:
        alias = _link(root.with_name("linked-data"), root)
        child_alias = alias / child.relative_to(root)
        if alias_source == "configured":
            monkeypatch.setenv("OUROBOROS_DATA_DIR", str(alias))
        else:
            read_root = alias
        held = write_task_result(root, tid, "failed", child_drive_root=str(child_alias))
        assert held["child_drive_root"] == str(child_alias)

    if pair == "alias-moved":
        reads = TaskReads(read_root)
        view = reads.load(child, tid)
        assert view["artifact_status"] in ARTIFACT_READY_STATUSES
        assert any(row["path"] == str(manifest) for row in reads.manifest_rows(view, child))
        seq = signature(child, tid)[0]
        write_task_result(child_alias, tid, "failed", result="first failure", artifact_status="finalizing")
        moved = signature(child_alias, tid)[0]
        assert moved > seq and result_text_at(child_alias, tid, moved) == "first failure"
        assert result_text_at(child, tid, seq) is None
        # The newer alias view agrees with canonical, but its words cannot approve the older physical capture.
        reads.prefetch([tid])
        shown = reads.effective(tid)
        assert shown["status"] == "running" and shown["artifact_status"] not in ARTIFACT_READY_STATUSES
        pin = reads.answer_pin(tid, canonical["task_attempt"])
        assert pin is not None and pin[:2] == (str(read_root), tid)
        return

    if pair == "producer-moved":
        reads = TaskReads(root)
        reads.prefetch([tid])
        view = reads.load(child, tid)
        assert view["_result_text_present"] and "result" not in view
        # Pin the manifest before moving the row: the refusal must come from the answer read, not missing manifest facts.
        assert any(row["path"] == str(manifest) for row in reads.manifest_rows(view, child))
        seq = signature(child, tid)[0]
        write_task_result(child, tid, "failed", last_line="producer moved past the display revision")
        assert signature(child, tid)[0] > seq and result_text_at(child, tid, seq) is None
        assert reads.effective(tid)["status"] == "running"

    if alias_source:
        if pair == "capture-not-ready":
            write_task_result(child, tid, "failed", artifact_status="finalizing")
        reads = TaskReads(read_root)  # no prefetch to supply an accidental pin for the candidate spelling
        shown = reads.effective(tid)
        whole = load_effective_task_result(read_root, tid, materialize_artifacts=False)
    else:
        shown, whole, reads = _shown(root, tid)
    assert reads.queue_task_status(read_root, tid) == ("", {})
    if pair == "different":
        assert whole["status"] == "running" and whole["artifact_status"] not in ARTIFACT_READY_STATUSES
        expected_pin = root
    elif pair == "capture-not-ready":
        assert (whole["status"], whole["artifact_status"]) == ("running", "pending")
        assert whole["artifacts"] == canonical["artifacts"] and not whole.get("artifact_finalized_at")
        expected_pin = child  # files refused, but the admitted physical view still lends its answer
    else:
        assert whole["status"] == "failed" and whole["artifact_status"] == replica["artifact_status"]
        expected_pin = child
    assert (shown["status"], shown["artifact_status"]) == (whole["status"], whole["artifact_status"])
    assert whole["result"] == "first failure" and "result" not in shown and "artifacts" not in shown
    pin = reads.answer_pin(tid, canonical["task_attempt"])
    assert pin is not None
    assert pin[:2] == (str(expected_pin), tid) and reads.answer_words_at(pin) == "first failure"


@pytest.mark.parametrize("changed", ["canonical", "producer"])
def test_display_does_not_use_capture_facts_from_a_later_revision(tmp_path, monkeypatch, changed):
    from ouroboros.task_store import signature

    root, child, _, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifact_status="pending")
    publish_capture(child, task)
    write_task_result(child, tid, "completed", result="current producer answer")
    (root / "state" / "queue_snapshot.json").write_text('{"running":[],"pending":[]}', encoding="utf-8")
    reads = TaskReads(root)
    source = root if changed == "canonical" else child
    reads.load(root, tid)
    reads.load(child, tid)
    before = signature(source, tid)
    write_task_result(source, tid, "running" if changed == "canonical" else "completed", last_line="newer revision")
    assert signature(source, tid)[0] > before[0]
    assert reads.queue_task_status(root, tid) == ("", {})
    shown = reads.effective(tid)
    assert shown["status"] == "running" and "artifacts" not in shown
    assert load_task_result(root, tid)["artifact_status"] == "pending"
    assert _shown(root, tid)[0]["status"] == "completed"


@pytest.mark.parametrize("ending", ["completed", "failed"])
@pytest.mark.parametrize("held", ["reopened", "cancel-captured"])
def test_a_withdrawn_ending_settles_nothing_whatever_capture_the_row_holds_now(tmp_path, monkeypatch, held, ending):
    """The cancel path can publish a fresh capture of the reopened row and then lose its claim or fail before the
    terminal write (``supervisor/task_lifecycle.py``): the row is still running, now with a current capture beside its
    history, and the child is still the earlier attempt's ended row at the withdrawn address. No reader takes that
    ending: copy-back with the row's facts or a bare task, boot, the whole-document read, and a page of display views,
    which drop the artifact rows the decision reads (#1528)."""
    root, child, _, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    _withdrawn_capture(root, child, task, facts, ending)
    if held == "cancel-captured":
        headless.finalize_task_artifacts(root, task)
    row = load_task_result(root, tid)
    assert row["status"] == "running"
    assert (row["artifact_status"] not in (None, "", "pending", "finalizing")) == (held == "cancel-captured")
    with monkeypatch.context() as patch:
        patch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("recaptured"))
        assert headless.adopt_child_drive(root, child, tid) == row
        assert headless.copy_child_task_result(root, {"id": tid, "drive_root": str(child)}) == row
        assert tid not in recover_terminal_task_files(root, set())["recovered"]
        assert load_task_result(root, tid) == row
    shown, whole, _ = _shown(root, tid)
    assert shown["status"] == whole["status"] == "running"
    assert not shown.get("_result_text_present") and not whole.get("result")
    assert "workspace_capture_history" not in json.dumps(shown, default=str)  # the rows decide, never enter the page


def test_cancel_on_miss_keeps_the_rows_own_capture_when_a_new_child_ending_wins(tmp_path, monkeypatch):
    """The cancel lane that finds no worker first copies the child's own ending back (completion wins). It passed a bare
    task, which skipped a workspace row's merge, so the child's rows replaced the row's current capture and history; the
    rows' own facts keep both. A new manifest address is a new ending even when its patch has the same bytes, on a page
    of display views as in the whole-document read."""
    from supervisor import cancel_publication, terminal_delivery

    root, child, _, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    old = _withdrawn_capture(root, child, task, facts)
    headless.finalize_task_artifacts(root, task)  # the cancel capture whose terminal write never happened
    row = load_task_result(root, tid)
    own = headless.current_workspace_manifest(root, tid, row)
    write_task_result(child, tid, "completed", artifact_status="finalizing")
    new, _ = publish_capture(child, task)
    write_task_result(child, tid, "completed", result="new ending")
    assert new != old and (new / "workspace.patch").read_bytes() == (old / "workspace.patch").read_bytes()
    shown, whole, _ = _shown(root, tid)
    assert shown["status"] == whole["status"] == "completed"
    env = _kill_env(root, monkeypatch)
    monkeypatch.setattr(terminal_delivery, "deliver_miss_lane_outcome", lambda *a, **kw: True)
    monkeypatch.setattr(env.tl, "_settle_intent", lambda *a, **kw: None)
    intent = {"task_id": tid, "request_id": "r1", "generation": 1}
    outcome = cancel_publication._finalize_cancel_intent_on_miss(env.q, tid, intent=intent)
    assert outcome == cancel_publication.CANCEL_ALREADY_SETTLED
    stored = load_task_result(root, tid)
    assert stored["status"] == "completed" and stored["result"] == "new ending"
    assert headless.current_workspace_manifest(root, tid, stored) == own
    assert stored["artifact_status"] == row["artifact_status"]

    def history(document):
        return {(item.get("capture_kind"), item.get("sha256")) for item in document["artifacts"]
                if item.get("kind") == "workspace_capture_history"}

    assert history(row) and history(row) <= history(stored)


def test_a_page_reads_capture_rows_back_once_and_only_for_ended_replicas(tmp_path, monkeypatch):
    """A live replica needs no capture read. An ending without publication needs only the canonical batch;
    a new publication also needs the producer's capture rows, once for repeated use of the page."""
    root, child, _, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child))
    write_task_result(child, tid, "running", **facts)
    shown, whole, live = _shown(root, tid)
    assert shown["status"] == whole["status"] == "running"
    write_task_result(child, tid, "completed", result="the child's own answer", artifact_status="finalizing")
    shown, whole, unpublished = _shown(root, tid)
    assert shown["status"] == whole["status"] == "running"
    assert unpublished.store_reads == live.store_reads + 1
    publish_capture(child, task)
    shown, whole, reads = _shown(root, tid)
    assert shown["status"] == whole["status"] == "completed"
    assert reads.effective(tid)["status"] == "completed" and "artifacts" not in shown
    assert reads.store_reads == unpublished.store_reads + 1


@pytest.mark.parametrize("layout", ["git", "git-alias", "direct", "direct-immutable", "direct-immutable-missing",
                                    "damaged-git", "earlier-attempt", "git-recovery", "damaged-git-recovery"])
def test_boot_keeps_an_overlapping_replica_together_at_a_separate_address(tmp_path, monkeypatch, layout):
    direct = layout.startswith("direct")
    immutable = layout.startswith("direct-immutable")
    recovery = layout.endswith("-recovery")
    if recovery and os.name == "nt":
        pytest.skip("literal backslash is a POSIX filename")
    damaged = layout.startswith("damaged-git")
    root, child, work, task, facts = _case(tmp_path, monkeypatch, direct=direct)
    literal = work / r"saved\file.bin"
    if recovery:
        literal.write_bytes(b"earlier\0recovery")
    alias = _link(root.with_name("caller-data"), root) if layout == "git-alias" else None
    tid = task["id"]
    task["execution_owner"] = facts["execution_owner"] = execution_owner_record(root, task, "pooled")
    resumed = {"task_attempt": 2, "execution_owner": execution_owner_record(root, {**task, "task_attempt": 2}, "pooled")}
    if direct:
        copy_file_to_task_artifacts(SimpleNamespace(drive_root=root, task_id=tid), work / "report.txt")
    base, old = _reopen_fixed_capture(root, child, task, facts, resumed=resumed)
    with store.open_store(root, write=False) as txn:
        handoff = txn.get_row("pending_drives", tid)
    assert handoff["handoff"] == "resumed-handoff" and handoff["execution_drive_root"] == str(child)
    assert "capture_started" not in handoff
    earlier_attempt = layout == "earlier-attempt"
    (work / "report.txt").write_bytes(b"earlier attempt only\n" if earlier_attempt else b"current attempt only\n")
    if recovery:
        literal.write_bytes(b"current\0recovery")
    ordinary = None
    if direct:
        registered = copy_file_to_task_artifacts(SimpleNamespace(drive_root=child, task_id=tid), work / "report.txt",
                                                immutable=immutable)
        if immutable:
            # send_file keeps both the child's registration and its standalone canonical download before capture.
            ordinary = copy_file_to_task_artifacts(SimpleNamespace(drive_root=root, task_id=tid), registered["path"],
                                                   immutable=True, expected=registered)
    original, manifest = publish_capture(child, task if earlier_attempt else {**task, **resumed})
    write_task_result(child, tid, "completed", result="ready replica")
    dependency = (Path(manifest["registered_outputs"][0]["path"]).relative_to(original).as_posix()
                  if direct else "workspace.patch")
    raw = {rel: (original / rel).read_bytes() for rel in ("workspace_patch.json", dependency)}
    if recovery:
        [member] = list(workspace_file_outputs.unapplied_file_artifacts(manifest))
        dependency = member["name"]  # damage/retirement now challenge the recovery bytes, not the patch
        assert dependency not in old and (original / dependency).read_bytes() == b"current\0recovery"
        raw[dependency] = b"current\0recovery"
    assert raw["workspace_patch.json"] != old["workspace_patch.json"]
    (work / "report.txt").write_bytes(b"a later edit to the shared folder\n")
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("recaptured workspace"))
    monkeypatch.setattr(headless, "_directory_direct_artifacts", lambda *a, **kw: pytest.fail("recaptured directory"))
    with task_file_client(root) as http:
        url = f"/api/tasks/{tid}"
        assert not http.get(url).json()["workspace_capture"]["manifest"]
        assert http.get(f"{url}/artifacts/workspace_patch.json").content == old["workspace_patch.json"]
    shown, whole, _ = _shown(root, tid)
    assert shown["status"] == whole["status"] == "running"
    assert "artifacts" not in shown
    if damaged:
        (original / dependency).write_bytes(b"!" * len(raw[dependency]))
    report = recover_terminal_task_files(root, set())
    stored = load_task_result(root, tid)
    assert stored["task_attempt"] == 2 and stored["execution_owner"] == resumed["execution_owner"]
    if damaged or earlier_attempt:
        assert report["unresolved"] == [tid] and not report["recovered"], report
        assert stored["artifact_status"] == "pending" and stored["status"] == "running"
        assert not any(row["kind"] == "workspace_patch_manifest" for row in stored["artifacts"])
        with store.open_store(root, write=False) as txn:
            assert txn.get_row("pending_drives", tid) == handoff
        assert child.is_dir()
        assert {rel: (base / rel).read_bytes() for rel in old} == old
        return

    assert report["recovered"] == [tid], report
    assert stored["result"] == "ready replica" and tid not in obligations.members(root, "pending_drives")
    pointer = headless.current_workspace_manifest(root, tid, stored)
    assert pointer.parent.parent == base / "captures"
    prefix = pointer.parent.relative_to(base).as_posix()
    expected = {**old, **{f"{prefix}/{rel}": data for rel, data in raw.items()}}
    publication, view = _visible(root, tid, f"{prefix}/workspace_patch.json", expected)
    assert set(publication["files"]) == {f"{prefix}/{rel}" for rel in raw}
    if recovery:
        assert declared_capture_paths(view) == ["report.txt"] and not view["verified_file_rows"]
    if direct:
        assert view["apply_state"] == "already_applied"
        assert list(view["verified_registered_paths"].values()) == [str(pointer.parent / dependency)]
    before = {row["path"] for row in stored["artifacts"] if row["kind"] == "workspace_capture_history"}
    fixed_names = {path.name for path in base.glob("workspace*")}
    repeated = headless.adopt_child_drive(alias or root, alias / child.relative_to(root) if alias else child, tid)
    assert {row["path"] for row in repeated["artifacts"] if row["kind"] == "workspace_capture_history"} == before
    assert {path.name for path in base.glob("workspace*")} == fixed_names
    headless.retry_child_task_refs(root, child, tid)
    if immutable:
        # Same bytes, same basename, different address: this ordinary download is not the manifest's member.
        assert Path(ordinary["path"]).read_bytes() == raw[dependency]
        assert any(row["path"] == ordinary["path"] and row["kind"] == "user_file" for row in repeated["artifacts"])
        assert manifest["registered_outputs"][0]["immutable"] and Path(dependency).name == ordinary["name"]
        expected[ordinary["name"]] = raw[dependency]
    (pointer.parent / dependency).unlink()  # the actual retirement must secure that same current address
    if layout == "direct-immutable-missing":
        (original / dependency).unlink()
    retired = settle_child_drive(root, tid, child, live=lambda _: False)
    if layout == "direct-immutable-missing":
        assert (retired["status"], retired["reason"]) == ("retained", "artifact_source_missing"), retired
        assert child.exists() and Path(ordinary["path"]).read_bytes() == raw[dependency]
        assert not (pointer.parent / dependency).exists()
        return
    assert retired["status"] == "removed" and not child.exists(), retired
    assert not recover_terminal_task_files(root, set())["recovered"]
    assert headless.current_workspace_manifest(root, tid, load_task_result(root, tid)) == pointer
    _visible(root, tid, f"{prefix}/workspace_patch.json", expected)


@pytest.mark.parametrize("child_missing", [False, True], ids=["repair-exact-address", "retain-missing-source"])
def test_retirement_preserves_both_downloads_of_an_unmoved_direct_capture(tmp_path, monkeypatch, child_missing):
    from ouroboros.tools.core_artifacts import _send_file
    from ouroboros.tools.tool_context import ToolContext

    root, child, work, task, facts = _case(tmp_path, monkeypatch, direct=True)
    tid = task["id"]
    ctx = ToolContext(repo_dir=work, drive_root=child, budget_drive_root=str(root), task_id=tid, current_chat_id=1)
    assert _send_file(ctx, str(work / "report.txt")).startswith("OK")
    [sent] = ctx.pending_events
    name = sent["file_ref"]["path"]
    original, manifest = publish_capture(child, task)
    [member] = manifest["registered_outputs"]
    rel = f"registered_outputs/{name}"
    assert member["immutable"] and Path(member["path"]) == original / rel
    raw = (work / "report.txt").read_bytes()
    assert (original / rel).read_bytes() == raw == (original / name).read_bytes()
    write_task_result(child, tid, "completed", result="ready replica")
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifact_status="pending")
    base = headless.task_artifacts_dir(root, tid)
    assert (base / name).read_bytes() == raw and not (base / "workspace_patch.json").exists()
    monkeypatch.setattr(headless, "_directory_direct_artifacts", lambda *a, **kw: pytest.fail("recaptured directory"))
    report = recover_terminal_task_files(root, set())
    assert report["recovered"] == [tid] and not report["unresolved"], report
    expected = {name: raw, rel: raw, "workspace_patch.json": (original / "workspace_patch.json").read_bytes()}
    publication, _ = _visible(root, tid, "workspace_patch.json", expected)
    assert set(publication["files"]) == {rel, "workspace_patch.json"}

    headless.retry_child_task_refs(root, child, tid)
    (base / rel).unlink()
    if child_missing:
        (original / rel).unlink()
    retired = settle_child_drive(root, tid, child, live=lambda _: False)
    if child_missing:
        assert (retired["status"], retired["reason"]) == ("retained", "artifact_source_missing"), retired
        assert child.exists() and not (base / rel).exists()
        with task_file_client(root) as http:
            standalone = http.get(sent["download_url"])
            assert standalone.status_code == 200 and standalone.content == raw
    else:
        assert retired["status"] == "removed" and not child.exists(), retired
        _visible(root, tid, "workspace_patch.json", expected)


@pytest.mark.parametrize("missing", [False, True], ids=["reuse-exact-history", "retain-lost-history"])
def test_retirement_keeps_standalone_send_separate_from_historical_capture(tmp_path, monkeypatch, missing):
    from ouroboros import artifacts
    from ouroboros.tools.core_artifacts import _send_file
    from ouroboros.tools.tool_context import ToolContext

    root, child, work, task, facts = _case(tmp_path, monkeypatch, direct=True)
    tid = task["id"]
    split_task = {**task, "drive_root": str(child), "_phase_generation": "file-save-handoff"}
    obligations.drive_started(root, split_task)
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifact_status="pending")
    note = work / "notes.txt"
    raw = b"one file, two published roles\n"
    note.write_bytes(raw)
    ctx = ToolContext(repo_dir=work, drive_root=child, budget_drive_root=str(root), task_id=tid, current_chat_id=1)
    assert _send_file(ctx, str(note)).startswith("OK")
    [sent] = ctx.pending_events
    name = sent["file_ref"]["path"]
    rel = f"registered_outputs/{name}"
    assert name < rel  # the history member used to be merged after the standalone row
    original, manifest = publish_capture(child, task)
    [member] = manifest["registered_outputs"]
    assert member["immutable"] and Path(member["path"]) == original / rel
    write_task_result(child, tid, "completed", result="first publication")
    [child_manifest] = [row for row in load_task_result(child, tid)["artifacts"]
                        if row["kind"] == "workspace_patch_manifest"]
    assert not child_manifest.get("immutable")  # the fixed-name writer can replace its producer manifest

    class InterruptedSave(BaseException):
        pass

    def interrupt_capture(*args, **kwargs):
        raise InterruptedSave

    # Live preparation copies the child back, then records a new save before touching the folder.
    with monkeypatch.context() as save:
        save.setattr(headless, "_directory_direct_artifacts", interrupt_capture)
        with pytest.raises(InterruptedSave):
            headless.prepare_terminal_task_files(root, split_task)
    base = headless.task_artifacts_dir(root, tid)
    assert load_task_result(root, tid)["artifact_status"] == "finalizing"
    with store.open_store(root, write=False) as txn:
        assert txn.get_row("pending_drives", tid)["capture_started"] is True
    old_manifest = (base / "workspace_patch.json").read_bytes()
    assert old_manifest == (original / "workspace_patch.json").read_bytes()
    assert (base / rel).read_bytes() == raw == (base / name).read_bytes()

    report = recover_terminal_task_files(root, set())
    assert report["recovered"] == [tid] and not report["unresolved"], report
    recovered = headless.retry_child_task_refs(root, child, tid)
    assert recovered["child_ref_promotion"]["status"] == "complete"
    pointer = headless.current_workspace_manifest(root, tid, recovered)
    assert pointer.parent.parent == base / "captures"
    current = pointer.relative_to(base).as_posix()
    current_manifest = pointer.read_bytes()
    assert current_manifest != old_manifest

    copy = artifacts.copy_artifact_file
    copied = []

    def observe_copy(source, destination, **kwargs):
        copied.append(source)
        return copy(source, destination, **kwargs)

    with task_file_client(root) as http:
        url = f"/api/tasks/{tid}"
        details_before = http.get(url).json()
        by_address = {row.get("relpath") or row["name"]: row for row in details_before["artifacts"]}
        for address, kind in [(name, "user_file"), (rel, "workspace_capture_history")]:
            assert by_address[address]["kind"] == kind
            assert by_address[address]["sha256"] == sent["file_ref"]["sha256"]
        assert by_address[rel]["capture_kind"] == "workspace_registered_output"
        assert details_before["workspace_capture"]["manifest"] == current

        if missing:
            (base / rel).unlink()
            (original / rel).unlink()
        monkeypatch.setattr(artifacts, "copy_artifact_file", observe_copy)
        retired = settle_child_drive(root, tid, child, live=lambda _: False)

        standalone = http.get(sent["download_url"])
        assert standalone.status_code == 200 and standalone.content == raw
        old = http.get(f"{url}/artifacts/{name}", params={"relpath": rel})
        manifest_url = f"{url}/artifacts/workspace_patch.json"
        for address, expected in [("workspace_patch.json", old_manifest), (current, current_manifest)]:
            downloaded = http.get(manifest_url, params={"relpath": address})
            assert downloaded.status_code == 200 and downloaded.content == expected
        details = http.get(url).json()
        after = {row.get("relpath") or row["name"]: row for row in details["artifacts"]}
        assert after[name]["kind"] == "user_file"
        assert after[rel]["kind"] == "workspace_capture_history"
        assert after[rel]["capture_kind"] == "workspace_registered_output"
        assert after["workspace_patch.json"]["kind"] == "workspace_capture_history"
        assert after["workspace_patch.json"]["capture_kind"] == "workspace_patch_manifest"
        assert after[current]["kind"] == "workspace_patch_manifest"
        for field in ("manifest", "files", "status"):
            assert details["workspace_capture"][field] == details_before["workspace_capture"][field]
        if missing:
            assert (retired["status"], retired["reason"]) == ("retained", "artifact_source_missing"), retired
            assert child.is_dir() and old.status_code == 404
        else:
            assert retired["status"] == "removed" and not child.exists(), retired
            assert old.status_code == 200 and old.content == raw
            # The mutable producer manifest can be staged; both immutable file addresses already have verified bytes.
            assert {original / name, original / rel}.isdisjoint(copied)


@pytest.mark.parametrize("missing", [False, True], ids=["publish-late-member", "hold-missing-late-member"])
def test_retirement_keeps_a_late_attempts_capture_separate_from_the_send(tmp_path, monkeypatch, missing):
    from ouroboros.artifacts import registered_task_artifact
    from ouroboros.tools.core_artifacts import _send_file
    from ouroboros.tools.tool_context import ToolContext

    root, child, work, task, facts = _case(tmp_path, monkeypatch, direct=True)
    tid = task["id"]
    note, raw = work / "notes.txt", b"same bytes, independently published\n"
    note.write_bytes(raw)
    ctx = ToolContext(repo_dir=work, drive_root=child, budget_drive_root=str(root), task_id=tid, current_chat_id=1)
    assert _send_file(ctx, str(note)).startswith("OK")
    [sent] = ctx.pending_events
    name = sent["file_ref"]["path"]
    standalone = registered_task_artifact(root, tid, name)
    assert standalone["kind"] == "user_file"
    base = Path(standalone["path"]).parent

    # Snapshot of a newer attempt that completed first, as for late terminal copy-back. An earlier
    # send is already published, independent of which attempt's terminal result the host accepts.
    winner = {**task, "task_attempt": 2}
    other = copy_file_to_task_artifacts(SimpleNamespace(drive_root=root, task_id=tid), work / "report.txt")
    write_task_result(root, tid, "completed", **{**facts, "task_attempt": 2},
                      result="winner's answer", artifacts=[standalone, other], _terminal_observed=True)
    headless.finalize_task_artifacts(root, winner)
    saved = load_task_result(root, tid)
    pointer = headless.current_workspace_manifest(root, tid, saved)
    winner_manifest = pointer.read_bytes()
    assert json.loads(winner_manifest)["registered_outputs"][0]["name"] == other["name"]

    original, manifest = publish_capture(child, task)
    [member] = manifest["registered_outputs"]
    rel = f"registered_outputs/{name}"
    assert member["immutable"] and Path(member["path"]) == original / rel
    write_task_result(child, tid, "completed", result="late answer")
    merged = headless.copy_child_task_result(root, {**task, "drive_root": str(child)})
    assert (merged["task_attempt"], merged["result"]) == (2, "winner's answer")
    assert [(entry["task_attempt"], entry["status"]) for entry in merged["late_attempt_results"]] == [(1, "completed")]
    assert not (base / rel).exists(), "foreign reply adoption did not copy the old capture"
    settled = headless.retry_child_task_refs(root, child, tid)
    assert settled["child_ref_promotion"]["status"] == "complete"
    if missing:
        (original / rel).unlink()

    retired = settle_child_drive(root, tid, child, live=lambda _: False)
    with task_file_client(root) as http:
        url = f"/api/tasks/{tid}"
        detail = http.get(url).json()
        by_address = {row.get("relpath") or row["name"]: row for row in detail["artifacts"]}
        assert by_address[name]["kind"] == "user_file" and "capture_kind" not in by_address[name]
        opened = http.get(sent["download_url"])
        assert opened.status_code == 200 and opened.content == raw
        current = detail["workspace_capture"]["manifest"]
        assert current == pointer.relative_to(base).as_posix()
        opened = http.get(f"{url}/artifacts/{pointer.name}", params={"relpath": current})
        assert opened.status_code == 200 and opened.content == winner_manifest
        historical = http.get(f"{url}/artifacts/{name}", params={"relpath": rel})
        if missing:
            assert retired["status"] == "retained" and retired["reason"] == "artifact_source_missing", retired
            assert child.is_dir() and historical.status_code == 404
        else:
            assert retired["status"] == "removed" and not child.exists(), retired
            assert (by_address[rel]["kind"], by_address[rel]["capture_kind"]) == (
                "workspace_capture_history", "workspace_registered_output")
            assert historical.status_code == 200 and historical.content == raw


def test_retirement_adopt_first_keeps_the_callers_alias_reservation(tmp_path, monkeypatch):
    root, child, work, task, facts = _case(tmp_path, monkeypatch)
    tid = task["id"]
    alias = _link(root.with_name("caller-data-alias"), root)
    base, old = _reopen_fixed_capture(root, child, task, facts)
    row = load_task_result(root, tid)
    history = [{**item, "path": str(alias / Path(item["path"]).relative_to(root))} for item in row["artifacts"]]
    write_task_result(root, tid, "completed", result="", artifacts=history, artifact_status="missing")
    (base / "workspace.patch").unlink()  # even absent, the old address is not the child's slot
    (work / "report.txt").write_bytes(b"a different child's patch\n")
    original, _ = publish_capture(child, task)
    raw = (original / "workspace.patch").read_bytes()
    write_task_result(child, tid, "completed", result="child answer")
    retired = settle_child_drive(alias, tid, child, live=lambda _: False)
    assert retired["status"] == "removed" and not child.exists(), retired
    saved = load_task_result(root, tid)
    assert saved["result"] == "child answer"
    assert not (base / "workspace.patch").exists()
    assert (base / "workspace_patch.json").read_bytes() == old["workspace_patch.json"]
    [later] = [Path(item["path"]) for item in saved["artifacts"]
               if item.get("capture_kind") == "workspace_patch" and Path(item["path"]) != base / "workspace.patch"]
    assert later.read_bytes() == raw


@pytest.mark.parametrize("changed", [False, True, pytest.param("address", id="unbound-address")])
def test_boot_legacy_direct_registration_is_a_member_only_by_exact_manifest_claim(tmp_path, monkeypatch, changed):
    root, child, work, task, facts = _case(tmp_path, monkeypatch, direct=True)
    tid = task["id"]
    ctx = SimpleNamespace(drive_root=child, task_id=tid)
    output = copy_file_to_task_artifacts(ctx, work / "report.txt", kind="process_output")
    ordinary = work.with_name("unrelated.txt")
    separate_bytes = b"a separate process result"
    ordinary.write_bytes(separate_bytes)
    separate = copy_file_to_task_artifacts(ctx, ordinary, kind="process_output")
    # The worker's terminal writer puts the ordinary outputs in the result before the folder capture.
    write_task_result(child, tid, "completed", **facts, artifacts=[output, separate])
    claimed = (str(headless.task_artifacts_dir(child, "unrelated", create=False) / output["name"])
               if changed == "address" else output["path"])
    monkeypatch.setattr(workspace_file_outputs, "_held_outputs", lambda outputs, _: [
        {**row, "path": claimed} if row["name"] == output["name"] else row for row in outputs])
    actual = headless._directory_direct_artifacts

    def old_writer(*args, **kwargs):
        rows, manifest = actual(*args, **kwargs)
        return [row for row in rows if row["kind"] != "workspace_registered_output"], manifest

    monkeypatch.setattr(headless, "_directory_direct_artifacts", old_writer)
    original, manifest = publish_capture(child, task)
    assert [row["path"] for row in manifest["registered_outputs"]] == [claimed]
    write_task_result(child, tid, "completed", result="retained report")
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifact_status="pending",
                      artifacts=[output, separate])  # a prior publication of standalone files, not a finalized capture
    raw = Path(output["path"]).read_bytes()
    if changed is True:
        Path(output["path"]).write_bytes(b"x" * len(raw))
    backup = original / "workspace_patch.json"
    exact = {backup.name: backup.read_bytes(), output["name"]: raw, separate["name"]: separate_bytes}
    assert json.loads(exact[backup.name])["capture_kind"] == "directory_direct"
    monkeypatch.setattr(headless, "_directory_direct_artifacts", lambda *a, **kw: pytest.fail("recaptured directory"))
    report = recover_terminal_task_files(root, set())
    if changed:
        assert report["unresolved"] == [tid]
        assert load_task_result(root, tid)["artifact_status"] == "pending"
        return
    assert report["recovered"] == [tid], report
    row = load_task_result(root, tid)
    assert [item["name"] for item in row["artifacts"] if item["kind"] == "workspace_registered_output"] == [output["name"]]
    assert [(item["name"], item["sha256"]) for item in row["artifacts"] if item["kind"] == "process_output"] == [
        (separate["name"], separate["sha256"])]
    headless.retry_child_task_refs(root, child, tid)
    retired = settle_child_drive(root, tid, child, live=lambda _: False)
    assert retired["status"] == "removed", retired
    assert not child.exists()
    stored = load_task_result(root, tid)
    assert any(item["kind"] == "process_output" and item["name"] == separate["name"] for item in stored["artifacts"])
    _visible(root, tid, "workspace_patch.json", exact)


@pytest.mark.parametrize("corrupt", [False, True])
def test_legacy_direct_user_and_directory_outputs_survive_copyback_and_retirement(tmp_path, monkeypatch, corrupt):
    root, child, work, task, facts = _case(tmp_path, monkeypatch, direct=True)
    tid = task["id"]
    ctx = SimpleNamespace(drive_root=child, task_id=tid)
    user_file = copy_file_to_task_artifacts(ctx, work / "report.txt")
    folder = work / "results"
    folder.mkdir()
    (folder / "member.txt").write_bytes(b"an archived member")
    directory_outputs = copy_directory_to_task_artifacts(ctx, folder)
    separate = work.with_name("unrelated.txt")
    separate.write_bytes(b"an ordinary user file outside the workspace")
    unrelated = copy_file_to_task_artifacts(ctx, separate)
    registered = [user_file, *directory_outputs]
    assert {row["kind"] for row in registered} == {
        "user_file", "process_output_directory", "process_output_directory_manifest"}
    ordinary_rows = [*registered, unrelated]
    write_task_result(child, tid, "completed", **facts, artifacts=ordinary_rows)

    # 9b6b1d057767 put the registered store rows in the direct manifest, not a second set of held copies.
    writer = headless._directory_direct_artifacts

    def legacy_publication(*args, **kwargs):
        rows, manifest = writer(*args, **kwargs)
        return [row for row in rows if row["kind"] != "workspace_registered_output"], manifest

    monkeypatch.setattr(workspace_file_outputs, "_held_outputs", lambda rows, _: rows)
    monkeypatch.setattr(headless, "_directory_direct_artifacts", legacy_publication)
    original, manifest = publish_capture(child, task)
    assert manifest["apply_state"] == "already_applied"
    assert {row["path"] for row in manifest["registered_outputs"]} == {row["path"] for row in registered}
    write_task_result(child, tid, "completed", result="retained report")
    write_task_result(root, tid, "running", **facts, child_drive_root=str(child), artifact_status="pending",
                      artifacts=ordinary_rows)
    members = {row["name"]: row["sha256"] for row in registered}
    exact = {row["name"]: Path(row["path"]).read_bytes() for row in ordinary_rows}
    exact["workspace_patch.json"] = (original / "workspace_patch.json").read_bytes()
    if corrupt:
        Path(user_file["path"]).write_bytes(b"!" * user_file["size"])
    monkeypatch.setattr(headless, "_directory_direct_artifacts", lambda *a, **kw: pytest.fail("recaptured directory"))

    report = recover_terminal_task_files(root, set())
    copied = load_task_result(root, tid, strict=True)
    if corrupt:
        assert report["unresolved"] == [tid] and not report["recovered"]
        assert copied["artifact_status"] == "pending"
        assert not any(row["kind"] == "workspace_registered_output" for row in copied["artifacts"])
        return
    assert report["recovered"] == [tid], report
    assert copied["result"] == "retained report"

    def assert_publication(row):
        assert {item["name"]: item["sha256"] for item in row["artifacts"]
                if item["kind"] == "workspace_registered_output"} == members
        assert [(item["name"], item["sha256"]) for item in row["artifacts"] if item["kind"] == "user_file"] == [
            (unrelated["name"], unrelated["sha256"])]
        publication, view = _visible(root, tid, "workspace_patch.json", exact)
        assert set(publication["files"]) == {"workspace_patch.json", *members}
        assert set(view["verified_registered_paths"]) == set(members)
        assert view["apply_state"] == "already_applied" and not view["file_results_carried"]

    assert_publication(copied)
    headless.retry_child_task_refs(root, child, tid)
    base = headless.task_artifacts_dir(root, tid)
    (base / user_file["name"]).unlink()  # retirement must secure the original bytes again, by the same address
    retired = settle_child_drive(root, tid, child, live=lambda _: False)
    assert retired["status"] == "removed" and not child.exists(), retired
    assert not recover_terminal_task_files(root, set())["recovered"]
    assert_publication(load_task_result(root, tid, strict=True))
