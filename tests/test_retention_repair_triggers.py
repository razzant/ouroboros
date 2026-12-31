"""Immutable input custody and cheap retries of unchanged unavailable sources."""
import gzip
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import (
    artifacts, child_promotion_retry, headless, maintenance_jobs, observability, source_retention, task_custody,
)
from ouroboros.task_results import load_task_result, write_task_result
from tests._legacy_packs import as_an_earlier_body_wrote_it
from tests._store_shared import remove_store_tree, result_signature
from tests._source_store_helpers import delete_source


@pytest.mark.parametrize("count", [1, 26])
def test_persisted_input_contract_retains_exact_sources_after_gc(tmp_path, count):
    parent, task = tmp_path / "canonical", "input-contract"
    child = headless.prepare_task_drive(parent, task, "empty")
    inputs = []
    for index in range(count):
        path = tmp_path / f"input-{index}.txt"
        path.write_text(f"exact input {index}", encoding="utf-8")
        inputs.append(str(path))
    manifest = artifacts.stage_task_attachments(child, task, inputs)
    contract = artifacts.attachment_manifest_projection(child, task, manifest)
    write_task_result(child, task, "running", result="answer", task_contract=contract)
    write_task_result(parent, task, "running", child_drive_root=str(child))

    # An older persisted acceptance request (the retired task acceptance wrote these) names the
    # same contract; an old record still promotes whole, its captured bytes retained as written.
    raw = json.dumps({"request": {"surface": "task_acceptance", "task_id": task,
                                  "evidence": {"task_contract": contract}}}).encode("utf-8")
    captured = artifacts.store_actor_source_bytes(child, task, category="context_checkpoints",
        source_id="acceptance", data=raw, extension="json")
    write_task_result(child, task, "completed", result="answer", artifact_status="ready", task_contract=contract,
                      review_evidence={"source_refs": [captured]})
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    result = headless.retry_child_task_refs(parent, child, task)
    assert result["child_ref_promotion"]["status"] == "complete"
    assert not result["child_ref_promotion"]["unavailable_refs"]
    assert artifacts.read_actor_source_bytes(parent, task, captured) == raw
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    assert artifacts.read_actor_source_bytes(parent, task, captured) == raw
    rows = artifacts.resolve_attachment_manifest(parent, task, result["task_contract"])
    assert len(rows) == count
    for row in rows:
        artifacts.stream_artifact_file(Path(row["abs_path"]), expected=row)
        assert Path(row["abs_path"]).read_text(encoding="utf-8").startswith("exact input ")


def _inventory(tmp_path, fault="missing", *, task="inventory-repair"):
    parent = tmp_path / "canonical"
    child = headless.prepare_task_drive(parent, task, "empty")
    for index in range(3):
        observability.persist_call(child, task_id=task, call_id=f"healthy-{index}", call_type="tool_call",
                                   payload={"tool": "read_file", "result": f"exact {index}"})
    call = observability.persist_call(child, task_id=task, call_id="broken", call_type="tool_call",
                                      payload={"tool": "read_file", "result": "repairable original"})
    as_an_earlier_body_wrote_it(child)
    manifest = json.loads(Path(call["manifest_ref"]["path"]).read_text(encoding="utf-8"))
    blob = Path(manifest["full_payload_ref"]["path"])
    exact = blob.read_bytes()
    if fault == "missing":
        blob.unlink()
    elif fault == "corrupt":
        blob.write_bytes(gzip.compress(b'{"different": "captured bytes"}'))
    elif fault == "gzip_corrupt":
        blob.write_bytes(b"not a gzip stream")
    elif fault == "gzip_deflate":
        blob.write_bytes(_invalid_deflate(exact))
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    return parent, child, task, blob, exact


def _observe(monkeypatch):
    from ouroboros import utils

    counts = {"reads": 0, "writes": 0, "events": 0}
    read, write, append = source_retention.RetentionWalk._read_source, observability.write_call_manifest, utils.append_jsonl
    def read_source(self, node):
        counts["reads"] += 1
        return read(self, node)
    def write_manifest(*args, **kwargs):
        counts["writes"] += 1
        return write(*args, **kwargs)
    def append_event(path, row, **kwargs):
        if row.get("type") == "history_retention":
            counts["events"] += 1
        return append(path, row, **kwargs)
    monkeypatch.setattr(source_retention.RetentionWalk, "_read_source", read_source)
    monkeypatch.setattr(observability, "write_call_manifest", write_manifest)
    monkeypatch.setattr(utils, "append_jsonl", append_event)
    return counts


@pytest.mark.parametrize("fault", ["missing", "corrupt", "gzip_deflate"])
def test_unchanged_missing_inventory_waits_for_real_repair_without_rewalk_or_gc(tmp_path, monkeypatch, fault):
    parent, child, task, blob, exact = _inventory(tmp_path, fault)
    counts = _observe(monkeypatch)
    assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
    state = load_task_result(parent, task)["child_ref_promotion"]
    assert state["call_inventory_preserved"] is False
    assert state["pending_refs"][-1]["reason"] == "call_inventory_unavailable"
    assert state["unavailable_refs"][0]["reason"] == {
        "missing": "source_missing", "corrupt": "digest_mismatch",
        "gzip_corrupt": "source_unreadable", "gzip_deflate": "source_unreadable"}[fault]
    if fault == "gzip_deflate":
        assert state["unavailable_refs"][0]["source_error_type"] == "zlib.error"
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "retained"
    first = dict(counts)
    calls = child / "observability/calls" / task
    revision = calls.stat().st_mtime_ns
    projections = {path: (path.stat().st_ino, path.stat().st_mtime_ns)
                   for path in (parent / "observability/calls" / task).glob("*.json")}
    report = observability.retry_pending_child_ref_promotions(parent)
    assert report["unchanged"] == [task] and not report["retried"]
    assert counts == first
    assert all((path.stat().st_ino, path.stat().st_mtime_ns) == fact for path, fact in projections.items())
    blob.write_bytes(exact)  # Repair a leaf without changing the call inventory.
    assert calls.stat().st_mtime_ns == revision
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert counts["reads"] > first["reads"] and counts["events"] == first["events"] + 1
    assert all((path.stat().st_ino, path.stat().st_mtime_ns) == fact for path, fact in projections.items())
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    observability.retry_pending_child_ref_promotions(parent)
    assert task not in (maintenance_jobs.job(parent, source_retention.MEMO_JOB) or {}).get("observed", {})


def _view(turn):
    return {"messages": [{"role": "system", "content": "SYSTEM " * 400}, {"role": "user", "content": f"turn {turn}"}],
            "tools": [{"type": "function", "function": {"name": f"tool_{n}", "parameters": {"type": "object"}}}
                      for n in range(3)]}


def _calls(child, task, layout):
    """Two request views and a tool call, whose bodies the child holds in its call container, as loose files an
    earlier body wrote, or both (the second view's skeleton in the container, the parts it shares loose)."""
    payloads = {"view-1": _view(1), "tool": {"tool": "read_file", "result": "exact tool bytes"}, "view-2": _view(2)}
    for call_id, payload in payloads.items():
        observability.persist_call(child, task_id=task, call_id=call_id,
                                   call_type="tool_call" if call_id == "tool" else "llm_request", payload=payload)
        if layout == "loose" and call_id == "view-2" or layout == "mixed" and call_id == "tool":
            as_an_earlier_body_wrote_it(child)
    return payloads


def _parent_reads_every_body(parent, task, payloads):
    for call_id, payload in payloads.items():
        manifest = json.loads((parent / "observability/calls" / task / f"{call_id}.json").read_text(encoding="utf-8"))
        assert observability.read_blob_ref(parent, manifest["full_payload_ref"]) == payload, call_id


def test_a_carried_file_that_went_is_copied_again_or_lost_never_owed(tmp_path):
    """The child still has its copy of a file that was carried and is gone: it stands there again, its row whole. One that
    stood on the canonical side alone no walk of the child's folder brings back: the row says so, the member leaves the
    set, and its folder goes. A later walk looks at it again, so a file put back by hand reads as itself."""
    from ouroboros.obligations import members

    parent, task = tmp_path / "canonical", "cleaned-by-hand"
    child = headless.prepare_task_drive(parent, task, "empty")
    source = child / "report.txt"
    source.write_text("the answer's file", encoding="utf-8")
    record = artifacts.copy_file_to_task_artifacts(SimpleNamespace(drive_root=child, task_id=task), source)
    write_task_result(child, task, "completed", result="answer", artifact_status="ready", artifacts=[record])
    write_task_result(parent, task, "running", headless_child_drive_root=str(child))
    copied = headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    carried = Path(copied["artifacts"][0]["path"])
    capture = carried.parent / "captures" / ("0" * 32) / "workspace_patch.json"
    content = b"{}\n"
    write_task_result(parent, task, "completed", artifacts=[*copied["artifacts"], {
        "kind": "workspace_patch_manifest", "name": capture.name, "path": str(capture), "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest()}])
    carried.unlink()

    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    row = load_task_result(parent, task)
    assert carried.read_text(encoding="utf-8") == "the answer's file"
    assert [item.get("copy_status") for item in row["artifacts"]] == [None, "failed"]
    assert [fact["path"] for fact in row["child_ref_promotion"]["unavailable_refs"]] == [str(capture)]
    assert task not in members(parent, "promotions")

    capture.parent.mkdir(parents=True)
    capture.write_bytes(content)
    owed = {**row["child_ref_promotion"], "status": "incomplete", "pending_refs": [{"kind": "call_inventory"}]}
    write_task_result(parent, task, "completed", child_ref_promotion=owed)
    healed = headless.retry_child_task_refs(parent, child, task)
    assert not any("copy_status" in item for item in healed["artifacts"])
    assert not healed["child_ref_promotion"]["unavailable_refs"]
    gone = headless.prune_headless_task_drives(parent, retention_days=1, now=4_000_000_000, live=lambda _task: False)
    assert [item["task_id"] for item in gone["pruned"]] == [task], gone


@pytest.mark.parametrize("why", ["other bytes", "linked folder", "linked inside"])
def test_only_the_very_file_that_was_carried_comes_back(tmp_path, why):
    """The row names the bytes that were carried. What else stands at that name in the child's folder, or is reached there
    through a link, is not that file: it is lost, and the child's own stays for the removal of its folder to publish."""
    parent, task = tmp_path / "canonical", "changed-since"
    child = headless.prepare_task_drive(parent, task, "empty")
    source = child / "report.txt"
    source.write_text("the answer's file", encoding="utf-8")
    record = artifacts.copy_file_to_task_artifacts(SimpleNamespace(drive_root=child, task_id=task), source)
    write_task_result(child, task, "completed", result="answer", artifact_status="ready", artifacts=[record])
    write_task_result(parent, task, "running", headless_child_drive_root=str(child))
    copied = headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    carried, own = Path(copied["artifacts"][0]["path"]), Path(record["path"])
    carried.unlink()
    if why == "other bytes":
        own.write_text("a later draft", encoding="utf-8")
    else:
        folder = own.parent.rename((child if why == "linked inside" else tmp_path) / "elsewhere")
        own.parent.symlink_to(folder, target_is_directory=True)

    observability.retry_pending_child_ref_promotions(parent)
    row = load_task_result(parent, task)
    assert not carried.exists() and row["artifacts"][0]["copy_status"] == "failed"
    assert row["artifacts"][0]["sha256"] == copied["artifacts"][0]["sha256"]
    assert str(carried) in {fact["path"] for fact in row["child_ref_promotion"]["unavailable_refs"]}


@pytest.mark.parametrize("failure, lost", [
    (FileNotFoundError(2, "gone"), True), (OSError("payload_release_pending"), False), (PermissionError(13, "denied"), False)])
def test_only_a_file_that_is_gone_is_lost_every_other_failure_stays_owed(tmp_path, failure, lost):
    from ouroboros.history_retention import record_failed_copy

    canonical = tmp_path / "report.txt"
    for stands in (False, True):
        if stands:
            canonical.write_text("here", encoding="utf-8")
        promotion = {"pending_refs": [], "unavailable_refs": []}
        record_failed_copy(promotion, {"copy_error": "why"}, failure, source=canonical, dest=canonical, canonical=canonical, mismatch=False)
        kept = "unavailable_refs" if lost and not stands else "pending_refs"
        assert {key for key, facts in promotion.items() if facts} == {kept}


def test_a_lost_file_is_remembered_beside_another_refusal_until_it_returns(tmp_path):
    parent, _child, task, _blob, _exact = _inventory(tmp_path, "missing")
    capture = parent / "task_results" / "artifacts" / task / "captures" / ("0" * 32) / "workspace_patch.json"
    content = b"{}\n"
    write_task_result(parent, task, "completed", artifacts=[{
        "kind": "workspace_patch_manifest", "name": capture.name, "path": str(capture), "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest()}])
    assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task], "no second walk for either"
    capture.parent.mkdir(parents=True)
    capture.write_bytes(content)
    assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
    assert "copy_status" not in load_task_result(parent, task)["artifacts"][0]


def test_a_run_takes_untried_helpers_first_the_shortest_history_ahead(tmp_path, monkeypatch):
    """Every restart cuts a run and the next begins anew: by id, or behind one long history, the rest would never come."""
    parent = tmp_path / "canonical"
    for task, calls in (("a-long", 3), ("b-tried", 0), ("c-shorter", 2), ("d-shortest", 1)):
        child = headless.prepare_task_drive(parent, task, "empty")
        for number in range(calls):
            observability.persist_call(child, task_id=task, call_id=f"call-{number}", call_type="tool_call", payload={"n": number})
        write_task_result(child, task, "completed", result="answer", artifact_status="ready")
        headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    maintenance_jobs.record(parent, source_retention.MEMO_JOB, logged={"b-tried": "an earlier run's fact"})
    met, real = [], child_promotion_retry._retry_pending_child_ref_promotion
    monkeypatch.setattr(child_promotion_retry, "_retry_pending_child_ref_promotion",
                        lambda parent_, child_, task_id, result, **kw: met.append(task_id) or real(parent_, child_, task_id, result, **kw))
    cut = observability.retry_pending_child_ref_promotions(parent, stop=lambda: "c-shorter" in met)
    assert met == ["d-shortest", "c-shorter"] and cut["completed"] == ["d-shortest"], cut
    whole = observability.retry_pending_child_ref_promotions(parent)
    assert met[2:] == whole["completed"] == ["c-shorter", "a-long", "b-tried"]


def test_a_carried_manifest_is_written_once_and_published_by_one_rename(tmp_path, monkeypatch):
    from ouroboros import utils

    def second_rename(*_args, **_kwargs):
        raise AssertionError("the staged manifest replaced nothing")

    monkeypatch.setattr(utils, "replace_atomic", second_rename)
    published = observability.write_call_manifest(tmp_path, task_id="task", call_id="call", manifest={"call_type": "tool_call"},
                                                  create_only=True)
    path = Path(published["path"])
    assert json.loads(path.read_text(encoding="utf-8"))["call_id"] == "call" and path.read_bytes().endswith(b"}\n")
    assert [entry.name for entry in path.parent.iterdir()] == ["call.json"]
    if observability.posix_private_modes_supported():
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("layout", ["container", "loose", "mixed"])
def test_a_childs_call_bodies_reach_the_parent_from_its_call_container_loose_files_or_both(tmp_path, layout):
    from ouroboros import task_source_store as tss

    parent, task = tmp_path / "canonical", f"promoted-{layout}"
    child = headless.prepare_task_drive(parent, task, "empty")
    payloads = _calls(child, task, layout)
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    report = observability.retry_pending_child_ref_promotions(parent)  # the history walk runs off the copy
    assert report["completed"] == [task], (report, load_task_result(parent, task)["child_ref_promotion"])
    held = {row["path"] for row in tss.list_sources(parent, task, category=tss.OBSERVABILITY_BLOB_CATEGORY,
                                                     container_path=tss.call_container_path(parent, task))}
    rows = {name for name in held if not name.endswith(".txt")}
    assert held - rows and not list((parent / "observability/blobs").glob("*.txt.gz")), "the cards' versions are rows"
    if layout == "container":
        loose = {path.name for path in (parent / "observability/blobs").glob("*.gz")}
        assert rows and not {f"{name}.gz" for name in rows} & loose, "rows of the parent's call container, no file"
        assert any(name.endswith(".json.shared") for name in rows), "a view promoted as a skeleton stays one"
    elif layout == "loose":
        assert not rows, "a child an earlier body wrote is promoted as loose files, as before"
    else:
        assert rows and any((parent / "observability/blobs").glob("*.gz"))
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    _parent_reads_every_body(parent, task, payloads)


def test_a_historys_card_versions_are_rows_of_one_transaction_and_outlive_the_child(tmp_path, monkeypatch):
    from ouroboros import task_source_store as tss

    parent, task = tmp_path / "canonical", "batched-versions"
    child = headless.prepare_task_drive(parent, task, "empty")
    refs = [observability.persist_call(child, task_id=task, call_id=f"call-{index}", call_type="tool_call",
                                       payload={"result": f"exact {index}"})["manifest_ref"] for index in range(5)]
    exact = {ref["sha256"]: Path(ref["path"]).read_bytes() for ref in refs}
    batches, put = [], tss.put_sources

    def counted(root, owner, rows, **kwargs):
        if root == parent and (versions := [row["path"] for row in rows if row["path"].endswith(".txt")]):
            batches.append(versions)
        return put(root, owner, rows, **kwargs)

    monkeypatch.setattr(tss, "put_sources", counted)
    _, state = observability.promote_child_task_refs(parent, child, task, {})
    assert state["status"] == "complete", state
    assert [sorted(batch) for batch in batches] == [sorted(f"{digest}.txt" for digest in exact)], "one commit, not one a card"
    # The history grows and is promoted again: what now stands at a card's address is a version before it is displaced.
    projection = observability.call_manifest_path(parent, task, "call-0")
    displaced = projection.read_bytes()
    observability.update_call_manifest_metadata(child, task_id=task, call_id="call-0", metadata={"later": "fact"})
    _, state = observability.promote_child_task_refs(parent, child, task, {})
    assert state["status"] == "complete" and len(batches) == 2, (state, batches)
    assert json.loads(projection.read_bytes())["later"] == "fact"
    exact[hashlib.sha256(displaced).hexdigest()] = displaced
    remove_store_tree(child)
    assert not list((parent / "observability" / "blobs").glob("*.txt.gz"))
    for digest, raw in exact.items():
        ref = {"path": str(observability.call_manifest_path(parent, task, json.loads(raw)["call_id"])), "sha256": digest,
               "call_id": json.loads(raw)["call_id"]}
        assert observability.read_call_manifest_ref(parent, ref, task_id=task, with_raw=True)[0] == raw


def test_a_card_is_not_displaced_while_its_version_does_not_read_back(tmp_path):
    import contextlib
    import sqlite3

    from ouroboros import task_source_store as tss

    parent, task = tmp_path / "canonical", "damaged-version"
    child = headless.prepare_task_drive(parent, task, "empty")
    observability.persist_call(child, task_id=task, call_id="call", call_type="tool_call", payload={"result": "exact"})
    assert observability.promote_child_task_refs(parent, child, task, {})[1]["status"] == "complete"
    projection = observability.call_manifest_path(parent, task, "call")
    standing = projection.read_bytes()
    row = observability.call_body_name(observability.write_blob_bytes(parent, standing, kind="txt", task_id=task)["sha256"], "txt")
    with contextlib.closing(sqlite3.connect(tss.call_container_path(parent, task))) as conn, conn:
        conn.execute("UPDATE piece SET payload = x'00' WHERE sha256 IN (SELECT piece_sha FROM span WHERE rel_path = ?)", (row,))
    observability.update_call_manifest_metadata(child, task_id=task, call_id="call", metadata={"later": "fact"})
    _, state = observability.promote_child_task_refs(parent, child, task, {})
    assert state["status"] == "incomplete" and state["pending_refs"], state
    assert projection.read_bytes() == standing, "its only good copy stays where it is"


@pytest.mark.skipif(os.name == "nt", reason="a link asks for a privilege there")
@pytest.mark.parametrize("linked", [".", "..", "../.."])
def test_what_a_link_at_the_destination_leads_to_is_never_kept_as_a_version(tmp_path, linked):
    """In the parent the card's file, its task's folder or every task's leads elsewhere."""
    from ouroboros.evidence_packs import blob_bytes
    from ouroboros.source_retention import manifest_version_ref

    parent, task, bytes_there = tmp_path / "canonical", "linked-destination", b"another place's bytes"
    child = headless.prepare_task_drive(parent, task, "empty")
    observability.persist_call(child, task_id=task, call_id="call", call_type="tool_call", payload={"result": "exact"})
    place = observability.call_manifest_path(parent, task, "call")
    there = tmp_path / "elsewhere" / place.relative_to(parent)
    there.parent.mkdir(parents=True)
    there.write_bytes(bytes_there)
    link, target = (Path(os.path.normpath(path / linked)) for path in (place, there))
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    assert observability.promote_child_task_refs(parent, child, task, {})[1]["status"] != "complete"
    with pytest.raises(FileNotFoundError):
        blob_bytes(parent, manifest_version_ref(parent, hashlib.sha256(bytes_there).hexdigest()), expected_kind="txt", task_id=task)
    assert there.read_bytes() == bytes_there


@pytest.mark.parametrize("backing", ["container", "loose", "pack", "unindexed-pack"])
def test_promotion_copies_the_body_that_verified_rather_than_its_damaged_namesake(tmp_path, monkeypatch, backing):
    from ouroboros import task_source_store as tss
    from tests import _legacy_packs as legacy
    from tests._packed_read_probe import release_pack_readers

    parent, task = tmp_path / "canonical", "verified-origin"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"tool": "read_file", "result": "the exact body Ω"}
    ref = observability.persist_call(child, task_id=task, call_id="call", call_type="tool_call",
                                     payload=payload)["redacted_projection_ref"]
    exact = observability.read_blob_ref(child, ref, raw_bytes=True)
    loose = Path(ref["path"])
    loose.parent.mkdir(parents=True, exist_ok=True)
    damaged = b'{"another": "body"}'
    if backing in {"pack", "unindexed-pack"}:
        assert ref["task_id"] == task
        legacy.as_an_earlier_body_wrote_it(child)
        pack, sidecar = legacy.write_pack(child, task, 1, [legacy.member(exact)])
        if backing == "pack":
            legacy.index(child, pack, sidecar)
    where = tss.call_container_path(child, task)
    if backing == "loose":
        tss.put_sources(child, task, [{"path": observability.call_body_name(ref["sha256"], "json"),
                                       "data": damaged, "category": tss.OBSERVABILITY_BLOB_CATEGORY, "source_id": ""}],
                        container_path=where)
    loose.write_bytes(gzip.compress(exact if backing == "loose" else damaged))

    promoted = {"timeout_repeat": {"first": ref}}
    write_task_result(child, task, "completed", result="answer", artifact_status="ready", trace_refs=promoted)
    reading, reads, readback = False, [], []
    real_read = source_retention.RetentionWalk._read_source

    def read(walk, node):
        nonlocal reading
        reading = node["ref"].get("sha256") == ref["sha256"]
        try:
            if reading:
                reads.append(node["carrier"])
            return real_read(walk, node)
        finally:
            reading = False

    store, promote = observability._store_bodies, source_retention.RetentionWalk._blob

    def stored(root, task_id, bodies, **kwargs):
        nonlocal reading
        result = store(root, task_id, bodies, **kwargs)
        if root == parent and observability.call_body_name(ref["sha256"], "json") in bodies:
            readback.append(True)
            reading = True  # include the read-back in the invariant, not the initial parent lookup
        return result

    def promote_and_reset(walk, node, data):
        nonlocal reading
        try:
            return promote(walk, node, data)
        finally:
            reading = False

    def reject_lookup(operation):
        def check(path, *args, **kwargs):
            if reading and any(Path(path).is_relative_to(root / "observability" / "blobs") for root in (parent, child)):
                pytest.fail(f"successful child-container read touched a legacy path: {path}")
            return operation(path, *args, **kwargs)
        return check

    with monkeypatch.context() as observe:
        if backing == "container":
            observe.setattr(source_retention.RetentionWalk, "_read_source", read)
            observe.setattr(source_retention.RetentionWalk, "_blob", promote_and_reset)
            observe.setattr(observability, "_store_bodies", stored)
            for op in ("exists", "is_file", "stat", "lstat", "resolve", "open"):
                observe.setattr(Path, op, reject_lookup(getattr(Path, op)))
            observe.setattr(gzip, "open", reject_lookup(gzip.open))
        headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
        report = observability.retry_pending_child_ref_promotions(parent)
    assert report["completed"] == [task], load_task_result(parent, task)["child_ref_promotion"]
    result = load_task_result(parent, task)["trace_refs"]["timeout_repeat"]["first"]
    canonical = Path(result["path"])
    assert canonical.parent == parent / "observability" / "blobs"
    if backing != "loose":
        if backing == "container":
            assert reads and readback, "the observed source read and destination write must actually have run"
        assert result["compressed_size"] == 0 and not canonical.exists()
        assert observability.container_blob_bytes(parent, result) == exact
    else:
        assert observability.container_blob_bytes(parent, result) is None
        assert result["compressed_size"] == canonical.stat().st_size
        assert gzip.decompress(canonical.read_bytes()) == exact
    if backing in {"pack", "unindexed-pack"}:
        assert result["task_id"] == task
        with pytest.raises(FileNotFoundError):
            observability.read_blob_ref(parent, {**result, "task_id": ""})
        assert release_pack_readers(child) == 1  # permit the child directory move on Windows
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    assert observability.read_blob_ref(parent, {**result, "path": ""}, raw_bytes=True) == exact
    assert observability.read_call_payload(parent, task_id=task, call_id="call")[1] == payload


@pytest.mark.parametrize("case", ["tagged-whole", "tagged-response", "legacy-own-response", "legacy-row", "manifest-part"])
def test_retention_preserves_whole_fallback_without_publishing_scoped_legacy_or_archive_parts(tmp_path, monkeypatch, case):
    import errno

    from ouroboros import evidence_packs as packs, task_source_store as tss
    from tests import _legacy_packs as legacy
    from tests._packed_read_probe import count_packed_reads, release_pack_readers

    parent, task = tmp_path / "canonical", "scope-of-fallback"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"content": "the exact body or message part"}
    raw = observability._json_bytes(payload)
    evidence = legacy.member(raw)
    name = observability.call_body_name(evidence["sha256"], "json")
    response = case.endswith("response")
    fallback = case.startswith("tagged-")
    pack = None
    if case == "legacy-row":
        observability.write_blob(child, payload, task_id=task)
    else:
        # An answering index without this entry distinguishes a taskless miss from an unknown placement.
        legacy.index(child, *legacy.write_pack(child, "earlier", 1, [legacy.member(b"{}")]))
        pack, _ = legacy.write_pack(child, task, 1, [evidence])
    tag = "" if case.startswith("legacy-") else task
    ref = observability._blob_ref(child, evidence["sha256"], "json", len(raw), tag)
    bare = {**ref, "task_id": "", "path": ""}
    with pytest.raises(FileNotFoundError):
        packs.blob_bytes(child, bare)

    manifest = None
    if case == "manifest-part":
        # An exact whole can already answer: the manifest's declared part must survive independently.
        body = observability.write_blob(child, {"messages": [payload]}, task_id=task)
        declared = {key: ref[key] for key in ("sha256", "kind", "size", "encoding", "task_id")}
        manifest = observability.write_call_manifest(child, task_id=task, call_id="view", manifest={
            "call_type": "llm_request", "full_payload_ref": body, "shared_parts": [declared],
        })
        trace = {}
    else:
        trace = {"response": ref, "llm_call_refs": [{"response_ref": ref}]} if response else {
            "timeout_repeat": {"first": ref},
        }
    write_task_result(child, task, "completed", result="answer", artifact_status="ready", trace_refs=trace)
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    attempts, put = [], tss.put_sources

    def refuse(where, owner, rows, **kwargs):
        if where == parent and any(row["path"] == name for row in rows):
            attempts.append(owner)
            raise OSError(errno.ENOSPC, "fixture: call container refused the body")
        return put(where, owner, rows, **kwargs)

    with monkeypatch.context() as denied:
        denied.setattr(tss, "put_sources", refuse)
        packed_reads = count_packed_reads(denied)
        report = observability.retry_pending_child_ref_promotions(parent)
    assert attempts == [task]
    if pack is not None:
        assert packed_reads[(pack.name, 0)] == 1, packed_reads

    canonical = parent / "observability" / "blobs" / f"{name}.gz"
    kept = load_task_result(parent, task)
    state = kept["child_ref_promotion"]
    assert not state["unavailable_refs"], state
    if fallback:
        assert report["completed"] == [task] and state["status"] == "complete" and not state["pending_refs"], state
        assert gzip.decompress(canonical.read_bytes()) == raw
    else:
        assert report["pending"] == [task] and state["status"] == "incomplete", state
        assert any(row.get("sha256") == ref["sha256"] and "call container refused the body" in row["reason"]
                   for row in state["pending_refs"]), state
        if manifest is None:
            assert kept["trace_refs"] == trace
        assert not canonical.exists()
        with pytest.raises(FileNotFoundError):
            packs.blob_bytes(parent, bare)
        settled = task_custody.settle_child_drive(parent, task, child, live=lambda _: False)
        assert (settled["status"], settled["reason"]) == ("retained", "child_refs_pending"), settled
        assert child.exists()
        assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
        kept = load_task_result(parent, task)

    release_pack_readers(child)
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    if manifest is not None:
        saved = observability.read_call_manifest_ref(parent, manifest, task_id=task)
        promoted, = saved["shared_parts"]
        assert promoted == declared
        assert observability.read_call_payload(parent, task_id=task, call_id="view")[1]["messages"] == [payload]
    elif response:
        promoted = kept["trace_refs"]["response"]
        assert kept["trace_refs"]["llm_call_refs"][0]["response_ref"] == promoted
    else:
        promoted = kept["trace_refs"]["timeout_repeat"]["first"]
    assert promoted["task_id"] == task and promoted["sha256"] == ref["sha256"]
    assert observability.read_blob_ref(parent, promoted, raw_bytes=True) == raw
    assert observability.read_blob_ref(parent, ref, task_id=task, raw_bytes=True) == raw
    if fallback:
        assert promoted["compressed_size"] == canonical.stat().st_size > 0
        assert observability.container_blob_bytes(parent, promoted) is None
    else:
        assert observability.container_blob_bytes(parent, promoted) == raw and not canonical.exists()
        with pytest.raises(FileNotFoundError):
            packs.blob_bytes(parent, bare)


@pytest.mark.parametrize("case", ["indexed", "index-row-withdrawn", "stop-after-proof"])
def test_tagged_manifest_part_uses_loose_after_private_write_refusal_only_on_fresh_child_index_proof(
    tmp_path, monkeypatch, case,
):
    import errno

    from ouroboros import evidence_packs as packs, store_access, task_source_store as tss
    from tests import _legacy_packs as legacy
    from tests._packed_read_probe import count_packed_reads, release_pack_readers

    parent, task = tmp_path / "canonical", "shared-child-pack"
    child = headless.prepare_task_drive(parent, task, "empty")
    exact = observability._json_bytes({"content": "one packed declared part"})
    member = legacy.member(exact)
    part = {"sha256": member["sha256"], "kind": "json", "size": len(exact), "task_id": task, "encoding": "gzip"}
    name = observability.call_body_name(part["sha256"], "json")
    pack, sidecar = legacy.write_pack(child, task, 1, [member])
    legacy.index(child, pack, sidecar)  # same member is selected by own-sidecar and by taskless index
    manifest = observability.write_call_manifest(child, task_id=task, call_id="view", manifest={
        "call_type": "llm_request", "shared_parts": [part],
        "full_payload_ref": observability.write_blob(child, {"existing": "independent whole"}, task_id=task),
    })
    bare = {**part, "task_id": ""}
    destination = parent / "observability" / "blobs" / f"{name}.gz"
    assert not (child / "observability" / "blobs" / destination.name).exists()
    attempts, probes, proofs = [], [], []
    put, placements, read_taskless = tss.put_sources, packs._placements, source_retention.read_taskless_blob

    def refuse(root, owner, rows, **kwargs):
        if root == parent and any(row["path"] == name for row in rows):
            attempts.append(owner)
            if case == "index-row-withdrawn":
                with packs.open_index(child, write=True) as conn:
                    conn.execute("DELETE FROM members WHERE sha256 = ?", (part["sha256"],))
            raise OSError(errno.ENOSPC, "fixture: destination refused private part")
        return put(root, owner, rows, **kwargs)

    def locate(root, **kwargs):
        if root == child and kwargs.get("sha256") == part["sha256"] and kwargs.get("seek"):
            assert attempts == [task], "do not probe the index for taskless reach before a private write fails"
            assert not kwargs.get("task_id") and store_access.bounded_wait(30) == 0
            probes.append(root)
        return placements(root, **kwargs)

    def prove(*args, **kwargs):
        result = read_taskless(*args, **kwargs)
        if result is not None and args[0] == child and args[2].get("sha256") == part["sha256"]:
            assert result[0] == exact and result[1][3]
            proofs.append(result[1][0])
        return result

    with monkeypatch.context() as fault:
        fault.setattr(tss, "put_sources", refuse)
        fault.setattr(packs, "_placements", locate)
        fault.setattr(source_retention, "read_taskless_blob", prove)
        reads = count_packed_reads(fault)
        try:
            with task_custody.publication_fence(lambda: case == "stop-after-proof" and bool(proofs)):
                if case == "stop-after-proof":
                    with pytest.raises(task_custody.PublicationClosed):
                        observability.promote_child_task_refs(parent, child, task, {})
                else:
                    _, state = observability.promote_child_task_refs(parent, child, task, {})
            assert attempts == [task] and probes == [child]
            assert proofs == ([] if case == "index-row-withdrawn" else [child])
            assert reads[(pack.name, 0)] == 1, reads  # the selected member's same descriptor stamp avoids a second decode
        finally:
            release_pack_readers(child)

    if case == "indexed":
        assert state["status"] == "complete" and state["call_inventory_preserved"], state
        assert not state["pending_refs"] and not state["unavailable_refs"], state
        remove_store_tree(child)
        assert gzip.decompress(destination.read_bytes()) == packs.blob_bytes(parent, bare) == exact
        assert observability.read_call_manifest_ref(parent, manifest, task_id=task)["shared_parts"] == [part]
    else:
        assert child.exists() and not destination.exists()
        if case == "index-row-withdrawn":
            assert state["status"] == "incomplete" and not state["call_inventory_preserved"], state
            assert not state["unavailable_refs"] and any(
                row.get("sha256") == part["sha256"] and "fixture: destination refused private part" in row["reason"]
                for row in state["pending_refs"]
            ), state


@pytest.mark.parametrize("taskless", [False, True])
def test_legacy_shared_promotion_preserves_the_parts_read_scope(tmp_path, taskless):
    from ouroboros import evidence_packs as packs, task_source_store as tss

    parent, task = tmp_path / "canonical", "legacy-view"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"messages": [{"role": "user", "content": "Scope witness"}]}
    parts = {}
    ref = observability.write_shared_blob(child, payload, parts, task_id="" if taskless else task)
    part, = parts.values()
    exact = observability.read_blob_ref(child, ref, raw_bytes=True)
    if taskless:
        # A private duplicate in each root is insufficient evidence of taskless reach at the destination.
        raw_part = observability._json_bytes(payload["messages"][0])
        for root in (child, parent):
            assert observability.write_blob_bytes(root, raw_part, task_id=task)["sha256"] == part["sha256"]
        old = packs.shared_placement_path(parent, ref["sha256"])
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_bytes(packs.shared_placement_path(child, ref["sha256"]).read_bytes())
        manifest = observability.write_call_manifest(child, task_id=task, call_id="legacy", manifest={
            "call_type": "llm_request", "full_payload_ref": ref, "redacted_projection_ref": ref})
    else:
        # An old loose skeleton still uses the private child container for its separately stored part.
        name = observability.call_body_name(ref["sha256"], "json", shared=True)
        container = tss.call_container_path(child, task)
        skeleton = tss.get_source_bytes(child, task, name, container_path=container)
        path = packs.shared_placement_path(child, ref["sha256"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(skeleton))
        assert delete_source(child, task, name, container_path=container)

    fields, state = observability.promote_child_task_refs(parent, child, task,
                                                          {"trace_refs": {"timeout_repeat": {"first": ref}}})
    assert state["status"] == "complete", state
    result = fields["trace_refs"]["timeout_repeat"]["first"]
    remove_store_tree(child)
    assert observability.read_blob_ref(parent, {**result, "path": ""}, raw_bytes=True) == exact
    direct = {**part, "path": "", "task_id": ""}
    if taskless:
        assert not result.get("task_id")
        original = observability.read_call_manifest_ref(parent, manifest, task_id=task)["full_payload_ref"]
        assert original == ref and observability.read_blob_ref(parent, original, raw_bytes=True) == exact
        assert observability.read_blob_ref(parent, direct) == payload["messages"][0]
    else:
        with pytest.raises(FileNotFoundError):
            observability.read_blob_ref(parent, direct)
        assert observability.read_blob_ref(parent, {**direct, "task_id": task}) == payload["messages"][0]


@pytest.mark.parametrize("duplicate_at", ["child", "parent", "none"])
@pytest.mark.parametrize("legacy_layout", ["whole", "shared"])
def test_private_container_duplicate_preserves_the_exact_legacy_manifest_scope(tmp_path, duplicate_at, legacy_layout):
    parent, task = tmp_path / "canonical", "old-manifest"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"messages": [{"role": "user", "content": "exact legacy body"}]}
    ref = (observability.write_shared_blob(child, payload, {}) if legacy_layout == "shared"
           else observability.write_blob(child, payload))
    manifest = observability.write_call_manifest(child, task_id=task, call_id="old", manifest={
        "call_type": "llm_request", "full_payload_ref": ref, "redacted_projection_ref": ref})
    before, _ = observability.read_call_manifest_ref(child, manifest, task_id=task, with_raw=True)
    exact = observability.read_blob_ref(child, ref, raw_bytes=True)
    native = None
    if duplicate_at == "parent":  # a native manifest at the same call slot must not be overwritten
        native = observability.persist_call(parent, task_id=task, call_id="old", call_type="tool_call",
                                            payload={"result": "different native call"})["manifest_ref"]
    if duplicate_at != "none":
        root = child if duplicate_at == "child" else parent
        private = (observability.write_blob(root, payload, task_id=task) if legacy_layout == "shared"
                   else observability.write_shared_blob(root, payload, {}, task_id=task))
        assert observability.container_blob_bytes(root, private) == exact
        assert private["sha256"] == ref["sha256"] and "task_id" not in ref

    fields, state = observability.promote_child_task_refs(parent, child, task,
        {"trace_refs": {"timeout_repeat": {"first": ref}}})
    assert state["status"] == "complete", state
    remove_store_tree(child)
    actual, original = observability.read_call_manifest_ref(parent, manifest, task_id=task, with_raw=True)
    assert actual == before and original["full_payload_ref"] == ref
    rewritten = fields["trace_refs"]["timeout_repeat"]["first"]
    for carried in (original["full_payload_ref"], original["redacted_projection_ref"], rewritten):
        assert "task_id" not in carried
        assert observability.read_blob_ref(parent, carried, raw_bytes=True) == exact
    if native is not None:
        live, body, _ = observability.read_call_payload(parent, task_id=task, call_id="old")
        assert live["call_type"] == "tool_call" and body["result"] == "different native call"
        assert observability.read_call_manifest_ref(parent, native, task_id=task) == live


def test_own_pack_proof_does_not_replace_the_indexed_legacy_copy(tmp_path):
    from ouroboros import evidence_packs as packs
    from tests import _legacy_packs as legacy
    from tests._packed_read_probe import release_pack_readers

    parent, task = tmp_path / "canonical", "old-packed"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"result": "old indexed bytes"}
    ref = observability.write_blob(child, payload)
    private = observability.write_blob(child, {"result": "private row alongside the archive"}, task_id=task)
    given_private = {**private, "task_id": ""}
    exact = observability.read_blob_ref(child, ref, raw_bytes=True)
    manifest = observability.write_call_manifest(child, task_id=task, call_id="old", manifest={
        "call_type": "tool_call", "full_payload_ref": ref, "redacted_projection_ref": ref})
    legacy.index(parent, *legacy.write_pack(parent, "unrelated", 1, [legacy.member(b"{}")]))
    legacy.write_pack(parent, task, 1, [legacy.member(exact)])  # only a named lookup sees the parent's copy
    legacy.index(child, *legacy.write_pack(child, "earlier", 1, [legacy.member(exact)]))
    Path(ref["path"]).unlink()
    with pytest.raises(FileNotFoundError):
        packs.blob_bytes(parent, {**ref, "path": ""})
    assert packs.blob_bytes(parent, {**ref, "path": ""}, task_id=task) == exact

    fields, state = observability.promote_child_task_refs(parent, child, task,
        {"trace_refs": {"timeout_repeat": {"first": ref, "repeat": given_private}}})
    assert state["status"] == "complete", state
    assert release_pack_readers(child) == 1
    release_pack_readers(parent)
    remove_store_tree(child)
    original = observability.read_call_manifest_ref(parent, manifest, task_id=task)["full_payload_ref"]
    retained = fields["trace_refs"]["timeout_repeat"]
    assert original == ref and "task_id" not in retained["first"]
    assert observability.read_blob_ref(parent, original) == observability.read_blob_ref(parent, retained["first"]) == payload
    assert retained["repeat"]["task_id"] == task
    assert observability.read_blob_ref(parent, retained["repeat"]) == {"result": "private row alongside the archive"}
    with pytest.raises(FileNotFoundError):
        observability.read_blob_ref(parent, given_private)


@pytest.mark.parametrize("case", ["exact-readback", "private-write-refused", "indexed-own", "indexed-own-declared"])
def test_exported_child_sqlite_view_carries_only_the_parent_own_only_part(tmp_path, monkeypatch, case):
    import errno

    from ouroboros import evidence_packs as packs, task_source_export as tse, task_source_store as tss
    from tests import _legacy_packs as legacy
    from tests._packed_read_probe import count_packed_reads, release_pack_readers

    parent, task = tmp_path / "canonical", "exported-mixed-view"
    child = headless.prepare_task_drive(parent, task, "empty")
    messages = [{"content": text} for text in ("own sidecar", "shared index", "direct private row")]
    payload = {"messages": messages}
    only_own, indexed, direct = [legacy.member(observability._json_bytes(message)) for message in messages]
    legacy.index(parent, *legacy.write_pack(parent, "other", 1, [indexed]))
    pack, sidecar = legacy.write_pack(parent, task, 1, [only_own])
    indexed_own = case in {"indexed-own", "indexed-own-declared"}
    if indexed_own:
        legacy.index(parent, pack, sidecar)  # same physical member, reachable through either lookup
    observability.write_blob(parent, messages[2], task_id=task)
    parts = {}
    ref = observability.write_shared_blob(child, payload, parts, task_id=task)
    manifest = observability.write_call_manifest(child, task_id=task, call_id="exported", manifest={
        "call_type": "llm_request", "full_payload_ref": ref,
        "shared_parts": [] if case == "indexed-own" else [parts[only_own["sha256"]]],
    })
    report = {}
    observability.export_call_bodies_for_older_body(child, tse.STEP_1, report)
    assert report["call_bodies"] == 4 and "skipped_containers" not in report
    assert packs.shared_placement_path(child, ref["sha256"]).is_file()
    part = {**parts[only_own["sha256"]], "task_id": ""}
    loose_part = child / "observability" / "blobs" / f"{part['sha256']}.json.gz"
    loose_part.unlink()  # only the private SQLite row still carries this particular part in the child
    exact = observability._json_bytes(payload)
    assert observability.container_blob_bytes(child, ref) == exact
    if not indexed_own:  # the complete index has no row for the task's own pack
        with pytest.raises(FileNotFoundError):
            packs.blob_bytes(parent, part)

    container = tss.call_container_path(parent, task)
    name = observability.call_body_name(part["sha256"], "json")
    put = tss.put_sources

    def refuse_private_copy(root, owner, rows, **kwargs):
        if root == parent and any(row["path"] == name for row in rows):
            raise OSError(errno.ENOSPC, "fixture: private part row refused")
        return put(root, owner, rows, **kwargs)

    if case == "private-write-refused":
        with monkeypatch.context() as locked:
            locked.setattr(tss, "put_sources", refuse_private_copy)
            _, state = observability.promote_child_task_refs(parent, child, task, {})
        assert state["status"] == "incomplete" and not state["unavailable_refs"], state
        assert any("private part row refused" in row["reason"] for row in state["pending_refs"]), state
        assert child.exists()
        assert tss.get_source_bytes(parent, task, name, container_path=container) is None
        with pytest.raises(FileNotFoundError):
            packs.blob_bytes(parent, part)

    with monkeypatch.context() as measured:
        if indexed_own:
            measured.setattr(tss, "put_sources", refuse_private_copy)
            reads = count_packed_reads(measured)
        _, state = observability.promote_child_task_refs(parent, child, task, {})
        if indexed_own:
            assert reads[(pack.name, 0)] == 1, reads
    assert state["status"] == "complete" and not state["pending_refs"] and not state["unavailable_refs"], state
    expected = {
        observability.call_body_name(direct["sha256"], "json"),
        observability.call_body_name(ref["sha256"], "json", shared=True),
    }
    assert {row["path"] for row in tss.list_sources(parent, task, container_path=container)
            if not row["path"].endswith(".txt")} == (  # beside the cards' versions
        expected if indexed_own else expected | {name})
    assert tss.get_source_bytes(parent, task, name, container_path=container) == (
        None if indexed_own else only_own["data"])
    release_pack_readers(child)
    remove_store_tree(child)
    assert observability.read_call_manifest_ref(parent, manifest, task_id=task)["full_payload_ref"] == ref
    restored = observability.read_call_payload(parent, task_id=task, call_id="exported")[1]
    assert restored == {**payload, "send_messages": messages}  # the request reader restores the send history alias
    assert observability.container_blob_bytes(parent, ref) == exact  # fresh splice, no retention cache or child
    if indexed_own:
        assert packs.blob_bytes(parent, part) == only_own["data"]
    else:
        with pytest.raises(FileNotFoundError):
            packs.blob_bytes(parent, part)
    release_pack_readers(parent)


@pytest.mark.parametrize("case", ["whole", "view-part", "private-only", "wrong-gzip", "stop-before-copy"])
def test_promotion_recovers_corrupt_parent_row_only_from_a_verified_downgrade_export(tmp_path, monkeypatch, case):
    import sqlite3
    from contextlib import closing

    from ouroboros import evidence_packs as packs, task_source_export as tse, task_source_store as tss

    parent, task = tmp_path / "canonical", "damaged-parent-row"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"messages": [{"content": "the original exact message"}]}
    if case == "view-part":
        parts = {}
        observability.write_shared_blob(parent, payload, parts, task_id=task)
        ref = observability.write_shared_blob(child, payload, {}, task_id=task)
        damaged_digest, = parts
        call_type = "llm_request"
    else:
        observability.write_blob(parent, payload, task_id=task)
        ref = observability.write_blob(child, payload, task_id=task)
        damaged_digest, call_type = ref["sha256"], "tool_call"
    manifest = observability.write_call_manifest(child, task_id=task, call_id="exact", manifest={
        "call_type": call_type, "full_payload_ref": ref,
    })
    container = tss.call_container_path(parent, task)
    with closing(sqlite3.connect(container)) as conn, conn:
        changed = conn.execute("UPDATE piece SET payload=X'DEADBEEF' WHERE sha256 IN "
                               "(SELECT piece_sha FROM span WHERE rel_path=?)",
                               (observability.call_body_name(damaged_digest, "json"),))
        assert changed.rowcount == 1
    exact = observability._json_bytes(payload)
    assert observability.container_blob_bytes(child, ref) == exact
    with pytest.raises(packs.EvidenceCorrupt):
        observability.container_blob_bytes(parent, ref)
    if case != "private-only":
        report = {}
        observability.export_call_bodies_for_older_body(child, tse.STEP_1, report)
        assert report["call_bodies"] == (2 if case == "view-part" else 1), report
        if case == "wrong-gzip":
            Path(ref["path"]).write_bytes(gzip.compress(b'{"result":"different bytes under the correct name"}'))

    canonical = parent / "observability" / "blobs" / Path(ref["path"]).name
    child_result = {"trace_refs": {"timeout_repeat": {"first": ref}}}
    if case == "stop-before-copy":
        read = source_retention.read_taskless_blob

        def closed():
            raise task_custody.PublicationClosed("test: stopped after independently verifying the export")

        def close_after_read(*args, **kwargs):
            proof = read(*args, **kwargs)
            assert proof is not None and proof[0] == exact
            monkeypatch.setattr(source_retention, "_check_open", closed)
            return proof

        monkeypatch.setattr(source_retention, "read_taskless_blob", close_after_read)
        with pytest.raises(task_custody.PublicationClosed):
            observability.promote_child_task_refs(parent, child, task, child_result)
        assert not canonical.exists() and child.exists()
        return

    fields, state = observability.promote_child_task_refs(parent, child, task, child_result)
    if case in ("private-only", "wrong-gzip"):
        assert state["status"] == "incomplete" and not state["unavailable_refs"], state
        assert any("EvidenceCorrupt" in row["reason"] for row in state["pending_refs"]), state
        assert not canonical.exists() and child.exists()
        return
    assert state["status"] == "complete" and not state["pending_refs"] and not state["unavailable_refs"], state
    remove_store_tree(child)
    restored = fields["trace_refs"]["timeout_repeat"]["first"]
    assert restored["task_id"] == task and restored["compressed_size"] == canonical.stat().st_size
    assert observability.read_blob_ref(parent, restored, raw_bytes=True) == exact
    assert observability.read_call_manifest_ref(parent, manifest, task_id=task)["full_payload_ref"] == ref
    assert observability.read_blob_ref(parent, ref, raw_bytes=True) == exact


def test_unknown_legacy_scope_stays_owed_despite_a_verified_container_duplicate(tmp_path, monkeypatch):
    from ouroboros import evidence_packs as packs

    parent, task = tmp_path / "canonical", "uncertain-legacy-ref"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"result": "independent legacy body"}
    ref = observability.write_blob(child, payload)
    observability.write_blob(child, payload, task_id=task)
    observability.write_call_manifest(child, task_id=task, call_id="old", manifest={
        "call_type": "tool_call", "full_payload_ref": ref, "redacted_projection_ref": ref})
    original = packs.blob_bytes

    def busy(root, given, **kwargs):
        if given.get("sha256") == ref["sha256"] and not kwargs.get("task_id"):
            raise packs.EvidenceUnavailable("legacy placement is busy", reason="busy")
        return original(root, given, **kwargs)

    with monkeypatch.context() as locked:
        locked.setattr(packs, "blob_bytes", busy)
        _, state = observability.promote_child_task_refs(parent, child, task, {})
    assert state["status"] == "incomplete" and not state["unavailable_refs"], state
    assert any(row.get("sha256") == ref["sha256"] and "legacy placement is busy" in row["reason"]
               for row in state["pending_refs"]), state
    assert child.exists()
    _, state = observability.promote_child_task_refs(parent, child, task, {})
    assert state["status"] == "complete", state
    remove_store_tree(child)
    assert observability.read_blob_ref(parent, ref) == payload


def test_parent_container_proof_keeps_a_promoted_ref_readable_with_its_task_id(tmp_path):
    parent, task = tmp_path / "canonical", "parent-row"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"result": "already in a task-owned parent row"}
    ref = observability.write_blob(parent, payload, task_id=task)
    given = {**ref, "task_id": ""}
    fields, state = observability.promote_child_task_refs(parent, child, task,
        {"trace_refs": {"timeout_repeat": {"first": given}}})
    assert state["status"] == "complete", state
    retained = fields["trace_refs"]["timeout_repeat"]["first"]
    assert retained["task_id"] == task and retained["compressed_size"] == 0
    remove_store_tree(child)
    assert observability.read_blob_ref(parent, retained) == payload
    with pytest.raises(FileNotFoundError):
        observability.read_blob_ref(parent, given)


def test_a_killed_promotion_of_call_container_rows_resumes_and_completes(tmp_path, monkeypatch):
    class Killed(BaseException):
        pass

    parent, task = tmp_path / "canonical", "promotion-killed"
    child = headless.prepare_task_drive(parent, task, "empty")
    payloads = _calls(child, task, "container")
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    store, stored = observability._store_bodies, []

    def killed_on_the_third(drive, *args, **kwargs):
        if Path(drive) == parent and len(stored) == 2:
            raise Killed()
        stored.append(drive)
        return store(drive, *args, **kwargs)

    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    with monkeypatch.context() as kill:
        kill.setattr(observability, "_store_bodies", killed_on_the_third)
        with pytest.raises(Killed):
            observability.retry_pending_child_ref_promotions(parent)
    assert len(stored) == 2, "two bodies reached the parent's call container before the kill"
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    _parent_reads_every_body(parent, task, payloads)


def test_a_call_container_row_the_child_lost_is_remembered_until_the_container_changes(tmp_path):
    from ouroboros import task_source_store as tss

    parent, task = tmp_path / "canonical", "row-repair"
    child = headless.prepare_task_drive(parent, task, "empty")
    call = observability.persist_call(child, task_id=task, call_id="broken", call_type="tool_call",
                                      payload={"tool": "read_file", "result": "repairable row"})
    body = json.loads(Path(call["manifest_ref"]["path"]).read_text(encoding="utf-8"))["full_payload_ref"]
    name, container = observability.call_body_name(body["sha256"], "json"), tss.call_container_path(child, task)
    exact = observability.container_blob_bytes(child, body)
    observability.write_blob(child, {"keeps": "the container alive"}, task_id=task)
    assert delete_source(child, task, name, container_path=container)
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
    state = load_task_result(parent, task)["child_ref_promotion"]
    assert state["unavailable_refs"][0]["reason"] == "source_missing"
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    observability._store_bodies(child, task, {name: exact})  # the row is back: the container file changed
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    assert observability.read_blob_ref(parent, body) == {"tool": "read_file", "result": "repairable row"}


def test_explicit_retry_metadata_new_call_and_new_release_recheck_sources(tmp_path, monkeypatch):
    parent, child, task, _blob, _exact = _inventory(tmp_path)
    counts = _observe(monkeypatch)
    observability.retry_pending_child_ref_promotions(parent)
    previous = counts["reads"]
    headless.retry_child_task_refs(parent, child, task)  # Direct calls never use the negative observation.
    assert counts["reads"] > previous
    for change in ("metadata", "call", "release"):
        previous = counts["reads"]
        if change == "metadata":
            write_task_result(parent, task, "completed", metadata={"new": "owner fact"})
        elif change == "call":
            observability.persist_call(child, task_id=task, call_id="new-call", call_type="tool_call", payload={"result": "new"})
        else:
            monkeypatch.setattr(source_retention, "memo_epoch", lambda: "a newer release")
        assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
        assert counts["reads"] > previous
        unchanged = counts["reads"]
        assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
        assert counts["reads"] == unchanged


def test_destination_write_failure_retries_but_identical_problem_event_does_not_repeat(tmp_path, monkeypatch):
    parent, child, task, _blob, _exact = _inventory(tmp_path, "healthy")
    counts = _observe(monkeypatch)
    with monkeypatch.context() as fail:
        fail.setattr(observability, "write_call_manifest", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk refused write")))
        observability.retry_pending_child_ref_promotions(parent)
        first = dict(counts)
        assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
        assert counts["reads"] > first["reads"] and counts["events"] == first["events"]
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]


def test_transient_source_io_retries_without_a_file_metadata_change(tmp_path, monkeypatch):
    parent, _child, task, _blob, _exact = _inventory(tmp_path, "healthy")
    attempts = []
    original = source_retention.RetentionWalk._read_source
    def unavailable(self, node):
        if node["kind"] == "blob":
            attempts.append(node["ref"]["path"])
            raise OSError("temporary source read I/O failure")
        return original(self, node)
    with monkeypatch.context() as fail:
        fail.setattr(source_retention.RetentionWalk, "_read_source", unavailable)
        observability.retry_pending_child_ref_promotions(parent)
        first = len(attempts)
        assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
        assert len(attempts) > first
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]


@pytest.mark.parametrize("backing", ["loose", "container"])
def test_task_source_unavailable_memo_survives_absent_or_empty_wal_and_rewalks_on_repair(tmp_path, monkeypatch, backing):
    """Task-source refs watch ``sources.sqlite-wal``; a missing or 0-byte ``-wal`` preserves the memo."""
    from ouroboros import evidence_packs as packs, task_source_store as tss

    parent, child, task = tmp_path / "canonical", None, f"src-{backing}"
    child = headless.prepare_task_drive(parent, task, "empty")
    raw = b'{"source_payload": "exact_original_bytes"}\n'
    ref = artifacts.store_actor_source_bytes(
        child, task, category="tool_results" if backing == "loose" else "context_checkpoints",
        source_id="src1", data=raw, extension="json", loose=(backing == "loose"),
    )
    if backing == "loose":
        loose_p = artifacts.task_artifact_dir_path(child, task) / ref["path"]
        loose_p.unlink()
    else:
        db_p = tss.container_path_for_task(child, task)
        with tss._container_lock(db_p, create_parent=False):
            conn = tss._connect(db_p, create=False)
            assert conn is not None
            conn.execute("UPDATE source SET sha256 = ? WHERE rel_path = ?", ("0" * 64, ref["path"]))
            conn.close()
    observability.persist_call(child, task_id=task, call_id="c1", call_type="tool_call", payload={"source_ref": ref})
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})

    reads = []
    real_read = source_retention.RetentionWalk._read_source

    def spy_read(self, node):
        reads.append(node)
        return real_read(self, node)

    monkeypatch.setattr(source_retention.RetentionWalk, "_read_source", spy_read)
    assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
    assert reads
    first_reads = len(reads)
    # Second pass: -wal is absent -> memo MUST suppress re-walk.
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    assert len(reads) == first_reads
    # Leave an empty 0-byte -wal (e.g. read-only SQLite open side-effect) -> still unchanged.
    for r in (parent, child):
        wal = r / "task_results" / "artifacts" / task / "source_handles" / "sources.sqlite-wal"
        wal.parent.mkdir(parents=True, exist_ok=True)
        wal.write_bytes(b"")
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    assert len(reads) == first_reads
    # Repair source -> memo invalidates and task completes.
    if backing == "loose":
        loose_p.write_bytes(raw)
    else:
        with tss._container_lock(db_p, create_parent=False):
            conn = tss._connect(db_p, create=False)
            conn.execute("UPDATE source SET sha256 = ? WHERE rel_path = ?", (ref["sha256"], ref["path"]))
            conn.close()
        packs.handle_info(child, task, ref["path"])
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert len(reads) > first_reads


def test_closed_generation_retries_without_remembering_partial_work(tmp_path, monkeypatch):
    parent, child, task, _blob, _exact = _inventory(tmp_path, "healthy")
    counts = _observe(monkeypatch)
    report = observability.retry_pending_child_ref_promotions(parent, stop=lambda: counts["reads"] >= 1)
    assert report["deferred"] == [task] and child.exists()
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]


def test_failed_retention_log_append_is_not_cached_as_delivered(tmp_path, monkeypatch):
    from ouroboros import utils

    parent, _child, task, _blob, _exact = _inventory(tmp_path)
    attempts, append = [], utils.append_jsonl
    def fail_once(path, row, **kwargs):
        if row.get("type") == "history_retention":
            attempts.append(row)
            if len(attempts) == 1:
                return False
        return append(path, row, **kwargs)
    monkeypatch.setattr(utils, "append_jsonl", fail_once)
    observability.retry_pending_child_ref_promotions(parent)
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    observability.retry_pending_child_ref_promotions(parent)
    assert len(attempts) == 2


def test_outside_locator_stays_disclosed_without_reads_until_exact_local_version_exists(tmp_path, monkeypatch):
    parent, child, task, _blob, _exact = _inventory(tmp_path, "healthy")
    outside = observability.write_blob(tmp_path / "foreign", {"data": "outside source"})
    forbidden = Path(outside["path"])
    exact = forbidden.read_bytes()
    call = child / "observability/calls" / task / "broken.json"
    manifest = json.loads(call.read_text(encoding="utf-8"))
    manifest.update(full_payload_ref=outside, redacted_projection_ref=outside)
    call.write_text(json.dumps(manifest), encoding="utf-8")
    original_open = Path.open
    def scoped_open(path, *args, **kwargs):
        if path == forbidden:
            pytest.fail("retention read an arbitrary outside source")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", scoped_open)
    counts = _observe(monkeypatch)
    observability.retry_pending_child_ref_promotions(parent)
    state = load_task_result(parent, task)["child_ref_promotion"]
    assert state["unavailable_refs"][0]["reason"] == "invalid_scope"
    first = dict(counts)
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    assert counts == first
    local = parent / "observability/blobs" / forbidden.name
    local.write_bytes(exact)  # A locally retained exact version grants no outside read.
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"


def test_stop_during_basis_check_prevents_retry_of_failed_diagnostic_append(tmp_path, monkeypatch):
    from ouroboros import utils

    parent, _child, task, _blob, _exact = _inventory(tmp_path)
    attempts, append = [], utils.append_jsonl
    def fail_first(path, row, **kwargs):
        if row.get("type") == "history_retention":
            attempts.append(row)
            if len(attempts) == 1:
                return False
        return append(path, row, **kwargs)
    monkeypatch.setattr(utils, "append_jsonl", fail_first)
    observability.retry_pending_child_ref_promotions(parent)
    assert len(attempts) == 1
    closed, path_fact = [], child_promotion_retry._path_fact
    def close_during_basis(path):
        fact = path_fact(path)
        closed.append(True)
        return fact
    with monkeypatch.context() as closing:
        closing.setattr(child_promotion_retry, "_path_fact", close_during_basis)
        report = observability.retry_pending_child_ref_promotions(parent, stop=lambda: bool(closed))
    assert report["deferred"] == [task] and closed
    assert len(attempts) == 1, "a failed prior append is no permission to write after the run closed"
    observability.retry_pending_child_ref_promotions(parent)
    assert len(attempts) == 2  # An open run can still publish the actual problem.


@pytest.mark.parametrize("write_attempted", [True, False])
def test_attempted_but_unconfirmed_diagnostic_append_is_not_replayed_on_the_next_sweep(
        tmp_path, monkeypatch, write_attempted):
    from ouroboros import utils

    parent, _child, task, _blob, _exact = _inventory(tmp_path)
    append, attempts = utils.append_jsonl, []
    events = parent / "logs" / "events.jsonl"
    before = events.read_bytes() if events.exists() else b""

    def unconfirmed(path, row, **kwargs):
        if row.get("type") != "history_retention":
            return append(path, row, **kwargs)
        attempts.append(row)
        if write_attempted:  # EIO at close: the complete row is already on disk.
            assert append(path, row, **kwargs)
        return False  # Unconfirmed either way; only the write differs.
    monkeypatch.setattr(utils, "append_jsonl", unconfirmed)
    assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
    # The next sweep sees the same unchanged refusal. An attempted-but-unconfirmed
    # append is remembered distinctly (never as logged), so its complete row is not
    # replayed; a proven pre-write refusal keeps its retry.
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    after = events.read_bytes() if events.exists() else b""
    assert after.startswith(before)
    logged = [json.loads(line) for line in after[len(before):].splitlines() if line.strip()]
    logged = [row for row in logged if row.get("type") == "history_retention"]
    memo = child_promotion_retry.retention_memo(parent, [task])
    if write_attempted:
        assert len(attempts) == 1 and len(logged) == 1  # no replay of the complete row
        assert memo.logged[task] == {"unconfirmed": memo.observed[task]["fact"]}
    else:
        assert len(attempts) == 2 and logged == []  # nothing durable: the retry stays possible
        assert task not in memo.logged


def test_canonical_transient_io_is_not_reclassified_as_missing_child_or_negative_cached(tmp_path, monkeypatch):
    import errno

    parent, child, task, blob, exact = _inventory(tmp_path)
    local = parent / "observability/blobs" / blob.name
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(exact)
    identity = child_promotion_retry._path_fact(local)
    opened, gzip_open = [], gzip.open
    def transient_open(path, mode="rb", *args, **kwargs):
        if Path(path) == local and "r" in mode:
            opened.append(path)
            raise OSError(errno.EIO, "temporary canonical read failure")
        return gzip_open(path, mode, *args, **kwargs)
    with monkeypatch.context() as failing:
        failing.setattr(gzip, "open", transient_open)
        observability.retry_pending_child_ref_promotions(parent)
        state = load_task_result(parent, task)["child_ref_promotion"]
        assert state["unavailable_refs"][0]["reason"] == "source_unreadable"
        assert state["unavailable_refs"][0]["source_error_type"] == "OSError"
        first = len(opened)
        assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
        assert len(opened) > first
    assert not blob.exists() and child_promotion_retry._path_fact(local) == identity
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"


def _invalid_deflate(exact):
    # Generated gzip headers may carry the original filename. Keep the header
    # and trailer, but use a reserved deflate block type in the body.
    header_end = exact.index(b"\x00", 10) + 1 if exact[3] & 8 else 10
    return exact[:header_end] + b"\x07\xff\xff\xff" + exact[-8:]


def test_corrupt_canonical_deflate_recovers_from_healthy_retained_child(tmp_path):
    parent, child, task, blob, exact = _inventory(tmp_path, "healthy")
    target = parent / "observability/blobs" / blob.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_invalid_deflate(exact))
    report = observability.retry_pending_child_ref_promotions(parent)
    assert report["completed"] == [task] and not report["errors"]
    assert gzip.decompress(target.read_bytes()) == gzip.decompress(exact)
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    assert gzip.decompress(target.read_bytes()) == gzip.decompress(exact)


def _immutable_artifact(tmp_path):
    parent, task = tmp_path / "canonical", "artifact-repair"
    child = headless.prepare_task_drive(parent, task, "empty")
    source = artifacts.task_artifact_dir_path(child, task, create=True) / "captured.txt"
    exact = b"the immutable captured bytes"
    source.write_bytes(exact)
    artifact = {**artifacts.artifact_record(source), "immutable": True}
    source.write_bytes(b"x" * len(exact))
    write_task_result(child, task, "completed", result="answer", artifact_status="ready", artifacts=[artifact])
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    return parent, child, task, source, exact


@pytest.mark.parametrize("repair_at", ["source", "canonical"])
def test_immutable_artifact_failure_reuses_observation_and_reopens_on_exact_repair(tmp_path, monkeypatch, repair_at):
    parent, child, task, source, exact = _immutable_artifact(tmp_path)
    copies, original = [], artifacts.copy_artifact_file
    monkeypatch.setattr(artifacts, "copy_artifact_file", lambda *a, **kw: (copies.append(a), original(*a, **kw))[1])
    assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
    before, first = result_signature(parent, task), len(copies)
    failure = load_task_result(parent, task)["child_ref_promotion"]["pending_refs"][0]
    assert failure["failure_kind"] == "immutable_identity_mismatch"
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "retained"
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    assert len(copies) == first and result_signature(parent, task) == before and child.exists()
    target = source if repair_at == "source" else Path(failure["canonical_path"])
    target.write_bytes(exact)
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert len(copies) > first
    row = load_task_result(parent, task)
    assert Path(row["artifacts"][0]["path"]).read_bytes() == exact
    assert not row["child_ref_promotion"]["pending_refs"]
    if repair_at == "source":
        assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"


def test_immutable_artifact_retry_keeps_release_and_reference_repair_inputs(tmp_path, monkeypatch):
    parent, child, task, _source, _exact = _immutable_artifact(tmp_path)
    observability.retry_pending_child_ref_promotions(parent)
    for change in ("ref", "inventory", "release"):
        if change == "ref":
            row = load_task_result(parent, task)
            row["artifacts"][0]["sha256"] = "f" * 64
            write_task_result(parent, task, "completed", artifacts=row["artifacts"])
        elif change == "inventory":
            observability.persist_call(child, task_id=task, call_id="repair-note", call_type="tool_call", payload={"result": "known"})
        else:
            monkeypatch.setattr(source_retention, "memo_epoch", lambda: "a newer release")
        assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
        assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    assert child.exists() and load_task_result(parent, task)["child_ref_promotion"]["pending_refs"]


def test_transient_artifact_copy_error_is_never_a_stable_failure(tmp_path, monkeypatch):
    parent, _child, task, source, exact = _immutable_artifact(tmp_path)
    source.write_bytes(exact)
    attempts = []
    def unavailable(*args, **kwargs):
        attempts.append(args)
        raise OSError("temporary destination write failure")
    with monkeypatch.context() as failure:
        failure.setattr(artifacts, "copy_artifact_file", unavailable)
        observability.retry_pending_child_ref_promotions(parent)
        first = len(attempts)
        assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
        assert len(attempts) > first
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]


def test_repair_between_failed_artifact_read_and_memo_cannot_be_cached(tmp_path, monkeypatch):
    parent, _child, task, source, exact = _immutable_artifact(tmp_path)
    remember = child_promotion_retry.remember_unavailable_retry
    def repair_then_remember(*args, **kwargs):
        source.write_bytes(exact)
        return remember(*args, **kwargs)
    with monkeypatch.context() as repairing:
        repairing.setattr(child_promotion_retry, "remember_unavailable_retry", repair_then_remember)
        assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]


@pytest.mark.parametrize("task", ["inventory-repair", "inventory-repair_"])
def test_in_place_call_inventory_repair_reopens_unavailable_observation(tmp_path, task):
    parent, child, task, _blob, _exact = _inventory(tmp_path, task=task)
    observability.retry_pending_child_ref_promotions(parent)
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]
    call = observability.call_manifest_path(child, task, "broken")
    before = call.parent.stat().st_mtime_ns
    manifest = json.loads(call.read_text(encoding="utf-8"))
    repaired = observability.write_blob(child, {"result": "repaired call source"})
    manifest.update(full_payload_ref=repaired, redacted_projection_ref=repaired)
    call.write_text(json.dumps(manifest), encoding="utf-8")
    assert call.parent.stat().st_mtime_ns == before
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]


# ---------------------------------------------------------------------------
# Owner Q2=A (14 Oct): what was found unresolvable is not rechecked until its source changes.
# The 14 Oct stall: five tasks re-promoted every 300 s (10-20 min passes) because a review
# attachment placed under ``review_inputs/request-*`` was refused and the refusal was never
# remembered. The placement is owned now; any other deterministic contract refusal is
# remembered by basis, while transient I/O and contention stay retryable.
# ---------------------------------------------------------------------------

def _acceptance_checkpoint(child, task, contract):
    raw = json.dumps({"request": {"surface": "task_acceptance", "task_id": task,
                                  "evidence": {"task_contract": contract}}}).encode("utf-8")
    return artifacts.store_actor_source_bytes(child, task, category="context_checkpoints",
                                              source_id="acceptance", data=raw, extension="json")


def test_review_input_attachment_copies_are_owned_sources(tmp_path):
    """An older persisted request names a reviewer's attachment copy under
    ``source_handles/review_inputs/request-*`` of the task's canonical store, where the retired
    acceptance's request-source closure placed it; nothing places one now, and the old record
    still promotes completely."""
    parent, task = tmp_path / "canonical", "att-snapshot-task"
    child = headless.prepare_task_drive(parent, task, "empty")
    image = tmp_path / "screen.png"
    image.write_bytes(b"fake-png-bytes")
    contract = artifacts.attachment_manifest_projection(
        child, task, artifacts.stage_task_attachments(child, task, [str(image)]))
    write_task_result(child, task, "running", result="answer", task_contract=contract)
    write_task_result(parent, task, "running", child_drive_root=str(child))
    [row] = contract["attachment_manifest"]
    staged = Path(row["abs_path"])
    copy = (artifacts.task_artifact_dir_path(parent, task, create=True) / "source_handles" / "review_inputs"
            / "request-old" / "task_results" / "artifacts" / task / "attachments" / staged.name)
    copy.parent.mkdir(parents=True)
    copy.write_bytes(staged.read_bytes())
    placed = {**contract, "attachment_manifest": [{**row, "abs_path": str(copy)}]}
    captured = _acceptance_checkpoint(child, task, placed)  # the persisted request names the placement
    write_task_result(child, task, "completed", result="answer", artifact_status="ready",
                      task_contract=contract, review_evidence={"source_refs": [captured]})
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    result = headless.retry_child_task_refs(parent, child, task)
    assert result["child_ref_promotion"]["status"] == "complete"
    assert result["child_ref_promotion"]["pending_refs"] == []


def _unowned_attachment(tmp_path):
    """A captured checkpoint whose contract names an attachment outside every owned root."""
    parent, task = tmp_path / "canonical", "unowned-attachment"
    child = headless.prepare_task_drive(parent, task, "empty")
    outside = tmp_path / "elsewhere" / "screen.png"
    outside.parent.mkdir()
    outside.write_bytes(b"fake-png-bytes")
    row = {"status": "ok", "abs_path": str(outside), "size": outside.stat().st_size, "sha256": "a" * 64}
    captured = _acceptance_checkpoint(child, task, {"attachment_manifest": [row]})
    write_task_result(child, task, "completed", result="answer", artifact_status="ready",
                      review_evidence={"source_refs": [captured]})
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    return parent, child, task, outside


def test_a_deterministic_contract_refusal_is_walked_once_per_unchanged_basis(tmp_path, monkeypatch):
    parent, _child, task, outside = _unowned_attachment(tmp_path)
    counts = _observe(monkeypatch)
    assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
    refused = [row for row in load_task_result(parent, task)["child_ref_promotion"]["pending_refs"]
               if row.get("failure_kind") == "invalid_source"]
    assert refused and refused[0]["watched_paths"] == [str(outside)]
    assert refused[0]["reason"].endswith("review attachment has no captured owner-bound source")
    first = dict(counts)
    for _ in range(2):  # the next runs, in any process: no walk, no read, no event
        report = observability.retry_pending_child_ref_promotions(parent)
        assert report["unchanged"] == [task] and not report["retried"] and counts == first
    outside.write_bytes(b"different bytes")  # a file the verdict read changed: walk it again
    assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
    assert counts["reads"] > first["reads"]
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]


def test_a_volume_with_no_atomic_create_only_manifest_operation_stays_held_without_rewalk(tmp_path, monkeypatch):
    import errno

    from ouroboros import platform_file_rename as platform

    parent, task = tmp_path / "canonical", "no-exclusive-publication"
    child = headless.prepare_task_drive(parent, task, "empty")
    call = observability.persist_call(child, task_id=task, call_id="call", call_type="tool_call",
                                      payload={"result": "retain exactly"})
    source = Path(call["manifest_ref"]["path"])
    target = observability.call_manifest_path(parent, task, call["call_id"])
    original = source.read_bytes()
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    counts = _observe(monkeypatch)

    def unsupported(*_a, **_kw):
        raise OSError(errno.ENOTSUP, "synthetic missing publication primitive")

    real_publish = platform.publish_exclusive
    with monkeypatch.context() as volume:
        volume.setattr(platform, "rename_exclusive", unsupported)
        volume.setattr(platform, "publish_exclusive", lambda a, b: "no hard links or no-replace rename"
                       if b == target else real_publish(a, b))
        headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
        assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
        state = load_task_result(parent, task)["child_ref_promotion"]
        assert not target.exists() and source.read_bytes() == original and not state["unavailable_refs"]
        assert any("No atomic create-only call manifest publication" in row["reason"] for row in state["pending_refs"])
        before = dict(counts)
        assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task] and counts == before

    # A remount can change the destination directory, which is part of the refusal's observation.
    target.parent.rmdir()
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    manifest, payload, _ = observability.read_call_payload(parent, task_id=task, call_id=call["call_id"])
    assert manifest["task_id"] == task and payload["result"] == "retain exactly"


def test_a_transient_failure_of_the_same_source_stays_retryable(tmp_path, monkeypatch):
    parent, _child, task, _outside = _unowned_attachment(tmp_path)
    real, failed = source_retention.RetentionWalk._source, []

    def flaky(self, node, raw):
        if not failed:
            failed.append(node["ref"]["path"])
            raise OSError("transient retention write failure")
        return real(self, node, raw)

    monkeypatch.setattr(source_retention.RetentionWalk, "_source", flaky)
    assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
    pending = load_task_result(parent, task)["child_ref_promotion"]["pending_refs"]
    assert failed and not any(row.get("failure_kind") for row in pending), "no negative observation"
    # Transient I/O is walked again; the real refusal behind it is then remembered.
    assert observability.retry_pending_child_ref_promotions(parent)["retried"] == [task]
    assert observability.retry_pending_child_ref_promotions(parent)["unchanged"] == [task]


@pytest.mark.parametrize("sharing_violation", [False, True], ids=["io", "sharing"])
def test_a_source_whose_place_cannot_be_learned_now_stays_owed_and_is_retried(tmp_path, monkeypatch, sharing_violation):
    """``EvidenceUnavailable`` (where the bytes lie cannot be learned now: the packs catalog is busy or awaits its
    rebuild) is neither a missing nor a damaged source. The walk keeps the reference owed at its address
    (``pending_refs`` with its child path, the child drive retained), records no unavailable source and remembers
    nothing, so the next retry reads it again and promotes the exact bytes once they can be located. A source truly
    missing keeps its own remembered gap (``test_unchanged_missing_inventory_waits_for_real_repair...``)."""
    from ouroboros import evidence_packs as packs
    from tests import _legacy_packs as legacy
    from tests._packed_read_probe import release_pack_readers

    parent, task = tmp_path / "canonical", "unknown-place"
    child = headless.prepare_task_drive(parent, task, "empty")
    call = observability.persist_call(child, task_id=task, call_id="call", call_type="tool_call",
                                      payload={"tool": "read_file", "result": "exact bytes behind a busy catalog"})
    as_an_earlier_body_wrote_it(child)
    payload = json.loads(Path(call["manifest_ref"]["path"]).read_text(encoding="utf-8"))["full_payload_ref"]
    loose = Path(payload["path"])
    exact = packs.read_loose_gzip(loose)
    canonical = Path(observability.write_blob_bytes(parent, exact, kind=payload["kind"])["path"])
    packs.ensure_index(child)  # usable, but built before this generation was published
    legacy.write_pack(child, task, 1, [{**{k: payload[k] for k in ("sha256", "kind", "size")}, "data": exact}])
    loose.unlink()  # the child now holds only the packed copy
    sidecar = packs.packs_dir(child) / packs.sidecar_name(task, 1)
    read_loose, read_text = packs.read_loose_gzip, Path.read_text
    read_failures = set()

    def fail_canonical(path, *args, **kwargs):
        if path == canonical:
            read_failures.add("canonical")
            raise OSError("transient canonical blob read failure")
        return read_loose(path, *args, **kwargs)

    def fail_sidecar(path, *args, **kwargs):
        if path == sidecar:
            read_failures.add("child")
            if sharing_violation:
                error = PermissionError(13, "fixture sidecar temporarily in use")
                error.winerror = 32
                raise error
            raise OSError("transient child sidecar read failure")
        return read_text(path, *args, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(packs, "read_loose_gzip", fail_canonical)
        busy.setattr(Path, "read_text", fail_sidecar)
        write_task_result(child, task, "completed", result="answer", artifact_status="ready")
        headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
        assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]  # the deferred walk
        state = load_task_result(parent, task)["child_ref_promotion"]
        assert state["status"] == "incomplete" and not state["unavailable_refs"], json.dumps(state)
        owed = [row for row in state["pending_refs"] if row.get("sha256") == payload["sha256"]]
        assert owed and owed[0]["path"] == payload["path"] and "EvidenceUnavailable" in owed[0]["reason"], json.dumps(state)
        assert read_failures == {"canonical", "child"}
        assert "placement sidecar cannot be read now" in owed[0]["reason"] and "evidence_corrupt" not in owed[0]["reason"]
        assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "retained"
        report = observability.retry_pending_child_ref_promotions(parent)
        assert report["retried"] == [task] and not report["unchanged"], report  # nothing remembered: read again
        assert task not in (maintenance_jobs.job(parent, source_retention.MEMO_JOB) or {}).get("observed", {})
        canonical.unlink()
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert packs.blob_bytes(parent, {**payload, "path": ""}) == exact
    # This fixture retries and settles in one process. Close its reader so Windows can move the child directory.
    assert release_pack_readers(child) == 1
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"


@pytest.mark.parametrize("catalog", ["busy", "damaged"])
def test_a_source_only_the_catalog_can_place_stays_owed_until_it_answers(tmp_path, catalog):
    """The real reader: a blob whose one copy lies in another task's pack on the child drive is placed by the
    child's packs catalog alone (the walked task's own sidecars do not hold it). While that catalog cannot answer
    (``busy``: the packer holds its lock past the read's wait; ``damaged``: the file awaits the packing pass's
    rebuild) the walk keeps the reference owed at its address, never unavailable, and remembers nothing; once the
    catalog answers, the next retry promotes the exact bytes."""
    import threading

    from ouroboros import store
    from ouroboros import evidence_packs as packs
    from tests import _legacy_packs as legacy

    parent, task = tmp_path / "canonical", "owed-place"
    child = headless.prepare_task_drive(parent, task, "empty")
    neighbour = observability.persist_call(child, task_id="neighbour", call_id="call", call_type="tool_call",
                                           payload={"tool": "read_file", "result": "bytes only a neighbour's pack holds"})
    as_an_earlier_body_wrote_it(child)
    payload = json.loads(Path(neighbour["manifest_ref"]["path"]).read_text(encoding="utf-8"))["full_payload_ref"]
    exact = packs.read_loose_gzip(Path(payload["path"]))
    write_task_result(child, "neighbour", "completed", result="answer", artifact_status="ready")
    assert legacy.pack_settled(child)["packed"] == 1 and not Path(payload["path"]).exists()
    observability.persist_call(child, task_id=task, call_id="call", call_type="tool_call",
                               payload={"response_ref": payload})
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.name_lock(child, packs.INDEX_LOCK_NAME, timeout_sec=5):
            held.set()
            release.wait(600)

    holder = threading.Thread(target=hold, name="packer-holds-index")
    if catalog == "busy":
        holder.start()
        assert held.wait(5)
    else:
        (packs.packs_dir(child) / packs.INDEX_NAME).write_bytes(b"not a database")
    try:
        assert observability.retry_pending_child_ref_promotions(parent)["pending"] == [task]
        state = load_task_result(parent, task)["child_ref_promotion"]
        assert state["status"] == "incomplete" and not state["unavailable_refs"], json.dumps(state)
        owed = [row for row in state["pending_refs"] if row.get("sha256") == payload["sha256"]]
        assert owed and owed[0]["path"] == payload["path"] and "EvidenceUnavailable" in owed[0]["reason"], state
        assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "retained"
        assert task not in (maintenance_jobs.job(parent, source_retention.MEMO_JOB) or {}).get("observed", {})
    finally:
        release.set()
        if holder.is_alive():
            holder.join(10)
    if catalog == "damaged":
        # The one builder, called here by hand: no packing pass runs over a child root today, so in the product
        # this source stays owed (and the child's drive retained) until that root's index answers.
        packs.ensure_index(child)
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert packs.blob_bytes(parent, {**payload, "path": ""}) == exact


def test_a_busy_or_damaged_child_call_container_degrades_its_bodies_and_never_breaks_promotion(tmp_path):
    import contextlib
    import sqlite3

    from ouroboros import store, task_source_store as tss

    parent, task = tmp_path / "canonical", "child-container-fault"
    child = headless.prepare_task_drive(parent, task, "empty")
    payloads = _calls(child, task, "container")
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    container = tss.call_container_path(child, task)
    healthy = container.read_bytes()
    with store.acquisition_budget(0.05), contextlib.closing(sqlite3.connect(container, isolation_level=None)) as holder:
        holder.execute("BEGIN EXCLUSIVE")
        headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
        report = observability.retry_pending_child_ref_promotions(parent)
        holder.execute("ROLLBACK")
    assert report["pending"] == [task], (report, load_task_result(parent, task).get("child_ref_promotion"))
    state = load_task_result(parent, task)["child_ref_promotion"]
    assert state["pending_refs"] and not state["unavailable_refs"], "a busy container's bodies are owed, not lost"
    container.write_bytes(b"not a database " * 64)
    report = observability.retry_pending_child_ref_promotions(parent)
    assert report["pending"] == [task], (report, load_task_result(parent, task).get("child_ref_promotion"))
    state = load_task_result(parent, task)["child_ref_promotion"]
    assert {row["source_error_type"] for row in state["unavailable_refs"]} == {"DatabaseError"}, state
    unchanged = observability.retry_pending_child_ref_promotions(parent)["unchanged"]
    assert unchanged == [task], "an unchanged damaged container is not walked again"
    container.write_bytes(healthy)  # repaired: the container file changed
    assert observability.retry_pending_child_ref_promotions(parent)["completed"] == [task]
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    _parent_reads_every_body(parent, task, payloads)


@pytest.mark.parametrize("fault", ["damaged", "busy", "full"])
def test_a_parent_call_container_that_cannot_accept_rows_takes_the_childs_bodies_as_loose_files(tmp_path, fault, monkeypatch):
    import contextlib
    import errno
    import sqlite3

    from ouroboros import evidence_packs as packs, store, task_source_store as tss

    parent, task = tmp_path / "canonical", f"parent-container-{fault}"
    child = headless.prepare_task_drive(parent, task, "empty")
    payloads = _calls(child, task, "container")
    view = observability.read_call_payload(child, task_id=task, call_id="view-1")[0]["full_payload_ref"]
    write_task_result(child, task, "completed", result="answer", artifact_status="ready",
                      trace_refs={"timeout_repeat": {"first": view}})
    container = tss.call_container_path(parent, task)
    if fault == "damaged":
        container.parent.mkdir(parents=True, exist_ok=True)
        container.write_bytes(b"not a database " * 64)
        holding = contextlib.nullcontext()
    elif fault == "full":
        put = tss.put_sources

        def disk_full(root, *args, **kwargs):
            if root == parent:
                raise OSError(errno.ENOSPC, "container write rejected in fixture")
            return put(root, *args, **kwargs)

        monkeypatch.setattr(tss, "put_sources", disk_full)
        holding = contextlib.nullcontext()
    else:
        observability.write_blob(parent, {"an": "earlier body of the parent"}, task_id=task)
        holding = contextlib.closing(sqlite3.connect(container, isolation_level=None))
    with store.acquisition_budget(0.05), holding as holder:
        if holder is not None:
            holder.execute("BEGIN EXCLUSIVE")
        headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
        report = observability.retry_pending_child_ref_promotions(parent)
        if holder is not None:
            holder.execute("ROLLBACK")
    assert report["completed"] == [task], (report, load_task_result(parent, task)["child_ref_promotion"])
    ref = load_task_result(parent, task)["trace_refs"]["timeout_repeat"]["first"]
    assert ref["compressed_size"] == packs.shared_placement_path(parent, ref["sha256"]).stat().st_size > 0
    assert task_custody.settle_child_drive(parent, task, child, live=lambda _: False)["status"] == "removed"
    _parent_reads_every_body(parent, task, payloads)
