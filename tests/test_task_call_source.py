"""Exact retained-call reads through the task result's selected authority."""
from pathlib import Path
import json
import pytest
from ouroboros.headless import copy_child_task_result, prepare_task_drive, prune_headless_task_drives, retry_child_task_refs
from ouroboros.observability import persist_call
from ouroboros.task_results import STATUS_COMPLETED, write_task_result
from ouroboros.tools.control_task_results import _get_task_result
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.tool_result import _published_tool_result
from tests._legacy_packs import as_an_earlier_body_wrote_it


def _ctx(root, task_id="parent", **metadata):
    repo = root / "repo"
    repo.mkdir(exist_ok=True)
    return ToolContext(repo_dir=repo, drive_root=root, task_id=task_id,
                       budget_drive_root=str(root), task_metadata={"budget_drive_root": str(root), **metadata})


def _call(ctx, **arguments):
    ctx._active_builtin_tool_result = None
    text = _get_task_result(ctx, **arguments)
    result = _published_tool_result(ctx, None)
    try:
        source = json.loads(text)["call_source"]
    except (ValueError, KeyError):
        source = {}
    return {"status": result.status, "code": result.code, "message": text}, {"source": source}


def _mixed_call_read(ctx, task_id, ref, *protected):
    ctx.task_contract = {"resource_policy": {"protected_artifacts": [
        {"paths": [str(path)], "role": "black_box_reference"} for path in protected
    ]}}
    return _call(ctx, task_id=task_id, call_id=ref["call_id"], manifest_sha256=ref["sha256"],
                 source_start_char=0, source_end_char=1000)


def _assert_mixed_call_projection(answer, manifest, projection, expected, secret):
    from hashlib import sha256

    result, view = answer
    assert result["status"] == "ok", result
    source = view["source"]
    assert source["manifest_sha256"] == manifest["sha256"]
    assert source["raw_payload_used"] is False
    assert sha256(source["text"].encode("utf-8")).hexdigest() == projection["sha256"]
    assert json.loads(source["text"])["result"] == expected
    assert secret not in source["text"] and "***REDACTED[" in source["text"]


def _assert_mixed_call_block(answer, marker):
    result, view = answer
    assert (result["status"], result["code"]) == ("blocked", "ACCESS_BLOCKED"), result
    assert not view["source"] and marker not in result["message"]


def test_promoted_loose_projection_with_stale_zero_size_admits_only_its_placement(tmp_path):
    import gzip
    import sqlite3
    from contextlib import closing

    from ouroboros import observability as obs, store, task_custody, task_source_store as sources

    parent, task_id = tmp_path / "canonical", "promotion-mixed"
    child = prepare_task_drive(parent, task_id, "empty")
    assert child is not None
    obs.write_blob(parent, {"result": "unrelated SQLite row"}, task_id=task_id)
    container = sources.call_container_path(parent, task_id)
    visible, secret = "promoted result", "RAW-PROMOTION-CANARY"
    call = persist_call(child, task_id=task_id, call_id="promoted", call_type="tool_call",
                        payload={"result": visible, "token": secret}, keep_raw=True)
    assert call["redacted_projection_ref"]["compressed_size"] == 0
    write_task_result(child, task_id, STATUS_COMPLETED, result="done", artifact_status="ready",
                      trace_refs={"tool_call_refs": [{"manifest_ref": call["manifest_ref"]}]})
    with store.acquisition_budget(0.05), closing(sqlite3.connect(container, isolation_level=None)) as holder:
        holder.execute("BEGIN EXCLUSIVE")
        copy_child_task_result(parent, {"id": task_id, "drive_root": str(child)})
        copied = retry_child_task_refs(parent, child, task_id)
        holder.execute("ROLLBACK")
    assert copied["child_ref_promotion"]["status"] == "complete", copied["child_ref_promotion"]
    manifest = copied["trace_refs"]["tool_call_refs"][0]["manifest_ref"]
    retained = json.loads(Path(manifest["path"]).read_bytes())
    assert retained["promoted_call_manifest"] and manifest["sha256"] != call["manifest_ref"]["sha256"]
    projection = retained["redacted_projection_ref"]
    loose = Path(projection["path"])
    assert loose.is_relative_to(parent) and loose.is_file() and projection["compressed_size"] == 0
    assert obs.container_blob_bytes(parent, projection) is None
    assert task_custody.settle_child_drive(parent, task_id, child, live=lambda _: False)["status"] == "removed"

    ctx = _ctx(parent)
    _assert_mixed_call_projection(_mixed_call_read(ctx, task_id, manifest, container),
                                  manifest, projection, visible, secret)
    _assert_mixed_call_block(_mixed_call_read(ctx, task_id, manifest, loose), visible)
    # A readable gzip with different bytes cannot substitute for the protected container.
    loose.write_bytes(gzip.compress(gzip.decompress(loose.read_bytes()).replace(b"promoted result", b"different value")))
    _assert_mixed_call_block(_mixed_call_read(ctx, task_id, manifest, container), visible)


def test_earlier_loose_manifest_without_a_size_hint_admits_only_its_placement(tmp_path):
    import sqlite3
    from contextlib import closing

    from ouroboros import observability as obs, store, task_source_store as sources
    from ouroboros.source_retention import manifest_version_ref

    task_id, call_id = "version-mixed", "versioned"
    obs.write_blob(tmp_path, {"result": "unrelated SQLite row"}, task_id=task_id)
    container = sources.call_container_path(tmp_path, task_id)
    secret = "RAW-EARLIER-CANARY"
    with store.acquisition_budget(0.05), closing(sqlite3.connect(container, isolation_level=None)) as holder:
        holder.execute("BEGIN EXCLUSIVE")
        earlier = persist_call(tmp_path, task_id=task_id, call_id=call_id, call_type="tool_call",
                               payload={"result": "earlier result", "token": secret}, keep_raw=True)
        old_manifest = earlier["manifest_ref"]
        version = obs.write_blob_bytes(tmp_path, Path(old_manifest["path"]).read_bytes(), kind="txt")
        current = persist_call(tmp_path, task_id=task_id, call_id=call_id, call_type="tool_call",
                               payload={"result": "current result"}, keep_raw=False)
        holder.execute("ROLLBACK")
    new_manifest = current["manifest_ref"]
    assert old_manifest["path"] == new_manifest["path"] and old_manifest["sha256"] != new_manifest["sha256"]
    version_address = manifest_version_ref(tmp_path, old_manifest["sha256"])
    version_path = Path(version_address["path"])
    assert "compressed_size" not in version_address and "size" not in version_address
    assert version["sha256"] == old_manifest["sha256"] and version_path.is_file()
    assert obs.container_blob_bytes(tmp_path, version_address, task_id=task_id) is None
    assert earlier["redacted_projection_ref"]["compressed_size"] > 0  # isolate the .txt.gz selection
    write_task_result(tmp_path, task_id, STATUS_COMPLETED, result="done", trace_refs={"tool_call_refs": [
        {"manifest_ref": old_manifest}, {"manifest_ref": new_manifest},
    ]})

    ctx = _ctx(tmp_path)
    result, view = _mixed_call_read(ctx, task_id, new_manifest, container)
    assert result["status"] == "ok", result
    assert json.loads(view["source"]["text"]) == {"result": "current result"}
    _assert_mixed_call_projection(_mixed_call_read(ctx, task_id, old_manifest, container),
                                  old_manifest, earlier["redacted_projection_ref"], "earlier result", secret)
    _assert_mixed_call_block(_mixed_call_read(ctx, task_id, old_manifest, version_path), "earlier result")
    version_path.unlink()
    _assert_mixed_call_block(_mixed_call_read(ctx, task_id, old_manifest, container), "earlier result")


def test_digest_addressed_source_uses_redacted_projection_after_promotion_pack_and_cleanup(tmp_path):
    from tests import _legacy_packs as legacy

    parent = tmp_path / "data"
    parent.mkdir()
    task_id = "retained-child"
    child = prepare_task_drive(parent, task_id, "empty")
    assert child is not None
    trace = persist_call(
        child, task_id=task_id, call_id="tool_exact", call_type="tool_call",
        payload={"tool": "demo", "token": "RAW-SECRET-MUST-NOT-LEAK", "result": "published"},
        keep_raw=True,
    )
    legacy.as_an_earlier_body_wrote_it(child)  # the loose bodies the retired writer packed
    write_task_result(child, task_id, STATUS_COMPLETED, result="published", terminal_origin="model_final",
                      trace_refs={"tool_call_refs": [{"manifest_ref": trace["manifest_ref"],
                                                       "redacted_projection_ref": trace["redacted_projection_ref"]}]})
    copied = copy_child_task_result(parent, {"id": task_id, "drive_root": str(child)})
    copied = retry_child_task_refs(parent, child, task_id)
    assert copied and copied["child_ref_promotion"]["status"] == "complete"
    manifest_ref = copied["trace_refs"]["tool_call_refs"][0]["manifest_ref"]

    members = legacy.task_members(parent, task_id)
    assert members
    pack_path, sidecar = legacy.write_pack(parent, task_id, 1, members)
    legacy.index(parent, pack_path, sidecar)
    for member in members:
        for source in member.get("loose", [])[:1]:  # the copy the old writer read: the gzip, else the placement
            if source.is_file() and source.is_relative_to(parent / "observability/blobs"):
                source.unlink()
    report = prune_headless_task_drives(parent, retention_days=7, now=4_000_000_000.0, live=lambda _task: False)
    assert any(row["task_id"] == task_id for row in report["pruned"])
    assert not child.exists()

    ctx = _ctx(parent)
    meta_result, meta = _call(
        ctx, task_id=task_id, call_id="tool_exact",
        manifest_sha256=manifest_ref["sha256"],
    )
    assert meta_result["status"] == "ok" and "text" not in meta["source"]
    source_result, source = _call(
        ctx, task_id=task_id, call_id="tool_exact",
        manifest_sha256=manifest_ref["sha256"], source_start_char=0,
        source_end_char=meta["source"]["complete_chars"],
    )
    assert source_result["status"] == "ok"
    assert source["source"]["raw_payload_used"] is False
    assert "RAW-SECRET-MUST-NOT-LEAK" not in source["source"]["text"]
    assert "***REDACTED[" in source["source"]["text"]


def test_dispatch_source_stays_on_canonical_plane_when_execution_result_is_selected(tmp_path):
    from ouroboros.tool_call_log import new_invocation, persist_dispatch_source

    task_id = "dispatch-plane"
    execution = prepare_task_drive(tmp_path, task_id, "empty")
    assert execution is not None
    invocation = new_invocation("provider-call", {}, 1)
    persist_dispatch_source(
        {"budget_drive_root": str(tmp_path)}, execution / "logs", task_id,
        invocation, "run_script", {"script": "print('canonical-dispatch')"},
    )
    write_task_result(tmp_path, task_id, "running", result="not final")
    write_task_result(execution, task_id, STATUS_COMPLETED, result="execution final")

    ref = invocation["args_source_ref"]
    result, metadata = _call(
        _ctx(tmp_path), task_id=task_id,
        call_id=ref["call_id"], manifest_sha256=ref["sha256"],
    )
    assert result["status"] == "ok"
    assert metadata["source"]["call_type"] == "tool_dispatch"


def test_selected_retry_call_reads_through_the_original_id_and_nothing_else(tmp_path):
    retry = persist_call(tmp_path, task_id="retry", call_id="tool_retry", call_type="tool_call",
                         payload={"tool": "read_file", "result": "retry bytes"})
    old = persist_call(tmp_path, task_id="original", call_id="tool_old", call_type="tool_call",
                       payload={"tool": "read_file", "result": "superseded bytes"})
    write_task_result(tmp_path, "retry", STATUS_COMPLETED, result="retry answer", terminal_origin="model_final",
                      trace_refs={"tool_call_refs": [{"manifest_ref": retry["manifest_ref"]}]})
    write_task_result(tmp_path, "original", "failed", result="old answer", retry_task_id="retry",
                      trace_refs={"tool_call_refs": [{"manifest_ref": old["manifest_ref"]}]})
    ctx = _ctx(tmp_path)
    digest = retry["manifest_ref"]["sha256"]
    result, metadata = _call(ctx, task_id="original", call_id="tool_retry", manifest_sha256=digest)
    assert result["status"] == "ok", result
    assert metadata["source"]["task_id"] == "retry"
    result, source = _call(ctx, task_id="original", call_id="tool_retry", manifest_sha256=digest,
                           source_start_char=0, source_end_char=metadata["source"]["complete_chars"])
    assert result["status"] == "ok" and "retry bytes" in source["source"]["text"]
    # The superseded attempt's own call is not a second selection behind the retry's answer.
    refused, _ = _call(ctx, task_id="original", call_id="tool_old", manifest_sha256=old["manifest_ref"]["sha256"])
    assert refused["status"] == "blocked" and refused["code"] == "ACCESS_BLOCKED"


def test_read_call_verifies_decoded_task_call_and_family_before_serving_projection(tmp_path):
    task_id = "manifest-identity"
    expected = persist_call(
        tmp_path, task_id=task_id, call_id="expected_call", call_type="tool_call",
        payload={"result": "EXPECTED"},
    )
    foreign_call = persist_call(
        tmp_path, task_id=task_id, call_id="other_call", call_type="tool_call",
        payload={"result": "OTHER-CALL-MUST-NOT-BE-SERVED"},
    )
    wrong_family = persist_call(
        tmp_path, task_id=task_id, call_id="response_in_tool_slot", call_type="llm_response",
        payload={"message": "LLM-RESPONSE-MUST-NOT-BE-SERVED-AS-TOOL"},
    )
    swapped_ref = {
        **foreign_call["manifest_ref"],
        # The published address claims the requested call while its physical
        # manifest and digest belong to another call.
        "call_id": expected["manifest_ref"]["call_id"],
    }
    write_task_result(tmp_path, task_id, STATUS_COMPLETED, result="done", trace_refs={
        "tool_call_refs": [
            {"manifest_ref": swapped_ref},
            {"manifest_ref": wrong_family["manifest_ref"]},
        ],
    })
    ctx = _ctx(tmp_path)

    identity_failed, _data = _call(
        ctx, task_id=task_id, call_id="expected_call",
        manifest_sha256=foreign_call["manifest_ref"]["sha256"],
    )
    family_failed, _data = _call(
        ctx, task_id=task_id, call_id="response_in_tool_slot",
        manifest_sha256=wrong_family["manifest_ref"]["sha256"],
    )
    for failed, forbidden in (
        (identity_failed, "OTHER-CALL-MUST-NOT-BE-SERVED"),
        (family_failed, "LLM-RESPONSE-MUST-NOT-BE-SERVED-AS-TOOL"),
    ):
        assert failed["status"] == "error" and failed["code"] == "TOOL_ERROR"
        assert forbidden not in json.dumps(failed)


@pytest.mark.parametrize("with_raw", [False, True])
def test_existing_manifest_reader_adds_optional_physical_admission_and_size_without_changing_default(tmp_path, with_raw):
    from ouroboros.observability import read_call_manifest_ref

    retained = persist_call(
        tmp_path, task_id="reader-options", call_id="bounded_manifest", call_type="tool_call",
        payload={"result": "visible"},
    )
    ref = retained["manifest_ref"]
    assert read_call_manifest_ref(tmp_path, ref, task_id="reader-options")["call_id"] == "bounded_manifest"
    admitted = []
    bounded = read_call_manifest_ref(
        tmp_path, ref, task_id="reader-options", max_bytes=16 * 1024,
        admit=lambda path: admitted.append(Path(path)), call_types=("tool_call",), with_raw=with_raw,
    )
    if with_raw:
        raw, bounded = bounded
        assert raw == Path(ref["path"]).read_bytes() and json.loads(raw) == bounded
    assert bounded["call_type"] == "tool_call" and admitted == [Path(ref["path"])]
    with pytest.raises(PermissionError, match="controlled admission refusal"):
        read_call_manifest_ref(
            tmp_path, ref, task_id="reader-options", max_bytes=16 * 1024,
            admit=lambda _path: (_ for _ in ()).throw(PermissionError("controlled admission refusal")),
            with_raw=with_raw,
        )
    with pytest.raises(ValueError, match="byte limit"):
        read_call_manifest_ref(tmp_path, ref, task_id="reader-options", max_bytes=8, with_raw=with_raw)
    with pytest.raises(ValueError, match="family mismatch"):
        read_call_manifest_ref(tmp_path, ref, task_id="reader-options", call_types=("llm_response",), with_raw=with_raw)
    with pytest.raises(ValueError, match="identity mismatch"):
        read_call_manifest_ref(tmp_path, ref, task_id="different-task", with_raw=with_raw)


def test_source_range_errors_are_typed_and_raw_only_legacy_manifest_is_unavailable(tmp_path):
    from ouroboros.observability import write_blob, write_call_manifest

    task_id = "source-errors"
    visible = persist_call(tmp_path, task_id=task_id, call_id="visible", call_type="tool_call",
                           payload={"result": "bounded"})
    corrupt = persist_call(tmp_path, task_id=task_id, call_id="corrupt", call_type="tool_call",
                           payload={"result": "must fail verification"})
    raw_ref = write_blob(tmp_path, {"token": "RAW-ONLY"})
    raw_manifest = write_call_manifest(
        tmp_path, task_id=task_id, call_id="raw_only",
        manifest={"call_type": "tool_call", "full_payload_ref": raw_ref, "full_payload_redacted": False},
    )
    as_an_earlier_body_wrote_it(tmp_path)  # loose bodies, so one can be damaged where it lies
    write_task_result(tmp_path, task_id, STATUS_COMPLETED, result="done", trace_refs={
        "tool_call_refs": [
            {"manifest_ref": visible["manifest_ref"]},
            {"manifest_ref": corrupt["manifest_ref"]},
            {"manifest_ref": raw_manifest},
        ],
    })
    ctx = _ctx(tmp_path)
    selector = {"task_id": task_id, "call_id": "visible", "manifest_sha256": visible["manifest_ref"]["sha256"]}
    # A start past the source refuses and names the length to fit a range into. An end past it reads to
    # the source's end and names both ranges, like every reader of the shared range projection.
    invalid, _data = _call(ctx, **selector, source_start_char=10_000, source_end_char=10_001)
    assert invalid["status"] == "error" and invalid["code"] == "TOOL_ARG_ERROR"
    assert "complete_chars" in invalid["message"] and "text" not in _data["source"]
    whole, data = _call(ctx, **selector, source_start_char=0, source_end_char=10_000)
    source = data["source"]
    assert whole["status"] == "ok" and source["requested_range"] == [0, 10_000], whole["message"]
    assert source["end_char"] == source["complete_chars"] == len(source["text"])

    unavailable, _data = _call(
        ctx, task_id=task_id, call_id="raw_only",
        manifest_sha256=raw_manifest["sha256"],
    )
    assert unavailable["status"] == "unavailable" and unavailable["code"] == "LEGACY_UNAVAILABLE"
    assert "no available redacted projection" in unavailable["message"]
    assert "RAW-ONLY" not in json.dumps(unavailable)

    Path(corrupt["redacted_projection_ref"]["path"]).write_bytes(b"corrupt-cas-bytes")
    failed, _data = _call(
        ctx, task_id=task_id, call_id="corrupt",
        manifest_sha256=corrupt["manifest_ref"]["sha256"],
    )
    assert failed["status"] == "error" and failed["code"] == "TOOL_ERROR"
    assert failed["message"] == "Retained call source is unreadable or failed verification."
    assert str(tmp_path) not in json.dumps(failed)


def test_manifest_permission_error_falls_back_but_admission_refusal_does_not(tmp_path, monkeypatch):
    from ouroboros.observability import read_call_manifest_ref
    from ouroboros.observability import write_blob

    retained = persist_call(tmp_path, task_id="task", call_id="call", call_type="tool_call", payload={"result": "ok"})
    ref = retained["manifest_ref"]
    write_blob(tmp_path, Path(ref["path"]).read_text(), kind="txt")
    read = Path.read_bytes
    def denied(path):
        if path == Path(ref["path"]):
            raise PermissionError("filesystem denial")
        return read(path)
    monkeypatch.setattr(Path, "read_bytes", denied)
    assert read_call_manifest_ref(tmp_path, ref, task_id="task")["call_id"] == "call"
    admitted = []
    assert read_call_manifest_ref(tmp_path, ref, task_id="task", admit=admitted.append)["call_id"] == "call"
    assert len(admitted) >= 2
    def refuse(path):
        raise PermissionError("admission denied")
    with pytest.raises(PermissionError, match="admission denied"):
        read_call_manifest_ref(tmp_path, ref, task_id="task", admit=refuse)


def _refusing_files(monkeypatch):
    """The file system's EACCES for the files whose resolved paths the returned set holds, whatever admitted them."""
    import errno

    from ouroboros import evidence_packs

    denied, opened, gunzip = set(), Path.open, evidence_packs.read_loose_gzip

    def refused(path):
        if str(Path(path).resolve()) in denied:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(Path, "open", lambda path, *a, **k: refused(path) or opened(path, *a, **k))
    monkeypatch.setattr(evidence_packs, "read_loose_gzip", lambda path, *a, **k: refused(path) or gunzip(path, *a, **k))
    return denied


def test_a_file_systems_refusal_of_a_manifest_past_admit_is_unreadable_never_a_refusal(tmp_path, monkeypatch):
    """EACCES at a loose manifest or at its retained version, after ``admit`` let that file through, is a read that
    failed now: a plain ``OSError`` naming no path, never the ``PermissionError`` a source reader reports as a refusal
    quoting it (``get_task_result`` answers TOOL_ERROR). ``admit``'s own refusal of either file still propagates as
    itself, and a readable version still serves the exact bytes."""
    import hashlib

    from ouroboros.observability import read_call_manifest_ref, write_blob

    call_id = "tool_read_file_CANARY7f3a9e_0123456789abcdef0123456789abcdef"  # an address that spelled a pasted value
    ref = persist_call(tmp_path, task_id="task", call_id=call_id, call_type="tool_call",
                       payload={"result": "ok"})["manifest_ref"]
    write_task_result(tmp_path, "task", STATUS_COMPLETED, result="done",
                      trace_refs={"tool_call_refs": [{"manifest_ref": ref}]})
    text, manifest_path = Path(ref["path"]).read_text(encoding="utf-8"), str(Path(ref["path"]).resolve())
    denied, admitted = _refusing_files(monkeypatch), []
    denied.add(manifest_path)
    for admit in (None, admitted.append):
        with pytest.raises(OSError, match="unreadable now") as failed:
            read_call_manifest_ref(tmp_path, ref, task_id="task", admit=admit, max_bytes=1 << 20)
        assert not isinstance(failed.value, PermissionError) and "CANARY" not in str(failed.value)
    assert manifest_path in {str(Path(path).resolve()) for path in admitted}  # admitted, then refused by the file system
    answer, _ = _call(_ctx(tmp_path), task_id="task", call_id=call_id, manifest_sha256=ref["sha256"])
    assert (answer["status"], answer["code"]) == ("error", "TOOL_ERROR") and "CANARY" not in answer["message"]
    version_path = str(Path(write_blob(tmp_path, text, kind="txt")["path"]).resolve())  # the manifest's retained version
    raw, manifest = read_call_manifest_ref(tmp_path, ref, task_id="task", admit=admitted.append,
                                           max_bytes=1 << 20, with_raw=True)
    assert hashlib.sha256(raw).hexdigest() == ref["sha256"] and manifest["call_id"] == call_id
    denied.add(version_path)
    with pytest.raises(OSError, match="unreadable now") as failed:
        read_call_manifest_ref(tmp_path, ref, task_id="task", admit=admitted.append, max_bytes=1 << 20)
    assert not isinstance(failed.value, PermissionError)
    for refused in (manifest_path, version_path):
        def refuse(path, refused=refused):  # admit's own refusal of either file
            if str(Path(path).resolve()) == refused:
                raise PermissionError("not admitted")

        with pytest.raises(PermissionError, match="not admitted"):
            read_call_manifest_ref(tmp_path, ref, task_id="task", admit=refuse, max_bytes=1 << 20)


def test_a_late_settlement_the_file_system_refuses_is_unknown_and_never_replaced(tmp_path, monkeypatch):
    """An earlier pair's result (its address spells values pasted into a tool name) that the file system refuses,
    whatever ``admit`` allowed, is unknown, never a refusal: ``get_task_result`` answers TOOL_ERROR quoting nothing of
    it, a healthy copy in the task's retained placement is still read, and ``admit``'s own refusal still ends the read.
    An invocation's own record the file system refuses at the address asked for is never replaced by that earlier pair."""
    from ouroboros.late_tool_results import _record_pairs, late_call_ref, record_call_id
    from tests.test_late_tool_result_delivery import TASK, _record

    invocation, tool, root = "0123456789abcdef0123456789abcdef", 'read_file{"path": "CANARY-7f3a9e"}', tmp_path / "drive"
    opaque, (result_id, timeout_id) = record_call_id("tool_call", invocation), _record_pairs(tool, invocation)[1]
    ref = _record(root, result_id, "tool_call", tool, invocation)
    _record(root, timeout_id, "tool_timeout", tool, invocation)
    write_task_result(root, TASK, STATUS_COMPLETED, result="done")
    denied = _refusing_files(monkeypatch)
    denied.add(str(Path(ref["path"]).resolve()))
    with pytest.raises(OSError, match="unreadable now") as unknown:
        late_call_ref(root, TASK, opaque, ref["sha256"])
    assert not isinstance(unknown.value, PermissionError) and "canary" not in str(unknown.value).lower()
    answer, _ = _call(_ctx(root), task_id=TASK, call_id=opaque, manifest_sha256=ref["sha256"])
    assert (answer["status"], answer["code"]) == ("error", "TOOL_ERROR") and "canary" not in answer["message"].lower()

    def refuse(path):  # admit's own refusal of that same file
        if str(Path(path).resolve()) in denied:
            raise PermissionError("not admitted")

    with pytest.raises(PermissionError, match="not admitted"):
        late_call_ref(root, TASK, opaque, ref["sha256"], admit=refuse)
    placement = root / "task_drives" / TASK  # a healthy copy of the same pair in the task's retained placement
    copy = _record(placement, result_id, "tool_call", tool, invocation)
    _record(placement, timeout_id, "tool_timeout", tool, invocation)
    assert late_call_ref(root, TASK, opaque, ref["sha256"]) == copy
    own = _record(root, opaque, "tool_call", tool, invocation)  # the invocation's own record at the address asked for
    denied.add(str(Path(own["path"]).resolve()))
    with pytest.raises(OSError, match="unreadable now") as unknown:
        late_call_ref(root, TASK, opaque, ref["sha256"])
    assert not isinstance(unknown.value, PermissionError)


def test_retained_source_obeys_resource_and_presence_scope(tmp_path, monkeypatch):
    import ouroboros.presence_authority as presence
    retained = persist_call(tmp_path, task_id="task", call_id="call", call_type="tool_call", payload={"result": "ok"})
    ref = retained["manifest_ref"]
    write_task_result(tmp_path, "task", STATUS_COMPLETED, result="done",
                      trace_refs={"tool_call_refs": [{"manifest_ref": ref}]})
    ctx = _ctx(tmp_path)
    args = {"task_id": "task", "call_id": "call", "manifest_sha256": ref["sha256"]}
    assert _call(ctx, **args)[0]["status"] == "ok"
    for key in ("manifest_ref", "redacted_projection_ref"):
        ctx.task_contract = {"resource_policy": {"protected_artifacts": [{
            "paths": [retained[key]["path"]], "role": "black_box_reference"}]}}
        assert _call(ctx, **args)[0]["status"] == "blocked"
    ctx.task_contract = {}
    assert _call(ctx, **args, presence_scope="own_binding")[0]["status"] == "blocked"
    monkeypatch.setattr(presence, "presence_caller_binding", lambda _ctx: "binding")
    monkeypatch.setattr(presence, "presence_work_refusal", lambda *_a, **_kw: "")
    monkeypatch.setattr(presence, "presence_effective_refusal", lambda *_a, **_kw: "")
    assert _call(ctx, **args, presence_scope="own_binding")[0]["status"] == "ok"
    monkeypatch.setattr(presence, "presence_work_refusal", lambda *_a, **_kw: "outside binding")
    assert _call(ctx, **args, presence_scope="own_binding")[0]["status"] == "blocked"


def test_retained_call_with_legacy_presence_prefixes_uses_its_admitted_loose_copy(tmp_path):
    from ouroboros import observability as obs, task_source_store as tss
    from ouroboros.presence_authority import apply_presence_argument_bindings, presence_ceiling_payload
    from ouroboros.tools.query_data import _read_refusal
    from tests.frozen_presence_capabilities import PresenceResourceTarget
    from tests.test_presence_own_work import _ceiling, _presence, _work

    # New turns mint no per-place ceiling. Exercise compatibility with a frozen
    # carrier and a genuine own-binding result, including the separate manifest grant.
    root, task, visible = tmp_path.resolve(), "presence-copy", "admitted projection"
    call = persist_call(root, task_id=task, call_id="call", call_type="tool_call",
                        payload={"result": visible}, keep_raw=False)
    manifest, projection = call["manifest_ref"], call["redacted_projection_ref"]
    container, loose = tss.call_container_path(root, task), Path(projection["path"])
    raw = obs.container_blob_bytes(root, projection)
    assert raw and projection["compressed_size"] == 0
    assert obs.write_blob_bytes(root, raw)["path"] == str(loose) and loose.is_file()
    _work(root, task, STATUS_COMPLETED, trace_refs={"tool_call_refs": [{"manifest_ref": manifest}]})
    ctx = _ctx(root, presence=_presence())
    args = {"task_id": task, "call_id": "call", "manifest_sha256": manifest["sha256"],
            "source_start_char": 0, "source_end_char": 1000}

    def grant(*prefixes):
        ceiling = _ceiling(*(PresenceResourceTarget("runtime_data", ("read",), prefix) for prefix in prefixes))
        ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(ceiling)}
        return apply_presence_argument_bindings(ctx, "get_task_result", args)

    blobs = "observability/blobs"
    denied = _call(ctx, **grant(blobs))
    _assert_mixed_call_block(denied, visible)
    assert "Presence resource ceiling" in denied[0]["message"]

    scoped = grant("observability/calls", blobs)
    assert scoped["presence_scope"] == "own_binding"
    assert not _read_refusal(ctx, Path(manifest["path"])) and not _read_refusal(ctx, loose)
    assert "Presence resource ceiling" in _read_refusal(ctx, container)
    result, view = _call(ctx, **scoped)
    assert result["status"] == "ok", result
    assert view["source"]["text"].encode("utf-8") == raw and view["source"]["raw_payload_used"] is False
    loose.unlink()
    denied = _call(ctx, **scoped)
    _assert_mixed_call_block(denied, visible)
    assert "Presence resource ceiling" in denied[0]["message"]


@pytest.mark.parametrize("projection_field", ["redacted_projection_ref", "full_payload_ref"])
@pytest.mark.parametrize("protected", ["canonical", "canonical-directory", "recorded", "container", "unrelated", None])
def test_retained_projection_admits_addresses_and_the_container(tmp_path, monkeypatch, projection_field, protected):
    from ouroboros import observability as obs, task_source_store as sources

    root, task_id = tmp_path / "current", "task"
    root.mkdir()
    projection = obs.write_blob(root, {"result": "redacted projection bytes"}, task_id=task_id)
    canonical = Path(projection["path"])
    # An exact saved manifest version can outlive the root where it was authored.
    recorded = tmp_path / "retired" / "observability" / "blobs" / canonical.name
    ref = obs.write_call_manifest(root, task_id=task_id, call_id="moved", manifest={
        "call_type": "tool_call", projection_field: {**projection, "path": str(recorded)},
        "full_payload_redacted": projection_field == "full_payload_ref",
    })
    write_task_result(root, task_id, STATUS_COMPLETED, result="done",
                      trace_refs={"tool_call_refs": [{"manifest_ref": ref}]})
    container = sources.call_container_path(root, task_id)
    assert container.is_file() and not canonical.parent.exists() and not recorded.exists()
    targets = {"canonical": canonical, "canonical-directory": canonical.parent, "recorded": recorded,
               "container": container, "unrelated": root / "unrelated"}
    ctx = _ctx(root)
    if protected is not None:
        ctx.task_contract = {"resource_policy": {"protected_artifacts": [{
            "paths": [str(targets[protected])], "role": "black_box_reference"}]}}
    if protected in ("unrelated", None):
        def without_loose_probe(probe):
            def checked(path, *args, **kwargs):
                assert not path.is_relative_to(recorded.parent), "a saved locator is only a spelling"
                assert protected is not None or not path.is_relative_to(canonical.parent), (
                    "an unrestricted SQLite hit does not consult the old store")
                return probe(path, *args, **kwargs)
            return checked

        for name in ("resolve", "stat", "lstat", "open"):
            monkeypatch.setattr(Path, name, without_loose_probe(getattr(Path, name)))
    elif protected != "container":
        monkeypatch.setattr(obs, "read_blob_ref", lambda *_a, **_kw: pytest.fail("read before address admission"))

    result, view = _call(ctx, task_id=task_id, call_id="moved", manifest_sha256=ref["sha256"],
                         source_start_char=0, source_end_char=1000)
    if protected in ("unrelated", None):
        assert result["status"] == "ok", result
        assert json.loads(view["source"]["text"]) == {"result": "redacted projection bytes"}
    else:
        assert (result["status"], result["code"]) == ("blocked", "ACCESS_BLOCKED"), result
        assert not view["source"] and "redacted projection bytes" not in result["message"]


def test_retained_loose_projection_reads_without_admitting_an_unrelated_call_container(tmp_path):
    import gzip
    import sqlite3
    from contextlib import closing

    from ouroboros import observability as obs, store, task_source_store as sources

    task_id = "mixed-placements"
    first = persist_call(tmp_path, task_id=task_id, call_id="first", call_type="tool_call",
                         payload={"result": "a different record in SQLite"}, keep_raw=False)
    container = sources.call_container_path(tmp_path, task_id)
    assert container.is_file() and first["redacted_projection_ref"]["compressed_size"] == 0
    with store.acquisition_budget(0.2), closing(sqlite3.connect(str(container), isolation_level=None)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM source").fetchone()  # hold a real SQLite read lock through COMMIT
        retained = persist_call(tmp_path, task_id=task_id, call_id="second", call_type="tool_call",
                                payload={"result": "loose projection bytes"}, keep_raw=False)
        reader.execute("ROLLBACK")
    projection, manifest = retained["redacted_projection_ref"], retained["manifest_ref"]
    loose = Path(projection["path"])
    assert projection["compressed_size"] == loose.stat().st_size > 0
    assert obs.container_blob_bytes(tmp_path, projection) is None
    write_task_result(tmp_path, task_id, STATUS_COMPLETED, result="done", trace_refs={"tool_call_refs": [
        {"manifest_ref": first["manifest_ref"]}, {"manifest_ref": manifest},
    ]})

    ctx = _ctx(tmp_path)
    args = {"task_id": task_id, "call_id": "second", "manifest_sha256": manifest["sha256"],
            "source_start_char": 0, "source_end_char": 1000}

    def protect(path):
        ctx.task_contract = {"resource_policy": {"protected_artifacts": [
            {"paths": [str(path)], "role": "black_box_reference"},
        ]}}

    def assert_visible():
        result, view = _call(ctx, **args)
        assert result["status"] == "ok", result
        assert view["source"]["raw_payload_used"] is False
        assert json.loads(view["source"]["text"]) == {"result": "loose projection bytes"}

    def assert_blocked(**address):
        result, view = _call(ctx, **{**args, **address})
        assert (result["status"], result["code"]) == ("blocked", "ACCESS_BLOCKED"), result
        assert not view["source"] and "projection bytes" not in result["message"]

    protect(container)
    assert_visible()
    assert_blocked(call_id="first", manifest_sha256=first["manifest_ref"]["sha256"])

    # A same-length gzip with different bytes cannot satisfy the address. SQLite may later hold an identical copy.
    raw = gzip.decompress(loose.read_bytes())
    loose.write_bytes(gzip.compress(raw.replace(b"loose projection", b"wrong projection")))
    ctx.task_contract = {}
    result, view = _call(ctx, **args)
    assert (result["status"], result["code"]) == ("error", "TOOL_ERROR"), result
    assert not view["source"]
    assert obs.write_blob_bytes(tmp_path, raw, task_id=task_id)["compressed_size"] == 0
    assert_visible()

    # After relocation the exact manifest keeps its old positive hint. The alternate copy must still be admitted.
    protect(loose)
    assert_blocked()  # the addressed projection itself is protected even with a permitted identical SQLite copy
    protect(container)
    loose.unlink()
    assert_blocked()
    ctx.task_contract = {}
    assert_visible()


@pytest.mark.parametrize("spelling", ["configured", "physical", "mounted"])
def test_retained_blob_policy_keeps_the_spellings_of_a_retired_directory(tmp_path, monkeypatch, spelling):
    from ouroboros import observability as obs

    tmp_path = tmp_path.resolve()
    root = tmp_path / "current"
    root.mkdir()
    ctx = _ctx(root)
    configured = tmp_path / "alias" / "retired"
    physical = tmp_path / "physical" / "retired"
    projection = obs.write_blob(root, {"result": "saved projection"}, task_id="task")
    recorded = (configured if spelling == "configured" else physical) / Path(projection["path"]).relative_to(root)
    policy_path = str(configured)
    if spelling == "mounted":
        policy_path = "/kept-store/retired"
        ctx.executor_ref = {"type": "docker_exec", "id": "retained", "container_name": "retained",
                            "workspace_host_path": str(physical.parent), "workspace_backend_path": "/kept-store"}
    ref = obs.write_call_manifest(root, task_id="task", call_id="moved", manifest={
        "call_type": "tool_call", "redacted_projection_ref": {**projection, "path": str(recorded)},
    })
    write_task_result(root, "task", STATUS_COMPLETED, result="done",
                      trace_refs={"tool_call_refs": [{"manifest_ref": ref}]})
    args = {"task_id": "task", "call_id": "moved", "manifest_sha256": ref["sha256"],
            "source_start_char": 0, "source_end_char": 1000}
    resolve = Path.resolve

    def resolve_policy_path(path, *args, **kwargs):
        assert path != recorded, "recorded metadata must not be resolved"
        return resolve(physical if path == configured else path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_policy_path)
    for rule in ({"role": "black_box_reference"}, {"allow": ["execute"]}, {"deny": ["read_bytes"]}):
        ctx.task_contract = {"resource_policy": {"protected_artifacts": [{"paths": [policy_path], **rule}]}}
        result, view = _call(ctx, **args)
        assert (result["status"], result["code"]) == ("blocked", "ACCESS_BLOCKED"), result
        assert not view["source"]
    ctx.task_contract["resource_policy"]["protected_artifacts"][0]["allow"] = ["read_bytes"]
    result, view = _call(ctx, **args)
    assert result["status"] == "ok", result
    assert json.loads(view["source"]["text"]) == {"result": "saved projection"}


@pytest.mark.parametrize(("protected", "late"), [("file", False), ("directory", False), ("directory", True)])
def test_retained_call_admits_a_manifest_versions_address_before_opening_its_container(
    tmp_path, monkeypatch, protected, late,
):
    from ouroboros import evidence_packs, observability as obs
    from ouroboros.late_tool_results import record_call_id

    task_id = "task"
    invocation = "1" * 32
    call_id = record_call_id("tool_call", invocation) if late else "versioned"
    invocation_fields = {"invocation_id": invocation, "tool": "demo", "tool_call_id": "call-late", "task_attempt": 1}
    call = persist_call(tmp_path, task_id=task_id, call_id=call_id, call_type="tool_call",
                        payload={"result": "versioned projection bytes"}, manifest=invocation_fields)
    if late:
        obs.write_call_manifest(tmp_path, task_id=task_id, call_id=record_call_id("tool_timeout", invocation),
                                manifest={"call_type": "tool_timeout", **invocation_fields})
    ref = call["manifest_ref"]
    manifest = Path(ref["path"])
    version = obs.write_blob_bytes(tmp_path, manifest.read_bytes(), kind="txt", task_id=task_id)
    version_path = Path(version["path"])
    assert version["sha256"] == ref["sha256"] and not version_path.parent.exists()
    manifest.unlink()  # only the exact retained version remains
    write_task_result(tmp_path, task_id, STATUS_COMPLETED, result="done",
                      trace_refs={} if late else {"tool_call_refs": [{"manifest_ref": ref}]})
    args = {"task_id": task_id, "call_id": call_id, "manifest_sha256": ref["sha256"],
            "source_start_char": 0, "source_end_char": 1000}
    ctx = _ctx(tmp_path)
    target = version_path if protected == "file" else version_path.parent
    ctx.task_contract = {"resource_policy": {"protected_artifacts": [{
        "paths": [str(target)], "role": "black_box_reference"}]}}
    with monkeypatch.context() as checked:
        checked.setattr(evidence_packs, "blob_bytes", lambda *_a, **_kw: pytest.fail("read before address admission"))
        result, view = _call(ctx, **args)
    assert (result["status"], result["code"]) == ("blocked", "ACCESS_BLOCKED"), result
    assert not view["source"] and "versioned projection bytes" not in result["message"]
    ctx.task_contract = {}
    result, view = _call(ctx, **args)
    assert result["status"] == "ok", result
    assert "versioned projection bytes" in view["source"]["text"]


def test_retained_late_call_uses_exact_loose_manifest_when_container_is_refused(tmp_path):
    from ouroboros import observability as obs, task_source_store as tss
    from ouroboros.late_tool_results import record_call_id

    task, invocation, visible = "late-version", "2" * 32, "late exact result"
    fields = {"invocation_id": invocation, "tool": "demo", "tool_call_id": "late-result", "task_attempt": 1}
    projection = obs.write_blob(tmp_path, {"result": visible})
    manifest = obs.write_call_manifest(tmp_path, task_id=task, call_id=record_call_id("tool_call", invocation),
                                       manifest={"call_type": "tool_call", **fields,
                                                 "redacted_projection_ref": projection})
    obs.write_call_manifest(tmp_path, task_id=task, call_id=record_call_id("tool_timeout", invocation),
                            manifest={"call_type": "tool_timeout", **fields})
    path = Path(manifest["path"])
    version_bytes = path.read_bytes()
    version = obs.write_blob_bytes(tmp_path, version_bytes, kind="txt", task_id=task)
    container, loose = tss.call_container_path(tmp_path, task), Path(version["path"])
    assert version["sha256"] == manifest["sha256"] and not loose.exists()
    assert obs.container_blob_bytes(tmp_path, version) == version_bytes
    path.unlink()
    write_task_result(tmp_path, task, STATUS_COMPLETED, result="done")  # no published call; requires the timeout pair
    ctx = _ctx(tmp_path)
    _assert_mixed_call_block(_mixed_call_read(ctx, task, manifest, container), visible)
    assert obs.write_blob_bytes(tmp_path, version_bytes, kind="txt")["path"] == str(loose)
    result, view = _mixed_call_read(ctx, task, manifest, container)
    assert result["status"] == "ok", result
    assert view["source"]["manifest_sha256"] == manifest["sha256"] and view["source"]["raw_payload_used"] is False
    assert json.loads(view["source"]["text"]) == {"result": visible}
    _assert_mixed_call_block(_mixed_call_read(ctx, task, manifest, loose), visible)


def test_retained_late_call_checks_child_manifest_before_canonical_container(tmp_path):
    from ouroboros import observability as obs, task_source_store as tss
    from ouroboros.late_tool_results import record_call_id

    task, invocation, visible = "late-child", "3" * 32, "late result in retained child"
    child = prepare_task_drive(tmp_path, task, "empty")
    assert child is not None
    call_id = record_call_id("tool_call", invocation)
    fields = {"invocation_id": invocation, "tool": "demo", "tool_call_id": "child-late", "task_attempt": 1}
    obs.write_blob(tmp_path, {"result": "unrelated SQLite row"}, task_id=task)
    container = tss.call_container_path(tmp_path, task)
    projection = obs.write_blob(tmp_path, {"result": visible})
    manifest = obs.write_call_manifest(child, task_id=task, call_id=call_id,
                                      manifest={"call_type": "tool_call", **fields,
                                                "redacted_projection_ref": projection})
    obs.write_call_manifest(child, task_id=task, call_id=record_call_id("tool_timeout", invocation),
                            manifest={"call_type": "tool_timeout", **fields})
    child_manifest = Path(manifest["path"])
    assert container.is_file() and child_manifest.is_file() and child_manifest.is_relative_to(child)
    assert not obs.call_manifest_path(tmp_path, task, call_id).exists()
    write_task_result(tmp_path, task, STATUS_COMPLETED, result="done")  # only the timeout pair can authorize the call

    ctx = _ctx(tmp_path)
    for protected in ((), (container,)):
        result, view = _mixed_call_read(ctx, task, manifest, *protected)
        assert result["status"] == "ok", result
        assert view["source"]["manifest_sha256"] == manifest["sha256"] and view["source"]["raw_payload_used"] is False
        assert json.loads(view["source"]["text"]) == {"result": visible}
        wrong = {**manifest, "sha256": "f" * 64}
        _assert_mixed_call_block(_mixed_call_read(ctx, task, wrong, *protected), visible)

    raw = child_manifest.read_bytes()
    version = obs.write_blob_bytes(tmp_path, raw, kind="txt", task_id=task)
    assert obs.container_blob_bytes(tmp_path, version, task_id=task) == raw
    _assert_mixed_call_block(_mixed_call_read(ctx, task, manifest, child_manifest), visible)


@pytest.mark.parametrize("extra", [{"manifest_sha256": "x"}, {"include_authority": True}, {"view": "answer"}])
def test_call_arguments_refuse_before_selection(tmp_path, monkeypatch, extra):
    import ouroboros.tools.control_task_results as results
    monkeypatch.setattr(results, "load_effective_task_result", lambda *_a: pytest.fail("selected before validation"))
    result, _ = _call(_ctx(tmp_path), **{"task_id": "task", "call_id": "call", "manifest_sha256": "a" * 64, **extra})
    assert result["code"] == "TOOL_ARG_ERROR"


def test_a_source_whose_place_cannot_be_learned_now_is_a_typed_fact_never_unreadable(tmp_path, monkeypatch):
    """A retained call source whose bytes cannot be located now (``EvidenceUnavailable``: the packs catalog
    cannot answer) is neither absent nor damaged: the tool answers ``unavailable`` with the reason and that the
    address stays good, and decides no retry itself. A projection that is gone and a damaged one keep their own
    answers, and once the catalog answers the same call returns the exact bytes."""
    from ouroboros import evidence_packs

    task_id = "unknown-place"
    calls = {name: persist_call(tmp_path, task_id=task_id, call_id=name, call_type="tool_call",
                                payload={"result": f"exact {name} bytes"}) for name in ("retained", "gone", "damaged")}
    as_an_earlier_body_wrote_it(tmp_path)  # loose bodies, so one can be lost and one damaged where it lies
    write_task_result(tmp_path, task_id, STATUS_COMPLETED, result="done", trace_refs={
        "tool_call_refs": [{"manifest_ref": call["manifest_ref"]} for call in calls.values()]})
    Path(calls["gone"]["redacted_projection_ref"]["path"]).unlink()
    Path(calls["damaged"]["redacted_projection_ref"]["path"]).write_bytes(b"corrupt-cas-bytes")
    ctx, digest = _ctx(tmp_path), calls["retained"]["redacted_projection_ref"]["sha256"]
    args = {name: {"task_id": task_id, "call_id": name, "manifest_sha256": call["manifest_ref"]["sha256"]}
            for name, call in calls.items()}
    real = evidence_packs.blob_bytes

    def unlocatable(root, ref, **kwargs):
        if ref.get("sha256") == digest:
            raise evidence_packs.EvidenceUnavailable(
                "evidence_unavailable: the packs catalog cannot answer now", reason="busy")
        return real(root, ref, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(evidence_packs, "blob_bytes", unlocatable)
        answers = {name: _call(ctx, **arguments)[0] for name, arguments in args.items()}
    assert (answers["retained"]["status"], answers["retained"]["code"]) == ("unavailable", "LEGACY_UNAVAILABLE")
    assert answers["retained"]["message"].startswith("evidence_unavailable (busy): "), answers["retained"]
    assert "address stays good" in answers["retained"]["message"]
    assert (answers["gone"]["status"], answers["gone"]["code"]) == ("unavailable", "LEGACY_UNAVAILABLE")
    assert answers["gone"]["message"] == "Retained call has no available redacted projection."
    assert (answers["damaged"]["status"], answers["damaged"]["code"]) == ("error", "TOOL_ERROR")
    assert answers["damaged"]["message"] == "Retained call source is unreadable or failed verification."
    meta_result, meta = _call(ctx, **args["retained"])
    source_result, source = _call(ctx, **args["retained"], source_start_char=0,
                                  source_end_char=meta["source"]["complete_chars"])
    assert meta_result["status"] == source_result["status"] == "ok"
    from ouroboros.evidence_packs import read_loose_gzip
    assert source["source"]["text"] == read_loose_gzip(Path(calls["retained"]["redacted_projection_ref"]["path"])).decode()
