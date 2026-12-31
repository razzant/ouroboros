"""Immutable promotion shares storage without sharing a mutable publication."""

import errno
import gzip
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from ouroboros import headless, observability, source_retention
from tests._legacy_packs import as_an_earlier_body_wrote_it
from tests._packed_read_probe import count_packed_reads
from tests._store_shared import remove_store_tree


@pytest.fixture(params=[None, errno.EXDEV, errno.EPERM, errno.EACCES, errno.EOPNOTSUPP])
def link_error(request, monkeypatch):
    if request.param is not None:
        def unsupported(*_args, **_kwargs):
            raise OSError(request.param, "link unavailable in fixture")
        monkeypatch.setattr(source_retention.os, "link", unsupported)
    return request.param


def test_promoted_blob_shares_inode_or_copies_and_survives_child_removal(tmp_path, link_error):
    parent, task = tmp_path / "canonical", "link-task"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"messages": [{"role": "user", "content": "Retained Ω evidence"}]}
    # A record written whole (a request view is a skeleton placement plus parts: tests/test_shared_views.py).
    call = observability.persist_call(child, task_id=task, call_id="request", call_type="tool_call", payload=payload)
    as_an_earlier_body_wrote_it(child)  # the loose placement this legacy promotion path carries
    original = Path(call["redacted_projection_ref"]["path"])
    compressed, inode = original.read_bytes(), original.stat().st_ino
    _, state = observability.promote_child_task_refs(parent, child, task, {})
    assert state["status"] == "complete" and state["call_inventory_preserved"]
    destination = parent / "observability" / "blobs" / original.name
    assert destination.read_bytes() == compressed
    assert (destination.stat().st_ino == inode) is (link_error is None)
    if observability.posix_private_modes_supported():
        assert destination.stat().st_mode & 0o777 == 0o600
    for root in (parent, child):
        observability.write_blob(root, payload)
    assert original.stat().st_ino == inode and original.read_bytes() == compressed
    assert destination.read_bytes() == compressed
    shutil.rmtree(child)
    _, restored, _ = observability.read_call_payload(parent, task_id=task, call_id="request")
    assert restored == payload


def test_failed_blob_publication_retains_child_until_retry(tmp_path, monkeypatch, link_error):
    from ouroboros import platform_file_rename
    from ouroboros.task_results import write_task_result

    parent, task = tmp_path / "canonical", "failed-placement"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"result": "exact evidence survives failed publication"}
    observability.persist_call(child, task_id=task, call_id="call", call_type="tool", payload=payload)
    as_an_earlier_body_wrote_it(child)  # the loose placement this legacy promotion path carries
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    attempts = []

    def fail_blob_publication(source, destination, _held):
        assert destination.parent == parent / "observability" / "blobs"
        original = child / "observability" / "blobs" / destination.name
        assert source.read_bytes() == original.read_bytes()
        assert (source.stat().st_ino == original.stat().st_ino) is (link_error is None)
        attempts.append(source)
        raise OSError("blob publication failed")

    with monkeypatch.context() as failure:
        failure.setattr(platform_file_rename, "place_content", fail_blob_publication)
        copied = headless.retry_child_task_refs(parent, child, task)
        assert copied["child_ref_promotion"]["status"] == "incomplete"
        assert copied["child_ref_promotion"]["pending_refs"]
        assert headless.remove_subagent_task_drive(parent, task, live=lambda _task: False) is False
        assert child.exists() and attempts and all(not path.exists() for path in attempts)
    copied = headless.retry_child_task_refs(parent, child, task)
    assert copied["child_ref_promotion"]["status"] == "complete"
    assert headless.remove_subagent_task_drive(parent, task, live=lambda _task: False) is True
    assert not child.exists()
    assert observability.read_call_payload(parent, task_id=task, call_id="call")[1] == payload


def test_a_loose_body_enters_its_folder_once_and_by_a_link(tmp_path, monkeypatch, link_error):
    """While a program lists a folder, a rename into it holds every rename of an APFS volume, and any name made or
    removed there stops the folder's look-ups. So both writers of loose bodies, a call's and a promotion's, write
    beneath the folder and link the result; a rename is left to a volume without links and to damaged bytes."""
    parent, task = tmp_path / "canonical", "listed-folder"
    child, blobs = headless.prepare_task_drive(parent, task, "empty"), parent / "observability" / "blobs"
    carried, touched = observability.write_blob(child, {"carried": "Ω"}), []

    def watch(name):
        real = getattr(source_retention.os, name)

        def call(*paths, **kwargs):
            touched.extend((name, Path(path).name) for path in paths if Path(path).parent == blobs)
            return real(*paths, **kwargs)
        monkeypatch.setattr(source_retention.os, name, call)

    for name in ("link", "replace", "rename", "unlink"):
        watch(name)
    written = observability.write_blob(parent, {"written": "Ω"})
    _, state = observability.promote_child_task_refs(parent, child, task,
        {"trace_refs": {"timeout_repeat": {"first": carried}}})
    assert state["status"] == "complete", state
    names = [Path(ref["path"]).name for ref in (written, carried)]
    assert sorted(path.name for path in blobs.iterdir()) == sorted([".staged", *names])
    assert not any((blobs / ".staged").iterdir())
    if link_error is None:
        assert touched == [("link", name) for name in names]
    Path(written["path"]).write_bytes(b"damaged")
    assert observability.write_blob(parent, {"written": "Ω"})["path"] == written["path"]
    assert observability.read_blob_ref(parent, written) == {"written": "Ω"}


def test_a_body_another_writer_placed_first_is_kept(tmp_path, monkeypatch):
    path, link = tmp_path / "body.json.gz", source_retention.os.link

    def raced(source, target):
        shutil.copyfile(source, target)
        return link(source, target)

    monkeypatch.setattr(source_retention.os, "link", raced)
    assert observability._publish_blob_file(path, b"the same bytes") is False
    assert gzip.decompress(path.read_bytes()) == b"the same bytes" and path.stat().st_nlink == 1


def test_promotion_copies_a_body_addressed_in_another_retained_drive(tmp_path):
    parent, task = tmp_path / "canonical", "producing"
    child = headless.prepare_task_drive(parent, task, "empty")
    retained = headless.prepare_task_drive(parent, "earlier", "empty")
    assert source_retention.retained_child_root(parent, retained)
    payload = {"result": "still held beside an earlier producer"}
    ref = observability.write_blob(retained, payload)
    promoted, state = observability.promote_child_task_refs(parent, child, task,
        {"trace_refs": {"timeout_repeat": {"first": ref}}})
    assert state["status"] == "complete", state
    dest = Path(promoted["trace_refs"]["timeout_repeat"]["first"]["path"])
    assert dest.is_relative_to(parent / "observability" / "blobs") and dest.is_file()
    remove_store_tree(child)
    remove_store_tree(retained)
    assert observability.read_blob_ref(parent, {**ref, "path": ""}) == payload


def test_promotion_checks_the_linked_bytes_before_publishing(tmp_path, monkeypatch):
    parent, task = tmp_path / "canonical", "replaced-origin"
    child = headless.prepare_task_drive(parent, task, "empty")
    payload = {"result": "retained before its source changes"}
    ref = observability.write_blob(child, payload)
    original = Path(ref["path"])
    exact = original.read_bytes()
    row = {"trace_refs": {"timeout_repeat": {"first": ref}}}
    calls, link = [], source_retention.os.link

    def changed(source, target):
        if Path(source) == original.resolve():
            calls.append(source)
            original.write_bytes(gzip.compress(b'{"different": true}'))
        return link(source, target)

    with monkeypatch.context() as changing:
        changing.setattr(source_retention.os, "link", changed)
        _, state = observability.promote_child_task_refs(parent, child, task, row)
    assert calls and state["status"] == "incomplete", state
    target = parent / "observability" / "blobs" / original.name
    assert not target.exists() and child.exists()
    original.write_bytes(exact)
    assert observability.promote_child_task_refs(parent, child, task, row)[1]["status"] == "complete"
    remove_store_tree(child)
    assert observability.read_blob_ref(parent, {**ref, "path": ""}) == payload


def test_promotion_refuses_a_loose_link_to_bytes_outside_its_drive(tmp_path, monkeypatch):
    from ouroboros import evidence_packs as packs

    parent, task = tmp_path / "canonical", "producing"
    child = headless.prepare_task_drive(parent, task, "empty")
    foreign = Path(observability.write_blob(tmp_path / "foreign", {"result": "foreign exact body"})["path"])
    ref = {"path": str(child / "observability" / "blobs" / foreign.name), "sha256": foreign.name.split(".")[0],
           "kind": "json", "encoding": "gzip"}
    link = Path(ref["path"])
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(foreign)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    read = packs.read_loose_gzip

    def confined(path, *args, **kwargs):
        assert Path(path).resolve() != foreign.resolve(), "opened a linked source outside the drive"
        return read(path, *args, **kwargs)

    monkeypatch.setattr(packs, "read_loose_gzip", confined)
    _, state = observability.promote_child_task_refs(parent, child, task,
        {"trace_refs": {"timeout_repeat": {"first": ref}}})
    assert state["unavailable_refs"][0]["reason"] == "invalid_scope", state
    assert not (parent / "observability" / "blobs" / foreign.name).exists()


def test_a_retry_after_the_parent_packed_its_copies_reads_each_member_once(tmp_path, monkeypatch):
    """The maintenance retry re-walks a child whose bytes the parent's packer already holds: each member is
    decoded once, as its node's destination proof or a view's own read, never again by the same node."""
    from ouroboros import evidence_packs as packs
    from ouroboros import platform_file_rename
    from ouroboros.task_results import write_task_result
    from tests import _legacy_packs as legacy

    parent, task = tmp_path / "canonical", "packed-retry"
    child = headless.prepare_task_drive(parent, task, "empty")
    messages = [{"role": "system", "content": "SYSTEM Ω " * 16_000}, {"role": "user", "content": "Inspect it."}]
    payloads = {"request": ("llm_request", {"messages": messages, "send_messages": messages, "model": "m"}),
                "response": ("llm_response", {"message": {"role": "assistant", "content": "reading"}}),
                "tool": ("tool_call", {"tool": "read_file", "result": "x" * (160 * 1024)})}  # above any LZMAFile buffer
    for call_id, (call_type, payload) in payloads.items():
        observability.persist_call(child, task_id=task, call_id=call_id, call_type=call_type, payload=payload)
    as_an_earlier_body_wrote_it(child)  # the loose placement this legacy promotion path carries
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    manifest = json.loads(observability.call_manifest_path(child, task, "response").read_text(encoding="utf-8"))
    failing, place = Path(manifest["full_payload_ref"]["path"]).name, platform_file_rename.place_content

    def fail_once(source, destination, held):  # one transient publication keeps the row pending
        if Path(destination).name == failing:
            raise OSError("transient publication failure")
        return place(source, destination, held)

    with monkeypatch.context() as failure:
        failure.setattr(platform_file_rename, "place_content", fail_once)
        assert headless.retry_child_task_refs(parent, child, task)["child_ref_promotion"]["status"] == "incomplete"
    assert legacy.pack_settled(parent)["packed"] == 1  # the parent's copies are pack members only now
    members = {(packs.pack_name(sidecar["task_id"], sidecar["generation"]), member["offset"])
               for _path, sidecar in packs.list_sidecars(parent) for member in sidecar["members"]}
    reads = count_packed_reads(monkeypatch)
    assert headless.retry_child_task_refs(parent, child, task)["child_ref_promotion"]["status"] == "complete"
    # Each member once: a second read rewinds its xz stream; a missing read would be an unverified skip.
    assert reads == Counter(dict.fromkeys(members, 1)), sorted(reads.items())
    remove_store_tree(child)  # the retries opened the child's own store; Windows removes no open file
    for call_id, (_call_type, payload) in payloads.items():
        restored = observability.read_call_payload(parent, task_id=task, call_id=call_id)[1]
        assert restored == json.loads(observability._json_bytes(observability.redact_projection(payload).value))
