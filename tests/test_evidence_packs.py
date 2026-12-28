"""Evidence packs (S5): index cache, resolver chain, A+ restore, unpacker, archive.

Fixture roots are real-shaped: stamped task results, call manifests with gzip CAS refs, context
checkpoint handles stored through ``store_actor_source_bytes``; the packs are written as the retired writer left
them (``tests._legacy_packs``).
"""
from __future__ import annotations

import builtins
import contextlib
import errno
import gc
import gzip
import hashlib
import json
import lzma
import os
import pathlib
import runpy
import sqlite3
import subprocess
import sys
import threading
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ouroboros import evidence_packs as packs
from ouroboros import observability as obs
from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes, task_artifact_dir_path
from tests import _legacy_packs as legacy
from tests._source_store_helpers import delete_source

REPO = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINTS = "source_handles/context_checkpoints"


def _blob(root, raw, kind="json"):
    sha = hashlib.sha256(raw).hexdigest()
    path = root / "observability" / "blobs" / f"{sha}.{kind}.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=1) as fh:
        fh.write(raw)
    return {"kind": kind, "encoding": "gzip", "sha256": sha, "size": len(raw), "path": str(path)}


def _result(root, task_id, status="completed", **fields):
    from ouroboros import store
    from ouroboros.utils import utc_now_iso

    row = {"task_id": task_id, "status": status, "_schema_version": 1, "updated_at": utc_now_iso(), **fields}
    with store.open_store(root, write=True) as txn:
        txn.store_task(row)


def _task(root, task_id, *, status="completed", blobs=3, payloads=None, handle=b"# focus\n" + b"y" * 3000, **fields):
    """A settled-shaped task: manifests referencing gzip blobs plus one context-checkpoint handle
    (``status=None``: the evidence folder alone, of a task the store has no row for)."""
    refs = []
    for i in range(blobs):
        raw = payloads[i] if payloads else json.dumps({"message": {"content": f"answer {task_id} {i} " + "x" * 4000 * (i + 1)}}).encode()
        ref = _blob(root, raw)
        obs.write_call_manifest(root, task_id=task_id, call_id=f"llm_{i}_response",
                                manifest={"call_type": "llm_response", "full_payload_ref": ref})
        refs.append(ref)
    handle_ref = store_actor_source_bytes(root, task_id, category="context_checkpoints",
                                          source_id=f"focus_source_{task_id}", data=handle, extension="md")
    if status is not None:
        _result(root, task_id, status, **fields)
    return refs, handle_ref


def _run(root):
    return legacy.pack_settled(root)


def _loose(ref):
    return pathlib.Path(ref["path"]).exists()


def _handle_path(root, task_id, handle_ref):
    return task_artifact_dir_path(root, task_id, create=False) / handle_ref["path"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    packs._READERS.clear()
    yield data
    packs._READERS.clear()


# ---- format ----------------------------------------------------

def test_dict_size_adapts_between_bounds():
    assert packs.dict_size_for(0) == 4096 and packs.dict_size_for(5000) == 8192
    assert packs.dict_size_for(10 ** 12) == 64 << 20


# ---- the resolver chain ----------------------------------------------------------

def test_readers_resolve_loose_then_pack_and_blob_shared_with_active_task_stays_loose(root):
    refs_a, handle_a = _task(root, "task-a")
    refs_c, _ = _task(root, "task-c", status="running", blobs=1)
    calls_c = root / "observability" / "calls" / "task-c"
    (calls_c / "llm_9_response.json").write_text(json.dumps({"call_id": "llm_9", "full_payload_ref": refs_a[0]}), encoding="utf-8")
    assert _run(root)["packed"] == 1
    assert _loose(refs_a[0]) and not _loose(refs_a[1])  # a blob an active task still references stays loose
    assert _loose(refs_c[0])  # an active task is never packed
    for ref in refs_a:
        assert obs.read_blob_ref(root, ref)["message"]["content"].startswith("answer task-a")
    packed_raw = packs.blob_bytes(root, refs_a[2], expected_kind="json")
    assert hashlib.sha256(packed_raw).hexdigest() == refs_a[2]["sha256"]
    with pytest.raises(ValueError, match="unexpected kind"):
        packs.blob_bytes(root, refs_a[2], expected_kind="bin")
    raw = read_actor_source_bytes(root, "task-a", handle_a)
    assert raw.startswith(b"# focus") and len(raw) == handle_a["size"]
    assert packs.handle_info(root, "task-a", handle_a["path"]) == {"size": handle_a["size"], "sha256": handle_a["sha256"], "loose": False}
    from ouroboros.review_ledger import source_ref_resolvable
    assert source_ref_resolvable(root, "task-a", {"status": "retained", "ref": handle_a})
    assert not source_ref_resolvable(root, "task-a", {"status": "retained", "ref": {**handle_a, "size": handle_a["size"] + 1}})
    from ouroboros.model_send_seal import _read_blob_bytes
    payload, intact = _read_blob_bytes({"full_payload_ref": refs_a[1]})
    assert intact and json.loads(payload)["message"]["content"].startswith("answer task-a 1")
    assert _read_blob_bytes({"full_payload_ref": {**refs_a[1], "sha256": "0" * 64}}) == (None, False)
    txt = _blob(root, b"manifest version bytes", kind="txt")
    (root / "observability" / "calls" / "task-a" / "llm_8_response.json").write_text(
        json.dumps({"call_id": "llm_8", "manifest_version_ref": txt}), encoding="utf-8")
    _run(root)
    assert not _loose(txt)
    from ouroboros.source_retention import manifest_version_ref
    assert packs.blob_bytes(root, manifest_version_ref(root, txt["sha256"])) == b"manifest version bytes"
    # directory listing and read_file see the packed handle beside loose ones
    from ouroboros.tools.core_file_tools import _list_dir, _read_source_text
    store_dir = task_artifact_dir_path(root, "task-a", create=False) / CHECKPOINTS
    listed = _list_dir(task_artifact_dir_path(root, "task-a", create=False), CHECKPOINTS)
    assert listed == [str(pathlib.PurePosixPath(CHECKPOINTS) / pathlib.PurePosixPath(handle_a['path']).name)]  # slashes on any OS
    extent = {}
    assert _read_source_text(store_dir / pathlib.PurePosixPath(handle_a["path"]).name, extent).startswith("# focus")
    assert extent["source_revision"] == handle_a["sha256"] and not _handle_path(root, "task-a", handle_a).exists()


def test_a_read_a_pack_answers_counts_in_its_window_and_a_loose_read_does_not(root):
    """``packed_reads`` in a measured window's ``work`` (a round receipt's): a blob read a pack answered counts once;
    a read of the loose file adds no key."""
    from ouroboros.context_timing import measured_sections, section_spans

    refs, _ = _task(root, "task-a", blobs=1)
    with measured_sections():
        assert packs.blob_bytes(root, refs[0])
        loose = section_spans()["work"]
    _run(root)
    with measured_sections():
        assert packs.blob_bytes(root, refs[0])
        packed = section_spans()["work"]
    assert "packed_reads" not in loose and packed.get("packed_reads") == 1, (loose, packed)


def test_salvage_and_task_finalization_selectors_read_packed_evidence(root):
    expected = "archived answer from task-a"
    refs, handle = _task(root, "task-a", blobs=2,
                         payloads=[json.dumps({"message": {"content": text}}).encode() for text in ("", expected)])
    assert _run(root)["packed"] == 1
    assert not any(_loose(ref) for ref in refs)
    assert obs.latest_llm_response_text(root, "task-a") == expected

    own = obs.call_manifest_path(root, "task-a", "llm_1_response")
    assert obs.call_manifest_path(root, "task-a_", "llm_1_response") == own
    assert obs.latest_llm_response_text(root, "task-a_") == ""

    own.rename(own.with_name("llm_wrong_response.json"))
    assert obs.read_blob_ref(root, refs[1], task_id="task-a")["message"]["content"] == expected
    assert obs.latest_llm_response_text(root, "task-a") == ""

    from ouroboros.task_finalization import focus_source_projection
    projection = focus_source_projection(root, "task-a", {"focus": None}, sha256=handle["sha256"])
    assert projection.get("status") != "unavailable", projection
    assert projection["complete_sha256"] == handle["sha256"] and projection["complete_chars"] == handle["size"]


def test_saving_a_packed_handle_again_extracts_no_loose_file_and_reads_the_same_bytes(root):
    _, handle = _task(root, "task-a", blobs=1)
    _run(root)
    assert not _handle_path(root, "task-a", handle).exists()
    again = store_actor_source_bytes(root, "task-a", category="context_checkpoints", source_id="focus_source_task-a",
                                     data=b"# focus\n" + b"y" * 3000, extension="md")
    assert again["sha256"] == handle["sha256"] and not _handle_path(root, "task-a", handle).exists()
    assert read_actor_source_bytes(root, "task-a", again) == b"# focus\n" + b"y" * 3000  # a container row may hold it too


def test_retained_child_root_packs_serve_predecessor_lookups(root):
    child = root / "task_drives" / "task-a"
    child.mkdir(parents=True)
    refs, handle = _task(child, "task-a", blobs=1)
    _result(root, "task-a", child_drive_root=str(child))
    _run(child)
    assert not _loose(refs[0]) and not _handle_path(child, "task-a", handle).exists()
    assert obs.read_blob_ref(root, refs[0])["message"]["content"].startswith("answer")  # the ref names the child root
    assert read_actor_source_bytes(root, "task-a", handle).startswith(b"# focus")  # the retained walk reaches the pack
    from ouroboros.source_retention import retained_actor_source_read_target
    target = retained_actor_source_read_target(root, "task-a", handle["path"])
    assert target is not None and target.read_bytes().startswith(b"# focus")


def test_admission_sees_every_physical_blob_source_and_its_refusal_is_never_a_miss(root):
    child = root / "task_drives" / "task-a"
    child.mkdir(parents=True)
    refs, _ = _task(child, "task-a", blobs=1)
    _result(root, "task-a", child_drive_root=str(child))
    _run(child)
    seen = []
    assert obs.read_blob_ref(root, refs[0], admit=seen.append)["message"]["content"].startswith("answer")
    loose = pathlib.Path("observability", "blobs", f"{refs[0]['sha256']}.json.gz")
    assert seen == [root / loose, child / loose, child / "observability" / "packs" / "task-a.xz"]
    for refused in seen:  # raised outside the OSError handlers: never absence, corruption or a later candidate

        def admit(path, refused=refused):
            if path == refused:
                raise PermissionError(f"refused {path}")

        with pytest.raises(PermissionError, match="refused"):
            obs.read_blob_ref(root, refs[0], admit=admit)
    assert obs.read_blob_ref(root, refs[0])["message"]["content"].startswith("answer")  # no callback: unchanged


@pytest.mark.parametrize("source", ["container", "loose", "shared", "pack"])
def test_blob_witness_names_the_copy_that_verified_not_a_same_named_file(root, source):
    from ouroboros import task_source_store as tss

    task = "body-placement"
    payload = {"messages": [{"role": "user", "content": "a saved request"}]}
    raw = obs._json_bytes(payload)
    ref = obs.write_blob_bytes(root, raw, task_id=task)
    container = tss.call_container_path(root, task)
    loose = pathlib.Path(ref["path"])
    if source == "loose":
        _blob(root, raw)
    else:
        loose.parent.mkdir(parents=True, exist_ok=True)
        loose.write_bytes(gzip.compress(b"corrupt contents"))
    if source == "shared":
        obs.write_shared_blob(root, payload, {})
    if source == "pack":
        legacy.write_pack(root, task, 1, [legacy.member(raw)])
    if source != "container":
        container.write_bytes(b"damaged SQLite container")

    witness, admitted = [], []
    assert packs.blob_bytes(root, ref, admit=admitted.append, _source_out=witness) == raw
    expected = {"container": container, "loose": loose, "shared": packs.shared_placement_path(root, ref["sha256"]), "pack": None}
    assert witness == [(root, expected[source], None, source == "loose")]
    assert admitted[0] == container
    if source == "container":
        assert admitted == [container]
    refused = PermissionError("test callback refuses the physical file")

    def deny(path):
        if path == admitted[-1]:
            raise refused

    witness.clear()
    with pytest.raises(PermissionError) as caught:
        packs.blob_bytes(root, ref, admit=deny, _source_out=witness)
    assert caught.value is refused and witness == []


@pytest.mark.parametrize("case", ["whole", "view", "child-whole", "child-view", "missing", "corrupt",
                                  "unreadable", "private-part", "container-ref", "loose-refused",
                                  "view-refused", "part-refused"])
def test_checked_blob_selects_the_physical_copy_before_admission(root, monkeypatch, case):
    from ouroboros import task_source_store as tss

    task = "checked-placement"
    payload = {"messages": [{"role": "user", "content": "saved request"}]}
    raw, parts = obs._json_bytes(payload), {}
    container_ref = obs.write_blob_bytes(root, raw, task_id=task)
    container = tss.call_container_path(root, task)
    drive = root
    if case.startswith("child-"):
        drive = root / "task_drives" / task
        drive.mkdir(parents=True)
        _result(root, task, child_drive_root=str(drive))
        obs.write_blob_bytes(drive, b'{"unrelated": true}', task_id=task)
    view = case in {"view", "child-view", "private-part", "view-refused", "part-refused"}
    ref = obs.write_shared_blob(drive, payload, parts) if view else obs.write_blob_bytes(drive, raw)
    assert ref["compressed_size"] > 0 and container_ref["compressed_size"] == 0
    # An immutable or promoted ref may still claim SQLite, or have no hint at all.
    ref = {**ref, "task_id": task, "compressed_size": 0}
    if case.startswith("child-"):
        del ref["compressed_size"]
    options = {} if case == "container-ref" else {"prefer_loose": True}
    loose = pathlib.Path(ref["path"])
    physical = packs.shared_placement_path(drive, ref["sha256"]) if view else loose
    if view:
        assert len(parts) == 1 and physical.is_file() and not loose.exists()
        part = drive / "observability" / "blobs" / f"{next(iter(parts))}.json.gz"
    if case == "missing":
        loose.unlink()
    elif case == "corrupt":
        loose.write_bytes(gzip.compress(b'wrong'))
    elif case == "private-part":
        obs.write_parts(root, {next(iter(parts)): gzip.decompress(part.read_bytes())}, task_id=task)
        part.unlink()
    elif case == "container-ref":
        ref = container_ref
        monkeypatch.setattr(packs, "read_loose_gzip", lambda *_: pytest.fail("read loose before admitting SQLite"))

    # A denial that looks like a miss must still stop the lookup, including during a splice.
    denied = (physical if case in {"loose-refused", "view-refused"} else part if case == "part-refused" else container)
    denial = FileNotFoundError("fixture physical admission refusal")
    opened, seen, witness = [], [], []
    open_gzip = gzip.open

    def admit(path):
        seen.append(path)
        if path == denied or path == tss.call_container_path(drive, task):
            raise denial

    def observe_open(path, *args, **kwargs):
        opened.append(path)
        assert path in seen
        if case == "unreadable" and path == physical:
            raise PermissionError(errno.EACCES, "fixture cannot open an admitted file")
        return open_gzip(path, *args, **kwargs)

    monkeypatch.setattr(gzip, "open", observe_open)
    if case in {"whole", "view", "child-whole", "child-view"}:
        assert packs.blob_bytes(root, ref, admit=admit, _source_out=witness, **options) == raw
        assert witness == [(drive, physical, None, not view)]
        assert opened == seen == ([physical, part] if view else [physical])
    else:
        with pytest.raises(FileNotFoundError) as caught:
            packs.blob_bytes(root, ref, admit=admit, _source_out=witness, **options)
        assert caught.value is denial and seen[-1] == denied and not witness
        assert denied not in opened
        expected_opens = [physical] if case in {"corrupt", "unreadable", "private-part", "part-refused"} else []
        assert opened == expected_opens


def test_generic_blob_admission_keeps_container_first_despite_a_positive_size_hint(root, monkeypatch):
    from ouroboros import task_source_store as tss

    task, raw = "generic-admission", b'{"result":"exact copy"}'
    container_ref = obs.write_blob_bytes(root, raw, task_id=task)
    ref = obs.write_blob_bytes(root, raw)
    container = tss.call_container_path(root, task)
    assert ref["sha256"] == container_ref["sha256"] and ref["compressed_size"] > 0
    assert pathlib.Path(ref["path"]).is_file() and obs.container_blob_bytes(root, container_ref) == raw
    refused, seen, witness = PermissionError("fixture service stops the read"), [], []

    def admit(path):
        seen.append(path)
        if path == container:
            raise refused

    monkeypatch.setattr(packs, "read_loose_gzip", lambda *_a, **_kw: pytest.fail("loose read preceded the container"))
    with pytest.raises(PermissionError) as caught:
        packs.blob_bytes(root, ref, task_id=task, admit=admit, _source_out=witness)
    assert caught.value is refused and seen == [container] and not witness
    seen.clear()
    assert packs.blob_bytes(root, ref, task_id=task, admit=seen.append, _source_out=witness) == raw
    assert seen == [container] and witness == [(root, container, None, False)]


@pytest.mark.parametrize("indexed", [False, True], ids=["own-only", "own-and-index"])
def test_reader_can_skip_own_sidecar_without_discarding_shared_index(root, monkeypatch, indexed):
    task, raw = "packed-placement", b'{"part": "retained"}'
    ref = {"sha256": hashlib.sha256(raw).hexdigest(), "kind": "json", "encoding": "gzip", "size": len(raw)}
    legacy.index(root, *legacy.write_pack(root, "unrelated", 1, [legacy.member(b'{}')]))
    pack, sidecar = legacy.write_pack(root, task, 1, [legacy.member(raw)])
    if indexed:
        legacy.index(root, pack, sidecar)
    witness = []
    assert packs.blob_bytes(root, ref, task_id=task, _source_out=witness) == raw
    assert witness == [(root, None, None, False)]
    witness.clear()
    monkeypatch.setattr(packs, "_own_placements", lambda *a, **kw: pytest.fail("visited a private sidecar"))
    if indexed:
        assert packs.blob_bytes(root, ref, task_id=task, _allow_own=False, _source_out=witness) == raw
        assert witness == [(root, None, None, True)]
    else:
        with pytest.raises(FileNotFoundError):
            packs.blob_bytes(root, ref, task_id=task, _allow_own=False, _source_out=witness)
        assert not witness


@pytest.mark.parametrize("lock", ["thread", "process"])
@pytest.mark.parametrize("outcome", ["loose", "retry", "busy", "miss"])
def test_container_contention_probes_other_copies_before_one_demand_retry(root, monkeypatch, lock, outcome):
    from ouroboros import store, task_source_store as tss

    task, raw = "contended-call", b'{"result": "saved"}'
    obs.write_blob_bytes(root, raw, task_id=task)
    raw = b'{"result": "unwritten"}' if outcome == "miss" else raw
    ref = (_blob(root, raw) if outcome == "loose" else
           {"sha256": hashlib.sha256(raw).hexdigest(), "kind": "json", "encoding": "gzip", "size": len(raw)})
    container, waits = tss.call_container_path(root, task), []

    def blocked(path, timeout):
        if path != container:
            return False
        waits.append(timeout)
        return timeout == 0 or outcome == "busy"

    if lock == "thread":
        real = tss._db_lock

        @contextlib.contextmanager
        def thread_lock(path, *, timeout_sec):
            if blocked(path, timeout_sec):
                raise tss.ContainerLockBusy(errno.EAGAIN, "fixture thread lock unavailable")
            with real(path, timeout_sec=timeout_sec) as held:
                yield held

        monkeypatch.setattr(tss, "_db_lock", thread_lock)
    else:
        monkeypatch.setattr(tss, "_storage_tier", lambda *_: store.TIER_NAME)

        @contextlib.contextmanager
        def process_lock(path, *, create_parent, timeout_sec):
            if blocked(path, timeout_sec):
                raise tss.ContainerLockBusy(errno.EAGAIN, "fixture process lock unavailable")
            yield True

        monkeypatch.setattr(tss, "_container_lock", process_lock)

    witness = []
    with store.acquisition_budget(1):
        if outcome == "busy":
            with pytest.raises(packs.EvidenceUnavailable) as caught:
                packs.blob_bytes(root, ref, task_id=task, _source_out=witness)
            assert caught.value.reason == "busy" and packs.evidence_read_contended(caught.value)
            assert not witness
        elif outcome == "miss":
            with pytest.raises(FileNotFoundError):
                packs.blob_bytes(root, ref, task_id=task, _source_out=witness)
            assert not witness
        else:
            assert packs.blob_bytes(root, ref, task_id=task, _source_out=witness) == raw
            path = pathlib.Path(ref["path"]) if outcome == "loose" else container
            assert witness == [(root, path, None, outcome == "loose")]
    assert waits[0] == 0
    if outcome == "loose":
        assert len(waits) == 1
    else:
        assert len(waits) == 2 and 0 < waits[1] <= 1


@pytest.mark.parametrize("mode", ["container-only", "both-copies", "damaged-loose", "default-blob", "default-call"])
def test_opt_in_container_wait_prefers_verified_container_over_loose(root, monkeypatch, mode):
    from ouroboros import store, task_source_store as tss

    task, raw = "contended-call", b'{"result":"saved"}'
    ref = obs.write_blob_bytes(root, raw, task_id=task)
    container, loose = tss.call_container_path(root, task), pathlib.Path(ref["path"])
    if mode in ("both-copies", "default-blob", "default-call"):
        _blob(root, raw)
    elif mode == "damaged-loose":
        loose.parent.mkdir(parents=True, exist_ok=True)
        loose.write_bytes(gzip.compress(b'wrong'))

    if mode == "default-call":
        obs.write_call_manifest(root, task_id=task, call_id="earlier", manifest={"full_payload_ref": ref})
    opt_in = not mode.startswith("default-")
    waits, witness, admitted = [], [], []
    entering, real_lock = threading.Event(), tss._db_lock

    def observe_lock(path, *, timeout_sec):
        assert path == container
        waits.append(timeout_sec)
        if opt_in:
            assert 0 < timeout_sec <= 1
        else:
            assert timeout_sec == 0
        entering.set()
        return real_lock(path, timeout_sec=timeout_sec)

    monkeypatch.setattr(tss, "_db_lock", observe_lock)
    if opt_in:
        for name in ("read_loose_gzip", "_shared_whole"):
            monkeypatch.setattr(packs, name, lambda *a, **kw: pytest.fail("checked a loose copy while waiting"))

    def read():
        with store.acquisition_budget(1):
            if mode == "default-call":
                _, payload, _ = obs.read_call_payload(root, task_id=task, call_id="earlier")
                assert payload == json.loads(raw)
                return raw
            return packs.blob_bytes(root, ref, admit=admitted.append, _source_out=witness,
                                    **({"wait_container": True} if opt_in else {}))

    with ThreadPoolExecutor(max_workers=1) as executor:
        with real_lock(container):
            result = executor.submit(read)
            if opt_in:
                assert entering.wait(10), "reader did not reach the busy container"
            else:
                assert result.result(timeout=10) == raw, "default read owes no wait when loose answers"
        assert result.result(timeout=10) == raw
    assert len(waits) == 1
    if mode != "default-call":
        assert witness == [(root, container if opt_in else loose, None, not opt_in)]
        assert admitted == ([container] if opt_in else [container, loose])


def test_opt_in_container_wait_propagates_admission_refusal_before_waiting(root, monkeypatch):
    from ouroboros import task_source_store as tss

    task, raw = "contended-call", b'{"result":"saved"}'
    ref = obs.write_blob_bytes(root, raw, task_id=task)
    _blob(root, raw)  # a valid alternate may not turn the refusal into a miss
    refused = PermissionError("container read refused")
    admitted, witness = [], []

    def admit(path):
        admitted.append(path)
        raise refused

    monkeypatch.setattr(tss, "_db_lock", lambda *a, **kw: pytest.fail("waited before admission"))
    with pytest.raises(PermissionError) as caught:
        packs.blob_bytes(root, ref, wait_container=True, admit=admit, _source_out=witness)
    assert caught.value is refused
    assert admitted == [tss.call_container_path(root, task)] and not witness


@pytest.mark.parametrize(("loose_copy", "outer_deadline"), [
    (False, None), (True, None), (False, 100.25),
], ids=["busy-unanswered", "busy-loose-fallback", "caller-deadline"])
def test_opt_in_container_wait_spends_one_budget_across_fallback(root, monkeypatch, loose_copy, outer_deadline):
    import time

    from ouroboros import store, store_access, store_connections, task_source_store as tss

    task, raw = "contended-call", b'{"result":"saved"}'
    ref = obs.write_blob_bytes(root, raw, task_id=task)
    if loose_copy:
        _blob(root, raw)
    packs.packs_dir(root).mkdir(exist_ok=True)  # the fallback reaches the index even though that index cannot answer
    container, real_lock = tss.call_container_path(root, task), tss._db_lock
    clock, waits, index_waits, witness = [100.0], [], [], []
    fake_time = SimpleNamespace(monotonic=lambda: clock[0], sleep=time.sleep)
    for module in (store, store_access, store_connections):
        monkeypatch.setattr(module, "time", fake_time)
    real_name_lock = store.name_lock

    def expire_lock(path, *, timeout_sec):
        assert path == container and 0 < timeout_sec <= 1
        waits.append(timeout_sec)
        # Advance the clock to the budget boundary; the original lock still raises ContainerLockBusy.
        clock[0] += timeout_sec
        return real_lock(path, timeout_sec=0)

    def observe_index(drive, name, *, timeout_sec, **kwargs):
        if name == packs.INDEX_LOCK_NAME:
            index_waits.append(timeout_sec)
            # An index still unavailable after the container's whole allowance has been spent.
            raise store.StoreBusy("fixture index lock is held", reason="contention", lock_name=name)
        return real_name_lock(drive, name, timeout_sec=timeout_sec, **kwargs)

    monkeypatch.setattr(tss, "_db_lock", expire_lock)
    monkeypatch.setattr(store, "name_lock", observe_index)

    def read():
        deadline = store_access.acquisition_until(outer_deadline) if outer_deadline is not None else contextlib.nullcontext()
        with store.acquisition_budget(1), deadline:
            return packs.blob_bytes(root, ref, wait_container=True, _source_out=witness)

    with ThreadPoolExecutor(max_workers=1) as executor, real_lock(container):
        result = executor.submit(read)
        if loose_copy:
            assert result.result(timeout=10) == raw
            assert witness == [(root, pathlib.Path(ref["path"]), None, True)] and index_waits == []
        else:
            with pytest.raises(packs.EvidenceUnavailable) as caught:
                result.result(timeout=10)
            assert caught.value.reason == "busy" and packs.evidence_read_contended(caught.value)
            assert not witness and index_waits == [0]
    assert waits == ([0.25] if outer_deadline is not None else [1.0])


@pytest.mark.parametrize("copy", ["valid", "wrong-digest", "missing"])
def test_opt_in_container_wait_keeps_absence_and_loose_integrity_distinct(root, copy):
    from ouroboros import task_source_store as tss

    task, raw = "contended-call", b'{"result":"saved"}'
    ref = obs.write_blob_bytes(root, raw, task_id=task)
    assert delete_source(root, task, obs.call_body_name(ref["sha256"], "json"),
                         container_path=tss.call_container_path(root, task))
    loose = pathlib.Path(ref["path"])
    if copy == "valid":
        _blob(root, raw)
    elif copy == "wrong-digest":
        loose.parent.mkdir(parents=True, exist_ok=True)
        loose.write_bytes(gzip.compress(raw.replace(b"saved", b"other")))  # valid gzip and size, different digest

    witness = []
    if copy == "valid":
        assert packs.blob_bytes(root, ref, wait_container=True, _source_out=witness) == raw
        assert witness == [(root, loose, None, True)]
    else:
        with pytest.raises(packs.EvidenceCorrupt if copy == "wrong-digest" else FileNotFoundError) as caught:
            packs.blob_bytes(root, ref, wait_container=True, _source_out=witness)
        assert not packs.evidence_read_contended(caught.value) and not witness


def test_opt_in_container_wait_does_not_report_contention_for_an_io_error(root, monkeypatch):
    ref = obs.write_blob_bytes(root, b'{"result":"saved"}', task_id="contended-call")
    io_error = OSError(errno.EIO, "container read failed")

    def unreadable(*args, **kwargs):
        raise io_error

    witness = []
    monkeypatch.setattr(obs, "container_blob_bytes", unreadable)
    with pytest.raises(packs.EvidenceUnavailable) as caught:
        packs.blob_bytes(root, ref, wait_container=True, _source_out=witness)
    assert caught.value.reason == "unreadable" and caught.value.__cause__ is io_error
    assert not packs.evidence_read_contended(caught.value) and not witness


@pytest.mark.parametrize("refuse", [False, True], ids=["container-io", "admit"])
def test_container_retry_keeps_an_unanswered_read_or_propagates_admit(root, monkeypatch, refuse):
    from ouroboros import store, task_source_store as tss

    task = "contended-call"
    ref = obs.write_blob_bytes(root, b'{"result":"saved"}', task_id=task)
    container, waits, witness = tss.call_container_path(root, task), [], []
    unavailable = OSError(errno.EIO, "fixture read failed")
    refused = PermissionError("fixture admission refused")

    def admit(path):
        if refuse and path == container and waits:
            raise refused

    @contextlib.contextmanager
    def blocked(path, *, timeout_sec):
        assert path == container
        waits.append(timeout_sec)
        if timeout_sec == 0:
            raise tss.ContainerLockBusy(errno.EAGAIN, "fixture probe unavailable")
        raise unavailable
        yield  # pragma: no cover - context manager always refuses

    monkeypatch.setattr(tss, "_db_lock", blocked)
    with store.acquisition_budget(1), pytest.raises(OSError) as caught:
        packs.blob_bytes(root, ref, admit=admit, _source_out=witness)
    assert not witness and waits[0] == 0
    if refuse:
        assert caught.value is refused and len(waits) == 1
    else:
        assert type(caught.value) is packs.EvidenceUnavailable
        assert caught.value.reason == "unreadable" and caught.value.__cause__ is unavailable
        assert packs.evidence_read_contended(caught.value) and len(waits) == 2 and 0 < waits[1] <= 1


def test_default_container_miss_shares_one_deadline_for_loose_view_parts(root, monkeypatch):
    import time

    from ouroboros import store, store_access, store_connections, task_source_store as tss

    task = "miss-before-two-waits"
    payload = {"messages": [{"content": text} for text in ("first busy part", "second busy part")]}
    parts = {}
    ref = obs.write_shared_blob(root, payload, parts)
    for message in payload["messages"]:
        obs.write_blob(root, message, task_id=task)
    for digest in parts:
        (root / "observability" / "blobs" / f"{digest}.json.gz").unlink()
    clock, waits, probes = [100.0], [], []
    fake_time = SimpleNamespace(monotonic=lambda: clock[0], sleep=time.sleep)
    for module in (store, store_access, store_connections):
        monkeypatch.setattr(module, "time", fake_time)
    lock = tss._db_lock
    monkeypatch.setattr(tss, "_storage_tier", lambda *_: store.TIER_ENFORCED)

    def sequential_contention(path, *, timeout_sec):
        assert path == tss.call_container_path(root, task)
        if timeout_sec:
            waits.append(timeout_sec)
            clock[0] += min(0.75, timeout_sec)  # first part consumes most of the view's allowance
        else:
            probes.append(path)
            if len(probes) > 1:
                raise tss.ContainerLockBusy(errno.EAGAIN, "part is busy at its nonblocking probe")
        return lock(path, timeout_sec=0)

    monkeypatch.setattr(tss, "_db_lock", sequential_contention)
    with store.acquisition_budget(1):
        assert packs.blob_bytes(root, ref, task_id=task) == obs._json_bytes(payload)
    assert len(probes) == 3 and waits == [1.0, 0.25]


@pytest.mark.parametrize("case", ["missing", "retained", "damaged", "container-io", "shared-admit"])
def test_a_kept_miss_or_damage_never_keeps_the_read_alive(root, monkeypatch, case):
    """A miss or a damaged loose copy is kept while later candidates are tried, and its traceback holds
    the reader's frame; a frame still holding it is a cycle that keeps the caller's ``admit`` callback
    (and, through the callers' frames, their payloads) until a GC pass. With the collector off, every
    exit frees the callback with its last reference (the final raise; a pack or a retained root after a
    miss; a pack after damage; loose after a wrapped container I/O failure), and the raise keeps its traceback."""
    drive = root / "task_drives" / "task-a" if case == "retained" else root
    drive.mkdir(parents=True, exist_ok=True)
    refs, _ = _task(drive, "task-a", blobs=1)
    raw = gzip.decompress(pathlib.Path(refs[0]["path"]).read_bytes())
    loose = root / "observability" / "blobs" / f"{refs[0]['sha256']}.json.gz"
    options = {}
    if case == "missing":
        loose.unlink()  # nothing loose and no pack anywhere
        expected = [loose]
    elif case == "retained":
        _result(root, "task-a", child_drive_root=str(drive))  # this root misses; its retained child holds it
        expected = [loose, pathlib.Path(refs[0]["path"])]
    elif case == "shared-admit":
        payload = {"messages": [{"content": "a loose skeleton to refuse"}]}
        refs[0] = obs.write_shared_blob(root, payload, {})
        digest = refs[0]["sha256"]
        expected = [root / "observability" / "blobs" / f"{digest}.json.gz", packs.shared_placement_path(root, digest)]
    elif case == "container-io":
        from ouroboros import task_source_store as tss

        obs.write_blob_bytes(root, raw, task_id="task-a")
        expected = [tss.call_container_path(root, "task-a"), loose]
        options = {"task_id": "task-a", "wait_container": True}

        def fail_lock(path, *, timeout_sec):
            assert path == expected[0]
            raise OSError(errno.EIO, "fixture container read failed")

        monkeypatch.setattr(tss, "_db_lock", fail_lock)
    else:
        _run(root)  # the pack holds the bytes, the loose copy is gone
        if case == "damaged":
            loose.write_bytes(b"damaged")  # not gzip: damage, never a miss
        expected = [loose, root / "observability" / "packs" / "task-a.xz"]
    admitted = []

    def admit(path):
        admitted.append(path)
        if case == "shared-admit" and path == expected[-1]:
            raise PermissionError("fixture refuses the shared placement")

    watched, enabled = weakref.ref(admit), gc.isenabled()
    gc.disable()  # only reference counting frees now, so a cycle stays alive and visible
    try:
        try:
            read = packs.blob_bytes(root, refs[0], admit=admit, **options)
        except FileNotFoundError as error:  # facts only: the error must not outlive this block
            read = (os.fspath(error.filename), {entry.name for entry in traceback.extract_tb(error.__traceback__)})
        except PermissionError as error:
            read = str(error), {entry.name for entry in traceback.extract_tb(error.__traceback__)}
        del admit
        freed = watched() is None
    finally:
        if enabled:
            gc.enable()
    assert admitted == expected
    if case == "missing":  # the first miss itself, its traceback down to the reader intact
        assert read[0] == os.fspath(loose) and "read_loose_gzip" in read[1]
    elif case == "shared-admit":
        assert read[0] == "fixture refuses the shared placement" and "admit" in read[1]
    else:
        assert read == raw
    assert freed, "a kept error held the reader's frame and with it the caller's callback"


# ---- damage, index cache --------------------------------------------

@pytest.mark.parametrize("code", [5, 6, 517, 262, 10, None],
                         ids=["busy", "locked", "busy-snapshot", "locked-shared", "io", "os-io"])
def test_call_blob_keeps_pack_diagnostic_and_observed_contention(root, monkeypatch, code):
    from ouroboros.review_seat_outcome import raise_review_read_contention
    from ouroboros.store import StoreBusy

    task = "task-a"
    raw = b'{"answer": "intact"}'
    ref = obs.write_blob_bytes(root, raw, task_id=task)
    assert obs.container_blob_bytes(root, ref) == raw
    assert not _loose(ref)
    pack, _ = legacy.write_pack(root, task, 1, [legacy.member(raw)])
    packed = pack.read_bytes()
    pack.unlink()  # a proven absent pack copy, to be named beside the index trouble
    (packs.packs_dir(root) / packs.DAMAGED_MARK).touch()

    def unavailable(*args, **kwargs):
        if code is None:
            raise OSError(errno.EIO, "read failed under /locked/path")
        error = sqlite3.OperationalError("database is locked" if code == 10 else "source did not answer")
        error.sqlite_errorcode = code  # even on the bundled Python 3.10, exercise numeric precedence
        raise error

    with monkeypatch.context() as fault:
        fault.setattr(obs, "container_blob_bytes", unavailable)
        with pytest.raises(packs.EvidenceUnavailable, match="a known pack copy is absent") as caught:
            obs.read_blob_ref(root, ref)
        error = caught.value
        assert type(error) is packs.EvidenceUnavailable and (error.reason, error.copy) == ("damaged", "absent")
        assert error.__cause__.reason == "damaged" and str(root) not in str(error)
        raise_review_read_contention(error, enabled=False)
        if code in {5, 6, 517, 262}:
            with pytest.raises(StoreBusy) as retry:
                raise_review_read_contention(error)
            assert retry.value.__cause__ is error and retry.value.reason == "contention"
        else:
            raise_review_read_contention(error)
        pack.write_bytes(packed)
        assert obs.read_blob_ref(root, ref, raw_bytes=True) == raw  # a verified fallback wins even during contention


def test_call_blob_keeps_first_io_with_contention_in_a_nested_part_in_a_retained_root(root, monkeypatch):
    from ouroboros.task_source_store import ContainerLockBusy

    task = "task-a"
    child = root / "task_drives" / task
    child.mkdir(parents=True)
    payload = {"messages": [{"role": "user", "content": "A retained request"}]}
    parts = {}
    ref = obs.write_shared_blob(child, payload, parts)
    assert packs.shared_placement_path(child, ref["sha256"]).is_file() and len(parts) == 1
    (part,) = parts
    primary = root / "observability" / "blobs" / f"{ref['sha256']}.json.gz"
    part_file = child / "observability" / "blobs" / f"{part}.json.gz"
    first_error = OSError(errno.EIO, "primary loose read failed")
    read = packs.read_loose_gzip

    def read_loose(path, max_bytes):
        if path == primary:
            raise first_error
        if path == part_file:
            raise ContainerLockBusy(errno.EAGAIN, "nested part unavailable")
        return read(path, max_bytes)

    with monkeypatch.context() as fault:
        fault.setattr(packs, "read_loose_gzip", read_loose)
        with pytest.raises(OSError, match="primary loose read failed") as caught:
            obs.read_blob_ref(root, ref)
        assert caught.value is first_error and packs.evidence_read_contended(caught.value)
        obs.write_blob(child, payload)  # the child's healthy whole is still tried after the first root's error
        assert obs.read_blob_ref(root, ref) == payload


def test_retention_keeps_a_view_owed_when_its_nested_part_is_contended(root, monkeypatch):
    from ouroboros.source_retention import retain_tree
    from ouroboros.task_source_store import ContainerLockBusy

    task = "task-a"
    child = root / "task_drives" / task
    child.mkdir(parents=True)
    payload = {"messages": [{"role": "user", "content": "A retained request"}]}
    parts = {}
    ref = obs.write_shared_blob(child, payload, parts)
    (part,) = parts
    part_file = child / "observability" / "blobs" / f"{part}.json.gz"
    read = packs.read_loose_gzip

    def contended(path, max_bytes=None):
        if path == part_file:
            raise ContainerLockBusy(errno.EAGAIN, "nested part unavailable")
        return read(path, max_bytes)

    def walk_state():
        return {"status": "complete", "promoted_ref_count": 0, "pending_refs": [], "unavailable_refs": []}

    with monkeypatch.context() as fault:
        fault.setattr(packs, "read_loose_gzip", contended)
        state = walk_state()
        assert retain_tree(ref, root, child, task, state) == ref
        assert state["status"] == "incomplete" and not state["unavailable_refs"]
        (pending,) = state["pending_refs"]
        assert pending["sha256"] == ref["sha256"]
    state = walk_state()
    retained = retain_tree(ref, root, child, task, state)
    assert state["status"] == "complete" and not state["pending_refs"] and not state["unavailable_refs"]
    assert obs.read_blob_ref(root, retained) == payload


@pytest.mark.parametrize(("reason", "diagnostic"), [("contention", "busy"), ("uninspectable", "unreadable")])
def test_index_refusal_preserves_the_cause_and_only_retries_contention(root, monkeypatch, reason, diagnostic):
    from ouroboros.store import StoreBusy

    failure = StoreBusy("cannot read the index", reason=reason)

    def refused(*args, **kwargs):
        raise failure

    monkeypatch.setattr(packs, "open_index", refused)
    with pytest.raises(packs.EvidenceUnavailable) as caught:
        packs._indexed_placements(root, "SELECT 1", ())
    assert caught.value.__cause__ is failure and caught.value.reason == diagnostic
    assert packs.evidence_read_contended(caught.value) is (reason == "contention")


def test_blob_index_does_not_classify_io_containing_locked_as_contention(root, monkeypatch):
    ref = _blob(root, b'"answer"')
    pathlib.Path(ref["path"]).unlink()
    packs.packs_dir(root).mkdir()

    def io_failure(*args, **kwargs):
        raise OSError(errno.EIO, "unable to open /locked/index.sqlite")

    monkeypatch.setattr(packs, "open_index", io_failure)
    with pytest.raises(packs.EvidenceUnavailable) as caught:
        packs.blob_bytes(root, ref)
    assert caught.value.reason == "unreadable" and not packs.evidence_read_contended(caught.value)
    assert "/locked/" not in str(caught.value)


def test_damaged_pack_is_explicit_evidence_corrupt_and_neighbours_unaffected(root):
    refs_a, handle_a = _task(root, "task-a")
    refs_b, _ = _task(root, "task-b", blobs=1)
    _run(root)
    pack = root / "observability" / "packs" / "task-a.xz"
    data = bytearray(pack.read_bytes())
    data[len(data) // 2] ^= 0xFF
    pack.write_bytes(bytes(data))
    packs._READERS.clear()
    with pytest.raises(packs.EvidenceCorrupt, match="evidence_corrupt"):
        obs.read_blob_ref(root, refs_a[2])
    with pytest.raises(ValueError, match="evidence_corrupt"):
        read_actor_source_bytes(root, "task-a", handle_a)
    assert obs.read_blob_ref(root, refs_b[0])["message"]["content"].startswith("answer task-b")
    pack.unlink()  # a missing pack is absence, not corruption
    packs._READERS.clear()
    with pytest.raises(FileNotFoundError):
        obs.read_blob_ref(root, refs_a[2])


def test_index_is_a_cache_rebuilt_from_sidecars(root):
    """Only the index builder (``ensure_index``) rebuilds the cache. A reader never does: a task's own sidecars
    answer its handle and its blobs, and a sha read alone answers ``evidence_unavailable`` until the builder ran."""
    refs, handle = _task(root, "task-a", blobs=2)
    _run(root)
    index = root / "observability" / "packs" / "index.sqlite"
    for damage in (index.unlink, lambda: index.write_bytes(b"not a database at all")):
        damage()
        before = index.read_bytes() if index.exists() else None
        assert json.loads(packs.blob_bytes(root, refs[1], task_id="task-a"))["message"]["content"].startswith("answer")
        assert read_actor_source_bytes(root, "task-a", handle).startswith(b"# focus")
        with pytest.raises(packs.EvidenceUnavailable) as unavailable:
            obs.read_blob_ref(root, refs[1])
        assert unavailable.value.reason == "damaged" and not isinstance(unavailable.value, FileNotFoundError)
        assert (index.read_bytes() if index.exists() else None) == before  # the readers rebuilt nothing
        packs.ensure_index(root)
        with contextlib.closing(sqlite3.connect(index)) as conn:
            assert conn.execute("PRAGMA application_id").fetchone()[0] in packs._APPLICATION_ID.values()
            assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
            assert conn.execute("SELECT count(*) FROM members").fetchone()[0] == 3
            assert conn.execute("SELECT count(*) FROM handles").fetchone()[0] == 1
        assert obs.read_blob_ref(root, refs[1])["message"]["content"].startswith("answer")
    # a stale index schema is rebuilt by the builder without changing the sidecar format
    with contextlib.closing(sqlite3.connect(index)) as conn, conn:
        conn.execute("UPDATE meta SET value='0' WHERE key='schema_version'")
    with pytest.raises(packs.EvidenceUnavailable):
        obs.read_blob_ref(root, refs[1])
    packs.ensure_index(root)
    with packs.open_index(root) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == str(packs.INDEX_SCHEMA_VERSION)


def test_a_tasks_members_are_read_across_its_generations(root):
    """A task packed twice (a later call after its first pack) has two generations: the readers find each member
    in the generation that holds it, by sha and by the task's own sidecars, and the second holds only the new one."""
    refs, handle = _task(root, "task-a", blobs=1)
    assert legacy.pack_task(root, "task-a")["generation"] == 1
    late = _blob(root, json.dumps({"message": {"content": "late answer"}}).encode())
    (root / "observability" / "calls" / "task-a" / "llm_7_response.json").write_text(
        json.dumps({"call_id": "llm_7", "full_payload_ref": late}), encoding="utf-8")
    assert legacy.pack_task(root, "task-a")["generation"] == 2
    sidecar = json.loads((root / "observability" / "packs" / "task-a.2.members.json").read_text(encoding="utf-8"))
    assert [m["sha256"] for m in sidecar["members"]] == [late["sha256"]] and sidecar["generation"] == 2
    assert not _loose(late) and obs.read_blob_ref(root, late)["message"]["content"] == "late answer"
    assert obs.read_blob_ref(root, refs[0])["message"]["content"].startswith("answer")
    assert json.loads(packs.blob_bytes(root, late, task_id="task-a"))["message"]["content"] == "late answer"
    assert json.loads(packs.blob_bytes(root, refs[0], task_id="task-a"))["message"]["content"].startswith("answer")
    assert read_actor_source_bytes(root, "task-a", handle).startswith(b"# focus")


# ---- A+ restore and the unpacker ---------------------------------------------------

def test_restore_checkpoint_handles_decodes_only_the_prefix(root, monkeypatch):
    big = [os.urandom(3 << 20)]  # incompressible: the pack is as large as its blob
    refs, handle = _task(root, "task-a", blobs=1, payloads=big)
    child = root / "task_drives" / "task-a"
    child.mkdir(parents=True)
    _, child_handle = _task(child, "task-a", blobs=1, handle=b"# child focus\n")
    _run(root)
    _run(child)
    import builtins

    pack = packs.packs_dir(root) / "task-a.xz"
    child_pack = packs.packs_dir(child) / "task-a.xz"
    consumed = {}
    real_open = builtins.open

    class Meter:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def read(self, size=-1):
            raw = self.handle.read(size)
            path = pathlib.Path(self.handle.name)
            consumed[path] = consumed.get(path, 0) + len(raw)
            return raw

    def opened(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        return Meter(handle) if str(path).endswith(".xz") else handle

    # A plain stdlib prefix read on each pack includes this Python's compressed read-ahead.
    for path, ref in ((pack, handle), (child_pack, child_handle)):
        with real_open(path, "rb") as packed, lzma.LZMAFile(Meter(packed), "rb") as stream:
            assert len(stream.read(ref["size"])) == ref["size"]
    prefix_budget = consumed.copy()
    assert 0 < prefix_budget[pack] < pack.stat().st_size // 8  # genuinely skips the 3 MiB tail
    consumed.clear()

    monkeypatch.setattr(builtins, "open", opened)
    report = packs.restore_checkpoint_handles(root)
    assert report["status"] == "restored" and report["handles"] == 2 and report["packs"] == 2
    assert _handle_path(root, "task-a", handle).read_bytes().startswith(b"# focus")
    assert _handle_path(child, "task-a", child_handle).read_bytes() == b"# child focus\n"
    assert consumed.keys() == prefix_budget.keys()
    assert all(0 < count <= prefix_budget[path] for path, count in consumed.items()), consumed
    assert not _loose(refs[0])  # blobs stay packed
    assert packs.restore_checkpoint_handles(root)["handles"] == 0  # skip-if-present
    with pack.open("r+b") as packed:
        packed.truncate(20)  # the stream header only: no member decodes
    _handle_path(root, "task-a", handle).unlink()
    packs._READERS.clear()
    with pytest.raises(OSError):
        packs.restore_checkpoint_handles(root)


def test_unpacker_script_restores_a_task_and_the_v760_reader_reads_it(root, monkeypatch):
    refs, handle = _task(root, "task-a", blobs=2)
    boundary = handle["size"] + refs[0]["size"]  # the first blob fits; the second starts a new stream
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", boundary)
    assert _run(root)["packed"] == 1
    directory = packs.packs_dir(root)
    sidecar = packs.read_sidecar(directory / "task-a.members.json")
    assert [raw for raw, _ in sidecar["xz_frames"]] == [0, boundary]
    assert [m["sha256"] for m in sidecar["members"]] == [handle["sha256"], *(ref["sha256"] for ref in refs)]
    assert sidecar["members"][2]["offset"] == boundary
    path = _handle_path(root, "task-a", handle)
    assert not any(_loose(ref) for ref in refs) and not path.exists()
    script = directory / packs.UNPACKER_NAME
    assert script.exists() and (directory / packs.README_NAME).exists()
    done = subprocess.run([sys.executable, "-I", "-S", str(script), "task-a"],
                          capture_output=True, text=True, cwd=str(root), check=True)
    assert "restored 3 file" in done.stdout
    assert hashlib.sha256(path.read_bytes()).hexdigest() == handle["sha256"]
    for ref in refs:
        with gzip.open(ref["path"], "rb") as stream:
            assert hashlib.sha256(stream.read()).hexdigest() == ref["sha256"]
    again = subprocess.run([sys.executable, "-I", "-S", str(script), "--all"],
                           capture_output=True, text=True, cwd=str(root), check=True)
    assert "restored 0 file" in again.stdout  # idempotent, even when the old Git tag is unavailable
    v760 = subprocess.run(["git", "show", "v7.6.0:ouroboros/observability.py"], capture_output=True, text=True, cwd=str(REPO))
    if v760.returncode != 0:
        pytest.skip("v7.6.0 is not reachable from this checkout")
    source = v760.stdout
    start = source.index("def read_blob_ref(")
    body = source[start:source.index("\ndef ", start + 1)]
    namespace = {"pathlib": pathlib, "gzip": gzip, "hashlib": hashlib, "json": json, "Dict": dict, "Any": object,
                 "_blob_ref_path": obs._blob_ref_path, "OBSERVABILITY_DIR": "observability"}
    exec(compile("from __future__ import annotations\n" + body, "v7.6.0", "exec"), namespace)
    assert namespace["read_blob_ref"](root, refs[1])["message"]["content"].startswith("answer task-a 1")


def test_the_booted_body_brings_a_quiet_archive_s_unpacker_to_its_own_bytes(root, monkeypatch):
    """Main and retained child, beside an archive nothing is owed for: the switch, which runs under the older body,
    installs nothing; the next boot does, opening no pack and creating no archive, and the installed command itself
    then restores one task past another's unreadable sidecar. A refused write never fails the boot."""
    from ouroboros import store_import, store_switch

    child, bare = (root / f"state/headless_tasks/{name}/data" for name in ("child", "bare"))
    bare.mkdir(parents=True)
    source = pathlib.Path(packs.__file__).parent
    files = {packs.UNPACKER_NAME: "unpack_evidence.py", packs.README_NAME: "unpack_evidence.README.md"}
    blobs = {}
    for drive in (root, child):
        ref = _blob(drive, b'"kept"')
        legacy.write_pack(drive, "sample", 1, [legacy.member(b'"kept"')])
        packs.ensure_index(drive)
        blobs[drive] = pathlib.Path(ref["path"])
        blobs[drive].unlink()
        (packs.packs_dir(drive) / "unrelated.members.json").write_text("not JSON", encoding="utf-8")
        (packs.packs_dir(drive) / packs.UNPACKER_NAME).write_bytes(b"# an older body's script\n")
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)

    def installed(drive):
        return {name: (packs.packs_dir(drive) / name).read_bytes() if (packs.packs_dir(drive) / name).exists() else None
                for name in files}

    stale = {packs.UNPACKER_NAME: b"# an older body's script\n", packs.README_NAME: None}
    assert store_switch._hand_off_stores(root) == "" and [installed(d) for d in (root, child)] == [stale, stale]
    with monkeypatch.context() as patch:
        patch.setattr(packs, "write_bytes_atomic", lambda *_a, **_k: (_ for _ in ()).throw(OSError(28, "full")))
        store_import.ensure_current_store(root, initialize_journal=True, body_sha="a" * 40)
    assert installed(root) == stale
    with monkeypatch.context() as patch:
        patch.setattr(packs, "list_sidecars", lambda *_a, **_k: pytest.fail("the boot listed the archive"))
        patch.setattr(packs, "_PackReader", lambda *_a, **_k: pytest.fail("the boot opened a pack"))
        store_import.ensure_current_store(root, initialize_journal=True, body_sha="a" * 40)
    for drive in (root, child):
        assert installed(drive) == {name: (source / resource).read_bytes() for name, resource in files.items()}
        done = subprocess.run([sys.executable, "-I", "-S", str(packs.packs_dir(drive) / packs.UNPACKER_NAME), "sample"],
                              capture_output=True, text=True, cwd=str(drive), check=True)
        assert "restored 1 file" in done.stdout and gzip.decompress(blobs[drive].read_bytes()) == b'"kept"'
    assert not packs.packs_dir(bare).exists()


def test_an_unpacker_refresh_never_creates_the_packs_directory(root):
    """A refresh leaves a root without an archive as it is; the first archive, packs or usage, installs its own."""
    packs.write_unpacker(root, create=False)
    assert not packs.packs_dir(root).exists()
    packs.write_unpacker(root)
    assert (packs.packs_dir(root) / packs.UNPACKER_NAME).is_file() and (packs.packs_dir(root) / packs.README_NAME).is_file()


def test_the_unpacker_task_selection_keeps_its_wording_without_new_str_methods():
    """Pythons before 3.9 have no str.removesuffix (and 3.7 introduced str.isascii): the slice is
    removesuffix exactly and the all-ascii-digits test is isascii with isdecimal, so a, a.2,
    --all and --usage-archive choose as before."""
    from ouroboros.unpack_evidence import _could_be_task_sidecar as could

    assert could("a.members.json", "a")           # generation 1 is bare: the task's own sidecar
    assert could("a.2.members.json", "a")         # a's generation 2
    assert could("a.2.members.json", "a.2")       # the task a.2's bare sidecar
    assert not could("a.03.members.json", "a")    # a leading zero is not a generation
    assert not could("a.1.members.json", "a")     # generation 1 is never written beside the bare one
    assert not could("a.no.members.json", "a")    # not ascii digits
    assert not could("a.x.members.json", "a")


def test_unpacker_opens_only_candidate_sidecars_for_one_task(root, monkeypatch, capsys):

    checkpoint = b"# exact checkpoint\n"
    handle = store_actor_source_bytes(root, "a", category="context_checkpoints", source_id="unpack",
                                      data=checkpoint, extension="md")
    handle_path = _handle_path(root, "a", handle)
    sources = []
    for task, generation, raw in [("a", 1, b"first"), ("a.2", 1, b"distinct task"), ("a", 3, b"third")]:
        ref = _blob(root, raw)
        blob = pathlib.Path(ref["path"])
        members = [legacy.member(raw)]
        if generation == 3:
            members.append(legacy.member(checkpoint, path=handle["path"]))
        legacy.write_pack(root, task, generation, members)
        blob.unlink()
        sources.append((blob, raw))
    delete_source(root, "a", handle["path"])
    packs.write_unpacker(root)
    directory = packs.packs_dir(root)
    script = directory / packs.UNPACKER_NAME
    (directory / "a.other.members.json").write_text("not JSON", encoding="utf-8")
    (directory / "a.03.members.json").write_text("not JSON", encoding="utf-8")
    (directory / "unrelated.members.json").write_text("not JSON", encoding="utf-8")
    opened = []
    real_open = builtins.open

    def record_open(path, *args, **kwargs):
        if isinstance(path, (str, pathlib.Path)) and str(path).endswith(".members.json"):
            opened.append(pathlib.Path(path).name)
        return real_open(path, *args, **kwargs)

    def run(task):
        opened.clear()
        with monkeypatch.context() as patch:
            patch.setattr(builtins, "open", record_open)
            patch.setattr(sys, "argv", [str(script), task])
            with pytest.raises(SystemExit) as exit_info:
                runpy.run_path(str(script), run_name="__main__")
        assert exit_info.value.code == 0
        return capsys.readouterr().out

    assert run("a") == "restored 3 file(s) from 2 pack(s)\n"
    assert opened == ["a.2.members.json", "a.3.members.json", "a.members.json"]
    assert handle_path.read_bytes() == checkpoint
    assert not sources[1][0].exists()
    assert run("a.2") == "restored 1 file(s) from 1 pack(s)\n"
    assert opened == ["a.2.members.json"]
    assert all(gzip.decompress(blob.read_bytes()) == raw for blob, raw in sources)
    assert run("absent") == "restored 0 file(s) from 0 pack(s)\n"
    assert opened == []

    (directory / "a.3.members.json").write_text("not JSON", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        run("a")
    assert opened == ["a.2.members.json", "a.3.members.json"]


def _archived_usage_segment(root, name, text):
    """A usage segment as the retired archiver left it: ``<name>.xz`` (XZ, preset 1) beside ``<name>.xz.json``
    (the plain segment's name, size and sha256), the plain file gone, the unpacker installed."""
    directory = root / "archive" / "usage_ledger"
    directory.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    (directory / f"{name}.xz").write_bytes(lzma.compress(raw, format=lzma.FORMAT_XZ, preset=1))
    (directory / f"{name}.xz.json").write_text(json.dumps(
        {"name": name, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}), encoding="utf-8")
    packs.write_unpacker(root)
    return directory


def test_usage_archive_segments_become_xz_and_attempt_ids_stay_findable(root):
    rows = [json.dumps({"attempt_id": f"att-{i}", "state": "settled"}) for i in range(50)]
    directory = _archived_usage_segment(root, "segment_ep0001.jsonl", "\n".join(rows) + "\n")
    assert not (directory / "segment_ep0001.jsonl").exists()
    with lzma.open(directory / "segment_ep0001.jsonl.xz", "rb") as handle:
        assert handle.read().count(b"\n") == 50
    from ouroboros.model_send_seal import _retained_attempt_ids
    assert _retained_attempt_ids(root, {"att-7", "att-49"}) == {"att-7", "att-49"}
    assert _retained_attempt_ids(root, {"att-999"}) == set()
    archived = directory / "segment_ep0001.jsonl.xz"
    archived.write_bytes(archived.read_bytes()[:-9])  # truncated: unknown, never absence
    assert _retained_attempt_ids(root, {"att-999"}) is None
    done = subprocess.run([sys.executable, "-I", "-S", str(packs.packs_dir(root) / packs.UNPACKER_NAME), "--usage-archive"],
                          capture_output=True, text=True, cwd=str(root))
    assert done.returncode != 0 and "EOFError" in done.stderr


def test_unpacker_restores_usage_archive(root):
    directory = _archived_usage_segment(root, "segment_ep0002.jsonl", '{"attempt_id": "a"}\n')
    assert not (directory / "segment_ep0002.jsonl").exists()
    done = subprocess.run([sys.executable, "-I", "-S", str(packs.packs_dir(root) / packs.UNPACKER_NAME), "--usage-archive"],
                          capture_output=True, text=True, cwd=str(root), check=True)
    assert (directory / "segment_ep0002.jsonl").read_text(encoding="utf-8") == '{"attempt_id": "a"}\n', done.stdout


# ---- the supervisor side ----------------------------------------------------------

class _FakeChild:
    def __init__(self, payload: bytes):
        import io

        self.pid = 4242
        self.stdout = io.BytesIO(payload)
        self.killed = threading.Event()
        self.waited = False

    def kill(self):
        self.killed.set()

    def wait(self):
        self.waited = True
        return -9 if self.killed.is_set() else 0

    def poll(self):  # like Popen: no exit code before somebody waited for it, or it was killed
        return self.wait() if self.waited or self.killed.is_set() else None


def test_maintenance_tick_spawns_one_supervised_child_then_rests(root, monkeypatch):
    from ouroboros import maintenance, process_custody

    seen = []
    report = json.dumps({"status": "completed", "jobs": {"evidence_index": {"state": "done", "items": 1}}}).encode()
    gate = threading.Event()

    def fake_spawn(cmd, **kwargs):
        seen.append((cmd, kwargs))
        assert gate.wait(10)
        maintenance.run(root)  # the child's pass, in process
        return _FakeChild(report)

    monkeypatch.setattr(process_custody, "spawn_supervised", fake_spawn)
    monkeypatch.setattr(process_custody, "current_custody_session_id", lambda: "sess-1")
    (root / "logs").mkdir()
    _task(root, "task-a", blobs=1)
    legacy.write_pack(root, "archived", 1, [legacy.member(b'"packed"')])  # a frozen archive whose index is owed
    assert "evidence_index" in maintenance.due(root)
    unit = maintenance.MaintenanceChild()
    assert unit.tick(root, REPO) is True
    assert unit.tick(root, REPO) is False  # one child at a time
    gate.set()
    unit._thread.join(10)
    assert not unit._thread.is_alive() and len(seen) == 1
    cmd, kwargs = seen[0]
    assert cmd[1:3] == ["-m", "ouroboros.maintenance"] and cmd[cmd.index("--custody-session") + 1] == "sess-1"
    assert kwargs["purpose"] == "maintenance" and kwargs["scope"] == "session"
    assert kwargs["env"]["OUROBOROS_DATA_DIR"] == str(root) and "OUROBOROS_UNRELATED" not in kwargs["env"]
    rows = [json.loads(line) for line in (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["phase"] for row in rows if row.get("type") == "maintenance"] == ["started", "completed"]
    assert [row["phase"] for row in rows if row.get("type") == "storage_pack"][-1:] == ["index_rebuilt"]
    assert maintenance.due(root) == []
    # Quiet: the facts the look reads hold, so the next tick spawns nothing and writes no row.
    log = (root / "logs" / "supervisor.jsonl").read_bytes()
    monkeypatch.setattr(process_custody, "spawn_supervised", lambda *a, **k: pytest.fail("quiet root spawned"))
    assert unit.tick(root, REPO) is True
    unit._thread.join(10)
    assert (root / "logs" / "supervisor.jsonl").read_bytes() == log
    unit.stop()
    assert unit.tick(root, REPO) is False


def test_child_main_runs_the_due_jobs_and_prints_the_report(root, monkeypatch):
    from ouroboros import maintenance

    raw = b'"packed"'
    _task(root, "task-a", blobs=1)
    legacy.write_pack(root, "archived", 1, [legacy.member(raw)])  # a frozen archive whose index is owed
    from ouroboros import process_custody
    monkeypatch.setattr(process_custody, "adopt_session_id", lambda *a, **k: None)
    monkeypatch.setattr(process_custody, "start_parent_lifeline", lambda *a, **k: None)
    monkeypatch.setattr(maintenance, "_lower_priority", lambda: None)
    import io
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert maintenance.main(["--data-root", str(root), "--custody-session", "s"]) == 0
    report = json.loads(out.getvalue())
    assert report["status"] == "completed" and report["jobs"]["evidence_index"]["state"] == "done"
    assert not packs.index_owed(root)
    assert packs.blob_bytes(root, {"sha256": hashlib.sha256(raw).hexdigest(), "kind": "json", "encoding": "gzip",
                                   "size": len(raw)}) == raw  # a read by sha alone: the rebuilt index answers
    fields = maintenance._report_fields(out.getvalue().encode())
    assert fields["jobs"]["evidence_index"] == {"state": "done", "items": 1}
    assert maintenance._report_fields(b"garbage") == {}
    assert maintenance._report_fields(json.dumps({"status": "completed", "jobs": {"unknown_job": {}}}).encode()) == {}
    assert maintenance._report_fields(json.dumps(
        {"status": "completed", "jobs": {"evidence_index": {"state": "done", "items": -1}}}).encode()) == {}



def test_a_call_container_that_cannot_place_a_part_now_makes_the_read_wait_beside_an_unreadable_loose_copy(
        root, monkeypatch):
    """The call container's answer that where a part lies cannot be learned now (``EvidenceUnavailable``) makes the read
    wait, as the skeleton placement's same answer does, even when the loose path of the whole failed to open first."""
    raw = json.dumps({"messages": ["held in the call container"]}).encode("utf-8")
    ref = {"sha256": hashlib.sha256(raw).hexdigest(), "kind": "json", "encoding": "gzip", "size": len(raw)}
    (root / "observability" / "blobs" / f"{ref['sha256']}.json.gz").mkdir(parents=True)  # opening it fails

    def cannot_place_a_part(*_args, **_kwargs):
        raise packs.EvidenceUnavailable("evidence_unavailable: the packs catalog cannot answer now", reason="damaged")

    monkeypatch.setattr(obs, "container_blob_bytes", cannot_place_a_part)
    with pytest.raises(packs.EvidenceUnavailable) as waiting:
        packs.blob_bytes(root, ref, expected_kind="json", task_id="skeleton-waits")
    assert waiting.value.reason == "damaged"
