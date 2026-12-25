"""#1297: compare the confined HTTP source reader with the existing placement reader.

These fixtures write packs and sidecars as the retired writer did (tests/_legacy_packs.py) over
synthetic task stores. The benchmark counts work, not just time; timings are observations, never a threshold.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import pytest

from ouroboros import artifacts, confined_files, evidence_packs as packs
from ouroboros.task_results import write_task_result
from tests import _legacy_packs as legacy
from tests._source_store_helpers import delete_source


def _packed(root, task="wanted"):

    raw = b"exact checkpoint bytes"
    ref = artifacts.store_actor_source_bytes(root, task, category="context_checkpoints", source_id="record",
                                             data=raw, extension="json")
    loose = artifacts.task_artifact_dir_path(root, task) / ref["path"]
    pack, sidecar = legacy.write_pack(root, task, 1, [legacy.member(raw, path=ref["path"])])
    delete_source(root, task, ref["path"])
    return ref, raw, loose, pack, sidecar


def _warm_index(root):
    """Build the shared placement cache the way its one owner does, the packing pass (``ensure_index``).
    An addressed handle read never builds or checks it."""
    packs.ensure_index(root)


def _finish_stream_lease(pack):
    """Close the existing reader's open stream on PACK; its warm placement index stays.

    Windows refuses to unlink a file another handle holds (WinError 32). The oracle
    compares placement authority; the cursor cache restats the pack before any read."""
    with packs._READERS_LOCK:
        leases = [packs._READERS.pop(key) for key in list(packs._READERS) if Path(key) == pack]
    for lease in leases:
        if lease._stream is not None:
            lease._stream.close()
            lease._stream = None


def _outcome(call):
    try:
        return ("value", call())
    except (OSError, ValueError) as exc:
        return (type(exc).__name__, exc.errno if isinstance(exc, OSError) else None)


def _placement(anchor, placement, task="wanted"):
    if placement == "canonical":
        return anchor
    root = (anchor / "task_drives" / task if placement == "legacy"
            else anchor / "state/headless_tasks" / task / "data")
    write_task_result(anchor, task, "completed", headless_child_drive_root=str(root))
    return root


@pytest.mark.parametrize(("placement", "warm", "metadata", "fault"), [
    ("canonical", False, False, "none"),
    ("canonical", False, False, "unrelated_bad"),
    ("canonical", True, True, "pack_bad"),
    ("canonical", True, True, "bad_loose_missing_pack"),
    ("headless", False, False, "pack_missing"),
    ("headless", False, False, "index_bad"),
    ("headless", True, True, "loose_good"),
    ("headless", True, True, "absent"),
    ("legacy", False, False, "loose_bad"),
    ("legacy", False, False, "absent_with_unrelated_bad"),
    ("legacy", True, True, "sidecar_bad"),
])
def test_confined_and_existing_source_fallback_outcomes(tmp_path, fault, metadata, warm, placement):
    # Independent roots ensure the original reader does not warm the candidate's
    # cache before its cold lookup. Both use real producers and SQLite indexes.
    reader = packs.handle_info if metadata else packs.handle_bytes
    outcomes = []
    for confined in (False, True):
        anchor = tmp_path / ("candidate" if confined else "original")
        root = _placement(anchor, placement)
        ref, raw, loose, pack, _ = _packed(root)
        kwargs = {"anchor": anchor} if confined else {}
        if warm:
            reader(root, "wanted", ref["path"], **kwargs)
            _finish_stream_lease(pack)
        if fault == "loose_good":
            loose.parent.mkdir(parents=True, exist_ok=True)
            loose.write_bytes(raw)
        if fault in {"loose_bad", "bad_loose_missing_pack"}:
            loose.parent.mkdir(parents=True, exist_ok=True)
            loose.write_bytes(b"wrong")
        if fault == "pack_bad":
            pack.write_bytes(b"broken stream")
        if fault in {"pack_missing", "bad_loose_missing_pack"}:
            pack.unlink()
        if fault == "sidecar_bad":
            (packs.packs_dir(root) / "wanted.members.json").write_text("{")
        if fault in {"unrelated_bad", "absent_with_unrelated_bad"}:
            (packs.packs_dir(root) / "other.members.json").write_text("{")
        if fault == "index_bad":
            (packs.packs_dir(root) / packs.INDEX_NAME).write_bytes(b"damaged optional index")
        relative = ref["path"] if not fault.startswith("absent") else ref["path"].replace("record-", "absent-")
        outcomes.append(_outcome(lambda: reader(root, "wanted", relative, **kwargs)))
    assert outcomes[0] == outcomes[1]


def test_confined_source_handles_canonical_child_and_reciprocal_retry(tmp_path):
    root, old, new = tmp_path / "data", "before", "after"
    child = root / "task_drives" / old
    ref, raw, _loose, _pack, _ = _packed(child, old)
    write_task_result(root, old, "completed", retry_task_id=new)
    write_task_result(root, new, "completed", timeout_retry_from=old, original_task_id=old)
    assert artifacts.read_actor_source_bytes(root, new, ref, anchor=root) == raw
    write_task_result(root, old, "completed", retry_task_id="another")
    with pytest.raises(FileNotFoundError):
        artifacts.read_actor_source_bytes(root, new, ref, anchor=root)


@pytest.mark.parametrize(("placement", "count"), [("canonical", 20), ("headless", 2000), ("legacy", 20)])
def test_confined_placement_work_stays_constant(tmp_path, monkeypatch, record_property, count, placement):
    anchor = tmp_path / "data"
    root = _placement(anchor, placement, "zz-target")
    ref, raw, _loose, _pack, sidecar = _packed(root, "zz-target")
    directory = packs.packs_dir(root)
    # A real sidecar per unrelated historical task; none of its packs is read by
    # either target lookup. Keep enough metadata for the real index builder.
    for number in range(count):
        task = f"history-{number:05d}"
        (directory / packs.sidecar_name(task, 1)).write_text(json.dumps({**sidecar, "task_id": task}))
    _warm_index(root)  # warm existing SQLite cache
    assert packs.handle_bytes(root, "zz-target", ref["path"]) == raw
    reads, enumerated, scans = [], [], []
    real_open, real_entries, real_sidecar = confined_files.ConfinedDirectory.open, confined_files.ConfinedDirectory.entries, packs.read_sidecar

    def opened(self, name):
        reads.append(name)
        return real_open(self, name)

    def entries(self, **kwargs):
        found = real_entries(self, **kwargs)
        enumerated.append(len(found))
        return found

    real_names = packs._sidecar_names
    def names(root):
        scans.append(str(root))
        return real_names(root)

    monkeypatch.setattr(packs, "_sidecar_names", names)
    decoded = []
    def sidecar_read(path, **kwargs):
        decoded.append(path.name)
        return real_sidecar(path, **kwargs)

    monkeypatch.setattr(confined_files.ConfinedDirectory, "open", opened)
    monkeypatch.setattr(confined_files.ConfinedDirectory, "entries", entries)
    monkeypatch.setattr(packs, "read_sidecar", sidecar_read)
    measurements = []
    for mode in ("cached", "cached_absent", "confined_found", "confined_absent"):
        reads.clear()
        enumerated.clear()
        decoded.clear()
        scans.clear()
        times = []
        for _ in range(3):
            relative = ref["path"].replace("record-", "absent-") if mode.endswith("absent") else ref["path"]
            start = time.perf_counter()
            outcome = _outcome(lambda: packs.handle_bytes(root, "zz-target", relative,
                                                         **({} if mode.startswith("cached") else {"anchor": anchor})))
            times.append(time.perf_counter() - start)
            assert outcome == (("FileNotFoundError", None) if mode.endswith("absent") else ("value", raw))
        measurements.append({"mode": mode, "unrelated_tasks": count, "placement": placement, "trials": 3,
                             "median_seconds": statistics.median(times), "sidecars_decoded_total": len(decoded),
                             "enumerated_entries_total": sum(enumerated), "sidecar_scans_total": len(scans),
                             "confined_open_calls_total": len(reads)})
        assert set(decoded) <= {packs.sidecar_name("zz-target", 1)}  # its own sidecar, by name; never history
        assert enumerated == []
        assert scans == []
    record_property("placement_cost", json.dumps(measurements))
    print("PLACEMENT_COST " + json.dumps(measurements))
    evidence = os.environ.get("OUROBOROS_TEST_EVIDENCE_ROOT")
    if evidence:
        target = Path(evidence) / f"placement-cost-{placement}-{count}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(measurements, indent=2) + "\n")


@pytest.mark.parametrize(("placement", "metadata"), [("canonical", False), ("headless", True), ("legacy", False)])
def test_warm_cache_corruption_preserves_existing_authority(tmp_path, record_property, metadata, placement):
    anchor = tmp_path / "data"
    root = _placement(anchor, placement)
    ref, raw, _loose, _pack, _ = _packed(root)
    reader = packs.handle_info if metadata else packs.handle_bytes
    expected = {"size": len(raw), "sha256": ref["sha256"], "loose": False} if metadata else raw
    _warm_index(root)
    assert reader(root, "wanted", ref["path"]) == expected
    (packs.packs_dir(root) / "wanted.members.json").write_text("{")
    cached = _outcome(lambda: reader(root, "wanted", ref["path"]))
    confined = _outcome(lambda: reader(root, "wanted", ref["path"], anchor=anchor))
    record_property("warm_cache_contract", json.dumps({"metadata": metadata, "placement": placement,
                    "cached": cached[0], "confined": confined[0]}))
    assert cached == confined == ("value", expected)


def test_trusted_placement_selection_cannot_reopen_swapped_pack_directory(tmp_path, monkeypatch):
    from tests.test_task_download_confinement import _junction_or_link

    root = tmp_path / "data"
    ref, _raw, _loose, pack, _ = _packed(root)
    original = packs._locate
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / pack.name).write_bytes(b"external canary")
    selected = []
    def swap(*args, **kwargs):
        located = original(*args, **kwargs)
        selected.append(located[0])
        pack.parent.rename(pack.parent.with_name("packs-held"))
        _junction_or_link(pack.parent, outside)
        return located
    monkeypatch.setattr(packs, "_locate", swap)
    with pytest.raises(OSError):
        packs.handle_bytes(root, "wanted", ref["path"], anchor=root)
    assert selected == [pack]


@pytest.mark.parametrize("placement", ["headless", "legacy"])
def test_configured_alias_anchor_keeps_admitted_child_placement_authority(tmp_path, placement):
    """Canonical rows spell the child through the owner's linked data root; the reader
    descends the physical root, and admission still matches, so a warm placement
    survives a damaged sidecar exactly as it does without the alias."""
    from tests.test_task_download_confinement import TASK, _http, _junction_or_link, _url

    physical, anchor = tmp_path / "physical", tmp_path / "configured"
    physical.mkdir()
    _junction_or_link(anchor, physical)
    root = _placement(anchor, placement, TASK)
    ref, raw, _loose, pack, _ = _packed(root, TASK)
    write_task_result(anchor, TASK, "completed", completion_observations={"source_ref": ref})
    _warm_index(root)  # the cache owners warm the index
    assert packs.handle_bytes(root, TASK, ref["path"]) == raw
    _finish_stream_lease(pack)
    (packs.packs_dir(root) / packs.sidecar_name(TASK, 1)).write_text("{")
    assert artifacts.read_actor_source_bytes(anchor, TASK, ref, anchor=anchor) == raw
    with _http(anchor) as client:
        response = client.get(_url(Path(ref["path"]).name), params={"source": ref["path"]})
    assert (response.status_code, response.content) == (200, raw)


def _occupied_origin_drive(tmp_path, layout, alias):
    """A timeout successor that ran in its predecessor's drive (``retained_child_root``)."""
    from ouroboros import headless
    from tests.test_task_download_confinement import _junction_or_link

    physical = tmp_path / "physical"
    physical.mkdir()
    anchor = tmp_path / "configured"
    if alias:
        _junction_or_link(anchor, physical)
    else:
        anchor = physical
    origin, successor = "retry-origin", "retry-successor"
    drive = (headless.prepare_task_drive(anchor, origin, "empty") if layout == "headless"
             else anchor / "task_drives" / origin)
    drive.mkdir(parents=True, exist_ok=True)
    write_task_result(anchor, origin, "completed", retry_task_id=successor)
    return anchor, drive, origin, successor


@pytest.mark.parametrize(("layout", "kind", "alias"), [
    pytest.param("headless", "packed", True, id='headless-packed-configured-alias'),
    pytest.param("legacy", "loose", False, id='legacy-loose-physical-root'),
])
def test_retry_successor_reads_its_sources_in_the_named_predecessor_drive(tmp_path, layout, kind, alias):
    """The successor's canonical row names the occupied drive in the configured spelling;
    only that trusted root prefix is re-spelled, and the occupant must still bind itself."""
    from tests.test_task_download_confinement import _http

    anchor, drive, origin, successor = _occupied_origin_drive(tmp_path, layout, alias)
    if kind == "packed":
        ref, raw, *_ = _packed(drive, successor)
    else:
        raw = b'{"observation":"successor bytes"}'
        ref = artifacts.store_actor_source_bytes(drive, successor, category="tool_results", source_id="result",
                                                 data=raw, extension="json")
    write_task_result(anchor, successor, "completed", child_drive_root=str(drive), timeout_retry_from=origin,
                      original_task_id=origin, completion_observations={"source_ref": ref})
    with pytest.raises(FileNotFoundError):  # a directory name alone binds no occupant
        artifacts.read_actor_source_bytes(anchor, successor, ref, anchor=anchor)
    write_task_result(drive, successor, "completed", result="ran in the original drive")
    assert artifacts.read_actor_source_bytes(anchor, successor, ref, anchor=anchor) == raw
    with _http(anchor) as client:
        response = client.get(f"/api/tasks/{successor}/artifacts/{Path(ref['path']).name}",
                              params={"source": ref["path"]})
    assert (response.status_code, response.content) == (200, raw)


def test_a_named_predecessor_drive_link_is_never_followed(tmp_path):
    """Re-spelling the configured root never resolves the named drive itself."""
    from ouroboros import source_retention
    from tests.test_task_download_confinement import _junction_or_link

    anchor, drive, origin, successor = _occupied_origin_drive(tmp_path, "legacy", True)
    elsewhere = anchor / "task_drives" / "elsewhere"
    raw = b'{"observation":"bytes behind a link"}'
    ref = artifacts.store_actor_source_bytes(elsewhere, successor, category="tool_results", source_id="result",
                                             data=raw, extension="json")
    write_task_result(elsewhere, successor, "completed", result="occupant behind the link")
    drive.rmdir()
    _junction_or_link(drive, elsewhere)
    write_task_result(anchor, successor, "completed", child_drive_root=str(drive), timeout_retry_from=origin,
                      original_task_id=origin, completion_observations={"source_ref": ref})
    assert source_retention.retained_task_roots(anchor, successor) == []
    with pytest.raises(FileNotFoundError):
        artifacts.read_actor_source_bytes(anchor, successor, ref, anchor=anchor)


@pytest.mark.parametrize("key", ["drive_root", "metadata.drive_root", "metadata.headless_child_drive_root"])
def test_retained_roots_propose_every_drive_the_one_child_root_vocabulary_names(tmp_path, key):
    """Candidates come from ``task_custody.child_drive_candidates``, the vocabulary the retry proof
    (``recorded_execution_drive``) already accepts: a drive named under any of its keys is proposed,
    and only the occupant's own row still binds it (the two-key list never proposed these)."""
    from ouroboros import source_retention

    anchor, drive, origin, successor = _occupied_origin_drive(tmp_path, "legacy", False)
    raw = b'{"observation":"successor bytes"}'
    ref = artifacts.store_actor_source_bytes(drive, successor, category="tool_results", source_id="result",
                                             data=raw, extension="json")
    field, _, nested = key.partition(".")
    named = {field: {nested: str(drive)}} if nested else {field: str(drive)}
    write_task_result(anchor, successor, "completed", timeout_retry_from=origin, original_task_id=origin,
                      completion_observations={"source_ref": ref}, **named)
    assert source_retention.retained_task_roots(anchor, successor) == []  # no occupant binds it yet
    write_task_result(drive, successor, "completed", result="ran in the original drive")
    assert source_retention.retained_task_roots(anchor, successor) == [drive.resolve()]
    assert artifacts.read_actor_source_bytes(anchor, successor, ref, anchor=anchor) == raw


def test_a_confined_handle_opens_only_its_own_sidecar_names(tmp_path, monkeypatch):
    """An admitted root whose occupant no row records is read through confined opens. Only a name this
    task's generations may carry can hold its members, so another task's sidecar there, even an unreadable
    one, is never opened: the found handle answers and an absent one stays an absence."""
    anchor = tmp_path / "data"
    write_task_result(anchor, "wanted", "completed")  # a row that names no execution drive
    root = anchor / "task_drives" / "wanted"
    ref, raw, _loose, _pack, _ = _packed(root)
    (packs.packs_dir(root) / "other.members.json").write_text("{", encoding="utf-8")
    opened, real_open = [], confined_files.ConfinedDirectory.open

    def spied(self, name):
        opened.append(name)
        return real_open(self, name)

    monkeypatch.setattr(confined_files.ConfinedDirectory, "open", spied)
    assert packs.handle_bytes(root, "wanted", ref["path"], anchor=anchor) == raw
    assert packs.handle_info(root, "wanted", ref["path"].replace("record-", "absent-"), anchor=anchor) is None
    assert {name for name in opened if name.endswith(".members.json")} == {packs.sidecar_name("wanted", 1)}, opened


def test_retained_placement_distinguishes_unreadable_from_confirmed_absence(tmp_path, monkeypatch):
    """Trigger 2 (#2901): ordinary optional callers keep the fail-soft contract (``strict=False``), while
    ``strict=True`` raises on unreadable stores or directories and returns ``False``/empty on confirmed absence,
    links, or readable non-matching rows. A caller's ``gaps`` list (RQ2 A4) gets each unreadable path while the
    fail-soft answer stays the same, and stays empty on every confirmed absence."""
    import errno
    from ouroboros import source_retention, task_store
    from ouroboros.store import StoreBusy
    from tests.test_task_download_confinement import _junction_or_link

    anchor, drive, origin, successor = _occupied_origin_drive(tmp_path, "legacy", False)
    write_task_result(anchor, successor, "completed", child_drive_root=str(drive), timeout_retry_from=origin,
                      original_task_id=origin)
    # Confirmed nonmatch: origin drive exists and its store is readable, but successor has no row there.
    assert source_retention.retained_child_root(anchor, drive, successor, strict=True) is False
    assert source_retention.retained_task_roots(anchor, successor, strict=True) == []
    gaps: list = []
    assert source_retention.retained_task_roots(anchor, successor, gaps=gaps) == [] and gaps == []

    real_read = task_store.read_document

    def busy_child(root, task_id, *args, **kwargs):
        if task_id == successor and root.resolve(strict=False) == drive.resolve(strict=False):
            raise StoreBusy("child store busy", reason="contention")
        return real_read(root, task_id, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(task_store, "read_document", busy_child)
        # Ordinary optional contract stays fail-soft.
        assert source_retention.retained_child_root(anchor, drive, successor) is False
        assert source_retention.retained_task_roots(anchor, successor) == []
        # Strict placement discovery distinguishes unreadable from confirmed absence.
        with pytest.raises(StoreBusy):
            source_retention.retained_child_root(anchor, drive, successor, strict=True)
        with pytest.raises(StoreBusy):
            source_retention.retained_task_roots(anchor, successor, strict=True)
        assert source_retention.retained_task_roots(anchor, successor, gaps=gaps) == []
        assert [Path(path).resolve() for path in gaps] == [drive.resolve()], gaps
        gaps.clear()

    # Non-absence OSError on an existing directory raises in strict mode, stays fail-soft in default mode.
    def eio_dir(*_a, **_k):
        raise OSError(errno.EIO, "unreadable directory")

    with monkeypatch.context() as mp:
        mp.setattr(confined_files, "confined_directory", eio_dir)
        assert source_retention.retained_child_root(anchor, drive, successor) is False
        with pytest.raises(OSError) as exc_info:
            source_retention.retained_child_root(anchor, drive, successor, strict=True)
        assert exc_info.value.errno == errno.EIO
        assert source_retention.retained_task_roots(anchor, successor, gaps=gaps) == []
        assert [Path(path).resolve() for path in gaps] == [drive.resolve()], gaps
        gaps.clear()

    # Symlink/junction and missing directory remain confirmed nonmatch even in strict mode.
    elsewhere = anchor / "task_drives" / "elsewhere"
    elsewhere.mkdir(parents=True, exist_ok=True)
    drive.rmdir()
    _junction_or_link(drive, elsewhere)
    assert source_retention.retained_child_root(anchor, drive, successor, strict=True) is False
    assert source_retention.retained_task_roots(anchor, successor, strict=True) == []
    assert source_retention.retained_task_roots(anchor, successor, gaps=gaps) == [] and gaps == []
    drive.unlink()
    assert source_retention.retained_child_root(anchor, drive, successor, strict=True) is False
    assert source_retention.retained_task_roots(anchor, successor, strict=True) == []
    assert source_retention.retained_task_roots(anchor, successor, gaps=gaps) == [] and gaps == []


@pytest.mark.parametrize("fixed_copy", [False, True])
def test_exact_source_probes_fixed_layouts_before_one_canonical_lookup(tmp_path, monkeypatch, fixed_copy):
    from ouroboros import store, task_results, task_store

    anchor, task, raw = tmp_path / "anchor", "task-exact", b'{"checkpoint":1}'
    fields = dict(category="context_checkpoints", source_id="short", data=raw, extension="json")
    ref = artifacts.actor_source_reference(**fields)
    write_task_result(anchor, task, "completed")
    if fixed_copy:
        drive = anchor / "task_drives" / task
        assert artifacts.store_actor_source_bytes(drive, task, loose=True, **fields) == ref
    refused, calls = store.StoreBusy("synthetic canonical read refusal", reason="contention"), []
    real = task_store.read_document

    def blocked(root, owner, **kwargs):
        if Path(root).resolve() == anchor.resolve() and owner == task:
            calls.append(store.bounded_wait(10))
            if len(calls) == 1:
                raise refused  # another read would return and mask the refusal
        return real(root, owner, **kwargs)

    monkeypatch.setattr(task_store, "read_document", blocked)
    monkeypatch.setattr(task_results, "read_document", blocked)
    if fixed_copy:
        assert artifacts.read_actor_source_bytes(anchor, task, ref, anchor=anchor) == raw
        assert calls == []
    else:
        with pytest.raises(store.StoreBusy) as caught:
            artifacts.read_actor_source_bytes(anchor, task, ref, anchor=anchor)
        assert caught.value is refused and calls == [10]


@pytest.mark.parametrize("answer", ["absent", "predecessor", "busy", "busy_index", "damaged_index"])
def test_exact_retry_source_preserves_refused_occupant_after_admitted_copies(tmp_path, monkeypatch, answer):
    import sqlite3

    from ouroboros import review_history, source_retention, store, task_results, task_source_store, task_store

    anchor, drive, origin, successor = _occupied_origin_drive(tmp_path, "legacy", False)
    raw = b'{"checkpoint":2}'
    fields = dict(category="context_checkpoints", source_id="short", data=raw, extension="json")
    ref = artifacts.store_actor_source_bytes(drive, successor, loose=True, **fields)
    write_task_result(anchor, successor, "completed", child_drive_root=str(drive),
                      timeout_retry_from=origin, original_task_id=origin)
    write_task_result(drive, successor, "completed")
    busy = answer == "busy"
    sidecar_fault = answer in {"busy_index", "damaged_index"}
    if answer == "predecessor":
        assert artifacts.store_actor_source_bytes(anchor, origin, loose=True, **fields) == ref
    elif busy:
        assert artifacts.store_actor_source_bytes(anchor, origin, **fields) == ref
    elif sidecar_fault:
        legacy.write_pack(anchor, origin, 1, [legacy.member(raw, path=ref["path"])])
        (packs.packs_dir(anchor) / packs.sidecar_name(origin, 1)).write_text("{", encoding="utf-8")
    refused = store.StoreBusy("synthetic occupant unavailable", reason="uninspectable")
    reads, probes = [], []
    real = task_store.read_document
    connect, locate, open_index = task_source_store._connect, packs._locate, packs.open_index
    container = task_source_store.container_path_for_task(anchor, origin).resolve()
    pack_failure = OSError("predecessor pack read failed")
    index_failure = (store.StoreBusy("synthetic index lock contention", reason="contention") if answer == "busy_index"
                     else packs.EvidenceUnavailable("synthetic damaged index", reason="damaged"))

    def lock_container(path, *args, **kwargs):
        if Path(path).resolve() == container:
            probes.append(store.bounded_wait(10))
            raise sqlite3.OperationalError("database is locked")
        return connect(path, *args, **kwargs)

    def refuse_pack(root, **identity):
        if Path(root).resolve() == anchor.resolve() and identity.get("task_id") == origin:
            raise pack_failure
        return locate(root, **identity)

    def refuse_index(root, *, write=False, wait_sec=packs.INDEX_WAIT_SEC):
        if Path(root).resolve() == anchor.resolve():
            probes.append(store.bounded_wait(wait_sec))
            raise index_failure
        return open_index(root, write=write, wait_sec=wait_sec)

    def observe(consumer):
        def read(root, owner, **kwargs):
            root = Path(root).resolve()
            reads.append((consumer, root, owner, store.bounded_wait(10)))
            if root == drive.resolve() and owner == successor:
                raise refused
            return real(root, owner, **kwargs)
        return read

    exact = (artifacts.task_artifact_dir_path(anchor, origin, create=False) / ref["path"]).resolve()
    for reader, expected, confined in (
            (lambda: artifacts.read_actor_source_bytes(anchor, successor, ref, anchor=anchor), raw, True),
            (lambda: source_retention.retained_actor_source_read_target(anchor, successor, ref["path"], defer_reads={}),
             exact, False)):
        reads.clear()
        probes.clear()
        with monkeypatch.context() as mp:
            mp.setattr(task_store, "read_document", observe("store"))
            mp.setattr(task_results, "read_document", observe("result"))
            if busy:
                mp.setattr(task_source_store, "_connect", lock_container)
                mp.setattr(packs, "_locate", refuse_pack)
            elif sidecar_fault:
                # Real sidecar parsing and _placements wrapping; only index acquisition is injected.
                mp.setattr(packs, "open_index", refuse_index)
            if answer == "predecessor":
                assert reader() == expected
            elif answer == "damaged_index":
                with pytest.raises(packs.SidecarCorrupt) as caught:
                    reader()
                assert caught.value.__cause__ is index_failure
                assert review_history.read_refusal(caught.value) is None
            else:
                with pytest.raises(packs.EvidenceUnavailable) as caught:
                    reader()
                assert caught.value.reason == "unreadable" and caught.value.__cause__ is refused
                assert review_history.read_refusal(caught.value) is refused
                if busy:
                    probe_failure = caught.value.__context__
                    assert isinstance(probe_failure, packs.EvidenceUnavailable) and probe_failure.reason == "busy"
                    assert probe_failure.__cause__ is pack_failure
                elif answer == "busy_index":
                    probe_failure = caught.value.__context__
                    assert isinstance(probe_failure, packs.SidecarCorrupt)
                    index_busy = probe_failure.__cause__
                    assert isinstance(index_busy, packs.EvidenceUnavailable) and index_busy.reason == "busy"
                    assert index_busy.__cause__ is index_failure
            assert probes == ([0] if busy or sidecar_fault else [])
            expected_reads = [("result", anchor.resolve(), successor, 10), ("store", drive.resolve(), successor, 10),
                              ("result", anchor.resolve(), origin, 0)]
            if confined and answer == "absent":
                # The confined pack fallback proves this placement's index authority separately from retry lineage.
                expected_reads.append(("store", anchor.resolve(), origin, 0))
            assert reads == expected_reads
        assert store.bounded_wait(10) == 10  # no wait policy leaked to another operation
    assert artifacts.read_actor_source_bytes(anchor, successor, ref, anchor=anchor) == raw
