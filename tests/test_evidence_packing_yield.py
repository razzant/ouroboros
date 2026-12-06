"""The packing lane preserves the census frontier and yields to unrelated duties."""
import gzip
import os
import pathlib
import subprocess
import sys

import pytest

from ouroboros import evidence_packer as packer, maintenance, maintenance_jobs, store, store_import, store_switch
from ouroboros.server_liveness import job_facts
from ouroboros.storage_removers import place_removers
from tests.test_evidence_packs import _blob, _task, root as root


def test_compatible_boot_uses_the_recorded_frontier_and_does_not_rank_all_bytes(root, monkeypatch):
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    _task(root, "early", blobs=1)
    maintenance.run_job(root, "evidence_packing")
    maintenance.run_job(root, "evidence_packing")
    assert maintenance.due(root, lane="packing") == []
    previous = maintenance_jobs.job(root, "evidence_packing")
    store_import.ensure_current_store(root, with_children=False, body_sha="b" * 40)
    assert maintenance.due(root, lane="packing") == []  # SHA only wakes nothing
    for task in ("later", "latest"):
        _task(root, task, blobs=1)
    prepared, seen = [], []
    read_members, pack = packer.packs.loose_members, packer.packs.pack_task
    with monkeypatch.context() as patch:
        def no_listing(*args):
            raise AssertionError("compatible update requested a whole census")

        def read(*args, **kwargs):
            prepared.append(args[1])
            return read_members(*args, **kwargs)

        def first(*args, **kwargs):
            if not seen:
                assert prepared == [], "decoded candidates' manifests before first archive"
            seen.append(args[1])
            return pack(*args, **kwargs)

        patch.setattr(packer, "_loose_task_ids", no_listing)
        patch.setattr(packer.packs, "loose_members", read)
        patch.setattr(packer.packs, "pack_task", first)
        assert maintenance.run(root, lane="packing")["jobs"]["evidence_packing"]["items"] == 2
    assert set(seen) == {"later", "latest"}
    assert maintenance_jobs.job(root, "evidence_packing")["census"] > previous["census"]


def test_stop_in_addressed_census_does_not_advance_past_any_task(root, monkeypatch):
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    _task(root, "early", blobs=1)
    maintenance.run_job(root, "evidence_packing")
    maintenance.run_job(root, "evidence_packing")
    before = maintenance_jobs.job(root, "evidence_packing")["census"]
    for task in ("later", "latest"):
        _task(root, task, blobs=1)
    interrupted = False
    verdicts = []
    real = packer._stamp

    def stamp(path, task, row):
        nonlocal interrupted
        verdicts.append(task)
        # The pass's own census, the lane's only look at the stamps, is interrupted at its second candidate.
        interrupted = len(verdicts) == 2 or interrupted
        return real(path, task, row)

    with monkeypatch.context() as patch:
        patch.setattr(packer, "_stamp", stamp)
        result = maintenance.run_job(root, "evidence_packing", should_stop=lambda: interrupted)
    assert interrupted and result == {"state": "pending", "items": 0}
    assert maintenance_jobs.job(root, "evidence_packing")["census"] == before
    assert not packer.packs.published_generations(root, "later")
    assert not packer.packs.published_generations(root, "latest")
    assert maintenance.run(root, lane="packing")["jobs"]["evidence_packing"]["items"] == 2
    assert all(packer.packs.published_generations(root, task) for task in ("later", "latest"))


def _packing_fact(root):
    """The Storage fact, and that the health document says the same of the same row."""
    fact = next(row for row in place_removers(root, engine=False)["model_calls"] if row["id"] == "evidence_packing")
    assert job_facts(root)["evidence_packing"]["state"] == fact["state"]
    return fact


@pytest.mark.parametrize("stopped", [False, True])
def test_usage_gets_one_turn_if_index_preparation_fails(root, monkeypatch, stopped):
    name, stop, calls = "evidence_packing", False, []
    segment = root / packer.packs.USAGE_ARCHIVE_REL / "segment_ep1.jsonl"
    segment.parent.mkdir(parents=True)
    segment.write_bytes(b'{"usd":1}\n')
    archive = packer.packs.archive_usage_segments
    original = PermissionError("parent index could not be opened")

    def refuse(*args, **kwargs):
        nonlocal stop
        stop = stopped
        raise original

    def counted(drive, **kwargs):
        assert maintenance_jobs.job(root, name)["state"] == "running"
        calls.append(drive)
        return archive(drive, **kwargs)

    monkeypatch.setattr(packer, "prepare_sweep", refuse)
    monkeypatch.setattr(packer.packs, "archive_usage_segments", counted)
    with pytest.raises(PermissionError) as caught:
        maintenance.run_job(root, name, should_stop=lambda: stop)
    assert caught.value is original
    assert calls == ([] if stopped else [root]) and segment.exists() is stopped
    assert maintenance_jobs.job(root, name)["last_error"]["class"] == "PermissionError"
    assert _packing_fact(root)["state"] == "pending"


def test_usage_unlink_refusal_is_pending_without_a_second_attempt(root, monkeypatch):
    import lzma

    name = "evidence_packing"
    store_import.ensure_current_store(root, with_children=False)
    _task(root, "parent-task", blobs=1)
    segment = root / packer.packs.USAGE_ARCHIVE_REL / "segment_ep1.jsonl"
    segment.parent.mkdir(parents=True)
    raw = b'{"usd":1}\n'
    segment.write_bytes(raw)
    attempts, unlink = [], pathlib.Path.unlink

    def refuse(path, *args, **kwargs):
        if path == segment:
            attempts.append(path)
            raise PermissionError("usage segment still shared")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "unlink", refuse)
        assert maintenance.run_job(root, name) == {"state": "pending", "items": 1}
    assert attempts == [segment] and segment.read_bytes() == raw
    assert lzma.decompress(segment.with_name(segment.name + ".xz").read_bytes()) == raw
    assert _packing_fact(root)["state"] == "pending"
    assert maintenance.run_job(root, name) == {"state": "done", "items": 0}
    assert not segment.exists() and _packing_fact(root)["state"] == "done"


def test_storage_reads_running_only_during_the_named_child_birth(root, monkeypatch):
    from ouroboros import process_identity

    _task(root, "first", blobs=1)
    token = "darwin-start:12345.000001"
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda pid: token if pid == os.getpid() else None)
    monkeypatch.setattr(process_identity, "process_zombie", lambda pid: False)
    facts = []
    original = packer.packs.pack_task

    def packing(*args, **kwargs):
        facts.append(_packing_fact(root))
        assert maintenance.due(root, lane="packing") == []  # no second worker while this owner packs
        return original(*args, **kwargs)

    monkeypatch.setattr(packer.packs, "pack_task", packing)
    assert maintenance.run(root, lane="packing")["jobs"]["evidence_packing"]["state"] == "done"
    [running], done = facts, _packing_fact(root)
    assert running["state"] == "running" and running["observed_at"] >= running["at"]  # the look, never the row's write
    assert done["state"] == "done" and "observed_at" not in done


@pytest.mark.parametrize("seen, state, due", [("alive", "running", False), ("gone", "pending", True),
                                              ("another", "pending", True), ("zombie", "pending", True),
                                              ("unread", "unconfirmed", False), ("no runner", "unconfirmed", False)])
def test_a_row_left_running_is_said_and_finished_by_what_its_process_shows(root, monkeypatch, seen, state, due):
    """No loose evidence at all: an ended child's row is still due and its pass ends it; a live one and one nothing
    was learned of start nothing. Where the macOS record answers nothing, the platform's own probe tells a zombie."""
    from ouroboros import platform_layer, process_containment, process_identity

    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    token, pid = "darwin-start:12345.000001", os.getpid()
    runner = None if seen == "no runner" else {"pid": pid, "birth": token}
    with monkeypatch.context() as patch:
        patch.setattr(platform_layer, "pid_provably_gone", lambda _pid: seen == "gone")
        patch.setattr(process_identity, "process_kernel_birth", lambda _pid: {
            "another": "darwin-start:99999.000001", "unread": None}.get(seen, token))
        patch.setattr(process_identity, "process_zombie", lambda _pid: None)
        patch.setattr(process_containment, "pid_is_zombie", lambda _pid: seen == "zombie")
        maintenance_jobs.record(root, "evidence_packing", state="running", packet_reader_backfill=True,
                                **({"runner": runner} if runner else {}))  # an older body's row names no process
        fact = _packing_fact(root)
        assert fact["state"] == state and fact["observed_at"]
        assert maintenance.due(root, lane="packing") == (["evidence_packing"] if due else [])
        if due:
            assert maintenance.run(root, lane="packing")["jobs"]["evidence_packing"]["state"] == "done"
            assert _packing_fact(root)["state"] == "done" and maintenance.due(root, lane="packing") == []


def test_a_second_run_waits_for_the_lane_before_it_publishes_its_runner(root, monkeypatch):
    """Ownership: the lane's claim is taken before the runner row is published, so a contender that
    finds the claim held writes nothing over the active owner's facts and reports contention alone."""
    _task(root, "sample", blobs=1)
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    maintenance.run_job(root, "evidence_packing")  # the quiet first pass: its row rests done
    maintenance_jobs.record(root, "evidence_packing", state="running", pending=["sample"],
                            runner={"pid": os.getpid(), "birth": "darwin-start:123.000001"})
    owner = maintenance_jobs.job(root, "evidence_packing")
    monkeypatch.setattr(packer.packs, "INDEX_WAIT_SEC", 0.2)  # the claim waits only as long as the test does
    with store.name_lock(root, "packs_sweep.lock", timeout_sec=0.2):  # the active owner's claim
        report = maintenance.run(root, lane="packing")
    assert report["jobs"]["evidence_packing"]["state"] == "pending"  # contention, never a second runner
    assert maintenance_jobs.job(root, "evidence_packing") == owner  # the owner's row is untouched
    assert maintenance.due(root, lane="packing") == ["evidence_packing"]  # the owed pass still runs


def test_the_pass_claims_once_prepares_once_and_hands_both_to_one_run(root, monkeypatch):
    """One acquisition of the sweep lock before the runner row; receipts and the index once under it; then one
    ``run_pass`` with that claim, bounded by the terminal write the row records."""
    _task(root, "sample", blobs=1)
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    order, lock, record = [], store.name_lock, maintenance_jobs.record_in
    finish, build, run_pass = packer._finish_publication, packer.packs.ensure_index, packer.run_pass

    def name_lock(drive, name, **kwargs):
        if name == "packs_sweep.lock":
            order.append("claim")
        return lock(drive, name, **kwargs)

    def record_in(txn, name, **facts):
        if facts.get("state") == "running":
            order.append("runner")
        return record(txn, name, **facts)

    def one_run(*args, **kwargs):
        order.append("run")
        assert isinstance(kwargs["sweep"], packer.PackSweep) and kwargs["through"] == packer.terminal_revision(root)
        return run_pass(*args, **kwargs)

    monkeypatch.setattr(store, "name_lock", name_lock)
    monkeypatch.setattr(maintenance_jobs, "record_in", record_in)
    monkeypatch.setattr(packer, "_finish_publication", lambda r, **kw: order.append("receipts") or finish(r, **kw))
    monkeypatch.setattr(packer.packs, "ensure_index", lambda r: order.append("index") or build(r))
    monkeypatch.setattr(packer, "run_pass", one_run)
    assert maintenance.run(root, lane="packing")["jobs"]["evidence_packing"] == {"state": "done", "items": 1}
    assert order == ["claim", "runner", "receipts", "index", "run"]
    assert maintenance_jobs.job(root, "evidence_packing")["census"] == packer.terminal_revision(root)


def test_the_storage_fact_says_what_the_pass_waits_for(root, monkeypatch):
    """One fact, every consumer (the Storage page, query_data and the mind's health read the same
    projection): how many candidates the next pass continues, none said as zero, never their ids; and what the
    last pass was held by while the dispatcher still finds that witness holding: a cause that went is the plain
    wait to continue, before any pass runs."""
    from ouroboros import evidence_index_retry, evidence_packs as packs

    _task(root, "sample", blobs=1)
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    maintenance.run_job(root, "evidence_packing")
    fact = _packing_fact(root)
    assert (fact["state"], fact["waiting"]) == ("done", 0) and "index_retry" not in fact
    maintenance_jobs.record(root, "evidence_packing", pending=["one", "two"])
    fact = _packing_fact(root)
    assert (fact["state"], fact["waiting"]) == ("done", 2)  # the finished pass stands; two are owed
    directory = packs.packs_dir(root)
    device = directory.stat().st_dev
    witness = {"kind": "space", "device": device, "free": 0, "retry_free": 32,
               "index": evidence_index_retry.file_identity(directory / packs.INDEX_NAME)}
    monkeypatch.setattr(evidence_index_retry, "space_on", lambda _p: [device, 0])
    maintenance_jobs.record(root, "evidence_packing", state="pending", pending=[], index_retry=witness)
    fact = _packing_fact(root)
    assert (fact["state"], fact["waiting"], fact["index_retry"]) == ("pending", 0, "space")
    monkeypatch.setattr(evidence_index_retry, "space_on", lambda _p: [device, 32])  # the disk gained the room
    fact = _packing_fact(root)
    assert fact["state"] == "pending" and "index_retry" not in fact  # no stale wait for space
    maintenance_jobs.record(root, "evidence_packing", index_retry={"kind": "space"})  # a witness of no file holds nothing
    assert "index_retry" not in _packing_fact(root)
    assert maintenance.run(root, lane="packing")["jobs"]["evidence_packing"]["state"] == "done"
    assert "index_retry" not in _packing_fact(root)


def test_an_interrupted_pass_past_the_index_keeps_no_earlier_wait(root):
    """What an earlier pass waited for is not this one's: past the index the witness goes before the census."""
    _task(root, "sample", blobs=1)
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    maintenance_jobs.record(root, "evidence_packing", state="pending", index_retry={"kind": "space"})
    looks = []

    def stop():
        looks.append(1)
        return "index_retry" in maintenance_jobs.job(root, "evidence_packing") and len(looks) > 2

    assert maintenance.run_job(root, "evidence_packing", should_stop=stop)["state"] == "pending"
    row = maintenance_jobs.job(root, "evidence_packing")
    assert row["state"] == "pending" and row["index_retry"] is None and "index_retry" not in _packing_fact(root)


def test_an_earlier_error_is_not_the_mind_s_word_for_a_pass_seen_running(monkeypatch):
    from ouroboros import storage_removers

    error = {"class": "OSError", "at": "2026-11-30T10:00:00Z"}
    running = {"id": "evidence_packing", "state": "running", "at": "", "observed_at": "now", "last_error": error}
    assert storage_removers.not_ok({"model_calls": [running]}) == []
    stopped = {"id": "evidence_packing", "state": "pending", "at": "", "last_error": error}
    assert storage_removers.not_ok({"model_calls": [stopped]}) == ["evidence_packing: last run threw OSError at 2026-11-30T10:00:00Z"]
    unknown = {"id": "evidence_packing", "state": "unconfirmed", "at": "", "observed_at": "now"}
    assert storage_removers.not_ok({"model_calls": [unknown]}) == ["evidence_packing: unconfirmed"]


def test_the_booted_body_brings_a_quiet_archive_s_unpacker_to_its_own_bytes(root, monkeypatch):
    """Main and retained child, beside an archive nothing is owed for: the switch, which runs under the older body,
    installs nothing; the next boot does, opening no pack and creating no archive, and the installed command itself
    then restores one task past another's unreadable sidecar. A refused write never fails the boot."""
    packs = packer.packs
    child, bare = (root / f"state/headless_tasks/{name}/data" for name in ("child", "bare"))
    bare.mkdir(parents=True)
    source = pathlib.Path(packs.__file__).parent
    files = {packs.UNPACKER_NAME: "unpack_evidence.py", packs.README_NAME: "unpack_evidence.README.md"}
    blobs = {}
    for drive in (root, child):
        ref = _blob(drive, b'"kept"')
        packs.write_pack(drive, "sample", 1, [ref])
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


def test_error_record_belongs_to_its_pass_even_if_next_pass_finishes_during_logging(root, monkeypatch):
    _task(root, "sample", blobs=1)
    old = packer.prepare_sweep

    def first(*_args, **_kwargs):
        monkeypatch.setattr(packer, "prepare_sweep", old)
        raise OSError("old pass failed")

    def next_on_log(*args, **_kwargs):
        seen = maintenance_jobs.job(root, "evidence_packing")
        assert seen["last_error"]["class"] == "OSError" and seen["state"] == "pending"
        assert maintenance.run_job(root, "evidence_packing")["state"] == "done"

    monkeypatch.setattr(packer, "prepare_sweep", first)
    monkeypatch.setattr(maintenance.log, "warning", next_on_log)
    assert maintenance.run(root, lane="packing")["status"] == "failed"  # the original call
    assert maintenance_jobs.job(root, "evidence_packing")["state"] == "done"
    assert "last_error" not in maintenance_jobs.job(root, "evidence_packing")  # the latest pass
