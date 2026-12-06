"""A whole census (no readable position: the first run, or after an incompatible writer), on the maintenance path.

What stands before its first archive, counted at that moment; what a killed child leaves behind and its successor
looks at again (a child ends by its work or by ``process.kill``: it gets no Stop to save anything at); and that the
place it saves finds work and never decides what may leave the disk.
"""
from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import time
import types

import pytest

from ouroboros import evidence_packer as packer
from ouroboros import evidence_packs as packs
from ouroboros import maintenance, maintenance_jobs, observability, store, store_import, task_store
from ouroboros.task_custody import task_custody_lock
from tests._cost_meter import CostMeter, tagged
from tests.test_evidence_packs import REPO, _blob, _handle_path, _loose, _result, _task
from tests.test_evidence_packs import root as root

NAME = "evidence_packing"


def _older_body(root):
    """An incompatible writer's boot: it replaces the whole stamp, so no recorded position reads."""
    with store.open_store(root, write=True) as txn:
        txn.set_meta("last_store_body", {"sha": "older", "at": "2026-11-01T00:00:00+00:00"})


def _history(root, count):
    """``count`` settled tasks an earlier census recorded: folders and rows, nothing loose in them."""
    ids = [f"old-{n:03d}" for n in range(count)]
    for task in ids:
        (root / "observability" / "calls" / task).mkdir(parents=True)
    with store.open_store(root, write=True) as txn:
        for task in ids:
            txn.store_task({"task_id": task, "status": "completed", "_schema_version": 1})
    packs.ensure_index(root)
    packer._record_swept(root, {task: packer._stamp(root, task, row) for task, row in packer.task_rows(root, ids).items()})


def _rows(root, phase):
    log = root / "logs" / "supervisor.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return [row for row in rows if row.get("type") == "storage_pack" and row.get("phase") == phase]


def _first_archive(root, monkeypatch):
    """One packing job; what it had done when its first pack was published and when its first file went."""
    seen, stamped, listed, kept, pages = {}, [], [], [], []
    stamp, listing, page = packer._stamp, packer._loose_task_ids, packer.census_page
    write, collect, refs = packs.write_pack, packer.PackSweep.collect_keep, packs.manifest_blob_refs

    def moment(name):
        if name not in seen:
            counts = meter.snapshot("pass")["counts"]
            seen[name] = {"stamps": len(stamped), "listings": len(listed), "pages": len(pages), "keep": len(kept),
                          **{key: counts.get(key, 0) for key in ("stat:root", "stat:task_results", "dir_entries", "commits",
                                                                 "rows_crossed")}}

    def publish(*args, **kwargs):
        out = write(*args, **kwargs)
        moment("archive")
        return out

    def collecting(sweep, rows):
        with monkeypatch.context() as inside:
            inside.setattr(packs, "manifest_blob_refs", lambda r, task: kept.append(task) or refs(r, task))
            collect(sweep, rows)

    unlink = packs.unlink_loose
    with monkeypatch.context() as patch, CostMeter(root) as meter:
        patch.setattr(packer, "_stamp", lambda r, task, row: stamped.append(task) or stamp(r, task, row))
        patch.setattr(packer, "_loose_task_ids", lambda *a: listed.append(1) or listing(*a))
        patch.setattr(packer, "census_page", lambda *a: pages.append(1) or page(*a))
        patch.setattr(packs, "write_pack", publish)
        patch.setattr(packer.PackSweep, "collect_keep", collecting)
        patch.setattr(packs, "unlink_loose", lambda *a, **k: moment("unlink") or unlink(*a, **k))
        assert tagged("pass", lambda: maintenance.run(root, lane="packing"))["jobs"][NAME]["state"] == "done"
    return seen, {"stamps": len(stamped), "listings": len(listed), "keep": kept}


def test_the_first_archive_waits_for_one_page_whatever_the_history(tmp_path, monkeypatch):
    """After an incompatible writer, over 12 and 48 quiet tasks: before the first pack is published the pass read
    one page of rows, probed that page's folders, listed no directory and read no live task's records; the
    keep-set is read before the first unlink, as much as the live tasks hold. The work that writer left comes
    first. The whole census is still taken, in one job: every quiet task is looked at, the folder without a row
    counted, for one store write a full page beside the three of any pass (its runner, its census, its end)."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 8)
    measured = {}
    for name, count in (("warm", 12), ("few", 12), ("many", 48)):  # the first fills this process's own caches
        data = tmp_path / name
        data.mkdir()
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
        store_import.ensure_current_store(data, with_children=False, body_sha="a" * 40)
        _history(data, count)
        _older_body(data)
        shared = b'{"shared": "with the live task"}'
        refs, _ = _task(data, "left-behind", blobs=1, payloads=[shared])
        _task(data, "live", status="running", blobs=1, payloads=[shared])
        (data / "observability" / "calls" / "stray").mkdir()
        store_import.ensure_current_store(data, with_children=False, body_sha="b" * 40)
        written = maintenance._revision(data)
        store.close_connections()
        measured[name], total = _first_archive(data, monkeypatch)
        assert total["stamps"] >= count + 3 and total["listings"] == 1 and set(total["keep"]) == {"live"}
        assert packs.published_generations(data, "left-behind") and _loose(refs[0])  # its live sharer keeps the blob
        [done] = _rows(data, "completed")
        assert (done["storeless"], done["live"], done["kept"], done["packed"]) == (1, 1, 1, 1)
        row = maintenance_jobs.job(data, NAME)
        assert (row["state"], row["cursor"], row["done"], row["census"]) == ("done", None, None, packer.terminal_revision(data))
        portions = _rows(data, "portion")
        assert len(portions) == (count + 2) // 8  # one saved place a full page, none for the last
        assert maintenance._revision(data) - written == 3 + len(portions)
    print(json.dumps(measured))
    assert measured["few"] == measured["many"], "what precedes the first archive grew with the history"
    archive, unlink = measured["many"]["archive"], measured["many"]["unlink"]
    assert (archive["pages"], archive["listings"], archive["keep"], unlink["keep"]) == (1, 0, 0, 1)
    assert archive["stamps"] == 8


CHILD = """
import pathlib, sys, time
from ouroboros import evidence_packer as packer, evidence_packs as packs, maintenance
root, log, hold = sys.argv[1], open(sys.argv[2], "a", buffering=1), sys.argv[3]
packer.CENSUS_PAGE = 2
stamp, pack = packer._stamp, packs.pack_task

def stamped(data, task, row):
    log.write(f"look {task}\\n")
    return stamp(data, task, row)

def packed(data, task, **kwargs):
    if task == hold:
        log.write(f"hold {task}\\n")
        time.sleep(600)
    out = pack(data, task, **kwargs)
    log.write(f"pack {task}\\n")
    return out

packer._stamp, packs.pack_task = stamped, packed
sys.exit(maintenance.main(["--data-root", root, "--lane", "packing"]))
"""


def _child(root, log, hold=""):
    return subprocess.Popen([sys.executable, "-c", CHILD, str(root), str(log), hold], cwd=str(REPO),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def _lines(log, word):
    text = log.read_text(encoding="utf-8") if log.exists() else ""
    return [line.split()[1] for line in text.splitlines() if line.startswith(word + " ")]


@contextlib.contextmanager
def _held_child(root, log, monkeypatch, hold):
    """A child of the packing lane inside its pack of HOLD; the server half's own ``stop`` (Panic, Restart, server
    exit) ends it: ``process.kill``, nothing asked of the child."""
    started = []
    unit = maintenance.MaintenanceChild("packing")
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", lambda *a, **k: started.append(_child(root, log, hold)) or started[0])
    assert unit.tick(root, REPO)
    try:
        deadline = time.monotonic() + 120
        while not _lines(log, "hold"):
            assert time.monotonic() < deadline and not (started and started[0].poll()), "the child never reached its task"
            time.sleep(0.05)
        yield started[0]
        assert started[0].poll() is None, "the child ended by itself"
    finally:
        unit.stop()
        unit._thread.join(30)
    assert started[0].poll() not in (None, 0)


def _whole(root, refs):
    """Each task's generations and that every reference reads back its own bytes, from loose or pack."""
    for task, (blobs, handle) in refs.items():
        assert all(packs.blob_bytes(root, ref, task_id=task) for ref in blobs), task
        assert packs.handle_bytes(root, task, handle["path"]), task
    return {task: [side["generation"] for side in packs.published_generations(root, task)] for task in refs}


def test_a_killed_child_leaves_its_finished_portions_and_its_successor_repeats_one(root, monkeypatch, tmp_path):
    """A real child of the packing lane is killed by the server half's ``stop`` in its second page. Its first page
    is in the job row already; the ordinary lane's job ran to its end beside it. The successor first takes what was
    written behind the saved place since (a task closed, one closed again with late evidence), then repeats only the
    page the kill cut, skips what is packed there, and goes on; no task is packed twice, none is missed, and a task
    that resumed ahead of the place is left to its own pass."""
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    refs = {f"t{n}": _task(root, f"t{n}", blobs=1) for n in range(6)}  # walked t5, t4 | t3, t2 | t1, t0
    (root / "observability" / "calls" / "stray").mkdir()
    log = tmp_path / "first.log"
    with _held_child(root, log, monkeypatch, "t3"):
        row = maintenance_jobs.job(root, NAME)
        assert row["state"] == "running" and row["done"] == 2 and row["pending"] == [] and row.get("census") is None
        assert _lines(log, "pack") == ["t4", "t5", "t2"]
        maintenance_jobs.record(root, "legacy_reconcile", state="pending", cursor="", done=0)
        assert maintenance.run(root, lane="ordinary")["jobs"]["legacy_reconcile"]["state"] == "done"
    assert maintenance_jobs.job(root, NAME)["cursor"] == row["cursor"] and maintenance.due(root, lane="packing") == [NAME]

    late = _blob(root, b'{"late": "a closed task of the first page"}')
    observability.write_call_manifest(root, task_id="t5", call_id="late", manifest={"ref": late})
    _result(root, "t5", "completed")
    refs["new"] = _task(root, "new", blobs=1)
    _result(root, "t0", "running")
    store.close_connections()
    log = tmp_path / "second.log"
    with _child(root, log) as child:
        try:
            child.communicate(timeout=240)
        finally:
            child.kill()
    assert child.returncode == 0
    assert _lines(log, "look")[:2] == ["new", "t5"] and "t4" not in _lines(log, "look")
    assert _lines(log, "pack")[:2] in (["new", "t5"], ["t5", "new"]) and _lines(log, "pack")[2:] == ["t3", "t1"]
    assert _whole(root, refs) == {"t0": [], "t1": [1], "t2": [1], "t3": [1], "t4": [1], "t5": [1, 2], "new": [1]}
    assert packs.blob_bytes(root, late, task_id="t5") and not _loose(late) and all(_loose(ref) for ref in refs["t0"][0])
    row = maintenance_jobs.job(root, NAME)
    assert (row["state"], row["cursor"], row["pending"], row["census"]) == ("done", None, [], packer.terminal_revision(root))
    [done] = _rows(root, "completed")
    assert done["storeless"] == 1, "a task an earlier child looked at was taken for a folder without a row"

    _result(root, "t0", "completed")
    with monkeypatch.context() as patch:
        patch.setattr(packer, "census_page", lambda *a: pytest.fail("the position was readable"))
        assert maintenance.run(root, lane="packing")["jobs"][NAME]["state"] == "done"
        maintenance.run(root, lane="packing")  # the look its unlinks owe
    assert _whole(root, refs)["t0"] == [1] and not any(_loose(ref) for blobs, _ in refs.values() for ref in blobs)
    assert packer.changed_tasks(root) == [] and maintenance.due(root, lane="packing") == []


def _stopped_after(root, monkeypatch, packed_tasks, during=lambda: None):
    """A pass ended once it packed that many: where it got is in the job row, as a kill there would leave it. DURING
    happens at its first pack, before that pack's page has its place saved."""
    packed, pack = [], packs.pack_task

    def packing(r, task, **kwargs):
        if not packed:
            during()
        packed.append(task)
        return pack(r, task, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(packs, "pack_task", packing)
        outcome = maintenance.run_job(root, NAME, should_stop=lambda: len(packed) >= packed_tasks)
    assert outcome["state"] == "pending"
    return packed


def test_a_place_saved_under_another_writers_chain_is_not_read(root, monkeypatch):
    """Both directions. The walk stopped below ``t3``; an incompatible body closed a task above that place without
    stamping it. Its boot broke the chain, so the next pass starts at the last written row and packs the task. A
    compatible boot keeps the place. A counter below the place's (a store put back from a copy) drops it too."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 2)
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    for n in range(6):
        _task(root, f"t{n}", blobs=1)
    assert len(_stopped_after(root, monkeypatch, 3)) == 3
    row, counter = maintenance_jobs.job(root, NAME), packer.terminal_revision(root)
    assert row.get("census") is None
    place = packer.saved_walk(row, counter, packer.store_body(root))
    assert place == {"terminal": counter, "before": row["cursor"]["before"]}
    assert packer.saved_walk(row, counter - 1, packer.store_body(root)) is None
    store_import.ensure_current_store(root, with_children=False, body_sha="c" * 40)
    assert packer.saved_walk(row, counter, packer.store_body(root)) == place  # an update that keeps the chain

    _older_body(root)
    refs, _ = _task(root, "by-the-older-body", blobs=1)
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET terminal_seq=NULL WHERE task_id='by-the-older-body'")
    store_import.ensure_current_store(root, with_children=False, body_sha="d" * 40)
    assert packer.saved_walk(row, packer.terminal_revision(root), packer.store_body(root)) is None
    assert maintenance.run(root, lane="packing")["jobs"][NAME]["state"] == "done"
    assert packs.published_generations(root, "by-the-older-body") and not _loose(refs[0])


def test_a_begun_walk_is_finished_before_a_position_is_read_again(root, monkeypatch):
    """A store put back from a copy stands below the position its row records, so every row is owed a look and the pass
    is cut short. Three closures later (one of a task its first page saw running, before that page's place was saved)
    the counter reads as that position again, which covers nothing left below the place: the walk is still due, takes
    what closed behind it and goes on."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 2)
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    refs = {f"t{n}": _task(root, f"t{n}", blobs=1) for n in range(6)}
    refs["closing"] = _task(root, "closing", status="running", blobs=1)  # walked closing, t5 | t4, t3 | t2, t1 | t0
    ahead = packer.terminal_revision(root) + 3
    maintenance_jobs.record(root, NAME, state="done", terminal=ahead, census=ahead, body=packer.store_body(root),
                            quiet=True, pending=[], packet_reader_backfill=True)
    assert len(_stopped_after(root, monkeypatch, 2, lambda: _result(root, "closing", "completed"))) == 2
    refs.update((task, _task(root, task, blobs=1)) for task in ("new-a", "new-b"))
    row = maintenance_jobs.job(root, NAME)
    assert row["done"] == 2 and packer.census_since(row, packer.terminal_revision(root), packer.store_body(root)) == ahead
    assert maintenance.due(root, lane="packing") == [NAME]
    assert maintenance.run(root, lane="packing")["jobs"][NAME]["state"] == "done"
    assert set(map(tuple, _whole(root, refs).values())) == {(1,)} and maintenance_jobs.job(root, NAME)["cursor"] is None


def test_a_reader_that_ends_in_place_ahead_of_the_walk_frees_its_blobs_on_the_next_pass(root, monkeypatch):
    """A task an older body flagged under review is cleared in place (``reclassify_review_collection``: the row keeps
    its place in the order of writes) after the pass took its keep-set and before its page: the pack it gets leaves its
    blobs to the keep-set that still names them, so it stays owed, and the next pass removes them."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 1)
    refs, handle = _task(root, "reviewed", blobs=1)
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET review_collection_pending=1 WHERE task_id='reviewed'")
    _task(root, "first", blobs=1)
    collect = packer.PackSweep.collect_keep

    def collected(sweep, rows):
        collect(sweep, rows)
        assert task_store.reclassify_review_collection(root, "reviewed")

    with monkeypatch.context() as patch:
        patch.setattr(packer.PackSweep, "collect_keep", collected)
        report = packer.run_pass(root)
    assert (report["packed"], report["kept"], report["unfinished"]) == (2, 1, ["reviewed"])
    assert _loose(refs[0]) and not _handle_path(root, "reviewed", handle).exists()
    report = packer.run_pass(root, since=packer.terminal_revision(root), owed=["reviewed"])
    assert (report["packed"], report["unlinked"], report["unfinished"]) == (0, 1, [])
    assert not _loose(refs[0]) and packs.blob_bytes(root, refs[0], task_id="reviewed")


def test_a_review_flag_cleared_behind_the_saved_place_brings_its_task_back_by_its_terminal_write(root, monkeypatch):
    """The first census reads a closed task an older body flagged under review (held: its stamp recorded, nothing
    packed) and saves its place below it; the flag is then cleared in place, behind that place, and the pass is cut.
    Unlike a reader that ends ahead of the walk, no page meets the task again: the clear's terminal write is what the
    successor's catch-up reads, so it packs. A clear that changes nothing (already 0, a legacy NULL) or a running
    row's moves no counter."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 1)
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    refs = {task: _task(root, task, blobs=1) for task in ("t0", "t1", "reviewed")}  # walked reviewed | t1 | t0
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET review_collection_pending=1 WHERE task_id='reviewed'")

    def clear():  # t1's pack: the held task's page, which had no candidate, has its place saved
        assert maintenance_jobs.job(root, NAME)["done"] == 1
        assert task_store.reclassify_review_collection(root, "reviewed")

    assert _stopped_after(root, monkeypatch, 1, clear) == ["t1"]
    place = maintenance_jobs.job(root, NAME)["cursor"]
    assert task_store.terminal_writes_since(root, place["terminal"]) == ["reviewed"]  # what the catch-up reads
    looked, stamp = [], packer._stamp
    with monkeypatch.context() as patch:
        patch.setattr(packer, "_stamp", lambda r, task, row: looked.append(task) or stamp(r, task, row))
        assert maintenance.run(root, lane="packing")["jobs"][NAME]["state"] == "done"
    assert looked[0] == "reviewed" and "t1" not in looked  # by its address first; t1 stays behind the place
    assert _whole(root, refs) == {"t0": [1], "t1": [1], "reviewed": [1]} and not _loose(refs["reviewed"][0][0])

    _result(root, "running", "running")
    with store.open_store(root, write=True) as txn:  # a legacy NULL; a running row an older body flagged
        txn.conn.execute("UPDATE tasks SET review_collection_pending=NULL WHERE task_id='t0'")
        txn.conn.execute("UPDATE tasks SET review_collection_pending=1 WHERE task_id='running'")
    counter = packer.terminal_revision(root)
    assert not task_store.reclassify_review_collection(root, "reviewed")  # already 0
    assert not task_store.reclassify_review_collection(root, "t0")
    assert task_store.reclassify_review_collection(root, "running")  # cleared; a live row's write moves no counter
    assert packer.terminal_revision(root) == counter and task_store.terminal_writes_since(root, counter) == []


def test_a_keep_set_that_cannot_be_taken_ends_the_pass_and_unlinks_nothing(root, monkeypatch):
    """The first pack is written before the keep-set, never the first unlink: a held store there is the pass's own
    contention (the job stays due), not a fault of the candidate that asked, and the next pass uses the same pack."""
    refs, handle = _task(root, "a", blobs=1)
    _task(root, "b", blobs=1)
    with monkeypatch.context() as patch:
        patch.setattr(packer, "keep_rows", lambda *a, **k: (_ for _ in ()).throw(store.StoreBusy("held", reason="contention")))
        assert maintenance.run(root, lane="packing")["jobs"][NAME] == {"state": "pending", "items": 0}
    from ouroboros import task_source_store as tss
    assert not _rows(root, "fault") and _loose(refs[0]) and (_handle_path(root, "a", handle).exists() or tss.get_source_info(root, "a", handle["path"]) is not None)
    assert sum(len(packs.published_generations(root, task)) for task in "ab") == 1
    assert maintenance.due(root, lane="packing") == [NAME]
    assert maintenance.run(root, lane="packing")["jobs"][NAME] == {"state": "done", "items": 2}
    assert [side["generation"] for side in packs.published_generations(root, "a")] == [1] and not _loose(refs[0])


def test_a_saved_place_names_what_its_pages_left_owed_and_the_pass_rests_on_its_own_writes(root, monkeypatch):
    """Three candidates whose custody locks are held: each is named in the place saved after its page, so a kill
    there forgets none, and the pass that deferred them waits for a writer, never for the places it wrote itself."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 1)
    for n in range(3):
        _task(root, f"t{n}", blobs=1)
    seen, pack = [], packs.pack_task
    monkeypatch.setattr(packs, "pack_task", lambda r, task, **k: seen.append(
        (task, maintenance_jobs.job(r, NAME)["pending"])) or pack(r, task, **k))
    with contextlib.ExitStack() as held:
        assert all(held.enter_context(task_custody_lock(root, f"t{n}")) for n in range(3))
        assert maintenance.run_job(root, NAME) == {"state": "done", "items": 3}
    assert seen == [("t2", []), ("t1", ["t2"]), ("t0", ["t1", "t2"])]
    assert maintenance_jobs.job(root, NAME)["pending"] == ["t0", "t1", "t2"] and maintenance.due(root, lane="packing") == []
    _result(root, "elsewhere", "running")
    assert maintenance.due(root, lane="packing") == [NAME] and maintenance.run_job(root, NAME)["items"] == 3
    assert [len(packs.published_generations(root, f"t{n}")) for n in range(3)] == [1, 1, 1]
    assert maintenance_jobs.job(root, NAME)["pending"] == []


def test_a_place_the_store_refuses_to_take_is_covered_by_the_next(root, monkeypatch):
    """Saving a place is an address, not the work: a held store loses that one address alone, and the pass goes on."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 1)
    for n in range(3):
        _task(root, f"t{n}", blobs=1)
    record, refused = maintenance_jobs.record_in, []

    def refusing(txn, name, **facts):
        if facts.get("cursor") and not refused:
            refused.append(facts["done"])
            raise store.StoreBusy("held", reason="contention")
        return record(txn, name, **facts)

    monkeypatch.setattr(maintenance_jobs, "record_in", refusing)
    assert maintenance.run(root, lane="packing")["jobs"][NAME] == {"state": "done", "items": 3}
    assert refused == [1] and [row["done"] for row in _rows(root, "portion")] == [1, 2, 3]
    assert all(packs.published_generations(root, f"t{n}") for n in range(3))


def test_an_increment_reads_one_page_before_publishing_and_keeps_its_upper_bound(root, monkeypatch):
    """Use the real maintenance entry and a populated pack index, not a scan of an empty index."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 2)
    for n in range(3):
        _task(root, f"hist-{n}", blobs=1)
    assert maintenance.run_job(root, NAME)["state"] == "done"
    fence = maintenance_jobs.job(root, NAME)["census"]
    for n in range(7):
        _task(root, f"new-{n}", blobs=1)
    upper = packer.terminal_revision(root)
    selected, probed, anchors = [], [], []
    lookup, loose = task_store.terminal_write_page, packer._task_loose
    newest, publish = packer._newest_pack_time, packs.write_pack

    def page(r, since, through, size):
        result = lookup(r, since, through, size)
        selected.extend(task for task, _ in result)
        return result

    published = []

    def first_publish(*args, **kwargs):
        written = publish(*args, **kwargs)
        published.append(1)
        if len(published) == 1:
            assert selected == probed == ["new-6", "new-5"]
            assert len(anchors) == 1
            _task(root, "post-fence", blobs=1)
        return written

    with monkeypatch.context() as patch:
        def forbidden(*a, **k):
            pytest.fail("the maintenance increment performed a second or unbounded discovery")

        patch.setattr(packer, "packing_pending", forbidden)
        patch.setattr(packer, "census_page", forbidden)
        patch.setattr(task_store, "terminal_writes_since", forbidden)
        patch.setattr(task_store, "terminal_write_page", page)
        patch.setattr(packer, "_task_loose", lambda r, task: probed.append(task) or loose(r, task))
        patch.setattr(packer, "_newest_pack_time", lambda r: anchors.append(1) or newest(r))
        patch.setattr(packs, "write_pack", first_publish)
        assert maintenance.run_job(root, NAME) == {"state": "done", "items": 7}
    assert fence < upper < packer.terminal_revision(root)
    assert maintenance_jobs.job(root, NAME)["census"] == upper
    assert selected == probed == [f"new-{n}" for n in reversed(range(7))] and anchors == [1]
    assert not packs.published_generations(root, "post-fence")
    assert maintenance.run_job(root, NAME)["state"] == "done"
    assert packs.published_generations(root, "post-fence")


def test_interrupted_increment_restarts_at_the_committed_fence(root, monkeypatch):
    monkeypatch.setattr(packer, "CENSUS_PAGE", 2)
    _task(root, "old", blobs=1)
    assert maintenance.run_job(root, NAME)["state"] == "done"
    fence = maintenance_jobs.job(root, NAME)["census"]
    tasks = [f"closed-{n}" for n in range(5)]
    for task in tasks:
        _task(root, task, blobs=1)
    first, = _stopped_after(root, monkeypatch, 1)
    assert maintenance_jobs.job(root, NAME)["census"] == fence
    assert packs.published_generations(root, first)
    assert sum(bool(packs.published_generations(root, name)) for name in tasks) == 1
    _task(root, "also-closed", blobs=1)
    assert maintenance.run_job(root, NAME)["state"] == "done"
    assert all([side["generation"] for side in packs.published_generations(root, name)] == [1]
               for name in [*tasks, "also-closed"])


def test_the_resumed_folder_tail_reads_no_whole_task_scan(root, monkeypatch):
    """The folder tail of a resumed census checks stray names against tasks in bounded batches; it never
    crosses every task row under one read transaction."""
    from ouroboros import store

    _task(root, "rowed", blobs=1)
    (root / "observability" / "calls" / "stray").mkdir(parents=True)
    packer.run_pass(root)

    def no_scan(self):
        raise AssertionError("the folder tail crossed every task row")

    monkeypatch.setattr(store.Txn, "task_ids", no_scan)
    report = packer.run_pass(root, walk={"terminal": packer.terminal_revision(root), "before": 2 ** 63 - 1})
    assert report["storeless"] == 1, report


def test_the_held_council_backfill_takes_one_page_per_pass_and_keeps_its_place(root, monkeypatch):
    """Rows an older census could have left held are owed once, a page per pass beside the census (the write that
    starts a pass reads one page, never the whole list), and the job row keeps where the backfill got until done."""
    monkeypatch.setattr(packer, "CENSUS_PAGE", 2)
    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    held = [f"held-{n}" for n in range(5)]
    for task in held:
        _task(root, task, blobs=1)
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET plan_collection_pending=1 WHERE task_id LIKE 'held-%'")
    taken = []
    original = packer.pending_plan_backfill

    def page(txn, **kwargs):
        found = original(txn, **kwargs)
        if not kwargs.get("check"):
            taken.append(found)
        return found

    monkeypatch.setattr(packer, "pending_plan_backfill", page)
    positions = []
    for _ in range(4):
        assert maintenance.due(root, lane="packing") == [NAME]
        maintenance.run_job(root, NAME)
        positions.append(maintenance_jobs.job(root, NAME)["packet_reader_backfill"])
        if positions[-1] is True:
            break
    assert taken == [held[:2], held[2:4], held[4:]] and positions == ["held-1", "held-3", True]
    assert maintenance.due(root, lane="packing") == []


def _dispatch(root, monkeypatch, *, retry):
    """The supervisor's packing look (``MaintenanceChild._run``) and the child it spawns, through the child's real
    argument path (``maintenance.main``), run in this process; the spawned argument lists are returned."""
    from ouroboros import process_custody

    spawned = []

    def spawn(data_root, _repo, _purpose, *, args=(), **_kwargs):
        spawned.append(args)
        monkeypatch.setattr(process_custody, "adopt_session_id", lambda *_a: None)
        monkeypatch.setattr(process_custody, "start_parent_lifeline", lambda **_k: None)
        monkeypatch.setattr(maintenance, "_lower_priority", lambda: None)
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data_root))
        return types.SimpleNamespace(pid=0, returncode=maintenance.main(["--data-root", str(data_root), *args]))

    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    monkeypatch.setattr(maintenance, "finish_maintenance_job", lambda *_a, **_k: {})
    maintenance.MaintenanceChild("packing")._run(root, root, retry)
    return spawned


def test_a_receipt_a_finished_pass_left_unchanged_waits_for_the_retry_look(root, monkeypatch):
    """A sealed pair whose finish keeps failing stays that pair's fault: the same receipt unchanged starts no pass of
    its own on later looks and is not tried again by passes other work starts, the reconcile cadence's retry look
    (dispatched with ``--retry``) tries it, and a changed one is due and tried. Under a space witness the receipt's
    recovery stays independent of the blocked rebuild, on the same terms."""
    from ouroboros import evidence_index_retry as index_retry, evidence_pack_publication as publication

    store_import.ensure_current_store(root, with_children=False, body_sha="a" * 40)
    _task(root, "first", blobs=1)
    maintenance.run_job(root, NAME)
    directory = packs.packs_dir(root)
    marker = directory / publication.RECEIPTS / "stuck.xz"
    marker.parent.mkdir(exist_ok=True)
    marker.write_text("[]")
    failed = []
    monkeypatch.setattr(packer, "_finish_pair", lambda *_a: failed.append(1) or (_ for _ in ()).throw(PermissionError("held")))
    assert maintenance.due(root, lane="packing") == [NAME]
    assert maintenance.run_job(root, NAME)["state"] == "done" and len(failed) == 1
    assert maintenance_jobs.job(root, NAME)["publication_faults"] == {"stuck.xz": list(publication._stamp(marker))}
    assert maintenance.due(root, lane="packing") == [] and _dispatch(root, monkeypatch, retry=False) == []
    _task(root, "second", blobs=1)  # unrelated work is not held by the receipt, nor does it retry the receipt
    assert maintenance.due(root, lane="packing") == [NAME]
    for _ in range(2):  # the pack, then the follow-up its unlinks owe (``quiet``)
        maintenance.run_job(root, NAME)
    assert packs.published_generations(root, "second") and maintenance.due(root, lane="packing") == []
    assert len(failed) == 1
    assert _dispatch(root, monkeypatch, retry=True) == [("--lane", "packing", "--retry")] and len(failed) == 2
    assert maintenance.due(root, lane="packing") == []
    marker.write_text("[ ]")
    assert maintenance.due(root, lane="packing") == [NAME]
    assert _dispatch(root, monkeypatch, retry=False) == [("--lane", "packing")] and len(failed) == 3
    index = directory / packs.INDEX_NAME  # the disk is too full for a rebuild beside this index file
    maintenance_jobs.record(root, NAME, index_retry={"kind": "space", "device": directory.stat().st_dev, "free": 10**18,
                                                     "retry_free": 10**18 + 1, "index": index_retry.file_identity(index)})
    assert packs.index_retry_blocked(root, maintenance_jobs.job(root, NAME)["index_retry"])
    assert maintenance.due(root, lane="packing") == []  # the receipt as the last pass left it
    marker.write_text("[  ]")
    assert maintenance.due(root, lane="packing") == [NAME]
    assert _dispatch(root, monkeypatch, retry=False) == [("--lane", "packing")] and len(failed) == 4
    row = maintenance_jobs.job(root, NAME)
    assert row["index_retry"]["kind"] == "space" and row["publication_faults"] == {"stuck.xz": list(publication._stamp(marker))}
    assert maintenance.due(root, lane="packing") == [] and _dispatch(root, monkeypatch, retry=False) == []
    assert _dispatch(root, monkeypatch, retry=True) == [("--lane", "packing", "--retry")] and len(failed) == 5
