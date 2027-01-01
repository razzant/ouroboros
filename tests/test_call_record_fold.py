"""A finished task's call records take their dense form in the same file: nothing is lost, wherever the fold ends."""
import contextlib
import gzip
import hashlib
import json
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from ouroboros import (
    call_cards, call_record_fold, maintenance, maintenance_jobs, observability, record_compression, store, task_custody,
    task_source_dense as dense, task_source_store as tss, tool_call_log,
)
from ouroboros.extension_surface_names import extension_name_prefix, extension_surface_name
from ouroboros.store_import import ensure_current_store
from ouroboros.task_results import write_task_result
from tests._call_records import DECIDED, INVOCATIONS, bodies, folded, is_dense, reference, written

TASK = "finished-task"


def _cards(root, task=TASK):
    with call_cards.CallFolder(observability.call_manifest_directory(root, task)) as cards:
        return {name: (cards.read(name), at) for name, at in cards.names().items()}


def _files(root, task=TASK):
    return {path.name for path in observability.call_manifest_directory(root, task).iterdir()}


def test_every_record_reads_back_the_same_and_only_evidence_leaves_its_files(tmp_path):
    cards = written(tmp_path, TASK)
    before, place = bodies(tmp_path, TASK), tss.call_container_path(tmp_path, TASK)
    answer, freed = call_record_fold.fold(tmp_path, TASK)
    assert answer == "folded" and freed > 0
    assert bodies(tmp_path, TASK) == before and any(name.endswith(".json.shared") for name in before)
    assert _cards(tmp_path) == cards, "bytes and times"
    assert _files(tmp_path) == {f"{family}_1.json" for family in DECIDED}
    for raw, _ in cards.values():
        payload = observability.read_blob_ref(tmp_path, json.loads(raw)["full_payload_ref"], task_id=TASK)
        assert isinstance(payload, dict)
    with contextlib.closing(sqlite3.connect(place)) as conn:
        # What makes a body from before this form refuse the file by its type instead of missing its rows.
        assert conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == "2" != str(tss.SCHEMA_VERSION)
        assert conn.execute("SELECT COUNT(*) FROM source").fetchone()[0] == 0
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert call_record_fold.fold(tmp_path, TASK) == ("done", 0)


def test_a_late_record_stands_beside_the_dense_ones_until_the_next_fold(tmp_path):
    cards = folded(tmp_path, TASK)
    before = bodies(tmp_path, TASK)
    again = observability.read_blob_ref(tmp_path, json.loads(cards["safety_1.json"][0])["full_payload_ref"], task_id=TASK)
    observability.write_blob(tmp_path, again, task_id=TASK)  # a record it holds already takes no row
    observability.persist_call(tmp_path, task_id=TASK, call_id="late", call_type="tool_call", payload={"result": "late"})
    late = (observability.call_manifest_path(tmp_path, TASK, "late")).read_bytes()
    now = bodies(tmp_path, TASK)
    assert before.items() <= now.items() and len(now) == len(before) + 1
    assert _cards(tmp_path)["late.json"][0] == late and "late.json" in _files(tmp_path)
    assert call_record_fold.fold(tmp_path, TASK)[0] == "joined"
    assert bodies(tmp_path, TASK) == now and _cards(tmp_path)["late.json"][0] == late and "late.json" not in _files(tmp_path)


def test_a_card_written_again_at_its_address_wins_and_replaces_the_moved_one(tmp_path):
    cards = folded(tmp_path, TASK)
    name, path = "safety_1.json", observability.call_manifest_path(tmp_path, TASK, "safety_1")
    newer = json.dumps({**json.loads(cards[name][0]), "seen": "again"}).encode()
    path.write_bytes(newer)
    assert call_cards.read(path) == newer
    assert call_record_fold.fold(tmp_path, TASK)[0] == "joined"
    assert not path.exists() and call_cards.read(path) == newer


@pytest.mark.parametrize("when", ["after the texts were read", "after the form was ready"])
def test_a_record_written_while_the_form_is_prepared_leaves_everything_as_it_was(tmp_path, monkeypatch, when):
    cards = written(tmp_path, TASK)
    pieces, prepare = call_record_fold._pieces, call_record_fold._prepare
    late = lambda: observability.write_blob(tmp_path, {"written": "meanwhile"}, task_id=TASK)  # noqa: E731

    def read_then_late(conn):
        yield from pieces(conn)
        late()

    def ready_then_late(*args):
        form = prepare(*args)
        late()
        return form

    monkeypatch.setattr(call_record_fold, *(("_pieces", read_then_late) if "texts" in when else ("_prepare", ready_then_late)))
    assert call_record_fold.fold(tmp_path, TASK) == ("changed", 0)
    assert not is_dense(tmp_path, TASK) and _files(tmp_path) == set(cards)
    monkeypatch.undo()
    before = bodies(tmp_path, TASK)
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded" and bodies(tmp_path, TASK) == before


def test_a_container_an_old_body_left_in_wal_waits_for_its_reader(tmp_path):
    """The open could not convert it while somebody reads: a commit would lie in the log, where no look at the file sees
    that cards moved."""
    cards, place = written(tmp_path, TASK), tss.call_container_path(tmp_path, TASK)
    before = bodies(tmp_path, TASK)
    with contextlib.closing(sqlite3.connect(place)) as conn:
        assert conn.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
        conn.execute("INSERT INTO meta (key, value) VALUES ('seen', '1')")
        conn.commit()
        with contextlib.closing(sqlite3.connect(f"{place.as_uri()}?mode=ro", uri=True)) as reader:
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM source").fetchone()
            assert call_record_fold.fold(tmp_path, TASK) == ("busy", 0) and _files(tmp_path) == set(cards)
            assert _cards(tmp_path) == cards
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    assert bodies(tmp_path, TASK) == before and _cards(tmp_path) == cards


@pytest.mark.parametrize("where", ["prepared", "before-commit", "after-commit", "among-the-files"])
def test_a_fold_that_ends_anywhere_leaves_originals_or_duplicates_and_the_next_one_finishes(tmp_path, monkeypatch, where):
    cards = written(tmp_path, TASK)
    before = bodies(tmp_path, TASK)

    def end(*_args, **_kwargs):
        raise KeyboardInterrupt

    def adopt_then_end(form):
        adopt(form)
        end()

    adopt, unlink, gone = dense.Fold.adopt, pathlib.Path.unlink, []

    def few(path, **options):
        if len(gone) == 3:
            end()
        gone.append(path)
        unlink(path, **options)

    target, name, stand_in = {
        "prepared": (dense.Fold, "adopt", end), "before-commit": (dense.Fold, "adopt", adopt_then_end),
        "after-commit": (call_record_fold, "_release_cards", end), "among-the-files": (pathlib.Path, "unlink", few)}[where]
    with monkeypatch.context() as ending:
        ending.setattr(target, name, stand_in)
        with pytest.raises(KeyboardInterrupt):
            call_record_fold.fold(tmp_path, TASK)
    assert bodies(tmp_path, TASK) == before and _cards(tmp_path) == cards
    assert len(_files(tmp_path)) == len(cards) - (3 if where == "among-the-files" else 0)
    assert call_record_fold.fold(tmp_path, TASK)[0] in ("folded", "done")
    assert bodies(tmp_path, TASK) == before and _cards(tmp_path) == cards
    assert _files(tmp_path) == {f"{family}_1.json" for family in DECIDED}


def test_a_stop_is_heard_while_the_form_is_prepared_and_between_groups_of_files(tmp_path, monkeypatch):
    cards = written(tmp_path, TASK)
    assert call_record_fold.fold(tmp_path, TASK, lambda: True) == ("stopped", 0) and _files(tmp_path) == set(cards)
    monkeypatch.setattr(call_record_fold, "_RELEASED", 2)
    left = lambda: len(_files(tmp_path)) < len(cards) - 3  # noqa: E731
    assert call_record_fold.fold(tmp_path, TASK, left)[0] == "stopped"
    assert len(_files(tmp_path)) == len(cards) - 4 and _cards(tmp_path) == cards


def test_what_does_not_read_whole_is_left_as_it_is(tmp_path):
    cards = written(tmp_path, TASK)
    folder, place = observability.call_manifest_directory(tmp_path, TASK), tss.call_container_path(tmp_path, TASK)
    strangers = {"broken.json": b"{", "list.json": b"[1]", "family.json": b'{"task_id": "finished-task", "call_id": "family", "call_type": []}',
                 "other.json": json.dumps({"task_id": "another-task", "call_id": "other", "call_type": "tool_call"}).encode()}
    for name, raw in strangers.items():
        (folder / name).write_bytes(raw)
    with contextlib.closing(sqlite3.connect(place)) as conn, conn:
        digest, payload = conn.execute("SELECT sha256, payload FROM piece ORDER BY rowid LIMIT 1").fetchone()
        conn.execute("UPDATE piece SET payload = x'00' WHERE sha256 = ?", (digest,))
    with pytest.raises(ValueError):
        call_record_fold.fold(tmp_path, TASK)
    assert _files(tmp_path) == set(cards) | set(strangers) and not is_dense(tmp_path, TASK)
    with contextlib.closing(sqlite3.connect(place)) as conn, conn:
        conn.execute("UPDATE piece SET payload = ? WHERE sha256 = ?", (payload, digest))
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    assert {name: (folder / name).read_bytes() for name in strangers} == strangers


def test_a_timed_out_calls_records_stay_files_for_the_turn_that_looks_for_its_late_result(tmp_path):
    written(tmp_path, TASK)
    observability.write_call_manifest(tmp_path, task_id=TASK, call_id=f"tool_timeout_{INVOCATIONS[0]}",
                                      manifest={"call_type": "tool_timeout", "invocation_id": INVOCATIONS[0], "tool": "run_command"})
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    assert {f"tool_timeout_{INVOCATIONS[0]}.json", f"tool_call_{INVOCATIONS[0]}.json"} <= _files(tmp_path)
    assert f"tool_call_{INVOCATIONS[1]}.json" not in _files(tmp_path)


def test_the_cards_of_a_task_whose_folder_has_another_name_stay_files(tmp_path):
    """``call_cards`` finds a container by its folder's name, and an id that ends in ``_`` gives its folder a shorter one."""
    task = "odd-name_"
    cards = written(tmp_path, task)
    before = bodies(tmp_path, task)
    assert call_record_fold.fold(tmp_path, task)[0] == "folded" and bodies(tmp_path, task) == before
    assert observability.call_manifest_directory(tmp_path, task).name != task and _files(tmp_path, task) == set(cards)


def test_a_call_of_a_skill_stays_a_file_for_whoever_is_told_that_its_message_did_not_arrive(tmp_path):
    """``presence_delivery`` asks these cards, also in a version of the program that knows no other place for them."""
    written(tmp_path, TASK)
    call = "tool_dispatch_" + "e" * 32
    observability.persist_call(tmp_path, task_id=TASK, call_id=call, call_type="tool_dispatch", payload={"arguments": {}},
                               manifest={"tool": extension_surface_name("telegram", "send"), "invocation_id": "e" * 32})
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    assert _files(tmp_path) == {f"{call}.json", *(f"{family}_1.json" for family in DECIDED)}
    tss.call_container_path(tmp_path, TASK).write_bytes(b"damaged" * 20)  # which is no reason to refuse that report
    assert len(list(tool_call_log.dispatch_times(tmp_path, TASK, extension_name_prefix("telegram")))) == 1


def test_the_cards_of_a_version_from_before_containers_stay_files(tmp_path):
    cards = written(tmp_path, TASK)
    old, folder = "llm_" + "f" * 32 + "_response.json", observability.call_manifest_directory(tmp_path, TASK)
    raw = json.dumps({"task_id": TASK, "call_id": old[:-5], "call_type": "llm_response"}).encode()
    (folder / old).write_bytes(raw)
    os.utime(folder / old, (1_700_000_000, 1_700_000_000))
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    assert _files(tmp_path) == {old, *(f"{family}_1.json" for family in DECIDED)}
    observability.write_blob(tmp_path, {"written": "late"}, task_id=TASK)
    assert call_record_fold.fold(tmp_path, TASK)[0] == "joined" and (folder / old).read_bytes() == raw
    assert _cards(tmp_path) == {**cards, old: (raw, 1_700_000_000 * 10**9)}


def test_a_container_that_is_not_the_calls_own_is_never_folded(tmp_path):
    place = tss.call_container_path(tmp_path, TASK)
    written(tmp_path, TASK)
    tss.put_source(tmp_path, TASK, "source_handles/context_checkpoints/x", b"y", category=tss.CHECKPOINT_CATEGORY,
                   source_id="x", container_path=place)
    assert call_record_fold.fold(tmp_path, TASK) == ("foreign", 0) and not is_dense(tmp_path, TASK)


def test_a_damaged_frame_is_a_named_failure_of_its_records_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(dense.Fold.add, "__defaults__", (2048,))  # several frames in a small container
    folded(tmp_path, TASK)
    before, place = bodies(tmp_path, TASK), tss.call_container_path(tmp_path, TASK)
    with contextlib.closing(sqlite3.connect(place)) as conn, conn:
        conn.execute("UPDATE frame SET payload = zeroblob(length(payload)) WHERE start = 0")
    broken = 0
    for name in before:
        try:
            assert tss.get_source_bytes(tmp_path, TASK, name, container_path=place) is not None
        except ValueError as exc:
            broken, _ = broken + 1, exc.args
    assert 0 < broken < len(before)


def test_the_form_opens_by_hand_with_python_alone(tmp_path):
    quoted = {"text": {"$shared": "a" * 64}}  # a record that speaks of the shared parts names none
    observability.write_blob(tmp_path, quoted, task_id=TASK)
    cards = folded(tmp_path, TASK)
    observability.write_blob(tmp_path, {"written": "after the fold"}, task_id=TASK)
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, "-I", dense.__file__, str(tss.call_container_path(tmp_path, TASK)), str(out)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "1 written after the fold are not dense yet" in done.stdout, done.stderr
    assert quoted in [json.loads(path.read_bytes()) for path in out.glob("*.json")]
    kept = {f"{family}_1.json" for family in DECIDED}
    assert {name: raw for name, (raw, _) in cards.items() if name not in kept} == {
        path.name: path.read_bytes() for path in out.iterdir() if path.name in cards}
    request = json.loads(cards[f"llm_{1:032x}_request.json"][0])["full_payload_ref"]
    whole = json.loads((out / f"{request['sha256']}.json").read_bytes())
    assert whole["messages"] == observability.read_blob_ref(tmp_path, request, task_id=TASK)["messages"]
    assert reference(tmp_path, TASK, "safety_1.json", cards["safety_1.json"][0])["call_id"] == "safety_1"


def test_a_message_kept_beside_the_containers_is_found_by_hand_and_a_missing_one_stops_only_its_request(tmp_path):
    """A history carried from a helper can share a message that its receiver already held as a file."""
    cards, place = written(tmp_path, TASK), tss.call_container_path(tmp_path, TASK)
    ref = json.loads(cards[f"llm_{1:032x}_request.json"][0])["full_payload_ref"]
    name, blobs = f"{ref['sha256']}.json", tmp_path / "observability" / "blobs"
    skeleton = json.loads(tss.get_source_bytes(tmp_path, TASK, f"{name}.shared", container_path=place))
    part = f"{skeleton['messages'][0]['$shared']}.json"
    raw = tss.get_source_bytes(tmp_path, TASK, part, container_path=place)
    with contextlib.closing(sqlite3.connect(place)) as conn, conn:
        conn.execute("DELETE FROM span WHERE rel_path = ?", (part,))
        conn.execute("DELETE FROM source WHERE rel_path = ?", (part,))
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    by_hand = lambda out: subprocess.run([sys.executable, "-I", dense.__file__, str(place), str(out)],  # noqa: E731
                                         capture_output=True, text=True, timeout=60)
    done = by_hand(tmp_path / "without")
    assert done.returncode == 1 and f"{name}: " in done.stdout and not (tmp_path / "without" / name).exists()
    assert (tmp_path / "without" / "safety_1.json").read_bytes() == cards["safety_1.json"][0], "the others are written"
    blobs.mkdir(exist_ok=True)
    (blobs / f"{part}.gz").write_bytes(gzip.compress(raw)[:10] + b"\xff" * 40)
    done = by_hand(tmp_path / "broken")
    assert done.returncode == 1 and f"{name}: " in done.stdout and "records written" in done.stdout
    (blobs / f"{part}.gz").write_bytes(gzip.compress(raw))
    assert by_hand(tmp_path / "with").returncode == 0
    for asked, answer in ((["safety_1.json"], 0), (["safety_1.json", "nowhere.json"], 1)):
        done = subprocess.run([sys.executable, "-I", dense.__file__, str(place), str(tmp_path / "named"), *asked],
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == answer and ("nowhere.json: not among" in done.stdout) == bool(answer)
        assert [path.name for path in (tmp_path / "named").iterdir()] == ["safety_1.json"]
    assert json.loads((tmp_path / "with" / name).read_bytes()) == observability.read_blob_ref(tmp_path, ref, task_id=TASK)


# ---- the walk ---------------------------------------------------------------------------------------------------

DAY = 86400


@pytest.fixture
def install(tmp_path, monkeypatch):
    """A root whose body is not the first one that knows the job, with the owner's term at one day."""
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    monkeypatch.setattr(record_compression, "_queue_live", lambda _root: lambda _task: False)
    ensure_current_store(root, body_sha="b" * 40)
    maintenance_jobs.record(root, call_record_fold.NAME, first_body="a" * 40)
    return root


def _finished(root, task, *, days=3.0, **row):
    ended = datetime.fromtimestamp(time.time() - days * DAY, timezone.utc).isoformat()
    block = "".join(hashlib.sha256(f"{task}{index}".encode()).hexdigest() for index in range(700))
    observability.persist_call(root, task_id=task, call_id="call", call_type="tool_call", payload={"result": block * 4})
    write_task_result(root, task, "completed", result="done", completed_at=ended, ts=ended, **row)


def _walk(root, should_stop=lambda: False):
    report = call_record_fold.run(root, should_stop)
    return report, maintenance_jobs.job(root, call_record_fold.NAME)


def _due(root):
    return call_record_fold.due(root, maintenance_jobs.job(root, call_record_fold.NAME) or {}, {}, False)


def _dense(root, *tasks):
    return [is_dense(root, task) for task in tasks]


def test_the_walk_folds_what_rested_in_order_and_rests_until_the_next_task_is_old_enough(install):
    for task, days in (("old", 3), ("older", 9), ("fresh", 0.5), ("behind-it", 4)):
        _finished(install, task, days=days)
    write_task_result(install, "running", "running")
    observability.persist_call(install, task_id="running", call_id="call", call_type="tool_call", payload={"result": "so far"})
    assert _due(install)
    report, row = _walk(install)
    assert report == {"state": "done", "items": 2} and _dense(install, "old", "older", "fresh", "behind-it", "running") == [
        True, True, False, False, False]
    assert row["totals"]["calls"]["compressed"] == 2 and row["totals"]["calls"]["saved_bytes"] > 0 and not row["waiting"]
    assert 0 < row["resting"] + DAY - time.time() < DAY and not _due(install), "nothing to do before the fresh one is a day old"
    # A clock that passed it, or the row written again, brings the walk back; what it did stays done.
    maintenance_jobs.record(install, call_record_fold.NAME, resting=time.time() - DAY - 1)
    write_task_result(install, "fresh", "completed", completed_at=datetime.fromtimestamp(time.time() - 2 * DAY, timezone.utc).isoformat())
    assert _due(install)
    report, row = _walk(install)
    assert report["items"] == 2 and all(_dense(install, "old", "older", "fresh", "behind-it"))
    assert row["totals"]["calls"]["compressed"] == 4 and not _due(install)


def test_the_first_body_that_knows_the_job_folds_nothing_and_the_next_one_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    monkeypatch.setattr(record_compression, "_queue_live", lambda _root: lambda _task: False)
    ensure_current_store(tmp_path, body_sha="1" * 40)
    _finished(tmp_path, "old")
    assert _due(tmp_path) and _walk(tmp_path)[0] == {"state": "done", "items": 0} and _dense(tmp_path, "old") == [False]
    assert not _due(tmp_path), "nothing more until another version runs"
    ensure_current_store(tmp_path, body_sha="2" * 40)
    assert _due(tmp_path) and _walk(tmp_path)[0]["items"] == 1 and _dense(tmp_path, "old") == [True]
    ensure_current_store(tmp_path, body_sha="1" * 40)  # the owner went back to the first one: it reads, and starts nothing
    _finished(tmp_path, "later")
    assert not _due(tmp_path) and _dense(tmp_path, "later") == [False]
    ensure_current_store(tmp_path, body_sha="")  # a start that could not tell its version: it may be the first one
    assert not _due(tmp_path) and _walk(tmp_path)[0]["items"] == 0 and _dense(tmp_path, "later") == [False]


def test_what_owes_its_history_is_passed_and_what_somebody_holds_waits_by_name(install, monkeypatch):
    from ouroboros import subagent_worktrees

    _finished(install, "owing", child_ref_promotion={"schema_version": 1, "status": "incomplete",
                                                              "pending_refs": [{"kind": "call_inventory"}]})
    _finished(install, "alive")
    _finished(install, "held")
    proven = subagent_worktrees._task_proven_over
    with monkeypatch.context() as now:
        now.setattr(subagent_worktrees, "_task_proven_over", lambda task, *a, **k: task != "alive" and proven(task, *a, **k))
        with tss._container_lock(tss.call_container_path(install, "held")):
            holder = threading.Thread(target=lambda: seen.append(_walk(install)))
            seen = []
            holder.start()
            holder.join()
    (report, row), = seen
    assert report["items"] == 0 and sorted(row["waiting"]) == ["alive", "held"] and not row["holds"]
    assert not _due(install), "a hold is no reason to look again by itself"
    _finished(install, "next")
    assert _due(install) and _walk(install)[0]["items"] == 3
    assert _dense(install, "owing", "alive", "held", "next") == [False, True, True, True]
    write_task_result(install, "owing", "completed", child_ref_promotion={"schema_version": 1, "status": "complete",
                                                                            "pending_refs": []})
    assert _due(install) and _walk(install)[0]["items"] == 1 and _dense(install, "owing") == [True]


def _real_probe(monkeypatch):
    """The walk's liveness probe as the server runs it: the queue snapshot's own answer. The fixture's
    always-not-live answer cannot read a certificate, so it cannot meet #6988's moments."""
    from ouroboros.task_status import task_has_live_queue_ownership

    monkeypatch.setattr(record_compression, "_queue_live",
                        lambda _root: lambda task_id: task_has_live_queue_ownership(_root, task_id))


def _queue_documents(root, *, certified=True, running=(), generation="g"):
    """The publisher's two documents: the snapshot, and the certificate naming its generation -- unless
    ``certified`` is False, the publisher's revoked moment (``queue_publication._revoke_alive``)."""
    from ouroboros.utils import atomic_write_json

    (root / "state").mkdir(exist_ok=True)
    atomic_write_json(root / "state/queue_snapshot.json",
                      {"generation": generation, "pending": [],
                       "running": [{"id": task, "task": {"id": task}} for task in running]})
    if certified:
        atomic_write_json(root / "state/queue.alive",
                          {"generation": generation, "ts": datetime.now(timezone.utc).isoformat()})


def test_a_certificate_landing_mid_walk_folds_the_task_the_walk_would_have_passed(install, monkeypatch):
    """#6988: while the publisher is between revoking and certifying, every task reads as live. The walk
    waits for the next certificate instead of keeping the task, and folds it in the same run."""
    _real_probe(monkeypatch)
    _finished(install, "backlog", days=3)
    _queue_documents(install, certified=False)  # the publisher's revoked moment: no certificate yet

    def certify():
        time.sleep(0.15)
        _queue_documents(install)

    threading.Thread(target=certify, daemon=True).start()
    report, row = _walk(install)
    assert report == {"state": "done", "items": 1} and _dense(install, "backlog") == [True]
    assert not row["waiting"], "the certificate-absent stretch passed no task"


def test_a_task_the_fresh_certificate_names_live_is_kept_and_the_walk_goes_on(install, monkeypatch):
    """The err-on-live side stays for the single task's own ownership question: a settled task whose queue
    row still runs is kept by name, and the walk folds what is over beside it."""
    _real_probe(monkeypatch)
    _finished(install, "at-work", days=3)
    _finished(install, "over", days=3)
    _queue_documents(install, running=["at-work"])
    report, row = _walk(install)
    assert report["items"] == 1 and _dense(install, "at-work", "over") == [False, True]
    assert row["waiting"] == ["at-work"]


def test_a_certificate_that_never_comes_keeps_the_task_rather_than_wait_for_every_one(install, monkeypatch):
    """Once a wait ends without a certificate, the rest of the walk keeps by name without waiting again:
    the tasks are not lost, and no publisher's absence stalls the walk."""
    _real_probe(monkeypatch)
    monkeypatch.setattr(call_record_fold, "_CERTIFICATE_WAIT_SEC", 0.3)
    monkeypatch.setattr(call_record_fold, "_CERTIFICATE_POLL_SEC", 0.05)
    _finished(install, "first", days=3)
    _finished(install, "second", days=3)
    _queue_documents(install, certified=False)
    report, row = _walk(install)
    assert report["items"] == 0 and sorted(row["waiting"]) == ["first", "second"]
    assert _dense(install, "first", "second") == [False, False]


def test_what_waited_is_judged_by_its_row_as_it_is_now(install):
    """A hold kept three tasks; meanwhile one came to owe the promotion of its history and one went back to work."""
    for task in ("ready", "owing", "at-work"):
        _finished(install, task)
    maintenance_jobs.record(install, call_record_fold.NAME, waiting=["at-work", "gone", "owing", "ready"], covered=1 << 40)
    write_task_result(install, "owing", "completed", child_ref_promotion={"schema_version": 1, "status": "incomplete",
                                                                          "pending_refs": [{"kind": "call_inventory"}]})
    with store.open_store(install, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET status = 'running' WHERE task_id = 'at-work'")
    report, row = _walk(install)
    assert report["items"] == 1 and _dense(install, "ready", "owing", "at-work") == [True, False, False]
    assert row["waiting"] == [], "the next terminal write of the others brings them back"


def test_a_task_is_judged_when_its_turn_comes_and_not_when_its_page_was_read(install, monkeypatch):
    """The first one takes minutes; meanwhile the second ends again and the third comes to owe the promotion of its history."""
    for task in ("first", "second", "third"):
        _finished(install, task)
    fold = call_record_fold.fold

    def meanwhile(root, task_id, should_stop):
        if task_id == "first":
            _finished(root, "second", days=0.1)
            write_task_result(root, "third", "completed", child_ref_promotion={"schema_version": 1, "status": "incomplete",
                                                                               "pending_refs": [{"kind": "call_inventory"}]})
        return fold(root, task_id, should_stop)

    monkeypatch.setattr(call_record_fold, "fold", meanwhile)
    assert _walk(install)[0]["items"] == 1 and _dense(install, "first", "second", "third") == [True, False, False]


def test_a_shorter_term_is_heard_at_the_next_look(install, monkeypatch):
    _finished(install, "old", days=3)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "30")
    assert _walk(install)[0]["items"] == 0 and not _due(install)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    assert _due(install) and _walk(install)[0]["items"] == 1


def test_a_task_whose_end_is_unknown_rests_by_its_last_record_and_a_clock_set_back_stops_no_walk(install):
    _finished(install, "ahead", days=-400)
    _finished(install, "undated")
    _finished(install, "undated-and-quiet")
    _finished(install, "ordinary")
    with store.open_store(install, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET drive_retention_at = NULL WHERE task_id = 'undated'")
        txn.conn.execute("UPDATE tasks SET drive_retention_at = '' WHERE task_id = 'undated-and-quiet'")
    quiet = time.time() - 2 * DAY
    os.utime(tss.call_container_path(install, "undated-and-quiet"), (quiet, quiet))
    report, row = _walk(install)
    assert _dense(install, "ahead", "undated", "undated-and-quiet", "ordinary") == [False, False, True, True]
    assert report == {"state": "done", "items": 2} and row["waiting"] == ["ahead", "undated"] and row["resting"] == 0


def test_a_stop_among_what_waited_keeps_what_was_done_and_the_walk_owed(install, monkeypatch):
    for task in ("first", "second"):
        _finished(install, task)
    with monkeypatch.context() as short:
        short.setattr(call_record_fold.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
        assert _walk(install)[1]["waiting"] == ["first", "second"]
    report, row = _walk(install, lambda: any(_dense(install, "first")))
    assert report["state"] == row["state"] == "pending" and _due(install) and "second" in row["waiting"]
    report, row = _walk(install)
    assert _dense(install, "first", "second") == [True, True] and not row["waiting"]
    assert row["totals"]["calls"]["compressed"] == 2, "each task is counted once"


def test_the_first_fold_is_said_before_any_container_changes(install, monkeypatch):
    """What Restore asks must be there even when the walk dies before it counts anything."""
    _finished(install, "old")
    seen = []

    def dies(root, task_id, _should_stop):
        seen.append((maintenance_jobs.job(root, call_record_fold.NAME).get("began"), _dense(root, task_id)))
        raise KeyboardInterrupt

    assert "began" not in maintenance_jobs.job(install, call_record_fold.NAME)
    with monkeypatch.context() as ending, pytest.raises(KeyboardInterrupt):
        ending.setattr(call_record_fold, "fold", dies)
        _walk(install)
    (began, dense_then), = seen
    assert began and dense_then == [False]
    assert _walk(install)[1]["began"] == began


def test_one_unreadable_container_is_a_named_hold_and_the_walk_goes_on(install):
    _finished(install, "damaged")
    _finished(install, "whole")
    with contextlib.closing(sqlite3.connect(tss.call_container_path(install, "damaged"))) as conn, conn:
        conn.execute("UPDATE piece SET payload = x'00'")
    report, row = _walk(install)
    assert report == {"state": "done", "items": 1} and _dense(install, "damaged", "whole") == [False, True]
    assert [(hold["class"], hold["count"], hold["example"]) for hold in row["holds"]] == [("record_unreadable", 1, "damaged")]


def test_a_stopped_walk_goes_on_from_where_it_was_and_a_short_disk_keeps_the_task_waiting(install, monkeypatch):
    for index in range(4):
        _finished(install, f"task-{index}")
    done = lambda: sum(_dense(install, *(f"task-{index}" for index in range(4)))) >= 2  # noqa: E731
    report, row = _walk(install, done)
    assert report["state"] == row["state"] == "pending" and _due(install)
    with monkeypatch.context() as short:
        short.setattr(call_record_fold.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
        report, row = _walk(install)
    assert report == {"state": "done", "items": 0} and len(row["waiting"]) == 3, "the one it was stopped in among them"
    _finished(install, "one-more")
    assert _walk(install)[1]["totals"]["calls"]["compressed"] == 5


@pytest.mark.parametrize("why", ["no_file_locks", "linked_records"])
def test_a_data_root_whose_records_must_stay_says_why_once_and_is_asked_again_when_that_ends(install, monkeypatch, why):
    from ouroboros import evidence_packs

    _finished(install, "old")
    with monkeypatch.context() as kept:
        if why == "no_file_locks":
            kept.setattr(evidence_packs, "index_tier", lambda _root: store.TIER_NAME)
        else:
            kept.setattr(call_record_fold, "_at_home", lambda _root, *_folders: False)
        assert _due(install) and _walk(install)[1]["unsupported"] == why and not _due(install) and _dense(install, "old") == [False]
    assert _due(install) and _walk(install)[0]["items"] == 1 and "unsupported" not in maintenance_jobs.job(install, call_record_fold.NAME)


def test_the_job_has_a_lane_of_its_own_and_its_child_runs_it(install):
    assert maintenance.lane_of(call_record_fold.NAME) == call_record_fold.LANE
    assert {unit._lane or "ordinary" for unit in maintenance.MaintenanceChildren()._lanes} == set(maintenance.LANES)
    _finished(install, "old")
    report = maintenance.run(install, lane=call_record_fold.LANE)
    assert report["jobs"][call_record_fold.NAME] == {**report["jobs"][call_record_fold.NAME], "state": "done", "items": 1}


# ---- the way back -----------------------------------------------------------------------------------------------

LINKED = pytest.mark.parametrize("linked", [f"calls/{TASK}", "calls", "call_containers", "."])
LINKS = pytest.mark.skipif(os.name == "nt", reason="a link asks for a privilege there")


def _light_copy(tmp_path, linked):
    """A copy of a data root whose folder LINKED is the original's: ``(copy, what every file of the original holds)``."""
    original, copy = tmp_path / "original", tmp_path / "copy"
    place, target = (pathlib.Path(os.path.normpath(root / "observability" / linked)) for root in (copy, original))
    shutil.rmtree(place)
    place.symlink_to(target)
    return copy, lambda: {path: path.read_bytes() for path in original.rglob("*") if path.is_file()}


@LINKS
@LINKED
def test_the_records_a_light_copy_only_links_to_are_never_taken_from_the_original(tmp_path, linked):
    for root in ("original", "copy"):
        written(tmp_path / root, TASK)
    copy, original = _light_copy(tmp_path, linked)
    before = original()
    assert call_record_fold.fold(copy, TASK) == ("foreign", 0) and original() == before
    (tmp_path / "link").symlink_to(tmp_path / "original")
    assert call_record_fold.fold(tmp_path / "link", TASK)[0] == "folded", "a link to the data root itself is that root"


@LINKS
@LINKED
def test_the_way_back_puts_nothing_behind_a_link_and_keeps_what_the_container_holds(tmp_path, linked):
    for root in ("original", "copy"):
        folded(tmp_path / root, TASK)
    with contextlib.closing(sqlite3.connect(tss.call_container_path(tmp_path / "original", TASK))) as conn:
        conn.execute("PRAGMA journal_mode = WAL")  # as an old body left it: the first open for writing would change it
    copy, original = _light_copy(tmp_path, linked)
    before = original()
    with pytest.raises(OSError, match="behind a link"):
        call_record_fold.unfold(copy, TASK)
    assert original() == before and is_dense(copy, TASK)


@pytest.mark.parametrize("stands", ["a folder", pytest.param("a link", marks=LINKS)])
def test_the_way_back_takes_only_a_file_for_a_newer_card(tmp_path, stands):
    cards, other = folded(tmp_path, TASK), tmp_path / "other"
    path = observability.call_manifest_path(tmp_path, TASK, "safety_1")
    other.write_text("{}", encoding="utf-8")
    path.mkdir() if stands == "a folder" else path.symlink_to(other)
    with pytest.raises(OSError, match="is no file"):
        call_record_fold.unfold(tmp_path, TASK)
    assert is_dense(tmp_path, TASK)
    path.rmdir() if stands == "a folder" else path.unlink()
    assert _cards(tmp_path) == cards and call_record_fold.unfold(tmp_path, TASK) and _cards(tmp_path) == cards
    assert other.read_text(encoding="utf-8") == "{}"


def test_the_way_back_and_the_removal_of_the_files_never_lose_a_card_between_them(tmp_path, monkeypatch):
    """The job has listed the files it may remove; the command runs to its end before the job takes the lock."""
    cards = written(tmp_path, TASK)
    lock, asked = task_custody.task_custody_lock, []

    def other_first(root, task_id, **options):
        asked.append(task_id)
        if len(asked) == 1:
            assert call_record_fold.unfold(tmp_path, TASK)
        return lock(root, task_id, **options)

    monkeypatch.setattr(task_custody, "task_custody_lock", other_first)
    call_record_fold.fold(tmp_path, TASK)
    assert len(asked) == 2 and _files(tmp_path) == set(cards) and _cards(tmp_path) == cards


@pytest.mark.parametrize("reader", ["by address", "by reference", "size", "names"])
def test_a_reader_between_the_file_and_the_container_finds_what_the_way_back_moves(tmp_path, monkeypatch, reader):
    cards, name = folded(tmp_path, TASK), "safety_1.json"
    path = observability.call_manifest_path(tmp_path, TASK, "safety_1")
    ref, container, given = reference(tmp_path, TASK, name, cards[name][0]), call_cards.CallFolder._container, []

    @contextlib.contextmanager
    def given_back_first(folder):
        """The reader has missed the file; the command runs to its end before the reader asks the container."""
        if not given:
            given.append(call_record_fold.unfold(tmp_path, TASK))
        with container(folder) as conn:
            yield conn

    monkeypatch.setattr(call_cards.CallFolder, "_container", given_back_first)
    found = {"by address": lambda: call_cards.read(path), "size": lambda: call_cards.size(path),
             "by reference": lambda: observability.read_call_manifest_ref(tmp_path, ref, task_id=TASK, with_raw=True)[0],
             "names": lambda: set(call_cards.CallFolder(path.parent).names())}[reader]()
    assert given == [True] and found == {"size": len(cards[name][0]), "names": set(cards)}.get(reader, cards[name][0])


def test_a_damaged_late_record_never_takes_a_whole_one_with_it_on_the_way_back(tmp_path):
    """A late record shares its first piece with a dense one, and that piece is damaged since."""
    opening = b"the same long opening " * 8000
    observability.persist_call(tmp_path, task_id=TASK, call_id="1", call_type="tool_call", payload={"result": 1})
    whole = observability.write_blob_bytes(tmp_path, opening + b"one", kind="bin", task_id=TASK)
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    observability.write_blob_bytes(tmp_path, opening + b"two", kind="bin", task_id=TASK)
    place = tss.call_container_path(tmp_path, TASK)
    with contextlib.closing(sqlite3.connect(place)) as conn, conn:
        conn.execute("UPDATE piece SET payload = x'00'")
    with pytest.raises(ValueError):
        call_record_fold.unfold(tmp_path, TASK)
    assert is_dense(tmp_path, TASK), "nothing changed"
    assert tss.get_source_bytes(tmp_path, TASK, f"{whole['sha256']}.bin", container_path=place) == opening + b"one"


def test_a_way_back_cut_short_keeps_every_cards_time(tmp_path, monkeypatch):
    cards = folded(tmp_path, TASK)
    before, utime, calls = bodies(tmp_path, TASK), os.utime, []

    def third_ends(*args, **options):
        calls.append(args)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return utime(*args, **options)

    with monkeypatch.context() as ending, pytest.raises(KeyboardInterrupt):
        ending.setattr(os, "utime", third_ends)
        call_record_fold.unfold(tmp_path, TASK)
    assert call_record_fold.unfold(tmp_path, TASK)
    folder = observability.call_manifest_directory(tmp_path, TASK)
    assert {name: (_path.read_bytes(), _path.stat().st_mtime_ns) for name in cards for _path in [folder / name]} == cards
    assert bodies(tmp_path, TASK) == before


def test_the_command_for_every_task_ends_the_compression_until_another_version_runs(install, monkeypatch, capsys):
    for task in ("one", "two"):
        _finished(install, task)
    assert _walk(install)[0]["items"] == 2
    command = ["--data-root", str(install)]
    with store.name_lock(install, call_record_fold.LOCK_NAME, timeout_sec=0):
        monkeypatch.setattr(call_record_fold, "_WAIT_SEC", 0)
        assert call_record_fold.main(command) == 1 and "compressing records just now" in capsys.readouterr().out
    with monkeypatch.context() as short:
        short.setattr(call_record_fold.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
        assert call_record_fold.main(command) == 1 and "not enough room" in capsys.readouterr().out
    with monkeypatch.context() as refused:
        def refuses(folder):
            raise PermissionError(folder)

        refused.setattr(call_cards.os, "listdir", refuses)
        assert call_record_fold.main(command) == 1 and "could not be listed" in capsys.readouterr().out
    assert _dense(install, "one", "two") == [True, True] and maintenance_jobs.job(install, call_record_fold.NAME)["began"]
    assert not _due(install), "what it was asked for stands: this version compresses nothing more"
    assert call_record_fold.main(command) == 0 and "2 tasks" in capsys.readouterr().out
    row = maintenance_jobs.job(install, call_record_fold.NAME)
    assert _dense(install, "one", "two") == [False, False] and not {"began", "totals", "state"} & row.keys() and not _due(install)
    ensure_current_store(install, body_sha="c" * 40)
    assert _due(install) and _walk(install)[0]["items"] == 2


def test_the_command_for_every_task_goes_by_what_a_container_holds_and_not_by_its_header(install, monkeypatch, capsys):
    _finished(install, "one")
    assert _walk(install)[0]["items"] == 1
    command = ["--data-root", str(install)]

    def header_says(version):
        with contextlib.closing(sqlite3.connect(tss.call_container_path(install, "one"))) as conn:
            conn.execute(f"PRAGMA user_version = {version}")

    header_says(0)  # damaged there alone, it looks like an ordinary one
    assert call_record_fold.main(command) == 1 and "one: left as it is" in capsys.readouterr().out
    assert maintenance_jobs.job(install, call_record_fold.NAME)["began"], "Restore still says that a version cannot read it"
    header_says(2)
    look, there, refused = pathlib.Path.lstat, os.path.lexists, tss.call_container_path(install, "one")

    def refuses(path):
        if path == refused:
            raise PermissionError(path)
        return look(path)

    for both in (True, False):
        with monkeypatch.context() as disk:  # ``os.path.lexists``, which the shared opener asks, calls any refusal an absence
            if both:
                disk.setattr(pathlib.Path, "lstat", refuses)
            disk.setattr(tss.os.path, "lexists", lambda path: pathlib.Path(path) != refused and there(path))
            assert call_record_fold.main(command) == 1 and "one: left as it is" in capsys.readouterr().out
        assert maintenance_jobs.job(install, call_record_fold.NAME)["began"]
    containers, aside = refused.parent, refused.parent.with_name("aside")
    containers.rename(aside)
    containers.write_text("", encoding="utf-8")  # it stands there, and nobody can list it
    assert call_record_fold.main(command) == 1 and "could not be listed" in capsys.readouterr().out
    containers.unlink()
    if os.name != "nt":  # a link asks for a privilege there
        containers.symlink_to(install / "nowhere")
        assert call_record_fold.main(command) == 1 and "behind a link" in capsys.readouterr().out
        containers.unlink()
    aside.rename(containers)
    refused = containers.parent
    with monkeypatch.context() as disk:
        disk.setattr(pathlib.Path, "lstat", refuses)
        assert call_record_fold.main(command) == 1 and "stay as they are" in capsys.readouterr().out
    assert maintenance_jobs.job(install, call_record_fold.NAME)["began"]
    assert call_record_fold.main([*command, "nobody"]) == 0 and "0 tasks" in capsys.readouterr().out, "it keeps no container"
    assert call_record_fold.main(command) == 0 and _dense(install, "one") == [False]


def test_a_task_gets_its_ordinary_files_and_rows_back_by_the_command(tmp_path, capsys):
    cards = folded(tmp_path, TASK)
    before, folder = bodies(tmp_path, TASK), observability.call_manifest_directory(tmp_path, TASK)
    observability.persist_call(tmp_path, task_id=TASK, call_id="late", call_type="tool_call", payload={"result": "late"})
    assert call_record_fold.main(["--data-root", str(tmp_path), TASK]) == 0 and "1 tasks" in capsys.readouterr().out
    place = tss.call_container_path(tmp_path, TASK)
    assert not is_dense(tmp_path, TASK) and before.items() <= bodies(tmp_path, TASK).items()
    assert {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in folder.iterdir() if path.name in cards} == cards
    with contextlib.closing(sqlite3.connect(place)) as conn:
        assert {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")} == {"meta", "source", "piece", "span"}
        assert conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == str(tss.SCHEMA_VERSION)
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert not call_record_fold.unfold(tmp_path, TASK) and call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    assert before.items() <= bodies(tmp_path, TASK).items()
