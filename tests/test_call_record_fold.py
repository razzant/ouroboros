"""A finished task's call records take their dense form in the same file: nothing is lost, wherever the fold ends."""
import contextlib
import gzip
import json
import os
import pathlib
import sqlite3
import subprocess
import sys

import pytest

from ouroboros import (
    call_cards, call_record_fold, observability, task_source_dense as dense, task_source_store as tss, tool_call_log,
)
from ouroboros.extension_surface_names import extension_name_prefix, extension_surface_name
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
