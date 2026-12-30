"""A call card keeps its address when it moves into its finished task's container: every reader that asks for one by it."""
import contextlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from devtools.benchmarks.gaia import audit_leakage
from ouroboros import call_cards, call_record_fold, headless, late_tool_results, model_send_seal, observability
from ouroboros import saved_state_retirement, store, task_source_store as tss
from ouroboros.evidence_packs import EvidenceCorrupt, EvidenceUnavailable
from ouroboros.task_results import STATUS_COMPLETED, write_task_result
from ouroboros.tools.core_file_tools import _list_files, _read_file
from ouroboros.tools.core import _code_search
from tests._call_records import INVOCATIONS, folded, reference, written
from tests._store_shared import remove_store_tree
from tests.test_task_call_source import _call, _ctx

TASK = "finished-task"


def _path(root, name, task=TASK):
    return observability.call_manifest_directory(root, task) / name


def test_a_moved_card_is_read_by_its_address_by_its_reference_and_before_a_helpers_older_copy(tmp_path):
    child = headless.prepare_task_drive(tmp_path, TASK, "empty")
    cards = folded(tmp_path, TASK)
    name, (raw, _) = "safety_1.json", cards["safety_1.json"]
    _path(child, name).parent.mkdir(parents=True, exist_ok=True)
    _path(child, name).write_bytes(raw.replace(b'"safety_supervisor"', b'"older"'))
    assert not _path(tmp_path, name).exists() and call_cards.size(_path(tmp_path, name)) == len(raw)
    manifest, ref = observability.read_call_manifest(tmp_path, task_id=TASK, call_id="safety_1")
    assert manifest == json.loads(raw) and ref["manifest_ref"] == reference(tmp_path, TASK, name, raw)
    assert observability.read_call_payload(tmp_path, task_id=TASK, call_id="safety_1")[1] == {"verdict": "ok"}
    assert observability.read_call_manifest_ref(tmp_path, ref["manifest_ref"], task_id=TASK, with_raw=True)[0] == raw
    with pytest.raises(FileNotFoundError):
        observability.read_call_manifest(tmp_path, task_id=TASK, call_id="never")
    with pytest.raises(FileNotFoundError):  # its bytes are another card's
        observability.read_call_manifest_ref(tmp_path, {**ref["manifest_ref"], "sha256": "0" * 64}, task_id=TASK)


def test_a_card_that_cannot_be_read_now_is_unknown_and_never_absent(tmp_path):
    cards = folded(tmp_path, TASK)
    name = "safety_1.json"
    ref, place = reference(tmp_path, TASK, name, cards[name][0]), tss.call_container_path(tmp_path, TASK)
    readers = [lambda: call_cards.read(_path(tmp_path, name)), lambda: call_cards.size(_path(tmp_path, name)),
               lambda: call_cards.CallFolder(_path(tmp_path, name).parent).names(),
               lambda: observability.read_call_manifest(tmp_path, task_id=TASK, call_id="safety_1"),
               lambda: observability.read_call_manifest_ref(tmp_path, ref, task_id=TASK)]
    with contextlib.closing(sqlite3.connect(place, isolation_level=None)) as holder:
        holder.execute("BEGIN EXCLUSIVE")
        for read in readers:
            with store.acquisition_budget(0), pytest.raises(EvidenceUnavailable):
                read()
        with store.acquisition_budget(0):
            assert observability.latest_llm_response_text(tmp_path, TASK) == "", "an older text is never the last"
            assert saved_state_retirement._call_records(tmp_path, TASK) is None
            answer = _read_file(_ctx(tmp_path), root="runtime_data", path=f"observability/calls/{TASK}/{name}")
            assert "NOT_FOUND" not in answer and "evidence_unavailable" in answer
        holder.execute("ROLLBACK")
    for read in readers:
        read()


@pytest.mark.parametrize("damage", ["garbage", "a newer form"])
def test_a_container_this_body_cannot_judge_never_hides_the_cards_it_may_hold(tmp_path, damage):
    cards = folded(tmp_path, TASK)
    name, place = "safety_1.json", tss.call_container_path(tmp_path, TASK)
    ref, held = reference(tmp_path, TASK, name, cards[name][0]), place.read_bytes()
    if damage == "garbage":
        place.write_bytes(bytes(100) + held[100:])
    else:
        with contextlib.closing(sqlite3.connect(place)) as conn, conn:
            conn.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version'")
            conn.execute("PRAGMA user_version = 3")
    folder = _path(tmp_path, name).parent
    for read in (lambda: call_cards.read(folder / name), lambda: call_cards.CallFolder(folder).names(),
                 lambda: observability.read_call_manifest(tmp_path, task_id=TASK, call_id="safety_1"),
                 lambda: observability.read_call_manifest_ref(tmp_path, ref, task_id=TASK)):
        with pytest.raises((EvidenceCorrupt, EvidenceUnavailable)):
            read()
    persist = observability.persist_call(tmp_path, task_id="another", call_id="1", call_type="tool_call", payload={"result": 1})
    listed = model_send_seal._seal_manifest_paths(tmp_path, 100)
    assert folder in listed and Path(persist["manifest_ref"]["path"]) in listed, "one task does not end the audit of the others"
    assert model_send_seal.reconcile_model_send_seals(tmp_path)["status"] == "unknown"
    place.write_bytes(held)
    assert observability.read_call_manifest_ref(tmp_path, ref, task_id=TASK, with_raw=True)[0] == cards[name][0]
    assert model_send_seal.reconcile_model_send_seals(tmp_path)["status"] == "completed"


@pytest.mark.skipif(os.name == "nt", reason="a Windows lock belongs to its handle")
def test_a_look_for_a_card_never_drops_this_process_s_lock_on_a_container(tmp_path):
    """On POSIX a plain close of the file would release the lock of a transaction another thread holds on it
    (sqlite.org/howtocorrupt.html, 2.2): the writer's journal would then be rolled back under it."""
    written(tmp_path, TASK)
    place = tss.call_container_path(tmp_path, TASK)
    other = [sys.executable, "-c", "import sqlite3, sys\ntry: sqlite3.connect(sys.argv[1], timeout=0).execute('BEGIN EXCLUSIVE')\n"
             "except sqlite3.OperationalError as exc: print(exc)", str(place)]
    with tss._ro_conn(tmp_path, TASK, place, txn=True) as (conn, *_):
        conn.execute("SELECT COUNT(*) FROM source").fetchone()
        assert call_cards.size(_path(tmp_path, "nowhere.json")) is None
        assert "locked" in subprocess.run(other, capture_output=True, text=True, timeout=60).stdout


def test_a_container_that_does_not_open_after_its_header_was_read_is_no_absence(tmp_path, monkeypatch):
    """The disk refuses one look between the two: ``os.path.lexists`` answers False to any refusal."""
    folded(tmp_path, TASK)
    monkeypatch.setattr(tss.os.path, "lexists", lambda _path: False)
    for read in (lambda: call_cards.read(_path(tmp_path, "safety_1.json")), lambda: call_cards.size(_path(tmp_path, "safety_1.json")),
                 lambda: observability.read_call_manifest(tmp_path, task_id=TASK, call_id="safety_1")):
        with pytest.raises(EvidenceUnavailable):
            read()


def test_a_header_that_says_another_form_than_the_record_inside_refuses_every_open(tmp_path):
    folded(tmp_path, TASK)
    with contextlib.closing(sqlite3.connect(tss.call_container_path(tmp_path, TASK))) as conn:
        conn.execute("PRAGMA user_version = 0")
    for use in (lambda: tss.list_sources(tmp_path, TASK, container_path=tss.call_container_path(tmp_path, TASK)),
                lambda: call_record_fold.fold(tmp_path, TASK)):
        with pytest.raises(tss.SourceContainerError, match="schema_version"):
            use()


def test_a_listing_that_crosses_the_move_names_every_card(tmp_path, monkeypatch):
    cards, listing = written(tmp_path, TASK), os.scandir

    def moves_first(folder):
        if str(folder).endswith(TASK) and not moved:
            moved.append(True)
            assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
        return listing(folder)

    moved = []
    monkeypatch.setattr(call_cards.os, "scandir", moves_first)
    with call_cards.CallFolder(_path(tmp_path, "any").parent) as folder:
        assert folder.names() == {name: at for name, (_, at) in cards.items()} and moved


@pytest.mark.parametrize("stands", ["no folder", "a link that leads nowhere"])
def test_what_stands_there_and_cannot_be_read_is_no_folder_without_cards(tmp_path, stands):
    """The audit of sent requests asks folders alone: a file beside them (``.DS_Store``) is none of its business."""
    cards = written(tmp_path, TASK)
    card = _path(tmp_path, "safety_1.json")
    if stands == "no folder":
        card.parent.rename(tmp_path / "aside")
        card.parent.write_text("", encoding="utf-8")
    elif os.name == "nt":
        pytest.skip("a link asks for a privilege there")
    else:
        card.unlink()
        card.symlink_to(tmp_path / "nowhere")
    if stands == "no folder":
        with pytest.raises(NotADirectoryError):
            call_cards.CallFolder(card.parent).names()
    else:  # the others are read, and it is no silence
        names = call_cards.CallFolder(card.parent).names()
        assert names.keys() == cards.keys() and max(names, key=names.get) == card.name
        assert saved_state_retirement._call_records(tmp_path, TASK)
        (card.parent / "llm_link_response.json").symlink_to(tmp_path / "nowhere")
        assert observability.latest_llm_response_text(tmp_path, TASK) == "", "an older text is never the last"
    assert model_send_seal.reconcile_model_send_seals(tmp_path)["status"] == ("completed" if stands == "no folder" else "unknown")


@pytest.mark.skipif(os.name == "nt", reason="a link asks for a privilege there")
@pytest.mark.parametrize("away", ["the container", "the folder of all containers"])
def test_records_whose_link_leads_nowhere_now_are_unknown_and_never_absent(tmp_path, away):
    """A person can keep that folder on another disk; the disk is not there."""
    folded(tmp_path, TASK)
    place = tss.call_container_path(tmp_path, TASK)
    place = place if away == "the container" else place.parent
    place.rename(tmp_path / "aside")
    place.symlink_to(tmp_path / "nowhere")
    for read in (lambda: call_cards.read(_path(tmp_path, "safety_1.json")), lambda: call_cards.size(_path(tmp_path, "safety_1.json")),
                 lambda: observability.read_call_manifest(tmp_path, task_id=TASK, call_id="safety_1")):
        with pytest.raises((EvidenceCorrupt, EvidenceUnavailable)):
            read()


@pytest.mark.skipif(os.name == "nt", reason="a link asks for a privilege there")
@pytest.mark.parametrize("comes_back", [False, True])
@pytest.mark.parametrize("linked", [".", "..", "../.."])
def test_a_look_after_the_container_refuses_what_the_first_one_would(tmp_path, monkeypatch, linked, comes_back):
    """The file, its task's folder or every task's leads to another drive, where the card stands or comes back meanwhile."""
    foreign, root = tmp_path / "foreign", tmp_path / "own"
    ref = observability.persist_call(foreign, task_id=TASK, call_id="answer", call_type="llm_response", payload={})["manifest_ref"]
    link, target = (Path(os.path.normpath(_path(drive, "answer.json") / linked)) for drive in (root, foreign))
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    place, raw, container = Path(ref["path"]), Path(ref["path"]).read_bytes(), call_cards.CallFolder._container
    assert _path(root, "answer.json").read_bytes() == raw, "the very bytes the reference names"
    monkeypatch.setattr(call_cards.CallFolder, "_container", lambda folder: (place.write_bytes(raw), container(folder))[1])
    for read in (lambda: observability.read_call_manifest_ref(root, {**ref, "path": str(_path(root, "answer.json"))}, task_id=TASK),
                 lambda: observability.read_call_manifest(root, task_id=TASK, call_id="answer")):
        if comes_back:
            place.unlink()
        with pytest.raises(ValueError, match="outside its drive"):
            read()


def test_a_version_kept_as_a_file_is_found_beside_a_container_that_does_not_read(tmp_path):
    cards, name = written(tmp_path, TASK), "safety_1.json"
    ref = reference(tmp_path, TASK, name, cards[name][0])
    tss.call_container_path(tmp_path, TASK).write_bytes(b"damaged" * 20)
    kept = observability.write_blob_bytes(tmp_path, cards[name][0], kind="txt")
    assert Path(kept["path"]).is_file()
    _path(tmp_path, name).unlink()
    assert observability.read_call_manifest_ref(tmp_path, ref, task_id=TASK, with_raw=True)[0] == cards[name][0]


def test_the_container_is_judged_by_the_reader_s_own_policy_and_loose_only_does_not_open_it(tmp_path):
    cards = folded(tmp_path, TASK)
    name, place = "safety_1.json", tss.call_container_path(tmp_path, TASK)
    ref, asked = reference(tmp_path, TASK, name, cards[name][0]), []

    def refuse(path):
        asked.append(Path(path))
        if Path(path) == place:
            raise PermissionError("not this one")

    with pytest.raises(PermissionError, match="not this one"):
        observability.read_call_manifest_ref(tmp_path, ref, task_id=TASK, admit=refuse)
    assert asked == [place], "the file that holds it, before it is opened"
    with pytest.raises(FileNotFoundError):
        observability.read_call_manifest_ref(tmp_path, ref, task_id=TASK, loose_only=True)
    asked.clear()
    assert observability.read_call_manifest_ref(tmp_path, ref, task_id=TASK, admit=asked.append) == json.loads(cards[name][0])
    assert asked == [place, _path(tmp_path, name)], "and the address, before its bytes are given"
    called = f"tool_call_{INVOCATIONS[0]}"
    ref = reference(tmp_path, TASK, f"{called}.json", cards[f"{called}.json"][0])
    write_task_result(tmp_path, TASK, STATUS_COMPLETED, result="done", trace_refs={"tool_call_refs": [{"manifest_ref": ref}]})
    result, view = _call(_ctx(tmp_path), task_id=TASK, call_id=called, manifest_sha256=ref["sha256"],
                         source_start_char=0, source_end_char=1000)
    assert result["status"] == "ok" and INVOCATIONS[0] in json.loads(view["source"]["text"])["result"]


def test_what_lists_a_tasks_cards_finds_the_moved_ones(tmp_path):
    asked = {"latest answer": lambda: observability.latest_llm_response_text(tmp_path, TASK),
             "calls a benchmark's audit counts": lambda: records._dispatched(TASK),
             "a request with its history": lambda: saved_state_retirement._call_records(tmp_path, TASK),
             "newest records of all tasks": lambda: model_send_seal._seal_manifest_paths(tmp_path, 5)}
    records = object.__new__(audit_leakage._ServerRecords)
    records.data_root = tmp_path
    cards = written(tmp_path, TASK)
    before = {what: ask() for what, ask in asked.items()}
    assert before["latest answer"] == "answer 1" and before["calls a benchmark's audit counts"] == len(INVOCATIONS)
    assert before["a request with its history"] and len(before["newest records of all tasks"]) == 5
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    after = {what: ask() for what, ask in asked.items()}
    assert {**after, "a request with its history": True} == {**before, "a request with its history": True}
    assert _path(tmp_path, Path(after["a request with its history"]).name).name in cards


def test_the_audit_of_sent_requests_reads_a_moved_seal(tmp_path):
    record = {"canonical_basis": model_send_seal.CANONICAL_BASIS, "pre_redaction_sha256": "a" * 64, "size_bytes": 3, "attempt_id": "1"}
    observability.persist_call(tmp_path, task_id=TASK, call_id="1", call_type="physical_llm_candidate",
                               payload={"messages": []}, manifest={"model_send_seal": record})
    ref = {"path": str(_path(tmp_path, "1.json"))}

    def verdict():
        facts = []
        model_send_seal.verify_sealed_candidate(tmp_path, task_id=TASK, attempt_id="1", candidate=None, manifest_ref=ref,
                                                raw_sha256="b" * 64, raw_size_bytes=3, record=facts.append)
        return [fact["divergence_class"] for fact in facts]

    before = verdict()
    assert before and before != ["seal_unreadable"]
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded"
    assert verdict() == before


def test_a_late_result_that_moved_is_handed_to_the_turn_that_looks_for_it(tmp_path):
    """The wait ended on a helper's drive, where its record stays; the result came to the main store and moved."""
    child, invocation = tmp_path / "child", INVOCATIONS[0]
    folded(tmp_path, TASK)
    fields = {"tool": "run_command", "invocation_id": invocation, "tool_call_id": "call-1", "task_attempt": 1}
    observability.write_call_manifest(child, task_id=TASK, call_id=f"tool_timeout_{invocation}",
                                      manifest={"call_type": "tool_timeout", **fields})
    assert not _path(tmp_path, f"tool_call_{invocation}.json").exists()
    look = lambda: late_tool_results.late_settlement([tmp_path, child], TASK, "run_command", invocation)  # noqa: E731
    late = look()
    assert late and late["path"] == str(_path(tmp_path, f"tool_call_{invocation}.json"))
    with contextlib.closing(sqlite3.connect(tss.call_container_path(tmp_path, TASK))) as conn, conn:
        conn.execute("UPDATE frame SET payload = x'00'")
    with pytest.raises(OSError, match="unreadable now"):  # damage is no absence: the watch stays, and says so
        look()
    with pytest.raises(OSError, match="unreadable now"):
        late_tool_results.late_call_ref(tmp_path, TASK, late["call_id"], late["manifest_sha256"])


def test_a_history_carried_after_the_fold_keeps_the_moved_card_it_displaces(tmp_path):
    parent = tmp_path / "canonical"
    child = headless.prepare_task_drive(parent, TASK, "empty")
    observability.persist_call(child, task_id=TASK, call_id="call", call_type="tool_call", payload={"result": "first"})
    assert observability.promote_child_task_refs(parent, child, TASK, {})[1]["status"] == "complete"
    moved = _path(parent, "call.json").read_bytes()
    assert call_record_fold.fold(parent, TASK)[0] == "folded" and not _path(parent, "call.json").exists()
    observability.update_call_manifest_metadata(child, task_id=TASK, call_id="call", metadata={"later": "fact"})
    _, state = observability.promote_child_task_refs(parent, child, TASK, {})
    assert state["status"] == "complete", state
    remove_store_tree(child)
    assert observability.read_call_manifest(parent, task_id=TASK, call_id="call")[0]["later"] == "fact"
    ref = reference(parent, TASK, "call.json", moved)
    assert observability.read_call_manifest_ref(parent, ref, task_id=TASK, with_raw=True)[0] == moved


def test_a_history_waits_while_the_card_it_displaces_cannot_be_read(tmp_path):
    parent = tmp_path / "canonical"
    child = headless.prepare_task_drive(parent, TASK, "empty")
    observability.persist_call(child, task_id=TASK, call_id="call", call_type="tool_call", payload={"result": "first"})
    observability.promote_child_task_refs(parent, child, TASK, {})
    moved = _path(parent, "call.json").read_bytes()
    assert call_record_fold.fold(parent, TASK)[0] == "folded"
    observability.update_call_manifest_metadata(child, task_id=TASK, call_id="call", metadata={"later": "fact"})

    def said(version):
        with contextlib.closing(sqlite3.connect(tss.call_container_path(parent, TASK))) as conn, conn:
            conn.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (version,))
        return observability.promote_child_task_refs(parent, child, TASK, {})[1]["status"]

    assert said("3") == "incomplete" and not _path(parent, "call.json").exists(), "its card is not written over what may lie there"
    assert said("2") == "complete" and _path(parent, "call.json").exists()
    ref = reference(parent, TASK, "call.json", moved)
    assert observability.read_call_manifest_ref(parent, ref, task_id=TASK, with_raw=True)[0] == moved


def test_the_file_tools_open_list_and_search_a_moved_card_at_its_address(tmp_path):
    cards = written(tmp_path, TASK)
    ctx, name, folder = _ctx(tmp_path), f"tool_call_{INVOCATIONS[0]}.json", f"observability/calls/{TASK}"

    def seen():
        ctx._active_builtin_tool_result = None
        return (_read_file(ctx, root="runtime_data", path=f"{folder}/{name}"),
                json.loads(_list_files(ctx, root="runtime_data", path=folder)),
                sorted(line for line in _code_search(ctx, query=INVOCATIONS[0], root="runtime_data", path=folder).splitlines()
                       if INVOCATIONS[0] in line and ".json:" in line),
                _code_search(ctx, query=INVOCATIONS[0], root="runtime_data", path=f"{folder}/{name}").count(name))

    before = seen()
    assert INVOCATIONS[0] in before[0] and f"{folder}/{name}" in before[1] and len(before[2]) >= 2 and before[3]
    assert call_record_fold.fold(tmp_path, TASK)[0] == "folded" and not _path(tmp_path, name).exists()
    after = seen()
    assert after[0] == before[0] and sorted(after[1]) == sorted(before[1]) and after[2] == before[2] and after[3] == before[3]
    everywhere = _code_search(ctx, query=INVOCATIONS[0], root="runtime_data", path="observability/calls")
    assert name in everywhere and len(cards) == len(before[1])
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "observability").write_text(INVOCATIONS[0], encoding="utf-8")  # somebody's own file of that name
    found = _code_search(ctx, query=INVOCATIONS[0], root="runtime_data", path="project")
    assert "Found 1 match" in found and "could not be listed" not in found
    remove_store_tree(_path(tmp_path, name).parent)  # a copy that brought the container alone
    assert seen()[0] == before[0] and set(after[2]) <= set(seen()[2])
