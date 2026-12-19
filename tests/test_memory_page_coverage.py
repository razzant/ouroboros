"""#3742: addressed row reads and selected-task pages, with the same exact sources."""
from __future__ import annotations

import contextlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from ouroboros import chat_chain as cc
from ouroboros import chronicle_task_coverage as task_coverage
from ouroboros import dialogue_store as ds
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.tools import chronicle
from ouroboros.tools.registry import ToolContext
from tests import _dialogue
from tests._bindings import save_bindings
from tests._chronicle_pages import read_everything


def _say(root, index, text, *, chat_id=1, direction="out", **extra):
    row = {"chat_id": chat_id, "ts": "2026-11-29T00:{:02d}:{:02d}Z".format(index, index % 60),
           "direction": direction, "text": text, **extra}
    ds.append(root, "chat", row)
    return row


def _same(left, right):
    return [(a["row_sha256"], p) for a, _r, p in left] == [(a["row_sha256"], p) for a, _r, p in right]


def test_task_rows_of_any_room_type_answer_the_same_rows_as_the_room_rule(tmp_path, decodes):
    """The narrow candidate set is a superset check by comparison: for an ordinary room and for
    Main alike, the task-filtered read equals the unfiltered room read filtered in Python --
    same rows, same addresses, same order -- and it decodes only the lineage candidates."""
    for room, base in ((501, 1), (1, 11)):
        _say(tmp_path, base, "kept by task", chat_id=room, task_id="t-keep")
        _say(tmp_path, base + 1, "kept as child", chat_id=room, parent_task_id="t-keep")
        _say(tmp_path, base + 2, "kept as root", chat_id=room, root_task_id="t-keep")
        _say(tmp_path, base + 3, "room noise", chat_id=room)
    _say(tmp_path, 5, "other lineage lives elsewhere", chat_id=502, task_id="t-other")
    _say(tmp_path, 7, "a2a noise", chat_id=-42, task_id="t-keep")

    for room in (501, 1):
        wanted = {"t-keep"}
        unfiltered = [entry for entry in cc.iter_room_rows(tmp_path, str(room))
                      for row in (entry[1],)
                      if wanted & {str(row.get(f) or "") for f in cc._LINEAGE_FIELDS}]
        decodes.clear()
        narrowed = list(cc.iter_room_rows(tmp_path, str(room), task_ids=sorted(wanted)))
        assert len(decodes) <= 7 and all("t-keep" in body for body in decodes)  # lineage candidates alone, each once
        assert [row["text"] for _a, row, _p in narrowed] == [row["text"] for _a, row, _p in unfiltered], room
        assert _same(narrowed, unfiltered), room

    # an empty task list and a missing task answer nothing, as the full rule did
    decodes.clear()
    assert list(cc.iter_room_rows(tmp_path, "501", task_ids=[])) == []
    assert list(cc.iter_room_rows(tmp_path, "501", task_ids=["t-absent"])) == []
    assert not decodes


def test_task_and_period_reads_agree_and_a_period_alone_keeps_the_honest_walk(tmp_path):
    _say(tmp_path, 1, "kept by task", chat_id=501, task_id="t-keep")
    _say(tmp_path, 2, "kept as child", chat_id=501, parent_task_id="t-keep")
    _say(tmp_path, 4, "room noise", chat_id=501)
    period = {"from": "2026-11-29T00:02:00Z", "to": "2026-11-29T00:02:30Z"}
    dated = [row["text"] for _a, row, _p in
             cc.iter_room_rows(tmp_path, "501", task_ids=["t-keep"], period=period)]
    assert dated == ["kept as child"]
    alone = [row["text"] for _a, row, _p in cc.iter_room_rows(tmp_path, "501", period=period)]
    assert alone == ["kept as child"]


def _bindings(root, project, refs):
    """The stored bindings of ``{task: the reference naming the owner message that opened it}``."""
    held = {task: {"task_id": task, "project_id": project["id"], "project_chat_id": project["chat_id"], "source_ref": ref}
            for task, ref in refs.items()}
    save_bindings(root, {"bindings": held})


def _whole(root, room):
    return list(cc.iter_room_rows(root, str(room)))  # the room's own read: the rule every narrower read answers as


def _owner_ref(row, *, exact=True):
    from ouroboros.owner_relay import owner_row_identity, source_words
    from ouroboros.project_dialogue import _text_sha256

    ref = {"chat_id": row["chat_id"], "client_message_id": row.get("client_message_id") or "",
           "ts": row["ts"], "text_sha256": _text_sha256(source_words(row))}
    if exact:
        ref["row_sha256"] = owner_row_identity(row)["row_sha256"]
    return ref


def _checksum_ref(row):
    from ouroboros.owner_relay import source_words
    from ouroboros.project_dialogue import _text_sha256

    return {"chat_id": row["chat_id"], "client_message_id": "", "ts": "",
            "text_sha256": _text_sha256(source_words(row))}


def test_owner_rows_of_all_three_bindings_answer_the_same_rows_as_the_room_scan(tmp_path):
    """The three owner-words bindings (a task row's ``origin_message_ref``, a binding's
    ``source_ref``, a promote annotation's address) resolve to the same rows -- addresses,
    order -- as the pre-#3742 room scan, a byte-identical redelivery included."""
    wanted = {"t-keep"}
    _say(tmp_path, 1, "task row", chat_id=501, task_id="t-keep")
    exact_owner = _say(tmp_path, 2, "bound by exact ref", chat_id=501, direction="in",
                       client_message_id="owner-1")
    partial_owner = _say(tmp_path, 4, "bound by partial ref", chat_id=501, direction="in",
                         client_message_id="owner-2")
    checksum_owner = _say(tmp_path, 5, "bound by checksum ref", chat_id=501, direction="in",
                          client_message_id="owner-3")
    annotated = _say(tmp_path, 6, "bound by promote annotation", chat_id=501, direction="in",
                     client_message_id="owner-4")
    _say(tmp_path, 7, "unbound owner noise", chat_id=501, direction="in", client_message_id="owner-5")
    _say(tmp_path, 8, "out noise", chat_id=501, client_message_id="owner-6")
    _say(tmp_path, 9, "wanted in-row", chat_id=501, direction="in", task_id="t-keep",
         client_message_id="owner-7")

    exact = [_owner_ref(exact_owner)]
    partial = [_owner_ref(partial_owner, exact=False), _checksum_ref(checksum_owner)]
    messages = {cc.format_address(cc.row_address(annotated))}

    scan = task_coverage._owner_rows_scan(tmp_path, "501", wanted, exact, partial, messages)
    pinned = task_coverage._bound_owner_rows(tmp_path, "501", wanted, exact, partial, messages)
    assert _same(pinned, scan)
    texts = sorted(row["text"] for _a, row, _p in scan)
    assert texts == ["bound by checksum ref", "bound by exact ref", "bound by partial ref",
                     "bound by promote annotation"]


@pytest.mark.parametrize("exact", [True, False], ids=["exact-reference", "older-reference"])
def test_a_task_page_takes_an_opening_stored_by_reference(tmp_path, monkeypatch, exact):
    """An owner message whose provider thread is held by reference (``ROW_SHA_KEY``) opened a Project from Main. Its exact
    reference finds it at its own slot; an older one resolves to a row whose identity other slots may wear, so the
    selection walks the room. The page takes it either way."""
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "threaded")
    room = int(project["chat_id"])
    thread = {"title": "general", "thread_history": {"data": {"messages": [{"user": "U1", "text": "an earlier message"}]}}}
    opening = _say(tmp_path, 1, "open this project", direction="in", client_message_id="threaded",
                   transport={"provider": "slack", "conversation": thread})
    assert ds.newest(tmp_path, "chat", limit=1)[0].row[ds.ROW_SHA_KEY] == cc.source_row_id(opening), "held by reference"
    work = _say(tmp_path, 2, "the work", chat_id=room, task_id="t-keep")
    _say(tmp_path, 3, "other words of Main", direction="in", client_message_id="other")
    _bindings(tmp_path, project, {"t-keep": _owner_ref(opening, exact=exact)})
    walks, real = [], task_coverage._owner_rows_scan
    monkeypatch.setattr(task_coverage, "_owner_rows_scan", lambda *args, **kwargs: walks.append(1) or real(*args, **kwargs))
    found = task_coverage.task_rows(tmp_path, str(room), ["t-keep"])
    assert [address["row_sha256"] for address, _row, _pos in found] == [cc.source_row_id(opening), cc.source_row_id(work)]
    assert len(walks) == (0 if exact else 1)


def test_a_projects_task_page_leaves_words_of_main_no_binding_names(tmp_path):
    """Who may see a row stays the room's rule: an owner message said in Main is not the Project's because its task answers
    it; it is once a binding of the Project names it."""
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "its-own-words")
    room = int(project["chat_id"])
    said = _say(tmp_path, 1, "said in Main", direction="in", client_message_id="main-only")
    _say(tmp_path, 2, "the work", chat_id=room, task_id="t-keep", origin_message_ref=_owner_ref(said))

    def texts():
        return [row["text"] for _address, row, _pos in task_coverage.task_rows(tmp_path, str(room), ["t-keep"])]

    assert texts() == ["the work"]
    _bindings(tmp_path, project, {"t-other": _owner_ref(said)})
    assert texts() == ["said in Main", "the work"]


def test_task_page_refuses_unavailable_bindings_then_seals_both_rows(tmp_path, monkeypatch):
    from ouroboros import store_bindings
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.store import StoreBusy

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "inventory-notes")
    room = int(project["chat_id"])
    task = "taskA001"
    opening = _say(tmp_path, 1, "Make an inventory", direction="in", client_message_id="inventory-opening")
    work = _say(tmp_path, 2, "The inventory is ready", chat_id=room, task_id=task)
    ref, words = owner_row_source(opening)
    bind_task_to_project(tmp_path, task, project["id"],
                         origin={"ref": ref, "text": words, "snapshot": {"projectable": True}})
    store = ChronicleStore(tmp_path)
    store.ensure_activated(wait=True)
    head, sealed = store.room_head(str(room)), store.sealed_row_refs(str(room))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=room)
    args = {"kind": "page", "room_id": str(room), "text": "The inventory request and result.",
            "covers": {"task_ids": [task]}}

    def busy(_root, _key):
        raise StoreBusy("test: bindings temporarily unavailable")

    store_bindings.forget(tmp_path)
    with monkeypatch.context() as broken:
        broken.setattr(store_bindings, "_current", busy)
        with pytest.raises(StoreBusy, match="bindings temporarily unavailable"):
            chronicle._chronicle_write(read_everything(ctx), **args)
    assert store.room_head(str(room)) == head
    assert store.sealed_row_refs(str(room)) == sealed

    written = json.loads(chronicle._chronicle_write(read_everything(ctx), **args))
    assert written["ok"] and written["rows"] == 2
    assert store.get(written["node_id"])["covers"]["rows"] == [cc.source_row_id(opening), cc.source_row_id(work)]


def test_page_coverage_counts_the_same_rows_in_the_same_order(tmp_path):
    """``_expand``'s task coverage: the same covers dict, facts and rows the scan produced,
    including the open-rows intersection and the task's owner words."""
    wanted = ["t-keep"]
    bound = _say(tmp_path, 2, "bound owner", chat_id=501, direction="in", client_message_id="owner-1")
    _say(tmp_path, 1, "task row", chat_id=501, task_id="t-keep", origin_message_ref=_owner_ref(bound))
    _say(tmp_path, 4, "unbound owner noise", chat_id=501, direction="in", client_message_id="owner-5")

    covers, facts, rows = chronicle._expand(tmp_path, "501", {}, task_ids=wanted)
    assert covers["count"] == facts["rows"] == len(rows) == 2
    assert [row["text"] for _a, row, _p in rows] == ["bound owner", "task row"]  # append order
    assert covers["rows"] == [address["row_sha256"] for address, _r, _p in rows]
    assert covers["stream_span"] == [rows[0][2], rows[-1][2]]


def test_a_task_selection_places_only_the_receipts_naming_its_tasks(tmp_path, monkeypatch):
    """A promote receipt binds owner words to its task (``target``): the selection places the older id-only receipts of
    those messages only, never the journal's others, and answers as the whole journal's filtered read."""
    from ouroboros import chat_annotations

    _say(tmp_path, 1, "promote me", direction="in", client_message_id="mine")
    for index in range(30):  # older id-only receipts of other work
        chat_annotations.append_chat_annotation(tmp_path, f"other-{index}", action="promote_chat_to_task",
                                                target=f"t-{index}", status="scheduled")
    chat_annotations.append_chat_annotation(tmp_path, "mine", action="promote_chat_to_task", target="t-keep",
                                            status="scheduled")
    asked, real = [], ds.annotation_sources
    monkeypatch.setattr(ds, "annotation_sources", lambda root, ids: asked.append(set(ids)) or real(root, ids))
    narrowed = chat_annotations.addressed_task_receipts(tmp_path, {"t-keep"})
    assert asked == [{"mine"}] and len(narrowed) == 1
    whole = chat_annotations.addressed_chat_annotations(tmp_path)
    assert narrowed == {key: row for key, row in whole.items() if row.get("target") == "t-keep"}


@pytest.mark.parametrize("registered", [False, True], ids=["Main", "registered-Project"])
def test_task_reads_and_pages_skip_the_unrelated_prefix_and_keep_sealing_and_the_room_end(tmp_path, monkeypatch,
                                                                                           registered):
    """In real Main and a registered Project: a task read and a period read decode no unrelated row of the room; a range
    page seals one task row, the task page takes the task's rows still open (its owner words included), and a third
    finds them all sealed; each page's ``terminal_after_pos`` is the old full walk's last room position."""
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import bind_task_to_project, create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "addressed-history") if registered else None
    chat = int(project["chat_id"]) if project else 1
    store = ChronicleStore(tmp_path)
    store.ensure_activated(wait=True)
    task = "taskA001"
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=chat)
    opening = _say(tmp_path, 1, "bound opening", direction="in", client_message_id="project-opening")
    if project:
        ref, words = owner_row_source(opening)
        bind_task_to_project(tmp_path, task, project["id"],
                             origin={"ref": ref, "text": words, "snapshot": {"projectable": True}})
    started = _say(tmp_path, 2, "selected start", chat_id=chat, task_id=task, origin_message_ref=_owner_ref(opening))
    for index in range(4, 31):
        _say(tmp_path, index, f"unrelated prefix {index} " + "x" * 400, chat_id=chat)
    # The same instant as ``started`` in another zone: append order, not text order, places it.
    finished = {"ts": "2026-11-29T03:02:02+03:00", "chat_id": chat, "task_id": task, "direction": "out",
                "text": "selected finish"}
    ds.append(tmp_path, "chat", finished)
    _say(tmp_path, 32, "room head outside selection", chat_id=chat)
    decoded, real = [], ds.decode
    monkeypatch.setattr(ds, "decode", lambda body: decoded.append(body) or real(body))
    for selector in ({"task_id": task}, {"period": {"from": started["ts"], "to": started["ts"]}}):
        decoded.clear()
        read = chronicle._memory_read(ctx, rows=True, room_id=str(chat), **selector)
        assert read.index("selected start") < read.index("selected finish"), selector
        assert decoded and not any("unrelated prefix" in body for body in decoded), selector
    at = cc.format_address(cc.row_address(started))
    written = []
    for covers in ({"from": at, "to": at}, {"task_ids": [task]}, {"task_ids": [task]}):
        decoded.clear()
        written.append(json.loads(chronicle._chronicle_write(read_everything(ctx), kind="page", room_id=str(chat),
                                                             text="The selected work was completed.", covers=covers)))
        assert not any("unrelated prefix" in body for body in decoded), covers
    monkeypatch.undo()
    ranged, tasked, again = written
    assert ranged["ok"] and tasked["ok"], written
    assert store.get(tasked["node_id"])["covers"]["rows"] == [cc.source_row_id(row) for row in (opening, finished)]
    assert again["ok"] is False and again["reason"] == "already_sealed"
    assert again["conflict_ids"] == [ranged["node_id"], tasked["node_id"]]
    end = max(pos for _address, _row, pos in cc.iter_room_rows(tmp_path, str(chat)))  # the old full walk
    for page in (ranged, tasked):
        assert store.get(page["node_id"])["metadata"]["terminal_after_pos"] == end


def test_the_room_end_is_the_full_walks_after_a_cut_over_chain(tmp_path):
    """A chain cut over into the store, then a live row: each room's last position equals the full walk's, for a room
    with rows on both sides, one only in the chain and one with none."""
    _dialogue.seed(tmp_path, live={"chat": [{"chat_id": room, "ts": f"2026-11-29T00:00:0{index}Z", "direction": "out",
                                             "text": f"cut over {room}-{index}"} for index in range(3) for room in (1, 501)]})
    _dialogue.import_all(tmp_path)
    _say(tmp_path, 9, "live after the cutover")
    for room in ("1", "501"):
        assert cc.last_room_position(tmp_path, room) == max(pos for _a, _r, pos in cc.iter_room_rows(tmp_path, room))
    assert cc.last_room_position(tmp_path, "777") == -1


def test_open_candidates_answer_by_identity_as_the_open_room_read(tmp_path, monkeypatch):
    """A task page keeps the selected rows whose identity the room's open rows hold (the pre-#3742 rule): a copy stored
    before the frontier of a row stored again after it stays open, a row only before it does not, a sealed one never."""
    from ouroboros import memory_inventory

    twin = {"chat_id": 501, "ts": "2026-11-29T00:01:01Z", "direction": "out", "text": "stored twice", "task_id": "t-keep"}
    ds.append(tmp_path, "chat", dict(twin))
    _say(tmp_path, 2, "before the frontier only", chat_id=501, task_id="t-keep")
    ds.append(tmp_path, "chat", dict(twin))  # position 2: the frontier
    _say(tmp_path, 3, "after the frontier", chat_id=501, task_id="t-keep")
    sealed = _say(tmp_path, 4, "after the frontier, sealed", chat_id=501, task_id="t-keep")
    monkeypatch.setattr(memory_inventory, "_active_frontier", lambda store: {"pos": 2})
    monkeypatch.setattr(ChronicleStore, "sealed_row_refs", lambda self, room: {cc.source_row_id(sealed)})
    entries = list(cc.iter_room_rows(tmp_path, "501", task_ids=["t-keep"]))
    assert len(entries) == 5 and entries[0][0]["row_sha256"] == entries[2][0]["row_sha256"]
    still_open = {address["row_sha256"] for address, _r, _p in memory_inventory.open_room_rows(tmp_path, "501")}
    oracle = [entry for entry in entries if entry[0]["row_sha256"] in still_open]
    assert [row["text"] for _a, row, _p in oracle] == ["stored twice", "stored twice", "after the frontier"]
    assert memory_inventory.open_candidate_rows(tmp_path, "501", entries) == oracle
    assert memory_inventory.open_candidate_rows(tmp_path, "501", entries[1:2]) == []


def test_a_task_page_seals_imported_rows_whatever_time_their_address_shows(tmp_path):
    """Two imported rows of one task in Main, one stamped 0 (its address shows "", the store files "0") and one in ISO:
    the page takes both and its retry finds both sealed; neither stays behind unsealable."""
    from ouroboros import memory_inventory

    _dialogue.confirm_first_use(tmp_path)
    task = "taskZ001"
    zero = {"ts": 0, "chat_id": 1, "direction": "out", "text": "a step stamped zero", "task_id": task}
    iso = {"ts": "2026-11-29T00:00:01Z", "chat_id": 1, "direction": "out", "text": "a step in ISO", "task_id": task}
    _dialogue.seed(tmp_path, live={"chat": [zero, iso]})
    _dialogue.import_all(tmp_path)
    assert cc.row_address(zero)["ts"] == "" and cc.row_slot(zero) == (1, "0")
    store, shas = ChronicleStore(tmp_path), [cc.source_row_id(zero), cc.source_row_id(iso)]
    store.ensure_activated(wait=True)
    assert {a["row_sha256"] for a, _m, _p in memory_inventory.open_room_rows(tmp_path, "1")} == set(shas)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1)
    args = {"kind": "page", "room_id": "1", "text": "Both steps of the task.", "covers": {"task_ids": [task]}}
    written = json.loads(chronicle._chronicle_write(read_everything(ctx), **args))
    assert written["ok"] and written["rows"] == 2, written
    assert store.get(written["node_id"])["covers"]["rows"] == shas
    again = json.loads(chronicle._chronicle_write(read_everything(ctx), **args))
    assert again["ok"] is False and again["reason"] == "already_sealed", again
    assert again["conflict_ids"] == [written["node_id"]]


def test_open_candidates_answer_rows_of_every_stored_time_from_one_read_of_their_keys(tmp_path, monkeypatch):
    """Imported rows of one task: at one ISO time two rows and one stored twice, rows stamped 0, 0.0 and False, one
    whose time is an object, one without a time and one without a chat id. Each answers as the open room read does,
    both copies of the twin included, from one read of the keys the store files them under (``chat_chain.row_slot``)."""
    from ouroboros import memory_inventory

    at = "2026-11-29T00:01:00Z"
    rows = [{"ts": ts, "chat_id": 1, "direction": "out", "text": text, "task_id": "t-keep"} for ts, text in (
        (at, "first at one time"), (at, "second at one time"), (at, "stored twice"), (at, "stored twice"),
        (0, "a falsy number"), (0, "another falsy number"), (0.0, "a falsy float"), (False, "a falsy flag"),
        ({"zone": "invented"}, "a time held as an object"))]
    rows.append({"chat_id": 1, "direction": "out", "text": "no time", "task_id": "t-keep"})
    rows.append({"ts": at, "direction": "out", "text": "no chat id", "task_id": "t-keep"})
    _dialogue.seed(tmp_path, live={"chat": rows})
    _dialogue.import_all(tmp_path)
    monkeypatch.setattr(memory_inventory, "_active_frontier", lambda store: {"pos": 0})
    monkeypatch.setattr(ChronicleStore, "sealed_row_refs", lambda self, room: set())
    found = list(cc.iter_room_rows(tmp_path, "1", task_ids=["t-keep"]))
    still_open = {address["row_sha256"] for address, _r, _p in memory_inventory.open_room_rows(tmp_path, "1")}
    assert len(found) == len(rows) and {a["row_sha256"] for a, _r, _p in found} <= still_open
    reads, real = [], cc._slot_seqs
    monkeypatch.setattr(cc, "_slot_seqs",
                        lambda conn, slots, *bounds: reads.append(sorted(slots, key=str)) or real(conn, slots, *bounds))
    assert memory_inventory.open_candidate_rows(tmp_path, "1", found) == found
    assert reads == [sorted({(1, at), (1, "0"), (1, "0.0"), (1, "False"), (1, ""), (None, at)}, key=str)]


def test_open_candidates_read_only_the_bodies_at_or_past_the_frontier(tmp_path, monkeypatch, decodes):
    """Twelve imported rows of one task share one time, and the frontier stands at the last. The open check bounds the
    key's coordinates before it reads a body: it decodes the frontier's row, never the eleven before it."""
    from ouroboros import memory_inventory

    at = "2026-11-29T00:01:00Z"
    _dialogue.seed(tmp_path, live={"chat": [{"ts": at, "chat_id": 1, "direction": "out", "text": f"step {index}",
                                             "task_id": "t-keep"} for index in range(12)]})
    _dialogue.import_all(tmp_path)
    monkeypatch.setattr(memory_inventory, "_active_frontier", lambda store: {"pos": 11})
    monkeypatch.setattr(ChronicleStore, "sealed_row_refs", lambda self, room: set())
    found = list(cc.iter_room_rows(tmp_path, "1", task_ids=["t-keep"]))
    decodes.clear()
    assert memory_inventory.open_candidate_rows(tmp_path, "1", found) == found[-1:]
    assert len(decodes) <= 2, len(decodes)  # the frontier's row, for its coordinate and as the copy in range


@pytest.mark.parametrize("beside", ["open", "nothing", "sealed", "prefrontier-twin"])
def test_a_text_revised_during_a_task_selection_seals_no_identity_it_lost(tmp_path, monkeypatch, beside):
    """A caption corrected in place (``dialogue_store.revise_text``) keeps its coordinate under a new identity. Corrected
    between a task page's selection and its open check, its old identity is never covered: beside an open row the page
    takes that row alone, with nothing beside it no row, and beside a row already sealed the store names that seal."""
    from ouroboros import memory_inventory

    _dialogue.confirm_first_use(tmp_path)
    ChronicleStore(tmp_path).ensure_activated(wait=True)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1)
    other = None if beside in ("nothing", "prefrontier-twin") else _say(tmp_path, 1, "a step beside it", task_id="t-keep")
    caption = _say(tmp_path, 2, "a caption before its correction", task_id="t-keep")
    seq = ds.rows_by_identity(tmp_path, 1, caption["ts"])[0].seq
    if beside == "prefrontier-twin":
        seq = ds.append(tmp_path, "chat", dict(caption)).seq  # revise only the copy after the frontier
        other = _say(tmp_path, 3, "a step still open", task_id="t-keep")
        monkeypatch.setattr(memory_inventory, "_active_frontier", lambda store: {"pos": 1})

    def page(covers):
        return json.loads(chronicle._chronicle_write(read_everything(ctx), kind="page", room_id="1", text="The step and its caption.",
                                                     covers=covers))

    if beside == "sealed":
        at = cc.format_address(cc.row_address(other))
        ranged = page({"from": at, "to": at})
        assert ranged["ok"], ranged
    real = memory_inventory.open_candidate_rows

    def corrected(root, room, entries):  # the correction lands after the selection and before the open check
        ds.revise_text(root, "chat", seq, "a caption after its correction")
        return real(root, room, entries)

    monkeypatch.setattr(memory_inventory, "open_candidate_rows", corrected)
    if beside == "nothing":
        with pytest.raises(ValueError, match="covers resolve to no row"):
            chronicle._expand(tmp_path, "1", {}, task_ids=["t-keep"])
    elif beside in ("open", "prefrontier-twin"):
        assert chronicle._expand(tmp_path, "1", {}, task_ids=["t-keep"])[0]["rows"] == [cc.source_row_id(other)]
    else:
        refused = page({"task_ids": ["t-keep"]})
        assert refused["ok"] is False and refused["reason"] == "already_sealed", refused
        assert refused["conflict_ids"] == [ranged["node_id"]]


@pytest.fixture
def decodes(monkeypatch):
    """Every stored body decoded, in order."""
    found, real = [], ds.decode
    monkeypatch.setattr(ds, "decode", lambda body: found.append(body) or real(body))
    return found


@pytest.mark.parametrize("admitted", ["binding", "binding-appended", "written-there", "probed-there"])
def test_a_task_page_takes_the_copies_of_an_opening_the_projects_own_read_takes(tmp_path, monkeypatch, admitted):
    """An owner message stored twice (one event delivered again) opened a Project. The Project's own read holds, of a row
    only its binding names, the first stored copy: with the frontier between the copies the message is not open, and a
    task page does not take it. A copy that read takes by itself (written in the Project, or reached by the Project's
    probes though the rule puts it in Main) is open after the frontier, and the page takes the message. A conversation
    page takes the same rows, each once in its room, and its cutoff can name the second copy as a reader prints it:
    refused as no row of the room where the Project's read does not hold that copy."""
    from ouroboros import memory_inventory
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "opened-twice")
    room, only_bound = int(project["chat_id"]), admitted.startswith("binding")
    opening = {"ts": "2026-11-29T00:01:00Z", "chat_id": 1, "direction": "in", "text": "Open this project", "task_id": "t-else",
               **({"chat_id": room, "client_message_id": "opening-1"} if admitted == "written-there" else {}),
               **({"chat_id": room, "source": "skill:telegram", "client_message_id": f"tg:{room}:7"}
                  if admitted == "probed-there" else {})}
    work = {"ts": "2026-11-29T00:02:00Z", "chat_id": room, "direction": "out", "text": "its work", "task_id": "t-keep"}
    if admitted == "binding-appended":  # rows of this store answer by coordinate, imported ones by their slot
        for row in (opening, opening, work):
            ds.append(tmp_path, "chat", dict(row))
    else:
        _dialogue.seed(tmp_path, live={"chat": [opening, opening, work]})
        _dialogue.import_all(tmp_path)
    _bindings(tmp_path, project, {"t-keep": _owner_ref(opening)})
    whole = _whole(tmp_path, room)
    assert [pos for _address, _row, pos in whole] == ([0, 2] if only_bound else [0, 1, 2])
    assert _same(list(cc.iter_room_rows(tmp_path, str(room), task_ids=["t-else"])), whole[:-1])  # by the opening's own work
    found = task_coverage.task_rows(tmp_path, str(room), ["t-keep"])
    assert _same(found, whole)
    monkeypatch.setattr(ChronicleStore, "sealed_row_refs", lambda self, room: set())
    shas = [cc.source_row_id(opening), cc.source_row_id(work)]
    to_work, twin = cc.format_address(cc.row_address(work)), f"copy:1#{shas[0]}"  # how a reader names the second copy
    for frontier, expected in ((1, shas[1:] if only_bound else shas), (0, shas), (2, shas[1:])):
        monkeypatch.setattr(memory_inventory, "_active_frontier", lambda store, at=frontier: {"pos": at})
        still_open = {address["row_sha256"] for address, _meta, _pos in memory_inventory.open_room_rows(tmp_path, str(room))}
        assert memory_inventory.open_candidate_rows(tmp_path, str(room), found) == [
            entry for entry in found if entry[0]["row_sha256"] in still_open], frontier
        assert chronicle._expand(tmp_path, str(room), {}, task_ids=["t-keep"])[0]["rows"] == expected, frontier
        talk = chronicle._expand(tmp_path, str(room), {}, to_addr=to_work, conversation=True)[0]
        assert (talk["rows"], talk["rooms"]) == (expected, {str(room): expected}), frontier
        if only_bound:
            with pytest.raises(cc.RowAddressError, match="row_not_in_room"):
                chronicle._expand(tmp_path, str(room), {}, to_addr=twin, conversation=True)
        elif frontier < 2:
            assert chronicle._expand(tmp_path, str(room), {}, to_addr=twin, conversation=True)[0]["rows"] == shas[:1]


def test_a_projects_newest_is_a_row_its_own_read_holds_when_a_later_copy_of_its_opening_is_shown(tmp_path):
    """The owner message that opened a Project came again after the Project's first reply (no client id: a second
    stored copy). The open-row projection shows the Project both copies; its own read holds the first alone, and a
    bound by the second copy is no row of the room there. The Project's newest, in its own view, in Main's and in the
    conversations listing, is the reply, and a page up to it takes the opening and the reply, of the room and of the
    conversation. Main holds both copies and ends at its copy."""
    from dataclasses import replace

    from ouroboros import memory_inventory, memory_view as mv
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"  # the frontier at the start
    project = create_project(tmp_path, "opened-twice")
    room = int(project["chat_id"])
    opening = {"ts": "2026-11-29T00:01:00Z", "chat_id": 1, "direction": "in", "text": "Open this project"}
    work = {"ts": "2026-11-29T00:02:00Z", "chat_id": room, "direction": "out", "text": "its work", "task_id": "t-keep"}
    for row in (opening, work, opening):
        ds.append(tmp_path, "chat", dict(row))
    _bindings(tmp_path, project, {"t-keep": _owner_ref(opening)})
    shas, reply = [cc.source_row_id(opening), cc.source_row_id(work)], cc.format_address(cc.row_address(work))
    assert [pos for _address, _row, pos in _whole(tmp_path, room)] == [0, 1]
    assert [pos for _address, _meta, pos in memory_inventory.open_rows_by_room(tmp_path)[str(room)]] == [0, 1, 2]
    with pytest.raises(cc.RowAddressError, match="row_not_in_room"):
        chronicle._expand(tmp_path, str(room), {}, to_addr=f"copy:2#{shas[0]}", conversation=True)
    main = {"id": "turn0001", "chat_id": 1}
    seen = mv.capture_memory_view(tmp_path, main, mv.view_spec_for_task(main, tmp_path))
    newest = {item["room_id"]: item["newest"] for group in seen.conversations for item in group["rooms"]}
    assert newest[str(room)] == reply
    own = mv.capture_memory_view(tmp_path, {"id": "turn0002", "chat_id": room},
                                 replace(mv.ROLE_DEFAULTS["integrator"], room_id=str(room)))
    assert own.room["newest"] == reply
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1)
    assert f"newest open row {reply}" in chronicle._memory_read(ctx, room_id="conversations")
    assert chronicle._expand(tmp_path, str(room), {}, to_addr=reply)[0]["rows"] == shas
    talk = chronicle._expand(tmp_path, str(room), {}, to_addr=reply, conversation=True)[0]
    assert (talk["rows"], talk["rooms"]) == (shas, {str(room): shas})
    assert seen.room["newest"] == f"copy:2#{shas[0]}"
    assert set(chronicle._expand(tmp_path, "1", {}, to_addr=seen.room["newest"])[0]["rows"]) == {shas[0]}


@pytest.mark.parametrize("frontier", [1, 2], ids=["reply-before-the-copy", "only-the-copy-open"])
def test_a_projects_newest_behind_a_later_frontier_is_a_row_its_own_read_holds(tmp_path, monkeypatch, frontier):
    """As above, with the legacy frontier past the first copy of the opening: the open set holds the later copy as the
    opening's first occurrence in hand, and its own row address does not read it back. The Project's own read does not
    hold that copy (``chat_chain.room_holds``), so the Project's newest is the reply when the reply is open (a page up
    to it takes the reply), and nothing when only the copy is open, in the Project's own view and in Main's alike; the
    conversations listing reads without failing and names the copy only as Main's newest."""
    from dataclasses import replace

    from ouroboros import memory_inventory, memory_view as mv
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    project = create_project(tmp_path, "opened-twice")
    room = int(project["chat_id"])
    opening = {"ts": "2026-11-29T00:01:00Z", "chat_id": 1, "direction": "in", "text": "Open this project"}
    work = {"ts": "2026-11-29T00:02:00Z", "chat_id": room, "direction": "out", "text": "its work", "task_id": "t-keep"}
    for row in (opening, work, opening):
        ds.append(tmp_path, "chat", dict(row))
    _bindings(tmp_path, project, {"t-keep": _owner_ref(opening)})
    monkeypatch.setattr(memory_inventory, "_active_frontier", lambda store: {"pos": frontier})
    shas, reply = [cc.source_row_id(opening), cc.source_row_id(work)], cc.format_address(cc.row_address(work))
    expected = reply if frontier == 1 else ""
    assert [pos for _address, _meta, pos in memory_inventory.open_rows_by_room(tmp_path)[str(room)]] == list(range(frontier, 3))
    assert [pos for _address, _meta, pos in memory_inventory.open_room_rows(tmp_path, str(room))] == [1][:2 - frontier]
    own = mv.capture_memory_view(tmp_path, {"id": "turn0002", "chat_id": room},
                                 replace(mv.ROLE_DEFAULTS["integrator"], room_id=str(room)))
    assert own.active, own.store_status
    assert own.room["newest"] == expected
    main = {"id": "turn0001", "chat_id": 1}
    seen = mv.capture_memory_view(tmp_path, main, mv.view_spec_for_task(main, tmp_path))
    assert seen.active, seen.store_status
    newest = {item["room_id"]: item["newest"] for group in seen.conversations for item in group["rooms"]}
    assert newest[str(room)] == expected
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1)
    listing = chronicle._memory_read(ctx, room_id="conversations")  # read without a room failing on a copy it lacks
    assert listing.count(f"newest open row copy:2#{shas[0]}") == 1, listing  # Main's own later copy, never the Project's
    if expected:
        assert f"newest open row {expected}" in listing, listing
        assert chronicle._expand(tmp_path, str(room), {}, to_addr=expected)[0]["rows"] == shas[1:]
        talk = chronicle._expand(tmp_path, str(room), {}, to_addr=expected, conversation=True)[0]
        assert (talk["rows"], talk["rooms"]) == (shas[1:], {str(room): shas[1:]})
    assert seen.room["newest"] == f"copy:2#{shas[0]}"  # Main's read holds every copy: its newest is the later one


def test_a_conversation_page_bounds_by_a_copy_another_thread_prints_even_sealed_there(tmp_path, monkeypatch):
    """One event reached a place conversation's second thread twice; that thread's reader prints the second copy. A page
    in the first thread bounds the conversation by it while the copy is open there and after it is sealed, when that
    thread has no open row left. A Project bounds only by a copy its own read holds (the test above)."""
    from ouroboros import memory_inventory

    def place(chat, minute, text):  # no client id: the second delivery is a second stored copy
        transport = {"provider": "github", "account_id": "me", "conversation_id": "repo.1", "thread_id": f"t{chat}"}
        return {"chat_id": chat, "direction": "in", "ts": f"2026-09-06T01:{minute:02d}:00+00:00", "text": text,
                "source": "presence:github", "transport": transport}

    _dialogue.confirm_first_use(tmp_path)
    first, twice, later = place(501, 1, "first thread"), place(502, 2, "second thread"), place(501, 3, "after the bound")
    for row in (first, twice, twice, later):
        ds.append(tmp_path, "chat", dict(row))
    shas = [cc.source_row_id(first), cc.source_row_id(twice)]
    twin = cc.reader_address_of(tmp_path, list(cc.iter_room_rows(tmp_path, "502"))[1])
    assert twin == f"copy:2#{shas[1]}"
    monkeypatch.setattr(memory_inventory, "_active_frontier", lambda store: {"pos": 0})
    for sealed in (set(), {shas[1]}):
        monkeypatch.setattr(ChronicleStore, "sealed_row_refs", lambda self, room, held=sealed: held if room == "502" else set())
        covers = chronicle._expand(tmp_path, "501", {}, to_addr=twin, conversation=True)[0]
        assert covers["rooms"] == {"501": shas[:1], **({} if sealed else {"502": shas[1:]})}, sealed


def test_a_resumed_import_keeps_the_rooms_greatest_position(tmp_path, monkeypatch):
    """A re-cutover stopped between planning an older body's segment and storing it, live rows meanwhile, then the import:
    its row reads past them though its coordinate is lower, in Main and as a Project's opening in Main alike."""
    from ouroboros import dialogue_import as di, store
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "resumed-import")
    di.cutover(tmp_path)
    _say(tmp_path, 1, "stored before the downgrade")
    di.export_for_older_body(tmp_path)
    older = {"ts": "2026-11-29T00:02:00Z", "chat_id": 1, "direction": "in", "text": "taken by the older body",
             "client_message_id": "older-body"}
    _dialogue.seed(tmp_path, live={"chat": [older]})

    def died(*_args):
        raise SystemExit("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(di, "import_segment", died)
        with pytest.raises(SystemExit):
            di.cutover(tmp_path)
    store.close_connections()
    _say(tmp_path, 3, "stored before the import resumed")
    _say(tmp_path, 4, "its work, too", chat_id=int(project["chat_id"]), task_id="t-keep")
    di.cutover(tmp_path)
    _bindings(tmp_path, project, {"t-keep": _owner_ref(older)})
    walks = {room: [pos for _address, _row, pos in _whole(tmp_path, room)] for room in (1, project["chat_id"], 501)}
    assert list(walks.values()) == [[0, 3, 1], [3, 2], []]
    assert [cc.last_room_position(tmp_path, room) for room in walks] == [3, 3, -1]
    _say(tmp_path, 5, "stored after it")
    assert cc.last_room_position(tmp_path, "1") == 4 and cc.last_room_position(tmp_path, project["chat_id"]) == 3


def test_a_projects_other_openings_are_not_read_for_a_period_or_a_pages_end(tmp_path, decodes):
    """Twenty-four tasks of a Project were opened from Main. A period reads the openings it holds and a page's end only
    one that could pass the Project's newest row; an older reference is still resolved, to its one original."""
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "many-openings")
    room = int(project["chat_id"])
    openings = [_say(tmp_path, index, f"opening {index}", direction="in", client_message_id=f"opening-{index}")
                for index in range(24)]
    work = _say(tmp_path, 30, "the work", chat_id=room, task_id="t-0")
    refs = {f"t-{index}": _owner_ref(opening) for index, opening in enumerate(openings)}
    _bindings(tmp_path, project, refs)
    whole = _whole(tmp_path, room)
    assert len(whole) == 25

    def read(call):
        decodes.clear()
        return call(), len(decodes)

    for period, expected in ((work["ts"], whole[-1:]), (openings[7]["ts"], whole[7:8])):
        assert read(lambda: list(cc.iter_room_rows(tmp_path, str(room), period={"from": period, "to": period}))) == (
            expected, 1), period
    assert read(lambda: cc.last_room_position(tmp_path, str(room))) == (24, 1)
    assert read(lambda: task_coverage.task_rows(tmp_path, str(room), ["t-0"]))[1] <= 4  # the work and its own opening

    latest = _say(tmp_path, 31, "an opening after the work", direction="in", client_message_id="opening-latest")
    for ref in (_owner_ref(latest), _owner_ref(latest, exact=False), {**_owner_ref(latest, exact=False), "ts": ""}):
        _bindings(tmp_path, project, {**refs, "t-latest": ref})
        assert [pos for _address, _row, pos in _whole(tmp_path, room)][-1] == 25
        position, read_bodies = read(lambda: cc.last_room_position(tmp_path, str(room)))
        assert position == 25 and read_bodies <= 8, (ref, read_bodies)
    ds.append(tmp_path, "chat", {**latest, "client_message_id": "opening-twin"})  # its words and time, another row
    _bindings(tmp_path, project, {**refs, "t-latest": {**_owner_ref(latest, exact=False), "client_message_id": ""}})
    assert cc.last_room_position(tmp_path, str(room)) == max(pos for _address, _row, pos in _whole(tmp_path, room)) == 24


def test_a_conversation_page_over_a_projects_unique_openings_resolves_no_binding_again(tmp_path, monkeypatch, decodes):
    """Twenty-four tasks of a Project were opened from Main, each opening stored once. Each opening's row address reads
    it back (one batched ``first_copies``), so the Project's own read holds it by its rule: a conversation page up to
    the work takes them all without resolving any binding again (only its cutoff's identity is read) and without
    reading their bodies to check them (75 decodes, 49 identity reads before)."""
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    project = create_project(tmp_path, "many-openings")
    room = int(project["chat_id"])
    openings = [_say(tmp_path, index, f"opening {index}", direction="in", client_message_id=f"opening-{index}")
                for index in range(24)]
    work = _say(tmp_path, 30, "the work", chat_id=room, task_id="t-0")
    _bindings(tmp_path, project, {f"t-{index}": _owner_ref(opening) for index, opening in enumerate(openings)})
    calls = {"identity": 0, "first_copies": 0}
    real = (ds.rows_by_identity, cc.first_copies)
    monkeypatch.setattr(ds, "rows_by_identity", lambda *a, **k: calls.update(identity=calls["identity"] + 1) or real[0](*a, **k))
    monkeypatch.setattr(cc, "first_copies", lambda *a, **k: calls.update(first_copies=calls["first_copies"] + 1) or real[1](*a, **k))
    decodes.clear()
    talk = chronicle._expand(tmp_path, str(room), {}, to_addr=cc.format_address(cc.row_address(work)), conversation=True)[0]
    assert talk["rows"] == [cc.source_row_id(row) for row in (*openings, work)]
    assert calls == {"identity": 1, "first_copies": 1} and len(decodes) <= 51, (calls, len(decodes))


@pytest.mark.parametrize("saved", ["exact", "client", "checksum"])
def test_an_opening_whose_time_is_an_object_is_held_and_ends_the_project(tmp_path, saved):
    """An archived opening's list time is written "[1]" but filed under "". The sole binding with an exact ref needs
    neither a client id nor another binding's probe. The task page and its room end agree with the ordinary reader."""
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "archived-opening")
    room = int(project["chat_id"])
    work = {"ts": "2026-11-29T00:01:00Z", "chat_id": room, "direction": "out", "text": "the work", "task_id": "t-keep"}
    opening = {"ts": [1], "chat_id": 1, "direction": "in", "text": "open the archive",
               "client_message_id": "archived" if saved == "client" else ""}
    twin = {**opening, "ts": "[1]"}  # same words and printed time, another original
    _dialogue.seed(tmp_path, live={"chat": [work, opening, *([twin] if saved == "exact" else [])]})
    _dialogue.import_all(tmp_path)
    written = cc.row_address(opening)["ts"]
    assert (written, cc.row_slot(opening)) == ("[1]", (1, ""))
    ref = {"exact": _owner_ref(opening), "client": _owner_ref(opening, exact=False), "checksum": _checksum_ref(opening)}
    _bindings(tmp_path, project, {"t-keep": {**ref[saved], "ts": written}})
    whole = _whole(tmp_path, room)
    assert [row["text"] for _address, row, _pos in whole] == ["the work", "open the archive"]
    assert whole[-1][0]["row_sha256"] == cc.source_row_id(opening)
    end = max(pos for _address, _row, pos in whole)
    assert cc.last_room_position(tmp_path, str(room)) == end
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=room)
    page = json.loads(chronicle._chronicle_write(read_everything(ctx), kind="page", room_id=str(room),
                                               text="The work and its visible opening.", covers={"task_ids": ["t-keep"]}))
    assert page["ok"], page
    record = ChronicleStore(tmp_path).get(page["node_id"])
    assert record["covers"]["rows"] == [address["row_sha256"] for address, _row, _pos in whole]
    assert record["metadata"]["terminal_after_pos"] == end
    if saved == "exact":
        import urllib.parse

        from ouroboros.gateway import recall

        query = [("words", "open the archive")]
        status, scoped, _mode = recall.answer(tmp_path, [*query, ("room_id", str(room))])
        assert status == 200 and scoped["total"] == 1, scoped
        hit, = scoped["rows"]
        assert hit["address"].endswith(whole[-1][0]["row_sha256"])
        status, global_read, _mode = recall.answer(tmp_path, query)
        assert status == 200 and global_read["total"] == 2
        assert [row for row in global_read["rows"] if str(room) in row["rooms"]] == [hit]
        parts = urllib.parse.urlsplit(hit["reopen"]["path"])
        status, reopened, _mode = recall.answer(tmp_path, urllib.parse.parse_qsl(parts.query))
        assert status == 200 and reopened["row"]["address"] == hit["address"]
        assert set(reopened["row"]["rooms"]) == {"1", str(room)}


def test_task_read_uses_the_rooms_joint_opening_probes_for_an_archived_stamp(tmp_path):
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "joint-archived-openings")
    room = int(project["chat_id"])
    opening = {"ts": [1], "chat_id": 1, "direction": "in", "text": "archived opening",
               "client_message_id": "shared-client", "task_id": "t-unbound"}
    other = {**opening, "ts": "2026-11-29T00:02:00Z", "chat_id": room + 1,
             "text": "other opening", "task_id": "t-other-unbound"}
    _dialogue.seed(tmp_path, live={"chat": [opening, opening, other]})
    _dialogue.import_all(tmp_path)
    assert cc.row_slot(opening) == (1, "")

    _bindings(tmp_path, project, {
        "t-project-first": {**_owner_ref(opening), "ts": "[1]"},
        "t-project-second": _owner_ref(other, exact=False),
    })
    whole = _whole(tmp_path, room)
    assert [(row["text"], pos) for _address, row, pos in whole] == [
        ("archived opening", 0), ("other opening", 2),
    ]
    assert list(cc.iter_room_rows(tmp_path, str(room), task_ids=["t-unbound"])) == whole[:1]

    from ouroboros.dialogue_recall import search
    from ouroboros.dialogue_words import parse
    from ouroboros.memory import Memory

    found = search(Memory(tmp_path), parse(["archived opening"]), room=room, filters={})
    address = cc.format_address(whole[0][0])
    assert found["observed"] == 1 and [hit["address"] for hit in found["hits"]] == [address]
    assert list(cc.iter_room_rows(tmp_path, str(room), from_addr=address, to_addr=address)) == whole[:1]


def test_a_period_reads_past_the_first_batch_of_candidates(tmp_path, monkeypatch, decodes):
    """A Project of 230 rows, with an opening of Main stored after its first 200: a period across the batch's end and one
    holding the opening answer as the whole read does, decode their own rows alone, and end with the incomplete batch."""
    from ouroboros.projects_registry import create_project

    def stamp(index):
        return f"2026-11-29T02:{index // 60:02d}:{index % 60:02d}Z"

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "long-room")
    room = int(project["chat_id"])
    rows = [{"ts": stamp(index), "chat_id": room, "direction": "out", "text": f"work {index}", "task_id": "t-keep"}
            for index in range(230)]
    opening = {"ts": stamp(215), "chat_id": 1, "direction": "in", "text": "an opening", "client_message_id": "opening"}
    _dialogue.seed(tmp_path, live={"chat": [*rows[:216], opening, *rows[216:]]})
    _dialogue.import_all(tmp_path)
    _bindings(tmp_path, project, {"t-keep": _owner_ref(opening)})
    whole, probes, real = _whole(tmp_path, room), [], ds._probe_seqs
    assert len(whole) == 231
    monkeypatch.setattr(ds, "_probe_seqs", lambda *args, **kwargs: probes.append(1) or real(*args, **kwargs))
    for first, last, held in ((198, 203, 6), (210, 220, 12)):
        expected = [entry for entry in whole if stamp(first) <= entry[1]["ts"] <= stamp(last)]
        probes.clear()
        decodes.clear()
        period = {"from": stamp(first), "to": stamp(last)}
        assert list(cc.iter_room_rows(tmp_path, str(room), period=period)) == expected, period
        assert len(expected) == len(decodes) == held and len(probes) == 2, period


@pytest.fixture
def stamp_lookups(monkeypatch):
    """The coordinates whose stamp a period read looks up in the table, one lookup each (``chat_chain._STAMPS``)."""
    looked, real = [], ds.transaction

    class Recording:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, sql, params=()):
            if sql == cc._STAMPS:
                looked.extend(json.loads(params[1]))
            return self.conn.execute(sql, params)

        def __getattr__(self, name):
            return getattr(self.conn, name)

    @contextlib.contextmanager
    def recording(*args, **kwargs):
        with real(*args, **kwargs) as conn:
            yield Recording(conn)

    monkeypatch.setattr(ds, "transaction", recording)
    return looked


_FORMS = ("Z", "micro", "+03:00", "naive", "unreadable")


def _stamp(minute, form="Z"):
    """Minute ``minute`` of 29 Nov 2026 (UTC) in one of the forms a store holds; the unreadable one has no time."""
    moment = datetime(2026, 11, 29, tzinfo=timezone.utc) + timedelta(minutes=minute)
    return {"Z": moment.strftime("%Y-%m-%dT%H:%M:%SZ"), "micro": moment.isoformat(timespec="microseconds"),
            "+03:00": moment.astimezone(timezone(timedelta(hours=3))).isoformat(),
            "naive": moment.replace(tzinfo=None).isoformat(), "unreadable": "not a time"}[form]


def _long_main(count):
    """``count`` rows a minute apart in rotating stamp forms: every fifth in chat 2, every 37th without a chat id and
    every 41st in an A2A chat."""
    return [{"ts": _stamp(index, _FORMS[index % len(_FORMS)]), "direction": "out", "text": f"row {index}",
             **({} if index % 37 == 0 else {"chat_id": -42 if index % 41 == 0 else 2 if index % 5 == 0 else 1})}
            for index in range(count)]


def _in(period, entries):
    after, before = parse_deadline_ts(period["from"]), parse_deadline_ts(period["to"])
    return [entry for entry in entries
            if (moment := parse_deadline_ts(entry[1].get("ts"))) is not None and after <= moment <= before]


def test_a_late_period_reads_main_stamps_in_stored_order(tmp_path, decodes, stamp_lookups):
    """#3742: Main's dense walk does not look up each stamp individually. Rows stored late with stamps inside the
    period keep their stored order; every stamp form uses the same parser, and only selected bodies are decoded."""
    late = [{"ts": _stamp(1160 + index % 3, "+03:00"), "chat_id": 1, "direction": "in", "text": f"late {index}"}
            for index in range(12)]
    _dialogue.seed(tmp_path, live={"chat": [*_long_main(1200), *late]})
    _dialogue.import_all(tmp_path)
    whole = _whole(tmp_path, 1)
    for period, least in (({"from": _stamp(1140), "to": _stamp(1180)}, 40),  # a chat-less row at 1147, A2A at 1148
                          ({"from": _stamp(1160, "+03:00"), "to": _stamp(1160, "naive")}, 5)):
        expected = _in(period, whole)
        stamp_lookups.clear()
        decodes.clear()
        assert list(cc.iter_room_rows(tmp_path, "1", period=period)) == expected and len(expected) >= least, period
        assert len(decodes) == len(expected) and not stamp_lookups, period


def test_a_period_whose_rows_come_early_answers_its_first_row_from_few_bodies(tmp_path, monkeypatch, decodes):
    """The first body page does not wait for the full scalar walk or decode that scalar page's worth of bodies."""
    _dialogue.seed(tmp_path, live={"chat": _long_main(1200)})
    _dialogue.import_all(tmp_path)
    period = {"from": _stamp(150), "to": _stamp(1300)}
    expected = _in(period, _whole(tmp_path, 1))
    decodes.clear()
    statements = _stamp_statements(monkeypatch)
    reader = cc.iter_room_rows(tmp_path, "1", period=period)
    assert next(reader) == expected[0]
    assert len(decodes) <= cc._FIRST_ROWS and statements == [cc._ORDERED_STAMPS]
    assert [expected[0], *reader] == expected


@pytest.mark.parametrize("in_period", [40, 224], ids=["sparse", "dense"])
def test_a_task_period_answers_its_first_row_without_buffering_later_bodies(
    tmp_path, monkeypatch, decodes, in_period,
):
    rows = [{"ts": _stamp(i if i < in_period else i + 1000), "chat_id": 1,
             "direction": "out", "text": f"work {i}", "task_id": "fixture"} for i in range(450)]
    _dialogue.seed(tmp_path, live={"chat": rows})
    _dialogue.import_all(tmp_path)
    period = {"from": _stamp(0), "to": _stamp(in_period - 1)}
    expected = _in(period, _whole(tmp_path, 1))
    assert len(expected) == in_period
    decodes.clear()
    statements = _stamp_statements(monkeypatch)
    reader = cc.iter_room_rows(tmp_path, "1", period=period, task_ids=["fixture"])
    assert next(reader) == expected[0]
    assert len(decodes) == cc._FIRST_ROWS and statements == [cc._STAMPS]
    assert [expected[0], *reader] == expected


def test_a_projects_period_looks_up_each_candidate_only_once(tmp_path, decodes, stamp_lookups):
    """A Project's own rows carry its task, so its lineage keys name them again. The sparse probe union reads each
    candidate stamp once and still includes the lineage rows written in a different room."""
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "long-room")
    room = int(project["chat_id"])
    opening = {"ts": _stamp(0), "chat_id": 1, "direction": "in", "text": "an opening", "client_message_id": "opening"}
    own = [{"ts": _stamp(index, _FORMS[index % 4]), "chat_id": room, "direction": "out", "text": f"work {index}",
            "task_id": "t-keep"} for index in range(1, 900)]
    elsewhere = [{"ts": _stamp(index), "chat_id": 1, "direction": "out", "text": f"told Main {index}",
                  "task_id": "t-keep"} for index in range(880, 900)]
    _dialogue.seed(tmp_path, live={"chat": [opening, *own, *elsewhere]})
    _dialogue.import_all(tmp_path)
    _bindings(tmp_path, project, {"t-keep": _owner_ref(opening)})
    period = {"from": _stamp(870), "to": _stamp(899)}
    expected = _in(period, _whole(tmp_path, room))
    stamp_lookups.clear()
    decodes.clear()
    assert list(cc.iter_room_rows(tmp_path, str(room), period=period)) == expected and len(expected) >= 20
    assert len(decodes) <= len(expected) + len(elsewhere)
    assert len(stamp_lookups) == len(set(stamp_lookups)) == len(own) + len(elsewhere)


def _stamp_statements(monkeypatch, fail_at=None, error=None):
    statements, transaction = [], ds.transaction

    class Connection:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, sql, params=()):
            if sql in (cc._STAMPS, cc._ORDERED_STAMPS):
                statements.append(sql)
                if len(statements) == fail_at:
                    raise error
            return self.conn.execute(sql, params)

        def __getattr__(self, name):
            return getattr(self.conn, name)

    @contextlib.contextmanager
    def recording(*args, **kwargs):
        with transaction(*args, **kwargs) as conn:
            yield Connection(conn)

    monkeypatch.setattr(ds, "transaction", recording)
    return statements


@pytest.mark.parametrize(("room", "task_id"), [(1, ""), (501, ""), (1, "fixture")])
def test_a_period_keeps_both_captured_rows_before_a_stamp_failure(tmp_path, monkeypatch, room, task_id):
    """A sparse page of matches is enough for a small reply; a longer read still observes the same typed failure."""
    rows = [{"chat_id": room, "ts": _stamp(index + 1 if index not in (0, 1, 220) else 0),
             "direction": "out", "task_id": "fixture", "text": f"message {index} " + "a" * 600}
            for index in range(230)]
    _dialogue.seed(tmp_path, live={"chat": rows})
    _dialogue.import_all(tmp_path)
    period = {"from": _stamp(0), "to": _stamp(0)}
    bounds = {"period": period, "task_id": task_id}
    expected = _in(period, _whole(tmp_path, room))
    assert len(expected) == 3
    page = chronicle._read_rows(tmp_path, str(room), bounds, 0, 1000)
    assert "message 0 " in page and f"next: from={cc.format_address(expected[1][0])}" in page
    error = ds.StoreBusy("fixture contention on the second stamp page")
    with monkeypatch.context() as patch:
        statements = _stamp_statements(patch, fail_at=2, error=error)
        reader = cc.iter_room_rows(tmp_path, str(room), period=period, task_ids=[task_id] if task_id else None)
        assert [next(reader), next(reader)] == expected[:2]
        with pytest.raises(ds.StoreBusy) as raised:
            next(reader)
        assert raised.value is error and len(statements) == 2
    with monkeypatch.context() as patch:
        _stamp_statements(patch, fail_at=2, error=error)
        assert chronicle._read_rows(tmp_path, str(room), bounds, 0, 1000) == page
    with monkeypatch.context() as patch:
        _stamp_statements(patch, fail_at=2, error=error)
        with pytest.raises(ds.StoreBusy) as raised:
            chronicle._read_rows(tmp_path, str(room), bounds, 0, 20_000)
        assert raised.value is error


def test_a_period_in_main_with_many_small_chats_uses_bounded_scalar_pages(tmp_path, monkeypatch, decodes):
    rows = [{"chat_id": chat, "ts": _stamp(chat % 20), "direction": "out", "text": f"ordinary {chat}"}
            for chat in range(1, 1102)]
    rows += [{"ts": _stamp(0, "+03:00"), "direction": "in", "text": "old stamp, stored last"}]
    _dialogue.seed(tmp_path, live={"chat": rows})
    _dialogue.import_all(tmp_path)
    period = {"from": _stamp(0), "to": _stamp(0)}
    expected = _in(period, _whole(tmp_path, 1))
    assert len(expected) > 50 and expected[-1][1]["text"] == "old stamp, stored last"
    statements = _stamp_statements(monkeypatch)
    decodes.clear()
    assert list(cc.iter_room_rows(tmp_path, "1", period=period)) == expected
    assert statements == [cc._ORDERED_STAMPS] * (len(rows) // cc._PROBES + 1)
    assert len(decodes) == len(expected)


def test_a_period_in_mixed_main_probes_only_the_projects_in_each_page(tmp_path, monkeypatch, decodes):
    from ouroboros import projects_registry

    _dialogue.confirm_first_use(tmp_path)
    projects = [{"id": f"fixture-{i}", "chat_id": 100_000 + i} for i in range(1100)]
    monkeypatch.setattr(projects_registry, "list_reserved_projects", lambda *_args, **_kwargs: projects)
    rows = []
    for i in range(5 * len(projects)):
        chat = 1 if i % 5 < 3 else projects[i // 5]["chat_id"]
        row = {"chat_id": chat, "ts": _stamp(i), "direction": "out", "text": f"row {i}"}
        if i % 25 == 3:
            row.update(direction="in", source="skill:telegram", client_message_id=f"tg:{chat}:{i}")
        rows.append(row)
    rows[5420].pop("chat_id")
    rows[5421]["chat_id"] = -42
    rows[5424]["logical_room_chat_id"] = 1  # a room:1 appearance without a Telegram key
    _dialogue.seed(tmp_path, live={"chat": rows})
    _dialogue.import_all(tmp_path)
    upper = ds.stream_end(tmp_path, "chat")
    chat = projects[-1]["chat_id"]
    outside = ds.append(tmp_path, "chat", {
        "chat_id": chat, "ts": _stamp(len(rows)), "direction": "in", "source": "skill:telegram",
        "client_message_id": f"tg:{chat}:last", "text": "outside the captured end",
    })
    period = {"from": _stamp(5420), "to": _stamp(len(rows))}
    expected = _in(period, _whole(tmp_path, 1))
    assert outside.seq == upper and expected[-1][1]["text"] == "outside the captured end"
    expected = expected[:-1]
    assert [row["text"] for _, row, _ in expected[:5]] == [
        "row 5420", "row 5422", "row 5424", "row 5425", "row 5426",
    ]
    assert "row 5428" in [row["text"] for _, row, _ in expected]  # a Telegram bridge in a reserved chat

    bridge_keys, probe = [], ds._probe_seqs

    def record(conn, stream, keys, **bounds):
        keys = tuple(keys)
        bridge_keys.append(sum(column == "telegram_inbound_chat" for column, _ in keys))
        return probe(conn, stream, keys, **bounds)

    monkeypatch.setattr(ds, "_probe_seqs", record)
    statements = _stamp_statements(monkeypatch)
    decodes.clear()
    assert list(cc.iter_room_rows(tmp_path, "1", period=period, upper=upper)) == expected
    pages = (len(rows) + cc._PROBES - 1) // cc._PROBES
    assert statements == [cc._ORDERED_STAMPS] * pages
    # Each reserved chat has one contiguous run, and at most one run straddles a page boundary.
    assert len(bridge_keys) <= pages and sum(bridge_keys) <= len(projects) + pages - 1
    assert len(decodes) == len(expected)


def test_a_period_in_sparse_main_keeps_bridged_rows_without_walking_project_history(tmp_path, monkeypatch, decodes):
    from ouroboros.projects_registry import create_project

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "busy-project")
    chat = int(project["chat_id"])
    rows = [{"chat_id": chat, "ts": _stamp(0), "direction": "out", "text": f"project only {index}"}
            for index in range(1200)]
    bridge = {"chat_id": chat, "ts": _stamp(0), "direction": "in", "source": "skill:telegram",
              "client_message_id": f"tg:{chat}:1", "text": "bridge in a Project chat"}
    main = {"chat_id": 1, "ts": _stamp(0), "direction": "out", "text": "ordinary Main row"}
    _dialogue.seed(tmp_path, live={"chat": [*rows[:10], bridge, *rows[10:], main]})
    _dialogue.import_all(tmp_path)
    period = {"from": _stamp(0), "to": _stamp(0)}
    expected = _in(period, _whole(tmp_path, 1))
    assert [row["text"] for _, row, _ in expected] == [bridge["text"], main["text"]]
    statements = _stamp_statements(monkeypatch)
    decodes.clear()
    assert list(cc.iter_room_rows(tmp_path, "1", period=period)) == expected
    assert statements == [cc._ORDERED_STAMPS, cc._STAMPS] and len(decodes) == 2


@pytest.mark.parametrize("dense_suffix", [False, True], ids=["sparse-throughout", "sparse-then-dense"])
def test_a_period_resamples_main_after_each_full_indexed_page(tmp_path, monkeypatch, dense_suffix):
    from types import SimpleNamespace
    from ouroboros import projects_registry

    size = 8
    projects = [{"id": f"fixture-{i}", "chat_id": 100_000 + i} for i in range(32)]
    _dialogue.confirm_first_use(tmp_path)
    monkeypatch.setattr(projects_registry, "list_reserved_projects", lambda *_a, **_k: projects)
    monkeypatch.setattr(cc, "_PROBES", size)
    rows = [{"chat_id": projects[0]["chat_id"], "ts": _stamp(0), "direction": "out", "text": f"prefix {i}"}
            for i in range(size)]
    for i in range(5 * size if dense_suffix else 18 * 2 * size):
        chat = projects[i % len(projects)]["chat_id"]
        own = i % 4 < 3 if dense_suffix else i % (2 * size) == 2 * size - 1
        row = {"chat_id": 1 if own else chat, "ts": _stamp(0), "direction": "out", "text": f"suffix {i}"}
        if dense_suffix and i % size == 3:
            row.update(direction="in", source="skill:telegram", client_message_id=f"tg:{chat}:{i}")
        elif dense_suffix and i % size == 7:
            row["logical_room_chat_id"] = 1
        rows.append(row)
    _dialogue.seed(tmp_path, live={"chat": rows})
    _dialogue.import_all(tmp_path)
    expected = _whole(tmp_path, 1)
    assert len(expected) == (5 * size if dense_suffix else 18)

    bridge_counts, probe, transaction = [], ds._probe_seqs, ds.transaction
    active = 0

    @contextlib.contextmanager
    def leases(*args, **kwargs):
        nonlocal active
        with transaction(*args, **kwargs) as conn:
            active += 1
            try:
                yield conn
            finally:
                active -= 1

    def load(raw):
        page = json.loads(raw)
        if isinstance(page, list) and page and isinstance(page[0], list) and len(page[0]) == 3:
            assert active == 0, "ordered stamp page decoded under the dialogue lease"
            page.reverse()  # the aggregate's element order is not the reader's contract
        return page

    def record(conn, stream, keys, **bounds):
        keys = tuple(keys)
        bridge_counts.append(sum(column == "telegram_inbound_chat" for column, _ in keys))
        return probe(conn, stream, keys, **bounds)

    monkeypatch.setattr(ds, "transaction", leases)
    monkeypatch.setattr(ds, "_probe_seqs", record)
    monkeypatch.setattr(cc, "json", SimpleNamespace(loads=load, dumps=json.dumps))
    statements = _stamp_statements(monkeypatch)
    assert list(cc.iter_room_rows(tmp_path, "1", period={"from": _stamp(0), "to": _stamp(0)})) == expected
    ordered, indexed = cc._ORDERED_STAMPS, cc._STAMPS
    if dense_suffix:
        assert statements[:3] == [ordered, indexed, ordered] and statements.count(indexed) == 1
        assert bridge_counts.count(len(projects)) == 1
        assert all(count <= size for count in bridge_counts if count != len(projects))
    else:
        assert statements == [ordered, indexed] * 3


def test_a_rooms_end_behind_another_rooms_rows_takes_few_reads(tmp_path, monkeypatch, decodes):
    rows = [{"ts": "2026-11-29T00:00:00Z", "chat_id": 1, "direction": "out", "text": "Main speaks"}]
    rows += [{"ts": f"2026-11-29T01:{index // 60:02d}:{index % 60:02d}Z", "chat_id": (1 << 40) + 7, "direction": "in",
              "type": "place_arrival", "source": "presence:telegram", "text": f"arrival {index}"} for index in range(256)]
    _dialogue.seed(tmp_path, live={"chat": rows})
    _dialogue.import_all(tmp_path)
    leases, real = [], ds.transaction
    monkeypatch.setattr(ds, "transaction", lambda *args, **kwargs: leases.append(1) or real(*args, **kwargs))

    def read():
        leases.clear()
        decodes.clear()
        return cc.last_room_position(tmp_path, "1"), len(decodes)

    position, bodies = read()
    assert position == 0 and bodies <= 257 and len(leases) <= 20  # every arrival refused at most once, batches doubling
    _say(tmp_path, 9, "Main again")
    assert read() == (257, 1) and len(leases) <= 10  # its newest row alone
