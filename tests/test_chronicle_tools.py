"""The memory tools: chronicle_write, memory_read, memory_mark.

chronicle_write: a page names a range or a set of tasks and the host publishes
the exact row set, stamped and with checked quotes; a stale room head is refused
with ids, never text. memory_read: text with one header line per record or row,
every mode bounded by ``tool_result_limit("memory_read")`` with its continuation
named on the second line, and nothing written to disk once the chronicle is
active. memory_mark: one target, an exact quote, view and release. Each tool's
first call activates the chronicle (the one legacy import); later calls take the
fast path. No test calls a model or the network.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import pathlib
import re

import pytest

from ouroboros import chat_chain, chronicle_store, dialogue_store, memory_view as mv
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_fold_receipt import ACTING, CLOSE, UNMARKED
from ouroboros.tool_capabilities import tool_result_limit
from ouroboros.tools import chronicle_coverage as coverage
from ouroboros.tools.chronicle import (
    _chronicle_write, _memory_mark, _memory_read, _quote_resolver, check_quotes, host_stamp, page_covers,
)
from ouroboros.tools.registry import ToolContext
from tests import _dialogue as dialogue_test
from tests._chronicle_busy import WRITER, _Pauses, _leave_index_behind, _work
from tests._chronicle_pages import read_everything
from tests._store_shared import result_exists, seed_result

REPO = pathlib.Path(__file__).resolve().parents[1]
LIMIT = tool_result_limit("memory_read")
LEGACY = {"kind": "legacy_helper", "writer": "old_consolidator", "attribution": "retelling by Light, not lived"}
LIGHT = {"kind": "helper", "route": "configured-light"}


def ctx_for(root: pathlib.Path, task_id: str = "root0001", **fields) -> ToolContext:
    fields.setdefault("current_chat_id", 1)
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id=task_id, **fields)
    # These tests' subject is not the read floor (tests/test_chronicle_telling.py owns it): their integrating mind
    # read what it writes over. A delegated focus keeps its real, empty record: its floor is tested here.
    delegated = (fields.get("task_metadata") or {}).get("delegation_role") == "subagent"
    return ctx if delegated else read_everything(ctx)


def ts(n: int) -> str:
    return f"2026-10-01T{n // 3600 % 24:02d}:{n // 60 % 60:02d}:{n % 60:02d}+00:00"


def chat(root: pathlib.Path, rows) -> list:
    """Rows the dialogue writers would have stored: the canonical store, in chain order."""
    for row in rows:
        dialogue_store.append(root, "chat", row)
    return list(rows)


def chat_bulk(root: pathlib.Path, rows) -> list:
    """The same canonical rows for a root that holds no dialogue yet, stored in one pass: their
    chain file cut over by the explicit import. ``chat`` commits a synchronous transaction per row;
    10 002 of them outlasted the 300-s test bound on a Windows runner, whose timeout then ended the
    whole xdist worker."""
    assert not dialogue_store.present(root)
    dialogue_test.seed(root, live={"chat": rows})
    dialogue_test.import_all(root)
    return list(rows)


def addr(row) -> str:
    return chat_chain.format_address(chat_chain.row_address(row))


def sha(row) -> str:
    return chat_chain.source_row_id(row)


def write(ctx, **args) -> dict:
    return json.loads(_chronicle_write(ctx, **args))


def one(row) -> dict:
    """A page's covers over one row, named as told when it is my human's: otherwise it stays open."""
    return {"covers": {"from": addr(row), "to": addr(row)}, "told": [addr(row)] if row["direction"] == "in" else None}


def snapshot(root: pathlib.Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def second_line(text: str) -> str:
    return text.split("\n", 2)[1]


# --- chronicle_write: pages ---------------------------------------------------------------------

def project_chat(root: pathlib.Path, name: str) -> int:
    from ouroboros.projects_registry import create_project

    return int(create_project(root, name)["chat_id"])


def test_range_page_publishes_its_room_rows_as_a_set_with_stamp_and_source_facts(tmp_path):
    side = project_chat(tmp_path, "side-room")
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Please check the build", "client_message_id": "m1"},
        {"chat_id": side, "direction": "in", "ts": ts(2), "text": "another room"},
        {"chat_id": 1, "direction": "out", "ts": ts(3), "task_id": "taskA001", "text": "The build is red."},
        {"chat_id": 1, "direction": "system", "ts": ts(4), "type": "task_summary", "task_id": "taskA001",
         "summary_kind": "terminal_root_projection", "status": "failed", "outcome": "Failed",
         "outcome_phase": "error", "reason_detail": "Reviewers rejected it.", "text": "Failed. Root task taskA001.",
         "result_ref": {"kind": "task_result", "task_id": "taskA001", "reader": "get_task_result"}},
    ])
    from ouroboros.task_results import write_task_result

    # No row carries lineage yet, so the epoch is the chain end: my final is mine by its task result.
    write_task_result(tmp_path, "taskA001", "failed", result="The build is red.")
    ctx = ctx_for(tmp_path)
    reply = write(ctx, kind="page", text="I found the build red; the reviewers rejected my fix.",
                  covers={"from": addr(rows[0]), "to": addr(rows[3])}, told=[addr(rows[0])])
    assert reply["ok"] and reply["reason"] == "saved" and reply["kind"] == "page" and reply["room_id"] == "1"
    assert reply["sequence"] == reply["room_head"] and reply["rows"] == 3
    assert reply["first"] == addr(rows[0]) and reply["last"] == addr(rows[3])
    assert reply["coverage_facts"]["by_author"] == {"host": 1, "human": 1, "ouroboros": 1}
    assert reply["stamp"] == {"failed": 1}
    page = ChronicleStore(tmp_path).get(reply["node_id"])
    # The other room's row between the bounds is not this room's and is not sealed.
    assert page["covers"]["rows"] == [sha(rows[0]), sha(rows[2]), sha(rows[3])]
    assert page["covers"]["mode"] == "range" and page["covers"]["stream_span"] == [0, 3]
    assert page["covers"]["task_ids"] == ["taskA001"]
    assert page["host_stamp"]["tasks"] == [{
        "task_id": "taskA001", "status": "failed", "outcome": "Failed", "outcome_phase": "error",
        "source": "terminal_root_projection", "review_verdict": "Reviewers rejected it.",
        "result_ref": {"kind": "task_result", "task_id": "taskA001", "reader": "get_task_result"},
        "source_address": addr(rows[3])}]
    assert page["author"]["kind"] == "mind" and page["author"]["focus"]["role"] == "root"
    assert page["author"]["task_id"] == "root0001"
    assert ChronicleStore(tmp_path).sealed_row_refs(str(side)) == set()


def test_task_page_takes_task_rows_and_bound_owner_words_and_leaves_an_interleaved_task_open(tmp_path):
    ask_a = {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Fix the login", "client_message_id": "mA"}
    ask_b = {"chat_id": 1, "direction": "in", "ts": ts(2), "text": "Draft the release note", "client_message_id": "mB"}
    unbound = {"chat_id": 1, "direction": "in", "ts": ts(3), "text": "ok thanks", "client_message_id": "mC"}
    origin = {"chat_id": 1, "client_message_id": "mA", "ts": ts(1),
              "text_sha256": hashlib.sha256(b"Fix the login").hexdigest()}
    rows = chat(tmp_path, [
        ask_a, ask_b, unbound,
        {"chat_id": 1, "direction": "out", "ts": ts(4), "task_id": "taskA001", "text": "Login fixed.",
         "origin_message_ref": origin},
        {"chat_id": 1, "direction": "out", "ts": ts(5), "task_id": "taskB001", "text": "Release note drafted."},
        {"chat_id": 1, "direction": "out", "ts": ts(6), "task_id": "kidA0001", "root_task_id": "taskA001",
         "parent_task_id": "taskA001", "subagent_task_id": "kidA0001", "text": "Child report."},
    ])
    annotations = tmp_path / "logs" / "chat_annotations.jsonl"
    annotations.parent.mkdir(parents=True, exist_ok=True)
    annotations.write_text(json.dumps({"ts": ts(2), "type": "chat_annotation", "client_message_id": "mB",
                                       "action": "promote_chat_to_task", "target": "taskB001",
                                       "status": "scheduled"}) + "\n", encoding="utf-8")
    from ouroboros.task_results import write_task_result

    # The first tool call activates the chronicle, and its lineage epoch is this chain's
    # first child row: the root's earlier final is attributed by its recorded task result.
    write_task_result(tmp_path, "taskA001", "completed", result="Login fixed.")
    ctx = ctx_for(tmp_path)
    covered = page_covers(tmp_path, "1", task_ids=["taskA001"])
    assert [row for _address, row in covered["rows"]] == [rows[0], rows[3], rows[5]]
    first = write(ctx, kind="page", text="I fixed the login; my child reported.", covers={"task_ids": ["taskA001"]},
                  told=[addr(ask_a)])
    assert first["ok"] and first["rows"] == 3
    assert first["coverage_facts"]["by_author"] == {"child": 1, "human": 1, "ouroboros": 1}
    # The interleaved task's page passes: its rows were never sealed by the first page.
    second = write(ctx, kind="page", text="I drafted the release note.", covers={"task_ids": ["taskB001"]}, told=[addr(ask_b)])
    assert second["ok"] and second["rows"] == 2  # promote annotation binds the owner's words
    # A page's receipt: what it covers by room and the works among its rows, its own words beside its rows' own words.
    assert second["effect"] == "\n".join(["this page covers rows by room: 1 (2); 0 notes; 1 work among its rows",
                                          "the page's own words: 8 tokens; its 2 rows' own words: 12 tokens",
                                          "my human's messages: 0 quoted whole, 1 named as told",
                                          UNMARKED, CLOSE])  # written outside a sealed request: no lead mark
    sealed = ChronicleStore(tmp_path).sealed_row_refs("1")
    assert sha(unbound) not in sealed and sha(ask_a) in sealed and sha(ask_b) in sealed
    # A range over rows the task pages hold is refused with their ids, never their text.
    again = json.loads(_chronicle_write(ctx, kind="page", text="dup", covers={"from": addr(rows[0]), "to": addr(rows[1])},
                                        told=[addr(ask_a), addr(ask_b)]))
    assert again["ok"] is False and again["reason"] == "already_sealed"
    assert again["conflict_ids"] == [first["node_id"], second["node_id"]]
    assert "login" not in json.dumps(again).lower()


@pytest.mark.parametrize("carrier", ["receipt", "partial-ref"])
def test_task_page_keeps_legacy_zero_stamp_owner_in_its_room(tmp_path, carrier):
    from ouroboros.chat_annotations import addressed_chat_annotations, append_chat_annotation
    from ouroboros.project_dialogue import build_owner_message_ref

    dialogue_test.confirm_first_use(tmp_path)
    side = project_chat(tmp_path, "foreign")
    task = "taskA001"
    owners = [
        {"chat_id": room, "direction": "in", "ts": 0, "text": "Legacy owner words",
         "client_message_id": message}
        for room, message in ((1, "old-main"), (side, "old-side"))
    ]
    steps = [{"chat_id": 1, "direction": "out", "ts": ts(i), "task_id": task, "text": f"Step {i}"}
             for i in (1, 2)]
    if carrier == "partial-ref":
        for step, owner in zip(steps, owners):
            step["origin_message_ref"] = build_owner_message_ref(
                chat_id=owner["chat_id"], client_message_id=owner["client_message_id"], ts="", text=owner["text"])
    chat_bulk(tmp_path, [*owners, *steps])
    assert addr(owners[0]).startswith("row:1@#")
    assert dialogue_store.facts(owners[0])["ts"] == "0"
    if carrier == "receipt":
        for owner in owners:
            assert append_chat_annotation(tmp_path, owner["client_message_id"], action="promote_chat_to_task",
                                          target=task, status="scheduled", source_chat_id=owner["chat_id"])
        assert {key[2] for key in addressed_chat_annotations(tmp_path)} == set(map(addr, owners))

    whole = list(chat_chain.iter_room_rows(tmp_path, "1"))
    expected = [sha(owners[0]), *map(sha, steps)]
    assert [a["row_sha256"] for a, _row, _pos in whole] == expected
    picked = page_covers(tmp_path, "1", task_ids=[task])
    assert picked["rows"] == [(a, row) for a, row, _pos in whole]
    assert picked["covers"]["stream_span"] == [whole[0][2], whole[-1][2]]
    page = write(ctx_for(tmp_path), kind="page", text="The task's original words and steps.",
                 covers={"task_ids": [task]}, told=[addr(owners[0])])
    assert page["ok"], page
    assert ChronicleStore(tmp_path).get(page["node_id"])["covers"]["rows"] == expected


def test_a_task_page_after_a_sweep_takes_its_rows_still_open_and_a_sealed_task_is_refused_by_its_page(tmp_path):
    """Main's own rows sealed up to an address (``{to}``) before a task wrote its page: the page takes the task's
    rows still open instead of failing whole; a task whose rows are all sealed is refused naming the sealing page."""
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Start the audit", "client_message_id": "m1"},
        {"chat_id": 1, "direction": "out", "ts": ts(2), "task_id": "taskA001", "text": "Audit started."},
        {"chat_id": 1, "direction": "out", "ts": ts(3), "task_id": "taskB001", "text": "Other work done."},
        {"chat_id": 1, "direction": "out", "ts": ts(4), "task_id": "taskA001", "text": "Audit finished."},
    ])
    ctx, store = ctx_for(tmp_path), ChronicleStore(tmp_path)
    store.ensure_activated()
    sweep = write(ctx, kind="page", text="The morning so far.", covers={"to": addr(rows[2])}, told=[addr(rows[0])])
    assert sweep["ok"] and sweep["rows"] == 3
    late = write(ctx, kind="page", text="I finished the audit.", covers={"task_ids": ["taskA001"]})
    assert late["ok"] and late["rows"] == 1 and store.get(late["node_id"])["covers"]["rows"] == [sha(rows[3])]
    assert store.get(late["node_id"])["covers"]["mode"] == "tasks"
    sealed = json.loads(_chronicle_write(ctx, kind="page", text="again", covers={"task_ids": ["taskB001"]}))
    assert sealed["ok"] is False and sealed["reason"] == "already_sealed" and sealed["conflict_ids"] == [sweep["node_id"]]


def test_stale_expected_sequence_returns_the_head_and_ids_without_text_and_a_current_one_saves(tmp_path):
    rows = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(n), "text": f"owner words {n}"}
                           for n in range(1, 5)])
    ctx = ctx_for(tmp_path)
    head = int(re.match(r"room 1; head (\d+)", _memory_read(ctx)).group(1))
    assert head == 0
    other = write(ctx, kind="note", text="SECRET-NOTE-TEXT for my future self")
    assert other["ok"] and other["room_head"] == other["sequence"]
    stale = json.loads(_chronicle_write(ctx, kind="page", text="based on an old head",
                                        covers={"from": addr(rows[0]), "to": addr(rows[1])},
                                        told=[addr(rows[0]), addr(rows[1])], expected_sequence=head))
    assert stale["ok"] is False and stale["reason"] == "revision_conflict"
    assert stale["current_head"] == other["sequence"] and stale["conflict_ids"] == [other["node_id"]]
    assert "SECRET-NOTE-TEXT" not in json.dumps(stale)
    assert ChronicleStore(tmp_path).records("1", kinds=["page"]) == []
    fresh = write(ctx, kind="page", text="based on the current head",
                  covers={"from": addr(rows[0]), "to": addr(rows[1])}, told=[addr(rows[0]), addr(rows[1])],
                  expected_sequence=other["sequence"])
    assert fresh["ok"] and fresh["sequence"] == fresh["room_head"] > other["sequence"]
    # Without expected_sequence a page of another arc is not held back by the head.
    free = write(ctx, kind="page", text="another arc", covers={"from": addr(rows[2]), "to": addr(rows[3])},
                 told=[addr(rows[2]), addr(rows[3])])
    assert free["ok"]


def test_a_quote_of_a_bold_row_holds_without_the_markers_and_a_changed_word_does_not(tmp_path):
    """On the real resolver (the one the Light helper's draft is checked with): the row's words
    copied without its ``**`` pass, with them too; a changed word is refused."""
    rows = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(1),
                            "text": "Merge it, **but not** before the red checks are green."}])
    owner = {"address": addr(rows[0]), "speaker": "human"}
    for text in ("Merge it, but not before", "Merge it, **but not** before", "red checks are green."):
        assert check_quotes(tmp_path, [{**owner, "text": text}]) == (True, None), text
    for text in ("Merge it, but now before", "Merge it but not before", "before the green checks"):
        assert check_quotes(tmp_path, [{**owner, "text": text}]) == (False, 0), text


def test_forged_quote_is_refused_and_an_exact_quote_by_its_speaker_passes(tmp_path):
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Ship it only after the tests pass."},
        {"chat_id": 1, "direction": "out", "ts": ts(2), "task_id": "taskA001", "text": "I will run them first."},
    ])
    ctx = ctx_for(tmp_path)
    covers = {"from": addr(rows[0]), "to": addr(rows[1])}
    owner = {"address": addr(rows[0]), "text": "only after the tests pass", "speaker": "human"}
    for forged in ({**owner, "speaker": "ouroboros"}, {**owner, "text": "ship it now"},
                   {**owner, "address": addr(rows[1])}):
        refused = json.loads(_chronicle_write(ctx, kind="page", text="t", covers=covers, quotes=[forged]))
        assert refused["ok"] is False and refused["reason"] == "quote_mismatch"
        assert check_quotes(tmp_path, [owner, forged]) == (False, 1)
    assert ChronicleStore(tmp_path).records("1", kinds=["page"]) == []
    mine = {"address": addr(rows[1]), "text": "I will run them first.", "speaker": "ouroboros"}
    # No row carries lineage, so my reply precedes the epoch: without a task result it is not mine.
    assert check_quotes(tmp_path, [owner, mine]) == (False, 1)
    assert check_quotes(tmp_path, [owner, {**mine, "speaker": "unattributed"}]) == (True, None)
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "taskA001", "completed", result="Tests first.")
    assert check_quotes(tmp_path, [owner, mine]) == (True, None)
    saved = write(ctx, kind="page", text="The owner set a condition; I promised to test first.", covers=covers,
                  quotes=[owner, mine])
    assert saved["ok"]
    assert ChronicleStore(tmp_path).get(saved["node_id"])["quotes"] == [owner, mine]
    # A page without quotes is published as well: the host inserts no words itself.
    assert write(ctx, kind="note", text="n")["ok"]


def test_note_is_written_and_a_later_page_of_its_task_covers_it_once(tmp_path):
    rows = chat(tmp_path, [{"chat_id": 1, "direction": "out", "ts": ts(n), "task_id": "root0001",
                            "text": f"step {n}"} for n in range(1, 5)])
    ctx = ctx_for(tmp_path)
    note = write(ctx, kind="note", text="Open thread: the owner still owes a decision on pricing.")
    assert note["ok"] and note["kind"] == "note"
    stored = ChronicleStore(tmp_path).get(note["node_id"])
    assert stored["task_id"] == "root0001" and stored["room_id"] == "1" and stored["author"]["kind"] == "mind"
    first = write(ctx, kind="page", text="first arc", covers={"from": addr(rows[0]), "to": addr(rows[1])})
    assert first["notes"] == 1
    assert f"note:{note['node_id']}" in ChronicleStore(tmp_path).sealed_row_refs("1")
    # The same task's later arc does not take the already sealed note again.
    later = write(ctx, kind="page", text="second arc", covers={"from": addr(rows[2]), "to": addr(rows[3])})
    assert later["ok"] and later["notes"] == 0


def test_a_page_up_to_an_address_seals_exactly_the_rooms_open_rows_to_it(tmp_path):
    """``covers: {to}`` alone takes the rows the view counts as open (``memory_inventory.open_room_rows``: after
    the legacy frontier, outside what pages already seal) up to the address inclusive. The old-memory era before
    the frontier (positions 0-9 here) stays out though the mind never named a ``from``; a row that came after the
    address stays open; rows an earlier page sealed are left out, not refused; an empty selection publishes
    nothing. ``{from, to}`` and ``{task_ids}`` behave as before, ``already_sealed`` included."""
    from ouroboros import memory_inventory as mi
    from ouroboros.chronicle_import import legacy_frontier
    from tests import _memory_inventory_shared as shared

    shared.world(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path)
    assert legacy_frontier(store)["pos"] == 10
    at = {pos: chat_chain.format_address(address) for address, _row, pos in chat_chain.iter_rows(tmp_path)}
    shas = {pos: address["row_sha256"] for address, _row, pos in chat_chain.iter_rows(tmp_path)}
    open_main = lambda: [pos for _address, _meta, pos in mi.open_room_rows(tmp_path, "1")]  # noqa: E731
    assert open_main() == [10, 11, 12, 15, 16, 18, 19]  # the transport's row 15 is Main's too; 17 is the hidden chat's
    first = write(ctx, kind="page", text="The morning began.", covers={"to": at[12]}, told=[at[11]])
    assert first["ok"] and first["rows"] == 3 and (first["first"], first["last"]) == (at[10], at[12])
    page = store.get(first["node_id"])
    assert page["covers"]["rows"] == [shas[10], shas[11], shas[12]]  # not 0, 1 or 5 of the era before the frontier
    assert page["covers"]["mode"] == "open_to" and page["covers"]["request"] == {"to": at[12]}
    assert page["covers"]["stream_span"] == [10, 12] and open_main() == [15, 16, 18, 19]
    # A row arrives after the address the mind read to, and a task's page seals row 15 meanwhile: the next
    # "up to here" leaves the late row open and skips the sealed one instead of refusing.
    at[20] = addr(chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": "2026-09-03T00:10:00+00:00",
                                   "text": "and later", "client_message_id": "m-late"}])[0])
    by_task = write(ctx, kind="page", text="What I sent the transport.", covers={"task_ids": ["t3"]})
    tasks = store.get(by_task["node_id"])["covers"]
    assert by_task["ok"] and (tasks["rows"], tasks["mode"]) == ([shas[15]], "tasks") and open_main() == [16, 18, 19, 20]
    second = write(ctx, kind="page", text="The rest of the morning.", covers={"to": at[19]}, told=[at[19]])
    assert second["ok"] and second["rows"] == 3 and (second["first"], second["last"]) == (at[16], at[19])
    assert store.get(second["node_id"])["covers"]["rows"] == [shas[16], shas[18], shas[19]] and open_main() == [20]
    # Nothing open up to an address already sealed: no page, and the head does not move.
    empty = _chronicle_write(ctx, kind="page", text="nothing", covers={"to": at[12]})
    assert "TOOL_ARG_ERROR" in empty and "covers resolve to no open row of room 1" in empty
    assert store.room_head("1") == store.get(second["node_id"])["sequence"]
    # {from, to} still seals the named range and refuses what a page already holds; both forms at once are refused.
    again = write(ctx, kind="page", text="dup", covers={"from": at[15], "to": at[16]})
    assert again["ok"] is False and again["reason"] == "already_sealed"
    late = write(ctx, kind="page", text="the late word", covers={"from": at[20], "to": at[20]}, told=[at[20]])
    assert late["rows"] == 1 and store.get(late["node_id"])["covers"]["mode"] == "range" and open_main() == []
    assert "not both" in _chronicle_write(ctx, kind="page", text="x", covers={"to": at[20], "task_ids": ["t2"]})


def test_a_page_without_covers_refuses_unwritten_and_names_the_reader_of_real_addresses(tmp_path):
    """Following the refusal gives the writer real bounds to choose from; it seals no other rows."""
    from ouroboros import memory_inventory as mi

    side = project_chat(tmp_path, "nightly builds")
    rows = chat(tmp_path, [
        {"chat_id": side, "direction": "in", "ts": ts(1), "text": "Check the nightly build", "client_message_id": "n1"},
        {"chat_id": side, "direction": "out", "ts": ts(2), "task_id": "taskB001", "text": "The nightly build is green."},
        {"chat_id": side, "direction": "in", "ts": ts(3), "text": "And the docs build?", "client_message_id": "n2"},
    ])
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path)
    for missing in ({}, {"covers": {}}):
        refused = _chronicle_write(ctx, kind="page", room_id=str(side), text="The nightly build passed.", **missing)
        assert "TOOL_ARG_ERROR" in refused and "No page was written" in refused
        assert f"memory_read(room_id='{side}', rows=true)" in refused
        assert "entire inclusive room range" in refused and "{task_ids}" in refused
        assert not any(addr(row) in refused for row in rows)  # no suggested bounds
    assert store.room_records(str(side)) == []
    # The reader the refusal names prints each row's exact address; the mind chooses from those.
    printed = re.findall(rf"row:{side}@[^\s;\]]+#[0-9a-f]{{12}}", _memory_read(ctx, room_id=str(side), rows=True))
    assert printed == [addr(row) for row in rows]
    page = write(ctx, kind="page", room_id=str(side), text="The nightly build passed.",
                 covers={"from": printed[0], "to": printed[1]}, told=[printed[0]])
    assert page["ok"] and page["rows"] == 2 and (page["first"], page["last"]) == (printed[0], printed[1])
    assert store.get(page["node_id"])["covers"]["rows"] == [sha(rows[0]), sha(rows[1])]
    assert [a["row_sha256"] for a, _m, _p in mi.open_room_rows(tmp_path, str(side))] == [sha(rows[2])]
    assert page["node_id"] in _memory_read(ctx, room_id=str(side))


def test_legacy_page_without_covers_names_its_note_reader_not_chat_rows(tmp_path):
    ctx = ctx_for(tmp_path)
    note = write(ctx, kind="note", room_id="legacy", text="The previous build was green.")
    refused = _chronicle_write(ctx, kind="page", room_id="legacy", text="The previous build was green.")
    assert "memory_read(room_id='legacy')" in refused and "rows=true" not in refused
    assert note["node_id"] in _memory_read(ctx, room_id="legacy")
    page = write(ctx, kind="page", room_id="legacy", text="The previous build was green.", covers={"note_ids": [note["node_id"]]})
    assert page["ok"] and page["notes"] == 1


def test_default_room_is_own_room_and_chat_id_zero_is_an_address(tmp_path):
    assert write(ctx_for(tmp_path, current_chat_id=0), kind="note", text="hidden")["room_id"] == "0"
    meta_only = ctx_for(tmp_path, current_chat_id=None, task_metadata={"chat_id": 0})
    assert write(meta_only, kind="note", text="hidden too")["room_id"] == "0"
    assert write(meta_only, kind="note", text="explicit", room_id="12")["room_id"] == "12"
    assert _memory_read(ctx_for(tmp_path, current_chat_id=0)).startswith("room 0; head ")
    nowhere = ctx_for(tmp_path, current_chat_id=None)
    refused = _chronicle_write(nowhere, kind="note", text="lost")
    assert "TOOL_ARG_ERROR" in refused and "room_id is required" in refused
    assert write(nowhere, kind="note", text="addressed", room_id="7")["room_id"] == "7"


def test_a_room_name_is_refused_with_the_repair_and_never_read_or_written_as_a_room(tmp_path):
    """Regression: ``room_id='Main'`` read as an empty room and wrote a note
    into a phantom room; now each mode refuses it naming the repair, while a chat id (negative
    or zero included) and ``legacy`` still address rooms."""
    ctx = ctx_for(tmp_path)
    for refused in (_chronicle_write(ctx, kind="note", text="lost", room_id="Main"),
                    _chronicle_write(ctx, kind="page", text="lost", room_id="Main", covers={"task_ids": ["t1"]}),
                    _memory_read(ctx, room_id="Main"), _memory_read(ctx, room_id="Main", rows=True)):
        assert "TOOL_ARG_ERROR" in refused and "room_id 'Main' is not a room address" in refused
    assert ChronicleStore(tmp_path).room_records("Main") == []
    assert write(ctx, kind="note", text="kept", room_id="-1001")["room_id"] == "-1001"
    assert _memory_read(ctx, room_id="legacy").startswith("room legacy; head ")


def test_part_correction_and_decision_go_through_the_store_rules(tmp_path):
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path)
    for block in (0, 1):
        assert store.publish([{"id": f"legacy-b{block:02d}-r5", "kind": "legacy", "room_id": "5",
                               "text": f"retelling {block}", "author": LEGACY,
                               "metadata": {"legacy_type": "era", "legacy_block": block}}]).ok
    head = store.room_head("5")
    unbased = json.loads(_chronicle_write(ctx, kind="part", text="fold", member_ids=["legacy-b00-r5"]))
    assert unbased["reason"] == "revision_required" and unbased["current_head"] == head
    # The members' own room is the default, not this task's room.
    part = write(ctx, kind="part", text="I lived 30.07-25.09 like this.", member_ids=["legacy-b00-r5"],
                 expected_sequence=head)
    assert part["ok"] and part["room_id"] == "5"
    # The receipt names what the part folds, by room, and its own words beside its member's.
    assert part["effect"] == "\n".join(["this part folds 1 record by room: 5 (1)",
                                        "the part's own words: 8 tokens; its 1 member's own words: 4 tokens; their "
                                        "lead sentences alone: 0 tokens; 1 of 1 carry no lead mark", UNMARKED, CLOSE])
    refused = json.loads(_chronicle_write(ctx, kind="part", text="again", member_ids=["legacy-b00-r5"],
                                          expected_sequence=part["room_head"]))
    assert refused["reason"] == "already_folded" and "effect" not in refused
    account = write(ctx, kind="account", text="Across rooms.", sources=[part["node_id"]], room_id="5")
    assert account["effect"].startswith("wrote an account over 1 record by room: 5 (1); it tells nothing in their "
                                        "place until a selection shows it\n")
    shown = write(ctx, kind="selection", target_id=account["node_id"], replaces=[part["node_id"]], reason="the account says it")
    assert shown["effect"] == "\n".join([f"account {account['node_id']}: no selection before this one; this one "
                                         "has it shown; it tells 2 records by room: 5 (2); this selection names 1 of "
                                         "them directly", "the account's own words: 4 tokens; its 1 source's own words: "
                                         "8 tokens", ACTING])
    hidden = write(ctx, kind="selection", target_id=account["node_id"], replaces=[], shown=False, reason="back")
    assert hidden["effect"] == "\n".join([f"account {account['node_id']}: the one before had it shown; "
                                          "this one has it not shown; it tells 0 records by room: none; this selection "
                                          "names 0 of them directly", ACTING])
    first = write(ctx, kind="correction", target_id="legacy-b01-r5", text="It was 26.09, not 25.09.")
    assert first["ok"] and first["revision"] == first["node_id"]
    again = json.loads(_chronicle_write(ctx, kind="correction", target_id="legacy-b01-r5", text="second"))
    assert again["reason"] == "revision_required" and again["current_revision"] == first["node_id"]
    assert write(ctx, kind="correction", target_id="legacy-b01-r5", text="second",
                 expected_revision=first["node_id"])["ok"]
    draft = store.publish_page(room_id="5", text="Light's draft", author=LIGHT,
                               covers={"mode": "range", "rows": ["r1"], "stream_span": [3, 3]})
    assert draft.ok
    decided = write(ctx, kind="decision", target_id=draft.record["id"], accepted=False, reason="wrong period")
    assert decided["ok"] and decided["kind"] == "decision"
    assert all(record["id"] != draft.record["id"] for record in store.room_records("5"))
    assert "TOOL_ARG_ERROR" in _chronicle_write(ctx, kind="decision", target_id=draft.record["id"])
    assert "TOOL_ARG_ERROR" in _chronicle_write(ctx, kind="essay", text="x")


# --- memory_read ---------------------------------------------------------------------------------

def test_room_read_is_text_with_the_head_line_and_one_header_per_record(tmp_path):
    rows = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "owner words"}])
    ctx = ctx_for(tmp_path)
    page = write(ctx, kind="page", text="PAGE TEXT\nsecond line", **one(rows[0]))
    mark = json.loads(_memory_mark(ctx, text="MARK TEXT", node_id=page["node_id"], quote="PAGE TEXT"))
    text = _memory_read(ctx)
    lines = text.split("\n")
    assert lines[0] == f"room 1; head {page['sequence']}"
    assert lines[1].startswith(f"complete: no records after seq {mark['sequence']}")
    assert lines[2].startswith(f"[page {page['node_id']}; room 1; mind (root, task root0001); final; covers ")
    assert lines[2].endswith(f"seq {page['sequence']}]") and lines[3:5] == ["PAGE TEXT", "second line"]
    assert lines[5].startswith(f"[mark {mark['mark_id']}; room 1;") and lines[6:] == ["MARK TEXT", "quote: PAGE TEXT"]
    with pytest.raises(ValueError):
        json.loads(text)
    assert _memory_read(ctx, after_seq=mark["sequence"]).split("\n")[1].startswith("complete: no records after")


def test_rows_read_attributes_each_row_by_its_source_fields_as_text(tmp_path):
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "system", "type": "quiz_answer", "ts": ts(1),
         "quiz": {"quiz_id": "q1", "question": "Which?", "options": [{"label": "Alpha"}, {"label": "Beta"}],
                  "answered_index": 1}, "client_message_id": "quiz_answer:q1"},
        {"chat_id": 1, "direction": "system", "type": "task_summary", "summary_kind": "host_task_facts", "ts": ts(2),
         "task_id": "taskA001", "status": "completed", "outcome": "Done", "outcome_phase": "done", "text": "",
         "result_ref": {"kind": "task_result", "task_id": "taskA001", "reader": "get_task_result"}},
        {"chat_id": 1, "direction": "out", "ts": ts(3), "task_id": "kid00001", "subagent_task_id": "kid00001",
         "parent_task_id": "taskA001", "text": "child report"},
        {"chat_id": 1, "direction": "out", "ts": ts(4), "task_id": "taskA001", "text": "my answer"},
    ])
    text = _memory_read(ctx_for(tmp_path), rows=True)
    lines = text.split("\n")
    assert lines[0] == "room 1; rows" and lines[1].startswith("complete: no further rows")
    assert lines[2].startswith(f"[Owner; {addr(rows[0])}] ") and "Beta" in lines[2]  # the time once, in the address
    assert lines[3] == (f"[host; {addr(rows[1])}] host facts for taskA001: status=completed; outcome=Done; "
                        "phase=done; final=unknown; result: get_task_result(task_id=taskA001)")
    assert lines[4].startswith(f"[child kid00001 of taskA001; {addr(rows[2])}] ") and lines[4].endswith("child report")
    assert lines[5] == f"[Ouroboros (task taskA001); {addr(rows[3])}] my answer"  # the work that sent it
    assert "Ouroboros" not in "".join(lines[2:5])
    only = _memory_read(ctx_for(tmp_path), rows=True, task_id="kid00001").split("\n")
    assert only[0] == "room 1; rows; task_id kid00001" and len(only) == 3
    bounded = _memory_read(ctx_for(tmp_path), rows=True, **{"from": addr(rows[1]), "to": addr(rows[2])})
    assert len(bounded.split("\n")) == 4
    missing = _memory_read(ctx_for(tmp_path), rows=True, **{"from": "row:1@" + ts(9) + "#" + "a" * 12})
    assert "TOOL_ARG_ERROR" in missing and "row_missing" in missing and "period={from, to}" in missing
    wrong = _memory_read(ctx_for(tmp_path), rows=True, **{"from": addr(rows[1])[:-12] + "a" * 12})
    assert "TOOL_ARG_ERROR" in wrong and "row_mismatch" in wrong and addr(rows[1]) not in wrong  # it may be another room's
    for period in ({"date_from": ts(4)}, {"from": ts(4), "until": ts(4)}):  # chat_history's names, or a made-up one
        refused = _memory_read(ctx_for(tmp_path), rows=True, period=period)
        assert "TOOL_ARG_ERROR" in refused and f"it takes no {[*period][-1]}" in refused and "message" not in refused
    # A bound, a period or a task asks for rows without rows=true; blank fillers still read the room's records.
    assert _memory_read(ctx_for(tmp_path), **{"from": addr(rows[1]), "to": addr(rows[2])}) == bounded
    dated = _memory_read(ctx_for(tmp_path), period={"from": ts(4), "to": ts(5)})
    assert dated == _memory_read(ctx_for(tmp_path), rows=True, period={"from": ts(4), "to": ts(5)}) and "; rows; period" in dated
    records = _memory_read(ctx_for(tmp_path))
    assert _memory_read(ctx_for(tmp_path), task_id=" ", period={"from": "", "to": " "}, **{"from": "", "to": ""}) == records
    # An explicit false, another reading or a room that holds no rows stands, and the answer says so.
    for other in ({"rows": False}, {"after_seq": 1}, {"room_id": "*"}, {"room_id": "legacy"}):
        kept = _memory_read(ctx_for(tmp_path), period={"from": ts(4)}, **other)
        assert kept.endswith("\nperiod ignored: only rows=true takes them") and "; rows" not in kept.split("\n")[0]


def test_an_untold_read_leaves_out_what_is_told_before_it_fills_its_page(tmp_path):
    """A day whose works I told: the read shows the rest alone, however long the told run between, goes on by the same
    filter, and a withdrawn telling gives its rows back. The ordinary read still shows them all."""
    rows = chat(tmp_path, [{"chat_id": 1, "direction": "out", "ts": ts(n), "task_id": f"work{n:04d}", "text": f"row {n:03d} " + "w" * 1900}
                           for n in range(1, 521)])
    told = write(ctx_for(tmp_path), kind="telling", room_id="1", text="What came of them.", over=[{"from": addr(rows[1]), "to": addr(rows[449])}])
    write(ctx_for(tmp_path), kind="page", text="And of these.", covers={"from": addr(rows[500]), "to": addr(rows[501])})
    ctx, period, shown, start, pages = ctx_for(tmp_path), {"from": ts(1), "to": ts(519)}, [], {}, 0
    while start is not None:
        pages += 1
        text = _memory_read(ctx, untold=True, period=period, **start)  # it asks for rows by itself, as a period does
        assert "; untold only: " in text.split("\n")[0] and len(text) <= LIMIT
        shown += re.findall(r"row (\d{3}) ", text)
        start = {"from": found[1]} if (found := re.search(r"next: from=(\S+) ", text)) else None
    assert [int(n) for n in shown] == [1, *range(451, 501), *range(503, 520)] and pages == 2
    assert len(re.findall(r"row \d{3} ", _memory_read(ctx, rows=True, period={"from": ts(1), "to": ts(5)}))) == 5
    assert write(ctx_for(tmp_path), kind="decision", target_ids=[told["node_id"]], accepted=False, reason="told too early")["ok"]
    assert "row 002 " in _memory_read(ctx, rows=True, untold=True, period={"from": ts(1), "to": ts(5)})
    assert _memory_read(ctx, room_id="*", untold=True).endswith("\nuntold ignored: only rows=true takes them")


def test_an_untold_read_shows_the_rows_the_store_calls_open(tmp_path):
    """Behind the frontier of the imported old memory, which told what stands before it, in every room."""
    from ouroboros import memory_inventory
    from tests import _memory_inventory_shared as shared

    rooms = shared.world(tmp_path)
    for room in ("1", *map(str, rooms.values())):
        plain, untold = (re.findall(r"; (row:\S+?)\]", _memory_read(ctx_for(tmp_path), room_id=room, rows=True, untold=only)) for only in (False, True))
        opened = {chat_chain.format_address(entry[0]) for entry in memory_inventory.open_room_rows(tmp_path, room)}
        assert opened and untold == [address for address in plain if address in opened], room
    assert len(untold) < len(plain)


@pytest.mark.parametrize("host_card", [False, True], ids=["task-card", "host-card"])
def test_addressed_read_recovers_only_the_recorded_choice_and_comment(tmp_path, host_card):
    # The canonical answer row outlives the asking task's bounded card projection.
    from ouroboros.dialogue_provenance import quote_parts

    task_id, quiz_id, when = "asker001", "q-recorded", ts(1)
    detail, comment = "Use the third sample.\nKeep the original.", "After lunch, please."
    quiz = {"quiz_id": quiz_id, "options": ["Wait", "Proceed"], "option_details": ["Unchosen term", detail],
            "answered_index": 1, "comment": comment, "state": "answered", "answered_at": when,
            "question": "Other card context", "materials": [{"name": "reference-name.pdf"}],
            "attachments": [{"name": "answer-name.pdf", "path": "uploads/answer-name.pdf"}],
            "presence_contact": {"task_id": task_id, "binding_id": "place-1", "source_event_id": "event-1"}}
    if host_card:
        quiz["computer_offer"] = "synthetic-offer-fingerprint"
    row = {"chat_id": 1, "direction": "system", "source": "owner_quiz_answer", "type": "quiz_answer", "ts": when,
           "task_id": task_id, "client_message_id": f"quiz_answer:{task_id}:{quiz_id}", "quiz": quiz,
           "text": f"Stored host frame: {comment}"}
    chat(tmp_path, [row])
    ctx = ctx_for(tmp_path)
    address = addr(row)

    exact = _memory_read(ctx, rows=True, **{"from": address, "to": address})
    whose = "the host's" if host_card else "my"
    assert f"[Owner; {address}] [answer {quiz_id}] The owner pressed option 2" in exact
    assert ("the program's text" if host_card else f"the text of task {task_id}") in exact
    assert exact.count(detail) == exact.count(comment) == 1
    assert exact.count("[Private to the owner") == 1 and 'source_event_id "event-1"' in exact
    assert exact.count(f"\n[{whose} question] Other card context") == 1
    assert all(hidden not in exact for hidden in ("Unchosen term", "reference-name.pdf",
                                                  "answer-name.pdf", "Stored host frame", "synthetic-offer-fingerprint"))
    assert quote_parts(row) == (comment,)  # a read never turns card terms into the owner's quotation
    ordinary = _memory_read(ctx, rows=True)
    assert f'[answer to {whose} question «Other card context»] chose (2) Proceed — "{comment}"' in ordinary and detail not in ordinary


@pytest.mark.parametrize("index,details", [(True, ["First term", "Second term"]), (2, ["First term", "Second term"]),
                                         (0, ["First term"])], ids=["bool", "out-of-range", "unpaired-details"])
def test_addressed_read_never_guesses_choice_detail(tmp_path, index, details):
    row = {"chat_id": 1, "direction": "system", "source": "owner_quiz_answer", "type": "quiz_answer", "ts": ts(1),
           "task_id": "asker001", "client_message_id": "quiz_answer:asker001:q1", "quiz": {
               "quiz_id": "q1", "state": "answered", "answered_at": ts(1), "options": ["Proceed", "Wait"],
               "option_details": details, "answered_index": index, "comment": "Use my own words."}}
    chat(tmp_path, [row])
    result = _memory_read(ctx_for(tmp_path), rows=True, **{"from": addr(row), "to": addr(row)})
    assert result.count("Use my own words.") == 1 and all(detail not in result for detail in details)
    assert ("The owner pressed option 1" if index == 0 else "own answer:") in result


def _late_quiz_row(quiz, *, text):
    task, qid = "asker001", quiz["quiz_id"]
    return {"chat_id": 1, "direction": "in", "source": "web", "ts": ts(2), "text": text,
            "client_message_id": f"quiz_late_answer:{task}:{qid}", "late_answer": {
                "task_id": task, "quiz_id": qid, "answer_snapshot": {"task_id": task, "quiz": quiz}}}


@pytest.mark.parametrize("with_comment", [False, True], ids=["press", "press-with-words"])
@pytest.mark.parametrize("host_card", [False, True], ids=["task-card", "host-card"])
def test_addressed_read_late_answer_keeps_the_selected_terms_without_reading_the_card(tmp_path, monkeypatch,
                                                                                   host_card, with_comment):
    from ouroboros import owner_quiz
    from ouroboros.dialogue_provenance import quote_parts

    detail, comment = "Use the third sample.\nKeep the original.", "After lunch, please." if with_comment else ""
    quiz = {"quiz_id": "q-late", "options": ["Wait", "Proceed"], "option_details": ["Unchosen term", detail],
            "answered_index": 1, "comment": comment, "state": "answered", "answered_at": ts(1),
            "answered_after_terminal": True, "publication_chat_id": 1, "publication_evidence": "pre_exposure",
            "question": "The card's question", "materials": [{"name": "reference-name.pdf"}],
            "attachments": [{"name": "answer-name.pdf", "path": "uploads/answer-name.pdf"}]}
    if host_card:
        quiz["computer_offer"] = "synthetic-offer-fingerprint"
    row = _late_quiz_row(quiz, text=comment or "2. Proceed")
    follower = {"chat_id": 1, "direction": "in", "ts": ts(3), "text": "Later words"}
    chat(tmp_path, [row, follower])
    monkeypatch.setattr(owner_quiz, "quiz_states", lambda *_, **kw: pytest.fail("an exact read reopened the current card"))
    ctx, address = ctx_for(tmp_path), addr(row)

    exact = _memory_read(ctx, rows=True, **{"from": address, "to": address})
    assert f"{address}] [answer q-late] The owner pressed option 2" in exact
    assert ("the program's text" if host_card else "the text of task asker001") in exact
    assert exact.count(detail) == 1
    whose = "the host's" if host_card else "my"
    assert exact.count(f"\n[{whose} question] The card's question") == 1
    assert all(hidden not in exact for hidden in ("Unchosen term", "reference-name.pdf",
                                                  "answer-name.pdf", "synthetic-offer-fingerprint"))
    if with_comment:
        assert exact.count(comment) == 1 and "wrote: " + comment in exact
    else:
        assert "wrote no words" in exact
    assert quote_parts(row) == (comment,)  # neither the label nor its detail becomes a quotable field
    ordinary = _memory_read(ctx, rows=True, **{"from": address, "to": addr(follower)})
    said = f"[answer to {whose} question «The card's question»] chose (2) Proceed" + (f' — "{comment}"' if comment else "")
    assert f"{address}] {said}" in ordinary and detail not in ordinary


@pytest.mark.parametrize("case", ["legacy", "wrong-quiz", "wrong-task", "wrong-acceptance", "wrong-room", "wrong-body", "secret"])
def test_addressed_read_late_answer_does_not_guess_terms(tmp_path, case):
    quiz = {"quiz_id": "q-late", "state": "answered", "answered_after_terminal": True,
            "options": ["Recorded label"], "answered_index": 0, "comment": "Physical words.",
            "option_details": ["Unproved selected terms"], "answered_at": ts(1),
            "publication_chat_id": 1, "publication_evidence": "pre_exposure"}
    row = _late_quiz_row(quiz, text="Physical words.")
    snapshot = row["late_answer"]["answer_snapshot"]
    if case == "legacy":
        del row["late_answer"]["answer_snapshot"]
    elif case == "wrong-quiz":
        quiz["quiz_id"] = "different-quiz"
    elif case == "wrong-task":
        snapshot["task_id"] = "another-task"
    elif case == "wrong-acceptance":
        row["client_message_id"] = "different-acceptance"
    elif case == "wrong-room":
        quiz["publication_chat_id"] = 2
    elif case == "wrong-body":
        quiz["comment"] = "Unrelated answer."
    else:
        quiz["secret_request"] = {"plugin_name": "synthetic-secret"}
        quiz["secret_outcome"] = {"event": "secret_filled"}
    chat(tmp_path, [row])

    address = addr(row)
    exact = _memory_read(ctx_for(tmp_path), rows=True, **{"from": address, "to": address})
    assert exact.endswith(f"{address}] [an answer to a card; its question is not proved from this row] Physical words.")
    assert all(hidden not in exact for hidden in ("Recorded label", "Unproved selected terms", "Unrelated answer.",
                                                  "synthetic-secret", "secret_filled"))


def test_one_row_the_selected_room_does_not_hold_is_said_not_returned_and_never_lost(tmp_path, monkeypatch):
    """A ``row:`` address names the chat it was written in; the room that shows it is its membership's, and a work
    moved from Main into a Project keeps its ``row:1@…`` addresses there. One row asked by itself (from = to, no task
    or period) that the selected room's selection does not hold says only that this reading did not return it -- no
    loss, no other room named -- while its continuation line keeps the contract. A row it does return, one larger
    than a page, a range (``from`` alone stays positional), a filtered read, a typed address refusal and a known
    gap keep their own words: the first reading shows the source, the gap stays its own fact beside the miss."""
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "alpha", name="Alpha")
    alpha = str(project["chat_id"])
    origin = {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "start the moved work", "client_message_id": "o1"}
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(0), "text": "main question"},
        origin,  # its binding's origin: Alpha shows it too
        {"chat_id": 1, "direction": "out", "ts": ts(2), "task_id": "mover", "text": "moved reply, written in Main"},
        {"chat_id": int(alpha), "direction": "in", "ts": ts(3), "text": "alpha words"},
        {"chat_id": 1, "direction": "out", "ts": ts(4), "task_id": "root0001", "text": "main reply"},
        {"chat_id": int(alpha), "direction": "out", "ts": ts(5), "task_id": "ta", "text": "G" * (LIMIT + 50)},
    ])
    ref = build_owner_message_ref(chat_id=1, client_message_id="o1", ts=ts(1), text=origin["text"])
    bind_task_to_project(tmp_path, "mover", project["id"], origin={"ref": ref, "text": origin["text"]})  # moved
    ctx = ctx_for(tmp_path)
    miss = "did not return that row"  # the plain fact, true of every missing row, an A2A row no room shows included

    def one(room, row, **extra):
        return _memory_read(ctx, room_id=room, rows=True, **{"from": addr(row), "to": addr(row)}, **extra)

    moved_in_main, moved_here = one("1", rows[2]), one(alpha, rows[2])
    assert moved_in_main.split("\n") == [  # the room in its address does not hold it any more: said so, nothing else
        f"room 1; rows; from {addr(rows[2])}; to {addr(rows[2])}; this reading of room 1 {miss}",
        "complete: no further rows (stored order)"]
    assert moved_here.split("\n")[2].endswith(f"{addr(rows[2])}] moved reply, written in Main")
    assert miss not in moved_here and all(miss not in one(room, row) for room, row in (
        ("1", rows[0]), ("1", rows[1]), (alpha, rows[1]), ("1", rows[4]), (alpha, rows[3])))
    assert miss in one(alpha, rows[0]) and miss in one(alpha, rows[4]) and miss in one("1", rows[3])
    giant = one(alpha, rows[5])  # found, larger than a page: its words by character window, never a miss
    assert miss not in giant and re.match(rf"next: from={re.escape(addr(rows[5]))} start=\d+ ", second_line(giant))
    ranged = _memory_read(ctx, room_id=alpha, rows=True, **{"from": addr(rows[0])})  # Main's row bounds a range here
    assert miss not in ranged and "alpha words" in ranged and "moved reply" in ranged and "main reply" not in ranged
    assert "main question" not in ranged  # positional: the rows of Alpha from there on, not Main's row itself
    filtered = one("1", rows[2], task_id="mover")
    assert miss not in filtered and second_line(filtered).startswith("complete: no further rows")
    absent = "row:1@" + ts(9) + "#" + "a" * 12
    refused = _memory_read(ctx, room_id="1", rows=True, **{"from": absent, "to": absent})
    assert "TOOL_ARG_ERROR" in refused and "row_missing" in refused and miss not in refused
    real = chat_chain.source_row_id
    with monkeypatch.context() as collided:  # a twelve-hex prefix two rows share stays the typed refusal
        chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(7), "text": side} for side in ("left", "right")])
        collided.setattr(chat_chain, "source_row_id", lambda row: "abcdef012345" + real(row)[12:])
        shared = "row:1@" + ts(7) + "#abcdef012345"
        ambiguous = _memory_read(ctx, room_id="1", rows=True, **{"from": shared, "to": shared})
        assert "TOOL_ARG_ERROR" in ambiguous and "row_ambiguous" in ambiguous and miss not in ambiguous
    from ouroboros import room_appearances
    monkeypatch.setattr(room_appearances, "read_gaps", lambda *_a, **_kw: {room_appearances.APPEARANCES_DERIVING})
    gap = room_appearances.GAP_DETAILS[room_appearances.APPEARANCES_DERIVING]
    assert one(alpha, rows[0]).split("\n")[0].endswith(f"; incomplete: {gap}; this reading of room {alpha} {miss}")
    assert f"; incomplete: {gap}" in one(alpha, rows[2]) and miss not in one(alpha, rows[2])


def test_an_install_without_any_lineage_row_attributes_old_outgoing_rows_by_task_results_only(tmp_path):
    """An update from a version that never recorded a child's lineage: no row proves which old
    outgoing row was mine, so the task results decide and the rest is unattributed. Rows written
    after activation carry lineage when a child wrote them, so a lineage-free one is mine."""
    from ouroboros.task_result_schema import SCHEMA_VERSION_KEY, TASK_RESULT_SCHEMA_VERSION

    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Review the patch."},
        {"chat_id": 1, "direction": "out", "ts": ts(2), "task_id": "kid00001",
         "text": "## Summary Child review: the patch is unsafe."},
        {"chat_id": 1, "direction": "out", "ts": ts(3), "task_id": "kid00002", "text": "## Summary Second look."},
        {"chat_id": 1, "direction": "out", "ts": ts(4), "task_id": "root0001", "text": "Done."},
    ])
    for task_id, fields in (("root0001", {}), ("kid00002", {"parent_task_id": "root0001", "root_task_id": "root0001",
                                                             "delegation_role": "subagent"})):
        seed_result(tmp_path, task_id, {
            SCHEMA_VERSION_KEY: TASK_RESULT_SCHEMA_VERSION, "task_id": task_id, "status": "completed", **fields})
    ctx = ctx_for(tmp_path)
    lines = _memory_read(ctx, rows=True).split("\n")[2:]
    assert lines[1].startswith(f"[outgoing, author not recorded; {addr(rows[1])}]")
    assert lines[2].startswith(f"[child kid00002 of root0001; {addr(rows[2])}]")
    assert lines[3] == f"[Ouroboros (task root0001); {addr(rows[3])}] Done."
    assert ChronicleStore(tmp_path).activation()["metadata"]["lineage_epoch"]["pos"] == 4
    later = chat(tmp_path, [{"chat_id": 1, "direction": "out", "ts": ts(5), "task_id": "root0002", "text": "Next."}])
    assert _memory_read(ctx, rows=True).split("\n")[-1] == f"[Ouroboros (task root0002); {addr(later[0])}] Next."


@pytest.mark.parametrize("lineage", ["read", "unread"])
def test_a_reply_names_its_row_as_memory_read_prints_it_or_says_the_lineage_is_unread(tmp_path, monkeypatch, lineage):
    """A Reply's author is the one ``memory_read(rows=true)`` prints for its row in the store holding it: an old
    outgoing row no task result claims is not mine by its fields. Where this lock-free path cannot read the lineage
    epoch (an index behind its log), a row only the epoch decides says so; its words and their proof stay as read."""
    from ouroboros.chat_references import LINEAGE_UNREAD_AUTHOR, reply_target
    from ouroboros.dialogue_provenance import row_author
    from ouroboros.task_result_schema import SCHEMA_VERSION_KEY, TASK_RESULT_SCHEMA_VERSION

    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Review the patch."},
        {"chat_id": 1, "direction": "out", "ts": ts(2), "task_id": "kid00001", "text": "Child review: unsafe."},
        {"chat_id": 1, "direction": "out", "ts": ts(3), "task_id": "kid00002", "text": "Second look."},
        {"chat_id": 1, "direction": "out", "ts": ts(4), "task_id": "root0001", "text": "Done."},
    ])
    for task_id, fields in (("root0001", {}), ("kid00002", {"parent_task_id": "root0001", "root_task_id": "root0001",
                                                             "delegation_role": "subagent"})):
        seed_result(tmp_path, task_id, {
            SCHEMA_VERSION_KEY: TASK_RESULT_SCHEMA_VERSION, "task_id": task_id, "status": "completed", **fields})
    ctx = ctx_for(tmp_path)
    _memory_read(ctx, rows=True)  # activation: the lineage epoch after these four rows
    rows += chat(tmp_path, [{"chat_id": 1, "direction": "out", "ts": ts(5), "task_id": "root0002", "text": "Next."}])
    lines = _memory_read(ctx, rows=True).split("\n")[2:]
    printed = [line[1:line.index(f"; {addr(row)}]")] for line, row in zip(lines, rows)]
    assert printed[1:] == ["outgoing, author not recorded", "child kid00002 of root0001", "Ouroboros (task root0001)",
                           "Ouroboros (task root0002)"]
    if lineage == "unread":  # memory_read catches the index up; the Reply's lock-free read never does
        monkeypatch.setattr(ChronicleStore, "_current", lambda _store: None)
    read = [reply_target(tmp_path, {"address": addr(row)}, with_source=True) for row in rows]
    assert all(row["text"] in got["text"] and got["source_available"] for row, got in zip(rows, read))
    assert read[0]["author"] == row_author(rows[0])["label"], "a row its own fields name, either way"
    assert [got["author"] for got in read[1:]] == (printed[1:] if lineage == "read" else [LINEAGE_UNREAD_AUTHOR] * 4)


def test_node_read_shows_stamp_original_and_corrections_with_the_acting_revision(tmp_path):
    chat(tmp_path, [{"chat_id": 1, "direction": "out", "ts": ts(1), "task_id": "taskA001", "text": "done"}])
    ctx = ctx_for(tmp_path)
    page = write(ctx, kind="page", text="ORIGINAL", covers={"task_ids": ["taskA001"]})
    fix = write(ctx, kind="correction", target_id=page["node_id"], text="CORRECTED")
    text = _memory_read(ctx, node_id=page["node_id"])
    lines = text.split("\n")
    assert lines[0].startswith(f"[page {page['node_id']}; room 1;")
    assert f"revision {fix['node_id']} (corrected by mind (root, task root0001))" in lines[0]
    # The header counts the stamp and names no task; the words come first, the correction under them, then the
    # host's line for each covered task.
    assert "host stamp: 1 task — not_recorded 1;" in lines[0] and "taskA001" not in lines[0]
    assert lines[1].endswith("complete")
    assert (text.index("text:\nORIGINAL") < text.index(f"correction {fix['node_id']} by mind (root, task root0001)")
            < text.index("CORRECTED") < text.index("stamp taskA001: status=not_recorded"))
    assert "TOOL_ARG_ERROR" in _memory_read(ctx, node_id="no-such-node")
    assert "TOOL_ARG_ERROR" in _memory_read(ctx, node_id=page["node_id"], rows=True)


def _parse_window(text: str):
    match = re.match(r"chars (\d+)–(\d+) of (\d+); (?:next_start=(\d+)|complete)", second_line(text))
    assert match, second_line(text)
    return int(match[1]), int(match[2]), int(match[3]), match[4]


def test_every_read_mode_stays_within_the_limit_names_its_continuation_and_writes_nothing(tmp_path):
    """Acceptance: a 10 000-row room, a record larger than a page, Main-sized legacy records,
    a row larger than a page and a retained source, read to the end page by page."""
    room = [{"chat_id": 1, "direction": "in" if n % 2 else "out", "ts": ts(n), "task_id": f"t{n // 50:04d}",
             "text": f"row {n} " + "words " * (n % 40)} for n in range(10_000)]
    side = project_chat(tmp_path, "giant-room")
    giant = {"chat_id": side, "direction": "out", "ts": ts(1), "text": "G" * (LIMIT * 2 + 17)}
    after_giant = {"chat_id": side, "direction": "in", "ts": ts(2), "text": "after the giant"}
    chat_bulk(tmp_path, [*room, giant, after_giant])
    store = ChronicleStore(tmp_path)
    sizes = [61_000, 47_500, 33_000, 21_000, 12_310, 9_000, 4_000, 2_000, 1_000]  # 190 810 chars of Main
    for block, size in enumerate(sizes):
        assert store.publish([{"id": f"legacy-b{block:02d}-r1", "kind": "legacy", "room_id": "1", "author": LEGACY,
                               "text": f"[{block}]" + "x" * (size - 4),
                               "metadata": {"legacy_type": "era", "legacy_block": block}}]).ok
    huge_note = "N" * (LIMIT + 5_000)
    ctx = ctx_for(tmp_path)
    note = write(ctx, kind="note", text=huge_note)
    source = chat_chain.retain_memory_source(ctx, "probe", ("S" * (LIMIT + 123)).encode("utf-8"), "md")
    store.records()  # the disposable index is current before the snapshot
    before = snapshot(tmp_path)

    seen, frm, pages = [], None, 0  # rows: 10 000 rows of Main, older to newer
    while True:
        text = _memory_read(ctx, rows=True, **({"from": frm} if frm else {}))
        pages += 1
        assert len(text) <= LIMIT and text.split("\n")[0] == "room 1; rows" + (f"; from {frm}" if frm else "")
        seen += [line for line in text.split("\n")[2:] if line.startswith("[")]
        cont = second_line(text)
        if cont.startswith("complete"):
            break
        frm = re.match(r"next: from=(\S+) ", cont).group(1)
    assert pages > 5 and len(seen) == 10_000
    assert [line.split("] ")[0].rpartition("; ")[2] for line in seen][:2] == [addr(room[0]), addr(room[1])]
    assert seen[-1].endswith(room[-1]["text"])

    gathered, start, fingerprint = "", 0, ""  # one row larger than a page, by character window
    while True:
        text = _memory_read(ctx, rows=True, room_id=str(side), **{"from": addr(giant)},
                            start=start, fingerprint=fingerprint)
        assert len(text) <= LIMIT
        gathered += text.split("\n")[2].split(") ", 1)[1]
        cont = second_line(text)
        found = re.match(r"next: from=(\S+) start=(\d+) fingerprint=([0-9a-f]{64})", cont)
        if not found:  # the giant's rest fits: the page goes on to the next row
            assert cont.startswith("complete") and text.endswith(after_giant["text"])
            gathered = gathered.split("\n", 1)[0]
            break
        start = int(found.group(2))
        fingerprint = found.group(3)
    refused = _memory_read(ctx, rows=True, room_id=str(side), **{"from": addr(giant)},
                           start=start, fingerprint="0" * 64)
    assert "restart this row from start=0" in refused and giant["text"][:100] not in refused
    assert gathered == giant["text"]

    listed, after = [], 0  # room records: Main-sized legacy and a note larger than a page
    while True:
        text = _memory_read(ctx, room_id="1", after_seq=after)
        assert len(text) <= LIMIT and text.startswith("room 1; head ")
        listed += re.findall(r"^\[(?:legacy|note) (\S+);", text, flags=re.M)
        cont = second_line(text)
        if cont.startswith("complete"):
            break
        after = int(re.match(r"next_after_seq=(\d+):", cont).group(1))
    assert listed == [f"legacy-b{b:02d}-r1" for b in range(len(sizes))] + [note["node_id"]]
    stub = _memory_read(ctx, room_id="1", after_seq=store.get("legacy-b08-r1")["sequence"])
    assert f"memory_read(node_id={note['node_id']}) pages it" in stub and huge_note[:100] not in stub

    for read, original in ((lambda s: _memory_read(ctx, node_id=note["node_id"], start=s), huge_note),
                           (lambda s: _memory_read(ctx, source_ref=source, start=s), "S" * (LIMIT + 123))):
        body, start = "", 0
        while True:
            text = read(start)
            assert len(text) <= LIMIT
            first, end, total, nxt = _parse_window(text)
            body += text.split("\n", 2)[2]
            if nxt is None:
                break
            start = int(nxt)
        assert original in body
    assert snapshot(tmp_path) == before  # reading wrote nothing


def test_a_read_of_rows_by_address_passes_two_identical_rows_at_a_page_break(tmp_path):
    """#6900: two byte-identical rows meeting a page break — a message delivered twice: the continuation names
    which copy it means (the row's stored position after ``pos=``), checked against the address, and the next
    page starts at that copy instead of the first identical row's earlier place. The read ends with every row
    shown once; the bug repeated one page for ever with the same ``from``. A plain read by address still
    answers with any copy (``chat_chain.resolve_row``)."""
    twin = "w" * 40_000  # the issue's store: a day read in a synthetic room, two of its rows identical
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "the day's first question"},
        {"chat_id": 1, "direction": "in", "ts": ts(2), "text": twin},
        {"chat_id": 1, "direction": "in", "ts": ts(2), "text": twin},
    ])
    assert addr(rows[1]) == addr(rows[2])  # one content identity, two rows: one address names both
    ctx = ctx_for(tmp_path)
    seen, query, carried, pages = [], {}, False, 0
    while pages < 20:  # the bug repeats one page for ever
        text = _memory_read(ctx, rows=True, **query)
        pages += 1
        assert len(text) <= LIMIT
        seen += [line for line in text.split("\n")[2:] if line.startswith("[")]
        cont = second_line(text)
        if cont.startswith("complete"):
            break
        found = re.match(r"next: from=(\S+)(?: pos=(\d+))? ", cont)
        assert found, cont
        query = {"from": found[1]}
        carried = carried or bool(found[2])
        if found[2]:
            query["pos"] = int(found[2])
    else:
        pytest.fail("the read of rows by address never ended")
    assert carried and len(seen) == 3  # every row shown once: the second copy is not the first's address again
    plain = _memory_read(ctx, rows=True, **{"from": addr(rows[1]), "to": addr(rows[1])})
    assert twin in plain  # a plain read by address still answers with a copy


def test_the_continuation_between_two_identical_rows_names_which_copy_it_means(tmp_path):
    """#6900: a page that ends on the first of two identical rows continues at the second: the continuation
    carries the row's stored position (``pos=``) beside its address, and the read starts at the copy that
    position names when it still answers the address. A collision-free continuation keeps its old shape, and
    a read by address alone still answers with any copy (``chat_chain.resolve_row`` takes the first match)."""
    from ouroboros.tools.chronicle import _read_rows

    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "row zero"},
        {"chat_id": 1, "direction": "in", "ts": ts(2), "text": "row one"},
        {"chat_id": 1, "direction": "in", "ts": ts(3), "text": "TWIN"},
        {"chat_id": 1, "direction": "in", "ts": ts(3), "text": "TWIN"},
        {"chat_id": 1, "direction": "in", "ts": ts(4), "text": "row four"},
        {"chat_id": 1, "direction": "in", "ts": ts(5), "text": "row five"},
    ])
    first = _read_rows(tmp_path, "1", {}, 0, 320)  # the page ends on the first copy
    assert len([line for line in first.split("\n")[2:] if line.startswith("[")]) == 3
    found = re.match(rf"next: from={re.escape(addr(rows[2]))} pos=(\d+) ", second_line(first))
    assert found and int(found[1]) == 3  # the second copy's stored position, not the first's address alone
    second = _read_rows(tmp_path, "1", {"from": addr(rows[3]), "pos": int(found[1])}, 0, 320)
    assert len([line for line in second.split("\n")[2:] if line.startswith("[")]) == 3
    assert second_line(second) == "complete: no further rows (stored order)"  # every row shown once, past the twin
    tail = _read_rows(tmp_path, "1", {"from": addr(rows[4])}, 0, 220)
    assert second_line(tail) == f"next: from={addr(rows[5])} (same room and filters; stored order)"  # no collision: no position
    assert chat_chain.stream_position_of(tmp_path, addr(rows[2])) == 2  # a plain read answers with the first copy


def test_two_identical_rows_larger_than_a_page_are_read_as_two_rows(tmp_path):
    """#6900: the issue's store — two identical rows each larger than a page: the first is read by its
    character windows, the continuation names the second copy's position (``pos=``), and the second row's
    own windows keep that position (``pos=`` after ``fingerprint=``), so the read ends with both rows read
    whole; the bug re-read the first copy's windows for ever."""
    twin = "w" * (LIMIT + 20_000)
    chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "the day's first question"},
        {"chat_id": 1, "direction": "in", "ts": ts(2), "text": twin},
        {"chat_id": 1, "direction": "in", "ts": ts(2), "text": twin},
    ])
    ctx = ctx_for(tmp_path)
    gathered, query, carried, pages = "", {}, False, 0
    while pages < 30:  # the bug re-reads the first copy's windows for ever
        text = _memory_read(ctx, rows=True, **query)
        pages += 1
        assert len(text) <= LIMIT
        lines = text.split("\n")
        if len(lines) > 2 and "(chars" in lines[2]:
            gathered += lines[2].split(") ", 1)[1]
        cont = second_line(text)
        if cont.startswith("complete"):
            break
        found = re.match(r"next: from=(\S+)(?: start=(\d+) fingerprint=(\S+))?(?: pos=(\d+))? ", cont)
        assert found, cont
        query = {"from": found[1]}
        if found[2]:
            query["start"] = int(found[2])
            query["fingerprint"] = found[3]
        if found[4]:
            query["pos"] = int(found[4])
            carried = True
    else:
        pytest.fail("the read of two identical rows never ended")
    assert carried and gathered == twin * 2  # both copies read whole, in stored order


def test_a_read_of_rows_passes_an_identical_row_with_another_between_at_page_breaks(tmp_path):
    """#6900: ``A, B, A, tail`` — A stands twice, byte-for-byte identical including its timestamp, with a
    different B between. One large row per page: the page holding B names the next row (the second A) and
    carries its position even though the first A is not on that page; without the carried position the
    address alone answers with the first copy and the read loops between the two pages of A and B for ever,
    never reaching the tail."""
    body, other = "w" * 40_000, "x" * 40_000  # one large row per page: two of them do not fit a page
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": body},
        {"chat_id": 1, "direction": "in", "ts": ts(2), "text": other},
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": body},  # the first A again, byte for byte
        {"chat_id": 1, "direction": "in", "ts": ts(3), "text": "the tail"},
    ])
    assert addr(rows[0]) == addr(rows[2])  # one content identity, two rows with B between them
    ctx = ctx_for(tmp_path)
    seen, query, carried, pages = [], {}, False, 0
    while pages < 20:  # the bug loops between the two pages of A and B
        text = _memory_read(ctx, rows=True, **query)
        pages += 1
        assert len(text) <= LIMIT
        seen += [line for line in text.split("\n")[2:] if line.startswith("[")]
        cont = second_line(text)
        if cont.startswith("complete"):
            break
        found = re.match(r"next: from=(\S+)(?: pos=(\d+))? ", cont)
        assert found, cont
        query = {"from": found[1]}
        carried = carried or bool(found[2])
        if found[2]:
            query["pos"] = int(found[2])
    else:
        pytest.fail("the read of rows never passed the repeated identical row to its tail")
    assert carried and len(seen) == 4  # every row shown once: the tail is reached, A is read once per page
    assert seen[0] == seen[2]  # the two copies of A print the same header


def test_reading_on_a_fresh_install_activates_once_then_reads_write_nothing(tmp_path):
    chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "hello"}])
    ctx = ctx_for(tmp_path)
    assert not (tmp_path / "memory" / "chronicle").exists()
    assert _memory_read(ctx).split("\n")[:2] == ["room 1; head 0", "complete: no records after seq 0 (older to newer)"]
    store = ChronicleStore(tmp_path)
    receipt = store.activation()
    assert receipt and receipt["metadata"]["imported_records"] == 0 and receipt["metadata"]["paid_calls"] == 0
    before = snapshot(tmp_path)
    assert "hello" in _memory_read(ctx, rows=True)
    assert _memory_read(ctx).startswith("room 1; head 0")
    assert snapshot(tmp_path) == before  # after activation, reading writes nothing


def _legacy_install(root):
    """Legacy dialogue memory the old writer left: two chat rows in the old live chain file, one block
    over both, its cursor signed by that file; the chain is imported into the store as the upgrade does."""
    from ouroboros.utils import jsonl_generation_signature

    rows = [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Never push on Fridays."},
            {"chat_id": 1, "direction": "out", "ts": ts(2), "task_id": "taskA001", "text": "Understood."}]
    dialogue_test.seed(root, live={"chat": rows})
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "memory" / "dialogue_blocks.json").write_text(json.dumps([{
        "ts": ts(3), "type": "summary", "range": "r", "message_count": 2,
        "rooms": [{"room_id": "1", "label": "Main", "message_count": 2, "content": "I learned the Friday rule."}],
        "content": "I learned the Friday rule."}]), encoding="utf-8")
    (root / "memory" / "dialogue_meta.json").write_text(json.dumps({
        "last_consolidated_offset": 2,
        "chat_log_signature": jsonl_generation_signature(root / "logs" / "chat.jsonl")}), encoding="utf-8")
    dialogue_test.import_all(root)
    return rows


@pytest.mark.parametrize("first", ["chronicle_write", "memory_read", "memory_mark"])
def test_the_first_memory_tool_call_imports_once_and_every_later_call_takes_the_fast_path(tmp_path, monkeypatch, first):
    """Each of the three tools starts by activating the chronicle. Whichever comes first
    imports the legacy memory (no model call); a repeat of any tool finds the receipt and
    imports nothing again."""
    from ouroboros import chronicle_import

    rows = _legacy_install(tmp_path)
    imports = []
    real_import = chronicle_import._import
    monkeypatch.setattr(chronicle_import, "_import", lambda store: (imports.append(1), real_import(store))[1])
    ctx = ctx_for(tmp_path)
    calls = {"chronicle_write": lambda: write(ctx, kind="note", text="A note for later."),
             "memory_read": lambda: _memory_read(ctx),
             "memory_mark": lambda: json.loads(_memory_mark(ctx, text="the rule", address=addr(rows[0])))}
    assert not (tmp_path / "memory" / "chronicle").exists()
    calls[first]()
    store = ChronicleStore(tmp_path)
    receipt = store.activation()
    assert imports == [1] and receipt and receipt["metadata"]["paid_calls"] == 0
    assert store.get("legacy-b00-r1")["text"] == "I learned the Friday rule."
    for name in ("chronicle_write", "memory_read", "memory_mark"):
        calls[name]()
    assert imports == [1] and store.activation() == receipt
    kinds = [record["kind"] for line in (tmp_path / "memory" / "chronicle" / "records.jsonl").read_text(
        encoding="utf-8").splitlines() for record in json.loads(line)["records"]]
    assert kinds.count("activation") == 1 and kinds.count("legacy") == 1


def _hold_import_lock(root):
    from ouroboros.platform_layer import file_lock_exclusive_nb

    path = root / "memory" / ".consolidation.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY, 0o644)
    file_lock_exclusive_nb(fd)
    return fd


def test_a_tool_meeting_another_importer_waits_and_reads_the_imported_memory_with_its_epoch(tmp_path, monkeypatch):
    """Two parallel first reads after an update: the second meets the first's import lock. It waits
    and then reads the imported room, with pre-epoch rows unattributed, never "complete" over an
    empty journal and never signing an old outgoing row as mine."""
    from ouroboros import chronicle_import
    from ouroboros.platform_layer import file_unlock

    rows = _legacy_install(tmp_path)
    chat(tmp_path, [{"chat_id": 1, "direction": "out", "ts": ts(3), "task_id": "kid00001", "subagent_task_id": "kid00001",
                     "parent_task_id": "taskA001", "text": "child report"}])
    holder = _hold_import_lock(tmp_path)
    real_wait = chronicle_import.file_lock_exclusive

    def other_importer_finishes(fd):
        # The holder (the other first call) completes its import and releases; only then is the lock free.
        chronicle_import._import(ChronicleStore(tmp_path))
        file_unlock(holder)
        os.close(holder)
        real_wait(fd)

    monkeypatch.setattr(chronicle_import, "file_lock_exclusive", other_importer_finishes)
    listing = _memory_read(ctx_for(tmp_path))
    assert listing.split("\n")[0] != "room 1; head 0" and "legacy legacy-b00-r1" in listing
    assert "complete: no records after seq 0" not in listing
    read = _memory_read(ctx_for(tmp_path), rows=True)
    assert f"[outgoing, author not recorded; {addr(rows[1])}] Understood." in read
    assert "; Ouroboros;" not in read
    store = ChronicleStore(tmp_path)
    assert [r["kind"] for r in store.records(kinds=["activation"])] == ["activation"]


def test_a_tool_whose_import_has_not_completed_reads_and_writes_nothing_and_says_so(tmp_path, monkeypatch):
    from ouroboros import chronicle_import

    rows = _legacy_install(tmp_path)
    monkeypatch.setattr(chronicle_import, "_import", lambda store: {
        "kind": "import_refused", "reason": "invalid", "detail": "identity collision", "conflict_ids": ["legacy-b00-r1"]})
    ctx = ctx_for(tmp_path)
    replies = [json.loads(_memory_read(ctx)), json.loads(_memory_read(ctx, rows=True)),
               json.loads(_chronicle_write(ctx, kind="note", text="for later")),
               json.loads(_memory_mark(ctx, text="the rule", address=addr(rows[0])))]
    for reply in replies:
        assert reply["ok"] is False and reply["reason"] == "memory_not_activated"
        assert "import_refused" in reply["detail"] and reply["conflict_ids"] == ["legacy-b00-r1"]
    assert not ChronicleStore(tmp_path).log_path.exists()
    # Without the refusal the same calls read and write as usual.
    monkeypatch.undo()
    assert _memory_read(ctx).startswith("room 1; head ")
    assert write(ctx, kind="note", text="for later")["ok"]
    # A journal lost under its index is the store's own refusal, not an argument error.
    ChronicleStore(tmp_path).log_path.unlink()
    lost = json.loads(_memory_read(ctx))
    assert lost["reason"] == "memory_not_activated" and "import_failed" in lost["detail"]
    assert "authority missing" in lost["detail"]


# --- memory_mark ---------------------------------------------------------------------------------

def test_mark_targets_take_exact_quotes_and_refuse_invented_ones(tmp_path):
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Never push on Fridays."},
        {"chat_id": 1, "direction": "out", "ts": ts(2), "task_id": "taskA001", "text": "progress"},
        {"chat_id": 1, "direction": "out", "ts": ts(3), "task_id": "taskA001", "text": "Final: shipped Monday."},
    ])
    ctx = ctx_for(tmp_path)
    note = write(ctx, kind="note", text="The owner's rule about Fridays.")
    source = chat_chain.retain_memory_source(ctx, "probe", json.dumps({"rows": [{"text": "line one\nline two"}]})
                                             .encode("utf-8"), "json")
    targets = [({"node_id": note["node_id"]}, "rule about Fridays"), ({"address": addr(rows[0])}, "push on Fridays"),
               ({"task_id": "taskA001"}, "shipped Monday"), ({"source_ref": source}, "line one\nline two")]
    for target, quote in targets:
        bad = json.loads(_memory_mark(ctx, text="why it matters", quote="invented words", **target))
        assert bad["ok"] is False and bad["reason"] == "quote_mismatch"
        good = json.loads(_memory_mark(ctx, text="why it matters", quote=quote, **target))
        assert good["ok"] and good["operation"] == "mark" and "why it matters" not in json.dumps(good)
    marks = ChronicleStore(tmp_path).active_marks("1")
    assert [m["quote"] for m in marks] == [quote for _t, quote in targets]
    assert marks[1]["target_ref"]["row_sha256"] == sha(rows[0]) and marks[2]["target_ref"] == {
        "kind": "task", "task_id": "taskA001"}
    assert all(m["author"]["focus"]["role"] == "root" for m in marks)
    # The task's earlier progress row is not its final words.
    assert json.loads(_memory_mark(ctx, text="x", task_id="taskA001", quote="progress"))["reason"] == "quote_mismatch"
    assert "TOOL_ARG_ERROR" in _memory_mark(ctx, text="x", node_id=note["node_id"], task_id="taskA001")
    assert "TOOL_ARG_ERROR" in _memory_mark(ctx, text="x")
    missing = json.loads(_memory_mark(ctx, text="x", address="row:1@" + ts(9) + "#" + "b" * 12))
    assert missing["ok"] is False and missing["reason"] == "row_missing"


def test_mark_view_and_release_including_an_imported_nomination(tmp_path):
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path)
    assert store.publish([{"id": "legacy-nomination-0123456789abcdef", "kind": "mark", "room_id": "legacy",
                           "scope": "global", "author": LEGACY, "text": "Nominated: people/rowan",
                           "target_ref": {"kind": "task_source", "path": "x", "location": "pending/0"},
                           "visibility": "full", "quote": None}]).ok
    note = write(ctx, kind="note", text="verbatim words")
    mark = json.loads(_memory_mark(ctx, text="keep", node_id=note["node_id"], quote="verbatim words"))
    assert json.loads(_memory_mark(ctx, mark_id=mark["mark_id"], visibility="meaning"))["reason"] == "invalid"
    view = json.loads(_memory_mark(ctx, mark_id=mark["mark_id"], visibility="meaning", reason="room for work"))
    assert view["ok"] and view["operation"] == "mark_view" and view["mark_id"] == mark["mark_id"]
    listed = _memory_read(ctx)
    assert "visibility meaning" in listed and "quote: verbatim words" not in listed
    # A global mark acts everywhere and every view holds it: a room's read lists the marks placed in it and counts
    # the global ones in its first line; the global mark is listed in the room it was placed in.
    assert "legacy-nomination-0123456789abcdef" not in listed
    assert "global marks in force: 1 (" in listed.split("\n", 1)[0]
    assert "legacy-nomination-0123456789abcdef" in _memory_read(ctx, room_id="legacy")
    released = json.loads(_memory_mark(ctx, release_ids=["legacy-nomination-0123456789abcdef"],
                                       reason="published the note myself"))
    assert released["ok"] and released["operation"] == "mark_release"
    assert [m["id"] for m in store.active_marks("1")] == [mark["mark_id"]]
    assert json.loads(_memory_mark(ctx, release_ids=[mark["mark_id"]]))["reason"] == "invalid"  # a reason is required


# --- host facts helpers and boundaries ------------------------------------------------------------

def test_host_stamp_prefers_terminal_then_host_facts_then_task_result(tmp_path):
    from ouroboros.task_result_schema import SCHEMA_VERSION_KEY, TASK_RESULT_SCHEMA_VERSION

    seed_result(tmp_path, "fromfile", {SCHEMA_VERSION_KEY: TASK_RESULT_SCHEMA_VERSION, "task_id": "fromfile",
                                "status": "cancelled"})
    facts = {"type": "task_summary", "summary_kind": "host_task_facts", "task_id": "both", "status": "completed",
             "outcome": "Done", "outcome_phase": "done"}
    terminal = {**facts, "summary_kind": "terminal_root_projection", "status": "failed", "outcome_phase": "error"}
    stamp = host_stamp(tmp_path, ["both", "facts", "fromfile", "nowhere"],
                       rows=[({}, terminal), ({}, facts), ({}, {**facts, "task_id": "facts"})])
    by_task = {entry["task_id"]: entry for entry in stamp["tasks"]}
    assert by_task["both"]["source"] == "terminal_root_projection" and by_task["both"]["status"] == "failed"
    assert by_task["facts"]["source"] == "host_task_facts"
    assert by_task["fromfile"]["source"] == "task_results" and by_task["fromfile"]["status"] == "cancelled"
    assert by_task["nowhere"] == {"task_id": "nowhere", "status": "not_recorded"}
    assert result_exists(tmp_path, "fromfile")  # the strict read never moves a result


def test_tools_module_imports_no_retired_memory_machinery_and_lazy_domains_stay_lazy():
    forbidden = {"ouroboros.chronicle_view", "ouroboros.chronicle_sources", "ouroboros.room_consolidation",
                 "ouroboros.consolidator", "ouroboros.llm", "ouroboros.memory_guidance"}
    # Retained source bytes reach D05 through its scoped reader (``recent_tasks.read_scoped_actor_source``), which admits
    # the reading actor before the artifact loader runs. A task page's owner lookups live in chronicle_task_coverage.py:
    # the D15->D17 boundary they cross stays lazy there.
    # The room, the row expansion and the host stamp live in tools/chronicle_coverage.py with their lazy boundaries.
    lazy = {"tools/chronicle.py": {"ouroboros.projects_registry", "ouroboros.store_bindings", "ouroboros.tools.recent_tasks"},
            "tools/chronicle_coverage.py": {"ouroboros.dialogue_evidence", "ouroboros.store_bindings",
                                            "ouroboros.terminal_projection"},
            "chronicle_task_coverage.py": {"ouroboros.chat_annotations", "ouroboros.project_dialogue",
                                           "ouroboros.projects_registry"}}
    top, nested = {}, {}
    for path in lazy:
        tree = ast.parse((REPO / "ouroboros" / path).read_text(encoding="utf-8"))
        top[path] = {node.module for node in tree.body if isinstance(node, ast.ImportFrom) and node.module}
        nested[path] = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module} - top[path]
        assert not (top[path] | nested[path]) & forbidden, path
        assert lazy[path] <= nested[path] and not lazy[path] & top[path], path
        assert not top[path] & {"ouroboros.artifacts", "ouroboros.project_dialogue"}, path
    assert "ouroboros.chronicle_task_coverage" in top["tools/chronicle_coverage.py"]  # a task page's selection is its owner's
    assert "ouroboros.tools.chronicle" not in top["tools/chronicle_coverage.py"] | nested["tools/chronicle_coverage.py"]


def test_the_write_and_read_schemas_carry_account_selection_and_revision():
    from ouroboros.tools.chronicle import chronicle_tools

    schemas = {entry.name: entry.schema["parameters"]["properties"] for entry in chronicle_tools()}
    assert schemas["chronicle_write"]["kind"]["enum"] == ["telling", "page", "part", "note", "correction", "decision",
                                                          "account", "selection"]  # the one act first, the old kinds kept
    assert {"sources", "replaces", "shown", "over", "cite", "accept", "target_ids"} <= set(schemas["chronicle_write"])
    assert schemas["chronicle_write"]["sources"]["type"] == "array" and schemas["chronicle_write"]["shown"]["type"] == "boolean"
    assert schemas["memory_read"]["revision"]["type"] == "string"
    assert "'*'" in schemas["memory_read"]["room_id"]["description"]
    assert "candidates" not in schemas["memory_read"]["room_id"]["description"]
    assert not any(reader in schemas[name]["room_id"]["description"]
                   for name in ("chronicle_write", "memory_mark") for reader in ("'*'", "'candidates'"))
    assert "author" not in schemas["chronicle_write"] and "told_by" not in schemas["chronicle_write"]


# --- through the registry (root task) --------------------------------------------------------------

def test_registry_root_writes_to_the_canonical_data_root_and_reads_back(tmp_path):
    from ouroboros.tools.registry import ToolRegistry

    canonical, own = tmp_path / "canonical", tmp_path / "own-drive"
    canonical.mkdir()
    own.mkdir()
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=own)
    registry.set_context(ToolContext(repo_dir=tmp_path, drive_root=own, task_id="root0001", current_chat_id=1,
                                     task_metadata={"budget_drive_root": str(canonical)}))
    for name in ("chronicle_write", "memory_read", "memory_mark"):
        schema = registry.get_schema_by_name(name)
        assert schema is not None and "author" not in schema["function"]["parameters"]["properties"]
    note = json.loads(registry.execute("chronicle_write", {"kind": "note", "text": "kept in the canonical root"}))
    assert note["ok"]
    assert json.loads(registry.execute("memory_mark", {"text": "remember", "node_id": note["node_id"]}))["ok"]
    assert ChronicleStore(canonical).get(note["node_id"])["text"] == "kept in the canonical root"
    assert not (own / "memory" / "chronicle").exists()
    result = registry.execute_result("memory_read", {})
    assert result.status == "ok" and result.text.startswith("room 1; head ")
    assert "kept in the canonical root" in result.text
    rows = chat(canonical, [{"chat_id": 1, "direction": "in", "ts": ts(n), "text": f"words {n}"} for n in (1, 2)])
    ranged = registry.execute_result("memory_read", {"rows": True, "from": addr(rows[1]), "to": addr(rows[1])})
    assert ranged.status == "ok" and ranged.text.split("\n")[2:] == [f"[User; {addr(rows[1])}] words 2"]


# --- delegated children (both child sets; pages and parts only as the child's drafts) --------------

CHILD_META = {"delegation_role": "subagent", "parent_task_id": "root0001", "root_task_id": "root0001"}


def test_both_child_sets_read_write_knowledge_mark_and_draft_but_neither_writes_identity():
    from ouroboros.tool_capabilities import ACTING_SUBAGENT_TOOL_NAMES, LOCAL_READONLY_SUBAGENT_TOOL_NAMES

    child_memory = {"knowledge_read", "knowledge_list", "knowledge_write", "memory_read", "memory_mark", "chat_history",
                    "chronicle_write"}
    memory_names = child_memory | {"update_identity", "update_world", "update_scratchpad"}
    # Parity: a read-only and an acting child hold the same memory tools; chat_history is new for acting.
    # chronicle_write publishes only the child's drafts (tests/test_child_chronicle_drafts.py).
    assert LOCAL_READONLY_SUBAGENT_TOOL_NAMES & memory_names == child_memory
    assert ACTING_SUBAGENT_TOOL_NAMES & memory_names == child_memory
    for name in ("update_identity", "update_world", "update_scratchpad"):
        assert name not in LOCAL_READONLY_SUBAGENT_TOOL_NAMES and name not in ACTING_SUBAGENT_TOOL_NAMES


def test_readonly_child_registry_writes_signed_memory_and_is_refused_notes_identity_and_scratchpad(tmp_path):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tools.registry import ToolRegistry

    note = write(ctx_for(tmp_path), kind="note", text="the parent's note")
    assert note["ok"]
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry.set_context(ToolContext(
        repo_dir=tmp_path, drive_root=tmp_path, task_id="kid00001", current_chat_id=1,
        task_metadata=dict(CHILD_META),
        task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False)))
    for name in ("knowledge_write", "memory_mark", "memory_read", "chronicle_write"):
        assert registry.get_schema_by_name(name) is not None
    for name in ("update_identity", "update_scratchpad"):
        assert registry.get_schema_by_name(name) is None
    # Allowed: a mark and a knowledge note, both signed with the child's focus.
    mark = json.loads(registry.execute("memory_mark", {"text": "the decision", "node_id": note["node_id"]}))
    assert mark["ok"]
    focus = ChronicleStore(tmp_path).get(mark["mark_id"])["author"]["focus"]
    assert focus["role"] == "child" and focus["parent_task_id"] == "root0001"
    saved = registry.execute("knowledge_write", {"topic": "people/rowan", "content": "Short reports.", "mode": "append"})
    assert "saved" in saved and "BLOCKED" not in saved
    # Refused: a chronicle note is the integrating mind's (a child only drafts pages and parts),
    # identity and scratchpad stay with the integrating parent.
    identity, scratchpad = tmp_path / "memory" / "identity.md", tmp_path / "memory" / "scratchpad.md"
    for path in (identity, scratchpad):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("unchanged", encoding="utf-8")
    assert json.loads(registry.execute("chronicle_write", {"kind": "note", "text": "must not land"}))["reason"] == (
        "not_integrator")
    for name, args in (("update_identity", {"content": "must not land"}),
                       ("update_scratchpad", {"content": "must not land"})):
        assert "LOCAL_READONLY_SUBAGENT_BLOCKED" in registry.execute(name, args)
    notes = [record["id"] for record in ChronicleStore(tmp_path).room_records("1") if record["kind"] == "note"]
    assert notes == [note["node_id"]]
    assert identity.read_text(encoding="utf-8") == scratchpad.read_text(encoding="utf-8") == "unchanged"


def test_acting_child_registry_reads_chat_history_and_writes_memory_but_no_note(tmp_path, monkeypatch):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    repo, data, worktree = tmp_path / "repo", tmp_path / "data", tmp_path / "wt"
    for path in (repo, data, worktree):
        path.mkdir()
    chat(data, [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "the owner's words"}])
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ToolContext(
        repo_dir=repo, drive_root=data, task_id="kid00002", current_chat_id=1,
        task_metadata=dict(CHILD_META), workspace_root=str(worktree), workspace_mode="self_worktree",
        task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree", write_root=str(worktree))))
    for name in ("chat_history", "knowledge_write", "memory_mark", "memory_read"):
        assert registry.get_schema_by_name(name) is not None
    history = registry.execute("chat_history", {"count": 5})
    assert "the owner's words" in history and "ACTING_SUBAGENT_BLOCKED" not in history
    assert registry.get_schema_by_name("chronicle_write") is not None
    refused = registry.execute("chronicle_write", {"kind": "note", "text": "must not land"})
    assert json.loads(refused)["reason"] == "not_integrator" and "ACTING_SUBAGENT_BLOCKED" not in refused
    assert not (data / "memory" / "chronicle" / "records.jsonl").exists()


def _github_row(conversation, thread, minute, text, **extra):
    """A row of one issue thread of a GitHub repository (a place conversation without its thread)."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    chat = presence_chat_id(conversation_key("github", "me", conversation, thread))
    transport = {"provider": "github", "account_id": "me", "conversation_id": conversation, "thread_id": thread,
                 "actor": {"platform_actor_id": "u7"}}
    return {"chat_id": chat, "direction": "in", "ts": f"2026-09-06T01:{minute:02d}:00+00:00", "text": text,
            "source": "presence:github", "client_message_id": f"gh-{conversation}-{thread}-{minute}",
            "transport": transport, **extra}


def test_page_and_telling_keep_place_keys_raw_and_price_the_displayed_words(tmp_path):
    from ouroboros.memory_floor import view_tokens
    from ouroboros.projects_registry import create_project
    from ouroboros.recorded_text import display_text

    project = create_project(tmp_path, "desk", name="Desk\udce9")
    # A stored chat id is already known even when the recorded route cannot derive one now.
    first = _github_row("repo", "i1", 1, "First.")
    last = _github_row("repo", "i1", 2, "Second\udcff.")
    for row in (first, last):
        row["transport"]["conversation_id"] = "repo\udcff"
    chat(tmp_path, [first, last])
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path)
    room = str(first["chat_id"])
    page = write(ctx, kind="page", text="Started.", room_id=room, covers={"to": addr(first), "conversation": True})
    quote = {"address": addr(last), "speaker": "human", "text": last["text"]}
    telling = write(ctx, kind="telling", text="Finished.", room_id=project["chat_id"], quotes=[quote],
                    over=[{"room_id": room, "to": addr(last)}])
    assert page["ok"] and telling["ok"]
    store.index_path.unlink()
    folded = store.get(telling["node_id"])
    key = "github:me:repo\udcff"
    covers = store.get(page["node_id"])["covers"]
    assert covers["conversation"] == key
    assert folded["over"]["scope"]["conversations"] == [key]
    assert folded["quotes"] == [quote]
    assert folded["metadata"]["coverage_facts"]["over_tokens"] == view_tokens(display_text(last["text"]))
    label = mv.room_labeler(tmp_path)(project["chat_id"])
    assert r"Desk\udce9" in label and folded["metadata"]["room_label"] == label
    assert store.sealed_row_refs(room) == {sha(first), sha(last)}
    with pytest.raises(UnicodeEncodeError):  # a generic publication attests no host expansion
        store.publish([{"kind": "page", "room_id": room, "author": folded["author"], "text": "New.", "covers": covers}])
    with pytest.raises(UnicodeEncodeError):
        store.publish_telling(room_id=room, author=folded["author"], text="New.", rooms={room: ["extra"]},
                              scope={"conversations": [key], "other": key})


def test_a_conversation_page_seals_every_room_of_its_conversation_each_in_its_own_room(tmp_path):
    """S3: ``covers={'to': row, 'conversation': true}`` takes the open rows up to that row of every room of its
    conversation (three issue threads of one repository), each sealed in its own room, and its reader names each room
    with the exact reader of its covered rows, the middle thread's too; a later page
    over one of them is ``already_sealed``; another repository and a later row stay open; without ``conversation`` a
    page seals its one room and reads as before; a conversation page lives in a room it seals."""
    from ouroboros import memory_inventory as mi
    from tests import _memory_inventory_shared as shared

    shared.world(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path)
    rows = chat(tmp_path, [_github_row("repo.1", "i1", 1, "first issue"), _github_row("repo.1", "i2", 2, "second issue"),
                           _github_row("repo.1", "i3", 3, "third issue"), _github_row("repo.2", "i9", 4, "another repository"),
                           _github_row("repo.1", "i1", 5, "later")])
    i1, i2, i3, other = (str(rows[n]["chat_id"]) for n in (0, 1, 2, 3))
    refused = _chronicle_write(ctx, kind="page", room_id=other, text="x", covers={"to": addr(rows[2]), "conversation": True})
    assert "TOOL_ARG_ERROR" in refused and "lives in a room it seals" in refused, refused
    page = write(ctx, kind="page", room_id=i3, text="Three issues read; the repository is quiet.",
                 covers={"to": addr(rows[2]), "conversation": True})
    assert page["ok"] and page["rows"] == 3 and page["rooms"] == sorted([i1, i2, i3]), page
    covers = store.get(page["node_id"])["covers"]
    assert covers["mode"] == "conversation" and covers["rooms"] == {i1: [sha(rows[0])], i2: [sha(rows[1])], i3: [sha(rows[2])]}
    assert store.get(page["node_id"])["metadata"]["room_label"].endswith("(whole conversation, 3 rooms)")
    assert [entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, i1)] == [sha(rows[4])]  # later stays open
    assert mi.open_room_rows(tmp_path, i2) == [] and len(mi.open_room_rows(tmp_path, other)) == 1
    readers = {room: f"memory_read(room_id='{room}', rows=true, from='{addr(row)}', to='{addr(row)}')"
               for room, row in ((i1, rows[0]), (i2, rows[1]), (i3, rows[2]))}
    document = _memory_read(ctx, node_id=page["node_id"])
    assert all(reader in document for reader in readers.values()), document  # every room it sealed, the middle one too
    assert "second issue" in _memory_read(ctx, room_id=i2, rows=True, **{"from": addr(rows[1]), "to": addr(rows[1])})
    # A sealed room's map names the room that published the page, not the showing one; a capture from before
    # that record keeps the reader and discloses the gap (its room-liveness coverage lives here: one installation,
    # one publication).
    from ouroboros.memory_form_facts import ordinary_composition

    showing = mv.capture_memory_view(tmp_path, {"id": "map-focus", "chat_id": int(i1)},
                                     mv.ViewSpec("integrator", room_id=i1))
    assert [item["room_id"] for item in showing.room["sealed_by"]] == [i3]

    def held(view):
        parts = ordinary_composition(view)["blocks"]["room"]["parts"]
        return next(p for p in parts if p["kind"] == "sealed_by")["sources"][0]
    source = held(showing)
    assert source["room_id"] == i3 and "publishing_room_gap" not in source
    assert source["read"]["arguments"] == {"node_id": page["node_id"], "revision": page["node_id"]}
    assert "Three issues read" in _memory_read(ctx, **source["read"]["arguments"])
    old = json.loads(mv.snapshot_json(showing))
    old["room"]["sealed_by"][0].pop("room_id")  # a capture from before the publisher was recorded
    legacy = held(mv.snapshot_from_json(json.dumps(old)))
    assert "room_id" not in legacy and legacy["publishing_room_gap"] and legacy["read"] == source["read"]
    again = write(ctx, kind="page", room_id=i1, text="dup", covers={"from": addr(rows[0]), "to": addr(rows[0])})
    assert again["ok"] is False and again["reason"] == "already_sealed"
    single = write(ctx, kind="page", room_id=other, text="The other repository.", covers={"to": addr(rows[3])})
    assert single["ok"] and single["rows"] == 1 and "rooms" not in store.get(single["node_id"])["covers"]
    assert "Rooms this page covers" not in _memory_read(ctx, node_id=single["node_id"])  # one room: as before
    assert [entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, i1)] == [sha(rows[4])]
    assert write(ctx, kind="decision", target_id=page["node_id"], accepted=False, reason="Withdraw the conversation page")["ok"]
    assert [entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, i1)] == [sha(rows[0]), sha(rows[4])]
    assert [entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, i2)] == [sha(rows[1])]
    assert [entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, i3)] == [sha(rows[2])]
    assert store.sealed_row_refs(other) == {sha(rows[3])}


@pytest.mark.parametrize("origin", ["mind", "accepted", "candidate"])
def test_withdrawing_a_page_restores_exact_open_words_and_discloses_the_account_source(tmp_path, origin):
    from ouroboros import memory_inventory as mi

    ctx, store = ctx_for(tmp_path), ChronicleStore(tmp_path)
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Keep the owner's exact condition: no public release."},
        {"chat_id": 1, "direction": "out", "ts": ts(2), "text": "I will prepare a local candidate.",
         "task_id": "root0001", "delegation_role": "root"},
        {"chat_id": 1, "direction": "in", "ts": ts(3), "text": "The separate conversation stays covered."},
        {"chat_id": 1, "direction": "in", "ts": ts(4), "text": "This later question is still open."},
    ])
    original_rows = _memory_read(ctx, room_id="1", rows=True)
    text_hashes = {addr(row): hashlib.sha256(row["text"].encode("utf-8")).hexdigest() for row in rows}
    original_refs = [entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, "1")]
    telling = "The first arc was ready for publication."
    if origin == "mind":
        target = write(ctx, kind="page", text=telling, covers={"from": addr(rows[0]), "to": addr(rows[1])},
                       told=[addr(rows[0])])["node_id"]
    else:
        draft = store.publish_page(room_id="1", text=telling, author=LIGHT,
                                   covers={"rows": [sha(row) for row in rows[:2]], "stream_span": [0, 1]},
                                   metadata={"candidate": True} if origin == "candidate" else {},
                                   quotes=[{"address": addr(rows[0]), "text": rows[0]["text"], "speaker": "human"}],
                                   quote_resolver=_quote_resolver(tmp_path, {}))
        assert draft.ok
        target = draft.record["id"]
        assert write(ctx, kind="decision", target_id=target, accepted=True, reason="I adopt this draft")["ok"]
    other = write(ctx, kind="page", text="A separate sealed matter.", **one(rows[2]))
    account = write(ctx, kind="account", text="My unchanged account based on that arc.", sources=[target])
    selected = write(ctx, kind="selection", target_id=account["node_id"], replaces=[target], reason="My common account")
    assert other["ok"] and account["ok"] and selected["ok"]
    account_bytes = store.get(account["node_id"])
    spec = mv.ViewSpec("integrator", room_id="1")
    task = {"id": "next-focus", "chat_id": 1}
    before = mv.capture_memory_view(tmp_path, task, spec)
    assert [entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, "1")] == [sha(rows[3])]
    assert rows[0]["text"] not in mv.render_room(before)
    assert "my later rejection of its source" not in mv.render_story(before)
    journal = store.log_path.read_bytes()

    reason = "Source withdrawn: this account missed the owner's no-release condition."
    result = write(ctx, kind="decision", target_id=target, accepted=False, reason=reason)
    assert result["ok"] and result["kind"] == "decision"
    assert store.log_path.read_bytes().startswith(journal) and store.get(account["node_id"]) == account_bytes
    after = mv.capture_memory_view(tmp_path, task, spec)
    room, story = mv.render_room(after), mv.render_story(after)
    assert all(row["text"] in room for row in (rows[0], rows[1], rows[3])), room
    assert telling not in story
    assert f"my later rejection of its source {target}" in story and reason in story
    assert account_bytes["text"] in story
    assert [entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, "1")] == [
        ref for ref in original_refs if ref != sha(rows[2])]
    assert _memory_read(ctx, room_id="1", rows=True) == original_rows  # Same addresses and exact text hashes.
    for address, digest in text_hashes.items():
        restored, _resolution = chat_chain.resolve_row(tmp_path, address)
        assert hashlib.sha256(restored["text"].encode("utf-8")).hexdigest() == digest
    source_read = _memory_read(ctx, node_id=target)
    assert telling in source_read and "accepted=False" in source_read and reason in source_read
    account_read = _memory_read(ctx, node_id=account["node_id"])
    assert "rejected" in account_read and target in account_read
    store.index_path.unlink()
    rebuilt = mv.capture_memory_view(tmp_path, task, spec)
    assert mv.render_room(rebuilt) == room and mv.render_story(rebuilt) == story
    assert _memory_read(ctx, room_id="1", rows=True) == original_rows
    assert write(ctx, kind="decision", target_id=target, accepted=False, reason=reason)["reason"] == "invalid"


def test_tools_withdraw_the_part_before_its_page_and_keep_both_readable(tmp_path):
    ctx, store = ctx_for(tmp_path), ChronicleStore(tmp_path)
    row = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Keep this source."}])[0]
    page = write(ctx, kind="page", text="My page.", covers={"to": addr(row)}, told=[addr(row)])
    part = write(ctx, kind="part", text="My part.", member_ids=[page["node_id"]], expected_sequence=store.room_head("1"))
    assert page["ok"] and part["ok"]
    account = write(ctx, kind="account", text="My unchanged account of the part.", sources=[part["node_id"]])
    assert write(ctx, kind="selection", target_id=account["node_id"], replaces=[part["node_id"]], reason="My telling")["ok"]
    spec, task = mv.ViewSpec("integrator", room_id="1"), {"id": "next", "chat_id": 1}
    assert "My page." not in mv.render_story(mv.capture_memory_view(tmp_path, task, spec))
    before = store.log_path.read_bytes()
    refused = write(ctx, kind="decision", target_id=page["node_id"], accepted=False, reason="Withdraw the page")
    assert refused["reason"] == "already_folded" and refused["conflict_ids"] == [part["node_id"]]
    assert store.log_path.read_bytes() == before
    assert write(ctx, kind="decision", target_id=part["node_id"], accepted=False, reason="Withdraw the part first")["ok"]
    assert store.folded_members(part["node_id"]) == [] and store.sealed_row_refs("1") == {sha(row)}
    story = mv.render_story(mv.capture_memory_view(tmp_path, task, spec))
    assert "My page." in story and f"my later rejection of its source {part['node_id']}" in story
    assert write(ctx, kind="decision", target_id=page["node_id"], accepted=False, reason="Withdraw the page now")["ok"]
    assert store.sealed_row_refs("1") == set() and store.pages_of_room("1") == []
    assert "My page." in _memory_read(ctx, node_id=page["node_id"])
    assert "My part." in _memory_read(ctx, node_id=part["node_id"])


@pytest.mark.parametrize("role", ["child", "nanny"])
def test_delegated_tools_cannot_withdraw_an_integrators_page(tmp_path, role):
    root = ctx_for(tmp_path)
    row = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Keep my words."}])[0]
    page = write(root, kind="page", text="My own page.", covers={"to": addr(row)}, told=[addr(row)])
    meta = {"delegation_role": "subagent", "parent_task_id": "root0001", "root_task_id": "root0001"}
    if role == "nanny":
        meta["configured_subagent"] = {"route": {"kind": "agent_session"}}
    delegated = ctx_for(tmp_path, task_id="kid00001", task_metadata=meta)
    store = ChronicleStore(tmp_path)
    before = store.log_path.read_bytes()
    refused = write(delegated, kind="decision", target_id=page["node_id"], accepted=False, reason="Withdraw")
    assert refused["reason"] == "not_integrator" and store.log_path.read_bytes() == before
    rejected = write(root, kind="decision", target_id=page["node_id"], accepted=False, reason="Withdraw")
    assert rejected["ok"] and rejected["effect"].startswith(f"withdrawn: the page {page['node_id']} by ")
    assert "(it was final) is withdrawn; the 1 row and 0 notes it sealed are released\n" in rejected["effect"]


def test_writer_receipts_read_no_whole_story_and_survive_a_migrating_store(tmp_path, monkeypatch):
    # A writer's receipt is an observation after the write: it re-reads no whole story (that is
    # memory_read(story=true)'s), so a store the importer still holds cannot turn a saved choice into a failure.
    from ouroboros import memory_inventory
    from ouroboros.store import StoreMigrating

    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path)
    assert store.publish([{"id": "legacy-b00-r5", "kind": "legacy", "room_id": "5", "text": "retelling 0",
                           "author": LEGACY, "metadata": {"legacy_type": "era", "legacy_block": 0}}]).ok
    captures = []
    real = mv.capture_story
    monkeypatch.setattr(mv, "capture_story", lambda *a, **k: (captures.append(1), real(*a, **k))[1])
    part = write(ctx, kind="part", text="I lived like this.", member_ids=["legacy-b00-r5"],
                 expected_sequence=store.room_head("5"))
    assert part["ok"]
    account = write(ctx, kind="account", text="Across rooms.", sources=[part["node_id"]], room_id="5")

    def migrating(*_a, **_k):
        raise StoreMigrating("the dialogue importer runs")

    monkeypatch.setattr(memory_inventory, "legacy_units", migrating)
    shown = write(ctx, kind="selection", target_id=account["node_id"], replaces=[part["node_id"]], reason="tells it")
    assert shown["ok"] and shown["shown"] is True
    assert captures == []  # no writer captured the whole story around its write
    assert part["effect"].endswith(CLOSE) and shown["effect"].endswith(ACTING)


@pytest.mark.parametrize("choice, comment", [(0, ""), (0, "  after the frost  "), (None, "  my own answer  ")])
def test_an_answer_row_can_only_supply_the_humans_entered_words(tmp_path, choice, comment):
    from ouroboros.dialogue_provenance import quote_words, render_row_text

    label = "Open the amber gate"
    quiz = {"quiz_id": "amber-gate", "state": "answered", "options": [label], "comment": comment,
            "answered_index": choice}
    [row] = chat(tmp_path, [{"chat_id": 1, "direction": "system", "type": "quiz_answer", "ts": ts(1),
                             "source": "owner_quiz_answer", "task_id": "gate-keeper", "quiz": quiz}])
    address = addr(row)
    cite = {"address": address, "speaker": "human", "text": label}
    covers = {"from": address, "to": address}
    assert (label if choice == 0 else comment) in render_row_text(row)
    assert quote_words(row) == comment
    refused = write(ctx_for(tmp_path), kind="page", text="I recorded the decision.", covers=covers, quotes=[cite],
                    told=[address])
    assert refused["reason"] == "quote_mismatch"
    if comment:
        assert write(ctx_for(tmp_path), kind="page", text="The answer came with words.", covers=covers,
                     quotes=[{**cite, "text": comment}], told=[address] if choice == 0 else None)["ok"]


def test_a_late_answer_bubble_offers_only_the_comment_for_a_human_quote(tmp_path):
    from ouroboros.dialogue_provenance import quote_words

    for i, comment in enumerate(("", "  to the east  ")):
        block = {"quiz_id": "late-iris", "state": "answered", "answered_after_terminal": True,
                 "options": ["Open the iris"], "answered_index": 0, "comment": comment}
        [row] = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(i+1), "text": comment or "1. Open the iris",
                                 "late_answer": {"task_id": "iris-keeper", "quiz_id": "late-iris",
                                                 "answer_snapshot": {"task_id": "iris-keeper", "quiz": block}}}])
        assert quote_words(row) == comment
        assert check_quotes(tmp_path, [{"address": addr(row), "speaker": "human", "text": "Open the iris"}]) == (False, 0)
        if comment:
            assert check_quotes(tmp_path, [{"address": addr(row), "speaker": "human", "text": comment}]) == (True, None)


def test_a_legacy_form_preserves_field_boundaries_without_offering_a_quote(tmp_path):
    from ouroboros.dialogue_provenance import quote_words

    values = {"from": "  at\nmoonrise", "to": "sunset  "}
    press = {"task_id": "reed-desk", "card_id": "card_2a2b2c2d2e2f3031", "request_id": "reed-form",
             "submission": {"label": "Submit", "title": "Reed dates", "values": values}}
    [row] = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(1),
                             "text": "Reed dates\nfrom:   at\nmoonrise\nto: sunset  ", "card_press": press}])
    from ouroboros.answer_facts import living_card_input

    fact = living_card_input(row, tmp_path)
    assert fact["reply_to"]["submitted_values"] == values
    assert "entered_fields" not in fact["reply_to"]
    for words in ("moonrise\nsunset", "at\nmoonrise", "sunset  ", "Submit"):
        assert check_quotes(tmp_path, [{"address": addr(row), "speaker": "human", "text": words}]) == (False, 0)
    assert quote_words(row, tmp_path) == ""


def test_a_form_recorded_without_its_typed_fields_is_never_quoted_as_my_humans_words(tmp_path):
    """A press saved before the host kept which fields were typed (#3769), or one a page made without saying: its row
    stays readable, its values data; a quote may not take them as my human's words."""
    values = {"tea": "Молочный улун", "note": "без льда"}
    press = {"task_id": "tea-desk", "card_id": "card_3a3b3c3d3e3f4041", "request_id": "tea-form",
             "submission": {"label": "Order", "title": "Tea", "values": values}}
    [row] = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(1),
                             "text": "Tea\ntea: Молочный улун\nnote: без льда", "card_press": press}])
    for words in ("без льда", "Молочный улун", "Order"):
        assert check_quotes(tmp_path, [{"address": addr(row), "speaker": "human", "text": words}]) == (False, 0)


# --- a fold's receipt: the committed record and the store only (memory_fold_receipt) ---------------------------------

def _room_rows(root: pathlib.Path) -> list:
    return chat(root, [{"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Please look at the cache misses.",
                        "client_message_id": "c1"},
                       {"chat_id": 1, "direction": "out", "ts": ts(2), "text": "The misses come from the facts row."}])


def test_a_pages_receipt_counts_the_distinct_works_of_its_rows_not_their_task_ids(tmp_path):
    rows = chat(tmp_path, [
        {"chat_id": 1, "direction": "in", "ts": ts(1), "text": "Please check the build", "client_message_id": "m1"},
        {"chat_id": 1, "direction": "system", "ts": ts(3), "type": "task_summary", "task_id": "kidA0001",
         "root_task_id": "taskA001", "summary_kind": "host_task_facts", "status": "done", "text": "Child done."},
        {"chat_id": 1, "direction": "system", "ts": ts(4), "type": "task_summary", "task_id": "kidA0002",
         "root_task_id": "taskA001", "summary_kind": "host_task_facts", "status": "done", "text": "Child done too."},
        {"chat_id": 1, "direction": "system", "ts": ts(5), "type": "task_summary", "task_id": "taskA001",
         "summary_kind": "host_task_facts", "status": "failed", "text": "Host facts for taskA001."}])
    reply = write(ctx_for(tmp_path), kind="page", text="I found the build red.",
                  covers={"from": addr(rows[0]), "to": addr(rows[-1])}, told=[addr(rows[0])])
    assert reply["effect"].split("\n")[:2] == ["this page covers rows by room: 1 (4); 0 notes; 1 work among its rows",
                                                "the page's own words: 6 tokens; its 4 rows' own words: 22 tokens"]
    assert not re.search(r"view|drew|itemized|capture", reply["effect"].replace(CLOSE, ""))  # no claim about the view


def test_a_notes_only_page_prints_no_rows_figure_and_no_receipt_promises_a_figure_a_roomy_start_lacks(tmp_path):
    note = write(ctx_for(tmp_path), kind="note", text="Keep the cache marker after the facts row.")["node_id"]
    effect = write(ctx_for(tmp_path), kind="page", text="Noted.", covers={"note_ids": [note]})["effect"]
    assert effect.split("\n")[:2] == ["this page covers rows by room: none; 1 note; 0 works among its rows",
                                       "the page's own words: 2 tokens"]
    # A roomy Max, Low, Nano or an unknown window prices no telling: the closing clause names its condition.
    assert "an integrating start whose gate prices a shortest telling shows it in its facts" in CLOSE
    assert "the next integrating start's facts show" not in CLOSE
    # It says in story terms what later starts hold, and that this task's own view came before the write (a restored
    # task's too, whose view its restore captured); it no longer closes on "unchanged".
    assert ("Later integrating starts hold my story with this write's effect, each telling in place of what it tells"
            in CLOSE and "this task's own view was captured before this write" in CLOSE)
    assert "this task's view is unchanged by it" not in CLOSE


def test_decisions_name_the_signer_the_status_the_store_checked_and_what_their_record_released(tmp_path):
    rows = _room_rows(tmp_path)
    store = ChronicleStore(tmp_path)
    store.ensure_activated(wait=True)
    ctx = ctx_for(tmp_path)
    draft = store.publish_page(room_id="1", text="Light's telling.", author=LIGHT,
                               covers={"rows": [sha(rows[0])], "stream_span": [0, 0]}).record["id"]
    accepted = write(ctx, kind="decision", target_id=draft, accepted=True, reason="mine now")["effect"]
    assert accepted.split("\n")[0] == f"accepted: the page {draft} by Light (it was draft) is accepted"
    withdrawn = write(ctx, kind="decision", target_id=draft, accepted=False, reason="back")["effect"]
    assert withdrawn.split("\n")[0] == (f"withdrawn: the page {draft} by Light (it was accepted) is withdrawn; the 1 "
                                         "row and 0 notes it sealed are released")
    candidate = store.publish_page(room_id="1", text="A candidate.", author=LIGHT, metadata={"candidate": True},
                                   covers={"rows": [sha(rows[1])], "stream_span": [1, 1]}).record["id"]
    assert write(ctx, kind="decision", target_id=candidate, accepted=False, reason="no")["effect"].split("\n")[0] == (
        f"rejected: the page {candidate} by Light (it was candidate) is rejected; as a candidate it sealed none of its 1 row")


def test_a_parts_withdrawal_and_a_helpers_rejected_draft_part_name_the_members_they_release(tmp_path):
    rows = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(n), "text": f"Matter {n}.", "client_message_id": f"c{n}"}
                           for n in range(1, 5)])
    ctx = ctx_for(tmp_path)
    pages = [write(ctx, kind="page", text=f"Matter {n} done.", **one(r))["node_id"]
             for n, r in enumerate(rows)]
    store = ChronicleStore(tmp_path)
    mine = write(ctx, kind="part", text="Two matters.", member_ids=pages[:2], expected_sequence=store.room_head("1"))
    assert mine["effect"].split("\n")[:2] == ["this part folds 2 records by room: 1 (2)",
                                               "the part's own words: 4 tokens; its 2 members' own words: 8 tokens; "
                                               "their lead sentences alone: 0 tokens; 2 of 2 carry no lead mark"]
    out = write(ctx, kind="decision", target_id=mine["node_id"], accepted=False, reason="unfold")["effect"]
    assert out.split("\n")[0] == (f"withdrawn: the part {mine['node_id']} by root, task root0001 (it was final) is "
                                   "withdrawn; its 2 members are released")
    light = store.publish_part(room_id="1", text="Light folds two.", member_ids=pages[2:], author=LIGHT,
                               expected_sequence=store.room_head("1")).record["id"]
    out = write(ctx, kind="decision", target_id=light, accepted=False, reason="mine differ")["effect"]
    assert out.split("\n")[0] == (f"rejected: the part {light} by Light (it was draft) is rejected; its 2 members are "
                                   "released")


def test_a_parts_receipt_states_its_members_lead_sentences_and_how_many_carry_no_lead_mark(tmp_path):
    """From the committed members alone, the record's own two facts for each (``_own_size``): their lead sentences
    alone in tokens, and how many carry no ``metadata.lead_rule`` (no lead sentence can stand for them). The count is
    always printed, "0 of K" included; nothing says how any view drew a member."""
    from ouroboros import memory_floor as floor, tool_call_log as calls

    rows = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(n), "text": f"Matter {n}.", "client_message_id": f"c{n}"}
                           for n in range(1, 7)])
    ctx, texts, pages = ctx_for(tmp_path), [], []
    for n, row in enumerate(rows):
        texts.append(f"Matter {n} was settled on the second try. The first try lost the rows and the cache.")
        with calls.invocation_scope({} if n == 2 else {"chronicle_lead_rule": 1}):  # the third page is unmarked
            pages.append(write(ctx, kind="page", text=texts[-1], **one(row))["node_id"])
    lead = floor.view_tokens(mv.first_sentence(texts[0]))
    assert lead < floor.view_tokens(texts[0])
    store = ChronicleStore(tmp_path)
    mixed = write(ctx, kind="part", text="Four matters.", member_ids=pages[:4], expected_sequence=store.room_head("1"))
    assert mixed["effect"].split("\n")[1].endswith(f"; their lead sentences alone: {3 * lead:,} tokens; 1 of 4 carry no lead mark")
    marked = write(ctx, kind="part", text="Two matters.", member_ids=pages[4:], expected_sequence=store.room_head("1"))
    assert marked["effect"].split("\n")[1].endswith(f"; their lead sentences alone: {2 * lead:,} tokens; 0 of 2 carry no lead mark")
    assert not any(word in mixed["effect"] + marked["effect"] for word in ("stood as", "stands as"))
    # A corrected member's lead is its own opening, never the signed correction beside it (as the view draws it).
    row = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(9), "text": "Gauge.", "client_message_id": "c9"}])[0]
    with calls.invocation_scope({"chronicle_lead_rule": 1}):
        opening = write(ctx, kind="page", text="Recalibrated the gauge", **one(row))
    assert write(ctx, kind="correction", target_id=opening["node_id"], text="The reference weight was verified later.")["ok"]
    fixed = write(ctx, kind="part", text="The gauge.", member_ids=[opening["node_id"]], expected_sequence=store.room_head("1"))
    assert fixed["effect"].split("\n")[1].endswith(f"their lead sentences alone: "
                                                   f"{floor.view_tokens('Recalibrated the gauge'):,} tokens; 0 of 1 carry no lead mark")


def test_a_member_whose_lookup_fails_prints_size_not_read_never_zero(tmp_path, monkeypatch):
    from ouroboros import memory_floor as floor, tool_call_log as calls
    from ouroboros.memory_fold_receipt import part_lines

    rows = _room_rows(tmp_path)
    ctx = ctx_for(tmp_path)
    with calls.invocation_scope({"chronicle_lead_rule": 1}):  # marked: each has a lead sentence a lost read would hide
        pages = [write(ctx, kind="page", text="Source words here.", **one(r))["node_id"]
                 for r in rows]
    real = ChronicleStore.get
    # Lose a lookup only while reading the receipt. Publication requires a real, known source revision.
    from ouroboros import memory_fold_receipt as receipts
    missing, read_sizes = {pages[0]}, receipts._read

    def read_back(store, refs):
        with monkeypatch.context() as receipt:
            receipt.setattr(ChronicleStore, "get", lambda self, ident: None if ident in missing else real(self, ident))
            return read_sizes(store, refs)

    monkeypatch.setattr(receipts, "_read", read_back)
    effect = write(ctx, kind="account", text="About both.", sources=pages)["effect"]
    assert effect.split("\n")[1] == "the account's own words: 4 tokens; its 2 sources' own words: 5 tokens, 1 size not read"
    # A part's lead clause covers the members read and names the one not read; when none is read, no count at all.
    store = ChronicleStore(tmp_path)
    part = write(ctx, kind="part", text="Both.", member_ids=pages, expected_sequence=store.room_head("1"))
    lead = floor.view_tokens("Source words here.")
    assert part["effect"].split("\n")[1].endswith(f"its 2 members' own words: 5 tokens, 1 size not read; their lead "
                                                  f"sentences alone: {lead:,} tokens, 1 size not read; 0 of 1 read "
                                                  "carry no lead mark")
    missing.update(pages)
    effect = write(ctx, kind="account", text="Again.", sources=pages)["effect"]
    assert effect.split("\n")[1].endswith("its 2 sources' own words: size not read")
    assert part_lines(store, store.get(part["node_id"]))[1].endswith(
        "its 2 members' own words: size not read; their lead sentences alone: size not read")


def test_a_row_read_whole_that_has_no_words_is_zero_tokens_and_only_a_bodiless_row_is_unread():
    from ouroboros.memory_fold_receipt import _row_words

    assert _row_words({"text": ""}) == 0
    assert _row_words({"text_chars": 40}) > 0
    assert _row_words({}) is None


def test_a_pages_rows_are_measured_as_their_reader_shows_them_a_programs_note_by_its_body(tmp_path):
    from ouroboros.dialogue_provenance import recorded_author, render_row_text
    from ouroboros.memory_floor import view_tokens

    body = "The comparison of the two builds is ready: " + "the second one is faster on every bench. " * 12
    row = {"chat_id": 1, "ts": ts(3), "direction": "in", "role": "system", "system_type": "agent_note_received",
           "text": "Program message received.", "agent_note_text": body, "declared_author": recorded_author("Bench")}
    chat(tmp_path, [row])
    effect = write(ctx_for(tmp_path), kind="page", text="Read.", covers={"from": addr(row), "to": addr(row)})["effect"]
    size = view_tokens(render_row_text(row))
    assert size > 3 * view_tokens(row["text"]) and f"its 1 row's own words: {size:,} tokens\n" in effect


def test_a_source_that_is_a_decision_or_a_selection_is_measured_by_its_reason(tmp_path):
    from ouroboros.memory_floor import view_tokens

    ctx = ctx_for(tmp_path)
    page, other = (write(ctx, kind="page", text="Told.", **one(r))["node_id"]
                   for r in _room_rows(tmp_path))
    reason = "I tell this matter again in a later page with the owner's correction beside it."
    decision = write(ctx, kind="decision", target_id=page, accepted=False, reason=reason)["node_id"]
    account = write(ctx, kind="account", text="About it.", sources=[other])["node_id"]
    selection = write(ctx, kind="selection", target_id=account, replaces=[other], reason=reason)["node_id"]
    for source in (decision, selection):
        effect = write(ctx, kind="account", text="Why.", sources=[source])["effect"]
        assert f"its 1 source's own words: {view_tokens(reason):,} tokens\n" in effect, effect


def test_member_reads_look_records_up_by_id_and_never_capture_the_whole_index(tmp_path, monkeypatch):
    from ouroboros import chronicle_store

    ctx = ctx_for(tmp_path)
    pages = [write(ctx, kind="page", text="Source words here.", **one(r))["node_id"]
             for r in _room_rows(tmp_path)]
    captures, real = [], chronicle_store.capture
    monkeypatch.setattr(chronicle_store, "capture", lambda *a, **k: (captures.append(1), real(*a, **k))[1])
    part = write(ctx, kind="part", text="Both.", member_ids=pages, expected_sequence=ChronicleStore(tmp_path).room_head("1"))
    account = write(ctx, kind="account", text="Both again.", sources=pages)
    assert "its 2 members' own words: " in part["effect"] and "its 2 sources' own words: " in account["effect"]
    assert captures == []


@pytest.mark.parametrize("kind, marked", [("page", False), ("page", True), ("part", False), ("part", True),
                                          ("account", False), ("account", True), ("decision", False), ("decisions", False)])
def test_a_receipt_read_that_fails_after_the_commit_answers_saved_with_the_record(tmp_path, monkeypatch, kind, marked):
    from ouroboros import memory_fold_receipt as fr, tool_call_log as calls

    rows = _room_rows(tmp_path)
    ctx = ctx_for(tmp_path)
    page = write(ctx, kind="page", text="A page.", **one(rows[0]))["node_id"]
    head = ChronicleStore(tmp_path).room_head("1")
    if kind == "page":
        monkeypatch.setattr(fr, "_own_size", lambda *_a, **_k: (_ for _ in ()).throw(OSError("unreadable")))
    elif kind == "part":  # the members' reads by id, after the part is saved
        monkeypatch.setattr(fr, "_read", lambda *_a: (_ for _ in ()).throw(OSError("index unreadable")))
    elif kind == "decisions":
        monkeypatch.setattr(ChronicleStore, "targeting", lambda *_a: (_ for _ in ()).throw(OSError("index unreadable")))
    else:  # every read by id once the record is saved (the read floor reads an account's sources before it)
        saved, get, commit = [], ChronicleStore.get, ChronicleStore._commit

        def committed(self, *a, **kw):
            result = commit(self, *a, **kw)
            saved.append(result)
            return result

        monkeypatch.setattr(ChronicleStore, "_commit", committed)
        monkeypatch.setattr(ChronicleStore, "get", lambda self, ident: (_ for _ in ()).throw(OSError("index unreadable"))
                            if saved else get(self, ident))
    args = {"page": dict(text="Next.", **one(rows[1])),
            "part": dict(text="One.", member_ids=[page], room_id="1", expected_sequence=head),
            "account": dict(text="About it.", sources=[page]),
            "decisions": dict(target_ids=[page], accepted=False, reason="back"),
            "decision": dict(target_id=page, accepted=False, reason="back")}[kind]
    if kind == "decisions":
        kind = "decision"
    with calls.invocation_scope({"chronicle_lead_rule": 1} if marked else {}):
        reply = write(ctx, kind=kind, **args)
    if "target_ids" in args:
        assert reply["decided"] == [page]
    fact = [UNMARKED] if kind in ("page", "part", "account") and not marked else []  # the committed record's own fact survives
    assert reply["ok"] and reply["effect"] == "\n".join([
        f"saved: {kind} {reply['node_id']}; the rest of this receipt could not be read back (OSError); "
        f"memory_read(node_id='{reply['node_id']}') prints what it recorded", *fact, CLOSE])
    monkeypatch.undo()
    assert ChronicleStore(tmp_path).get(reply["node_id"])["kind"] == kind


def test_a_batch_reports_its_own_decisions_when_another_writer_has_already_withdrawn_one(tmp_path, monkeypatch):
    rows, ctx = _room_rows(tmp_path), ctx_for(tmp_path)
    store = ChronicleStore(tmp_path)
    store.ensure_activated(wait=True)
    drafts = [store.publish_page(room_id="1", text="Draft.", author=LIGHT,
                                 covers={"rows": [sha(row)], "stream_span": [i, i]}).record["id"]
              for i, row in enumerate(rows)]
    publish, read, readers = ChronicleStore.publish, ChronicleStore.targeting, []

    def withdraw(self, records, **kwargs):
        result = publish(self, records, **kwargs)
        assert result.ok and store.decide(drafts[0], False, WRITER, "back").ok
        self._wait.ended = "finalize_requested"
        return result

    def history(self, *args, **kwargs):
        readers.append(self._wait)
        return read(self, *args, **kwargs)

    monkeypatch.setattr(ChronicleStore, "publish", withdraw)
    monkeypatch.setattr(ChronicleStore, "targeting", history)
    monkeypatch.setattr(ChronicleStore, "_current", lambda self, **kwargs: None)  # every receipt read takes the lock
    reply = write(ctx, kind="decision", target_ids=drafts, accepted=True, reason="mine now")
    assert reply["ok"] and reply["decided"] == drafts
    assert readers == [None, None]
    assert reply["effect"].splitlines()[:2] == [f"accepted: the page {d} by Light (it was draft) is accepted" for d in drafts]
    assert [d["accepted"] for d in store.records(kinds=["decision"])] == [True, True, False]


@pytest.mark.parametrize("kind", ["page", "telling"])
@pytest.mark.parametrize("selector", ["note", "room", "conversation"])
def test_the_writers_nested_reads_share_its_wait_and_its_receipt_does_not(tmp_path, monkeypatch, kind, selector):
    if selector == "note":
        ctx = ctx_for(tmp_path)
        note = write(ctx, kind="note", text="Source.")["node_id"]
        covers, target = {"note_ids": [note]}, {"node_id": note}
    elif selector == "conversation":  # a Place also needs a conversation key for the telling's scope
        [row] = chat(tmp_path, [_github_row("repo.1", "i1", 1, "first issue")])
        ctx = ctx_for(tmp_path, current_chat_id=row["chat_id"])
        covers, target = {"to": addr(row), "conversation": True}, {"address": addr(row)}
    else:
        # The opening was named by a finish. Its unread host fact goes with it only if the work really ended.
        row = _room_rows(tmp_path)[0]
        [end] = chat(tmp_path, [{"chat_id": 1, "ts": ts(3), "text": "Done.", "direction": "system", "type": "task_summary",
                                 "task_id": "done0001", "root_task_id": "done0001", "summary_kind": "terminal_root_projection",
                                 "status": "completed", "outcome_phase": "done", "terminal_origin": "model_final",
                                 "outcome_authority": "canonical_task_result_after_finalization",
                                 "read_spans": {"told": ["#" + sha(row)[:12]]}}])
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1,
                          task_metadata={"origin_message_ref": chat_chain.row_address(row)})
        covers, target = {"to": addr(end)}, {"address": addr(row)}
    mark = json.loads(_memory_mark(ctx, text="Revisit this source.", **target))["mark_id"]
    args = {"covers": covers} if kind == "page" else {"over": [covers]}
    store, publishing = ChronicleStore(tmp_path), ChronicleStore._publishing
    before, reads = store.log_path.stat().st_size, []

    def observe(self, wait_sec=None):
        if wait_sec is None:
            reads.append((self._wait, self.log_path.stat().st_size == before))
        return publishing(self, wait_sec)

    monkeypatch.setattr(ChronicleStore, "_current", lambda self, **kwargs: None)
    monkeypatch.setattr(ChronicleStore, "_publishing", observe)
    reply = write(ctx, kind=kind, text="Covered.", **args)
    assert reply["ok"] and mark in reply["effect"] and "Revisit this source." in reply["effect"], reply
    if selector == "room":
        assert reply["rows"] == 2 and "done0001 (completed)" in reply["effect"]
    wait = reads[0][0]
    assert wait is not None and len(reads) > 2 and (None, False) in reads
    assert all(seen is (wait if preparing else None) for seen, preparing in reads), reads
    assert "could not be read back" not in reply["effect"]


def test_a_room_that_changed_in_the_pause_refuses_the_write_based_on_its_old_head(tmp_path, monkeypatch):
    ctx, store, _ids = _work(tmp_path)
    note = store.write_note(room_id="1", task_id="root0001", text="a note", author=WRITER).record
    with contextlib.ExitStack() as reader:
        reader.enter_context(store._index())

        def meanwhile(n):
            reader.close()
            assert store.correct(note["id"], "another's", WRITER).ok

        pauses = _Pauses(monkeypatch, meanwhile)
        refused = json.loads(_chronicle_write(ctx, kind="correction", target_id=note["id"], text="mine",
                                              expected_sequence=note["sequence"]))
    assert not refused["ok"] and refused["reason"] == "revision_conflict" and len(pauses.slept) == 1
    assert [record["text"] for record in store.records() if record["kind"] == "correction"] == ["another's"]


@pytest.mark.parametrize("slow", ["selection", "trial"])
def test_a_slow_page_can_finish_after_the_wait_if_the_lock_is_free(tmp_path, monkeypatch, slow):
    ctx, rows = ctx_for(tmp_path), _room_rows(tmp_path)
    store = ChronicleStore(tmp_path)
    write(ctx, kind="note", text="Another entry.")
    method = "publish_page" if slow == "selection" else "_trial"
    original = getattr(ChronicleStore, method)

    def expensive(self, *args, **kwargs):
        pauses.now += 75
        return original(self, *args, **kwargs)

    with contextlib.ExitStack() as reader:
        reader.enter_context(store._index())
        if slow == "selection":
            # Start the allowance during activation, before the writer selects its page.
            _leave_index_behind(store)
        pauses = _Pauses(monkeypatch, lambda n: reader.close())
        monkeypatch.setattr(ChronicleStore, method, expensive)
        answer = write(ctx, kind="page", text="Kept.", **one(rows[0]))
    assert answer["ok"] and len(pauses.slept) == 1 and pauses.now > 60
    assert len(store.records(kinds=["page"])) == 1


def test_a_live_call_and_a_host_writer_try_once(tmp_path, monkeypatch):
    ctx, store, _ids = _work(tmp_path, execution_transport={"kind": "live_conversation"})
    live = coverage._writing_store(ctx, tmp_path)
    attempts, pauses = [], _Pauses(monkeypatch)

    def held(_path, *, timeout_sec, outcome, **_options):
        attempts.append(timeout_sec)
        outcome.update(reason="contention")

    monkeypatch.setattr(chronicle_store, "acquire_exclusive_file_lock", held)
    for writer in (store, live, coverage._activated(tmp_path)):
        with pytest.raises(TimeoutError):
            writer.write_note(room_id="1", task_id="root0001", text="once", author=WRITER)
    assert not store.extend_tail(None, [], {}, wait_sec=0)
    monkeypatch.setattr(ChronicleStore, "_current", lambda self: None)
    with pytest.raises(TimeoutError):
        store.records()
    assert attempts == [10, 10, 10, 0, 10] and not pauses.slept
