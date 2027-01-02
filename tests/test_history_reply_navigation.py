"""Exact quoted-row navigation through the production store and history endpoint.

An address, never the quote's words/task/chat label, supplies identity. These cases
deliberately put its home outside the quoting task's room and duplicate its origin in
another room. A successful page must bind the SAME stored history id after conversion.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store as ds
from ouroboros.chat_chain import format_address, row_address
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateway.history_contracts import ChatHistoryResponse
from ouroboros.gateway.schema import validate_ingress
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.store import StoreError
from tests import _dialogue as dialogue_test
from tests._dialogue import healthy_main_fixture  # noqa: F401 -- the "healthy_main" fixture
from tests._history_navigation import _found, _read
from tests.test_history_around import _say, _ts


def _save(root, *, stream="chat", **fields):
    row = {"chat_id": 1, "ts": _ts(40), "direction": "in", "text": "Same words", **fields}
    ds.append(root, stream, row)
    return row, format_address(row_address(row))


def _origin(row):
    return build_owner_message_ref(chat_id=row["chat_id"], client_message_id=row.get("client_message_id", ""),
                                   ts=row["ts"], text=row["text"])


def test_old_owner_row_without_task_uses_exact_identity_and_continues_older(tmp_path):
    _say(tmp_path, 0, 40)
    _, address = _save(tmp_path, client_message_id="source")
    _, other = _save(tmp_path, client_message_id="same-words-same-time")
    _say(tmp_path, 50, 400)
    assert address != other
    assert address not in {row.get("row_address") for row in _read(tmp_path)[1]["messages"]}
    page = _found(tmp_path, address)
    assert len(page["messages"]) == 8
    assert "after_cursor" not in page and page["has_more"]
    assert page["anchor"]["history_id"] != _found(tmp_path, other)["anchor"]["history_id"]
    assert _read(tmp_path, cursor=page["page_cursor"])[1]["messages"] == page["messages"]
    older = _read(tmp_path, cursor=page["next_cursor"])[1]
    assert max(row["history_position"]["offset"] for row in older["messages"]) < min(
        row["history_position"]["offset"] for row in page["messages"])


def test_home_is_written_room_even_when_quoting_task_uses_it_as_another_origin(tmp_path):
    a, b = [create_project(tmp_path, name) for name in ("triage", "s1")]
    row, address = _save(tmp_path, chat_id=a["chat_id"], client_message_id="owner-a")
    bind_task_to_project(tmp_path, "s1-task", b["id"], origin={"ref": _origin(row), "text": row["text"]})
    status, page = _read(tmp_path, around=address)
    assert status == 200 and page["anchor"] == {"state": "moved", "row_address": address, "chat_id": a["chat_id"]}
    assert page["messages"] == [] and page["page_cursor"] is None
    a_page, b_page = _found(tmp_path, address, a["chat_id"]), _found(tmp_path, address, b["chat_id"])
    assert a_page["anchor"]["history_id"] == b_page["anchor"]["history_id"]


SCOPE = "scope-frozen-at-apply"  # a serving generation's frozen data-profile scope (#3294)


def _scoped_read(root, scope, **params):
    """The endpoint's read as a scoped document makes it: ``app.state.served_ui`` names the serving
    generation's frozen scope (#3294), whose marker the browser demands on every successful page."""
    query = {"chat_id": "1", **{key: str(value) for key, value in params.items()}}
    request = SimpleNamespace(query_params=query, app=SimpleNamespace(
        state=SimpleNamespace(served_ui=SimpleNamespace(serving_profile_scope=lambda: scope))))
    response = asyncio.run(make_chat_history_endpoint(root)(request))
    return response.status_code, json.loads(response.body)


def test_every_successful_answer_of_an_exact_read_carries_the_serving_scope(tmp_path):
    """The non-found exact answers ("moved": the row lives in another room; "absent": both sources
    complete) are successful pages of the same endpoint as the found page, so a scoped document
    consumes them only when each carries its serving generation's marker (#3294: the browser refuses
    a 200 whose marker differs or is absent); a scopeless generation invents none."""
    home, other = [create_project(tmp_path, name) for name in ("home", "other-origin")]
    row, address = _save(tmp_path, chat_id=home["chat_id"], client_message_id="original")
    bind_task_to_project(tmp_path, "other", other["id"], origin={"ref": _origin(row), "text": row["text"]})
    missing = address[:-12] + "000000000000"
    for around, state in ((address, "moved"), (missing, "absent")):
        status, page = _scoped_read(tmp_path, SCOPE, around=around)
        assert status == 200 and page["anchor"]["state"] == state, page
        assert page["profile_scope"] == SCOPE, page
    status, found = _scoped_read(tmp_path, SCOPE, chat_id=home["chat_id"], around=address)
    assert status == 200 and found["anchor"]["state"] == "found" and found["profile_scope"] == SCOPE
    for around in (address, missing):  # a rootless generation before apply: no marker is invented
        status, page = _scoped_read(tmp_path, "", around=around)
        assert status == 200 and "profile_scope" not in page, page
    assert "profile_scope" not in _read(tmp_path, around=address)[1]  # no served_ui: unchanged


def test_conversion_after_quote_moves_exact_history_id_not_earliest_task_row(tmp_path):
    _save(tmp_path, ts=_ts(39), task_id="converted", direction="out", text="First task row")
    _, address = _save(tmp_path, task_id="converted", direction="out", text="The referenced row")
    before = _found(tmp_path, address)["anchor"]["history_id"]
    x = create_project(tmp_path, "converted-room")
    bind_task_to_project(tmp_path, "converted", x["id"], origin={"absent": "system"})
    assert _read(tmp_path, around=address)[1]["anchor"]["chat_id"] == x["chat_id"]
    after = _found(tmp_path, address, x["chat_id"])
    assert after["anchor"]["history_id"] == before
    task = _read(tmp_path, chat_id=x["chat_id"], around="task:converted")[1]
    assert task["anchor"]["history_id"] != before, "task references deliberately keep task semantics"


@pytest.mark.parametrize("chat_state", ["missing", "mismatch", "unreadable"])
def test_available_progress_survives_every_chat_lookup_miss(tmp_path, chat_state, monkeypatch):
    if chat_state == "importing":
        from ouroboros import dialogue_import
        dialogue_test.seed(tmp_path, archives={"chat_20261013T110000.jsonl": [{
            "chat_id": 1, "ts": _ts(1), "direction": "in", "text": "archive"}]})
        dialogue_import.cutover(tmp_path)
    row, address = _save(tmp_path, stream="progress", direction="out", task_id="narrator", narration=True)
    if chat_state == "mismatch":
        _save(tmp_path, text="A different chat row at that same timestamp")
    if chat_state == "unreadable":
        original = ds.rows_by_identity
        def rows(root, chat_id, ts, *, stream="chat"):
            if stream == "chat":
                raise StoreError("injected chat read failure")
            return original(root, chat_id, ts, stream=stream)
        monkeypatch.setattr(ds, "rows_by_identity", rows)
    page = _found(tmp_path, address)
    assert page["anchor"]["history_id"].startswith("progress:")
    assert "chat_around_unpositioned" in page["window"]["truncated_by"]


def test_both_complete_missing_sources_are_absent_but_partial_import_retries(tmp_path):
    from ouroboros import dialogue_import
    row = {"chat_id": 1, "ts": _ts(40), "direction": "in", "text": "not imported yet"}
    address = format_address(row_address(row))
    dialogue_test.seed(tmp_path, archives={"chat_20261013T110000.jsonl": [row]})
    dialogue_import.cutover(tmp_path)
    status, page = _read(tmp_path, around=address)
    assert status == 503 and page["reason_code"] == "migrating"
    dialogue_test.import_all(tmp_path)
    _found(tmp_path, address)
    missing = address[:-12] + "000000000000"
    assert _read(tmp_path, around=missing)[1]["anchor"]["state"] == "absent"


def test_unknown_progress_is_not_hidden_by_a_complete_chat_miss(tmp_path, monkeypatch):
    _, address = _save(tmp_path)
    missing = address[:-12] + "000000000000"
    original = ds.rows_by_identity
    def rows(root, chat_id, ts, *, stream="chat"):
        if stream == "progress":
            raise StoreError("injected progress read failure")
        return original(root, chat_id, ts, stream=stream)
    monkeypatch.setattr(ds, "rows_by_identity", rows)
    status, page = _read(tmp_path, around=missing)
    assert status == 503 and page["reason_code"] == "history_source_unavailable"
    _found(tmp_path, address)  # symmetric: an available exact chat match survives this failure


@pytest.mark.parametrize("lifecycle", ["deleting", "tombstoned"])
def test_inactive_home_does_not_fall_back_to_another_origin_room(tmp_path, lifecycle):
    from ouroboros.projects_registry import begin_project_deletion, complete_project_deletion
    a, b = [create_project(tmp_path, name) for name in ("home", "other-origin")]
    row, address = _save(tmp_path, chat_id=a["chat_id"], client_message_id="original")
    bind_task_to_project(tmp_path, "other", b["id"], origin={"ref": _origin(row), "text": row["text"]})
    begin_project_deletion(tmp_path, a["id"])
    if lifecycle == "tombstoned":
        complete_project_deletion(tmp_path, a["id"])
    for chat in (1, a["chat_id"]):
        status, page = _read(tmp_path, chat_id=chat, around=address)
        assert status == 200 and page["anchor"]["state"] == "unavailable"
        assert page["messages"] == []


@pytest.mark.parametrize("chat", [0, -100])
def test_existing_hidden_rows_are_unavailable_not_absent(tmp_path, chat):
    _, address = _save(tmp_path, chat_id=chat)
    status, page = _read(tmp_path, around=address)
    assert status == 200 and page["anchor"]["state"] == "unavailable"


def test_retained_context_cannot_replace_missing_original(tmp_path):
    project = create_project(tmp_path, "retained")
    row = {"chat_id": 1, "ts": _ts(40), "direction": "in", "text": "Only a retained copy", "client_message_id": "retained"}
    bind_task_to_project(tmp_path, "retained-task", project["id"], origin={"ref": _origin(row), "text": row["text"]})
    ds.append(tmp_path, "chat", {"chat_id": 1, "ts": _ts(41), "direction": "in", "text": "other"})
    address = format_address(row_address(row))
    assert _read(tmp_path, chat_id=project["chat_id"], around=address)[1]["anchor"]["state"] == "absent"


@pytest.mark.parametrize("kind", ["project_completion_summary", "steer_not_delivered"])
def test_pinned_main_and_origin_notices_keep_their_authoritative_home(tmp_path, kind):
    project = create_project(tmp_path, "bound")
    bind_task_to_project(tmp_path, "bound-task", project["id"], origin={"absent": "system"})
    _, address = _save(tmp_path, task_id="bound-task", direction="system", type=kind)
    page = _found(tmp_path, address)
    assert page["anchor"]["chat_id"] == 1
    assert _read(tmp_path, chat_id=project["chat_id"], around=address)[1]["anchor"]["chat_id"] == 1


def test_a_project_works_main_notice_is_found_in_main_and_its_project_and_homes_there(tmp_path):
    """One row in two rooms (ARCHITECTURE §3.1 "Room contract"): found where asked in either; from an
    unrelated room its home is its work's Project, never ambiguous."""
    project, other = create_project(tmp_path, "bound"), create_project(tmp_path, "other")
    bind_task_to_project(tmp_path, "bound-task", project["id"], origin={"absent": "system"})
    _, address = _save(tmp_path, task_id="bound-task", direction="out", type="main_notice")
    assert _found(tmp_path, address)["anchor"]["chat_id"] == 1
    found = _read(tmp_path, chat_id=project["chat_id"], around=address)[1]["anchor"]
    assert found["state"] == "found" and found["chat_id"] == project["chat_id"]
    moved = _read(tmp_path, chat_id=other["chat_id"], around=address)[1]["anchor"]
    assert moved["state"] == "moved" and moved["chat_id"] == project["chat_id"]


def test_a_next_attempt_moved_alone_leaves_its_earlier_attempts_helper_line_found_in_main(tmp_path):
    """Turn into project binds one task (project_placement.move_task_to_project), and the room rule walks task, parent,
    root, never a Continue edge (projects_registry.RoomResolver). So when only the next attempt moved, the earlier one and
    its helper's exact line stay Main's: found there, and moved to Main from the Project; the next attempt's own rows are
    its Project's, the Main row it wrote before the move included."""
    _say(tmp_path, 0, 20)

    def put(stream, **row):
        ds.append(tmp_path, stream, row)
        return format_address(row_address(row))
    put("chat", chat_id=1, ts=_ts(31), direction="out", task_id="w-a", text="Sorting the intake list.")
    line = put("progress", chat_id=1, ts=_ts(32), task_id="w-ah", parent_task_id="w-a", root_task_id="w-a",
               content="The third detail differs from the list.")
    put("chat", chat_id=1, ts=_ts(33), direction="out", task_id="w-a", system_type="task_summary", text="List sorted.",
        continued_by={"state": "admitted", "successor_task_id": "w-b"})
    written = put("chat", chat_id=1, ts=_ts(34), direction="out", task_id="w-b", text="Continuing with the corrected list.")
    project = create_project(tmp_path, "alpha")
    bind_task_to_project(tmp_path, "w-b", project["id"], origin={"absent": "system"})
    alpha = project["chat_id"]
    assert _found(tmp_path, line)["anchor"]["history_id"]
    seen = {(chat, around): _read(tmp_path, chat_id=chat, around=around)[1]["anchor"]["state"] for chat, around in (
        (alpha, line), (1, written), (1, "task:w-ah"), (1, "task:w-a"), (1, "task:w-b"), (alpha, "task:w-a"), (alpha, "task:w-b"))}
    assert seen == {(alpha, line): "moved", (1, written): "moved", (1, "task:w-ah"): "found", (1, "task:w-a"): "found",
                    (1, "task:w-b"): "moved", (alpha, "task:w-a"): "moved", (alpha, "task:w-b"): "found"}, seen
    assert [_read(tmp_path, chat_id=alpha, around=line)[1]["anchor"]["chat_id"],
            _read(tmp_path, around=written)[1]["anchor"]["chat_id"]] == [1, alpha]


def test_hash_prefix_ambiguity_never_selects_a_convenient_match(tmp_path, monkeypatch):
    from ouroboros import chat_chain
    first, _ = _save(tmp_path, client_message_id="a")
    _save(tmp_path, client_message_id="b")
    digest = chat_chain.source_row_id
    # Force an otherwise infeasible 48-bit collision at the real hash seam, not a lookup response.
    monkeypatch.setattr(chat_chain, "source_row_id", lambda row: "a" * 12 + digest(row)[12:])
    status, page = _read(tmp_path, around=f"row:1@{first['ts']}#{'a' * 12}")
    assert status == 200 and page["anchor"]["state"] == "ambiguous" and page["messages"] == []


def test_bad_row_addresses_are_refused_and_cursor_is_mutually_exclusive(tmp_path):
    _, address = _save(tmp_path)
    for invalid in ("row:1@now#bad", "row:x@now#000000000000", "row:"):
        assert _read(tmp_path, around=invalid)[0] == 400
    cursor = _read(tmp_path)[1]["page_cursor"]
    assert _read(tmp_path, around=address, cursor=cursor)[0] == 400


def test_strict_authority_decides_only_the_destination_never_each_page_row(tmp_path, monkeypatch):
    from ouroboros.projects_registry import RoomResolver
    from tests._bindings import load_bindings, save_bindings

    project = create_project(tmp_path, "worked")
    addresses = []
    for index in range(5):
        bind_task_to_project(tmp_path, f"work-{index}", project["id"], origin={"absent": "system"})
        addresses.append(_save(tmp_path, ts=_ts(41 + index), task_id=f"work-{index}", direction="out",
                               text=f"Work {index}")[1])
    address = addresses[2]
    strict_reads, lookup = [], RoomResolver.binding_chat

    def counted(rooms, task_id):
        chat = lookup(rooms, task_id)
        if rooms.strict:
            strict_reads.append((task_id, chat))
        return chat

    monkeypatch.setattr(RoomResolver, "binding_chat", counted)
    page = _found(tmp_path, address, project["chat_id"])
    assert {"Work 0", "Work 4"} <= {row.get("text") for row in page["messages"]}
    assert strict_reads == [("work-2", project["chat_id"])], "only the quoted row's room is strict"

    # The reservation alone cannot repair a task binding whose address is no longer an integer.
    data = load_bindings(tmp_path)
    data["bindings"]["work-2"]["project_chat_id"] = str(project["chat_id"])
    save_bindings(tmp_path, data)
    status, refused = _read(tmp_path, chat_id=project["chat_id"], around=address)
    assert status == 503 and refused["reason_code"] == "history_source_unavailable" and not refused["messages"]
    _found(tmp_path, addresses[3], project["chat_id"])


def test_unanswerable_lineage_of_other_page_rows_is_ordinary_unknown_never_a_bare_error(tmp_path, monkeypatch):
    from ouroboros import projects_registry
    for index in range(6):
        _save(tmp_path, ts=_ts(41 + index), task_id=f"loose-{index}", direction="out", text=f"Loose work {index}")
    _, address = _save(tmp_path, ts=_ts(47), client_message_id="owner-row")
    _, quoted_work = _save(tmp_path, ts=_ts(50), task_id="loose-quoted", direction="out", text="Quoted work")
    monkeypatch.setattr(projects_registry, "_read_lineage", lambda root, task_ids, **_kw: None)  # unreadable authority
    assert {"Loose work 4", "Loose work 5"} <= {row.get("text") for row in _found(tmp_path, address)["messages"]}
    # The quoted row's own room still needs readable authority: its task's lineage decides it.
    status, page = _read(tmp_path, around=quoted_work)
    assert status == 503 and page["reason_code"] == "history_source_unavailable", page


def _rewrite(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _generated_reply(root, source, at, *, chat_id=1):
    from ouroboros.chat_references import reference_from_row

    reply = reference_from_row(source, root)
    _, address = _save(root, chat_id=chat_id, ts=_ts(at), direction="out", task_id=f"answer-{at}",
                       text=f"Notes for draft {at}", origin_reply=True, reply_to=reply)
    return address, reply


def _shown_replies(status, page, answers):
    assert status == 200, page
    shown = {row.get("row_address"): row for row in page["messages"]}
    return [shown[address].get("reply_to") or {} for address, _ in answers]


def test_history_quotes_lend_only_complete_reusable_reservations(tmp_path, monkeypatch):
    from ouroboros import projects_registry as projects
    from ouroboros.gateway.history_paging import history_quotes
    from ouroboros.room_membership import HistoryReservations

    index = HistoryReservations([], stamp=17)
    rooms = projects.RoomResolver(tmp_path, indexed=True, reserved=index)
    monkeypatch.setattr(projects, "registry_reusable", lambda stamp: stamp == 17)
    quotes = history_quotes(rooms, 1, ())
    assert quotes["source_reply_reservations", str(tmp_path)] == (17, index)
    assert quotes["strict_room", 1][2].index is index
    rooms.complete = False
    assert history_quotes(rooms, 1, ()) == {}
    rooms.complete = True
    index.stamp = 18
    assert history_quotes(rooms, 1, ()) == {}


def test_latest_page_registry_reads_do_not_grow_with_distinct_generated_replies(tmp_path, monkeypatch):
    """Same rows, bindings and Projects: only the variety of quoted origins changes. Bound source tasks also
    exercise the strict lookup of their own Projects, not just the read of all reserved chat ids."""
    from pathlib import Path

    from ouroboros import project_admission

    registry = project_admission.registry_path
    opens, snapshots = [], []
    real_open, real_snapshot = Path.open, project_admission._registry_snapshot

    def opened(path, *args, **kwargs):
        if path.name == "projects.json":
            opens.append(path)
        return real_open(path, *args, **kwargs)

    def snapshot(root, **kwargs):
        facts = real_snapshot(root, **kwargs)
        if facts[1]:
            snapshots.append(registry(root))  # successfully opened and parsed, including strict id lookups
        return facts

    costs = {}
    for distinct in (False, True):
        root = (tmp_path / ("distinct-origins" if distinct else "one-origin")).resolve()
        drafts = []
        for i, name in enumerate(("layout", "colours", "captions", "proof")):
            project = create_project(root, name)
            task = f"draft-{name}"
            bind_task_to_project(root, task, project["id"], origin={"absent": "system"})
            drafts.append(_save(root, chat_id=project["chat_id"], ts=_ts(i), task_id=task, source="web",
                                client_message_id=task, text=f"Please check the {name}.")[0])
        answers = [_generated_reply(root, draft, 10 + i) for i, draft in
                   enumerate(drafts if distinct else drafts[:1] * len(drafts))]
        opens.clear()
        snapshots.clear()
        with monkeypatch.context() as reading:
            reading.setattr(Path, "open", opened)
            reading.setattr(project_admission, "_registry_snapshot", snapshot)
            status, page = _read(root)
        assert _shown_replies(status, page, answers) == [reply for _, reply in answers]
        costs[len({reply["address"] for _, reply in answers})] = (opens.count(registry(root)), len(snapshots))
    assert 0 < costs[1][1] <= costs[1][0], costs
    assert costs[len(drafts)] == costs[1], f"projects.json opens / successful parses per latest GET: {costs}"


@pytest.mark.parametrize("reverse", [False, True], ids=["visible-first", "other-first"])
def test_generated_replies_keep_each_source_rows_parent_hint(tmp_path, reverse):
    from ouroboros.chat_references import visible_source_reply

    here, other = [create_project(tmp_path, name) for name in ("layout", "captions")]
    originals = []
    for i, room in enumerate((here, other)):
        parent = f"{room['id']}-work"
        bind_task_to_project(tmp_path, parent, room["id"], origin={"absent": "system"})
        originals.append(_save(tmp_path, ts=_ts(i), task_id="same-task", parent_task_id=parent, source="web",
                               client_message_id=parent, text=f"Please check {room['id']}.")[0])
    order = (1, 0) if reverse else (0, 1)
    chat_id = here["chat_id"]
    answers = [_generated_reply(tmp_path, originals[i], 10 + at, chat_id=chat_id) for at, i in enumerate(order)]
    expected = [reply if i == 0 else {} for i, (_, reply) in zip(order, answers)]
    assert [visible_source_reply(tmp_path, None, chat_id, reply=reply) for _, reply in answers] == expected
    assert _shown_replies(*_read(tmp_path, chat_id=chat_id), answers) == expected


def test_latest_page_generated_replies_follow_fresh_routing_authority(tmp_path):
    from ouroboros.chat_references import visible_source_reply
    from ouroboros.project_admission import registry_path

    moved, neighbour = [create_project(tmp_path, name) for name in ("layout", "captions")]
    original = _save(tmp_path, ts=_ts(1), task_id="layout-source", client_message_id="layout", source="web",
                     text="Please check the layout.")[0]
    other = _save(tmp_path, chat_id=neighbour["chat_id"], ts=_ts(2), client_message_id="captions", source="web",
                  text="Please check the captions.")[0]
    answers = [_generated_reply(tmp_path, row, at) for at, row in enumerate((original, other), start=10)]
    endpoint = make_chat_history_endpoint(tmp_path)
    request = SimpleNamespace(query_params={"chat_id": "1"})

    def get():
        response = asyncio.run(endpoint(request))
        return response.status_code, json.loads(response.body)

    def check(expected):
        assert _shown_replies(*get(), answers) == expected
        assert [visible_source_reply(tmp_path, None, 1, reply=reply) for _, reply in answers] == expected

    first, second = [reply for _, reply in answers]
    check([first, second])
    bind_task_to_project(tmp_path, "layout-source", moved["id"], origin={"absent": "system"})
    check([first, second])  # a legitimate Main quote still opens the now-moved original
    assert _read(tmp_path, around=first["address"])[1]["anchor"]["chat_id"] == moved["chat_id"]

    registry = registry_path(tmp_path)
    intact = registry.read_bytes()
    _rewrite(registry, lambda data: next(row for row in data["projects"] if row["id"] == moved["id"]).update(
        working_dir=42))  # same identity; only the selected room's routing is no longer known
    check([{}, second])
    registry.write_text("{", encoding="utf-8")
    assert get()[0] == 503  # Main cannot classify its history when all reservation authority is unknown
    registry.write_bytes(intact)
    check([first, second])


def test_latest_page_generated_replies_survive_project_creation_between_sources(tmp_path, monkeypatch):
    from ouroboros import chat_references

    create_project(tmp_path, "existing-room")  # the first quote reads a real registry
    first = _save(tmp_path, ts=_ts(1), client_message_id="report", text="Use the weekly totals.")[0]
    _asked(tmp_path, "qz-palette", at=2)
    second, decision = _recorded(tmp_path, 3, "qz-palette", "Use blue and gold.")
    answers = [_generated_reply(tmp_path, row, at) for at, row in enumerate((first, second), start=10)]
    expected = [reply for _, reply in answers]
    assert (expected[1]["address"], expected[1]["snippet"], expected[1]["quote_role"]) == (
        decision, "Use blue and gold.", "user")
    assert _shown_replies(*_read(tmp_path), answers) == expected
    assert _read(tmp_path, around=decision)[1]["anchor"]["state"] == "found"

    real = chat_references.visible_source_reply
    assert real(tmp_path, None, 1, reply=expected[1]) == expected[1]
    steps = []

    def move_between_quotes(root, ref, chat_id, **kwargs):
        address = (kwargs.get("reply") or {}).get("address")
        result = real(root, ref, chat_id, **kwargs)
        if address not in (expected[0]["address"], decision):
            return result
        steps.append(address)
        if address == expected[0]["address"]:
            project = create_project(root, "new-palette-room")
            binding = bind_task_to_project(root, "asker", project["id"], origin={"absent": "system"})
            assert binding["project_chat_id"] == project["chat_id"]
            steps.append(project["chat_id"])
        return result

    with monkeypatch.context() as projection:
        projection.setattr(chat_references, "visible_source_reply", move_between_quotes)
        during = _shown_replies(*_read(tmp_path), answers)

    assert len(steps) == 3, steps
    first_address, new_room, second_address = steps
    assert (first_address, second_address) == (expected[0]["address"], decision)
    assert _read(tmp_path, around=decision)[1]["anchor"] == {
        "state": "moved", "row_address": decision, "chat_id": new_room}
    assert real(tmp_path, None, 1, reply=expected[1]) == expected[1]
    assert _shown_replies(*_read(tmp_path), answers) == expected
    assert during == expected  # the same recorded answer remains quotable on either side of the move


@pytest.mark.parametrize("page_loan", [False, True], ids=["fresh", "stale"])
def test_latest_page_recovers_distinct_generated_reply_after_one_registry_read_miss(tmp_path, monkeypatch, page_loan):
    from pathlib import Path

    from ouroboros import chat_references
    from ouroboros.project_admission import registry_path

    if page_loan:
        create_project(tmp_path, "existing-room")
    originals = [_save(tmp_path, ts=_ts(i), client_message_id=f"draft-{i}", text=f"Please check draft {i}.")[0]
                 for i in (1, 2)]
    answers = [_generated_reply(tmp_path, row, at) for at, row in enumerate(originals, start=10)]
    first, second = [reply for _, reply in answers]
    assert _shown_replies(*_read(tmp_path), answers) == [first, second]
    registry = registry_path(tmp_path)
    real, open_path = chat_references.visible_source_reply, Path.open
    key = ("source_reply_reservations", str(tmp_path))
    failures, reads, loans = [], [], []

    def read_quote(root, ref, chat_id, **kwargs):
        address, visibility = kwargs["reply"]["address"], kwargs["visibility"]
        if address == first["address"]:
            # The page either saw first use or lent a registry that this creation supersedes.
            create_project(root, "new-room")

        def open_once_unavailable(path, *args, **options):
            if path == registry and address == first["address"] and not failures:
                failures.append(path)
                raise PermissionError("Project registry temporarily unavailable")
            source = open_path(path, *args, **options)
            if path == registry:
                reads.append(address)
            return source

        borrowed = key in visibility
        with monkeypatch.context() as reading:
            reading.setattr(Path, "open", open_once_unavailable)
            result = real(root, ref, chat_id, **kwargs)
        loans.append((address, borrowed, key in visibility))
        return result

    with monkeypatch.context() as projection:
        projection.setattr(chat_references, "visible_source_reply", read_quote)
        shown = _shown_replies(*_read(tmp_path), answers)
    assert failures == [registry]
    assert reads == [second["address"]]
    assert loans == [(first["address"], page_loan, False), (second["address"], False, True)]
    assert shown == [{}, second]
    assert _shown_replies(*_read(tmp_path), answers) == [first, second]


@pytest.mark.parametrize("sample", ["before", "after-fresh", "after-loan", "page", "after-page-loan"])
@pytest.mark.parametrize("filename", ["projects.json", "state.initialized.json"])
def test_latest_page_uses_strict_reply_read_when_reservation_metadata_is_unavailable(
    tmp_path, monkeypatch, sample, filename,
):
    from pathlib import Path

    from ouroboros import chat_references, projects_registry as projects
    from ouroboros.launch_roots import witness_path

    page_loan = sample in ("page", "after-page-loan")
    if page_loan:
        create_project(tmp_path, "existing-room")
    originals = [_save(tmp_path, ts=_ts(i), client_message_id=f"draft-{i}", text=f"Use draft {i}.")[0]
                 for i in (1, 2, 3)]
    answers = [_generated_reply(tmp_path, row, at) for at, row in enumerate(originals, start=10)]
    expected = [reply for _, reply in answers]
    target = projects._registry_path(tmp_path) if filename == "projects.json" else witness_path(tmp_path)
    key = ("source_reply_reservations", str(tmp_path))
    real, identity, stat = chat_references.visible_source_reply, projects._reply_registry_identity, Path.stat
    reservations = projects.reserved_rooms
    failures, sources, reads, shares = [], [], [], []
    phase = "page"

    def unavailable(path, *args, **kwargs):
        if path == target:
            failures.append(path)
            raise PermissionError("Reservation metadata temporarily unavailable")
        return stat(path, *args, **kwargs)

    def observe_identity(root):
        if phase == sample and not failures:
            with monkeypatch.context() as injection:
                injection.setattr(Path, "stat", unavailable)
                return identity(root)
        return identity(root)

    def read_rooms(root):
        nonlocal phase
        rows = reservations(root)
        reads[-1] += 1
        phase = "after-fresh"
        return rows

    def observe_quote(root, ref, chat_id, **kwargs):
        nonlocal phase
        sources.append(kwargs["reply"]["address"])
        if not shares and not page_loan:
            # No registry on the page's first-use read. The first source must get its own.
            create_project(root, "new-room")
        phase = "before"
        if key in kwargs["visibility"]:
            phase = "after-loan" if shares else "after-page-loan"
        reads.append(0)
        with monkeypatch.context() as reading:
            reading.setattr(projects, "reserved_rooms", read_rooms)
            shown = real(root, ref, chat_id, **kwargs)
        shares.append(key in kwargs["visibility"])
        return shown

    monkeypatch.setattr(projects, "_reply_registry_identity", observe_identity)
    monkeypatch.setattr(chat_references, "visible_source_reply", observe_quote)
    assert _shown_replies(*_read(tmp_path), answers) == expected
    assert failures == [target]
    assert sources == [reply["address"] for reply in expected]
    # Per source: successful strict reads and whether the next source can borrow the result.
    assert (reads, shares) == {
        "before": ([1, 1, 0], [False, True, True]),
        "after-fresh": ([2, 1, 0], [False, True, True]),
        "after-loan": ([1, 1, 1], [True, False, True]),
        "page": ([1, 0, 0], [True, True, True]),
        "after-page-loan": ([1, 1, 0], [False, True, True]),
    }[sample]


def test_latest_page_drops_reservation_loan_on_witness_only_reset_between_quotes(tmp_path, monkeypatch):
    from ouroboros import chat_references, utils
    from ouroboros.launch_roots import BASIS_KEY, HOME_BASIS, RESETTING, read_witness, witness_path
    from ouroboros.project_admission import registry_path

    witness = witness_path(tmp_path)
    utils.atomic_write_json(witness, {"initialization_id": "synthetic-original", "phase": "complete",
                                      "origin": "fresh", BASIS_KEY: HOME_BASIS})
    assert read_witness(tmp_path)[0] == "ok"
    home = create_project(tmp_path, "source-room")
    originals = [_save(tmp_path, chat_id=home["chat_id"], ts=_ts(i), client_message_id=f"draft-{i}",
                       text=f"Use draft {i}.")[0] for i in (1, 2)]
    answers = [_generated_reply(tmp_path, row, at) for at, row in enumerate(originals, start=10)]
    first, second = [reply for _, reply in answers]
    assert first["address"] != second["address"]
    assert _shown_replies(*_read(tmp_path), answers) == [first, second]
    registry = registry_path(tmp_path)
    original_registry = (utils.file_identity(registry.stat()), registry.read_bytes())
    real = chat_references.visible_source_reply
    steps = []

    def reset_between_quotes(root, ref, chat_id, **kwargs):
        address = (kwargs.get("reply") or {}).get("address")
        shown = real(root, ref, chat_id, **kwargs)
        if address in (first["address"], second["address"]):
            steps.append(address)
        if address == first["address"]:
            utils.atomic_write_json(witness, {
                "initialization_id": "synthetic-reset", "phase": RESETTING, "origin": "owner_reset",
                BASIS_KEY: HOME_BASIS,
            })
            assert read_witness(tmp_path)[0] == RESETTING
        return shown

    with monkeypatch.context() as projection:
        projection.setattr(chat_references, "visible_source_reply", reset_between_quotes)
        shown = _shown_replies(*_read(tmp_path), answers)
    assert steps == [first["address"], second["address"]]
    assert (utils.file_identity(registry.stat()), registry.read_bytes()) == original_registry
    assert real(tmp_path, None, 1, reply=second) == {}
    assert shown == [first, {}]


@pytest.mark.parametrize("unavailable", ["malformed", "deleting"])
def test_latest_page_projects_unbound_owner_quote_only_with_a_valid_active_home(tmp_path, unavailable):
    from ouroboros.project_admission import registry_path
    from ouroboros.projects_registry import begin_project_deletion

    home = create_project(tmp_path, "source-room")
    source, address = _save(tmp_path, chat_id=home["chat_id"], ts=_ts(1), client_message_id="layout", text="Use a grid.")
    answer = _generated_reply(tmp_path, source, 10)
    assert not source.get("task_id") and answer[1]["address"] == address
    assert _read(tmp_path, around=address)[1]["anchor"] == {
        "state": "moved", "row_address": address, "chat_id": home["chat_id"]}
    assert _shown_replies(*_read(tmp_path), [answer]) == [answer[1]]

    if unavailable == "deleting":
        begin_project_deletion(tmp_path, home["id"])
    else:
        _rewrite(registry_path(tmp_path), lambda data: data["projects"][0].update(working_dir=42))
    assert _shown_replies(*_read(tmp_path), [answer]) == [{}]


def test_a_malformed_unrelated_room_does_not_block_a_healthy_home(tmp_path):
    from ouroboros.projects_registry import _registry_path
    home, other = [create_project(tmp_path, name) for name in ("healthy-home", "broken-neighbour")]
    _, address = _save(tmp_path, chat_id=home["chat_id"], client_message_id="home-row")

    def break_routing(project_id):
        def change(data):
            next(row for row in data["projects"] if row["id"] == project_id)["routing_generation"] = -1
        _rewrite(_registry_path(tmp_path), change)

    break_routing(other["id"])  # its identity stays valid; only its own routing is malformed
    assert _read(tmp_path, around=address)[1]["anchor"] == {
        "state": "moved", "row_address": address, "chat_id": home["chat_id"]}
    _found(tmp_path, address, home["chat_id"])
    break_routing(home["id"])  # the home's own authority unreadable: unknown, never a guessed room
    status, page = _read(tmp_path, around=address)
    assert status == 503 and page["reason_code"] == "history_source_unavailable", page


def test_a_malformed_binding_row_neither_hides_origins_nor_blocks_exact_reads(tmp_path):
    from tests._bindings import load_bindings, save_bindings
    project = create_project(tmp_path, "origin-room")
    row, address = _save(tmp_path, client_message_id="origin-owner")
    bind_task_to_project(tmp_path, "origin-task", project["id"], origin={"ref": _origin(row), "text": row["text"]})
    data = load_bindings(tmp_path)
    data["bindings"]["torn-binding"] = "not a binding row"
    save_bindings(tmp_path, data)
    status, page = _read(tmp_path, chat_id=project["chat_id"])
    canonical = [message for message in page["messages"]
                 if message.get("row_address") == address and not message.get("origin_projected")]
    assert status == 200 and len(canonical) == 1, page["messages"]
    _found(tmp_path, address, project["chat_id"])


def test_a_same_time_different_row_beside_an_unreadable_gap_is_unknown_not_absent(tmp_path):
    said = {"chat_id": 1, "ts": _ts(40), "direction": "in", "text": "what was said"}
    stale = format_address(row_address({**said, "text": "what was never said"}))
    for root, lines in ((tmp_path / "torn", [said, '{"ts": "%s", "chat_id": 1, "text": "torn\n' % _ts(45)]),
                        (tmp_path / "intact", [said])):
        dialogue_test.seed(root, live={"chat": lines})
        dialogue_test.import_all(root)
    status, page = _read(tmp_path / "torn", around=stale)
    assert status == 503 and page["reason_code"] == "history_source_unavailable", page
    assert _read(tmp_path / "intact", around=stale)[1]["anchor"]["state"] == "absent"


# DESIGN "Replies": an owner's answer to a card is shown on its question's card, never as a row of its own. The
# question row names the answer row (`quiz.answer_row_address`), and a page around that answer stands on the question.
QUESTION = {"quiz_id": "qz-1", "options": [{"label": "Yes"}, {"label": "No"}], "stake": "", "assumption": "",
            "state": "open"}


def _card(root, at, gap, *, block=True, comment=""):
    """A Main question, ``gap`` owner messages, the owner's recorded answer (and, with ``block``, its task's
    question block keeping the stored answer row's copy): (question receipt, answer receipt, answer address)."""
    asked = ds.append(root, "chat", {"ts": _ts(at), "direction": "out", "chat_id": 1, "task_id": "asker",
                                     "type": "quiz", "text": "Use blue and gold in the table legend?", "quiz": dict(QUESTION)})
    _say(root, at + 1, gap)
    answered = {**QUESTION, "state": "answered", "answered_index": 1, "answered_at": _ts(at + gap + 1),
                **({"comment": comment} if comment else {})}
    answer = ds.append(root, "chat", {"ts": _ts(at + gap + 1), "direction": "system", "chat_id": 1,
                                      "type": "quiz_answer", "source": "owner_quiz_answer", "task_id": "asker",
                                      "client_message_id": "quiz_answer:asker:qz-1",
                                      "text": "[Owner quiz answer] quiz qz-1 — No", "quiz": answered})
    if block:
        from ouroboros.task_results import write_task_result

        write_task_result(root, "asker", "running", owner_quiz={"qz-1": {**answered, "delivery": {
            "history_at": _ts(at + gap + 1), "answer_row": dict(answer.row)}}})
    return asked, answer, format_address(row_address(answer.row))


def _question(page):
    (card,) = [row for row in page["messages"] if row.get("msg_type") == "quiz"]
    return card


def test_exact_owner_opening_imported_during_lookup_is_found_in_the_same_read(tmp_path, monkeypatch):
    from ouroboros import dialogue_import, project_dialogue
    from ouroboros.owner_relay import owner_row_source

    opening = {"ts": _ts(1), "direction": "in", "chat_id": 1, "text": "Plant the orchard", "client_message_id": "start"}
    ref, _ = owner_row_source(opening)
    dialogue_test.seed(tmp_path, archives={"chat_20240409T110000.jsonl": [opening]})
    dialogue_import.cutover(tmp_path)
    lookup, hits = project_dialogue.owner_message_entries, []

    def finish_import(*args, **kwargs):
        entries = lookup(*args, **kwargs)
        hits.append(any(entries.values()))
        if hits == [False]:
            dialogue_test.import_all(tmp_path)
        return entries

    monkeypatch.setattr(project_dialogue, "owner_message_entries", finish_import)
    assert project_dialogue.resolve_owner_message_source(tmp_path, ref) == opening
    assert hits == [False, True]
    hits.clear()
    assert project_dialogue.resolve_owner_message_source(tmp_path, ref) == opening
    assert hits == [True]


@pytest.mark.parametrize('during_lookup', [False, True])
def test_answer_quote_can_reopen_after_its_question_imports(tmp_path, monkeypatch, during_lookup):
    from ouroboros import dialogue_import

    if during_lookup:
        # A missing registry would hold Main at first use before the question lookup.
        dialogue_test.confirm_first_use(tmp_path)
    question = {"ts": "2024-04-09T10:05:00+00:00", "chat_id": 1, "direction": "out", "task_id": "asker",
                "type": "quiz", "text": "Use blue and gold in the table legend?", "quiz": dict(QUESTION)}
    dialogue_test.seed(tmp_path, archives={"chat_20240409T110000.jsonl": [question]})
    dialogue_import.cutover(tmp_path)
    _, address = _save(tmp_path, ts="2024-04-09T10:14:00+00:00", task_id="asker", direction="system", type="quiz_answer",
                       source="owner_quiz_answer", quiz={**QUESTION, "state": "answered", "answered_index": 0})
    if during_lookup:
        from ouroboros import chat_references

        lookup, hits = chat_references.published_question, []

        def finish_import(*args, **kwargs):
            entry = lookup(*args, **kwargs)
            hits.append(entry is not None)
            if len(hits) == 1:
                dialogue_test.import_all(tmp_path)
            return entry

        monkeypatch.setattr(chat_references, 'published_question', finish_import)
    else:
        status, page = _read(tmp_path, around=address)
        assert status == 503 and page["reason_code"] == "migrating", page
        dialogue_test.import_all(tmp_path)
    status, page = _read(tmp_path, around=address)
    if during_lookup:
        assert hits[:2] == [False, True], (hits, page)
    assert status == 200 and page["anchor"]["state"] == "found", page
    assert _question(page)["quiz"]["answer_row_address"] == address


@pytest.mark.parametrize("gap_first", [True, False], ids=["before_answer", "after_answer"])
@pytest.mark.parametrize("imported", [False, True], ids=["pending", "unreadable_line"])
def test_missing_question_only_depends_on_gaps_before_its_answer(tmp_path, gap_first, imported, healthy_main):
    from ouroboros import dialogue_import

    answer = {"ts": "2024-04-09T10:14:00+00:00", "chat_id": 1, "task_id": "asker", "direction": "system", "type": "quiz_answer",
              "source": "owner_quiz_answer", "text": "Choice", "quiz": {**QUESTION, "state": "answered", "answered_index": 1}}
    earlier, later = "chat_20240409T110000.jsonl", "chat_20240409T120000.jsonl"
    gap_segment, answer_segment = (earlier, later) if gap_first else (later, earlier)
    dialogue_test.seed(tmp_path, archives={gap_segment: ["{torn line\n"], answer_segment: [answer]})
    dialogue_import.cutover(tmp_path)
    dialogue_import.import_segment(tmp_path, "chat", answer_segment)
    if imported:
        dialogue_import.import_segment(tmp_path, "chat", gap_segment)
    address = format_address(row_address(answer))
    status, page = _read(tmp_path, around=address)
    if gap_first:
        assert status == 503 and page["reason_code"] == ("history_source_unavailable" if imported else "migrating"), page
    else:
        assert status == 200 and page["anchor"] == {"row_address": address, "state": "unavailable"}, page


def test_readable_question_needs_no_chat_coverage_check(tmp_path, monkeypatch):
    from ouroboros import dialogue_positions
    from ouroboros.chat_references import quiz_question_row

    asked, answer, _ = _card(tmp_path, 0, 1)

    def unexpected(*args, **kwargs):
        pytest.fail("A matching question already proves the destination")

    monkeypatch.setattr(ds, "require_imported", unexpected)
    monkeypatch.setattr(dialogue_positions, "skipped_between", unexpected)
    assert quiz_question_row(tmp_path, answer.row, answer_seq=answer.seq).seq == asked.seq


@pytest.mark.parametrize("block", [True, False], ids=["question_block", "window_only"])
def test_an_answered_question_names_its_answer_row_the_card_shows(tmp_path, block):
    asked, answer, address = _card(tmp_path, 0, 2, block=block, comment="and soon")
    status, page = _read(tmp_path)
    assert status == 200 and not validate_ingress(page, ChatHistoryResponse), validate_ingress(page, ChatHistoryResponse)
    card = _question(page)
    assert card["history_id"] == f"chat:{asked.seq}" and card["quiz"]["state"] == "answered"
    assert card["quiz"]["answer_row_address"] == address, card["quiz"]


def test_an_open_or_closed_question_names_no_answer_row(tmp_path):
    ds.append(tmp_path, "chat", {"ts": _ts(0), "direction": "out", "chat_id": 1, "task_id": "asker", "type": "quiz",
                                 "text": "Use blue and gold in the table legend?", "quiz": dict(QUESTION)})
    assert "answer_row_address" not in _question(_read(tmp_path)[1])["quiz"]
    closed = {**QUESTION, "state": "closed", "closed_reason": "No longer needed", "closed_at": _ts(1)}
    ds.append(tmp_path, "chat", {"ts": _ts(1), "direction": "system", "chat_id": 1, "type": "quiz_closed",
                                 "task_id": "asker", "client_message_id": "quiz_closed:asker:qz-1",
                                 "text": "No longer needed", "quiz": closed})
    card = _question(_read(tmp_path)[1])
    assert card["quiz"]["state"] == "closed" and "answer_row_address" not in card["quiz"]


def test_history_verifies_quiz_state_only_from_the_current_block(tmp_path):
    from ouroboros.task_results import write_task_result

    ds.append(tmp_path, "chat", {"ts": _ts(0), "direction": "out", "chat_id": 1, "task_id": "asker", "type": "quiz",
                                 "text": "Merge?", "quiz": {**QUESTION, "state_verified": True}})
    for current in (None, "open", "closed"):
        if current:
            write_task_result(tmp_path, "asker", "running", owner_quiz={"qz-1": {**QUESTION, "state": current}})
        status, page = _read(tmp_path)
        assert status == 200 and not validate_ingress(page, ChatHistoryResponse)
        quiz = _question(page)["quiz"]
        assert quiz["state"] == (current or "open")
        assert quiz.get("state_verified") is (True if current else None)


def test_an_answer_far_from_its_question_pages_at_the_question_and_keeps_its_own_identity(tmp_path):
    _say(tmp_path, 0, 5)
    asked, answer, address = _card(tmp_path, 5, 60)
    _say(tmp_path, 100, 30)
    status, page = _read(tmp_path, around=address, n_human=8, n_progress=8)
    assert status == 200 and not validate_ingress(page, ChatHistoryResponse), validate_ingress(page, ChatHistoryResponse)
    # The anchor is the answer's own, never the question's: a client lands on the card part naming it.
    assert page["anchor"] == {"state": "found", "row_address": address, "chat_id": 1, "history_id": f"chat:{answer.seq}"}
    card = _question(page)
    assert card["history_id"] == f"chat:{asked.seq}" != page["anchor"]["history_id"]
    assert card["quiz"]["state"] == "answered" and card["quiz"]["answer_row_address"] == address
    assert address not in {row.get("row_address") for row in page["messages"]}, "no row of its own on the page"
    # The page is an ordinary around page: it re-reads and continues older from the question.
    assert _read(tmp_path, cursor=page["page_cursor"])[1]["messages"] == page["messages"] and page["has_more"]


def _late(root, at, quiz_id, text, *, snapshot=True, chat_id=1):
    """The owner's late answer to ``asker``'s ``quiz_id`` as its row records it (``late_answer``); a row saved before
    answer snapshots were kept names only the asker and the quiz."""
    late = {"task_id": "asker", "quiz_id": quiz_id}
    if snapshot:
        late["answer_snapshot"] = {"task_id": "asker", "quiz": {**QUESTION, "quiz_id": quiz_id, "state": "answered",
                                                                 "answered_after_terminal": True}}
    return _save(root, chat_id=chat_id, ts=_ts(at), client_message_id=f"quiz_late_answer:asker:{quiz_id}", text=text,
                 late_answer=late)


def _recorded(root, at, quiz_id, words, *, decision="quiz_answer", chat_id=1):
    """The decision door's record of the owner's answer to (or closure of) ``asker``'s live question: a System row in
    the question's room, named ``<decision>:asker:<quiz>``, holding the card with the delivery it still owed when
    written (``task_decision._record_quiz_answer_history``, ``events_chat_delivery._handle_send_quiz_state``)."""
    settled = ({"state": "answered", "comment": words, "answered_at": _ts(at)} if decision == "quiz_answer" else
               {"state": "closed", "closed_reason": words, "closed_at": _ts(at)})
    settled["delivery"] = {"kind": "answer" if decision == "quiz_answer" else "closure", "state": "owed"}
    return _save(root, chat_id=chat_id, ts=_ts(at), direction="system", type=decision, task_id="asker",
                 source="owner_quiz_answer" if decision == "quiz_answer" else "owner_question_close",
                 client_message_id=f"{decision}:asker:{quiz_id}", text=f"[{decision}] quiz {quiz_id}",
                 quiz={**QUESTION, "quiz_id": quiz_id, **settled})


LATE_WORDS = "HTML, with the totals on top"


def _asked(root, quiz_id, *, chat_id=1, named=True, files=None, at=0, text=None):
    """``asker``'s published question card, named and holding the publication it still owed as ``message_bus.send_quiz``
    stores it (before ``mark_published``), or as cards were before they were named."""
    owed = {"question_delivery": {"kind": "publication", "state": "owed"}} if named else {}
    asked = ds.append(root, "chat", {"ts": _ts(at), "direction": "out", "chat_id": chat_id, "task_id": "asker", "type": "quiz",
                                     "text": text or "**Which format for the weekly report?**\n\nThe [draft]"
                                                     "(https://example.invalid) compares three.",
                                     "quiz": {**QUESTION, "quiz_id": quiz_id, **owed},
                                     **({"attachments": files} if files else {}),
                                     **({"client_message_id": f"quiz_publication:asker:{quiz_id}"} if named else {})})
    return format_address(row_address(asked.row))


def test_a_question_quoted_through_a_project_origin_reads_origins_once_per_page(tmp_path, monkeypatch, healthy_main):
    from ouroboros import project_dialogue
    from ouroboros.chat_references import question_quote

    linked, other = [create_project(tmp_path, name) for name in ("linked", "other")]
    _asked(tmp_path, "qz-late")
    row, _ = _late(tmp_path, 5, "qz-late", LATE_WORDS)
    bind_task_to_project(tmp_path, "worker", linked["id"], origin={"ref": _origin(row), "text": row["text"]})
    scans, read = [], project_dialogue.source_refs_for_project
    monkeypatch.setattr(project_dialogue, "source_refs_for_project",
                        lambda root, chat, **kw: scans.append(chat) or read(root, chat, **kw))
    page = {}
    assert [question_quote(tmp_path, linked["chat_id"], row, page)["room_label"] for _ in range(2)] == ["Main", "Main"]
    assert scans == [linked["chat_id"]]
    assert question_quote(tmp_path, other["chat_id"], row) == {}, "an unrelated Project has no quote"


@pytest.mark.parametrize("opening", ["late_answer", "recorded_answer", "retained_copy"])
def test_a_project_opened_by_an_answer_quotes_its_question_where_its_press_lands(tmp_path, opening):
    """Owner choice A, 23.11: the answer that began a Project's work stands first in it under its question's quote,
    marked as the host's (``derived_question``), the preview the question's first line and nothing of its files,
    whatever recorded the answer: a late answer's own row; the decision door's record of an answer to a live
    question, the row a Project started by it opens with (on Main's card it is no row of its own); or, that row
    gone, the binding's retained card fact. The quote names Main, exactly where the strict press lands."""
    from ouroboros.owner_relay import owner_row_source

    question = _asked(tmp_path, "qz-late", files=[{"name": "layouts.png", "kind": "image", "unavailable": "too_large"}])
    room = create_project(tmp_path, "weekly-report", name="Weekly report")
    if opening == "retained_copy":
        ref = build_owner_message_ref(chat_id=1, client_message_id="quiz_answer:asker:qz-late", ts=_ts(5), text=LATE_WORDS)
        typed = {"source": "owner_quiz_answer", "source_task_id": "asker", "quiz_id": "qz-late", "content": LATE_WORDS}
        origin = {"ref": ref, "text": LATE_WORDS, "snapshot": {"projectable": True, "input": typed}}
    else:
        row, _ = (_late if opening == "late_answer" else _recorded)(tmp_path, 5, "qz-late", LATE_WORDS)
        ref, words = owner_row_source(row)
        origin = {"ref": ref, "text": words}
    bind_task_to_project(tmp_path, "worker", room["id"], origin=origin)
    status, page = _read(tmp_path, chat_id=room["chat_id"])
    assert status == 200 and not validate_ingress(page, ChatHistoryResponse), validate_ingress(page, ChatHistoryResponse)
    [opened] = [message for message in page["messages"] if message.get("role") == "user"]
    assert opened["text"] == LATE_WORDS and bool(opened.get("origin_projected")) is (opening != "late_answer")
    quote = opened["reply_to"]
    assert {key: quote.get(key) for key in ("address", "chat_id", "role", "author_label", "kind", "snippet", "task_id",
                                            "room_label", "room_label_kind", "derived_question")} == {
        "address": question, "chat_id": 1, "role": "assistant", "author_label": "Ouroboros", "kind": "question",
        "snippet": "Which format for the weekly report?", "task_id": "asker", "room_label": "Main",
        "room_label_kind": "main", "derived_question": True}
    assert not {"attachment_failures", "chars"} & set(quote), quote
    status, there = _read(tmp_path, chat_id=room["chat_id"], around=question)
    assert status == 200 and there["anchor"] == {"state": "moved", "row_address": question, "chat_id": 1}


def test_a_quote_is_placed_by_the_authority_its_press_reads_never_by_a_softer_page_read(tmp_path, monkeypatch):
    """Review 1: a page read keeps unanswerable lineage an ordinary unknown, and its softer rule puts the asker's
    question in Main; the strict press cannot place it now. The quote follows the press: no quote, the answer itself
    still readable, never a Main the jump does not know."""
    from ouroboros import projects_registry

    question = _asked(tmp_path, "qz-late")
    _, address = _late(tmp_path, 5, "qz-late", LATE_WORDS)
    monkeypatch.setattr(projects_registry, "_read_lineage", lambda root, task_ids, **_kw: None)  # unreadable now
    status, jump = _read(tmp_path, around=question)
    assert status == 503 and jump["reason_code"] == "history_source_unavailable", jump
    status, page = _read(tmp_path)
    shown = next(message for message in page["messages"] if message.get("row_address") == address)
    assert status == 200 and shown["text"] == LATE_WORDS and not (shown.get("reply_to") or {}).get("address"), shown


def test_a_pages_quotes_cost_its_own_scope_however_many_questions_they_name(tmp_path, monkeypatch):
    """Review 1: a page's quotes cost one read of its scope, never one per question: the strict room authority (the
    registry parses included, lent to every home check) and the cards of an asker published before cards were named
    (one read of that asker's rows) cost a page answering three of its questions what they cost a page answering one."""
    from ouroboros import project_admission

    parses, probes = [], []
    parse, probe = project_admission.read_document, ds.iter_probes

    def counted_parse(source):
        document = parse(source)
        parses.append(source.name)
        return document

    def counted_probe(root, stream, keys, **kw):
        probes.append(tuple(keys))
        return probe(root, stream, probes[-1], **kw)

    monkeypatch.setattr(project_admission, "read_document", counted_parse)
    monkeypatch.setattr(ds, "iter_probes", counted_probe)
    costs = {}
    for count in (1, 3):
        root = tmp_path / f"{count}-questions"
        room = create_project(root, "planning", name="Planning")
        quizzes = [f"qz-{index}" for index in range(count)]
        questions = {quiz: _asked(root, quiz, chat_id=room["chat_id"], named=False, at=index)
                     for index, quiz in enumerate(quizzes)}
        answers = {quiz: _late(root, 10 + index, quiz, f"Answer {quiz}", chat_id=room["chat_id"])[1]
                   for index, quiz in enumerate(quizzes)}
        parses.clear()
        probes.clear()
        shown = {message.get("row_address"): message for message in _read(root, chat_id=room["chat_id"])[1]["messages"]}
        assert {quiz: shown[answers[quiz]]["reply_to"]["address"] for quiz in quizzes} == questions
        assert not any("room_label" in shown[address]["reply_to"] for address in answers.values())  # found here
        costs[count] = len(parses), probes.count((("task_id", "asker"),))
    assert costs[3] == costs[1] == (1, 1), costs


@pytest.mark.parametrize("asked, title", [
    ("Is `2**8` the [cap][limits]?\n\n[limits]: https://example.invalid/l", "Is 2**8 the cap?"),
    ("**Pick [a [b] c](https://example.invalid/u)** or \\(x^2\\)?", "Pick a [b] c or x^2?"),
    ("Fish &amp; chips or `a &amp; b`?", "Fish & chips or a &amp; b?"),
])
def test_a_late_answers_question_quote_reads_the_words_its_card_draws(tmp_path, monkeypatch, asked, title):
    """The quote over a later answer is the question's first line as its card draws it, read from the stored card
    (``drawn_words``), as a Reply to the card previews it: code keeps its marks, a link shows its label only. One quote
    reads the card's Markdown once."""
    from ouroboros import markdown_source
    from ouroboros.chat_references import question_quote, reference_from_row

    read, words = [], markdown_source.markdown_words
    monkeypatch.setattr(markdown_source, "markdown_words", lambda text: read.append(text) or words(text))

    _asked(tmp_path, "qz-late", text=asked)
    row, _ = _late(tmp_path, 5, "qz-late", LATE_WORDS)
    assert question_quote(tmp_path, 1, row)["snippet"] == title
    assert read == [asked]
    stored = next(r for r in dialogue_test.chat_rows(tmp_path) if r.get("type") == "quiz")
    assert stored["text"] == asked and reference_from_row(stored, tmp_path)["snippet"].startswith(title)


def test_only_the_owners_rooms_that_show_the_answer_quote_its_question(tmp_path):
    """Showing is not placing: the room must be the owner's and show the answer itself. The Project the answer opened
    quotes it, as Main does; a Project with no link to it, a room that is not the owner's (a place, the hidden
    partition) quote nothing. A live frame other rooms share has one preview for all of them, so no room's quote."""
    from ouroboros.chat_references import owner_frame_fields, question_quote
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID

    _asked(tmp_path, "qz-late")
    row, _ = _late(tmp_path, 5, "qz-late", LATE_WORDS)
    opened, unlinked = (create_project(tmp_path, slug, name=name) for slug, name in
                        (("weekly-report", "Weekly report"), ("garden", "Garden")))
    bind_task_to_project(tmp_path, "worker", opened["id"], origin={"ref": _origin(row), "text": row["text"]})
    in_main = question_quote(tmp_path, 1, row)
    assert in_main["derived_question"] is True and in_main["address"] and "room_label" not in in_main
    assert question_quote(tmp_path, opened["chat_id"], row)["room_label"] == "Main"
    for room in (unlinked["chat_id"], HIDDEN_CHAT_ID, 700_001):  # 700001: a place's room, neither Main nor a Project
        assert question_quote(tmp_path, room, row) == {}, room
    assert owner_frame_fields(tmp_path, 1, row)["reply_to"] == in_main  # a frame its own room alone shows
    shared = owner_frame_fields(tmp_path, 1, {**row, "room_revisions": {"1": 2, str(opened["chat_id"]): 1}})
    assert shared["also_rooms"] == [opened["chat_id"]] and "reply_to" not in shared


@pytest.mark.parametrize("decision", ["quiz_answer", "quiz_closed"])
def test_a_landed_question_shows_its_saved_decision_after_its_block_and_answer_left(tmp_path, decision):
    """The press lands on the original card in its actual state: with its asker's block gone and its answer far
    beyond the landing page, the card settles by the record the decision door named for it, never reads as open;
    the record is evidence for the card, never a row of the page. Neither the card's own publication nor the record
    says what is owed now: with no block, the card names no delivery."""
    question = _asked(tmp_path, "qz-late")
    _say(tmp_path, 1, 60)
    _, record = _recorded(tmp_path, 70, "qz-late", LATE_WORDS, decision=decision)
    status, page = _read(tmp_path, around=question, n_human=8, n_progress=8)
    assert status == 200 and not validate_ingress(page, ChatHistoryResponse), validate_ingress(page, ChatHistoryResponse)
    quiz = _question(page)["quiz"]
    assert not {"question_delivery", "delivery"} & set(quiz), quiz
    assert record not in {message.get("row_address") for message in page["messages"]}
    if decision == "quiz_answer":
        assert (quiz["state"], quiz.get("comment"), quiz.get("answer_row_address")) == ("answered", LATE_WORDS, record)
    else:
        assert (quiz["state"], quiz.get("closed_reason")) == ("closed", LATE_WORDS) and "answer_row_address" not in quiz


@pytest.mark.parametrize("project_id, name, label, kind", [
    ("asking-room", "Asking room", "Asking room", None),
    ("proj_5e1f", "", "Project", "project"),
    ("user-main", "Main", "Main", None),
    ("user-project", "Project", "Project", None),
], ids=["named", "never_named", "named_Main", "named_Project"])
def test_a_late_answer_names_the_questions_room_until_it_is_unavailable(tmp_path, project_id, name, label, kind):
    """The quote names the Project holding the question by its name (one never named reads ``Project``, never an id,
    with ``room_label_kind="project"`` so clients translate only host chrome and never a user Project named ``Main``
    or ``Project``); a source no available room shows is not exposed in another room: the quote leaves with its room."""
    from ouroboros.projects_registry import begin_project_deletion

    source, other = create_project(tmp_path, project_id, name=name), create_project(tmp_path, "later", name="Later")
    _asked(tmp_path, "qz-late", chat_id=source["chat_id"])
    row, address = _late(tmp_path, 5, "qz-late", "yes", chat_id=source["chat_id"])
    bind_task_to_project(tmp_path, "worker", other["id"], origin={"ref": _origin(row), "text": row["text"]})

    def opening():
        status, page = _read(tmp_path, chat_id=other["chat_id"])
        assert status == 200 and not validate_ingress(page, ChatHistoryResponse), validate_ingress(page, ChatHistoryResponse)
        return next(m for m in page["messages"] if m.get("row_address") == address)

    reply = opening()["reply_to"]
    assert reply["room_label"] == label
    assert reply.get("room_label_kind") == kind
    begin_project_deletion(tmp_path, source["id"])
    assert not (opening().get("reply_to") or {}).get("address")


def test_a_rows_own_reply_is_never_replaced_by_the_late_answers_question(tmp_path):
    """A row that already names what it replies to keeps that Reply; the derived quote only fills a row without one."""
    from ouroboros.chat_references import reference_from_row

    _asked(tmp_path, "qz-late")
    other, _ = _save(tmp_path, ts=_ts(2), client_message_id="other", text="Another message")
    own = reference_from_row(other)
    _, address = _late(tmp_path, 5, "qz-late", "yes")
    replying = ds.append(tmp_path, "chat", {"chat_id": 1, "ts": _ts(6), "direction": "in", "text": "yes, that one",
                                            "client_message_id": "quiz_late_answer:asker:qz-late-2", "reply_to": own,
                                            "late_answer": {"task_id": "asker", "quiz_id": "qz-late"}}).row
    shown = {m.get("row_address"): m for m in _read(tmp_path)[1]["messages"]}
    assert shown[format_address(row_address(replying))]["reply_to"]["address"] == own["address"]
    assert shown[address]["reply_to"]["kind"] == "question"


def test_a_row_without_a_readable_recorded_question_quotes_nothing(tmp_path):
    """Nothing is guessed: an owner message that records no question, and a late answer whose question cannot be
    read, carry no quote."""
    _, plain = _save(tmp_path, ts=_ts(1), client_message_id="plain", text=LATE_WORDS)
    _, orphan = _late(tmp_path, 2, "qz-gone", "yes")
    shown = {m.get("row_address"): m for m in _read(tmp_path)[1]["messages"]}
    assert not (shown[plain].get("reply_to") or {}).get("address")
    assert not (shown[orphan].get("reply_to") or {}).get("address")


def test_an_ordinary_exact_row_still_pages_at_itself(tmp_path):
    _say(tmp_path, 0, 5)
    _card(tmp_path, 5, 60)
    _say(tmp_path, 100, 30)
    row, address = _save(tmp_path, ts=_ts(140), client_message_id="plain-owner", text="Not an answer")
    _say(tmp_path, 141, 30)
    page = _found(tmp_path, address)
    assert [m for m in page["messages"] if m.get("msg_type") == "quiz"] == []


def _receipt_before_forwarding(root, at, quiz_id, *, chat_id=1):
    """A decision receipt as the door writes it before forwarding (``_record_quiz_answer_history`` stores
    ``quiz=dict(block)``): the settled card with its delivery snapshot still owed."""
    settled = {**QUESTION, "quiz_id": quiz_id, "state": "answered", "answered_index": 1, "answered_at": _ts(at),
               "delivery": {"kind": "answer", "state": "owed"}}
    return ds.append(root, "chat", {"ts": _ts(at), "direction": "system", "chat_id": chat_id,
                                    "type": "quiz_answer", "source": "owner_quiz_answer", "task_id": "asker",
                                    "client_message_id": f"quiz_answer:asker:{quiz_id}",
                                    "text": f"[quiz_answer] quiz {quiz_id}", "quiz": settled})


def test_an_evicted_questions_receipt_settles_its_card_never_a_stale_pending(tmp_path):
    """The receipt was frozen before forwarding, the card as published still owed its publication, and the
    question's block has since been evicted: the card settles by the receipt — state, choice, answer address —
    while delivery status comes from the current block alone, so no "pending" outlives the block that owed it."""
    _asked(tmp_path, "qz-1")
    receipt = _receipt_before_forwarding(tmp_path, 1, "qz-1")
    quiz = _question(_read(tmp_path)[1])["quiz"]
    assert quiz["state"] == "answered" and quiz["answer_row_address"] == format_address(row_address(receipt.row))
    assert "question_delivery" not in quiz


def test_a_delivered_block_still_names_the_cards_current_delivery(tmp_path):
    """The block's own delivery remains what the card shows: authority moves to it, not away from it."""
    from ouroboros.task_results import write_task_result

    _asked(tmp_path, "qz-1")
    _receipt_before_forwarding(tmp_path, 1, "qz-1")
    settled = {**QUESTION, "state": "answered", "answered_index": 1,
               "delivery": {"kind": "answer", "state": "delivered"}}
    write_task_result(tmp_path, "asker", "running", owner_quiz={"qz-1": settled})
    assert _question(_read(tmp_path)[1])["quiz"]["question_delivery"] == {"kind": "answer", "state": "delivered"}


@pytest.mark.parametrize("block", [False, True], ids=["evicted", "delivered_block"])
def test_mains_project_pointer_reads_delivery_only_from_the_current_block(tmp_path, block):
    """Main's pointer settles an evicted question by its receipt yet never carries its frozen delivery; a
    current delivered block still names the delivery, block authority intact."""
    from ouroboros.task_results import write_task_result

    project = create_project(tmp_path, "plan-room", name="Plan room")
    settled = {} if not block else {"owner_quiz": {"qz-main": {**QUESTION, "quiz_id": "qz-main", "state": "answered",
                                                                 "answered_index": 1,
                                                                 "delivery": {"kind": "answer", "state": "delivered"}}}}
    write_task_result(tmp_path, "asker", "running", project_id=project["id"], chat_id=project["chat_id"], **settled)
    _asked(tmp_path, "qz-main", chat_id=project["chat_id"])
    _receipt_before_forwarding(tmp_path, 1, "qz-main", chat_id=project["chat_id"])
    pointer = next(message for message in _read(tmp_path)[1]["messages"]
                   if message.get("system_type") == "project_question_pointer")
    assert pointer["quiz_state"] == "answered" and pointer["text"] == "You answered in Plan room"
    if block:
        assert pointer["question_delivery"] == {"kind": "answer", "state": "delivered"}
    else:
        assert "question_delivery" not in pointer


def test_a_one_off_legacy_lookup_stops_at_its_first_exact_hit(tmp_path, monkeypatch):
    """The ordinary single lookup (no shared cache) reads no more of the asker's history than before the
    derived quote: it stops at the first exact card, where the per-read map scans the asker once."""
    from ouroboros.chat_references import published_question

    real = ds.iter_probes
    pulled: list[int] = []

    def counting(root, stream, keys, **kwargs):
        probes = real(root, stream, keys, **kwargs)
        if keys != [("task_id", "asker")]:
            yield from probes
            return
        for row in probes:
            pulled.append(1)
            yield row

    monkeypatch.setattr(ds, "iter_probes", counting)
    _asked(tmp_path, "qz-first", named=False)
    for index in range(60):
        ds.append(tmp_path, "chat", {"ts": _ts(10 + index), "direction": "out", "chat_id": 1, "task_id": "asker",
                                     "type": "quiz", "text": f"Older {index}",
                                     "quiz": {**QUESTION, "quiz_id": f"old-{index}"}})
    assert published_question(tmp_path, "asker", "qz-first").row["quiz"]["quiz_id"] == "qz-first"
    assert len(pulled) == 1, pulled  # first exact hit: 61 cards of the asker, one row read


def test_a_legacy_question_published_as_two_rows_quotes_neither(tmp_path):
    """One never-named question witnessed as two different rows, in two rooms or in one, is ambiguous: no quote picks
    the first publication by insertion order, while a unique one still quotes, also when its row is read twice."""
    from ouroboros.chat_references import question_quote

    first, second, unique = (create_project(tmp_path, slug) for slug in ("first-room", "second-room", "unique-room"))
    _asked(tmp_path, "qz-amb", chat_id=first["chat_id"], named=False)
    _asked(tmp_path, "qz-amb", chat_id=second["chat_id"], named=False)
    row, _ = _late(tmp_path, 5, "qz-amb", "yes", chat_id=first["chat_id"])
    bind_task_to_project(tmp_path, "worker", second["id"], origin={"ref": _origin(row), "text": row["text"]})
    assert question_quote(tmp_path, first["chat_id"], row) == {}
    assert question_quote(tmp_path, second["chat_id"], row) == {}
    for at in (2, 3):
        _asked(tmp_path, "qz-same-room", chat_id=first["chat_id"], named=False, at=at)
    again, _ = _late(tmp_path, 7, "qz-same-room", "yes", chat_id=first["chat_id"])
    assert question_quote(tmp_path, first["chat_id"], again) == {}
    for _ in range(2):  # the same row, as an archive and its import hold it
        _asked(tmp_path, "qz-one", chat_id=unique["chat_id"], named=False)
    alone, _ = _late(tmp_path, 6, "qz-one", "yes", chat_id=unique["chat_id"])
    bind_task_to_project(tmp_path, "worker-2", unique["id"], origin={"ref": _origin(alone), "text": alone["text"]})
    assert question_quote(tmp_path, unique["chat_id"], alone)["derived_question"] is True


@pytest.mark.parametrize("unread", ["importing", "skipped_line"])
def test_a_legacy_question_quotes_only_from_a_whole_chat_history(tmp_path, monkeypatch, unread):
    """Review 3: before cards were named, one question could stand in two rooms, and a part of the chat history not
    read yet (an archive still importing, a line the import skipped) may hold the other one, so the first card found
    proves no uniqueness. A page's quotes read the asker's legacy cards only once the whole chat history is readable,
    confirmed before that read: an import ending while the cards are read vouches for nothing. A named publication
    quotes at once, and the ordinary single lookup keeps its first exact hit."""
    from ouroboros import dialogue_import
    from ouroboros.chat_references import published_question
    from ouroboros.project_registry_recovery import initialize_new_root

    initialize_new_root(tmp_path)  # a root with its room map: Main reads its live present while older parts import

    def card(quiz_id, chat_id, at):  # published before cards were named: no publication name
        return {"ts": _ts(at), "direction": "out", "chat_id": chat_id, "task_id": "asker", "type": "quiz",
                "text": f"Which format for {quiz_id}?", "quiz": {**QUESTION, "quiz_id": quiz_id}}

    read, unread_part = "chat_20261001T000000.jsonl", "chat_20261002T000000.jsonl"
    dialogue_test.seed(tmp_path, archives={read: [card("qz-two-rooms", 1, 1), card("qz-one-room", 1, 2)],
                                           unread_part: [card("qz-two-rooms", 7, 3)] if unread == "importing" else
                                           ["{torn line\n"]})
    dialogue_import.cutover(tmp_path)
    dialogue_import.import_segment(tmp_path, "chat", read)
    if unread == "skipped_line":
        dialogue_import.import_segment(tmp_path, "chat", unread_part)
    _asked(tmp_path, "qz-named", at=4)
    _say(tmp_path, 5, 4)  # the newest page fills above the import frontier, as a room with a live present does
    answers = {_late(tmp_path, at, quiz_id, "yes")[1]: quiz_id
               for at, quiz_id in ((10, "qz-two-rooms"), (11, "qz-one-room"), (12, "qz-named"))}
    real = ds.iter_probes

    def import_ends_while_cards_are_read(root, stream, keys, **kwargs):
        # Read before the history were confirmed whole, the asker's cards would see the import end mid-read.
        yield from real(root, stream, keys, **kwargs)
        if list(keys) == [("task_id", "asker")] and ds.range_coverage(root, "chat")["pending"]:
            dialogue_import.import_segment(root, "chat", unread_part)

    def quoted():
        status, page = _read(tmp_path, n_human=4)
        assert status == 200 and not validate_ingress(page, ChatHistoryResponse), validate_ingress(page, ChatHistoryResponse)
        return {answers[row["row_address"]]: (row.get("reply_to") or {}).get("snippet")
                for row in page["messages"] if row.get("row_address") in answers}

    monkeypatch.setattr(ds, "iter_probes", import_ends_while_cards_are_read)
    named = "Which format for the weekly report?"
    assert quoted() == {"qz-two-rooms": None, "qz-one-room": None, "qz-named": named}
    assert published_question(tmp_path, "asker", "qz-two-rooms").row["chat_id"] == 1  # the one-off lookup: first hit
    if unread == "importing":
        dialogue_import.import_segment(tmp_path, "chat", unread_part)
        assert quoted() == {"qz-two-rooms": None, "qz-one-room": "Which format for qz-one-room?", "qz-named": named}
    else:
        assert quoted() == {"qz-two-rooms": None, "qz-one-room": None, "qz-named": named}


def test_a_questions_own_row_is_the_one_card_in_its_publication_chat_whatever_room_shows_it(tmp_path, monkeypatch):
    """The census and the detail name a question's card for its Reply: the one row standing in the chat its proven
    publication fixed, so a work moved from Main to a Project still quotes its card in Main. A card published before
    cards were named is sought (its asker's rows) only for the detail's current questions, never by a census; two
    different rows, in one room or two, name none, while one row an archive holds twice is still one; a card that
    stands only in another room, an unproven publication or a history not yet whole name none either."""
    from ouroboros.chat_references import published_question_addresses

    other = create_project(tmp_path, "other-room")["chat_id"]
    moved = _asked(tmp_path, "qz-moved")  # named, in Main; its work now shows it in a Project
    elsewhere = _asked(tmp_path, "qz-elsewhere", chat_id=other)  # named, in another room than its publication
    legacy = _asked(tmp_path, "qz-legacy", named=False, at=1)
    _asked(tmp_path, "qz-twice", named=False, at=2)
    _asked(tmp_path, "qz-twice", named=False, at=3)  # a second, different row in the same room
    _asked(tmp_path, "qz-two-rooms", named=False, at=4)
    _asked(tmp_path, "qz-two-rooms", named=False, chat_id=other, at=4)
    archived = _asked(tmp_path, "qz-archived", named=False, at=5)
    assert _asked(tmp_path, "qz-archived", named=False, at=5) == archived  # the same row read again from its archive
    asked = [("asker", quiz, 1) for quiz in ("qz-moved", "qz-elsewhere", "qz-legacy", "qz-twice", "qz-two-rooms",
                                             "qz-archived")] + [("asker", "qz-unproven", None)]
    read = []
    real = ds.iter_probes
    monkeypatch.setattr(ds, "iter_probes", lambda root, stream, keys, **kw: read.append(list(keys)) or real(
        root, stream, keys, **kw))
    census = published_question_addresses(tmp_path, asked)
    assert census == {("asker", "qz-moved"): moved}
    assert len(read) == 1 and all(column == "client_message_id" for column, _ in read[0]), read  # one named lookup
    legacy_keys = {key[:2] for key in asked}
    detail = published_question_addresses(tmp_path, asked, legacy=legacy_keys)
    assert detail == {("asker", "qz-moved"): moved, ("asker", "qz-legacy"): legacy, ("asker", "qz-archived"): archived}
    assert published_question_addresses(tmp_path, [("asker", "qz-elsewhere", other)]) == {("asker", "qz-elsewhere"): elsewhere}
    monkeypatch.setattr(ds, "range_coverage", lambda *_a, **_k: {"imported": False, "gaps": 0, "pending": 1})
    assert published_question_addresses(tmp_path, asked, legacy=legacy_keys) == {("asker", "qz-moved"): moved}


def test_conflicting_question_witnesses_are_never_probed_and_unwitnessed_copies_never_borrow(tmp_path, monkeypatch):
    """Conflicting publication chats for one ``(task, quiz)`` drop that key before any named or legacy probe.
    A copy without an ``int`` witness (None, bool, str) never borrows another copy's address, and a stored bool
    ``chat_id`` never matches an int witness."""
    from ouroboros import dialogue_import
    from ouroboros.chat_references import name_question_copies, published_question_addresses

    other = create_project(tmp_path, "other-room")["chat_id"]
    named = _asked(tmp_path, "qz-named", chat_id=1, at=0)
    _asked(tmp_path, "qz-legacy", chat_id=1, named=False, at=1)
    ds.append(tmp_path, "chat", {"ts": _ts(2), "direction": "out", "chat_id": True, "task_id": "asker", "type": "quiz",
                                 "text": "Bool chat?", "quiz": {**QUESTION, "quiz_id": "qz-bool"},
                                 "client_message_id": "quiz_publication:asker:qz-bool"})
    probes, completeness = [], []
    real_probes, real_replan, real_cov = ds.iter_probes, dialogue_import.legacy_replan_owed, ds.range_coverage
    monkeypatch.setattr(ds, "iter_probes", lambda root, stream, keys, **kw: probes.append(list(keys))
                        or real_probes(root, stream, probes[-1], **kw))
    monkeypatch.setattr(dialogue_import, "legacy_replan_owed",
                        lambda *a, **kw: completeness.append("replan") or real_replan(*a, **kw))
    monkeypatch.setattr(ds, "range_coverage",
                        lambda *a, **kw: completeness.append("coverage") or real_cov(*a, **kw))

    conflict = [("asker", "qz-legacy", 1), ("asker", "qz-legacy", other), ("asker", "qz-legacy", 1)]
    assert published_question_addresses(tmp_path, conflict, legacy={("asker", "qz-legacy")}) == {}
    assert probes == [] and completeness == []

    assert published_question_addresses(
        tmp_path, [("asker", "qz-named", 1), *conflict], legacy={("asker", "qz-named"), ("asker", "qz-legacy")},
    ) == {("asker", "qz-named"): named}
    assert probes == [[("client_message_id", "quiz_publication:asker:qz-named")]] and completeness == []

    probes.clear()
    witnessed_a = {"task_id": "asker", "quiz_id": "qz-named"}
    witnessed_b = {"task_id": "asker", "quiz_id": "qz-named"}
    no_witness = {"task_id": "asker", "quiz_id": "qz-named"}
    bool_witness = {"task_id": "asker", "quiz_id": "qz-named"}
    str_witness = {"task_id": "asker", "quiz_id": "qz-named"}
    conflict_a = {"task_id": "asker", "quiz_id": "qz-legacy"}
    conflict_b = {"task_id": "asker", "quiz_id": "qz-legacy"}
    missing = {"task_id": "asker", "quiz_id": "qz-missing"}
    name_question_copies(tmp_path, [
        (witnessed_a, 1), (witnessed_b, 1), (no_witness, None), (bool_witness, True),
        (str_witness, "1"), (conflict_a, 1), (conflict_b, other), (missing, 1),
    ])
    assert witnessed_a["row_address"] == named and witnessed_b["row_address"] == named
    assert all("row_address" not in row for row in (no_witness, bool_witness, str_witness,
                                                    conflict_a, conflict_b, missing))
    assert probes == [[("client_message_id", "quiz_publication:asker:qz-missing"),
                       ("client_message_id", "quiz_publication:asker:qz-named")]]
    assert completeness == []
    assert published_question_addresses(tmp_path, [("asker", "qz-bool", 1)]) == {}


@pytest.mark.parametrize("rotated", [False, True], ids=["live-tail", "rotated-archive"])
def test_legacy_question_address_waits_for_unimported_chat_tail_and_archive(tmp_path, monkeypatch, rotated):
    """An unimported live chat tail or rotated archive from an older writer may hold a second copy of an
    unnamed legacy card even while ``range_coverage`` is complete; named and census lookups add no reads."""
    from ouroboros import dialogue_import
    from ouroboros.chat_references import published_question, published_question_addresses

    other = create_project(tmp_path, "other-room")["chat_id"]
    named = _asked(tmp_path, "qz-named", chat_id=1, at=0)
    _asked(tmp_path, "qz-dup", chat_id=1, named=False, at=1)
    legacy_one = _asked(tmp_path, "qz-one", chat_id=1, named=False, at=2)
    second = {"ts": _ts(3), "direction": "out", "chat_id": other, "task_id": "asker", "type": "quiz",
              "text": "Which format for the weekly report?", "quiz": {**QUESTION, "quiz_id": "qz-dup"}}
    if rotated:
        dialogue_test.seed(tmp_path, archives={"chat_20261120T000000.jsonl": [second]})
    else:
        dialogue_test.seed(tmp_path, live={"chat": [second]})
    assert ds.range_coverage(tmp_path, "chat") == {"imported": True, "pending": 0, "mismatch": 0, "gaps": 0}

    asked = [("asker", "qz-named", 1), ("asker", "qz-dup", 1), ("asker", "qz-one", 1)]
    legacy_keys = {key[:2] for key in asked}
    with monkeypatch.context() as fast:
        fast.setattr(dialogue_import, "legacy_replan_owed", lambda *a, **kw: pytest.fail("named/census checked replan"))
        fast.setattr(ds, "range_coverage", lambda *a, **kw: pytest.fail("named/census checked coverage"))
        assert published_question_addresses(tmp_path, [("asker", "qz-named", 1)], legacy={("asker", "qz-named")}) == {
            ("asker", "qz-named"): named}
        assert published_question_addresses(tmp_path, asked) == {("asker", "qz-named"): named}
        assert published_question(tmp_path, "asker", "qz-named", cache={}) is not None

    probes, real_probes = [], ds.iter_probes
    with monkeypatch.context() as reading:
        reading.setattr(dialogue_import, "cutover", lambda *a, **kw: pytest.fail("lookup started cutover"))
        reading.setattr(ds, "iter_probes", lambda root, stream, keys, **kw: probes.append(list(keys))
                        or real_probes(root, stream, probes[-1], **kw))
        assert published_question_addresses(tmp_path, asked, legacy=legacy_keys) == {("asker", "qz-named"): named}
        assert all(column == "client_message_id" for batch in probes for column, _ in batch), probes
        cache = {}
        assert published_question(tmp_path, "asker", "qz-dup", cache=cache) is None
        assert published_question(tmp_path, "asker", "qz-one", cache=cache) is None
        assert cache[("chat_whole",)] is False
    assert dialogue_import.legacy_replan_owed(tmp_path), "lookup must leave the chat tail/archive for boot"

    dialogue_import.run_dialogue_import(tmp_path)
    expected = {("asker", "qz-named"): named, ("asker", "qz-one"): legacy_one}
    assert published_question_addresses(tmp_path, asked, legacy=legacy_keys) == expected
    assert published_question_addresses(str(tmp_path), asked, legacy=legacy_keys) == expected
    assert published_question(tmp_path, "asker", "qz-dup", cache={}) is None
    assert format_address(row_address(published_question(tmp_path, "asker", "qz-one", cache={}).row)) == legacy_one


def test_legacy_question_address_ignores_unimported_progress_only_files(tmp_path):
    """Progress files hold no question cards, so they never block legacy chat lookup or lose their boot replan."""
    from ouroboros import dialogue_import
    from ouroboros.chat_references import published_question_addresses

    legacy = _asked(tmp_path, "qz-legacy", chat_id=1, named=False, at=1)
    dialogue_test.seed(
        tmp_path,
        live={"progress": [{"task_id": "asker", "type": "send_message", "text": "Working"}]},
        archives={"progress_20261120T000000.jsonl": [{"task_id": "asker", "type": "send_message", "text": "Earlier"}]},
    )
    assert published_question_addresses(tmp_path, [("asker", "qz-legacy", 1)], legacy={("asker", "qz-legacy")}) == {
        ("asker", "qz-legacy"): legacy}
    assert dialogue_import.legacy_replan_owed(tmp_path), "chat lookup must leave progress replan for boot"
