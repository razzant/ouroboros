"""Main reads its questions in one batch and places them by one prepared room rule.

The batch must preserve the full reader's forms, strict admission and per-member
gaps, and no question, action or counter may add a read of its own.
"""
from __future__ import annotations

import json
from contextlib import contextmanager

import pytest

from ouroboros import chat_references, project_admission, projects_registry, store, store_access, task_results, task_store
from ouroboros.gateway.main_decisions import main_decisions_snapshot, question_display_rooms
from ouroboros.main_room_state import main_room_snapshot
from ouroboros.owner_quiz import quiz_states, record_asked, record_publication, reconcile_terminal
from tests._queue_state import gateway, read_state  # noqa: F401
from tests._store_shared import seed_result
from tests.test_task_reads import BULK, METADATA_BULK


def _count_registry_parses(patching):
    """Every physical read-and-parse of the Project registry, counted where each reader opens it
    (``project_admission._registry_snapshot``): what the Main decisions branch of /api/state pays per Project
    lookup. The endpoint's other readers are a different cost and are not counted here."""
    parses, real = [], project_admission._registry_snapshot

    def counted(*args, **kwargs):
        parses.append(kwargs.get("allow_missing"))
        return real(*args, **kwargs)

    patching.setattr(project_admission, "_registry_snapshot", counted)
    return parses


def _prepared_rooms(patching):
    """What each strict room rule was prepared for, and the generations of ancestry its preparation read: a lineage
    read outside one is a read per row again."""
    prepared, generations, inside = [], [], []
    from ouroboros import store_binding_rows
    prepare, lineage = projects_registry.RoomResolver.for_tasks, store_binding_rows.capture_lineage

    def for_tasks(root, task_ids, **kwargs):
        asked = list(task_ids)
        inside.append(asked)
        try:
            rooms = prepare(root, asked, **kwargs)
        finally:
            inside.pop()
        prepared.append((set(asked), rooms.reserved))
        return rooms

    def read_lineage(txn, ids):
        generations.append(set(ids))
        return lineage(txn, ids) if inside else pytest.fail("a room was read apart from the one preparation")

    patching.setattr(projects_registry.RoomResolver, "for_tasks", for_tasks)
    patching.setattr(store_binding_rows, "capture_lineage", read_lineage)
    patching.setattr(projects_registry, "_read_lineage", _forbidden)
    return prepared, generations


def _forbidden(*_args, **_kwargs):
    pytest.fail("a question was read apart from the one batch")


def _ask(root, task_id, **fields):
    seed_result(root, task_id, {"task_id": task_id, "status": "completed", "chat_id": 1,
                               **BULK, "metadata": METADATA_BULK, **fields})
    record_asked(root, task_id, quiz_id="format", question="Which format?", options=["PDF", "HTML"],
                 option_details=["Printable", "Searchable"], recommended_index=1, chat_id=1)
    record_publication(root, task_id, "format", 1)
    reconcile_terminal(root, task_id)


@pytest.mark.parametrize("count", [1, 30])
def test_one_batch_and_one_prepared_room_rule_preserve_full_forms(tmp_path, monkeypatch, count):
    project = projects_registry.create_project(tmp_path, "converted", name="Converted room")
    seed_result(tmp_path, "root", {"status": "completed", "chat_id": 1})
    projects_registry.bind_task_to_project(tmp_path, "root", project["id"], origin={"absent": "system"})
    tasks = [f"author-{index}" for index in range(count)]
    for index, task_id in enumerate(tasks):
        seed_result(tmp_path, f"parent-{index}", {"status": "completed", "chat_id": 1, "parent_task_id": "root"})
        _ask(tmp_path, task_id, parent_task_id=f"parent-{index}", root_task_id="root",
             owner_wait={"quiz_id": "format", "state": "expired_terminal"})
    monkeypatch.setattr(projects_registry, "_TASK_LINEAGE", {})
    selections = []

    @contextmanager
    def traced(root, *, write):
        assert not write
        statements = []
        with store.open_store(root, write=False) as txn:
            txn.conn.set_trace_callback(statements.append)
            try:
                yield txn
            finally:
                txn.conn.set_trace_callback(None)
        selections.append([sql for sql in statements if "json_each(" in sql])

    with monkeypatch.context() as reading:
        reading.setattr(task_store, "open_store", traced)
        reading.setattr(projects_registry, "open_store", traced)
        reading.setattr(projects_registry, "list_reserved_projects", _forbidden)
        reading.setattr(task_store, "display_documents", _forbidden)
        reading.setattr(task_results, "load_task_result", _forbidden)
        (prepared, generations), parses = _prepared_rooms(reading), _count_registry_parses(reading)
        snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert len(parses) == 1, "one registry parse names every question's Project, never one per bound task"
    # One SQL page at both sizes, then two lineage generations and one addressed binding selection.
    [[questions], [authors, ancestors, bindings]] = selections
    assert "$.owner_quiz" in questions and "$.owner_wait" in questions
    assert all("parent_task_id" in sql for sql in (authors, ancestors)) and "task_bindings" in bindings
    assert generations == [set(tasks), {"root", *(f"parent-{index}" for index in range(count))}]
    [(asked, lent)] = prepared
    assert asked == set(tasks) and set(lent) == {project["id"]}
    assert snapshot["current_questions_complete"] is True and snapshot["current_questions_gaps"] == []
    assert len(snapshot["current_questions"]) == count
    assert {row["project_chat_id"] for row in snapshot["current_questions"]} == {project["chat_id"]}
    monkeypatch.setattr(task_store, "question_documents", lambda root: {
        task_id: task_results.load_task_result(root, task_id, strict=True) for task_id in tasks})
    assert main_decisions_snapshot(tmp_path, [], {}) == snapshot


@pytest.mark.parametrize("damage", ["json", "utf8", "missing", "identity", "status", "quiz", "null", "list", "block", "wait"])
def test_bad_member_keeps_its_gap_and_healthy_questions(tmp_path, damage):
    """What one stored document cannot say is its own gap, for the list and for Main's counter, beside everything the
    others and its own sound fields still say. No read failed, so the same revision has nothing more to give. The
    activity's facts call every unreadable record ``unavailable``, and ``invalid`` too only where damage is proved."""
    from ouroboros.gateway.state import _task_activity_facts

    for task_id in ("bad", "good"):
        _ask(tmp_path, task_id)
    before, counted = main_decisions_snapshot(tmp_path, [], {}), main_room_snapshot(tmp_path)
    assert (counted["open_questions"], counted["unanswered_finished"], counted["unconfirmed_answers"]) == ("0", "2", "0")
    with store.open_store(tmp_path, write=True) as txn:
        original = txn.body_text("bad")
        document = json.loads(original)
        body = {"json": "unreadable", "missing": None}.get(damage, json.dumps({**document, **{
            "identity": {"task_id": "other"}, "status": {"status": None}, "quiz": {"owner_quiz": "unreadable"},
            "list": {"owner_quiz": []}, "null": {"owner_quiz": None},
            "block": {"owner_quiz": {**document["owner_quiz"], "torn": "unreadable"}},
            "wait": {"owner_wait": "unreadable"}}.get(damage, {})}))
        if body is None:
            txn.conn.execute("DELETE FROM task_bodies WHERE task_id='bad'")
        elif damage == "utf8":
            txn.conn.execute("UPDATE task_bodies SET body=CAST(X'7B22FF' AS TEXT) WHERE task_id='bad'")
        else:
            txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='bad'", (body,))
    with store.open_store(tmp_path, write=False) as txn:
        revision = txn.revision()
    facts = _task_activity_facts(tmp_path, "bad")
    # The same strict admission as the list: neither a foreign id nor a missing status can identify a usable record.
    invalid = damage in {"json", "missing", "identity", "status"}
    assert (bool(facts.get("unavailable")), bool(facts.get("invalid"))) == (invalid or damage == "utf8", invalid)
    reads = {}
    snapshot = main_decisions_snapshot(tmp_path, [], {}, question_reads=reads)
    assert snapshot["current_questions_complete"] is False and reads == {}
    assert snapshot["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "bad"}]
    sound = {"good", "bad"} if damage in {"block", "wait"} else {"good"}
    assert snapshot["current_questions"] == [row for row in before["current_questions"] if row["task_id"] in sound]
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []
    unknown = main_room_snapshot(tmp_path)
    assert {unknown[key] for key in ("open_questions", "unanswered_finished", "unconfirmed_answers")} == {"unknown"}
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.revision() == revision, "a passive read never repairs its sources"
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("INSERT OR REPLACE INTO task_bodies (task_id,body) VALUES ('bad',?)", (original,))
    assert main_decisions_snapshot(tmp_path, [], {}) == before


def test_a_failed_batch_is_read_once_more_whole_and_all_reads_share_one_wait(tmp_path, monkeypatch):
    """Members and documents of two moments could miss a question published between them while another was delivered:
    the repeat is the whole batch, never a task at a time. The registry, the rooms and the cards' addresses follow
    within the same deadline, and Main's counter, which reads by itself, keeps to one too."""
    project = projects_registry.create_project(tmp_path, "converted")
    _ask(tmp_path, "author")
    projects_registry.bind_task_to_project(tmp_path, "author", project["id"], origin={"absent": "system"})
    expected, reads, waits = main_decisions_snapshot(tmp_path, [], {}), {}, []

    def within(owner, name, *failures):
        real, left = getattr(owner, name), list(failures)

        def read(*args, **kwargs):
            waits.append((name, store_access._SHARED_DEADLINE.get()))
            if left:
                raise left.pop()
            return real(*args, **kwargs)
        monkeypatch.setattr(owner, name, read)

    within(task_store, "question_documents", store.StoreBusy("batch unavailable"))
    within(project_admission, "_registry_snapshot")
    within(projects_registry.RoomResolver, "for_tasks")
    within(chat_references, "published_question_addresses")
    monkeypatch.setattr(task_results, "load_task_result", _forbidden)
    assert main_decisions_snapshot(tmp_path, [], {}, question_reads=reads) == expected and reads == {}
    listed = waits[:]
    waits.clear()
    assert main_room_snapshot(tmp_path)["unanswered_finished"] == "1"
    assert waits.pop(0)[0] == "_registry_snapshot"  # Main lends its existing map to the count.
    for seen, names in ((listed, ["question_documents", "question_documents", "for_tasks", "_registry_snapshot",
                                  "published_question_addresses"]), (waits, ["question_documents", "for_tasks"])):
        assert [name for name, _deadline in seen] == names
        [deadline] = {deadline for _name, deadline in seen}
        assert deadline is not None


def test_an_empty_census_still_proves_its_registry_and_a_detail_reads_it_once(tmp_path, monkeypatch):
    """Nothing asked is nothing to place, yet only a readable registry lets the answer be whole. A task's detail pays
    one parse for all its questions and none without them."""
    with monkeypatch.context() as reading:
        (prepared, _generations), parses = _prepared_rooms(reading), _count_registry_parses(reading)
        assert main_decisions_snapshot(tmp_path, [], {})["current_questions_complete"] is True
        assert question_display_rooms(tmp_path, "author", {}) == {}
        assert len(parses) == 1 and prepared == []
    _ask(tmp_path, "author")
    record_asked(tmp_path, "author", quiz_id="second", question="And the size?", options=["A4", "A5"], chat_id=1)
    with monkeypatch.context() as reading:
        (prepared, _generations), parses = _prepared_rooms(reading), _count_registry_parses(reading)
        placed = question_display_rooms(tmp_path, "author", quiz_states(tmp_path, "author"))
        assert placed == dict.fromkeys(("format", "second"), {"state": "known", "chat_id": 1, "project_id": ""})
        assert len(parses) == 1 and prepared == [({"author"}, {})]


@pytest.mark.parametrize("bound", [False, True], ids=["born", "moved"])
def test_only_a_selected_bad_route_withholds_a_question_wait_and_action(tmp_path, monkeypatch, bound):
    from ouroboros.gateway.state import _task_activity_facts
    from ouroboros.gateway.task_decision import question_response
    from ouroboros.owner_wait import set_owner_wait

    rooms = {name: projects_registry.create_project(tmp_path, name) for name in ("good", "bad", "quiet")}
    activities, details = [], []
    for task in ("good", "bad"):
        room = rooms[task]
        chat = 1 if bound else room["chat_id"]
        task_results.write_task_result(tmp_path, task, "running", chat_id=chat, project_id=room["id"])
        record_asked(tmp_path, task, quiz_id="q", question="Proceed?", options=["Yes"], chat_id=chat)
        record_publication(tmp_path, task, "q", chat)
        set_owner_wait(tmp_path, task, {"quiz_id": "q", "wait_id": "w", "state": "waiting"})
        if bound:
            projects_registry.bind_task_to_project(tmp_path, task, room["id"], origin={"absent": "system"})
        activity = {"activity_id": task, "project_id": room["id"], "chat_id": room["chat_id"],
                    "owner_wait": {"quiz_id": "q"}, "phase": "budget_paused", "pause_cause": "budget",
                    "can_resume": True}
        activities.append(activity)
        details.append((activity, _task_activity_facts(tmp_path, task)))

    path = projects_registry._registry_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    for room in data["projects"]:
        if room["id"] != "good":
            room["routing_generation"] = False
    path.write_text(json.dumps(data), encoding="utf-8")
    selected, route = [], project_admission.reserved_project_for_chat

    def checked(root, chat_id, *, rows=None):
        if rows is None or len(rows) != 1 or rows[0]["chat_id"] != chat_id:
            pytest.fail("the route must use just its prepared reservation")
        selected.append(rows[0]["id"])
        return route(root, chat_id, rows=rows)

    monkeypatch.setattr(project_admission, "reserved_project_for_chat", checked)
    parses = _count_registry_parses(monkeypatch)
    reads = {"details": details}
    body = main_decisions_snapshot(tmp_path, activities, {}, question_reads=reads)
    assert len(parses) == 1 and set(selected) == {"good", "bad"}
    assert not reads, "a malformed row is a stable gap at this revision"
    assert body["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "bad"}]
    assert body["main_attention_gaps"] == [{"reason": "action_room_unknown", "task_id": "bad"}]
    assert not body["current_questions_complete"] and not body["main_attention_complete"]
    [question], [action] = body["current_questions"], body["main_attention"]
    assert question["project_id"] == action["project_id"] == action["required_question"]["project_id"] == "good"
    assert activities[1]["required_question_unavailable"] and "required_question" not in activities[1]

    for task, expected in (("good", {"state": "known", "chat_id": rooms["good"]["chat_id"], "project_id": "good"}),
                           ("bad", {"state": "unknown"})):
        parses.clear()
        response = question_response(tmp_path, task, "q")
        assert len(parses) == 1 and response.status_code == 200
        assert json.loads(response.body)["question_rooms"] == {"q": expected}


def test_legacy_actor_supplies_only_a_checked_chat_for_a_wait(gateway, monkeypatch):  # noqa: F811
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.owner_wait import set_owner_wait

    root = gateway.root
    for tid in ("good", "bad"):
        room = projects_registry.create_project(root, tid)
        task_results.write_task_result(root, tid, "running", project_id=tid)  # no admitted chat
        record_asked(root, tid, quiz_id="q", question="Proceed?", options=["Yes"], wait_for_answer=True)
        set_owner_wait(root, tid, {"quiz_id": "q", "wait_id": "w", "state": "waiting"})
        gateway.running[tid] = {"task": {"id": tid, "project_id": tid, "chat_id": room["chat_id"]}}
    path = projects_registry._registry_path(root)
    data = json.loads(path.read_text(encoding="utf-8"))
    next(row for row in data["projects"] if row["id"] == "bad")["working_dir"] = False
    path.write_text(json.dumps(data), encoding="utf-8")
    parses = _count_registry_parses(monkeypatch)
    rows = {a["activity_id"]: a for a in _chat_activities_snapshot_safe(root, {}, direct_turns=[])}
    assert len(parses) == 1
    assert rows["good"]["required_question"]["project_id"] == "good"
    assert rows["bad"]["required_question_unavailable"] and "required_question" not in rows["bad"]
    assert rows["bad"]["owner_wait"] == rows["good"]["owner_wait"]


@pytest.mark.parametrize("conflict", [{"id": "b", "chat_id": 9}, {"id": "c", "chat_id": 8},
                                      {"id": "c", "chat_id": True}])
def test_unrelated_identity_damage_withholds_even_a_hidden_authors_main_room(tmp_path, conflict):
    _ask(tmp_path, "author", chat_id=0)
    path = projects_registry._registry_path(tmp_path)
    path.write_text(json.dumps({"projects": [{"id": "a", "chat_id": 7}, {"id": "b", "chat_id": 8}, conflict]}),
                    encoding="utf-8")
    reads = {}
    body = main_decisions_snapshot(tmp_path, [], {}, question_reads=reads)
    assert reads == {}  # identity damage lasts until the registry changes
    assert not body["current_questions"] and not body["current_questions_complete"]
    assert {"reason": "project_registry_unavailable"} in body["current_questions_gaps"]
    assert question_display_rooms(tmp_path, "author", quiz_states(tmp_path, "author")) == {"format": {"state": "unknown"}}
    assert main_room_snapshot(tmp_path)["unanswered_finished"] == "unknown"


@pytest.mark.parametrize("transient", [False, True])
def test_failed_registry_keeps_only_proven_unbound_main_without_another_read(tmp_path, monkeypatch, transient):
    from tests._bindings import save_bindings

    # A binding can precede its task and even name chat 1. Neither makes its descendant unbound.
    binding = {"project_id": "legacy", "project_chat_id": 1}
    save_bindings(tmp_path, {"bindings": {"ancestor": binding, "root": binding, "damaged": None}})
    seed_result(tmp_path, "middle", {"status": "completed", "parent_task_id": "ancestor"})
    quiz = {"quiz_id": "q", "state": "open", "publication_chat_id": 1, "publication_evidence": "pre_exposure"}
    for task_id, links in (("plain", {"parent_task_id": "absent"}), ("child", {"parent_task_id": "middle"}),
                           ("via-root", {"root_task_id": "root"}), ("damaged", {})):
        seed_result(tmp_path, task_id, {"status": "running", "chat_id": 1, "owner_quiz": {"q": quiz}, **links})

    if transient:
        def unavailable(*args, **kwargs):
            raise OSError("registry unavailable")
        monkeypatch.setattr(project_admission, "_registry_snapshot", unavailable)
    else:
        projects_registry._registry_path(tmp_path).write_text("unreadable", encoding="utf-8")
    prepared, _ = _prepared_rooms(monkeypatch)
    parses = _count_registry_parses(monkeypatch)
    monkeypatch.setattr(projects_registry, "get_reserved_project", _forbidden)
    monkeypatch.setattr(projects_registry, "reserved_project_chat_ids", _forbidden)
    parked = {"phase": "budget_paused", "pause_cause": "budget", "can_resume": True}
    activities = [{**parked, "activity_id": "plain", "chat_id": 1},
                  {**parked, "activity_id": "born", "chat_id": 7, "project_id": "garden"},
                  {**parked, "activity_id": "outside", "chat_id": 9}]
    reads, verdicts = {}, {}
    body = main_decisions_snapshot(tmp_path, activities, {}, question_reads=reads, verdicts=verdicts)
    assert len(parses) == len(prepared) == 1
    assert reads == ({"unread": True} if transient else {})
    assert [(row["task_id"], row["native"]) for row in body["current_questions"]] == [("plain", True)]
    registry, *gaps = body["current_questions_gaps"]
    assert registry == {"reason": "project_registry_unavailable"}
    assert {gap["task_id"] for gap in gaps} == {"child", "via-root", "damaged"}
    assert not body["main_attention"] and not body["main_attention_complete"]
    assert {tid: row["state"] for tid, row in verdicts.items()} == {
        "plain": "unconfirmed", "born": "unconfirmed", "outside": "elsewhere"}


def test_hidden_main_publications_use_the_prepared_reservation_for_list_and_counts(tmp_path, monkeypatch):
    """Only a Project's uncertain late answer counts. A private question from the same task stays in Main."""
    from ouroboros import dialogue_import

    publication = {"publication_chat_id": 1, "publication_evidence": "pre_exposure"}
    contact = {"task_id": "hidden", "binding_id": "place", "source_event_id": "event"}
    task_results.write_task_result(tmp_path, "hidden", "waiting", chat_id=0, owner_quiz={
        "open": {**publication, "quiz_id": "open", "state": "open", "question": "Which route?", "options": ["River"]},
        "late": {**publication, "quiz_id": "late", "state": "answered", "comment": "River",
                 "delivery": {"kind": "answer", "state": "owed", "reason_code": "late_answer_delivery_unknown"}},
        "private": {**publication, "quiz_id": "private", "state": "open", "presence_contact": contact},
    })
    dialogue_import.cutover(tmp_path)
    path = projects_registry._registry_path(tmp_path)
    legacy = {"id": "legacy", "chat_id": 1, "name": "Garden"}
    parses = _count_registry_parses(monkeypatch)
    for projects in ([], [legacy], [{**legacy, "lifecycle": False}]):
        path.write_text(json.dumps({"projects": projects}), encoding="utf-8")
        parses.clear()
        reads = {}
        body = main_decisions_snapshot(tmp_path, [], {}, question_reads=reads)
        assert len(parses) == 1 and not reads
        rows = {row["quiz_id"]: row for row in body["current_questions"]}
        assert rows["private"]["native"] and "project_id" not in rows["private"]
        snap = main_room_snapshot(tmp_path)
        assert len(parses) == 2, "the count borrows Main's one registry read"
        counts = snap["open_questions"], snap["unanswered_finished"], snap["unconfirmed_answers"]
        if projects and projects != [legacy]:
            assert set(rows) == {"private"} and counts == ("unknown",) * 3
            assert body["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "hidden"}]
            continue
        assert body["current_questions_complete"] and set(rows) == {"open", "late", "private"}
        assert counts == ("2", "0", "1" if projects else "0")
        for quiz_id in ("open", "late"):
            row = rows[quiz_id]
            if projects:
                assert (row["project_id"], row["project_chat_id"], row["project_name"]) == ("legacy", 1, "Garden")
            else:
                assert row["native"] and "project_id" not in row


def test_attention_rows_share_one_prepared_room_rule(tmp_path, monkeypatch):
    """The attention loop's rooms and the Panic labels come from ONE strict preparation for a whole census page: each
    row that asks for its room, with the parent and root it is asked by, and no row that asks nothing. Each row lands
    at the nearest durable binding its ancestry confirms."""
    from ouroboros.task_results import write_task_result

    project = projects_registry.create_project(tmp_path, "converted", name="Converted room")
    count = 30
    helpers = [f"helper-{index}" for index in range(count)]
    write_task_result(tmp_path, "root", "running", chat_id=1, root_task_id="root", delegation_role="root")
    write_task_result(tmp_path, "middle", "running", chat_id=1, root_task_id="root",
                      parent_task_id="root", delegation_role="subagent")
    projects_registry.bind_task_to_project(tmp_path, "middle", project["id"], origin={"absent": "system"})
    rows = []
    for task_id in helpers:
        write_task_result(tmp_path, task_id, "running", chat_id=1, root_task_id="root",
                          parent_task_id="middle", delegation_role="subagent")
        rows.append({"activity_id": task_id, "chat_id": 1, "phase": "budget_paused", "pause_cause": "budget",
                     "can_resume": True, "cancelable": False, "parent_task_id": "middle", "root_task_id": "root"})
    rows += [{"activity_id": task_id, "chat_id": 1, "phase": "working"} for task_id in ("held", "quiet")]
    monkeypatch.setattr(projects_registry, "_TASK_LINEAGE", {})
    with monkeypatch.context() as reading:
        (prepared, generations), parses = _prepared_rooms(reading), _count_registry_parses(reading)
        labels = {"held": {}}
        snapshot = main_decisions_snapshot(tmp_path, rows, {}, recovery_rooms=labels)
    assert len(parses) == 1, "30 actions bound through one ancestor share the snapshot's one registry parse"
    assert generations == [{*helpers, "middle", "root", "held"}]  # parent/root hints are already in this selection
    [(asked, lent)] = prepared
    assert asked == {*helpers, "middle", "root", "held"} and set(lent) == {project["id"]}
    assert labels == {"held": {"chat_id": 1}}
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []
    assert len(snapshot["main_attention"]) == count
    assert {row["project_id"] for row in snapshot["main_attention"]} == {project["id"]}
    assert {row["chat_id"] for row in snapshot["main_attention"]} == {project["chat_id"]}


@pytest.mark.parametrize("count", [1, 30])
def test_the_main_decisions_branch_of_one_state_get_parses_the_registry_once(gateway, monkeypatch, count):  # noqa: F811
    """One real GET with a waiting root and held helpers. Count both the census detail and the
    Main decisions branch, leaving conversion, the sidebar and the external bindings map apart."""
    from ouroboros.gateway import main_decisions, state
    from ouroboros.owner_wait import set_owner_wait
    from ouroboros.task_results import write_task_result

    root = gateway.root
    project = projects_registry.create_project(root, "converted", name="Converted room")
    write_task_result(root, "root", "running", chat_id=1, root_task_id="root", delegation_role="root")
    record_asked(root, "root", quiz_id="q", question="Go on?", options=["Yes"], chat_id=1)
    record_publication(root, "root", "q", 1)
    set_owner_wait(root, "root", {"quiz_id": "q", "wait_id": "w", "state": "waiting"})
    projects_registry.bind_task_to_project(root, "root", project["id"], origin={"absent": "system"})
    write_task_result(root, "middle", "running", chat_id=1, root_task_id="root", parent_task_id="root",
                      delegation_role="subagent")
    projects_registry.bind_task_to_project(root, "middle", project["id"], origin={"absent": "system"})
    for index in range(count):
        task_id = f"helper-{index}"
        write_task_result(root, task_id, "running", chat_id=1, root_task_id="root", parent_task_id="middle",
                          delegation_role="subagent")
        gateway.pending.append({"id": task_id, "chat_id": 1, "budget_drive_root": str(root), "parent_task_id": "middle",
                                "root_task_id": "root", "delegation_role": "subagent",
                                "_budget_pause_hold": {"reason": "owner_restart_hold", "selected": False,
                                                       "dispatchable": False}})
    gateway.running["root"] = {"task": {"id": "root", "root_task_id": "root", "chat_id": 1,
                                        "budget_drive_root": str(root), "_attempt": 3}, "attempt": 3, "started_at": 1.0}
    branches = []
    for module, name in ((state, "_row_details"), (main_decisions, "main_decisions_snapshot")):
        real = getattr(module, name)

        def measured(*args, _real=real, **kwargs):
            with monkeypatch.context() as counting:
                branches.append(_count_registry_parses(counting))
                return _real(*args, **kwargs)

        monkeypatch.setattr(module, name, measured)
    payload = read_state(gateway)
    [row] = payload["active_chat_activities"]
    assert row["required_question"]["project_id"] == payload["current_questions"][0]["project_id"] == project["id"]
    assert payload["main_attention_complete"] is True and payload["main_attention_gaps"] == []
    assert len(payload["main_attention"]) == count
    assert {row["project_id"] for row in payload["main_attention"]} == {project["id"]}
    assert [len(parses) for parses in branches] == [0, 1]


def test_standalone_wait_survives_a_failed_registry_without_retrying_or_guessing(gateway, monkeypatch):  # noqa: F811
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.owner_wait import set_owner_wait

    root = gateway.root
    project = projects_registry.create_project(root, "survey")
    identity = {"project_id": project["id"], "chat_id": project["chat_id"]}
    task_results.write_task_result(root, "asker", "running", **identity)
    record_asked(root, "asker", quiz_id="q", question="Proceed?", options=["Yes"], chat_id=identity["chat_id"])
    record_publication(root, "asker", "q", identity["chat_id"])
    set_owner_wait(root, "asker", {"quiz_id": "q", "wait_id": "w", "state": "waiting"})
    gateway.running["asker"] = {"task": {"id": "asker", **identity}}
    attempts = []

    def unavailable(root, **kwargs):
        attempts.append(kwargs["require_known_absence"])
        raise OSError("registry unavailable")

    with monkeypatch.context() as busy:
        busy.setattr(project_admission, "_registry_snapshot", unavailable)
        [failed] = _chat_activities_snapshot_safe(root, {}, direct_turns=[])
        assert attempts == [True]
        [plain] = _chat_activities_snapshot_safe(root, {}, direct_turns=[], question_details=False)
        assert attempts == [True] and "required_question" not in plain
    [known] = _chat_activities_snapshot_safe(root, {}, direct_turns=[])
    assert failed["required_question_unavailable"] and "required_question" not in failed
    assert failed["owner_wait"] == known["owner_wait"] == {
        "quiz_id": "q", "owner_wait_state": "waiting", "quiz_state": "open"}
    assert known["required_question"]["project_id"] == project["id"]
