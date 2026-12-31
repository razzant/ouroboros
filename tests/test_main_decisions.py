"""Current Main decisions survive history horizons and share canonical controls."""
import json
import pytest

from ouroboros import obligations, store
from ouroboros.gateway.main_decisions import main_decisions_snapshot
from ouroboros.owner_quiz import quiz_states, record_asked, record_publication, reconcile_terminal
from ouroboros.projects_registry import create_project
from ouroboros.startup_migrations import prepare_startup_state
from ouroboros.store_import import run_legacy_reconcile
from ouroboros.task_results import write_task_result
from tests._bindings import load_bindings, save_bindings
from tests._queue_state import gateway, read_state  # noqa: F401


def corrupt_body(root, task_id="task"):
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE task_bodies SET body='unreadable' WHERE task_id=?", (task_id,))


def project_task(root, task_id="task"):
    project = create_project(root, "project", name="Current Project")
    write_task_result(root, task_id, "running", project_id=project["id"], chat_id=project["chat_id"])
    return project


def older_body_ask(root, task_id, quiz_id, **fields):
    """An ask as an older body left it: no delivery record and no publication address
    (this body's ``record_asked`` owes its own publication, so it is not legacy)."""
    from ouroboros.owner_quiz import _mutate_projection

    record_asked(root, task_id, quiz_id=quiz_id, question=fields.pop("question", "Still needed?"),
                 options=fields.pop("options", ["Yes", "No"]), **fields)

    def legacy(quizzes):
        for key in ("publication_chat_id", "publication_evidence", "publication_bound_at", "published_at", "delivery"):
            quizzes[quiz_id].pop(key, None)
        return True
    _mutate_projection(root, task_id, legacy)


def test_all_accepted_optional_questions_survive_terminal_and_initial_history(tmp_path, monkeypatch):
    project = project_task(tmp_path)
    # Each wave obeys the existing 16 OPEN admission. Expiry must not erase the
    # previously accepted questions to make room for subsequent task attempts.
    for wave in range(3):
        for index in range(16):
            record_asked(tmp_path, "task", quiz_id=f"q-{wave}-{index}", question="Choose a format",
                         options=["PDF", "HTML"], assumption="HTML meanwhile")
            record_publication(tmp_path, "task", f"q-{wave}-{index}", project["chat_id"])
        reconcile_terminal(tmp_path, "task")
    # No biography enumeration is allowed on this ordinary state read.
    from ouroboros.memory import Memory
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *a, **k: pytest.fail("history scan"))
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is True
    assert len(snapshot["current_questions"]) == 48
    assert {row["quiz_state"] for row in snapshot["current_questions"]} == {"expired_terminal"}
    assert all(row["assumption"] == "HTML meanwhile" for row in snapshot["current_questions"])


def test_lifecycle_import_recovers_pre_index_questions_once(tmp_path, monkeypatch):
    project = project_task(tmp_path)
    older_body_ask(tmp_path, "task", "older")
    from ouroboros.utils import append_jsonl
    append_jsonl(tmp_path / "logs/chat.jsonl", {"direction": "out", "type": "quiz",
                 "task_id": "task", "chat_id": project["chat_id"], "quiz": {"quiz_id": "older"}})
    assert main_decisions_snapshot(tmp_path, [], {})["current_questions"] == []
    prepare_startup_state(tmp_path)
    assert len(main_decisions_snapshot(tmp_path, [], {})["current_questions"]) == 1
    from ouroboros import startup_migrations
    monkeypatch.setattr(startup_migrations, "_legacy_question_publications", lambda *a: pytest.fail("repeat import"))
    report = prepare_startup_state(tmp_path)
    assert report["imported"] is False and report["question_publications"] == {}


def test_store_published_before_the_question_flag_gains_it_once_at_boot(tmp_path):
    from ouroboros.store_import import ensure_current_store
    project = project_task(tmp_path)
    record_asked(tmp_path, "task", quiz_id="q", question="?", options=["a", "b"])
    record_publication(tmp_path, "task", "q", project["chat_id"])
    with store.open_store(tmp_path, write=True) as txn:  # the column set before ``owner_questions``
        txn.conn.execute("DROP INDEX tasks_has_owner_questions")
        txn.conn.execute("DROP INDEX tasks_underived_flags")
        txn.conn.execute("ALTER TABLE tasks DROP COLUMN has_owner_questions")
        txn.set_meta("schema_version", 1)
    assert ensure_current_store(tmp_path, with_children=False)["flag_columns_added"] == ["owner_questions"]
    assert set(obligations.members(tmp_path, "owner_questions")) == {"task"}
    assert len(main_decisions_snapshot(tmp_path, [], {})["current_questions"]) == 1
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.meta("schema_version") == store.SCHEMA_VERSION
    assert "flag_columns_added" not in ensure_current_store(tmp_path, with_children=False)


def schema_one_write(root, document):
    """A schema-1 body's ``Txn.store_task`` on an upgraded store (a rollback's write): its own
    column list, which predates the nullable additions; it never touches ``schema_version``."""
    task_id = str(document["task_id"])
    with store.open_store(root, write=True) as txn:
        columns = {key: value for key, value in store.typed_columns(document).items()
                   if key not in {"has_owner_questions", "review_collection_pending", "plan_collection_pending"}}
        columns["write_seq"] = (txn.row(task_id, "write_seq") or 0) + 1
        txn.conn.execute("INSERT OR REPLACE INTO task_bodies (task_id, body) VALUES (?, ?)",
                         (task_id, store.encode_document(document)))
        names = ("task_id", *columns)
        txn.conn.execute(f"INSERT OR REPLACE INTO tasks ({','.join(names)}) VALUES ({','.join('?' * len(names))})",
                         (task_id, *columns.values()))


def test_questions_an_older_body_rewrote_or_asked_return_to_main_after_legacy_job(tmp_path, monkeypatch):
    from ouroboros import startup_migrations
    from ouroboros.owner_quiz import mark_discharged, quiz_delivery_due, record_answered
    from ouroboros.task_store import read_document
    from ouroboros.utils import append_jsonl
    project = project_task(tmp_path)
    for quiz_id in ("kept", "owed", "settled"):
        record_asked(tmp_path, "task", quiz_id=quiz_id, question=f"{quiz_id}?", options=["a", "b"])
        record_publication(tmp_path, "task", quiz_id, project["chat_id"])
    record_answered(tmp_path, "task", quiz_id="owed", option_index=0, request_id="r-owed")
    record_answered(tmp_path, "task", quiz_id="settled", option_index=1, request_id="r-settled")
    mark_discharged(tmp_path, "task", "settled")
    prepare_startup_state(tmp_path)  # this body's generation watermarks exist before the rollback
    # The rolled-back body finishes the asking task and asks on another one: its quiz block has
    # neither a delivery record nor a publication address; its own send put the card in chat.
    schema_one_write(tmp_path, {**read_document(tmp_path, "task"), "status": "completed"})
    write_task_result(tmp_path, "later", "running", project_id=project["id"], chat_id=project["chat_id"])
    schema_one_write(tmp_path, {**read_document(tmp_path, "later"), "owner_quiz": {"older": {
        "quiz_id": "older", "question": "Which?", "options": ["x", "y"], "stake": "", "assumption": "",
        "state": "open", "asked_at": "2026-10-12T00:00:00+00:00", "chat_id": project["chat_id"]}}})
    append_jsonl(tmp_path / "logs/chat.jsonl", {"direction": "out", "type": "quiz", "task_id": "later",
                 "chat_id": project["chat_id"], "quiz": {"quiz_id": "older"}})
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.meta("schema_version") == store.SCHEMA_VERSION
        assert [txn.row(tid, "has_owner_questions") for tid in ("task", "later")] == [None, None]
    report = prepare_startup_state(tmp_path)  # the return to this body
    assert report["flag_rows_derived"] == 2 and report["question_publications"] == {}
    assert run_legacy_reconcile(tmp_path)["question_publications"] == {"bound": 1, "unknown": 0}
    assert set(obligations.members(tmp_path, "owner_questions")) == {"task", "later"}
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is True and snapshot["current_questions_gaps"] == []
    assert {(row["task_id"], row["quiz_id"]) for row in snapshot["current_questions"]} == {
        ("task", "kept"), ("task", "owed"), ("later", "older")}  # a settled answer stays settled
    assert quiz_delivery_due(read_document(tmp_path, "task")["owner_quiz"]["owed"])  # recovery owes it again
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.meta("schema_version") == store.SCHEMA_VERSION
    monkeypatch.setattr(startup_migrations, "_legacy_question_publications", lambda *a: pytest.fail("repeat import"))
    assert "flag_rows_derived" not in prepare_startup_state(tmp_path)


def test_the_explicit_rebuild_derives_every_question_flag_from_its_body(tmp_path):
    project = project_task(tmp_path)
    record_asked(tmp_path, "task", quiz_id="q", question="?", options=["a", "b"])
    record_publication(tmp_path, "task", "q", project["chat_id"])
    write_task_result(tmp_path, "quiet", "completed")
    with store.open_store(tmp_path, write=True) as txn:  # a derived fact gone wrong by any means
        txn.conn.execute("UPDATE tasks SET has_owner_questions = 1 - has_owner_questions")
    assert set(obligations.members(tmp_path, "owner_questions")) == {"quiet"}
    assert "flag_rows_derived" not in prepare_startup_state(tmp_path)  # an ordinary boot trusts derived rows
    assert prepare_startup_state(tmp_path, rebuild=True)["flag_rows_derived"] == 2
    assert set(obligations.members(tmp_path, "owner_questions")) == {"task"}
    assert len(main_decisions_snapshot(tmp_path, [], {})["current_questions"]) == 1


def test_flag_upgrade_keeps_an_undecodable_body_owed_and_disclosed(tmp_path):
    from ouroboros.store_import import ensure_current_store
    project_task(tmp_path)
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DROP INDEX tasks_has_owner_questions")
        txn.conn.execute("DROP INDEX tasks_underived_flags")
        txn.conn.execute("ALTER TABLE tasks DROP COLUMN has_owner_questions")
    corrupt_body(tmp_path)
    assert ensure_current_store(tmp_path, with_children=False)["flag_columns_added"] == ["owner_questions"]
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is False
    assert snapshot["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "task"}]


@pytest.mark.parametrize("evidence", ["none", "ambiguous"])
def test_legacy_import_does_not_guess_from_current_routing_or_partial_history(tmp_path, evidence):
    project = project_task(tmp_path)
    older_body_ask(tmp_path, "task", "older", question="?", options=["a", "b"], chat_id=project["chat_id"])
    from ouroboros.utils import append_jsonl
    if evidence != "none":
        for chat_id in [project["chat_id"], 1] if evidence == "ambiguous" else [project["chat_id"]]:
            append_jsonl(tmp_path / "logs/chat.jsonl", {"direction": "out", "type": "quiz",
                         "task_id": "task", "chat_id": chat_id, "quiz": {"quiz_id": "older"}})
    prepare_startup_state(tmp_path)
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions"] == []
    assert snapshot["current_questions_complete"] is False
    assert snapshot["current_questions_gaps"] == [
        {"reason": "publication_address_unknown", "task_id": "task", "quiz_id": "older"}]
    assert "task" in obligations.members(tmp_path, "owner_questions")


def test_question_read_is_readonly(tmp_path):
    project = project_task(tmp_path)
    record_asked(tmp_path, "task", quiz_id="q", question="?", options=["a", "b"])
    record_publication(tmp_path, "task", "q", project["chat_id"])
    with store.open_store(tmp_path, write=False) as txn:
        revision = txn.revision()
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert len(snapshot["current_questions"]) == 1
    assert snapshot["current_questions_complete"] is True and snapshot["current_questions_gaps"] == []
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.json")} == before
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.revision() == revision


@pytest.mark.parametrize(("second", "order", "room", "chat_id"), [
    pytest.param(1, ("waited", "calm"), "main", 1, id='distinct-times-main-1'),
    pytest.param(0, ("calm", "waited"), "agent-to-agent", -1001, id='tied-times-agent-to-agent--1001'),
])
def test_mains_own_unanswered_questions_are_named_by_identity_and_other_rooms_stay_out(
        tmp_path, monkeypatch, room, chat_id, second, order):
    """Main's waiting count reaches Main's own unanswered questions, whose cards are already its native
    history: the census names each by identity and text, for the pill's list, and never builds a copy (no
    options, stake or assumption). Another known room that is neither Main nor a Project stays out of Main,
    without a gap."""
    from ouroboros.owner_quiz import mark_discharged, record_answered
    from ouroboros.owner_wait import set_owner_wait

    write_task_result(tmp_path, "author", "running", chat_id=chat_id)
    asked = []
    # Coarse clocks can give both questions the same timestamp; identity breaks that tie.
    for quiz_id, tick in (("waited", 0), ("calm", second)):
        monkeypatch.setattr("ouroboros.owner_quiz.utc_now_iso", lambda tick=tick: f"2026-01-01T00:00:0{tick}+00:00")
        asked.append(record_asked(tmp_path, "author", quiz_id=quiz_id, question=f"{quiz_id}?", options=["Yes", "No"],
                                  wait_for_answer=quiz_id == "waited", chat_id=chat_id))
    for block in asked:
        record_publication(tmp_path, "author", block["quiz_id"], chat_id)
    set_owner_wait(tmp_path, "author", {"quiz_id": "waited", "wait_id": "w", "state": "waiting"})
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is True and snapshot["current_questions_gaps"] == []
    if room != "main":
        assert snapshot["current_questions"] == []
        return
    waited, calm = asked
    expected = {
        "waited": {"task_id": "author", "quiz_id": "waited", "chat_id": 1, "native": True, "quiz_state": "open",
         "ts": waited["asked_at"], "question": "waited?", "owner_wait_state": "waiting", "wait_for_answer": True},
        "calm": {"task_id": "author", "quiz_id": "calm", "chat_id": 1, "native": True, "quiz_state": "open",
         "ts": calm["asked_at"], "question": "calm?"}}
    assert snapshot["current_questions"] == [expected[quiz_id] for quiz_id in order]
    # A bound that closed is said on the row too, as a Project's pointer says it: never a wait nobody holds.
    from ouroboros.owner_quiz import mark_wait_ended

    assert mark_wait_ended(tmp_path, "author", "waited") is True
    set_owner_wait(tmp_path, "author", {"quiz_id": "calm", "wait_id": "w2", "state": "waiting"})
    ended = {row["quiz_id"]: row for row in main_decisions_snapshot(tmp_path, [], {})["current_questions"]}
    assert ended["waited"]["wait_ended_at"] and ended["waited"]["owner_wait_state"] == "resumed"
    assert ended["calm"]["owner_wait_state"] == "waiting" and "wait_ended_at" not in ended["calm"]
    # Unanswered stays current after its author finishes; an answered one leaves once delivered.
    reconcile_terminal(tmp_path, "author")
    rows = main_decisions_snapshot(tmp_path, [], {})["current_questions"]
    assert [(row["quiz_id"], row["quiz_state"], row["native"]) for row in rows] == [
        (quiz_id, "expired_terminal", True) for quiz_id in order]
    record_answered(tmp_path, "author", quiz_id="calm", option_index=0, request_id="owner", allow_expired=True)
    mark_discharged(tmp_path, "author", "calm")
    assert [row["quiz_id"] for row in main_decisions_snapshot(tmp_path, [], {})["current_questions"]] == ["waited"]


def test_mains_own_secret_request_says_so_in_the_census(tmp_path):
    """A reader that has not read the card (the terminal's `/secret`) knows it from the row, as from a Project's."""
    request = {"plugin_name": "Example integration", "fields": [{"id": "token", "setting_key": "EXAMPLE_TOKEN"}]}
    write_task_result(tmp_path, "author", "running", chat_id=1)
    record_asked(tmp_path, "author", quiz_id="q", question="Secret needed", options=[], chat_id=1, secret_request=request)
    record_publication(tmp_path, "author", "q", 1)
    [row] = main_decisions_snapshot(tmp_path, [], {})["current_questions"]
    assert (row["native"], row["question"], row["secret_request"]) == (True, "Secret needed", request)
    assert "options" not in row


def test_unavailable_index_or_member_is_not_complete_empty(tmp_path, monkeypatch):
    project_task(tmp_path)
    assert main_decisions_snapshot(tmp_path, [], {})["current_questions_complete"] is True
    record_asked(tmp_path, "task", quiz_id="q", question="?", options=["a", "b"])
    with monkeypatch.context() as patched:
        patched.setattr(obligations, "members_in", lambda *a, **kw: (_ for _ in ()).throw(store.StoreBusy("busy")))
        snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is False
    assert snapshot["current_questions_gaps"] == [{"reason": "question_index_unavailable"}]
    corrupt_body(tmp_path)
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is False
    assert snapshot["current_questions"] == []
    assert snapshot["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "task"}]


@pytest.mark.parametrize("state", ["answered", "closed"])
def test_settled_question_remains_current_until_delivery_is_discharged(tmp_path, state):
    from ouroboros.owner_quiz import mark_discharged, record_answered, record_closed
    project = project_task(tmp_path)
    record_asked(tmp_path, "task", quiz_id="q", question="?", options=["a", "b"])
    record_publication(tmp_path, "task", "q", project["chat_id"])
    if state == "closed":
        record_closed(tmp_path, "task", quiz_id="q", actor_task_id="task", reason="The requested format is obsolete")
    else:
        record_answered(tmp_path, "task", quiz_id="q", option_index=0, request_id="accepted")
    [row] = main_decisions_snapshot(tmp_path, [], {})["current_questions"]
    assert row["quiz_state"] == state
    assert row["question_delivery"] == {"kind": "closure" if state == "closed" else "answer", "state": "owed"}
    mark_discharged(tmp_path, "task", "q")
    assert main_decisions_snapshot(tmp_path, [], {})["current_questions"] == []


def test_unpublished_question_is_not_exposed_and_rebuild_leaves_it_its_own_publication(tmp_path):
    from ouroboros.owner_quiz import quiz_states

    project_task(tmp_path)
    record_asked(tmp_path, "task", quiz_id="q", question="?", options=["a", "b"])
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions"] == [] and snapshot["current_questions_complete"] is False
    prepare_startup_state(tmp_path, rebuild=True)
    assert "task" in obligations.members(tmp_path, "owner_questions")
    # Not legacy: this body owes and binds its own publication, so the import records no unknown.
    assert "question:task:q" not in obligations.members(tmp_path, "unknowns")
    delivery = quiz_states(tmp_path, "task")["q"]["delivery"]
    assert (delivery["kind"], delivery["state"]) == ("publication", "owed")
    assert main_decisions_snapshot(tmp_path, [], {})["current_questions_gaps"] == [
        {"reason": "publication_address_unknown", "task_id": "task", "quiz_id": "q"}]


def test_an_older_bodys_ask_imports_without_turning_a_current_owed_publication_unknown(tmp_path, monkeypatch):
    """F2: after a rollback the one-time import runs for the older body's ask, while a current ask
    still owes its own publication. The import must not record that ask as a ``question:`` unknown:
    once the body publishes it, later boots return early and nothing would clear the row."""
    from ouroboros import startup_migrations
    from ouroboros.owner_quiz import mark_published
    from ouroboros.utils import append_jsonl

    project = project_task(tmp_path)
    record_asked(tmp_path, "task", quiz_id="current", question="Current?", options=["a", "b"])
    prepare_startup_state(tmp_path)  # this body's watermarks exist before the rollback
    write_task_result(tmp_path, "later", "running", project_id=project["id"], chat_id=project["chat_id"])
    older_body_ask(tmp_path, "later", "older", chat_id=project["chat_id"])
    append_jsonl(tmp_path / "logs/chat.jsonl", {"direction": "out", "type": "quiz", "task_id": "later",
                 "chat_id": project["chat_id"], "quiz": {"quiz_id": "older"}})
    assert prepare_startup_state(tmp_path)["question_publications"] == {}
    assert run_legacy_reconcile(tmp_path)["question_publications"] == {"bound": 1, "unknown": 0}
    assert not [key for key in obligations.members(tmp_path, "unknowns") if key.startswith("question:")]
    record_publication(tmp_path, "task", "current", project["chat_id"])  # the body publishes its own ask
    mark_published(tmp_path, "task", "current")
    monkeypatch.setattr(startup_migrations, "_legacy_question_publications", lambda *a: pytest.fail("repeat import"))
    assert prepare_startup_state(tmp_path)["question_publications"] == {}
    assert not [key for key in obligations.members(tmp_path, "unknowns") if key.startswith("question:")]
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is True and snapshot["current_questions_gaps"] == []
    assert {(row["task_id"], row["quiz_id"]) for row in snapshot["current_questions"]} == {
        ("task", "current"), ("later", "older")}


def test_corrupt_registry_and_unconfirmed_binding_are_not_complete_empty(tmp_path):
    project_task(tmp_path)
    obligations.add(tmp_path, "owner_questions", "task")
    assert main_decisions_snapshot(tmp_path, [], {}, bindings_complete=False)["current_questions_complete"] is False
    from ouroboros import projects_registry
    # Registry's strict read reports corruption; its display-only default would
    # silently return [], falsely withdrawing current questions and controls.
    projects_registry._registry_path(tmp_path).write_text("unreadable")
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is False and snapshot["main_attention_complete"] is False


def test_a_corrupt_registry_keeps_an_unbound_main_question_and_leaves_rooms_that_need_it_a_gap(tmp_path):
    """The registry holds back only what depends on it. An unbound Main author's question and a private one stay
    Main's in a census that says it is incomplete. Work bound to a Project, work born in one, and a hidden author's
    question published in Main, which a legacy Project can reserve, are gaps until the registry is readable."""
    from ouroboros import projects_registry

    project = create_project(tmp_path, "project", name="Current Project")
    contact = {"task_id": "hidden", "binding_id": "place", "source_event_id": "event"}
    for task_id, fields in (("plain", {"chat_id": 1}), ("moved", {"chat_id": 1}), ("hidden", {"chat_id": 0}),
                            ("born", {"chat_id": project["chat_id"], "project_id": project["id"]})):
        write_task_result(tmp_path, task_id, "running", **fields)
        # The private question follows an ordinary one, whose unknown room must not take it along.
        for quiz_id in ("q", "then-private") if task_id == "hidden" else ("q",):
            record_asked(tmp_path, task_id, quiz_id=quiz_id, question="Which format?", options=["PDF", "HTML"],
                         presence_contact=contact if quiz_id == "then-private" else None)
            record_publication(tmp_path, task_id, quiz_id, fields["chat_id"] or 1)
    projects_registry.bind_task_to_project(tmp_path, "moved", project["id"], origin={"absent": "system"})

    def shown():
        snapshot = main_decisions_snapshot(tmp_path, [], {})
        return snapshot, {(row["task_id"], row["quiz_id"]): row.get("project_id", "")
                          for row in snapshot["current_questions"]}

    path = projects_registry._registry_path(tmp_path)
    readable = path.read_text(encoding="utf-8")
    path.write_text("unreadable", encoding="utf-8")
    snapshot, rows = shown()
    assert rows == {("plain", "q"): "", ("hidden", "then-private"): ""}
    assert all(row["native"] and row["chat_id"] == 1 for row in snapshot["current_questions"])
    assert snapshot["current_questions_complete"] is False
    registry, *held = snapshot["current_questions_gaps"]
    assert registry == {"reason": "project_registry_unavailable"}
    assert sorted(held, key=lambda gap: gap["task_id"]) == [
        {"reason": "question_source_unavailable", "task_id": task_id} for task_id in ("born", "hidden", "moved")]

    path.write_text(readable, encoding="utf-8")
    snapshot, rows = shown()
    assert snapshot["current_questions_complete"] is True and snapshot["current_questions_gaps"] == []
    assert rows == {("plain", "q"): "", ("hidden", "q"): "", ("hidden", "then-private"): "",
                    ("moved", "q"): project["id"], ("born", "q"): project["id"]}


@pytest.mark.parametrize("reason,automatic,source,expected", [
    ("auth", True, "codex", True), ("quota", True, "codex", False),
    ("auth_quota", True, "codex", False), ("unavailable", True, "codex", False),
])
def test_human_required_waits_use_owner_capability_not_blanket_reason_exclusion(
        tmp_path, reason, automatic, source, expected):
    from ouroboros.model_wait import TaskModelWait
    from ouroboros.task_results import load_task_result
    project = project_task(tmp_path)
    obligations.add(tmp_path, "owner_questions", "task")
    wait = {"wait_id": "wait", "task_attempt": 2, "state": "waiting", "reason": reason,
            "auto_continue": automatic, "source": source}
    owner = TaskModelWait(task={"id": "task", "_attempt": 2}, drive_root=tmp_path,
                          event_queue=None, worker_slot_held=True)
    owner._publish(wait)
    assert wait["requires_owner_action"] is expected
    assert load_task_result(tmp_path, "task")["model_waits"]["wait"] == wait
    activity = {"activity_id": "task", "project_id": project["id"], "phase": "working",
                "task_attempt": 2, "model_waits": {"wait": wait}}
    snapshot = main_decisions_snapshot(tmp_path, [activity], {})
    assert snapshot["main_attention_complete"] is True
    assert bool(snapshot["main_attention"]) is expected
    if expected:
        assert snapshot["main_attention"][0]["model_waits"] == {"wait": wait}
    activity["task_attempt"] = 3
    assert main_decisions_snapshot(tmp_path, [activity], {})["main_attention"] == []
    owner._publish({**wait, "state": "resolved"})
    assert load_task_result(tmp_path, "task")["model_waits"]["wait"]["requires_owner_action"] is False


def test_wait_owner_recomputes_human_fact_on_each_control_revision(tmp_path, monkeypatch):
    from ouroboros.gateway.task_model_wait import _decide
    from ouroboros.model_wait import TaskModelWait
    from supervisor import queue

    project_task(tmp_path)
    task = {"id": "task", "drive_root": str(tmp_path), "_attempt": 2}
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "RUNNING", {"task": {"task": task, "attempt": 2}})
    owner = TaskModelWait(task=task, drive_root=tmp_path,
                          event_queue=None, worker_slot_held=True)
    row = {"wait_id": "wait", "task_attempt": 2, "role": "light", "state": "waiting", "reason": "auth_quota",
           "source": "codex", "auto_continue": True}
    owner.waits["wait"] = row
    owner._publish(row)
    assert row["requires_owner_action"] is False
    for request_id, automatic in [("pause-auto", False), ("resume-auto", True)]:
        before = row["revision"]
        answer = _decide(tmp_path, {"decision_id": "model_wait:task:wait", "revision": before,
                                    "action": "auto_continue", "request_id": request_id, "auto_continue": automatic})
        assert answer.status_code == 202 and json.loads(answer.body)["applied"] is False
        owner._drain_controls()
        assert row["revision"] > before and row["applied_request_id"] == request_id
        assert row["auto_continue"] is automatic and row["requires_owner_action"] is not automatic


@pytest.mark.parametrize("missing", ["requires_owner_action", "revision"])
def test_model_wait_without_current_owner_action_evidence_discloses_gap(tmp_path, missing):
    project = project_task(tmp_path)
    row = {"wait_id": "wait", "task_attempt": 1, "revision": 2,
           "state": "waiting", "reason": "auth", "requires_owner_action": True}
    row.pop(missing)
    activity = {"activity_id": "task", "project_id": project["id"], "phase": "working",
                "model_waits": {"wait": row}}
    snapshot = main_decisions_snapshot(tmp_path, [activity], {})
    assert snapshot["main_attention"] == []
    assert snapshot["main_attention_complete"] is False
    assert snapshot["main_attention_gaps"] == [{"reason": "model_wait_action_unknown",
                                               "task_id": "task", "wait_id": "wait"}]


def test_main_actions_require_a_known_room_even_in_a_partial_census(tmp_path):
    project = project_task(tmp_path)
    # One binding that cannot be read, and one to a Project the registry does not hold.
    save_bindings(tmp_path, {"bindings": {"bad-parent": None, "moved-away": {
        "task_id": "moved-away", "project_id": "no-such-project", "project_chat_id": 4242}}})
    parked = {"phase": "budget_paused", "pause_cause": "budget", "can_resume": True}
    rows = [dict(parked, activity_id=task, chat_id=chat) for task, chat in (
        ("native", 1), ("hidden", 0), ("internal", -7), ("elsewhere", 9), ("missing", None))]
    rows.extend([{**parked, "activity_id": "project", "project_id": project["id"], "chat_id": project["chat_id"]},
                 # A Project ID no room has (a workspace lease lane) is no room and no proof of absence: the
                 # address and the bindings place the row, and so does a registered room's own ID when this
                 # Main work only leases that room's folder. A bound ancestor whose Project is gone, or whose
                 # binding cannot be read, leaves the room unknown.
                 {**parked, "activity_id": "leased", "chat_id": 1, "project_id": "proj_0f1e2d3c4b5a"},
                 {**parked, "activity_id": "leases-a-room-folder", "chat_id": 1, "project_id": project["id"]},
                 {**parked, "activity_id": "unresolved", "chat_id": 1, "parent_task_id": "moved-away"},
                 {**parked, "activity_id": "descendant", "chat_id": 1, "parent_task_id": "bad-parent"}])
    rows.extend({**parked, "activity_id": f"context-{chat}", "chat_id": chat, "project_id": project["id"]}
                for chat in (0, -7, 9))
    reads = {}
    snapshot = main_decisions_snapshot(tmp_path, rows, {}, activities_complete=False, question_reads=reads)
    assert reads == {}  # a missing Project on a prepared walk is a value gap
    assert {row["task_id"]: row.get("project_id") for row in snapshot["main_attention"]} == {
        "native": None, "project": project["id"], "leased": "", "leases-a-room-folder": ""}
    assert snapshot["main_attention_complete"] is False
    assert snapshot["main_attention_gaps"] == [
        {"reason": "action_room_unknown", "task_id": "unresolved"},
        {"reason": "action_room_unknown", "task_id": "descendant"}]

    unavailable = main_decisions_snapshot(tmp_path, rows, {}, bindings_complete=False)
    assert [row["task_id"] for row in unavailable["main_attention"]] == ["project"]
    assert not unavailable["main_attention_complete"]
    assert unavailable["main_attention_gaps"] == [{"reason": "task_bindings_unavailable"}]


# --- Which room shows an owner action of Main-addressed work ---------------------------------------
# A census row carries its queue row's Project ID, and that ID is a scope: a room, a workspace lease
# lane — the room's own ID when the leased folder belongs to a registered room — or a scope a helper
# inherited (``worker_promotion._admit_promoted_workspace`` → ``project_scope_admission``). The row's
# address and the strict room rule place its action; the ID alone neither shows it in Main nor proves
# it left.

def _parked(task_id, **fields):
    """A parked census row that only Resume continues, addressed to Main unless ``fields`` say otherwise."""
    return {"activity_id": task_id, "chat_id": 1, "phase": "budget_paused", "pause_cause": "budget",
            "can_resume": True, "cancelable": True, **fields}


def rooms_unreadable(patching):
    """The one strict room rule cannot be prepared: the store refuses its bindings and ancestry."""
    from ouroboros.projects_registry import RoomResolver

    patching.setattr(RoomResolver, "for_tasks", lambda *_a, **_kw: (_ for _ in ()).throw(store.StoreBusy("busy")))


def _lease_lane(root):
    """The lane ID a bare workspace start gets for a folder no Project owns: no registry row, no binding."""
    from ouroboros.projects_registry import project_scope_admission

    folder = root / "outside-checkout"
    folder.mkdir()
    basis = project_scope_admission(root, workspace_root=str(folder))
    assert basis["project"] is None and basis["project_id"].startswith("proj_")
    return basis["project_id"]


def _converted_branch(root, project):
    """Main work whose helper the owner turned into a Project: ``root → middle (bound) → parent → helper``.
    The census re-homes a row by its own, its parent's and its root's binding, so ``helper`` still says Main."""
    from ouroboros.projects_registry import bind_task_to_project

    chain = ["root", "middle", "parent", "helper"]
    for index, task_id in enumerate(chain):
        write_task_result(root, task_id, "running", chat_id=1, root_task_id="root",
                          parent_task_id=chain[index - 1] if index else "",
                          delegation_role="subagent" if index else "root")
    bind_task_to_project(root, "middle", project["id"], origin={"absent": "system"})
    return {"parent_task_id": "parent", "root_task_id": "root", "delegation_role": "subagent", "cancelable": False}


def _registered_lease(root, project):
    """The scope ID ``project_scope_admission`` derives for a folder a REGISTERED Project owns: that room's
    own ID with no durable binding, which is what a Main start aimed at the room's folder gets."""
    from ouroboros.projects_registry import project_scope_admission, update_project

    folder = root / "room-checkout"
    folder.mkdir()
    update_project(root, project["id"], working_dir=str(folder))
    basis = project_scope_admission(root, workspace_root=str(folder))
    assert basis["project_id"] == project["id"] and (basis["project"] or {}).get("id") == project["id"]
    return project["id"]


@pytest.mark.parametrize("other_work_converted", [False, True])
def test_a_workspace_lease_id_neither_hides_a_main_action_nor_names_a_project(tmp_path, other_work_converted):
    """A Main start in a folder no Project owns keeps Main as its address and gets a lease lane ID no room has.
    Read as a missing Project, that ID left a permanent ``action_room_unknown`` gap. The task's question was
    always Main's own; its Resume now stands beside it, once, with no Project reference."""
    from ouroboros.projects_registry import bind_task_to_project

    project = project_task(tmp_path)
    lane = _lease_lane(tmp_path)
    write_task_result(tmp_path, "survey", "running", chat_id=1, root_task_id="survey", project_id=lane)
    record_asked(tmp_path, "survey", quiz_id="scope", question="The whole folder?", options=["Yes", "No"], chat_id=1)
    record_publication(tmp_path, "survey", "scope", 1)
    if other_work_converted:  # bindings exist: the strict room rule reads this task's own lineage and finds none
        bind_task_to_project(tmp_path, "task", project["id"], origin={"absent": "system"})
    snapshot = main_decisions_snapshot(tmp_path, [_parked("survey", project_id=lane)], {})
    assert snapshot["current_questions_complete"] is True and snapshot["current_questions_gaps"] == []
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []
    [question] = snapshot["current_questions"]
    assert (question["task_id"], question["quiz_id"], question["chat_id"], question["native"]) == (
        "survey", "scope", 1, True)
    [action] = snapshot["main_attention"]
    assert (action["task_id"], action["chat_id"], action["project_id"], action["project_name"]) == ("survey", 1, "", "")
    assert (action["can_resume"], action["attention_reason"], action["cancelable"]) == (True, "budget", True)


@pytest.mark.parametrize("inherited_scope", [False, True])
def test_a_held_helper_of_converted_work_is_offered_under_that_project(tmp_path, inherited_scope):
    """The owner turned a helper of Main work into a Project; a helper two levels below it holds a Resume and its
    census row still says Main. The strict room rule reaching that Project used to drop the row without a gap. It
    is that Project's action: one row with the Project's reference, whatever scope ID the helper inherited."""
    project = create_project(tmp_path, "atlas-room", name="Atlas room")
    lineage = _converted_branch(tmp_path, project)
    scope = {"project_id": _lease_lane(tmp_path)} if inherited_scope else {}
    snapshot = main_decisions_snapshot(tmp_path, [_parked("helper", pause_cause="restart", **lineage, **scope)], {})
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []
    [action] = snapshot["main_attention"]
    assert (action["task_id"], action["project_id"], action["project_name"], action["chat_id"]) == (
        "helper", project["id"], "Atlas room", project["chat_id"])
    assert (action["can_resume"], action["attention_reason"], action["cancelable"]) == (True, "restart", False)
    assert (action["parent_task_id"], action["root_task_id"]) == ("parent", "root")


def test_placed_rows_stay_single_and_follow_every_existing_owner_action_rule(tmp_path):
    """Placement decides only where a row is shown. The census's release rule still decides whether it is: the
    owner's own Pause, a sleep that wakes itself, an authority pause that reconciles itself, a Pause still
    settling and a wait that continues by itself stay quiet, without a gap, in Main and under a Project alike.
    Nothing is offered twice, a Project ID a room really has keeps its reference, and the same ID a Main row
    only leases through that room's folder stays Main's own until a durable binding says otherwise."""
    project = project_task(tmp_path)
    lane = _lease_lane(tmp_path)
    lineage = _converted_branch(tmp_path, project)
    automatic = {"wait_id": "quota", "state": "waiting", "task_attempt": 1, "revision": 2, "requires_owner_action": False}
    rows = [
        _parked("survey", project_id=lane),
        _parked("helper", **lineage),
        _parked("room-work", project_id=project["id"], chat_id=project["chat_id"]),
        _parked("main-start-in-room-folder", project_id=project["id"]),  # only that room's folder is leased
        _parked("main-lease-bound", project_id=project["id"], parent_task_id="middle"),  # the ID, bound
        _parked("own-pause", project_id=lane, pause_cause="owner", can_resume=False),
        _parked("sleeping", project_id=lane, pause_cause="sleep", can_resume=False),
        _parked("reconciling", project_id=lane, pause_cause="authority"),
        _parked("settling", project_id=lane, phase="budget_pausing", live=True),
        _parked("helper-own-pause", **lineage, pause_cause="owner", can_resume=False),
        _parked("helper-reconciling", **lineage, pause_cause="authority"),
        {"activity_id": "continues-itself", "chat_id": 1, "project_id": lane, "phase": "working",
         "task_attempt": 1, "model_waits": {"quota": automatic}},
    ]
    snapshot = main_decisions_snapshot(tmp_path, rows, {})
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []
    assert [(row["task_id"], row["project_id"], row["project_name"]) for row in snapshot["main_attention"]] == [
        ("survey", "", ""), ("helper", project["id"], "Current Project"),
        ("room-work", project["id"], "Current Project"), ("main-start-in-room-folder", "", ""),
        ("main-lease-bound", project["id"], "Current Project")]
    assert all(row["can_resume"] is True and row["model_waits"] == {} for row in snapshot["main_attention"])


def test_a_leased_rooms_scope_keeps_main_work_and_its_resume_in_main(tmp_path):
    """Main work admitted with a registered room's folder carries that room's own ID as its scope, exactly as
    an unregistered lease lane does. The ID names no room for this row: the task's question stays Main's own
    native card and its Resume stays Main's own row, with no Project reference. Where a durable binding does
    exist, the same ID goes to the bound room, even a different room than the one its own ID names."""
    from ouroboros.projects_registry import bind_task_to_project

    room = project_task(tmp_path)
    lease = _registered_lease(tmp_path, room)
    other = create_project(tmp_path, "atlas-room", name="Atlas room")
    _converted_branch(tmp_path, room)  # root → middle (bound to the room) → parent → helper
    bind_task_to_project(tmp_path, "leaf", other["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "survey", "running", chat_id=1, root_task_id="survey", project_id=lease)
    record_asked(tmp_path, "survey", quiz_id="scope", question="The whole folder?", options=["Yes", "No"],
                 chat_id=1)
    record_publication(tmp_path, "survey", "scope", 1)
    snapshot = main_decisions_snapshot(tmp_path, [
        _parked("survey", project_id=lease),
        _parked("bound-elsewhere", project_id=lease, parent_task_id="leaf"),
        _parked("bound-here", project_id=other["id"], parent_task_id="middle")], {})
    assert snapshot["current_questions_complete"] is True and snapshot["current_questions_gaps"] == []
    [question] = snapshot["current_questions"]
    assert (question["task_id"], question["quiz_id"], question["chat_id"], question["native"]) == (
        "survey", "scope", 1, True)
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []
    assert [(row["task_id"], row["chat_id"], row["project_id"], row["project_name"])
            for row in snapshot["main_attention"]] == [
        ("survey", 1, "", ""),
        ("bound-elsewhere", other["chat_id"], other["id"], "Atlas room"),
        ("bound-here", room["chat_id"], room["id"], "Current Project")]
    assert all(row["can_resume"] is True and row["model_waits"] == {} for row in snapshot["main_attention"])


def test_a_room_addressed_nested_row_lands_at_its_nearest_confirmed_project(tmp_path):
    """A nested row's room address is provisional: the census re-homes it from the nearest LIVE owner row
    (its root, once the ended intermediate ancestor left the census), skipping that ancestor's durable
    binding. The strict room rule finds the NEAREST confirmed Project and the row lands there; a chain
    without a nearer binding keeps the address its census row brought, without a gap."""
    from ouroboros.projects_registry import bind_task_to_project

    outer = project_task(tmp_path)
    nearer = create_project(tmp_path, "nearer-room", name="Nearer room")
    for chain, bound, room in ((["root", "middle", "helper"], "middle", nearer),
                               (["root2", "helper2"], "root2", outer)):
        for index, task_id in enumerate(chain):
            write_task_result(tmp_path, task_id, "running", chat_id=1, root_task_id=chain[0],
                              parent_task_id=chain[index - 1] if index else "",
                              delegation_role="subagent" if index else "root")
        bind_task_to_project(tmp_path, bound, room["id"], origin={"absent": "system"})
    rows = [_parked("helper", project_id=outer["id"], chat_id=outer["chat_id"], parent_task_id="middle",
                    root_task_id="root", delegation_role="subagent", cancelable=False),
            _parked("helper2", project_id=outer["id"], chat_id=outer["chat_id"], parent_task_id="root2",
                    root_task_id="root2", delegation_role="subagent", cancelable=False)]
    snapshot = main_decisions_snapshot(tmp_path, rows, {})
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []
    assert [(row["task_id"], row["project_id"], row["project_name"], row["chat_id"])
            for row in snapshot["main_attention"]] == [
        ("helper", nearer["id"], "Nearer room", nearer["chat_id"]),
        ("helper2", outer["id"], "Current Project", outer["chat_id"])]
    assert all(row["can_resume"] is True and row["cancelable"] is False for row in snapshot["main_attention"])


def test_a_nested_rows_stale_room_is_never_offered_while_the_bindings_cannot_be_read(tmp_path):
    """Without the bindings a nested row keeps the room its source record retained: an ended ancestor's later
    conversion re-homes it only in the strict rule. That address is no proof, so no Resume is offered under it
    and the partial census says why. A row addressed to its own Project has no ancestry the rule could consult;
    Main work leasing a room's folder is no Project's. The restored read places each where the rule proves it."""
    from ouroboros.projects_registry import bind_task_to_project

    outer = project_task(tmp_path)
    nearer = create_project(tmp_path, "nearer-room", name="Nearer room")
    for task_id, parent in (("root", ""), ("middle", "root"), ("helper", "middle")):
        write_task_result(tmp_path, task_id, "running", chat_id=1, root_task_id="root", parent_task_id=parent,
                          delegation_role="subagent" if parent else "root")
    bind_task_to_project(tmp_path, "middle", nearer["id"], origin={"absent": "system"})
    rows = [_parked("helper", project_id=outer["id"], chat_id=outer["chat_id"], parent_task_id="middle",
                    root_task_id="root", delegation_role="subagent", cancelable=False),
            _parked("addressed", project_id=outer["id"], chat_id=outer["chat_id"]),
            _parked("leased", project_id=_registered_lease(tmp_path, outer))]
    unread = main_decisions_snapshot(tmp_path, rows, {}, bindings_complete=False)
    assert [(row["task_id"], row["project_id"]) for row in unread["main_attention"]] == [("addressed", outer["id"])]
    assert unread["main_attention_complete"] is False
    assert unread["main_attention_gaps"] == [{"reason": "task_bindings_unavailable"}]
    restored = main_decisions_snapshot(tmp_path, rows, {})
    assert restored["main_attention_complete"] is True and restored["main_attention_gaps"] == []
    assert [(row["task_id"], row["project_id"], row["chat_id"]) for row in restored["main_attention"]] == [
        ("helper", nearer["id"], nearer["chat_id"]), ("addressed", outer["id"], outer["chat_id"]), ("leased", "", 1)]


def test_unreadable_bindings_keep_a_row_at_its_own_registered_project_address(tmp_path):
    """The branch's independent positive control, apart from any nested row: a row whose own census address IS
    a registered Project's (its chat is that room's, with that Project's ID, no ancestry) is still that
    Project's action in the partial census. The same ID addressed to another registered room, or to a chat no
    room reserves, is offered nowhere. Neither does the Project ID alone prove an address."""
    outer = project_task(tmp_path)
    other = create_project(tmp_path, "other-room", name="Other room")
    rows = [_parked("own", project_id=outer["id"], chat_id=outer["chat_id"]),
            _parked("elsewhere", project_id=outer["id"], chat_id=other["chat_id"]),
            _parked("unreserved", project_id=outer["id"], chat_id=424242),
            _parked("no-address", project_id=outer["id"], chat_id=None)]
    unread = main_decisions_snapshot(tmp_path, rows, {}, bindings_complete=False)
    assert [(row["task_id"], row["project_id"], row["chat_id"]) for row in unread["main_attention"]] == [
        ("own", outer["id"], outer["chat_id"])]
    assert unread["main_attention_complete"] is False
    assert unread["main_attention_gaps"] == [{"reason": "task_bindings_unavailable"}]


def test_hidden_and_unreadable_neighbours_never_borrow_a_placed_rows_room(tmp_path, monkeypatch):
    """The same lane or the same converted branch at another address is another chat's work and stays out,
    without a gap. A row whose bindings or ancestry cannot be read is a gap of its own beside the rows that
    could be placed; it is never shown in Main for want of proof and never hides its neighbours."""
    project = project_task(tmp_path)
    lane = _lease_lane(tmp_path)
    lineage = _converted_branch(tmp_path, project)
    rows = [_parked("survey", project_id=lane), _parked("helper", **lineage)]
    rows.extend(_parked(f"lane-at-{chat}", project_id=lane, chat_id=chat) for chat in (0, -7, 9, None))
    rows.extend(_parked(f"helper-at-{chat}", **lineage, chat_id=chat) for chat in (0, -7, 9, None))
    snapshot = main_decisions_snapshot(tmp_path, rows, {})
    assert [row["task_id"] for row in snapshot["main_attention"]] == ["survey", "helper"]
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []

    # The store stops answering lineage: neither row's room can be proven, so neither is shown.
    with monkeypatch.context() as unreadable:
        rooms_unreadable(unreadable)
        blind = main_decisions_snapshot(tmp_path, rows, {})
    assert blind["main_attention"] == [] and blind["main_attention_complete"] is False
    assert blind["main_attention_gaps"] == [{"reason": "action_room_unknown", "task_id": "survey"},
                                            {"reason": "action_room_unknown", "task_id": "helper"}]
    # One helper's ancestor binding is unreadable: that helper is the gap, its neighbours keep their rooms.
    bindings = dict(load_bindings(tmp_path)["bindings"])
    save_bindings(tmp_path, {"bindings": {**bindings, "torn": None}})
    torn = main_decisions_snapshot(tmp_path, [*rows, _parked("orphan", project_id=lane, parent_task_id="torn")], {})
    assert [row["task_id"] for row in torn["main_attention"]] == ["survey", "helper"]
    assert torn["main_attention_complete"] is False
    assert torn["main_attention_gaps"] == [{"reason": "action_room_unknown", "task_id": "orphan"}]


def _budget_parked(root, task_id, **fields):
    """A queue root parked before dispatch at the spending limit, with the result its admission wrote."""
    write_task_result(root, task_id, "running", root_task_id=task_id, **fields)
    return {"id": task_id, "root_task_id": task_id, "budget_drive_root": str(root), "_attempt": 3, **fields,
            "_budget_pause": {"status": "paused_before_dispatch", "reason": "budget", "replay_safe": True,
                              "auto_resume": False}}


def test_the_census_row_of_a_leased_main_start_reaches_main_with_its_resume(gateway):  # noqa: F811
    """Producer to census to placement: the queue row of a Main start in a folder no Project owns carries the
    lane ID ``project_scope_admission`` derives and the address Main. The census keeps both; Main offers the
    task's existing Resume as its own row, and reading it resumes nothing."""
    lane = _lease_lane(gateway.root)
    parked = _budget_parked(gateway.root, "survey", chat_id=1, project_id=lane)
    gateway.pending.append(parked)
    payload = read_state(gateway)
    [census] = payload["active_chat_activities"]
    assert (census["activity_id"], census["chat_id"], census["project_id"]) == ("survey", 1, lane)
    assert (census["phase"], census["pause_cause"], census["can_resume"]) == ("budget_paused", "budget", True)
    assert payload["main_attention_complete"] is True and payload["main_attention_gaps"] == []
    [action] = payload["main_attention"]
    assert (action["task_id"], action["chat_id"], action["project_id"], action["project_name"]) == ("survey", 1, "", "")
    assert (action["can_resume"], action["attention_reason"], action["cancelable"]) == (True, "budget", True)
    assert gateway.pending == [parked]


def test_the_census_row_of_a_main_start_in_a_registered_rooms_folder_reaches_main(gateway):  # noqa: F811
    """Producer to census to placement: a Main start admitted with a registered room's folder carries that
    room's OWN ID in its queue row. Reading the ID as the room made Main's pill offer that Project instead of
    Main's own System row, beside a question that is Main's own card. The census keeps the scope ID; placement
    keeps both of this task's decisions in Main, with no Project reference, and reading it resumes nothing."""
    room = project_task(gateway.root)
    lease = _registered_lease(gateway.root, room)
    parked = _budget_parked(gateway.root, "survey", chat_id=1, project_id=lease)
    record_asked(gateway.root, "survey", quiz_id="scope", question="The whole folder?", options=["Yes", "No"],
                 chat_id=1)
    record_publication(gateway.root, "survey", "scope", 1)
    gateway.pending.append(parked)
    payload = read_state(gateway)
    [census] = payload["active_chat_activities"]
    assert (census["activity_id"], census["chat_id"], census["project_id"]) == ("survey", 1, lease)
    assert payload["current_questions_complete"] is True and payload["current_questions_gaps"] == []
    [question] = payload["current_questions"]
    assert (question["task_id"], question["quiz_id"], question["chat_id"], question["native"]) == (
        "survey", "scope", 1, True)
    assert payload["main_attention_complete"] is True and payload["main_attention_gaps"] == []
    [action] = payload["main_attention"]
    assert (action["task_id"], action["chat_id"], action["project_id"], action["project_name"]) == ("survey", 1, "", "")
    assert (action["can_resume"], action["attention_reason"], action["cancelable"]) == (True, "budget", True)
    assert gateway.pending == [parked]


def test_the_census_row_of_a_converted_works_held_helper_reaches_main_under_its_project(gateway):  # noqa: F811
    """Producer to census to placement: the census leaves a helper two levels below a converted helper in Main
    (it reads the row's own, its parent's and its root's binding). The strict room rule finds the Project, and
    Main offers the helper's own Resume under that Project, once, while its root keeps running untouched."""
    project = create_project(gateway.root, "atlas-room", name="Atlas room")
    lineage = _converted_branch(gateway.root, project)
    root = {"id": "root", "root_task_id": "root", "chat_id": 1, "budget_drive_root": str(gateway.root), "_attempt": 3}
    helper = {"id": "helper", "chat_id": 1, "budget_drive_root": str(gateway.root),
              **{key: lineage[key] for key in ("parent_task_id", "root_task_id", "delegation_role")},
              "_budget_pause_hold": {"reason": "owner_restart_hold", "selected": False, "dispatchable": False}}
    gateway.running["root"] = {"task": root, "attempt": 3, "started_at": 1.0}
    gateway.pending.append(helper)
    payload = read_state(gateway)
    assert payload["active_chat_activities_complete"] is True
    assert {row["activity_id"] for row in payload["active_chat_activities"]} == {"root"}
    assert payload["main_attention_complete"] is True and payload["main_attention_gaps"] == []
    [action] = payload["main_attention"]
    assert (action["task_id"], action["project_id"], action["project_name"], action["chat_id"]) == (
        "helper", project["id"], "Atlas room", project["chat_id"])
    assert (action["phase"], action["can_resume"], action["cancelable"]) == ("budget_paused", True, False)
    assert (action["parent_task_id"], action["root_task_id"]) == ("parent", "root")
    assert gateway.pending == [helper] and set(gateway.running) == {"root"}


@pytest.mark.parametrize("readable", [False, True])
def test_the_census_row_of_a_nested_helper_follows_its_nearest_confirmed_project(gateway, monkeypatch, readable):  # noqa: F811
    """Producer to census to placement: the live root leases the OUTER room and the census re-homes its
    nested held helper from that root's row (the ended bound middle is no census row of its own). Main
    offers the helper's Resume under the middle's NEARER Project, and reading the census resumes nothing.
    While the census cannot read the bindings that room is the census's alone: nothing is offered under it."""
    from ouroboros.projects_registry import bind_task_to_project
    from tests._state_publication import fail_actor_selection

    outer = project_task(gateway.root)
    nearer = create_project(gateway.root, "nearer-room", name="Nearer room")
    lineage = _converted_branch(gateway.root, nearer)  # root → middle (bound to nearer) → parent → helper
    bind_task_to_project(gateway.root, "root", outer["id"], origin={"absent": "system"})
    root = {"id": "root", "root_task_id": "root", "chat_id": outer["chat_id"], "project_id": outer["id"],
            "budget_drive_root": str(gateway.root), "_attempt": 3}
    helper = {"id": "helper", "chat_id": 1, "budget_drive_root": str(gateway.root),
              **{key: lineage[key] for key in ("parent_task_id", "root_task_id", "delegation_role")},
              "_budget_pause_hold": {"reason": "owner_restart_hold", "selected": False, "dispatchable": False}}
    gateway.running["root"] = {"task": root, "attempt": 3, "started_at": 1.0}
    gateway.pending.append(helper)
    if not readable:
        fail_actor_selection(monkeypatch, "helper")
    payload = read_state(gateway)
    census = {row["activity_id"]: row for row in payload["active_chat_activities"]}
    assert set(census) == {"root"}, "the helper is no census row of its own"
    assert (census["root"]["chat_id"], census["root"]["project_id"]) == (outer["chat_id"], outer["id"])
    if not readable:
        assert payload["task_bindings"]["middle"]["chat_id"] == nearer["chat_id"]
        assert payload["active_chat_activities_complete"] is False and payload["main_attention_complete"] is False
        assert payload["main_attention"] == [], "the census's room for the helper is no proof: no Resume under it"
        assert payload["main_attention_gaps"] == [{"reason": "task_bindings_unavailable"}]
        assert gateway.pending == [helper] and set(gateway.running) == {"root"}
        return
    assert payload["active_chat_activities_complete"] is True
    assert payload["main_attention_complete"] is True and payload["main_attention_gaps"] == []
    [action] = payload["main_attention"]
    assert (action["task_id"], action["project_id"], action["project_name"], action["chat_id"]) == (
        "helper", nearer["id"], "Nearer room", nearer["chat_id"])
    assert (action["phase"], action["can_resume"], action["cancelable"]) == ("budget_paused", True, False)
    assert gateway.pending == [helper] and set(gateway.running) == {"root"}


@pytest.mark.parametrize("cause,can_resume,reason", [
    ("budget", True, "budget"), ("restart", True, "restart"), ("sleep", True, "resume"), ("owner", False, None), ("sleep", False, None), ("unknown", False, None)])
def test_resume_attention_follows_the_parked_rows_release_rule(tmp_path, cause, can_resume, reason):
    """The census owner derives can_resume from the row's own release rule
    (``events_budget.explicit_resume_required``); the projector never
    re-classifies a pause by its display cause. A held saved sleep needs Resume;
    own Pause and a sleep that wakes itself stay quiet without an incompleteness gap."""
    project = project_task(tmp_path)
    run_title = {"text": "Own time", "task_attempt": 1, "own_time_title": True}
    activity = {"activity_id": "task", "project_id": project["id"], "phase": "budget_paused",
                "pause_cause": cause, "can_resume": can_resume, "cancelable": True,
                "task_attempt": 1, "run_title": run_title}
    snapshot = main_decisions_snapshot(tmp_path, [activity], {})
    rows = snapshot["main_attention"]
    assert snapshot["main_attention_complete"] is True and snapshot["main_attention_gaps"] == []
    assert bool(rows) is can_resume
    if rows:
        assert rows[0]["can_resume"] is True and rows[0]["cancelable"] is True
        assert rows[0]["attention_reason"] == reason
        assert rows[0]["run_title"] == run_title
    # Pausing is not yet parked: no Resume is offered before the boundary.
    activity.update(phase="budget_pausing", live=True)
    assert main_decisions_snapshot(tmp_path, [activity], {})["main_attention"] == []
    activity["live"] = False
    assert bool(main_decisions_snapshot(tmp_path, [activity], {})["main_attention"]) is can_resume


def test_required_quiz_wait_is_one_identity_and_does_not_hide_other_task_actions(tmp_path):
    project = project_task(tmp_path)
    record_asked(tmp_path, "task", quiz_id="q", question="Which format?", options=["PDF", "HTML"],
                 wait_for_answer=True)
    record_publication(tmp_path, "task", "q", project["chat_id"])
    activity = {"activity_id": "task", "project_id": project["id"], "phase": "working",
                "owner_wait": {"quiz_id": "q", "owner_wait_state": "waiting"}}
    snapshot = main_decisions_snapshot(tmp_path, [activity], {})
    assert len(snapshot["current_questions"]) == 1 and snapshot["main_attention"] == []
    # A second parallel call needs model access. Same task does not mean same
    # question: keep its existing model-wait controls alongside the quiz.
    wait = {"wait_id": "review-model", "state": "waiting", "task_attempt": 1,
            "revision": 3, "requires_owner_action": True}
    activity["model_waits"] = {"review-model": wait}
    [row] = main_decisions_snapshot(tmp_path, [activity], {})["main_attention"]
    assert row["model_waits"] == {"review-model": wait}
    activity.update(phase="budget_paused", pause_cause="budget", can_resume=True)
    [row] = main_decisions_snapshot(tmp_path, [activity], {})["main_attention"]
    # A parked row runs no wait loop, so its recorded wait is no separate
    # action beside Resume.
    assert row["can_resume"] is True and row["model_waits"] == {}
    activity.update(phase="budget_pausing", live=True)
    assert main_decisions_snapshot(tmp_path, [activity], {})["main_attention"] == []


def test_complete_registry_not_sidebar_and_immutable_conversion_binding(tmp_path):
    project = project_task(tmp_path)
    record_asked(tmp_path, "task", quiz_id="q", question="?", options=["a", "b"], chat_id=1)
    record_publication(tmp_path, "task", "q", 1)
    # Canonical task metadata may predate conversion; its immutable binding wins.
    from ouroboros.task_store import patch_document
    from ouroboros.projects_registry import bind_task_to_project
    bind_task_to_project(tmp_path, "task", project["id"], origin={"absent": "system"})
    patch_document(tmp_path, "task", lambda result: {**{k: v for k, v in result.items() if k != "project_id"},
                                                     "chat_id": 1})
    snapshot = main_decisions_snapshot(tmp_path, [], {"task": {"project_id": project["id"],
                                                              "chat_id": project["chat_id"]}})
    assert snapshot["current_questions_complete"] is True
    assert snapshot["current_questions"][0]["project_chat_id"] == project["chat_id"]


@pytest.mark.parametrize("stop,fail", [(False, False), (False, True), (True, False)])
def test_existing_maintenance_duty_recovers_questions_without_blocking_other_obligations(tmp_path, monkeypatch, stop, fail):
    """Question recovery is its own single-flight duty on the existing cadence; the other
    duties never wait on it (tests/test_terminal_maintenance_independence.py)."""
    import threading
    from ouroboros import server_maintenance
    from ouroboros.gateway import task_decision

    calls = []
    async def recover(root):
        assert root == tmp_path
        calls.append("questions")
        if fail:
            raise OSError("source temporarily unavailable")
    monkeypatch.setattr(task_decision, "recover_question_deliveries", recover)
    monkeypatch.setattr(server_maintenance, "_stop_requested", lambda event: event.is_set())
    monkeypatch.setattr(server_maintenance, "_STEP_FAILURES", {"terminal_delivery_replay": 2})
    lock, event = threading.Lock(), threading.Event()
    if stop:
        event.set()
    lock.acquire()
    server_maintenance._run_terminal_duty(tmp_path, "question_delivery_replay", lock, event)
    assert calls == ([] if stop else ["questions"])
    assert not lock.locked()
    # A failed pass keeps its own streak; another duty's record is untouched.
    assert server_maintenance._STEP_FAILURES == {"terminal_delivery_replay": 2,
                                                  **({"question_delivery_replay": 1} if fail else {})}


@pytest.mark.parametrize(("action", "depth", "converted"), [("answer", 1, "root"), ("close", 3, "middle")])
def test_retained_descendant_question_converges_after_ancestor_conversion(tmp_path, monkeypatch, depth, converted, action):
    """An already accepted retained ask follows current display membership, while its reply
    keeps the publication address. This does not grant live subagents new quiz authority."""
    from ouroboros.gateway.history import _assemble_history_response
    from ouroboros.projects_registry import bind_task_to_project
    from tests.test_quiz_answer import _decision_app, _post
    from tests.test_quiz_late_answer import _late_bridge, _inbox

    project = create_project(tmp_path, "converted-room", name="Converted room")
    chain = ["root", "middle", "deeper", "leaf"][:depth + 1]
    for index, tid in enumerate(chain):
        write_task_result(tmp_path, tid, "completed", chat_id=1, root_task_id="root",
                          parent_task_id=chain[index - 1] if index else "",
                          delegation_role="subagent" if index else "root")
    tid = chain[-1]
    record_asked(tmp_path, tid, quiz_id="retained", question="Choose the output", options=["PDF", "HTML"], chat_id=1)
    record_publication(tmp_path, tid, "retained", 1)
    from ouroboros import dialogue_store as ds
    ds.append(tmp_path, "chat", {"type": "quiz", "direction": "out", "chat_id": 1,
        "task_id": tid, "ts": "2026-10-15T00:00:00Z", "text": "Choose the output",
        "quiz": {"quiz_id": "retained", "options": ["PDF", "HTML"]}})
    bind_task_to_project(tmp_path, converted, project["id"], origin={"absent": "system"})
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"], snapshot
    [pointer] = snapshot["current_questions"]
    assert (pointer["task_id"], pointer["quiz_id"], pointer["project_chat_id"]) == (tid, "retained", project["chat_id"])
    main = json.loads(_assemble_history_response(tmp_path, 1, 20, 0))["messages"]
    assert len([r for r in main if r.get("quiz_id") == "retained"]) == 1
    room = json.loads(_assemble_history_response(tmp_path, project["chat_id"], 20, 0))["messages"]
    assert len([r for r in room if r.get("msg_type") == "quiz"]) == 1
    bridge, _ = _late_bridge(tmp_path, monkeypatch)
    body = {"request_id": "owner-choice", "decision_id": f"quiz:{tid}:retained"}
    body.update({"option_index": 1} if action == "answer" else {"action": "close", "reason": "No longer needed"})
    response = _post(_decision_app(tmp_path, monkeypatch), body)
    assert response.status_code == 200, response.text
    block = quiz_states(tmp_path, tid)["retained"]
    assert block["publication_chat_id"] == 1
    assert block["state"] == ("answered" if action == "answer" else "closed")
    if action == "answer":
        assert response.json()["forwarded"] is True
        [message] = _inbox(bridge)
        assert message["chat_id"] == 1
    assert main_decisions_snapshot(tmp_path, [], {})["current_questions"] == []
    main = json.loads(_assemble_history_response(tmp_path, 1, 20, 0))["messages"]
    assert next(r for r in main if r.get("quiz_id") == "retained")["quiz_state"] == block["state"]


def test_unreadable_ancestor_never_hides_a_retained_main_ask_as_unbound(tmp_path, monkeypatch):
    write_task_result(tmp_path, "child", "completed", chat_id=1, parent_task_id="unreadable", root_task_id="root")
    record_asked(tmp_path, "child", quiz_id="q", question="Still pending?", options=["Yes"], chat_id=1)
    record_publication(tmp_path, "child", "q", 1)
    with monkeypatch.context() as unreadable:
        rooms_unreadable(unreadable)
        snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert snapshot["current_questions_complete"] is False
    assert snapshot["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "child"}]
    # Read, an ancestry the store does not hold binds nothing: the question is Main's own.
    assert [row["native"] for row in main_decisions_snapshot(tmp_path, [], {})["current_questions"]] == [True]


def test_a_hidden_authors_question_stands_in_main_only_once_published_there(tmp_path):
    """Chat 0 is no room: a question from it is Main's by its own recorded publication, unknown anywhere else."""
    write_task_result(tmp_path, "hidden", "running", chat_id=0)
    for quiz_id, chat_id in (("here", 1), ("elsewhere", 7)):
        record_asked(tmp_path, "hidden", quiz_id=quiz_id, question="Go on?", options=["Yes"], chat_id=chat_id)
        record_publication(tmp_path, "hidden", quiz_id, chat_id)
    snapshot = main_decisions_snapshot(tmp_path, [], {})
    assert [(row["quiz_id"], row["chat_id"], row["native"]) for row in snapshot["current_questions"]] == [("here", 1, True)]
    assert snapshot["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "hidden"}]


def test_a_refused_room_is_its_own_gap_and_only_a_failed_read_asks_again(tmp_path, monkeypatch):
    """An id the prepared rule does not hold and a read it could not do may answer later at the same revision; a value
    the stored data itself says may not. Each way only the refused question, action or Panic label lacks its room."""
    from ouroboros import projects_registry

    for task_id in ("asker", "neighbour", "helper"):
        write_task_result(tmp_path, task_id, "running", chat_id=1)
    for task_id in ("asker", "neighbour"):
        record_asked(tmp_path, task_id, quiz_id="q", question="Go on?", options=["Yes"], chat_id=1)
        record_publication(tmp_path, task_id, "q", 1)
    from ouroboros.store_binding_rows import InvalidBinding
    resolve = projects_registry.RoomResolver.__call__

    def refusing(self, task_id, *hints):
        if task_id == refused:
            raise error(task_id)
        return resolve(self, task_id, *hints)

    def read():
        reads, panic = {}, {"helper": {}}
        found = main_decisions_snapshot(tmp_path, [_parked("helper")], {}, recovery_rooms=panic, question_reads=reads)
        return ({row["task_id"] for row in found["current_questions"]}, [row["task_id"] for row in found["main_attention"]],
                panic["helper"], found["current_questions_gaps"], found["main_attention_gaps"], reads)

    whole = ({"asker", "neighbour"}, ["helper"], {"chat_id": 1}, [], [], {})
    assert read() == whole
    with monkeypatch.context() as patched:
        patched.setattr(projects_registry.RoomResolver, "__call__", refusing)
        for error in (KeyError, store.StoreBusy, ValueError, InvalidBinding):
            reads = {} if error is InvalidBinding else {"unread": True}
            refused = "asker"
            gap = [{"reason": "question_source_unavailable", "task_id": "asker"}]
            assert read() == ({"neighbour"}, ["helper"], {"chat_id": 1}, gap, [], reads), error
            refused = "helper"
            gap = [{"reason": "action_room_unknown", "task_id": "helper"}]
            assert read() == ({"asker", "neighbour"}, [], {}, [], gap, reads), error
    # A damaged registry is stored data too: its repair moves the revision, another read of this one does not help.
    projects_registry._registry_path(tmp_path).write_text("unreadable", encoding="utf-8")
    *_shown, question_gaps, action_gaps, reads = read()
    assert {"reason": "project_registry_unavailable"} in question_gaps and {"reason": "project_registry_unavailable"} in action_gaps
    assert reads == {}


def _published(root, asker, quiz_id, chat_id, at, *, named=True):
    """``asker``'s question card as published in ``chat_id`` (named as ``message_bus.send_quiz`` names it, or as cards
    were before they were named): its row address."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import format_address, row_address

    record_asked(root, asker, quiz_id=quiz_id, question="Which route?", options=["River", "Weir"],
                 wait_for_answer=True, chat_id=chat_id)
    record_publication(root, asker, quiz_id, chat_id)
    row = ds.append(root, "chat", {"chat_id": chat_id, "ts": f"2026-11-30T09:00:0{at}+00:00", "direction": "out",
                                   "type": "quiz", "task_id": asker, "text": "Which route?",
                                   "quiz": {"quiz_id": quiz_id, "state": "open"},
                                   **({"client_message_id": f"quiz_publication:{asker}:{quiz_id}"} if named else {})},
                    feed=True).row
    return format_address(row_address(row))


def test_offer_follows_the_registered_chat_only_for_an_exact_recorded_binding(gateway):  # noqa: F811
    """The same old chat now belongs to another Project. Only the moved task carries that
    number in its explicit binding. Its public map and the original card address stay put."""
    from ouroboros.owner_wait import set_owner_wait
    from ouroboros.projects_registry import _registry_path, bind_task_to_project

    root = gateway.root
    old = create_project(root, "garden", name="Garden")
    other = create_project(root, "library", name="Library")
    gateway.pending.append(_budget_parked(root, "moved", chat_id=1))
    address = _published(root, "moved", "route", 1, 0)
    set_owner_wait(root, "moved", {"quiz_id": "route", "wait_id": "w", "state": "waiting"})
    bind_task_to_project(root, "moved", old["id"], origin={"absent": "system"})
    path = _registry_path(root)
    registry = json.loads(path.read_text(encoding="utf-8"))
    chats = {old["id"]: other["chat_id"], other["id"]: old["chat_id"]}
    for project in registry["projects"]:
        project["chat_id"] = chats[project["id"]]
    path.write_text(json.dumps(registry), encoding="utf-8")
    old_address = {"chat_id": old["chat_id"], "project_id": old["id"]}
    gateway.pending.append(_budget_parked(root, "context", **old_address))

    payload = read_state(gateway)
    assert payload["task_bindings"]["moved"] == old_address
    assert payload["main_attention_complete"] and payload["current_questions_complete"]
    [action] = payload["main_attention"]
    [question] = payload["current_questions"]
    assert (action["task_id"], action["project_id"], action["chat_id"]) == ("moved", old["id"], other["chat_id"])
    for pointer in (question, action["required_question"]):
        assert (pointer["project_id"], pointer["project_chat_id"], pointer["row_address"]) == (
            old["id"], other["chat_id"], address)

    # A real binding to this Project still cannot vouch for a different actor address.
    wrong = _parked("moved", project_id=old["id"], chat_id=17)
    assert not main_decisions_snapshot(root, [wrong], payload["task_bindings"])["main_attention"]
    stale = _parked("moved", **old_address)
    assert not main_decisions_snapshot(root, [stale], {}, bindings_complete=False)["main_attention"]


def test_a_census_copy_names_its_cards_own_row_as_published_from_one_named_lookup(gateway, monkeypatch):  # noqa: F811
    """Main's counter and a waiting work's ``required_question`` show a Project question before any history page: each
    names the card's own row for its Reply, as published, from one lookup of the cards' names, also for work moved
    from Main to a Project after asking. A card published before cards were named, or standing in another room than
    its publication, gets none here (its opening reads the detail): the census never reads an asker's history."""
    from ouroboros import dialogue_store as ds
    from ouroboros.owner_quiz import mark_discharged, record_answered
    from ouroboros.owner_wait import set_owner_wait
    from ouroboros.projects_registry import bind_task_to_project

    root = gateway.root
    project = create_project(root, "survey", name="Survey notes", origin="owner_ui")
    room = project["chat_id"]
    write_task_result(root, "asker", "running", project_id=project["id"], chat_id=room)
    question = _published(root, "asker", "route", room, 0)
    second = _published(root, "asker", "second", room, 1)
    _published(root, "asker", "legacy", room, 2, named=False)
    record_asked(root, "asker", quiz_id="elsewhere", question="Which weir?", options=["Old", "New"], chat_id=room)
    record_publication(root, "asker", "elsewhere", room)
    ds.append(root, "chat", {"chat_id": 1, "ts": "2026-11-30T09:00:03+00:00", "direction": "out", "type": "quiz",
                             "task_id": "asker", "text": "Which weir?", "client_message_id": "quiz_publication:asker:elsewhere",
                             "quiz": {"quiz_id": "elsewhere", "state": "open"}}, feed=True)
    write_task_result(root, "moved", "running", chat_id=1)
    in_main = _published(root, "moved", "plan", 1, 4)  # asked and published in Main; its work then moved
    bind_task_to_project(root, "moved", project["id"], origin={"absent": "system"})
    set_owner_wait(root, "asker", {"quiz_id": "route", "wait_id": "w1", "state": "waiting"})
    gateway.running["asker"] = {"task": {"id": "asker", "project_id": project["id"], "chat_id": room}}
    probes = []
    real = ds.iter_probes
    monkeypatch.setattr(ds, "iter_probes", lambda r, stream, keys, **kw: probes.append(list(keys)) or real(r, stream, keys, **kw))
    state = read_state(gateway)
    pointers = {row["quiz_id"]: row.get("row_address") for row in state["current_questions"]}
    waiting = next(row for row in state["active_chat_activities"] if row["activity_id"] == "asker")
    assert pointers == {"route": question, "second": second, "legacy": None, "elsewhere": None, "plan": in_main}
    assert waiting["required_question"]["row_address"] == question
    assert not [keys for keys in probes if ("task_id", "asker") in keys or ("task_id", "moved") in keys]
    assert len([keys for keys in probes if keys and all(column == "client_message_id" and value.startswith(
        "quiz_publication:") for column, value in keys)]) == 1  # the counter and the waiting work: one lookup
    # Its answer delivered, the question is no longer current; the row that still waits on it keeps its card's address.
    record_answered(root, "asker", quiz_id="route", option_index=0, request_id="owner")
    mark_discharged(root, "asker", "route")
    state = read_state(gateway)
    waiting = next(row for row in state["active_chat_activities"] if row["activity_id"] == "asker")
    assert "route" not in {row["quiz_id"] for row in state["current_questions"]}
    assert (waiting["required_question"]["quiz_state"], waiting["required_question"]["row_address"]) == ("answered", question)

    # A different block under the waited key cannot lend its delivery evidence to this pair.
    from ouroboros.owner_quiz import _mutate_projection
    _mutate_projection(root, "asker", lambda quizzes: quizzes["route"].update(quiz_id="second"))
    waiting = next(row for row in read_state(gateway)["active_chat_activities"] if row["activity_id"] == "asker")
    assert "required_question" not in waiting and waiting["required_question_unavailable"]
    assert waiting["owner_wait"]["quiz_state"] == "unknown"


def _poll(server):
    """One ``GET /api/state`` with the key and the generation of the body the publication holds for it."""
    payload = read_state(server)
    held = server.client.app.state.state_publication.held
    return payload, held.key, held.generation


@pytest.mark.parametrize("source", ["members", "documents", "registry", "rooms", "route", "route_value",
                                    "bindings", "lineage", "address", "address_busy", "unnamed"])
def test_state_reads_a_failed_question_source_again_at_the_same_revision(gateway, monkeypatch, source):  # noqa: F811
    """A source that fails after the probe (the batch as a whole twice) is told in that answer and read by the next GET
    of the same revision, whose whole answer is then reused. That a card published before cards were named has no
    address is such an answer from the start."""
    from ouroboros import dialogue_store as ds, project_admission, projects_registry, store_binding_rows, store_bindings, task_store, utils

    monkeypatch.setattr(utils, "_RACY_NS", 0)  # the fixture's files are already settled
    root = gateway.root
    project = create_project(root, "converted")
    write_task_result(root, "moved", "completed", chat_id=1)
    address = _published(root, "moved", "route", 1, 0, named=source != "unnamed")
    reconcile_terminal(root, "moved")
    projects_registry.bind_task_to_project(root, "moved", project["id"], origin={"absent": "system"})
    task_gap = {"reason": "question_source_unavailable", "task_id": "moved"}
    # The failing read, the call that meets it, its error, how often, and what the first answer says of it.
    owner, name, meets, error, times, told = {
        "members": (obligations, "members_in", lambda _txn, asked, **_kw: asked == "owner_questions",
                    store.StoreBusy, 1, [{"reason": "question_index_unavailable"}]),
        "documents": (task_store, "question_documents", lambda *_a, **_kw: True,
                      store.StoreBusy, 2, [{"reason": "question_source_unavailable"}]),
        "registry": (project_admission, "_strict_admission_snapshot", lambda *_a, **_kw: True,
                     ValueError, 1, [{"reason": "project_registry_unavailable"}, task_gap]),
        "rooms": (projects_registry.RoomResolver, "for_tasks", lambda *_a, **_kw: True, store.StoreBusy, 1, [task_gap]),
        "route": (project_admission, "reserved_project_for_chat", lambda *_a, **kw: kw.get("rows") is not None,
                  store.StoreBusy, 1, [task_gap]),
        "route_value": (project_admission, "reserved_project_for_chat", lambda *_a, **kw: kw.get("rows") is not None,
                        ValueError, 1, [task_gap]),
        "bindings": (store_bindings, "slim_rows_in", lambda _txn, ids: "moved" in ids, ValueError, 1, [task_gap]),
        "lineage": (store_binding_rows, "capture_lineage", lambda _txn, ids: "moved" in ids, ValueError, 1, [task_gap]),
        "address": (ds, "iter_probes", lambda _root, _stream, keys, **_kw: (
            "client_message_id", "quiz_publication:moved:route") in list(keys), ValueError, 1, []),
        "address_busy": (ds, "iter_probes", lambda _root, _stream, keys, **_kw: (
            "client_message_id", "quiz_publication:moved:route") in list(keys), store.StoreBusy, 1, []),
        "unnamed": (None, "", None, None, 0, []),
    }[source]
    failed = []
    if owner:
        real = getattr(owner, name)

        def read(*args, **kwargs):
            if len(failed) < times and meets(*args, **kwargs):
                failed.append(error(source))
                raise failed[-1]
            return real(*args, **kwargs)
        monkeypatch.setattr(owner, name, read)

    (first, *held), (second, *read_again), (third, *reused) = _poll(gateway), _poll(gateway), _poll(gateway)
    assert len(failed) == times
    assert held[0] == read_again[0] == reused[0], "every GET is of one revision"
    assert ("stores", None) not in held[0] and ("usage", None) not in held[0], "the probe itself read its stores"
    assert first["active_chat_activities_complete"] is True and first["current_questions_gaps"] == told
    shown = [[(row["quiz_id"], row["project_chat_id"], row.get("row_address")) for row in body["current_questions"]]
             for body in (first, second)]
    assert shown == [[] if told else [("route", project["chat_id"], None)],
                     [("route", project["chat_id"], None if source == "unnamed" else address)]]
    assert second["current_questions_complete"] is True and second["current_questions_gaps"] == []
    assert (held[1] == read_again[1]) is (source == "unnamed")
    assert reused == read_again and third == second


@pytest.mark.parametrize("failure", ["document", "exception", "unavailable"])
def test_a_waiting_row_whose_facts_were_not_read_says_so_and_is_read_again(gateway, monkeypatch, failure):  # noqa: F811
    """While the store cannot give its facts the row may be blocked on an answer: it says that, never "no question",
    and the next GET of the same revision names the question and its card. A wait its stored document cannot say is
    the same doubt, but an answer worth reusing: only a write mends it. The question itself stands throughout."""
    from ouroboros import task_store, utils
    from ouroboros.gateway import state
    from ouroboros.owner_wait import set_owner_wait

    monkeypatch.setattr(utils, "_RACY_NS", 0)
    root = gateway.root
    project = create_project(root, "survey")
    write_task_result(root, "asker", "running", project_id=project["id"], chat_id=project["chat_id"])
    question = _published(root, "asker", "route", project["chat_id"], 0)
    set_owner_wait(root, "asker", {"quiz_id": "route", "wait_id": "w1", "state": "waiting"})
    gateway.running["asker"] = {"task": {"id": "asker", "project_id": project["id"], "chat_id": project["chat_id"]}}

    def poll():
        payload, *held = _poll(gateway)
        [row] = payload["active_chat_activities"]
        assert [asked["row_address"] for asked in payload["current_questions"]] == [question]
        return (row.get("required_question_unavailable"), (row.get("required_question") or {}).get("row_address"),
                payload["current_questions_gaps"]), held

    real = task_store.read_document
    with monkeypatch.context() as busy:
        if failure == "document":
            busy.setattr(task_store, "read_document", lambda *args, **kwargs: (_ for _ in ()).throw(
                store.StoreBusy("facts")) if kwargs.get("signed") else real(*args, **kwargs))
        else:
            def fail(*args):
                if failure == "exception":
                    raise ValueError("task facts could not be read")
                return {"unavailable": True}

            busy.setattr(state, "_task_activity_facts", fail)
        told, held = poll()
    assert told == (True, None, [])
    answer, read_again = poll()
    assert answer == (None, question, []) and read_again[0] == held[0] and read_again[1] != held[1]
    assert poll() == (answer, read_again)
    with store.open_store(root, write=True) as txn:
        document = {**json.loads(txn.body_text("asker")), "owner_wait": []}
        txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='asker'", (json.dumps(document),))
    state._FINALIZING_MEMO.clear()  # written past the store's own signature
    damaged = poll()
    assert damaged[0] == (True, None, [{"reason": "question_source_unavailable", "task_id": "asker"}])
    assert poll() == damaged


@pytest.mark.parametrize("stale", ["unchanged", "removed", "reassigned"])
def test_wait_and_action_share_the_current_room_but_quote_the_original_publication(gateway, monkeypatch, stale):  # noqa: F811
    from ouroboros import project_admission, utils
    from ouroboros.owner_wait import set_owner_wait
    from ouroboros.projects_registry import RoomResolver, _registry_path

    monkeypatch.setattr(utils, "_RACY_NS", 0)
    root = gateway.root
    old = create_project(root, "outer")
    nearer = create_project(root, "nearer")
    lineage = _converted_branch(root, nearer)
    address = _published(root, "helper", "route", 1, 0)
    set_owner_wait(root, "helper", {"quiz_id": "route", "wait_id": "w", "state": "waiting"})
    gateway.pending.append({"id": "helper", "chat_id": old["chat_id"], "project_id": old["id"], **lineage,
                            "_budget_pause_hold": {"reason": "owner_restart_hold", "selected": False,
                                                   "dispatchable": False}})
    gateway.running["root"] = {"task": {"id": "root", "root_task_id": "root", "chat_id": 1}}
    if stale != "unchanged":
        registry = _registry_path(root)
        document = json.loads(registry.read_text(encoding="utf-8"))
        if stale == "removed":
            document["projects"] = [row for row in document["projects"] if row["id"] != old["id"]]
        else:
            next(row for row in document["projects"] if row["id"] == old["id"])["chat_id"] = 777
        registry.write_text(json.dumps(document), encoding="utf-8")
    failures = []

    def unavailable(*args, **kwargs):
        failures.append(1)
        raise ValueError("registry temporarily unavailable")

    with monkeypatch.context() as busy:
        busy.setattr(project_admission, "_strict_admission_snapshot", unavailable)
        failed, key, generation = _poll(gateway)
    assert failures == [1]
    assert not failed["current_questions"] and not failed["main_attention"]
    assert not failed["current_questions_complete"] and not failed["main_attention_complete"]
    resolve = RoomResolver.__call__

    def refuse_action(self, task_id, *hints, **kwargs):
        if task_id == "helper" and hints:
            raise ValueError("cannot read the action's room")
        return resolve(self, task_id, *hints, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(RoomResolver, "__call__", refuse_action)
        partial, same, retry = _poll(gateway)
    assert same == key and retry != generation and partial["current_questions_complete"]
    assert partial["main_attention_gaps"] == [{"reason": "action_room_unknown", "task_id": "helper"}]
    body, same, fresh = _poll(gateway)
    assert key == same and fresh != retry and _poll(gateway)[1:] == (key, fresh)
    [action] = body["main_attention"]
    [question] = body["current_questions"]
    assert action["can_resume"] is True and action["chat_id"] == nearer["chat_id"]
    assert action["project_id"] == action["required_question"]["project_id"] == question["project_id"] == nearer["id"]
    assert action["required_question"]["row_address"] == question["row_address"] == address


def test_a_reassigned_chat_cannot_place_a_nested_action_without_a_move(tmp_path, monkeypatch):
    from ouroboros.projects_registry import _registry_path

    old = create_project(tmp_path, "outer")
    other = create_project(tmp_path, "other")
    for tid, parent in (("root", ""), ("child", "root")):
        write_task_result(tmp_path, tid, "running", chat_id=old["chat_id"], root_task_id="root",
                          parent_task_id=parent, delegation_role="subagent" if parent else "root")
    path = _registry_path(tmp_path)
    registry = json.loads(path.read_text(encoding="utf-8"))
    registry["projects"] = [{**row, "chat_id": old["chat_id"]} for row in registry["projects"] if row["id"] == other["id"]]
    path.write_text(json.dumps(registry), encoding="utf-8")
    child = _parked("child", chat_id=old["chat_id"], project_id=old["id"], parent_task_id="root", root_task_id="root")
    verdicts = {}
    snapshot = main_decisions_snapshot(tmp_path, [child], {}, verdicts=verdicts)
    assert not snapshot["main_attention"] and snapshot["main_attention_complete"]
    assert verdicts == {"child": {"state": "elsewhere"}}
    rooms_unreadable(monkeypatch)
    blind = main_decisions_snapshot(tmp_path, [child], {}, verdicts=verdicts)
    assert not blind["main_attention"] and blind["main_attention_gaps"] == [
        {"reason": "action_room_unknown", "task_id": "child"}]
    assert verdicts == {"child": {"state": "unconfirmed"}}


def test_private_main_wait_keeps_its_own_address_and_no_project_pointer(gateway, monkeypatch):  # noqa: F811
    from ouroboros import project_admission
    from ouroboros.owner_wait import set_owner_wait
    from ouroboros.projects_registry import _registry_path, bind_task_to_project

    root = gateway.root
    project = create_project(root, "room")
    write_task_result(root, "asker", "running", chat_id=17)
    bind_task_to_project(root, "asker", project["id"], origin={"absent": "system"})
    record_asked(root, "asker", quiz_id="q", question="Proceed?", options=["Yes"], chat_id=1,
                 presence_contact={"task_id": "asker", "binding_id": "place", "source_event_id": "event"})
    record_publication(root, "asker", "q", 1)
    set_owner_wait(root, "asker", {"quiz_id": "q", "wait_id": "w1", "state": "waiting"})
    gateway.running["asker"] = {"task": {"id": "asker", "chat_id": 17}}
    client = gateway.client
    home = {"state": "known", "chat_id": 1, "project_id": ""}
    path = "/api/tasks/asker?quiz_id=q"
    assert client.get(path).json()["question_rooms"]["q"] == {**home, "also_project_ids": [project["id"]]}
    with monkeypatch.context() as busy:
        busy.setattr(project_admission, "_strict_admission_snapshot",
                     lambda *_a, **_k: (_ for _ in ()).throw(OSError("temporarily unavailable")))
        assert client.get(path).json()["question_rooms"]["q"] == home
        failed = read_state(gateway)
    assert not failed["current_questions_complete"]
    healthy = read_state(gateway)
    registry = _registry_path(root)
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["projects"][0]["working_dir"] = False
    registry.write_text(json.dumps(data), encoding="utf-8")
    detail = client.get(path)
    assert detail.status_code == 200 and detail.json()["question_rooms"]["q"] == home
    for payload in (failed, healthy, read_state(gateway)):
        [row] = payload["active_chat_activities"]
        [question] = payload["current_questions"]
        assert row["owner_wait"]["quiz_id"] == "q" and "required_question" not in row
        assert question["native"] and "project_id" not in question
        assert not ({"details", "unread", "published", "private"} & row.keys())


def test_closed_question_is_outside_a_damaged_siblings_gap(gateway, monkeypatch):  # noqa: F811
    """A client that missed A's closure can retire it from the next census even if B is unreadable."""
    from ouroboros.owner_quiz import _mutate_projection, mark_discharged, record_closed

    root = gateway.root
    chat = project_task(root)["chat_id"]
    _published(root, "task", "a", chat, 0)
    before = read_state(gateway)
    assert before["current_questions_complete"]
    assert [row["quiz_id"] for row in before["current_questions"]] == ["a"]
    assert [item["quiz_id"] for item in before["rooms"][str(chat)]["turn"]] == ["a"]

    assert record_closed(root, "task", quiz_id="a", actor="owner", reason="", request_id="other-device")["ok"]
    mark_discharged(root, "task", "a")
    _published(root, "task", "b", chat, 1)
    _mutate_projection(root, "task", lambda quizzes: quizzes["b"].update(delivery=[]))
    after = read_state(gateway)
    assert not after["current_questions_complete"] and after["current_questions"] == []
    assert after["current_questions_gaps"] == [
        {"reason": "question_form_unavailable", "task_id": "task", "quiz_id": "b"}]
    assert not after["rooms"].get(str(chat), {}).get("turn")

    # Even the only remaining candidate needs its task's room to narrow the gap.
    rooms_unreadable(monkeypatch)
    reads = {}
    failed = main_decisions_snapshot(root, [], {}, question_reads=reads)
    assert failed["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "task"}]
    assert reads == {"unread": True}


@pytest.mark.parametrize(("key", "identity"), [("b", {}), ("b", {"quiz_id": "a"}), ("", {"quiz_id": ""})])
def test_damaged_question_needs_matching_identity_to_narrow_the_gap(tmp_path, key, identity):
    block = {"state": "open", "publication_chat_id": 1, "publication_evidence": "history"}
    write_task_result(tmp_path, "task", "running", chat_id=1, owner_quiz={
        "a": {**block, "quiz_id": "a"}, key: {**block, **identity, "delivery": []}})
    body = main_decisions_snapshot(tmp_path, [], {})
    assert [row["quiz_id"] for row in body["current_questions"]] == ["a"]
    assert body["current_questions_gaps"] == [{"reason": "question_source_unavailable", "task_id": "task"}]


@pytest.mark.parametrize("damage", ["kind", "container"])
def test_healthy_question_survives_damaged_next_answer_delivery_with_separate_gap(gateway, monkeypatch, damage):  # noqa: F811
    from ouroboros import utils
    from ouroboros.owner_quiz import record_answered
    from ouroboros.owner_wait import set_owner_wait

    monkeypatch.setattr(utils, "_RACY_NS", 0)
    root = gateway.root
    project = create_project(root, "survey")
    write_task_result(root, "asker", "running", project_id=project["id"], chat_id=project["chat_id"])
    healthy = _published(root, "asker", "route", project["chat_id"], 0)
    _published(root, "asker", "next", project["chat_id"], 1)
    record_answered(root, "asker", quiz_id="next", option_index=0, request_id="r-next")
    set_owner_wait(root, "asker", {"quiz_id": "route", "wait_id": "w1", "state": "waiting"})
    gateway.running["asker"] = {"task": {"id": "asker", "project_id": project["id"], "chat_id": project["chat_id"]}}

    with store.open_store(root, write=True) as txn:
        document = json.loads(txn.body_text("asker"))
        block = document["owner_quiz"]["next"]
        if damage == "kind":
            block["delivery"]["kind"] = []
        else:
            block["delivery"] = []
        txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='asker'", (json.dumps(document),))
        txn.touch("asker")

    assert "asker" in obligations.members(root, "owner_questions")
    payload, key, generation = _poll(gateway)
    [question] = payload["current_questions"]
    [row] = payload["active_chat_activities"]
    assert (question["task_id"], question["quiz_id"], question["row_address"], question["owner_wait_state"]) == (
        "asker", "route", healthy, "waiting")
    assert not payload["current_questions_complete"]
    assert payload["current_questions_gaps"] == [
        {"reason": "question_form_unavailable", "task_id": "asker", "quiz_id": "next"}]
    assert row["required_question"]["row_address"] == healthy
    assert _poll(gateway)[1:] == (key, generation)


@pytest.mark.parametrize(("native", "damage"), [
    pytest.param(False, {"state": ["open"]}, id="lifecycle"),
    pytest.param(False, {"delivery": {"kind": [], "state": "delivered"}}, id="publication-kind"),
    pytest.param(False, {"delivery": {"kind": "publication", "state": {}}}, id="publication-state"),
    pytest.param(False, {"materials": [{"name": "brief", "size": float("nan")}]}, id="material"),
    pytest.param(True, {"secret_request": {"fields": [{"id": float("inf")}]}}, id="native-secret"),
])
def test_damaged_waited_question_is_a_stable_gap_in_state(gateway, monkeypatch, native, damage):  # noqa: F811
    from ouroboros import utils

    monkeypatch.setattr(utils, "_RACY_NS", 0)
    root = gateway.root
    project = {} if native else create_project(root, "survey")
    room = {"chat_id": project.get("chat_id", 1), "project_id": project.get("id", "")}
    block = {"state": "open", "question": "Which route?", "options": ["River", "Weir"],
             "publication_chat_id": room["chat_id"], "publication_evidence": "history"}
    # Private delivery details and Main's omitted materials never reach this response.
    good = {**block, "quiz_id": "good",
            "delivery": {"kind": "publication", "state": "delivered", "attempts": float("-inf")}}
    if native:
        good["materials"] = [{"size": float("nan")}]
    write_task_result(root, "asker", "running", **room, owner_wait={"quiz_id": "bad", "state": "waiting"},
                      owner_quiz={"good": good, "bad": {**block, "quiz_id": "bad", **damage}})
    gateway.running["asker"] = {"task": {"id": "asker", **room}}

    body, key, generation = _poll(gateway)
    assert [row["quiz_id"] for row in body["current_questions"]] == ["good"]
    assert not body["current_questions_complete"] and body["works_complete"]
    assert body["current_questions_gaps"] == [
        {"reason": "question_form_unavailable", "task_id": "asker", "quiz_id": "bad"}]
    [actor] = body["active_chat_activities"]
    assert actor["owner_wait"]["quiz_id"] == "bad"
    assert actor["required_question_unavailable"] and "required_question" not in actor
    assert _poll(gateway)[1:] == (key, generation)
