"""A retime keeps the assignment unchanged. Replacement archives its earlier sources and carries only
current words as authority, while applicable conditions remain with their verified original audience.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive
from ouroboros.owner_words import FIELD, governing_words_for_schedule, merged_corpus
from tests._schedule_inputs import _gateway, _owner_root

OLD, NEW = "Check the staging deployment.", "Use the production deployment, but never restart it."


def _scheduled(tmp_path):
    from ouroboros.tools.followup import _handle_schedule_followup
    from supervisor import queue as schedules

    ctx = _owner_root(tmp_path)
    _record_owner_directive(ctx, source="owner_mailbox", content=OLD, msg_id="old")
    assert _handle_schedule_followup(ctx, relation="independent", objective="Check staging.",
                                     cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [record] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    return ctx, record


def _stored(record, uncited=None):
    """A hand-made definition as its writer stores it: with the record of the text its words came with."""
    from ouroboros.schedule_contract import keep_corpus_text

    keep_corpus_text(record, uncited)
    return record


def _next_run_words(ctx):
    from supervisor import queue as schedules

    [updated] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    successor = schedules._task_from_schedule(updated)
    live = SimpleNamespace(task_id="successor", task_metadata=successor["metadata"])
    _initialize_owner_directives(live, [{"role": "user", "content": successor["text"]}])
    return [row["text"] for row in governing_words_for_schedule(live)[FIELD]]  # what it hands its helper


@pytest.mark.parametrize("edit", [{"objective": "Check production."}, {"cron": "0 10 * * 1"}, {"name": "Production check"}])
def test_an_edit_of_the_assignment_carries_the_words_that_changed_it(tmp_path, edit):
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import queue as schedules

    ctx, record = _scheduled(tmp_path)
    _record_owner_directive(ctx, source="owner_mailbox", content=NEW, msg_id="new")
    response = json.loads(_manage_schedules(ctx, action="update", schedule_id=record["id"],
                                            reason="The owner changed the instruction.", **edit))
    assert response["ok"] and response["changed"]
    assignment = bool(edit.keys() & {"objective", "context"})
    texts = _next_run_words(ctx)
    assert texts == ([NEW] if assignment else [OLD])
    [stored] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    if assignment:  # the legacy mailbox fixture recorded no source room or installation
        assert [row["content"] for row in stored["prior_owner_corpus"]] == [OLD]
    else:
        assert "prior_owner_corpus" not in stored
    assert ("owner_corpus" in response["changed_fields"]) is assignment


def test_the_words_join_the_stored_definition_under_the_write_itself(tmp_path):
    """The patch owner reads the carried words inside its own transaction: words a concurrent writer stored
    after the editing run looked are kept, never overwritten by that run's older view."""
    from supervisor import queue as schedules
    from supervisor.queue_schedules import schedule_table_transaction
    from supervisor.schedule_lifecycle import _write_scheduled_tasks, patch_scheduled_task

    ctx, record = _scheduled(tmp_path)
    with schedule_table_transaction(ctx.drive_root):
        data = schedules.load_schedule_store(ctx.drive_root)
        data["tasks"][0]["task"]["metadata"]["owner_corpus"].append(
            {"source": "owner_mailbox", "content": "Stored meanwhile.", "msg_id": "meanwhile"})
        _write_scheduled_tasks(data, ctx.drive_root)
    words = [{"source": "owner_mailbox", "content": OLD, "msg_id": "old"},
             {"source": "owner_mailbox", "content": NEW, "msg_id": "new"}]
    outcome = patch_scheduled_task(record["id"], {"objective": "Check production.", "owner_corpus": words},
                                   reason="edit", actor="agent", drive_root=ctx.drive_root)
    assert outcome["status"] == "updated"
    assert [row["content"] for row in outcome["prior_owner_corpus"]] == [OLD, "Stored meanwhile."]
    assert [row["content"] for row in outcome["task"]["metadata"]["owner_corpus"] if "content" in row] == [NEW]


def test_one_source_is_one_carried_row_and_an_empty_id_names_none():
    kept = [{"source": "owner_mailbox", "content": "yes", "msg_id": "m1"}]
    added = [{"source": "owner_mailbox", "content": "yes", "msg_id": "m1"},  # the same message again
             {"source": "owner_mailbox", "content": "yes", "msg_id": "m2"},  # another message, the same words
             {"source": "owner_mailbox", "content": "no", "msg_id": "", "client_message_id": ""},
             {"source": "owner_mailbox", "content": "maybe", "msg_id": None, "client_message_id": None},
             {"source": "owner_mailbox", "content": "yes", "client_message_id": "c1"},
             {"source": "owner_mailbox", "content": "later", "msg_id": "m3", "client_message_id": "c1"}]
    assert [row["content"] for row in merged_corpus(kept, added)] == ["yes", "yes", "no", "maybe", "yes"]


def test_an_edited_schedule_hands_only_current_door_words_to_a_distinct_follow_up(tmp_path, monkeypatch):
    """The replacement run keeps applicable original-room conditions, but a separate follow-up does not
    reissue the old door's words as its authorization."""
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from supervisor import queue as schedules

    ctx = _owner_root(tmp_path, {"origin_message_ref": {"chat_id": 1, "client_message_id": "registration"}})
    _own_install(monkeypatch, ctx.drive_root)
    ctx.current_chat_id = 1
    original = "Check staging; keep the drafts here."
    _initialize_owner_directives(ctx, [{"role": "user", "content": original}])
    assert _handle_schedule_followup(ctx, relation="independent", objective="Check staging.",
                                     cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [registered] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    ctx.task_metadata["origin_message_ref"]["client_message_id"] = "revision"
    ctx._owner_directives = []
    constraint = "Check production, but never restart it."
    _initialize_owner_directives(ctx, [{"role": "user", "content": constraint}])
    assert json.loads(_manage_schedules(ctx, action="update", schedule_id=registered["id"],
                                       objective="Check production.", reason="Owner changed the assignment."))["ok"]
    [updated] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    fired = schedules._task_from_schedule(updated)
    ctx.task_metadata, ctx.task_id, ctx._owner_directives = fired["metadata"], "fired", []
    ctx.task_contract = fired["task_contract"]
    _initialize_owner_directives(ctx, [{"role": "user", "content": fired["text"]}])
    # Current words, the schedule's supplied text, and separate history (never the earlier assignment as new words).
    assert [(row["source"], row["content"]) for row in ctx._owner_directives if row["source"] != "schedule_text"] == [
        ("initial_user", constraint)]
    supplied = next(row for row in ctx._owner_directives if row["content"] == "Check production.")
    assert (supplied["supplier"], supplied["supplier_task_id"]) == ("task", "root-1")
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE
    [old] = [row for row in ctx._owner_directives if row.get("supplier") == PRIOR_ASSIGNMENT_SOURCE]
    assert original in old["content"] and "still governs where applicable" in old["content"]
    assert _handle_schedule_followup(ctx, relation="independent", objective="Recheck production.",
                                     run_at="2030-01-01T00:00:00+00:00").startswith("FOLLOWUP_SCHEDULED")
    descendant = next(row for row in schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
                      if row["id"] != registered["id"])
    carried = descendant["task"]["metadata"]["owner_corpus"]
    assert [(row["content"], row.get("client_message_id")) for row in carried if row["source"] != "schedule_text"] == [
        (constraint, "revision")]
    assert [(row["source"], row["content"], row["schedule_id"]) for row in carried if row["source"] == "schedule_text"] == [
        ("schedule_text", "Check production.", registered["id"])], "the schedule's conditions ride on, as its text"


def _own_install(monkeypatch, root):
    from ouroboros.install_identity import initialize_install
    from supervisor import queue as schedules

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr(schedules, "DRIVE_ROOT", root)
    return initialize_install()["id"]


def _cited_schedule(ctx, monkeypatch):
    import queue

    from ouroboros import dialogue_store
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_row_address, owner_row_source
    from ouroboros.tools.followup import _handle_schedule_followup
    from supervisor import queue as schedules

    quote = "Check the build; leave draft reports in this room."
    install = _own_install(monkeypatch, ctx.drive_root)
    ctx.current_chat_id = 1
    _initialize_owner_directives(ctx, [{"role": "user", "content": quote}])
    row = {"direction": "in", "source": "web", "chat_id": 1, "ts": "2026-12-01T10:01:00+00:00",
           "client_message_id": "schedule-format", "text": "Use the quiet report format."}
    dialogue_store.append(ctx.drive_root, "chat", row)
    ref, text = owner_row_source(row)
    assert write_owner_message(ctx.drive_root, text, ctx.task_id, msg_id="format",
                               client_message_id=row["client_message_id"], origin_message_ref=ref)
    _drain_incoming_messages([], queue.Queue(), ctx.drive_root, ctx.task_id, None, set(), owner_ctx=ctx)
    assert _handle_schedule_followup(ctx, relation="independent", objective="Check the build.",
                                     owner_words="Check the build", cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [record] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    [rule] = [word for word in record["task"]["metadata"]["owner_corpus"] if word.get("content") == text]
    assert (rule["source"], rule["row_sha256"], rule["source_install_id"]) == ("owner_mailbox", ref["row_sha256"], install)
    # Either host address identifies the same recorded message; the mailbox's spelling is not the contract.
    addresses = (owner_row_address(row), f"chat {row['chat_id']} / {row['client_message_id']}")
    return record, quote, (text, addresses)


def _assert_mixed_source_rendered(fired, quote, rule, tmp_path):
    from ouroboros.context import _task_authority_projection, build_user_content
    from ouroboros.owner_relay import task_words_text
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_FIELD, cited_owner_basis
    from ouroboros.subagent_work_order import _owner_words_section
    from tests.test_schedule_text_supplier import _run

    condition, addresses = rule
    objective = "Write a documentation index."
    root = _task_authority_projection(SimpleNamespace(drive_root=tmp_path), fired)
    assert not root.get("task_owner_words", {}).get("rows"), "neither earlier message assigns the new work"
    assert build_user_content(fired).endswith(objective)
    assert objective not in root["prior_schedule_sources"]
    ctx = _run(fired, tmp_path)
    carried = governing_words_for_schedule(ctx)
    assert FIELD not in carried
    earlier = [item for item in carried[SCHEDULE_FIELD] if item.get("supplier") == PRIOR_ASSIGNMENT_SOURCE]
    assert [item["field"] for item in earlier] == ["prior_assignment_source:0", "prior_assignment_source:1"]
    retired, separate = [item["content"] for item in earlier]
    assert "source: chat 1 / registration." in retired and quote in retired
    assert "Keep its applicable conditions in their original scope" in retired
    assert "its earlier consent does not authorize the current text" in retired
    assert condition in separate and any(f"source: {address}." in separate for address in addresses)
    assert "The separate instruction still governs where applicable in its original scope" in separate
    assert "It is not a new assignment or new permission for the current text" in separate
    for words in ("Check the build", condition, objective):
        assert cited_owner_basis(ctx, words)[0] is None
    child = {"id": "child-1", "root_task_id": fired["id"],
             "metadata": {"delegation_role": "subagent", **carried}}
    helper, session = task_words_text(None, child), _owner_words_section({**child, **carried})
    assert objective in helper and objective in session
    for model_text in (root["prior_schedule_sources"], helper, session):
        assert retired in model_text and separate in model_text


@pytest.mark.parametrize("initial_cite", [True, False], ids=["with-citation", "without-citation"])
def test_two_reports_requested_in_one_message(tmp_path, monkeypatch, initial_cite):
    from ouroboros.main_context_authority import project_main_task_authority
    from ouroboros.owner_words import carried_owner_corpus
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from supervisor import queue as schedules
    from tests.test_schedule_text_supplier import _run

    ctx = _owner_root(tmp_path, {"origin_message_ref": {"chat_id": 1, "client_message_id": "reports"}})
    _own_install(monkeypatch, ctx.drive_root)
    ctx.current_chat_id = 1
    first = "For April, draft the orchard report."
    second = "From May, replace it with the meadow report."
    message = first + "\n" + second
    _initialize_owner_directives(ctx, [{"role": "user", "content": message}])
    assert _handle_schedule_followup(ctx, relation="independent", objective=first, owner_words=first if initial_cite else "",
                                     cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [record] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    assert record["owner_corpus_text"]["uncited"] == (0 if initial_cite else 1)
    assert json.loads(_manage_schedules(ctx, action="update", schedule_id=record["id"], objective=second,
                                        owner_words=second, reason="Switch to the May report."))["ok"]
    [stored] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    [previous] = stored["prior_owner_corpus"]
    assert previous["content"] == message
    assert previous.get("cited") == (first if initial_cite else None)
    [shown] = _gateway(ctx.drive_root).get("/api/schedules").json()["tasks"]
    assert "prior_owner_corpus" not in shown
    for definition in (stored, shown):
        corpus = definition["task"]["metadata"]["owner_corpus"]
        [current] = [row for row in corpus if "content" in row]
        assert current["cited"] == current["content"] == second
        assert first not in json.dumps(corpus)
    fired = schedules._task_from_schedule(stored)
    context = project_main_task_authority(fired)
    assert [row["content"] for row in context["task_owner_words"]["rows"]] == [second]
    history = context["prior_schedule_sources"]
    assert message in history and "The separate instruction still governs" not in history
    assert ("Previously cited passage:\n" + first in history) is initial_cite
    if initial_cite:
        assert "Passage cited for the current assignment:\n" + second in history
    separate_start = carried_owner_corpus(_run(fired, tmp_path))
    assert any(row["content"] == second for row in separate_start)
    assert not any(first in row["content"] for row in separate_start)


def test_equal_report_excerpts_are_not_separate():
    from ouroboros.chronicle_quotes import separate_quote_spans

    report = "Draft the orchard report."
    assert not separate_quote_spans(report, report, report)


def test_tool_replaces_the_assignment_but_keeps_the_previous_source_as_context(tmp_path, monkeypatch):
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import queue as schedules

    ctx = _owner_root(tmp_path, {"origin_message_ref": {"chat_id": 1, "client_message_id": "registration"}})
    record, quote, rule = _cited_schedule(ctx, monkeypatch)
    answer = json.loads(_manage_schedules(ctx, action="update", schedule_id=record["id"],
                                         objective="Write a documentation index.", reason="Replace the report"))
    assert answer["ok"] and answer["changed"]
    [stored] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    previous, condition = stored["prior_owner_corpus"]
    assert (previous["cited"], condition["content"]) == ("Check the build", rule[0])
    assert condition["source_install_id"] == previous["source_install_id"]
    fired = schedules._task_from_schedule(stored)
    _assert_mixed_source_rendered(fired, quote, rule, tmp_path)


@pytest.mark.parametrize("destination,known,body_visible", [(7, True, True), (7, False, False),
                                                            (8, True, False), (None, True, False)])
def test_prior_relay_source_uses_the_original_room(tmp_path, monkeypatch, destination, known, body_visible):
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import materialize_assignment_history

    quote = "Check the build; keep drafts here."
    address = "row:7@2026-12-01T10:00:00+00:00#aaaaaaaaaaaa"
    source = {"source": "owner_mailbox", "msg_id": address, "chat_id": "7",
              "client_message_id": "event-7", "row_sha256": "a" * 64, "content": quote}
    install = _own_install(monkeypatch, tmp_path)
    if known:
        source["source_install_id"] = install
    template = {"chat_id": destination, "project_id": "proj-test"}
    corpus = [{"source": PRIOR_ASSIGNMENT_SOURCE, "prior_index": 0, "destination": ["7", "proj-test"]}]
    record = {"task": {**template, "metadata": {"owner_corpus": corpus}}, "prior_owner_corpus": [source]}
    task = {**template, "metadata": {"schedule_id": "schedule-test", "owner_corpus": list(corpus)}}
    materialize_assignment_history(record, task, drive_root=tmp_path)
    [item] = task["metadata"][SCHEDULE_FIELD]
    assert (quote in item["content"]) is body_visible
    assert (address in item["content"]) is body_visible
    if not body_visible:
        assert "applicable limits still stand" in item["content"]
    assert install not in item["content"]
    assert "owner_corpus" not in task["metadata"]
    assert record["prior_owner_corpus"] == [source]


def test_prior_citation_identity_is_not_text_or_delivery_kind():
    from supervisor.schedule_lifecycle import _citation_source_matches

    cite = {"source": "place_owner", "msg_id": "chat 7 / event-7", "content": "Keep drafts here."}
    relay = {"source": "owner_mailbox", "chat_id": "7", "client_message_id": "event-7",
             "content": cite["content"]}
    assert _citation_source_matches(relay, cite)
    assert not _citation_source_matches({**relay, "chat_id": "8"}, cite)
    assert not _citation_source_matches({**relay, "client_message_id": "another"}, cite)
    assert not _citation_source_matches({"source": "owner_mailbox", "content": cite["content"]}, cite)
    assert not _citation_source_matches({**relay, "row_sha256": "b" * 64}, {**cite, "row_sha256": "a" * 64})


def test_replacement_keeps_unidentified_equal_text_as_history():
    from supervisor.schedule_lifecycle import _replace_assignment_words

    text = "Use blue labels."
    cite = {"source": "place_owner", "msg_id": "chat 7 / row-a", "content": text}
    unknown = {"source": "owner_mailbox", "content": text}
    distinct = {**unknown, "chat_id": "7", "client_message_id": "row-b"}
    current = _stored({"task": {"chat_id": 7, "text": "List the labels.",
                                "metadata": {"owner_corpus": [cite, unknown, distinct]}}})
    incoming = {"task": {"chat_id": 7, "metadata": {}}}
    _replace_assignment_words(current, incoming, [], None)
    assert incoming["prior_owner_corpus"] == [cite, unknown, distinct]
    markers = incoming["task"]["metadata"]["owner_corpus"]
    assert [row.get("condition", False) for row in markers] == [False, False, True]

    next_edit = {"task": {"chat_id": 7, "metadata": {}}}
    _replace_assignment_words(incoming, next_edit, [], None)
    assert next_edit["prior_owner_corpus"] == [cite, unknown, distinct]
    assert next_edit["task"]["metadata"]["owner_corpus"] == markers


def test_a_replacement_preserves_the_first_recorded_source_snapshot(tmp_path, monkeypatch):
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from supervisor import queue as schedules

    ctx = _owner_root(tmp_path, {"origin_message_ref": {"chat_id": 1, "client_message_id": "report-note"}})
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(ctx.drive_root))
    monkeypatch.setattr(schedules, "DRIVE_ROOT", ctx.drive_root)
    ctx.current_chat_id = 1
    _initialize_owner_directives(ctx, [{"role": "user", "content": "Draft a weekly summary; use plain headings."}])
    assert _handle_schedule_followup(ctx, relation="independent", objective="Draft a weekly summary.",
                                     owner_words="Draft a weekly summary", cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [record] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    [original] = [row for row in record["task"]["metadata"]["owner_corpus"] if row.get("basis") == "cited"]
    assert not {"source_install_id", "addressed_reply"} & original.keys()

    _own_install(monkeypatch, ctx.drive_root)
    assert json.loads(_manage_schedules(ctx, action="update", schedule_id=record["id"],
                                        objective="Write a documentation index.", reason="Replace the report"))["ok"]
    [stored] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    assert stored["prior_owner_corpus"] == [original]


@pytest.mark.parametrize("recipient", ["project", "main"])
def test_an_addressed_reply_keeps_its_condition_in_the_recipient_room(tmp_path, monkeypatch, recipient):
    """The host's addressed Reply is read in the recipient room and cited by the schedule there. An ordinary
    replacement keeps the original with its condition, without making it the new assignment."""
    import copy
    import queue

    from ouroboros import dialogue_store, owner_held_state
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.main_context_authority import project_main_task_authority
    from ouroboros.owner_relay import held_owner_messages, owner_row_source
    from ouroboros.owner_words import SCHEDULE_FIELD, cited_owner_basis
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from ouroboros.work_reply import route_work_reply
    from supervisor import queue as schedules
    from tests.test_schedule_text_supplier import _post, _run

    ctx = _owner_root(tmp_path)
    root = ctx.drive_root
    install = _own_install(monkeypatch, root)
    project = create_project(root, "alpha", name="Alpha")
    to_project = recipient == "project"
    source_chat, target_chat = (1, project["chat_id"]) if to_project else (project["chat_id"], 1)
    target_project = project["id"] if to_project else ""
    quote = ("Check the build; keep the drafts in this project." if to_project
             else "Check the build; keep the drafts in Main.")
    task = {"id": ctx.task_id, "chat_id": target_chat, "root_task_id": ctx.task_id, "delegation_role": "root"}
    write_task_result(root, ctx.task_id, "requested", chat_id=target_chat, root_task_id=ctx.task_id, delegation_role="root")
    ctx.current_chat_id, ctx.project_id = target_chat, target_project
    reply = {"address": f"task:{ctx.task_id}", "work_task_id": ctx.task_id}
    row = {"chat_id": source_chat, "direction": "in", "source": "web", "ts": "2026-12-01T10:00:00+00:00",
           "text": quote, "client_message_id": "reply-1", "reply_to": reply}
    dialogue_store.append(root, "chat", row)
    address = format_address(row_address(row))
    server = SimpleNamespace(DRIVE_ROOT=root, RUNNING={}, PENDING=[task])
    delivery = route_work_reply(server, reply, owner_row_source(row)[0], row)
    assert (delivery.outcome, delivery.target, delivery.room) == ("delivered", ctx.task_id, target_chat)
    _drain_incoming_messages([], queue.Queue(), root, ctx.task_id, None, set(), owner_ctx=ctx)
    place = [str(target_chat), target_project]
    restarted = _owner_root(tmp_path)
    restarted.current_chat_id, restarted.project_id = ctx.current_chat_id, ctx.project_id
    restarted._owner_directives = copy.deepcopy(ctx._owner_directives)
    owner_held_state.restore_held_rows(restarted, {"task_id": ctx.task_id})
    ctx = restarted
    carried = held_owner_messages(ctx)[address]["carried"]
    assert carried[owner_held_state.REPLY_RECEIPT] == {"holder": ctx.task_id, "destination": place}

    def unexpected_recipient_lookup(*_args):
        pytest.fail("the completed Reply's recipient is already in the restored receipt")

    monkeypatch.setattr("ouroboros.work_reply.received_place", unexpected_recipient_lookup)
    assert _handle_schedule_followup(ctx, relation="independent", objective="Check the build.",
                                     owner_words="Check the build", cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [record] = schedules.list_scheduled_tasks(root)["tasks"]
    copies = record["task"]["metadata"]["owner_corpus"]
    for item in copies:
        assert item["addressed_reply"] == {"destination": place, "source": address,
                                           "row_sha256": row_address(row)["row_sha256"]}
        assert item["source_install_id"] == install
    before = schedules._task_from_schedule(record, task_id="before-edit")
    before_bytes = json.dumps(before, sort_keys=True)
    assert quote in before_bytes and install not in before_bytes
    if to_project:
        assert json.loads(_manage_schedules(ctx, action="update", schedule_id=record["id"],
                                            objective="Write a documentation index.", reason="Replace the report"))["ok"]
    else:
        door = _gateway(root)
        [listed] = door.get("/api/schedules").json()["tasks"]
        edited = {key: listed[key] for key in ("id", "name", "trigger", "task")}
        edited["task"]["text"] = "Write a documentation index."
        assert _post(door, **edited)["ok"]
    [stored] = schedules.list_scheduled_tasks(root)["tasks"]
    [original] = stored["prior_owner_corpus"]
    assert original["row_sha256"] == row_address(row)["row_sha256"]
    assert original["source_install_id"] == install
    assert original["addressed_reply"]["destination"] == place
    assert json.dumps(before, sort_keys=True) == before_bytes, "the already prepared occurrence does not change"
    fired = schedules._task_from_schedule(stored)
    assert [fired["chat_id"], fired.get("project_id", "")] == [target_chat, target_project]
    run = _run(fired, tmp_path)
    handed = governing_words_for_schedule(run)
    assert FIELD not in handed and cited_owner_basis(run, "Check the build")[0] is None
    [history] = [item["content"] for item in handed[SCHEDULE_FIELD] if item["field"] == "prior_assignment_source:0"]
    for text in (history, project_main_task_authority(fired)["prior_schedule_sources"]):
        assert install not in text and str(root) not in text
        assert quote in text and f"source: chat {source_chat} / reply-1" in text
        assert "Keep its applicable conditions in their original scope" in text
        assert "its earlier consent does not authorize the current text" in text


MESSAGE = "Draft the orchard report.\nFrom May, draft the meadow report instead."


def _installed(monkeypatch, install="install-1"):
    """This installation's identity for a pure history reading, without minting one."""
    monkeypatch.setattr("ouroboros.install_identity.recorded_id", lambda _root: install)
    return install


def test_a_replaced_citation_keeps_its_files_and_reply_in_its_own_room(tmp_path, monkeypatch):
    """The stored copy of the cited message holds its file and the Reply it answered (a message of a file alone).
    Retiring the citation keeps both with the original; its room reads them named, never given."""
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import _replace_assignment_words, materialize_assignment_history

    original = {"source": "owner_mailbox", "chat_id": "7", "client_message_id": "event-7", "row_sha256": "a" * 64,
                "content": "Check the build against the attached checklist.", "source_install_id": "install-1"}
    files = [{"name": "checklist.pdf", "mime": "application/pdf", "upload": "upload-1"}]
    reply = {"address": "row:7@2026-12-01T09:00:00+00:00#bbbbbbbbbbbb", "author": "Ouroboros", "text": "",
             "attachments": [{"name": "plan.png", "mime": "image/png"}]}
    current = {"task": {"chat_id": 7, "project_id": "proj-a", "metadata": {"owner_corpus": [
        {**original, "attachments": files, "reply_to": reply},
        {**original, "basis": "cited", "cited": "Check the build", "carried": True}]}}}
    incoming = copy.deepcopy(current)
    _replace_assignment_words(current, incoming, [], None)
    [kept] = incoming["prior_owner_corpus"]
    assert (kept["attachments"], kept["reply_to"]) == (files, reply)
    assert [row["source"] for row in incoming["task"]["metadata"]["owner_corpus"]] == [PRIOR_ASSIGNMENT_SOURCE]
    _installed(monkeypatch)
    task = {"chat_id": 7, "project_id": "proj-a", "metadata": {"schedule_id": "s"}}
    materialize_assignment_history(incoming, task, drive_root=tmp_path)
    [item] = task["metadata"][SCHEDULE_FIELD]
    assert all(text in item["content"] for text in (original["content"], "checklist.pdf", "plan.png"))
    assert "upload-1" not in item["content"]


def test_a_confirmed_place_cite_keeps_its_provenance_only_for_this_turns_event(tmp_path, monkeypatch):
    """Words my human said from their confirmed account in a place keep the provider identity and installation this
    turn received them by, and read again in that room after a replacement. A copy the run's frozen words replay,
    or another event's, gains no facts."""
    from ouroboros.owner_words import PLACE_CONFIRMED, SCHEDULE_FIELD, cited_owner_basis
    from supervisor.schedule_lifecycle import (
        _replace_assignment_words, materialize_assignment_history, schedule_source_facts)

    words = "Post the digest here every Friday."
    event = {"conversation_id": "-1009", "message_id": "55", "ts": "2026-12-01T10:00:00+00:00"}
    ctx = _owner_root(tmp_path, {"focus": {"room_chat_id": 9}, "presence": {"event": {"source_event_id": "event-9"}}})
    install = _own_install(monkeypatch, ctx.drive_root)
    ctx._owner_directives = [{"source": PLACE_CONFIRMED, "content": words, "carried": True,
                              "msg_id": "chat 9 / event-9", **event}]
    basis, error = cited_owner_basis(ctx, "Post the digest here")
    assert not error and basis["source"] == "place_owner"
    [cited] = schedule_source_facts(ctx, [basis])
    assert cited["source_install_id"] == install and {key: cited[key] for key in event} == event
    current = {"task": {"chat_id": 9, "metadata": {"owner_corpus": [cited]}}}
    incoming = copy.deepcopy(current)
    _replace_assignment_words(current, incoming, [], None)
    task = {"chat_id": 9, "metadata": {"schedule_id": "s"}}
    materialize_assignment_history(incoming, task, drive_root=ctx.drive_root)
    [item] = task["metadata"][SCHEDULE_FIELD]
    assert words in item["content"] and "confirmed account in a place; source: chat 9 / event-9" in item["content"]
    ctx.task_metadata["owner_corpus"] = [{"source": PLACE_CONFIRMED, "content": words, "msg_id": "chat 9 / event-9"}]
    assert schedule_source_facts(ctx, [basis]) == [basis]  # a replay of the run's frozen words
    del ctx.task_metadata["owner_corpus"]
    ctx.task_metadata["presence"]["event"]["source_event_id"] = "event-10"  # not the event this turn received
    assert schedule_source_facts(ctx, [basis]) == [basis]


@pytest.mark.parametrize("room", ["main", "owner_telegram", "project"])
@pytest.mark.parametrize("cite_first", [True, False], ids=["cited", "uncited"])
def test_a_reminder_keeps_its_room_for_a_second_request_in_the_same_message(tmp_path, monkeypatch, room, cite_first):
    from ouroboros.projects_registry import create_project
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from supervisor import queue as schedules

    ctx = _owner_root(tmp_path, {})
    root = ctx.drive_root
    install = _own_install(monkeypatch, root)
    project = create_project(root, "reminders", name="Reminders") if room == "project" else {}
    chat = project.get("chat_id") or (729 if room == "owner_telegram" else 1)
    ctx.current_chat_id, ctx.project_id = chat, project.get("id", "")
    ctx.task_metadata["origin_message_ref"] = {"chat_id": chat, "client_message_id": "reminder-source"}
    audience = [str(chat), ctx.project_id]
    monkeypatch.setattr("supervisor.schedule_notes.owner_chat_id", lambda _root: 1)
    first, second = MESSAGE.split("\n")
    _initialize_owner_directives(ctx, [{"role": "user", "content": MESSAGE}])
    assert _handle_schedule_followup(ctx, notify=True, objective=first, owner_words=first if cite_first else None,
                                     cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [note] = schedules.list_scheduled_tasks(root)["tasks"]
    assert note["note_destination"] == audience
    assert note["task"]["metadata"]["owner_corpus"][0]["source_install_id"] == install
    elsewhere = _owner_root(tmp_path, {})
    elsewhere.current_chat_id = 830
    assert "reminder-source" not in _manage_schedules(elsewhere, action="get", schedule_id=note["id"])
    edited = _manage_schedules(ctx, action="update", schedule_id=note["id"], objective=second,
                                owner_words=second, reason="Switch to the May reminder.")
    assert json.loads(edited)["ok"] and "reminder-source" in edited and first not in edited
    same_room = _manage_schedules(ctx, action="get", schedule_id=note["id"])
    other_room = _manage_schedules(elsewhere, action="get", schedule_id=note["id"])
    assert "reminder-source" in same_room and first not in same_room and "reminder-source" not in other_room
    other_edit = _manage_schedules(elsewhere, action="update", schedule_id=note["id"], name="Garden reminder",
                                     reason="Rename the reminder.")
    assert json.loads(other_edit)["ok"] and "reminder-source" not in other_edit
    [stored] = schedules.list_scheduled_tasks(root)["tasks"]
    assert (stored["notification"]["text"], stored["note_destination"]) == (second, audience)
    [previous] = stored["prior_owner_corpus"]
    [current] = [row for row in stored["task"]["metadata"]["owner_corpus"] if "content" in row]
    assert previous["cited" if cite_first else "previous_objective"] == first
    assert (current["cited"], current["shared_source_index"]) == (second, 0)


def test_a_reminder_set_before_its_room_was_recorded_refuses_a_second_request():
    from supervisor.queue_schedules import ScheduleRefused
    from supervisor.schedule_lifecycle import _replace_assignment_words

    source = {"source": "initial_user", "chat_id": "1", "client_message_id": "reminders", "content": MESSAGE,
              "basis": "cited", "carried": True, "source_install_id": "install-1"}
    first, second = ({**source, "cited": line} for line in MESSAGE.split("\n"))
    for recorded in (["1", ""], None):
        current = {"kind": "notify", "task": {"metadata": {"owner_corpus": [first]}},
                   **({"note_destination": recorded} if recorded else {})}
        incoming = copy.deepcopy(current)
        if recorded:
            _replace_assignment_words(current, incoming, [], second)
            assert incoming["task"]["metadata"]["owner_corpus"][0]["shared_source_index"] == 0
        else:  # its room is not inferred now
            with pytest.raises(ScheduleRefused) as refused:
                _replace_assignment_words(current, incoming, [], second)
            assert refused.value.status == "owner_basis_destination_unverified"


@pytest.mark.parametrize("project,visible", [("proj-a", True), ("proj-b", False)])
def test_earlier_sources_answer_to_the_project_the_occurrence_resolved(tmp_path, monkeypatch, project, visible):
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import materialize_assignment_history

    first, second = MESSAGE.split("\n")
    source = {"source": "owner_mailbox", "chat_id": "7", "client_message_id": "event-7", "content": MESSAGE,
              "basis": "cited", "cited": first, "source_install_id": "install-1"}
    corpus = [{**source, "content": second, "cited": second, "shared_source_index": 0},
              {"source": PRIOR_ASSIGNMENT_SOURCE, "prior_index": 0, "destination": ["7", "proj-a"]}]
    record = _stored({"task": {"chat_id": 7, "project_id": "proj-a", "text": second, "metadata": {"owner_corpus": corpus}},
                      "prior_owner_corpus": [source]})
    _installed(monkeypatch)
    task = {"chat_id": 7, "project_id": project, "metadata": {"schedule_id": "s", "owner_corpus": copy.deepcopy(corpus)}}
    materialize_assignment_history(record, task, drive_root=tmp_path)
    [item] = task["metadata"][SCHEDULE_FIELD]
    assert (MESSAGE in item["content"]) is visible
    assert [row["content"] for row in task["metadata"].get("owner_corpus", [])] == ([second] if visible else [])


@pytest.mark.parametrize("project", ["proj-a", "proj-b"])
def test_an_occurrence_keeps_the_retired_answers_restrictions_only_in_its_original_audience(tmp_path, monkeypatch, project):
    from ouroboros.answer_facts import AFTER_ANSWER, late_quiz_input
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import materialize_assignment_history

    card = {"quiz_id": "q1", "state": "answered", "question": "Publish the draft?", "answered_index": 0, "options": ["Yes"]}
    withdrawal = {"source": AFTER_ANSWER, "content": "Keep the earlier report in draft.", "source_task_id": "asker",
                  "after_quiz": "q1", "msg_id": "row:7@2026-12-16T10:02:00Z#aaaaaaaaaaaa",
                  "ts": "2026-12-16T10:02:00Z", "row_sha256": "a" * 64}
    source = {**late_quiz_input({"task_id": "asker", "quiz_id": "q1"}, card, "owner_press"),
              "chat_id": "7", "client_message_id": "answer", "source_install_id": "install-1",
              AFTER_ANSWER: [withdrawal, {**withdrawal, "after_quiz": "another", "content": "Unrelated restriction."}]}
    corpus = [{"source": PRIOR_ASSIGNMENT_SOURCE, "prior_index": 0, "destination": ["7", "proj-a"]}]
    record = _stored({"task": {"chat_id": 7, "project_id": "proj-a", "text": "Find working examples",
                              "metadata": {"owner_corpus": corpus}}, "prior_owner_corpus": [source]})
    _installed(monkeypatch)
    task = {"chat_id": 7, "project_id": project, "metadata": {"schedule_id": "s", "owner_corpus": copy.deepcopy(corpus)}}
    materialize_assignment_history(record, task, drive_root=tmp_path)

    [item] = task["metadata"][SCHEDULE_FIELD]
    contents = item["content"]
    assert (withdrawal["content"] in contents) is (project == "proj-a")
    assert ("The earlier choice is not an assignment or permission" in contents) is (project == "proj-a")
    assert "Unrelated restriction." not in contents and not task["metadata"].get("owner_corpus")


@pytest.mark.parametrize("resolved", ["proj-a", "proj-b"])
def test_an_occurrence_reads_its_history_again_when_resolution_changes_its_project(tmp_path, monkeypatch, resolved):
    from supervisor import queue as schedules, queue_schedules, schedule_lifecycle, schedule_occurrence

    record = {"id": "s", "task": {"chat_id": 7, "project_id": "proj-a"}}
    reads = []
    monkeypatch.setattr(schedules, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue_schedules, "_task_from_schedule", lambda _record, task_id: {
        "id": task_id, "chat_id": 7, "project_id": "proj-a", "metadata": {"schedule_id": "s"}})
    monkeypatch.setattr(schedule_occurrence, "resolve_resource",
                        lambda task, _record: (task.update(project_id=resolved), (None, None))[1])
    monkeypatch.setattr(schedule_lifecycle, "materialize_assignment_history",
                        lambda again, task, drive_root: reads.append((again, task["project_id"], drive_root)))
    prepared = schedule_occurrence._prepare({"record": record, "schedule_id": "s",
                                             "occurrence": {"task_id": "occurrence-1", "token": "t"}})
    assert prepared["task"]["project_id"] == resolved and prepared["hold"] is None
    assert reads == ([(record, "proj-b", tmp_path)] if resolved == "proj-b" else [])


@pytest.mark.parametrize("text,quoted", [
    ("Draft the orchard report.", "Draft the orchard report."),
    ("Draft the orchard report again. Draft the orchard report.", "Draft the orchard report"),
    ("Draft the **orchard** report.", "Draft the orchard report."),
])
def test_replacement_validator_refuses_non_distinct_passages(text, quoted):
    from supervisor.queue_schedules import ScheduleRefused
    from supervisor.schedule_lifecycle import _replace_assignment_words

    old = {"source": "initial_user", "chat_id": "1", "client_message_id": "report",
           "source_install_id": "install-1", "content": text, "basis": "cited", "cited": quoted}
    record = {"task": {"chat_id": 1, "metadata": {"owner_corpus": [old]}}}
    before = copy.deepcopy(record)
    with pytest.raises(ScheduleRefused) as refused:
        _replace_assignment_words(record, copy.deepcopy(record), [], {**old, "cited": text})
    assert refused.value.status == "owner_basis_not_separate"
    assert record == before


def test_replacement_validator_refuses_an_unidentified_earlier_citation():
    from supervisor.queue_schedules import ScheduleRefused
    from supervisor.schedule_lifecycle import _replace_assignment_words

    first, second = MESSAGE.split("\n")
    previous = {"source": "initial_user", "content": MESSAGE, "basis": "cited", "cited": first,
                "source_install_id": "install-1"}  # no recorded message identity
    basis = {**previous, "chat_id": "1", "client_message_id": "report", "cited": second}
    record = {"task": {"chat_id": 1, "text": first, "metadata": {"owner_corpus": [previous]}}}
    incoming = {"task": {"chat_id": 1, "text": second, "metadata": {}}}
    before = copy.deepcopy((record, incoming, basis))
    with pytest.raises(ScheduleRefused) as refused:
        _replace_assignment_words(record, incoming, [], basis)
    assert refused.value.status == "owner_basis_unidentified"
    assert (record, incoming, basis) == before


def test_uncited_assignment_needs_a_distinguishable_earlier_objective():
    from supervisor.queue_schedules import ScheduleRefused
    from supervisor.schedule_lifecycle import _replace_assignment_words

    first, second = MESSAGE.split("\n")
    source = {"source": "initial_user", "chat_id": "1", "client_message_id": "report",
              "source_install_id": "install-1", "content": MESSAGE}
    current = _stored({"task": {"chat_id": 1, "text": "A paraphrase of April", "metadata": {"owner_corpus": [source]}}})
    incoming = copy.deepcopy(current)
    before = copy.deepcopy(incoming)
    with pytest.raises(ScheduleRefused) as refused:
        _replace_assignment_words(current, incoming, [source], {**source, "basis": "cited", "cited": second})
    assert refused.value.status == "owner_basis_not_separate"
    assert "Create a separate schedule" in str(refused.value)
    assert incoming == current == before

    # A later edit may not present the original assignment as a different request from that same source.
    current["task"]["text"] = first
    _stored(current)
    incoming["task"]["text"] = second
    _replace_assignment_words(current, incoming, [source], {**source, "basis": "cited", "cited": second})
    later = copy.deepcopy(incoming)
    with pytest.raises(ScheduleRefused) as refused:
        _replace_assignment_words(incoming, later, [source], {**source, "basis": "cited", "cited": first})
    assert refused.value.status == "owner_basis_not_separate"
    assert later == incoming


def test_uncited_objective_is_kept_through_an_intermediate_context_edit():
    from supervisor.schedule_lifecycle import _replace_assignment_words

    first, second = MESSAGE.split("\n")
    source = {"source": "initial_user", "chat_id": "1", "client_message_id": "orchard-report",
              "source_install_id": "install-1", "content": MESSAGE}
    current = _stored({"task": {"chat_id": 1, "text": first, "metadata": {"owner_corpus": [source]}}})
    edited = copy.deepcopy(current)
    edited["task"]["context"] = "Use the usual report template."
    _replace_assignment_words(current, edited, [], None)
    assert edited["prior_owner_corpus"][0]["previous_objective"] == first
    later = copy.deepcopy(edited)
    later["task"]["text"] = second
    _replace_assignment_words(edited, later, [], {**source, "basis": "cited", "cited": second})
    [active, history] = later["task"]["metadata"]["owner_corpus"]
    assert active["content"] == second and history.get("condition") is not True
    assert current["task"]["metadata"]["owner_corpus"] == [source]


def test_archived_recorded_choice_cannot_be_reused_but_a_distinct_choice_can():
    from supervisor.queue_schedules import ScheduleRefused
    from supervisor.schedule_lifecycle import _replace_assignment_words

    label = "Draft the orchard report."
    source = {"source": "owner_press", "chat_id": "1", "client_message_id": "orchard-choice",
              "source_install_id": "install-1", "content": "1. " + label}
    current = {"task": {"chat_id": 1, "text": label, "metadata": {"owner_corpus": [source]}}}
    edited = copy.deepcopy(current)
    _replace_assignment_words(current, edited, [], None)
    later = copy.deepcopy(edited)
    basis = {**source, "basis": "cited", "cited": label}
    with pytest.raises(ScheduleRefused) as refused:
        _replace_assignment_words(edited, later, [], basis)
    assert refused.value.status == "owner_basis_not_separate"
    assert later == edited
    new_choice = {**basis, "client_message_id": "later-choice"}
    _replace_assignment_words(edited, later, [], new_choice)
    assert later["task"]["metadata"]["owner_corpus"][0] == new_choice


def test_agent_schedule_get_and_edit_show_only_the_recipients_excerpt(tmp_path, monkeypatch):
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import queue as schedules

    ctx = _owner_root(tmp_path, {})
    ctx.current_chat_id = 1
    install = _own_install(monkeypatch, ctx.drive_root)
    first, second = MESSAGE.split("\n")
    scope_marker = {"source": PRIOR_ASSIGNMENT_SOURCE, "prior_index": 0, "destination": ["1", ""]}
    original = {"source": "initial_user", "chat_id": "1", "client_message_id": "orchard-source-id",
                "content": MESSAGE, "basis": "cited", "cited": first, "source_install_id": install}
    excerpt = {**original, "content": second, "cited": second, "shared_source_index": 0}
    row = _stored({"id": "orchard", "trigger": {"type": "cron", "expr": "0 9 * * 1"},
                   "task": {"chat_id": 1, "text": "Do the current report.",
                            "metadata": {"owner_corpus": [excerpt, scope_marker]}}, "prior_owner_corpus": [original]})
    state = {"tasks": [row]}
    monkeypatch.setattr(schedules, "load_schedule_store", lambda *_: copy.deepcopy(state))
    monkeypatch.setattr(schedules, "patch_scheduled_task", lambda *_a, **_kw: {
        **copy.deepcopy(row), "status": "updated", "audit": "recorded", "reconsidered_claim": False,
        "changed_fields": ["name"], "name": "Renamed report", "author_changed": False})

    def agent_views():
        return [_manage_schedules(ctx, action="get", schedule_id="orchard"),
                _manage_schedules(ctx, action="update", schedule_id="orchard", name="Renamed report", reason="Rename")]

    for reply in agent_views():
        assert json.loads(reply)["ok"] and second in reply and "orchard-source-id" in reply and first not in reply
    row["task"]["chat_id"] = ctx.current_chat_id = 729  # destination-only change keeps original storage
    for reply in agent_views():
        assert json.loads(reply)["ok"] and "Do the current report." in reply
        assert second not in reply and "orchard-source-id" not in reply

    from supervisor.queue_schedules import schedule_activity_projection

    owner = schedule_activity_projection(state)["tasks"][0]
    assert second in json.dumps(owner) and "orchard-source-id" in json.dumps(owner)
    assert not {"prior_owner_corpus", "owner_corpus_text"} & owner.keys()
    assert row["prior_owner_corpus"] == [original] and row["task"]["metadata"]["owner_corpus"][0] == excerpt


@pytest.mark.parametrize("known", [True, False])
def test_separate_earlier_instruction_still_governs_in_its_verified_audience(tmp_path, monkeypatch, known):
    from ouroboros.owner_words import SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import _replace_assignment_words, materialize_assignment_history

    install = _installed(monkeypatch)
    text = "Keep draft reports in this project."
    condition = {"source": "owner_mailbox", "chat_id": "7", "client_message_id": "draft-rule",
                 "content": text, **({"source_install_id": install} if known else {})}
    record = _stored({"task": {"chat_id": 7, "project_id": "orchard", "text": "Draft the April report.",
                               "metadata": {"owner_corpus": [condition]}}})
    edited = copy.deepcopy(record)
    edited["task"]["text"] = "Draft the May report."
    _replace_assignment_words(record, edited, [{**condition, "source_install_id": install}], None)
    assert edited["prior_owner_corpus"] == [condition]  # the editor did not complete the old snapshot
    task = {"chat_id": 7, "project_id": "orchard", "metadata": {"schedule_id": "weekly"}}
    materialize_assignment_history(edited, task, drive_root=tmp_path)
    [earlier] = task["metadata"][SCHEDULE_FIELD]
    if known:
        assert text in earlier["content"] and "still governs where applicable" in earlier["content"]
        assert "not a new assignment or new permission" in earlier["content"]
    else:
        assert text not in earlier["content"] and "applicable limits still stand" in earlier["content"]
    assert "owner_corpus" not in task["metadata"]


@pytest.mark.parametrize("forwarded", [True, False], ids=["forwarded", "typed"])
def test_a_forward_among_an_edited_schedules_sources_is_kept_for_context_and_governs_nothing(tmp_path, monkeypatch, forwarded):
    """(#6637) Another writer's rule the owner forwarded is no standing condition of theirs; typed by them, it still governs."""
    from ouroboros.owner_words import SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import _replace_assignment_words, materialize_assignment_history

    rule = "Keep draft reports in this project."
    kind, text, said, note = (
        "owner_forward", f'[Forwarded by my human; not my human\'s words; reported text origin: "Vera"; its text is the next line]\n{rule}',
        "message the owner forwarded, whose first line says whose words follow",
        "It is kept for context: it sets no request, condition or consent of the owner's.") if forwarded else (
        "owner_mailbox", rule, "owner message", "The separate instruction still governs where applicable in its original scope, "
        "unless superseded. It is not a new assignment or new permission for the current text.")
    source = {"source": kind, "chat_id": "7", "client_message_id": "draft-rule", "content": text,
              "source_install_id": _installed(monkeypatch)}
    record = _stored({"task": {"chat_id": 7, "project_id": "orchard", "text": "Draft the April report.",
                               "metadata": {"owner_corpus": [source]}}})
    edited = copy.deepcopy(record)
    edited["task"]["text"] = "Draft the May report."
    _replace_assignment_words(record, edited, [source], None)
    task = {"chat_id": 7, "project_id": "orchard", "metadata": {"schedule_id": "weekly"}}
    materialize_assignment_history(edited, task, drive_root=tmp_path)
    [earlier] = task["metadata"][SCHEDULE_FIELD]
    assert earlier["content"].startswith(f"Earlier {said}; source: ") and earlier["content"].endswith(f". {note}\n{text}")


def test_exact_held_reply_supplies_descriptions_without_adding_them_to_the_active_excerpt(tmp_path, monkeypatch):
    from ouroboros.owner_held_state import REPLY_RECEIPT, owner_row_identity
    from ouroboros.owner_relay import owner_row_address
    from ouroboros.owner_words import SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import _replace_assignment_words, materialize_assignment_history, schedule_source_facts

    first, second = MESSAGE.split("\n")
    install = _installed(monkeypatch)
    monkeypatch.setattr("ouroboros.tool_access.canonical_data_root", lambda _ctx: tmp_path)
    held = {"direction": "in", "source": "web", "text": MESSAGE, "chat_id": 7,
            "ts": "2026-12-01T10:00:00+00:00", "client_message_id": "report",
            "attachments": [{"name": "orchard.pdf", "mime": "application/pdf", "upload": "held-file"}],
            "reply_to": {"address": "task:weekly", "work_task_id": "weekly"}, "_owner_source_root": str(tmp_path),
            "carried": {"went_to": "", "work_reply": True,
                        REPLY_RECEIPT: {"holder": "weekly", "destination": ["1", ""]}}}
    identity = owner_row_identity(held)
    address = owner_row_address(held)
    words = {"source": "owner_mailbox", "content": MESSAGE, "msg_id": address, "chat_id": "7",
             "client_message_id": "report", "row_sha256": identity["row_sha256"], "ts": identity["ts"]}
    ctx = SimpleNamespace(task_id="weekly", drive_root=tmp_path, task_metadata={}, _owner_directives=[words],
                          _held_owner_messages={address: held})
    ordinary = words.copy()
    [ordinary, old, fresh] = schedule_source_facts(ctx, [ordinary,
        {**words, "basis": "cited", "cited": first}, {**words, "basis": "cited", "cited": second}])
    assert old["attachments"] == [{"name": "orchard.pdf", "mime": "application/pdf"}]
    assert old["reply_to"]["address"] == "task:weekly"
    assert old["source_install_id"] == install
    record = {"task": {"chat_id": 1, "metadata": {"owner_corpus": [ordinary, old]}}}
    edited = copy.deepcopy(record)
    _replace_assignment_words(record, edited, [ordinary], fresh)
    assert edited["prior_owner_corpus"] == [old]
    task = {"chat_id": 1, "metadata": {"schedule_id": "weekly"}}
    materialize_assignment_history(edited, task, drive_root=tmp_path)
    [history] = task["metadata"][SCHEDULE_FIELD]
    assert all(piece in history["content"] for piece in (first, "orchard.pdf", "task:weekly"))
    assert "held-file" not in history["content"]
    [active] = task["metadata"]["owner_corpus"]
    assert active["content"] == second and not {"attachments", "reply_to", "addressed_reply", "source_install_id"} & active.keys()


def test_words_left_beside_a_schedules_door_text_are_no_longer_its_conditions(tmp_path, monkeypatch):
    from ouroboros.owner_words import SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import _replace_assignment_words, materialize_assignment_history

    install = _installed(monkeypatch)
    text = "Keep draft reports in this project."
    words = {"source": "owner_mailbox", "chat_id": "7", "client_message_id": "draft-rule", "content": text,
             "source_install_id": install}
    door, run = {"kind": "schedule_api", "at": "2026-10-02T09:00:00+00:00"}, {"kind": "task", "task_id": "t1"}
    mixed = {"objective_author": door, "context_author": {**run, "at": "2026-10-03T09:00:00+00:00"}}
    for authors, recorded, governs in (({"objective_author": door}, False, False), (mixed, False, False),
                                       (mixed, True, True), ({"objective_author": run}, False, False),
                                       ({"objective_author": run}, True, True)):
        record = {"task": {"chat_id": 7, "project_id": "orchard", "text": "Water the meadow.",
                           "metadata": {**authors, "owner_corpus": [words]}}}
        if recorded:  # the last edit's own record, never the time of one field
            _stored(record)
        edited = copy.deepcopy(record)
        edited["task"]["text"] = "Water the orchard."
        _replace_assignment_words(record, edited, [], None)
        task = {"chat_id": 7, "project_id": "orchard", "metadata": {"schedule_id": "weekly"}}
        materialize_assignment_history(edited, task, drive_root=tmp_path)
        [earlier] = task["metadata"][SCHEDULE_FIELD]
        assert text in earlier["content"] and "owner_corpus" not in task["metadata"]
        assert ("still governs where applicable" in earlier["content"]) is governs
        assert ("earlier consent does not authorize the current text" in earlier["content"]) is not governs


def test_an_old_row_edited_at_the_schedules_door_reads_its_earlier_words_as_history(tmp_path, monkeypatch):
    """The first ordinary read of a row the Schedules door edited before replacements retired words: the words it kept
    are read as the next replacement keeps them, in their own audience. The stored row does not change."""
    from ouroboros.owner_words import SCHEDULE_FIELD
    from supervisor import queue as schedules

    install = _own_install(monkeypatch, tmp_path)
    words = {"source": "owner_mailbox", "chat_id": "1", "client_message_id": "draft-request",
             "content": "Prepare a draft. Keep it in this room.", "source_install_id": install}
    door, run = {"kind": "schedule_api", "at": "2026-10-02T09:00:00+00:00"}, {"kind": "task", "task_id": "drafter"}
    rewritten = {**run, "at": "2026-10-01T09:00:00+00:00"}  # an edit that joined its words to the registered ones
    for author, recorded, current in ((door, False, False), (rewritten, False, False), (rewritten, True, True),
                                      (run, False, False), (run, True, True)):
        authors = {"objective_author": author}
        record = {"id": "draft", "name": "Draft", "source": "owner", "writer_kind": "owner",
                  "task": {"type": "task", "text": "Подготовить черновик отчёта к пятнице.", "chat_id": 1,
                           "metadata": {**authors, "owner_corpus": [words]}}}
        if recorded:
            _stored(record)
        stored = copy.deepcopy(record)
        for audience in (None, (["1", ""], install)):  # owner editor and same-recipient agent definition
            [shown] = schedules.schedule_activity_projection({"tasks": [record]}, agent_audience=audience)["tasks"]
            metadata = shown["task"]["metadata"]
            assert "owner_corpus_text" not in shown
            assert [row["content"] for row in metadata.get("owner_corpus", [])] == ([words["content"]] if current else [])
            assert metadata["objective_author"] == authors["objective_author"]
        fired = schedules._task_from_schedule(record)["metadata"]
        assert record == stored
        if current:  # the words came with the present text: they stay its owner words, as before
            assert [row["content"] for row in fired["owner_corpus"]] == [words["content"]]
            assert SCHEDULE_FIELD not in fired
        else:
            [earlier] = fired[SCHEDULE_FIELD]
            assert "owner_corpus" not in fired and words["content"] in earlier["content"]
            assert "source: chat 1 / draft-request." in earlier["content"]
            assert "Keep its applicable conditions" in earlier["content"]
            assert "earlier consent does not authorize the current text" in earlier["content"]
            moved = copy.deepcopy(record)
            moved["task"].update(chat_id=7, project_id="orchard")
            other = schedules._task_from_schedule(moved)["metadata"]
            [notice] = other[SCHEDULE_FIELD]
            assert "outside this view" in notice["content"] and words["content"] not in notice["content"]
            assert "draft-request" not in str(other) and "owner_corpus" not in other
            assert record == stored


def test_words_belong_to_a_definitions_text_only_by_a_recorded_fact():
    from ouroboros.schedule_contract import words_came_with_text

    run, at = {"kind": "task", "task_id": "drafter"}, {"at": "2026-10-03T09:00:00+00:00"}
    said = {"source": "owner_mailbox", "content": "Keep the meadow report short.", "ts": "2026-10-01T08:00:00+00:00"}

    def row(word=said, **authors):
        return {"created_at": "2026-10-01T09:00:00+00:00",
                "task": {"text": "Draft the meadow report.", "context": "Use the April template.",
                         "metadata": {**authors, "owner_corpus": [word]}}}

    no_context = row(objective_author=run)
    no_context["task"].pop("context")
    for mixed in (no_context, {"task": copy.deepcopy(no_context["task"])}, row(objective_author=run, context_author=run),
                  row(), row(objective_author=run), row(objective_author=run, context_author={**run, **at}),
                  row(objective_author={"kind": "schedule_api", **at}, context_author=run),
                  row({**said, "ts": at["at"]}, objective_author=run, context_author=run)):
        assert not words_came_with_text(mixed)
        assert words_came_with_text(_stored(mixed))
        mixed["task"]["context"] = "Use the May template."
        assert not words_came_with_text(mixed), "the writer's record names that text alone"


def test_a_rephrased_reminder_keeps_its_known_source_and_shows_only_its_text(tmp_path, monkeypatch):
    from ouroboros.tools.followup import _handle_schedule_followup
    from supervisor import queue as schedules

    ctx = _owner_root(tmp_path, {})
    install = _own_install(monkeypatch, ctx.drive_root)
    ctx.current_chat_id, ctx.project_id = 1, ""
    ctx.task_metadata["origin_message_ref"] = {"chat_id": 1, "client_message_id": "meadow-source"}
    monkeypatch.setattr("supervisor.schedule_notes.owner_chat_id", lambda _root: 1)
    _initialize_owner_directives(ctx, [{"role": "user", "content": MESSAGE}])
    reminder = "The meadow report is due today."
    assert _handle_schedule_followup(ctx, notify=True, objective=reminder,
                                     cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [note] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    [source] = note["task"]["metadata"]["owner_corpus"]
    assert (source["content"], source["source_install_id"]) == (MESSAGE, install)
    assert (note["notification"]["text"], note["note_destination"]) == (reminder, ["1", ""])


def test_a_request_from_a_second_message_replaces_one_cited_from_the_first():
    from ouroboros.schedule_contract import assignment_excerpt
    from supervisor.queue_schedules import ScheduleRefused
    from supervisor.schedule_lifecycle import _replace_assignment_words

    orchard, meadow = MESSAGE.split("\n")
    first = {"source": "initial_user", "chat_id": "1", "client_message_id": "orchard", "content": orchard,
             "basis": "cited", "cited": orchard, "carried": True, "source_install_id": "install-1"}
    visible = {"source": "owner_mailbox", "chat_id": "1", "client_message_id": "meadow", "content": meadow,
               "source_install_id": "install-1"}
    basis = {**visible, "basis": "cited", "cited": "draft the meadow report instead", "carried": True}
    for room in (1, 7):  # the second message was said in room 1: only that recipient keeps the proof of its audience
        current = _stored({"task": {"chat_id": room, "text": "Prepare the orchard draft.",
                                    "metadata": {"owner_corpus": [first, visible]}}}, 0)
        incoming = copy.deepcopy(current)
        incoming["task"]["text"] = "Prepare the meadow draft."
        if room != 1:
            with pytest.raises(ScheduleRefused) as refused:
                _replace_assignment_words(current, incoming, [visible], basis)
            assert refused.value.status == "owner_basis_destination_unverified"
            continue
        _replace_assignment_words(current, incoming, [visible], basis)
        [active, *marks] = incoming["task"]["metadata"]["owner_corpus"]
        assert active == assignment_excerpt(basis, 1) and incoming["prior_owner_corpus"] == [first, visible]
        assert [mark.get("condition") is True for mark in marks] == [False, True]


def test_a_request_in_another_message_stays_separate_after_a_context_edit():
    """The orchard report was cited from its own message. Requests in other messages, held then or read with a later
    context edit, stay separate, until a run writes an objective that may have come from any of them."""
    from supervisor.queue_schedules import ScheduleRefused
    from supervisor.schedule_lifecycle import _replace_assignment_words

    def message(name, text):
        return {"source": "owner_mailbox", "chat_id": "1", "client_message_id": name, "content": text,
                "source_install_id": "install-1"}

    orchard = message("orchard", "Draft the orchard report.")
    meadow = message("meadow", "From May, draft the meadow report.")
    pond = message("pond", "Use the short template. In June, draft the pond report.")
    cited = {**orchard, "basis": "cited", "cited": orchard["content"], "carried": True}
    registered = _stored({"task": {"chat_id": 1, "text": "Draft the orchard report.",
                                   "metadata": {"owner_corpus": [orchard, meadow, cited]}}}, 0)
    edited = copy.deepcopy(registered)
    edited["task"]["context"] = "Use the short template."
    _replace_assignment_words(registered, edited, [orchard, meadow, pond], None)
    rewritten = copy.deepcopy(edited)
    rewritten["task"]["text"] = "Draft a garden report."
    _replace_assignment_words(edited, rewritten, [], None)
    # Registered by a run that cited nothing itself: the citation it carried was given for other work.
    carried = _stored({"task": {"chat_id": 1, "text": "Check the reports.", "metadata": {"owner_corpus": [cited, meadow]}}})
    for request, passage in ((meadow, "draft the meadow report"), (pond, "draft the pond report")):
        basis = {**request, "basis": "cited", "cited": passage, "carried": True}
        later = copy.deepcopy(edited)
        _replace_assignment_words(edited, later, [], basis)
        [active] = [row for row in later["task"]["metadata"]["owner_corpus"] if "content" in row]
        assert active["content"] == passage
        assert later["prior_owner_corpus"][active["shared_source_index"]]["content"] == request["content"]
        for uncertain in (rewritten, *([carried] if request is meadow else [])):
            with pytest.raises(ScheduleRefused) as refused:
                _replace_assignment_words(uncertain, copy.deepcopy(uncertain), [], basis)
            assert refused.value.status == "owner_basis_not_separate"


@pytest.mark.parametrize("project,recorded,visible", [("orchard", True, True), ("meadow", True, False),
                                                      ("orchard", False, False)])
def test_a_parents_schedule_text_stays_a_condition_for_its_recipient(tmp_path, monkeypatch, project, recorded, visible):
    from ouroboros.owner_words import SCHEDULE_FIELD
    from supervisor.schedule_lifecycle import _replace_assignment_words, materialize_assignment_history

    install = _installed(monkeypatch)
    rule = {"source": "schedule_text", "content": "Only draft; never publish.", "schedule_id": "parent-weekly",
            "field": "context", "supplier": "schedule_api", "supplied_at": "2026-11-01T09:00:00+00:00",
            "source_install_id": install, **({"source_recipient": ["7", "orchard"]} if recorded else {})}  # not who holds it
    record = _stored({"task": {"chat_id": 7, "project_id": "orchard", "text": "Draft the orchard report.",
                               "metadata": {"owner_corpus": [rule]}}})
    edited = copy.deepcopy(record)
    edited["task"]["text"] = "Draft the meadow report."
    _replace_assignment_words(record, edited, [], None)
    task = {"chat_id": 7, "project_id": project, "metadata": {"schedule_id": "follow-up"}}
    materialize_assignment_history(edited, task, drive_root=tmp_path)
    [earlier] = task["metadata"][SCHEDULE_FIELD]
    assert (rule["content"] in earlier["content"]) is visible
    if visible:
        assert ("schedule text supplied by schedule_api, not owner words; source: schedule parent-weekly context"
                in earlier["content"])
        assert "still governs where applicable" in earlier["content"] and earlier["supplied_at"] == rule["supplied_at"]


def test_a_runs_own_schedule_text_records_the_installation_that_held_it(tmp_path, monkeypatch):
    from ouroboros.owner_words import schedule_items
    from supervisor.schedule_lifecycle import schedule_source_facts

    ctx = _owner_root(tmp_path, {})
    install = _own_install(monkeypatch, ctx.drive_root)
    held = {"source": "schedule_text", "content": "Only draft; never publish.", "schedule_id": "parent-weekly",
            "field": "context", "supplier": "schedule_api"}
    ctx._owner_directives = [*(getattr(ctx, "_owner_directives", None) or []), dict(held)]
    [item] = schedule_items(ctx)
    other = {**item, "content": "Publish on Fridays."}
    assert schedule_source_facts(ctx, [item, other]) == [{**item, "source_install_id": install}, other]


def test_a_follow_up_keeps_the_recipient_its_sources_were_given_to(tmp_path, monkeypatch):
    """A run of a replaced schedule plans its own follow-up in the same room. The passage and the schedule text it was
    given keep that room as their recipient: read there before and after the follow-up's own replacement, and retained
    out of view when the definition is made for another recipient."""
    from ouroboros.owner_words import SCHEDULE_FIELD
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from supervisor import queue as schedules
    from supervisor.schedule_lifecycle import materialize_assignment_history

    ctx = _owner_root(tmp_path, {"origin_message_ref": {"chat_id": 1, "client_message_id": "reports"}})
    install = _own_install(monkeypatch, ctx.drive_root)
    ctx.current_chat_id = 1
    (orchard, meadow), report = MESSAGE.split("\n"), "Prepare the May report."
    _initialize_owner_directives(ctx, [{"role": "user", "content": MESSAGE}])
    assert _handle_schedule_followup(ctx, relation="independent", objective=orchard, owner_words=orchard,
                                     cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [weekly] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    assert json.loads(_manage_schedules(ctx, action="update", schedule_id=weekly["id"], objective=report,
                                        owner_words=meadow, reason="Switch to the May report."))["ok"]
    [weekly] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    fired = schedules._task_from_schedule(weekly)
    ctx.task_metadata, ctx.task_id, ctx._owner_directives = fired["metadata"], "meadow-run", []
    ctx.task_contract = fired["task_contract"]
    _initialize_owner_directives(ctx, [{"role": "user", "content": fired["text"]}])
    assert _handle_schedule_followup(ctx, relation="independent", objective="Check that the report was filed.",
                                     run_at="2030-01-01T00:00:00+00:00").startswith("FOLLOWUP_SCHEDULED")

    def follow_up():
        return next(row for row in schedules.list_scheduled_tasks(ctx.drive_root)["tasks"] if row["id"] != weekly["id"])

    registered = follow_up()
    given = registered["task"]["metadata"]["owner_corpus"]
    assert [(row["source"], row["content"]) for row in given] == [("initial_user", meadow), ("schedule_text", report)]
    assert all((row["source_recipient"], row["source_install_id"]) == (["1", ""], install) for row in given)
    assert registered["owner_corpus_text"]["uncited"] == 2  # the carried citation was for the weekly report
    before = schedules._task_from_schedule(registered)["metadata"]
    assert [row["content"] for row in before["owner_corpus"]] == [meadow, report] and SCHEDULE_FIELD not in before
    assert json.loads(_manage_schedules(ctx, action="update", schedule_id=registered["id"],
                                        objective="List the garden tools.", reason="Replace the check."))["ok"]
    replaced = follow_up()
    after = schedules._task_from_schedule(replaced)["metadata"]
    [passage, text] = [item["content"] for item in after[SCHEDULE_FIELD]]
    assert "owner_corpus" not in after and meadow in passage and report in text
    assert "earlier consent does not authorize the current text" in passage and "still governs where applicable" in text

    for definition, fields in ((registered, ["carried"]), (replaced, ["0", "1"])):
        moved = copy.deepcopy(definition)
        moved["task"].update(chat_id=7, project_id="garden")
        task = {"chat_id": 7, "project_id": "garden", "metadata": {"schedule_id": moved["id"]}}
        materialize_assignment_history(moved, task, drive_root=ctx.drive_root)
        items = task["metadata"][SCHEDULE_FIELD]
        assert [item["field"].partition(":")[2] for item in items] == fields
        assert all("applicable limits still stand" in item["content"] and not any(
            words in item["content"] for words in (meadow, report)) for item in items)
        assert "owner_corpus" not in task["metadata"]


@pytest.mark.parametrize("destination,install,visible", [
    (["7", "garden"], "install-1", True), (["7", "orchard"], "install-1", False),
    (["7", "garden"], "install-2", False), (None, "install-1", False)])
def test_a_recorded_recipient_limits_a_carried_source_wherever_it_is_stored(destination, install, visible):
    from ouroboros.schedule_contract import assignment_source_in_scope

    words = {"source": "owner_mailbox", "chat_id": "7", "client_message_id": "garden-plan", "content": "List the tools."}
    given = {**words, "source_install_id": "install-1", "source_recipient": ["7", "garden"]}
    assert assignment_source_in_scope(given, {}, destination, install) is visible
    assert assignment_source_in_scope(words, {}, destination, install) is True  # the words of a run that was given no limit


@pytest.mark.parametrize("admission", ["frozen", "proves", "foreign", "absent"])
def test_a_run_admitted_before_the_update_keeps_its_condition_for_the_recipient_its_receipt_proves(
        tmp_path, monkeypatch, admission):
    """A run admitted before its recipient was frozen (``schedule_place``) plans a follow-up. The parent's
    condition it carries keeps the recipient that run's own admission receipt froze, read only then: shown with its
    source in that room before and after the follow-up's replacement. Where no receipt of that very occurrence
    proves one, every recipient reads only that its limits stand. A recipient frozen at admission needs no read."""
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
    from supervisor import queue as schedules
    from supervisor import schedule_occurrence as occurrences
    from supervisor.schedule_lifecycle import materialize_assignment_history
    from supervisor.schedule_view import schedule_display_definition

    ctx = _owner_root(tmp_path)
    install = _own_install(monkeypatch, ctx.drive_root)
    monkeypatch.setattr("supervisor.worker_chat_lane._broadcast_task_named", lambda frame: None)
    ctx.current_chat_id, rule = 1, "Leave each draft in this project; never publish it."  # a fictional condition
    _record_owner_directive(ctx, source="owner_mailbox", content="Draft the orchard report weekly.", msg_id="orchard")
    assert _handle_schedule_followup(ctx, relation="independent", objective="Draft the orchard report.", context=rule,
                                     cron="0 9 * * 1").startswith("FOLLOWUP_SCHEDULED")
    [weekly] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    fired = json.loads(json.dumps(schedules._task_from_schedule(weekly, task_id="legacy-run")))
    if admission != "frozen":  # admitted before the update: neither its recipient nor scoped excerpts were frozen
        for key in ("schedule_place", "schedule_excerpt_refs"):
            fired["metadata"].pop(key, None)
    fired["metadata"]["schedule_occurrence"] = {"schedule_id": weekly["id"], "token": "tok"}
    if admission in ("proves", "foreign"):  # the scheduler's standard receipt: of this occurrence, or of another one
        token = "tok" if admission == "proves" else "another"
        assert occurrences._write_receipt({"task": fired, "schedule_id": weekly["id"], "occurrence": {"token": token}},
                                          weekly)
    if admission == "frozen":
        monkeypatch.setattr("ouroboros.schedule_continuation.admitted_recipient",
                            lambda *args: pytest.fail("a recipient frozen at admission needs no read"))
    else:
        write_task_result(ctx.drive_root, "legacy-run", STATUS_RUNNING, metadata=fired["metadata"], chat_id=1)
    ctx.task_metadata, ctx.task_id, ctx._owner_directives = fired["metadata"], "legacy-run", []
    ctx.task_contract = fired["task_contract"]
    _initialize_owner_directives(ctx, [{"role": "user", "content": fired["text"]}])
    assert _handle_schedule_followup(ctx, relation="independent", objective="Check that the draft was filed.",
                                     run_at="2030-01-01T00:00:00+00:00").startswith("FOLLOWUP_SCHEDULED")

    def follow_up():
        return next(row for row in schedules.list_scheduled_tasks(ctx.drive_root)["tasks"] if row["id"] != weekly["id"])

    registered, proved = follow_up(), admission in ("frozen", "proves")
    given = [row for row in registered["task"]["metadata"]["owner_corpus"] if row["source"] == "schedule_text"]
    assert rule in [row["content"] for row in given]
    assert all((row["source_recipient"], row["source_install_id"]) == (["1", ""] if proved else None, install)
               for row in given)
    for recipient, visible in ((["1", ""], proved), (["7", "garden"], False)):  # an agent's get and edit
        shown = json.dumps(schedule_display_definition(registered, agent_audience=(recipient, install)))
        assert (rule in shown) is visible and "source_recipient" not in shown
    assert json.loads(_manage_schedules(ctx, action="update", schedule_id=registered["id"],
                                        objective="List the garden tools.", reason="Replace the check."))["ok"]
    replaced = follow_up()
    for definition in (registered, replaced):
        for chat, project in ((1, ""), (7, "garden")):
            moved = copy.deepcopy(definition)
            moved["task"].update(chat_id=chat, project_id=project)
            task = {"chat_id": chat, "project_id": project, "metadata": {"schedule_id": moved["id"]}}
            materialize_assignment_history(moved, task, drive_root=ctx.drive_root)
            read, shown = json.dumps(task["metadata"]), proved and chat == 1
            assert (rule in read) is shown and (weekly["id"] in read) is shown  # the text and its source
            if shown and definition is replaced:
                assert "still governs where applicable" in read
            if not shown:
                assert "applicable limits still stand" in read


def test_a_bare_citation_merged_before_its_enriched_copy_keeps_the_answers_restriction():
    """A schedule edit cites a deferred press (the bare basis) and also carries its enriched corpus copy. Dedup by
    identity must keep that answer's waiting-period withdrawal on the survivor in either merge order, and never move
    it onto a different press (the next occurrence would otherwise release the exact send unread)."""
    from ouroboros.answer_facts import AFTER_ANSWER
    from ouroboros.owner_words import OWNER_PRESS

    def restriction(quiz, digest):
        return {"source": AFTER_ANSWER, "content": "Don't send the draft.", "ts": "2026-12-16T08:05:00Z",
                "msg_id": f"row:1@2026-12-16T08:05:00Z#{digest[:12]}", "after_quiz": quiz,
                "source_task_id": "asker", "row_sha256": digest}

    reply = {"address": "quiz q1 of task asker", "author": "Ouroboros, task asker", "text": "Send the draft?"}
    bare = {"source": OWNER_PRESS, "content": "1. Send", "msg_id": "quiz_answer:asker:q1", "source_task_id": "asker",
            "quiz_id": "q1", "reply_to": dict(reply), "basis": "cited", "cited": "Send", "carried": True}
    enriched = {"source": OWNER_PRESS, "content": "1. Send", "msg_id": "quiz_answer:asker:q1", "source_task_id": "asker",
                "quiz_id": "q1", "reply_to": dict(reply), AFTER_ANSWER: [restriction("q1", "b" * 64)]}
    for kept, added in (([bare], [enriched]), ([enriched], [bare])):
        [row] = merged_corpus(kept, added)
        assert row[AFTER_ANSWER][0]["content"] == "Don't send the draft."
        assert row["basis"] == "cited" and row["cited"] == "Send"
    other = {"source": OWNER_PRESS, "content": "1. Hold", "msg_id": "quiz_answer:asker:q2", "source_task_id": "asker",
             "quiz_id": "q2", "reply_to": {"address": "quiz q2 of task asker", "text": "Hold?"}}
    rows = merged_corpus([bare], [enriched, other])
    assert len(rows) == 2
    assert rows[0][AFTER_ANSWER][0]["after_quiz"] == "q1" and AFTER_ANSWER not in rows[1]


@pytest.mark.parametrize("answer_text,source,label", [("1. Send", "owner_press", "Send"),
                                                       ("Send after dusk.", "owner_quiz_answer", "Send after dusk."),
                                                       ("Send after dusk.", "initial_user", "Send after dusk.")],
                         ids=["pressed-label", "typed-answer", "typed-opening"])
def test_drafted_root_reciting_answer_into_schedule_keeps_only_its_limit(tmp_path, answer_text, source, label):
    from ouroboros.answer_facts import AFTER_ANSWER, ANSWER_ACCEPTED_AT, answered_card_reply, late_quiz_input
    from ouroboros.owner_words import cited_owner_basis
    from ouroboros.tools.control_routing import _attach_drafted_objective
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import queue as schedules

    ctx, record = _scheduled(tmp_path)
    opening = {"chat_id": 1, "client_message_id": "quiz_late_answer:asker:q1"}
    card = {"quiz_id": "q1", "state": "answered", "answered_after_terminal": True, "question": "Send the draft?",
            "answered_at": "2026-12-16T08:03:00Z",
            "options": ["Send"], **({"answered_index": 0} if source == "owner_press" else {"comment": answer_text})}
    late = {"task_id": "asker", "quiz_id": "q1", "answer_snapshot": {"task_id": "asker", "quiz": card}}
    ctx.task_metadata = {"origin_message_ref": opening, "late_answer": {**late, AFTER_ANSWER: [
        {"chat_id": 1, "ts": "2026-12-16T08:05:00Z", "row_sha256": "b" * 64, "text": "Don't send the draft."}]}}
    answer = {**late_quiz_input(late, card, source), "msg_id": opening["client_message_id"],
              "ts": "2026-12-16T08:04:00Z"}
    assert answer["source"] == source and answer["content"] == answer_text
    another = {**answer, "quiz_id": "q2", "msg_id": "quiz_answer:asker:q2", "content": "No other copies.",
               "source": "owner_quiz_answer" if source == "initial_user" else source,
               "reply_to": answered_card_reply({**card, "quiz_id": "q2"}, "asker")}
    ctx._owner_directives = [answer, another]
    draft = {}
    basis, error = cited_owner_basis(ctx, label)
    assert not error and basis
    assert basis[ANSWER_ACCEPTED_AT] == card["answered_at"]
    _attach_drafted_objective(ctx, draft, owner_basis=basis)
    # In the new root, the quote's restrictions are held by value, not in its active corpus row's own fields.
    ctx.task_metadata = {"objective_author": draft["objective_author"], "owner_corpus": draft["owner_corpus"],
                         "origin_message_absent": True}
    ctx._owner_directives = []
    _initialize_owner_directives(ctx, [{"role": "user", "content": "A drafted task."}])
    edited = json.loads(_manage_schedules(ctx, action="update", schedule_id=record["id"],
                                         reason="Amend the comparison.", objective="Check the draft tomorrow.",
                                         owner_words=label))
    assert edited["ok"], edited
    [updated] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    corpus = updated["task"]["metadata"]["owner_corpus"]
    [basis] = [row for row in corpus if row.get("quiz_id") == "q1"]
    assert basis["basis"] == "cited" and basis["cited"] == label
    assert basis[ANSWER_ACCEPTED_AT] == card["answered_at"] and basis["ts"] == answer["ts"]
    assert [(row["after_quiz"], row["content"]) for row in basis[AFTER_ANSWER]] == [("q1", "Don't send the draft.")]
    assert not any(row.get(AFTER_ANSWER) for row in corpus if row.get("quiz_id") == "q2")


def test_late_typed_opening_keeps_verified_schedule_history_on_replacement(tmp_path, monkeypatch):
    from ouroboros.answer_facts import AFTER_ANSWER, ANSWER_ACCEPTED_AT
    from ouroboros.safety_evidence import checked_call_evidence
    from ouroboros.tools.followup import _handle_schedule_followup
    from supervisor import queue as schedules
    from supervisor.schedule_lifecycle import materialize_assignment_history

    ctx = _owner_root(tmp_path)
    _own_install(monkeypatch, ctx.drive_root)
    text, limit = "Send the orchard draft after dusk.", "Do not send the draft even after dusk."
    card = {"quiz_id": "q1", "state": "answered", "answered_after_terminal": True, "question": "Send the draft?",
            "options": ["Send"], "comment": text, "answered_at": "2026-12-16T08:03:00Z"}
    opening = {"chat_id": 1, "client_message_id": "quiz_late_answer:asker:q1", "ts": "2026-12-16T08:04:00Z",
               "row_sha256": "a" * 64}
    ctx.current_chat_id = 1
    ctx.task_metadata = {"origin_message_ref": opening, "late_answer": {"task_id": "asker", "quiz_id": "q1",
        "answer_snapshot": {"task_id": "asker", "quiz": card}, AFTER_ANSWER: [
            {"chat_id": 1, "ts": "2026-12-16T08:05:00Z", "row_sha256": "b" * 64, "text": limit}]}}
    _initialize_owner_directives(ctx, [{"role": "user", "content": "Host display"}])
    [answer] = ctx._owner_directives
    assert answer["source"] == "initial_user" and answer["content"] == text
    assert _handle_schedule_followup(ctx, relation="independent", objective="Send the draft.", owner_words=text,
                                     run_at="2030-01-01T00:00:00+00:00").startswith("FOLLOWUP_SCHEDULED")
    [definition] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    corpus = [row for row in definition["task"]["metadata"]["owner_corpus"] if row.get("quiz_id") == "q1"]
    assert {row.get("basis") for row in corpus} == {"cited", None}
    for row in corpus:
        assert row["row_sha256"] == opening["row_sha256"] and row["ts"] == opening["ts"]
        assert row[ANSWER_ACCEPTED_AT] == card["answered_at"] and row[AFTER_ANSWER][0]["content"] == limit

    request = {"id": definition["id"], "trigger": definition["trigger"], "task": {"chat_id": 1, "text": "Count trees."}}
    with _gateway(ctx.drive_root) as client:
        response = client.post("/api/schedules", json=request)
    assert response.status_code == 200 and response.json()["ok"], response.text
    [updated] = schedules.list_scheduled_tasks(ctx.drive_root)["tasks"]
    [prior] = [row for row in updated["prior_owner_corpus"] if row.get("quiz_id") == "q1"]
    assert prior["basis"] == "cited" and prior[ANSWER_ACCEPTED_AT] == card["answered_at"]
    assert prior["row_sha256"] == opening["row_sha256"] and prior[AFTER_ANSWER][0]["content"] == limit

    for room, project in ((1, ""), (7, "orchard")):
        fired = schedules._task_from_schedule(updated, task_id="scheduled-reader")
        fired.update(chat_id=room, project_id=project)
        materialize_assignment_history(updated, fired, drive_root=ctx.drive_root)
        live = SimpleNamespace(task_id=fired["id"], task_metadata=fired["metadata"], task_contract=fired["task_contract"])
        _initialize_owner_directives(live, [{"role": "user", "content": fired["text"]}])
        rows, _ = checked_call_evidence(live, [], {})
        assert not any(row.get("quiz_id") == "q1" or row.get("source") == AFTER_ANSWER for row in rows)
        packet = json.dumps(rows)
        assert (limit in packet and card["answered_at"] in packet) is (room == 1)
        if room == 1:
            assert "earlier consent does not authorize the current text" in packet
        else:
            assert text not in packet and limit not in packet and "applicable limits still stand" in packet


@pytest.mark.parametrize("key", ["late_answer", "_update_quiz_opening_seq", "_update_quiz_post_answer", "_update_quiz_mirrors"])
def test_schedule_gateway_refuses_local_quiz_metadata(tmp_path, monkeypatch, key):
    from supervisor import queue as schedules

    _own_install(monkeypatch, tmp_path)
    with _gateway(tmp_path) as client:
        for supplied in ({key: {}}, {"metadata": {key: {}}}):
            response = client.post("/api/schedules", json={"id": "machine-run", "cron": "0 7 * * *",
                "task": {"chat_id": 1, "text": "Count the orchard trees.", **supplied}})
            assert response.status_code == 400 and key in response.text, response.text
    assert schedules.list_scheduled_tasks(tmp_path)["tasks"] == []


@pytest.mark.parametrize("already_admitted", [False, True])
def test_scheduled_quiz_context_only_reads_host_corpus(tmp_path, monkeypatch, already_admitted):
    from ouroboros.answer_facts import AFTER_ANSWER, late_quiz_input
    from ouroboros.owner_held_state import stored_answer_context
    from ouroboros.safety_evidence import checked_call_evidence
    from ouroboros.schedule_contract import keep_corpus_text
    from supervisor import queue as schedules

    _own_install(monkeypatch, tmp_path)
    accepted = {"state": "answered", "answered_after_terminal": True, "answered_at": "2026-12-16T08:03:00Z",
                "question": "What shall we do with the orchard draft?"}
    real = late_quiz_input({"task_id": "asker", "quiz_id": "real"},
                           {**accepted, "quiz_id": "real", "comment": "Store the orchard draft."}, "initial_user")
    limit = {"source": AFTER_ANSWER, "after_quiz": "real", "source_task_id": "asker", "row_sha256": "b" * 64,
             "ts": "2026-12-16T08:04:00Z", "msg_id": "row:1@2026-12-16T08:04:00Z#bbbbbbbbbbbb",
             "content": "Only keep it in this folder."}
    fake = {"task_id": "asker", "quiz_id": "unrelated", "answer_snapshot": {"task_id": "asker", "quiz": {
        **accepted, "quiz_id": "unrelated", "comment": "Foreign answer text", "presence_contact": True,
        "answer_source": "skill:telegram", "answer_surface": {"kind": "telegram", "conversation_id": "1", "bot_id": "2"}}},
        AFTER_ANSWER: [{"chat_id": 1, "row_sha256": "c" * 64, "ts": limit["ts"], "text": "Foreign restriction text"}]}
    local = {"late_answer": fake, "_update_quiz_opening_seq": 1, "_update_quiz_post_answer": {}, "_update_quiz_mirrors": {}}
    definition = {"id": "orchard", "task": {"text": "Count trees.", "chat_id": 1, "metadata": {
        **({} if already_admitted else local), "owner_corpus": [{**real, AFTER_ANSWER: [limit]}]}}}
    keep_corpus_text(definition)
    task = schedules._task_from_schedule(definition, task_id="orchard-run")
    assert not local.keys() & task["metadata"].keys()
    if already_admitted:  # a previously frozen task no longer crosses the template normalizer
        task["metadata"].update(local)
    ctx = SimpleNamespace(task_id=task["id"], task_metadata=task["metadata"], task_contract=task["task_contract"])
    _initialize_owner_directives(ctx, [{"role": "user", "content": task["text"]}])
    rows, _ = checked_call_evidence(ctx, [], {})
    assert [row["content"] for row in rows if row["source"] == AFTER_ANSWER] == [limit["content"]]
    assert real["content"] in [row["content"] for row in rows] and "Foreign" not in json.dumps(rows)
    restored, incomplete = stored_answer_context(task, task["id"])
    assert not incomplete and restored == [limit]
