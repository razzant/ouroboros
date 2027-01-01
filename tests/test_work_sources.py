"""Invocation-local routing sources, with synthetic persisted owner Send and promoted-start carriers."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, work_sources
from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments, task_artifact_dir_path
from ouroboros.chat_chain import format_address, row_address
from ouroboros.chat_references import LINEAGE_UNREAD_AUTHOR
from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
from ouroboros.owner_mailbox import _mailbox_path, drain_owner_entries, write_owner_message
from ouroboros.owner_relay import owner_row_source
from ouroboros.projects_registry import create_project
from ouroboros.tools.tool_context import ToolContext
from supervisor.worker_chat_lane import _seed_task

TID = "1234567890abcdef"
ASKER = "b234567890abcdef"
QUIZ = "c234567890abcdef"


@pytest.fixture(autouse=True)
def _own_test_store(tmp_path, monkeypatch):
    from ouroboros import install_identity

    # Tests live under the task's own scratch, which may be inside an actual
    # installation. Register the synthetic root as the reader's own layout.
    monkeypatch.setattr(install_identity, "canonical_root", lambda: tmp_path.resolve())


def _stamp(n):
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=n)).isoformat()


def _row(root, stamp, text, *, chat=1, direction="in", **fields):
    record = {"chat_id": chat, "direction": direction, "ts": _stamp(stamp), "source": "web", "text": text,
              "client_message_id": f"msg-{chat}-{stamp}", **fields}
    return dialogue_store.append(root, "chat", record, emit_live=False).row


def _reply(row):
    return {"address": format_address(row_address(row)), "chat_id": row["chat_id"]}


def _send(root, owner):
    ref, text = owner_row_source(owner)
    return _seed_task(owner["chat_id"], text, None, None,
                      {"origin_message_ref": ref, "origin_message_text": text, "reply_reference": owner.get("reply_to")})


def _ctx(root, task, *, project="", here=None, drive=None):
    return ToolContext(repo_dir=Path(__file__).resolve().parents[1], drive_root=drive or root,
                       budget_drive_root=str(root), current_chat_id=task["chat_id"] if here is None else here,
                       task_id=task["id"], task_metadata=task.get("metadata", {}), project_id=project,
                       task_lifecycle_bound=True, task_contract=task.get("task_contract", {}))


def _read_all(view, ref, size=1000):
    start, pieces = 0, []
    while True:
        answer = view.read_source(ref, start=start, limit=size)
        pieces.append(answer["text"])
        if answer["complete"]:
            assert answer["next"] is None
            return "".join(pieces)
        assert answer["next"] > start
        start = answer["next"]


def test_speech_in_a_call_is_shown_to_a_skill_as_recognized_speech_with_its_correction(tmp_path):
    """A program's first hearing of my human is not a message they wrote, and its correction stands beside it."""
    said = dict(source="live_call", sender_label="voice", client_message_id="call:c1:i1")
    heard = _row(tmp_path, 1, "Send the report on Friday.", **said)
    _row(tmp_path, 2, "Do not send the report before Friday.", **{**said, "client_message_id": "call:c1:i1:v2"},
         version_of={"address": format_address(row_address(heard)), "version": 2}, host_fact={"kind": "call_transcript_revision"})
    task = _send(tmp_path, _row(tmp_path, 3, "Go on."))
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
    assert [(row["text"], row["author"]) for row in view.request["conversation"]["rows"]] == [
        ("Send the report on Friday.", "Owner's speech in a live call as a program recognized it, not verbatim"),
        ("Do not send the report before Friday.", "A program's later recognition of the owner's speech, not a new message")]


def test_a_forward_is_never_signed_as_the_owner_for_a_skill_and_its_work_opens_under_the_writers_line(tmp_path):
    """The same words typed are the owner's; forwarded, a skill reads their writer first, on the page and over the work's text."""
    from ouroboros.presence_message_facts import forwarded_text

    words, sent = "Publish it today.", {"source": "skill:telegram", "user_id": 4200, "sender_label": "Telegram (owner)"}
    origin = {"type": "user", "date": 1_790_000_000, "sender_user": {"id": 7700, "first_name": "Vera"}}
    typed = _row(tmp_path, 1, words, **sent)
    forward = _row(tmp_path, 2, words, **sent, transport={"kind": "telegram", "message": {"forward_origin": origin}})
    told = forwarded_text(forward)
    assert told.endswith(f"\n{words}") and '"Vera" (id 7700)' in told
    for opening, text, owners in ((typed, words, True), (forward, told, False)):
        task = _send(tmp_path, opening)
        view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
        work = view.read_source("work")
        assert (view.request["work"]["text"], work["text"], work["author"] == "Owner") == (text, text, owners)
    task = _send(tmp_path, _row(tmp_path, 3, "Go on."))
    rows = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"]).request["conversation"]["rows"]
    assert [(row["text"], row["author"] == "Owner", row["author"].startswith('"Vera", forwarded by Telegram (owner)')) for row in rows[:2]] == [
        (words, True, False), (words, False, True)]


def test_send_identical_requests_get_different_exact_reply_sources(tmp_path):
    first = _row(tmp_path, 1, "Translate the line. " + "é" * 10_000, direction="out")
    second = _row(tmp_path, 2, "Refactor the scheduler.", direction="out")
    work_a = _send(tmp_path, _row(tmp_path, 3, "Go ahead", reply_to=_reply(first)))
    work_b = _send(tmp_path, _row(tmp_path, 4, "Go ahead", reply_to=_reply(second)))
    a, b = (work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=["conversation"])
            for work in (work_a, work_b))
    assert a.request["work"]["text"] == b.request["work"]["text"] == "Go ahead"
    reply_a, reply_b = a.request["work"]["reply_to"], b.request["work"]["reply_to"]
    assert _read_all(a, reply_a) == first["text"]
    assert _read_all(b, reply_b) == second["text"]
    assert next(row for row in a.request["conversation"]["rows"] if row["ref"] == reply_a)["truncated"]
    for foreign in (reply_b, _reply(first)["address"], "../foreign.md"):
        with pytest.raises(ValueError, match="^not_found$"):
            a.read_source(foreign)
    assert a.read_source("work")["text"] == "Go ahead"


def test_a_local_letter_reply_gives_the_skill_no_part_or_status_ref(tmp_path):
    from ouroboros.chat_references import ingress_reply, stored_reply
    from tests._peer_letter_reply import _row as card, _selection

    part = "A report for the local reader."
    row = card(tmp_path, roles={"ts": _stamp(1)}, text=part)
    ref = ingress_reply(tmp_path, _selection(row, "letter"), web_chat_id=1, route_work=True)
    task = _send(tmp_path, _row(tmp_path, 2, "Explain it here", reply_to=stored_reply(ref)))
    task["metadata"]["reply_reference"] = ref  # the local reader has the capture
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
    assert view.request["work"]["reply_to"] is None and {"kind": "reply", "code": "not_found"} in view.request["gaps"]
    assert part not in json.dumps([view.request, view.read_source("work")])
    with pytest.raises(ValueError, match="^not_found$"):
        view.read_source(ref["address"])


def test_same_message_and_reply_target_keep_distinct_sender_selections(tmp_path):
    from ouroboros.chat_references import ingress_reply, stored_reply

    rendered = "Choices 💡 Translate or refactor."
    target = _row(tmp_path, 1, "Choices 💡 **Translate** or [refactor](https://example.com).", direction="out")
    address = _reply(target)["address"]
    for n, text in enumerate(("Translate", "refactor"), 2):
        offset = len(rendered[:rendered.index(text)].encode("utf-16-le")) // 2
        reply = ingress_reply(tmp_path, {"reply_to": address, "reply_excerpt": {"text": text, "start_utf16": offset}},
                              route_work=True)
        task = _send(tmp_path, _row(tmp_path, n, "Go ahead", reply_to=stored_reply(reply)))
        view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
        work = view.request["work"]
        assert work["text"] == "Go ahead" and work["reply_excerpt"] == text
        assert view.read_source(work["reply_to"])["text"] == target["text"]
        assert view.read_source("work")["sources"]["reply_excerpt"] == text
        hidden = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["decisions"])
        assert hidden.request["work"]["reply_to"] is None and hidden.request["work"]["reply_excerpt"] is None


def test_exact_reply_to_main_project_answer_uses_its_author_not_the_host_notice(tmp_path, monkeypatch):
    from ouroboros.chat_references import ingress_reply, stored_reply
    from supervisor import message_bus

    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    # A Project completion mirror is evidence of an existing registry, not of a new profile.
    atlas = create_project(tmp_path, "atlas", settings={})
    foreign = create_project(tmp_path, "foreign", settings={})
    answer, passage = "**Atlas**\n\nUse the wide chart", "wide chart"
    row = message_bus.log_chat("system", 1, 0, "Internal lifecycle notice", record_type="project_completion_summary",
                               message_meta={"completion_answer": answer, "project_id": atlas["id"]})
    reply = stored_reply(ingress_reply(tmp_path, {"reply_to": _reply(row)["address"],
                                                 "reply_excerpt": {"text": passage, "start_utf16": len("Atlas\n\nUse the ")}}))
    task = _send(tmp_path, _row(tmp_path, 2, "Go ahead", reply_to=reply))
    ctx = _ctx(tmp_path, task)
    view = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    work = view.request["work"]
    assert work["reply_excerpt"] == passage
    target = view.read_source(work["reply_to"])
    assert (target["kind"], target["author"], target["text"]) == ("message", "Ouroboros", answer)
    assert "Internal lifecycle notice" not in json.dumps((target, view.request))
    assert all(item.get("out_of_page") for item in view.request["conversation"]["rows"])
    assert work_sources.open_work_sources(task, ctx=ctx, reads=["decisions"]).request["work"]["reply_to"] is None
    other = _send(tmp_path, _row(tmp_path, 3, "Go ahead", chat=foreign["chat_id"], reply_to=reply))
    hidden = work_sources.open_work_sources(other, ctx=_ctx(tmp_path, other, project=foreign["id"]), reads=["conversation"])
    assert hidden.request["room"] == {"kind": "project", "name": foreign["name"]}
    assert hidden.request["work"]["reply_to"] is None and hidden.request["work"]["reply_excerpt"] is None
    assert {"kind": "reply", "code": "not_found"} in hidden.request["gaps"]
    assert passage not in json.dumps(hidden.request)


@pytest.mark.parametrize("lineage", ["not-active", "read", "index-unread", "receipt-unread", "positions-unread"])
def test_an_old_row_is_signed_alike_on_the_page_in_an_exact_reply_and_for_the_lead(tmp_path, monkeypatch, lineage):
    """Once the chronicle records where delegation lineage begins, an outgoing row before it is mine only by its
    task's result. The page reads that epoch once for all its rows and an exact Reply reads it at the row's own
    position; where the epoch or the positions cannot be read, only the authors they decide say so."""
    import sqlite3

    from ouroboros import dialogue_positions, dialogue_recall
    from ouroboros.chat_references import reply_target
    from ouroboros.chronicle_store import ChronicleStore
    from supervisor.card_delivery import card_identity
    from tests._store_shared import seed_result

    def unreadable(*_args, **_kwargs):
        raise sqlite3.DatabaseError("unreadable")

    create_project(tmp_path, "atlas", settings={})  # the Project answer below is evidence of an existing registry
    nobody, helper = "outgoing, author not recorded", "child kid00002 of root0001"
    quiz = {"quiz_id": QUIZ, "state": "open", "question": "Which module?", "options": ["UI", "Storage"]}
    card = card_identity({"card_id": "card_" + "a3" * 8, "title": "Release plan", "kind": "components", "revision": 1})
    sources = [
        ("Nobody recorded who wrote this", "kid00001", {}, nobody),
        ("A helper's report", "kid00002", {}, helper),
        ("The lead's own answer", "root0001", {}, "Ouroboros (task root0001)"),
        ("Which module?", "kid00001", {"type": "quiz", "quiz": quiz,
                                       "client_message_id": f"quiz_publication:kid00001:{QUIZ}"}, nobody),
        ("Release plan", "kid00002", {"type": "card", "card": card}, helper),
        ("The first words with lineage", "kid00003", {"subagent_task_id": "kid00003", "parent_task_id": "root0002"},
         "child kid00003 of root0002"),
        ("An answer after the epoch", "root0002", {}, "Ouroboros (task root0002)"),
    ]
    _row(tmp_path, 1, "Review the patch")
    said = [_row(tmp_path, stamp, text, direction="out", task_id=task, **fields)
            for stamp, (text, task, fields, _known) in enumerate(sources, 2)]
    finished = _row(tmp_path, 9, "Internal lifecycle notice", direction="system", type="project_completion_summary",
                    completion_answer="The finished chart")
    authors = [known if lineage == "read" or "subagent_task_id" in fields  # its own fields name this author
               else f"Ouroboros (task {task})" if lineage == "not-active" else LINEAGE_UNREAD_AUTHOR
               for _text, task, fields, known in sources]
    seed_result(tmp_path, "root0001", {"status": "completed"})
    seed_result(tmp_path, "kid00002", {"status": "completed", "parent_task_id": "root0001", "root_task_id": "root0001",
                                       "delegation_role": "subagent"})
    if lineage != "not-active":
        assert ChronicleStore(tmp_path).ensure_activated()["metadata"]["lineage_epoch"]["pos"] == 6
    fault = {"index-unread": (ChronicleStore, "_current", lambda *_args, **_kwargs: None),
             "receipt-unread": (dialogue_recall, "_lineage", unreadable),
             "positions-unread": (dialogue_positions, "ordinals_of", unreadable)}.get(lineage)
    if fault:
        monkeypatch.setattr(*fault)
    reads, read_lineage = [], dialogue_recall._lineage
    monkeypatch.setattr(dialogue_recall, "_lineage", lambda root: reads.append(root) or read_lineage(root))

    def opened(stamp, **fields):
        task = _send(tmp_path, _row(tmp_path, stamp, "Go on from this", **fields))
        return work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation", "decisions"])

    # Nothing is quoted here, so no Reply preview replaces a page row.
    view = opened(10)
    page = json.loads(_read_all(view, view.read_source("work")["sources"]["conversation"]))
    assert len(reads) <= 2  # one read for each of the two pages, whatever they hold
    expected = [("Review the patch", "Owner"),
                *((row["text"], author) for row, author in zip(said, authors) if not row.get("type"))]
    for rows in (view.request["conversation"]["rows"], page):
        assert [(item["text"], item["author"]) for item in rows] == expected
        assert [view.read_source(item["ref"])["author"] for item in rows] == [author for _text, author in expected]
    quoted = []
    for stamp, row in enumerate([*said, finished], 11):
        view = opened(stamp, reply_to=_reply(row))
        ref = view.request["work"]["reply_to"]
        assert ref, view.request["gaps"]
        linked = next(item for item in view.request["conversation"]["rows"] if item["ref"] == ref)
        lead = reply_target(tmp_path, _reply(row), visible=True)
        quoted.append([read["author"] for read in (view.read_source(ref), linked, lead)])
    assert quoted == [[author] * 3 for author in [*authors, "Ouroboros"]]
    assert (tmp_path / "memory" / "chronicle").exists() is (lineage != "not-active")  # reading never creates it


@pytest.mark.parametrize("at_open", ["index-current", "index-behind"])
def test_an_issued_source_keeps_its_author_when_the_lineage_index_changes_between_reads(tmp_path, at_open):
    """The chronicle index can fall behind its journal, or catch up, while one invocation is still reading. A ref
    keeps the author it was first issued with in the opening preview, both re-read pages and its own read; the next
    invocation names the rows as it then finds them."""
    from ouroboros.chronicle_store import ChronicleStore
    from tests._store_shared import seed_result

    lead, unread = "Ouroboros (task root0001)", LINEAGE_UNREAD_AUTHOR
    old = _row(tmp_path, 1, "The old proposal", direction="out", task_id="root0001")
    for n in range(work_sources._PAGE_ROWS - 1):
        _row(tmp_path, 2 + n, f"Other discussion {n}")
    _row(tmp_path, 40, "The near answer", direction="out", task_id="root0001")
    seed_result(tmp_path, "root0001", {"status": "completed"})
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.ensure_activated()["metadata"]["lineage_epoch"]

    def fall_behind():  # the journal holds bytes its index has not projected yet
        with chronicle.log_path.open("a", encoding="utf-8") as journal:
            journal.write("\n")

    def opened(stamp):
        task = _send(tmp_path, _row(tmp_path, stamp, "Go ahead", reply_to=_reply(old)))
        view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
        rows = {row["text"]: row for row in view.request["conversation"]["rows"]}
        target, near = rows["The old proposal"], rows["The near answer"]
        assert target["ref"] == view.request["work"]["reply_to"] and target["out_of_page"]
        return view, target, near

    if at_open == "index-behind":
        fall_behind()
    view, target, near = opened(41)
    if at_open == "index-current":
        fall_behind()
    else:
        assert chronicle.activation()  # a locked read projects the journal, so the index is current again
    first, second = (lead, unread) if at_open == "index-current" else (unread, lead)
    assert (target["author"], near["author"]) == (first, first)
    again = json.loads(_read_all(view, view.read_source("work")["sources"]["conversation"]))
    older = json.loads(_read_all(view, view.request["conversation"]["next"]))
    repeated = {row["ref"]: row["author"] for row in [*again, *older]}
    assert (repeated[target["ref"]], repeated[near["ref"]]) == (first, first)
    assert [view.read_source(ref)["author"] for ref in (target["ref"], near["ref"])] == [first, first]
    _later, target, near = opened(42)  # the index did change: a new invocation reads the new state
    assert (target["author"], near["author"]) == (second, second)


STEP = "Halfway: the parser keeps both forms."
# A step as the message bus records it now, and as an import keeps it from an older log (test_reply_progress_source.py).
NARRATED = {"type": "send_message", "is_progress": True, "direction": "out", "role": "assistant", "narration": True,
            "system_type": "model_narration", "format": "markdown", "text": STEP, "content": STEP}
IMPORTED = {"type": "send_message", "content": STEP}
# Ordinary words of a work as the chat stream records them (message_ingress._chat_record).
SAID = {"direction": "out", "narration": False, "text": STEP}
CHILD = "child survey (mapper) of atlas"


def _step(root, stamp, fields, *, chat, stream="progress"):
    record = {"chat_id": chat, "ts": _stamp(stamp), "task_id": "survey", **fields}
    return dialogue_store.append(root, stream, record, emit_live=False).row


@pytest.mark.parametrize("home", ["main", "project", "hidden"])
@pytest.mark.parametrize(("fields", "author"), [
    (NARRATED, LINEAGE_UNREAD_AUTHOR),
    ({**NARRATED, "delegation_role": "subagent", "parent_task_id": "atlas", "root_task_id": "atlas",
      "subagent_role": "mapper"}, CHILD),
    (IMPORTED, LINEAGE_UNREAD_AUTHOR),
    ({**IMPORTED, "parent_task_id": "atlas", "subagent_task_id": "survey", "subagent_role": "mapper"}, CHILD),
], ids=["current", "current-child", "imported", "imported-child"])
def test_a_reply_to_a_public_step_gives_the_words_and_author_the_lead_reads(tmp_path, home, fields, author):
    from ouroboros.chat_references import ingress_reply, reply_target, stored_reply
    from ouroboros.projects_registry import bind_task_to_project

    project = create_project(tmp_path, "survey-room", settings={})
    room = 1 if home == "main" else project["chat_id"]
    chat, neighbour = HIDDEN_CHAT_ID if home == "hidden" else room, "Unselected step of the same work"
    step = _step(tmp_path, 1, fields, chat=chat)
    _step(tmp_path, 2, {key: neighbour if value == STEP else value for key, value in fields.items()}, chat=chat)
    if home == "hidden":  # a step of the hidden partition shows only in the Project its work is bound to
        bind_task_to_project(tmp_path, fields.get("parent_task_id", "survey"), project["id"], room,
                             origin={"absent": "system"})
    reply = stored_reply(ingress_reply(tmp_path, {"reply_to": _reply(step)["address"]}))
    lead = reply_target(tmp_path, reply)
    # Acceptance attests a passage of chat speech alone, so one recorded on a step is not passed on.
    owner = _row(tmp_path, 3, "Go on from this step", chat=room,
                 reply_to={**reply, "excerpt": {"text": "Halfway", "start_utf16": 0}})
    task = _send(tmp_path, owner)
    ctx = _ctx(tmp_path, task, project="" if home == "main" else project["id"])
    view = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    work, gaps = view.request["work"], view.request["gaps"]
    assert work["reply_to"], gaps
    shown = next(row for row in view.request["conversation"]["rows"] if row["ref"] == work["reply_to"])
    for read in (lead, shown, view.read_source(work["reply_to"])):
        assert (read["text"], read["author"]) == (STEP, author)
    assert work["reply_excerpt"] is None and all(gap["kind"] != "reply" for gap in gaps)
    assert neighbour not in json.dumps(view.request)
    for reads in (["decisions"], []):
        closed = work_sources.open_work_sources(task, ctx=ctx, reads=reads).request
        assert closed["work"]["reply_to"] is None and {"kind": "reply", "code": "not_permitted"} in closed["gaps"]
        assert STEP not in json.dumps(closed)


@pytest.mark.parametrize(("home", "bound", "stream", "fields"), [
    ("own", "", "progress", {**NARRATED, "role": "system", "system_type": "host_progress"}),
    ("own", "", "progress", {**IMPORTED, "role": "system"}),
    ("own", "", "progress", {**NARRATED, "system_type": "", "narration": False}),
    ("own", "", "progress", {"type": "task_checkpoint", "system_type": "task_checkpoint", "text": STEP, "content": STEP}),
    ("own", "", "progress", {**NARRATED, "reasoning": True}),
    ("own", "", "progress", {**NARRATED, "text": "", "content": ""}),
    ("own", "", "progress", {**NARRATED, "text": "\u200b", "content": "\u200b"}),
    ("own", "", "progress", {**NARRATED, "text": "💬 ", "content": "💬 "}),
    ("hidden", "", "progress", NARRATED),
    ("hidden", "other", "progress", NARRATED),
    ("other", "", "progress", NARRATED),
    ("hidden", "", "chat", SAID),
    ("hidden", "other", "chat", SAID),
    ("hidden", "own", "chat", NARRATED),
    ("hidden", "own", "chat", {**SAID, "direction": "system", "role": "system"}),
    ("hidden", "own", "chat", {"direction": "system", "type": "task_summary", "text": STEP}),
    ("hidden", "own", "chat", {**SAID, "presence_provenance": {"place_id": "club"}}),
    ("hidden", "own", "chat", {**SAID, "type": "quiz",
                               "quiz": {"quiz_id": QUIZ, "question": STEP, "options": ["Keep", "Drop"]}}),
], ids=["host-line", "imported-host-line", "recorded-host-voice", "checkpoint", "display-only-reasoning", "blank-step",
        "zero-width-step", "bare-prefix-step", "hidden-without-a-project", "hidden-in-another-project",
        "step-of-another-project", "hidden-message-without-a-project", "hidden-message-in-another-project",
        "hidden-chat-with-progress-flag", "hidden-host-row", "hidden-summary", "hidden-place-row", "hidden-card"])
def test_a_reply_opens_neither_a_host_line_nor_a_step_its_room_does_not_show(tmp_path, home, bound, stream, fields):
    from ouroboros.projects_registry import bind_task_to_project

    projects = {name: create_project(tmp_path, name, settings={}) for name in ("own", "other")}
    rooms = {"hidden": HIDDEN_CHAT_ID, **{name: project["chat_id"] for name, project in projects.items()}}
    row = _step(tmp_path, 1, fields, chat=rooms[home], stream=stream)
    if bound:
        bind_task_to_project(tmp_path, "survey", projects[bound]["id"], rooms[bound], origin={"absent": "system"})
    task = _send(tmp_path, _row(tmp_path, 2, "Go on from this step", chat=rooms["own"], reply_to=_reply(row)))
    ctx = _ctx(tmp_path, task, project=projects["own"]["id"])
    request = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation", "decisions"]).request
    assert request["work"]["reply_to"] is None and {"kind": "reply", "code": "not_found"} in request["gaps"]
    assert STEP not in json.dumps(request)


def test_a_later_message_to_a_moved_work_links_the_step_its_project_shows(tmp_path):
    from ouroboros.projects_registry import bind_task_to_project

    project = create_project(tmp_path, "survey-room", settings={})
    chat, opening = project["chat_id"], _row(tmp_path, 1, "Start the survey")
    task = _send(tmp_path, opening)
    step = _step(tmp_path, 2, {**NARRATED, "task_id": task["id"]}, chat=HIDDEN_CHAT_ID)
    ref, text = owner_row_source(opening)
    bind_task_to_project(tmp_path, task["id"], project["id"], chat, origin={"ref": ref, "text": text})
    task.update(chat_id=chat, project_id=project["id"])
    later = _row(tmp_path, 3, "Keep both forms", chat=chat, reply_to=_reply(step))
    task["metadata"]["owner_corpus"] = [{**owner_row_source(later)[0], "source": "direct_incoming"}]
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task, project=project["id"]), reads=["conversation"])
    correction, = view.request["corrections"]
    assert correction["reply_to"], view.request["gaps"]
    target = view.read_source(correction["reply_to"])
    assert (target["text"], target["author"]) == (STEP, LINEAGE_UNREAD_AUTHOR)


@pytest.mark.parametrize(("lineage", "bound", "author"), [
    ({}, "survey", "Ouroboros (task survey)"),
    ({"delegation_role": "subagent", "parent_task_id": "atlas", "root_task_id": "atlas", "subagent_role": "mapper"},
     "atlas", CHILD),
], ids=["own-work", "its-child"])
def test_words_of_a_work_that_had_no_room_yet_are_read_only_where_its_project_shows_them(tmp_path, lineage, bound, author):
    from ouroboros.projects_registry import bind_task_to_project
    from supervisor import message_bus

    own, other = (create_project(tmp_path, name, settings={}) for name in ("own", "other"))
    said, loose = (message_bus.log_chat("out", HIDDEN_CHAT_ID, 0, text, ts=_stamp(stamp), task_id=task, drive_root=tmp_path,
                                        message_meta={**meta, "narration": False}, require_write=True)
                   for stamp, text, task, meta in ((1, STEP, "survey", lineage), (2, "Words no room shows", "loose", {})))
    bind_task_to_project(tmp_path, bound, own["id"], own["chat_id"], origin={"absent": "system"})

    def opened(stamp, room, project, reads=("conversation",), **fields):
        task = _send(tmp_path, _row(tmp_path, stamp, "Go on from this", chat=room, **fields))
        return work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task, project=project), reads=reads)

    row, = opened(3, own["chat_id"], own["id"]).request["conversation"]["rows"]
    assert (row["text"], row["author"]) == (STEP, author)
    view = opened(4, own["chat_id"], own["id"], reply_to=_reply(said))
    assert view.request["work"]["reply_to"], view.request["gaps"]
    linked = next(row for row in view.request["conversation"]["rows"] if row["ref"] == view.request["work"]["reply_to"])
    for read in (linked, view.read_source(linked["ref"])):
        assert (read["text"], read["author"]) == (STEP, author)
    assert "out_of_page" not in linked
    for stamp, room, project, reads, code in (
            (5, 1, "", ("conversation",), "not_found"),
            (6, other["chat_id"], other["id"], ("conversation",), "not_found"),
            (7, own["chat_id"], own["id"], ("decisions",), "not_permitted")):
        request = opened(stamp, room, project, reads, reply_to=_reply(said)).request
        assert request["work"]["reply_to"] is None and {"kind": "reply", "code": code} in request["gaps"]
        assert STEP not in json.dumps(request) and loose["text"] not in json.dumps(request)


@pytest.mark.parametrize(("fields", "stream", "hidden"), [
    (SAID, "chat", False), (NARRATED, "progress", False), (SAID, "chat", True), (NARRATED, "progress", True),
], ids=["chat", "progress", "hidden-message-bound-later", "hidden-step-bound-later"])
def test_a_whole_reply_accepted_while_history_was_unreadable_is_read_at_its_exact_address(
        tmp_path, monkeypatch, fields, stream, hidden):
    from ouroboros.chat_references import ingress_reply, reply_target, stored_reply
    from ouroboros.projects_registry import bind_task_to_project

    def unreadable(*_args, **_kwargs):
        raise OSError("history is busy")

    project = create_project(tmp_path, "survey-room", settings={})
    chat = project["chat_id"]
    address = _reply(_step(tmp_path, 1, fields, chat=HIDDEN_CHAT_ID if hidden else chat, stream=stream))["address"]
    with monkeypatch.context() as outage:
        outage.setattr(dialogue_store, "rows_by_identity", unreadable)
        reply = stored_reply(ingress_reply(tmp_path, {"reply_to": address}, route_work=True))
    assert reply == {"address": address, "unresolved": True}
    if hidden:
        bind_task_to_project(tmp_path, "survey", project["id"], chat, origin={"absent": "system"})
    task = _send(tmp_path, _row(tmp_path, 2, "Go on from this", chat=chat, reply_to=reply))
    ctx = _ctx(tmp_path, task, project=project["id"])
    view = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    work, gaps = view.request["work"], view.request["gaps"]
    assert work["reply_to"], gaps
    assert view.read_source(work["reply_to"])["text"] == reply_target(tmp_path, {"address": address})["text"] == STEP
    assert work["reply_excerpt"] is None and all(gap["kind"] != "reply" for gap in gaps)
    closed = work_sources.open_work_sources(task, ctx=ctx, reads=["decisions"]).request
    assert closed["work"]["reply_to"] is None and {"kind": "reply", "code": "not_permitted"} in closed["gaps"]
    assert STEP not in json.dumps(closed)


@pytest.mark.parametrize("case", ["other-bytes", "another-project", "hidden-step", "selected-passage", "work-card"])
def test_an_unresolved_reply_is_never_replaced_by_its_saved_words(tmp_path, case):
    own, other = (create_project(tmp_path, name, settings={}) for name in ("own", "other"))
    home = {"another-project": other["chat_id"], "hidden-step": HIDDEN_CHAT_ID}.get(case, own["chat_id"])
    address = _reply(_step(tmp_path, 1, NARRATED, chat=home))["address"]
    address = {"other-bytes": address.partition("#")[0] + "#" + "0" * 12, "work-card": "task:survey"}.get(case, address)
    forged = "Words saved beside the address"
    reply = {"address": address, "unresolved": True, "snippet": forged,
             **({"excerpt": {"text": "Halfway", "start_utf16": 0}} if case == "selected-passage" else {})}
    task = _send(tmp_path, _row(tmp_path, 2, "Go on from this", chat=own["chat_id"], reply_to=reply))
    request = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task, project=own["id"]),
                                             reads=["conversation", "decisions"]).request
    assert request["work"]["reply_to"] is None and request["work"]["reply_excerpt"] is None
    assert {"kind": "reply", "code": "not_found"} in request["gaps"]
    assert STEP not in json.dumps(request) and forged not in json.dumps(request)


def test_an_unresolved_reply_keeps_the_snapshot_it_was_opened_with(tmp_path):
    later = {"chat_id": 1, "direction": "out", "ts": _stamp(5), "source": "web", "text": STEP, "client_message_id": "msg-1-5"}
    address = format_address(row_address(later))
    _row(tmp_path, 1, "This is what I mean", reply_to={"address": address, "unresolved": True})

    def opened(stamp):
        task = _send(tmp_path, _row(tmp_path, stamp, "Go ahead"))
        view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
        return view, next(row for row in view.request["conversation"]["rows"] if row["text"] == "This is what I mean")

    view, entry = opened(2)
    assert _reply(_row(tmp_path, 5, STEP, direction="out"))["address"] == address
    page = view.read_source(entry["ref"])
    assert page["refs"] == [] and page["gaps"] == [{"kind": "reply", "code": "not_found", "ref": entry["ref"]}]
    assert STEP not in json.dumps((page, view.request))
    view, entry = opened(6)
    target, = view.read_source(entry["ref"])["refs"]
    assert view.read_source(target)["text"] == STEP


@pytest.mark.parametrize("stamps", [(32, 21, 33), (23, 23, 23)], ids=["out-of-time-order", "equal-times"])
def test_selected_reply_has_a_page_position_only_if_the_page_holds_it(tmp_path, stamps):
    before = _row(tmp_path, 1, "Before the original", direction="out")
    old = _row(tmp_path, 81, "Original proposal", direction="out")
    after = _row(tmp_path, 2, "After the original", direction="out")
    for i in range(work_sources._PAGE_ROWS - 3):
        _row(tmp_path, 40 + i, "Other discussion", direction="out")
    trio = [
        _row(tmp_path, stamp, text, direction=direction, client_message_id=f"trio-{i}")
        for i, (stamp, text, direction) in enumerate(zip(stamps, ("A: two lines", "B: a refactor", "Skip B"),
                                                         ("out", "out", "in")))
    ]
    near_task = _send(tmp_path, _row(tmp_path, 100, "Do it after all", reply_to=_reply(trio[1])))
    far_task = _send(tmp_path, _row(tmp_path, 101, "Go back to the original", reply_to=_reply(old)))
    near, far = [work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
                 for task in (near_task, far_task)]
    page = near.request["conversation"]
    assert page["next"] and [r["text"] for r in page["rows"][-3:]] == [r["text"] for r in trio]
    assert page["rows"][-2]["ref"] == near.request["work"]["reply_to"]
    assert "out_of_page" not in page["rows"][-2]

    page = far.request["conversation"]
    linked, = [r for r in page["rows"] if r.get("out_of_page") is True]
    assert linked["ref"] == far.request["work"]["reply_to"] and linked["text"] == old["text"]
    assert [r["text"] for r in page["rows"][-4:-1]] == [r["text"] for r in trio]
    prior = json.loads(far.read_source(page["next"])["text"])
    assert [r["text"] for r in prior[:3]] == [r["text"] for r in (before, old, after)]
    assert prior[1]["ref"] == linked["ref"] and "out_of_page" not in prior[1]


def test_bare_followup_can_page_back_and_follow_selected_old_reply(tmp_path, monkeypatch):
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.contracts.model_routing import source_page

    earlier = _row(tmp_path, 0, "What should we change?")
    initial = _row(tmp_path, 1, "Preserve 💡 the **old interface**.", direction="out", reply_to=_reply(earlier))
    for i in range(2, 75):
        _row(tmp_path, i, f"Intervening {i}", direction="out")
    reply = ingress_reply(tmp_path, {"reply_to": _reply(initial)["address"], "reply_excerpt": {
        "text": "old interface", "start_utf16": len("Preserve 💡 the ".encode("utf-16-le")) // 2}}, route_work=True)
    discussion = _row(tmp_path, 75, "This is the one we settled on", reply_to=stored_reply(reply))
    work = _send(tmp_path, _row(tmp_path, 76, "Go ahead"))
    probes, lookups = [], []
    real_probe, resolve = dialogue_store.probe_rows, work_sources.resolve_history_row

    def monitor(*args, **kwargs):
        result = real_probe(*args, **kwargs)
        probes.append((args, kwargs, len(result)))
        return result

    def resolve_link(root, address):
        lookups.append(address)
        return resolve(root, address)

    monkeypatch.setattr(dialogue_store, "probe_rows", monitor)
    monkeypatch.setattr(work_sources, "resolve_history_row", resolve_link)
    view = work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=["conversation"])
    shallow = view.request["conversation"]
    near = next(r for r in shallow["rows"] if r["text"] == discussion["text"])
    assert shallow["next"] and near["has_reply"] is True
    assert all("has_reply" not in r for r in shallow["rows"] if r is not near)
    assert "old interface" not in json.dumps(shallow) and not lookups
    assert not {"refs", "reply_to", "reply_excerpt"}.intersection(near)
    page = source_page(view.read_source(near["ref"]))
    assert page["kind"] == "message" and page["text"] == discussion["text"]
    assert page["reply_excerpt"] == "old interface" and lookups == [_reply(initial)["address"]]
    exact, = page["refs"]
    target = view.read_source(exact)
    assert target["text"] == initial["text"] and "reply_excerpt" not in target
    assert lookups == [_reply(initial)["address"], _reply(earlier)["address"]]
    assert view.read_source(target["refs"][0])["text"] == earlier["text"]
    _row(tmp_path, 77, "Not in this invocation", direction="out")
    # Read the original snapshots even though another owner message was appended in the meantime.
    visited, cursor = [], shallow["next"]
    while cursor:
        page = view.read_source(cursor)
        assert page["kind"] == "conversation"
        visited.extend(json.loads(page["text"]))
        cursor = page["previous"]
    assert next(r for r in visited if r["text"] == initial["text"])["has_reply"] is True
    assert any(r["text"] == "Intervening 48" for r in visited)
    assert not any("Not in this invocation" in r["text"] for r in visited)
    page_reads = [entry for entry in probes if entry[1].get("max_bytes") is not None]
    assert len(page_reads) > 1 and all(n <= work_sources._PAGE_ROWS for _, _, n in page_reads)


def test_published_quiz_decision_reaches_reader_from_far_away(tmp_path, monkeypatch):
    secret = 'sample "quoted"\\value\nsecond line'
    monkeypatch.setattr(work_sources, "configured_secret_values", lambda: (secret,))
    question = f"Which module? 💡\n\nOwner's words: a quote in the card.\n\nExample: {secret}"
    comment = f"Also keep history.\n\nWith this value: {secret}"
    card = _row(tmp_path, 1, question, direction="out", type="quiz", task_id=ASKER,
                client_message_id=f"quiz_publication:{ASKER}:{QUIZ}",
                quiz={"quiz_id": QUIZ, "question": question, "options": ["UI", "Storage"],
                      "option_details": ["Use Settings", "Fix the journal"], "stake": "User data"})
    for i in range(2, 45):
        _row(tmp_path, i, "Unrelated chat", direction="out")
    _row(tmp_path, 45, "host display", direction="out", type="quiz_answer", source="owner_quiz_answer", task_id=ASKER,
         client_message_id=f"quiz_answer:{ASKER}:{QUIZ}",
         quiz={"quiz_id": QUIZ, "state": "answered", "answered_index": 1, "comment": comment,
               "reply_excerpt": {"text": f"Example: {secret}", "start_utf16": None}})
    work = _send(tmp_path, _row(tmp_path, 46, "Go ahead", reply_to=_reply(card)))
    view = work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=["decisions"])
    assert view.request["conversation"]["rows"] == []
    decision, = view.request["decisions"]
    assert view.request["work"]["reply_to"] == decision["ref"]
    assert decision["opening"] is False  # the current reply cites this past act
    assert "after_order" not in decision
    assert decision["question"] == (question.replace(secret, "***") +
                                    "\n1. UI (Use Settings)\n2. Storage (Fix the journal)\nStake: User data")
    assert "pressed option 2" in decision["answer"] and decision["answer"].endswith(
        comment.replace(secret, "***") + " (host record: the owner's Reply quotes this part of the card, as their client reports it: \"Example: ***\")")
    assert "Unrelated chat" not in json.dumps(view.request)
    assert view.read_source(decision["ref"])["kind"] == "decision"
    full = {field: decision[field] for field in ("question", "answer")}
    assert json.loads(_read_all(view, decision["ref"], size=17)) == full
    assert "Also keep history" not in full["question"] and "a quote in the card" not in full["answer"]
    hidden = work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=[])
    assert not hidden.request["decisions"] and not hidden.request["work"]["reply_to"]
    assert {"kind": "reply", "code": "not_permitted"} in hidden.request["gaps"]
    messages_only = work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=["conversation"])
    assert not messages_only.request["decisions"] and not messages_only.request["work"]["reply_to"]
    assert {"kind": "decisions", "code": "not_permitted"} in messages_only.request["gaps"]
    assert "Fix the journal" not in json.dumps(messages_only.request)
    assert "Also keep history" not in json.dumps(messages_only.request)

    for i in range(work_sources._PAGE_ROWS):
        _row(tmp_path, 47 + i, "More recent dialogue", direction="out")
    later = _send(tmp_path, _row(tmp_path, 100, "As before"))
    history = work_sources.open_work_sources(later, ctx=_ctx(tmp_path, later), reads=["conversation", "decisions"])
    assert not history.request["decisions"]
    page = history.read_source(history.request["conversation"]["next"])
    (answer_row,) = [row for row in json.loads(page["text"]) if row.get("refs") == [row["ref"]]]
    assert answer_row["truncated"] and answer_row["text"] == decision["answer"]
    assert answer_row["ref"] in page["refs"]
    assert json.loads(_read_all(history, answer_row["ref"], size=31)) == full


@pytest.mark.parametrize("answer_first", [True, False], ids=["before-correction", "after-correction"])
def test_on_demand_late_decision_orders_against_unchanged_captured_correction(tmp_path, answer_first):
    card = _row(tmp_path, 1, "Which module?", direction="out", type="quiz", task_id=ASKER,
                client_message_id=f"quiz_publication:{ASKER}:{QUIZ}",
                quiz={"quiz_id": QUIZ, "question": "Which module?", "options": ["UI", "Storage"]})
    message = _row(tmp_path, 2, "I prefer the first", reply_to=_reply(card))
    task = _send(tmp_path, _row(tmp_path, 3, "Have a look"))

    def answer():
        _row(tmp_path, 5, "host answer display", direction="out", type="quiz_answer", source="owner_quiz_answer",
             task_id=ASKER, client_message_id=f"quiz_answer:{ASKER}:{QUIZ}",
             quiz={"quiz_id": QUIZ, "state": "answered", "answered_index": 1, "answered_at": _stamp(5)})

    if answer_first:
        answer()
    correction = _row(tmp_path, 5, "Actually keep the first option")
    task["metadata"]["owner_corpus"] = [{**owner_row_source(correction)[0], "source": "direct_incoming"}]
    if not answer_first:
        answer()
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation", "decisions"])
    assert view.request["decisions"] == []
    indexed, = view.request["corrections"]
    assert indexed["after_order"] == 1
    earlier = next(row for row in view.request["conversation"]["rows"] if row["text"] == message["text"])
    ref, = view.read_source(earlier["ref"])["refs"]
    decision = view.read_source(ref, limit=11)
    assert (decision["kind"], decision["ts"], decision["after_opening"]) == ("decision", indexed["ts"], True)
    assert decision["after_slot"] == (0 if answer_first else 1) and "after_order" not in decision
    assert "pressed option 2" in json.loads(_read_all(view, ref))["answer"]
    assert view.read_source("work")["sources"]["corrections"][0]["after_order"] == 1


def test_reply_to_an_open_card_keeps_the_terms_without_making_a_choice(tmp_path):
    from ouroboros.chat_references import ingress_reply

    card = _row(tmp_path, 1, "Which module?", direction="out", type="quiz", task_id=ASKER,
                client_message_id=f"quiz_publication:{ASKER}:{QUIZ}",
                quiz={"quiz_id": QUIZ, "state": "open", "question": "Which module?",
                      "options": [{"label": "UI", "detail": "Use Settings"}, {"label": "Storage", "detail": "Fix the journal"}],
                      "stake": "Preserve user data", "assumption": "Keep the current layout"})
    reply = ingress_reply(tmp_path, {"reply_to": _reply(card)["address"]}, route_work=True)
    task = _send(tmp_path, _row(tmp_path, 2, "Please explain the second one", reply_to=reply))
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["decisions"])
    ref = view.request["work"]["reply_to"]
    assert ref and view.request["decisions"] == [] and view.request["conversation"]["rows"] == []
    terms = view.read_source(ref)
    assert terms["kind"] == "question" and terms["text"] == (
        "Which module?\n1. UI (Use Settings)\n2. Storage (Fix the journal)\n"
        "Stake: Preserve user data\nIf unanswered: Keep the current layout")
    assert view.request["work"]["text"] == "Please explain the second one"
    with_history = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation", "decisions"])
    linked, = with_history.request["conversation"]["rows"]
    assert linked["ref"] == with_history.request["work"]["reply_to"] and linked["out_of_page"] is True
    hidden = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
    assert hidden.request["work"]["reply_to"] is None and "Fix the journal" not in json.dumps(hidden.request)


@pytest.mark.parametrize(("opening", "comment", "index", "with_file"), [
    pytest.param("late", "", 1, False, id="late-press"),
    pytest.param("selected", "", 1, False, id="owner-source-press"),
    pytest.param("selected", "  Keep the margins.  ", 1, False, id="owner-source-comment"),
    pytest.param("late", "Use a third layout.", None, False, id="free-text-without-choice"),
    pytest.param("late", "", None, True, id="file-without-choice-or-words"),
    pytest.param("late", "Keep the margins.", 1, True, id="choice-comment-and-file"),
])
def test_start_on_a_quiz_answer_keeps_the_published_terms_and_choice(tmp_path, monkeypatch, opening, comment, index,
                                                                   with_file):
    import asyncio

    from ouroboros.chat_uploads import store_upload
    from ouroboros.gateway import task_decision
    from ouroboros.owner_quiz import record_asked
    from ouroboros.tools.control_routing import _selected_source_fields
    from supervisor import message_bus, worker_promotion

    bridge = message_bus.LocalChatBridge()
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(task_decision, "_live_root_task", lambda *_args, **_kw: (None, "task_not_live"))
    source = create_project(tmp_path, "source", name="Source Room", settings={})
    target = create_project(tmp_path, "destination", name="Destination Room", settings={})
    chat = source["chat_id"]
    _row(tmp_path, 1, "Other room discussion", chat=target["chat_id"], direction="out")
    title, labels, details = "Which layout?", ["Keep Layout", "Wide Layout"], ["Keep spacing", "Only on the cover"]
    record_asked(tmp_path, ASKER, quiz_id=QUIZ, question=title, options=labels, option_details=details,
                 stake="Preserve the existing pages.", assumption="Keep it meanwhile.", chat_id=chat)
    options = [{"label": label, "detail": detail} for label, detail in zip(labels, details)]
    assert bridge.send_quiz(chat, QUIZ, title, options, task_id=ASKER, assumption="Keep it meanwhile.") == (True, "ok")
    files = [store_upload(b"use the attached layout", "layout.txt", data_dir=tmp_path)[1]] if with_file else None
    code, result = asyncio.run(task_decision.answer_decision(tmp_path, {
        "request_id": "choose-layout", "decision_id": f"quiz:{ASKER}:{QUIZ}",
        **({"option_index": index} if index is not None else {}),
        **({"comment": comment} if comment else {}),
    }, attachments=files))
    assert code == 200 and result["forwarded"] is True, result
    queued = bridge._inbox.get_nowait()
    assert queued["accepted_source_row"]["late_answer"]["quiz_id"] == QUIZ
    assert not queued["accepted_source_row"].get("reply_to")  # the opening links the accepted act, not a UI preview
    ref = message_bus.record_inbound_message(
        bridge, queued, chat_id=chat, user_id=1, client_message_id=queued["client_message_id"],
        text=queued["text"], ts=queued["received_at"],
    )
    assert ref == queued["accepted_source_ref"]
    task = _seed_task(chat, queued["text"], None, None, {**queued["task_metadata"], "origin_message_ref": ref})
    if with_file:
        assert bool(queued["accepted_source_row"].get("text_placeholder")) == (index is None and not comment)
        manifest = stage_task_attachments(tmp_path, task["id"], queued["task_metadata"]["chat_attachment_uploads"])
        task.update(attachment_manifest_projection(tmp_path, task["id"], manifest))
    project = source
    if opening == "selected":
        row = next(dialogue_store.iter_probes(tmp_path, "chat", [("client_message_id", f"quiz_answer:{ASKER}:{QUIZ}")])).row
        fields = _selected_source_fields(_ctx(tmp_path, task, project="source"), row)
        task = {"id": TID, "chat_id": chat, "source": "promote_chat_to_task", "origin_message_ref": fields["source_ref"],
                "objective": "Draft the new layout", "metadata": {"origin_message_snapshot": fields["origin_message_snapshot"]}}
        monkeypatch.setattr(worker_promotion, "_pool", lambda: SimpleNamespace(DRIVE_ROOT=tmp_path))
        assert worker_promotion._admit_project_scope(fields, task, TID, "destination", []) is None
        project = target

    ctx = _ctx(tmp_path, task, project=project["id"])
    view = work_sources.open_work_sources(task, ctx=ctx, reads=["decisions"])
    decision, = view.request["decisions"]
    assert view.request["room"] == {"kind": "project", "name": project["name"]}
    assert view.request["work"]["text"] == comment and view.request["work"]["reply_to"] == decision["ref"]
    assert decision["opening"] is True and decision["author"] == "Ouroboros (question) / Owner (answer)"
    assert "after_order" not in decision
    assert view.request["conversation"] == {"rows": [], "next": None}
    assert "2. Wide Layout (Only on the cover)" in decision["question"]
    assert "Stake: Preserve the existing pages." in decision["question"]
    if index is not None:
        assert "pressed option 2" in decision["answer"] and details[1] in decision["answer"]
        assert "text from the recorded card" in decision["answer"] and (comment or "wrote no words") in decision["answer"]
    elif comment:
        assert decision["answer"] == f"Owner's words: {comment}"
    else:
        assert "answered with an attachment" in decision["answer"] and "without choosing" in decision["answer"]
    if with_file:
        file, = view.request["work"]["attachments"]
        assert file["name"] == "layout.txt" and file["ref"] is None
        granted = work_sources.open_work_sources(task, ctx=ctx, reads=["decisions", "attachments"])
        file, = granted.request["work"]["attachments"]
        assert granted.read_source(file["ref"])["text"] == "use the attached layout"
        from ouroboros.extension_routing import _scoped_request

        scoped = _scoped_request(granted.request, ())
        assert scoped["decisions"] == [] and scoped["work"]["reply_to"] is None
        assert scoped["work"]["attachments"][0]["ref"] is None
        assert "Only on the cover" not in json.dumps(scoped)
    source_page = view.read_source(decision["ref"])
    assert (source_page["kind"], source_page["author"], source_page["complete"]) == (
        "decision", "Ouroboros (question) / Owner (answer)", True)
    assert json.loads(source_page["text"]) == {field: decision[field] for field in ("question", "answer")}
    sources = view.read_source("work")["sources"]
    assert sources["reply_to"] == decision["ref"] and sources["decisions"] == [decision]

    narrowed = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    assert narrowed.request["work"]["text"] == comment and narrowed.request["work"]["reply_to"] is None
    assert not narrowed.request["decisions"] and {"kind": "decisions", "code": "not_permitted"} in narrowed.request["gaps"]
    for absent in (details[1], labels[1], "Other room discussion"):
        assert absent not in json.dumps(narrowed.request)
    with pytest.raises(ValueError, match="^not_found$"):
        narrowed.read_source(decision["ref"])

    # An accepted answer's rendered label or retained snapshot cannot replace an unreadable original card.
    monkeypatch.setattr(work_sources, "published_question", lambda *_args: None)
    missing = work_sources.open_work_sources(task, ctx=ctx, reads=["decisions"])
    assert missing.request["work"]["reply_to"] is None and not missing.request["decisions"]
    assert {"kind": "decisions", "code": "not_found"} in missing.request["gaps"]


def test_selected_start_source_and_destination_project_are_distinct(tmp_path, monkeypatch):
    from ouroboros.tools.control_routing import _selected_source_fields
    from supervisor import message_bus, worker_promotion

    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(broadcast=lambda _frame: None))

    source = create_project(tmp_path, "source", name="Source Room", settings={})
    target = create_project(tmp_path, "destination", name="Destination Room", settings={})
    project_chat, target_chat = source["chat_id"], target["chat_id"]
    plan = _row(tmp_path, 1, "Original proposal in source", chat=project_chat, direction="out")
    moved = _row(tmp_path, 2, "Work speech that belongs in its newly bound Project", chat=project_chat,
                 direction="out", task_id=TID)
    owner = _row(tmp_path, 3, "Yes, implement it", chat=project_chat, reply_to=_reply(plan))
    _row(tmp_path, 4, "An unrelated destination conversation", chat=target_chat, direction="out")
    _row(tmp_path, 5, "New source talk outside selection", chat=project_chat, direction="out")
    home = _send(tmp_path, owner)
    fields = _selected_source_fields(_ctx(tmp_path, home, project="source"), owner)
    # Feed the real Project admission/binding seam with the selected source fields, before queue launch.
    task = {"id": TID, "chat_id": project_chat, "source": "promote_chat_to_task",
            "origin_message_ref": fields["source_ref"], "origin_message_text": fields["source_text"],
            "objective": "Drafted by the running agent", "text": "Drafted by the running agent [ATTACHMENTS]",
            "metadata": {"origin_message_snapshot": fields["origin_message_snapshot"]}}
    monkeypatch.setattr(worker_promotion, "_pool", lambda: SimpleNamespace(DRIVE_ROOT=tmp_path))
    assert worker_promotion._admit_project_scope(fields, task, TID, "destination", []) is None
    assert (task["chat_id"], task["project_id"]) == (target_chat, "destination")
    for shelf, body in (("destination", "use the target layout"), ("source", "source project notes are private here"),
                        ("sibling", "other project material")):
        directory = tmp_path / "projects" / shelf / "knowledge"
        directory.mkdir(parents=True)
        (directory / "layout.md").write_text("---\ntitle: Layout\nsummary: Design notes\n---\n" + body, encoding="utf-8")
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task, project="destination"),
                                          reads=["memory", "conversation"])
    assert view.request["room"] == {"kind": "project", "name": "Destination Room"}
    assert view.request["work"]["text"] == "Yes, implement it"
    assert view.request["work"]["objective"] == "Drafted by the running agent"
    assert view.request["work"]["objective_available"] is True and view.request["work"]["objective_truncated"] is False
    assert [row["text"] for row in view.request["conversation"]["rows"]] == [plan["text"]]
    assert moved["text"] not in json.dumps(view.request)
    note, = view.request["memory"]
    assert note["title"] == "Layout"
    assert "use the target layout" in view.read_source(note["ref"])["text"]
    hook = view.read_source("work")
    assert hook["sources"]["memory"] == [note] and note["ref"] in hook["refs"]
    excerpt = view.read_source(hook["sources"]["conversation"])
    assert json.loads(excerpt["text"])[0]["text"] == plan["text"]
    assert "source project notes" not in json.dumps(view.request)


def test_long_promoted_objective_is_marked_apart_from_actual_opening_text(tmp_path):
    task = _send(tmp_path, _row(tmp_path, 1, "Do it"))
    objective = "Ada, write a small parser.\n" * 450 + "Retain the original header."
    task.update(source="promote_chat_to_task", objective=objective)
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=[])
    work = view.request["work"]
    assert (work["text"], work["truncated"], work["objective_truncated"], work["objective_available"]) == ("Do it", False, True, True)
    portal = view.read_source("work")
    assert portal["sources"]["objective_truncated"] is True and work["objective_ref"] in portal["refs"]
    assert _read_all(view, work["objective_ref"]) == objective


def test_main_conversation_keeps_an_unplanned_gap_across_pages(tmp_path, monkeypatch):
    from ouroboros import dialogue_import
    from tests._dialogue import confirm_first_use, seed

    confirm_first_use(tmp_path)
    first, missing, recent, opening = [
        {"chat_id": chat, "direction": "in", "ts": _stamp(i), "text": text, "client_message_id": f"m-{i}"}
        for i, (chat, text) in enumerate(((1, "First"), (42, "Restored"), (1, "Recent"), (1, "Go on")))]
    # Interrupt the first cutover after rotating chat. A restored segment starting with the
    # same row can occupy the blank line's bytes without moving the opening.
    seed(tmp_path, live={"chat": [first, " " * len(json.dumps(missing)) + "\n", recent, opening]})
    rotate = dialogue_import.rotate_final

    def interrupted(root, stream):
        if stream == "progress":
            raise OSError("interrupted cutover")
        return rotate(root, stream)

    with monkeypatch.context() as stop:
        stop.setattr(dialogue_import, "rotate_final", interrupted)
        with pytest.raises(OSError, match="interrupted cutover"):
            dialogue_import.cutover(tmp_path)
    assert dialogue_store.range_coverage(tmp_path, "chat")["unplanned"]
    assert not dialogue_import.pending_segments(tmp_path)
    work = _send(tmp_path, opening)
    monkeypatch.setattr(work_sources, "_PAGE_ROWS", 1)
    view = work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=["conversation"])
    page = view.request["conversation"]
    gap = {"kind": "conversation", "code": "history_incomplete"}
    assert [row["text"] for row in page["rows"]] == ["Recent"] and gap in view.request["gaps"]
    seed(tmp_path, archives={"chat_20000101T000000.jsonl": [first, missing]})
    assert dialogue_import.run_dialogue_import(tmp_path)["state"] == "done"
    older = view.read_source(page["next"])
    assert [row["text"] for row in json.loads(older["text"])] == ["First"] and gap in older["gaps"]
    fresh = work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=["conversation"])
    restored = fresh.read_source(fresh.request["conversation"]["next"])
    assert [row["text"] for row in json.loads(restored["text"])] == ["Restored"] and not restored["gaps"]


def test_main_conversation_keeps_a_first_bridge_row_imported_between_pages(tmp_path, monkeypatch):
    from ouroboros import dialogue_import
    from tests._dialogue import seed

    chat = create_project(tmp_path, "reserved", settings={})["chat_id"]
    seed(tmp_path, archives={"chat_20260901T000000.jsonl": [
        {"chat_id": 42, "direction": "in", "ts": _stamp(-1), "text": "New address"},
        {"chat_id": chat, "direction": "in", "ts": _stamp(0), "text": "From the archive",
         "source": "skill:telegram", "client_message_id": f"tg:123:{chat}:7"},
    ]})
    dialogue_import.cutover(tmp_path)
    _row(tmp_path, 1, "Before")
    _row(tmp_path, 2, "Now")
    work = _send(tmp_path, _row(tmp_path, 3, "Go on"))
    monkeypatch.setattr(work_sources, "_PAGE_ROWS", 1)
    view = work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=["conversation"])
    first = view.request["conversation"]
    assert [row["text"] for row in first["rows"]] == ["Now"] and first["next"]
    assert dialogue_import.pending_segments(tmp_path)
    assert dialogue_import.run_dialogue_import(tmp_path)["state"] == "done"
    second = view.read_source(first["next"])
    assert [row["text"] for row in json.loads(second["text"])] == ["Before"] and second["previous"]
    assert not second["gaps"]  # this page is wholly above the frontier
    third = view.read_source(second["previous"])
    assert [row["text"] for row in json.loads(third["text"])] == ["From the archive"]
    # The original invocation cannot certify a complete address list. A fresh one has the extra chat.
    assert {"kind": "conversation", "code": "history_incomplete"} in third["gaps"]
    monkeypatch.setattr(work_sources, "_PAGE_ROWS", 10)
    fresh = work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work), reads=["conversation"])
    assert [row["text"] for row in fresh.request["conversation"]["rows"]] == [
        "New address", "From the archive", "Before", "Now"]
    assert not any(gap["kind"] == "conversation" for gap in fresh.request["gaps"])


def test_telegram_physical_collision_and_directed_reply_keep_separate_logical_pages(tmp_path, monkeypatch):
    from supervisor import message_bus
    from tests.test_chat_references import _bot_message, _drain, _reply_world, _route, _web_bridge

    bridge, _ = _web_bridge(tmp_path, monkeypatch)
    project = _reply_world(tmp_path)
    chat = project["chat_id"]

    def physical(mid, words):
        row, _ = message_bus.accept_local_message(bridge, tmp_path, words, chat_id=chat, user_id=chat,
                                                  client_message_id=f"tg:123:{chat}:{mid}", source="skill:telegram",
                                                  transport={"kind": "telegram", "conversation_id": str(chat), "bot_id": "123"})
        return row

    physical(10, "Older physical owner words")
    _drain(bridge)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    meta, _ = owner_row_source(physical(11, "A physical opener"))
    _drain(bridge)
    message_bus.send_with_budget(chat, "Physical owner's answer", task_id="ordinary-turn", progress_meta={"origin_message_ref": meta})
    _row(tmp_path, 2, "Private Project words", chat=chat, direction="out")
    _row(tmp_path, 3, "Main conversation", direction="out")
    opening = physical(12, "Finish it")
    started, _, _ = _route(bridge, tmp_path, monkeypatch, opening, chat=chat)
    ((args, settings),) = started
    assert args[0] == chat and not settings["task_metadata"].get("project_id")
    ordinary = _send(tmp_path, opening)
    view = work_sources.open_work_sources(ordinary, ctx=_ctx(tmp_path, ordinary), reads=["conversation"])
    assert view.request["room"] == {"kind": "main", "name": "Main"}
    assert [row["text"] for row in view.request["conversation"]["rows"]] == [
        "Older physical owner words", "A physical opener", "Physical owner's answer", "Main conversation"]

    opening = _bot_message(bridge, tmp_path, "task:helper", mid=13, text="And for the project?")
    started, _, _ = _route(bridge, tmp_path, monkeypatch, opening)
    ((args, settings),) = started
    assert args[0] == chat and settings["task_metadata"]["project_id"] == project["id"]
    directed = _send(tmp_path, opening)
    directed.update(chat_id=chat, project_id=project["id"])
    view = work_sources.open_work_sources(directed, ctx=_ctx(tmp_path, directed, project=project["id"]), reads=["conversation"])
    assert view.request["room"] == {"kind": "project", "name": project["name"]}
    assert [row["text"] for row in view.request["conversation"]["rows"]] == ["Private Project words"]


def test_project_pages_find_rows_written_in_main_before_a_move(tmp_path):
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import write_task_result

    project = create_project(tmp_path, "survey", name="Survey notes", settings={})
    other = create_project(tmp_path, "maps", settings={})
    chat = project["chat_id"]
    opening = _row(tmp_path, 1, "Begin the survey")
    root = _row(tmp_path, 2, "Root discussion before the move", direction="out", task_id=TID)
    child_id = "e234567890abcdef"
    write_task_result(tmp_path, child_id, "running", chat_id=1, parent_task_id=TID, root_task_id=TID)
    child = _row(tmp_path, 3, "Child discussion before the move", direction="out", task_id=child_id)
    _row(tmp_path, 4, "Unrelated Main words", direction="out")
    _row(tmp_path, 5, "Unrelated Project words", chat=other["chat_id"], direction="out")
    ref, text = owner_row_source(opening)
    bind_task_to_project(tmp_path, TID, project["id"], chat, origin={"ref": ref, "text": text})
    recent = [_row(tmp_path, n, f"Survey point {n}", chat=chat, direction="out")
              for n in range(6, 6 + work_sources._PAGE_ROWS + 1)]
    task = _send(tmp_path, _row(tmp_path, 100, "Use the prior survey plan", chat=chat))
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task, project=project["id"]), reads=["conversation"])
    page = view.request["conversation"]
    assert [item["text"] for item in page["rows"]] == [item["text"] for item in recent[1:]]
    earlier = view.read_source(page["next"])
    assert [item["text"] for item in json.loads(earlier["text"])] == [item["text"] for item in (opening, root, child, recent[0])]
    assert earlier["previous"] is None


def test_cross_room_link_and_unproved_opening_are_gaps_not_prose(tmp_path):
    from ouroboros.chat_references import ingress_reply, stored_reply

    a = create_project(tmp_path, "alpha", settings={})["chat_id"]
    b = create_project(tmp_path, "beta", settings={})["chat_id"]
    target = _row(tmp_path, 1, "Private text of another project", direction="out", chat=b)
    captured = ingress_reply(tmp_path, {"reply_to": _reply(target)["address"],
                                        "reply_excerpt": {"text": "Private text", "start_utf16": 0}})
    owner = _row(tmp_path, 2, "Go ahead", chat=a, reply_to=stored_reply(captured))
    work = _send(tmp_path, owner)
    ctx = _ctx(tmp_path, work, project="alpha")
    view = work_sources.open_work_sources(work, ctx=ctx, reads=["conversation"])
    assert view.request["work"]["reply_to"] is None and view.request["work"]["reply_excerpt"] is None
    assert {"kind": "reply", "code": "not_found"} in view.request["gaps"]
    assert "Private text" not in json.dumps(view.request)
    followup = _send(tmp_path, _row(tmp_path, 3, "As discussed", chat=a))
    history = work_sources.open_work_sources(followup, ctx=_ctx(tmp_path, followup, project="alpha"),
                                             reads=["conversation"])
    previous, = history.request["conversation"]["rows"]
    assert previous["text"] == owner["text"] and previous["has_reply"] is True
    page = history.read_source(previous["ref"])
    assert page["refs"] == [] and "reply_excerpt" not in page
    assert {"kind": "reply", "code": "not_found", "ref": previous["ref"]} in page["gaps"]
    assert "Private text" not in json.dumps((history.request, page))
    work["origin_message_ref"]["row_sha256"] = "0" * 64
    view = work_sources.open_work_sources(work, ctx=ctx, reads=["conversation"])
    assert view.request["conversation"]["rows"] == [] and view.request["work"]["text"] == ""
    assert {"kind": "origin", "code": "not_found"} in view.request["gaps"]


def test_only_addressed_mail_reads_and_does_not_acknowledge(tmp_path):
    task = _send(tmp_path, _row(tmp_path, 1, "Implement the change"))
    recorded = _row(tmp_path, 2, "Use the reviewed settings")
    mail = _mailbox_path(tmp_path, task["id"])
    mail.parent.mkdir(parents=True)
    mail.write_text("\n".join(json.dumps(row) for row in (
        {"msg_id": "a", "kind": "owner_text", "ts": _stamp(8), "text": "Keep compatibility too"},
        {"msg_id": "b", "kind": "task_message", "ts": _stamp(3), "text": "Peer advice"},
        {"msg_id": "c", "ts": _stamp(4), "text": "No reliable author type"},
        {"msg_id": "d", "kind": "owner_text", "ts": _stamp(9), "text": "Mailbox rendering",
         "origin_message_ref": owner_row_source(recorded)[0]},
        {"msg_id": "e", "kind": "owner_text", "ts": _stamp(7), "text": "Keep the export too"},
    )) + "\n", encoding="utf-8")
    before = mail.read_bytes()
    _row(tmp_path, 5, "Elsewhere, unrelated to this work")
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
    assert [row["text"] for row in view.request["corrections"]] == [
        recorded["text"], "Keep compatibility too", "Keep the export too"]
    assert [row.get("after_order") for row in view.request["corrections"]] == [1, None, None]
    assert "Elsewhere" not in json.dumps(view.request)
    hidden = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["decisions"])
    assert not hidden.read_source("work")["sources"]["corrections"]
    assert mail.read_bytes() == before and drain_owner_entries(tmp_path, task["id"])[0]["msg_id"] == "a"


def test_host_direct_work_reply_contributes_exact_words_and_selection_not_passive_copies(tmp_path):
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.owner_relay import owner_quote, write_relay

    task = _send(tmp_path, _row(tmp_path, 1, "Let's plan"))
    proposal = _row(tmp_path, 2, "Keep the original labels", direction="out", task_id=task["id"])
    selected = stored_reply(ingress_reply(tmp_path, {"reply_to": _reply(proposal)["address"],
                                                     "reply_excerpt": {"text": "original labels", "start_utf16": 9}},
                                          route_work=True))
    addressed = _row(tmp_path, 3, "Proceed with that version", reply_to=selected)
    passive = _row(tmp_path, 4, "Unrelated but also authored")
    for row, routed in ((addressed, True), (passive, False)):
        digest = owner_row_source(row)[0]["row_sha256"]
        _, fresh = write_relay(tmp_path, task["id"], relay_id=f"work-reply:{digest}", note="",
                               quotes=[owner_quote(tmp_path, row)], chat_id=1, teller_task_id="",
                               work_reply=True, host_carried=None if routed else {"went_to": "routed:head"})
        assert fresh
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
    correction, = view.request["corrections"]
    assert (correction["text"], correction["author"], correction["reply_excerpt"], correction["after_order"]) == (
        addressed["text"], "Owner", "original labels", 1)
    assert view.read_source(correction["reply_to"])["text"] == proposal["text"]
    hidden = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["decisions"])
    assert not hidden.request["corrections"]
    assert passive["text"] not in json.dumps(view.request)


def test_addressed_live_presses_keep_only_sealed_card_terms_in_decisions(tmp_path):
    from ouroboros.owner_mailbox import KIND_CARD_INPUT
    from supervisor.card_delivery import card_identity

    card_id = "card_" + "a4" * 8
    card = _row(tmp_path, 1, "Transport fallback only", direction="out", task_id=ASKER, type="card",
                card=card_identity({"card_id": card_id, "title": "Current layout", "kind": "components", "revision": 1}))
    task = _send(tmp_path, _row(tmp_path, 2, "Draft the layout"))
    for request, label, in_chat in (("second", "Accept wide layout", True), ("third", "Keep a backup", False)):
        press = {"task_id": ASKER, "card_id": card_id, "request_id": request,
                 "submission": {"label": label, "title": "Current layout", "values": {}, "form": False, "at": _stamp(3)}}
        client = f"card_input:{card_id}:{request}"
        if in_chat:
            row = _row(tmp_path, 3, "Forwarded press bubble", reply_to=_reply(card), ingress_accepted=True,
                       client_message_id=client, card_press=press)
            kwargs = {"client_message_id": client, "origin_message_ref": owner_row_source(row)[0]}
        else:
            kwargs = {"kind": KIND_CARD_INPUT, "card_delivery": {"card_id": card_id, "request_id": request,
                                                                  "canonical_root": str(tmp_path)}}
        assert write_owner_message(tmp_path, "Host rendering only", task["id"], msg_id=client, card_press=press, **kwargs)
    ctx = _ctx(tmp_path, task)
    view = work_sources.open_work_sources(task, ctx=ctx, reads=["decisions"])
    second, third = view.request["decisions"]
    assert [(item["opening"], item["after_opening"], item.get("after_order")) for item in (second, third)] == [
        (False, True, 1), (False, True, None)]
    assert [item["question"] for item in (second, third)] == ["Current layout\nAccept wide layout", "Current layout\nKeep a backup"]
    assert all("wrote no words" in item["answer"] and f"task {ASKER}" in item["answer"] for item in (second, third))
    assert view.read_source(second["ref"])["after_order"] == 1
    unplaced = view.read_source(third["ref"])
    assert unplaced["after_opening"] is True and not {"after_order", "after_slot"} & unplaced.keys()
    hidden = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    assert not hidden.request["decisions"] and not hidden.request["corrections"]
    assert {"kind": "decisions", "code": "not_permitted"} in hidden.request["gaps"]
    assert all(item not in json.dumps((view.request, hidden.request)) for item in (
        "Transport fallback only", "Forwarded press bubble", "Host rendering only"))


@pytest.mark.parametrize(("comment", "stamps"), [
    pytest.param("", (6, 7), id="wordless"),
    pytest.param("Keep the old layout too", (7, 6), id="comment-and-out-of-order-timestamps"),
])
def test_owner_corpus_and_late_mail_keep_recorded_correction_order_and_separate_decisions(tmp_path, comment, stamps):
    from ouroboros.quiz_input_facts import late_answer_message_id, late_answer_owner_text
    from ouroboros.server_owner_routing import mailbox_attachment_note

    plan = _row(tmp_path, 0, "Audit the export", direction="out")
    task = _send(tmp_path, _row(tmp_path, 1, "Implement the change"))
    _row(tmp_path, 2, "Which module?", direction="out", type="quiz", task_id=ASKER,
         client_message_id=f"quiz_publication:{ASKER}:{QUIZ}",
         quiz={"quiz_id": QUIZ, "question": "Which module?", "options": ["UI", "Storage"]})
    answer = {"quiz_id": QUIZ, "state": "answered", "options": ["UI", "Storage"], "answered_index": 1,
              "comment": comment, "publication_chat_id": 1, "publication_evidence": "pre_exposure",
              "answered_after_terminal": True}
    late = {"task_id": ASKER, "quiz_id": QUIZ, "answer_snapshot": {"task_id": ASKER, "quiz": answer}}
    ordinary = _row(tmp_path, 4, "Run the short checks first")
    chosen = _row(tmp_path, 3, late_answer_owner_text(answer), late_answer=late,
                  client_message_id=late_answer_message_id(ASKER, QUIZ))
    host = _row(tmp_path, 5, "The host closed an internal slot", host_fact=True)
    mail_only = _row(tmp_path, stamps[0], "Skip the audit", reply_to=_reply(ordinary))
    corpus_only = _row(tmp_path, stamps[1], "Run the audit after all", reply_to=_reply(plan))
    choice_ref, choice_text = owner_row_source(chosen)
    ordinary_ref, ordinary_text = owner_row_source(ordinary)
    task["metadata"]["owner_corpus"] = [
        {**choice_ref, "source": "owner_mailbox", "mail_kind": "owner_text", "content": choice_text},
        {**owner_row_source(host)[0], "source": "direct_incoming", "content": host["text"]},
        {**ordinary_ref, "source": "direct_incoming", "content": "A rendered corpus copy is not the source"},
        {**owner_row_source(corpus_only)[0], "source": "direct_incoming", "content": corpus_only["text"]},
    ]
    sample = tmp_path / "example.txt"
    sample.write_bytes(b"Synthetic evidence")
    staged = stage_task_attachments(tmp_path, task["id"], [{"path": str(sample), "label": sample.name}])
    appendix = mailbox_attachment_note(attachment_manifest_projection(tmp_path, task["id"], staged))
    assert staged[0]["abs_path"] in appendix
    assert write_owner_message(tmp_path, choice_text + appendix, task["id"], msg_id="late",
                               client_message_id=chosen["client_message_id"], origin_message_ref=choice_ref,
                               late_answer=late, attachment_manifest=staged)
    assert write_owner_message(tmp_path, ordinary_text + appendix, task["id"], msg_id="ordinary",
                               client_message_id=ordinary["client_message_id"], origin_message_ref=ordinary_ref,
                               attachment_manifest=staged)
    mail_ref, mail_text = owner_row_source(mail_only)
    assert write_owner_message(tmp_path, mail_text + appendix, task["id"], msg_id="mail-only",
                               client_message_id=mail_only["client_message_id"], origin_message_ref=mail_ref,
                               attachment_manifest=staged)
    assert write_owner_message(tmp_path, "Unavailable delivery" + appendix, task["id"], msg_id="unproved",
                               origin_message_ref={**choice_ref, "row_sha256": "0" * 64},
                               late_answer=late, attachment_manifest=staged)
    assert write_owner_message(tmp_path, "Legacy file report" + appendix, task["id"], msg_id="file-report",
                               attachment_manifest=staged)

    limited = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
    corrections = limited.request["corrections"]
    expected = [ordinary, mail_only, corpus_only]
    assert [(row["text"], row["author"], row["ts"]) for row in corrections] == [
        (row["text"], "Owner", row["ts"]) for row in expected]
    assert [row["after_order"] for row in corrections] == [1, 2, 3]  # the hidden act occupies no slot
    assert [limited.read_source(row["ref"])["text"] for row in corrections] == [row["text"] for row in expected]
    for correction, target in zip(corrections[1:], (ordinary, plan)):
        exact = correction["reply_to"]
        assert limited.read_source(correction["ref"])["refs"] == [exact]
        assert limited.read_source(exact)["text"] == target["text"]
    assert limited.request["decisions"] == []
    for withheld in (choice_text, "Storage", str(tmp_path), host["text"], "Unavailable delivery", "Legacy file report"):
        assert withheld not in json.dumps(limited.request)

    granted = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation", "decisions"])
    decision, = granted.request["decisions"]
    assert "pressed option 2" in decision["answer"] and (comment or "wrote no words") in decision["answer"]
    assert decision["after_opening"] is True and decision["after_order"] == 2
    assert [row["text"] for row in granted.request["corrections"]] == [row["text"] for row in expected]
    assert [row["after_order"] for row in granted.request["corrections"]] == [1, 3, 4]
    portal = granted.read_source("work")["sources"]
    assert portal["decisions"] == [decision] and portal["corrections"] == granted.request["corrections"]
    assert str(tmp_path) not in granted.read_source(decision["ref"])["text"]


def test_a_live_answer_the_starting_run_held_is_one_later_decision(tmp_path):
    opening = _row(tmp_path, 1, "Plan the migration")
    _row(tmp_path, 2, "Which store?", direction="out", type="quiz", task_id=ASKER,
         client_message_id=f"quiz_publication:{ASKER}:{QUIZ}",
         quiz={"quiz_id": QUIZ, "question": "Which store?",
               "options": [{"label": "SQLite", "detail": "One file"}, {"label": "Postgres", "detail": "A server"}]})
    answer = _row(tmp_path, 3, "host display", direction="out", type="quiz_answer", source="owner_quiz_answer",
                  task_id=ASKER, client_message_id=f"quiz_answer:{ASKER}:{QUIZ}",
                  quiz={"quiz_id": QUIZ, "state": "answered", "answered_index": 1, "comment": "Keep backups"})
    task = _send(tmp_path, opening)
    address, card_id = row_address(answer), "card_" + "d4" * 8
    # start_task carries these by value: the answer the starting run held, then the same act without its row,
    # and a living card's press that arrived by mail alone.
    held = {"source": "owner_quiz_answer", "content": "Keep backups", "source_task_id": ASKER, "quiz_id": QUIZ}
    corpus = task["metadata"]["owner_corpus"] = [
        {**held, "chat_id": "1", "row_sha256": address["row_sha256"], "ts": address["ts"]},
        {**held, "received": _stamp(3)},
        {"source": "owner_press", "content": "Approve", "source_task_id": ASKER, "received": _stamp(4),
         "msg_id": f"card_input:{card_id}:r1", "reply_to": {"address": f"card {card_id} of task {ASKER}",
                                                           "card_id": card_id}},
    ]
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation", "decisions"])
    decision, = view.request["decisions"]
    assert (decision["opening"], decision["after_opening"]) == (False, True)
    assert "2. Postgres (A server)" in decision["question"]
    assert "pressed option 2" in decision["answer"] and decision["answer"].endswith("Keep backups")
    assert view.request["work"]["text"] == "Plan the migration" and view.request["corrections"] == []
    assert {"kind": "decisions", "code": "not_found"} in view.request["gaps"]  # the mailed press binds to no row
    assert "Approve" not in json.dumps(view.request)
    messages = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
    assert messages.request["decisions"] == [] and messages.request["corrections"] == []
    assert {"kind": "decisions", "code": "not_permitted"} in messages.request["gaps"]
    for withheld in ("Postgres", "A server", "Keep backups", "Approve"):
        assert withheld not in json.dumps(messages.request)
    # A held act names its own question and asker; another question is never read into it.
    task["metadata"]["owner_corpus"] = [{**corpus[0], "quiz_id": "d234567890abcdef"}]
    foreign = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation", "decisions"])
    assert foreign.request["decisions"] == [] and {"kind": "decisions", "code": "not_found"} in foreign.request["gaps"]


@pytest.mark.parametrize("form", [False, True], ids=["button", "form-with-typed-field"])
def test_a_late_press_on_a_living_card_opens_as_its_decision_not_as_owner_words(tmp_path, form):
    from ouroboros.card_store import owner_press_text
    from supervisor.card_delivery import card_identity

    card_id, values = "card_" + "a1" * 8, ({"note": "Ship on Friday", "pace": "slow"} if form else {})
    fallback = "Release plan\nFallback-only condition: only on the violet staircase."
    card = _row(tmp_path, 1, fallback, direction="out", task_id=ASKER, type="card",
                card=card_identity({"card_id": card_id, "title": "Release plan", "kind": "components", "revision": 1}))
    earlier = _row(tmp_path, 2, "Explain the wording", reply_to=_reply(card))
    snapshot = {"label": "Approve", "title": "Release plan", "values": values, "form": form, "at": _stamp(2),
                **({"entered": ["note"]} if form else {})}
    press = _row(tmp_path, 3, owner_press_text("Approve", values), reply_to=_reply(card),
                 card_press={"task_id": ASKER, "card_id": card_id, "request_id": "r1", "submission": snapshot},
                 client_message_id=f"card_input:{card_id}:r1")
    task = _send(tmp_path, press)
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation", "decisions"])
    work, (decision,) = view.request["work"], view.request["decisions"]
    assert work["text"] == ("Ship on Friday" if form else "")  # only a field recorded as typed is the owner's
    assert (decision["opening"], decision["after_opening"]) == (True, False)
    assert decision["question"] == "Release plan\nApprove" and decision["ts"]
    assert "«Approve»" in decision["answer"] and f"task {ASKER}" in decision["answer"]
    if form:  # the kept proposal stays submitted data beside the typed words
        assert "Owner's words: Ship on Friday" in decision["answer"]
        assert '"pace": "slow"' in decision["answer"] and '["note"]' in decision["answer"]
    else:
        assert "wrote no words" in decision["answer"]
    assert json.loads(_read_all(view, decision["ref"], size=13)) == {k: decision[k] for k in ("question", "answer")}
    assert work["reply_to"] == decision["ref"] and work["reply_excerpt"] is None
    portal = view.read_source("work")
    assert portal["sources"]["decisions"] == [decision] and portal["refs"].count(decision["ref"]) == 1
    assert "violet staircase" not in json.dumps(view.request)
    earlier_ref = next(row["ref"] for row in view.request["conversation"]["rows"] if row["text"] == earlier["text"])
    question_ref, = view.read_source(earlier_ref)["refs"]
    question = view.read_source(question_ref)
    assert (question["kind"], question["author"], question["text"]) == ("question", f"Ouroboros (task {ASKER})", fallback)
    narrowed = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"])
    assert narrowed.request["work"]["text"] == work["text"] and narrowed.request["work"]["reply_to"] is None
    assert narrowed.request["work"]["reply_excerpt"] is None and narrowed.request["decisions"] == []
    assert {"kind": "decisions", "code": "not_permitted"} in narrowed.request["gaps"]
    portal = narrowed.read_source("work")
    assert portal["refs"] == [portal["sources"]["conversation"]]
    page = narrowed.read_source(portal["sources"]["conversation"])
    earlier_ref, = page["refs"]
    assert narrowed.read_source(earlier_ref)["text"] == earlier["text"]
    assert narrowed.read_source(earlier_ref)["refs"] == []
    for withheld in ("violet staircase", "Approve", "slow"):
        assert all(withheld not in json.dumps(item) for item in (narrowed.request, portal, page))
    for foreign_ref in (decision["ref"], question_ref, _reply(card)["address"]):
        with pytest.raises(ValueError, match="^not_found$"):
            narrowed.read_source(foreign_ref)


@pytest.mark.parametrize("older", [False, True], ids=["recent-history", "older-page"])
def test_a_reply_to_a_saved_living_card_press_links_the_same_decision_as_history(tmp_path, older):
    from ouroboros.card_store import owner_press_text
    from ouroboros.chat_references import ingress_reply, stored_reply
    from supervisor.card_delivery import card_identity

    card_id = "card_" + "a2" * 8
    card = _row(tmp_path, 1, "Publication fallback only", direction="out", task_id=ASKER, type="card",
                card=card_identity({"card_id": card_id, "title": "Delivery plan", "kind": "components", "revision": 1}))
    values = {"note": "Use the green cover", "size": "folio XL"}
    snapshot = {"label": "Confirm layout", "bubble_label": "Press display only", "title": "Delivery plan",
                "values": values, "form": True, "entered": ["note"], "at": _stamp(2)}
    press = _row(tmp_path, 3, owner_press_text(snapshot["bubble_label"], values), reply_to=_reply(card),
                 ingress_accepted=True, client_message_id=f"card_input:{card_id}:r1",
                 card_press={"task_id": ASKER, "card_id": card_id, "request_id": "r1", "submission": snapshot})
    if older:
        for n in range(4, 4 + work_sources._PAGE_ROWS):
            _row(tmp_path, n, "More recent discussion", direction="out")
    reply = stored_reply(ingress_reply(tmp_path, {"reply_to": _reply(press)["address"]}, route_work=True))
    task = _send(tmp_path, _row(tmp_path, 100, "Use the layout we chose", reply_to=reply))
    ctx = _ctx(tmp_path, task)
    view = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation", "decisions"])
    decision, = view.request["decisions"]
    work, history = view.request["work"], view.request["conversation"]
    assert work["text"] == "Use the layout we chose" and work["reply_to"] == decision["ref"]
    assert (work["reply_excerpt"], decision["opening"], decision["after_opening"]) == (None, False, False)
    assert decision["question"] == "Delivery plan\nConfirm layout" and decision["ts"] == snapshot["at"]
    assert "Owner's words: Use the green cover" in decision["answer"] and '"size": "folio XL"' in decision["answer"]
    source = view.read_source(work["reply_to"])
    assert source["kind"] == "decision"
    assert json.loads(source["text"]) == {k: decision[k] for k in ("question", "answer")}
    rows = history["rows"]
    if older:
        link, = [row for row in rows if row.get("out_of_page")]
        assert link["ref"] == decision["ref"]
        page = view.read_source(history["next"])
        assert page["refs"] == [decision["ref"]]
        rows = json.loads(page["text"])
    timeline, = [row for row in rows if row["ref"] == decision["ref"]]
    assert timeline["refs"] == [decision["ref"]] and timeline["text"] == decision["answer"]
    assert "out_of_page" not in timeline
    for withheld in ("Publication fallback only", "Press display only"):
        assert withheld not in json.dumps((view.request, source, rows))

    narrowed = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    portal = narrowed.read_source("work")
    page = narrowed.read_source(portal["sources"]["conversation"])
    pages = [page, narrowed.read_source(page["previous"])] if older else [page]
    assert narrowed.request["work"]["reply_to"] is None and narrowed.request["decisions"] == []
    assert {"kind": "decisions", "code": "not_permitted"} in narrowed.request["gaps"]
    for withheld in ("Publication fallback only", "Press display only", "Confirm layout", values["note"], values["size"]):
        assert withheld not in json.dumps((narrowed.request, portal, pages))
    with pytest.raises(ValueError, match="^not_found$"):
        narrowed.read_source(decision["ref"])

    other = create_project(tmp_path, "other-room", settings={})
    foreign = _send(tmp_path, _row(tmp_path, 101, "Try that layout here", chat=other["chat_id"], reply_to=reply))
    denied = work_sources.open_work_sources(foreign, ctx=_ctx(tmp_path, foreign, project=other["id"]), reads=["decisions"])
    assert denied.request["work"]["reply_to"] is None and denied.request["decisions"] == []
    assert {"kind": "reply", "code": "not_found"} in denied.request["gaps"]


def test_a_reply_to_a_press_with_no_submission_never_returns_its_display(tmp_path):
    card_id = "card_" + "a3" * 8
    press = _row(tmp_path, 1, "Unavailable submission display", ingress_accepted=True,
                 client_message_id=f"card_input:{card_id}:lost",
                 card_press={"task_id": ASKER, "card_id": card_id, "request_id": "lost"})
    task = _send(tmp_path, _row(tmp_path, 2, "What did I choose?", reply_to=_reply(press)))
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation", "decisions"])
    assert view.request["work"]["reply_to"] is None and view.request["decisions"] == []
    assert view.request["conversation"]["rows"] == [] and {"kind": "reply", "code": "not_found"} in view.request["gaps"]
    assert press["text"] not in json.dumps(view.request)


def test_the_same_later_reply_keeps_its_own_linked_proposal_and_selection(tmp_path):
    from ouroboros.chat_references import ingress_reply, stored_reply

    proposals = [_row(tmp_path, 1, "Proposal A: split the parser", direction="out"),
                 _row(tmp_path, 2, "Proposal B: keep one parser", direction="out")]
    views = []
    for n, (target, chosen) in enumerate(zip(proposals, ("split", "keep")), 1):
        task = _send(tmp_path, _row(tmp_path, 10 * n, "Let us settle the parser"))
        reply = ingress_reply(tmp_path, {"reply_to": _reply(target)["address"],
                                         "reply_excerpt": {"text": chosen, "start_utf16": target["text"].index(chosen)}},
                              route_work=True)
        later = _row(tmp_path, 10 * n + 1, "Proceed", reply_to=stored_reply(reply))
        task["metadata"]["owner_corpus"] = [{**owner_row_source(later)[0], "source": "direct_incoming",
                                             "content": "Proceed"}]
        views.append(work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["conversation"]))
    (a,), (b,) = (view.request["corrections"] for view in views)
    assert a["text"] == b["text"] == "Proceed" and a["reply_to"] != b["reply_to"]
    assert [view.read_source(row["reply_to"])["text"] for view, row in zip(views, (a, b))] == [
        proposal["text"] for proposal in proposals]
    assert (a["reply_excerpt"], b["reply_excerpt"]) == ("split", "keep")
    assert views[0].read_source("work")["sources"]["corrections"] == [a]
    hidden = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["decisions"])
    assert hidden.request["corrections"] == []


def test_moved_work_correction_links_only_its_exact_current_project_reply(tmp_path, monkeypatch):
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.projects_registry import bind_task_to_project

    project = create_project(tmp_path, "survey", settings={})
    other = create_project(tmp_path, "maps", settings={})
    chat = project["chat_id"]
    main = _row(tmp_path, 1, "Main plan", direction="out")
    option = _row(tmp_path, 2, "Preserve the labels", chat=chat, direction="out")
    neighbor = _row(tmp_path, 3, "Unselected note from the Project", chat=chat, direction="out")
    foreign = _row(tmp_path, 4, "Other Project proposal", chat=other["chat_id"], direction="out")

    def reply_to(row, text):
        return stored_reply(ingress_reply(tmp_path, {"reply_to": _reply(row)["address"],
                                                    "reply_excerpt": {"text": text, "start_utf16": 0}}, route_work=True))

    selected = reply_to(option, "Preserve")
    opening = _row(tmp_path, 5, "Start the survey", reply_to=selected)
    task = _send(tmp_path, opening)
    ref, text = owner_row_source(opening)
    bind_task_to_project(tmp_path, task["id"], project["id"], chat, origin={"ref": ref, "text": text})
    task.update(chat_id=chat, project_id=project["id"])
    accepted = _row(tmp_path, 6, "Yes, use this", chat=chat, reply_to=selected)
    denied = _row(tmp_path, 7, "And check this", chat=chat, reply_to=reply_to(foreign, "Other"))
    task["metadata"]["owner_corpus"] = [{**owner_row_source(row)[0], "source": "direct_incoming"}
                                       for row in (accepted, denied)]
    real_probe = dialogue_store.probe_rows
    pages = []

    def monitor(root, stream, keys, **kwargs):
        if stream == "chat" and kwargs.get("max_bytes") is not None:
            pages.append(set(keys))
        return real_probe(root, stream, keys, **kwargs)

    monkeypatch.setattr(dialogue_store, "probe_rows", monitor)
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task, project=project["id"]), reads=["conversation"])
    yes, no = view.request["corrections"]
    assert (yes["text"], yes["author"], yes["reply_excerpt"]) == (accepted["text"], "Owner", "Preserve")
    assert no["text"] == denied["text"] and no["reply_to"] is None and no["reply_excerpt"] is None
    source = view.read_source(yes["ref"])
    assert source["refs"] == [yes["reply_to"]]
    target = view.read_source(yes["reply_to"])
    assert (target["text"], target["author"]) == (option["text"], "Ouroboros")
    assert view.read_source(no["ref"])["refs"] == []
    assert view.request["work"]["reply_to"] is None  # the opening stays in Main
    portal = view.read_source("work")
    rows = view.read_source(portal["sources"]["conversation"])
    assert [row["text"] for row in json.loads(rows["text"])] == [main["text"]]
    assert pages and all(("chat_id", chat) not in keys and ("appearance", f"room:{chat}") not in keys for keys in pages)
    for ungranted in (neighbor, foreign):
        assert all(ungranted["text"] not in json.dumps(item) for item in (view.request, portal, rows, source, target))
        with pytest.raises(ValueError, match="^not_found$"):
            view.read_source(_reply(ungranted)["address"])

    # The same checked room also applies to the question and its confirmed answer.
    question = _row(tmp_path, 8, "Which survey format?", chat=chat, direction="out", type="quiz", task_id=ASKER,
                    client_message_id=f"quiz_publication:{ASKER}:{QUIZ}",
                    quiz={"quiz_id": QUIZ, "question": "Which survey format?", "options": ["Portrait", "Landscape"]})
    answered = _row(tmp_path, 9, "Saved display", chat=chat, direction="out", type="quiz_answer", source="owner_quiz_answer",
                    task_id=ASKER, client_message_id=f"quiz_answer:{ASKER}:{QUIZ}",
                    quiz={"quiz_id": QUIZ, "state": "answered", "answered_index": 1, "comment": "Keep the wide chart"})
    followup = _row(tmp_path, 10, "Use the format we chose", chat=chat, reply_to=_reply(question))
    task["metadata"]["owner_corpus"].append({**owner_row_source(followup)[0], "source": "direct_incoming"})
    task["metadata"]["owner_corpus"].insert(-1, {**owner_row_source(answered)[0], "source": "owner_quiz_answer",
                                                    "source_task_id": ASKER, "quiz_id": QUIZ})
    ctx = _ctx(tmp_path, task, project=project["id"])
    granted = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation", "decisions"])
    decision, = granted.request["decisions"]
    correction = granted.request["corrections"][-1]
    assert correction["text"] == followup["text"] and correction["reply_to"] == decision["ref"]
    assert decision["after_opening"] and not decision["opening"] and "Keep the wide chart" in decision["answer"]
    assert decision["after_order"] == 3 and correction["after_order"] == 4
    assert {"kind": "decisions", "code": "not_found"} not in granted.request["gaps"]
    assert granted.read_source(correction["ref"])["refs"] == [decision["ref"]]
    assert json.loads(_read_all(granted, decision["ref"])) == {k: decision[k] for k in ("question", "answer")}
    narrowed = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    hidden = narrowed.request["corrections"][-1]
    assert hidden["text"] == followup["text"] and hidden["reply_to"] is None
    assert narrowed.request["decisions"] == [] and narrowed.read_source(hidden["ref"])["refs"] == []
    assert "Keep the wide chart" not in json.dumps(narrowed.request)


def test_staged_text_is_identity_bound_sliceable_and_consent_scoped(tmp_path, monkeypatch):
    body = "a,💡\nb,é\n" * 100
    sample = tmp_path / "fake.csv"
    sample.write_bytes(body.encode())
    task = _send(tmp_path, _row(tmp_path, 1, "Use my two source files"))
    blob = tmp_path / "fake.png"
    blob.write_bytes(b"synthetic non-text media")
    manifest = stage_task_attachments(tmp_path, task["id"], [
        {"path": str(sample), "label": sample.name}, {"path": str(blob), "label": blob.name},
    ])
    task.update(attachment_manifest_projection(tmp_path, task["id"], manifest))
    ctx = _ctx(tmp_path, task)
    no_scope = work_sources.open_work_sources(task, ctx=ctx, reads=[])
    assert all(row["ref"] is None for row in no_scope.request["work"]["attachments"])
    view = work_sources.open_work_sources(task, ctx=ctx, reads=["attachments"])
    text, binary = view.request["work"]["attachments"]
    assert text["name"] == sample.name and text["ref"] and binary["ref"] is None
    assert _read_all(view, text["ref"], size=7) == body
    with pytest.raises(ValueError, match="^not_found$"):
        no_scope.read_source(text["ref"])
    staged = task_artifact_dir_path(tmp_path, task["id"]) / manifest[0]["relpath"]
    staged.write_bytes(b"0" * len(body.encode()))
    later = work_sources.open_work_sources(task, ctx=ctx, reads=["attachments"])
    with pytest.raises(ValueError, match="^not_found$"):
        later.read_source(later.request["work"]["attachments"][0]["ref"])
    assert str(tmp_path) not in json.dumps(view.request)


def test_staged_bytes_without_text_read_as_a_named_gap_beside_utf8_without_a_type(tmp_path):
    words, blob = tmp_path / "notes", tmp_path / "dump"
    words.write_bytes("plain words ✓".encode())
    blob.write_bytes(b"\xff\xfe\x00\x01 synthetic")
    task = _send(tmp_path, _row(tmp_path, 1, "Read both files"))
    manifest = stage_task_attachments(tmp_path, task["id"], [
        {"path": str(words), "label": words.name}, {"path": str(blob), "label": blob.name},
    ])
    task.update(attachment_manifest_projection(tmp_path, task["id"], manifest))
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["attachments"])
    text, binary = view.request["work"]["attachments"]
    assert text["ref"] and binary["ref"]  # neither name nor type says which holds text
    assert view.read_source(text["ref"])["text"] == "plain words ✓"
    page = view.read_source(binary["ref"])
    assert (page["kind"], page["text"], page["complete"]) == ("attachment", "", True)
    assert page["gaps"] == [{"kind": "attachments", "code": "text_unavailable", "ref": binary["ref"]}]
    (task_artifact_dir_path(tmp_path, task["id"]) / manifest[1]["relpath"]).write_bytes(b"\x00" * blob.stat().st_size)
    later = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=["attachments"])
    with pytest.raises(ValueError, match="^not_found$"):  # changed bytes are a failed read, not a file without text
        later.read_source(later.request["work"]["attachments"][1]["ref"])


def test_later_files_belong_to_their_exact_mail_rows_and_do_not_replace_opening_files(tmp_path):
    task = _send(tmp_path, _row(tmp_path, 1, "Use my notes"))

    def stage(name, text):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return stage_task_attachments(tmp_path, task["id"], [{"path": str(path), "label": name}])

    task.update(attachment_manifest_projection(tmp_path, task["id"], stage("opening.txt", "opening instructions")))
    for stamp, name, owner_words, trusted in (
            (2, "correction.txt", "Use the corrected notes", True),
            (3, "additional.txt", "", True), (4, "wrong-input.txt", "", False)):
        manifest = stage(name, f"staged text from {name}")
        row = _row(tmp_path, stamp, owner_words or "Host placeholder", ingress_accepted=True,
                   text_placeholder=not owner_words)
        assert write_owner_message(tmp_path, owner_words + " [host file report]", task["id"], msg_id=f"file-{stamp}",
                                   client_message_id=row["client_message_id"] if trusted else "other source",
                                   origin_message_ref=owner_row_source(row)[0], attachment_manifest=manifest)
    ctx = _ctx(tmp_path, task)
    for scopes in (["attachments"], ["conversation", "attachments"]):
        view = work_sources.open_work_sources(task, ctx=ctx, reads=scopes)
        work = view.request["work"]
        [opening], [correction, additional] = work["attachments"], work["later_attachments"]
        assert [row["name"] for row in (opening, correction, additional)] == ["opening.txt", "correction.txt", "additional.txt"]
        assert [row["after_order"] for row in (correction, additional)] == [1, 2]
        assert _read_all(view, opening["ref"]) == "opening instructions"
        portal = view.read_source("work")
        assert portal["sources"]["later_attachments"] == [correction, additional]
        assert {row["ref"] for row in (correction, additional)} <= set(portal["refs"])
        assert [_read_all(view, row["ref"], size=7) for row in (correction, additional)] == [
            "staged text from correction.txt", "staged text from additional.txt"]
        assert {"kind": "attachments", "code": "not_found"} in view.request["gaps"]
        text = view.request["corrections"]
        assert [(row["text"], row["after_order"]) for row in text] == (
            [("Use the corrected notes", correction["after_order"])] if "conversation" in scopes else [])
        assert all(value not in json.dumps(view.request) for value in ("Host placeholder", "host file report", "wrong-input.txt"))
    hidden = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    assert "later_attachments" not in hidden.request["work"]
    with pytest.raises(ValueError, match="^not_found$"):
        hidden.read_source(additional["ref"])


def test_long_masked_project_summary_is_separately_readable_from_the_body(tmp_path, monkeypatch):
    project = create_project(tmp_path, "survey", name="Survey", settings={})
    shelf = tmp_path / "projects" / "survey" / "knowledge"
    shelf.mkdir(parents=True)
    secret = "synthetic-secret-in-note-summary"
    monkeypatch.setattr(work_sources, "configured_secret_values", lambda: (secret,))
    summary = "A note about the field measurements. " * 50 + secret + " has a separate conclusion."
    (shelf / "survey.md").write_text(f"---\ntitle: Survey\nsummary: {summary}\nprivate_metadata: arbitrary marker\n---\nBody only.",
                                    encoding="utf-8")
    task = _send(tmp_path, _row(tmp_path, 1, "Use the notes", chat=project["chat_id"]))
    ctx = _ctx(tmp_path, task, project=project["id"])
    view = work_sources.open_work_sources(task, ctx=ctx, reads=["memory"])
    note, = view.request["memory"]
    assert note["truncated"] and "separate conclusion" not in note["summary"]
    ref = note["summary_ref"]
    assert ref != note["ref"] and view.read_source(ref)["kind"] == "memory_summary"
    assert ref in view.read_source("work")["refs"]
    assert _read_all(view, ref, size=23) == summary.replace(secret, "***")
    assert view.read_source(note["ref"])["text"].strip() == "Body only."
    hidden = work_sources.open_work_sources(task, ctx=ctx, reads=["conversation"])
    assert hidden.request["memory"] == []
    with pytest.raises(ValueError, match="^not_found$"):
        hidden.read_source(ref)


def test_a_note_gone_after_listing_leaves_the_other_notes_and_a_gap(tmp_path, monkeypatch):
    from ouroboros import knowledge

    project = create_project(tmp_path, "survey", name="Survey", settings={})
    shelf = tmp_path / "projects" / "survey" / "knowledge"
    shelf.mkdir(parents=True)
    for name in ("alpha", "beta"):
        (shelf / f"{name}.md").write_text(f"---\ntitle: {name.title()}\nsummary: About {name}\n---\nBody {name}",
                                          encoding="utf-8")
    listed = knowledge.inventory_knowledge

    def listed_then_removed(*args, **kwargs):
        rows = listed(*args, **kwargs)
        (shelf / "alpha.md").unlink(missing_ok=True)
        return rows

    monkeypatch.setattr(knowledge, "inventory_knowledge", listed_then_removed)
    task = _send(tmp_path, _row(tmp_path, 1, "Use the notes", chat=project["chat_id"]))
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task, project="survey"), reads=["memory"])
    note, = view.request["memory"]
    assert note["title"] == "Beta" and "Body beta" in view.read_source(note["ref"])["text"]
    assert {"kind": "memory", "code": "not_found"} in view.request["gaps"]


def test_plain_tool_reuses_bound_metadata_and_masks_known_settings_value(tmp_path, monkeypatch):
    fixture_value = "synthetic-secret-for-source-test"
    monkeypatch.setattr(work_sources, "configured_secret_values", lambda: (fixture_value,))
    task = _send(tmp_path, _row(tmp_path, 1, "Discuss " + fixture_value))
    ctx = _ctx(tmp_path, task)
    view = work_sources.open_work_sources(ctx.task_metadata, ctx=ctx, reads=[])
    assert view.request["work"]["text"].startswith("Discuss ")
    assert fixture_value not in view.read_source("work")["text"]
    ctx.task_lifecycle_bound = False
    with pytest.raises(ValueError, match="^unbound$"):
        work_sources.open_work_sources(ctx.task_metadata, ctx=ctx, reads=["conversation"])


def test_tool_can_discover_two_staged_files_with_same_display_name(tmp_path):
    a, b = tmp_path / "one.csv", tmp_path / "two.csv"
    a.write_text("first source", encoding="utf-8")
    b.write_text("second source", encoding="utf-8")
    task = _send(tmp_path, _row(tmp_path, 1, "Compare my files"))
    manifest = stage_task_attachments(tmp_path, task["id"], [
        {"path": str(a), "label": "same.csv"}, {"path": str(b), "label": "same.csv"},
    ])
    ctx = _ctx(tmp_path, task)
    ctx.task_contract.update(attachment_manifest_projection(tmp_path, task["id"], manifest))
    view = work_sources.open_work_sources(ctx.task_metadata, ctx=ctx, reads=["attachments"])
    source = view.read_source("work")
    first, second = source["sources"]["attachments"]
    assert first["name"] == second["name"] == "same.csv"
    assert first["ref"] != second["ref"]
    assert [view.read_source(ref)["text"] for ref in source["refs"]] == ["first source", "second source"]


def test_project_pages_keep_a_gap_when_their_exact_opening_arrives_after_discovery(tmp_path, monkeypatch):
    from ouroboros import dialogue_import
    from tests._bindings import save_bindings
    from tests._dialogue import seed

    chat = create_project(tmp_path, 'garden', settings={})['chat_id']
    original = {'ts': _stamp(0), 'direction': 'in', 'chat_id': 1, 'text': 'Orchard', 'client_message_id': 'origin'}
    seed(tmp_path, archives={'chat_20260901T000000.jsonl': [original]})
    dialogue_import.cutover(tmp_path)
    ref, text = owner_row_source(original)
    save_bindings(tmp_path, {'bindings': {TID: {'project_id': 'garden', 'project_chat_id': chat, 'source_ref': ref,
                                                'source_text': text, 'source_projectable': True}}})
    _row(tmp_path, 1, 'Before', chat=chat)
    _row(tmp_path, 2, 'Now', chat=chat)
    work = _send(tmp_path, _row(tmp_path, 3, 'Go on', chat=chat))
    monkeypatch.setattr(work_sources, '_PAGE_ROWS', 1)

    def open_view():
        return work_sources.open_work_sources(work, ctx=_ctx(tmp_path, work, project='garden'), reads=['conversation'])

    # Isolate an opening from the independent appearance backfill, which also reports a gap.
    monkeypatch.setattr('ouroboros.room_appearances.pending_below', lambda *_: False)
    view = open_view()
    first = view.request['conversation']
    assert not view.request['gaps'], view.request['gaps']
    assert [m['text'] for m in first['rows']] == ['Now'] and first['next']
    assert dialogue_import.run_dialogue_import(tmp_path)['state'] == 'done'
    earlier = view.read_source(first['next'])
    assert [m['text'] for m in json.loads(earlier['text'])] == ['Before']
    assert {'kind': 'conversation', 'code': 'history_incomplete'} in earlier['gaps']
    monkeypatch.setattr(work_sources, '_PAGE_ROWS', 10)
    assert [m['text'] for m in open_view().request['conversation']['rows']] == ['Orchard', 'Before', 'Now']


def test_missing_decision_is_reported_on_each_conversation_page(tmp_path, monkeypatch):
    for n in range(3):
        _row(tmp_path, n, 'host display', direction='out', type='quiz_answer', source='owner_quiz_answer',
             task_id=ASKER, client_message_id=f'quiz_answer:{ASKER}:{QUIZ}{n}',
             quiz={'quiz_id': QUIZ + str(n), 'state': 'answered', 'answered_index': 1})
    task = _send(tmp_path, _row(tmp_path, 4, 'Continue'))
    monkeypatch.setattr(work_sources, '_PAGE_ROWS', 1)
    view = work_sources.open_work_sources(task, ctx=_ctx(tmp_path, task), reads=['conversation', 'decisions'])
    gap = {'kind': 'decisions', 'code': 'not_found'}
    assert gap in view.request['gaps']
    previous = view.request['conversation']['next']
    for _ in range(2):
        page = view.read_source(previous)
        assert gap in page['gaps'] and not json.loads(page['text'])
        previous = page['previous']
