"""The own-room dialogue a plan ask carries (``plan_dialogue``): the numbered inline
conversation, its per-seat fit with the exact omitted range named, the room-read fact on the
plan row, related rooms as pointers only, the budget priced on the inputs actually fitted, the
plan record's sources surviving a child's promotion, and the recorded snapshot a
``chat:<id>@<sha256>`` locator reads."""
from __future__ import annotations

import json
import pathlib
from pathlib import Path

import pytest

from ouroboros import dialogue_store
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.tools.plan_dialogue import plan_chat_reader
from ouroboros.tools.plan_packet import PLAN_REPLY_CONTRACT
from tests import _dialogue as dialogue_test
from tests._review_substrate_shared import user_text
from tests.test_plan_task_tool import CLEAN, _write
from tests.test_plan_task_tool import harness as _plan_task_harness

harness = _plan_task_harness

_ASK = "plan-ask-task-1-a1"  # the request id plan_ask.prepare_ask gives a task's first ask


def _moving_work(root):
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import bind_task_to_project, create_project

    chat = create_project(root, "garden")["chat_id"]
    ref, words = owner_row_source({"direction": "in", "chat_id": 1, "ts": "2026-09-01T10:00:00Z",
                                   "client_message_id": "first", "text": "Retained opening"})
    for room, name in ((1, "Main"), (chat, "Project")):
        dialogue_store.append(root, "chat", {"chat_id": room, "ts": "2026-09-01T10:01:00Z",
                                             "direction": "in", "text": f"Direct {name}"})
        dialogue_store.append(root, "progress", {"chat_id": room, "ts": "2026-09-01T10:02:00Z",
                                                 "content": f"{name} progress"})
    work = {"chat_id": 1, "direction": "out", "task_id": "moving", "ts": "2026-09-01T10:03:00Z"}
    dialogue_store.append(root, "chat", {**work, "text": "Moved answer"})
    dialogue_store.append(root, "progress", {**work, "content": "Moved progress"})

    def move():
        bind_task_to_project(root, "moving", "garden", origin={"ref": ref, "text": words, "snapshot": {"projectable": True}})

    return chat, move


@pytest.mark.parametrize("room", ["Main", "Project"])
def test_live_plan_attachment_keeps_only_confirmed_rows_when_bindings_are_busy(harness, monkeypatch, room):
    from ouroboros import store, store_bindings
    from ouroboros.tools.plan_ask import attachment_manifest

    ctx, root = harness.make_ctx(), harness.drive
    chat, move = _moving_work(root)
    move()
    # The work also wrote a notice expressly to Main. Its task needs no lookup to prove that appearance.
    dialogue_store.append(root, "chat", {"chat_id": 1, "ts": "2026-09-01T10:04:00Z", "direction": "out",
                                         "task_id": "moving", "type": "main_notice", "text": "For Main"})
    store_bindings.forget(root)
    locator = f"chat:{1 if room == 'Main' else chat}"
    current, calls = store_bindings._current, []

    def busy_once(*args):
        calls.append(1)
        if len(calls) == 1:
            raise store.StoreBusy("private store detail", reason="contention")
        return current(*args)

    monkeypatch.setattr(store_bindings, "_current", busy_once)
    manifest = attachment_manifest(ctx, [locator], state_root=root, task_id=ctx.task_id,
                                   system_root=harness.system, active_root=harness.workspace)
    [attached] = manifest["attached"]
    header, *rows = map(json.loads, attached["text"].splitlines())
    expected = [f"Direct {room}", f"{room} progress"] + (["For Main"] if room == "Main" else [])
    assert [row["text"] for row in rows] == expected
    assert len(calls) == 1 and "private store detail" not in str(manifest)
    for stream in ("chat", "progress"):
        assert "rooms_unreadable_bindings" in {gap["kind"] for gap in header["coverage"][stream]["gaps"]}
    assert {"locator": locator, "reason": "chat_history_gap:rooms_unreadable_bindings"} in manifest["omissions"]


@pytest.mark.parametrize("missing", ["chat", "progress"])
def test_plan_keeps_direct_rows_and_replays_a_gap_in_the_descendant_search(harness, monkeypatch, missing):
    from ouroboros import chat_chain, store
    from ouroboros.projects_registry import bind_task_to_project
    from tests._plan_harness import _record
    from tests._store_shared import seed_result

    ctx, root = harness.make_ctx(), harness.drive
    chat, move = _moving_work(root)
    move()
    bind_task_to_project(root, ctx.task_id, "garden", origin={"absent": "system"})
    seed_result(root, "leaf", {"status": "running", "parent_task_id": "moving"})
    for stream in ("chat", "progress"):
        dialogue_store.append(root, stream, {"chat_id": 1, "direction": "out", "task_id": "leaf",
                                             "ts": "2026-09-01T10:04:00Z", "text": f"Descendant {stream}"})
    substrate = harness.install({})
    reached = chat_chain._reached
    probes = iter(("chat", "progress"))

    def busy_once(*args):
        if next(probes) != missing:
            return reached(*args)
        monkeypatch.setattr(chat_chain, "_reached", reached)
        raise store.StoreBusy("private store detail", reason="contention")

    monkeypatch.setattr(chat_chain, "_reached", busy_once)
    _write(ctx, ask="council")
    sent = user_text(substrate.calls[0]["request"].slot_messages["s1"][-1]["content"])
    assert "Direct Project" in sent and "Moved answer" in sent and "Retained opening" in sent
    assert chat_chain.ROOM_RULE_GAPS["rooms_unreadable_lineage"] in sent and "private store detail" not in sent
    carrier = _record(harness)["asks"][0]["dialogue_ref"]
    read = plan_chat_reader(root, ctx.task_id, ctx=ctx)
    fresh = read(str(chat))
    saved = read(f"{chat}@{carrier['sha256']}")
    assert saved["text"].encode() == read_actor_source_bytes(root, ctx.task_id, carrier["ref"])
    assert "Direct Main" not in saved["text"] and "Moved answer" in saved["text"]
    assert "Moved progress" in saved["text"] and "Project progress" in saved["text"]
    for stream in ("chat", "progress"):
        assert f"Descendant {stream}" in fresh["text"] and not fresh["coverage"][stream]["gaps"]
        assert (f"Descendant {stream}" in saved["text"]) == (stream != missing)
        assert ("rooms_unreadable_lineage" in {g["kind"] for g in saved["coverage"][stream]["gaps"]}) == (stream == missing)


def test_one_plan_capture_places_opening_answer_and_progress_together(harness, monkeypatch):
    from ouroboros import store_bindings
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.tools.plan_dialogue import attach_own_dialogue

    ctx, root = harness.make_ctx(), harness.drive
    chat, move = _moving_work(root)
    bind_task_to_project(root, ctx.task_id, "garden", origin={"absent": "system"})
    copies = store_bindings.room_rows

    def after_selection(*args, **kwargs):
        selected = copies(*args, **kwargs)
        monkeypatch.setattr(store_bindings, "room_rows", copies)
        move()
        return selected

    monkeypatch.setattr(store_bindings, "room_rows", after_selection)
    before = attach_own_dialogue(ctx, root, {}, _ASK)
    after = attach_own_dialogue(ctx, root, {}, "later")
    for plan in (before, after):
        own = plan["own_dialogue"]
        assert own["chat_id"] == chat and "Direct Project" in own["text"] and "Project progress" in own["text"]
        assert ("Retained opening" in plan["owner_words"]) == (plan is after)
        for text in ("Retained opening", "Moved answer", "Moved progress"):
            assert (text in own["text"]) == (plan is after)


def test_an_unplaced_input_cannot_reappear_in_the_plans_owner_words(harness, monkeypatch):
    from ouroboros import chat_chain, projects_registry, store
    from ouroboros.tools.plan_dialogue import attach_own_dialogue
    from tests._store_shared import seed_result

    ctx, root = harness.make_ctx(), harness.drive
    chat, move = _moving_work(root)
    move()
    projects_registry.bind_task_to_project(root, ctx.task_id, "garden", origin={"absent": "system"})
    projects_registry.bind_task_to_project(root, "parent", "elsewhere", origin={"absent": "system"})
    dialogue_store.append(root, "chat", {"direction": "in", "chat_id": chat, "text": "Unconfirmed instruction",
                                         "ts": "2026-09-01T10:04:00Z", "task_id": "child"})
    seed_result(root, "child", {"status": "running", "parent_task_id": "parent"})
    read = projects_registry.capture_lineage

    def busy(txn, tasks):
        if "child" in tasks:
            raise store.StoreBusy("private detail", reason="contention")
        return read(txn, tasks)

    monkeypatch.setattr(projects_registry, "capture_lineage", busy)
    plan = attach_own_dialogue(ctx, root, {}, _ASK)
    assert "Moved answer" in plan["own_dialogue"]["text"]
    for text in (plan["own_dialogue"]["text"], plan["owner_words"]):
        assert "Unconfirmed instruction" not in text and "private detail" not in text
        assert "Direct Project" in text and "Retained opening" in text
        assert chat_chain.ROOM_RULE_GAPS["rooms_unreadable_lineage"] in text


def test_plan_uses_captured_positions_without_reopening_the_room(tmp_path, monkeypatch):
    from ouroboros import chat_chain, dialogue_positions, store, store_bindings
    from ouroboros.chat_references import LINEAGE_UNREAD_AUTHOR
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_evidence import read_room_source

    row = {"chat_id": 1, "direction": "out", "text": "Early answer", "ts": "2026-09-01T10:00:00Z"}
    dialogue_store.append(tmp_path, "chat", row)
    assert ChronicleStore(tmp_path).ensure_activated()["metadata"]["lineage_epoch"]["pos"] == 1
    dialogue_store.append(tmp_path, "chat", {**row, "text": "Later answer", "ts": "2026-09-01T10:01:00Z"})
    monkeypatch.setattr(store_bindings, "_current", lambda *a: pytest.fail("no task to place"))
    monkeypatch.setattr(chat_chain, "iter_room_rows", lambda *a: pytest.fail("second room selection"))
    fresh = read_room_source(tmp_path, 1)
    assert [r["author"] for r in fresh["rows"]] == ["outgoing, author not recorded", "Ouroboros"]

    def busy(*args):
        raise store.StoreBusy("positions busy", reason="contention")

    monkeypatch.setattr(dialogue_positions, "ordinals_of", busy)
    partial = read_room_source(tmp_path, 1)
    assert [r["text"] for r in partial["rows"]] == ["Early answer", "Later answer"]
    assert all(r["author"] == LINEAGE_UNREAD_AUTHOR for r in partial["rows"])
    assert "lineage_positions_unknown" in {gap["kind"] for gap in partial["coverage"]["chat"]["gaps"]}


def test_main_ask_still_reaches_the_council_when_reservations_fail(harness, monkeypatch):
    from ouroboros.tools import plan_dialogue

    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    ctx._owner_directives = [{"source": "initial_user", "content": "Keep the original outline"}]
    substrate = harness.install({})

    def unavailable(root):
        raise OSError("private path to the registry")

    monkeypatch.setattr(plan_dialogue, "_project_maps", unavailable)
    _write(ctx, ask="council")
    sent = user_text(substrate.calls[0]["request"].slot_messages["s1"][-1]["content"])
    assert "Keep the original outline" in sent and "own room source unavailable" in sent
    assert "related rooms could not be checked" in sent and "private path" not in sent
    assert "chat:1@" not in sent


@pytest.mark.parametrize("failed", ["read_room_source", "related_rooms"])
def test_a_plan_keeps_the_independent_source_and_replays_the_gap(harness, monkeypatch, failed):
    from ouroboros.tools import plan_dialogue as plan, plan_review_artifacts

    ctx = harness.make_ctx()
    ctx.current_chat_id = 0
    dialogue_store.append(harness.drive, "chat", {"chat_id": 0, "direction": "in", "text": "Held dialogue",
                                                  "ts": "2026-09-01T10:00:00Z"})

    def unavailable(*args, **kwargs):
        raise ValueError("room read failed")

    monkeypatch.setattr(plan, failed, unavailable)
    captured = plan.attach_own_dialogue(ctx, harness.drive, {}, _ASK, persist=True)
    own = captured["own_dialogue"]
    assert own["chat_id"] == 0
    wave = {"author_request_fingerprint": _ASK, "evidence_manifest_full": captured}
    if failed == "read_room_source":
        assert own["gap"] and not own.get("source_ref")
        assert [p["locator"] for p in captured["related_rooms"]] == ["chat:1"]
        assert not captured.get("related_rooms_gap")
    else:
        assert "Held dialogue" in own["text"] and captured["related_rooms_gap"]
        wave["dialogue_source_ref"] = own["source_ref"]
        assert read_actor_source_bytes(harness.drive, ctx.task_id, own["source_ref"]) == own["text"].encode()

    monkeypatch.setattr(plan, "load_plan_review_state", lambda *a: {"waves": [wave]})
    monkeypatch.setattr(plan_review_artifacts, "authority_wave", lambda root, task_id, record: record)
    for reader in ("work_room", "_project_maps", "owner_words_text", "read_room_source", "related_rooms"):
        monkeypatch.setattr(plan, reader, lambda *a, **kw: pytest.fail("replay read live evidence"))
    assert plan.attach_own_dialogue(ctx, harness.drive, {}, _ASK, persist=True) == captured


def test_inline_view_is_the_numbered_conversation(harness):
    """D1: the inline OWN ROOM DIALOGUE is the conversation as numbered readable lines
    (owner rows with attachment names, Ouroboros rows, quiz cards with the chosen answer),
    each line's number being the physical snapshot line a `::lines=` locator addresses;
    progress rows, host system rows and the archive-file list stay behind the pointer, which the
    OWN ROOM SNAPSHOT section names with every per-capture value (it follows the plan).
    Reverted, the packet is the JSONL snapshot with its metadata dump."""
    from ouroboros.gateway.task_decision import _quiz_answer_frame
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, dialogue_view, render_dialogue

    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1, "ts": "2026-09-01T10:00:00Z", "text": "Use the agreed outline",
                        "attachment_manifest": [{"label": "outline.pdf", "name": "outline.pdf"}]})
    dialogue_store.append(harness.drive, "chat", {"direction": "out", "chat_id": 1, "ts": "2026-09-01T10:01:00Z", "text": "Option A is faster\nOption B keeps choices"})
    dialogue_store.append(harness.drive, "chat", {"direction": "out", "chat_id": 1, "ts": "2026-09-01T10:02:00Z", "type": "quiz", "text": "Five or six slides?",
                        "quiz": {"quiz_id": "q1", "question": "Five or six slides?", "options": ["five", "six"], "recommended_index": 0}})
    answered_at = "2026-09-01T10:03:00Z"
    answer = {"quiz_id": "q1", "request_id": "five-slides", "state": "answered", "answered_at": answered_at,
              "options": ["five", "six"], "answered_index": 0, "comment": "The board asked for five."}
    frame = _quiz_answer_frame(answer, 0, answer["comment"], asker="discussion")
    dialogue_store.append(harness.drive, "chat", {"direction": "system", "chat_id": 1, "ts": answered_at,
                        "type": "quiz_answer", "source": "owner_quiz_answer", "task_id": "discussion",
                        "client_message_id": "quiz_answer:discussion:q1", "text": frame, "quiz": answer})
    dialogue_store.append(harness.drive, "chat", {"direction": "system", "chat_id": 1, "ts": "2026-09-01T10:04:00Z", "type": "task_summary", "text": "HOST SUMMARY ROW"})
    for step in ("Reading notes", "Drafting slide 1", "Drafting slide 2"):
        dialogue_store.append(harness.drive, "progress", {"chat_id": 1, "ts": "2026-09-01T10:05:00Z", "content": f"PROGRESS {step}"})
    manifest = attach_own_dialogue(ctx, harness.drive, {}, _ASK, persist=True)
    own = manifest["own_dialogue"]
    view, snapshot, facts = dialogue_view(own)
    conversation, tail = render_dialogue(manifest)
    assert conversation == view and tail.startswith(snapshot) and tail.index("## OWN ROOM SNAPSHOT") < tail.index("## RELATED ROOMS")
    snapshot_lines = own["text"].split("\n")
    expected = {"Use the agreed outline": "User", "Option A is faster": "Ouroboros", "Five or six slides?": "Ouroboros", "five": "Owner"}
    for text, author in expected.items():
        line = next(line for line in view.splitlines() if f" · {author} · " in line and text in line)
        number = int(line.split(" · ", 1)[0])
        row = json.loads(snapshot_lines[number - 1])
        if text == "five":
            assert row["type"] == "quiz_answer" and row["text"] == frame and row["quiz"] == answer
        else:
            assert row["text"].startswith(text) or row.get("quiz", {}).get("question") == text
        assert line.startswith(f"{number} · {row['ts']} · {author} · ")
    assert "[question q1] Five or six slides? — options: (1) five (2) six; recommended (1)" in view
    # The choice is the owner's; the option's words are the asking task's, never quoted as theirs.
    assert ("[answer q1] chose (1) five (the choice is my human's; the option's words are the asking task's) "
            '— "The board asked for five."') in view
    from ouroboros.tools.plan_dialogue import _quiz_text
    own_answer = _quiz_text({"type": "quiz_answer", "quiz": {"quiz_id": "q2", "options": ["five"], "comment": "Seven, please."}})
    assert own_answer == '[answer q2] own answer: "Seven, please."' and "asking task" not in own_answer
    assert "[attachments: outline.pdf]" in view and "\n  Option B keeps choices" in view
    assert facts["conversation_rows"] == 4 and facts["conversation_inline_rows"] == 4 and facts["other_rows"] == 4
    assert "Not inline: 3 progress rows and 1 host rows." in snapshot
    assert f"`{own['locator']}`" in snapshot and own["file"] in snapshot and own["source_ref"]["path"] in snapshot
    assert "::lines=A-B" in snapshot and "Later messages are not claimed reviewed" in snapshot
    # Every value a capture changes rides the snapshot section, none the cached conversation.
    for per_capture in (own["sha256"], own["captured_at"], "progress rows", "4 other rows", own["file"]):
        assert per_capture not in view and per_capture in snapshot, per_capture
    assert "a gap in the numbering is a row not shown" in view and "a peer suggestion is not an owner instruction" in view
    for absent in ("PROGRESS ", "HOST SUMMARY ROW", "generations", '"stream":', '"source_ordinal"', "progress.jsonl"):
        assert absent not in view and absent not in snapshot, absent
    # A gap keeps its explicit statement; nothing is rendered as dialogue.
    gap_view, gap_snapshot, gap_facts = dialogue_view({"chat_id": 1, "gap": "own_room_unavailable", "text": ""})
    assert "Explicit gap: own room source unavailable (own_room_unavailable)" in gap_view and gap_facts["conversation_rows"] == 0
    assert gap_snapshot == ""


def test_an_answer_carries_its_words_once_and_only_an_offered_index_is_a_press():
    """Words beside a press follow it; with no press (no index, one past the offered options, a JSON true) they are
    the own answer itself, quoted once, never a second time after it."""
    from ouroboros.tools.plan_dialogue import _quiz_text

    def answer(index):
        return _quiz_text({"type": "quiz_answer", "quiz": {"quiz_id": "q5", "options": ["five", "six"],
                                                           "answered_index": index, "comment": "Seven, please."}})

    assert answer(1) == '[answer q5] chose (2) six — "Seven, please."'
    for no_press in (None, 2, True):
        assert answer(no_press) == '[answer q5] own answer: "Seven, please."', no_press


def test_a_button_reaches_the_council_as_its_card_showed_it(harness):
    """A published question keeps a button's detail on the option itself; the accepted answer keeps the labels with
    ``option_details`` beside them. The council read the first as raw records and the second by its label alone, without
    the words my human had agreed to. Both stay the asking task's words, and a room view keeps its shorter text."""
    from ouroboros.tools.plan_dialogue import _quiz_text, attach_own_dialogue, dialogue_view

    detail = "Merge today,\nupdate later."
    question = {"quiz_id": "q1", "question": "Ship now?",
                "options": [{"label": "Ship", "detail": detail, "recommended": True}, {"label": "Wait"}]}
    answer = {"quiz_id": "q1", "state": "answered", "options": ["Ship", "Wait"], "option_details": [detail, ""],
              "answered_index": 0, "comment": "After the tests."}
    dialogue_store.append(harness.drive, "chat", {"direction": "out", "chat_id": 1, "ts": "2026-12-01T10:00:00Z",
                          "type": "quiz", "text": question["question"], "quiz": question})
    dialogue_store.append(harness.drive, "chat", {"direction": "system", "chat_id": 1, "ts": "2026-12-01T10:01:00Z",
                          "type": "quiz_answer", "source": "owner_quiz_answer", "task_id": "discussion",
                          "client_message_id": "quiz_answer:discussion:q1", "text": "host frame", "quiz": answer})
    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    view, _snapshot, _facts = dialogue_view(attach_own_dialogue(ctx, harness.drive, {}, _ASK, persist=True)["own_dialogue"])
    shown = detail.replace("\n", "\n  ")  # a continuation line of the same numbered row
    assert f"[question q1] Ship now? — options: (1) Ship — {shown} (2) Wait; recommended (1)" in view
    assert (f"[answer q1] chose (1) Ship — {shown} (the choice is my human's; the option's words are the asking task's) "
            '— "After the tests."') in view
    assert _quiz_text({"type": "quiz_answer", "quiz": answer}) == '[answer q1] chose (1) Ship — "After the tests."'
    computer = {**answer, "options": ["Run once"], "option_details": ["On this computer"], "computer_offer": True}
    shown = _quiz_text({"type": "quiz_answer", "quiz": computer}, provenance=True)
    assert "Run once — On this computer" in shown and "the option's words are the host's" in shown


def test_an_answers_letter_reaches_the_council_as_the_hosts_word_about_the_task_that_asked(harness):
    """A Continue asks its council while it holds the answer to its predecessor's card. That letter told its one reader
    "You continued under the assumption…", and the council read the whole frame as my human's words to it. It reads
    whose question this was and which task went on. Where the room keeps the answer's own row, the decision is read there
    once, with the asking task, its question and what it went on under beside it and nothing of the letter's envelope; a
    snapshot captured before letters were joined to that row keeps its view."""
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, write_owner_message
    from ouroboros.owner_quiz import recorded_answer_frame
    from ouroboros.tools.plan_dialogue import _quiz_text, attach_own_dialogue, dialogue_view

    ctx = harness.make_ctx()
    ctx.current_chat_id = 1

    def council():
        return dialogue_view(attach_own_dialogue(ctx, harness.drive, {}, _ASK)["own_dialogue"])[0]

    answer = {"quiz_id": "q1", "question": "Five or six slides?", "options": ["five", "six"], "assumption": "Keep to five",
              "asked_at": "2026-12-01T10:00:00Z", "request_id": "slides", "state": "answered",
              "answered_at": "2026-12-01T10:05:00Z", "answered_index": 1, "comment": ""}
    assert write_owner_message(
        harness.drive, recorded_answer_frame(answer, asker="discussion", reader=ctx.task_id), ctx.task_id,
        msg_id="quiz_answer:discussion:q1", kind=KIND_QUIZ_ANSWER,
        quiz_delivery={"task_id": "discussion", "quiz_id": "q1", "canonical_root": str(harness.drive),
                       "answer_snapshot": answer})
    view = council()
    assert (f" · host · [Host letter to task {ctx.task_id} about quiz q1 of task discussion]\n"
            "  [Owner quiz answer] quiz q1 of task discussion — ") in view and " · Owner · " not in view
    assert "Task discussion did not wait for this answer" in view and "You continued" not in view
    dialogue_store.append(harness.drive, "chat", {"direction": "system", "chat_id": 1, "ts": answer["answered_at"],
                          "type": "quiz_answer", "source": "owner_quiz_answer", "task_id": "discussion",
                          "client_message_id": "quiz_answer:discussion:q1", "quiz": answer,
                          "text": recorded_answer_frame(answer, asker="discussion")})
    own = attach_own_dialogue(ctx, harness.drive, {}, _ASK)["own_dialogue"]
    view = dialogue_view(own)[0]
    assert view.count("[answer q1] chose (2) six") == 1 and "[Owner quiz answer]" not in view
    assert view.count("Five or six slides?") == view.count("Keep to five") == 1
    [question] = [line for line in view.splitlines() if "Five or six slides?" in line]
    [went_on] = [line for line in view.splitlines() if "Keep to five" in line]
    assert "task discussion" in question and "Task discussion" in went_on and "You continued" not in view
    assert "Host letter" not in view and str(harness.drive) not in view and "quiz_answer:discussion" not in view
    rows = [json.loads(line) for line in own["text"].split("\n")[1:] if line]
    [kept] = [row for row in rows if row.get("type") == "quiz_answer"]
    assert [sent["msg_id"] for sent in kept["mailbox_deliveries"]] == ["quiz_answer:discussion:q1"]
    before = {key: value for key, value in kept.items() if key != "mailbox_deliveries"}
    assert _quiz_text(before, provenance=True) == (
        "[answer q1] chose (2) six (the choice is my human's; the option's words are the asking task's)")
    # A room's own view adds the question it answered, and nothing of the letter.
    assert _quiz_text(kept) == _quiz_text(before) == "[answer to my question «Five or six slides?»] chose (2) six"


def test_every_view_names_files_sent_alone_and_the_council_who_wrote_a_question():
    """Files sent alone carry no words of my human: the answer row's text is then the host's frame, which the council
    read as their own answer, naming the files itself — a file this work received by its name, a declaration whose
    file never arrived by the transport's reason, so no reception is claimed the recorded facts do not state. The same
    facts ride a press or written words; a card the host writes under the asking task (here a computer offer) said so
    on its answer only. An ordinary room view names files sent alone too: the stored frame holds the whole card, which
    stood there as my human's own words. An answer with words and an answer without attachments keep their text."""
    from ouroboros.answer_facts import question_text
    from ouroboros.chat_uploads import delivery_ref
    from ouroboros.tools.plan_dialogue import _quiz_text

    frame = "The owner answered with an attachment and no words, without choosing an offered option."
    files = {"quiz_id": "q3", "state": "answered", "options": ["Ship", "Wait"],
             "attachments": [{"name": "deck.pdf", "path": "uploads/deck.pdf"}, {"name": "notes.md"}]}
    answer = {"type": "quiz_answer", "text": frame, "quiz": files}
    council = _quiz_text(answer, provenance=True)
    assert council == "[answer q3] answered with files only, no words and no offered option: deck.pdf, notes.md"
    assert "uploads/" not in council  # a host path never rides the council's view
    assert _quiz_text(answer) == council
    # The stored row by its address: the same fact, then the host's whole record, never as my human's words: whose
    # record it is and the task it was written to stand before its bytes.
    for asked, reader in (({"task_id": "deck-maker"}, "task deck-maker"), ({}, "the task that asked")):
        fact, _, record = _quiz_text({**answer, **asked}, addressed=True).partition("\n")
        label = record.removesuffix(frame)
        assert (fact, record) == (council, label + frame) and "host" in label and reader in label, record
    worded = {**answer, "quiz": {**files, "comment": "See the deck."}}
    assert _quiz_text(worded) == '[answer q3] own answer: "See the deck."'
    assert _quiz_text(worded, provenance=True) == ('[answer q3] own answer: "See the deck."\n'
                                                   "[answer attachments: deck.pdf, notes.md]")
    bare = {**answer, "quiz": {key: value for key, value in files.items() if key != "attachments"}}
    assert _quiz_text(bare, provenance=True) == f'[answer q3] own answer: "{frame}"'
    # Only declarations of files that never arrived: no file is named as received.
    never = {"type": "quiz_answer", "text": frame, "quiz": {
        "quiz_id": "q5", "state": "answered", "options": ["Ship", "Wait"],
        "attachments": [delivery_ref({"name": "clip.mp4", "unavailable": "too_large",
                                      "size": 30000000, "limit_bytes": 26214400}),
                       delivery_ref({"name": "notes.md", "unavailable": "download_failed"})]}}
    assert _quiz_text(never, provenance=True) == (
        "[answer q5] answered without words or a choice; attachments unavailable\n"
        "- clip.mp4: not received (reason=too_large, mime=application/octet-stream, size=30000000, "
        "limit_bytes=26214400, ordinal=0)\n"
        "- notes.md: not received (reason=download_failed, mime=application/octet-stream, ordinal=1)")
    assert _quiz_text(never) == _quiz_text(never, provenance=True)
    # Mixed beside no words: the received file is named, the never-received one keeps its reason and place.
    mixed = {"type": "quiz_answer", "text": frame, "quiz": {
        "quiz_id": "q6", "state": "answered", "options": ["Ship", "Wait"],
        "attachments": [{**delivery_ref({"name": "notes.md", "unavailable": "download_failed"}), "ordinal": 7},
                        {"name": "deck.pdf", "mime": "application/pdf", "size": 1200}]}}
    assert _quiz_text(mixed, provenance=True) == (
        "[answer q6] answered with files only, no words and no offered option: deck.pdf\n"
        "- notes.md: not received (reason=download_failed, mime=application/octet-stream, ordinal=7)")
    assert _quiz_text(mixed) == _quiz_text(mixed, provenance=True)
    # A press beside mixed files: the choice, its words, the received file and the never-received one.
    pressed = {"type": "quiz_answer", "text": "host frame", "quiz": {
        "quiz_id": "q7", "state": "answered", "options": ["Ship", "Wait"],
        "answered_index": 0, "comment": "After the tests.",
        "attachments": [delivery_ref({"name": "clip.mp4", "unavailable": "too_large",
                                      "size": 30000000, "limit_bytes": 26214400}),
                        {"name": "deck.pdf", "mime": "application/pdf", "size": 1200}]}}
    assert _quiz_text(pressed, provenance=True) == (
        "[answer q7] chose (1) Ship (the choice is my human's; the option's words are the asking task's) "
        '— "After the tests."\n'
        "[answer attachments: deck.pdf]\n"
        "- clip.mp4: not received (reason=too_large, mime=application/octet-stream, size=30000000, "
        "limit_bytes=26214400, ordinal=0)")
    assert _quiz_text(pressed) == '[answer q7] chose (1) Ship — "After the tests."'
    # A vanished upload is named and unavailable, still never a received file.
    vanished = {"type": "quiz_answer", "text": frame, "quiz": {
        "quiz_id": "q8", "state": "answered", "options": ["Ship", "Wait"],
        "attachments": [{"name": "gone.md", "unavailable": "missing"}]}}
    assert _quiz_text(vanished, provenance=True) == (
        "[answer q8] answered without words or a choice; attachments unavailable\n"
        "- gone.md: unavailable (missing)")
    offer = {"quiz_id": "q4", "question": "Run the job once on this Mac?", "computer_offer": True,
             "options": [{"label": "Run once", "detail": "On this computer"}, {"label": "Not now"}]}
    asked = {"type": "quiz", "text": offer["question"], "quiz": offer}
    assert _quiz_text(asked, provenance=True).endswith("Not now (the question's and the options' words are the host's)")
    assert _quiz_text(asked) == question_text(asked, offer) and "host's" not in _quiz_text(asked)
    assert "host's" not in _quiz_text({**asked, "quiz": {**offer, "computer_offer": False}}, provenance=True)


@pytest.mark.parametrize("native_hint", [100_000, 1_000])
def test_mixed_delivery_keeps_full_file_and_exact_overflow_range(harness, monkeypatch, native_hint):
    from types import SimpleNamespace
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, dialogue_slot_inputs, render_dialogue
    from ouroboros.tools import review_synthesis
    from ouroboros.tools.scope_required_sources import source_text_identity
    from ouroboros import review_native_episode

    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    dialogue_store.append(harness.drive, "chat", {"direction": "out", "chat_id": 1,
                 "text": "OLDER " + "discussion " * 22000})
    dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1,
                 "text": "LATEST CHOICE"})
    dialogue_store.append(harness.drive, "progress", {"chat_id": 1, "content": "PROGRESS ROW " * 50})
    manifest = attach_own_dialogue(ctx, harness.drive, {}, _ASK, persist=True)
    own = manifest["own_dialogue"]
    packet = "## THE PLAN\n\nOutline first.\n\n".join(render_dialogue(manifest))  # the rows, the plan, this capture's facts
    seams = (0, len(render_dialogue(manifest)[0]) + len("## THE PLAN\n\nOutline first.\n\n"))  # as its assembly records
    assert "PROGRESS ROW" not in packet  # never inline, for any route
    def slot(name, native=False, session=False):
        return SimpleNamespace(slot_id=name, model="same/model", role_hint="plan reviewer", use_local=False, session_profile=name,
                               route=ReviewRouteKind.AGENT_SESSION if session else ReviewRouteKind.API_CHAT,
                               retrieves=native or session, native_retrieval=native)
    slots = [slot("small"), slot("large"), slot("native", native=True), slot("delegated", session=True)]
    monkeypatch.setattr(review_synthesis, "per_slot_input_token_limits", lambda *a, **k: {"small": 4000, "large": 200000})
    declarations = []
    def bound(*a, **kwargs):
        declarations.append(kwargs)
        return native_hint
    monkeypatch.setattr(review_native_episode, "review_native_transcript_bound", bound)
    delivery = dialogue_slot_inputs(slots, system_prompt="governance", user_content=packet,
                                   session_task=packet, manifest=manifest, slot_messages={}, native_mandatory_chars=len(packet), session_root=str(harness.workspace), task_id=ctx.task_id,
                                   output_contract=PLAN_REPLY_CONTRACT, seams=seams)
    small = json.dumps(delivery["slot_messages"]["small"], ensure_ascii=False)
    large = json.dumps(delivery["slot_messages"]["large"], ensure_ascii=False)
    assert "LATEST CHOICE" in small and "exact omitted prefix" in small
    assert "1 earlier conversation rows before line 3" in small and "OLDER " not in small and "OLDER " in large
    coverage = delivery["dialogue_delivery"]
    assert coverage["small"]["conversation_inline_rows"] == 1 and coverage["small"]["conversation_first_inline_line"] == 3
    assert coverage["large"]["conversation_inline_rows"] == 2 and coverage["large"]["delivery"] == "packet"
    native = delivery["slot_session_tasks"]["native"]
    assert "exact omitted prefix" in native and coverage["native"]["delivery"] == "native_retrieving"
    if native_hint == 100_000:
        assert "LATEST CHOICE" in native
    else:
        # An irreducible first send is retained above the hint, with its source.
        assert delivery["slot_prompt_chars"]["native"] > native_hint
        assert own["source_ref"]["path"] in native
        assert Path(own["file"]).read_text(encoding="utf-8") == own["text"]
    assert declarations[0]["mandatory_read_chars"] == len(packet)
    delegated = delivery["slot_session_tasks"]["delegated"]
    # The delegated session gets the same inline conversation (no invented window) plus the pointer.
    assert "OLDER " in delegated and "LATEST CHOICE" in delegated and "MANDATORY FULL READ" not in delegated
    assert coverage["delegated"] == {**coverage["large"], "delivery": "delegated_session", "window": "unknown", "file": own["file"]}
    assert delivery["request_policy"]["observed_sources"] == [{
        "root": "artifact_store", "path": own["source_ref"]["path"], "file": own["file"], "observed_role": "own_room_snapshot",
        **source_text_identity(own["text"].encode("utf-8"))}]
    # Every slot's send ends with ITS OWN panel seat: a shared packet cannot say "your".
    last_user = {sid: user_text(delivery["slot_messages"][sid][-1]["content"]) for sid in ("small", "large")}
    seat = {sid: f"\n## YOUR PANEL SEAT\n\n`{sid}`\n" for sid in last_user}
    assert all(last_user[sid].endswith(seat[sid]) for sid in last_user)
    assert last_user["large"].removesuffix(seat["large"]) == packet  # the seat is the only addition
    assert native.endswith("\n## YOUR PANEL SEAT\n\n`native`\n") and delegated.endswith("\n## YOUR PANEL SEAT\n\n`delegated`\n")
    assert own["file"] in delegated and "1M" not in delegated
    # Every seat kind keeps every capture fact, after the plan; a packet seat's marked block holds none.
    for text in (last_user["small"], last_user["large"], native, delegated):
        after = text[text.index("## THE PLAN"):]
        assert f"Captured {own['captured_at']}." in after and f"`{own['locator']}`" in after and "## RELATED ROOMS" in after
    for sid in ("small", "large"):
        marked = delivery["slot_messages"][sid][-1]["content"][0]
        assert "cache_control" in marked and own["sha256"] not in marked["text"] and own["captured_at"] not in marked["text"]
    source = read_actor_source_bytes(harness.drive, ctx.task_id, own["source_ref"])
    assert len(source) > 120000 and source.decode() == own["text"]
    import re
    match = re.search(r'::lines=2-(\d+)', native)
    # The ordinary hint omits only OLDER; the tiny one addresses the whole snapshot.
    assert match and int(match[1]) == (2 if native_hint == 100_000 else own["lines"])
    assert not (harness.workspace / ".ouroboros-review").exists()


@pytest.mark.parametrize("use_local", [None, True], ids=["local-main", "explicit-local-hint"])
def test_a_session_with_a_resolved_window_is_fitted_and_without_one_keeps_the_session_ceiling(harness, monkeypatch, use_local):
    """Neither a local-only Main nor a stale slot's explicit local hint sizes the delegated session. A resolved window
    does; without one this room, shorter than the ceiling a session's first send keeps, goes whole."""
    from dataclasses import replace

    from ouroboros import capability_evidence as ce, config, reviewer_window
    from ouroboros.reviewer_slot_config import review_pool_slots
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, dialogue_slot_inputs, render_dialogue
    from ouroboros.tools.review_brief_coupling import BriefInputs, first_send_bound
    from tests.review_pool_rosters import pool_roster, pool_seat

    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    dialogue_store.append(harness.drive, "chat", {"direction": "out", "chat_id": 1, "text": "OLDER " + "discussion " * 22000})
    dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1, "text": "LATEST CHOICE"})
    manifest = attach_own_dialogue(ctx, harness.drive, {}, _ASK, persist=True)
    packet = "## THE PLAN\n\nOutline first.\n\n".join(render_dialogue(manifest))
    seams = (0, len(render_dialogue(manifest)[0]) + len("## THE PLAN\n\nOutline first.\n\n"))
    model = "cursor=grok"
    settings = {"USE_LOCAL_MAIN": True, "OUROBOROS_SUBAGENTS": pool_roster(
        pool_seat("delegated", model, kind="agent_session"))}
    monkeypatch.setenv("USE_LOCAL_MAIN", "true")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(harness.drive))
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_TOKENS", "65536")
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    monkeypatch.setattr(config, "DATA_DIR", harness.drive)
    from ouroboros.provider_models import review_model_uses_local

    assert review_model_uses_local(model, settings=settings) is True
    [session] = review_pool_slots(snapshot=settings, role_hint="plan reviewer")
    assert session.retrieves and not session.use_local
    session = replace(session, use_local=use_local)
    health = ce.MetadataWindow(16_384, ce.SOURCE_LOCAL_HEALTH, "fixture")
    health.density_scope = "tokenizer-v1:owned:local-main"
    monkeypatch.setattr(ce, "_local_health_window", lambda _model: health)
    ce.record_token_density(harness.drive, model, prompt_chars=80_000, prompt_tokens=40_000,
                            tokenizer=health.density_scope)
    local = reviewer_window.resolve_reviewer_window(model, use_local=True).sizing_window()
    assert local == 16_384 and reviewer_window.reviewer_tokenizer(model, local) == (health.density_scope, True)
    ack = ce.record_owner_ack(harness.drive, provider="agent_session", model=session.model, window_tokens=40_000)
    delegated = reviewer_window.resolve_reviewer_window(model, session=True, use_local=use_local).sizing_window()
    assert delegated == 40_000 and reviewer_window.reviewer_tokenizer(model, delegated, use_local=use_local) == ("", False)
    assert first_send_bound(BriefInputs(model=model, delegated=True, use_local=use_local)) == 4 * int(30_000 / 1.65)
    fitted = dialogue_slot_inputs([session], system_prompt="g", user_content=packet, session_task=packet, manifest=manifest,
                                  slot_messages={}, native_mandatory_chars=len(packet), session_root=str(harness.workspace), task_id=ctx.task_id,
                                  output_contract=PLAN_REPLY_CONTRACT, seams=seams)
    task = fitted["slot_session_tasks"]["delegated"]
    assert "LATEST CHOICE" in task and "OLDER " not in task and "1 earlier conversation rows before line 3" in task
    assert fitted["dialogue_delivery"]["delegated"]["window"] == "owner_ack"
    ce.revoke_owner_ack(harness.drive, ack["route_fp"])
    whole = dialogue_slot_inputs([session], system_prompt="g", user_content=packet, session_task=packet, manifest=manifest,
                                 slot_messages={}, native_mandatory_chars=len(packet), session_root=str(harness.workspace), task_id=ctx.task_id,
                                 output_contract=PLAN_REPLY_CONTRACT, seams=seams)
    assert "OLDER " in whole["slot_session_tasks"]["delegated"] and whole["dialogue_delivery"]["delegated"]["window"] == "unknown"


def test_a_session_reviewers_room_read_rides_its_plan_row(tmp_path):
    """The journal's fold over the declared snapshot reaches the plan row a reply settles from as a fact, attestation
    `harness_observed` and `room_read_coverage`, exactly as a native seat's does. A session with no fold stays
    `unobserved`, and so does a file that no longer hashes to the declared snapshot: whatever the harness read there
    was not this revision, which is neither a read nor 0 of N. An undeclared source never answers for the room."""
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_session_reads import session_read_facts
    from ouroboros.review_substrate import ReviewSlot
    from ouroboros.tools.plan_review_runtime import ROOM_SNAPSHOT_ROLE, _plan_row_from_actor
    from ouroboros.tools.scope_required_sources import source_text_identity
    from tests.test_review_session_reads import _claude_event, _journal

    slot = ReviewSlot(slot_id="s1", model="cursor=grok", route=ReviewRouteKind.AGENT_SESSION)
    snapshot = tmp_path / "plan-dialogue-1.jsonl"
    snapshot.write_text("first\nsecond\n", encoding="utf-8")
    declared = {"root": "artifact_store", "path": snapshot.name, "file": str(snapshot), "observed_role": ROOM_SNAPSHOT_ROLE,
                **source_text_identity(snapshot.read_bytes())}
    _journal(tmp_path, _claude_event(str(snapshot)), run="run")

    def row(policy):
        usage = session_read_facts(str(tmp_path / "run"), policy, session_root=str(tmp_path))
        return _plan_row_from_actor({"slot_id": "s1", "model": "cursor=grok", "status": "ok", "raw_text": CLEAN, "usage": usage,
                                     "operation_id": "op-s1", "operation_state": "settled"}, slot)

    read = row({"observed_sources": [declared]})
    assert read["host_file_read_attestation"] == "harness_observed" and read["room_read_coverage"] == {
        "status": "complete", "covered_chars": 13, "complete_chars": 13, "provenance": "harness_observed"}
    assert "room_read_coverage" not in row({"observed_sources": [{key: value for key, value in declared.items() if key != "observed_role"}]})
    snapshot.write_text("rewritten\n", encoding="utf-8")
    assert "room_read_coverage" not in row({"observed_sources": [declared]})
    plain = row({})
    assert plain["host_file_read_attestation"] == "unobserved" and "room_read_coverage" not in plain


def test_plan_record_sources_survive_real_child_promotion_and_cleanup(harness):
    """A plan written and asked in a child's execution drive: once the child's result is
    promoted and its drive removed, the parent reads every revision's exact text and every
    participant's exact delivery (with the room as it was shown) and reply."""
    from ouroboros import plan_record
    from ouroboros.headless import copy_child_task_result, prepare_task_drive, remove_subagent_task_drive, retry_child_task_refs
    from ouroboros.review_ledger import read_source
    from ouroboros.task_results import write_task_result

    ctx = harness.make_ctx(task_id="source")
    parent = harness.drive
    child = prepare_task_drive(parent, "source", "empty")
    ctx.drive_root = child
    ctx.current_chat_id = 1
    harness.install({})
    dialogue_store.append(child, "chat", {"direction": "in", "chat_id": 1, "text": "Must survive cleanup"})
    _write(ctx, ask="council")
    record = plan_record.load_plan_record(child, "source")
    seats = record["asks"][0]["participants"]
    exact = {"revision": read_actor_source_bytes(child, "source", record["revisions"][0]["text_ref"]),
             **{(p["seat_id"], role): read_source(child, "source", p[role]) for p in seats for role in ("delivery_ref", "reply_ref")}}
    assert all(b"Must survive cleanup" in exact[(p["seat_id"], "delivery_ref")] for p in seats)
    write_task_result(child, "source", "completed")
    copied = copy_child_task_result(parent, {"id": "source", "drive_root": str(child)})
    assert copied["child_ref_promotion"]["status"] == "incomplete"
    copied = retry_child_task_refs(parent, child, "source")
    assert copied["child_ref_promotion"]["status"] == "complete"
    assert remove_subagent_task_drive(parent, "source", live=lambda _task: False) is True
    assert not child.exists()
    promoted = plan_record.load_plan_record(parent, "source")
    assert [r["content_sha256"] for r in promoted["revisions"]] == [r["content_sha256"] for r in record["revisions"]]
    assert read_actor_source_bytes(parent, "source", promoted["revisions"][0]["text_ref"]) == exact["revision"]
    for p in promoted["asks"][0]["participants"]:
        for role in ("delivery_ref", "reply_ref"):
            assert read_source(parent, "source", p[role]) == exact[(p["seat_id"], role)], (p["seat_id"], role)


def test_same_root_sibling_rooms_are_pointers_and_unrelated_rooms_stay_private(harness):
    from ouroboros.projects_registry import create_project, bind_task_to_project
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.plan_dialogue import related_rooms

    projects = {name: create_project(harness.drive, name, name=name) for name in ('own', 'sibling', 'unrelated')}
    for tid, name, root in [('child-a', 'own', 'parent'), ('child-b', 'sibling', 'parent'), ('private', 'unrelated', 'different-root')]:
        bind_task_to_project(harness.drive, tid, projects[name]['id'], origin={'absent': 'system'})
        write_task_result(harness.drive, tid, 'running', parent_task_id=root, root_task_id=root)
    ctx = harness.make_ctx(task_id='child-a')
    ctx.task_metadata = {'parent_task_id': 'parent', 'root_task_id': 'parent'}
    pointers = related_rooms(ctx, harness.drive, projects['own']['chat_id'])
    assert {p['locator'] for p in pointers} == {'chat:1', f"chat:{projects['sibling']['chat_id']}"}
    assert all(p['delivery'] == 'pointer_only' and 'text' not in p for p in pointers)


@pytest.mark.parametrize("failed,problem", [
    ("parent", "binding"), ("sibling", "binding"), ("sibling", "store"), ("unrelated", "store"),
    ("sibling", "wrong_binding"), ("sibling", "wrong_body"), ("sibling", "missing_body"), ("sibling", "idless_body"),
    ("parent", "foreign_body"),
])
def test_a_partial_related_room_read_keeps_verified_pointers_and_replays_them(harness, monkeypatch, failed, problem):
    from unittest.mock import patch

    from ouroboros import store, task_store
    from ouroboros.contracts.chat_id_policy import project_chat_id
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, render_dialogue
    from tests._bindings import save_bindings
    from tests._legacy_plan_shared import seed_plan_review_state, v2_state, wave
    from tests._store_shared import seed_result, unreadable_result

    ctx, root = harness.make_ctx(), harness.drive
    ctx.task_metadata = {"parent_task_id": "parent", "root_task_id": "root"}
    chats = {ctx.task_id: 2, "parent": 3, "sibling": 4, "unrelated": 5}
    bindings = {tid: {"task_id": tid, "project_id": tid, "project_chat_id": chat, "origin_absent": "system"}
                for tid, chat in chats.items()}
    # The root independently names this room. A broken second binding cannot leave a gap there.
    bindings["covered"] = {"project_id": "old", "project_chat_id": str(project_chat_id("old"))}
    seed_result(root, "root", {"status": "running", "chat_id": project_chat_id("old")})
    for tid in ("sibling", "unrelated"):
        seed_result(root, tid, {"status": "running", "root_task_id": "root" if tid == "sibling" else "different"})
    rows = [{"id": tid, "chat_id": chat, "name": f"Room {tid}"} for tid, chat in chats.items()]
    # The older room has a derived address. Its broken launch settings do not affect its history.
    rows.append({"id": "old", "name": "Earlier  room", "working_dir": False, "lifecycle": "tombstoned"})
    registry_path(root).write_text(json.dumps({"projects": rows}), encoding="utf-8")
    save_bindings(root, {"bindings": bindings})
    dialogue_store.append(root, "chat", {"chat_id": 2, "direction": "in", "text": "Own discussion"})

    with monkeypatch.context() as fault:
        if problem in ("binding", "wrong_binding"):
            damage = {"project_chat_id": str(chats[failed])} if problem == "binding" else {"task_id": "unrelated"}
            damaged = {**bindings[failed], **damage}
            save_bindings(root, {"bindings": {**bindings, failed: damaged}})
        elif problem == "foreign_body":
            # An unbound parent admitted in Main falls back to its document.
            seed_result(root, failed, {"status": "running", "root_task_id": "root", "chat_id": 1})
            save_bindings(root, {"bindings": {tid: row for tid, row in bindings.items() if tid != failed}})
            with store.open_store(root, write=True) as txn:
                txn.conn.execute("UPDATE task_bodies SET body=json_set(body,'$.task_id','unrelated','$.chat_id',?) "
                                 "WHERE task_id=?", (chats["unrelated"], failed))
                assert txn.row(failed, "chat_id") == "1"
        elif problem.endswith("_body"):
            with store.open_store(root, write=True) as txn:
                if problem == "missing_body":
                    txn.conn.execute("DELETE FROM task_bodies WHERE task_id=?", (failed,))
                elif problem == "idless_body":
                    txn.conn.execute("UPDATE task_bodies SET body=json_remove(body,'$.task_id') WHERE task_id=?", (failed,))
                else:
                    txn.conn.execute("UPDATE task_bodies SET body=json_set(body,'$.task_id','unrelated') WHERE task_id=?", (failed,))
        else:
            unreadable_result(fault, failed, root=root)
        with patch.object(task_store, "read_document", wraps=task_store.read_document) as read:
            captured = attach_own_dialogue(ctx, root, {}, _ASK, persist=True)
        opened = {call.args[1] for call in read.call_args_list}
        assert {"covered", "unrelated"}.isdisjoint(opened)
        if problem.endswith("binding"):
            assert failed not in opened
        assert ("sibling" in opened) == (failed != "sibling" or not problem.endswith("binding"))

    own = captured["own_dialogue"]
    assert own["label"] == f"Room {ctx.task_id}" and "Own discussion" in own["text"]
    expected = {"Main", "Earlier  room", "Room parent", "Room sibling"} - {f"Room {failed}"}
    assert {p["label"] for p in captured["related_rooms"]} == expected
    assert f"chat:{chats['unrelated']}" not in {p["locator"] for p in captured["related_rooms"]}
    conversation, pointers = render_dialogue(captured)
    assert "Own discussion" in conversation and all(label in pointers for label in expected)
    assert "Room unrelated" not in pointers and "simulated unreadable" not in pointers
    if failed == "unrelated":
        assert not captured.get("related_rooms_gap") and "related rooms could not be checked" not in pointers
    else:
        assert captured["related_rooms_gap"] and "related rooms could not be checked" in pointers

    if problem.endswith("_body"):
        seed_result(root, failed, {"status": "running", "root_task_id": "root"})
    save_bindings(root, {"bindings": bindings})
    recorded = wave(author_request_fingerprint=_ASK, dialogue_source_ref=own["source_ref"], evidence_manifest_full=captured)
    seed_plan_review_state(root, ctx.task_id, v2_state(recorded))
    assert attach_own_dialogue(ctx, root, {}, _ASK, persist=True) == captured
    fresh = attach_own_dialogue(ctx, root, {}, "next")
    assert not fresh.get("related_rooms_gap") and len(fresh["related_rooms"]) == 4


def test_related_room_lookup_skips_unrelated_bindings_and_underived_roots(harness, monkeypatch):
    from unittest.mock import patch
    from ouroboros import store, store_bindings, task_store
    from ouroboros.projects_registry import create_project
    from ouroboros.tools.plan_dialogue import related_rooms
    from tests._bindings import _traced, save_bindings
    from tests._store_shared import seed_old_task

    ctx, root = harness.make_ctx(), harness.drive
    ctx.task_metadata = {"root_task_id": "tree"}
    rooms = {pid: create_project(root, pid, name=pid)["chat_id"] for pid in ("known", "other")}

    def lookup(costs):
        with monkeypatch.context() as trace, patch.object(task_store, "read_document", wraps=task_store.read_document) as read:
            steps = []
            _traced(trace, steps=steps)
            pointers = related_rooms(ctx, root, None)
            assert {p["label"] for p in pointers} == {"Main", "known"}
            assert {call.args[1] for call in read.call_args_list} == {ctx.task_id, "tree", "sibling"}
            costs.append(len(steps))
            return pointers

    links, independent, pinned = {}, [], []
    for count in (10, 2000):
        with store.open_store(root, write=True) as txn:
            for i in range(count + 1):
                tid, pid = (f"unrelated-{i}", "other") if i else ("sibling", "known")
                seed_old_task(txn, tid, root_task_id=(tid if i % 2 else None) if i else "\ttree\u3000")
                links[tid] = {"project_id": pid, "project_chat_id": rooms[pid], "origin_absent": "system"}
        save_bindings(root, {"bindings": links})
        with store.open_store(root, write=True) as txn:
            txn.conn.execute("ANALYZE")
        expected = lookup(independent)
        with store_bindings.one_read(), monkeypatch.context() as guard:
            held = store_bindings.projection(root)
            for method in ("__iter__", "items", "keys", "values"):
                guard.setattr(type(held), method, lambda _: pytest.fail("scanned the pinned bindings"))
            assert lookup(pinned) == expected
    for costs in (independent, pinned):
        assert 0 < costs[1] <= 2 * costs[0], costs


def test_related_rooms_addresses_candidates_and_delivers_through_attach(harness):
    from unittest.mock import patch
    from ouroboros import store, task_store
    from ouroboros.contracts.chat_id_policy import project_chat_id
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, related_rooms
    from tests._bindings import save_bindings
    from tests._store_shared import seed_old_task, seed_result

    ctx, root = harness.make_ctx(), harness.drive
    ctx.task_metadata = {"parent_task_id": "old-parent", "root_task_id": "root"}
    seed_result(root, "root", {"status": "running", "chat_id": project_chat_id("old")})
    kin = {"top-in": ("top-in", 10, {"root_task_id": "root", "metadata": {"root_task_id": "other"}}),
           "strip-root": ("strip-root", 11, {"root_task_id": "\t\x85root\u00a0\u3000"}),
           "\tsib-raw\u00a0": ("raw-sib", 12, {"root_task_id": " \nroot\x0b"}), "\nroot\u00a0": ("raw-old", 13, None),
           "\rroot\u2028": ("raw-blank", 14, {"root_task_id": " \t ", "metadata": {"root_task_id": "other"}}),
           "kin\x00id": ("zero-id", 15, {"root_task_id": "root"}), "17": ("numeric-id", 16, None)}
    private = {"top-out": ("top-out", 20, {"root_task_id": "other", "metadata": {"root_task_id": "root"}}),
               "nested-only": ("nested-only", 21, {"metadata": {"root_task_id": "root"}}),
               "blank-top": ("blank-top", 22, {"root_task_id": " \t\u00a0 ", "metadata": {"root_task_id": "root"}}),
               "v770-nested": ("v770-nested", 23, None), "zero-tail": ("zero-tail", 24, {"root_task_id": "root\x00"}),
               "own\x00a": ("zero-own", 25, {"root_task_id": "root\x00a"}),
               "sib\x00a": ("zero-a", 26, {"root_task_id": "\troot\x00a\u00a0"}),
               "sib\x00b": ("zero-b", 27, {"root_task_id": "root\x00b"})}
    rows = [{"id": "own", "chat_id": 2, "name": "Room own"},
            {"id": "old-parent", "chat_id": 3, "name": "Old parent", "working_dir": False},
            {"id": "old", "name": "Earlier  room", "working_dir": False, "lifecycle": "tombstoned"}]
    bindings = {ctx.task_id: {"task_id": ctx.task_id, "project_id": "own", "project_chat_id": 2, "origin_absent": "system"},
                "old-parent": {"project_id": "old-parent", "project_chat_id": 3, "origin_absent": "system"}}
    for tid, (pid, chat, doc) in (*kin.items(), *private.items()):
        rows.append({"id": pid, "chat_id": chat, "name": f"Room {pid}"})
        bindings[tid] = {"project_id": pid, "project_chat_id": chat, "origin_absent": "system"}
        if doc is not None:
            seed_result(root, tid, {"status": "running", **doc})
    with store.open_store(root, write=True) as txn:
        seed_old_task(txn, "17", task_id=17, root_task_id="root")
        seed_old_task(txn, "\nroot\u00a0")
        seed_old_task(txn, "v770-nested", metadata={"root_task_id": "root"})
        assert txn.row("v770-nested", "root_task_id") is None and not txn.row("old-parent", "task_id")
    registry_path(root).write_text(json.dumps({"projects": rows}), encoding="utf-8")
    save_bindings(root, {"bindings": bindings})
    dialogue_store.append(root, "chat", {"chat_id": 2, "direction": "in", "text": "Own discussion"})

    wanted = {"Main", "Earlier  room", "Old parent", *(f"Room {pid}" for pid, _, _ in kin.values())}
    with patch.object(task_store, "read_document", wraps=task_store.read_document) as read:
        assert {p["label"] for p in related_rooms(ctx, root, 2)} == wanted
    opened = {call.args[1] for call in read.call_args_list}
    assert kin.keys() <= opened and {"old-parent", "top-out", "zero-tail", "own\x00a", "sib\x00a", "sib\x00b"}.isdisjoint(opened)

    nul_ctx = harness.make_ctx(task_id="own\x00a")
    nul_ctx.task_metadata = {"root_task_id": "\troot\x00a\u00a0"}
    with patch.object(task_store, "read_document", wraps=task_store.read_document) as read:
        assert {p["label"] for p in related_rooms(nul_ctx, root, 25)} == {"Main", "Room zero-a"}
    nul_opened = {call.args[1] for call in read.call_args_list}
    assert "sib\x00a" in nul_opened and "sib\x00b" not in nul_opened

    attached = attach_own_dialogue(ctx, root, {}, "probe")
    assert not attached.get("related_rooms_gap") and {p["label"] for p in attached["related_rooms"]} == wanted
    substrate = harness.install({})
    _write(ctx, ask="council")
    sent = user_text(substrate.calls[0]["request"].slot_messages["s1"][-1]["content"])
    assert all(label in sent for label in wanted) and "related rooms could not be checked" not in sent
    assert all(f"Room {pid}" not in sent for pid, _, _ in private.values())


@pytest.mark.parametrize("pinned", [False, True])
def test_related_rooms_keeps_one_binding_revision_even_when_a_writer_moves_a_sibling(harness, monkeypatch, pinned):
    import sqlite3
    from contextlib import closing, nullcontext

    from ouroboros import store, store_binding_rows, store_bindings, task_store
    from ouroboros.projects_registry import create_project
    from ouroboros.tools.plan_dialogue import related_rooms
    from tests._bindings import save_bindings
    from tests._store_shared import seed_result

    ctx, root = harness.make_ctx(), harness.drive
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")
    ctx.task_metadata = {"parent_task_id": "early", "root_task_id": "root"}
    projects = {pid: create_project(root, pid, name=pid)["chat_id"] for pid in ("parent", "before", "after")}

    def held(pid):
        return {"project_id": pid, "project_chat_id": projects[pid], "origin_absent": "system"}

    seed_result(root, "sib", {"status": "running", "root_task_id": "root"})
    save_bindings(root, {"bindings": {"early": held("parent"), "sib": held("before")}})
    candidates = task_store.plan_candidates

    def move():
        with closing(sqlite3.connect(store.store_path(root), timeout=0)) as writer, writer:
            writer.row_factory = sqlite3.Row
            other = store.Txn(writer)
            seq = store_bindings._state(other)["seq"] + 1
            store_bindings._put(other, "sib", held("after"), seq, True)
            other.set_meta(store_bindings.SEQ, seq)

    def during(txn, tree_id):
        selection = candidates(txn, tree_id)
        move()
        return selection

    def labels(gaps=None):
        return {p["label"] for p in related_rooms(ctx, root, None, gaps=gaps)}

    def fail(txn, ids):
        assert txn.conn.in_transaction and set(ids) == {"root"}
        raise store.StoreError("temporary lineage failure")

    with monkeypatch.context() as scoped, store_bindings.one_read() if pinned else nullcontext():
        if pinned:
            store_bindings.projection(root)
            move()
        else:
            scoped.setattr(task_store, "plan_candidates", during)
        assert labels() == {"Main", "parent", "before"}
        if not pinned:
            scoped.setattr(task_store, "plan_candidates", candidates)
        scoped.setattr(store_binding_rows, "capture_lineage", fail)
        with pytest.raises(store.StoreError):
            labels()
        gaps = set()
        assert labels(gaps) == {"Main", "parent", "before" if pinned else "after"} and gaps == {"task_record"}
    assert labels() == {"Main", "parent", "after"}


@pytest.mark.parametrize("failure", ["selection", "ancestor", "root", "bound_ancestor", "direct_bindings"])
def test_candidate_selection_failure_keeps_proven_relatives_and_main(harness, monkeypatch, failure):
    from contextlib import nullcontext

    from ouroboros import projects_registry, store, store_binding_rows, store_bindings, task_store
    from ouroboros.contracts.chat_id_policy import project_chat_id
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, related_rooms, render_dialogue
    from tests._bindings import save_bindings
    from tests._store_shared import seed_old_task, seed_result

    ctx, root = harness.make_ctx(), harness.drive
    ctx.task_metadata = {"parent_task_id": "old-parent", "root_task_id": "root"}
    seed_result(root, "root", {"status": "running", "chat_id": project_chat_id("old")})
    seed_result(root, "sibling", {"status": "running", "root_task_id": "root"})
    registry_path(root).write_text(json.dumps({"projects": [
        {"id": "own", "chat_id": 2, "name": "Room own"}, {"id": "sibling", "chat_id": 4, "name": "Room sibling"},
        {"id": "old-parent", "chat_id": 3, "name": "Old parent", "working_dir": False},
        {"id": "ancestor", "chat_id": 5, "name": "Room ancestor"},
        {"id": "old", "name": "Earlier  room", "working_dir": False, "lifecycle": "tombstoned"},
    ]}), encoding="utf-8")
    bindings = {
        ctx.task_id: {"task_id": ctx.task_id, "project_id": "own", "project_chat_id": 2, "origin_absent": "system"},
        "sibling": {"task_id": "sibling", "project_id": "sibling", "project_chat_id": 4, "origin_absent": "system"},
    }
    if failure not in ("root", "bound_ancestor"):
        bindings["old-parent"] = {"project_id": "old-parent", "project_chat_id": 3, "origin_absent": "system"}
    if failure == "bound_ancestor":
        bindings["ancestor"] = {"task_id": "ancestor", "project_id": "ancestor", "project_chat_id": 5,
                                "origin_absent": "system"}
        for chat in (1, 3, 4, 5, project_chat_id("old")):
            dialogue_store.append(root, "chat", {"chat_id": chat, "direction": "in", "text": "Foreign discussion"})
    save_bindings(root, {"bindings": bindings})
    dialogue_store.append(root, "chat", {"chat_id": 2, "direction": "in", "text": "Own discussion"})

    if failure == "direct_bindings":
        slim_rows = store_bindings.slim_rows_in

        def fail_direct_bindings(txn, ids):
            assert txn.conn.in_transaction
            if set(ids) & {"old-parent", "root"}:
                raise store.StoreError("private candidate outage")
            return slim_rows(txn, ids)

        monkeypatch.setattr(store_bindings, "slim_rows_in", fail_direct_bindings)
        with pytest.raises(store.StoreError):
            related_rooms(ctx, root, 2)
        gaps = set()
        assert {p["label"] for p in related_rooms(ctx, root, 2, gaps=gaps)} == {"Main", "Room sibling"} and gaps
        return

    def fail_candidates(txn, tree_id):
        assert tree_id == "root" and hasattr(txn, "conn")
        raise store.StoreError("private candidate outage")

    proven, queried = {"Main", "Earlier  room", "Old parent"}, set()
    if failure == "selection":
        monkeypatch.setattr(task_store, "plan_candidates", fail_candidates)
    else:
        broken = {"ancestor": "broken", "root": "root", "bound_ancestor": "ancestor"}[failure]
        parent_doc = {"chat_id": 3, "root_task_id": "root"}
        if failure != "root":
            parent_doc["parent_task_id"] = broken
        seed_result(root, "old-parent", {"status": "running", **parent_doc})
        if failure == "bound_ancestor":
            with store.open_store(root, write=True) as txn:
                seed_old_task(txn, "ancestor", metadata={"root_task_id": "root"})
                assert txn.row("ancestor", "root_task_id") is None
                assert "ancestor" not in {tid for tid, in task_store.plan_candidates(txn, "root").tuples()}
        capture = store_binding_rows.capture_lineage

        def fail_one_branch(txn, ids):
            ids = tuple(ids)
            queried.update(ids)
            if broken in ids:
                raise store.StoreError("private candidate outage")
            return capture(txn, ids)

        for target in (store_binding_rows, projects_registry):
            monkeypatch.setattr(target, "capture_lineage", fail_one_branch)
        proven.add("Room sibling")
        if failure == "root":
            proven.remove("Earlier  room")

    def check_plan(fingerprint, expected, *, partial):
        captured = attach_own_dialogue(ctx, root, {}, fingerprint, persist=True)
        assert bool(captured.get("related_rooms_gap")) is partial
        assert {p["label"] for p in captured["related_rooms"]} == expected
        conversation, pointers = render_dialogue(captured)
        assert ("the list of related rooms could not be checked in full" in pointers) is partial
        assert ("related rooms could not be checked" in pointers) is partial
        assert "private candidate outage" not in pointers and all(label in pointers for label in expected)
        return captured, conversation + pointers

    def check_rooms(expected, fingerprint, *, partial, needed=None):
        for scope in (nullcontext(), store_bindings.one_read()):
            with scope:
                queried.clear()
                if partial:
                    with pytest.raises(store.StoreError):
                        related_rooms(ctx, root, 2)
                else:
                    assert {p["label"] for p in related_rooms(ctx, root, 2)} == expected
                    assert queried == needed
                queried.clear()
                gaps = set()
                assert {p["label"] for p in related_rooms(ctx, root, 2, gaps=gaps)} == expected
                assert bool(gaps) is partial and (needed is None or queried == needed)
        queried.clear()
        captured, rendered = check_plan(fingerprint, expected, partial=partial)
        assert needed is None or queried == needed
        return captured, rendered

    if failure in ("ancestor", "bound_ancestor"):
        if failure == "bound_ancestor":
            proven.remove("Old parent")
        expected = proven if failure == "ancestor" else proven | {"Room ancestor"}
        needed = {"root"} if failure == "ancestor" else {"old-parent", "root"}
        captured, _ = check_rooms(expected, "with-binding", partial=False, needed=needed)
        assert "Own discussion" in captured["own_dialogue"]["text"]
        if failure == "ancestor":
            return
        save_bindings(root, {"bindings": {tid: row for tid, row in bindings.items() if tid != "ancestor"}})
    captured, _ = check_rooms(proven, _ASK, partial=True)
    if failure == "bound_ancestor":
        assert "ancestor" in queried and "Own discussion" in captured["own_dialogue"]["text"]
        # Without our binding the same unreadable link also blocks our own address.
        save_bindings(root, {"bindings": {"sibling": bindings["sibling"]}})
        unplaced, rendered = check_plan("unplaced", proven, partial=True)
        own = unplaced["own_dialogue"]
        assert own["chat_id"] is None and own["gap"] and own["text"] == ""
        assert not own.get("locator") and not own.get("source_ref") and "own room source unavailable" in rendered
        assert {(p["label"], p["locator"]) for p in unplaced["related_rooms"]} == {
            ("Main", "chat:1"), ("Earlier  room", f"chat:{project_chat_id('old')}"), ("Room sibling", "chat:4")}
        assert all(p["delivery"] == "pointer_only" and "text" not in p for p in unplaced["related_rooms"])
        for text in ("Own discussion", "Foreign discussion", "private candidate outage"):
            assert text not in str(unplaced) and text not in rendered


@pytest.mark.parametrize("problem,order", [
    ("binding", "bad_first"), ("binding", "good_first"), ("store", "bad_first"), ("store", "good_first"),
    ("parent", "bad_first"), ("ancestor", "bad_first"),
    ("wrong_binding", "bad_first"), ("wrong_binding", "good_first"),
    ("wrong_parent", "bad_first"), ("wrong_ancestor", "bad_first"),
])
def test_confirmed_room_gap_does_not_depend_on_candidate_order(harness, monkeypatch, order, problem):
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, related_rooms
    from tests._bindings import save_bindings
    from tests._store_shared import seed_result, unreadable_result

    ctx, root = harness.make_ctx(), harness.drive
    ctx.task_metadata = {"root_task_id": "root"}
    bad, good = ("a-bad", "z-good") if order == "bad_first" else ("z-bad", "a-good")
    if problem.endswith("ancestor"):
        bad = "root"
        ctx.task_metadata["parent_task_id"] = "middle"
        seed_result(root, "middle", {"status": "running", "parent_task_id": bad, "root_task_id": bad})
    pair = (bad, good) if order == "bad_first" else (good, bad)
    for tid in pair:
        if tid == bad and problem.endswith("parent"):
            ctx.task_metadata["parent_task_id"] = tid  # bound before admission, no task row yet
        else:
            seed_result(root, tid, {"status": "running", "root_task_id": "root"})
    registry_path(root).write_text(json.dumps({"projects": [
        {"id": "own", "chat_id": 2, "name": "Room own"}, {"id": "sib", "chat_id": 4, "name": "Room sib"},
    ]}), encoding="utf-8")
    bindings = {ctx.task_id: {"task_id": ctx.task_id, "project_id": "own", "project_chat_id": 2, "origin_absent": "system"}}
    for tid in pair:
        chat = "4" if tid == bad and problem in ("binding", "parent", "ancestor") else 4
        owner = "other" if tid == bad and problem.startswith("wrong_") else tid
        bindings[tid] = {"task_id": owner, "project_id": "sib", "project_chat_id": chat, "origin_absent": "system"}
    save_bindings(root, {"bindings": bindings})
    if problem == "store":
        from ouroboros import store, task_store
        from ouroboros.store_capture import Captured

        unreadable_result(monkeypatch, bad, root=root)
        # A strict reader propagates a failed read, but does not open another body
        # for a proven room. Exercise both orders without assuming an SQL sort.
        with monkeypatch.context() as ordered:
            rows = Captured(json.dumps([[tid] for tid in pair]), ("task_id",))
            ordered.setattr(task_store, "plan_candidates", lambda *_: rows)
            if order == "bad_first":
                with pytest.raises(store.StoreError):
                    related_rooms(ctx, root, 2)
            else:
                assert [p["locator"] for p in related_rooms(ctx, root, 2)] == ["chat:1", "chat:4"]
    else:
        with pytest.raises(ValueError):
            related_rooms(ctx, root, 2)

    expect_gap = problem.startswith("wrong_")
    gaps = set()
    pointers = related_rooms(ctx, root, 2, gaps=gaps)
    assert [(p["label"], p["locator"]) for p in pointers] == [("Main", "chat:1"), ("Room sib", "chat:4")]
    assert gaps == ({"address"} if expect_gap else set())
    captured = attach_own_dialogue(ctx, root, {}, _ASK)
    assert captured["related_rooms"] == pointers and bool(captured.get("related_rooms_gap")) is expect_gap

    seed_result(root, good, {"status": "running", "root_task_id": "different"})
    gaps = set()
    assert [p["locator"] for p in related_rooms(ctx, root, 2, gaps=gaps)] == ["chat:1"] and gaps
    unconfirmed = attach_own_dialogue(ctx, root, {}, "unconfirmed")
    assert unconfirmed["related_rooms_gap"] and {p["label"] for p in unconfirmed["related_rooms"]} == {"Main"}


def test_budget_prices_the_actual_window_fitted_inputs(harness, monkeypatch):
    from ouroboros import usage_accounting as ua
    from ouroboros.tools import review_synthesis
    from ouroboros.tools.plan_review_runtime import PLAN_REVIEW_MAX_TOKENS

    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    dialogue_store.append(harness.drive, "chat", {'ts': '2026-09-01T00:00:00Z',
        'direction': 'out', 'chat_id': 1, 'text': 'Prior substantive discussion. ' * 20000})
    monkeypatch.setattr(review_synthesis, 'per_slot_input_token_limits',
                        lambda models, **kw: {slot.slot_id: 10000 for slot in kw['slots']})
    substrate = harness.install({})
    captured = []
    monkeypatch.setattr('ouroboros.tools.review_helpers.review_wave_budget_gate', lambda *a, **kw: captured.append(kw))
    _write(ctx, ask='council')
    request = substrate.calls[0]['request']
    slots = substrate.calls[0]['slots']
    actual = [sum(len(user_text(message['content'])) for message in request.slot_messages[slot.slot_id]) for slot in slots]
    assert captured[0]['prompt_chars'] == actual
    assert captured[0]['max_completion_tokens'] == PLAN_REVIEW_MAX_TOKENS
    assert captured[0]['models'] == [slot.model for slot in slots]
    # Illustrative price replaces only vendor lookup, not the admission math.
    monkeypatch.setattr(ua, 'estimate_cost_optional', lambda model, prompt, completion, **kw: prompt / 100000)
    admission = ua.review_wave_admission(root_task_id='budget-probe', models=[slot.model for slot in slots],
        prompt_chars=captured[0]['prompt_chars'], max_completion_tokens=PLAN_REVIEW_MAX_TOKENS, remaining_usd_override=1.0)
    # The conversation-only view keeps whole rows: this room's one oversize row fits no
    # 10k-token slot, so every packet is priced on the small pointer view, never on a
    # byte tail that filled the window.
    assert admission['fits'] is True and 0 < admission['estimated_wave_usd'] < 0.3
    assert len(substrate.calls) == 1


@pytest.mark.parametrize("failure", ["lost", "store"])
def test_a_plan_still_delivers_saved_lines_when_live_chat_attachments_fail(harness, monkeypatch, failure):
    from ouroboros.project_registry_recovery import witness_path
    from ouroboros.store import StoreError
    from ouroboros.tools import plan_dialogue
    from tests._plan_harness import _record
    from tests._plan_tool_calls import _call

    ctx, root = harness.make_ctx(), harness.drive
    ctx.current_chat_id = 1
    dialogue_store.append(root, "chat", {"chat_id": 1, "direction": "in", "ts": "2026-12-01T10:00:00Z",
                                         "text": "Original instruction"})
    live = ["chat:1", "chat:1::lines=2-2"]
    substrate = harness.install({})
    _write(ctx, ask="council", attach=live)
    first = _record(harness)["asks"][0]
    assert [row["locator"] for row in first["attached"]] == live
    exact = f"chat:1@{first['dialogue_ref']['sha256']}::lines=2-2"
    dialogue_store.append(root, "chat", {"chat_id": 7, "direction": "in", "ts": "2026-12-01T09:00:00Z",
                                         "text": "Earlier private project row"})
    if failure == "lost":
        witness_path(root).touch()
    else:
        def unreadable(*args, **kwargs):
            raise StoreError("private storage detail")

        monkeypatch.setattr(plan_dialogue, "read_room_source", unreadable)
    _, result = _call(ctx, ask="council", attach=[*live, exact])
    assert result.status == "ok", result.text
    second = _record(harness)["asks"][1]
    assert [row["locator"] for row in second["attached"]] == [exact]
    reason = "chat_unreadable:" + ("FileNotFoundError" if failure == "lost" else "StoreError")
    assert second["omissions"] == [{"locator": locator, "reason": reason} for locator in live]
    sent = user_text(substrate.calls[1]["request"].slot_messages["s1"][-1]["content"])
    assert "Earlier private project row" not in sent and "private storage detail" not in sent
    saved = sent.split(f"----- BEGIN {exact} -----\n")[1].split(f"\n----- END {exact} -----")[0]
    assert json.loads(saved)["text"] == "Original instruction"
    assert all(f"| {locator} | {reason} |" in sent for locator in live)


def test_snapshot_qualified_room_keeps_original_gap_disclosure(harness):
    """`chat:<id>@<sha256>` names an exact recorded room snapshot (an earlier-schema wave
    records one): it reads the recorded bytes with their original gap disclosure, whatever
    the room says later, and a line range selects from those bytes. The unqualified
    `chat:<id>` and a new ask read the room as it is now."""
    from ouroboros.task_results import _compact_plan_review_wave
    from ouroboros.tools.plan_dialogue import attach_own_dialogue
    from ouroboros.tools.plan_evidence import resolve_evidence
    from tests._legacy_plan_shared import seed_plan_review_state, v2_state, wave

    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    # The unreadable row is a torn line of the older install's chain, imported as the upgrade does.
    dialogue_test.seed(harness.drive, live={"chat": [{"chat_id": 1, "text": "Retained explanation"},
                                                     "{unreadable history row\n"]})
    dialogue_test.import_all(harness.drive)
    ref = attach_own_dialogue(ctx, harness.drive, {}, _ASK, persist=True)["own_dialogue"]["source_ref"]
    recorded = wave(dialogue_source_ref=ref, dialogue_chat_id=1)
    seed_plan_review_state(harness.drive, ctx.task_id, v2_state(recorded))
    assert _compact_plan_review_wave(recorded)["dialogue_source_ref"] == ref  # an old compacted wave still names it
    original = read_actor_source_bytes(harness.drive, ctx.task_id, ref)
    dialogue_store.append(harness.drive, "chat", {"chat_id": 1, "text": "Later room growth"})
    reader = plan_chat_reader(harness.drive, ctx.task_id)
    exact = reader(f"1@{ref['sha256']}")
    assert exact["text"].encode() == original and "Later room growth" not in exact["text"]
    assert exact["coverage"]["chat"]["gaps"] and exact["coverage"]["chat"]["snapshot_stable"]
    manifest = resolve_evidence([f"chat:1@{ref['sha256']}::lines=2-2"],
        active_root=harness.workspace, allowed_roots=[], resolve_chat=reader)
    assert json.loads(manifest["attached"][0]["text"])["text"] == "Retained explanation"
    assert any(row["reason"].startswith("chat_history_gap:") for row in manifest["omissions"])
    assert "Later room growth" in reader("1")["text"]
    later = harness.make_ctx(task_id="task-2")
    later.current_chat_id = 1
    substrate = harness.install({})
    _write(later, ask="council")
    assert "Later room growth" in user_text(substrate.calls[0]["request"].slot_messages["s1"][-1]["content"])


def test_a_snapshot_line_number_names_the_same_row_for_every_reader(harness):
    """A delegated session searches the file, a native seat pages it with ``read_file``, a seat without tools names a
    ``::lines=`` range. ``read_file`` alone also breaks at U+0085, U+2028 and U+2029, which JSON leaves raw: one such
    message moved every later row of its page off the number the packet gives. The capture escapes them in the record;
    the words read back exactly."""
    from ouroboros import plan_record
    from ouroboros.review_native_episode import inspection_registry
    from ouroboros.tools.plan_evidence import resolve_evidence

    said = ["One\u2028two\u2029three\u0085four", 'Кириллица 🐍 and "quotes"\non two lines', "The words asked for"]
    for second, text in enumerate(said):
        dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1, "ts": f"2026-12-01T10:00:0{second}Z", "text": text})
    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    substrate = harness.install({})
    _write(ctx, ask="council")
    carrier = plan_record.load_plan_record(harness.drive, ctx.task_id)["asks"][0]["dialogue_ref"]
    records = read_actor_source_bytes(harness.drive, ctx.task_id, carrier["ref"]).decode("utf-8")
    assert records.splitlines() == records.split("\n")[:-1]
    sent = user_text(substrate.calls[0]["request"].slot_messages["s1"][-1]["content"])
    registry, _ctx, _schemas = inspection_registry(str(harness.workspace), harness.drive, ctx.task_id)
    for number, text in enumerate(said, start=2):
        assert f"\n{number} · 2026-12-01T10:00:0{number - 2}Z · User · " in sent
        cited = resolve_evidence([f"chat:1@{carrier['sha256']}::lines={number}-{number}"], active_root=harness.workspace,
                                 allowed_roots=[], resolve_chat=plan_chat_reader(harness.drive, ctx.task_id))["attached"][0]["text"]
        page = registry.execute("read_file", {"root": "artifact_store", "path": carrier["ref"]["path"],
                                              "start_line": number, "max_lines": 1})
        assert json.loads(cited)["text"] == text and cited.strip("\n") == records.split("\n")[number - 1]
        assert cited.strip("\n") in str(page), (number, page)


def test_two_asks_over_an_unchanged_conversation_share_the_cached_prefix_and_each_names_its_capture(harness, monkeypatch):
    """The prompt cache (owner, 28.10): host progress rows land and the clock moves between two asks of
    one task, yet the room's conversation is unchanged, so everything before ``## THE PLAN`` (the
    block a breakpoint-honouring route caches) is byte-identical, including a fresh seat's marked
    block; each ask's OWN ROOM SNAPSHOT after the plan names its own locator, counts and capture time.
    A new conversation row changes the prefix. Reverted (the snapshot facts before the plan), the
    two prefixes part at the room's locator."""
    from ouroboros import dialogue_evidence, plan_record
    from ouroboros.tools.plan_packet import plan_user_stable_len
    from tests.test_plan_task_tool import _call

    clock = {"now": "2026-10-28T10:00:00+00:00"}
    monkeypatch.setattr(dialogue_evidence, "utc_now_iso", lambda: clock["now"])
    ctx = harness.make_ctx()
    ctx.current_chat_id = 1
    dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1, "ts": "2026-10-28T09:00:00Z", "text": "Use the agreed outline"})
    dialogue_store.append(harness.drive, "chat", {"direction": "out", "chat_id": 1, "ts": "2026-10-28T09:01:00Z", "text": "Five slides it is"})
    dialogue_store.append(harness.drive, "progress", {"chat_id": 1, "ts": "2026-10-28T09:02:00Z", "content": "PROGRESS reading"})
    sub = harness.install({})
    _write(ctx, ask=["s1"])
    for step in ("drafting", "checking"):
        dialogue_store.append(harness.drive, "progress", {"chat_id": 1, "ts": "2026-10-28T10:30:00Z", "content": f"PROGRESS {step}"})
    # A host note through the task's mailbox (a settled ask, a review pause) is a host row, not conversation.
    from ouroboros.owner_mailbox import write_task_message
    assert write_task_message(pathlib.Path(str(harness.drive)), "HOST NOTE plan ask settled", ctx.task_id,
                              source_task_id=ctx.task_id, provenance="system", msg_id=f"plan-complete:{ctx.task_id}:a1")
    clock["now"] = "2026-10-28T11:00:00+00:00"
    _call(ctx, ask=["s2"], message="Second look.")  # a fresh seat: its first user block carries the cache marker
    sent = [sub.calls[0]["request"].slot_messages["s1"][-1]["content"], sub.calls[1]["request"].slot_messages["s2"][-1]["content"]]
    texts = [user_text(content) for content in sent]
    bounds = [plan_user_stable_len(text) for text in texts]
    prefixes = [text[:bound] for text, bound in zip(texts, bounds)]
    assert prefixes[0] == prefixes[1] and "Use the agreed outline" in prefixes[0] and "Five slides it is" in prefixes[0]
    assert all(isinstance(c, list) and "cache_control" in c[0] for c in sent) and sent[0][0]["text"] == sent[1][0]["text"]
    for absent in ("chat:1@", "Captured", "progress rows", "## OWN ROOM SNAPSHOT", "## RELATED ROOMS", "PROGRESS ", "HOST NOTE"):
        assert absent not in prefixes[0], absent
    asks = plan_record.load_plan_record(harness.drive, ctx.task_id)["asks"]
    shas = [ask["dialogue_ref"]["sha256"] for ask in asks]
    counts = []
    for text, bound, ask, other, time in zip(texts, bounds, asks, reversed(shas), ("10:00", "11:00")):
        source = read_actor_source_bytes(harness.drive, ctx.task_id, ask["dialogue_ref"]["ref"]).decode("utf-8")
        counts.append(sum(1 for line in source.split("\n")[1:] if line and json.loads(line).get("stream") == "progress"))
        tail = text[bound:]
        assert f"`chat:1@{ask['dialogue_ref']['sha256']}`" in tail and f"chat:1@{other}" not in text
        assert f"Captured 2026-10-28T{time}:00+00:00." in tail and f"Not inline: {counts[-1]} progress rows" in tail
        order = ["## THE PLAN", "## OWN ROOM SNAPSHOT (this ask)", "## RELATED ROOMS", "## THE COUNCIL SO FAR"]
        assert [text.index(part) for part in order] == sorted(text.index(part) for part in order) and text.index(order[0]) == bound
    assert shas[0] != shas[1] and counts[1] > counts[0]  # host rows changed the snapshot, not its conversation
    # The other direction: a new conversation row is the cached block's own change.
    dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1, "ts": "2026-10-28T11:30:00Z", "text": "Make it six"})
    _call(ctx, ask=["s3"], message="Third look.")
    third = user_text(sub.calls[2]["request"].slot_messages["s3"][-1]["content"])
    assert third[:plan_user_stable_len(third)] != prefixes[0] and "Make it six" in third[:plan_user_stable_len(third)]
