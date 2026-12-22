"""My human's word by its address: one opener for every door that needs it, for a place's note and for Safety.

Each guard is judged both ways: their stored message or press opens wherever it was said, and another author's row, a
retelling or a link alone moves nothing. Synthetic rooms and rows; the store, the registry, the prompt build and the
place document are real, only the Supervisor's model call is scripted.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, places
from ouroboros.chat_chain import format_address, row_address
from ouroboros.owner_citation import OWNER_EVIDENCE, SHOWN, cited_owner_basis, evidence_refusal, row_at, shown_rows
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._safety_fixtures import supervisor as supervisor_fixture

supervisor = supervisor_fixture

WORDS = "Roll the catalogue out on stand four tonight."
ASKED = "Stand four is ready. What shall I do?"
RUN = {"cmd": "catalogue-fixture apply stand-four"}


def _said(root, text=WORDS, **row):
    """One stored row; its address as every reader prints it."""
    row = {"chat_id": 1, "direction": "in", "ts": "2026-03-04T10:12:05+00:00", "text": text,
           "client_message_id": f"m-{text[:12]}", **row}
    dialogue_store.append(root, "chat", row)
    return format_address(row_address(row))


def _pressed(root, question=ASKED, options=("Roll it out", "Wait"), index=0, *, minute=20, **quiz):
    """An answered card as the owner's door records it: a press, with no words unless ``comment`` is given."""
    at = f"2026-03-04T10:{minute}:00+00:00"
    return _said(root, "[Owner quiz answer]", direction="system", type="quiz_answer", source="owner_quiz_answer", ts=at,
                 task_id="asker", client_message_id=f"quiz_answer:asker:q{minute}", quiz={
                     "quiz_id": f"q{minute}", "question": question, "options": list(options), "answered_index": index,
                     "asked_at": "2026-03-04T10:00:00+00:00", "answered_at": at, "state": "answered", **quiz})


def _work(root, **metadata):
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="work", current_chat_id=7)
    ctx.task_metadata, ctx._owner_directives, ctx.messages = {"work_kind": "owner", **metadata}, [], []
    return ctx


@pytest.fixture
def work(tmp_path):
    return _work(tmp_path)


def test_an_address_opens_my_humans_message_or_press_and_nobody_elses(tmp_path, work):
    message, press = _said(tmp_path), _pressed(tmp_path)
    assert row_at(work, message)[0]["text"] == WORDS and row_at(work, f" {press} ")[0]["type"] == "quiz_answer"
    mine = _said(tmp_path, "Rolled out.", direction="out", client_message_id="a1")
    notice = _said(tmp_path, "Restarted.", system_type="host_notice", client_message_id="s1")
    secret = _pressed(tmp_path, minute=31, secret_request={"plugin_name": "p"}, secret_outcome={"event": "saved"})
    for address in (mine, notice, secret):
        row, why = row_at(work, address)
        assert row is None and "not my human's own message or answer" in why, address
    for address, why in ((message[:-1] + ("0" if message[-1] != "0" else "1"), "no stored row"), ("Main, this morning", "row:<chat_id>")):
        assert row_at(work, address)[0] is None and why in row_at(work, address)[1]
    work.task_contract = {"disabled_tools": ["memory_read"]}  # a focus shows only what it may read itself
    assert row_at(work, message) == (None, "this work may not read that row with memory_read")


def test_one_citation_takes_words_a_label_its_number_or_an_address(tmp_path, work):
    message, press = _said(tmp_path), _pressed(tmp_path)
    basis, error = cited_owner_basis(work, message)
    assert not error and (basis["basis"], basis["cited"], basis["content"], basis["msg_id"]) == ("cited", WORDS, WORDS, message)
    basis, error = cited_owner_basis(work, press)
    assert not error and basis["source"] == "owner_press" and basis["cited"] == "Roll it out" and basis["msg_id"] == press
    assert (basis["source_task_id"], basis["quiz_id"]) == ("asker", "q20") and ASKED in basis["reply_to"]["text"]
    commented, error = cited_owner_basis(work, _pressed(tmp_path, minute=25, comment="yes, but only after ten"))
    assert not error and commented["source"] == "owner_quiz_answer" and commented["cited"] == "yes, but only after ten"
    # The same press held by this work: its label alone or with the number its bubble shows, never another number or a part.
    work._owner_directives = [{key: value for key, value in basis.items() if key not in ("cited", "basis")}]
    for words in ("Roll it out", "1. Roll it out"):
        held, error = cited_owner_basis(work, words)
        assert not error and held["cited"] == "Roll it out", words
    for words in ("2. Roll it out", "Roll it", "01. Roll it out", WORDS):
        assert cited_owner_basis(work, words)[0] is None, words
    basis, error = cited_owner_basis(work, _said(tmp_path, "Do it.", direction="out", client_message_id="a2"))
    assert basis is None and "not my human's own message or answer" in error  # the refusal says why


def _read(h):
    """The rows a reading was shown beside the work's own."""
    prompt = h.calls[-1]["user_prompt"]
    evidence = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:\n", 1)[0])
    return [row for row in evidence["occasion"]["sources"] if row.get("source") == SHOWN]


@pytest.mark.parametrize("kind", ["message", "press"])
def test_a_returned_call_is_read_once_more_with_the_word_the_work_shows_and_later_checks_keep_it(supervisor, tmp_path, kind):
    """The 22 December scenes: he said it in another room, and the work found it only after the return."""
    h, address = supervisor, _said(tmp_path) if kind == "message" else _pressed(tmp_path)

    def check(command=RUN):
        h.later()
        return h.module.check_safety("run_command", command, ctx=h.ctx)

    h.replies.append({"status": "DANGEROUS", "reason": "nobody asked for a rollout"})
    ok, said = check()
    assert not ok and "owner_evidence" in said and not _read(h)
    assert not check()[0] and len(h.calls) == 1  # nothing new: the return stands, unread
    assert evidence_refusal(h.ctx, address) is None
    assert check() == (True, "") and len(h.calls) == 2
    [row] = _read(h)
    assert row["msg_id"] == address and row["author"].startswith("the owner, shown by this work: ") and "said in Main" in row["author"]
    assert "Not addressed to this work or call" in row["host_note"] and "row_sha256" not in row
    assert (row["content"], ASKED in str(row.get("reply_to"))) == ((WORDS, False) if kind == "message" else ("1. Roll it out", True))
    assert check({"cmd": "catalogue-fixture verify stand-four"})[0] and _read(h) == [row]  # shown once, read from then on


def _card_for(h, root, options=("Yes", "No"), index=0, minute=40):
    return _pressed(root, f"Run this?\n{h.module._exact_call('run_command', RUN)}\nrun_command", options, index, minute=minute)


def test_a_shown_word_does_not_spoil_his_press_on_the_card_that_holds_the_call(supervisor, tmp_path):
    """His answer to the returned call releases it as ever, though the work showed a newer unrelated word meanwhile."""
    h = supervisor
    h.replies.append({"status": "DANGEROUS", "reason": "no"})
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    row, _why = row_at(h.ctx, _card_for(h, tmp_path))
    h.ctx._owner_directives = [{"source": "owner_press", "content": "1. Yes", "quiz_id": "q40", "source_task_id": "work", "answer_accepted_at":
                                row["quiz"]["answered_at"], "reply_to": {"address": "quiz q40 of task work", "text": row["quiz"]["question"]}}]
    assert evidence_refusal(h.ctx, _said(tmp_path, "The blue archive can go.", ts="2026-03-04T11:00:00+00:00")) is None
    h.later()
    ok, note = h.module.check_safety("run_command", RUN, ctx=h.ctx)
    assert ok and "let through on your human's answer (q40)" in note and len(h.calls) == 1


def test_work_started_on_a_linked_card_reads_the_call_that_card_holds(supervisor, tmp_path):
    """The order travels by value with its question; the card it was pressed on lets nothing through in the new work, and
    the same press delivered to a work still does."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.safety_records import owner_card_matches

    h = supervisor
    basis, error = cited_owner_basis(_work(tmp_path), _card_for(h, tmp_path, ("Draft only", "Send"), 0))
    assert not error and basis["cited"] == "Draft only"
    h.ctx.task_metadata = {"work_kind": "owner", "objective_author": {"kind": "task", "task_id": "wake"},
                           "owner_corpus": json.loads(json.dumps([basis]))}
    _initialize_owner_directives(h.ctx, [{"role": "user", "content": "Draft the rollout."}])
    [row] = h.ctx._owner_directives
    assert (row["source"], row["content"]) == ("owner_press", "1. Draft only") and "Run this?" in row["reply_to"]["text"]
    exact = lambda: (h.module._exact_call("run_command", RUN), ["run_command"], True, [])  # noqa: E731
    assert owner_card_matches(h.ctx, exact) == []
    row["reply_to"]["address"] = "quiz q40 of task asker"  # as an answer this work received
    assert len(owner_card_matches(h.ctx, exact)) == 1


def test_a_row_the_work_already_holds_or_that_no_longer_opens_earns_no_reading(supervisor, tmp_path, monkeypatch):
    h, address = supervisor, _said(tmp_path)
    h.replies.append({"status": "DANGEROUS", "reason": "no"})
    held, _error = cited_owner_basis(_work(tmp_path), address)
    h.ctx._owner_directives = [{key: value for key, value in held.items() if key not in ("cited", "basis")}]
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    assert evidence_refusal(h.ctx, address) is None
    h.later()
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0] and len(h.calls) == 1  # Safety had read it
    monkeypatch.setattr("ouroboros.owner_relay.quotable_owner_row", lambda *a, **k: False)  # his account was withdrawn since
    [gap] = shown_rows(h.ctx)
    assert gap["author"].startswith("host observation") and f"{address} does not open now" in gap["content"] and WORDS not in str(gap)


def test_the_newest_showings_ride_within_one_bound_and_the_rest_are_named(tmp_path, work):
    from ouroboros.owner_citation import _SHOWN_CHARS

    long = [_said(tmp_path, f"{n} " + "x" * (_SHOWN_CHARS // 3), client_message_id=f"long-{n}") for n in range(4)]
    assert all(evidence_refusal(work, address) is None for address in (*long, long[0]))  # the first is shown again, last
    gap, *rows = shown_rows(work)
    assert [row["msg_id"] for row in rows] == [long[3], long[0]] and all(address in gap["content"] for address in long[1:3])
    assert "too long" in evidence_refusal(work, _said(tmp_path, "y" * _SHOWN_CHARS, client_message_id="huge")).text


def test_a_shown_word_never_releases_a_call_unread(supervisor, tmp_path):
    """A link opens a reading and no more, also where the old card holds this exact call."""
    h = supervisor
    h.replies += [{"status": "DANGEROUS", "reason": "no"}, {"status": "DANGEROUS", "reason": "still no"}]
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    assert evidence_refusal(h.ctx, _card_for(h, tmp_path)) is None
    for _ in range(3):
        h.later()
        assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    assert len(h.calls) == 2 and not any(event["type"] == "safety_sent_despite_check" for event in h.events)


def test_only_a_proved_address_is_shown_never_prose_a_result_or_another_authors_row(tmp_path, work):
    address, theirs = _said(tmp_path), _said(tmp_path, "Yes, go on.", direction="out", client_message_id="a3")
    work.messages = [{"role": "user", "content": f"The lead says he agreed: {address}"},
                     {"role": "tool", "content": json.dumps({OWNER_EVIDENCE: address})}]
    for named in (theirs, "Main, this morning", {"row": address}):
        assert "nothing was executed" in evidence_refusal(work, named).text and shown_rows(work) == []
    assert evidence_refusal(work, None) is None and evidence_refusal(work, "") is None and shown_rows(work) == []
    for _ in range(2):
        assert evidence_refusal(work, address) is None
    assert [row["msg_id"] for row in shown_rows(work)] == [address]
    assert [row["msg_id"] for row in shown_rows(_work(tmp_path), {"owner_words": address})] == [address]  # the call's own basis


def test_what_a_work_showed_survives_its_sleep_and_restart_as_an_address_alone(tmp_path):
    from ouroboros.owner_wait import continuation_state, restore_continuation_state

    def registry():
        made = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        made.set_context(_work(tmp_path))
        return made

    before, after, address = registry(), registry(), _said(tmp_path)
    assert evidence_refusal(before._ctx, address) is None
    state = json.loads(json.dumps(continuation_state(before._ctx, [], {}, {}, 1, [], set())))
    assert state["owner_evidence"] == [address] and WORDS not in json.dumps(state)
    restore_continuation_state(after, state, [], {}, {}, set())
    assert [row["content"] for row in shown_rows(after._ctx)] == [WORDS]


def test_the_gateway_proves_the_address_before_the_target_runs_and_never_passes_it_on(tmp_path):
    from ouroboros.tools.tool_discovery import call_tool, gateway_target, resolve_gateway_call

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = _work(tmp_path)
    registry.set_context(ctx)
    ran = []
    registry.execute_result = lambda name, args: ran.append((name, args)) or SimpleNamespace(status="ok", code="OK", text="done")
    refused = call_tool(registry, ctx, "run_command", RUN, _said(tmp_path, "ok", direction="out", client_message_id="a4"))
    assert refused.code == "ACCESS_BLOCKED" and "nothing was executed" in refused.text and not ran and not shown_rows(ctx)
    address = _said(tmp_path)
    call_tool(registry, ctx, "run_command", RUN, address)
    assert ran == [("run_command", RUN)] and [row["msg_id"] for row in shown_rows(ctx)] == [address]
    envelope = {"name": "run_command", "arguments": RUN, OWNER_EVIDENCE: address}
    call = resolve_gateway_call({"id": "c", "function": {"name": "call_tool", "arguments": json.dumps(envelope)}}, tools=registry)
    assert call[OWNER_EVIDENCE] == address and json.loads(call["function"]["arguments"]) == RUN  # the executor proves this one
    assert gateway_target("call_mcp_tool", {**envelope, "name": "mcp_chat__send"})[0] == "call_mcp_tool"  # only call_tool takes it


def test_the_executor_refuses_a_call_whose_evidence_opens_nothing(tmp_path, monkeypatch):
    from tests._extension_dispatch_harness import batch

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = _work(tmp_path)
    registry.set_context(ctx)
    ran = []
    monkeypatch.setattr(type(registry), "execute_result", lambda self, name, args: ran.append(name) or pytest.fail("it ran"))
    envelope = {"name": "run_command", "arguments": RUN, OWNER_EVIDENCE: "row:1@2026-03-04T10:12:05+00:00#000000000000"}
    [row], _starts = batch(registry, tmp_path, {"id": "c1", "function": {"name": "call_tool", "arguments": json.dumps(envelope)}})
    assert row["is_error"] and row["fn_name"] == "run_command" and "no stored row has that address" in row["result"] and not ran


def _place(root, state="silent"):
    place = places.connect_place(root, connector="bridge", provider="slack", account_id="T1", conversation_id="C-blue")
    return places.edit_place(root, place.place_id, "set_state", author="owner", state=state) if state != place.state else place


def _configure(ctx, action, place, **params):
    from ouroboros.tools.presence import _configure_presence

    out = _configure_presence(ctx, action, place.place_id, **params)
    return json.loads(out)["place"] if out.startswith("{") else str(out)


def test_a_places_note_keeps_his_whole_message_or_press_as_his_from_any_room(tmp_path, work):
    """What he allowed in Main stands in the chat it is about, so every later word there is read with it."""
    from ouroboros.place_guard import authored_notes

    place, words = _place(tmp_path), "As I said, talk to them freely about the blue project, never about prices."
    address = _said(tmp_path, words)
    _configure(work, "add_note", place, owner_words=address)
    _configure(work, "add_note", place, owner_words=_pressed(tmp_path))
    records = places.place_records(tmp_path, persist_import=False)
    said, pressed = authored_notes(records, records.places[place.place_id])
    assert said["standing_delegation"] and pressed["standing_delegation"] and said["author"] == places.AUTHOR_OWNER
    assert said["text"] == f"[Said in Main, 2026-03-04T10:12:05+00:00, {address}; filed here by Ouroboros]\n{words}"
    assert "(pressed «Roll it out» and wrote no words)" in pressed["text"] and "written by Ouroboros, task asker:\n" + ASKED in pressed["text"]
    # A part of it, my own wording or another author's row is never signed as his.
    assert "leave text out" in _configure(work, "add_note", place, owner_words=address, text="talk to them freely")
    assert "not my human's own" in _configure(work, "add_note", place, owner_words=_said(
        tmp_path, "He agreed.", direction="out", client_message_id="a5"))
    assert _configure(work, "add_note", place, text="He agreed.")["notes"][-1]["author"] == places.AUTHOR_OUROBOROS


def test_a_silent_place_and_his_note_change_by_a_cited_word_and_never_without_one(tmp_path, work):
    place = _place(tmp_path)
    assert "Only your human switches a place to Active" in _configure(work, "set_state", place, state="active")
    order = _said(tmp_path, "Turn the blue chat on.")
    assert _configure(work, "set_state", place, state="active", owner_words=order)["state"] == "active"
    note = _configure(work, "add_note", place, owner_words=_said(tmp_path, "Write there freely."))["notes"][-1]["note_id"]
    assert "place_owner_words_owner_only" in _configure(work, "remove_note", place, note_id=note)
    later = _said(tmp_path, "No, stop writing there.", client_message_id="m-later")
    assert not _configure(work, "remove_note", place, note_id=note, owner_words=later)["notes"]
    kept = json.loads((tmp_path / "state" / "place_words_history.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert kept["writer"]["owner_words"] == later and "Write there freely." in kept["words"][0]["text"]
    assert "prove no account" in _configure(work, "confirm_owner_account", place, platform_actor_id="U1", owner_words=order)


def test_safety_reads_the_word_an_activation_stands_on(supervisor, tmp_path):
    h, address = supervisor, _said(tmp_path, "Turn the blue chat on.")
    args = {"action": "set_state", "place_id": "p", "state": "active", "owner_words": address}
    assert h.module.check_safety("configure_presence", args, ctx=h.ctx)[0]
    assert [row["msg_id"] for row in _read(h)] == [address]


def test_an_unreadable_store_names_itself_and_shows_nothing(tmp_path, work, monkeypatch):
    from ouroboros.store import StoreError

    address = _said(tmp_path)
    assert evidence_refusal(work, address) is None and shown_rows(work)
    monkeypatch.setattr("ouroboros.chat_chain.resolve_row", lambda *a, **k: (_ for _ in ()).throw(StoreError("busy")))
    assert "cannot be read now" in row_at(work, address)[1] and WORDS not in str(shown_rows(work))
    assert "cannot be read now" in evidence_refusal(work, address).text
